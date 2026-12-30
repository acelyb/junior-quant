"""
期货多标的时间序列组合回测（TSMOM + Carry 组合的样本外验证）。

定位（区别于 A 股两条回测线）：
  - backtest/runner.py         单标的 backtrader 回测（含期货 adapter 下单）
  - backtest/walk_forward.py   股票横截面多因子 walk-forward（排序选股）
  - 本文件                  期货多标的时间序列组合（每品种出方向→组合→风控）

核心：TSMOM/Carry 是"无参数时序信号"（只用自身过去数据预测自身未来方向），
不需要训练段拟合参数。因此本回测对全部历史逐日滚动算信号，天然满足样本外
（t 日信号只用 t-1 及以前数据）。复用 walk_forward._segment_dates/_stats 做
窗口切分与绩效统计（只 import 不改）。

流程（逐日 t）：
  1. 每品种 i：用 t 之前的 bars 调 on_bar → 方向 dir_i ∈ {+1,-1,0}
  2. 组合原始权重：
     等权           w_i = 1/N
     波动率平价     w_i ∝ 1/σ_i（σ_i 用过去 window 日日收益 std, 归一化到总权重=杠杆预算）
  3. FuturesRiskManager.apply(w_i, margin_i) → 缩放后带符号权重 w_i*
     （vol-target → 杠杆 → 单品种保证金 → 保证金预算）
  4. 组合日收益 = Σ w_i* · r_i(t)（r_i = settle(t)/settle(t-1)-1）
  5. 累计 NAV：调仓日按上期已执行权重计单边成本（佣金+滑点，无印花税）
  6. 逐品种归因与可选的因子虚拟净值共用结算收益。每个因子同日加总，跨日复利。

保证金口径 = 约束 + 不计息：组合保证金占用 ≤ capital_utilization（超限风控内整体缩仓），
闲置现金不计息（不影响 nav 增益）。

CLI:
  python -m backtest.futures_walk_forward --config config.yaml \
      --strategy tsmom_cta --contract X0 [--rebalance-days 1]
"""
from __future__ import annotations

import argparse
from collections.abc import Iterable
from dataclasses import dataclass, field
import importlib
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from jq_framework.backtest import windowing
from jq_framework.backtest.walk_forward import _segment_dates, _stats
from jq_framework.data.fetchers import fetcher
from jq_framework.data.fetchers import snapshot
from jq_framework.data.fetchers.fetcher_futures import (
    build_contract_series,
    get_futures_main_continuous,
    get_futures_rules,
    get_roll_yield_series,
    normalize_built_frame,
    resolve_contract,
)
from jq_framework.portfolio.futures_sizing import (
    futures_trade_cost,
    margin_used,
)
from jq_framework.risk.futures_risk import FuturesRiskManager
from jq_framework.strategies.base import StrategyBase

_LOGGER = logging.getLogger(__name__)

# carry 类策略需注入展期收益率；此处按策略模块/类名识别是否 carry 类
# TripleFactorStrategy 内部含 CarryStrategy，同样需注入 carry。
_CARRY_CLASSES = {"CarryStrategy", "TsmomCarryStrategy", "TripleFactorStrategy"}


def load_config(path: str | None = None, market: str | None = None) -> dict:
    """加载指定配置，未指定路径时使用框架的配置查找顺序。"""
    from jq_framework.config.loader import load_config as _framework_load
    return _framework_load(path, market)


def build_strategy(strat_cfg: dict) -> tuple[StrategyBase, str]:
    """根据配置创建策略，并返回用于识别展期数据需求的类名。"""
    module = importlib.import_module(strat_cfg["module"])
    cls = getattr(module, strat_cfg["class"])
    return cls(params=strat_cfg.get("params", {})), cls.__name__


def _need_carry(class_name: str) -> bool:
    return class_name in _CARRY_CLASSES


def _price_history(df: pd.DataFrame, column: str) -> pd.Series:
    """Carry forward only finite positive observations of one price type."""
    values = pd.to_numeric(df[column], errors="coerce")
    prices = pd.Series(
        values.to_numpy(dtype=float, na_value=np.nan),
        index=pd.to_datetime(df["date"]),
    )
    if not prices.index.is_monotonic_increasing or not prices.index.is_unique:
        raise ValueError("Futures price dates must be strictly increasing")
    return prices.where(np.isfinite(prices) & (prices > 0)).ffill()


def _roi_series(df: pd.DataFrame) -> pd.Series:
    """Compute daily returns using the price source known at the prior close.

    The first usable settlement anchors the next interval. The return on
    the anchor date still uses closes, so the two price levels never mix.
    A missing quote after the switch keeps the last valid settlement.
    """
    if "settle" not in df:
        return _price_history(df, "close").pct_change(fill_method=None)

    settlements = _price_history(df, "settle")
    returns = settlements.pct_change(fill_method=None)
    if "close" not in df or settlements.empty or pd.notna(settlements.iloc[0]):
        return returns
    closes = _price_history(df, "close")
    return returns.where(
        settlements.shift(1).notna(), closes.pct_change(fill_method=None)
    )


def _realized_vol(roi: pd.Series, window: int) -> pd.Series:
    """过去 window 日日收益的年化已实现波动率（滚动 std×√252）。"""
    return roi.rolling(window, min_periods=max(3, window // 4)).std() * np.sqrt(252)


def _make_weights(raw_dirs: dict[str, float], method: str,
                  vols: dict[str, float], budget: float,
                  min_vol: float) -> dict[str, float]:
    """组合原始权重。method: "equal" / "vol_parity"。budget=杠杆预算(目标总|w|)。"""
    active = {k: v for k, v in raw_dirs.items() if v != 0}
    if not active:
        return {}
    if method == "vol_parity":
        # w_i ∝ 1/σ_i，归一化使总|w|=budget（信号方向带符号）
        inv = {k: 1.0 / max(vols.get(k, min_vol), min_vol) for k in active}
        s = sum(inv.values())
        w = {k: budget * (inv[k] / s) * (1 if raw_dirs[k] > 0 else -1) for k in active}
        return w
    # 等权：每品种 ±budget/N（方向由信号定）
    n = len(active)
    return {k: (budget / n) * (1 if raw_dirs[k] > 0 else -1) for k in active}


def _decorr_vol_parity_weights(
    raw_dirs: dict[str, float],
    vols: dict[str, float],
    budget: float,
    roi_rets: dict[str, pd.Series],
    window: int = 60,
    min_vol: float = 0.05,
    ridge: float = 1e-6,
    *,
    before: pd.Timestamp | None = None,
) -> dict[str, float]:
    """Estimate signed weights from a trailing panel of aligned returns.

    The engine supplies an exclusive settlement date. Callers with an
    already truncated panel may omit it. Take each instrument's trailing
    observations before aligning dates, retaining the volatility-parity
    fallback when the resulting common history is too short.
    """
    active = [k for k in raw_dirs if raw_dirs[k] != 0]
    if not active:
        return {}
    history = {}
    for name in active:
        series = roi_rets[name]
        # The price loader enforces strictly increasing dates. Slice once
        # even when a contract has no observation on the settlement date.
        end = (
            len(series) if before is None else series.index.searchsorted(before)
        )
        history[name] = series.iloc[max(0, end - window) : end]
    df = pd.DataFrame(history)
    X = df.to_numpy(dtype=float)
    X = X[~np.isnan(X).any(axis=1)]                        # 剔 NaN 行
    if X.shape[0] < max(10, len(active)):                  # 样本不足 → 回退 vol_parity
        return _make_weights(raw_dirs, "vol_parity", vols, budget, min_vol)
    XtX = X.T @ X + ridge * np.eye(len(active))            # ridge 防病态
    eigvals, eigvecs = np.linalg.eigh(XtX)
    eigvals = np.clip(eigvals, 1e-12, None)
    inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
    X_orth = X @ inv_sqrt                                  # 白化：相关簇摊平
    orig_std = np.nanstd(X, axis=0)
    for j in range(X_orth.shape[1]):
        s = np.nanstd(X_orth[:, j])
        if orig_std[j] < 1e-12 or s < 1e-12:
            continue
        X_orth[:, j] *= orig_std[j] / s                    # 保波动量纲
        c = np.corrcoef(X_orth[:, j], X[:, j])[0, 1]
        if np.isnan(c):
            c = float(np.dot(X_orth[:, j], X[:, j]))
        if c < 0:
            X_orth[:, j] *= -1                             # 保号对齐原方向
    post_vol = np.nanstd(X_orth, axis=0) + min_vol
    inv = 1.0 / post_vol
    w = budget * (inv / inv.sum())
    return {k: w[i] * (1 if raw_dirs[k] > 0 else -1)
            for i, k in enumerate(active)}


# 产业类别映射（与 config.yaml futures.symbols 注释的 5 大类一致）。
# 用于类别内权重硬封顶（--weight-method volparity_capped）：同类别品种行情高度同步
# （黑色系 RB/I/JM/J 为钢-煤-焦产业链），名义 17 品种的实际有效下注远少于 17。
# 建立在此映射上的 cap 是"已知产业知识"的硬约束，非收益协方差的统计估计——
# 不引入 decorr_vol_parity 白化那样样本内噪声（§11.1 OOS 被否）。
CATEGORY = {
    "RB": "黑色", "I": "黑色", "JM": "黑色", "J": "黑色",
    "CU": "有色", "AL": "有色", "ZN": "有色", "NI": "有色",
    "AU": "贵金属", "AG": "贵金属",
    "TA": "能化", "MA": "能化", "SC": "能化",
    "M": "农产品", "Y": "农产品", "P": "农产品", "CF": "农产品",
}


def sector_shares(weights_row: dict[str, float]) -> dict[str, float]:
    """单日类别权重份额：Σ类别内 |w| / 总 |w|。纯函数（第六步）。

    组合级等比缩放（vol-target/DD/杠杆）不改变份额，故用风险缩放后的权重
    算份额与缩放前等价。空仓日（总 |w| ≤ 0）返回空 dict。
    证据包（futures_sector_evidence）与每日信号软形态共用此单一定义。
    """
    tot = sum(abs(v) for v in weights_row.values())
    if tot <= 0:
        return {}
    out: dict[str, float] = {}
    for k, v in weights_row.items():
        cat = CATEGORY.get(k, "其他")
        out[cat] = out.get(cat, 0.0) + abs(v)
    return {c: s / tot for c, s in out.items()}


def effective_bets(shares: dict[str, float]) -> float:
    """有效独立下注数 = 1/HHI（类别份额平方和的倒数）。纯函数（第六步）。

    5 类均分 → 5.0，单类独占 → 1.0——板块集中度的标准度量。
    """
    s2 = sum(s * s for s in shares.values())
    return 1.0 / s2 if s2 > 0 else 0.0


def extreme_day_mask(
    roi: pd.Series,
    quantile: float = 0.99,
    window: int = 504,
    min_obs: int = 126,
    *,
    roll_mask: pd.Series | None = None,
) -> pd.Series:
    """标记绝对收益严格超过历史分位数的日期。

    Args:
        roi: 单个品种按日期升序排列的收益率。
        quantile: 历史绝对收益的分位数。
        window: 当天之前最多使用的行情记录数，包含留空的记录。
        min_obs: 窗内至少需要的有效收益数。
        roll_mask: 按日期索引的布尔标记，True 表示换月。未标记时
            保留原收益，缺失日期视为未标记。

    Returns:
        与收益率同索引的布尔序列。换月、非有限收益或历史不足时
        不标记。换月和非有限收益不参与后续分位数计算。
    """
    moves = roi.abs().replace(np.inf, np.nan)
    if roll_mask is not None:
        # Keep the row so the lookback cannot reach past its original span.
        rolls = roll_mask.reindex(roi.index, fill_value=False).fillna(False)
        moves = moves.mask(rolls)
    history = moves.shift(1).rolling(window, min_periods=min_obs)
    threshold = history.quantile(quantile)
    return moves.gt(threshold).fillna(False)


def _extreme_day_stats(
    merged: dict,
    roi: dict[str, pd.Series],
    quantile: float = 0.99,
    window: int = 504,
    min_obs: int = 126,
    *,
    roll_masks: dict[str, pd.Series | None] | None = None,
) -> dict:
    """按实际持仓标记组合极端日，计算扣费前收益的敏感性。

    任一非零仓位的品种触发即计一天。同日其他品种的换月不影响判断。
    极端日占比按结算日数计算，收益占比的分母为日收益之和，接近零时
    留空。将极端日的组合收益置零，保留原天数，按 252 日复利年化。
    """
    nav_series = merged.get("nav_series") or []
    port_rets = merged.get("port_ret_series") or []
    weights_log = merged.get("weights_log") or {}
    n = len(nav_series)
    if n == 0 or len(port_rets) < n:
        return {"extreme_days": 0, "extreme_day_ratio": 0.0,
                "extreme_ret_share": float("nan"),
                "ann_return_ex_extreme": 0.0}
    rolls = roll_masks or {}
    masks = {
        var: extreme_day_mask(
            roi[var], quantile, window, min_obs, roll_mask=rolls.get(var)
        )
        for var in weights_log
        if var in roi
    }
    combo = []
    for i, row in enumerate(nav_series):
        hit = False
        for var, m in masks.items():
            w = weights_log.get(var, [])
            if i < len(w) and abs(w[i]) > 0.0 and bool(m.get(row["date"], False)):
                hit = True
                break
        combo.append(hit)
    rets = [float(r) for r in port_rets[:n]]
    n_ex = sum(combo)
    total = sum(rets)
    ex_ret = 0.0
    ex_nav = 1.0
    for r, m in zip(rets, combo):
        if m:
            ex_ret += r
        else:
            ex_nav *= (1.0 + r)
    return {"extreme_days": n_ex,
            "extreme_day_ratio": n_ex / n,
            "extreme_ret_share": (ex_ret / total) if abs(total) > 1e-12 else float("nan"),
            "ann_return_ex_extreme": (ex_nav ** (252.0 / n) - 1.0) if ex_nav > 0
                                     else float("nan")}


def _summarize_holds(series: Iterable[list[float]]) -> dict:
    """Pool runs across independent weight histories, one vote per run."""
    days = longest = runs = 0
    for weights in series:
        previous = length = 0
        for weight in weights:
            sign = 1 if weight > 0 else (-1 if weight < 0 else 0)
            if sign:
                days += 1
                if sign != previous:
                    runs += 1
                    length = 0
                length += 1
                if length > longest:
                    longest = length
            previous = sign
    return {
        "avg_hold_days": days / runs if runs else 0.0,
        "max_hold_days": longest,
        "n_runs": runs,
    }


def hold_days_stats(weights_log: dict[str, list[float]]) -> dict:
    """统计一份持仓日志中每个品种连续同向的结算日数。

    空仓或反手会结束当前持仓，同向加减仓不中断。日志末尾仍在持有的
    仓位计至最后一次结算。输入不含分窗信息，传入拼接日志会跨窗计数。

    Returns:
        按段等权的平均天数、最长天数和总段数。全程空仓时均为零。
    """
    return _summarize_holds(weights_log.values())


def _portfolio_holds(weights_log: dict, segments: list[dict]) -> dict:
    """Count new positions at restarts and keep the joined direction history."""
    joined = hold_days_stats(weights_log)
    if len(segments) > 1:
        holdings = _summarize_holds(
            weights
            for segment in segments
            for weights in segment["weights_log"].values()
        )
    else:
        holdings = joined
    return {
        **holdings,
        "avg_direction_days": joined["avg_hold_days"],
        "max_direction_days": joined["max_hold_days"],
        "n_direction_runs": joined["n_runs"],
    }


_CAP_TOLERANCE = 1e-12


def _trim_sectors(
    weights: dict[str, float],
    groups: dict[str, list[str]],
    totals: dict[str, float],
    limit: float,
) -> float:
    """等比缩减每个超限板块的多空仓位，返回释放的绝对权重。"""
    over = {
        sector
        for sector, total in totals.items()
        if total > limit + _CAP_TOLERANCE
    }
    released = 0.0
    for sector in over:
        factor = limit / totals[sector]
        for symbol in groups[sector]:
            previous = weights[symbol]
            weights[symbol] = previous * factor
            released += abs(previous) - abs(weights[symbol])
    return released


def _add_exposure(
    weights: dict[str, float],
    inverse: dict[str, float],
    amount: float,
    total: float,
) -> None:
    """按波动率倒数增加已有仓位的绝对权重，保持多空方向。"""
    for symbol, value in inverse.items():
        sign = 1 if weights[symbol] >= 0 else -1
        weights[symbol] += sign * (amount * value / total)


def _refill_sectors(
    weights: dict[str, float],
    groups: dict[str, list[str]],
    under: list[str],
    inverse: dict[str, float],
    released: float,
) -> None:
    """先按板块分配释放的预算，再按同样的比例分给板块内各品种。"""
    sector_totals = {
        sector: sum(inverse[symbol] for symbol in groups[sector])
        for sector in under
    }
    total = sum(sector_totals.values())
    for sector in under:
        amount = released * (sector_totals[sector] / total)
        members = {symbol: inverse[symbol] for symbol in groups[sector]}
        _add_exposure(weights, members, amount, sector_totals[sector])


def _vol_parity_capped_weights(
    raw_dirs: dict[str, float],
    vols: dict[str, float],
    budget: float,
    min_vol: float = 0.05,
    cap: float = 0.25,
) -> dict[str, float]:
    """限制各产业板块在风控前目标总敞口中的份额。

    仅用于 volparity_capped。普通波动率平价仍为默认方法。
    多空仓位按绝对值相加。若活跃板块太少，无法同时满足份额上限
    和总预算，则优先用完预算，允许板块份额超过上限。
    """
    base = _make_weights(raw_dirs, "vol_parity", vols, budget, min_vol)
    if not base:
        return {}

    groups: dict[str, list[str]] = {}
    for symbol in base:
        sector = CATEGORY.get(symbol, "其他")
        groups.setdefault(sector, []).append(symbol)
    # 保留按板块首次出现顺序、再按板块内品种顺序累计的历史口径。
    weights = {
        symbol: base[symbol] for group in groups.values() for symbol in group
    }
    inverse = {
        symbol: 1.0 / max(vols.get(symbol, min_vol), min_vol)
        for symbol in weights
    }
    # 回补可能使另一个板块超限。沿用原有的迭代次数和容差。
    for _ in range(10):
        gross = sum(abs(value) for value in weights.values())
        if gross <= 0:
            break
        limit = cap * gross
        totals: dict[str, float] = {}
        for symbol, weight in weights.items():
            sector = CATEGORY.get(symbol, "其他")
            totals[sector] = totals.get(sector, 0.0) + abs(weight)
        released = _trim_sectors(weights, groups, totals, limit)
        if released <= 0:
            break
        under = [
            sector
            for sector, total in totals.items()
            if total < limit - _CAP_TOLERANCE
        ]
        if not under:
            # 无板块可接收时，按逆波动率补给全部非零持仓并结束。
            pool = {
                symbol: inverse[symbol]
                for symbol, weight in weights.items()
                if abs(weight) > 0
            }
            total = sum(pool.values())
            if total <= 0:
                break
            _add_exposure(weights, pool, released, total)
            break
        _refill_sectors(weights, groups, under, inverse, released)
    return weights


def _carry_before(
    carry: pd.DataFrame | None, var: str, date: pd.Timestamp
) -> pd.DataFrame:
    """截到结算日前。无历史也要注入空表，清除上一品种的展期信号。"""
    if carry is None:
        return pd.DataFrame()
    if carry.empty:
        return carry
    if "date" not in carry:
        raise ValueError(f"{var} 展期数据缺少 date 列")
    return carry.loc[carry["date"] < date]


def _daily_directions(
    strat: StrategyBase,
    history: dict[str, pd.DataFrame],
    date: pd.Timestamp,
    carry_map: dict[str, pd.DataFrame] | None,
    legs: dict[str, StrategyBase],
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """每日先更新全市场，再按品种依次调用主策略和启用的归因策略。"""
    directions: dict[str, float] = {}
    scores: dict[str, dict[str, float]] = {}
    signs = {"long": 1.0, "short": -1.0}
    if hasattr(strat, "set_universe"):
        strat.set_universe(history)
    for var, bars in history.items():
        if len(bars) < 2:
            directions[var] = 0.0
            continue
        if hasattr(strat, "set_active_var"):
            strat.set_active_var(var)
        if carry_map is not None and hasattr(strat, "inject_carry"):
            strat.inject_carry(_carry_before(carry_map.get(var), var, date))
        # 策略失败须向上传递，不能转为空仓信号。
        directions[var] = signs.get(strat.on_bar(bars).direction, 0.0)
        if legs:
            scores[var] = {}
            for name, leg in legs.items():
                if hasattr(leg, "set_active_var"):
                    leg.set_active_var(var)
                scores[var][name] = signs.get(leg.on_bar(bars).direction, 0.0)
    return directions, scores


def _target_weights(
    directions: dict[str, float],
    method: str,
    vols: dict[str, float],
    budget: float,
    roi: dict[str, pd.Series],
    date: pd.Timestamp,
) -> dict[str, float]:
    """用前一交易日的波动率和结算日前的收益生成风控前目标。"""
    if method == "decorr_vol_parity":
        return _decorr_vol_parity_weights(
            directions, vols, budget, roi, before=date
        )
    if method == "volparity_capped":
        return _vol_parity_capped_weights(
            directions, vols, budget, min_vol=0.05, cap=0.25
        )
    return _make_weights(directions, method, vols, budget, min_vol=0.05)


def _factor_budgets(
    method: str, vols: dict[str, float], budget: float, n_vars: int
) -> dict[str, float]:
    """因子在全品种上分配预算，不使用组合的方向筛选或风控缩放。"""
    if method in ("vol_parity", "decorr_vol_parity", "volparity_capped"):
        inverse = {var: 1.0 / max(value, 0.05) for var, value in vols.items()}
        total = sum(inverse.values())
        return {var: budget * (value / total) for var, value in inverse.items()}
    return {var: budget / n_vars for var in vols}


def _settlement_return(
    returns: pd.Series, roll_mask: pd.Series | None, date: pd.Timestamp
) -> float:
    """只在当日结算中排除缺价和换月，保留策略与波动率的原始序列。"""
    value = returns.get(date)
    if value is None or not np.isfinite(value):
        return 0.0
    if roll_mask is not None and roll_mask.get(date, False):
        return 0.0
    return value


class _WindowLedger:
    """单窗的净值和逐日明细。每个窗口独立从单位净值开始。"""

    def __init__(
        self,
        varieties: Iterable[str],
        legs: Iterable[str],
        gross_mode: bool,
        benchmark_weight: float,
    ) -> None:
        """仅在风控需要时维护风控前目标对应的毛净值。"""
        self.nav = 1.0
        self.bench_nav = 1.0
        self.benchmark_weight = benchmark_weight
        self.gross_nav = 1.0 if gross_mode else None
        self.factor_nav = dict.fromkeys(legs, 1.0)
        self.contributions: dict[str, list[float]] = {v: [] for v in varieties}
        self.weights: dict[str, list[float]] = {
            v: [] for v in self.contributions
        }
        self.nav_series: list[dict] = []
        self.bench_series: list[dict] = []
        self.returns: list[float] = []
        self.turnover: list[dict] = []
        self.costs: list[dict] = []
        self.margins: list[dict] = []
        self.factor_log: list[dict] = []

    def settle(
        self,
        date: pd.Timestamp,
        returns: dict[str, float],
        *,
        executed: dict[str, float],
        target: dict[str, float],
        scores: dict[str, dict[str, float]],
        factor_budgets: dict[str, float] | None,
        cost: float,
        turnover: float,
        margin: float,
    ) -> None:
        """按品种累加当日收益，按账户分别复利。只有实际账户扣交易费。"""
        portfolio_return = gross_return = benchmark_return = 0.0
        factor_returns = dict.fromkeys(self.factor_nav, 0.0)
        for var, value in returns.items():
            benchmark_return += self.benchmark_weight * value
            if factor_budgets is not None and var in scores:
                for name, direction in scores[var].items():
                    factor_returns[name] += (
                        direction * factor_budgets[var] * value
                    )
            weight = executed.get(var, 0.0)
            contribution = weight * value
            portfolio_return += contribution
            if self.gross_nav is not None:
                gross_return += target.get(var, 0.0) * value
            self.contributions[var].append(contribution)
            self.weights[var].append(weight)

        self.nav = self.nav * (1 + portfolio_return) * (1 - cost)
        if self.gross_nav is not None:
            self.gross_nav *= 1 + gross_return
        self.bench_nav *= 1 + benchmark_return
        self.nav_series.append({"date": date, "nav": self.nav})
        self.bench_series.append({"date": date, "nav": self.bench_nav})
        self.returns.append(portfolio_return)
        self.turnover.append({"date": date, "turnover": turnover})
        self.costs.append({"date": date, "cost": cost})
        self.margins.append({"date": date, "margin": margin})
        if factor_budgets is not None:
            for name, daily_return in factor_returns.items():
                self.factor_nav[name] *= 1 + daily_return
            self.factor_log.append(
                {"date": date, "nav": self.nav, **self.factor_nav}
            )

    def result(self) -> dict:
        """按分窗拼接和绩效统计共用的字段返回本窗记录。"""
        return {
            "nav_series": self.nav_series,
            "bench_series": self.bench_series,
            "port_ret_series": self.returns,
            "turnover_series": self.turnover,
            "cost_series": self.costs,
            "margin_series": self.margins,
            "attribution": self.contributions,
            "weights_log": self.weights,
            "factor_attr_log": self.factor_log,
            "nav_final": self.nav,
        }


def _run_date_loop(
    data: dict[str, pd.DataFrame],
    roi: dict[str, pd.Series],
    vol: dict[str, pd.Series],
    dates: list,
    strat: StrategyBase,
    class_name: str,
    need_carry: bool,
    carry_map: dict[str, pd.DataFrame],
    margin_ratios: dict[str, float],
    risk_cfg: dict,
    commission: float,
    slippage: float,
    weight_method: str,
    rebalance_days: int,
    attribution: bool,
    n_vars: int,
    roll_masks: dict[str, pd.Series | None] | None = None,
) -> dict:
    """对一个测试窗口按交易日生成信号、调仓和结算。

    dates 首日只作价格基点，历史行情仍包含训练期。每窗独立建仓，
    重置风控、持仓和净值。保留 class_name 参数供原有调用方使用。
    返回逐日账户、基准、交易明细、品种贡献和可选的因子净值。
    """
    risk = FuturesRiskManager(risk_cfg)
    budget = risk.max_leverage or 1.0
    gross_mode = risk.enabled and risk.vol_nav_source == "gross"
    legs = getattr(strat, "factor_legs", {}) if attribution else {}
    ledger = _WindowLedger(
        data,
        legs,
        gross_mode,
        benchmark_weight=budget / n_vars if data else 0.0,
    )
    history: dict[str, pd.DataFrame] = {}
    executed: dict[str, float] = {}
    target: dict[str, float] = {}
    factor_budgets = None
    masks = roll_masks or {}

    for index in range(1, len(dates)):
        date = dates[index]
        for var, frame in data.items():
            history[var] = frame[frame["date"] < date]
        directions, scores = _daily_directions(
            strat, history, date, carry_map if need_carry else None, legs
        )

        # 持仓和因子预算仅在调仓日更新，策略和因子方向每天更新。
        if (index - 1) % rebalance_days == 0:
            previous = dates[index - 1]
            vols: dict[str, float] = {}
            for var in data:
                value = vol[var].get(previous)
                vols[var] = value if value and np.isfinite(value) else 0.0
            target = _target_weights(
                directions, weight_method, vols, budget, roi, date
            )
            if attribution:
                factor_budgets = _factor_budgets(
                    weight_method, vols, budget, n_vars
                )
            prior = executed
            executed, margin = risk.apply(
                target,
                margin_ratios,
                nav_t=ledger.nav,
                gross_nav_t=ledger.gross_nav,
            )
            # 旧仓和新仓的并集包含退出品种。换手率只计单边成交比例的一半。
            cost = futures_trade_cost(prior, executed, commission, slippage)
            turnover = (
                sum(
                    abs(executed.get(var, 0.0) - prior.get(var, 0.0))
                    for var in set(prior) | set(executed)
                )
                / 2.0
            )
        else:
            margin = margin_used(executed, margin_ratios)
            cost = turnover = 0.0

        returns = {
            var: _settlement_return(roi[var], masks.get(var), date)
            for var in data
        }
        ledger.settle(
            date,
            returns,
            executed=executed,
            target=target,
            scores=scores,
            factor_budgets=factor_budgets,
            cost=cost,
            turnover=turnover,
            margin=margin,
        )
    return ledger.result()


def _splice_nav(seg_results: list[dict]) -> dict:
    """把各 test 段结果拼接成全样本外序列（每段 NAV 起点=上一段终值）。

    每段净值从 1.0 起算。组合、基准和各归因分量分别乘以自身上一段的累计终值。
    保留各段原始净值供分窗摘要使用。逐品种贡献、权重、换手、成本及保证金逐段追加。
    返回与单段 `_run_date_loop` 同构的聚合结构。
    """
    out: dict = {
        "nav_series": [], "bench_series": [], "port_ret_series": [],
        "turnover_series": [], "cost_series": [], "margin_series": [],
        "attribution": None, "weights_log": None, "factor_attr_log": [],
        "nav_final": 1.0,
    }
    attribution: dict[str, list[float]] | None = None
    weights_log: dict[str, list[float]] = {}
    for seg in seg_results:
        # 2026-10-14 修正过基准误乘策略累计净值的问题，会扭曲基准年化和超额。
        # 每个净值列使用自己的上段终值，保留段内原值供分窗摘要使用。
        for key in ("nav_series", "bench_series", "factor_attr_log"):
            combined = out[key]
            previous = combined[-1] if combined else {}
            for row in seg[key]:
                scaled = row.copy()
                for name in row.keys() - {"date"}:
                    scaled[name] *= previous.get(name, 1.0)
                combined.append(scaled)
        for key in (
            "port_ret_series", "turnover_series", "cost_series", "margin_series"
        ):
            out[key].extend(seg[key])
        if attribution is None:
            attribution = {var: list(v) for var, v in seg["attribution"].items()}
            weights_log = {var: list(v) for var, v in seg["weights_log"].items()}
        else:
            for var, lst in seg["attribution"].items():
                attribution[var].extend(lst)
            for var, lst in seg["weights_log"].items():
                weights_log[var].extend(lst)
    out["attribution"] = attribution or {}
    out["weights_log"] = weights_log or {}
    navs = out["nav_series"]
    out["nav_final"] = navs[-1]["nav"] if navs else 1.0
    return out


def _per_window_summary(seg_results: list[dict]) -> list[dict]:
    """分窗模式下每测试段的摘要行（第一步绝对绩效基准用）。

    每段：起止日期 / 天数 / 段内策略终值 / 段内基准终值（各自从 1.0 起，段内独立）。
    日期取自 nav_series——attribution 关闭时 factor_attr_log 为空，此前 start/end
    会是 None；归因开启时两者同日期轴，取值不变（向后兼容 health 卡消费）。
    """
    out = []
    for seg in seg_results:
        navs = seg["nav_series"]
        bench = seg["bench_series"]
        out.append({
            "start": navs[0]["date"] if navs else None,
            "end": navs[-1]["date"] if navs else None,
            "n_days": len(navs),
            "nav_final": seg["nav_final"],
            "bench_final": bench[-1]["nav"] if bench else 1.0,
            "factor_attr_log": seg["factor_attr_log"],
        })
    return out


@dataclass
class _FuturesHistory:
    """行情来源在起点过滤前记录，只有过滤后仍有数据的品种参与交易。"""

    frames: dict[str, pd.DataFrame] = field(default_factory=dict)
    roll_masks: dict[str, pd.Series | None] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)


def _built_history(
    history: _FuturesHistory, var: str, read_only: bool
) -> pd.DataFrame | None:
    """归一化自建行情并按原始交易日期保存换月标记。"""
    try:
        frame = build_contract_series(var, read_only=read_only)
    except fetcher.DataFetchError:
        _LOGGER.warning("品种 %s 自建序列取数失败，跳过该品种", var)
        return None
    if frame is None or frame.empty:
        return None

    frame = normalize_built_frame(frame)
    history.sources[var] = "built" if "adj_close" in frame else "X0-fallback"
    if "is_roll" in frame:
        if "date" not in frame:
            frame["date"] = pd.to_datetime(frame.index)
        history.roll_masks[var] = pd.Series(
            frame["is_roll"].fillna(False).astype(bool).to_numpy(),
            index=pd.to_datetime(frame["date"]),
        )
    return frame


def _x0_history(
    history: _FuturesHistory, var: str, read_only: bool
) -> pd.DataFrame | None:
    """读取 X0。只允许辅助换月标记缺少缓存，主行情的严格缺失向上传递。"""
    history.sources[var] = "X0"
    try:
        frame = get_futures_main_continuous(
            var, contract="X0", read_only=read_only
        )
    except fetcher.DataFetchError:
        _LOGGER.warning("品种 %s 主连取数失败，跳过该品种", var)
        return None
    if frame is None or frame.empty:
        return None

    # 两个来源的交易日可能不同，不能按行号对齐。
    try:
        auxiliary = build_contract_series(var, read_only=True)
    except (snapshot.StrictCacheMiss, fetcher.DataFetchError):
        _LOGGER.warning("品种 %s 缺少辅助换月数据，X0 收益不剔除换月日", var)
        history.roll_masks[var] = None
        return frame
    if auxiliary is not None and not auxiliary.empty and "is_roll" in auxiliary:
        dates = pd.to_datetime(auxiliary["date"])
        rolls = set(dates[auxiliary["is_roll"].fillna(False)])
        x0_dates = pd.to_datetime(frame["date"])
        history.roll_masks[var] = pd.Series(
            x0_dates.isin(rolls).to_numpy(), index=x0_dates
        )
    return frame


def _load_history(
    varieties: list[str],
    contract: str,
    start: str | pd.Timestamp | None,
    read_only: bool,
) -> _FuturesHistory:
    """先识别实际行情来源，再按配置起点筛选参与回测的品种。"""
    history = _FuturesHistory()
    load = _built_history if contract == "built" else _x0_history
    for var in varieties:
        frame = load(history, var, read_only)
        if frame is None:
            continue
        if start is not None:
            frame = frame[pd.to_datetime(frame["date"]) >= pd.Timestamp(start)]
        if not frame.empty:
            history.frames[var] = frame
    if not history.frames:
        raise RuntimeError(
            "无可用期货数据（品种主连拉取失败）。修复：运行 "
            "python scripts/prewarm_cache.py --futures 预热期货缓存；"
            "并核对 config futures.symbols 品种代码是否有效"
            f"（当前: {','.join(varieties)}）"
        )

    fallback = [
        var
        for var, source in history.sources.items()
        if source == "X0-fallback"
    ]
    if fallback:
        print(
            f"[WARN] futures.contract=built 但 {len(fallback)} 个品种自建换月"
            "无数据、已回退 X0 原始主连（含换月跳空、无换月掩码剔除）: "
            f"{','.join(fallback)}",
            flush=True,
        )
    return history


def _margin_ratios(
    varieties: Iterable[str], futures: dict, read_only: bool
) -> dict[str, float]:
    """将规则百分数换成小数，仅缺少有效规则的品种使用配置默认值。"""
    try:
        rules = get_futures_rules(read_only=read_only)
    except (snapshot.StrictCacheMiss, fetcher.DataFetchError):
        rules = {}
    default_margin = float(futures.get("margin", 0.1))
    ratios: dict[str, float] = {}
    missing = []
    for var in varieties:
        ratio = rules.get(var, {}).get("margin_ratio")
        valid_ratio = (
            isinstance(ratio, (float, int, np.floating, np.integer))
            and not isinstance(ratio, bool)
            and np.isfinite(ratio)
            and ratio > 0
        )
        if valid_ratio:
            ratios[var] = ratio / 100.0
        else:
            missing.append(var)
            ratios[var] = default_margin
    if missing:
        _LOGGER.warning(
            "品种 %s 缺少可用交易规则，使用默认保证金比例 %s",
            ",".join(missing),
            default_margin,
        )
    return ratios


def _trading_dates(frames: Iterable[pd.DataFrame]) -> list[pd.Timestamp]:
    """按升序合并所有品种的交易日，保留只有部分品种交易的日期。"""
    calendars = (
        pd.Series(pd.to_datetime(frame["date"]).unique()) for frame in frames
    )
    dates = next(calendars)
    for calendar in calendars:
        dates = pd.concat([dates, calendar]).drop_duplicates()
    return sorted(dates.tolist())


def _test_windows(
    dates: list[pd.Timestamp], lengths: tuple[int, int, int]
) -> Iterable[list[pd.Timestamp]]:
    """相邻测试窗可以共用价格基点，同一笔收益只结算一次。"""
    train, test, step = lengths
    windows = _segment_dates(dates, train, test, step)
    if not windows:
        raise RuntimeError(
            f"分窗切片为空：train={train} test={test} 超过数据长度 {len(dates)}"
        )
    for index, (_, test_dates) in enumerate(windows):
        # 旧窗最多结算到新窗的基点日。末窗没有后继，保留全部日期。
        if index + 1 < len(windows) and step + 1 < len(test_dates):
            test_dates = test_dates[: step + 1]
        yield test_dates


def _factor_statistics(
    log: list[dict], benchmark: list[dict], verbose: bool
) -> dict[str, dict]:
    """按因子名统计拼接净值，兼容缺少预设因子和额外自定义因子。"""
    frame = pd.DataFrame(log)
    stats: dict[str, dict] = {"tsmom": {}, "carry": {}, "reversal": {}}
    for name in frame.columns:
        if name in ("date", "nav"):
            continue
        if not np.isfinite(frame[name]).all():
            raise ValueError(f"归因序列 {name} 含缺失或非有限净值")
        series = frame[["date", name]].rename(columns={name: "nav"})
        stats[name] = _stats(series, benchmark, False)
    if verbose:
        print("\n" + "=" * 50)
        print(
            "  逐因子归因（TSMOM-only / Carry-only / Reversal-only，"
            "相对无方向全多基准）"
        )
        print("=" * 50)
        for name in ("TSMOM", "Carry", "Reversal"):
            row = stats[name.lower()]
            print(
                f"  {name:<6} 年化={row.get('ann_return', '-'):>10}  "
                f"夏普={row.get('sharpe', '-'):>8}  "
                f"累计={row.get('total_return', '-'):>10}"
                f"  超额/年={row.get('excess_annual', '-'):>10}"
            )
    return stats


def _contribution_statistics(
    varieties: Iterable[str],
    contributions: dict[str, list[float]],
    verbose: bool,
) -> tuple[dict[str, float], dict[str, float]]:
    """汇总逐品种的算术贡献和年化波动，按输入品种顺序展示。"""
    totals: dict[str, float] = {}
    volatility: dict[str, float] = {}
    for var in varieties:
        values: np.ndarray = np.asarray(contributions[var], dtype=float)
        totals[var] = float(np.nansum(values))
        volatility[var] = (
            float(np.nanstd(values)) * np.sqrt(252) if len(values) > 1 else 0.0
        )
    if verbose:
        print("\n" + "=" * 50)
        print("  逐品种贡献归因")
        print("=" * 50)
        print(f"  {'品种':<6}{'阶段贡献':>12}{'年化波动':>12}")
        for var in totals:
            print(f"  {var:<6}{totals[var]:>12.2%}{volatility[var]:>12.2%}")
    return totals, volatility


def _portfolio_result(
    merged: dict,
    segments: list[dict],
    history: _FuturesHistory,
    roi: dict[str, pd.Series],
    attribution: bool,
    verbose: bool,
) -> dict:
    """以拼接后的净值计算全期指标，另从原始窗口读取局部统计。"""
    per_window = _per_window_summary(segments)
    nav = pd.DataFrame(merged["nav_series"])
    if nav.empty:
        return {
            "nav_df": nav,
            "stats": {},
            "attribution": {},
            "weights_log": {},
        }

    benchmark = merged["bench_series"]
    weights = merged["weights_log"]
    stats = _stats(nav, benchmark, verbose)
    stats.update(_extreme_day_stats(merged, roi, roll_masks=history.roll_masks))
    stats.update(_portfolio_holds(weights, segments))
    if verbose:
        print(
            f"  极端日: {stats['extreme_days']} 天 / "
            f"{stats['extreme_day_ratio']:.1%}"
            f"  剔除后扣费前年化 {stats['ann_return_ex_extreme']:+.2%}"
        )
        print(
            f"  窗内持仓平均 {stats['avg_hold_days']:.1f} 天，"
            f"最长 {stats['max_hold_days']} 天，共 {stats['n_runs']} 段"
        )
        print(
            f"  拼接后同向平均 {stats['avg_direction_days']:.1f} 天，"
            f"最长 {stats['max_direction_days']} 天，"
            f"共 {stats['n_direction_runs']} 段"
        )

    totals, volatility = _contribution_statistics(
        history.frames, merged["attribution"], verbose
    )
    factor_stats = None
    factor_log = merged["factor_attr_log"]
    if attribution and factor_log:
        factor_stats = _factor_statistics(factor_log, benchmark, verbose)
    return {
        "nav_df": nav,
        "stats": stats,
        "attribution": totals,
        "attr_vol": volatility,
        "weights_log": weights,
        "turnover_series": pd.DataFrame(merged["turnover_series"]),
        "cost_series": pd.DataFrame(merged["cost_series"]),
        "margin_series": pd.DataFrame(merged["margin_series"]),
        "factor_stats": factor_stats,
        "per_window": per_window,
        "contract_source": history.sources,
    }


def run_futures_portfolio(
    cfg: dict,
    strat_name: str,
    contract: str | None = None,
    weight_method: str = "vol_parity",
    window: int = 60,
    verbose: bool = True,
    rebalance_days: int | None = None,
    attribution: bool = False,
    train_days: int | None = None,
    test_days: int | None = None,
    step_days: int | None = None,
    read_only: bool = False,
) -> dict:
    """运行多品种期货组合回测，用同一套结算逻辑处理全样本和独立测试窗。

    Args:
        cfg: 含 futures 和 strategies 的配置。
        strat_name: 在 strategies 中注册的策略名。
        contract: 显式行情来源，优先于 futures.contract，缺省为 X0。
        weight_method: 等权或波动率平价系列的权重分配方法。
        window: 估算品种波动率的交易日数。
        verbose: 打印绩效和归因摘要。关闭后仍报告取数降级。
        rebalance_days: 调仓间隔，缺省读 futures.rebalance_days，最少一天。
            非调仓日沿用执行权重，不收交易费。
        attribution: 是否为 factor_legs 计算不扣交易费的虚拟净值。
            每日汇总各品种的方向、预算与收益，换月品种当天贡献为零。
        train_days: 分窗预热天数，须与 test_days 一起提供。只预热，不拟合。
        test_days: 每窗测试天数，首日只作价格基点。
        step_days: 窗口步长，缺省等于测试天数。三项均省略时跑全样本。
            分窗时各项天数须为正整数。重叠收益由新窗结算。
        read_only: 只读行情、展期和规则缓存，数据截至缓存末日。
            复核时开启，避免刷新过期的展期缓存。

    Returns:
        逐日净值、执行权重、费用、换手、保证金、行情来源和统计结果。
        per_window 保留独立窗口的局部净值，全样本模式下为空列表。
        stats 按独立窗口统计持仓天数，另按拼接序列统计同向天数。
        ann_return_ex_extreme 使用实际持仓的扣费前收益，换月品种
        当日不参与极端日判定。
        factor_stats 按因子名保存全期统计，缺少的预设因子保留空字典。
        未开启因子归因时 factor_stats 为 None，逐品种贡献仍会计算。
        无结算日时仅返回空的 nav_df、stats、attribution 和 weights_log。

    Raises:
        ValueError: 分窗参数、行情日期或因子净值无效。
        RuntimeError: 无可用品种或无法组成完整窗口。
        snapshot.StrictCacheMiss: 必需的行情或展期缓存缺失。
    """
    lengths = windowing.optional_days(train_days, test_days, step_days)
    futures = cfg.get("futures", {})
    contract = resolve_contract(cfg, contract)
    symbols = futures.get("symbols", ["RB0", "AU0"])
    continuous = [
        symbol if symbol.endswith("0") else f"{symbol}0" for symbol in symbols
    ]
    varieties = [symbol[:-1] for symbol in continuous]
    if rebalance_days is None:
        rebalance_days = int(futures.get("rebalance_days", 1))
    interval = max(1, int(rebalance_days))

    history = _load_history(
        varieties, contract, futures.get("start"), read_only
    )
    data = history.frames
    strategy_cfg = cfg["strategies"][strat_name]
    strategy, class_name = build_strategy(strategy_cfg)
    need_carry = _need_carry(class_name)
    carry_map = {}
    if need_carry:
        carry_map = {
            var: get_roll_yield_series(var, read_only=read_only)
            for var in varieties
            if var in data
        }

    margins = _margin_ratios(data, futures, read_only)
    risk = futures.get("risk") or {}
    cost = futures.get("cost") or {}
    commission = float(cost.get("commission", 0.0))
    slippage = float(cost.get("slippage", 0.0))
    dates = _trading_dates(data.values())
    roi = {var: _roi_series(frame) for var, frame in data.items()}
    vol = {var: _realized_vol(series, window) for var, series in roi.items()}

    def run_window(instance: StrategyBase, days: list[pd.Timestamp]) -> dict:
        """复用只读行情和配置，每次调用独立创建风控与账本。"""
        return _run_date_loop(
            data,
            roi,
            vol,
            days,
            instance,
            class_name,
            need_carry,
            carry_map,
            margins,
            risk,
            commission,
            slippage,
            weight_method,
            interval,
            attribution,
            len(data),
            history.roll_masks,
        )

    segments = []
    if lengths is None:
        merged = run_window(strategy, dates)
    else:
        for days in _test_windows(dates, lengths):
            # 策略可能记录入场日期或持有天数，不能跨窗复用实例。
            instance, _ = build_strategy(strategy_cfg)
            segments.append(run_window(instance, days))
        merged = _splice_nav(segments)
    return _portfolio_result(
        merged, segments, history, roi, attribution, verbose
    )


def output_paths(out_dir: Path, strategy: str) -> dict[str, Path]:
    """main() 产物路径（审计 #18 修复）：文件名带策略名。

    此前固定名 futures_walk_forward_nav.csv 等——futures_pipeline 三策略串行
    执行时前两个策略的产物被最后一个静默覆盖。带策略名后多策略互不覆盖、
    可横向对比（pipeline 透传 --out-dir 到 run-tag 子目录）。
    """
    return {
        "nav": out_dir / f"futures_walk_forward_{strategy}_nav.csv",
        "turnover": out_dir / f"futures_walk_forward_{strategy}_turnover.csv",
        "cost": out_dir / f"futures_walk_forward_{strategy}_cost.csv",
        "margin": out_dir / f"futures_walk_forward_{strategy}_margin.csv",
    }


def main() -> None:
    """解析命令行参数并写入期货回测结果。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--strategy", default="tsmom_cta")
    parser.add_argument("--contract", default=None,
                        help="主连口径 X0/built；默认读 config futures.contract（缺省 X0）")
    parser.add_argument("--rebalance-days", type=int, default=None,
                        help="组合再平衡频率（1=每日，21≈月频）；默认用 config futures.rebalance_days")
    parser.add_argument("--attribution", action="store_true",
                        help="逐因子归因（TSMOM-only/Carry-only 各自虚拟净值，逐日簿记翻倍）")
    parser.add_argument("--weight-method", default="vol_parity",
                        choices=["vol_parity", "equal", "decorr_vol_parity", "volparity_capped"])
    # 等权或波动率平价
    parser.add_argument("--train-days", type=int, default=None,
                        help="样本外分窗：训练段长度（天）。与 --test-days 同给才启用分窗")
    parser.add_argument("--test-days", type=int, default=None,
                        help="样本外分窗：测试段长度（天）")
    parser.add_argument("--step-days", type=int, default=None,
                        help="样本外分窗：步进（默认=test-days，无重叠滑窗）")
    parser.add_argument("--out-dir", default="reports",
                        help="产物根目录（默认 reports/；pipeline 透传 run-tag 子目录）")
    args = parser.parse_args()
    windowing.check_cli(parser, args)
    cfg = load_config(args.config)
    # 若 futures.risk 未配 max_leverage，用 1.0 预算兜底
    result = run_futures_portfolio(cfg, args.strategy, contract=args.contract,
                                   weight_method=args.weight_method,
                                   rebalance_days=args.rebalance_days,
                                   attribution=args.attribution,
                                   train_days=args.train_days,
                                   test_days=args.test_days,
                                   step_days=args.step_days)
    if result["nav_df"].empty:
        print("回测无结果（可能无数据）")
        return

    # 保存 NAV 归因（#18：文件名带策略名，多策略串行互不覆盖）
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = output_paths(out_dir, args.strategy)
    result["nav_df"].to_csv(paths["nav"], index=False)

    # 换手/成本/保证金时序落盘（若非空）
    for name, key in (("turnover", "turnover_series"), ("cost", "cost_series"),
                      ("margin", "margin_series")):
        dfx = result.get(key)
        if dfx is not None and not dfx.empty:
            dfx.to_csv(paths[name], index=False)
    print(f"\nNAV 已保存: {paths['nav']}")


if __name__ == "__main__":
    main()
