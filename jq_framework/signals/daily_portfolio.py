"""
每日选股信号（多因子 A 路径）。

作用：跑最新因子打分，输出今日目标持仓清单（新增/剔除/保留）。
与组合回测共用 factors/composite.py 的因子和选股逻辑，保证一致。

合成方式（--weighting 覆盖 / config walk_forward.weighting）：
  static/ic: composite_score 线性合成（原路径）。
  ml:        加载持久化 LightGBM artifact（signals/ml_model_store，路线 b）做非线性合成。
             fail-loud：无 artifact / 因子装配契约不符 / 陈旧超线（ml_serving.max_age_days）
             直接退出进程——旧模型静默打分比没有信号更危险。
  两分支的因子装配统一走 build_production_factors（镜像 walk_forward L666-722：
  行业中性化 + 基本面注入按 config 生效，修复审计#5 信号侧装配断层）。

用法：
  python -m signals.daily_portfolio --config config.yaml               # 按 config weighting
  python -m signals.daily_portfolio --weighting ml                     # 强制 ML 分支
  python -m signals.daily_portfolio --holdings 000009,000021
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

from jq_framework.data.fetchers.fetcher import get_index_constituents, get_batch_daily
from jq_framework.factors.composite import composite_score, select_portfolio
from jq_framework.factors.composite_ml import composite_score_ml
from jq_framework.backtest.limits import is_tradeable, close_limit_up
from jq_framework.backtest.execution import vol_relative_weights
from jq_framework.risk.manager import RiskManager
from jq_framework.signals.ml_model_store import (
    resolve_serving_universe, build_production_factors, load_model_artifact,
    serving_train_start,
)


def load_config(path: str | None = None, market: str | None = None) -> dict:
    """加载配置。path=None 时走发现链（private/configs → configs → config.yaml）。"""
    from jq_framework.config.loader import load_config as _framework_load
    return _framework_load(path, market)


def _risk_manager(cfg: dict) -> RiskManager:
    """Build the same stock risk manager used by the backtest execution path."""
    r = cfg.get("multifactor", {}).get("risk", {}) or {}
    return RiskManager(
        stop_loss=r.get("stop_loss", 0.10),
        take_profit=r.get("take_profit", 0.30),
        target_vol=r.get("target_vol", 0.15),
        lookback=int(r.get("lookback", 20) or 20),
        max_leverage=float(r.get("max_leverage", 1.5) or 1.5),
        stop_loss_mode=r.get("stop_loss_mode", "fixed"),
        stop_vol_k=float(r.get("stop_vol_k", 1.0) or 1.0),
        stop_vol_min_days=int(r.get("stop_vol_min_days", 10) or 10),
        trail_pct=r.get("trail_pct"),
        trail_activate=r.get("trail_activate"),
        sl_trail_pct=r.get("sl_trail_pct"),
        sl_trail_activate=r.get("sl_trail_activate"),
    )


def _position_status(symbol: str, df: pd.DataFrame, position: dict | None,
                    risk: RiskManager) -> dict:
    """Return an end-of-day, execution-aware status for one existing position.

    The signal is generated after the close, while the backtest checks stops at
    the next open.  A triggered status therefore means "review at next open";
    it never claims that a sell has already executed.

    P1-5：风险 API 是严格 ``< date``（决策发生在 date 开盘）。回测在 T+1 开盘
    检查止损 → vol/peak 含到 T 收盘；这里传 T+1（下一日历日）把 as-of 行纳入。
    复审 B-P2-1：``_hold_days`` 例外地用 ``<= date``（含执行日当行）——回测 df
    含 T+1 行而信号 df 止于 T，直接传 T+1 仍少算一天。补一行合成 T+1 行对齐
    天数；vol/peak 严格 ``< date`` 不受该行影响，无前视引入。
    """
    last = df.iloc[-1] if df is not None and not df.empty else None
    out = {"symbol": symbol, "status": "cannot_compute", "action": "hold",
           "as_of": str(last["date"]) if last is not None else None,
           "entry_price": None, "entry_date": None, "last_close": None,
           "pnl": None, "reason": None, "stop_threshold": None,
           "take_profit": risk.take_profit, "data_status": "ok" if last is not None else "missing"}
    if last is None:
        return out
    out["last_close"] = float(last["close"])
    pos = position or {}
    entry = pos.get("entry_price")
    entry_date = pos.get("entry_date")
    if entry is None or float(entry) <= 0:
        out["data_status"] = "missing_entry_price"
        return out
    entry = float(entry)
    out["entry_price"] = entry
    out["entry_date"] = str(entry_date) if entry_date is not None else None
    out["pnl"] = out["last_close"] / entry - 1.0
    review_date = pd.Timestamp(last["date"]) + pd.Timedelta(days=1)
    # 合成 T+1 行（close=T 收盘，仅满足 _hold_days 的 <= 计数）：与引擎含执行日
    # 行的 df 同口径。open 用 T 收盘近似（与 _decide_exit 的 open_price 传参一致）。
    df_exec = pd.concat(
        [df, pd.DataFrame([{"date": review_date, "open": float(last["close"]),
                            "close": float(last["close"])}])],
        ignore_index=True)
    try:
        vol = risk._rolling_vol(df_exec, review_date) if risk.stop_loss_mode == "vol" else None
        hold_days = risk._hold_days(df_exec, review_date, entry_date) if risk.stop_loss_mode == "vol" else 1
        out["stop_threshold"] = risk._stop_threshold(vol, hold_days)
        reason = risk._decide_exit(df_exec, review_date, out["last_close"], entry, entry_date)
    except Exception as exc:
        out["data_status"] = f"calculation_error:{exc}"
        return out
    out["reason"] = reason
    out["status"] = "triggered" if reason else "monitor"
    out["action"] = "review_next_open" if reason else "hold"
    return out


def _signal_weights(target: list[str], price_dfs: dict[str, pd.DataFrame],
                    risk: RiskManager, as_of) -> dict[str, float]:
    """Match backtest's relative individual-vol weighting, normalized to 1.0.

    This intentionally does not apply portfolio target-vol, market timing, or
    minute filters.  Those are reported as uncomputed by the caller.  The
    signal is generated after T close, so the next-open execution weight may
    use T's close return; pass the next calendar day to the strict ``< date``
    RiskManager API to include the as-of row without using any future row.
    """
    if not target:
        return {}
    weight_date = pd.Timestamp(as_of) + pd.Timedelta(days=1)
    # P1-10：公式收进 execution.vol_relative_weights（与两回测引擎共享唯一实现）。
    # 信号侧异常政策显式声明：单票失败退化为等权乘数 1.0（日报不因单票缺口拒出）。
    return vol_relative_weights(target, weight_date, price_dfs, risk,
                                fallback_on_error=1.0)


def run_daily_portfolio(cfg: dict, prev_holdings: list[str] | None = None,
                        verbose: bool = True, weighting: str | None = None,
                        read_only: bool = False,
                        positions: dict[str, dict] | None = None,
                        as_of: str | pd.Timestamp | None = None,
                        data_start: str | pd.Timestamp | None = None,
                        factor_weights: dict[str, float] | None = None,
                        price_dfs: dict[str, pd.DataFrame] | None = None) -> dict:
    """
    计算今日目标持仓。

    prev_holdings: 当前持仓（用于换手控制和"新增/剔除"对比）。无则视为新建仓。
    positions: 可选的当前持仓状态，形如
        {"000001": {"entry_price": 10.0, "entry_date": "2026-01-02"}}。
        提供后会按回测 RiskManager 输出已持仓的止损/止盈状态；缺少入场价时
        明确标记 cannot_compute，不会猜测。
    weighting: 合成方式覆盖（None=用 config walk_forward.weighting）。
    read_only: True=数据获取走 cache-only（缺数据直接失败，不拉网不写盘）——
        烟测/复现用；日常运行缺省 False（增量更新缓存）。
    as_of: 可选历史回放截止日。传入后所有行情先截断到 ``date <= as_of``，
        使信号只使用当日收盘前可见的数据；缺省使用各标的缓存最新日期。
    data_start: 可选行情缓存起点。生产缺省使用 ``ml_serving.train_start``；
        历史对账应显式传入与回测窗口相同的 fetch 起点，避免不同缓存键造成缺票。
    factor_weights: 可选的已训练因子权重覆盖，仅供历史对账复现某个回测窗口；
        缺省使用配置权重，不改变生产信号路径。
    返回: {target, score, new, removed, kept, ref_prices, weighting, universe,
           model_meta?, stale_days?, limit_up, position_status, weights,
           executable_weights, tradability, weight_status}
        ref_prices: {symbol: {date, close, open}} 最新交易日参考价。close 作"建议买入
            参考价"（实盘入场价=T+1 开盘价，信号产生时 T 日收盘尚无次日 open，故以 T 日
            收盘近似）；open 一并带出供后续"已持仓止盈止损基准"扩展用，当前报告未展示。
        limit_up: T 日已涨停的 symbol 集合（次日开盘大概率买不进，报告标注）。
    """
    mf = cfg["multifactor"]
    universe = resolve_serving_universe(cfg)  # ml_serving.universe 显式优先（防 config 漂移换池）
    weighting = weighting or mf.get("walk_forward", {}).get("weighting", "static")

    if verbose:
        print(f"拉取 {universe} 成分股日线 ...")
    # 起点必须与训练器逐字相同（serving_train_start）：缓存键含起点，起点不同即读到
    # 另一份刷新节奏独立的文件，信号会在无告警的情况下陈旧（2026-10-29 修：原实现
    # 走默认 2020-01-01，读到停在 10-09 的旧键，而生产键已到 10-28）。
    fetch_start = data_start or serving_train_start(cfg)
    if price_dfs is None:
        syms = get_index_constituents(universe, read_only=read_only)
        price_dfs = get_batch_daily(syms, start=str(fetch_start),
                                    progress=verbose, read_only=read_only)
    price_dfs = {s: d for s, d in price_dfs.items() if d is not None and not d.empty}
    if as_of is not None:
        cutoff = pd.Timestamp(as_of)
        price_dfs = {
            s: d.loc[pd.to_datetime(d["date"]) <= cutoff].copy()
            for s, d in price_dfs.items()
        }
        price_dfs = {s: d for s, d in price_dfs.items() if not d.empty}

    # 因子装配：与回测同源（load → aug[ml] → 行业中性化 → 基本面注入），两分支共用
    # P1-12：diag 外带基本面覆盖率/降级标注，surfaced 进结果（降级不再无迹可查）
    factor_diag: dict = {}
    factors = build_production_factors(cfg, syms=list(price_dfs.keys()),
                                       verbose=verbose, read_only=read_only,
                                       diag=factor_diag)

    result = {"weighting": weighting, "universe": universe,
              "as_of": str(pd.Timestamp(as_of).date()) if as_of is not None else None,
              "data_start": str(fetch_start)}
    if factor_diag:
        result["factor_data_diag"] = factor_diag
    if weighting == "ml":
        # ML 分支：加载持久化 artifact（契约校验 + 新鲜度红线均 fail-loud，见 ml_model_store）
        dates = sorted(set().union(*[set(df["date"]) for df in price_dfs.values()]))
        model, feature_names, meta = load_model_artifact(cfg, available_dates=dates,
                                                        as_of=as_of)
        ml_score_cfg = dict(mf.get("walk_forward", {}).get("ml", {}) or {})
        if mf.get("neutralize_size", False):
            ml_score_cfg["neutralize_size"] = True
        score = composite_score_ml(price_dfs, factors, model, feature_names,
                                   ml_cfg=ml_score_cfg)
        result["model_meta"] = meta
        result["stale_days"] = sum(1 for d in dates
                                   if pd.Timestamp(d) > pd.Timestamp(meta["data_end"]))
    else:
        # 两层合成配置（None/flat=逐字复现旧 flat 逻辑；twolevel=族内正交+族间风险预算）
        combine_cfg = {k: mf.get(k) for k in ("combine", "families", "orthogonalize")}
        score_factors = factors
        if factor_weights is not None:
            score_factors = [(factor, float(factor_weights[factor.name]))
                             for factor, _ in factors
                             if factor.name in factor_weights and float(factor_weights[factor.name]) != 0.0]
        score = composite_score(price_dfs, score_factors, combine_cfg=combine_cfg)

    # 选股：top_n + 换手缓冲。top_n 优先取 ml_serving.top_n（生产信号口径，与 config
    # 全局 select.top_n 的回测基线值解耦）；buffer 分池解析（镜像回测 buffer_by_universe
    # 优先级，修复审计#5 信号侧分池参数断层——csi1000 生产口径 buf16 而非全局 buf4）
    ms = mf.get("ml_serving", {}) or {}
    sel = mf.get("select", {})
    top_n = ms.get("top_n") or sel.get("top_n", 20)
    buf_by = sel.get("buffer_by_universe") or {}
    buffer = buf_by.get(universe, sel.get("turnover_buffer", 0))

    target = select_portfolio(score, top_n, prev_holdings, buffer)
    prev_set = set(prev_holdings or [])
    new = [s for s in target if s not in prev_set]
    removed = [s for s in (prev_holdings or []) if s not in set(target)]
    kept = [s for s in target if s in prev_set]

    # 最新交易日参考价 + T 日涨停检测（次日开盘买不进的概率高，报告标注）
    # + vol 止损模式下的逐票止损参考价：k×σ×√min_days（σ 与 risk/manager._rolling_vol
    #   同口径——T+1 开盘执行侧用 dates<T+1 即 ≤T 的 lookback 收益，此处用截至 T 的
    #   同一段，估计值与回测首日阈值逐字一致）
    risk_cfg = mf.get("risk", {}) or {}
    vol_mode = risk_cfg.get("stop_loss_mode") == "vol"
    k_vol = float(risk_cfg.get("stop_vol_k", 1.0) or 1.0)
    min_days = int(risk_cfg.get("stop_vol_min_days", 10) or 10)
    lookback = int(risk_cfg.get("lookback", 20) or 20)
    ref_prices: dict[str, dict] = {}
    limit_up: set[str] = set()
    # P1-11 相邻交易日检查：iloc[-2] 是"上一可用行"不是"上一交易日"——停牌股
    # 复牌后 iloc[-2] 可能是数周前，跨期涨幅会把复牌补涨误判成涨停（假封死）。
    # 用截面众数确定市场上一交易日：末行=as_of 的股票们，其 iloc[-2] 的众数
    # 即市场昨交易日；个股 iloc[-2] 与之不符 = 停牌缺口 → 跳过涨停判定。
    _last_dates = [df["date"].iloc[-1] for df in price_dfs.values()
                   if df is not None and not df.empty]
    _as_of_date = max(_last_dates) if _last_dates else None
    _prev_votes = [df["date"].iloc[-2] for df in price_dfs.values()
                   if df is not None and len(df) >= 2
                   and df["date"].iloc[-1] == _as_of_date]
    # 复审 B-P2-2：众数平票时 mode().iloc[0] 取的是**最小**日期（更旧的那天），
    # 会把市场昨日定错 → 涨停邻接判定失真。平票取最大（最新）日期，且要求
    # ≥2 票——单票独证不足以定义市场日历，宁可不判（保守放行标注）。
    market_prev = None
    if _prev_votes:
        _counts = pd.Series(_prev_votes).value_counts()
        _top = int(_counts.max())
        if _top >= 2:
            market_prev = _counts[_counts == _top].index.max()
    for s, df in price_dfs.items():
        if df is None or df.empty:
            continue
        last = df.iloc[-1]
        close = float(last["close"])
        ref_prices[s] = {"date": last["date"], "close": close,
                         "open": float(last["open"])}
        if vol_mode and len(df) >= lookback + 1:
            # 与 _rolling_vol(df, T+1) 同窗：dates < T+1 = 截至 T 的 lookback 段收益（含 T 当段）
            rets = df["close"].pct_change().iloc[-lookback:]
            sigma = float(rets.std())
            if sigma > 0 and pd.notna(sigma):
                ref_prices[s]["est_stop"] = close * (1 - k_vol * sigma * (min_days ** 0.5))
        if (len(df) >= 2 and market_prev is not None
                and last["date"] == _as_of_date
                and df["date"].iloc[-2] == market_prev):
            # 阈值与执行侧 is_tradeable 收敛（limits.close_limit_up，含 301 板）
            if close_limit_up(s, close, float(df["close"].iloc[-2]), last["date"]):
                limit_up.add(s)

    as_of = max((pd.Timestamp(df["date"].iloc[-1]) for df in price_dfs.values()),
                default=None)
    risk = _risk_manager(cfg)
    positions = positions or {}
    position_status = {
        s: _position_status(s, price_dfs.get(s), positions.get(s), risk)
        for s in sorted(set(prev_holdings or []) | set(positions))
    }
    desired_weights = _signal_weights(target, price_dfs, risk, as_of) if as_of is not None else {}
    # 最新交易日的涨停只能证明该日开盘不可买，不能证明下一日一定不可买。
    # 因此 executable_weights 只对已知的 T 日锁死情况置零，其余仍标记为待确认。
    executable_weights = {
        s: (0.0 if s in limit_up else w) for s, w in desired_weights.items()
    }
    tradability = {}
    for s in sorted(set(target) | set(prev_holdings or []) | set(positions)):
        df = price_dfs.get(s)
        if df is None or df.empty:
            tradability[s] = {"buy_asof_latest_open": "cannot_compute",
                              "sell_asof_latest_open": "cannot_compute",
                              "next_open": "unknown_until_open"}
            continue
        symbol_as_of = pd.Timestamp(df["date"].iloc[-1])
        tradability[s] = {
            "as_of": str(symbol_as_of),
            "buy_asof_latest_open": "blocked_limit_up" if s in limit_up else "passed_latest_open",
            "next_open": "unknown_until_open",
            "sell_asof_latest_open": (
                "passed_latest_open" if is_tradeable(s, symbol_as_of, price_dfs, "sell")
                else "blocked_limit_down"
            ),
        }

    result.update({"target": target, "score": score, "new": new, "removed": removed,
                   "kept": kept, "ref_prices": ref_prices, "limit_up": limit_up,
                   "position_status": position_status, "weights": desired_weights,
                   "executable_weights": executable_weights, "tradability": tradability,
                   "weight_status": {
                       "basis": "individual_vol_normalized",
                       "portfolio_target_vol": "not_computed",
                       "market_timing": "not_computed",
                       "minute_filters": "not_computed",
                       "next_open": "unknown_until_open",
                   }})
    return result


def format_report(result: dict, universe: str,
                  risk: dict | None = None) -> str:
    lines = []
    lines.append("=" * 55)
    lines.append(f"  多因子选股信号  {datetime.now():%Y-%m-%d %H:%M}")
    lines.append(f"  股票池: {universe}")
    if result.get("weighting") == "ml" and result.get("model_meta"):
        m = result["model_meta"]
        lines.append(f"  合成: ML 持久化模型 (ml_h{m['horizon']}_{str(m['data_end']).replace('-', '')}, "
                     f"特征 {m.get('n_features', '?')} 个, 距训练末 {result.get('stale_days', '?')} 个交易日)")
    else:
        lines.append(f"  合成: {result.get('weighting', 'static')} 线性")
    lines.append("=" * 55)

    ref = result.get("ref_prices", {})
    # 风控口径展示。审计#20（2026-09-24 修）：stop_loss:null 合法（None 走默认）。
    def _risk_num(key: str, default: float) -> float | None:
        v = (risk or {}).get(key)
        return float(v) if v is not None else default

    stop_loss = _risk_num("stop_loss", 0.10)
    take_profit = _risk_num("take_profit", 0.30)
    vol_mode = (risk or {}).get("stop_loss_mode", "fixed") == "vol"
    if vol_mode:
        k = _risk_num("stop_vol_k", 1.0)
        min_days = int(_risk_num("stop_vol_min_days", 10) or 10)
        stop_note = f"止损=波动自适应 {k:.1f}×σ×√t（t 下限 {min_days} 日，逐票参考价见下）"
    else:
        stop_note = f"止损=入场价×{1 - stop_loss:.2f}" if stop_loss else "止损=无"

    lines.append(f"\n目标持仓 {len(result['target'])} 只:")
    score = result["score"]
    weights = result.get("weights", {})
    # 按打分排序展示
    ranked = score.reindex(result["target"]).sort_values(ascending=False)
    for i, sym in enumerate(ranked.index, 1):
        s = ranked[sym]
        lines.append(f"  {i:3d}. {sym}  得分 {s:+.3f}  建议权重 {weights.get(sym, 0.0):.2%}")

    lines.append(f"\n新增买入 ({len(result['new'])} 只):")
    # 价格标注：T 日收盘产生信号，实盘 T+1 开盘成交。信号时刻无次日开盘价，
    # 故以 T 日收盘作"建议买入参考价"近似基准。
    if ref and result["new"]:
        any_date = next(
            (pd.Timestamp(ref[s]["date"]).strftime("%Y-%m-%d")
             for s in result["new"] if s in ref), "—")
        lines.append(
            f"  （截至 {any_date} 收盘；实盘入场价=T+1 开盘；{stop_note}，"
            f"止盈=入场价×{1 + take_profit:.2f}）")
    limit_up = result.get("limit_up", set())
    for s in result["new"]:
        p = ref.get(s)
        flag = "  ⚠ T日涨停，次日开盘大概率买不进" if s in limit_up else ""
        if p is not None and p["close"] > 0:
            close = p["close"]
            if vol_mode and p.get("est_stop"):
                stop_txt = f"止损(估) {p['est_stop']:.2f}"
            else:
                stop_txt = f"止损 {close * (1 - stop_loss):.2f}"
            lines.append(
                f"  + {s}  得分 {score.get(s, 0):+.3f}  "
                f"参考价 {close:.2f}  {stop_txt}  "
                f"止盈 {close * (1 + take_profit):.2f}{flag}")
        else:
            lines.append(f"  + {s}  得分 {score.get(s, 0):+.3f}  (无最新价){flag}")

    lines.append(f"\n建议卖出 ({len(result['removed'])} 只):")
    for s in result["removed"]:
        lines.append(f"  - {s}")
    if result["new"] and limit_up & set(result["new"]):
        lines.append(f"  ⚠ 新增中 {len(limit_up & set(result['new']))} 只 T 日涨停（回测口径"
                     f"开盘涨停拒买），次日集合竞价按开盘价可成交性自行确认")

    lines.append(f"\n继续持有 ({len(result['kept'])} 只)")
    status = result.get("position_status", {})
    if status:
        lines.append("\n已持仓风控状态（收盘复核，触发仅表示次日开盘需复核）:")
        for s, st in status.items():
            reason = st.get("reason") or "-"
            pnl = st.get("pnl")
            pnl_txt = f"{pnl:+.2%}" if isinstance(pnl, (int, float)) else "—"
            lines.append(f"  {s}  状态={st.get('status')}  浮盈亏={pnl_txt}"
                         f"  原因={reason}  动作={st.get('action')}")
    ws = result.get("weight_status")
    if ws:
        lines.append("\n权重与可交易性边界:")
        lines.append(f"  权重基础={ws['basis']}；组合目标波动={ws['portfolio_target_vol']}；"
                     f"分钟过滤={ws['minute_filters']}；次日开盘={ws['next_open']}")
    # 复审 B-P2-4：因子数据诊断必须进日报——降级只留在 JSON 里，读报告的人
    # 看到的仍是"表面正常"的信号。
    fd = result.get("factor_data_diag") or {}
    if fd:
        lines.append("\n因子数据诊断:")
        fc = fd.get("fundamental_coverage")
        if fc:
            lines.append(f"  基本面覆盖 {fc['ok']}/{fc['n']}={fc['coverage']:.1%}"
                         f"（红线 {fc['threshold']:.0%}）")
        if fd.get("degraded"):
            for r in (fd.get("reasons") or [fd.get("reason")]):
                lines.append(f"  ⚠ 降级: {r}")
    lines.append("=" * 55)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--holdings", default=None,
                        help="当前持仓，逗号分隔，如 000009,000021。无则视为新建仓")
    parser.add_argument("--weighting", default=None, choices=["static", "ic", "ml"],
                        help="合成方式覆盖（缺省用 config walk_forward.weighting）")
    parser.add_argument("--read-only", action="store_true",
                        help="cache-only（缺数据直接失败，不拉网；烟测/复现用）")
    parser.add_argument("--positions-json", default=None,
                        help="当前持仓状态 JSON，如 '{\"000001\":{\"entry_price\":10}}'；"
                             "缺少入场价时止损状态标为 cannot_compute")
    parser.add_argument("--as-of", default=None,
                        help="历史回放截止日 YYYY-MM-DD；只使用该日及之前的行情")
    parser.add_argument("--data-start", default=None,
                        help="历史回放行情缓存起点；应与回测窗口 fetch 起点一致")
    args = parser.parse_args()

    cfg = load_config(args.config)
    # 审计低危（2026-09-24 修）：strip 空格——"000009, 000021" 里第二个带前导空格，
    # 原实现永不匹配真实持仓（被当新增 + 真实持仓被误列"建议卖出"）
    prev = [s.strip() for s in args.holdings.split(",")] if args.holdings else None
    positions = json.loads(args.positions_json) if args.positions_json else None
    if positions is not None and not isinstance(positions, dict):
        raise SystemExit("--positions-json 必须是 symbol -> position 对象")
    if prev is None and positions:
        prev = list(positions)
    result = run_daily_portfolio(cfg, prev_holdings=prev, weighting=args.weighting,
                                 read_only=args.read_only, positions=positions,
                                 as_of=args.as_of, data_start=args.data_start)
    report = format_report(result, result["universe"],
                           cfg["multifactor"].get("risk"))

    out = Path(cfg.get("daily_signal", {}).get("output", "reports/daily_signals.txt"))
    out = out.parent / "daily_portfolio.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(report)
    print(f"\n已保存到: {out}")


if __name__ == "__main__":
    main()
