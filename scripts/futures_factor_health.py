"""分窗报告期货因子的样本外表现、贡献和尾部风险。

全样本收益和夏普取自回测引擎。每窗从单位本金还原首笔收益，
用此前的日收益估计当日组合权重。移除单个因子时保持其余权重不变。
残差和尾部相关性仅供诊断，不参与决策。

使用 --out 指定新 CSV 路径，已有报告会拒绝覆盖。
未配置策略和因子时请先检查输入配置。
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from jq_framework.backtest import windowing
from jq_framework.backtest.futures_walk_forward import run_futures_portfolio
from jq_framework.config.loader import load_config
from jq_framework.data.fetchers.fetcher_futures import resolve_contract

# 因子池从配置读取，不在此硬编码。
# 配置键：futures.factor_health.factors / extra_carriers
# 未配置时为空元组（外部用户需在 configs/local.yaml 里填自己的因子池）。
def _factor_pool(cfg: dict) -> tuple[tuple[str, ...], tuple[str, ...]]:
    fh = (cfg.get("futures") or {}).get("factor_health") or {}
    return (tuple(fh.get("factors") or ()),
            tuple(fh.get("extra_carriers") or ()))

# 按套件选择检查范围。
# governance（默认）：因子全集治理卡——triple_factor 容器三腿 + 单因子载体，
#   行为与本改动前逐字一致（治理卡零回归）。
# tsmom_ens：lookback 参数曲面套件——tsmom_20/60/250 三单点 + 集成点，同一
#   tsmom_ens_cta 载体的 factor_legs 挂四腿 → 一次归因跑出四张卡。四腿进同一
#   L1O 组合 → 集成 vs 单点的 ΔIR 在同组合基准上可比（单点 250 的邻域证据）。
_SUITE_GOVERNANCE = "governance"
_SUITE_TSMOM_ENS = "tsmom_ens"
_SUITES = (_SUITE_GOVERNANCE, _SUITE_TSMOM_ENS)
_TSMOM_ENS_CARRIER = "tsmom_ens_cta"
_TSMOM_ENS_FACTORS = ("tsmom_20", "tsmom_60", "tsmom_250", "tsmom_ens")


# Match closing NAV statistics when ratios would magnify roundoff.
_ZERO_VOL = np.finfo(float).eps


def _annualized_ratio(returns: np.ndarray) -> float:
    """Scale mean daily return by population volatility without a cash rate."""
    volatility = float(returns.std())
    if volatility <= _ZERO_VOL or not np.isfinite(volatility):
        return 0.0
    return float(returns.mean() / volatility * np.sqrt(252))


def _window_returns(window: pd.DataFrame) -> pd.Series:
    """Recover all settlement returns before matching dates across factors."""
    nav = window.set_index("date")["nav"]
    return nav / nav.shift(1, fill_value=1.0) - 1.0


def _window_score(window: pd.DataFrame) -> float:
    """从本窗首笔收益开始计算正贡献分数，不用于全样本夏普。"""
    returns = _window_returns(window)
    if len(returns) < 2:
        return 0.0
    volatility = returns.std()
    if volatility <= _ZERO_VOL:
        return 0.0
    return float(returns.mean() / volatility * np.sqrt(252))


# 按套件选择残差回归和尾部相关性分析的参照因子。
_TAIL_Q = 0.05  # 尾部相关：最差 5% 交易日


def _ref_factor(series_map: dict) -> str | None:
    """锚因子名：tsmom 优先，其次 tsmom_250（ens 套件），都没有 → None（跳过检查）。"""
    for cand in ("tsmom", "tsmom_250"):
        if cand in series_map:
            return cand
    return None


def _aligned_window_returns(
    fac_series: list, ref_series: list
) -> list[pd.DataFrame]:
    """Pair settlement returns by date within each independent window."""
    out = []
    for factor, reference in zip(fac_series, ref_series):
        if factor is None or reference is None:
            continue
        pairs = pd.concat(
            {
                "fac": _window_returns(factor),
                "ref": _window_returns(reference),
            },
            axis=1,
            join="inner",
        ).dropna()
        if len(pairs) >= 3:
            out.append(pairs)
    return out


def residual_check(series_map: dict, fac: str, ref: str) -> dict | None:
    """残差检验——回答"这个因子是不是 tsmom 换了个马甲"。

    候选逐日收益对锚因子逐日收益做**逐窗** OLS 回归（r_fac = a + b·r_ref + eps，
    β/截距每窗独立估计——不跨窗借数据，无窗口间泄漏；窗内回归属诊断口径，
    β 含同窗信息，如实记录）。**"锚能解释的部分" = b·r_ref**——截距 a（α）与
    噪声都属"锚之外"，一并留在残差里：eps' = r_fac − b·r_ref。若把截距从残差
    中扣除，残差均值被构造性归零、夏普恒 0，检验失效（单测守护此语义）。
    残差 eps' 视作一个独立策略的日收益，复利成残差 NAV 后算年化/夏普：
      残差还能赚钱（夏普>0）= 因子里有锚之外的真东西；
      残差不赚钱 = 它只是锚的影子，不算独立信号。
    返回 {resid_ann, resid_sharpe, resid_beta}；样本不足/锚缺失 → None。
    """
    if fac == ref or fac not in series_map or ref not in series_map:
        return None
    wins = _aligned_window_returns(series_map[fac], series_map[ref])
    if not wins:
        return None
    resid: list[float] = []
    betas: list[float] = []
    for r in wins:
        x, y = r["ref"].to_numpy(dtype=float), r["fac"].to_numpy(dtype=float)
        if len(x) < 10 or x.std() <= _ZERO_VOL:
            continue
        X = np.column_stack([x, np.ones(len(x))])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid.extend((y - coef[0] * x).tolist())  # 只扣 β·r_ref，截距留在残差
        betas.append(float(coef[0]))
    if len(resid) < 60:  # 不足约一个测试窗的残差样本 → 不可判
        return None
    arr = np.asarray(resid)
    sharpe = _annualized_ratio(arr)
    nav = float(np.prod(1.0 + arr))
    ann = nav ** (252.0 / len(arr)) - 1.0
    return {"resid_ann": ann, "resid_sharpe": sharpe,
            "resid_beta": float(np.mean(betas))}


def tail_check(series_map: dict, fac: str, ref: str, q: float = _TAIL_Q) -> dict | None:
    """尾部相关——回答"暴跌那天它跟谁一起崩"。

    普通相关只描述平时；极端日的共崩/对冲行为它看不见（2007 量化地震模式）。
    取候选因子收益最差的 q 分位交易日，计算参照因子在这些日期的负收益占比
    （tail_cond_neg），与锚无条件负收益占比（tail_uncond_neg）对比：
      lift = cond − uncond 明显为正 = 极端日共崩；明显为负 = 极端日帮忙对冲。
    返回 {tail_cond_neg, tail_uncond_neg, tail_lift}；样本不足 → None。
    """
    if fac == ref or fac not in series_map or ref not in series_map:
        return None
    wins = _aligned_window_returns(series_map[fac], series_map[ref])
    if not wins:
        return None
    r = pd.concat(wins, ignore_index=True)
    if len(r) < 60:
        return None
    thresh = float(r["fac"].quantile(q))
    worst = r[r["fac"] <= thresh]
    if len(worst) < 10:
        return None
    cond = float((worst["ref"] < 0).mean())
    uncond = float((r["ref"] < 0).mean())
    return {"tail_cond_neg": cond, "tail_uncond_neg": uncond,
            "tail_lift": cond - uncond}


def _factor_series_by_window(wins: list[dict], fac: str) -> list:
    """每个测试段该因子的 (date, nav) 序列；该段无此因子 → None。供 L1O 组内贡献。"""
    series = []
    for w in wins:
        f_attr = w.get("factor_attr_log") or []
        rows = [r for r in f_attr if fac in r]
        if rows:
            series.append(pd.DataFrame({"date": [r["date"] for r in rows],
                                        "nav": [float(r[fac]) for r in rows]}))
        else:
            series.append(None)
    return series


def _inverse_vol_weights(
    returns: pd.DataFrame, rvol_window: int
) -> pd.DataFrame:
    """Use only prior settlements in this window to weight each date."""
    minimum = max(3, rvol_window // 4)
    history = returns.shift(1).rolling(rvol_window, min_periods=minimum)
    volatility = history.std()
    # Annualization cancels when all columns are normalized together.
    inverse = 1.0 / volatility.where(volatility > _ZERO_VOL)
    return inverse.div(inverse.sum(axis=1), axis=0).fillna(0.0)


def _combo_ir(
    window_series: list,
    factors: Sequence[str],
    drop: str | None = None,
    rvol_window: int = 60,
) -> float:
    """计算按历史波动率倒数加权的组合年化信息比率。

    各窗独立预热，先还原各因子收益，再按共同结算日对齐。
    drop 只清零指定因子的贡献，保持其他权重和参与统计的日期不变。
    """
    rets = []
    if not window_series or not factors:
        return 0.0
    for windows in zip(*window_series, strict=True):
        columns = {
            name: _window_returns(window)
            for name, window in zip(factors, windows, strict=True)
            if window is not None
        }
        if not columns:
            continue
        returns = pd.concat(columns, axis=1, join="inner").dropna()
        if len(returns) <= max(3, rvol_window // 4):
            continue
        weights = _inverse_vol_weights(returns, rvol_window)
        active = weights.sum(axis=1) > 0
        contributions = returns * weights
        if drop in contributions:
            contributions[drop] = 0.0
        rets.extend(contributions.loc[active].sum(axis=1))
    if len(rets) < 2:
        return 0.0
    return _annualized_ratio(np.asarray(rets))


def _cards_from_carrier(cfg, strat_name, factors, train_days, test_days, step_days,
                        contract, weight_method,
                        read_only: bool = False) -> tuple[list[dict], dict]:
    """对单个载体策略跑分窗归因，抽 factors 中每个因子的卡片 + 跨窗因子序列。

    返回 (rows, series_map)：
      rows       — 每因子一行单跑健康卡（OOS 累计/夏普/正贡献窗/原 keep-drop-reweight 决策）。
      series_map — {fac: window_series}，window_series[w] = 第 w 测试段该因子 (date, nav)
                   序列或 None。供 health_card 统一做 L1O 增量 IR（组内贡献）。
    全程同一分窗引擎、同口径。read_only=cache-only（不拉网不写缓存，复核跑法）。
    """
    res = run_futures_portfolio(
        cfg, strat_name, contract=contract, weight_method=weight_method,
        attribution=True, train_days=train_days, test_days=test_days,
        step_days=step_days, verbose=False, read_only=read_only)
    wins = res.get("per_window", [])
    if not wins:
        return [], {}
    rows = []
    series_map: dict = {}
    for fac in factors:
        # 窗口净值各自从 1 起算，直接连排会把重置误计为收益。
        windows = _factor_series_by_window(wins, fac)
        scores = [_window_score(w) for w in windows if w is not None]
        if not scores:
            continue
        stats = res["factor_stats"][fac]
        tot = stats["total_return"]
        sr = stats["sharpe"]
        pos_ratio = float(np.mean([score > 0 for score in scores]))
        # 原单跑治理决策（保留作参考；L1O 增量 IR 列作决策依据，见 health_card）
        # M1 校准到文档口径（keep 需正贡献窗≥2/3）：
        #   sr<=0 或 pos_ratio<1/3            → drop（样本外不成立或符号翻转）
        #   pos_ratio>=2/3 且 sr>0            → keep
        #   [1/3,2/3)（边界段，弱正贡献窗口）→ reweight
        if sr <= 0 or pos_ratio < 1 / 3:
            decision, reason = "drop", f"单跑夏普{sr:+.2f}≤0 或 正贡献窗口{pos_ratio:.0%}<1/3"
        elif pos_ratio < 2 / 3:
            decision, reason = "reweight", f"正贡献窗口{pos_ratio:.0%}∈[1/3,2/3) 弱门控 → 参考降权"
        elif tot < 0:
            decision, reason = "reweight", f"单跑夏普{sr:+.2f}>0 但累计{tot:+.2%}负 → 降权"
        else:
            decision, reason = "keep", f"单跑夏普{sr:+.2f}>0 且 正贡献窗口{pos_ratio:.0%}≥2/3"
        rows.append({
            "factor": fac, "contract": contract, "weight_method": weight_method,
            "windows": len(scores),
            "oos_total": tot, "oos_sharpe": sr,
            "win_pos_ratio": pos_ratio,
            "single_decision": decision, "single_reason": reason,
        })
        series_map[fac] = windows
    return rows, series_map


def check_window_consistency(series_map: dict) -> None:
    """治理硬断言（守护 S2/S3 口径）：归因窗口数/NAV 质量不达标 → fail-fast 不产出伪卡。

    s1) 各因子跨窗序列数须一致（同窗数），否则 L1O 组合里某因子窗口缺失被静默当 None，
        ΔIR 分母不同、不可比。
    s2) 因子 NAV 无空洞：同窗内日期严格连续递增、无 NaN/Inf、基准恒正，
        否则权重/收益拼接引入空值噪声，ΔIR 失真。
    违反即 raise AssertionError（宁可跑挂也不静默产出不可比结果）。
    """
    nw = {fac: len(series_map[fac]) for fac in series_map}
    assert len(set(nw.values())) == 1, (
        f"因子窗口数不一致（Δ不可比）：{nw}。请检查分窗归因完整性，勿静默跳过。")
    for fac, wins in series_map.items():
        for wi, win in enumerate(wins):
            if win is None:
                continue
            dt = pd.to_datetime(win["date"])
            assert dt.is_monotonic_increasing and dt.nunique() == len(dt), (
                f"因子 {fac} 窗 {wi} NAV 日期非严格递增（有重复/乱序）：请修复归因输出")
            nav = win["nav"].to_numpy(dtype=float)
            assert np.isfinite(nav).all(), (
                f"因子 {fac} 窗 {wi} NAV 含 NaN/Inf（空洞）：请修复归因输出")
            assert (win["nav"].iloc[-1] > 0) and (win["nav"].iloc[0] > 0), (
                f"因子 {fac} 窗 {wi} NAV 含非正基准（起始/末值≤0），收益率无法定义")


def health_card(cfg: dict, train_days: int, test_days: int, step_days: int,
                contract: str, weight_method: str,
                suite: str = _SUITE_GOVERNANCE,
                read_only: bool = False) -> pd.DataFrame:
    """逐因子跑分窗归因，产出健康卡（每因子一行：单跑参考 + L1O 增量 IR 组内贡献）。

    方案 B：单跑卡保留作参考；**决策依据 = L1O 增量 IR**——对每个因子 f，
    比较逆波动率加权组合与清零该因子贡献后的 IR。差值至少 0.02 时保留，
    不高于 −0.02 时剔除，其余建议降权。

    suite：governance（默认，因子全集）| tsmom_ens（lookback 参数曲面四点，
    见 _SUITE_TSMOM_ENS 注释——同一 L1O 组合基准上对比集成 vs 单点）。
    默认套件缺少因子或没有分窗结果时返回空表，命令行跳过写盘。
    read_only：cache-only 不拉网（复核跑法；默认 False 与历史行为一致）。
    """
    train_days, test_days, step_days = windowing.validate_days(
        train_days, test_days, step_days
    )
    # 1) 收集全因子跨窗序列 + 单跑卡
    #    因子池来自配置（futures.factor_health），未配置时为空
    _factors, _extra_carriers = _factor_pool(cfg)
    if suite != _SUITE_TSMOM_ENS and not _factors:
        print("  ⚠️ 未配置 futures.factor_health.factors，跳过治理卡。\n"
              "     在配置里加上:\n"
              "       futures:\n"
              "         factor_health:\n"
              '           factors: ["<因子1>", "<因子2>"]\n'
              '           extra_carriers: ["<策略名>"]')
        return pd.DataFrame()
    rows: list[dict] = []
    series_map: dict = {}
    if suite == _SUITE_TSMOM_ENS:
        r, sm = _cards_from_carrier(
            cfg, _TSMOM_ENS_CARRIER, _TSMOM_ENS_FACTORS, train_days, test_days,
            step_days, contract, weight_method, read_only=read_only)
        rows.extend(r); series_map.update(sm)
    else:
        r, sm = _cards_from_carrier(
            cfg, "triple_factor_cta", _factors, train_days, test_days, step_days,
            contract, weight_method, read_only=read_only)
        rows.extend(r); series_map.update(sm)
        # 额外单因子载体：其因子名即卡片名（如 low_vol_cta → low_vol）
        for carrier in _extra_carriers:
            scfg = cfg.get("strategies", {}).get(carrier)
            if not scfg:
                continue
            cls_name = scfg.get("class", "")
            clss = getattr(__import__(scfg["module"], fromlist=["x"]), cls_name)
            factor_name = getattr(clss, "factor_name", carrier)
            r, sm = _cards_from_carrier(
                cfg, carrier, (factor_name,), train_days, test_days, step_days,
                contract, weight_method, read_only=read_only)
            rows.extend(r); series_map.update(sm)
    if not rows:
        print("无分窗归因结果（分窗未启用或数据过短）")
        return pd.DataFrame()

    # 治理硬断言：窗口数一致性 + NAV 无空洞（见 check_window_consistency），坏输入 fail-fast。
    check_window_consistency(series_map)

    # 2) 单跑识别穿仓级灾难腿：直接 drop，**不进 L1O 健康组合**。
    #    业界 L1O 的前提是基础组合健康；把单跑穿仓的腿混进基础组合会污染所有 Δ。
    #    灾难判据：样本外累计 < -30%（超过账户规模近 1/3 的亏损 = 穿仓级）。
    for row in rows:
        if row["oos_total"] < -0.30:
            row["l1o_full_ir"] = 0.0
            row["l1o_rest_ir"] = float("nan")
            row["l1o_delta"] = float("nan")
            row["decision"] = "drop"
            row["reason"] = f"单跑样本外累计 {row['oos_total']:+.1%} 穿仓级灾难 → 直接 drop（不进 L1O）"

    # 3) 固定其余因子权重，比较清零单个因子贡献前后的 IR。
    healthy = [f for f in list(series_map.keys())
               if next((r["oos_total"] for r in rows if r["factor"] == f), 0.0) >= -0.30]
    # 即使全部被剔除，也要生成诊断列供 CSV 和终端共用。
    combo_series = [series_map[f] for f in healthy]
    # M2：全集反波权重固定，L1O 只清零被删腿的收益贡献（不重归一化、不重算其余腿权重），
    # 故 ΔIR = 干净的组内边际贡献（旧实现重算子集权重 → Δ 混入重配权+噪声腿效应）。
    full_ir = _combo_ir(combo_series, healthy)
    l1o = {}
    for fac in healthy:
        ir_rest = _combo_ir(combo_series, healthy, drop=fac)
        l1o[fac] = {"full_ir": full_ir, "rest_ir": ir_rest,
                    "delta": full_ir - ir_rest}  # 组内贡献：删掉 f 后 IR 损失

    # 4) 综合决策：L1O 增量为主（健康因子），单跑卡作参考
    for row in rows:
        fac = row["factor"]
        if row.get("decision") == "drop":
            row["l1o_full_ir"] = round(full_ir, 3)
            continue
        li = l1o.get(fac)
        if not li:
            row["l1o_full_ir"], row["l1o_rest_ir"], row["l1o_delta"] = 0.0, 0.0, 0.0
            row["decision"], row["reason"] = row["single_decision"], row["single_reason"]
            continue
        row["l1o_full_ir"] = round(li["full_ir"], 3)
        row["l1o_rest_ir"] = round(li["rest_ir"], 3)
        row["l1o_delta"] = round(li["delta"], 3)
        d = li["delta"]
        if d >= 0.02:
            decision, reason = "keep", f"组内增量 IR {d:+.3f}（删掉组合变差）"
        elif d > -0.02:
            decision, reason = "reweight", f"组内增量 IR {d:+.3f}（近零=冗余或中性）→ 参考单跑"
        else:
            decision, reason = "drop", f"组内增量 IR {d:+.3f}（删掉组合 IR 反升=拖累）"
        row["decision"] = decision
        row["reason"] = f"L1O:" + reason + f"｜单跑参考:{row['single_decision']}"

    # 比较残差收益和尾部相关性。
    #    残差年化/夏普/β + 最差 5% 日条件负占比。锚自身与样本不足者置 NaN。
    # 诊断列不参与决策。
    ref = _ref_factor(series_map)
    for row in rows:
        if ref is None or row["factor"] == ref:
            row["resid_ann"] = row["resid_sharpe"] = row["resid_beta"] = float("nan")
            row["tail_cond_neg"] = row["tail_lift"] = float("nan")
            continue
        rc = residual_check(series_map, row["factor"], ref)
        if rc:
            row["resid_ann"] = round(rc["resid_ann"], 4)
            row["resid_sharpe"] = round(rc["resid_sharpe"], 2)
            row["resid_beta"] = round(rc["resid_beta"], 3)
        else:
            row["resid_ann"] = row["resid_sharpe"] = row["resid_beta"] = float("nan")
        tc = tail_check(series_map, row["factor"], ref)
        if tc:
            row["tail_cond_neg"] = round(tc["tail_cond_neg"], 3)
            row["tail_lift"] = round(tc["tail_lift"], 3)
        else:
            row["tail_cond_neg"] = row["tail_lift"] = float("nan")
    return pd.DataFrame(rows)


def _write_report(df: pd.DataFrame, out: Path) -> None:
    """Publish a complete CSV only if the destination is still unused."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as directory:
        # Keep the filename so pandas infers compression from the same suffix.
        staged = Path(directory) / out.name
        df.to_csv(staged, index=False)
        os.link(staged, out)


def main() -> None:
    """Generate a health card without overwriting earlier reports."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--contract", default=None, choices=["X0", "built"],
                        help="主连口径；默认读 config futures.contract（缺省 X0）")
    parser.add_argument("--weight-method", default="vol_parity",
                        choices=["vol_parity", "equal"])
    parser.add_argument("--suite", default=_SUITE_GOVERNANCE, choices=list(_SUITES),
                        help="因子套件：governance=因子全集治理卡（默认）| "
                             "tsmom_ens=lookback 参数曲面（20/60/250 单点+集成四卡）")
    parser.add_argument("--read-only", action="store_true",
                        help="只读取本地缓存，仍会生成健康卡报告")
    parser.add_argument("--train-days", type=int, default=504)
    parser.add_argument("--test-days", type=int, default=126)
    parser.add_argument("--step-days", type=int, default=126)
    parser.add_argument(
        "--out", type=Path, help="新报告路径，已有文件将拒绝覆盖"
    )
    args = parser.parse_args()
    windowing.check_cli(parser, args)

    filename = "futures_factor_health.csv"
    if args.suite == _SUITE_TSMOM_ENS:
        filename = "futures_tsmom_ensemble_health.csv"
    out = args.out or Path("research") / filename
    conflict = f"报告路径已存在，拒绝覆盖 {out}。请用 --out 指定新文件。"
    cfg = load_config(args.config)
    factors, _ = _factor_pool(cfg)
    if (args.suite == _SUITE_TSMOM_ENS or factors) and os.path.lexists(out):
        parser.error(conflict)

    # 第零步契约激活：--contract 缺省读 config futures.contract（缺省 X0）
    contract = resolve_contract(cfg, args.contract)
    df = health_card(cfg, args.train_days, args.test_days, args.step_days,
                     contract, args.weight_method, suite=args.suite,
                     read_only=args.read_only)
    if df.empty:
        print("无健康卡产出")
        return
    try:
        _write_report(df, out)
    except FileExistsError:
        parser.error(conflict)

    print(f"\n{'='*70}\n  期货因子健康卡（样本外分窗，{datetime.now():%Y-%m-%d %H:%M}）\n{'='*70}")
    print(f"  {'因子':<8}{'窗口':>5}{'OOS累计':>10}{'OOS夏普':>9}  {'L1O组内IR':>10}{'ΔIR':>7}  "
          f"{'残差年化':>9}{'残差夏普':>9}{'β':>6}{'尾部lift':>9}  决策")
    for _, r in df.iterrows():
        def _fmt(v, pct=False, digits=2):
            if pd.isna(v):
                return "    —"
            return f"{v:+.1%}" if pct else f"{v:+.{digits}f}"
        print(f"  {r['factor']:<8}{r['windows']:>5}{r['oos_total']:>9.1%}"
              f"{r['oos_sharpe']:>9.2f}  {r['l1o_full_ir']:>10.3f}{r['l1o_delta']:>7.3f}  "
              f"{_fmt(r['resid_ann'], pct=True):>9}{_fmt(r['resid_sharpe']):>9}"
              f"{_fmt(r['resid_beta'], digits=3):>6}{_fmt(r['tail_lift'], digits=3):>9}  "
              f"→ {r['decision']}: {r['reason']}")
    ref_note = "tsmom" if "tsmom" in set(df["factor"]) else "tsmom_250"
    print(f"\n（决策依据 = L1O 增量 IR：全因子等权组合 vs 去掉该因子，Δ>0 保留、Δ≈0 冗余、Δ<0 拖累）")
    print(f"（残差/尾部为纯诊断列，不改 decision：残差 = 候选日收益对 {ref_note} 逐窗回归的残差策略"
          f"（夏普>0 = 锚之外有真东西）；尾部 lift = 候选最差 {_TAIL_Q:.0%} 日里 {ref_note} 同跌占比 − 无条件基线"
          f"（正 = 极端日共崩、负 = 极端日对冲））")
    print(f"\n健康卡已保存: {out}")


if __name__ == "__main__":
    main()
