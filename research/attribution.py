"""按评分周期解释实际持有股票的等权平均价格收益。

对收益和各因子评分均有效的股票拟合带截距的截面回归。
每项贡献为斜率乘同一批股票的该项平均评分，截距单独留出。
跨期汇总只统计能唯一估计各项贡献的周期，不分解扣费后的账户超额收益。
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy

import numpy as np
import pandas as pd
import yaml

from jq_framework.backtest import windowing
from jq_framework.backtest.walk_forward import run_walk_forward


def _base_cfg(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _opening_books(attrib: dict) -> list[dict]:
    """Pair submitted names with actual positions after each opening auction."""
    if "layer_executions" in attrib:
        return attrib["layer_executions"]
    orders = {
        row["date"]: row["weights"]
        for row in attrib.get("rebalance_orders", ())
    }
    books = []
    for execution in attrib.get("rebalance_executions", ()):
        date = execution["date"]
        if date not in orders:
            raise ValueError("缺少调仓日的开盘委托，请重新运行走步回测")
        books.append(
            {
                "date": date,
                "signal_date": execution["signal_date"],
                "targets": [s for s, w in orders[date].items() if w > 0],
                "holdings": list(execution["weights"]),
            }
        )
    if not books:
        raise ValueError("缺少开盘持仓记录，请开启归因重新运行走步回测")
    return books


def _apply_open(
    book: dict, scores: dict, owners: dict, periods: list[dict]
) -> None:
    """Change attribution only for names actually held in this account."""
    layer = book.get("layer")
    held = set(book["holdings"])
    # A blocked sale remains under its old score, including during liquidation.
    previous = owners.get(layer, {})
    current = {s: p for s, p in previous.items() if s in held}
    owners[layer] = current
    signal = book["signal_date"]
    if signal is None:
        return

    selected = [s for s in book["targets"] if s in held]
    if not selected:
        return
    # A new target without recorded scores cannot inherit an older score.
    score = scores.get((signal, layer))
    if score is None:
        for symbol in selected:
            current.pop(symbol, None)
        return
    period = {
        **score,
        "holdings": selected,
        "period_ret": {},
    }
    periods.append(period)
    for symbol in selected:
        current[symbol] = period


def _accrue_returns(owners: dict, legs: list[dict]) -> None:
    """Apply one phase to every layer that actually held each stock."""
    for leg in legs:
        symbol = leg["symbol"]
        for account in owners.values():
            if symbol in account:
                growth = account[symbol]["period_ret"]
                change = leg["ret"]
                if change is None or change is pd.NA:
                    change = np.nan
                growth[symbol] = growth.get(symbol, 1.0) * (1 + change)


def _build_periods(attrib: dict) -> list[dict]:
    """Group unweighted price returns by the score active in each layer.

    The signal date and window refer to the close that produced the ranking.
    The outgoing score earns the overnight return up to the next open. The
    incoming score earns the intraday return even if no shares change hands.
    """
    if not attrib["selection_scores"] or not attrib["daily_returns"]:
        return []
    scores: dict = {}
    for row in attrib["selection_scores"]:
        key = (row["date"], row.get("layer"))
        score = scores.setdefault(
            key,
            {
                "rebal_date": row["date"],
                "window": row["window"],
                "factor_scores": {},
            },
        )
        if "layer" in row:
            score["layer"] = row["layer"]
        score["factor_scores"][row["factor"]] = row["selected_scores"]

    # Include opens without a price leg, such as a rejected buy or a halt.
    sessions: dict = defaultdict(lambda: defaultdict(list))
    for book in _opening_books(attrib):
        sessions[book["date"]]["open"].append(book)
    for leg in attrib["daily_returns"]:
        if leg.get("phase") not in ("overnight", "intraday"):
            raise ValueError("收益时段必须是 overnight 或 intraday")
        sessions[leg["date"]][leg["phase"]].append(leg)

    periods: list[dict] = []
    owners: dict = {}
    for date in sorted(sessions):
        session = sessions[date]
        _accrue_returns(owners, session["overnight"])
        for book in session["open"]:
            _apply_open(book, scores, owners, periods)
        _accrue_returns(owners, session["intraday"])

    for period in periods:
        for symbol in period["period_ret"]:
            period["period_ret"][symbol] -= 1.0
    return [p for p in periods if p["period_ret"]]


def _complete_samples(period: dict) -> np.ndarray:
    """Return finite rows of scores and return, in holding order."""
    columns = [*period["factor_scores"].values(), period["period_ret"]]
    rows = []
    for symbol in period["holdings"]:
        row = [column.get(symbol) for column in columns]
        if not any(value is None or value is pd.NA for value in row):
            rows.append(row)
    samples = np.asarray(rows, dtype=float).reshape(-1, len(columns))
    return samples[np.isfinite(samples).all(axis=1)]


def _regress_period(
    period: dict, *, skipped: list[dict] | None = None
) -> dict[str, float]:
    """Fit equal-weight price returns and optionally record rejected fits."""
    names = list(period["factor_scores"])
    samples = _complete_samples(period)
    required = max(5, len(names) + 2)

    def skip(reason: str) -> dict[str, float]:
        if skipped is not None:
            skipped.append(
                {
                    "rebal_date": period["rebal_date"],
                    "window": period["window"],
                    "layer": period.get("layer"),
                    "reason": reason,
                    "n_valid": len(samples),
                    "n_required": required,
                }
            )
        return {}

    if not names:
        return skip("缺少因子评分")
    if len(samples) < required:
        return skip("样本不足")

    scores = samples[:, :-1]
    returns = samples[:, -1]
    if np.any(scores.min(axis=0) == scores.max(axis=0)):
        return skip("评分无变化")

    # Keep the original zero and use the same units for slopes and means.
    # Scaling before the solve also protects very small and very large scores.
    scaled = scores / np.max(np.abs(scores), axis=0)
    design = np.column_stack((np.ones(len(samples)), scaled))
    # Shifting returns affects only the intercept. A constant return now
    # gives exactly zero slopes and cannot inflate the positive-period rate.
    response = returns - returns[0]
    try:
        beta, _, rank, _ = np.linalg.lstsq(design, response, rcond=None)
    except np.linalg.LinAlgError:
        return skip("回归求解失败")
    if rank < design.shape[1]:
        return skip("评分线性相关")
    contributions = beta[1:] * scaled.mean(axis=0)
    if not np.isfinite(contributions).all():
        return skip("回归贡献非有限")
    return dict(zip(names, contributions.tolist(), strict=True))


def run_attribution(
    cfg: dict, universe: str, read_only: bool = False, **wf_kwargs: object
) -> dict:
    """运行走步回测并按有效评分周期汇总因子贡献。

    Args:
        cfg: 包含 multifactor 的配置，基准沿用配置或默认值。
        universe: 用于选股的股票池，csi1000 使用同池基准。
        read_only: 为真时仅读取已有缓存。
        **wf_kwargs: 传给走步回测的其他选项。

    Returns:
        result 保留回测原始结果。若有跳过的回归，skipped_periods 记录
        评分日期、窗口、层、原因和样本数。至少一期有效时另含 n_periods
        和按因子统计的 summary，贡献以小数收益率表示。
    """
    c = copy.deepcopy(cfg)
    c["multifactor"]["universe"] = universe
    # 基准跟随：csi1000 同池对比（隔离小盘 beta），csi_all/其余对宽基 csi300
    c["multifactor"]["benchmark"] = universe if universe == "csi1000" else c["multifactor"].get("benchmark", "csi300")
    print(f"跑 walk-forward ({universe}, 基准 {c['multifactor']['benchmark']}) 收集归因原料 ...", flush=True)
    res = run_walk_forward(c, universe=universe, attribution=True, read_only=read_only, **wf_kwargs)
    attrib = res.get("attribution_log")
    if not attrib or not attrib["selection_scores"]:
        print("归因原料为空（可能 attribution 未启用或无调仓）")
        return {"result": res}

    periods = _build_periods(attrib)
    if not periods:
        print("无法构建调仓周期")
        return {"result": res}

    report = {"result": res}
    skipped: list[dict] = []
    per_period = []
    for period in periods:
        contributions = _regress_period(period, skipped=skipped)
        if contributions:
            per_period.append(contributions)

    if skipped:
        report["skipped_periods"] = skipped
        counts = Counter(item["reason"] for item in skipped)
        details = "，".join(
            f"{reason} {count} 期" for reason, count in counts.items()
        )
        print(f"跳过 {len(skipped)} 期回归（{details}）")
    if not per_period:
        print("无周期通过回归")
        return report

    factor_names = sorted({name for row in per_period for name in row})
    summary = {}
    for fn in factor_names:
        vals = [row[fn] for row in per_period if fn in row]
        summary[fn] = {
            "mean_contrib": float(np.mean(vals)),
            "sum_contrib": float(np.sum(vals)),
            "n_periods": len(vals),
            "pos_rate": float(np.mean([1 if v > 0 else 0 for v in vals])),
            "std": float(np.std(vals)),
        }

    # 打印
    print("\n" + "=" * 70, flush=True)
    print(f"  收益归因（截面回归，{universe}，{len(per_period)} 个调仓周期）", flush=True)
    print("=" * 70, flush=True)
    print(f"  策略超额年化: {res['excess_annual']:+.2%}  夏普: {res['sharpe']:.2f}", flush=True)
    print(f"  {'因子':<14}{'平均贡献':>10}{'累计贡献':>10}{'周期数':>7}{'正贡献占比':>11}{'贡献std':>9}", flush=True)
    print("  " + "-" * 66, flush=True)
    # 按平均贡献绝对值排序
    for fn in sorted(summary, key=lambda x: -abs(summary[x]["mean_contrib"])):
        s = summary[fn]
        print(f"  {fn:<14}{s['mean_contrib']:>+10.4f}{s['sum_contrib']:>+10.4f}"
              f"{s['n_periods']:>7}{s['pos_rate']:>10.0%}{s['std']:>9.4f}", flush=True)
    # 占比（按平均贡献绝对值归一）
    tot = sum(abs(s["mean_contrib"]) for s in summary.values()) or 1.0
    print("  " + "-" * 66, flush=True)
    print("  贡献占比（按 |平均贡献| 归一）:", flush=True)
    for fn in sorted(summary, key=lambda x: -abs(summary[x]["mean_contrib"])):
        print(f"    {fn:<12} {abs(summary[fn]['mean_contrib'])/tot:>6.1%}", flush=True)
    print("=" * 70, flush=True)
    return {**report, "summary": summary, "n_periods": len(per_period)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--universe", default="csi500")
    parser.add_argument("--train-days", type=int, default=252)
    parser.add_argument("--test-days", type=int, default=63)
    parser.add_argument("--step-days", type=int, default=63)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--weighting", default=None, help="覆盖 walk_forward.weighting")
    parser.add_argument("--rebalance-days", type=int, default=None, help="覆盖 select.rebalance_days")
    parser.add_argument("--clamp-cap", type=float, default=None, help="覆盖 ic_clamp_cap（敏感性测试）")
    parser.add_argument("--top-n", type=int, default=None, help="覆盖 select.top_n（生产默认 20）")
    parser.add_argument("--buffer", type=int, default=None, help="覆盖 select.turnover_buffer（生产默认 4）")
    args = parser.parse_args()
    windowing.check_cli(parser, args)

    cfg = _base_cfg(args.config)
    if args.weighting or args.rebalance_days or args.clamp_cap is not None or args.top_n or args.buffer:
        wf = cfg["multifactor"].setdefault("walk_forward", {})
        sel = cfg["multifactor"].setdefault("select", {})
        if args.weighting:
            wf["weighting"] = args.weighting
        if args.rebalance_days is not None:
            sel["rebalance_days"] = args.rebalance_days
        if args.clamp_cap is not None:
            wf["ic_clamp_cap"] = args.clamp_cap
        if args.top_n is not None:
            sel["top_n"] = args.top_n
        if args.buffer is not None:
            sel["turnover_buffer"] = args.buffer

    run_attribution(cfg, args.universe,
                    train_days=args.train_days, test_days=args.test_days,
                    step_days=args.step_days, horizon=args.horizon)


if __name__ == "__main__":
    main()
