"""Shared inputs and evidence checks for single-layer signal replays."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import contextlib
import math
import os

import pandas as pd

from jq_framework.config import loader

TRAIN_DAYS = 252


def arguments() -> argparse.Namespace:
    """Parse the common replay arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--config", help="配置文件，省略时按框架查找顺序加载")
    parser.add_argument("--universe", default="csi500")
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2023-12-31")
    parser.add_argument("--as-of", help="指定有选股归因记录的信号日")
    return parser.parse_args()


@contextlib.contextmanager
def snapshot(args: argparse.Namespace) -> Iterator[None]:
    """Keep nested reads on the requested configuration and frozen cache."""
    overrides = {"QUANT_CACHE_DIR": args.snapshot, "QUANT_STRICT_CACHE": "1"}
    previous = {key: os.environ.get(key) for key in overrides}
    with loader.use_config(args.config):
        try:
            os.environ.update(overrides)
            yield
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def configure(cfg: dict, args: argparse.Namespace, weighting: str) -> str:
    """Pin both paths to the same universe and walk-forward cache key."""
    mf = cfg["multifactor"]
    if (mf.get("layers") or {}).get("enabled"):
        raise SystemExit("同日信号对账仅支持单层组合，不能合并多层调仓记录")
    mf["universe"] = mf["benchmark"] = args.universe
    mf.setdefault("ml_serving", {})["universe"] = args.universe
    mf.setdefault("walk_forward", {})["weighting"] = weighting
    mf.setdefault("backtest", {}).update(start=args.start, end=args.end)
    start = pd.Timestamp(args.start) - pd.Timedelta(days=int(TRAIN_DAYS * 1.6))
    return start.strftime("%Y-%m-%d")


def _timestamp(value: object, field: str) -> pd.Timestamp:
    """Reject missing log timestamps before grouping or comparing records."""
    try:
        stamp = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field}无效: {value!r}") from error
    if pd.isna(stamp):
        raise ValueError(f"{field}缺失")
    return stamp


def selections_by_date(rows: list[dict]) -> dict[str, dict]:
    """Reject incompatible selection inputs before choosing a model."""
    out: dict[str, dict] = {}
    keys: dict[pd.Timestamp, str] = {}
    for row in rows:
        stamp = _timestamp(row["date"], "信号日")
        date = keys.setdefault(stamp, str(row["date"]))
        selected = list(row.get("selected", row.get("selected_scores", {})))
        inputs = {
            "selected": selected,
            "previous": list(row.get("previous") or []),
            "window": row.get("window"),
        }
        entry = out.setdefault(date, {**inputs, "factor_weights": {}})
        for key, value in inputs.items():
            if entry[key] != value:
                raise ValueError(f"回测归因同一日期 {key} 不一致: {date}")
        if row.get("factor") is not None:
            factor = str(row["factor"])
            weight = float(row["weight"])
            weights = entry["factor_weights"]
            if (
                not math.isfinite(weight)
                or weights.setdefault(factor, weight) != weight
            ):
                raise ValueError(f"因子权重异常或冲突: {date} {factor}")
    if not out:
        raise SystemExit(
            "回测没有 selection_scores；请扩大日期区间或检查数据覆盖"
        )
    return out


def resolve_date(requested: str, selections: dict[str, dict]) -> str:
    """Prefer an exact key, otherwise require one match on the calendar day."""
    if requested in selections:
        return requested
    dates = sorted(selections, key=pd.Timestamp)
    span = f"可选范围: {dates[0]}..{dates[-1]}"
    try:
        day = pd.Timestamp(requested)
        if pd.isna(day):
            raise ValueError
    except (ValueError, TypeError) as error:
        raise SystemExit(
            f"as_of={requested!r} 不是合法日期（格式 YYYY-MM-DD）{span}"
        ) from error
    matches = [d for d in dates if pd.Timestamp(d).date() == day.date()]
    if len(matches) > 1:
        raise SystemExit(f"匹配到多个调仓日键: {matches}，请逐字传入其一")
    if not matches:
        raise SystemExit(f"as_of={requested} 不在回测调仓日中，{span}")
    return matches[0]


def _weights(row: dict) -> dict[str, float]:
    """Validate an observed book, including a confirmed empty portfolio."""
    weights = {s: float(w) for s, w in row["weights"].items()}
    if not all(math.isfinite(w) for w in weights.values()):
        raise ValueError("权重包含非有限数值")
    return weights


def _compare(
    signal: dict[str, float], observed: dict[str, float] | None
) -> tuple[dict[str, float] | None, float | None]:
    """Only absent symbols in an observed portfolio have zero weight."""
    if observed is None:
        return None, None
    diff = {
        s: signal.get(s, 0.0) - observed.get(s, 0.0)
        for s in sorted(signal.keys() | observed.keys())
    }
    return diff, max(map(abs, diff.values()), default=0.0)


def compare(tape: dict, as_of: str, ref: dict, signal: dict) -> dict:
    """Match a signal to its own open, never to a later return observation."""
    signal_day = _timestamp(as_of, "信号日")
    executions = [
        row
        for row in tape.get("rebalance_executions", [])
        if _timestamp(row["signal_date"], "信号日") == signal_day
    ]
    if len(executions) > 1:
        raise ValueError(f"同一信号日存在多个执行记录: {as_of}")
    execution_date = None
    submitted = executed = None
    if executions:
        opening = _timestamp(executions[0]["date"], "执行日")
        execution_date = str(executions[0]["date"])
        if opening.normalize() <= signal_day.normalize():
            raise ValueError(f"执行日必须晚于信号日: {execution_date}")
        executed = _weights(executions[0])
        orders = [
            row
            for row in tape.get("rebalance_orders", [])
            if _timestamp(row["date"], "委托日") == opening
        ]
        if len(orders) > 1:
            raise ValueError(
                f"同一执行日存在多个 rebalance_orders: {execution_date}"
            )
        if orders:
            submitted = _weights(orders[0])

    weights = _weights(signal)
    if set(weights) != set(signal["target"]):
        raise ValueError("信号权重与目标名单不一致，无法核对")
    order_diff, order_max = _compare(weights, submitted)
    book_diff, book_max = _compare(weights, executed)
    backtest, target = set(ref["selected"]), set(signal["target"])
    return {
        "as_of": as_of,
        "data_start": signal.get("data_start"),
        "signal_universe": signal.get("universe"),
        "backtest_target": sorted(backtest),
        "signal_target": sorted(target),
        "target_match": backtest == target,
        "missing_from_signal": sorted(backtest - target),
        "extra_in_signal": sorted(target - backtest),
        "signal_weights": weights,
        "signal_weight_sum": sum(weights.values()),
        "submitted_date": execution_date if submitted is not None else None,
        "submitted_weights": submitted,
        "max_abs_submitted_weight_diff": order_max,
        "submitted_weight_diff": order_diff,
        "execution_date": execution_date,
        "execution_weights": executed,
        "max_abs_weight_diff": book_max,
        "weight_diff": book_diff,
        "factor_data_diag": signal.get("factor_data_diag"),
    }
