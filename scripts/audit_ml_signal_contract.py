"""Replay one historical ML model and compare it with the same-date backtest.

The model is captured from the exact walk-forward window and saved under a
temporary directory.  The daily signal then loads that artifact through the
normal contract checks; production model directories are never touched.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jq_framework.backtest.walk_forward import run_walk_forward
from jq_framework.config.loader import load_config
from jq_framework.signals.daily_portfolio import run_daily_portfolio
from jq_framework.signals.ml_model_store import _factor_spec_list, save_model_artifact


def _selection_by_date(rows: list[dict]) -> dict[str, dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[str(row["date"])].append(row)
    out = {}
    for date, items in grouped.items():
        first = items[0]
        selected = list(first.get("selected") or first.get("selected_scores", {}).keys())
        previous = list(first.get("previous") or [])
        if any(list(x.get("selected") or x.get("selected_scores", {}).keys()) != selected
               for x in items[1:]):
            raise ValueError(f"回测归因同一日期 selected 不一致: {date}")
        out[date] = {"selected": selected, "previous": previous,
                     "window": first.get("window")}
    return out


def _default_as_of(selections: dict[str, dict], daily_rows: list[dict]) -> str:
    """Choose the latest selection date with a subsequent intraday execution."""
    execution_dates = sorted({str(row["date"]) for row in daily_rows
                               if row.get("phase") == "intraday"})
    eligible = [date for date in selections
                if any(exec_date > date for exec_date in execution_dates)]
    return max(eligible or list(selections))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--config", default="private/configs/config.yaml")
    ap.add_argument("--universe", default="csi500")
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--end", default="2023-12-31")
    ap.add_argument("--as-of", default=None,
                    help="信号日；缺省取回测归因里的最后一个调仓日")
    args = ap.parse_args()

    os.environ["QUANT_CACHE_DIR"] = args.snapshot
    os.environ["QUANT_STRICT_CACHE"] = "1"
    cfg = load_config(args.config)
    mf = cfg["multifactor"]
    mf["universe"] = args.universe
    mf["benchmark"] = args.universe
    mf.setdefault("ml_serving", {})["universe"] = args.universe
    mf["walk_forward"]["weighting"] = "ml"
    mf["backtest"]["start"] = args.start
    mf["backtest"]["end"] = args.end

    # Each window gets an isolated artifact root.  The callback writes the
    # model immediately, so no collection of LightGBM objects grows in RAM.
    with tempfile.TemporaryDirectory(prefix="ml_signal_audit_") as tmp_root:
        model_dirs: dict[int, str] = {}

        def capture_model(*, window, model, feature_names, train_end):
            model_dir = Path(tmp_root) / f"window_{int(window):03d}"
            meta = {
                "horizon": int((mf.get("ml_serving", {}) or {}).get("horizon", 10)),
                "data_end": str(pd.Timestamp(train_end).date()),
                "train_start": str(pd.Timestamp(args.start)
                                    - pd.Timedelta(days=int(252 * 1.6)))[:10],
                "universe": args.universe,
                "benchmark": args.universe,
                # P1-13：审计 artifact 显式记录中性化开关（此路径不经
                # build_production_factors，进程内上下文不可用）
                "industry_neutral": bool(mf.get("industry_neutral", False)),
                "n_features": len(feature_names),
                "factor_specs": _factor_spec_list(cfg),
            }
            save_model_artifact(model, list(feature_names), meta, str(model_dir))
            model_dirs[int(window)] = str(model_dir)

        wf = run_walk_forward(cfg, universe=args.universe, train_days=252,
                              test_days=63, step_days=63, attribution=True,
                              verbose=False, read_only=True,
                              model_callback=capture_model)
        selections = _selection_by_date(
            (wf.get("attribution_log") or {}).get("selection_scores", []))
        if not selections:
            raise SystemExit("回测没有 selection_scores；请扩大日期区间或检查数据覆盖")
        daily = (wf.get("attribution_log") or {}).get("daily_returns", [])
        as_of = args.as_of or _default_as_of(selections, daily)
        if as_of not in selections:
            # P1-9：键可能是 'YYYY-MM-DD 00:00:00'（str(Timestamp)），用户传
            # 'YYYY-MM-DD' 会精确匹配失败 → 按日历日归一化匹配，消除格式死路。
            # 复审 C-P2-9：非法日期干净 SystemExit；多匹配列出候选。
            try:
                norm = str(pd.Timestamp(as_of).date())
            except (ValueError, TypeError):
                raise SystemExit(
                    f"as_of={as_of!r} 不是合法日期（格式 YYYY-MM-DD）；可选范围: "
                    f"{sorted(selections)[0]}..{sorted(selections)[-1]}")
            cand = [k for k in selections if str(pd.Timestamp(k).date()) == norm]
            if len(cand) == 1:
                as_of = cand[0]
            elif len(cand) > 1:
                raise SystemExit(f"as_of={as_of} 匹配到多个调仓日键: {cand}；请逐字传入其一")
            else:
                raise SystemExit(f"as_of={as_of} 不在回测调仓日中，可选范围: "
                                 f"{sorted(selections)[0]}..{sorted(selections)[-1]}")
        ref = selections[as_of]
        window = int(ref["window"])
        model_dir = model_dirs.get(window)
        if model_dir is None:
            raise SystemExit(f"回测窗口 {window} 没有可用 ML 模型，可能训练退化")

        # The walk-forward model is intentionally older than the execution
        # date.  This is historical replay, so freshness is measured from
        # as_of and relaxed only inside this isolated config object.
        ms = mf["ml_serving"]
        ms["models_dir"] = model_dir
        ms["max_age_days"] = 10000
        ms["max_stale_calendar_days"] = 10000
        fetch_start = (pd.Timestamp(args.start)
                        - pd.Timedelta(days=int(252 * 1.6))).strftime("%Y-%m-%d")
        signal = run_daily_portfolio(cfg, prev_holdings=ref["previous"],
                                     weighting="ml", verbose=False,
                                     read_only=True, as_of=as_of,
                                     data_start=fetch_start)

        exec_dates = sorted({str(x["date"]) for x in daily if str(x["date"]) > as_of
                             and x.get("phase") == "intraday"})
        execution_date = exec_dates[0] if exec_dates else None
        execution_weights = {}
        submitted_weights = {}
        submitted_date = None
        submitted_orders = (wf.get("attribution_log") or {}).get("rebalance_orders", [])
        if execution_date:
            submitted = [row for row in submitted_orders
                         if str(row["date"]) == execution_date]
            if len(submitted) > 1:
                raise SystemExit(f"回测同一执行日存在多个 rebalance_orders: {execution_date}")
            if submitted:
                submitted_date = execution_date
                submitted_weights = {
                    symbol: float(weight)
                    for symbol, weight in submitted[0]["weights"].items()
                }
        if execution_date:
            execution_weights = {
                x["symbol"]: float(x["weight"])
                for x in daily if str(x["date"]) == execution_date
                and x.get("phase") == "intraday"
            }
        signal_weights = {s: float(w) for s, w in signal.get("weights", {}).items()}
        submitted_common = set(submitted_weights) | set(signal_weights)
        submitted_diff = {
            s: signal_weights.get(s, 0.0) - submitted_weights.get(s, 0.0)
            for s in sorted(submitted_common)
        }
        common = set(execution_weights) | set(signal_weights)
        weight_diff = {s: signal_weights.get(s, 0.0) - execution_weights.get(s, 0.0)
                       for s in sorted(common)}
        bt_set, sig_set = set(ref["selected"]), set(signal["target"])
        result = {
            "snapshot": args.snapshot,
            "universe": args.universe,
            "signal_universe": signal.get("universe"),
            "as_of": as_of,
            "data_start": signal.get("data_start"),
            "window": window,
            "model_data_end": str(pd.Timestamp(
                wf["window_reports"][window]["train_end"]).date()),
            "backtest_target": sorted(bt_set),
            "signal_target": sorted(sig_set),
            "target_match": bt_set == sig_set,
            "missing_from_signal": sorted(bt_set - sig_set),
            "extra_in_signal": sorted(sig_set - bt_set),
            "signal_weight_sum": sum(signal_weights.values()),
            "submitted_date": submitted_date,
            "submitted_weights": submitted_weights,
            "max_abs_submitted_weight_diff": max(
                (abs(x) for x in submitted_diff.values()), default=0.0),
            "submitted_weight_diff": submitted_diff,
            "execution_date": execution_date,
            "max_abs_weight_diff": max((abs(x) for x in weight_diff.values()),
                                        default=0.0),
            "weight_diff": weight_diff,
            # 复审 B-P2-4：因子数据降级/覆盖率进审计 JSON（降级可能是差异根因）
            "factor_data_diag": signal.get("factor_data_diag"),
        }
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
