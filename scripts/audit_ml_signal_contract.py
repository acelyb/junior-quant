"""Replay one historical ML model and compare it with the same-date backtest.

The model is captured from the exact walk-forward window and saved under a
temporary directory.  The daily signal then loads that artifact through the
normal contract checks; production model directories are never touched.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jq_framework.backtest.walk_forward import run_walk_forward
from jq_framework.config.loader import load_config
from jq_framework.signals import ml_model_store
from jq_framework.signals.daily_portfolio import run_daily_portfolio
from jq_framework.signals.ml_model_store import save_model_artifact
from scripts import audit_common as audit


def _default_as_of(selections: dict[str, dict], rows: list[dict]) -> str:
    """Prefer linked signals. Older logs can only guide date choice."""
    executed = {
        pd.Timestamp(r["signal_date"]) for r in rows if "signal_date" in r
    }
    if executed:
        eligible = [d for d in selections if pd.Timestamp(d) in executed]
    else:
        dates = [
            pd.Timestamp(r["date"]).normalize()
            for r in rows
            if r.get("phase") == "intraday"
        ]
        latest = max(dates, default=pd.NaT)
        eligible = [
            d for d in selections if pd.Timestamp(d).normalize() < latest
        ]
    return max(eligible or list(selections), key=pd.Timestamp)


def main() -> None:
    """Replay a window under a temporary model root and a read-only cache."""
    args = audit.arguments()
    with (
        audit.snapshot(args),
        tempfile.TemporaryDirectory(prefix="ml_signal_audit_") as tmp_root,
    ):
        cfg = load_config(args.config)
        start = audit.configure(cfg, args, "ml")
        mf = cfg["multifactor"]
        horizon = ml_model_store.serving_horizon(cfg)
        model_dirs: dict[int, str] = {}
        train_ends: dict[int, str] = {}

        def capture_model(
            *,
            window: int,
            model: object,
            feature_names: list[str],
            train_end: pd.Timestamp,
        ) -> None:
            """Write each model before training the next window."""
            model_dir = Path(tmp_root) / f"window_{window:03d}"
            train_ends[window] = str(pd.Timestamp(train_end).date())
            meta = {
                "horizon": horizon,
                "data_end": train_ends[window],
                "train_start": start,
                "universe": args.universe,
                "benchmark": args.universe,
                "industry_neutral": bool(mf.get("industry_neutral", False)),
                "n_features": len(feature_names),
                "factor_specs": ml_model_store._factor_spec_list(cfg),
            }
            save_model_artifact(
                model, list(feature_names), meta, str(model_dir)
            )
            model_dirs[window] = str(model_dir)

        wf = run_walk_forward(
            cfg,
            universe=args.universe,
            train_days=audit.TRAIN_DAYS,
            test_days=63,
            step_days=63,
            horizon=horizon,
            attribution=True,
            verbose=False,
            read_only=True,
            model_callback=capture_model,
        )
        tape = wf.get("attribution_log") or {}
        selections = audit.selections_by_date(tape.get("selection_scores", []))
        executions = tape.get(
            "rebalance_executions", tape.get("daily_returns", [])
        )
        as_of = audit.resolve_date(
            args.as_of or _default_as_of(selections, executions), selections
        )
        ref = selections[as_of]
        window = int(ref["window"])
        if window not in model_dirs:
            raise SystemExit(
                f"回测窗口 {window} 没有可用 ML 模型，可能训练退化"
            )

        # Relax freshness only for this replay of the captured historical model.
        mf["ml_serving"].update(
            models_dir=model_dirs[window],
            max_age_days=10000,
            max_stale_calendar_days=10000,
        )
        signal = run_daily_portfolio(
            cfg,
            prev_holdings=ref["previous"],
            weighting="ml",
            verbose=False,
            read_only=True,
            as_of=as_of,
            data_start=start,
        )
        result = {
            "snapshot": args.snapshot,
            "universe": args.universe,
            "window": window,
            "model_data_end": train_ends[window],
            "horizon": horizon,
            **audit.compare(tape, as_of, ref, signal),
        }
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
