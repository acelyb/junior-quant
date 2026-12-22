"""Compare a daily signal with the same walk-forward selection.

The audit is deliberately static and read-only.  It uses one fixed snapshot,
one cutoff date, and the prior holdings captured by the backtest attribution
log so turnover-buffer semantics are compared instead of being silently
replaced by an empty portfolio.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jq_framework.backtest.walk_forward import run_walk_forward
from jq_framework.config.loader import load_config
from jq_framework.signals.daily_portfolio import run_daily_portfolio
from scripts import audit_common as audit


def main() -> None:
    """Replay the last selection or an explicitly requested signal day."""
    args = audit.arguments()
    with audit.snapshot(args):
        cfg = load_config(args.config)
        start = audit.configure(cfg, args, "static")
        wf = run_walk_forward(
            cfg,
            universe=args.universe,
            train_days=audit.TRAIN_DAYS,
            test_days=63,
            step_days=63,
            attribution=True,
            verbose=False,
            read_only=True,
        )
        tape = wf.get("attribution_log") or {}
        selections = audit.selections_by_date(tape.get("selection_scores", []))
        as_of = audit.resolve_date(
            args.as_of or max(selections, key=pd.Timestamp), selections
        )
        ref = selections[as_of]
        signal = run_daily_portfolio(
            cfg,
            prev_holdings=ref["previous"],
            weighting="static",
            verbose=False,
            read_only=True,
            as_of=as_of,
            data_start=start,
            factor_weights=ref["factor_weights"],
        )
        result = {
            "snapshot": args.snapshot,
            "universe": args.universe,
            "previous_n": len(ref["previous"]),
            "factor_weights": ref["factor_weights"],
            "tradability": signal.get("tradability", {}),
            **audit.compare(tape, as_of, ref, signal),
        }
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
