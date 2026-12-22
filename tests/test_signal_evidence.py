"""Check signal audits with an isolated model and synthetic trade logs."""

import contextlib
import io
import json
import os
from pathlib import Path
import sys
from types import ModuleType
from typing import Any
import unittest
from unittest import mock

import pandas as pd

from scripts import audit_common
from scripts import audit_ml_signal_contract as ml
from scripts import audit_signal_contract as static


class SignalEvidenceTest(unittest.TestCase):
    """Compare signal, submitted order and post-open holdings separately."""

    def setUp(self) -> None:
        """The next session is empty. A later session holds another stock."""
        self.selection = {
            "date": pd.Timestamp("2024-01-05"),
            "window": 0,
            "selected": ["A"],
            "previous": ["B"],
            "factor": "price",
            "weight": 1.0,
        }
        self.tape: dict[str, list[dict]] = {
            "selection_scores": [self.selection],
            "rebalance_orders": [
                {"date": "2024-01-08", "weights": {"A": 1.0}},
                {"date": "2024-01-09", "weights": {"C": 1.0}},
            ],
            "rebalance_executions": [
                {
                    "signal_date": "2024-01-05",
                    "date": "2024-01-08",
                    "weights": {},
                }
            ],
            "daily_returns": [
                {
                    "date": "2024-01-09",
                    "symbol": "C",
                    "phase": "intraday",
                    "weight": 1.0,
                }
            ],
        }
        self.signal: dict = {"target": ["A"], "weights": {"A": 1.0}}

    def replay(self, module: ModuleType, date: str = "2024-01-05") -> dict:
        """Run a real command entry point with both data sources replaced."""
        cfg = {
            "multifactor": {
                "backtest": {},
                "walk_forward": {},
                "ml_serving": {"horizon": 5},
                "factors": {},
            }
        }
        run = {
            "attribution_log": self.tape,
            "window_reports": [{"window": 0, "train_end": "2023-12-31"}],
        }

        def backtest(*args: Any, **kwargs: Any) -> dict:
            self.assertEqual(os.environ["QUANT_CACHE_DIR"], "sample")
            self.assertEqual(os.environ["QUANT_STRICT_CACHE"], "1")
            self.assertEqual(
                Path(os.environ["JQ_CONFIG"]),
                Path("configs/example.yaml").resolve(),
            )
            if module is ml:
                kwargs["model_callback"](
                    window=0,
                    model=None,
                    feature_names=[],
                    train_end="2023-12-31",
                )
            return run

        argv = [
            "audit",
            "--snapshot",
            "sample",
            "--config",
            "configs/example.yaml",
        ]
        if date:
            argv.extend(["--as-of", date])
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch.dict(os.environ, {"JQ_CONFIG": "ignored.yaml"}),
            mock.patch.object(module, "load_config", return_value=cfg),
            mock.patch.object(
                module, "run_walk_forward", side_effect=backtest
            ) as walk,
            mock.patch.object(
                module, "run_daily_portfolio", return_value=self.signal
            ) as daily,
            mock.patch.object(ml, "save_model_artifact") as save,
            contextlib.redirect_stdout(io.StringIO()) as stdout,
        ):
            module.main()
            self.assertEqual(os.environ["JQ_CONFIG"], "ignored.yaml")
            self.assertTrue(daily.call_args.kwargs["read_only"])
            self.assertEqual(daily.call_args.kwargs["prev_holdings"], ["B"])
            if module is ml:
                self.assertEqual(walk.call_args.kwargs["horizon"], 5)
                self.assertEqual(save.call_args.args[2]["horizon"], 5)
                self.assertFalse(Path(save.call_args.args[3]).exists())
            return json.loads(stdout.getvalue())

    def test_empty_book_does_not_borrow_later_holdings(self) -> None:
        """A rejected basket has an observed, empty post-open book."""
        for module in (ml, static):
            with self.subTest(module=module.__name__):
                result = self.replay(module)
                self.assertEqual(result["execution_date"][:10], "2024-01-08")
                self.assertEqual(result["execution_weights"], {})
                self.assertEqual(result["max_abs_submitted_weight_diff"], 0)
                self.assertEqual(result["weight_diff"], {"A": 1.0})

    def test_no_record_does_not_mean_zero(self) -> None:
        """Neither future daily returns nor unrelated orders supply evidence."""
        self.tape["rebalance_executions"] = []
        for module in (ml, static):
            with self.subTest(module=module.__name__):
                result = self.replay(module)
                self.assertTrue(result["target_match"])
                self.assertIsNone(result["execution_date"])
                self.assertIsNone(result["max_abs_weight_diff"])
                self.assertIsNone(result["max_abs_submitted_weight_diff"])
                self.assertIsNone(result["weight_diff"])

    def test_missing_order_is_distinct_from_empty_order(self) -> None:
        """Report the realized portfolio even when the submission is absent."""
        self.tape["rebalance_orders"] = []
        result = self.replay(ml)
        self.assertIsNone(result["submitted_date"])
        self.assertIsNone(result["max_abs_submitted_weight_diff"])
        self.assertEqual(result["max_abs_weight_diff"], 1.0)

    def test_duplicate_execution_and_nonfinite_weights_stop(self) -> None:
        """Do not silently select the last record or publish invalid JSON."""
        entries = self.tape["rebalance_executions"]
        entries.append(entries[0])
        with self.assertRaisesRegex(ValueError, "执行"):
            self.replay(static)
        entries.pop()
        self.signal["weights"] = {"A": float("nan")}
        with self.assertRaisesRegex(ValueError, "权重"):
            self.replay(ml)

    def test_ambiguous_and_invalid_dates_stop(self) -> None:
        """Only an exact timestamp can distinguish two same-day signals."""
        keys: dict[str, dict] = {"2024-01-05 09:30": {}, "2024-01-05 15:00": {}}
        for date in ("2024-01-05", "2024-01-01", "bad-date", "NaT"):
            with self.subTest(date=date), self.assertRaises(SystemExit):
                audit_common.resolve_date(date, keys)
        exact = "2024-01-05 15:00"
        self.assertEqual(audit_common.resolve_date(exact, keys), exact)

    def test_equivalent_dates_cannot_hide_conflicting_holdings(self) -> None:
        """Compare timestamp and text representations of the same instant."""
        self.tape["selection_scores"].append(
            {**self.selection, "date": "2024-01-05", "previous": []}
        )
        with self.assertRaisesRegex(ValueError, "previous"):
            self.replay(static)

    def test_invalid_execution_date_is_not_an_observation(self) -> None:
        """Do not compare weights if the execution date is unknown."""
        for date in (None, "NaT", "2024-01-05", "2024-01-04"):
            self.tape["rebalance_executions"][0]["date"] = date
            with (
                self.subTest(date=date),
                self.assertRaisesRegex(ValueError, "执行日"),
            ):
                self.replay(ml)

    def test_target_without_weights_is_not_a_confirmed_empty_book(self) -> None:
        """Missing weights for selected names must not yield zero error."""
        self.signal["weights"] = {}
        with self.assertRaisesRegex(ValueError, "权重"):
            self.replay(static)

    def test_duplicate_submission_is_ambiguous(self) -> None:
        """Two orders for one opening cannot be silently merged."""
        orders = self.tape["rebalance_orders"]
        orders.append(orders[0])
        with self.assertRaisesRegex(ValueError, "rebalance_orders"):
            self.replay(ml)

    def test_conflicting_inputs_stop_before_replay(self) -> None:
        """One signal cannot have two windows or two previous portfolios."""
        change: dict
        for change in ({"previous": []}, {"window": 1}, {"weight": 2.0}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.tape["selection_scores"] = [
                    self.selection,
                    {**self.selection, **change},
                ]
                self.replay(static)

    def test_default_ml_date_requires_an_associated_execution(self) -> None:
        """A later daily return does not confirm the last signal."""
        self.tape["selection_scores"].append(
            {**self.selection, "date": "2024-01-08"}
        )
        self.assertEqual(self.replay(ml, date="")["as_of"][:10], "2024-01-05")
