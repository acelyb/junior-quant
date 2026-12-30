"""Replay real walk-forward models through daily signals and a share ledger."""

import contextlib
import io
from typing import Any

import numpy as np
import pandas as pd

from jq_framework.backtest import walk_forward
from jq_framework.factors import composite_ml
from jq_framework.signals import ml_model_store
from scripts import audit_common
from tests import ml_replay


def _bars() -> dict[str, pd.DataFrame]:
    """The training leader flattens. Only one name rises at each test close."""
    prices = {}
    for symbol in "ABCDEFGHIJKL":
        level = 88.0 if symbol in ("A", "L") else 100.0
        frame = pd.DataFrame(
            {
                "date": ml_replay.DATES,
                "open": level,
                "close": level,
                "volume": 1000,
            }
        )
        if symbol == "L":
            history = level * 1.02 ** np.arange(1 - ml_replay.TRAIN, 1)
            frame.loc[: ml_replay.TRAIN - 1, "open"] = history
            frame.loc[: ml_replay.TRAIN - 1, "close"] = history
        prices[symbol] = frame
    a = prices["A"]
    a.loc[ml_replay.TRAIN :, "open"] = [89, 99, 100, 101, 102, 103, 100, 100]
    a.loc[ml_replay.TRAIN :, "close"] = [90, 99, 99, 100, 100, 100, 100, 100]
    b = prices["B"]
    b.loc[ml_replay.TRAIN :, "open"] = [100, 100, 100, 100, 103, 101, 102, 103]
    b.loc[ml_replay.TRAIN :, "close"] = [100, 100, 102, 102, 104, 105, 106, 107]
    return prices


class MlAccountReplayTest(ml_replay.ReplayCase):
    """Compare a single holding with its model, orders and daily account."""

    def setUp(self) -> None:
        """Retain the original ensemble for exact comparisons."""
        super().setUp()
        self.prices = _bars()
        self.result, self.nav = self.replay(self.root, self.prices, self.models)

    def test_daily_replay(self) -> None:
        """Compare every score, order and actual book across the refit."""
        tape = self.result["attribution_log"]
        selections = audit_common.selections_by_date(tape["selection_scores"])
        self.assertEqual(
            list(map(pd.Timestamp, selections)), list(ml_replay.DAYS)
        )
        self.assertEqual(list(self.models), [0, 1])
        factors = ml_model_store.build_production_factors(
            self.cfg, read_only=True, verbose=False
        )
        self.assertEqual(len(tape["rebalance_executions"]), 7)
        self.assertEqual(len(tape["rebalance_orders"]), 7)
        targets = "AABABBBB"
        for i, (key, ref) in enumerate(selections.items()):
            with self.subTest(day=i):
                window = i // ml_replay.WINDOW
                target = targets[i]
                # The first open rejects A. Use the hand-derived book even
                # if another assertion in the preceding subtest failed.
                previous = [] if i < 2 else [targets[i - 1]]
                self.assertEqual(ref["window"], window)
                self.assertEqual(ref["previous"], previous)
                self.assertEqual(ref["selected"], [target])
                signal = self.signal(i, window, previous)
                self.assertEqual(signal["target"], [target])
                self.assertEqual(
                    signal["new"], [] if target in previous else [target]
                )
                self.assertEqual(
                    signal["kept"], [target] if target in previous else []
                )
                self.assertEqual(
                    signal["removed"], [s for s in previous if s != target]
                )
                self.assertEqual(list(signal["score"].index), list(self.prices))
                self.assertTrue(np.isfinite(signal["score"]).all())
                self.assertGreater(
                    signal["score"][target], signal["score"].drop(target).max()
                )
                self.assertEqual(signal["stale_days"], i % ml_replay.WINDOW + 1)
                meta = signal["model_meta"]
                self.assertEqual(meta["seeds"], [7, 42])
                columns = ["momentum20", "reversal20"]
                self.assertEqual(meta["feature_names"], columns)
                prefix = {
                    s: df.iloc[: ml_replay.TRAIN + i + 1]
                    for s, df in self.prices.items()
                }
                scores = composite_ml.composite_score_ml(
                    prefix, factors, self.models[window], columns
                )
                pd.testing.assert_series_equal(
                    signal["score"], scores, check_exact=True
                )
                report = audit_common.compare(tape, key, ref, signal)
                self.assertTrue(report["target_match"])
                if i == len(ml_replay.DAYS) - 1:
                    self.assertIsNone(report["execution_date"])
                    self.assertIsNone(report["execution_weights"])
                    self.assertIsNone(report["submitted_weights"])
                    continue
                self.assertEqual(
                    pd.Timestamp(report["execution_date"]),
                    ml_replay.DAYS[i + 1],
                )
                self.assertEqual(report["submitted_weights"], {target: 1.0})
                self.assertEqual(report["max_abs_submitted_weight_diff"], 0.0)
                book = {} if i == 0 else {target: 1.0}
                self.assertEqual(list(report["execution_weights"]), list(book))
                self.assertAlmostEqual(
                    report["max_abs_weight_diff"],
                    float(i == 0),
                    delta=ml_replay.TOL,
                )

    def test_prefix_training(self) -> None:
        """Removing all second-window bars must leave the first model intact."""
        # Row 0 warms up the factors. The last close can mature a label
        # but has no next-day label of its own. Refitting uses all mature rows.
        factors = ml_model_store.build_production_factors(
            self.cfg, read_only=True, verbose=False
        )
        rows = self.result["direction_log"]
        self.assertEqual(len(rows), 2)
        for i, row in enumerate(rows):
            self.assertTrue(row["ml_has_val_set"])
            self.assertEqual(row["ml_status"], "ok")
            days = ml_replay.TRAIN + i * ml_replay.WINDOW - 2
            self.assertEqual(row["ml_n_train"], days * len(self.prices))
            # Withhold the entire test period, including its very first bar.
            train = {
                symbol: df.iloc[: ml_replay.TRAIN + i * ml_replay.WINDOW]
                for symbol, df in self.prices.items()
            }
            independent, _, _ = walk_forward._train_ml_model(
                train,
                factors,
                horizon=1,
                ml_cfg=self.cfg["multifactor"]["walk_forward"]["ml"],
            )
            for original, replay in zip(
                self.models[i].models, independent.models, strict=True
            ):
                self.assertEqual(
                    original.model_to_string(), replay.model_to_string()
                )

        prefix = {
            s: df.iloc[: ml_replay.TRAIN + ml_replay.WINDOW]
            for s, df in self.prices.items()
        }
        models: dict[int, Any] = {}
        root = self.root / "prefix"
        root.mkdir()
        short, nav = self.replay(root, prefix, models)
        self.assertEqual(list(models), [0])
        self.assertEqual(short["direction_log"], rows[:1])
        pd.testing.assert_frame_equal(
            nav, self.nav.iloc[: ml_replay.WINDOW], check_exact=True
        )

    def test_share_ledger(self) -> None:
        """Settle in cash starting from 101, independently of engine weights."""
        # First opening is blocked at 99 after a close of 90. The next
        # opening buys one A at 100 and spends the remaining unit on fees.
        first_b = 101 * 0.98 / (100 * 1.01)
        second_a = first_b * 103 * 0.98 / (102 * 1.01)
        second_b = second_a * 103 * 0.98 / (101 * 1.01)
        balances = [
            101,
            101,
            99,
            first_b * 102,
            second_a * 100,
            second_b * 105,
            second_b * 106,
            second_b * 107,
        ]
        expected = np.array(balances) / 101
        self.assertEqual(list(self.nav.date), list(ml_replay.DAYS))
        np.testing.assert_allclose(
            self.nav.nav, expected, rtol=0, atol=ml_replay.TOL
        )
        self.assertEqual(self.result["n_days"], len(expected))
        self.assertAlmostEqual(
            self.result["max_drawdown"], min(expected) - 1, delta=ml_replay.TOL
        )
        self.assertEqual(self.result["rejected_buys"], 1)
        self.assertEqual(self.result["rejected_sells"], 0)
        fills = self.result["attribution_log"]["open_fills"]
        self.assertEqual(
            [(r["date"], r["symbol"], r["side"], r["price"]) for r in fills],
            [
                (ml_replay.DAYS[2], "A", "buy", 100),
                (ml_replay.DAYS[3], "A", "sell", 101),
                (ml_replay.DAYS[3], "B", "buy", 100),
                (ml_replay.DAYS[4], "B", "sell", 103),
                (ml_replay.DAYS[4], "A", "buy", 102),
                (ml_replay.DAYS[5], "A", "sell", 103),
                (ml_replay.DAYS[5], "B", "buy", 101),
            ],
        )
        swap = 0.98 / 1.01
        np.testing.assert_allclose(
            [r["weight"] for r in fills],
            [100 / 101, 1, swap, 1, swap, 1, swap],
            rtol=0,
            atol=ml_replay.TOL,
        )
        self.assertAlmostEqual(
            self.result["total_cost"],
            1 / 101 + 3 * (0.02 + 0.01 * swap),
            delta=ml_replay.TOL,
        )
        self.assertAlmostEqual(
            self.result["total_return"], expected[-1] - 1, delta=ml_replay.TOL
        )
        for row, start, end in zip(
            self.result["window_reports"],
            [1, expected[3]],
            expected[3::4],
            strict=True,
        ):
            self.assertAlmostEqual(
                row["window_return"], end / start - 1, delta=ml_replay.TOL
            )

    def test_wrong_model_stops(self) -> None:
        """Reject future, stale and incompatible models."""
        mf = self.cfg["multifactor"]
        for window, day, error in [
            (1, 0, "未来模型"),
            (0, 4, "模型陈旧"),
            (0, 0, "因子装配契约"),
        ]:
            if error == "因子装配契约":
                mf["factors"] = dict(reversed(mf["factors"].items()))
            stderr = io.StringIO()
            with (
                contextlib.redirect_stderr(stderr),
                self.assertRaises(SystemExit),
            ):
                self.signal(day, window, [])
            self.assertIn(error, stderr.getvalue())
