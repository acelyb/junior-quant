"""Verify that contract switches cannot manufacture extreme trading days."""

import math
import random
import unittest
from unittest import mock

import pandas as pd

from jq_framework.backtest import futures_walk_forward as engine
from tests.futures.test_rollover_pnl import _FixedStrategy


def _portfolio(
    contract: str,
    *,
    last_b: float = 101,
    marked: bool = True,
    prior_rolls: bool = False,
    start: int = 0,
    missing: bool = False,
) -> dict:
    """Settle three days with a final roll in A and an ordinary move in B."""
    dates = pd.bdate_range("2025-01-01", periods=160)
    cfg = {
        "strategies": {"demo": {}},
        "futures": {
            "symbols": ["A0", "B0"],
            "start": dates[start],
            "cost": {"commission": 0.001},
        },
    }

    def frame(symbol: str, **kwargs: object) -> pd.DataFrame:
        prices = [100.0, 102.0] * 77 + [100.0] * 5 + [last_b]
        switches: set[int] = set()
        if symbol == "A":
            if prior_rolls:
                prices = [100.0] * 140 + [150.0] * 5 + [100.0] * 14 + [105.0]
                switches = {140, 145}
            else:
                prices = [100.0] * 159 + [150.0]
                switches = {159}
        result = pd.DataFrame({"date": dates, "close": prices})
        if kwargs.get("contract") == "X0":
            return result
        if missing:
            raise engine.fetcher.DataFetchError("offline")
        if marked:
            result["is_roll"] = result.index.isin(switches)
        if contract == "built":
            result["adj_close"] = result["close"]
            result["adj_return"] = result["close"].pct_change().fillna(0.0)
        return result

    rules = {symbol: {"margin_ratio": 10} for symbol in "AB"}
    strategy = _FixedStrategy()
    strategy.factor_legs = {"demo": _FixedStrategy()}
    with (
        mock.patch.object(engine, "get_futures_main_continuous", frame),
        mock.patch.object(engine, "build_contract_series", frame),
        mock.patch.object(engine, "get_futures_rules", return_value=rules),
        mock.patch.object(
            engine, "build_strategy", return_value=(strategy, "Demo")
        ),
    ):
        return engine.run_futures_portfolio(
            cfg,
            "demo",
            contract=contract,
            weight_method="equal",
            train_days=156 - start,
            test_days=4,
            attribution=True,
            read_only=True,
            verbose=False,
        )


class ExtremeRollTest(unittest.TestCase):
    """Compare the report against price moves after contract changes."""

    def test_keep_other_holding_on_a_roll(self) -> None:
        """A's contract gap cannot remove B's ordinary gain."""
        for contract in ("built", "X0"):
            with self.subTest(contract=contract):
                result = _portfolio(contract, start=8)
                stats = result["stats"]
                self.assertEqual(stats["extreme_days"], 0)
                self.assertEqual(stats["extreme_day_ratio"], 0)
                self.assertEqual(stats["extreme_ret_share"], 0)
                self.assertAlmostEqual(
                    stats["ann_return_ex_extreme"], 1.005**84 - 1, delta=1e-12
                )
                self.assertAlmostEqual(
                    result["nav_df"]["nav"].iloc[-1], 0.999 * 1.005, delta=1e-13
                )
                self.assertAlmostEqual(
                    result["factor_stats"]["demo"]["total_return"],
                    0.005,
                    delta=1e-13,
                )

    def test_other_holding_can_still_trigger(self) -> None:
        """A real spike in B still removes that whole day exactly once."""
        for contract in ("built", "X0"):
            with self.subTest(contract=contract):
                stats = _portfolio(contract, last_b=110)["stats"]
                self.assertEqual(stats["extreme_days"], 1)
                self.assertEqual(stats["extreme_day_ratio"], 1 / 3)
                self.assertEqual(stats["extreme_ret_share"], 1)
                self.assertEqual(stats["ann_return_ex_extreme"], 0)

    def test_training_rolls_do_not_hide_a_later_spike(self) -> None:
        """Two contract switches in training must not hide a real 5% move."""
        for contract in ("built", "X0"):
            with self.subTest(contract=contract):
                stats = _portfolio(contract, prior_rolls=True)["stats"]
                self.assertEqual(stats["extreme_days"], 1)
                self.assertEqual(stats["ann_return_ex_extreme"], 0)

    def test_missing_roll_information_keeps_observed_move(self) -> None:
        """Do not guess a roll when auxiliary records lack the flag."""
        stats = _portfolio("X0", marked=False)["stats"]
        self.assertEqual(stats["extreme_days"], 1)
        self.assertAlmostEqual(stats["total_return"], 0.999 * 1.255 - 1)

    def test_unavailable_roll_source_keeps_existing_fallback(self) -> None:
        """An optional cache miss keeps the same returns and diagnostics."""
        expected = _portfolio("X0", marked=False)["stats"]
        with self.assertLogs(engine.__name__, level="WARNING"):
            actual = _portfolio("X0", missing=True)["stats"]
        self.assertEqual(actual, expected)


class ExtremeHistoryTest(unittest.TestCase):
    """Use an independent trailing order statistic to check the threshold."""

    def test_missing_sample_does_not_extend_window(self) -> None:
        """A switch must leave a gap in a three-row window."""
        roi = pd.Series([1, 1, 1, 50, 2, 3, 4, 5], dtype=float)
        mask = pd.Series([True], index=[3])
        flags = engine.extreme_day_mask(
            roi, window=3, min_obs=3, roll_mask=mask
        )
        self.assertEqual(flags.tolist(), [False] * 7 + [True])

    def test_sparse_mask_uses_dates_and_preserves_inputs(self) -> None:
        """A shuffled subset and a date outside the price range are valid."""
        dates = pd.bdate_range("2025-02-03", periods=7)
        roi = pd.Series([1, 1, 1, 20, -2, 3], index=dates[:6], dtype=float)
        mask = pd.Series([True, True, False], index=dates[[6, 3, 5]])
        before = roi.copy(), mask.copy()
        flags = engine.extreme_day_mask(
            roi, window=3, min_obs=2, roll_mask=mask
        )
        self.assertEqual(flags.tolist(), [False] * 4 + [True, True])
        pd.testing.assert_series_equal(roi, before[0])
        pd.testing.assert_series_equal(mask, before[1])

    def test_strict_threshold_and_invalid_returns(self) -> None:
        """A tie, a missing return or a nonfinite return cannot trigger."""
        values = pd.Series([1, 1, -1, math.nan, math.inf, -math.inf, 2])
        flags = engine.extreme_day_mask(values, min_obs=2)
        self.assertEqual(flags.tolist(), [False] * 6 + [True])

    def test_generated_history_and_future_invariance(self) -> None:
        """Sort valid prior values by hand, retaining the original row span."""
        rng = random.Random(20053)
        values = [rng.randint(-100, 100) / 1024 for _ in range(360)]
        rolls = [rng.random() < 0.15 for _ in values]
        expected = []
        for i, value in enumerate(values):
            history = sorted(
                abs(values[j]) for j in range(max(0, i - 24), i) if not rolls[j]
            )
            if rolls[i] or len(history) < 18:
                expected.append(False)
                continue
            lower, remainder = divmod(3 * (len(history) - 1), 4)
            threshold = history[lower] + remainder / 4 * (
                history[lower + 1] - history[lower]
            )
            expected.append(abs(value) > threshold)
        for length in (180, 360):
            flags = engine.extreme_day_mask(
                pd.Series(values[:length]),
                0.75,
                24,
                18,
                roll_mask=pd.Series(rolls),
            )
            self.assertEqual(flags.tolist(), expected[:length])
