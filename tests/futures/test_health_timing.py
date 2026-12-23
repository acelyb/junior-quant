"""Check the timing of daily futures factor health diagnostics."""

import math
import random
import statistics
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from scripts import futures_factor_health as health

# NAV reconstruction and rolling variance round differently from the ledger.
_RETURN_TOL = 1e-13
_IR_TOL = 1e-11


def _window(returns: list[float], start: int = 0) -> pd.DataFrame:
    """Build closes after each settlement, excluding the initial capital."""
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=len(returns))
            + pd.Timedelta(days=start),
            "nav": np.cumprod(1.0 + np.asarray(returns)),
        }
    )


def _ir(returns: list[float]) -> float:
    """Annualize a direct ledger using population standard deviation."""
    return (
        statistics.mean(returns) / statistics.pstdev(returns) * math.sqrt(252)
    )


class HealthTimingTest(unittest.TestCase):
    """Verify each window independently, including its first settlement."""

    def test_window_score_includes_first_loss(self) -> None:
        """The first loss is larger than both subsequent gains combined."""
        self.assertLess(health._window_score(_window([-0.1, 0.01, 0.02])), 0)
        self.assertGreater(health._window_score(_window([0.05, -0.01])), 0)
        for values in ([0.05], [0.0] * 5, [0.01] * 5):
            self.assertEqual(health._window_score(_window(values)), 0.0)

    def test_first_return_at_each_reset_and_different_calendars(self) -> None:
        """A missing common date must not turn two moves into one."""
        first = _window([0.05, 0.20, -0.03, 0.01])
        other = _window([-0.04, 0.02, 0.08, 0.03]).drop(index=1)
        reset = _window([-0.02, 0.01, 0.06], start=10)
        pairs = health._aligned_window_returns(
            [first, None, reset], [other, first, reset]
        )
        self.assertEqual(len(pairs), 2)
        np.testing.assert_allclose(
            pairs[0]["fac"], [0.05, -0.03, 0.01], atol=_RETURN_TOL, rtol=0
        )
        np.testing.assert_allclose(
            pairs[1]["ref"], [-0.02, 0.01, 0.06], atol=_RETURN_TOL, rtol=0
        )

    def test_first_returns_count_toward_diagnostic_minimum(self) -> None:
        """Six windows of ten returns meet both the local and total minima."""
        ref = [-0.01, 0.01] * 5
        candidate = [0.002 + 0.5 * value for value in ref]
        series = {
            "a": [_window(candidate, 12 * i) for i in range(6)],
            "b": [_window(ref, 12 * i) for i in range(6)],
        }
        residual = health.residual_check(series, "a", "b")
        self.assertIsNotNone(residual)
        self.assertAlmostEqual(residual["resid_beta"], 0.5, delta=_RETURN_TOL)
        self.assertAlmostEqual(
            residual["resid_ann"], 1.002**252 - 1, delta=_IR_TOL
        )
        tail = health.tail_check(series, "a", "b", q=0.5)
        self.assertEqual(tail["tail_cond_neg"], 1.0)
        self.assertEqual(tail["tail_lift"], 0.5)

    def test_unusable_reference_and_short_tail(self) -> None:
        """Do not estimate a slope without variation or publish a tiny tail."""
        values = _window([0.0001 * i for i in range(60)])
        series = {"a": [values], "b": [_window([0.01] * 60)]}
        self.assertIsNone(health.residual_check(series, "a", "b"))
        self.assertIsNone(health.tail_check(series, "a", "b"))
        series["b"] = [_window([0.01, -0.01] * 30, start=100)]
        self.assertIsNone(health.residual_check(series, "a", "b"))

    def test_card_tail_includes_first_loss_in_ten_windows(self) -> None:
        """The worst 5% are exactly the first ten losses across 200 days."""
        daily = [-0.02] + [0.002] * 19
        windows = []
        for start in range(0, 200, 20):
            frame = _window(daily, start).rename(columns={"nav": "tsmom"})
            frame["other"] = frame["tsmom"]
            windows.append({"factor_attr_log": frame.to_dict("records")})
        stats = {"total_return": (0.98 * 1.002**19) ** 10 - 1, "sharpe": 1.0}
        engine = {
            "per_window": windows,
            "factor_stats": {"tsmom": stats, "other": stats},
        }
        cfg = {"futures": {"factor_health": {"factors": ["tsmom", "other"]}}}
        with mock.patch.object(
            health, "run_futures_portfolio", return_value=engine
        ):
            card = health.health_card(
                cfg, 20, 21, 21, "built", "equal", read_only=True
            ).set_index("factor")
        self.assertEqual(card.at["other", "resid_beta"], 1.0)
        self.assertEqual(card.at["other", "resid_sharpe"], 0.0)
        self.assertEqual(card.at["other", "tail_cond_neg"], 1.0)
        self.assertEqual(card.at["other", "tail_lift"], 0.95)

    def test_shock_cannot_reduce_its_own_weight(self) -> None:
        """Equal past moves imply equal weights on the first divergent day."""
        a = _window([0, 0.01, -0.01, 0, 0.20, -0.02])
        b = _window([0, 0.01, -0.01, 0, 0.01, -0.02])
        actual = health._combo_ir([[a], [b]], ("a", "b"), rvol_window=3)
        # First three days warm up. Both lose 2% on the last day.
        expected = _ir([0.0, 0.105, -0.02])
        self.assertAlmostEqual(actual, expected, delta=_IR_TOL)

    def test_daily_weights_ignore_today_and_all_later_returns(self) -> None:
        """A shock first reaches the weights on the next trading day."""
        returns = pd.DataFrame({"a": [0.0, 0.01, -0.01] * 3})
        returns["b"] = returns["a"]
        before = health._inverse_vol_weights(returns, 3)
        returns.loc[4, "a"] = 0.20
        after = health._inverse_vol_weights(returns, 3)
        pd.testing.assert_frame_equal(before.iloc[:5], after.iloc[:5])
        self.assertEqual(after.loc[4, "a"], 0.5)
        self.assertLess(after.loc[5, "a"], 0.1)
        self.assertAlmostEqual(after.loc[8, "a"], 0.5, delta=_RETURN_TOL)

    def test_empty_missing_and_flat_windows(self) -> None:
        """A new window cannot use the previous history for its warm-up."""
        flat = _window([0.0] * 8)
        short = _window([0.01, -0.02, 0.01, 0.02])
        series = [[None, flat, short], [None, None, None]]
        self.assertEqual(health._combo_ir([], ()), 0.0)
        self.assertEqual(
            health._combo_ir(series, ("a", "b"), rvol_window=3), 0.0
        )
        self.assertEqual(health._combo_ir([[flat]], ("a",), rvol_window=3), 0.0)
        self.assertEqual(
            health._combo_ir([[short, short]], ("a",), rvol_window=3), 0.0
        )
        self.assertEqual(
            health._aligned_window_returns([short.iloc[:2]], [short]), []
        )

    def test_first_day_decides_window_sign_in_public_report(self) -> None:
        """The first loss flips the sign even with two later gains."""
        window = _window([-0.10, 0.01, 0.02])
        log = window.rename(columns={"nav": "a"}).to_dict("records")
        engine = {
            "per_window": [{"factor_attr_log": log}],
            "factor_stats": {"a": {"total_return": -0.07282, "sharpe": -1.0}},
        }
        cfg = {"futures": {"factor_health": {"factors": ["a"]}}}
        with mock.patch.object(
            health, "run_futures_portfolio", return_value=engine
        ):
            report = health.health_card(
                cfg, 20, 4, 4, "X0", "equal", read_only=True
            )
        self.assertEqual(report.at[0, "win_pos_ratio"], 0.0)
        self.assertEqual(report.at[0, "windows"], 1)

    def test_seeded_multiwindow_ledger_and_drop(self) -> None:
        """Recalculate every weight from prior raw returns using statistics."""
        rng = random.Random(16037)
        windows: list[list[pd.DataFrame]] = [[], [], []]
        names = ("a", "b", "c")
        expected: dict[str | None, list[float]] = {
            key: [] for key in (None, *names)
        }
        for window in range(4):
            daily = [
                [rng.uniform(-0.02, 0.03) for _ in range(40)] for _ in names
            ]
            for series, values in zip(windows, daily, strict=True):
                series.append(_window(values, start=window * 45))
            raw = pd.DataFrame(dict(zip(names, daily, strict=True)))
            weights = health._inverse_vol_weights(raw, 16)
            self.assertTrue(weights.iloc[:4].eq(0).all().all())
            for day in range(4, 40):
                budgets = [
                    1 / statistics.stdev(values[max(0, day - 16) : day])
                    for values in daily
                ]
                for i, budget in enumerate(budgets):
                    self.assertAlmostEqual(
                        weights.iloc[day, i],
                        budget / sum(budgets),
                        delta=_RETURN_TOL,
                        msg=f"window={window}, day={day}, factor={names[i]}",
                    )
                for drop, ledger in expected.items():
                    ledger.append(
                        sum(
                            budgets[i] * daily[i][day]
                            for i, name in enumerate(names)
                            if name != drop
                        )
                        / sum(budgets)
                    )
        for drop, ledger in expected.items():
            with self.subTest(drop=drop):
                actual = health._combo_ir(windows, names, drop, rvol_window=16)
                self.assertAlmostEqual(actual, _ir(ledger), delta=_IR_TOL)

    def test_opposite_legs_do_not_amplify_roundoff(self) -> None:
        """An exactly hedged pair has zero IR and no residual signal."""
        rng = random.Random(16038)
        daily = [rng.uniform(-0.02, 0.02) for _ in range(100)]
        long = _window(daily)
        short = _window([-value for value in daily])
        self.assertEqual(health._combo_ir([[long], [short]], ("a", "b")), 0.0)
        residual = health.residual_check({"a": [long], "b": [short]}, "a", "b")
        self.assertEqual(residual["resid_sharpe"], 0.0)
        self.assertAlmostEqual(residual["resid_ann"], 0.0, delta=_IR_TOL)
        self.assertAlmostEqual(residual["resid_beta"], -1.0, delta=_RETURN_TOL)

    def test_small_real_returns_still_count(self) -> None:
        """A small but measurable return stream must keep its sign."""
        values = [1e-9, -2e-9, 3e-9] * 30
        self.assertGreater(health._combo_ir([[_window(values)]], ("a",)), 0.0)

    def test_report_uses_first_settlement_and_prior_volatility(self) -> None:
        """Check public decisions while preserving the engine statistics."""
        a = [0.01, -0.01, 0.0] * 5 + [0.20, -0.02]
        b = a[:15] + [0.01, -0.02]
        rows = [
            {"date": date, "a": first, "b": second}
            for date, first, second in zip(
                _window(a)["date"],
                _window(a)["nav"],
                _window(b)["nav"],
                strict=True,
            )
        ]
        stats = {
            name: {"total_return": rows[-1][name] - 1, "sharpe": 0.5}
            for name in ("a", "b")
        }
        result = {
            "per_window": [{"factor_attr_log": rows}],
            "factor_stats": stats,
        }
        cfg = {"futures": {"factor_health": {"factors": ["a", "b"]}}}
        with mock.patch.object(
            health, "run_futures_portfolio", return_value=result
        ):
            report = health.health_card(
                cfg, 20, 18, 18, "X0", "equal", read_only=True
            ).set_index("factor")
        for name in ("a", "b"):
            self.assertEqual(report.at[name, "oos_sharpe"], 0.5)
            self.assertEqual(
                report.at[name, "oos_total"], stats[name]["total_return"]
            )
            self.assertEqual(
                report.at[name, "l1o_full_ir"], round(_ir([0.105, -0.02]), 3)
            )
        self.assertEqual(report.at["a", "decision"], "keep")
        self.assertEqual(report.at["b", "decision"], "drop")
