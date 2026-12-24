"""Check holding periods and directions on independent accounts."""

import itertools
import random
import unittest

from jq_framework.backtest import futures_walk_forward as engine
from tests.futures.test_futures_trade_cost import _run


def _lengths(weights: list[float]) -> list[int]:
    """Count each group of equal, nonzero signs independently."""
    signs = ((w > 0) - (w < 0) for w in weights)
    return [
        len(list(group)) for sign, group in itertools.groupby(signs) if sign
    ]


class HoldingWindowsTest(unittest.TestCase):
    """Verify that restarting an account ends every open position."""

    def _check(
        self, result: dict, holdings: list[int], directions: list[int]
    ) -> None:
        stats = result["stats"]
        for periods, avg, longest, count in (
            (holdings, "avg_hold_days", "max_hold_days", "n_runs"),
            (
                directions,
                "avg_direction_days",
                "max_direction_days",
                "n_direction_runs",
            ),
        ):
            self.assertEqual(stats[count], len(periods))
            self.assertEqual(stats[longest], max(periods, default=0))
            expected = sum(periods) / len(periods) if periods else 0.0
            self.assertEqual(stats[avg], expected)

    def test_two_entries_in_the_same_direction(self) -> None:
        """Two opening fees and two three-day shorts make one direction."""
        result = _run({"A": "-------"}, train_days=1, test_days=4)
        self.assertEqual(result["weights_log"]["A"], [-1] * 6)
        self.assertEqual(
            result["cost_series"]["cost"].tolist(), [0.001, 0, 0] * 2
        )
        self._check(result, [3, 3], [6])

    def test_overlapping_windows_pool_runs_not_window_means(self) -> None:
        """The last window keeps three days, the first two keep two each."""
        result = _run(
            {"A": "+++++++", "B": "++.-+.."},
            train_days=1,
            test_days=4,
            step_days=2,
        )
        self.assertEqual([w["n_days"] for w in result["per_window"]], [2, 2, 3])
        self._check(result, [2, 2, 3, 2, 1, 1], [7, 2, 1, 1])

    def test_gap_counts_only_settled_days(self) -> None:
        """Neither anchors nor days outside a window count as held."""
        result = _run({"A": "+" * 9}, train_days=1, test_days=4, step_days=6)
        self.assertEqual(result["stats"]["n_days"], 6)
        self._check(result, [3, 3], [6])

    def test_unchanged_single_account(self) -> None:
        """Use executed positions on off-cycle days, not raw signals."""
        result = _run({"A": ".+.-+."}, interval=2)
        self.assertEqual(result["weights_log"]["A"], [0, 0, 1, 1, -1, -1, 0])
        self._check(result, [2, 2], [2, 2])
        self._check(
            _run({"A": "++-"}, train_days=1, test_days=4), [2, 1], [2, 1]
        )

    def test_no_positions(self) -> None:
        """Empty holdings have no censored periods in any window."""
        self._check(_run({"A": "." * 7}, train_days=1, test_days=4), [], [])

    def test_random_periods_from_settlement_dates(self) -> None:
        """Group daily positions by reported dates without joining windows."""
        rng = random.Random(19049)
        signals = {k: "".join(rng.choices("++--.", k=66)) for k in "ABC"}
        for step, interval in ((1, 2), (4, 1), (9, 3), (12, 2)):
            with self.subTest(step=step, interval=interval):
                result = _run(
                    signals,
                    train_days=3,
                    test_days=9,
                    step_days=step,
                    interval=interval,
                )
                dates = result["nav_df"]["date"].tolist()
                holdings = []
                directions = []
                for weights in result["weights_log"].values():
                    directions.extend(_lengths(weights))
                    by_date = dict(zip(dates, weights, strict=True))
                    for window in result["per_window"]:
                        part = [
                            w
                            for d, w in by_date.items()
                            if window["start"] <= d <= window["end"]
                        ]
                        self.assertEqual(len(part), window["n_days"])
                        holdings.extend(_lengths(part))
                self._check(result, holdings, directions)

    def test_invalid_step_fails_before_creating_a_report(self) -> None:
        """Zero cannot be used as a window step."""
        with self.assertRaises(ValueError):
            _run({"A": "+++++++"}, train_days=1, test_days=4, step_days=0)

    def test_single_log_api_keeps_the_original_contract(self) -> None:
        """Only a portfolio run knows where an account restarts."""
        self.assertEqual(
            engine.hold_days_stats({"A": [0.25, 0.5, -1, 0, -1]}),
            {"avg_hold_days": 4 / 3, "max_hold_days": 2, "n_runs": 3},
        )
