"""Reconcile stock selection scores with the opens that put them to work."""

import random
import unittest
from unittest import mock

from research import attribution
from tests import test_layered_valuation as layers
from tests import test_window_continuity as stock

# The independent price-ratio calculation rounds only at the endpoints.
_TOL = 1e-13


class StockAttributionTest(unittest.TestCase):
    """Use real stock execution with synthetic prices and scripted rankings."""

    def test_daily_signals_split_at_the_open_even_without_fills(self) -> None:
        """The next score owns today's intraday move and tomorrow's gap."""
        bars = {
            "A": [
                (100.0, 100.0),
                (100.0, 104.0),
                (105.0, 108.0),
                (110.0, 111.0),
            ]
        }
        result, _ = layers._run(bars, {"slow": {1: ["A"], 2: ["A"], 3: ["A"]}})
        tape = result["attribution_log"]
        self.assertEqual(len(tape["layer_fills"]), 1)
        periods = attribution._build_periods(tape)
        self.assertEqual(len(periods), 3)
        for period, expected in zip(
            periods, [105 / 100 - 1, 110 / 105 - 1, 111 / 110 - 1], strict=True
        ):
            self.assertAlmostEqual(
                period["period_ret"]["A"], expected, delta=_TOL
            )

    def test_overnight_sale_and_intraday_purchase(self) -> None:
        """A sale at 102 and entry at 50 separate the two signals."""
        flat = (100.0, 100.0)
        bars = {
            "A": [flat, flat, (102.0, 105.0)],
            "B": [(50.0, 50.0), (50.0, 50.0), (50.0, 49.0)],
        }
        result, _ = layers._run(bars, {"slow": {1: ["A"], 2: ["B"]}})
        periods = attribution._build_periods(result["attribution_log"])
        self.assertEqual([p["holdings"] for p in periods], [["A"], ["B"]])
        for period, symbol, expected in zip(
            periods, ["A", "B"], [0.02, -0.02], strict=True
        ):
            self.assertEqual(list(period["period_ret"]), [symbol])
            self.assertAlmostEqual(
                period["period_ret"][symbol], expected, delta=_TOL
            )

    def test_shared_stock_keeps_independent_layer_clocks(self) -> None:
        """The slow layer continues to own A after the fast layer sells it."""
        flat = (100.0, 100.0)
        bars = {
            "A": [flat, flat, (102.0, 106.0), (108.0, 109.0)],
            "B": [flat, flat, (100.0, 98.0), (99.0, 99.0)],
        }
        result, _ = layers._run(
            bars, {"slow": {1: ["A"]}, "fast": {1: ["A"], 2: ["B"]}}
        )
        periods = attribution._build_periods(result["attribution_log"])
        self.assertEqual(len(periods), 3)
        by_key = {(p["layer"], p["holdings"][0]): p for p in periods}
        for layer, symbol, expected in [
            ("slow", "A", 0.09),
            ("fast", "A", 0.02),
            ("fast", "B", -0.01),
        ]:
            period = by_key[layer, symbol]
            self.assertEqual(list(period["factor_scores"]), [layer])
            self.assertAlmostEqual(
                period["period_ret"][symbol], expected, delta=_TOL
            )

    def test_locked_position_keeps_its_old_score_until_sold(self) -> None:
        """An unfunded replacement earns nothing while the sale retries."""
        for layered in (False, True):
            with self.subTest(layered=layered):
                result, frame, _ = stock._run(
                    [100.0, 100.0, 90.0, 81.0, 85.0, 87.0],
                    size=6,
                    step=6,
                    layered=layered,
                    targets={1: "B", 2: "B", 3: "B", 4: "B"},
                )
                periods = attribution._build_periods(result["attribution_log"])
                self.assertEqual(
                    [p["rebal_date"] for p in periods],
                    frame.date.iloc[[0, 3, 4]].tolist(),
                )
                self.assertEqual(
                    [p["holdings"] for p in periods], [["A"], ["B"], ["B"]]
                )
                self.assertAlmostEqual(
                    periods[0]["period_ret"]["A"], -0.15, delta=_TOL
                )

    def test_seeded_daily_scores_own_one_price_interval_each(self) -> None:
        """One share moves between consecutive opens, even across refits."""
        rng = random.Random(14031)
        prices = [100.0, 100.0]
        for _ in range(22):
            prices.append(prices[-1] * rng.uniform(0.96, 1.04))
        for layered in (False, True):
            with self.subTest(layered=layered):
                result, frame, _ = stock._run(
                    prices, size=6, step=3, layered=layered
                )
                tape = result["attribution_log"]
                periods = attribution._build_periods(tape)
                self.assertEqual(len(periods), 23)
                for i, p in enumerate(periods):
                    self.assertEqual(p["rebal_date"], frame.date[i])
                    self.assertEqual(
                        p["window"], tape["selection_scores"][i]["window"]
                    )
                    self.assertAlmostEqual(
                        p["period_ret"]["A"],
                        prices[min(i + 2, 23)] / prices[i + 1] - 1,
                        delta=_TOL,
                        msg=str(frame.date[i]),
                    )

    def test_unexecuted_orders_do_not_own_liquidation_returns(self) -> None:
        """Cancellation at a failed refit leaves the old stock at risk."""
        for layered in (False, True):
            with self.subTest(layered=layered):
                result, frame, _ = stock._run(
                    [100.0, 100.0, 90.0, 91.0, 91.0, 91.0],
                    size=2,
                    step=2,
                    layered=layered,
                    inactive=(1,),
                    targets={1: "B"},
                )
                periods = attribution._build_periods(result["attribution_log"])
                self.assertEqual(
                    [p["rebal_date"] for p in periods],
                    [frame.date[0], frame.date[4]],
                )
                self.assertAlmostEqual(
                    periods[0]["period_ret"]["A"], -0.09, delta=_TOL
                )

    def test_unfilled_buy_and_missing_scores_are_not_imputed(self) -> None:
        """A blocked buy cannot own returns. Missing scores end stale credit."""
        result, frame, _ = stock._run(
            [100.0, 110.0, 111.0, 113.0, 117.0], size=5, step=5
        )
        tape = result["attribution_log"]
        self.assertEqual(tape["rebalance_executions"][0]["weights"], {})
        del tape["selection_scores"][2]
        periods = attribution._build_periods(tape)
        self.assertEqual(
            [p["rebal_date"] for p in periods], frame.date.iloc[[1, 3]].tolist()
        )
        self.assertAlmostEqual(
            periods[0]["period_ret"]["A"], 113 / 111 - 1, delta=_TOL
        )

    def test_shared_stock_stops_accruing_in_a_liquidated_layer(self) -> None:
        """Only the surviving layer earns the move after a forced sale."""
        flat = (100.0, 100.0)
        result, _ = layers._run(
            {
                "A": [
                    flat,
                    flat,
                    flat,
                    (102.0, 105.0),
                    (106.0, 107.0),
                    (107.0, 108.0),
                ]
            },
            {"slow": {1: ["A"]}, "fast": {1: ["A"]}},
            windows=[["slow", "fast"], ["slow"]],
        )
        periods = attribution._build_periods(result["attribution_log"])
        self.assertEqual(len(periods), 2)
        by_layer = {p["layer"]: p["period_ret"]["A"] for p in periods}
        self.assertAlmostEqual(by_layer["fast"], 0.02, delta=_TOL)
        self.assertAlmostEqual(by_layer["slow"], 0.08, delta=_TOL)

    def test_incomplete_open_evidence_fails_before_regression(self) -> None:
        """Never guess an opening date from a score or the next quote."""
        result, _, _ = stock._run([100.0] * 3, size=3, step=3)
        tape = result["attribution_log"]
        self.assertEqual(
            attribution._build_periods({**tape, "daily_returns": []}), []
        )
        self.assertEqual(
            attribution._build_periods({**tape, "selection_scores": []}), []
        )
        with self.assertRaisesRegex(ValueError, "开盘持仓"):
            attribution._build_periods({**tape, "rebalance_executions": []})
        with self.assertRaisesRegex(ValueError, "开盘委托"):
            attribution._build_periods({**tape, "rebalance_orders": []})
        tape["daily_returns"][0]["phase"] = "close"
        with self.assertRaisesRegex(ValueError, "收益时段"):
            attribution._build_periods(tape)

    def test_daily_regression_uses_executed_scores_only(self) -> None:
        """Verify the public summary for two scored opens and a final signal."""
        names = list("ABCDEF")
        scores = {s: float(i) for i, s in enumerate(names, 1)}
        weights = dict.fromkeys(names, 1 / 6)
        tape = {
            "selection_scores": [
                {
                    "date": d,
                    "window": 0,
                    "factor": "demo",
                    "selected_scores": scores,
                }
                for d in (0, 1, 2)
            ],
            "rebalance_orders": [
                {"date": d, "weights": weights} for d in (1, 2)
            ],
            "rebalance_executions": [
                {"date": d, "signal_date": d - 1, "weights": weights}
                for d in (1, 2)
            ],
            "daily_returns": [
                {
                    "date": d,
                    "window": 0,
                    "symbol": s,
                    "phase": "intraday",
                    "ret": sign * score / 100,
                }
                for d, sign in ((1, 1), (2, -1))
                for s, score in scores.items()
            ],
        }
        result = {"attribution_log": tape, "excess_annual": 0.0, "sharpe": 0.0}
        with mock.patch.object(
            attribution, "run_walk_forward", return_value=result
        ):
            report = attribution.run_attribution(
                {"multifactor": {}}, "demo", read_only=True
            )
        self.assertEqual(report["n_periods"], 2)
        summary = report["summary"]["demo"]
        self.assertEqual(summary["n_periods"], 2)
        self.assertEqual(summary["pos_rate"], 0.5)
        self.assertAlmostEqual(summary["sum_contrib"], 0.0, delta=_TOL)
