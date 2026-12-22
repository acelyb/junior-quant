"""Check the fixed-direction portfolio against cash and share balances."""

from contextlib import ExitStack, redirect_stdout
import io
import random
import unittest
from unittest import mock

import pandas as pd

from jq_framework.backtest import portfolio_runner as runner

# Normalized weights and cash arithmetic round in different orders.
_TOL = 1e-13
_FLAT = (100.0, 100.0)


def _run(
    bars: dict[str, list[tuple[float, float]]],
    orders: dict[int, list[str]],
    *,
    buy: float = 0.0,
    sell: float = 0.0,
    stop: float | None = None,
    pause: tuple[str, int] | None = None,
    exposure: float | None = None,
    verbose: bool = False,
) -> tuple[dict, list[float]]:
    """Script baskets by execution day, leaving risk and fills unmocked."""
    dates = pd.bdate_range("2025-01-02", periods=len(bars["A"]))
    prices = {}
    for symbol, rows in bars.items():
        frame = pd.DataFrame(rows, columns=["open", "close"])
        frame["date"] = dates
        frame["volume"] = 100.0
        prices[symbol] = frame
    if pause:
        symbol, day = pause
        prices[symbol].loc[day, "volume"] = 0.0
    cfg = {
        "multifactor": {
            "universe": "u",
            "benchmark": "u",
            "factors": {},
            "select": {"top_n": 2, "rebalance_days": 1},
            "risk": {
                "target_vol": None,
                "stop_loss": stop,
                "take_profit": None,
            },
            "backtest": {
                "start": str(dates[0].date()),
                "end": str(dates[-1].date()),
                "cost": {
                    "commission": buy,
                    "slippage": 0.0,
                    "stamp_duty": sell - buy,
                },
            },
        }
    }
    scores = [
        pd.Series({"A": 1.0}) if i + 1 in orders else pd.Series(dtype=float)
        for i in range(len(dates))
    ]
    with ExitStack() as stack:
        for name, value in {
            "get_index_constituents": list(prices),
            "get_batch_daily": prices,
            "get_index_daily": pd.DataFrame({"date": dates, "nav": 1.0}),
        }.items():
            stack.enter_context(
                mock.patch.object(runner, name, return_value=value)
            )
        stack.enter_context(
            mock.patch.object(runner, "composite_score", side_effect=scores)
        )
        baskets = [orders[i] for i in sorted(orders)]
        stack.enter_context(
            mock.patch.object(runner, "select_portfolio", side_effect=baskets)
        )
        if exposure is not None:
            timer = stack.enter_context(
                mock.patch.object(runner, "MarketTimer")
            )
            timer.return_value.enabled = True
            timer.return_value.m = 2
            timer.return_value.get_multiplier.return_value = exposure
            stack.enter_context(
                mock.patch.object(runner, "get_index_real_daily")
            )
        stats = stack.enter_context(
            mock.patch.object(runner, "_stats", wraps=runner._stats)
        )
        result = runner.run_portfolio_backtest(cfg, verbose=verbose)
    ledger = stats.call_args.args[0]
    assert [row["date"] for row in ledger] == list(dates)
    return result, [row["nav"] for row in ledger]


class PortfolioValuationTest(unittest.TestCase):
    """Reconcile closing balances independently of the execution engine."""

    def test_locked_sale_keeps_shares_until_first_tradable_open(self) -> None:
        """One share is frozen while the other sells for cash."""
        bars = {
            "A": [_FLAT, _FLAT, (90, 90), (81, 81), (85, 91)],
            "B": [_FLAT] * 5,
        }
        result, nav = _run(bars, {1: ["A", "B"], 2: []})
        for actual, value in zip(nav, [200, 200, 190, 181, 185], strict=True):
            self.assertAlmostEqual(actual, value / 200, delta=_TOL)
        self.assertEqual(result["final_holdings"], [])

    def test_rejected_buy_has_no_fee_or_position(self) -> None:
        """A limit-up or suspended stock cannot consume cash."""
        for price, pause in [(110, None), (100, ("A", 1))]:
            with self.subTest(price=price):
                result, nav = _run(
                    {"A": [_FLAT, (price, 103)]},
                    {1: ["A"]},
                    buy=0.01,
                    sell=0.02,
                    pause=pause,
                )
                self.assertEqual(nav, [1, 1])
                self.assertEqual(result["total_cost"], 0)
                self.assertEqual(result["final_holdings"], [])

    def test_frozen_stock_limits_replacement_budget(self) -> None:
        """The replacement can spend only the other stock's proceeds."""
        bars = {
            "A": [_FLAT, _FLAT, (90, 90), (92, 99)],
            "B": [_FLAT] * 4,
            "C": [_FLAT, _FLAT, (100, 108), (108, 108)],
        }
        result, nav = _run(bars, {1: ["A", "B"], 2: ["C"]})
        self.assertAlmostEqual(nav[2], (90 + 108) / 200, delta=_TOL)
        self.assertAlmostEqual(nav[3], (92 + 108) / 200, delta=_TOL)
        self.assertEqual(result["final_holdings"], ["C"])

    def test_missing_open_cannot_erase_or_reprice_a_holding(self) -> None:
        """An unused close is not the cost basis for the next sale."""
        bars = {"A": [_FLAT, _FLAT, (float("nan"), 95), (92, 99)]}
        result, nav = _run(bars, {1: ["A"], 2: []})
        self.assertEqual(nav[:3], [1, 1, 1])
        self.assertAlmostEqual(nav[3], 0.92, delta=_TOL)
        self.assertEqual(result["final_holdings"], [])

    def test_rebalance_uses_opening_value_and_actual_fees(self) -> None:
        """Start with 202, buy one share each, then trim the winner."""
        bars = {"A": [_FLAT, (100, 108), (112, 105)], "B": [_FLAT] * 3}
        result, nav = _run(
            bars, {1: ["A", "B"], 2: ["B", "A"]}, buy=0.01, sell=0.02
        )
        bought = 6 * 0.98 / 1.01
        self.assertAlmostEqual(nav[1], 208 / 202, delta=_TOL)
        self.assertAlmostEqual(
            nav[2], (106 / 112 * 105 + 100 + bought) / 202, delta=_TOL
        )
        fees = 2 / 202 + (6 * 0.02 + bought * 0.01) / 212
        self.assertAlmostEqual(result["total_cost"], fees, delta=_TOL)
        self.assertEqual(result["final_holdings"], ["B", "A"])

    def test_stop_reinvests_only_net_proceeds(self) -> None:
        """A blocked third order leaves idle cash even after a stop."""
        bars = {
            "A": [_FLAT, _FLAT, (94, 91)],
            "B": [_FLAT, _FLAT, (100, 108)],
            "C": [_FLAT, (110, 110), (110, 110)],
        }
        result, nav = _run(
            bars, {1: ["A", "B", "C"]}, buy=0.01, sell=0.02, stop=0.05
        )
        cash = 300 - 200 * 1.01
        reinvested = 94 * 0.98 / 1.01
        value = cash + (100 + reinvested) * 1.08
        self.assertAlmostEqual(nav[2], value / 300, delta=_TOL)
        self.assertEqual(
            result["stop_count"], {"stop_loss": 1, "take_profit": 0}
        )
        self.assertEqual(result["final_holdings"], ["B"])

    def test_no_orders_preserve_shares_across_sessions(self) -> None:
        """Equal weights at purchase do not imply daily rebalancing."""
        rng = random.Random(812)
        bars = {s: [_FLAT, _FLAT] for s in "AB"}
        for rows in bars.values():
            for _ in range(30):
                opening = rows[-1][1] * rng.uniform(0.96, 1.04)
                rows.append((opening, opening * rng.uniform(0.96, 1.04)))
        _, nav = _run(bars, {1: ["A", "B"]})
        for i, value in enumerate(nav):
            expected = sum(rows[i][1] for rows in bars.values()) / 200
            self.assertAlmostEqual(value, expected, delta=_TOL, msg=i)

    def test_new_target_replaces_pending_sale(self) -> None:
        """Retain yesterday's locked stock when a new target keeps it."""
        bars = {"A": [_FLAT, _FLAT, (90, 90), (92, 94)]}
        result, nav = _run(bars, {1: ["A"], 2: [], 3: ["A"]}, sell=0.02)
        self.assertEqual(result["final_holdings"], ["A"])
        self.assertEqual(result["total_cost"], 0)
        self.assertAlmostEqual(nav[-1], 0.94, delta=_TOL)

    def test_limit_up_does_not_remove_existing_shares(self) -> None:
        """A limit-up bar can block an increase but cannot cancel old shares."""
        bars = {"A": [_FLAT, _FLAT, (110, 109)]}
        result, nav = _run(bars, {1: ["A"], 2: ["A"]})
        self.assertEqual(result["final_holdings"], ["A"])
        self.assertAlmostEqual(nav[-1], 1.09, delta=_TOL)

    def test_market_exposure_leaves_uninvested_cash(self) -> None:
        """A 40 percent target buys 40 of stock and pays 0.4 from cash."""
        bars = {"A": [_FLAT, (100, 105), (107, 110)]}
        result, nav = _run(bars, {1: ["A"]}, buy=0.01, sell=0.02, exposure=0.4)
        self.assertAlmostEqual(result["total_cost"], 0.004, delta=_TOL)
        self.assertAlmostEqual(nav[1], (59.6 + 42) / 100, delta=_TOL)
        self.assertAlmostEqual(nav[2], (59.6 + 44) / 100, delta=_TOL)

    def test_fee_summary_uses_each_days_opening_balance(self) -> None:
        """Buy one share for 100 plus 1 and sell it at 105 less 2.10."""
        output = io.StringIO()
        with redirect_stdout(output):
            result, nav = _run(
                {"A": [_FLAT, _FLAT, (105, 104)]},
                {1: ["A"], 2: []},
                buy=0.01,
                sell=0.02,
                verbose=True,
            )
        self.assertAlmostEqual(nav[-1], 102.9 / 101, delta=_TOL)
        self.assertAlmostEqual(
            result["total_cost"], 1 / 101 + 2.1 / 105, delta=_TOL
        )
        self.assertIn("每日交易费用率之和 2.99%", output.getvalue())

    def test_invalid_rate_stops_before_trading(self) -> None:
        """A sell fee cannot exhaust the entire opening account."""
        with self.assertRaisesRegex(ValueError, "sell_fee"):
            _run({"A": [_FLAT, _FLAT]}, {1: ["A"]}, sell=1.0)
