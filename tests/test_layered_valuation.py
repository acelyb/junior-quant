"""Exercise layered walk-forward accounts using independent share balances."""

from contextlib import ExitStack
from pathlib import Path
import random
import tempfile
import unittest
from unittest import mock

import pandas as pd

from jq_framework.backtest import layered
from jq_framework.backtest import walk_forward as wf
from jq_framework.risk.manager import RiskManager
from tests.test_walk_forward_liquidation import Factor

# Cash and normalized weights accumulate rounding in different orders.
_TOL = 1e-13
_FLAT = (100.0, 100.0)


def _run(
    bars: dict[str, list[tuple[float, float]]],
    orders: dict[str, dict[int, list[str]]],
    *,
    windows: list[list[str]] | None = None,
    commission: float = 0.0,
    stamp: float = 0.0,
    stop: float | None = None,
    trace: bool = True,
    events: bool = True,
    periods: dict[str, int] | None = None,
    pause: tuple[str, int] | None = None,
) -> tuple[dict, list[float]]:
    """Script close rankings by next execution day, never the fills."""
    days = len(bars["A"])
    dates = pd.bdate_range("2025-01-02", periods=days + 2)
    prices = {}
    for sym, rows in bars.items():
        frame = pd.DataFrame([_FLAT] * 2 + rows, columns=["open", "close"])
        frame["date"] = dates
        frame["volume"] = 100.0
        prices[sym] = frame
    if pause:
        sym, day = pause
        prices[sym].loc[day + 2, "volume"] = 0
    factors = {name: Factor(name) for name in orders}
    active = windows or [list(orders)]
    training = [
        [(factors[name], 1.0, 1, 0.1, 1.0, 0.1) for name in names]
        for names in active
    ]
    layers = {
        name: {"rebalance_days": (periods or {}).get(name, 1)}
        for name in orders
    }
    cfg = {
        "multifactor": {
            "universe": "u",
            "benchmark": "u",
            "factors": {name: {"weight": 1} for name in orders},
            "layers": {"enabled": True, **layers},
            "select": {"top_n": 2, "turnover_buffer": 0},
            "risk": {
                "target_vol": None,
                "stop_loss": stop,
                "take_profit": None,
            },
            "backtest": {
                "start": str(dates[0].date()),
                "end": str(dates[-1].date()),
                "cost": {
                    "commission": commission,
                    "slippage": 0.0,
                    "stamp_duty": stamp,
                },
            },
        }
    }

    def score(
        current: dict, directed: list, **kwargs: object
    ) -> tuple | pd.Series:
        date = current["A"]["date"].iloc[-1]
        day = int(dates.get_loc(date)) - 1
        layer = directed[0][0].layer
        names = orders[layer].get(day, [])
        values = pd.Series(1.0, index=names)
        return (values, {layer: values}) if trace else values

    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        for name, value in {
            "get_index_constituents": list(prices),
            "get_batch_daily": prices,
            "describe_index_constituents": {},
            "_build_series_caches": {},
            "get_index_daily": pd.DataFrame({"date": dates, "nav": 1.0}),
        }.items():
            stack.enter_context(mock.patch.object(wf, name, return_value=value))
        for name, effect in {
            "load_factor": list(factors.values()),
            "_train_factor_directions": training,
            "composite_score": score,
        }.items():
            stack.enter_context(mock.patch.object(wf, name, side_effect=effect))
        path = Path(tmp) / "nav.parquet"
        length = days // len(active)
        result = wf.run_walk_forward(
            cfg,
            train_days=2,
            test_days=length,
            step_days=length,
            read_only=True,
            verbose=False,
            attribution=trace,
            collect_exit_pnls=True,
            collect_exit_events=events,
            persist_nav=path,
        )
        nav = pd.read_parquet(path)
    assert nav["date"].tolist() == list(dates[2:])
    return result, nav["nav"].tolist()


class LayeredValuationTest(unittest.TestCase):
    """Check capital, settlements and independent rebalance calendars."""

    def test_locked_sale_blocks_replacement(self) -> None:
        """A locked holding cannot fund the next position."""
        bars = {
            "A": [_FLAT, _FLAT, (90, 90), (81, 81), (85, 88)],
            "B": [_FLAT] * 5,
            "C": [_FLAT, _FLAT, (100, 106), (106, 104), (104, 100)],
        }
        result, nav = _run(
            bars, {"slow": {1: ["A"], 2: ["C"]}, "fast": {1: ["B"]}}
        )
        self.assertEqual(result["rejected_sells"], 2)
        for got, expected in zip(nav, [200, 200, 190, 181, 185], strict=True):
            self.assertAlmostEqual(got, expected / 200, delta=_TOL)

    def test_rejected_buy_preserves_its_cash(self) -> None:
        """A rejected half of a layer must not double the other half."""
        bars = {"A": [_FLAT, (110, 110)], "B": [_FLAT, (100, 108)]}
        result, nav = _run(bars, {"slow": {1: ["A", "B"]}}, commission=0.01)
        self.assertEqual(result["rejected_buys"], 1)
        self.assertAlmostEqual(nav[1], (99 + 108) / 200, delta=_TOL)
        self.assertAlmostEqual(result["total_cost"], 0.005, delta=_TOL)

    def test_inactive_layer_waits_for_a_sale(self) -> None:
        """Only the inactive layer liquidates. Its stale order expires."""
        bars = {
            "A": [_FLAT] * 3 + [(90, 90), (92, 99), _FLAT],
            "B": [_FLAT] * 6,
            "C": [_FLAT] * 3 + [(100, 110)] * 3,
        }
        result, nav = _run(
            bars,
            {"slow": {1: ["A"], 3: ["C"]}, "fast": {1: ["B"]}},
            windows=[["slow", "fast"], ["fast"]],
            stamp=0.02,
        )
        self.assertEqual(result["rejected_sells"], 1)
        self.assertAlmostEqual(nav[3], 0.95, delta=_TOL)
        self.assertAlmostEqual(nav[4], (100 + 92 * 0.98) / 200, delta=_TOL)
        self.assertEqual(nav[4], nav[5])
        self.assertEqual(len(result["exit_events"]), 1)
        self.assertEqual(result["exit_events"][0]["sell_price"], 92)

    def test_crossed_targets_are_not_two_market_trades(self) -> None:
        """Equal opposing transfers do not cause external trading fees."""
        result, nav = _run(
            {"A": [_FLAT] * 3, "B": [_FLAT] * 3},
            {"slow": {1: ["A"], 2: ["B"]}, "fast": {1: ["B"], 2: ["A"]}},
            commission=0.01,
            stamp=0.02,
        )
        self.assertAlmostEqual(result["total_cost"], 1 / 101, delta=_TOL)
        self.assertAlmostEqual(nav[-1], 100 / 101, delta=_TOL)
        self.assertEqual(nav[1], nav[2])

    def test_missing_open_does_not_replace_the_last_mark(self) -> None:
        """No quote means no trade, no fee and no change of basis."""
        bars = {
            "A": [_FLAT, _FLAT, (float("nan"), 95), (92, 94)],
            "B": [_FLAT] * 4,
        }
        result, nav = _run(bars, {"slow": {1: ["A"], 2: ["B"]}}, stamp=0.01)
        self.assertEqual(result["rejected_sells"], 1)
        self.assertEqual(nav[:3], [1, 1, 1])
        self.assertAlmostEqual(nav[-1], 0.92 * 0.99, delta=_TOL)

    def test_inactive_sleeve_preserves_unused_capital(self) -> None:
        """Half stays in cash while the other layer gains then loses."""
        bars = {"A": [_FLAT, (100, 110), (110, 100)]}
        _, nav = _run(bars, {"slow": {1: ["A"]}, "fast": {}})
        self.assertAlmostEqual(nav[1], 1.05, delta=_TOL)
        self.assertAlmostEqual(nav[2], 1.0, delta=_TOL)

    def test_only_due_layer_trades_its_own_capital(self) -> None:
        """The fast layer still owns 50 after the slow layer gains 10."""
        bars = {
            "A": [_FLAT, (100, 110), (110, 120), (120, 126)],
            "B": [_FLAT] * 4,
            "C": [_FLAT] * 3 + [(100, 104)],
        }
        result, nav = _run(
            bars,
            {"slow": {1: ["A"]}, "fast": {1: ["B"], 3: ["C"]}},
            periods={"slow": 10, "fast": 2},
        )
        self.assertAlmostEqual(nav[-1], (63 + 52) / 100, delta=_TOL)
        fills = result["attribution_log"]["layer_fills"]
        self.assertEqual(
            [(f["layer"], f["symbol"], f["side"]) for f in fills],
            [
                ("slow", "A", "buy"),
                ("fast", "B", "buy"),
                ("fast", "B", "sell"),
                ("fast", "C", "buy"),
            ],
        )
        self.assertAlmostEqual(fills[-1]["weight"], 50 / 110, delta=_TOL)

    def test_partial_cross_charges_only_external_residual(self) -> None:
        """Swap A worth 108 and B worth 100. Only 8 must be sold outside."""
        bars = {
            "A": [_FLAT, (100, 108), (108, 108)],
            "B": [_FLAT] * 3,
        }
        result, nav = _run(
            bars,
            {"slow": {1: ["A"], 2: ["B"]}, "fast": {1: ["B"], 2: ["A"]}},
            commission=0.01,
            stamp=0.01,
        )
        bought = 8 * 0.98 / 1.01
        self.assertAlmostEqual(nav[-1], (200 + bought) / 202, delta=_TOL)
        self.assertAlmostEqual(
            result["total_cost"], 2 / 202 + (8 - bought) / 208, delta=_TOL
        )
        fills = result["attribution_log"]["layer_fills"]
        self.assertEqual(len(fills), 6)
        for row, external in zip(fills[2:], [8, bought, 0, 0], strict=True):
            self.assertAlmostEqual(
                row["market_weight"], external / 208, delta=_TOL
            )

    def test_stop_reinvests_only_within_one_layer(self) -> None:
        """Only A's net sale increases B. C keeps its original shares."""
        bars = {
            "A": [_FLAT, _FLAT, (94, 91)],
            "B": [_FLAT, _FLAT, (100, 105)],
            "C": [_FLAT, _FLAT, (100, 96)],
        }
        result, nav = _run(
            bars,
            {"slow": {1: ["A", "B"]}, "fast": {1: ["C"]}},
            commission=0.01,
            stamp=0.01,
            stop=0.05,
        )
        added = 94 * 0.98 / 1.01
        value = (100 + added) * 1.05 + 2 * 96
        self.assertAlmostEqual(nav[-1], value / 404, delta=_TOL)
        self.assertEqual(result["stop_count"]["stop_loss"], 1)
        self.assertEqual(result["exit_events"][0]["symbol"], "A")
        self.assertEqual(result["exit_events"][0]["reason"], "stop_loss")

    def test_suspended_overlap_waits_for_actual_sale(self) -> None:
        """One rejected market sale can concern two entry lots."""
        bars = {"A": [_FLAT, _FLAT, (102, 104), (105, 103)]}
        result, nav = _run(
            bars,
            {"slow": {1: ["A"]}, "fast": {1: ["A"]}},
            windows=[["slow", "fast"], []],
            pause=("A", 2),
            stamp=0.01,
        )
        self.assertEqual(result["rejected_sells"], 1)
        self.assertEqual(len(result["exit_events"]), 2)
        self.assertAlmostEqual(nav[2], 1.04, delta=_TOL)
        self.assertAlmostEqual(nav[3], 1.05 * 0.99, delta=_TOL)

    def test_invalid_fee_and_no_attribution(self) -> None:
        """Rate checks apply even when no trade diagnostics are collected."""
        bars = {"A": [_FLAT, _FLAT, (104, 105)], "B": [_FLAT] * 3}
        orders = {"slow": {1: ["A", "B"], 2: ["A", "B"]}}
        with self.assertRaisesRegex(ValueError, "sell_fee"):
            _run(bars, orders, stamp=1.0)
        result, nav = _run(bars, orders, trace=False)
        self.assertNotIn("attribution_log", result)
        self.assertAlmostEqual(
            nav[2], (102 * 105 / 104 + 102) / 200, delta=_TOL
        )

    def test_limit_down_prevents_internal_transfer(self) -> None:
        """A permitted buy cannot bypass a different layer's locked sale."""
        result, nav = _run(
            {"A": [_FLAT, _FLAT, (90, 94)], "B": [_FLAT] * 3},
            {"slow": {1: ["A"], 2: ["B"]}, "fast": {1: ["B"], 2: ["A"]}},
            commission=0.01,
            events=False,
        )
        self.assertEqual(result["rejected_sells"], 1)
        self.assertEqual(result["exit_pnls"]["passive"], [0.0])
        self.assertNotIn("exit_events", result)
        fills = result["attribution_log"]["layer_fills"][2:]
        self.assertEqual(
            [(row["layer"], row["symbol"]) for row in fills],
            [("fast", "B"), ("fast", "A")],
        )
        for row in fills:
            self.assertEqual(row["market_weight"], row["weight"])
        self.assertAlmostEqual(
            nav[-1], (94 + 99 / 1.01 * 94 / 90) / 202, delta=_TOL
        )

    def test_stop_uses_the_entry_of_each_layer(self) -> None:
        """The second entry at 106 stops at 100. The first keeps its share."""
        bars = {"A": [_FLAT, (100, 106), (106, 106), (100, 107)]}
        result, nav = _run(
            bars,
            {"slow": {1: ["A"]}, "fast": {2: ["A"]}},
            stop=0.05,
            stamp=0.01,
        )
        self.assertEqual(result["stop_count"]["stop_loss"], 1)
        exits = result["exit_events"]
        self.assertEqual(len(exits), 1)
        self.assertAlmostEqual(exits[0]["pnl"], 100 / 106 - 1, delta=_TOL)
        sale = result["attribution_log"]["layer_fills"][-1]
        self.assertEqual((sale["side"], sale["layer"]), ("sell", "fast"))
        self.assertAlmostEqual(
            nav[-1], (107 + 99 * 100 / 106) / 200, delta=_TOL
        )

    def test_risk_scale_changes_only_reported_return(self) -> None:
        """Half exposure halves returns but leaves costs and shares intact."""
        bars = {"A": [_FLAT, (100, 110), (110, 100)]}
        with mock.patch.object(wf, "CPPITimer") as timer:
            timer.return_value.enabled = True
            timer.return_value.update.return_value = 0.5
            result, nav = _run(
                bars, {"slow": {1: ["A"]}, "fast": {}}, commission=0.01
            )
        # Start with 202. Buy one A, pay 1 and keep 101 in cash.
        self.assertAlmostEqual(result["total_cost"], 1 / 202, delta=_TOL)
        self.assertAlmostEqual(nav[1], 206 / 202, delta=_TOL)
        self.assertAlmostEqual(nav[2], 206 / 202 * (1 - 5 / 211), delta=_TOL)

    def test_recovery_waits_until_the_last_sale(self) -> None:
        """A blocked liquidation persists into the next active window."""
        bars = {
            "A": [_FLAT, _FLAT, (90, 90), (81, 81), (72.9, 72.9), (73, 80)],
            "B": [_FLAT] * 6,
        }
        result, nav = _run(
            bars,
            {"slow": {1: ["A"], 5: ["B"]}},
            windows=[["slow"], [], ["slow"]],
        )
        self.assertEqual(result["rejected_sells"], 3)
        self.assertAlmostEqual(nav[-1], 0.73, delta=_TOL)
        self.assertEqual(
            [r["symbol"] for r in result["attribution_log"]["layer_fills"]],
            ["A", "A"],
        )

    def test_extreme_fees_fail_closed(self) -> None:
        """Never settle from a partial iteration or a zero NAV."""
        bars = {"A": [_FLAT, (100, 108), (108, 108)], "B": [_FLAT] * 3}
        orders = {"slow": {1: ["A"], 2: ["B"]}, "fast": {1: ["B"], 2: ["A"]}}
        with self.assertRaisesRegex(ValueError, "did not converge"):
            _run(bars, orders, commission=0.94)
        # At an extreme buy rate the fee rounds to the full opening NAV.
        date = pd.Timestamp("2025-01-02")
        prices = {
            "A": pd.DataFrame(
                {"date": [date], "open": [100.0], "close": [100.0]}
            )
        }
        with self.assertRaisesRegex(ValueError, "positive opening NAV"):
            layered.trade_day(
                {"slow": layered.Layer(1.0)},
                {"slow": ["A"]},
                date,
                prices,
                RiskManager(),
                1e18,
                0.0,
            )

    def test_rounded_account_fee_stops_settlement(self) -> None:
        """Even positive layer balances may round away when fees add up."""
        orders = {f"layer{i}": {1: ["A"]} for i in range(11)}
        with self.assertRaisesRegex(ValueError, "Account costs"):
            _run(
                {"A": [_FLAT] * 4},
                orders,
                stamp=1 - 2**-53,
                windows=[list(orders), []],
            )

    def test_total_loss_stops_valuation(self) -> None:
        """A return rounded to minus one cannot be used as a divisor."""
        with self.assertRaisesRegex(ValueError, "positive finite NAV"):
            _run({"A": [_FLAT, (100, 1e-20)]}, {"slow": {1: ["A"]}})

    def test_seeded_ledger_with_overlapping_baskets(self) -> None:
        """Replay fills in separate cash accounts and verify external fees."""
        rng = random.Random(942)
        bars: dict[str, list[tuple[float, float]]] = {}
        for symbol in "ABCD":
            close = 100.0
            rows = []
            for _ in range(40):
                op = close * rng.uniform(0.97, 1.03)
                close = op * rng.uniform(0.97, 1.03)
                rows.append((op, close))
            bars[symbol] = rows
        periods = {"slow": 7, "fast": 2}
        orders = {
            k: {i: rng.sample(list(bars), 2) for i in range(1, 40, gap)}
            for k, gap in periods.items()
        }
        result, nav = _run(
            bars,
            orders,
            periods=periods,
            commission=0.001,
            stamp=0.002,
            windows=[list(orders)] * 4,
        )
        cash = dict.fromkeys(orders, 0.5)
        units = {k: dict.fromkeys(bars, 0.0) for k in orders}
        fees = 0.0
        fills = result["attribution_log"]["layer_fills"]
        dates = pd.bdate_range("2025-01-02", periods=42)[2:]
        for i, date in enumerate(dates):
            opening = sum(cash.values()) + sum(
                q * bars[s][i][0]
                for book in units.values()
                for s, q in book.items()
            )
            flow = dict.fromkeys(bars, 0.0)
            traded = dict.fromkeys(bars, 0.0)
            for fill in fills:
                if fill["date"] != date:
                    continue
                k, s = fill["layer"], fill["symbol"]
                self.assertIn(i, orders[k])
                self.assertEqual(fill["price"], bars[s][i][0])
                buy = fill["side"] == "buy"
                value = fill["weight"] * opening * (1 if buy else -1)
                flow[s] += value
                traded[s] += fill["market_weight"] * opening
                fee = fill["market_weight"] * (0.001 if buy else 0.003)
                fees += fee
                cash[k] -= value + fee * opening
                units[k][s] += value / fill["price"]
                self.assertGreaterEqual(cash[k], -_TOL)
                self.assertGreaterEqual(units[k][s], -_TOL)
            for s in bars:
                self.assertAlmostEqual(traded[s], abs(flow[s]), delta=_TOL)
            actual = sum(cash.values()) + sum(
                q * bars[s][i][1]
                for book in units.values()
                for s, q in book.items()
            )
            self.assertAlmostEqual(nav[i], actual, delta=_TOL, msg=date)
        self.assertAlmostEqual(result["total_cost"], fees, delta=_TOL)
