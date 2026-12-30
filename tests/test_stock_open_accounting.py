"""Independent cash and order checks for the single-layer opening auction."""

import copy
import math
import random
import unittest
from unittest import mock

import pandas as pd

from jq_framework.backtest import execution, layered
from jq_framework.risk import manager

_ENTRY = pd.Timestamp("2024-01-02")
_OPEN = pd.Timestamp("2024-01-03")


def _bar(price: float = 100.0, volume: float = 1.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": [_ENTRY, _OPEN],
            "open": [100.0, price],
            "close": [100.0, price],
            "volume": [1.0, volume],
        }
    )


def _position(weight: float) -> execution.StockPosition:
    return {"weight": weight, "entry_price": 100.0, "entry_date": _ENTRY}


class OpenAccountingTest(unittest.TestCase):
    """Reconstruct the cash ledger without calling the allocation logic."""

    def _trade(
        self,
        book: dict,
        target: dict | None,
        prices: dict,
        pending: dict | None = None,
        *,
        stops: bool = False,
        buy: float = 0.0,
        sell: float = 0.0,
    ) -> tuple:
        pending = {} if pending is None else pending
        before = copy.deepcopy((book, target, pending))
        quotes = copy.deepcopy(prices)
        risk = manager.RiskManager(
            stop_loss=0.05 if stops else None, take_profit=None
        )
        result = execution.execute_stock_open(
            book, target, pending, _OPEN, prices, risk, buy, sell
        )
        self.assertEqual((book, target, pending), before)
        for symbol, frame in prices.items():
            pd.testing.assert_frame_equal(frame, quotes[symbol])

        positions, _, fills, fee, _ = result
        amounts = {s: p["weight"] for s, p in book.items()}
        cash = 1.0 - sum(amounts.values())
        costs = 0.0
        for symbol, side, amount, price, _ in fills:
            self.assertIn(side, ("buy", "sell"))
            self.assertGreater(price, 0)
            self.assertGreater(amount, 0)
            delta = amount if side == "buy" else -amount
            cost = amount * (buy if side == "buy" else sell)
            costs += cost
            amounts[symbol] = amounts.get(symbol, 0.0) + delta
            cash -= delta + cost
            self.assertGreaterEqual(cash, -1e-14)
            self.assertGreaterEqual(amounts[symbol], 0.0)
        self.assertAlmostEqual(costs, fee, delta=1e-14)
        self.assertEqual(set(positions), {s for s, q in amounts.items() if q})
        for symbol, position in positions.items():
            self.assertIsNot(position, book.get(symbol))
            self.assertAlmostEqual(
                position["weight"] * (1 - costs), amounts[symbol], delta=1e-14
            )
        self.assertAlmostEqual(
            cash + sum(amounts.values()) + costs, 1, delta=1e-14
        )
        return result

    def test_empty_order_differs_from_no_order(self) -> None:
        """A submitted empty basket liquidates even without a stop."""
        book = {"A": _position(0.5)}
        prices = {"A": _bar()}
        self.assertEqual(self._trade({}, {}, {})[:4], ({}, {}, [], 0.0))
        self.assertEqual(self._trade(book, None, prices)[:3], (book, {}, []))
        result = self._trade(book, {}, prices, sell=0.002)
        self.assertEqual(
            result[:4], ({}, {}, [("A", "sell", 0.5, 100.0, "passive")], 0.001)
        )

    def test_partial_sale_and_increase_preserve_entry(self) -> None:
        """An increase keeps the original price and date on the existing lot."""
        book = {"A": _position(0.5), "B": _position(0.125)}
        prices = {"A": _bar(), "B": _bar(103.0)}
        target = {"B": 0.5, "A": 0.25}
        report = self._trade(book, target, prices, {"A": 0.0})
        self.assertEqual(report[0], {"A": _position(0.25), "B": _position(0.5)})
        self.assertEqual(report[1], {})
        self.assertEqual(
            report[2],
            [
                ("A", "sell", 0.25, 100.0, "passive"),
                ("B", "buy", 0.375, 103.0, "rebalance"),
            ],
        )
        self.assertEqual(report, self._trade(book, target, prices))

    def test_frozen_position_reserves_budget_and_retries(self) -> None:
        """The frozen half leaves only a quarter for a 75% gross target."""
        book = {"A": _position(0.5)}
        target = {"B": 0.25, "C": 0.5}
        prices = {"A": _bar(90.0), "B": _bar(), "C": _bar()}
        post, pending, fills, _, rejected = self._trade(book, target, prices)
        self.assertEqual(rejected, {"sell": 1, "buy": 0})
        self.assertEqual(pending, {"A": 0.0})
        self.assertEqual([f[2] for f in fills], [1 / 12, 1 / 6])
        prices["A"] = _bar(volume=0.0)
        retry = self._trade(post, None, prices, pending)
        self.assertEqual(retry[:3], (post, pending, []))
        prices["A"] = _bar()
        recovered = self._trade(post, None, prices, pending)
        self.assertEqual(
            recovered[1:3], ({}, [("A", "sell", 0.5, 100.0, "passive")])
        )

    def test_blocked_sale_cannot_seed_stop_reinvestment(self) -> None:
        """No new position or buy quote may result from a cash residual."""
        almost_full = math.nextafter(1.0, 0.0)
        book = {"A": _position(almost_full)}
        target = {"B": 0.5, "C": 0.5}
        prices = {"A": _bar(volume=0), "B": _bar(), "C": _bar(110)}
        post, pending, fills, fee, rejected = self._trade(
            book, target, prices, buy=0.001
        )
        self.assertEqual(post, book)
        self.assertEqual(pending, {"A": 0.0})
        self.assertEqual((fills, fee), ([], 0.0))
        self.assertEqual(rejected, {"sell": 1, "buy": 0})

        # The first tradable stop exit has no remaining reinvestment pool.
        tomorrow = _OPEN + pd.Timedelta(days=1)
        bars = {s: _bar(94.0 if s == "A" else 100.0) for s in prices}
        for frame in bars.values():
            frame.loc[1, "date"] = tomorrow
        result = execution.execute_stock_open(
            post,
            None,
            pending,
            tomorrow,
            bars,
            manager.RiskManager(stop_loss=0.05, take_profit=None),
            0.001,
            0.002,
        )
        self.assertEqual(result[:2], ({}, {}))
        self.assertEqual(
            result[2], [("A", "sell", almost_full, 94.0, "stop_loss")]
        )
        self.assertEqual(result[3], almost_full * 0.002)

    def test_frozen_target_has_no_roundoff_room(self) -> None:
        """A nearly filled exposure cap also binds with ample free cash."""
        for cap in (0.5, 1e-12):
            with self.subTest(cap=cap):
                book = {"A": _position(math.nextafter(cap, 0.0))}
                result = self._trade(
                    book, {"B": cap}, {"A": _bar(volume=0), "B": _bar()}
                )
                self.assertEqual(result[:4], (book, {"A": 0.0}, [], 0.0))

    def test_tiny_funded_orders_keep_their_size(self) -> None:
        """Small absolute sizes and real residual cash remain tradable."""
        prices = {"A": _bar(volume=0), "B": _bar(), "C": _bar()}
        amount = 2.0**-55
        result = self._trade({}, {"B": amount}, prices)
        self.assertEqual(result[2], [("B", "buy", amount, 100.0, "rebalance")])
        cash = 2.0**-44
        book = {"A": _position(1 - cash)}
        result = self._trade(book, {"B": 1.0}, prices, buy=0.25)
        self.assertEqual(result[2][0][2], cash / 1.25)
        self.assertEqual(result[3], cash / 1.25 * 0.25)
        # Do not apply a minimum lot size to an individual purchase.
        result = self._trade({}, {"B": amount, "C": 0.5}, prices)
        self.assertEqual(result[0]["B"]["weight"], amount)
        self.assertEqual(result[0]["C"]["weight"], 0.5)

    def test_roundoff_cannot_increase_a_retained_position(self) -> None:
        """An unfilled reduction must not fund even a partial increase."""
        frozen = math.nextafter(0.75, 0.0)
        book = {"A": _position(frozen), "B": _position(0.25)}
        result = self._trade(
            book, {"B": 1.0}, {"A": _bar(volume=0), "B": _bar()}
        )
        self.assertEqual(result[:4], (book, {"A": 0.0}, [], 0.0))

    def test_layer_does_not_log_a_roundoff_purchase(self) -> None:
        """A blocked layer cannot pass phantom fills to the fee allocator."""
        layer = layered.Layer(1.0, {"A": _position(1.0 - 2.0**-52)})
        day = layered.trade_day(
            {"one": layer},
            {"one": ["B"]},
            _OPEN,
            {"A": _bar(volume=0), "B": _bar()},
            manager.RiskManager(),
            0.001,
            0.002,
            record=True,
        )
        self.assertEqual(day.fills, [])
        self.assertEqual(day.cost, 0.0)
        self.assertEqual(day.rejected_sells, 1)
        self.assertEqual(layer.deferred, {"A": 0.0})
        self.assertEqual(set(layer.holdings), {"A"})

    def test_roundoff_budget_boundary(self) -> None:
        """Cash exceeding the roundoff allowance remains spendable."""
        prices = {"A": _bar(volume=0), "B": _bar()}
        unit = math.ulp(1.0)
        for steps in (1, 4, 8, 9, 16):
            with self.subTest(steps=steps):
                gap = steps * unit
                frozen = {"A": _position(1.0 - gap)}
                result = self._trade(frozen, {"B": 1.0}, prices)
                if steps <= 8:
                    self.assertEqual(result[2], [])
                else:
                    self.assertEqual(result[0]["B"]["weight"], gap)

    def test_many_frozen_lots_are_order_independent(self) -> None:
        """Splitting a full book into lots must not create spending room."""
        rng = random.Random(730)
        weights = [0.1, 0.2] + [0.7 / 300] * 300
        for _ in range(3):
            rng.shuffle(weights)
            book = {str(i): _position(w) for i, w in enumerate(weights)}
            report = self._trade(book, {"B": 1.0}, {"B": _bar()})
            self.assertEqual(report[0], book)
            self.assertEqual(report[2], [])
            self.assertEqual(report[4], {"buy": 0, "sell": len(book)})

    def test_real_net_sale_proceeds_are_not_rounded_away(self) -> None:
        """A tiny net sale after fees is different from phantom room."""
        book = {"A": _position(1.0)}
        fee = math.nextafter(1.0, 0.0)
        result = self._trade(
            book, {"B": 1.0}, {"A": _bar(), "B": _bar()}, sell=fee
        )
        self.assertEqual(result[2][1][2], 1.0 - fee)
        self.assertEqual(result[0]["B"]["weight"], 1.0)

    def test_full_switch_pays_both_fees_once(self) -> None:
        """Out of 1010 units, sell fees take 10 and buying 990 costs 10."""
        book = {"A": _position(1.0)}
        prices = {"A": _bar(), "B": _bar(102.0)}
        post, _, fills, fee, _ = self._trade(
            book, {"B": 1.0}, prices, buy=10 / 990, sell=10 / 1010
        )
        self.assertAlmostEqual(fills[1][2], 990 / 1010, delta=1e-15)
        self.assertAlmostEqual(fee, 20 / 1010, delta=1e-15)
        self.assertAlmostEqual(post["B"]["weight"], 1.0, delta=1e-15)
        self.assertEqual(post["B"]["entry_date"], _OPEN)
        self.assertEqual(post["B"]["entry_price"], 102.0)

    def test_blocked_stop_cannot_increase_exposure(self) -> None:
        """Blocked risk exits cannot buy, even if the basket requests more."""
        book = {"A": _position(0.25)}
        prices = {"A": _bar(90.0)}
        for desired in (0.125, 0.5):
            with self.subTest(desired=desired):
                report = self._trade(book, {"A": desired}, prices, stops=True)
                self.assertEqual(report[0], book)
                self.assertEqual(
                    report[1], {"A": 0.125} if desired < 0.25 else {}
                )
                self.assertEqual(report[2], [])
                self.assertEqual(report[4], {"buy": 0, "sell": 1})

    def test_stop_and_new_order_check_both_directions(self) -> None:
        """A filled exit and same-day re-entry use the new entry basis."""
        book = {"A": _position(0.5)}
        prices = {"A": _bar(94.0)}
        report = self._trade(book, {"A": 0.25}, prices, stops=True)
        self.assertEqual(
            report[2],
            [
                ("A", "sell", 0.5, 94.0, "stop_loss"),
                ("A", "buy", 0.25, 94.0, "rebalance"),
            ],
        )
        self.assertEqual(report[0]["A"]["entry_price"], 94.0)
        self.assertEqual(report[0]["A"]["entry_date"], _OPEN)

    def test_invalid_quotes_do_not_generate_fills(self) -> None:
        """Missing, invalid and upper-limit quotes leave the budget in cash."""
        for frame in (
            None,
            _bar().iloc[:1],
            _bar(0.0),
            _bar(-1.0),
            _bar(float("nan")),
            _bar(float("inf")),
            _bar(volume=0.0),
            _bar(volume=-1.0),
            _bar(volume=float("inf")),
            _bar(volume=float("nan")),
            pd.concat([_bar(), _bar(volume=0.0).tail(1)]),
            _bar(110.0),
        ):
            with self.subTest(frame=frame):
                prices = {} if frame is None else {"A": frame}
                report = self._trade({}, {"A": 1.0}, prices, buy=0.001)
                self.assertEqual(
                    report, ({}, {}, [], 0.0, {"buy": 1, "sell": 0})
                )

    def test_risk_failure_propagates_without_mutation(self) -> None:
        """Risk calculation errors must not turn into successful trades."""
        book = {"A": _position(1.0)}
        risk = mock.Mock()
        risk.check_stop_for_date.side_effect = RuntimeError("risk failure")
        with self.assertRaisesRegex(RuntimeError, "risk failure"):
            execution.execute_stock_open(
                book, {}, {}, _OPEN, {"A": _bar()}, risk, 0.0, 0.0
            )
        self.assertEqual(book, {"A": _position(1.0)})

    def test_invalid_fees_fail_before_trading(self) -> None:
        """Invalid rates must not produce trades or contaminate NAV."""
        book = {"A": _position(1.0)}
        risk = mock.Mock()
        risk.check_stop_for_date.return_value = None
        for side in ("buy_fee", "sell_fee"):
            rates = [-0.01, float("nan"), float("inf"), -float("inf")]
            if side == "sell_fee":
                rates.extend([1.0, 1.01])
            for rate in rates:
                with self.subTest(side=side, rate=rate):
                    fees = {"buy_fee": 0.0, "sell_fee": 0.0, side: rate}
                    with self.assertRaisesRegex(ValueError, side):
                        execution.execute_stock_open(
                            book,
                            {"B": 1.0},
                            {},
                            _OPEN,
                            {"A": _bar(), "B": _bar()},
                            risk,
                            fees["buy_fee"],
                            fees["sell_fee"],
                        )
        risk.check_stop_for_date.assert_not_called()

    def test_high_fees_cannot_spend_frozen_capital(self) -> None:
        """After 99% sale fees, 0.4 sold leaves 0.004 for a buy and its fee."""
        book = {"A": _position(0.6), "B": _position(0.4)}
        post, pending, fills, fee, _ = self._trade(
            book,
            {"C": 1.0},
            {"A": _bar(90), "B": _bar(), "C": _bar()},
            buy=0.6,
            sell=0.99,
        )
        self.assertEqual(pending, {"A": 0.0})
        self.assertEqual([fill[0] for fill in fills], ["B", "C"])
        self.assertAlmostEqual(fills[1][2], 0.0025, delta=1e-15)
        self.assertAlmostEqual(fee, 0.3975, delta=1e-15)
        self.assertAlmostEqual(post["A"]["weight"], 0.6 / 0.6025, delta=1e-15)

    def test_trailing_take_profit_precedes_fixed_stop(self) -> None:
        """A peak reversal takes priority over a simultaneous fixed stop."""
        prices = {"688001": _bar(94.0), "B": _bar()}
        prices["688001"].loc[0, "close"] = 110.0
        # The prior high would lock the sale on the main board. Use a
        # 20% band to make both risk reasons observable in the fill.
        book = {"688001": _position(0.5), "B": _position(0.5)}
        risk = manager.RiskManager(
            stop_loss=0.05,
            take_profit=None,
            trail_pct=0.05,
            trail_activate=0.08,
            sl_trail_pct=0.01,
        )
        post, _, fills, _, _ = execution.execute_stock_open(
            book,
            None,
            {},
            _OPEN,
            prices,
            risk,
            0.0,
            0.0,
            reinvest_take_profit=False,
            reinvest_stop_loss=True,
        )
        self.assertEqual(fills, [("688001", "sell", 0.5, 94.0, "take_profit")])
        self.assertEqual(post, {"B": _position(0.5)})

    def test_invalid_weights_fail_before_trading(self) -> None:
        """An invalid target or pending sale must not invent sale proceeds."""
        book = {"A": _position(0.5)}
        for bad in (-0.1, float("inf"), float("nan")):
            for field in ("target", "deferred_sales", "holdings"):
                with self.subTest(field=field, bad=bad):
                    with self.assertRaisesRegex(ValueError, field):
                        execution.execute_stock_open(
                            {"A": _position(bad)}
                            if field == "holdings"
                            else book,
                            {"A": bad} if field == "target" else None,
                            {"A": bad} if field == "deferred_sales" else {},
                            _OPEN,
                            {"A": _bar()},
                            manager.RiskManager(),
                            0.0,
                            0.0,
                        )

    def test_rounding_must_not_erase_all_equity(self) -> None:
        """Fail explicitly when a buy fee consumes NAV at float precision."""
        with self.assertRaisesRegex(ValueError, "NAV"):
            execution.execute_stock_open(
                {},
                {"A": 1.0},
                {},
                _OPEN,
                {"A": _bar()},
                manager.RiskManager(),
                1e20,
                0.0,
            )

    def test_blocked_then_released_across_sessions(self) -> None:
        """A blocked reduction is retried, not sold twice or reinvested."""
        dates = pd.bdate_range(_ENTRY, periods=5)
        prices = {
            "A": pd.DataFrame(
                {
                    "date": dates,
                    "open": 100.0,
                    "close": 100.0,
                    "volume": [1, 0, 0, 1, 1],
                }
            ),
            "B": pd.DataFrame({"date": dates, "open": 100.0, "close": 100.0}),
        }
        risk = manager.RiskManager()
        positions = {"A": _position(0.5)}
        pending: dict[str, float] = {}
        for day, date in enumerate(dates[1:], start=1):
            target = {"B": 1.0} if day == 1 else None
            positions, pending, fills, fee, rejected = (
                execution.execute_stock_open(
                    positions, target, pending, date, prices, risk, 0.0, 0.02
                )
            )
            self.assertEqual(pending, {"A": 0.0} if day < 3 else {})
            self.assertEqual(rejected, {"buy": 0, "sell": int(day < 3)})
            expected = {
                1: [("B", "buy", 0.5, 100.0, "rebalance")],
                3: [("A", "sell", 0.5, 100.0, "passive")],
            }
            self.assertEqual(fills, expected.get(day, []))
            self.assertEqual(fee, 0.01 if day == 3 else 0.0)
            self.assertEqual("A" in positions, day < 3)
            net = 1.0 if day < 3 else 0.99
            self.assertAlmostEqual(
                positions["B"]["weight"] * net, 0.5, delta=1e-15
            )

    def test_randomized_cash_and_shares(self) -> None:
        """Reconcile a flat-price account in currency units across sessions."""
        rng = random.Random(203)
        dates = pd.bdate_range(_ENTRY, periods=97)
        quotes = {"A": 5.0, "B": 10.0, "C": 20.0, "D": 40.0}
        prices = {
            s: pd.DataFrame(
                {
                    "date": dates,
                    "open": price,
                    "close": price,
                    "volume": [rng.randrange(4) for _ in dates],
                }
            )
            for s, price in quotes.items()
        }
        risk = manager.RiskManager()
        positions: dict = {}
        pending: dict = {}
        shares = dict.fromkeys(quotes, 0.0)
        cash = nav = 1000.0
        for day, date in enumerate(dates[1:], start=1):
            target = None
            if day % 3:
                target = {
                    s: rng.choice((0.0, 0.125, 0.25, 0.5)) for s in quotes
                }
            buy = rng.choice((0.0, 0.001, 0.01))
            sell = rng.choice((0.0, 0.002, 0.02))
            positions, pending, fills, fee, _ = execution.execute_stock_open(
                positions, target, pending, date, prices, risk, buy, sell
            )
            for symbol, side, amount, price, _ in fills:
                self.assertEqual(price, quotes[symbol])
                self.assertGreater(prices[symbol].at[day, "volume"], 0)
                delta = nav * amount * (1 if side == "buy" else -1)
                shares[symbol] += delta / price
                cash -= delta + abs(delta) * (buy if side == "buy" else sell)
                self.assertGreaterEqual(cash, -1e-10, date)
                self.assertGreaterEqual(shares[symbol], -1e-10, date)
            nav *= 1 - fee
            values = {s: shares[s] * p for s, p in quotes.items()}
            # Allow for accumulated rounding in two different units, over
            # 96 sessions. This is 1e-13 of the original cash balance.
            self.assertAlmostEqual(
                cash + sum(values.values()), nav, delta=1e-10, msg=date
            )
            for symbol, value in values.items():
                weight = (
                    positions[symbol]["weight"] if symbol in positions else 0.0
                )
                self.assertAlmostEqual(
                    weight * nav, value, delta=1e-10, msg=date
                )
