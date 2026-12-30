"""Check multi-stock ML rebalances and risk exits against a cash ledger."""

import numpy as np
import pandas as pd

from scripts import audit_common
from tests import ml_replay


def _prices() -> dict[str, pd.DataFrame]:
    """Three leaders per signal, with blocked opens and two risk exits."""
    prices = {}
    for symbol in "ABCDEFGHIJKL":
        frame = pd.DataFrame(
            {
                "date": ml_replay.DATES,
                "open": 100.0,
                "close": 100.0,
                "volume": 1000,
            }
        )
        if symbol in "ABC":
            frame.loc[: ml_replay.TRAIN - 1, ["open", "close"]] = 98.0
        if symbol in "JKL":
            history = 100 * 1.05 ** np.arange(1 - ml_replay.TRAIN, 1)
            frame.loc[: ml_replay.TRAIN - 1, "open"] = history
            frame.loc[: ml_replay.TRAIN - 1, "close"] = history
        prices[symbol] = frame

    # A triggers a stop but cannot sell at the first attempt. B later
    # leaves the target basket and is locked for a different reason.
    start = ml_replay.TRAIN
    a, b = prices["A"], prices["B"]
    a.loc[start:, "open"] = [100, 100, 84.6, 88, 86, 86, 86, 86]
    a.loc[start:, "close"] = [100, 94, 86, 86, 86, 86, 86, 86]
    b.loc[start:, "open"] = [100, 100, 102, 108, 108, 97.2, 99, 99]
    b.loc[start:, "close"] = [100, 100, 108, 108, 108, 98, 99, 99]
    prices["C"].loc[start + 1 :, ["open", "close"]] = 110.0

    # On the last day E triggers a take profit while D and F have
    # equal share counts but different market values.
    for symbol, rows in {
        "D": [(100, 102), (100, 102), (103, 103), (104, 107)],
        "E": [(100, 102), (100, 105), (106, 110), (113, 114)],
        "F": [(100, 102), (100, 100), (100, 99), (98, 97)],
    }.items():
        prices[symbol].loc[start + 4 :, ["open", "close"]] = rows
    return prices


def _trade_plan(loss: bool, profit: bool) -> dict[int, dict[str, float]]:
    """Expected signed notionals in currency, derived without engine output."""
    # Start with 300. C is blocked. Two purchases of 100 plus fees leave 98.
    # Only the net proceeds from A can increase B outside a rebalance.
    add_b = 88 * 0.98 / 1.01 if loss else 0.0
    units_b = 1 + add_b / 108
    cash = 98 if loss else 98 + 88 * 0.98
    # B remains frozen, so D, E and F share just the cash, including fees.
    each = cash / (3 * 1.01)
    plan = {
        1: {"A": 100.0, "B": 100.0},
        3: {"A": -88.0},
        5: dict.fromkeys("DEF", each),
        6: {"B": -99 * units_b},
        7: {"E": -113 * each / 100},
    }
    if loss:
        plan[3]["B"] = add_b
    if profit:
        # D and F have equal shares, so their opening values are in the
        # ratio 104:98. The proceeds of B's passive sale stay in cash.
        budget = 113 * each / 100 * 0.98 / 1.01
        plan[7].update(D=budget * 104 / 202, F=budget * 98 / 202)
    return plan


class BasketReplayTest(ml_replay.ReplayCase):
    """Follow three equal targets through two four-day windows."""

    def setUp(self) -> None:
        """Use a five percent stop loss and twelve percent take profit."""
        super().setUp()
        self.prices = _prices()
        mf = self.cfg["multifactor"]
        mf["select"].update(top_n=3, rebalance_days=4)
        mf["risk"].update(stop_loss=0.05, take_profit=0.12)

    def test_signal_and_book(self) -> None:
        """Keep intended orders distinct from actual post-fee holdings."""
        result, _ = self.replay(self.root, self.prices, self.models)
        tape = result["attribution_log"]
        selections = audit_common.selections_by_date(tape["selection_scores"])
        self.assertEqual(
            list(map(pd.Timestamp, selections)), list(ml_replay.DAYS[::4])
        )
        for window, (key, ref) in enumerate(selections.items()):
            self.assertEqual(ref["window"], window)
            expected = list(("ABC", "DEF")[window])
            previous = ["B"] if window else []
            signal = self.signal(4 * window, window, previous)
            self.assertEqual(sorted(signal["target"]), expected)
            self.assertGreater(
                signal["score"].loc[expected].min(),
                signal["score"].drop(expected).max(),
            )
            self.assertEqual(ref["previous"], previous)
            report = audit_common.compare(tape, key, ref, signal)
            self.assertTrue(report["target_match"])
            self.assertEqual(
                report["submitted_weights"], dict.fromkeys(expected, 1 / 3)
            )
            self.assertEqual(report["max_abs_submitted_weight_diff"], 0.0)
            self.assertEqual(
                pd.Timestamp(report["execution_date"]),
                ml_replay.DAYS[4 * window + 1],
            )
            actual = report["execution_weights"]
            self.assertEqual(sorted(actual), list("BDEF" if window else "AB"))
            self.assertGreater(report["max_abs_weight_diff"], 0)
        positions = {
            s: {"entry_price": 100, "entry_date": ml_replay.DAYS[1]}
            for s in "AB"
        }
        for day in (1, 2):
            signal = self.signal(day, 0, list(positions), positions=positions)
            status = signal["position_status"]
            self.assertEqual(status["A"]["reason"], "stop_loss")
            self.assertEqual(status["A"]["action"], "review_next_open")
            self.assertEqual(status["B"]["action"], "hold")

    def test_risk_proceeds(self) -> None:
        """Exercise both switches separately and together on identical bars."""
        for loss, profit in [
            (False, False),
            (False, True),
            (True, False),
            (True, True),
        ]:
            with self.subTest(stop_loss=loss, take_profit=profit):
                root = self.root / f"loss_{loss}_profit_{profit}"
                root.mkdir()
                result, nav = self.replay(
                    root,
                    self.prices,
                    {},
                    reinvest_stop_loss=loss,
                    reinvest_take_profit=profit,
                )
                self.assertEqual(result["rejected_buys"], 1)
                self.assertEqual(result["rejected_sells"], 2)
                self.assertEqual(
                    result["stop_count"], {"stop_loss": 1, "take_profit": 1}
                )
                self.assertEqual(
                    [
                        (r["sell_date"], r["symbol"], r["reason"])
                        for r in result["exit_events"]
                    ],
                    [
                        (ml_replay.DAYS[3], "A", "stop_loss"),
                        (ml_replay.DAYS[6], "B", "passive"),
                        (ml_replay.DAYS[7], "E", "take_profit"),
                    ],
                )
                self._check_book(result, nav, _trade_plan(loss, profit))

    def test_reinvestment_needs_a_tradable_buyer(self) -> None:
        """Only eligible holdings share the proceeds, otherwise keep cash."""
        last = ml_replay.TRAIN + 7
        self.prices["F"].loc[last, ["open", "close"]] = 108.9
        for blocked in (False, True):
            with self.subTest(zero_volume=blocked):
                self.prices["D"].loc[last, "volume"] = 0 if blocked else 1000
                root = self.root / f"blocked_{blocked}"
                root.mkdir()
                result, nav = self.replay(root, self.prices, {})
                plan = _trade_plan(True, True)
                sale = plan[7]["E"]
                plan[7] = {"E": sale}
                if not blocked:
                    plan[7]["D"] = -sale * 0.98 / 1.01
                self.assertEqual(result["rejected_buys"], 3 if blocked else 2)
                self._check_book(result, nav, plan)

    def _check_book(
        self, result: dict, nav: pd.DataFrame, plan: dict[int, dict[str, float]]
    ) -> None:
        """Check fills, post-fee positions, cash and NAV on each session."""
        tape = result["attribution_log"]
        self.assertEqual(list(nav.date), list(ml_replay.DAYS))
        fills = tape["open_fills"]
        self.assertEqual(
            [r["date"] for r in fills],
            [ml_replay.DAYS[i] for i, trades in plan.items() for _ in trades],
        )
        self.assertEqual(
            [r["date"] for r in tape["rebalance_executions"]],
            list(ml_replay.DAYS[[1, 5]]),
        )
        cash = 300.0
        units: dict[str, float] = {}
        cost = 0.0
        previous: dict[str, float] = {}
        balances = []
        for i, day in enumerate(ml_replay.DAYS):
            bars = {
                s: df.iloc[ml_replay.TRAIN + i] for s, df in self.prices.items()
            }
            opening = cash + sum(q * bars[s].open for s, q in units.items())
            self._check_legs(tape, i, "overnight", previous)
            trades = plan.get(i, {})
            today = [row for row in fills if row["date"] == day]
            self.assertCountEqual([r["symbol"] for r in today], trades.keys())
            # The sell must precede purchases. Same-side ties can be filled
            # in any order without altering the ledger.
            self.assertEqual(
                [r["side"] for r in today],
                ["sell" if amount < 0 else "buy" for amount in trades.values()],
            )
            for row in today:
                symbol = row["symbol"]
                amount = trades[symbol]
                price = bars[symbol].open
                self.assertEqual(row["price"], price)
                self.assertAlmostEqual(
                    row["weight"], abs(amount) / opening, delta=ml_replay.TOL
                )
                if amount < 0:
                    self.assertAlmostEqual(
                        units.pop(symbol), -amount / price, delta=ml_replay.TOL
                    )
                    fee = -amount * 0.02
                else:
                    units[symbol] = units.get(symbol, 0.0) + amount / price
                    fee = amount * 0.01
                cash -= amount + fee
                self.assertGreaterEqual(cash / 300, -ml_replay.TOL)
                cost += fee / opening

            marked = {s: q * bars[s].open for s, q in units.items()}
            net = cash + sum(marked.values())
            expected = {s: value / net for s, value in marked.items()}
            self._check_legs(tape, i, "intraday", expected)
            if i in (1, 5):
                self._check_weights(
                    tape["rebalance_executions"][i // 4]["weights"], expected
                )
            closing = cash + sum(q * bars[s].close for s, q in units.items())
            previous = {
                s: q * bars[s].close / closing for s, q in units.items()
            }
            balances.append(closing / 300)
            self.assertAlmostEqual(
                nav.nav.iloc[i],
                closing / 300,
                delta=ml_replay.TOL,
                msg=str(day),
            )

        self.assertAlmostEqual(result["total_cost"], cost, delta=ml_replay.TOL)
        self.assertAlmostEqual(
            result["total_return"], balances[-1] - 1, delta=ml_replay.TOL
        )
        for report, start, end in zip(
            result["window_reports"],
            [1, balances[3]],
            balances[3::4],
            strict=True,
        ):
            self.assertAlmostEqual(
                report["window_return"], end / start - 1, delta=ml_replay.TOL
            )

    def _check_legs(
        self, tape: dict, i: int, phase: str, expected: dict[str, float]
    ) -> None:
        """Match each return to the shares held at the start of that phase."""
        legs = [
            r
            for r in tape["daily_returns"]
            if r["date"] == ml_replay.DAYS[i] and r["phase"] == phase
        ]
        self.assertCountEqual([r["symbol"] for r in legs], expected.keys())
        self._check_weights({r["symbol"]: r["weight"] for r in legs}, expected)
        index = ml_replay.TRAIN + i
        for row in legs:
            frame = self.prices[row["symbol"]]
            opening = frame.open.iloc[index]
            if phase == "overnight":
                change = opening / frame.close.iloc[index - 1] - 1
            else:
                change = frame.close.iloc[index] / opening - 1
            self.assertEqual(row["ret"], change)

    def _check_weights(self, actual: dict, expected: dict) -> None:
        self.assertEqual(actual.keys(), expected.keys())
        for symbol, weight in expected.items():
            self.assertAlmostEqual(
                actual[symbol], weight, delta=ml_replay.TOL, msg=symbol
            )
        self.assertAlmostEqual(
            1 - sum(actual.values()),
            1 - sum(expected.values()),
            delta=ml_replay.TOL,
        )

    def test_recovered_stop(self) -> None:
        """A blocked risk exit must be reassessed at the next open."""
        start = ml_replay.TRAIN
        a = self.prices["A"]
        a.loc[start + 2, "close"] = 89.0
        a.loc[start + 3 :, ["open", "close"]] = 96.0
        result, _ = self.replay(self.root, self.prices, self.models)
        self.assertEqual(result["stop_count"]["stop_loss"], 0)
        self.assertEqual(result["rejected_sells"], 2)
        sales = [
            (r["sell_date"], r["reason"], r["sell_price"])
            for r in result["exit_events"]
            if r["symbol"] == "A"
        ]
        self.assertEqual(sales, [(ml_replay.DAYS[5], "passive", 96.0)])
