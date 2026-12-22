import unittest
from contextlib import ExitStack
from unittest.mock import patch

import pandas as pd

from jq_framework.backtest import walk_forward as wf
from jq_framework.backtest.execution import execute_stock_open
from jq_framework.risk.manager import RiskManager
from tests.test_walk_forward_liquidation import Factor


class StockOpenTest(unittest.TestCase):
    def test_single_layer_preserves_idle_cash_and_retries_missing_quote(self):
        dates = pd.bdate_range("2022-01-03", periods=9)
        prices = {s: pd.DataFrame({"date": dates, "open": 100., "close": 100., "volume": 100})
                  for s in "ABCD"}
        prices["C"].loc[3, ["open", "close"]] = 110.  # initial buy rejected
        prices["A"].loc[4, ["open", "close"]] = 94.   # stop fills
        prices["B"] = prices["B"].drop(5)              # ordinary exit has no quote
        factor = Factor("test")
        # 两日调仓，使止损发生在非调仓日，再检查受阻卖单的重试。
        cfg = {"multifactor": {
            "universe": "u", "benchmark": "u", "factors": {"test": {"weight": 1}},
            "select": {"top_n": 3, "rebalance_days": 2, "turnover_buffer": 0},
            "risk": {"stop_loss": 0.05, "take_profit": None, "target_vol": None},
            "backtest": {"start": str(dates[0].date()), "end": str(dates[-1].date()),
                         "cost": {"commission": .001, "stamp_duty": .002, "slippage": 0}},
        }}

        def score(current, directed, **kwargs):
            names = list("ABC") if current["D"]["date"].iloc[-1] < dates[4] else ["D"]
            return pd.Series(1., index=names), {}

        with ExitStack() as mocks:
            for name, value in {
                "get_index_constituents": list(prices), "get_batch_daily": prices,
                "describe_index_constituents": {}, "_build_series_caches": {},
                "load_factor": factor, "_train_factor_directions": [(factor, 1., 1, .1, 1., .1)],
                "get_index_daily": pd.DataFrame({"date": dates, "nav": 1.01**pd.RangeIndex(len(dates))}),
            }.items():
                mocks.enter_context(patch.object(wf, name, return_value=value))
            mocks.enter_context(patch.object(wf, "composite_score", side_effect=score))
            run = wf.run_walk_forward(cfg, train_days=2, test_days=7, step_days=7, verbose=False,
                                      attribution=True, collect_exit_pnls=True, collect_exit_events=True)
        events = [(e["symbol"], e["sell_date"], e["reason"]) for e in run["exit_events"]]
        self.assertEqual(events, [("A", dates[4], "stop_loss"), ("B", dates[6], "passive")])
        legs = pd.DataFrame(run["attribution_log"]["daily_returns"])
        post = legs[legs.phase == "intraday"].pivot(index="date", columns="symbol", values="weight")
        # Start with 300. A and B cost 100 each, C is rejected. The sale
        # at 94 can only reinvest its actual proceeds, leaving cash intact.
        cash = 300 - 200 * 1.001
        reinvested = 94 * 0.997 / 1.001
        remaining_nav = cash + 100 + reinvested
        survivor = (100 + reinvested) / remaining_nav
        self.assertAlmostEqual(post.at[dates[4], "B"], survivor, delta=1e-14)
        cash_after = (1 - post.at[dates[4], "B"]) * remaining_nav
        self.assertAlmostEqual(cash_after, cash, delta=1e-12)
        # B has no return leg that day but is still in the post-open book.
        books = {
            row["date"]: row["weights"]
            for row in run["attribution_log"]["rebalance_executions"]
        }
        self.assertIn("B", books[dates[5]])
        self.assertIn("D", books[dates[5]])
        self.assertTrue(pd.isna(post.at[dates[5], "B"]))
        # B still occupies capital on the day D is bought. On the following
        # open B earns the overnight leg before it sells, with no intraday leg.
        d_buy = (1 - survivor) / 1.001
        self.assertAlmostEqual(post.at[dates[5], "D"], d_buy / (1 - d_buy * .001))
        self.assertTrue(((legs.date == dates[6]) & (legs.symbol == "B") & (legs.phase == "overnight")).any())
        self.assertTrue(pd.isna(post.at[dates[6], "B"]))

    def test_cash_policy_only_withholds_stop_loss_on_non_rebalance_days(self):
        dates = pd.bdate_range("2022-01-03", periods=2)
        prices = {s: pd.DataFrame({"date": dates, "open": [100., op], "close": [100., op]})
                  for s, op in (("loss", 94.), ("profit", 106.), ("hold", 100.))}
        book = {s: {"weight": .2, "entry_date": dates[0], "entry_price": 100.} for s in prices}
        risk = RiskManager(stop_loss=.05, take_profit=.05)
        def run(reinvest, target=None, reinvest_profit=True):
            return execute_stock_open(book, target, {}, dates[1], prices, risk, .001, .002,
                                      reinvest_stop_loss=reinvest, reinvest_take_profit=reinvest_profit)
        for reinvest, proceeds in ((True, .4), (False, .2)):
            positions, _, fills, fee, _ = run(reinvest)
            self.assertEqual([(side, reason) for _,side,_,_,reason in fills],
                             [("sell", "stop_loss"), ("sell", "take_profit"), ("buy", "stop_reinvest")])
            self.assertAlmostEqual(fills[-1][2] * 1.001, proceeds * .998)
            cash = (1 - positions["hold"]["weight"]) * (1 - fee)
            self.assertAlmostEqual(cash, .4 + (.4 - proceeds) * .998)
        both_cash, _, fills, fee, _ = run(False, reinvest_profit=False)
        self.assertTrue(all(side == "sell" for _, side, *_ in fills))
        self.assertAlmostEqual((1 - both_cash["hold"]["weight"]) * (1 - fee), .4 + .4 * .998)
        self.assertEqual(run(True, {"hold": 1.}), run(False, {"hold": 1.}, False))

        # On an interim risk exit only a still-eligible survivor may receive proceeds.
        prices["removed"] = prices["hold"].copy()
        book["removed"] = dict(book["hold"])
        positions, _, fills, fee, _ = execute_stock_open(
            book, None, {}, dates[1], prices, risk, .001, .002, eligible_buys={"hold"})
        self.assertEqual([symbol for symbol, side, *_ in fills if side == "buy"], ["hold"])
        self.assertAlmostEqual(positions["removed"]["weight"] * (1 - fee), .2)

    def test_locked_existing_position_and_superseded_sale(self):
        dates = pd.bdate_range("2020-01-02", periods=3)
        price = pd.DataFrame({"date": dates, "open": [100., 100., 110.], "close": [100., 100., 110.],
                              "volume": [100, 0, 100]})
        initial = {"A": {"weight": .4, "entry_price": 100., "entry_date": dates[0]}}
        risk = RiskManager(stop_loss=None, take_profit=None)
        book, deferred, fills, cost, _ = execute_stock_open(
            initial, {}, {}, dates[1], {"A": price}, risk, .001, .002)
        self.assertEqual((book, deferred, fills, cost), (initial, {"A": 0.}, [], 0.))
        # New target cancels the old exit. A locked buy cannot erase the existing shares.
        book, deferred, fills, cost, rejected = execute_stock_open(
            book, {"A": 1.}, deferred, dates[2], {"A": price}, risk, .001, .002)
        self.assertEqual((book, deferred, fills, cost), (initial, {}, [], 0.))
        self.assertEqual(rejected["buy"], 1)
