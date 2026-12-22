import unittest
from contextlib import ExitStack
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from jq_framework.backtest import walk_forward as wf
from tests.test_walk_forward_liquidation import Factor


class MLHistoryGateTest(unittest.TestCase):
    def test_open_cancels_purchase_after_membership_changes_overnight(self):
        dates = pd.bdate_range("2020-01-02", periods=6)
        bars = pd.DataFrame({"date": dates, "open": 100., "close": 100., "volume": 100})
        prices = {"old": bars, "new": bars}
        timeline = {d: frozenset(["old" if d <= dates[2] else "new"]) for d in dates}
        cfg = {"multifactor": {
            "universe": "u", "benchmark": "u", "factors": {"test": {"weight": 1}},
            "select": {"top_n": 1, "rebalance_days": 1, "turnover_buffer": 0},
            "universe_provenance": {"require_point_in_time": True},
            "walk_forward": {"weighting": "ml"},
            "risk": {"stop_loss": None, "take_profit": None, "target_vol": None},
            "backtest": {"start": str(dates[0].date()), "end": str(dates[-1].date())},
        }}
        model = Mock()
        model.feature_importance.return_value = np.array([1.])
        with ExitStack() as mocks:
            for name, value in {
                "load_membership_timeline": (timeline, {"point_in_time": True, "point_in_time_supported": True}),
                "get_batch_daily": prices, "load_factor": Factor("test"), "_build_series_caches": {},
                "_train_ml_model": (model, ["test"], {"status": "ok"}),
                "get_index_daily": pd.DataFrame({"date": dates, "nav": 1.01**np.arange(len(dates))}),
            }.items():
                mocks.enter_context(patch.object(wf, name, return_value=value))
            def score(current, *args, **kwargs):
                ranks = pd.Series(1., index=list(current))
                return ranks, {"test": ranks}

            mocks.enter_context(patch.object(wf, "composite_score_ml", side_effect=score))
            run = wf.run_walk_forward(cfg, train_days=2, test_days=4, step_days=4,
                                      attribution=True, verbose=False)
        tape = run["attribution_log"]
        self.assertEqual(list(tape["selection_scores"][0]["selected"]), ["old"])
        orders = {r["date"]: r["weights"] for r in tape["rebalance_orders"]}
        self.assertEqual(orders[dates[3]], {})
        executions = tape["rebalance_executions"]
        self.assertEqual(executions[0]["signal_date"], dates[2])
        self.assertEqual(executions[0]["date"], dates[3])
        self.assertEqual(executions[0]["weights"], {})
        self.assertEqual(list(executions[1]["weights"]), ["new"])
        self.assertEqual(orders[dates[4]], {"new": 1.})
        buys = [(f["date"], f["symbol"]) for f in tape["open_fills"] if f["side"] == "buy"]
        self.assertEqual(buys[0], (dates[4], "new"))
        self.assertTrue(all(symbol == "new" for _, symbol in buys))

    def test_candidate_age_at_signal_close_with_locked_old_position(self):
        dates = pd.bdate_range("2020-01-02", periods=25)
        bars = pd.DataFrame({"date": dates, "open": 100., "close": 100., "volume": 100})
        prices = {"old": bars.copy(), "young": bars.drop([0, 21]).copy()}
        prices["old"].loc[23, "volume"] = 0  # retained until the exit can fill
        cfg = {"multifactor": {"universe": "u", "benchmark": "u", "factors": {"test": {"weight": 1}},
                               "select": {"top_n": 1, "rebalance_days": 1, "turnover_buffer": 0},
                               "walk_forward": {"weighting": "ml"},
                               "risk": {"stop_loss": None, "take_profit": None, "target_vol": None},
                               "backtest": {"start": str(dates[0].date()), "end": str(dates[-1].date())}}}
        model = Mock()
        model.feature_importance.return_value = np.array([1.])
        observed = []

        def score(current, *args, **kwargs):
            observed.append((len(current["old"]), len(current["young"])))
            return pd.Series({"young": 2., "old": 1.}), {}

        with ExitStack() as mocks:
            for name, value in {
                "get_index_constituents": list(prices), "get_batch_daily": prices, "describe_index_constituents": {},
                "load_factor": Factor("test"), "_build_series_caches": {},
                "_train_ml_model": (model, ["test"], {"status": "ok"}),
                "get_index_daily": pd.DataFrame({"date": dates, "nav": 1.01**np.arange(len(dates))}),
            }.items():
                mocks.enter_context(patch.object(wf, name, return_value=value))
            mocks.enter_context(patch.object(wf, "composite_score_ml", side_effect=score))
            def run(min_bars):
                return wf.run_walk_forward(cfg, train_days=20, test_days=5, step_days=5, verbose=False,
                                           attribution=True, collect_exit_events=True, collect_exit_pnls=True,
                                           ml_min_history_bars=min_bars)

            control = run(0)
            observed.clear()
            filtered = run(21)
        self.assertEqual(observed[:3], [(21, 20), (22, 20), (23, 21)])
        self.assertEqual(control["attribution_log"]["rebalance_orders"][0]["weights"], {"young": 1.})
        orders = {r["date"]: r["weights"] for r in filtered["attribution_log"]["rebalance_orders"]}
        self.assertEqual(orders[dates[21]], {"old": 1.})
        self.assertEqual(orders[dates[23]], {"young": 1.})
        self.assertEqual([(e["symbol"], e["sell_date"]) for e in filtered["exit_events"]], [("old", dates[24])])
