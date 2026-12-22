import unittest

import pandas as pd

from jq_framework.backtest.execution import execution_returns
from jq_framework.backtest.limits import is_tradeable
from unittest.mock import patch


def _prices(rows):
    dates = pd.to_datetime([r[0] for r in rows])
    return pd.DataFrame({
        "date": dates,
        "open": [r[1] for r in rows],
        "close": [r[2] for r in rows],
    })


class ExecutionReturnTests(unittest.TestCase):
    def test_open_limit_uses_board_rule_in_force_on_trade_date(self):
        for sym, date, fraction, blocked in [
            ("300762", "2020-02-03", 0.10, True),
            ("300762", "2020-08-21", 0.10, True),
            ("300762", "2020-08-24", 0.10, False),
            ("300762", "2020-08-24", 0.20, True),
            ("301001", "2021-10-08", 0.20, True),
            ("688300", "2020-02-03", 0.10, False),
            ("600328", "2020-08-24", 0.10, True),
        ]:
            for side, sign in [("sell", -1), ("buy", 1)]:
                with self.subTest(sym=sym, date=date, side=side, fraction=fraction):
                    today = pd.Timestamp(date)
                    op = 100 * (1 + sign * fraction)
                    prices = {sym: _prices([(today - pd.offsets.BDay(), 100, 100),
                                            (today, op, op)])}
                    self.assertEqual(is_tradeable(sym, today, prices, side), not blocked)

    def test_new_position_starts_at_open(self):
        date = pd.Timestamp("2026-01-02")
        prices = {"A": _prices([
            ("2026-01-01", 99.0, 100.0),
            ("2026-01-02", 120.0, 130.0),
        ])}
        ret, legs = execution_returns({}, {"A": {"weight": 1.0}}, date, prices)
        self.assertAlmostEqual(ret, 130.0 / 120.0 - 1.0)
        self.assertEqual([leg["phase"] for leg in legs], ["intraday"])

    def test_sold_position_keeps_overnight_return(self):
        date = pd.Timestamp("2026-01-02")
        prices = {"A": _prices([
            ("2026-01-01", 99.0, 100.0),
            ("2026-01-02", 120.0, 130.0),
        ])}
        ret, legs = execution_returns({"A": {"weight": 1.0}}, {}, date, prices)
        self.assertAlmostEqual(ret, 120.0 / 100.0 - 1.0)
        self.assertEqual([leg["phase"] for leg in legs], ["overnight"])

    def test_rebalance_uses_both_legs(self):
        date = pd.Timestamp("2026-01-02")
        prices = {
            "A": _prices([
                ("2026-01-01", 99.0, 100.0),
                ("2026-01-02", 110.0, 121.0),
            ]),
            "B": _prices([
                ("2026-01-01", 99.0, 100.0),
                ("2026-01-02", 120.0, 132.0),
            ]),
        }
        ret, legs = execution_returns(
            {"A": {"weight": 1.0}},
            {"A": {"weight": 0.5}, "B": {"weight": 0.5}},
            date,
            prices,
        )
        # A overnight +10%; both post-trade positions earn +10% intraday.
        self.assertAlmostEqual(ret, 1.10 * 1.10 - 1.0)
        self.assertEqual(len(legs), 3)

    def test_layer_positions_can_use_float_weights(self):
        date = pd.Timestamp("2026-01-02")
        prices = {"A": _prices([
            ("2026-01-01", 99.0, 100.0),
            ("2026-01-02", 120.0, 130.0),
        ])}
        ret, _ = execution_returns({"A": 1.0}, {"A": 1.0}, date, prices)
        self.assertAlmostEqual(ret, 120.0 / 100.0 * (130.0 / 120.0) - 1.0)

    def test_portfolio_runner_calls_execution_decomposition(self):
        import jq_framework.backtest.portfolio_runner as runner

        dates = pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"])
        prices = pd.DataFrame({
            "date": dates,
            "open": [99.0, 105.0, 109.0],
            "close": [100.0, 108.0, 112.0],
        })

        class FakeFactor:
            name = "fake"

            def calc_cross_section(self, current, series_cache=None):
                return pd.Series({"A": 1.0})

        cfg = {
            "multifactor": {
                "universe": "u",
                "benchmark": "u",
                "factors": {"fake": {"weight": 1.0}},
                "select": {"top_n": 1, "turnover_buffer": 0,
                            "rebalance_days": 1},
                "backtest": {
                    "start": "2026-01-01", "end": "2026-01-03",
                    "cost": {"commission": 0.0, "slippage": 0.0,
                             "stamp_duty": 0.0},
                },
                "risk": {"target_vol": None, "stop_loss": None,
                         "take_profit": None, "max_leverage": 1.5},
                "market_timing": {"enabled": False},
            },
        }
        calls = []
        original = runner.execution_returns

        def spy(*args, **kwargs):
            calls.append((args[2], args[0], args[1]))
            return original(*args, **kwargs)

        with patch.object(runner, "get_index_constituents", return_value=["A"]), \
             patch.object(runner, "get_batch_daily", return_value={"A": prices}), \
             patch.object(runner, "get_index_daily", return_value=pd.DataFrame(
                 {"date": dates, "nav": [1.0, 1.0, 1.0]})), \
             patch.object(runner, "load_factor", return_value=FakeFactor()), \
             patch.object(runner, "execution_returns", side_effect=spy):
            result = runner.run_portfolio_backtest(cfg, verbose=False)

        # No overnight exposure on entry. The next session starts with A.
        self.assertEqual(
            [(date, list(pre), list(post)) for date, pre, post in calls],
            [
                (dates[0], [], []),
                (dates[0], [], []),
                (dates[1], [], []),
                (dates[1], [], ["A"]),
                (dates[2], ["A"], []),
                (dates[2], [], ["A"]),
            ],
        )
        self.assertAlmostEqual(result["total_return"], 112 / 105 - 1)

    def test_walk_forward_calls_execution_decomposition(self):
        import jq_framework.backtest.walk_forward as walk_forward
        from jq_framework.factors.base import FactorBase

        dates = pd.date_range("2026-01-01", periods=6, freq="D")
        prices = pd.DataFrame({
            "date": dates,
            "open": [99.0, 100.0, 120.0, 121.0, 122.0, 123.0],
            "close": [100.0, 110.0, 130.0, 132.0, 133.0, 134.0],
        })

        class FakeFactor:
            name = "fake"
            calc_series = FactorBase.calc_series

            def calc_cross_section(self, current, series_cache=None):
                return pd.Series({"A": 1.0})

        cfg = {
            "multifactor": {
                "universe": "u", "benchmark": "u",
                "factors": {"fake": {"weight": 1.0}},
                "select": {"top_n": 1, "turnover_buffer": 0,
                            "rebalance_days": 1},
                "backtest": {"start": "2026-01-01", "end": "2026-01-06",
                             "cost": {"commission": 0.0, "slippage": 0.0,
                                      "stamp_duty": 0.0}},
                "risk": {"target_vol": None, "stop_loss": None,
                         "take_profit": None, "max_leverage": 1.5},
                "market_timing": {"enabled": False},
                "walk_forward": {"weighting": "static", "min_ic_abs": 0.01,
                                 "ic_freq": 1},
            },
        }
        calls = []
        original = walk_forward.execution_returns

        def spy(*args, **kwargs):
            calls.append((args[0], args[1]))
            return original(*args, **kwargs)

        with patch.object(walk_forward, "get_index_constituents",
                          return_value=["A"]), \
             patch.object(walk_forward, "get_batch_daily",
                          return_value={"A": prices}), \
             patch.object(walk_forward, "get_index_daily",
                          return_value=pd.DataFrame({"date": dates,
                                                     "nav": [1.0] * len(dates)})), \
             patch.object(walk_forward, "load_factor", return_value=FakeFactor()), \
             patch.object(walk_forward, "_train_factor_directions",
                          return_value=[(FakeFactor(), 1.0, 1, 0.1, 2.0, 0.1)]), \
             patch.object(walk_forward, "is_tradeable", return_value=True), \
             patch.object(walk_forward, "execution_returns", side_effect=spy):
            walk_forward.run_walk_forward(cfg, train_days=2, test_days=2,
                                          step_days=2, horizon=1, verbose=False)

        self.assertTrue(any(not pre and "A" in post for pre, post in calls))


if __name__ == "__main__":
    unittest.main()
