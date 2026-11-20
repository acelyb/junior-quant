import unittest

import pandas as pd

from jq_framework.risk.manager import RiskManager
from jq_framework.signals.daily_portfolio import _position_status, _signal_weights


class DailyPortfolioContractTest(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-05"]),
            "open": [10.0, 9.5, 8.9],
            "close": [10.0, 9.6, 8.9],
        })
        self.risk = RiskManager(stop_loss=0.10, take_profit=0.30,
                                target_vol=None, stop_loss_mode="fixed")

    def test_held_position_stop_is_review_next_open(self):
        status = _position_status(
            "000001", self.df,
            {"entry_price": 10.0, "entry_date": "2026-01-01"}, self.risk)
        self.assertEqual(status["status"], "triggered")
        self.assertEqual(status["reason"], "stop_loss")
        self.assertEqual(status["action"], "review_next_open")
        self.assertAlmostEqual(status["pnl"], -0.11)

    def test_missing_entry_price_is_explicit(self):
        status = _position_status("000001", self.df, None, self.risk)
        self.assertEqual(status["status"], "cannot_compute")
        self.assertEqual(status["data_status"], "missing_entry_price")
        self.assertEqual(status["action"], "hold")

    def test_relative_weights_are_normalized(self):
        weights = _signal_weights(["000001", "000002"],
                                  {"000001": self.df, "000002": self.df.copy()},
                                  self.risk, pd.Timestamp("2026-01-05"))
        self.assertAlmostEqual(sum(weights.values()), 1.0)
        self.assertEqual(set(weights), {"000001", "000002"})

    def test_vol_weights_include_asof_close_for_next_open(self):
        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        dfs = {
            "000001": pd.DataFrame({"date": dates, "open": [10] * 5,
                                    "close": [10, 10, 10, 10, 20]}),
            "000002": pd.DataFrame({"date": dates, "open": [10] * 5,
                                    "close": [10, 10, 10, 10, 10]}),
        }
        risk = RiskManager(target_vol=0.15, lookback=2, max_leverage=10)
        as_of = dates[-1]
        actual = _signal_weights(list(dfs), dfs, risk, as_of)
        cutoff = as_of + pd.Timedelta(days=1)
        mults = {s: risk.vol_weight_multiplier(s, cutoff, dfs) for s in dfs}
        total = sum(mults.values())
        expected = {s: mults[s] / total for s in dfs}
        self.assertEqual(actual, expected)
        self.assertNotEqual(actual, {
            s: risk.vol_weight_multiplier(s, as_of, dfs)
            / sum(risk.vol_weight_multiplier(x, as_of, dfs) for x in dfs)
            for s in dfs
        })


if __name__ == "__main__":
    unittest.main()
