import unittest

import pandas as pd

from jq_framework.signals.daily_portfolio import _position_status
from jq_framework.risk.manager import RiskManager


class DailyPortfolioAsOfTest(unittest.TestCase):
    def test_position_status_uses_only_rows_before_cutoff(self):
        df = pd.DataFrame({
            "date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-05"]),
            "open": [10.0, 9.8, 8.0],
            "close": [10.0, 9.8, 8.0],
        })
        cutoff = pd.Timestamp("2026-01-02")
        truncated = df[df["date"] <= cutoff]
        status = _position_status(
            "000001", truncated,
            {"entry_price": 10.0, "entry_date": "2026-01-01"},
            RiskManager(stop_loss=0.10, take_profit=0.30,
                        target_vol=None, stop_loss_mode="fixed"),
        )
        self.assertEqual(status["as_of"], "2026-01-02 00:00:00")
        self.assertEqual(status["status"], "monitor")
        self.assertAlmostEqual(status["pnl"], -0.02)


if __name__ == "__main__":
    unittest.main()
