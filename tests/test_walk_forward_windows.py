import unittest
from unittest.mock import patch

import pandas as pd

from jq_framework.backtest import walk_forward
from jq_framework.backtest.walk_forward import _segment_dates


class WalkForwardWindowDateTest(unittest.TestCase):
    def test_empty_price_calendar_reports_requested_range(self):
        cfg = {"multifactor": {"universe": "csi1000", "benchmark": "csi1000",
                               "backtest": {"start": "2016-11-24", "end": "2026-08-31"}}}
        outside_range = pd.DataFrame({"date": [pd.Timestamp("2010-01-04")]})
        with patch.object(walk_forward, "get_index_constituents", return_value=["000028"]), \
             patch.object(walk_forward, "describe_index_constituents", return_value={}), \
             patch.object(walk_forward, "get_batch_daily") as fetch:
            for data in ({}, {"000028": outside_range}):
                fetch.return_value = data
                for verbose in (True, False):
                    with self.subTest(nonempty=bool(data), verbose=verbose):
                        with self.assertRaisesRegex(ValueError, "2015-10-18 至 2026-08-31 无可用日线"):
                            walk_forward.run_walk_forward(cfg, verbose=verbose, read_only=True)

    def test_optional_oos_start_aligns_first_test_window(self):
        dates = list(pd.date_range("2020-01-01", periods=20, freq="D"))
        windows = _segment_dates(
            dates, train_days=4, test_days=2, step_days=2,
            test_start="2020-01-10",
        )
        self.assertEqual(windows[0][0][0], pd.Timestamp("2020-01-06"))
        self.assertEqual(windows[0][1][0], pd.Timestamp("2020-01-10"))

    def test_default_window_semantics_are_unchanged(self):
        dates = list(pd.date_range("2020-01-01", periods=10, freq="D"))
        windows = _segment_dates(dates, train_days=3, test_days=2, step_days=2)
        self.assertEqual(windows[0][0][0], pd.Timestamp("2020-01-01"))
        self.assertEqual(windows[0][1][0], pd.Timestamp("2020-01-04"))


if __name__ == "__main__":
    unittest.main()
