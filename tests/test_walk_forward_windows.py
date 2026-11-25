import unittest

import pandas as pd

from jq_framework.backtest.walk_forward import _segment_dates


class WalkForwardWindowDateTest(unittest.TestCase):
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
