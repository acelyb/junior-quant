import unittest

import pandas as pd

from jq_framework.data.fetchers.fetcher import get_index_daily


class IndexDailyPitTest(unittest.TestCase):
    def test_membership_changes_are_applied_as_of_each_date(self):
        dates = pd.date_range("2026-01-01", periods=3, freq="D")
        prices = {
            "000001": pd.DataFrame({"date": dates, "close": [100.0, 110.0, 121.0]}),
            "000002": pd.DataFrame({"date": dates, "close": [100.0, 100.0, 100.0]}),
        }
        membership = {
            dates[0]: frozenset({"000001"}),
            dates[1]: frozenset({"000002"}),
            dates[2]: frozenset({"000002"}),
        }
        out = get_index_daily(["000001", "000002"], prices,
                              start="2026-01-01", membership_by_date=membership)
        # First row is the normalized start.  The second day follows 000002,
        # while the fixed-universe result would include 000001's +10% return.
        self.assertEqual(out["nav"].tolist(), [1.0, 1.0, 1.0])

    def test_default_fixed_membership_is_unchanged(self):
        dates = pd.date_range("2026-01-01", periods=2, freq="D")
        prices = {
            "000001": pd.DataFrame({"date": dates, "close": [100.0, 110.0]}),
            "000002": pd.DataFrame({"date": dates, "close": [100.0, 100.0]}),
        }
        out = get_index_daily(["000001", "000002"], prices, start="2026-01-01")
        self.assertAlmostEqual(float(out.iloc[-1]["nav"]), 1.05)


if __name__ == "__main__":
    unittest.main()
