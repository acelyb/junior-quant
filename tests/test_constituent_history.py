import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from jq_framework.data.fetchers.constituent_history import normalize_snapshot, write_snapshot


class ConstituentHistoryTest(unittest.TestCase):
    def _raw(self):
        return pd.DataFrame({
            "日期": ["2026-11-19", "2026-11-19"],
            "指数代码": ["000852", "000852"],
            "成分券代码": ["000002", "600000"],
            "成分券名称": ["A", "B"],
            "交易所": ["深交所", "上交所"],
        })

    def test_normalize_requires_one_snapshot_date(self):
        out = normalize_snapshot(self._raw(), "csi1000",
                                  datetime(2026, 11, 20, tzinfo=timezone.utc))
        self.assertEqual(out["snapshot_date"].nunique(), 1)
        self.assertEqual(out["symbol"].tolist(), ["000002", "600000"])

    def test_write_is_append_only(self):
        with TemporaryDirectory() as td:
            out = normalize_snapshot(self._raw(), "csi1000",
                                     datetime(2026, 11, 20, tzinfo=timezone.utc))
            path = write_snapshot(out, td)
            self.assertTrue(path.exists())
            self.assertEqual(len(list(Path(td, "csi1000").glob("*.parquet"))), 1)
            with self.assertRaises(FileExistsError):
                write_snapshot(out, td)


if __name__ == "__main__":
    unittest.main()
