import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from jq_framework.data.fetchers.constituent_history import (
    load_snapshot_as_of,
    load_membership_timeline,
    normalize_snapshot,
    write_snapshot,
)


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

    def test_load_snapshot_as_of_never_uses_future_file(self):
        with TemporaryDirectory() as td:
            for snap_date, retrieved in (("2026-01-15", "2026-01-16"),
                                          ("2026-06-15", "2026-06-16")):
                raw = self._raw().assign(日期=snap_date)
                out = normalize_snapshot(raw, "csi1000",
                                         pd.Timestamp(retrieved).to_pydatetime())
                write_snapshot(out, td)

            selected, path = load_snapshot_as_of("csi1000", "2026-03-01", td)
            self.assertIn("20260115", path.name)
            self.assertEqual(str(selected["snapshot_date"].iloc[0]), "2026-01-15")
            with self.assertRaises(FileNotFoundError):
                load_snapshot_as_of("csi1000", "2025-12-31", td)

    def test_membership_timeline_reuses_latest_snapshot_without_future_leak(self):
        with TemporaryDirectory() as td:
            for snap_date, retrieved, symbols in (
                    ("2026-01-15", "2026-01-16", ["000002", "600000"]),
                    ("2026-06-15", "2026-06-16", ["000003", "600001"])):
                raw = pd.DataFrame({
                    "日期": [snap_date] * 2,
                    "指数代码": ["000852"] * 2,
                    "成分券代码": symbols,
                    "成分券名称": ["A", "B"],
                    "交易所": ["深交所", "上交所"],
                })
                out = normalize_snapshot(raw, "csi1000",
                                         pd.Timestamp(retrieved).to_pydatetime())
                write_snapshot(out, td)

            timeline, meta = load_membership_timeline(
                "csi1000", ["2026-02-01", "2026-07-01"], td)
            self.assertEqual(timeline[pd.Timestamp("2026-02-01")],
                             frozenset({"000002", "600000"}))
            self.assertEqual(timeline[pd.Timestamp("2026-07-01")],
                             frozenset({"000003", "600001"}))
            self.assertTrue(meta["point_in_time_supported"])
            self.assertEqual(meta["n_snapshots"], 2)

    def test_membership_timeline_fails_before_first_snapshot(self):
        with TemporaryDirectory() as td:
            out = normalize_snapshot(self._raw(), "csi1000",
                                     datetime(2026, 11, 20, tzinfo=timezone.utc))
            write_snapshot(out, td)
            with self.assertRaises(FileNotFoundError):
                load_membership_timeline("csi1000", ["2026-01-01"], td)

    def test_membership_timeline_rejects_conflicting_same_date_snapshots(self):
        with TemporaryDirectory() as td:
            for retrieved, symbols in (("2026-01-16", ["000002", "600000"]),
                                       ("2026-01-17", ["000003", "600000"])):
                raw = pd.DataFrame({
                    "日期": ["2026-01-15"] * 2,
                    "指数代码": ["000852"] * 2,
                    "成分券代码": symbols,
                    "成分券名称": ["A", "B"],
                    "交易所": ["深交所", "上交所"],
                })
                out = normalize_snapshot(raw, "csi1000",
                                         pd.Timestamp(retrieved).to_pydatetime())
                write_snapshot(out, td)
            with self.assertRaisesRegex(ValueError, "冲突"):
                load_membership_timeline("csi1000", ["2026-02-01"], td)


if __name__ == "__main__":
    unittest.main()
