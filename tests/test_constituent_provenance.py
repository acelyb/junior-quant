import os
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from jq_framework.data.fetchers.fetcher import (
    describe_index_constituents,
    validate_constituent_provenance,
)


class ConstituentProvenanceTest(unittest.TestCase):
    def test_static_cache_is_marked_non_point_in_time(self):
        with tempfile.TemporaryDirectory() as td:
            pd.DataFrame({"symbol": ["000001", "000002"]}).to_parquet(
                Path(td) / "const_csi500.parquet", index=False)
            old = os.environ.get("QUANT_CACHE_DIR")
            os.environ["QUANT_CACHE_DIR"] = td
            try:
                meta = describe_index_constituents("csi500", ["000001", "000002"])
            finally:
                if old is None:
                    os.environ.pop("QUANT_CACHE_DIR", None)
                else:
                    os.environ["QUANT_CACHE_DIR"] = old
        self.assertFalse(meta["point_in_time"])
        self.assertEqual(meta["source"], "latest_constituent_snapshot")
        self.assertEqual(meta["n_symbols"], 2)

    def test_effective_date_column_is_detected(self):
        with tempfile.TemporaryDirectory() as td:
            pd.DataFrame({"symbol": ["000001"], "effective_date": ["2020-01-01"]}).to_parquet(
                Path(td) / "const_csi500.parquet", index=False)
            old = os.environ.get("QUANT_CACHE_DIR")
            os.environ["QUANT_CACHE_DIR"] = td
            try:
                meta = describe_index_constituents("csi500", ["000001"])
            finally:
                if old is None:
                    os.environ.pop("QUANT_CACHE_DIR", None)
                else:
                    os.environ["QUANT_CACHE_DIR"] = old
        self.assertTrue(meta["point_in_time"])
        self.assertEqual(meta["effective_date_column"], "effective_date")

    def test_required_point_in_time_fails_for_latest_membership(self):
        metadata = {
            "selection": {"point_in_time": False},
            "benchmark": {"point_in_time": True},
        }
        with self.assertRaisesRegex(ValueError, "point-in-time"):
            validate_constituent_provenance(metadata, require_point_in_time=True)

    def test_dated_column_alone_does_not_claim_point_in_time_selection(self):
        metadata = {
            "selection": {"point_in_time": True, "point_in_time_supported": False},
            "benchmark": {"point_in_time": True, "point_in_time_supported": False},
        }
        with self.assertRaisesRegex(ValueError, "point-in-time"):
            validate_constituent_provenance(metadata, require_point_in_time=True)

    def test_point_in_time_requirement_is_opt_in(self):
        metadata = {
            "selection": {"point_in_time": False},
            "benchmark": {"point_in_time": False},
        }
        validate_constituent_provenance(metadata, require_point_in_time=False)

    def test_pit_refusal_gives_executable_exit_not_dead_end(self):
        # P1-8：报错必须如实说明当前不支持，并给关闭键出口；
        # 不得引导"攒快照/导日期表"（做了也无法通过门禁的无效操作）。
        metadata = {
            "selection": {"point_in_time": True, "point_in_time_supported": False},
            "benchmark": {"point_in_time": True, "point_in_time_supported": False},
        }
        with self.assertRaises(ValueError) as ctx:
            validate_constituent_provenance(metadata, require_point_in_time=True)
        msg = str(ctx.exception)
        self.assertIn("require_point_in_time=false", msg)
        self.assertIn("不支持 PIT", msg)
        self.assertNotIn("请先积累", msg)


if __name__ == "__main__":
    unittest.main()
