"""无新行情时保留已冻结的行情文件及版本指纹。"""

import os
from pathlib import Path
import unittest
from unittest import mock

import pandas as pd

from jq_framework.data.fetchers import fetcher, snapshot
from tests.cache_test_helpers import CacheTempMixin, mkdf


class CacheFreshnessTest(CacheTempMixin, unittest.TestCase):
    """真实冻结与增量路径，仅替换行情源。"""

    def test_empty_increment_preserves_snapshot(self) -> None:
        """同一版本不重复请求，替换后的旧行情不能继承检查时间。"""
        frame = mkdf(["2024-01-02"], [10.0])
        path = self.write_cache("stock_000001_qfq_2024-01-02", frame)
        os.utime(path, (100, 100))
        sid = snapshot.freeze(self.cache_dir)
        frozen = snapshot.resolve_snapshot(sid)
        before = snapshot._stat_digest(frozen)
        self.cfg.update(full_refresh_days=100000, reanchor_days=0)
        with (
            mock.patch.object(fetcher, "_load_config", return_value=self.cfg),
            mock.patch.object(
                fetcher, "_fetch_stock_daily_raw", return_value=pd.DataFrame()
            ) as source,
        ):
            for _ in range(2):
                result = fetcher.get_stock_daily(
                    "000001", start="2024-01-02", end="2024-01-03", adjust="qfq"
                )
                pd.testing.assert_frame_equal(result, frame)
        source.assert_called_once()
        self.assertEqual(snapshot._stat_digest(frozen), before)
        self.assertTrue(path.samefile(frozen / path.name))
        replacement = Path(self.cache_dir) / "replacement"
        replacement.write_bytes(path.read_bytes())
        os.utime(replacement, (100, 100))
        replacement.replace(path)
        self.assertTrue(fetcher._need_refresh(path, 1))
        original = pd.read_parquet(frozen / path.name)
        pd.testing.assert_frame_equal(original, frame)

    def test_expired_or_damaged_marker_cannot_extend_ttl(self) -> None:
        """检查记录过期、损坏或写入失败，保留过期行情供重试。"""
        path = self.write_cache("index_real_test", mkdf(["2024-01-02"], [9]))
        os.utime(path, (100, 100))
        fetcher._mark_checked(path)
        marker = fetcher._check_path(path)
        os.utime(marker, (100, 100))
        self.assertTrue(fetcher._need_refresh(path, 1))
        marker.write_bytes(b"invalid")
        self.assertTrue(fetcher._need_refresh(path, 1))
        with (
            mock.patch.object(os, "replace", side_effect=OSError("full")),
            self.assertLogs(fetcher.__name__, level="WARNING"),
        ):
            fetcher._mark_checked(path)
        self.assertEqual(list(marker.parent.iterdir()), [marker])
        self.assertTrue(fetcher._need_refresh(path, 1))
        self.assertEqual(path.stat().st_mtime, 100)
