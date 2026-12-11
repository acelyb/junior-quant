"""共享核心三级校验单测（修复计划 Phase 1 / Phase 8）。

T1 恒等 / T2 稳定比例桥接（2 位小数舍入夹具，多价位）/ T3 受控修订 /
全量合并保旧（孤本不截断、空全量拒绝、更早历史扩展）。
raw 键默认容差（1e-12）行为逐字不变由 test_data_integrity 既有测试钉住。
"""
from __future__ import annotations

import os
import unittest

import numpy as np
import pandas as pd

from tests.cache_test_helpers import CacheTempMixin, mkdf, wavy_prices
from jq_framework.data.fetchers import fetcher as F


class MergeTierTests(CacheTempMixin, unittest.TestCase):

    def setUp(self):
        super().setUp()
        self.dates = pd.bdate_range("2026-06-01", periods=60)
        self.base = wavy_prices(60)
        self.cached = mkdf(self.dates, self.base)
        self.key = "stock_000001_qfq_2026-06-01"

    # ---- T1 ----
    def test_t1_identical_overlap_appends(self):
        inc = mkdf(list(self.dates[-8:]) + list(pd.bdate_range("2026-08-25", periods=3)),
                   list(self.base[-8:]) + [11.0, 11.1, 11.2])
        merged, reason = F._append_daily_increment(self.cached, inc)
        self.assertIsNotNone(merged, reason)
        self.assertEqual(len(merged), 63)

    def test_t1_zero_overlap_still_rejected(self):
        inc = mkdf(pd.bdate_range("2026-09-01", periods=3), [10.0, 10.1, 10.2])
        merged, reason = F._append_daily_increment(self.cached, inc)
        self.assertIsNone(merged)  # 调用方构造 bug 信号，不放松

    # ---- T2：舍入夹具 × 多价位 ----
    def test_t2_rounded_reanchor_passes_at_all_price_levels(self):
        for level in (10.0, 2.0, 1000.0, 1.5):
            with self.subTest(level=level):
                base = wavy_prices(60, level)
                cached = mkdf(self.dates, base)
                inc = mkdf(self.dates[-10:], np.round(base[-10:] * 0.95, 2))
                merged, meta = F._bridge_adjusted_increment(cached, inc, "qfq")
                self.assertIsNotNone(merged, f"{level} 元价位重锚被误杀")
                self.assertAlmostEqual(meta["bridge_old_over_new"], 1 / 0.95, delta=0.01)
                self.assertEqual(len(merged), 60)  # 旧行保留（换算后），无新日期

    def test_t2_nonuniform_pollution_rejected(self):
        inc = mkdf(self.dates[-10:], np.round(self.base[-10:] * 0.95, 2))
        inc.loc[3, "close"] = round(inc.loc[3, "close"] * 1.05, 2)  # 单 bar 污染
        merged, meta = F._bridge_adjusted_increment(self.cached, inc, "qfq")
        self.assertIsNone(merged)

    def test_t2_volume_revision_routes_out_of_bridge(self):
        inc = mkdf(self.dates[-10:], np.round(self.base[-10:] * 0.95, 2))
        inc.loc[3, "volume"] = 2000.0  # 成交量重述 = T3，不在桥接里静默
        merged, meta = F._bridge_adjusted_increment(self.cached, inc, "qfq")
        self.assertIsNone(merged)

    def test_t2_raw_adjust_not_bridged(self):
        inc = mkdf(self.dates[-10:], np.round(self.base[-10:] * 0.95, 2))
        merged, meta = F._bridge_adjusted_increment(self.cached, inc, "")
        self.assertIsNone(merged)  # raw 无复权概念，禁止猜测

    # ---- T3 ----
    def test_t3_accept_keeps_orphan_and_caller_logs_after_write(self):
        self.write_cache(self.key, self.cached)
        inc = self.cached.copy()
        inc.loc[10, "close"] += 0.5
        merged, rev = F._accept_source_revisions(self.cached, inc, self.key, self.cache_dir)
        self.assertIsNotNone(merged)
        self.assertEqual(len(merged), 60)
        self.assertIn("2026-06-15", rev)
        # 复审 C-P1-2：本函数只算不记——审计日志由调用方在写盘成功后落，
        # 否则写盘失败时日志会声称接受了实际未落盘的修订。
        self.assertNotIn(self.key, self.revisions_log())
        F._atomic_write_parquet(F._cache_path(self.cache_dir, self.key), merged)
        F._record_revisions(self.cache_dir, self.key, rev)
        self.assertIn(self.key, self.revisions_log())

    def test_t3_empty_incoming_refused(self):
        merged, rev = F._accept_source_revisions(
            self.cached, pd.DataFrame(), self.key, self.cache_dir)
        self.assertIsNone(merged)

    def test_revisions_switch_defaults(self):
        self.assertFalse(F._revisions_allowed({}))
        self.assertTrue(F._revisions_allowed({}, futures=True))  # 期货结算修订常规
        self.assertFalse(F._revisions_allowed({"accept_source_revisions_futures": False},
                                              futures=True))
        self.assertTrue(F._revisions_allowed({"accept_source_revisions": True}))
        os.environ["QUANT_ACCEPT_REVISIONS"] = "1"
        try:
            self.assertTrue(F._revisions_allowed({}))
        finally:
            os.environ.pop("QUANT_ACCEPT_REVISIONS")

    # ---- 全量合并保旧 ----
    def test_full_refresh_keeps_earlier_orphan(self):
        fresh = mkdf(self.dates[-30:], self.base[-30:])  # 源端只给后 30 天
        merged, meta = F._merge_full_refresh(self.cached, fresh, "qfq",
                                             self.key, self.cache_dir)
        self.assertIsNotNone(merged)
        self.assertEqual(len(merged), 60)
        self.assertEqual(merged["date"].min(), self.dates[0])

    def test_full_refresh_empty_refused(self):
        merged, reason = F._merge_full_refresh(self.cached, pd.DataFrame(), "qfq",
                                               self.key, self.cache_dir)
        self.assertIsNone(merged)
        self.assertIn("空", reason)

    def test_disjoint_history_never_establishes_an_adjustment_anchor(self):
        for start in ("2026-01-01", "2026-10-01"):
            fresh = mkdf(pd.bdate_range(start, periods=6), self.base[:6])
            merged, reason = F._merge_full_refresh(
                self.cached, fresh, "qfq", self.key, self.cache_dir, allow_revisions=True)
            self.assertIsNone(merged)
            self.assertIn("无重叠", reason)

    def test_repeated_rounded_refresh_does_not_rescale_oldest_bar(self):
        fresh = mkdf(self.dates[-10:], np.round(self.base[-10:] * 0.95, 2))
        first, bridge = F._merge_full_refresh(self.cached, fresh, "qfq", self.key, self.cache_dir)
        self.assertIn("bridge_old_over_new", bridge)
        replay, meta = F._merge_full_refresh(first, fresh.iloc[2:], "qfq", self.key, self.cache_dir)
        self.assertIsNone(meta)
        pd.testing.assert_frame_equal(first, replay, check_exact=True)

    def test_one_cent_correction_cannot_rescale_orphans(self):
        fresh = self.cached.tail(10).copy()
        fresh.loc[fresh.index[-1], "close"] += 0.01
        merged, _ = F._bridge_adjusted_increment(self.cached, fresh, "qfq")
        self.assertIsNone(merged)

    def test_full_refresh_earlier_extension_allowed(self):
        earlier = pd.bdate_range("2026-05-01", periods=10)
        fresh = mkdf(list(earlier) + list(self.dates),
                     np.concatenate([wavy_prices(10), self.base]))
        merged, meta = F._merge_full_refresh(self.cached, fresh, "qfq",
                                             self.key, self.cache_dir)
        self.assertIsNotNone(merged)
        self.assertEqual(len(merged), 70)  # 全量语境允许更早扩展

    def test_full_refresh_t3_default_refuse_optin_accept(self):
        self.write_cache(self.key, self.cached)  # 快照屏障要求缓存目录真实存在
        fresh = self.cached.copy()
        fresh.loc[10, "close"] += 0.5
        merged, reason = F._merge_full_refresh(self.cached, fresh, "qfq",
                                               self.key, self.cache_dir)
        self.assertIsNone(merged)  # 默认拒绝
        merged, meta = F._merge_full_refresh(self.cached, fresh, "qfq",
                                             self.key, self.cache_dir,
                                             allow_revisions=True)
        self.assertIsNotNone(merged)
        self.assertIn("revisions", meta)


if __name__ == "__main__":
    unittest.main()
