"""死胡同混沌测试（修复计划 Phase 11.4）：每类故障 → 降级跑完 或 报错含命令且照做必过。

四个 P0 原始复现场景首批用例（先红后绿）：
  P0-1 指数 stale-1-天增量 / P0-2 股票全量修订 / P0-3 分钟重锚+孤本 / P0-4 期货结算修订
批量覆盖率红线（Phase 6）+ 对账工具端到端契约（Phase 7）：
  "照报错指引做一次 → 重跑原命令必过"是机器验证的，不是口头承诺。
全 mock 网络层，临时目录在仓库内，不碰 data/cache。
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from tests.cache_test_helpers import CacheTempMixin, mkdf, wavy_prices
from jq_framework.data.fetchers import fetcher as F
from jq_framework.data.fetchers import fetcher_minute as FM
from jq_framework.data.fetchers import fetcher_futures as FF
from jq_framework.data.fetchers import snapshot as S
import scripts.cache_reconcile as CR

ROOT = Path(__file__).resolve().parents[1]


class IndexP0Tests(CacheTempMixin, unittest.TestCase):
    """P0-1：缓存到周五、周一运行 → 原实现零重叠必崩。"""

    def setUp(self):
        super().setUp()
        self.dates = pd.bdate_range("2026-08-03", "2026-11-20")
        self.cached = mkdf(self.dates, 4000 + np.arange(len(self.dates)) * 3.0)
        self.path = self.write_cache("index_real_csi1000", self.cached)
        self.mon = pd.Timestamp("2026-11-23")
        self.src = mkdf(list(self.dates[-8:]) + [self.mon],
                        list(self.cached["close"].iloc[-8:]) + [4300.0])

    def test_stale_one_day_appends(self):
        with mock.patch.object(F, "_load_config", return_value=self.cfg), \
             mock.patch.object(F, "_need_refresh", return_value=True), \
             mock.patch.object(F, "_fetch_index_real_raw", return_value=self.src):
            out = F.get_index_real_daily("csi1000", end="2026-11-23")
        self.assertEqual(len(out), len(self.cached) + 1)
        self.assertEqual(out["date"].max(), self.mon)

    def test_revision_degrades_to_cache(self):
        src = self.src.copy()
        src.loc[0, "close"] *= 1.02
        with mock.patch.object(F, "_load_config", return_value=self.cfg), \
             mock.patch.object(F, "_need_refresh", return_value=True), \
             mock.patch.object(F, "_fetch_index_real_raw", return_value=src):
            out = F.get_index_real_daily("csi1000", end="2026-11-23")
        self.assertEqual(len(out), len(self.cached))  # 降级返回缓存
        on_disk = pd.read_parquet(self.path)
        self.assertEqual(on_disk["close"].iloc[-8], self.cached["close"].iloc[-8])

    def test_source_empty_degrades(self):
        with mock.patch.object(F, "_load_config", return_value=self.cfg), \
             mock.patch.object(F, "_need_refresh", return_value=True), \
             mock.patch.object(F, "_fetch_index_real_raw",
                               side_effect=F.DataFetchError("新浪源返回空")):
            out = F.get_index_real_daily("csi1000", end="2026-11-23")
        self.assertEqual(len(out), len(self.cached))


class StockFullP0Tests(CacheTempMixin, unittest.TestCase):
    """P0-2：全量路径单 bar 修订 → 原实现永久 raise 死路。"""

    def setUp(self):
        super().setUp()
        self.dates = pd.bdate_range("2026-06-01", periods=60)
        self.base = wavy_prices(60)
        self.cached = mkdf(self.dates, self.base)
        self.key = "stock_000001_qfq_2026-06-01"
        self.path = self.write_cache(self.key, self.cached)
        self.rev = mkdf(self.dates, self.base.copy())
        self.rev.loc[10, "close"] += 0.5

    def _run(self, fresh):
        with mock.patch.object(F, "_load_config", return_value=self.cfg), \
             mock.patch.object(F, "_need_refresh", return_value=True), \
             mock.patch.object(F, "_need_full_refresh", return_value=True), \
             mock.patch.object(F, "_fetch_stock_daily_raw", return_value=fresh):
            return F.get_stock_daily("000001", start="2026-06-01",
                                     end="2026-08-21", adjust="qfq")

    def test_revision_default_raise_contains_command(self):
        with self.assertRaises(F.DataFetchError) as ctx:
            self._run(self.rev)
        self.assertIn("cache_reconcile.py", str(ctx.exception))
        self.assertIn(self.key, str(ctx.exception))

    def test_revision_optin_accepts(self):
        os.environ["QUANT_ACCEPT_REVISIONS"] = "1"
        try:
            out = self._run(self.rev)
        finally:
            os.environ.pop("QUANT_ACCEPT_REVISIONS")
        self.assertAlmostEqual(
            out.set_index("date").loc[self.dates[10], "close"], self.base[10] + 0.5)
        self.assertIn(self.key, self.revisions_log())

    def test_reconcile_contract_follow_guidance_once_then_pass(self):
        """C 类出口契约：原命令失败 → 照报错执行对账 → 重跑必过。"""
        with self.assertRaises(F.DataFetchError) as ctx:
            self._run(self.rev)
        self.assertIn(f"cache_reconcile.py --key {self.key}", str(ctx.exception))
        with mock.patch.object(F, "_load_config", return_value=self.cfg), \
             mock.patch.object(F, "_fetch_stock_daily_raw", return_value=self.rev):
            argv = sys.argv
            try:
                sys.argv = ["cache_reconcile.py", "--key", self.key,
                            "--apply-revisions", "--yes"]
                self.assertEqual(CR.main(), 0)
            finally:
                sys.argv = argv
        out = self._run(self.rev)  # 重跑原命令
        self.assertEqual(len(out), 60)

    def test_empty_full_never_overwrites(self):
        with self.assertRaises(F.DataFetchError):
            self._run(pd.DataFrame())
        self.assertEqual(len(pd.read_parquet(self.path)), 60)


class MinuteP0Tests(CacheTempMixin, unittest.TestCase):
    """P0-3：分钟重锚 + 滚动窗外孤本 → 原实现 raise 崩回测 / 全量覆盖截孤本。"""

    def setUp(self):
        super().setUp()
        self.hist_dates = pd.date_range("2026-06-01 09:35", periods=40, freq="5min")
        self.win_dates = pd.date_range("2026-11-20 09:35", periods=30, freq="5min")
        self.hist_px = np.round(20 + np.arange(40) * 0.01, 2)
        self.win_px = np.round(21 + np.arange(30) * 0.01, 2)
        self.cached = mkdf(list(self.hist_dates) + list(self.win_dates),
                           np.concatenate([self.hist_px, self.win_px]))
        self.cached["amount"] = self.cached["close"] * self.cached["volume"]
        self.key = "stock_min_000001_5_qfq"
        self.path = self.write_cache(self.key, self.cached, self.cache_min_dir)
        new_bars = pd.date_range("2026-11-20 13:05", periods=5, freq="5min")
        self.new = mkdf(list(self.win_dates) + list(new_bars),
                        np.round(np.concatenate([self.win_px, self.win_px[-5:] + 0.05]) * 0.98, 2))
        # 成交额来自实际成交，调整行情坐标不改变它。
        self.new["amount"] = np.concatenate([self.win_px, self.win_px[-5:] + 0.05]) * self.new["volume"]

    def _run(self, fresh):
        with mock.patch.object(FM, "_load_config", return_value=self.cfg), \
             mock.patch.object(FM, "_need_refresh", return_value=True), \
             mock.patch.object(FM, "_fetch_stock_minute_raw", return_value=fresh):
            return FM.get_stock_minute("000001")

    def test_reanchor_bridges_and_keeps_orphan(self):
        out = self._run(self.new)
        self.assertEqual(len(out), 75)
        self.assertEqual(out["date"].min(), self.hist_dates[0])  # 孤本一行不丢
        self.assertIn(self.key, self.bridges_log(self.cache_min_dir))

    def test_unstable_revision_degrades(self):
        bad = self.new.copy()
        bad.loc[3, "close"] *= 1.05
        out = self._run(bad)
        self.assertEqual(len(out), 70)
        self.assertEqual(len(pd.read_parquet(self.path)), 70)  # 磁盘未污染

    def test_amount_revision_is_not_an_adjustment(self):
        bad = self.new.copy()
        bad.loc[0, "amount"] += 200
        out = self._run(bad)
        pd.testing.assert_frame_equal(out, self.cached)

    def test_source_empty_degrades(self):
        with mock.patch.object(FM, "_load_config", return_value=self.cfg), \
             mock.patch.object(FM, "_need_refresh", return_value=True), \
             mock.patch.object(FM, "_fetch_stock_minute_raw",
                               side_effect=F.DataFetchError("新浪源分钟返回空: 000001")):
            out = FM.get_stock_minute("000001")
        self.assertEqual(len(out), 70)


class FuturesP0Tests(CacheTempMixin, unittest.TestCase):
    """P0-4：结算价 provisional→final 修订 → 原实现永久 raise 死路。"""

    def setUp(self):
        super().setUp()
        self.dates = pd.bdate_range("2026-09-01", "2026-11-20")
        self.px = np.round(3500 + np.arange(len(self.dates)) * 2.0, 2)
        self.cached = mkdf(self.dates, self.px)
        self.cached["hold"] = 50000.0
        self.cached["settle"] = self.px + 1.0
        self.key = "futures_RB2701"
        self.path = self.write_cache(self.key, self.cached)
        new_dates = pd.bdate_range("2026-11-23", periods=3)
        self.inc = mkdf([self.dates[-1]] + list(new_dates),
                        [self.px[-1]] + list(self.px[-3:] + 4.0))
        self.inc["hold"] = 50000.0
        self.inc["settle"] = self.inc["close"] + 1.0
        self.inc.loc[0, "settle"] += 3.5  # 结算价修正

    def test_settlement_revision_accepted_by_default(self):
        with mock.patch.object(FF, "_load_config", return_value=self.cfg), \
             mock.patch.object(FF, "_need_refresh", return_value=True), \
             mock.patch.object(FF, "_need_full_refresh", return_value=False), \
             mock.patch.object(FF, "_fetch_contract_daily_raw", return_value=self.inc):
            out = FF.get_futures_contract_daily("RB2701", end="2026-11-25")
        self.assertEqual(len(out), len(self.cached) + 3)
        self.assertAlmostEqual(out["settle"].iloc[-4], self.px[-1] + 1.0 + 3.5)
        self.assertIn(self.key, self.revisions_log())

    def test_optout_multibar_revision_degrades(self):
        cfg = {**self.cfg, "accept_source_revisions_futures": False}
        full = self.cached.copy()
        full.loc[5, "settle"] += 9.0
        full.loc[9, "close"] += 7.0
        with mock.patch.object(FF, "_load_config", return_value=cfg), \
             mock.patch.object(FF, "_need_refresh", return_value=True), \
             mock.patch.object(FF, "_need_full_refresh", return_value=True), \
             mock.patch.object(FF, "_fetch_contract_daily_raw", return_value=full):
            out = FF.get_futures_contract_daily("RB2701", end="2026-11-25")
        self.assertEqual(len(out), len(self.cached))
        self.assertEqual(pd.read_parquet(self.path)["settle"].iloc[5],
                         self.cached["settle"].iloc[5])

    def test_empty_full_refused(self):
        with mock.patch.object(FF, "_load_config", return_value=self.cfg), \
             mock.patch.object(FF, "_need_refresh", return_value=True), \
             mock.patch.object(FF, "_need_full_refresh", return_value=True), \
             mock.patch.object(FF, "_fetch_contract_daily_raw", return_value=pd.DataFrame()):
            out = FF.get_futures_contract_daily("RB2701", end="2026-11-25")
        self.assertEqual(len(pd.read_parquet(self.path)), len(self.cached))

    def test_x0_main_continuous_guarded(self):
        xpath = self.write_cache("futures_RB0", self.cached)
        with mock.patch.object(F, "_load_config", return_value=self.cfg), \
             mock.patch.object(F, "_need_refresh", return_value=True), \
             mock.patch.object(F, "_need_full_refresh", return_value=False), \
             mock.patch.object(F, "_fetch_futures_daily_raw", return_value=self.inc):
            out = F.get_futures_daily("RB0", end="2026-11-25")
        self.assertEqual(len(out), len(self.cached) + 3)
        self.assertIn("futures_RB0", self.revisions_log())


class BatchCoverageTests(CacheTempMixin, unittest.TestCase):
    """Phase 6：静默缩池 → 覆盖率红线（降级可以，不可采信必须报错）。"""

    def setUp(self):
        super().setUp()
        self.syms = [f"{i:06d}" for i in range(1, 21)]
        self.good = mkdf(["2026-11-20"], [10.0])

    def test_below_redline_raises_with_prewarm_command(self):
        def fake(sym, **kw):
            if int(sym) <= 3:
                raise F.DataFetchError("网络抖动")
            return self.good
        with mock.patch.object(F, "_load_config", return_value=self.cfg), \
             mock.patch.object(F, "get_stock_daily", side_effect=fake), \
             mock.patch.object(F, "_migrate_legacy_cache"):
            with self.assertRaises(F.DataFetchError) as ctx:
                F.get_batch_daily(self.syms, progress=False)
        self.assertIn("prewarm_cache.py --daily", str(ctx.exception))

    def test_above_redline_continues_degraded(self):
        def fake(sym, **kw):
            if int(sym) == 1:
                raise F.DataFetchError("网络抖动")
            return self.good
        with mock.patch.object(F, "_load_config", return_value=self.cfg), \
             mock.patch.object(F, "get_stock_daily", side_effect=fake), \
             mock.patch.object(F, "_migrate_legacy_cache"):
            out = F.get_batch_daily(self.syms, progress=False)
        self.assertEqual(len(out), 20)
        self.assertTrue(out["000001"].empty)

    def test_redline_configurable_off(self):
        cfg = {**self.cfg, "min_batch_coverage": 0}
        def fake(sym, **kw):
            if int(sym) <= 5:
                raise F.DataFetchError("网络抖动")
            return self.good
        with mock.patch.object(F, "_load_config", return_value=cfg), \
             mock.patch.object(F, "get_stock_daily", side_effect=fake), \
             mock.patch.object(F, "_migrate_legacy_cache"):
            out = F.get_batch_daily(self.syms, progress=False)
        self.assertEqual(len(out), 20)

    def test_minute_redline(self):
        def fake(sym, **kw):
            if int(sym) <= 4:
                raise F.DataFetchError("限流重试 3 次仍失败")
            return self.good
        with mock.patch.object(FM, "_load_config", return_value=self.cfg), \
             mock.patch.object(FM, "get_stock_minute", side_effect=fake):
            with self.assertRaises(F.DataFetchError) as ctx:
                FM.get_batch_minute(self.syms, progress=False)
        self.assertIn("prewarm_cache.py --minute", str(ctx.exception))

    def test_strict_miss_message_contains_prewarm(self):
        with mock.patch.object(F, "_load_config", return_value=self.cfg):
            with self.assertRaises(S.StrictCacheMiss) as ctx:
                F.get_stock_daily("999999", start="2026-06-01", read_only=True)
        self.assertIn("prewarm_cache.py --daily", str(ctx.exception))


class RawStockGateTests(CacheTempMixin, unittest.TestCase):
    """复审 A-P1-2：raw 原始基准只增不改——合并层就拒绝必被写盘护栏撞死的操作。"""

    def setUp(self):
        super().setUp()
        self.dates = pd.bdate_range("2026-06-01", periods=30)
        self.base = wavy_prices(30)
        self.key = "stock_000001__2026-06-01"
        # T3 接受前须快照 → 缓存目录必须真实存在
        self.write_cache(self.key, mkdf(self.dates, self.base))

    def test_raw_earlier_extend_refused_with_independent_dir_exit(self):
        cached = mkdf(self.dates[10:], self.base[10:])
        fresh = mkdf(self.dates, self.base)  # 源端给出更早历史
        merged, reason = F._merge_full_refresh(cached, fresh, "", self.key,
                                               self.cache_dir, allow_revisions=True)
        self.assertIsNone(merged)
        self.assertIn("QUANT_CACHE_DIR", str(reason))

    def test_raw_t3_never_auto_accepted_even_with_optin(self):
        cached = mkdf(self.dates, self.base)
        fresh = mkdf(self.dates, self.base.copy())
        fresh.loc[5, "close"] += 0.5  # 单 bar 修订
        merged, _ = F._merge_full_refresh(cached, fresh, "", self.key,
                                          self.cache_dir, allow_revisions=True)
        self.assertIsNone(merged)  # raw 内容护栏必拒 → 合并层先行拒绝

    def test_qfq_same_scenario_still_accepts_with_optin(self):
        cached = mkdf(self.dates, self.base)
        fresh = mkdf(self.dates, self.base.copy())
        fresh.loc[5, "close"] += 0.5
        merged, meta = F._merge_full_refresh(cached, fresh, "qfq",
                                             "stock_000001_qfq_2026-06-01",
                                             self.cache_dir, allow_revisions=True)
        self.assertIsNotNone(merged)
        self.assertEqual(len(meta["revisions"]), 1)


class T3ScaleGateTests(CacheTempMixin, unittest.TestCase):
    """复审 A-P2-4：过半重叠 bar 被改 = 方法论级历史重写，拒绝自动接受。"""

    def setUp(self):
        super().setUp()
        self.dates = pd.bdate_range("2026-06-01", periods=20)
        self.base = wavy_prices(20, level=3500.0)
        self.cached = mkdf(self.dates, self.base)
        self.key = "futures_RB2701"
        self.write_cache(self.key, self.cached)  # 快照前提：缓存目录存在

    def test_majority_rewrite_refused(self):
        fresh = mkdf(self.dates, self.base.copy())
        for i in range(15):  # 15/20 被改，幅度各异（非稳定比例，T2 也过不了）
            fresh.loc[i, "close"] = round(float(fresh.loc[i, "close"]) + 0.3 + i * 0.7, 2)
        merged, reason = F._merge_full_refresh(self.cached, fresh, "", self.key,
                                               self.cache_dir, allow_revisions=True)
        self.assertIsNone(merged)
        self.assertIn("大规模历史重写", str(reason))

    def test_minor_revision_still_accepted(self):
        fresh = mkdf(self.dates, self.base.copy())
        fresh.loc[5, "close"] += 0.5
        merged, meta = F._merge_full_refresh(self.cached, fresh, "", self.key,
                                             self.cache_dir, allow_revisions=True)
        self.assertIsNotNone(merged)
        self.assertEqual(len(meta["revisions"]), 1)


class SnapshotForceTests(CacheTempMixin, unittest.TestCase):
    """复审 A-P1-1：revision:/rebase: 快照强制新代际（stat 指纹不含期货文件）。"""

    def setUp(self):
        super().setUp()
        self.dates = pd.bdate_range("2026-06-01", periods=10)
        self.write_cache("stock_000001_qfq_2026-06-01",
                         mkdf(self.dates, wavy_prices(10)))

    def test_revision_reason_forces_new_generation(self):
        sid1 = S.freeze(self.cache_dir, reason="revision:futures_RB0")
        sid2 = S.freeze(self.cache_dir, reason="revision:futures_RB0")
        self.assertNotEqual(sid1, sid2)  # 内容相同也不复用（期货新 bar 不在指纹内）
        self.assertTrue((S.snapshots_root() / sid1).exists())
        self.assertTrue((S.snapshots_root() / sid2).exists())

    def test_barrier_reason_reuses_identical_state(self):
        sid1 = S.freeze(self.cache_dir, reason="barrier")
        sid2 = S.freeze(self.cache_dir, reason="barrier")
        self.assertEqual(sid1, sid2)  # 非修订语境幂等复用不变

    def test_forced_generation_captures_futures_file(self):
        S.freeze(self.cache_dir, reason="barrier")
        self.write_cache("futures_RB0", mkdf(self.dates, wavy_prices(10, 3500.0)))
        sid = S.freeze(self.cache_dir, reason="revision:futures_RB0")
        self.assertTrue((S.snapshots_root() / sid / "futures_RB0.parquet").exists())


class ConcurrentRevisionLogTests(CacheTempMixin, unittest.TestCase):
    """复审 A-P1-3：并发修订日志读-改-写持锁，16 线程 append 一条不丢。"""

    def test_sixteen_threads_all_entries_survive(self):
        from concurrent.futures import ThreadPoolExecutor

        def _one(i):
            F._record_revisions(self.cache_dir, f"futures_K{i}",
                                {"2026-06-01": {"close": [1.0, 2.0]}})

        with ThreadPoolExecutor(max_workers=16) as ex:
            list(ex.map(_one, range(16)))
        log = self.revisions_log()
        self.assertEqual(len(log), 16)
        for i in range(16):
            self.assertEqual(len(log[f"futures_K{i}"]), 1)


class CorruptCacheExitTests(CacheTempMixin, unittest.TestCase):
    """复审 A-P2-2：缓存文件自身损坏 → fail-loud 带恢复出口（非裸 traceback/UnboundLocal）。"""

    def _corrupt(self, key, cache_dir):
        p = F._cache_path(cache_dir, key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"this is not a parquet file")
        old = pd.Timestamp.now().timestamp() - 3 * 86400
        os.utime(p, (old, old))
        return p

    def test_minute_corrupt_cache_fails_with_recovery_exit(self):
        self._corrupt("stock_min_000001_5_qfq", self.cache_min_dir)
        with mock.patch.object(FM, "_load_config", return_value=self.cfg):
            with self.assertRaises(F.DataFetchError) as ctx:
                FM.get_stock_minute("000001")
        msg = str(ctx.exception)
        self.assertIn("快照", msg)
        self.assertIn("prewarm_cache.py --minute", msg)

    def test_index_corrupt_cache_fails_with_recovery_exit(self):
        self._corrupt("index_real_csi500", self.cache_dir)
        with mock.patch.object(F, "_load_config", return_value=self.cfg):
            with self.assertRaises(F.DataFetchError) as ctx:
                F.get_index_real_daily("csi500", end="2026-11-25")
        self.assertIn("prewarm_cache.py --index", str(ctx.exception))


class FuturesBatchCoverageTests(CacheTempMixin, unittest.TestCase):
    """复审 A-P2-7：期货批量与日线/分钟同等待遇——红线 + 失败清单 + 三分类。"""

    def setUp(self):
        super().setUp()
        self.syms = [f"V{i:02d}0" for i in range(20)]
        self.good = mkdf(["2026-11-20"], [3500.0])

    def test_below_redline_raises_with_prewarm_command(self):
        def fake(sym, **kw):
            if sym in ("V000", "V010", "V020", "V030"):
                raise F.DataFetchError("网络抖动")
            return self.good
        with mock.patch.object(FF, "_load_config", return_value=self.cfg), \
             mock.patch.object(FF, "get_futures_daily", side_effect=fake):
            with self.assertRaises(F.DataFetchError) as ctx:
                FF.get_batch_futures_daily(self.syms, progress=False)
        self.assertIn("prewarm_cache.py --futures", str(ctx.exception))
        manifests = list((self.tmp / "reports").glob("fetch_failures_futures_*.txt"))
        self.assertTrue(manifests, "失败清单须落盘")
        self.assertIn("V000", manifests[0].read_text())

    def test_above_redline_continues_degraded(self):
        def fake(sym, **kw):
            if sym == "V000":
                raise F.DataFetchError("网络抖动")
            return self.good
        with mock.patch.object(FF, "_load_config", return_value=self.cfg), \
             mock.patch.object(FF, "get_futures_daily", side_effect=fake):
            out = FF.get_batch_futures_daily(self.syms, progress=False)
        self.assertEqual(list(out), self.syms)  # 键序确定性
        self.assertTrue(out["V000"].empty)


class ReconcileGateTests(CacheTempMixin, unittest.TestCase):
    """复审 C-P1-1/C-P1-2/C-P2-1/C-P2-2：对账工具分类门 + 写盘后审计 + 干净出口。"""

    def setUp(self):
        super().setUp()
        self.dates = pd.bdate_range("2026-06-01", periods=20)
        self.base = wavy_prices(20)
        self.cached = mkdf(self.dates, self.base)
        self.key = "stock_000001_qfq_2026-06-01"
        self.path = self.write_cache(self.key, self.cached)

    def _run_cr(self, key, fresh, *flags, exc=None):
        import contextlib
        import io
        out = io.StringIO()
        side = exc if exc is not None else (lambda *a, **k: fresh)
        argv = sys.argv
        try:
            sys.argv = ["cache_reconcile.py", "--key", key, *flags]
            with mock.patch.object(F, "_load_config", return_value=self.cfg), \
                 mock.patch.object(F, "_fetch_stock_daily_raw", side_effect=side), \
                 contextlib.redirect_stdout(out):
                rc = CR.main()
        finally:
            sys.argv = argv
        return rc, out.getvalue()

    def test_t2_apply_refused_points_to_rebase(self):
        fresh = mkdf(self.dates, np.round(self.base * 0.95, 2))  # 稳定比例重锚
        rc, out = self._run_cr(self.key, fresh, "--apply-revisions", "--yes")
        self.assertEqual(rc, 1)
        self.assertIn("--rebase", out)
        # 缓存未动
        self.assertEqual(len(pd.read_parquet(self.path)), 20)

    def test_raw_key_apply_and_rebase_refused_honestly(self):
        raw_key = "stock_000001__2026-06-01"
        self.write_cache(raw_key, self.cached)
        for flag in ("--apply-revisions", "--rebase"):
            rc, out = self._run_cr(raw_key, self.cached, flag, "--yes")
            self.assertEqual(rc, 1)
            self.assertIn("QUANT_CACHE_DIR", out)

    def test_t3_apply_writes_audit_log_after_write(self):
        fresh = mkdf(self.dates, self.base.copy())
        fresh.loc[5, "close"] += 0.5
        rc, _ = self._run_cr(self.key, fresh, "--apply-revisions", "--yes")
        self.assertEqual(rc, 0)
        self.assertIn(self.key, self.revisions_log())  # 写盘成功后审计落盘
        self.assertAlmostEqual(
            pd.read_parquet(self.path).set_index("date").loc[self.dates[5], "close"],
            self.base[5] + 0.5)

    def test_t3_scale_gate_refuses_majority_rewrite(self):
        fresh = mkdf(self.dates, self.base.copy())
        for i in range(15):
            fresh.loc[i, "close"] = round(float(fresh.loc[i, "close"]) + 0.3 + i * 0.1, 2)
        rc, out = self._run_cr(self.key, fresh, "--apply-revisions", "--yes")
        self.assertEqual(rc, 1)
        self.assertIn("大规模历史重写", out)

    def test_no_overlap_apply_refused(self):
        fresh = mkdf(pd.bdate_range("2026-09-01", periods=10), wavy_prices(10))
        rc, out = self._run_cr(self.key, fresh, "--apply-revisions", "--yes")
        self.assertEqual(rc, 1)
        self.assertIn("人工核查", out)

    def test_fetch_failure_clean_exit_not_traceback(self):
        rc, out = self._run_cr(self.key, None, exc=RuntimeError("源端已下架"))
        self.assertEqual(rc, 1)
        self.assertIn("源端拉取失败", out)
        self.assertIn("孤本安全", out)


class PrewarmClosedLoopTests(CacheTempMixin, unittest.TestCase):
    """复审 C-P1-3/C-P2-4：预热入口自身不死循环（严格模式残留/分钟键参数）。"""

    def _load_module(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "prewarm_cache_under_test", ROOT / "scripts" / "prewarm_cache.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_prewarm_preserves_strict_mode_and_refuses_writes(self):
        with mock.patch.dict(os.environ, QUANT_STRICT_CACHE="1"), \
             mock.patch.object(sys, "argv", ["prewarm_cache.py", "--daily"]), \
             mock.patch.object(F, "get_index_constituents") as fetch:
            mod = self._load_module()
            self.assertEqual(mod.main(), 1)
            self.assertEqual(os.environ["QUANT_STRICT_CACHE"], "1")
            fetch.assert_not_called()

    def test_futures_prewarm_uses_variety_for_carry_and_built(self):
        mod = self._load_module()
        cfg = {"futures": {"symbols": ["RB0"], "contract": "built"}}
        with mock.patch.object(sys, "argv", ["prewarm_cache.py", "--futures"]), \
             mock.patch.object(mod, "load_config", return_value=cfg), \
             mock.patch.object(F, "_load_config", return_value=self.cfg), \
             mock.patch.object(F, "get_index_constituents") as stocks, \
             mock.patch.object(FF, "get_futures_contract_daily") as daily, \
             mock.patch.object(FF, "get_roll_yield_series") as carry, \
             mock.patch.object(FF, "build_contract_series") as built, \
             mock.patch.object(FF, "get_futures_rules"):
            self.assertEqual(mod.main(), 0)
        stocks.assert_not_called()
        self.assertEqual(daily.call_args.args, ("RB0",))
        self.assertEqual(carry.call_args.args, ("RB",))
        self.assertEqual(built.call_args.args, ("RB",))

    def test_empty_carry_refresh_preserves_previous_series(self):
        cached = pd.DataFrame({"date": pd.to_datetime(["2025-02-03"]), "roll_yield": [0.02]})
        path = self.write_cache("carry_RB", cached)
        with mock.patch.object(FF, "_contract_cache", return_value=(self.cfg, path)), \
             mock.patch.object(FF, "_need_refresh", return_value=True), \
             mock.patch.object(FF, "_fetch_roll_yield_series", return_value=cached.iloc[:0]):
            with self.assertRaisesRegex(F.DataFetchError, "已保留"):
                FF.get_roll_yield_series("RB", start_day="20250203")
        pd.testing.assert_frame_equal(pd.read_parquet(path), cached)

    def test_minute_flags_reach_batch_call(self):
        import contextlib
        import io
        mod = self._load_module()
        good = mkdf(["2026-11-20"], [10.0])
        cfg = {"multifactor": {"universe": "csi500",
                               "ml_serving": {"train_start": "2016-11-24"}}}
        argv = sys.argv
        try:
            sys.argv = ["prewarm_cache.py", "--minute", "--minute-freq", "15",
                        "--minute-adjust", "hfq"]
            with mock.patch.object(mod, "load_config", return_value=cfg), \
                 mock.patch.object(F, "_load_config", return_value=self.cfg), \
                 mock.patch.object(F, "get_index_constituents", return_value=["000001"]), \
                 mock.patch.object(FM, "get_batch_minute",
                                   return_value={"000001": good}) as m, \
                 contextlib.redirect_stdout(io.StringIO()):
                rc = mod.main()
        finally:
            sys.argv = argv
        self.assertEqual(rc, 0)
        self.assertEqual(m.call_args.kwargs.get("freq"), "15")
        self.assertEqual(m.call_args.kwargs.get("adjust"), "hfq")


class ArtifactOrderingTests(CacheTempMixin, unittest.TestCase):
    """复审 C-P2-7：同日重训后缀不得让旧日期反被当最新 artifact。"""

    def test_newer_date_beats_older_with_retrain_suffix(self):
        from jq_framework.signals import ml_model_store as MS
        root = self.tmp / "models"
        (root / "ml_h10_20261126_20261126T120000000000").mkdir(parents=True)
        (root / "ml_h10_20261127").mkdir(parents=True)
        d = MS.latest_artifact_dir(str(root), 10)
        self.assertEqual(d.name, "ml_h10_20261127")

    def test_same_day_picks_latest_stamp(self):
        from jq_framework.signals import ml_model_store as MS
        root = self.tmp / "models"
        (root / "ml_h10_20261126").mkdir(parents=True)
        (root / "ml_h10_20261126_20261126T120000000000").mkdir(parents=True)
        d = MS.latest_artifact_dir(str(root), 10)
        self.assertEqual(d.name, "ml_h10_20261126_20261126T120000000000")


class HoldDaysAlignmentTests(unittest.TestCase):
    """复审 B-P2-1：信号侧持有天数与引擎（含 T+1 执行日行）逐字对齐。"""

    def test_signal_stop_threshold_matches_engine(self):
        from jq_framework.risk.manager import RiskManager
        from jq_framework.signals import daily_portfolio as DP
        dates = pd.bdate_range("2026-11-02", periods=8)
        close = wavy_prices(8, level=20.0)
        df = mkdf(dates, close)
        entry_date = dates[-4]
        entry_price = float(df["close"].iloc[-4])
        risk = RiskManager(stop_loss_mode="vol", stop_vol_k=1.0,
                           stop_vol_min_days=1, lookback=5)
        t1 = dates[-1] + pd.Timedelta(days=1)
        engine_df = pd.concat([df, pd.DataFrame([{
            "date": t1, "open": float(df["close"].iloc[-1]),
            "close": float(df["close"].iloc[-1])}])], ignore_index=True)
        eng_vol = risk._rolling_vol(engine_df, t1)
        eng_hd = risk._hold_days(engine_df, t1, entry_date)
        eng_thr = risk._stop_threshold(eng_vol, eng_hd)
        st = DP._position_status("600000", df,
                                 {"entry_price": entry_price,
                                  "entry_date": str(entry_date.date())}, risk)
        self.assertIsNotNone(eng_thr)
        self.assertAlmostEqual(st["stop_threshold"], eng_thr, places=12)


class MarketPrevTieTests(CacheTempMixin, unittest.TestCase):
    """复审 B-P2-2：众数平票取最新日期且须 ≥2 票，单票独证不定义市场日历。"""

    def _run_signal(self, price_dfs):
        from jq_framework.signals import daily_portfolio as DP
        cfg = {"multifactor": {
            "universe": "csi500", "benchmark": "csi500", "industry_neutral": False,
            "factors": {}, "walk_forward": {"weighting": "static"},
            "backtest": {"start": "2023-01-01"}, "risk": {},
            "select": {"top_n": 2},
            "ml_serving": {"universe": "csi500", "horizon": 10},
        }, "data": {}}
        syms = list(price_dfs)
        with mock.patch.object(DP, "get_index_constituents", return_value=syms), \
             mock.patch.object(DP, "get_batch_daily", return_value=price_dfs), \
             mock.patch.object(DP, "build_production_factors", return_value=[]), \
             mock.patch.object(DP, "composite_score",
                               return_value=pd.Series({s: 1.0 for s in syms})), \
             mock.patch.object(DP, "select_portfolio",
                               side_effect=lambda score, n, prev, buf: list(score.index[:n])), \
             mock.patch.object(DP, "_signal_weights",
                               side_effect=lambda target, *a, **k: {s: 1.0 / len(target) for s in target}):
            return DP.run_daily_portfolio(cfg, weighting="static", verbose=False,
                                          read_only=True, data_start="2023-01-01")

    def test_tie_takes_latest_date(self):
        d = pd.bdate_range("2023-06-01", periods=5)
        dfs = {
            "600000": mkdf(d, [20.00, 20.00, 20.00, 20.00, 21.99]),
            "600001": mkdf(d, [20.00, 20.00, 20.00, 20.00, 21.99]),
            # 停牌 d3，prev=d2，与上面两票平票 → 市场昨日须取 d3（最新）
            "600002": mkdf([d[0], d[1], d[2], d[4]], [20.00, 20.00, 20.00, 26.00]),
            "600003": mkdf([d[0], d[1], d[2], d[4]], [20.00, 20.00, 20.00, 26.00]),
        }
        result = self._run_signal(dfs)
        self.assertEqual(result["limit_up"], {"600000", "600001"})

    def test_single_vote_does_not_define_market_calendar(self):
        d = pd.bdate_range("2023-06-01", periods=5)
        dfs = {
            "600000": mkdf(d, [20.00, 20.00, 20.00, 20.00, 21.99]),
            "600001": mkdf([d[4]], [20.00]),  # 仅一行，无 prev 票
        }
        result = self._run_signal(dfs)
        self.assertEqual(result["limit_up"], set())  # 保守不判


if __name__ == "__main__":
    unittest.main()
