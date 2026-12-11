import tempfile
import unittest
from pathlib import Path

import pandas as pd
from unittest.mock import patch

from jq_framework.data.fetchers import fetcher, fetcher_futures, fetcher_fundamental, fetcher_minute
from jq_framework.data.fetchers.fetcher import (
    DataFetchError,
    _append_daily_increment,
    _assert_raw_append_only,
    _bridge_adjusted_increment,
)
from jq_framework.data.fetchers.snapshot import StrictCacheMiss


def _frame(values):
    return pd.DataFrame({
        "date": pd.to_datetime([v[0] for v in values]),
        "open": [v[1] for v in values],
        "high": [v[1] for v in values],
        "low": [v[1] for v in values],
        "close": [v[2] for v in values],
        "volume": [100.0] * len(values),
    })


class DataIntegrityTests(unittest.TestCase):
    def test_increment_preserves_overlap_and_appends_tail(self):
        cached = _frame([("2026-01-01", 10, 10), ("2026-01-02", 11, 11)])
        incoming = _frame([("2026-01-02", 11, 11), ("2026-01-03", 12, 12)])
        merged, reason = _append_daily_increment(cached, incoming)
        self.assertIsNone(reason)
        self.assertEqual(list(merged["date"].dt.strftime("%Y-%m-%d")),
                         ["2026-01-01", "2026-01-02", "2026-01-03"])
        self.assertEqual(float(merged.loc[1, "close"]), 11.0)

    def test_increment_rejects_changed_overlap_and_no_overlap(self):
        cached = _frame([("2026-01-01", 10, 10), ("2026-01-02", 11, 11)])
        changed = _frame([("2026-01-02", 11, 99), ("2026-01-03", 12, 12)])
        merged, reason = _append_daily_increment(cached, changed)
        self.assertIsNone(merged)
        self.assertIn("变化", reason)
        disjoint = _frame([("2026-01-05", 15, 15)])
        merged, reason = _append_daily_increment(cached, disjoint)
        self.assertIsNone(merged)
        self.assertIn("无重叠", reason)

    def test_adjusted_increment_bridges_stable_anchor_change(self):
        cached = _frame([
            ("2026-01-01", 10, 10), ("2026-01-02", 11, 11),
            ("2026-01-03", 12, 12), ("2026-01-04", 13, 13),
            ("2026-01-05", 14, 14), ("2026-01-06", 15, 15),
        ])
        incoming = _frame([
            ("2026-01-02", 5.5, 5.5), ("2026-01-03", 6, 6),
            ("2026-01-04", 6.5, 6.5), ("2026-01-05", 7, 7),
            ("2026-01-06", 7.5, 7.5),
            ("2026-01-07", 8, 8),
        ])
        merged, meta = _bridge_adjusted_increment(cached, incoming, "qfq")
        self.assertIsNotNone(meta)
        self.assertAlmostEqual(meta["bridge_old_over_new"], 2.0)
        self.assertAlmostEqual(meta["old_to_source_scale"], 0.5)
        self.assertEqual(len(merged), 7)
        self.assertEqual(float(merged.iloc[-1]["close"]), 8.0)
        # Old rows are converted once to the latest source coordinate.
        self.assertEqual(float(merged.iloc[0]["close"]), 5.0)

    def test_adjusted_increment_bridges_rounded_reanchor(self):
        """Phase 8 真实化：2 位小数舍入夹具（真实 A 股价格形态）。

        精确 2.0 倍乘夹具测不出"复验容差 1e-12 过紧"（P0-2）——舍入后
        old/bridge 与 new 必有 ~1e-4 量级残差，容差必须匹配舍入现实。
        比例 0.95（一次分红量级），~10 元价位。
        """
        import numpy as np
        dates = pd.bdate_range("2026-01-01", periods=30)
        base = np.round(10 + np.sin(np.arange(30) / 5.0) * 0.8, 2)
        cached = pd.DataFrame({
            "date": dates, "open": base, "high": base, "low": base,
            "close": base, "volume": [100.0] * 30,
        })
        reanchored = np.round(base * 0.95, 2)  # 除息重锚 + 舍入
        incoming = pd.DataFrame({
            "date": dates[-10:], "open": reanchored[-10:],
            "high": reanchored[-10:], "low": reanchored[-10:],
            "close": reanchored[-10:], "volume": [100.0] * 10,
        })
        merged, meta = _bridge_adjusted_increment(cached, incoming, "qfq")
        self.assertIsNotNone(merged, "舍入后的真实重锚被误杀（容差过紧回归）")
        self.assertAlmostEqual(meta["bridge_old_over_new"], 1 / 0.95, delta=0.01)
        self.assertEqual(len(merged), 30)

    def test_adjusted_increment_rejects_unstable_anchor(self):
        cached = _frame([
            ("2026-01-01", 10, 10), ("2026-01-02", 11, 11),
            ("2026-01-03", 12, 12), ("2026-01-04", 13, 13),
            ("2026-01-05", 14, 14), ("2026-01-06", 15, 15),
        ])
        incoming = _frame([
            ("2026-01-02", 5.5, 5.5), ("2026-01-03", 6, 6),
            ("2026-01-04", 6.5, 6.5), ("2026-01-05", 8, 8),
            ("2026-01-06", 7.5, 7.5),
            ("2026-01-07", 8, 8),
        ])
        merged, meta = _bridge_adjusted_increment(cached, incoming, "qfq")
        self.assertIsNone(merged)
        self.assertIsNone(meta)

    def test_raw_cache_rejects_historical_mutation(self):
        cached = _frame([("2026-01-01", 10, 10), ("2026-01-02", 11, 11)])
        updated = _frame([("2026-01-01", 10, 10), ("2026-01-02", 11, 99),
                          ("2026-01-03", 12, 12)])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stock_000001__2026-01-01.parquet"
            cached.to_parquet(path)
            with self.assertRaises(DataFetchError):
                _assert_raw_append_only(path, updated)
            # The guard only validates; it never mutates the original file.
            persisted = pd.read_parquet(path)
            self.assertEqual(float(persisted.loc[1, "close"]), 11.0)

    def test_read_only_miss_never_fetches_or_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {"cache_dir": tmp, "cache_min_dir": tmp,
                   "max_cache_days": 1, "minute_max_cache_days": 1}
            with patch.object(fetcher, "_load_config", return_value=cfg), \
                 patch.object(fetcher, "_fetch_stock_daily_raw") as stock_fetch, \
                 patch.object(fetcher, "_fetch_futures_daily_raw") as futures_fetch:
                with self.assertRaises(StrictCacheMiss):
                    fetcher.get_stock_daily("000001", read_only=True)
                with self.assertRaises(StrictCacheMiss):
                    fetcher.get_futures_daily("RB0", read_only=True)
                stock_fetch.assert_not_called()
                futures_fetch.assert_not_called()
                with self.assertRaises(StrictCacheMiss):
                    fetcher.get_index_constituents("csi1000", read_only=True)
                with self.assertRaises(StrictCacheMiss):
                    fetcher.get_index_real_daily("csi1000", read_only=True)
                with self.assertRaises(StrictCacheMiss):
                    fetcher.get_stock_industry_map(read_only=True)
            with patch.object(fetcher_minute, "_load_config", return_value=cfg), \
                 patch.object(fetcher_minute, "_fetch_stock_minute_raw") as minute_fetch:
                with self.assertRaises(StrictCacheMiss):
                    fetcher_minute.get_stock_minute("000001", read_only=True)
                minute_fetch.assert_not_called()
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_partial_financial_cache_respects_disclosure_dates_and_missing_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {"cache_dir": tmp, "strict_cache": True}
            release = pd.Timestamp("2019-10-25")
            pd.DataFrame({"date": [release], "roe": [1.06], "rev_yoy": [233.32]}).to_parquet(
                Path(tmp) / "fin_indicator_em_000667.parquet")
            pd.DataFrame({"date": [release], "market_cap": [1e9], "pe_ttm": [12.]}).to_parquet(
                Path(tmp) / "fin_value_em_600636.parquet")
            symbols = ["000667", "600636", "000000"]
            with patch.object(fetcher_fundamental, "_load_config", return_value=cfg):
                load = fetcher_fundamental.build_fundamental_data
                default = load(symbols, read_only=True, progress=False)
                self.assertTrue(all(df.empty for df in default.values()))
                partial = load(symbols, read_only=True, progress=False, allow_partial_cache=True)
                with self.assertRaises(ValueError):
                    load(symbols, allow_partial_cache=True)
                with patch.object(fetcher_fundamental, "get_valuation", side_effect=OSError("bad file")):
                    with self.assertRaisesRegex(OSError, "bad file"):
                        load(symbols, read_only=True, progress=False, allow_partial_cache=True)
            indicator = partial["000667"]
            self.assertTrue(indicator[indicator.date < release].empty)
            self.assertEqual(indicator.loc[indicator.date == release, "roe"].item(), 1.06)
            self.assertTrue(indicator.market_cap.isna().all())
            self.assertEqual(partial["600636"].pe_ttm.item(), 12.)
            self.assertTrue(partial["600636"].rev_yoy.isna().all())
            self.assertTrue(partial["000000"].empty)

    def test_unresolved_filing_blocks_old_value_until_next_release(self):
        days = pd.bdate_range("2019-09-30", periods=5)
        fin = pd.DataFrame({"date": days[[0, 1, 4]], "roe": [4.16, 4.16, 4.18],
                            "indicator_available": [True, False, True]})
        val = pd.DataFrame({"date": days, "market_cap": 100.})
        with patch.object(fetcher_fundamental, "get_financial_indicator", return_value=fin), \
             patch.object(fetcher_fundamental, "get_valuation", return_value=val):
            result = fetcher_fundamental.build_fundamental_data(
                ["000666"], read_only=True, progress=False, allow_partial_cache=True)["000666"]
        self.assertEqual(list(result.roe.dropna()), [4.16, 4.18])
        self.assertTrue(result.roe.iloc[1:4].isna().all())
        self.assertTrue(result.market_cap.eq(100.).all())

    def test_read_only_side_channels_fail_without_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.parquet"
            with patch.object(fetcher_futures, "_contract_cache",
                              return_value=({}, missing)):
                with self.assertRaises(StrictCacheMiss):
                    fetcher_futures.get_futures_contract_daily("RB2410", read_only=True)
                with self.assertRaises(StrictCacheMiss):
                    fetcher_futures.get_roll_yield_series("RB", read_only=True)
                with self.assertRaises(StrictCacheMiss):
                    fetcher_futures.get_roll_yield_bar("RB", read_only=True)
                with self.assertRaises(StrictCacheMiss):
                    fetcher_futures.get_futures_rules(read_only=True)
            cfg = {"cache_dir": tmp, "fin_cache_days": 7}
            with patch.object(fetcher_fundamental, "_load_config", return_value=cfg):
                with self.assertRaises(StrictCacheMiss):
                    fetcher_fundamental.get_valuation("000001", read_only=True)
                with self.assertRaises(StrictCacheMiss):
                    fetcher_fundamental.get_financial_indicator("000001", read_only=True)


if __name__ == "__main__":
    unittest.main()
