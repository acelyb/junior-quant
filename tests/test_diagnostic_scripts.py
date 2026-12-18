"""Exercise diagnostic commands with local fixtures only."""

import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import pandas as pd

from jq_framework.data.fetchers import snapshot
from scripts import futures_factor_health as health
from scripts import scan_cache_coverage as scan


class HealthCardTest(unittest.TestCase):
    """Verify the empty-pool contract used by the command line."""

    def test_missing_pool_returns_empty_frame(self) -> None:
        """No carrier should run when the default pool is absent."""
        with mock.patch.object(health, "_cards_from_carrier") as carrier:
            result = health.health_card({}, 20, 5, 5, "X0", "equal")
        carrier.assert_not_called()
        self.assertIsInstance(result, pd.DataFrame)
        self.assertTrue(result.empty)

    def test_example_leaves_existing_file_untouched(self) -> None:
        """An empty example pool must not truncate an existing report."""
        with tempfile.TemporaryDirectory() as folder:
            report = Path(folder) / "report.csv"
            report.write_bytes(b"original")
            args = [
                "health",
                "--config",
                "configs/example.yaml",
                "--read-only",
                "--out",
                str(report),
            ]
            with mock.patch.object(sys, "argv", args):
                health.main()
            self.assertEqual(report.read_bytes(), b"original")


class CacheCoverageTest(unittest.TestCase):
    """Verify the cache directory and date boundaries used by the scanner."""

    def setUp(self) -> None:
        """Keep both cache reads and report writes in a temporary directory."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.config = self.root / "config.yaml"
        self.config.write_text(
            f"data:\n  cache_dir: '{self.root}'\n", encoding="utf-8"
        )
        self.report = self.root / "summary.csv"
        self.args = [
            "scan",
            "--config",
            str(self.config),
            "--universe",
            "csi300",
            "--read-only",
            "--history-since",
            "2020-01-01",
            "--asof",
            "2024-01-01",
            "--out",
            str(self.report),
        ]

    def _scan(self, override: str = "") -> str:
        output = io.StringIO()
        with (
            mock.patch.object(sys, "argv", self.args),
            mock.patch.dict(os.environ, QUANT_CACHE_DIR=override),
            contextlib.redirect_stdout(output),
        ):
            scan.main()
        return output.getvalue()

    def test_dates_across_files_and_missing_symbols(self) -> None:
        """Count late starts, stale ends and absent histories separately."""
        symbols = ["000001", "000002", "000003"]
        pd.DataFrame({"symbol": symbols}).to_parquet(
            self.root / "const_csi300.parquet"
        )
        for symbol, day in [
            ("000001", "2020-01-01"),
            ("000001", "2024-01-01"),
            ("000002", "2023-01-01"),
        ]:
            pd.DataFrame({"date": [day]}).to_parquet(
                self.root / f"stock_{symbol}_qfq_{day}.parquet"
            )
        output = self._scan()
        rows = pd.read_csv(self.report, dtype={"sym": str})
        self.assertEqual(rows["sym"].tolist(), symbols)
        self.assertEqual(rows["files"].tolist(), [2, 1, 0])
        self.assertEqual(rows.at[0, "min_start"], "2020-01-01")
        self.assertEqual(rows.at[0, "max_end"], "2024-01-01")
        self.assertIn("起点达标 1/3", output)
        self.assertIn("末日达标 1/3", output)
        self.assertIn("无可用日线 1", output)

    def test_override_and_unusable_files(self) -> None:
        """Skip corrupt or undated files and use the overridden cache."""
        cache = self.root / "override"
        cache.mkdir()
        pd.DataFrame({"symbol": ["000001"]}).to_parquet(
            cache / "const_csi300.parquet"
        )
        (cache / "stock_000001_qfq_bad.parquet").write_bytes(b"invalid")
        pd.DataFrame({"date": [None]}).to_parquet(
            cache / "stock_000001_qfq_empty.parquet"
        )
        output = self._scan(str(cache))
        self.assertIn("无可用日线 1", output)
        self.assertIn("末日达标 0/1", output)
        self.assertIn("stock_000001_qfq_bad.parquet", output)
        self.assertEqual(pd.read_csv(self.report).at[0, "files"], 2)

    def test_missing_constituents_stop_before_report(self) -> None:
        """Cache-only mode must not fetch missing constituents."""
        with self.assertRaises(snapshot.StrictCacheMiss):
            self._scan()
        self.assertFalse(self.report.exists())
