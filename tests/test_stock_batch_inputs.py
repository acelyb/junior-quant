"""Verify batch error boundaries without contacting a data provider."""

from collections.abc import Iterator
import contextlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import pandas as pd

from jq_framework.data.fetchers import (
    fetcher,
    fetcher_fundamental,
    fetcher_minute,
    snapshot,
)


class BatchInputTest(unittest.TestCase):
    """Use one worker and an isolated directory for all manifests."""

    def setUp(self) -> None:
        """Replace individual stock requests with local inputs."""
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        folder = stack.enter_context(tempfile.TemporaryDirectory())
        stack.callback(os.chdir, os.getcwd())
        os.chdir(folder)
        self.config: dict[str, float | str] = {
            "fetch_workers": 1,
            "minute_fetch_workers": 1,
            "min_batch_coverage": 0.5,
        }
        for module in (fetcher, fetcher_minute):
            stack.enter_context(
                mock.patch.object(
                    module, "_load_config", return_value=self.config
                )
            )
        stack.enter_context(mock.patch.object(fetcher, "_migrate_legacy_cache"))
        self.batch = (fetcher.get_batch_daily, fetcher_minute.get_batch_minute)
        self.frame = pd.DataFrame({"close": [10.0]})
        self.read_daily = fetcher.get_stock_daily
        self.source = stack.enter_context(
            mock.patch.object(fetcher, "get_stock_daily")
        )
        stack.enter_context(
            mock.patch.object(fetcher_minute, "get_stock_minute", self.source)
        )

    def test_strict_cache_miss_aborts_above_threshold(self) -> None:
        """A required key cannot disappear behind the coverage setting."""
        self.config["strict_cache"] = True
        error = snapshot.StrictCacheMiss("required")
        for batch in self.batch:
            with self.subTest(batch=batch.__name__):
                self.source.side_effect = [error, self.frame]
                with self.assertRaises(snapshot.StrictCacheMiss) as raised:
                    batch(["A", "B"], progress=False)
                self.assertIs(raised.exception, error)

    def test_cache_miss_is_recorded_even_in_quiet_mode(self) -> None:
        """The failed symbol must remain traceable after a strict abort."""
        self.source.side_effect = snapshot.StrictCacheMiss("required")
        with self.assertRaises(snapshot.StrictCacheMiss):
            fetcher.get_batch_daily(["A"], read_only=True, progress=False)
        (path,) = Path("reports").glob("fetch_failures_daily_*.txt")
        self.assertIn("A\tcache_missing\t", path.read_text())

    def test_unexpected_error_is_not_a_provider_failure(self) -> None:
        """Invalid fields and cache parsing errors must reach the caller."""
        for batch in self.batch:
            with self.subTest(batch=batch.__name__):
                self.source.side_effect = [KeyError("bad column"), self.frame]
                with self.assertRaises(KeyError):
                    batch(["A", "B"], progress=False)

    def test_recoverable_error_preserves_order_and_safe_details(self) -> None:
        """At the threshold, preserve order and log only safe information."""
        for batch, kind in zip(self.batch, ("daily", "minute")):
            with self.subTest(kind=kind):
                self.source.side_effect = [
                    fetcher.DataFetchError("secret"),
                    self.frame,
                ]
                with self.assertLogs(fetcher.__name__, level="WARNING") as logs:
                    result = batch(["B", "A"], progress=False)
                self.assertEqual(list(result), ["B", "A"])
                self.assertTrue(result["B"].empty)
                self.assertIs(result["A"], self.frame)
                (path,) = Path("reports").glob(f"fetch_failures_{kind}_*.txt")
                report = path.read_text()
                self.assertIn("B\tfetch_error\t", report)
                self.assertNotIn("secret", report + str(logs.output))

    def test_abort_keeps_previous_failures_without_request_text(self) -> None:
        """Preserve diagnostics even if a later row is malformed."""
        self.source.side_effect = [
            fetcher.DataFetchError("secret"),
            KeyError("bad column"),
        ]
        with (
            mock.patch.object(
                fetcher.futures, "as_completed", side_effect=iter
            ),
            self.assertRaisesRegex(KeyError, "bad column"),
        ):
            fetcher.get_batch_daily(["A", "B"], progress=False)
        (path,) = Path("reports").glob("fetch_failures_daily_*.txt")
        report = path.read_text()
        self.assertIn("A\tfetch_error\t", report)
        self.assertNotIn("secret", report)

    def test_write_error_never_publishes_an_incomplete_report(self) -> None:
        """A failed write must leave no final report or temporary file."""

        def broken_rows() -> Iterator[tuple[str, str, str]]:
            yield ("A", "empty", "empty_result")
            raise OSError("disk full")

        path = fetcher._write_failure_manifest("daily", broken_rows())
        self.assertIsNone(path)
        self.assertEqual(list(Path("reports").iterdir()), [])

    def test_write_mode_does_not_bypass_coverage(self) -> None:
        """Only a read-only diagnostic can opt out of normal coverage."""
        self.source.return_value = pd.DataFrame()
        with self.assertRaises(fetcher.DataFetchError):
            fetcher.get_batch_daily(["A"], skip_missing=True, progress=False)

    def test_guard_warning_is_visible_without_progress(self) -> None:
        """A data revision needs separate attention even above threshold."""
        self.source.side_effect = [
            fetcher.DataFetchError("拒绝覆盖 secret"),
            self.frame,
        ]
        with self.assertLogs(fetcher.__name__, level="WARNING") as logs:
            fetcher.get_batch_daily(["A", "B"], progress=False)
        self.assertIn("合并守卫", str(logs.output))
        self.assertNotIn("secret", str(logs.output))

    def test_empty_data_reports_the_failed_symbol(self) -> None:
        """The coverage exception must point to a real diagnostic."""
        self.source.return_value = pd.DataFrame()
        with self.assertRaises(fetcher.DataFetchError):
            fetcher.get_batch_daily(["A"], progress=False)
        (path,) = Path("reports").glob("fetch_failures_daily_*.txt")
        self.assertIn("A\tempty_result\t", path.read_text())

    def test_diagnostic_read_still_accepts_empty_results(self) -> None:
        """Explicit read-only diagnosis may inspect a sparse cache."""
        self.source.return_value = pd.DataFrame()
        result = fetcher.get_batch_daily(
            ["A"], read_only=True, skip_missing=True, progress=False
        )
        self.assertTrue(result["A"].empty)

    def test_diagnostic_fallback_does_not_hide_bad_files(self) -> None:
        """Allow a missing file but surface a broken alternate cache."""
        self.config["cache_dir"] = str(Path.cwd())
        path = Path("stock_A_qfq_2019-01-01.parquet")
        path.touch()
        with (
            mock.patch.object(
                pd, "read_parquet", side_effect=OSError("bad file")
            ),
            self.assertRaisesRegex(OSError, "bad file"),
        ):
            self.read_daily("A", read_only=True, skip_missing=True)

    def test_bad_financial_file_is_not_a_missing_component(self) -> None:
        """Distinguish a corrupt file from a missing component."""
        with (
            mock.patch.object(
                fetcher_fundamental, "_load_config", return_value=self.config
            ),
            mock.patch.object(
                fetcher_fundamental,
                "get_valuation",
                side_effect=OSError("bad file"),
            ),
            self.assertRaisesRegex(OSError, "bad file"),
        ):
            fetcher_fundamental.build_fundamental_data(
                ["000001"], read_only=True, progress=False
            )

    def test_optional_financial_miss_preserves_empty_row_with_warning(
        self,
    ) -> None:
        """Keep the existing empty-row policy for a missing component."""
        with (
            mock.patch.object(
                fetcher_fundamental, "_load_config", return_value=self.config
            ),
            mock.patch.object(
                fetcher_fundamental,
                "get_valuation",
                side_effect=snapshot.StrictCacheMiss("missing"),
            ),
            self.assertLogs(
                fetcher_fundamental.__name__, level="WARNING"
            ) as logs,
        ):
            result = fetcher_fundamental.build_fundamental_data(
                ["000001"], read_only=True, progress=False
            )
        self.assertTrue(result["000001"].empty)
        self.assertIn("000001", str(logs.output))

    def test_manifest_write_failure_is_visible(self) -> None:
        """A failed report write should not send users to a nonexistent file."""
        self.source.side_effect = fetcher.DataFetchError("missing")
        with (
            mock.patch.object(
                fetcher, "_write_failure_manifest", return_value=None
            ),
            self.assertLogs(fetcher.__name__, level="WARNING") as logs,
            self.assertRaises(fetcher.DataFetchError) as raised,
        ):
            fetcher.get_batch_daily(["A"], progress=False)
        self.assertIn("写入失败", str(logs.output))
        self.assertNotIn("*.txt", str(raised.exception))

    def test_manifests_never_replace_an_earlier_batch(self) -> None:
        """Even batches finishing in the same second get distinct files."""
        files = []
        for symbol in ("A", "B"):
            path = fetcher._write_failure_manifest(
                "daily", [(symbol, "offline", "fetch_error")]
            )
            assert path is not None
            files.append(Path(path))
        self.assertNotEqual(files[0], files[1])
        self.assertTrue(files[0].read_text().startswith("A\t"))
