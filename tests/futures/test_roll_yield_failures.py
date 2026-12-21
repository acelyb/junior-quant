"""Check daily roll-yield failures without making network requests."""

import contextlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import pandas as pd

from jq_framework.data.fetchers import fetcher, fetcher_futures


class RollYieldTest(unittest.TestCase):
    """Verify how the fetcher treats missing and unusable observations."""

    def setUp(self) -> None:
        """Replace the vendor, request delays and cache with local fixtures."""
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.path = root / "cache"
        self.path.mkdir()
        stack.enter_context(
            mock.patch.dict(
                os.environ, QUANT_SNAPSHOTS_ROOT=str(root / "snapshots")
            )
        )
        self.cache = self.path / "carry_TEST.parquet"
        self.vendor = mock.Mock()
        if "akshare" in sys.modules:
            stack.callback(
                sys.modules.__setitem__, "akshare", sys.modules["akshare"]
            )
        else:
            stack.callback(sys.modules.pop, "akshare", None)
        sys.modules["akshare"] = self.vendor
        stack.enter_context(mock.patch("time.sleep"))
        self.calendar = stack.enter_context(
            mock.patch.object(
                fetcher_futures,
                "_trading_days",
                return_value=["20250102", "20250103"],
            )
        )
        stack.enter_context(
            mock.patch.object(
                fetcher_futures,
                "_contract_cache",
                return_value=({}, self.cache),
            )
        )
        stack.enter_context(
            mock.patch.object(
                fetcher_futures, "_need_refresh", return_value=True
            )
        )

    def test_no_success_preserves_cache(self) -> None:
        """An outage must not create or overwrite a valid cache."""
        self.vendor.get_roll_yield.side_effect = OSError("unavailable")
        with self.assertRaises(fetcher.DataFetchError):
            fetcher_futures.get_roll_yield_series("TEST", "20250102")
        self.assertFalse(self.cache.exists())
        self.vendor.get_roll_yield.side_effect = None
        self.vendor.get_roll_yield.return_value = (0.02, "A", "B")
        fetcher_futures.get_roll_yield_series("TEST", "20250102")
        original = self.cache.read_bytes()
        self.vendor.get_roll_yield.side_effect = OSError("unavailable")
        with self.assertRaises(fetcher.DataFetchError):
            fetcher_futures.get_roll_yield_series("TEST", "20250102")
        self.assertEqual(self.cache.read_bytes(), original)

    def test_invalid_responses_are_not_successful_observations(self) -> None:
        """Reject unusable responses even if the vendor did not raise."""
        self.vendor.get_roll_yield.side_effect = [
            None,
            (float("nan"), "A", "B"),
        ]
        with self.assertRaises(fetcher.DataFetchError):
            fetcher_futures.get_roll_yield_series("TEST", "20250102")
        self.assertFalse(self.cache.exists())

    def test_partial_results_warn_and_retain_zero(self) -> None:
        """One good observation is usable, including a genuine zero."""
        self.vendor.get_roll_yield.side_effect = [
            OSError("secret"),
            OSError("secret"),
            OSError("secret"),
            OSError("secret"),
            (0.0, "A", "B"),
        ]
        with self.assertLogs(fetcher_futures.__name__, level="WARNING") as logs:
            frame = fetcher_futures.get_roll_yield_series("TEST", "20250102")
        self.assertEqual(frame["roll_yield"].tolist(), [0.0])
        self.assertEqual(
            frame["date"].dt.strftime("%Y%m%d").tolist(), ["20250103"]
        )
        self.assertIn("1/2", " ".join(logs.output))
        self.assertNotIn("secret", " ".join(logs.output))

    def test_no_source_and_empty_calendar_skip_requests(self) -> None:
        """No requested trading days is distinct from an outage."""
        symbol = next(iter(fetcher_futures.NO_CARRY_SOURCE))
        self.assertTrue(fetcher_futures.get_roll_yield_series(symbol).empty)
        self.calendar.assert_not_called()
        self.calendar.return_value = []
        frame = fetcher_futures.get_roll_yield_series("TEST", "20250102")
        self.assertTrue(frame.empty)
        self.vendor.get_roll_yield.assert_not_called()
        self.assertFalse(self.cache.exists())

    def test_legacy_empty_cache_warns_without_rewriting(self) -> None:
        """An old empty file has no evidence of a successful refresh."""
        pd.DataFrame(columns=["date", "roll_yield"]).to_parquet(self.cache)
        original = self.cache.read_bytes()
        with (
            mock.patch.object(
                fetcher_futures, "_need_refresh", return_value=False
            ),
            self.assertLogs(fetcher_futures.__name__, level="WARNING") as logs,
        ):
            for read_only in (True, False):
                frame = fetcher_futures.get_roll_yield_series(
                    "TEST", "20250102", read_only=read_only
                )
                self.assertTrue(frame.empty)
        self.assertEqual(len(logs.output), 2)
        self.assertIn("carry_TEST.parquet", logs.output[0])
        self.assertEqual(original, self.cache.read_bytes())
        self.vendor.get_roll_yield.assert_not_called()
