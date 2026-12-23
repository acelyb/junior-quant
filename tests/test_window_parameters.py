"""Verify walk-forward window boundaries before any data access."""

import contextlib
import io
import random
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from jq_framework.backtest import futures_walk_forward as futures
from jq_framework.backtest import walk_forward as stock
from jq_framework.data.fetchers import fetcher
from research import attribution
from scripts import futures_factor_health as health
from scripts import futures_pipeline, futures_portfolio


class WindowParameterTest(unittest.TestCase):
    """Keep invalid requests away from data, training and report creation."""

    def test_bad_days_never_slice_or_fetch(self) -> None:
        """Fail on the first slice so even an old zero-step loop is bounded."""
        cfg = {
            "multifactor": {
                "universe": "demo",
                "backtest": {"start": "2024-01-01", "end": "2024-05-31"},
            }
        }
        dates = mock.MagicMock()
        dates.__len__.return_value = 12
        dates.__getitem__.side_effect = AssertionError("unexpected slice")
        with (
            mock.patch.object(stock, "get_index_constituents") as universe,
            mock.patch.object(futures, "resolve_contract") as contract,
            mock.patch.object(health, "_factor_pool") as pool,
        ):
            for source in (universe, contract, pool):
                source.side_effect = AssertionError("inputs already requested")
            for field in ("train_days", "test_days", "step_days"):
                for bad in (0, -1, True, False, 1.5, "3", float("nan")):
                    params: dict[str, object] = dict(
                        train_days=4, test_days=2, step_days=2
                    )
                    params[field] = bad
                    with self.subTest(field=field, value=bad):
                        with self.assertRaisesRegex(ValueError, field):
                            stock._segment_dates(dates, **params)
                        with self.assertRaisesRegex(ValueError, field):
                            stock.run_walk_forward(cfg, **params)
                        with self.assertRaisesRegex(ValueError, field):
                            futures.run_futures_portfolio({}, "demo", **params)
                        with self.assertRaisesRegex(ValueError, field):
                            health.health_card(
                                {},
                                contract="X0",
                                weight_method="equal",
                                **params,
                            )
            dates.__getitem__.assert_not_called()
            for source in (universe, contract, pool):
                source.assert_not_called()

    def test_stock_warmup_overflow_before_fetch(self) -> None:
        """Even an integer can exceed the representable price history."""
        cfg = {
            "multifactor": {
                "universe": "demo",
                "backtest": {"start": "2024-01-01", "end": "2024-01-10"},
            }
        }
        with mock.patch.object(stock, "get_index_constituents") as fetch:
            fetch.side_effect = AssertionError("unexpected fetch")
            for days in (10**9, 10**500):
                with self.subTest(days=days):
                    with self.assertRaisesRegex(ValueError, "train_days"):
                        stock.run_walk_forward(cfg, train_days=days)
            fetch.assert_not_called()

    def test_missing_stock_lengths_are_invalid(self) -> None:
        """None has no default meaning in the stock API."""
        for field in ("train_days", "test_days", "step_days"):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, field):
                    stock.run_walk_forward({}, **{field: None})

    def test_stock_pool_uses_the_same_warmup_as_daily_prices(self) -> None:
        """The first data query still uses the original calendar offset."""
        for pool in ("ml_dynamic_pool", "universe_expansion"):
            cfg = {
                "multifactor": {
                    "universe": "demo",
                    "backtest": {"start": "2024-01-10", "end": "2024-05-31"},
                    "walk_forward": {
                        "weighting": "ml",
                        pool: {
                            "enabled": True,
                            "top_n": 2,
                            "min_amount": 1.0,
                            "min_listed_days": 1,
                            "amt_window": 1,
                            "max_stale_days": 1,
                        },
                    },
                }
            }
            with (
                self.subTest(pool=pool),
                mock.patch.object(
                    stock, "get_index_constituents", return_value=["A"]
                ),
                mock.patch.object(
                    stock, "describe_index_constituents", return_value={}
                ),
                mock.patch.object(
                    fetcher, "list_cached_symbols", return_value=["A"]
                ) as cached,
                mock.patch.object(
                    stock, "get_batch_daily", return_value={}
                ) as daily,
            ):
                with self.assertRaisesRegex(ValueError, "无可用日线"):
                    stock.run_walk_forward(cfg, train_days=4, verbose=False)
                cached.assert_called_once_with(start="2024-01-04")
                self.assertEqual(daily.call_args.kwargs["start"], "2024-01-04")

    def test_incomplete_futures_windows(self) -> None:
        """An incomplete request must not fall back to all dates."""
        with mock.patch.object(futures, "resolve_contract") as contract:
            contract.side_effect = AssertionError("unexpected contract")
            for options in (
                {"train_days": 3},
                {"test_days": 2},
                {"step_days": 1},
                {"train_days": 3, "step_days": 1},
                {"test_days": 2, "step_days": 1},
            ):
                with self.subTest(options=options):
                    with self.assertRaisesRegex(
                        ValueError, "train_days.*test_days"
                    ):
                        futures.run_futures_portfolio({}, "demo", **options)
            contract.assert_not_called()

    def test_fixed_seed_calendar_oracle(self) -> None:
        """Enumerate eligible test starts, including gaps and overlaps."""
        rng = random.Random(8131)
        for _ in range(100):
            days = rng.randint(0, 50)
            train, test, step = (rng.randint(1, 9) for _ in range(3))
            dates = pd.bdate_range("2024-01-01", periods=days).tolist()
            anchor = pd.Timestamp("2024-01-01") + pd.Timedelta(
                days=rng.randint(-10, 75)
            )
            eligible = [
                i
                for i, day in enumerate(dates)
                if day >= anchor and i >= train and i + test <= days
            ]
            expected = [
                (dates[i - train : i], dates[i : i + test])
                for i in eligible[::step]
            ]
            actual = stock._segment_dates(
                dates, train, test, step, test_start=anchor
            )
            self.assertEqual(actual, expected)

    def test_large_steps_and_exact_fit(self) -> None:
        """Normalize fixed-width integers before arithmetic can wrap."""
        dates = list(range(7))
        pair = (dates[:3], dates[3:])
        self.assertEqual(stock._segment_dates(dates, 3, 4, 1), [pair])
        self.assertEqual(stock._segment_dates(dates[:-1], 3, 4, 1), [])
        self.assertEqual(stock._segment_dates([], 1, 1, 1), [])
        self.assertEqual(stock._segment_dates(dates, 3, 4, 10**100), [pair])
        self.assertEqual(stock._segment_dates(dates, 3, 10**100, 1), [])
        self.assertEqual(
            stock._segment_dates(dates, np.int64(3), 4, np.uint64(5)), [pair]
        )

    def test_cli_errors_before_config_or_output(self) -> None:
        """All entry points should report the offending option and exit 2."""
        for module in (
            stock,
            futures,
            health,
            futures_portfolio,
            futures_pipeline,
            attribution,
        ):
            for option in (
                ["--step-days", "0"],
                ["--train-days", "-1"],
                ["--test-days", "0"],
            ):
                with (
                    mock.patch.object(sys, "argv", ["test", *option]),
                    mock.patch.dict(sys.modules, {"resource": None}),
                    mock.patch.object(
                        module,
                        "_base_cfg" if module is attribution else "load_config",
                        side_effect=AssertionError("config already opened"),
                    ),
                    contextlib.redirect_stdout(io.StringIO()),
                    contextlib.redirect_stderr(io.StringIO()) as err,
                    self.subTest(module=module.__name__, option=option),
                ):
                    with self.assertRaises(SystemExit) as exit_info:
                        module.main()
                    self.assertEqual(exit_info.exception.code, 2)
                    self.assertIn(option[0], err.getvalue())
