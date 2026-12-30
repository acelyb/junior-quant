"""Reconcile futures input selection, window boundaries and public outputs."""

import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from jq_framework.backtest import futures_walk_forward as engine
from jq_framework.data.fetchers import fetcher
from jq_framework.strategies import base

_DATES = pd.bdate_range("2025-01-06", periods=9)
# Close ratios and independently compounded NAV differ by roundoff.
_TOL = 1e-13


class _Long(base.StrategyBase):
    """Stay long once the engine has enough history."""

    def on_bar(self, bars: pd.DataFrame) -> base.Signal:
        return base.Signal("long")


class _Once(_Long):
    """Only the first observation in a new account is long."""

    def __init__(self) -> None:
        super().__init__()
        self.first = True

    def on_bar(self, bars: pd.DataFrame) -> base.Signal:
        direction = "long" if self.first else "short"
        self.first = False
        return base.Signal(direction)


class PortfolioEntryTest(unittest.TestCase):
    """Exercise the public entry with deterministic data and no network."""

    def setUp(self) -> None:
        """Use a roll in A and a one-day interruption in B."""
        self.cfg = {
            "futures": {
                "symbols": ["A0", "B"],
                "start": _DATES[1],
                "contract": "built",
            },
            "strategies": {"demo": {}},
        }
        self.a = pd.DataFrame(
            {"date": _DATES[:6], "close": [60, 100, 100, 150, 165, 165]}
        )
        self.b = pd.DataFrame(
            {"date": _DATES[:6], "close": [80, 100, 100, 110, 110, 121]}
        ).drop(index=4)
        self.built = self.a.set_index("date")
        self.built["adj_close"] = self.built.close
        self.built["adj_return"] = self.built.close.pct_change().fillna(0.0)
        self.built["is_roll"] = self.built.index == _DATES[3]
        self.strategy = _Long()
        self.strategy.factor_legs = {"example": _Long()}
        self.factory = self._patch("build_strategy", (self.strategy, "Demo"))
        self.main = self._patch("get_futures_main_continuous", self.a)
        self.contracts = self._patch("build_contract_series", None)
        self.contracts.side_effect = [self.built, self.b]
        self._patch(
            "get_futures_rules",
            {"A": {"margin_ratio": 10}, "B": {"margin_ratio": 20}},
        )

    def _patch(self, name: str, value: object) -> mock.Mock:
        patcher = mock.patch.object(engine, name, return_value=value)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def _run(self, **options: object) -> dict:
        args: dict = dict(weight_method="equal", read_only=True, verbose=False)
        args.update(options)
        return engine.run_futures_portfolio(self.cfg, "demo", **args)

    def test_mixed_sources_and_calendar(self) -> None:
        """Each of three days has one 10% gain on a half-weight position."""
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = self._run(attribution=True, verbose=True)
        self.main.assert_not_called()
        self.assertEqual(
            self.contracts.call_args_list,
            [mock.call("A", read_only=True), mock.call("B", read_only=True)],
        )
        self.assertEqual(
            result["contract_source"], {"A": "built", "B": "X0-fallback"}
        )
        self.assertIn("回退 X0", output.getvalue())
        self.assertIn("逐品种贡献归因", output.getvalue())
        self.assertIn("逐因子归因", output.getvalue())
        self.assertEqual(result["per_window"], [])
        dates = list(_DATES[2:6])
        for key in (
            "nav_df",
            "margin_series",
            "cost_series",
            "turnover_series",
        ):
            self.assertEqual(list(result[key].date), dates)
        # The first return has only one prior bar after the start filter.
        # A rolls on day 3, B has no bar on day 4 and catches up on day 5.
        np.testing.assert_allclose(
            result["nav_df"].nav, [1, 1.05, 1.05**2, 1.05**3], rtol=0, atol=_TOL
        )
        np.testing.assert_allclose(
            result["margin_series"].margin,
            [0, 0.15, 0.15, 0.15],
            rtol=0,
            atol=_TOL,
        )
        self.assertAlmostEqual(result["attribution"]["A"], 0.05, delta=_TOL)
        self.assertAlmostEqual(result["attribution"]["B"], 0.1, delta=_TOL)
        # B earns 5% on two of four days. Population volatility is 2.5%.
        self.assertAlmostEqual(
            result["attr_vol"]["B"], 0.025 * 252**0.5, delta=_TOL
        )
        self.assertAlmostEqual(
            result["factor_stats"]["example"]["total_return"],
            1.05**3 - 1,
            delta=_TOL,
        )
        self.assertEqual(result["factor_stats"]["carry"], {})

    def test_x0_roll_uses_dates_and_read_only_auxiliary(self) -> None:
        """An explicit X0 override uses an independent, sparse roll calendar."""
        self.cfg["futures"]["symbols"] = ["A0"]
        self.contracts.side_effect = [
            pd.DataFrame({"date": [_DATES[3]], "is_roll": [True]})
        ]
        result = self._run(contract="X0", read_only=False)
        self.main.assert_called_once_with("A", contract="X0", read_only=False)
        self.contracts.assert_called_once_with("A", read_only=True)
        self.assertEqual(result["contract_source"], {"A": "X0"})
        self.assertIsNone(result["factor_stats"])
        np.testing.assert_allclose(
            result["nav_df"].nav, [1, 1, 1.1, 1.1], rtol=0, atol=_TOL
        )

    def test_empty_x0_skips_auxiliary(self) -> None:
        """An empty primary series needs no roll flags or portfolio budget."""
        self.main.side_effect = [pd.DataFrame(), self.b]
        self.contracts.side_effect = [None]
        result = self._run(contract="X0")
        self.contracts.assert_called_once_with("B", read_only=True)
        self.assertEqual(result["contract_source"], {"A": "X0", "B": "X0"})
        self.assertEqual(result["weights_log"], {"B": [0, 1, 1]})

    def test_missing_factor_in_second_window(self) -> None:
        """A leg dropped mid-run cannot produce valid full-period statistics."""
        self.cfg["futures"] = {"symbols": ["A0"]}
        self.contracts.side_effect = [None]
        self.factory.side_effect = [
            (self.strategy, "Demo"),
            (self.strategy, "Demo"),
            (_Long(), "Demo"),
        ]
        with self.assertRaisesRegex(ValueError, "归因序列 example 含缺失"):
            self._run(train_days=2, test_days=2, attribution=True)

    def test_windows_restart_after_gap(self) -> None:
        """Do not settle the gap or reuse the stateful strategy."""
        self.cfg["futures"] = {"symbols": ["A0"]}
        self.main.return_value = pd.DataFrame(
            {
                "date": _DATES,
                "close": [100, 100, 100, 110, 99, 200, 200, 220, 198],
            }
        )
        self.contracts.side_effect = [pd.DataFrame()]
        self.factory.side_effect = lambda cfg: (_Once(), "Demo")
        result = self._run(train_days=2, test_days=3, step_days=4)
        self.assertEqual(result["weights_log"]["A"], [1, -1, 1, -1])
        self.assertEqual(
            list(result["nav_df"].date), list(_DATES[[3, 4, 7, 8]])
        )
        self.assertEqual(len(result["per_window"]), 2)
        for item in result["per_window"]:
            self.assertEqual(item["n_days"], 2)
            self.assertAlmostEqual(item["nav_final"], 1.21, delta=_TOL)
            self.assertAlmostEqual(item["bench_final"], 0.99, delta=_TOL)
        self.assertAlmostEqual(
            result["nav_df"].nav.iloc[-1], 1.21**2, delta=_TOL
        )

    def test_no_usable_symbol(self) -> None:
        """A failed feed and a series ending before start leave no portfolio."""
        self.contracts.side_effect = [
            fetcher.DataFetchError("unavailable"),
            self.b.iloc[:1],
        ]
        with self.assertLogs(engine.__name__, level="WARNING") as logs:
            with self.assertRaisesRegex(RuntimeError, "无可用期货数据"):
                self._run()
        self.assertIn("品种 A", logs.output[0])
        self.factory.assert_not_called()

    def test_only_active_symbols_share_capital(self) -> None:
        """An empty feed and an expired feed do not dilute the sole position."""
        self.cfg["futures"]["symbols"] = ["C", "B", "A"]
        self.contracts.side_effect = [
            pd.DataFrame(),
            self.b.iloc[:1],
            self.built,
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            result = self._run()
        self.assertEqual(
            result["contract_source"], {"B": "X0-fallback", "A": "built"}
        )
        self.assertEqual(result["weights_log"], {"A": [0, 1, 1, 1]})
        np.testing.assert_allclose(
            result["nav_df"].nav, [1, 1, 1.1, 1.1], rtol=0, atol=_TOL
        )

    def test_only_anchor(self) -> None:
        """Retain the short empty result when no return can be settled."""
        self.cfg["futures"]["start"] = _DATES[5]
        with contextlib.redirect_stdout(io.StringIO()):
            result = self._run()
        self.assertEqual(
            set(result), {"nav_df", "stats", "attribution", "weights_log"}
        )
        self.assertTrue(result["nav_df"].empty)
        self.assertEqual(result["stats"], {})
        self.assertEqual(result["attribution"], {})
        self.assertEqual(result["weights_log"], {})

    def _run_cli(self, directory: str) -> str:
        args = [
            "backtest",
            "--strategy",
            "demo",
            "--weight-method",
            "equal",
            "--out-dir",
            directory,
        ]
        with (
            mock.patch.object(sys, "argv", args),
            mock.patch.object(engine, "load_config", return_value=self.cfg),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            engine.main()
        return output.getvalue()

    def test_cli_without_settlement(self) -> None:
        """A single anchor produces a diagnostic and no report files."""
        self.cfg["futures"]["start"] = _DATES[5]
        with tempfile.TemporaryDirectory() as directory:
            self.assertIn("回测无结果", self._run_cli(directory))
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_cli_artifacts(self) -> None:
        """Read independent CSVs back from an isolated report directory."""
        with tempfile.TemporaryDirectory() as directory:
            self._run_cli(directory)
            expected = {
                "nav": [1, 1.05, 1.05**2, 1.05**3],
                "turnover": [0, 0.5, 0, 0],
                "cost": [0, 0, 0, 0],
                "margin": [0, 0.15, 0.15, 0.15],
            }
            for field, values in expected.items():
                path = (
                    Path(directory) / f"futures_walk_forward_demo_{field}.csv"
                )
                frame = pd.read_csv(path, parse_dates=["date"])
                self.assertEqual(list(frame.columns), ["date", field])
                self.assertEqual(list(frame.date), list(_DATES[2:6]))
                np.testing.assert_allclose(
                    frame[field], values, rtol=0, atol=_TOL
                )
