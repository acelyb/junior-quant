"""Exercise missing inputs and failures at stock factor entry points."""

import unittest
from unittest import mock

import numpy as np
import pandas as pd

from jq_framework.backtest import portfolio_runner, walk_forward
from jq_framework.data.fetchers import snapshot
from jq_framework.factors import base, ic, ic_report
from jq_framework.signals import ml_model_store


class CloseFactor(base.FactorBase):
    """Use a known series so both calculation paths can be compared."""

    def calc(self, df: pd.DataFrame) -> float:
        """Return the last observed close."""
        return float(df["close"].iloc[-1])


class StockFactorTest(unittest.TestCase):
    """Distinguish failed calculations from a normal warmup."""

    def setUp(self) -> None:
        """Build ten aligned stocks with nonconstant forward returns."""
        self.factor = CloseFactor()
        self.prices = {
            str(i): pd.DataFrame(
                {
                    "date": pd.date_range("2025-01-01", periods=4),
                    "close": [10 + i, 11 + i, 12 + i, 13 + i],
                }
            )
            for i in range(10)
        }

    def test_calculation_error_survives_all_scalar_paths(self) -> None:
        """A failing calculation cannot silently remove a stock."""
        error = KeyError("missing field")
        with mock.patch.object(self.factor, "calc", side_effect=error):
            for operation in (
                lambda: self.factor.calc_cross_section(self.prices),
                lambda: ic.calc_factor_ic(self.prices, self.factor, horizon=1),
                lambda: ic.calc_composite_ic(
                    self.prices, [(self.factor, 1.0)], horizon=1
                ),
            ):
                with self.subTest(operation=operation):
                    with self.assertRaises(KeyError) as raised:
                        operation()
                    self.assertIs(raised.exception, error)

    def test_vectorized_error_does_not_switch_algorithms(self) -> None:
        """Both callers must propagate a required snapshot miss."""
        error = snapshot.StrictCacheMiss("missing series")
        with mock.patch.object(self.factor, "calc_series", side_effect=error):
            for operation in (
                lambda: walk_forward._build_series_caches(
                    self.prices, [(self.factor, 1.0)]
                ),
                lambda: ic.calc_factor_ic(self.prices, self.factor, horizon=1),
            ):
                with self.subTest(operation=operation):
                    with self.assertRaises(snapshot.StrictCacheMiss) as raised:
                        operation()
                    self.assertIs(raised.exception, error)

    def test_fallback_and_vector_agree_with_empty_stock(self) -> None:
        """Batch failures may leave empty frames with no columns."""
        expected = ic.calc_factor_ic(self.prices, self.factor, horizon=1)
        self.assertAlmostEqual(expected["ic"].iloc[0], -1.0)
        self.prices["empty"] = pd.DataFrame()
        with mock.patch.object(
            self.factor, "calc_series", side_effect=lambda df: df["close"]
        ):
            actual = ic.calc_factor_ic(self.prices, self.factor, horizon=1)
        pd.testing.assert_frame_equal(actual, expected)
        composite = ic.calc_composite_ic(
            self.prices, [(self.factor, 1.0)], horizon=1
        )
        pd.testing.assert_frame_equal(composite, expected)

    def test_warmup_is_missing_and_zero_is_valid(self) -> None:
        """Genuine unavailability still skips a symbol."""
        with mock.patch.object(
            self.factor, "calc", side_effect=[None, np.nan, 0.0]
        ):
            values = self.factor.calc_cross_section(
                dict(list(self.prices.items())[:3])
            )
        self.assertEqual(values.to_dict(), {"2": 0.0})

    def test_read_only_reaches_lazily_loaded_inputs(self) -> None:
        """Signal and backtest assembly must convey the same cache mode."""
        cfg = {
            "multifactor": {
                "universe": "sample",
                "benchmark": "sample",
                "ml_serving": {"universe": "service"},
                "walk_forward": {"weighting": "static"},
                "factors": {"close": {"module": "demo", "class": "Close"}},
                "backtest": {"start": "2025-01-01", "end": "2025-01-04"},
                "select": {"top_n": 1},
            }
        }
        with mock.patch.object(
            ml_model_store, "load_factor", return_value=self.factor
        ):
            assembled = ml_model_store.build_production_factors(
                cfg, ["0"], read_only=True
            )
        other = CloseFactor()
        with (
            mock.patch.object(walk_forward, "load_factor", return_value=other),
            mock.patch.object(
                walk_forward, "get_index_constituents", return_value=["0"]
            ),
            mock.patch.object(
                walk_forward, "describe_index_constituents", return_value={}
            ),
            mock.patch.object(
                walk_forward, "get_batch_daily", return_value=self.prices
            ),
            mock.patch.object(
                walk_forward,
                "RiskManager",
                side_effect=RuntimeError("stop after assembly"),
            ),
            self.assertRaisesRegex(RuntimeError, "stop after assembly"),
        ):
            walk_forward.run_walk_forward(
                cfg,
                universe="override",
                train_days=2,
                test_days=2,
                read_only=True,
                verbose=False,
            )
        self.assertTrue(assembled[0][0].read_only)
        self.assertTrue(other.read_only)
        self.assertEqual(assembled[0][0].input_universe, "service")
        self.assertEqual(other.input_universe, "override")
        self.assertEqual(cfg["multifactor"]["universe"], "sample")

    def test_ic_and_portfolio_use_the_selected_universe(self) -> None:
        """Use the override for both single and composite factors."""
        cfg = {
            "multifactor": {
                "universe": "default",
                "factors": {"close": {}},
                "backtest": {"start": "2025-01-01", "end": "2025-01-04"},
            }
        }
        for module, run in (
            (ic_report, ic_report.run_ic_analysis),
            (portfolio_runner, portfolio_runner.run_portfolio_backtest),
        ):
            factor = CloseFactor()
            with (
                self.subTest(module=module.__name__),
                mock.patch.object(
                    module, "get_index_constituents", return_value=["0"]
                ),
                mock.patch.object(
                    module, "get_batch_daily", return_value=self.prices
                ),
                mock.patch.object(module, "load_factor", return_value=factor),
            ):
                if module is ic_report:
                    with (
                        mock.patch.object(
                            module,
                            "calc_factor_ic",
                            return_value=pd.DataFrame(),
                        ) as single,
                        mock.patch.object(
                            module,
                            "calc_composite_ic",
                            return_value=pd.DataFrame(),
                        ) as combined,
                    ):
                        run(cfg, universe="chosen", verbose=False)
                    self.assertEqual(
                        single.call_args.args[1].input_universe, "chosen"
                    )
                    factor = combined.call_args.args[1][0][0]
                else:
                    factor.is_fundamental = True
                    with (
                        mock.patch.object(
                            module,
                            "build_fundamental_data",
                            side_effect=RuntimeError("stop after assembly"),
                        ),
                        self.assertRaisesRegex(RuntimeError, "stop after"),
                    ):
                        run(cfg, universe="chosen", verbose=False)
                self.assertEqual(factor.input_universe, "chosen")

    def test_industry_fit_error_propagates(self) -> None:
        """A failed neutralization cannot return an unadjusted factor."""
        with mock.patch.object(
            np.linalg, "lstsq", side_effect=np.linalg.LinAlgError
        ):
            with self.assertRaises(np.linalg.LinAlgError):
                base.neutralize_industry(
                    pd.Series({"a": 1.0, "b": 2.0}), {"a": "x", "b": "y"}
                )

    def test_ic_report_stops_before_scoring_missing_financials(self) -> None:
        """Failure to load a required input invalidates the whole report."""
        self.factor.is_fundamental = True
        cfg = {"multifactor": {"universe": "demo", "factors": {"close": {}}}}
        with (
            mock.patch.object(
                ic_report, "get_index_constituents", return_value=["A"]
            ),
            mock.patch.object(
                ic_report, "get_batch_daily", return_value=self.prices
            ),
            mock.patch.object(
                ic_report, "load_factor", return_value=self.factor
            ),
            mock.patch.object(
                ic_report,
                "build_fundamental_data",
                side_effect=snapshot.StrictCacheMiss("missing"),
            ),
            self.assertRaises(snapshot.StrictCacheMiss),
        ):
            ic_report.run_ic_analysis(cfg, horizon=1, verbose=False)
