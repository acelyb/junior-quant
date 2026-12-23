"""Reconcile attribution regressions against manually specified returns."""

from contextlib import redirect_stdout
import copy
import io
import random
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from research import attribution
from tests import test_layered_valuation as layers

# Least squares and direct evaluation round in different orders.
_TOL = 1e-13


def _period() -> dict:
    """Two independent scores, with contributions of +3% and -4%."""
    return {
        "window": 0,
        "rebal_date": 0,
        "holdings": list("ABCDE"),
        "factor_scores": {
            "first": dict(zip("ABCDE", [1, 2, 3, 4, 5])),
            "second": dict(zip("ABCDE", [3, 1, 2, 1, 3])),
        },
        # Return = 0.005 + 0.01 * first - 0.02 * second.
        "period_ret": dict(
            zip("ABCDE", [-0.045, 0.005, -0.005, 0.025, -0.005])
        ),
    }


def _report(periods: list[dict]) -> tuple[dict, str]:
    """Pass synthetic scores and actual books through the public report."""
    tape: dict[str, list] = {
        "selection_scores": [],
        "rebalance_orders": [],
        "rebalance_executions": [],
        "daily_returns": [],
    }
    for day, period in enumerate(periods):
        weights = dict.fromkeys(period["holdings"], 1 / len(period["holdings"]))
        for name, scores in period["factor_scores"].items():
            tape["selection_scores"].append(
                {
                    "date": day,
                    "window": 0,
                    "factor": name,
                    "selected_scores": scores,
                }
            )
        tape["rebalance_orders"].append({"date": day + 1, "weights": weights})
        tape["rebalance_executions"].append(
            {
                "signal_date": day,
                "date": day + 1,
                "weights": weights,
            }
        )
        for symbol, change in period["period_ret"].items():
            tape["daily_returns"].append(
                {
                    "date": day + 1,
                    "symbol": symbol,
                    "ret": change,
                    "phase": "intraday",
                }
            )
    result = {"attribution_log": tape, "excess_annual": 0.0, "sharpe": 0.0}
    output = io.StringIO()
    with (
        mock.patch.object(attribution, "run_walk_forward", return_value=result),
        redirect_stdout(output),
    ):
        report = attribution.run_attribution(
            {"multifactor": {}}, "demo", read_only=True
        )
    return report, output.getvalue()


class StockRegressionTest(unittest.TestCase):
    """Verify coefficient units, joint filtering and skip diagnostics."""

    def test_one_factor_report_in_original_units(self) -> None:
        """A fitted 1% per point at three points explains 3%."""
        for scale in (1, 10):
            with self.subTest(scale=scale):
                period = _period()
                period["factor_scores"] = {
                    "first": dict(zip("ABCDE", range(scale, 6 * scale, scale)))
                }
                period["period_ret"] = dict(
                    zip("ABCDE", [0.01, 0.02, 0.03, 0.04, 0.05])
                )
                report, _ = _report([period])
                self.assertAlmostEqual(
                    report["summary"]["first"]["mean_contrib"], 0.03, delta=_TOL
                )

    def test_noisy_returns_and_different_factor_sets(self) -> None:
        """A residual orthogonal to both scores and the intercept cancels."""
        noisy = _period()
        # [1, -2, 0, 2, -1] percentage points sums to zero, as do
        # its dot products with each of the two score columns.
        noisy["period_ret"] = dict(
            zip("ABCDE", [-0.035, -0.015, -0.005, 0.045, -0.015])
        )
        single = _period()
        del single["factor_scores"]["second"]
        single["period_ret"] = dict(
            zip("ABCDE", [-0.01, -0.02, -0.03, -0.04, -0.05])
        )
        report, _ = _report([noisy, single])
        self.assertNotIn("skipped_periods", report)
        self.assertEqual(report["n_periods"], 2)
        first = report["summary"]["first"]
        self.assertEqual(first["n_periods"], 2)
        self.assertEqual(first["pos_rate"], 0.5)
        self.assertAlmostEqual(first["mean_contrib"], 0.0, delta=_TOL)
        self.assertAlmostEqual(first["std"], 0.03, delta=_TOL)
        second = report["summary"]["second"]
        self.assertEqual(second["n_periods"], 1)
        self.assertAlmostEqual(second["mean_contrib"], -0.04, delta=_TOL)

    def test_no_material_preserves_result_only(self) -> None:
        """An empty tape or a signal with no returns is not a failed fit."""
        empty = _period()
        empty["period_ret"] = {}
        for periods in ([], [empty]):
            report, _ = _report(periods)
            self.assertEqual(set(report), {"result"})

    def test_invalid_return_skips_stock_through_report(self) -> None:
        """An unusable return leg must not be treated as zero."""
        period = _period()
        period["period_ret"]["A"] = None
        report, _ = _report([period])
        self.assertEqual(report["skipped_periods"][0]["n_valid"], 4)

    def test_solver_failure_keeps_backtest_and_reports_reason(self) -> None:
        """A failed fit must not silently count as zero contribution."""
        with mock.patch.object(
            np.linalg, "lstsq", side_effect=np.linalg.LinAlgError
        ):
            report, output = _report([_period()])
        self.assertIn("result", report)
        self.assertNotIn("summary", report)
        self.assertEqual(report["skipped_periods"][0]["reason"], "回归求解失败")
        self.assertIn("回归求解失败", output)

    def test_constant_returns_have_no_positive_factor(self) -> None:
        """Only the intercept explains an identical gain on every stock."""
        period = _period()
        period["period_ret"] = dict.fromkeys("ABCDE", 0.02)
        report, _ = _report([period])
        for name in ("first", "second"):
            summary = report["summary"][name]
            self.assertEqual(summary["mean_contrib"], 0.0)
            self.assertEqual(summary["pos_rate"], 0.0)

    def test_nonfinite_solution_is_not_published(self) -> None:
        """A solver may return an unusable coefficient without raising."""
        solution = (np.array([0.0, np.inf, 1.0]), None, 3, None)
        with mock.patch.object(np.linalg, "lstsq", return_value=solution):
            report, _ = _report([_period()])
        self.assertNotIn("summary", report)
        self.assertEqual(
            report["skipped_periods"][0]["reason"], "回归贡献非有限"
        )

    def test_layer_diagnostics_and_unmodified_backtest(self) -> None:
        """Same-day layers can fail independently without changing fills."""
        result, _ = layers._run(
            {"A": [(100.0, 100.0), (100.0, 105.0)]},
            {"slow": {1: ["A"]}, "fast": {1: ["A"]}},
            commission=0.001,
        )
        before = copy.deepcopy(result)
        with (
            mock.patch.object(
                attribution, "run_walk_forward", return_value=result
            ),
            redirect_stdout(io.StringIO()),
        ):
            report = attribution.run_attribution(
                {"multifactor": {}}, "demo", read_only=True
            )
        self.assertIs(report["result"], result)
        self.assertEqual(result["attribution_log"], before["attribution_log"])
        self.assertEqual(result["total_cost"], before["total_cost"])
        skipped = report["skipped_periods"]
        self.assertCountEqual([s["layer"] for s in skipped], ["fast", "slow"])
        for item in skipped:
            self.assertEqual(item["n_valid"], 1)
            self.assertEqual(item["reason"], "样本不足")
            self.assertEqual(item["window"], 0)

    def test_score_unit_does_not_change_contribution(self) -> None:
        """A nonzero unit conversion changes only the fitted slope."""
        for scale in (1.0, 10.0, -2.0, 1e-200, 1e200):
            with self.subTest(scale=scale):
                p = _period()
                scores = p["factor_scores"]
                scores["first"] = {
                    k: v * scale for k, v in scores["first"].items()
                }
                result = attribution._regress_period(p)
                self.assertAlmostEqual(result["first"], 0.03, delta=_TOL)
                self.assertAlmostEqual(result["second"], -0.04, delta=_TOL)
                self.assertAlmostEqual(
                    sum(result.values()) + 0.005, -0.005, delta=_TOL
                )

    def test_excluded_stock_cannot_change_other_means(self) -> None:
        """A single incomplete field removes the entire row from both steps."""
        expected = attribution._regress_period(_period())
        for field in ("second", "return"):
            for value in (
                None,
                pd.NA,
                float("nan"),
                np.float32("nan"),
                float("inf"),
                float("-inf"),
            ):
                with self.subTest(field=field, value=value):
                    p = _period()
                    p["holdings"].append("F")
                    p["factor_scores"]["first"]["F"] = 1000.0
                    p["factor_scores"]["second"]["F"] = (
                        value if field == "second" else 1.0
                    )
                    p["period_ret"]["F"] = value if field == "return" else 0.5
                    self.assertEqual(attribution._regress_period(p), expected)

    def test_missing_key_is_not_zero_and_minimum_uses_complete_rows(
        self,
    ) -> None:
        """At least five complete observations and two more than factors."""
        p = _period()
        del p["factor_scores"]["first"]["A"]
        self.assertEqual(attribution._regress_period(p), {})
        p = _period()
        for name in ("third", "fourth"):
            p["factor_scores"][name] = dict.fromkeys(p["holdings"], 0.0)
        report, output = _report([p])
        self.assertNotIn("summary", report)
        self.assertNotIn("n_periods", report)
        self.assertEqual(report["skipped_periods"][0]["n_valid"], 5)
        self.assertEqual(report["skipped_periods"][0]["n_required"], 6)
        self.assertIn("样本不足", output)
        self.assertEqual(attribution._regress_period({**p, "holdings": []}), {})
        self.assertEqual(
            attribution._regress_period({**p, "factor_scores": {}}), {}
        )

    def test_rank_deficient_periods_are_reported_not_averaged(self) -> None:
        """An affine copy is also redundant when there is an intercept."""
        constant, duplicate, affine = _period(), _period(), _period()
        constant["factor_scores"]["second"] = dict.fromkeys("ABCDE", 7.0)
        duplicate["factor_scores"]["second"] = duplicate["factor_scores"][
            "first"
        ]
        affine["factor_scores"]["second"] = dict(zip("ABCDE", [1, 3, 5, 7, 9]))
        report, output = _report([constant, _period(), duplicate, affine])
        self.assertEqual(report["n_periods"], 1)
        self.assertEqual(
            [item["rebal_date"] for item in report["skipped_periods"]],
            [0, 2, 3],
        )
        self.assertIn("评分无变化", output)
        self.assertIn("线性相关", output)
        for name, expected in (("first", 0.03), ("second", -0.04)):
            summary = report["summary"][name]
            self.assertEqual(summary["n_periods"], 1)
            self.assertEqual(summary["pos_rate"], float(expected > 0))
            self.assertAlmostEqual(
                summary["mean_contrib"], expected, delta=_TOL
            )
            self.assertAlmostEqual(summary["sum_contrib"], expected, delta=_TOL)

    def test_seeded_regression_matches_known_affine_returns(self) -> None:
        """Randomize units, signs and row order, retaining a known intercept."""
        rng = random.Random(15041)
        for i in range(32):
            with self.subTest(case=i):
                names = list("ABCDEFGHIJKL")
                rng.shuffle(names)
                a, b = [rng.randint(-10, 10) / 1000 for _ in range(2)]
                x = [rng.randint(-12, 12) for _ in names]
                y = [rng.randint(-12, 12) for _ in names]
                returns = [
                    0.007 + a * u + b * v for u, v in zip(x, y, strict=True)
                ]
                scale = rng.choice([-0.1, 1.0, 1000.0])
                p = {
                    "holdings": names,
                    "period_ret": dict(zip(names, returns)),
                    "factor_scores": {
                        "x": dict(zip(names, [u * scale for u in x])),
                        "y": dict(zip(names, y)),
                    },
                }
                result = attribution._regress_period(p)
                self.assertAlmostEqual(
                    result["x"], a * sum(x) / len(x), delta=_TOL, msg=f"x{i}"
                )
                self.assertAlmostEqual(
                    result["y"], b * sum(y) / len(y), delta=_TOL, msg=f"y{i}"
                )
