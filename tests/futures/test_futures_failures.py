"""Exercise the futures engine's input and strategy error boundaries."""

import contextlib
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import pandas as pd

from jq_framework.backtest import futures_walk_forward as engine
from jq_framework.data.fetchers import fetcher, snapshot
from scripts import futures_factor_health as health


class FuturesFailureTest(unittest.TestCase):
    """Separate missing inputs from an intentional neutral signal."""

    def setUp(self) -> None:
        """Use a small, fully offline portfolio."""
        self.cfg: dict = {
            "futures": {"symbols": ["A0"]},
            "strategies": {"demo": {}},
        }
        frame = pd.DataFrame(
            {
                "date": pd.date_range("2024-01-01", periods=12),
                "close": range(100, 112),
                "settle": range(100, 112),
            }
        )
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.strategy = mock.Mock(spec=["on_bar", "factor_legs"])
        self.strategy.factor_legs = {}
        self.strategy.on_bar.return_value = SimpleNamespace(direction="hold")
        self.sources = {}
        for name, value in (
            ("get_futures_main_continuous", frame),
            ("build_contract_series", pd.DataFrame()),
            ("get_roll_yield_series", pd.DataFrame()),
            ("get_futures_rules", {}),
            ("build_strategy", (self.strategy, "CarryStrategy")),
        ):
            self.sources[name] = stack.enter_context(
                mock.patch.object(engine, name, return_value=value)
            )

    def _run(self, contract: str = "X0", read_only: bool = True) -> dict:
        return engine.run_futures_portfolio(
            self.cfg,
            "demo",
            contract=contract,
            read_only=read_only,
            weight_method="equal",
            attribution=True,
            verbose=False,
        )

    def test_required_snapshot_misses_propagate(self) -> None:
        """A required cache miss retains its original type and identity."""
        for name, contract in (
            ("get_futures_main_continuous", "X0"),
            ("build_contract_series", "built"),
            ("get_roll_yield_series", "X0"),
        ):
            with self.subTest(source=name):
                error = snapshot.StrictCacheMiss(name)
                self.sources[name].side_effect = error
                try:
                    with self.assertRaises(snapshot.StrictCacheMiss) as caught:
                        self._run(contract)
                    self.assertIs(caught.exception, error)
                finally:
                    self.sources[name].side_effect = None

    def test_strategy_error_is_not_a_hold(self) -> None:
        """A broken strategy must not produce a flat portfolio."""
        self.strategy.on_bar.side_effect = ValueError("invalid bar")
        with self.assertRaisesRegex(ValueError, "invalid bar"):
            self._run()

    def test_leg_error_is_not_zero_contribution(self) -> None:
        """A failed attribution must not reset the other legs."""
        leg = mock.Mock()
        leg.on_bar.side_effect = RuntimeError("broken leg")
        self.strategy.factor_legs = {"example": leg}
        with self.assertRaisesRegex(RuntimeError, "broken leg"):
            self._run()

    def test_partial_attribution_preserves_available_stats(self) -> None:
        """A missing optional leg cannot erase another leg's summary."""
        self.strategy.factor_legs = {"tsmom": self.strategy}
        result = self._run()
        self.assertEqual(result["per_window"], [])
        stats = result["factor_stats"]
        self.assertIn("total_return", stats["tsmom"])
        self.assertEqual(stats["carry"], {})
        self.assertEqual(stats["reversal"], {})

    def test_attribution_statistics_failure_propagates(self) -> None:
        """Report invalid statistics instead of discarding all summaries."""
        self.strategy.factor_legs = {"tsmom": self.strategy}
        with mock.patch.object(engine, "_stats", wraps=engine._stats) as stats:
            stats.side_effect = [mock.DEFAULT, ValueError("broken stats")]
            with self.assertRaisesRegex(ValueError, "broken stats"):
                self._run()

    def test_primary_provider_failure_skips_only_failed_symbol(self) -> None:
        """A provider failure leaves other symbols available with a warning."""
        self.cfg["futures"] = {"symbols": ["A0", "B0"]}
        source = self.sources["get_futures_main_continuous"]
        source.side_effect = [
            fetcher.DataFetchError("secret"),
            source.return_value,
        ]
        with self.assertLogs(engine.__name__, level="WARNING") as logs:
            result = self._run(read_only=False)
        self.assertEqual(set(result["weights_log"]), {"B"})
        self.assertIn("品种 A", " ".join(logs.output))
        self.assertNotIn("secret", " ".join(logs.output))

    def test_optional_mask_warns_and_continues(self) -> None:
        """The X0 series can still be used without an auxiliary roll mask."""
        self.sources[
            "build_contract_series"
        ].side_effect = snapshot.StrictCacheMiss("optional")
        with self.assertLogs(engine.__name__, level="WARNING") as logs:
            result = self._run()
        self.assertIn("换月", " ".join(logs.output))
        self.assertFalse(result["nav_df"].empty)

    def test_optional_step_uses_test_length_only_when_omitted(self) -> None:
        """A two-length request yields adjacent complete test periods."""

        def run(**options: int) -> dict:
            return engine.run_futures_portfolio(
                self.cfg,
                "demo",
                train_days=4,
                read_only=True,
                weight_method="equal",
                attribution=True,
                verbose=False,
                **options,
            )

        self.strategy.factor_legs = {"tsmom": self.strategy}
        self.strategy.on_bar.return_value = SimpleNamespace(direction="long")
        implicit = run(test_days=4)
        explicit = run(test_days=4, step_days=4)
        self.assertEqual(len(implicit["per_window"]), 2)
        pd.testing.assert_frame_equal(
            implicit["nav_df"], explicit["nav_df"], check_exact=True
        )
        self.assertEqual(implicit["per_window"], explicit["per_window"])
        with self.assertRaisesRegex(RuntimeError, "分窗切片为空"):
            run(test_days=9)

    def test_overlapping_windows_share_only_a_price_anchor(self) -> None:
        """Reconcile each stream with seven distinct close-to-close moves."""
        self.strategy.factor_legs = {"tsmom": self.strategy}
        self.strategy.on_bar.return_value = SimpleNamespace(direction="long")
        dates = pd.date_range("2024-01-06", periods=7).tolist()
        for step, lengths in ((1, [1, 1, 1, 1, 3]), (2, [2, 2, 3])):
            with self.subTest(step=step):
                result = engine.run_futures_portfolio(
                    self.cfg,
                    "demo",
                    train_days=4,
                    test_days=4,
                    step_days=step,
                    read_only=True,
                    weight_method="equal",
                    attribution=True,
                    verbose=False,
                )
                windows = result["per_window"]
                self.assertEqual([w["n_days"] for w in windows], lengths)
                for key in (
                    "nav_df",
                    "turnover_series",
                    "cost_series",
                    "margin_series",
                ):
                    self.assertEqual(result[key]["date"].tolist(), dates)
                self.assertEqual(result["weights_log"]["A"], [1.0] * 7)
                legs = [row for w in windows for row in w["factor_attr_log"]]
                self.assertEqual([row["date"] for row in legs], dates)
                for i, nav in enumerate(result["nav_df"]["nav"], start=105):
                    self.assertAlmostEqual(nav, i / 104, delta=1e-13)
                for stats in (result["stats"], result["factor_stats"]["tsmom"]):
                    self.assertEqual(stats["n_days"], 7)
                    self.assertAlmostEqual(
                        stats["total_return"], 7 / 104, delta=1e-13
                    )
                    self.assertAlmostEqual(
                        stats["bench_total"], 7 / 104, delta=1e-13
                    )

    def test_overlap_charges_one_entry_per_independent_window(self) -> None:
        """A new account pays commission only on its first return date."""
        self.cfg["futures"]["cost"] = {"commission": 0.01}
        self.strategy.on_bar.return_value = SimpleNamespace(direction="long")
        result = engine.run_futures_portfolio(
            self.cfg,
            "demo",
            train_days=4,
            test_days=4,
            step_days=2,
            read_only=True,
            weight_method="equal",
            verbose=False,
        )
        self.assertEqual(
            result["cost_series"]["cost"].tolist(),
            [0.01, 0, 0.01, 0, 0.01, 0, 0],
        )
        self.assertAlmostEqual(
            result["stats"]["total_return"],
            111 / 104 * 0.99**3 - 1,
            delta=1e-13,
        )

    def test_window_returns_chain_without_changing_local_values(self) -> None:
        """Each factor compounds its own window returns independently."""
        self.strategy.on_bar.return_value = SimpleNamespace(direction="long")
        short_leg = mock.Mock()
        short_leg.on_bar.return_value = SimpleNamespace(direction="short")
        self.strategy.factor_legs = {"tsmom": self.strategy, "carry": short_leg}
        source = self.sources["get_futures_main_continuous"]
        prices = [100 * 1.01**i for i in range(60)]
        source.return_value = pd.DataFrame(
            {
                "date": pd.date_range("2024-01-01", periods=60),
                "close": prices,
                "settle": prices,
            }
        )
        result = engine.run_futures_portfolio(
            self.cfg,
            "demo",
            read_only=True,
            weight_method="equal",
            attribution=True,
            train_days=20,
            test_days=10,
            step_days=10,
            verbose=False,
        )
        windows = result["per_window"]
        self.assertEqual(len(windows), 4)
        for window in windows:
            last = window["factor_attr_log"][-1]
            self.assertAlmostEqual(last["tsmom"], 1.01**9)
            self.assertAlmostEqual(last["carry"], 0.99**9)
            self.assertAlmostEqual(window["bench_final"], 1.01**9)
        for name, daily in (("tsmom", 1.01), ("carry", 0.99)):
            stats = result["factor_stats"][name]
            self.assertAlmostEqual(stats["total_return"], daily**36 - 1)
        self.assertEqual(result["factor_stats"]["tsmom"]["max_drawdown"], 0)
        del self.strategy.factor_legs["carry"]
        single = engine.run_futures_portfolio(
            self.cfg,
            "demo",
            read_only=True,
            weight_method="equal",
            attribution=True,
            train_days=20,
            test_days=10,
            step_days=10,
            verbose=False,
        )
        self.assertEqual(single["factor_stats"]["carry"], {})
        self.assertEqual(
            single["factor_stats"]["tsmom"], result["factor_stats"]["tsmom"]
        )

    def _compare_card(
        self, prices: list[float], step: int = 10
    ) -> pd.DataFrame:
        """Run both public entry points with identical offline inputs."""
        self.cfg["strategies"]["triple_factor_cta"] = {}
        self.cfg["futures"]["factor_health"] = {
            "factors": ["tsmom", "custom", "absent"]
        }
        self.strategy.on_bar.return_value = SimpleNamespace(direction="long")
        short = mock.Mock()
        short.on_bar.return_value = SimpleNamespace(direction="short")
        self.strategy.factor_legs = {"tsmom": self.strategy, "custom": short}
        self.sources["get_futures_main_continuous"].return_value = pd.DataFrame(
            {
                "date": pd.date_range("2024-01-01", periods=len(prices)),
                "close": prices,
                "settle": prices,
            }
        )
        result = engine.run_futures_portfolio(
            self.cfg,
            "triple_factor_cta",
            contract="X0",
            weight_method="equal",
            attribution=True,
            train_days=20,
            test_days=10,
            step_days=step,
            read_only=True,
            verbose=False,
        )
        card = health.health_card(
            self.cfg, 20, 10, step, "X0", "equal", read_only=True
        ).set_index("factor")
        self.assertEqual(set(card.index), {"tsmom", "custom"})
        for name in ("tsmom", "custom"):
            stats = result["factor_stats"][name]
            self.assertEqual(
                card.at[name, "windows"], len(result["per_window"])
            )
            self.assertAlmostEqual(
                card.at[name, "oos_total"], stats["total_return"]
            )
            self.assertAlmostEqual(card.at[name, "oos_sharpe"], stats["sharpe"])
        return card

    def test_card_counts_overlapping_returns_once(self) -> None:
        """Three overlapping ten-day windows span 19 return dates."""
        card = self._compare_card([100 * 1.01**i for i in range(40)], step=5)
        self.assertEqual(card.at["tsmom", "windows"], 3)
        self.assertAlmostEqual(
            card.at["tsmom", "oos_total"], 1.01**19 - 1, delta=1e-13
        )

    def test_card_compounds_all_windows_before_loss_cutoff(self) -> None:
        """Four moderate losses can jointly cross the existing loss cutoff."""
        card = self._compare_card([100 * 1.01**i for i in range(60)])
        self.assertEqual(card.at["tsmom", "windows"], 4)
        self.assertAlmostEqual(card.at["tsmom", "oos_total"], 1.01**36 - 1)
        self.assertAlmostEqual(card.at["custom", "oos_total"], 0.99**36 - 1)
        self.assertEqual(card.at["custom", "decision"], "drop")
        self.assertTrue(pd.isna(card.at["custom", "l1o_delta"]))

    def test_card_counts_first_close_and_matches_sharpe(self) -> None:
        """A single window includes its first return and the risk-free rate."""
        prices = [100 + 0.5 * i + i % 3 for i in range(30)]
        card = self._compare_card(prices)
        self.assertEqual(card.at["tsmom", "windows"], 1)
        returns = pd.Series(prices).pct_change().iloc[-9:]
        expected = (returns.mean() * 252 - 0.02) / (returns.std() * 252**0.5)
        self.assertAlmostEqual(card.at["tsmom", "oos_sharpe"], expected)
        self.assertAlmostEqual(
            card.at["tsmom", "oos_total"], prices[-1] / prices[-10] - 1
        )

    def test_card_all_dropped_still_writes_and_prints_report(self) -> None:
        """Even an empty surviving pool needs the diagnostic columns."""
        self.cfg["strategies"]["triple_factor_cta"] = {}
        self.cfg["futures"]["factor_health"] = {"factors": ["custom"]}
        self.strategy.on_bar.return_value = SimpleNamespace(direction="short")
        self.strategy.factor_legs = {"custom": self.strategy}
        prices = [100 * 1.02**i for i in range(60)]
        self.sources["get_futures_main_continuous"].return_value = pd.DataFrame(
            {
                "date": pd.date_range("2024-01-01", periods=60),
                "close": prices,
                "settle": prices,
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "health.csv"
            args = [
                "health",
                "--read-only",
                "--weight-method",
                "equal",
                "--train-days",
                "20",
                "--test-days",
                "10",
                "--step-days",
                "10",
                "--out",
                str(path),
            ]
            with (
                mock.patch.object(health, "load_config", return_value=self.cfg),
                mock.patch.object(sys, "argv", args),
                contextlib.redirect_stdout(io.StringIO()) as output,
            ):
                health.main()
            report = pd.read_csv(path)
            self.assertIn(str(path), output.getvalue())
            self.assertEqual(report.at[0, "decision"], "drop")
            self.assertTrue(pd.isna(report.at[0, "resid_ann"]))
            self.assertTrue(pd.isna(report.at[0, "l1o_delta"]))

    def test_invalid_rule_only_affects_its_symbol(self) -> None:
        """Bad cached ratios must not replace valid rules on other symbols."""
        self.cfg["futures"] = {"symbols": ["A0", "B0"], "margin": 0.25}
        self.strategy.on_bar.return_value = SimpleNamespace(direction="long")
        for ratio in (
            None,
            pd.NA,
            "invalid",
            True,
            0,
            -1,
            float("nan"),
            float("inf"),
        ):
            with self.subTest(ratio=ratio):
                self.sources["get_futures_rules"].return_value = {
                    "A": {"margin_ratio": ratio},
                    "B": {"margin_ratio": 12.0},
                }
                with self.assertLogs(engine.__name__, level="WARNING") as logs:
                    result = self._run()
                self.assertIn("品种 A ", " ".join(logs.output))
                self.assertAlmostEqual(
                    result["margin_series"]["margin"].iloc[-1],
                    (0.25 + 0.12) / 2,
                )

    def test_missing_rules_use_configured_margin(self) -> None:
        """Missing optional rules cannot prevent a cache-only replay."""
        self.cfg["futures"] = {"symbols": ["A0"], "margin": 0.25}
        self.strategy.on_bar.return_value = SimpleNamespace(direction="long")
        for error in (
            snapshot.StrictCacheMiss("missing"),
            fetcher.DataFetchError("secret"),
        ):
            with self.subTest(error=type(error).__name__):
                self.sources["get_futures_rules"].side_effect = error
                with self.assertLogs(engine.__name__, level="WARNING") as logs:
                    result = self._run()
                self.assertIn("保证金", " ".join(logs.output))
                self.assertNotIn("secret", " ".join(logs.output))
                self.assertAlmostEqual(
                    result["margin_series"]["margin"].iloc[-1], 0.25
                )

    def test_failed_carry_is_not_a_sourceless_symbol(self) -> None:
        """A failed refresh must not quietly disable a required input."""
        error = fetcher.DataFetchError("carry failed")
        self.sources["get_roll_yield_series"].side_effect = error
        with self.assertRaises(fetcher.DataFetchError) as caught:
            self._run(read_only=False)
        self.assertIs(caught.exception, error)
