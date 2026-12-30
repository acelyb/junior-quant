"""Reconcile a futures account from raw contracts through signals and sizing."""

import contextlib
import io
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from jq_framework.backtest import futures_walk_forward as engine
from jq_framework.config import loader
from jq_framework.data.fetchers import fetcher_futures as feeds
from jq_framework.signals import daily_runner
from scripts import futures_combination_signal as combination

_DATES = pd.bdate_range("2024-01-02", periods=13)
_STRATEGY = "dual_ma_example"
_RULES = {
    "RB": {"multiplier": 10, "margin_ratio": 10},
    "AU": {"multiplier": 10, "margin_ratio": 30},
}
# Returns compound in floating point. This absolute bound is in units of
# initial equity for NAV and in fractions of equity for rates and weights.
_TOL = 1e-13


def _contracts(scale: float = 2.0) -> dict[str, pd.DataFrame]:
    """RB rolls at index 4. Its two contracts overlap on the preceding day."""

    def contract(start: int, closes: list[float]) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "date": _DATES[start : start + len(closes)],
                "close": closes,
                "hold": 100,
            }
        )

    deferred = contract(
        3,
        [
            price * scale
            for price in (99, 108, 110, 110, 100, 90, 90, 99, 99, 99)
        ],
    )
    deferred.loc[0, "hold"] = 50
    return {
        "RB2401": contract(0, [100, 100, 110, 99]),
        "RB2405": deferred,
        "AU2406": contract(
            0, [100, 100, 90, 99, 90, 88, 88, 96, 88, 80, 80, 80, 80]
        ),
    }


class FuturesAccountTest(unittest.TestCase):
    """Exercise real contract selection, moving averages, risk and execution."""

    def setUp(self) -> None:
        """Replace only external contract listings, quotes and rules."""
        self.cfg = loader.load_config("configs/example.yaml")
        self.cfg["strategies"][_STRATEGY]["params"] = {"fast": 1, "slow": 2}
        self.cfg["futures"].update(
            symbols=["RB0", "AU0"],
            contract="built",
            nav=10_000,
            cost={"commission": 0.0007, "slippage": 0.0003},
            risk={
                "max_leverage": 2,
                "max_single_margin": 0.15,
                "capital_utilization": 0.20,
            },
        )
        self.frames = _contracts()
        self.end = len(_DATES)

        def codes(variety: str, **kwargs: object) -> list[str]:
            return [key for key in self.frames if key.startswith(variety)]

        def bars(code: str, *, read_only: bool) -> pd.DataFrame:
            self.assertTrue(read_only)
            frame = self.frames[code]
            return frame.loc[frame.date <= _DATES[self.end - 1]].copy()

        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        for name, callback in (
            ("_month_contract_codes", codes),
            ("get_futures_contract_daily", bars),
        ):
            stack.enter_context(
                mock.patch.object(feeds, name, side_effect=callback)
            )
        stack.enter_context(
            mock.patch.object(
                feeds,
                "get_futures_main_continuous",
                return_value=pd.DataFrame(),
            )
        )
        for module in (engine, daily_runner, combination):
            stack.enter_context(
                mock.patch.object(
                    module, "get_futures_rules", return_value=_RULES
                )
            )

    def _backtest(self, interval: int = 1) -> dict:
        return engine.run_futures_portfolio(
            self.cfg,
            _STRATEGY,
            weight_method="equal",
            train_days=2,
            test_days=6,
            step_days=5,
            rebalance_days=interval,
            read_only=True,
            verbose=False,
            attribution=True,
        )

    def _report(self, *options: str, method: str = "equal") -> str:
        args = ["report", "--strategy", _STRATEGY, "--weight-method", method]
        args.extend(options)
        output = io.StringIO()
        with (
            mock.patch.object(
                combination, "load_config", return_value=self.cfg
            ),
            mock.patch.object(sys, "argv", args),
            contextlib.redirect_stdout(output),
        ):
            combination.main()
        return output.getvalue()

    def test_daily_contract_price(self) -> None:
        """The same adjusted signal may correspond to different lot counts."""
        self.end = 5
        for scale, lots in [(2.0, 4), (0.5, 18), (1.0, 9)]:
            with self.subTest(scale=scale):
                self.frames = _contracts(scale)
                records = daily_runner.run_daily(self.cfg)
                rb = records[0]
                self.assertEqual(rb["direction"], "long")
                self.assertEqual(rb["price"], 108)
                self.assertEqual(rb["lots"], lots)
                self.assertEqual(rb["notional"], lots * 108 * scale * 10)
                self.assertEqual(rb["margin"], lots * 108 * scale)
                self.assertEqual(rb["main_contract"], "RB2405")
                self.assertEqual(rb["sizing_price"], 108 * scale)
                report = daily_runner.format_report(records)
                self.assertIn("RB2405", report)
                self.assertIn(f"换算价 {108 * scale:.2f}", report)

    def test_combination_contract_price(self) -> None:
        """Apply risk limits before rounding to whole lots at raw prices."""
        self.end = 5
        report = self._report()
        self.assertRegex(report, r"RB\s+多\s+\+80\.00%\s+3\s+6,480\s+648")
        self.assertRegex(report, r"AU\s+空\s+-40\.00%\s+4\s+3,600\s+1,080")
        self.assertIn("RB2405", report)
        self.assertIn("换算价 216.00", report)
        self.assertIn("信号价 108.00", report)
        self.assertIn("整手保证金: 1,728.00  占净值 17.28%", report)

    def test_account_ledger(self) -> None:
        """Reconcile every settlement against an independent two-window book."""
        # Signals use yesterday's close. With both contracts active, AU's
        # margin cap cuts its weight to 0.5, then the budget scales both by
        # 20/25. A lone RB is capped at 1.5 and a lone AU at 0.5.
        # Columns: RB weight, AU weight, traded fraction, RB and AU returns.
        # RB rolls on the second settlement. Only its own return is masked.
        ledger = np.array(
            [
                [0.8, -0.4, 1.2, -1 / 10, 1 / 10],
                [-0.8, 0.4, 2.4, 0, -9 / 99],
                [0.8, -0.4, 2.4, 2 / 108, -2 / 90],
                [0, 0, 1.2, 0, 0],
                [0, 0, 0, -10 / 110, 8 / 88],
                [-0.8, 0.4, 1.2, -1 / 10, -8 / 96],
                [0, -0.5, 1.7, 0, -8 / 88],
                [0, 0, 0.5, 1 / 10, 0],
                [1.5, 0, 1.5, 0, 0],
                [0, 0, 1.5, 0, 0],
            ]
        )
        rb, au, traded, rb_ret, au_ret = ledger.T
        fees = traded / 1000
        gross = 1 + rb * rb_ret + au * au_ret
        net = gross - gross * fees
        benchmark = 1 + rb_ret + au_ret
        nav: np.ndarray = np.cumprod(net)
        dates = list(_DATES[3:])
        result = self._backtest()
        self.assertEqual(
            result["contract_source"], {"RB": "built", "AU": "built"}
        )
        for var, weight, returns in (("RB", rb, rb_ret), ("AU", au, au_ret)):
            actual = result["weights_log"][var]
            np.testing.assert_array_equal(np.sign(actual), np.sign(weight))
            np.testing.assert_allclose(actual, weight, rtol=0, atol=_TOL)
            self.assertAlmostEqual(
                result["attribution"][var], weight @ returns, delta=_TOL
            )
        for key, column, expected in (
            ("nav_df", "nav", nav),
            ("turnover_series", "turnover", traded / 2),
            ("cost_series", "cost", fees),
            ("margin_series", "margin", abs(rb) / 10 + abs(au) * 0.3),
        ):
            frame = result[key]
            self.assertEqual(frame.date.tolist(), dates)
            np.testing.assert_allclose(
                frame[column], expected, rtol=0, atol=_TOL, err_msg=key
            )

        stats = result["stats"]
        self.assertEqual(stats["n_days"], len(dates))
        self.assertAlmostEqual(stats["total_return"], nav[-1] - 1, delta=_TOL)
        self.assertAlmostEqual(
            stats["bench_total"], benchmark.prod() - 1, delta=_TOL
        )
        # The low is the second settlement, measured from opening equity.
        self.assertAlmostEqual(stats["max_drawdown"], nav[1] - 1, delta=_TOL)
        self.assertEqual(len(result["per_window"]), 2)
        for start, window in zip((0, 5), result["per_window"]):
            segment = slice(start, start + 5)
            self.assertEqual(window["start"], dates[start])
            self.assertEqual(window["end"], dates[start + 4])
            self.assertEqual(window["n_days"], 5)
            self.assertAlmostEqual(
                window["nav_final"], net[segment].prod(), delta=_TOL
            )
            self.assertAlmostEqual(
                window["bench_final"], benchmark[segment].prod(), delta=_TOL
            )
            log = pd.DataFrame(window["factor_attr_log"])
            self.assertEqual(log.date.tolist(), dates[segment])
            np.testing.assert_allclose(
                log.nav, np.cumprod(net[segment]), rtol=0, atol=_TOL
            )

    def test_future_bars_and_roll_gap(self) -> None:
        """Neither future data nor a pure contract rescaling changes P&L."""
        self.end = 8
        first = self._backtest()
        self.end = len(_DATES)
        full = self._backtest()
        self.frames = _contracts(0.5)
        rescaled = self._backtest()
        for key in (
            "nav_df",
            "cost_series",
            "margin_series",
            "turnover_series",
        ):
            pd.testing.assert_frame_equal(
                first[key], full[key].iloc[:5], check_exact=True
            )
            pd.testing.assert_frame_equal(
                rescaled[key], full[key], check_exact=True
            )
        for var, weights in full["weights_log"].items():
            self.assertEqual(first["weights_log"][var], weights[:5])
            self.assertEqual(rescaled["weights_log"][var], weights)
        self.assertEqual(first["per_window"], full["per_window"][:1])
        self.assertEqual(rescaled["per_window"], full["per_window"])

    def test_hold_through_roll(self) -> None:
        """A roll alone changes neither exposure nor trading costs."""
        result = self._backtest(interval=2)
        self.assertEqual(result["weights_log"]["RB"][:2], [0.8, 0.8])
        self.assertEqual(result["weights_log"]["AU"][:2], [-0.4, -0.4])
        for column in ("cost", "turnover"):
            frame = result[f"{column}_series"]
            self.assertEqual(frame[column].iloc[1], 0)
        self.assertAlmostEqual(
            result["nav_df"].nav.iloc[1],
            (1 - 0.12) * (1 - 0.0012) * (1 + 0.4 * 9 / 99),
            delta=_TOL,
        )

    def test_drawdown_reset(self) -> None:
        """The first loss cuts the next target, not the next window's."""
        self.cfg["futures"]["risk"]["drawdown"] = {
            "enabled": True,
            "dd_entry": 0.1,
            "dd_scale": 0.5,
        }
        weights = self._backtest()["weights_log"]
        self.assertEqual(weights["RB"][:6], [0.8, -0.5, 0.5, 0, 0, -0.8])
        self.assertEqual(weights["AU"][:6], [-0.4, 0.5, -0.5, 0, 0, 0.4])

    def test_invalid_contract_quote(self) -> None:
        """Keep the signal but never substitute its adjusted price."""
        self.end = 5
        self.cfg["futures"]["symbols"] = ["RB0"]
        raw = feeds.build_contract_series("RB", read_only=True)
        for field, value in (
            ("close", np.nan),
            ("close", 0),
            ("close", -1),
            ("close", np.inf),
            ("close", None),
            ("main_contract", " "),
            ("main_contract", pd.NA),
        ):
            broken = raw.copy()
            broken.loc[broken.index[-1], field] = value
            with (
                self.subTest(field=field, value=value),
                mock.patch.object(
                    daily_runner, "build_contract_series", return_value=broken
                ),
            ):
                records = daily_runner.run_daily(self.cfg)
                rb = records[0]
                self.assertEqual(rb["direction"], "long")
                self.assertEqual(rb["price"], 108)
                self.assertNotIn("lots", rb)
                self.assertNotIn("sizing_price", rb)
                report = daily_runner.format_report(records)
                self.assertIn("无法换算手数", report)
                self.assertIn("可操作信号: 0 条", report)
                listing = self._report()
                self.assertIn("无法换算手数", listing)
                self.assertIn("清单不完整", listing)
                self.assertNotIn("整手保证金:", listing)

    def test_quote_matches_strategy(self) -> None:
        """An unrelated record or a later fetch must not override a quote."""
        self.end = 5
        records = daily_runner.run_daily(self.cfg)
        rb = records[0]
        records.extend(
            [
                dict(rb, strategy="other", sizing_price=1),
                dict(rb, market="stock", sizing_price=2),
                dict(rb, direction="hold", sizing_price=3),
            ]
        )
        with (
            mock.patch.object(combination, "run_daily", return_value=records),
            mock.patch.object(combination, "_load_daily") as fetch,
        ):
            report = self._report()
            fetch.assert_not_called()
        self.assertIn("RB2405 换算价 216.00", report)
        self.assertIn("6,480", report)

    def test_price_source_fallback(self) -> None:
        """X0 has no contract code and must keep its unadjusted close."""
        self.cfg["futures"]["symbols"] = ["RB0"]
        frame = self.frames["RB2401"]
        with (
            mock.patch.object(
                daily_runner, "build_contract_series", return_value=frame
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            rb = daily_runner.run_daily(self.cfg)[0]
            report = self._report()
        self.assertEqual(rb["contract"], "X0-fallback")
        self.assertNotIn("main_contract", rb)
        self.assertEqual(rb["price"], 99)
        self.assertEqual(rb["sizing_price"], 99)
        self.assertEqual(rb["lots"], 10)
        self.assertIn("X0-fallback 换算价 99.00", report)
        self.assertIn("含换月跳空", report)
        self.cfg["futures"]["contract"] = "X0"
        with (
            mock.patch.object(daily_runner, "load_symbol", return_value=frame),
            mock.patch.object(
                combination, "get_futures_main_continuous", return_value=frame
            ),
        ):
            original = daily_runner.run_daily(self.cfg)[0]
            direct = self._report()
        self.assertEqual(
            original,
            {
                k: v
                for k, v in rb.items()
                if k not in ("contract", "sizing_price")
            },
        )
        self.assertRegex(direct, r"RB\s+空\s+-150\.00%\s+15\s+14,850\s+1,485")
        self.assertNotIn("X0-fallback", direct)

    def test_short_and_small_budget(self) -> None:
        """A short uses a positive lot count, including a valid zero."""
        self.end = 8
        rb = daily_runner.run_daily(self.cfg)[0]
        self.assertEqual(rb["direction"], "short")
        self.assertEqual(rb["price"], 100)
        self.assertEqual(rb["sizing_price"], 200)
        self.assertEqual(rb["lots"], 5)
        self.cfg["futures"]["nav"] = 500
        rb = daily_runner.run_daily(self.cfg)[0]
        self.assertEqual(rb["lots"], 0)
        report = self._report()
        self.assertRegex(report, r"RB\s+空\s+-80\.00%\s+0\s+0\s+0")
        self.assertIn("整手保证金: 0.00", report)

    def test_unavailable_x0_price(self) -> None:
        """An unavailable X0 execution quote must not become a zero order."""
        self.cfg["futures"].update(contract="X0", symbols=["RB0"])
        invalid = pd.DataFrame({"close": [np.nan]})
        with (
            mock.patch.object(
                daily_runner, "load_symbol", return_value=self.frames["RB2401"]
            ),
            mock.patch.object(
                combination,
                "get_futures_main_continuous",
                side_effect=[
                    feeds.DataFetchError("missing execution quote"),
                    pd.DataFrame(),
                    invalid,
                ],
            ),
        ):
            for case in ("fetch error", "empty", "nonfinite"):
                with self.subTest(case=case):
                    report = self._report()
                    self.assertIn("无法换算手数", report)
                    self.assertIn("清单不完整", report)

    def test_empty_contract_frame(self) -> None:
        """Never reuse a previous symbol's quote when bars are absent."""
        self.end = 5
        raw = feeds.build_contract_series("RB", read_only=True)
        with mock.patch.object(
            daily_runner,
            "build_contract_series",
            side_effect=[raw, pd.DataFrame()],
        ):
            rb, au = daily_runner.run_daily(self.cfg)
        self.assertEqual(rb["main_contract"], "RB2405")
        self.assertEqual(au["direction"], "error")
        self.assertIn("无数据", au["note"])
        for key in ("main_contract", "sizing_price", "lots"):
            self.assertNotIn(key, au)

    def test_incomplete_quote_keeps_other_weights(self) -> None:
        """Preserve the healthy leg's budget and distinguish an absent price."""
        self.end = 5
        raw = feeds.build_contract_series("RB", read_only=True)
        au = feeds.build_contract_series("AU", read_only=True)
        with mock.patch.object(
            daily_runner,
            "build_contract_series",
            side_effect=[raw.drop(columns="close"), au],
        ):
            report = self._report()
        self.assertIn("原始收盘价无效", report)
        self.assertIn("清单不完整", report)
        self.assertRegex(report, r"AU\s+空\s+-40\.00%\s+4\s+3,600\s+1,080")

    def test_parity_weights_ignore_roll_gap(self) -> None:
        """Volatility uses continuous returns, even under a CLI NAV override."""
        self.end = 8
        # Inverse volatility gives RB 1.000877 before margin caps. With
        # AU capped at 0.5, RB gets 80.042% of 11,000, or about 8,805.
        for scale, lots in ((2.0, 4), (0.5, 17)):
            with self.subTest(scale=scale):
                self.frames = _contracts(scale)
                with mock.patch.object(
                    combination, "_load_daily", wraps=combination._load_daily
                ) as load:
                    report = self._report("--nav", "11000", method="vol_parity")
                    self.assertEqual(load.call_count, 2)
                self.assertIn("账户净值: 11,000", report)
                amount = int(lots * 100 * scale * 10)
                self.assertRegex(
                    report,
                    rf"RB\s+空\s+-80\.04%\s+{lots}\s+"
                    rf"{amount:,}\s+{amount // 10}",
                )
                vols = combination._realized_vols(self.cfg)
                returns = [0, 0.1, -0.1, 9 / 99, 2 / 108, 0, -10 / 110]
                expected = np.std(returns, ddof=1) * np.sqrt(252)
                self.assertAlmostEqual(vols["RB"], expected, delta=_TOL)

    def test_lot_budget_bounds(self) -> None:
        """Even extreme gaps must fit the budget with less than one lot left."""
        self.end = 5
        rng = np.random.default_rng(317)
        for scale, nav in zip(
            rng.choice([0.125, 0.25, 2, 4, 16], 12),
            rng.integers(500, 100_000, 12),
        ):
            with self.subTest(scale=scale, nav=nav):
                self.frames = _contracts(scale)
                self.cfg["futures"]["nav"] = int(nav)
                rb = daily_runner.run_daily(self.cfg)[0]
                per_lot = 108 * scale * 10
                spent = rb["lots"] * per_lot
                self.assertEqual(rb["notional"], spent)
                self.assertLessEqual(spent, nav)
                self.assertLess(nav, spent + per_lot)

    def test_missing_multiplier(self) -> None:
        """Missing specifications cannot be mistaken for a zero-lot order."""
        self.end = 5
        with mock.patch.dict(_RULES, {"RB": {"margin_ratio": 10}}):
            rb = daily_runner.run_daily(self.cfg)[0]
            self.assertNotIn("lots", rb)
            self.assertIn("乘数", rb["sizing_error"])
            self.assertIn("清单不完整", self._report())
            self.cfg["futures"]["default_multiplier"] = 10
            self.assertEqual(daily_runner.run_daily(self.cfg)[0]["lots"], 4)
            self.assertIn("6,480", self._report())
