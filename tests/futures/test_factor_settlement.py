"""Check futures factor NAV against independent daily settlement examples."""

from contextlib import ExitStack
from fractions import Fraction
import math
import random
import unittest
from unittest import mock

import pandas as pd

from jq_framework.backtest import futures_walk_forward as engine
from scripts import futures_factor_health as health
from tests.futures.test_rollover_pnl import _FixedStrategy

# Price ratios and a cash ledger round differently at each settlement.
_TOL = 1e-13


class FactorSettlementTest(unittest.TestCase):
    """Exercise both price sources through the public backtest and card."""

    def setUp(self) -> None:
        """Start with two training dates, a price anchor and three returns."""
        self.dates = pd.bdate_range("2025-02-03", periods=6)
        self.cfg: dict = {
            "futures": {
                "symbols": ["A0", "B0"],
                "factor_health": {"factors": ["tsmom", "inverse"]},
            },
            "strategies": {"triple_factor_cta": {}},
        }
        self.prices = {"A": [110.0, 121.0, 121.0], "B": [90.0, 99.0, 99.0]}
        self.rolls: dict[str, set[int]] = {}
        strat = _FixedStrategy()
        strat.factor_legs = {
            "tsmom": _FixedStrategy("long"),
            "inverse": _FixedStrategy("short"),
            "flat": _FixedStrategy("hold"),
        }
        stack = ExitStack()
        self.addCleanup(stack.close)
        for name, value in {
            "build_strategy": (strat, "Demo"),
            "get_futures_rules": {s: {"margin_ratio": 10} for s in self.prices},
        }.items():
            stack.enter_context(
                mock.patch.object(engine, name, return_value=value)
            )
        for name in ("get_futures_main_continuous", "build_contract_series"):
            stack.enter_context(
                mock.patch.object(engine, name, side_effect=self._frame)
            )

    def _frame(self, symbol: str, **kwargs: object) -> pd.DataFrame:
        """Use identical settlement paths with explicit roll dates."""
        prices = pd.Series([100.0] * 3 + self.prices[symbol])
        if kwargs.get("contract") == "X0":
            return pd.DataFrame(
                {"date": self.dates, "close": prices, "settle": prices}
            )
        return pd.DataFrame(
            {
                "date": self.dates,
                "close": prices,
                "settle": prices,
                "adj_close": prices,
                "adj_return": prices.pct_change().fillna(0.0),
                "is_roll": [
                    i in self.rolls.get(symbol, set()) for i in range(6)
                ],
            }
        )

    def _run(self, contract: str = "X0", record: bool = True) -> dict:
        """Run an equal-weight portfolio with one rebalance per test window."""
        return engine.run_futures_portfolio(
            self.cfg,
            "triple_factor_cta",
            contract=contract,
            weight_method="equal",
            train_days=2,
            test_days=4,
            rebalance_days=4,
            attribution=record,
            read_only=True,
            verbose=False,
        )

    def test_opposite_moves_cancel_before_next_day_compounds(self) -> None:
        """Equal gains and losses cancel, then both contracts rise 10%."""
        result = self._run()
        rows = result["per_window"][0]["factor_attr_log"]
        self.assertEqual([r["date"] for r in rows], self.dates[3:].tolist())
        for row, long_nav, short_nav in zip(
            rows, [1.0, 1.1, 1.1], [1.0, 0.9, 0.9], strict=True
        ):
            self.assertAlmostEqual(row["tsmom"], long_nav, delta=_TOL)
            self.assertAlmostEqual(row["inverse"], short_nav, delta=_TOL)
            self.assertEqual(row["flat"], 1.0)
        self.assertEqual(
            result["factor_stats"]["tsmom"]["total_return"],
            result["stats"]["total_return"],
        )

    def test_roll_does_not_create_a_factor_loss_or_gain(self) -> None:
        """A marked drop of 50% is excluded and the next 2% still counts."""
        self.cfg["futures"]["symbols"] = ["B0"]
        self.prices["B"] = [100.0, 50.0, 51.0]
        self.rolls = {"B": {4}}
        for contract in ("built", "X0"):
            with self.subTest(contract=contract):
                result = self._run(contract)
                rows = result["per_window"][0]["factor_attr_log"]
                self.assertEqual([row["tsmom"] for row in rows[:2]], [1.0, 1.0])
                self.assertAlmostEqual(rows[-1]["tsmom"], 1.02, delta=_TOL)
                self.assertAlmostEqual(rows[-1]["inverse"], 0.98, delta=_TOL)
                self.assertEqual(result["weights_log"]["B"], [1.0] * 3)
                self.assertAlmostEqual(
                    result["stats"]["bench_total"], 0.02, delta=_TOL
                )

    def test_only_rolling_leg_is_removed_from_card(self) -> None:
        """Retain half of A's gain with B excluded, then compound both."""
        self.rolls = {"B": {3}}
        for contract in ("built", "X0"):
            with self.subTest(contract=contract):
                card = health.health_card(
                    self.cfg, 2, 4, 4, contract, "equal", read_only=True
                ).set_index("factor")
                self.assertAlmostEqual(
                    card.at["tsmom", "oos_total"], 1.05 * 1.10 - 1, delta=_TOL
                )
                self.assertAlmostEqual(
                    card.at["inverse", "oos_total"], 0.95 * 0.90 - 1, delta=_TOL
                )
                returns = pd.Series([0.05, 0.10, 0.0])
                sharpe = (returns.mean() * 252 - 0.02) / (
                    returns.std() * math.sqrt(252)
                )
                self.assertAlmostEqual(
                    card.at["tsmom", "oos_sharpe"], sharpe, delta=1e-12
                )

    def test_attribution_switch_preserves_the_traded_portfolio(self) -> None:
        """Switching diagnostics on must not affect trades or account NAV."""
        self.rolls = {"B": {3}}
        self.cfg["futures"]["cost"] = {"commission": 0.001}
        on = self._run()
        off = self._run(record=False)
        self.assertIsNone(off["factor_stats"])
        self.assertEqual(off["per_window"][0]["factor_attr_log"], [])
        for key in (
            "nav_df",
            "turnover_series",
            "cost_series",
            "margin_series",
        ):
            pd.testing.assert_frame_equal(on[key], off[key], check_exact=True)
        for key in ("stats", "weights_log", "attribution", "attr_vol"):
            self.assertEqual(on[key], off[key])
        self.assertAlmostEqual(
            on["stats"]["total_return"], 1.05 * 1.10 * 0.999 - 1, delta=_TOL
        )
        self.assertAlmostEqual(
            on["factor_stats"]["tsmom"]["total_return"],
            1.05 * 1.10 - 1,
            delta=_TOL,
        )

    def test_seeded_volatility_weights_match_a_cash_ledger(self) -> None:
        """Check 4:2:1 weights with missing data and staggered rolls."""
        rng = random.Random(13037)
        dates = pd.bdate_range("2025-03-03", periods=42)
        vol = {"A": 0.10, "B": 0.20, "C": 0.40}
        data = {
            name: pd.DataFrame({"date": dates, "close": 100.0}) for name in vol
        }
        points = {name: [rng.randint(-500, 500) for _ in dates] for name in vol}
        roi = {
            name: pd.Series(values, index=dates) / 10000
            for name, values in points.items()
        }
        roi["C"] = roi["C"].drop(dates[5])
        roi["B"].iloc[7] = float("nan")
        roi["A"].iloc[9] = float("inf")
        strategy = _FixedStrategy()
        strategy.factor_legs = {
            "buy": _FixedStrategy(),
            "sell": _FixedStrategy("short"),
        }
        result = engine._run_date_loop(
            data=data,
            roi=roi,
            vol={
                name: pd.Series(value, index=dates)
                for name, value in vol.items()
            },
            dates=dates[1:].tolist(),
            strat=strategy,
            class_name="Demo",
            need_carry=False,
            carry_map={},
            margin_ratios=dict.fromkeys(vol, 0.1),
            risk_cfg={},
            commission=0.0,
            slippage=0.0,
            weight_method="vol_parity",
            rebalance_days=3,
            attribution=True,
            n_vars=3,
            roll_masks={
                "A": pd.Series(True, index=dates[::4]),
                "B": pd.Series(True, index=dates[::6]),
                "C": None,
            },
        )
        rows = result["factor_attr_log"]
        self.assertEqual([r["date"] for r in rows], dates[2:].tolist())
        for name, sign in (("buy", 1), ("sell", -1)):
            capital = Fraction(100)
            for i, row in enumerate(rows, start=2):
                a = 0 if i % 4 == 0 or i == 9 else points["A"][i]
                b = 0 if i % 6 == 0 or i == 7 else points["B"][i]
                c = 0 if i == 5 else points["C"][i]
                unit = capital / 7
                capital += (
                    sign * (4 * unit * a + 2 * unit * b + unit * c) / 10000
                )
                self.assertAlmostEqual(
                    row[name],
                    float(capital / 100),
                    delta=_TOL,
                    msg=str(row["date"]),
                )
