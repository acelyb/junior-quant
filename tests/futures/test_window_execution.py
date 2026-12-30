"""Check daily strategy calls and settlement across sparse rebalance dates."""

import unittest
from unittest import mock

import numpy as np
import pandas as pd

from jq_framework.backtest import futures_walk_forward as engine
from jq_framework.strategies import base

_DATES = pd.bdate_range("2025-01-06", periods=5)
# The independent cash ledger groups products differently from the engine.
_TOL = 1e-13


class _Leg(base.StrategyBase):
    """Alternate daily direction, including days with no portfolio trades."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[str, int]] = []

    def set_active_var(self, name: str) -> None:
        self.name_today = name

    def on_bar(self, bars: pd.DataFrame) -> base.Signal:
        self.calls.append((self.name_today, len(bars)))
        return base.Signal("long" if len(bars) % 2 == 0 else "short")


class _Strategy(_Leg):
    """Record the history supplied to every strategy callback."""

    def __init__(self) -> None:
        super().__init__()
        self.factor_legs = {"leg": _Leg()}
        self.histories: list[tuple[int, int]] = []
        self.carry_dates: list[list[pd.Timestamp]] = []

    def set_universe(self, history: dict[str, pd.DataFrame]) -> None:
        self.histories.append((len(history["A"]), len(history["B"])))

    def inject_carry(self, carry: pd.DataFrame) -> None:
        self.carry_dates.append([] if carry.empty else list(carry.date))

    def on_bar(self, bars: pd.DataFrame) -> base.Signal:
        self.calls.append((self.name_today, len(bars)))
        return base.Signal("long" if len(bars) == 2 else "short")


def _replay(strategy: _Strategy, **overrides: object) -> dict:
    """Run three settlements with two initial prices and one roll."""
    params: dict = {
        "data": {name: pd.DataFrame({"date": _DATES}) for name in "AB"},
        "dates": list(_DATES[1:]),
        "strat": strategy,
        "class_name": "Example",
        "need_carry": True,
        "carry_map": {"A": pd.DataFrame({"date": _DATES[2:]})},
        "roi": {
            "A": pd.Series([0.1, 0.5, -0.2], index=_DATES[2:]),
            "B": pd.Series([0.1, 0.2, np.nan], index=_DATES[2:]),
        },
        "roll_masks": {"A": pd.Series([True], index=_DATES[3:4])},
        "vol": {
            "A": pd.Series([0.1, 0.4, 0.2], index=_DATES[1:4]),
            "B": pd.Series([0.3, 0.1, 0.2], index=_DATES[1:4]),
        },
        "margin_ratios": {"A": 0.2, "B": 0.1},
        "risk_cfg": {
            "max_single_margin": 0.1,
            "vol_target": {"enabled": True, "nav_source": "gross"},
        },
        "commission": 0.001,
        "slippage": 0.0,
        "weight_method": "vol_parity",
        "rebalance_days": 2,
        "attribution": True,
        "n_vars": 2,
    }
    params.update(overrides)
    return engine._run_date_loop(**params)


class WindowExecutionTest(unittest.TestCase):
    """Check timing, factor budgets and the two risk inputs separately."""

    def test_daily_callbacks(self) -> None:
        """Only the traded weights freeze between rebalances."""
        strategy = _Strategy()
        result = _replay(strategy)
        self.assertEqual(strategy.histories, [(2, 2), (3, 3), (4, 4)])
        calls = [(name, n) for n in (2, 3, 4) for name in "AB"]
        self.assertEqual(strategy.calls, calls)
        self.assertEqual(strategy.factor_legs["leg"].calls, calls)
        self.assertEqual(
            strategy.carry_dates,
            [[], [], [_DATES[2]], [], list(_DATES[2:4]), []],
        )
        # Inverse volatility gives 3:1, then 1:1. A is clipped to 50%
        # only in the trading account. The leg turns short on the roll.
        rows = result["factor_attr_log"]
        self.assertEqual([row["date"] for row in rows], list(_DATES[2:]))
        np.testing.assert_allclose(
            [row["leg"] for row in rows],
            [1.1, 1.1 * 0.95, 1.1 * 0.95 * 0.9],
            rtol=0,
            atol=_TOL,
        )
        self.assertEqual(result["weights_log"]["A"], [0.5, 0.5, -0.5])
        self.assertEqual(result["weights_log"]["B"], [0.25, 0.25, -0.5])
        self.assertEqual(result["turnover_series"][1]["turnover"], 0)
        self.assertEqual(result["cost_series"][1]["cost"], 0)
        self.assertAlmostEqual(
            result["nav_final"],
            1.075 * 0.99925 * 1.05 * 1.1 * 0.99825,
            delta=_TOL,
        )

    def test_gross_and_actual_risk_inputs(self) -> None:
        """Observe pre-trade inputs while running the real risk manager."""
        manager = engine.FuturesRiskManager
        with mock.patch.object(
            manager, "apply", autospec=True, side_effect=manager.apply
        ) as apply:
            _replay(_Strategy())
        self.assertEqual(apply.call_count, 2)
        first, second = apply.call_args_list
        self.assertEqual(first.kwargs, {"nav_t": 1.0, "gross_nav_t": 1.0})
        self.assertAlmostEqual(
            second.kwargs["nav_t"], 1.075 * 0.99925 * 1.05, delta=_TOL
        )
        self.assertAlmostEqual(
            second.kwargs["gross_nav_t"], 1.1 * 1.05, delta=_TOL
        )

    def test_actual_mode_skips_gross_account(self) -> None:
        """The default risk input is net of fees even after a skipped trade."""
        manager = engine.FuturesRiskManager
        with mock.patch.object(
            manager, "apply", autospec=True, side_effect=manager.apply
        ) as apply:
            _replay(_Strategy(), risk_cfg={"vol_target": {"enabled": True}})
        first, second = apply.call_args_list
        self.assertIsNone(first.kwargs["gross_nav_t"])
        self.assertIsNone(second.kwargs["gross_nav_t"])
        self.assertAlmostEqual(
            second.kwargs["nav_t"], 1.1 * 0.999 * 1.05, delta=_TOL
        )

    def test_sector_cap_does_not_limit_factor_budget(self) -> None:
        """Check four equal sector weights and five equal factor budgets."""
        names = ("A", "B", "RB", "CU", "AU")
        result = _replay(
            _Strategy(),
            data={name: pd.DataFrame({"date": _DATES}) for name in names},
            dates=list(_DATES[1:3]),
            n_vars=len(names),
            vol={name: pd.Series([0.2], index=_DATES[1:2]) for name in names},
            roi={
                name: pd.Series(
                    [0.1 if name == "A" else 0.0], index=_DATES[2:3]
                )
                for name in names
            },
            weight_method="volparity_capped",
            risk_cfg={},
            commission=0,
        )
        # A and B share the same sector. Only A earns a return.
        for name in names:
            expected = 0.125 if name in ("A", "B") else 0.25
            self.assertAlmostEqual(
                result["weights_log"][name][0], expected, delta=_TOL
            )
        self.assertAlmostEqual(result["nav_final"], 1.0125, delta=_TOL)
        self.assertAlmostEqual(
            result["factor_attr_log"][0]["leg"], 1.02, delta=_TOL
        )

    def test_disabled_attribution_skips_leg(self) -> None:
        """Turning off attribution must also skip strategy leg callbacks."""
        strategy = _Strategy()
        result = _replay(strategy, attribution=False)
        self.assertEqual(strategy.factor_legs["leg"].calls, [])
        self.assertEqual(result["factor_attr_log"], [])
        self.assertEqual(len(strategy.calls), 6)

    def test_missing_carry_dates(self) -> None:
        """Reject a malformed nonempty history before reading its signal."""
        strategy = _Strategy()
        with self.assertRaisesRegex(ValueError, "A 展期数据缺少 date 列"):
            _replay(strategy, carry_map={"A": pd.DataFrame({"value": [1]})})
        self.assertEqual(strategy.calls, [])

    def test_anchor_only(self) -> None:
        """A window without returns cannot trigger callbacks or charges."""
        strategy = _Strategy()
        result = _replay(strategy, dates=[_DATES[1]])
        self.assertEqual(strategy.histories, [])
        self.assertEqual(result["nav_final"], 1.0)
        self.assertEqual(result["weights_log"], {"A": [], "B": []})
        for key in ("nav_series", "cost_series", "factor_attr_log"):
            self.assertEqual(result[key], [])
        empty = _replay(_Strategy(), dates=[], data={}, n_vars=0)
        self.assertEqual(empty["nav_final"], 1.0)
        self.assertEqual(empty["weights_log"], {})
