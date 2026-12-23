"""Reconcile futures fees with signed fills and daily account equity."""

from fractions import Fraction
import random
from types import SimpleNamespace
import unittest
from unittest import mock

import pandas as pd

from jq_framework.backtest import futures_walk_forward as engine
from jq_framework.portfolio import futures_sizing

# Fractional fills and decimal fees round differently in floating point.
_TOL = 1e-13


def _run(
    signals: dict[str, str],
    *,
    risk: dict | None = None,
    interval: int = 1,
    prices: list[float] | None = None,
    fee: float | str = 0.001,
    slip: float = 0.0,
    **windows: int,
) -> dict:
    """Feed one signal per symbol after two bars of history."""
    size = len(next(iter(signals.values()))) + 2
    dates = pd.bdate_range("2025-02-03", periods=size)
    cfg = {
        "futures": {
            "symbols": list(signals),
            "cost": {"commission": fee, "slippage": slip},
            "risk": risk or {},
        },
        "strategies": {"demo": {}},
    }

    def frame(symbol: str, **kwargs: object) -> pd.DataFrame:
        return pd.DataFrame(
            {"date": dates, "close": prices or [100.0] * size, "symbol": symbol}
        )

    def signal(bars: pd.DataFrame) -> SimpleNamespace:
        code = signals[bars["symbol"].iloc[-1]][len(bars) - 2]
        return SimpleNamespace(
            direction={"+": "long", "-": "short", ".": "hold"}[code]
        )

    strategy = SimpleNamespace(on_bar=signal)
    rules = {symbol: {"margin_ratio": 10} for symbol in signals}
    with (
        mock.patch.object(engine, "get_futures_main_continuous", frame),
        mock.patch.object(engine, "build_contract_series", return_value=None),
        mock.patch.object(engine, "get_futures_rules", return_value=rules),
        mock.patch.object(
            engine, "build_strategy", return_value=(strategy, "Demo")
        ),
    ):
        return engine.run_futures_portfolio(
            cfg,
            "demo",
            contract="X0",
            weight_method="equal",
            rebalance_days=interval,
            verbose=False,
            read_only=True,
            **windows,
        )


class FuturesFeeTest(unittest.TestCase):
    """Check the public portfolio path and the standalone sizing helper."""

    def test_round_trip(self) -> None:
        """Charge entry and exit once each, including a missing target key."""
        for sign, code in ((1, "+"), (-1, "-")):
            with self.subTest(code=code):
                result = _run({"A": code + ".."})
                self.assertEqual(result["weights_log"]["A"], [0, sign, 0, 0])
                self.assertEqual(
                    result["turnover_series"]["turnover"].tolist(),
                    [0, 0.5, 0.5, 0],
                )
                self.assertEqual(
                    result["cost_series"]["cost"].tolist(),
                    [0, 0.001, 0.001, 0],
                )
                self.assertAlmostEqual(
                    result["nav_df"]["nav"].iloc[-1], 0.998001, delta=_TOL
                )

    def test_partial_trades_and_replacement(self) -> None:
        """Sell half of A to short B, cover B, then replace A with B."""
        result = _run({"A": "+++.", "B": ".-.+"}, fee=0.0007, slip=0.0003)
        self.assertEqual(result["weights_log"]["A"], [0, 1, 0.5, 1, 0])
        self.assertEqual(result["weights_log"]["B"], [0, 0, -0.5, 0, 1])
        self.assertEqual(
            result["turnover_series"]["turnover"].tolist(),
            [0, 0.5, 0.5, 0.5, 1],
        )
        self.assertEqual(
            result["cost_series"]["cost"].tolist(),
            [0, 0.001, 0.001, 0.001, 0.002],
        )

    def test_risk_scaled_flip_and_skipped_rebalances(self) -> None:
        """Ignore off-cycle signals and charge only the allowed weight."""
        result = _run(
            {"A": ".+.-+."},
            interval=2,
            risk={"capital_utilization": 0.05},
            fee=0,
            slip=0.001,
        )
        self.assertEqual(
            result["weights_log"]["A"], [0, 0, 0.5, 0.5, -0.5, -0.5, 0]
        )
        self.assertEqual(
            result["cost_series"]["cost"].tolist(),
            [0, 0, 0.0005, 0, 0.001, 0, 0.0005],
        )

    def test_drawdown_uses_net_equity(self) -> None:
        """A 0.1% short entry fee trips a 0.08% drawdown threshold."""
        result = _run(
            {"A": "---"},
            risk={
                "drawdown": {
                    "enabled": True,
                    "dd_entry": 0.0008,
                    "dd_exit": 0.0001,
                    "dd_scale": 0.5,
                }
            },
        )
        self.assertEqual(result["weights_log"]["A"], [0, -1, -0.5, -0.5])
        self.assertEqual(
            result["cost_series"]["cost"].tolist(), [0, 0.001, 0.0005, 0]
        )

    def test_window_restart_has_no_synthetic_exit(self) -> None:
        """Pay to open each new account, never to liquidate a prior window."""
        result = _run({"A": "-------"}, train_days=1, test_days=4)
        self.assertEqual(
            result["cost_series"]["cost"].tolist(), [0.001, 0, 0, 0.001, 0, 0]
        )
        self.assertAlmostEqual(
            result["stats"]["total_return"], -0.001999, delta=_TOL
        )

    def test_net_equity_on_moving_prices(self) -> None:
        """Reprice a long and a short with fees on entry, flip and exit."""
        result = _run({"A": "+-."}, prices=[100, 100, 110, 99, 198])
        # For each 1000 units, spend 1 on entry or exit and 2 on a flip.
        equity = Fraction(1)
        dates = pd.bdate_range("2025-02-04", periods=4).tolist()
        for key in ("nav_df", "cost_series", "turnover_series"):
            self.assertEqual(result[key]["date"].tolist(), dates)
        for row, fee, gain in zip(
            result["nav_df"]["nav"], [0, 1, 2, 1], [0, 1, 1, 0], strict=True
        ):
            equity -= equity * fee / 1000
            equity += equity * gain / 10
            self.assertAlmostEqual(row, float(equity), delta=_TOL)

    def test_invalid_commission_stops_backtest(self) -> None:
        """A malformed fee setting must not silently disable charges."""
        with self.assertRaisesRegex(ValueError, "bad-rate"):
            _run({"A": "+-."}, fee="bad-rate")

    def test_fee_free_prices(self) -> None:
        """A long gain and a short gain compound before a flat day."""
        result = _run({"A": "+-."}, fee=0, prices=[100, 100, 110, 99, 198])
        self.assertEqual(result["cost_series"]["cost"].tolist(), [0] * 4)
        self.assertAlmostEqual(
            result["stats"]["total_return"], 0.21, delta=_TOL
        )

    def test_fills_against_fractional_ledger(self) -> None:
        """Accumulate signed fills in eighths and charge each fill once."""
        rng = random.Random(18043)
        lots = dict.fromkeys("ABCD", 0)
        for day in range(100):
            prior = {k: v / 8 for k, v in lots.items() if v}
            units = 0
            for symbol, position in lots.items():
                fill = rng.randint(-12 - position, 12 - position)
                lots[symbol] += fill
                units += abs(fill)
            target = {k: v / 8 for k, v in lots.items() if v or day % 2}
            expected = float(Fraction(units * 3, 8 * 10000))
            actual = futures_sizing.futures_trade_cost(
                prior, target, 0.0001, 0.0002
            )
            self.assertAlmostEqual(
                actual, expected, delta=_TOL, msg=f"day {day}"
            )
