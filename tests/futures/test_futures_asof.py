"""Exercise the information available before each futures settlement."""

import random
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from jq_framework.backtest import futures_walk_forward as engine
from jq_framework.strategies import base
from tests.futures.test_rollover_pnl import _FixedStrategy

# Price ratios, eigendecomposition and compounding round at different steps.
_TOL = 1e-13


class _CarryReader:
    """Consume exactly the data supplied by the engine, without filtering."""

    def __init__(self) -> None:
        self.seen: list[list[pd.Timestamp]] = []
        self.history = pd.DataFrame()
        self.factor_legs = {"demo": self}

    def inject_carry(self, history: pd.DataFrame) -> None:
        """Record each injection, including resets between instruments."""
        self.history = history
        self.seen.append([] if history.empty else list(history["date"]))

    def on_bar(self, bars: pd.DataFrame) -> base.Signal:
        """Take the sign of the most recent observation."""
        if self.history.empty:
            return base.Signal(direction="hold")
        value = self.history["roll_yield"].iloc[-1]
        return base.Signal(direction="long" if value > 0 else "short")


def _prices(returns: list[float]) -> pd.DataFrame:
    """Create a price anchor followed by one close per daily return."""
    closes: np.ndarray = 100 * np.cumprod(1 + np.array([0.0, *returns]))
    return pd.DataFrame(
        {
            "date": pd.bdate_range("2024-01-01", periods=len(closes)),
            "close": closes,
            "settle": closes,
        }
    )


def _run(
    frames: dict[str, pd.DataFrame],
    *,
    carry: dict[str, pd.DataFrame] | None = None,
    reader: _CarryReader | None = None,
    method: str = "equal",
    commission: float = 0.0,
    **options: object,
) -> dict:
    """Use synthetic daily series through the actual public backtest."""
    cfg = {
        "futures": {
            "symbols": list(frames),
            "cost": {"commission": commission},
        },
        "strategies": {"demo": {}},
    }
    strategy = reader or _FixedStrategy()
    if reader is None:
        strategy.factor_legs = {"demo": _FixedStrategy()}
    name = "CarryStrategy" if reader else "Demo"

    def bars(symbol: str, **kwargs: object) -> pd.DataFrame:
        return frames[symbol].copy()

    def yields(symbol: str, **kwargs: object) -> pd.DataFrame:
        return (carry or {}).get(symbol, pd.DataFrame())

    with (
        mock.patch.object(
            engine, "get_futures_main_continuous", side_effect=bars
        ),
        mock.patch.object(
            engine, "build_contract_series", return_value=pd.DataFrame()
        ),
        mock.patch.object(engine, "get_roll_yield_series", side_effect=yields),
        mock.patch.object(
            engine, "build_strategy", return_value=(strategy, name)
        ),
        mock.patch.object(
            engine,
            "get_futures_rules",
            return_value={key: {"margin_ratio": 10} for key in frames},
        ),
    ):
        return engine.run_futures_portfolio(
            cfg,
            "demo",
            weight_method=method,
            attribution=True,
            read_only=True,
            verbose=False,
            **options,
        )


class FuturesAsOfTest(unittest.TestCase):
    """Appending later data must leave past decisions and P&L intact."""

    def test_first_settlement_keeps_close_return_on_transition(self) -> None:
        """Never divide a settlement price by a close from another series."""
        frame = _prices([0.0, 0.10, 0.10, 0.03, 0.04, -0.01])
        frame["settle"] = [0, None, -1, 500, 550, 0, 495]
        actual = engine._roi_series(frame)
        np.testing.assert_allclose(
            actual,
            [np.nan, 0, 0.10, 0.10, 0.10, 0, -0.10],
            atol=_TOL,
            rtol=0,
        )
        for stop in range(1, len(frame)):
            pd.testing.assert_series_equal(
                actual.iloc[:stop],
                engine._roi_series(frame.iloc[:stop]),
                check_exact=True,
            )

    def test_price_gaps_never_mix_sources(self) -> None:
        """Only forward-fill within a series, even for nonfinite quotes."""
        frame = _prices([0.0] * 6)
        frame["close"] = [100, np.inf, 110, None, 210, 220, 230]
        frame["settle"] = [0, 0, np.inf, 500, np.inf, 550, 605]
        actual = engine._roi_series(frame)
        np.testing.assert_allclose(
            actual,
            [np.nan, 0, 0.10, 0, 0, 0.10, 0.10],
            atol=_TOL,
            rtol=0,
        )
        for name in ("close", "settle"):
            prices = frame[["date", name]].copy()
            prices[name] = [0, 100, 110, 0, 121, -1, 121]
            np.testing.assert_allclose(
                engine._roi_series(prices),
                [np.nan, np.nan, 0.10, 0, 0.10, 0, 0],
                atol=_TOL,
                rtol=0,
            )

    def test_cannot_price_a_return_against_a_later_or_duplicate_date(
        self,
    ) -> None:
        """A backward price interval must not enter any rolling history."""
        frame = _prices([0.01, 0.03])
        for order in ([0, 2, 1], [0, 1, 1]):
            with (
                self.subTest(order=order),
                self.assertRaisesRegex(ValueError, "date"),
            ):
                engine._roi_series(frame.iloc[order])

    def test_late_start_without_close_has_no_synthetic_return(self) -> None:
        """A first quote alone does not establish a prior valuation."""
        frame = _prices([0.1, 0.2, 0.3]).drop(columns="close")
        frame["settle"] = pd.array([pd.NA, 0, 100, 110], dtype="Float64")
        np.testing.assert_allclose(
            engine._roi_series(frame),
            [np.nan, np.nan, np.nan, 0.1],
            atol=_TOL,
            rtol=0,
        )
        self.assertTrue(engine._roi_series(frame.iloc[:0]).empty)

    def test_switch_reaches_portfolio_benchmark_and_attribution(self) -> None:
        """The first two gains use closes, then settlements take over."""
        frame = _prices([0, 0, 0, 0.10, 0.10, -0.20])
        frame["settle"] = [0, 0, 0, 0, 0, 500, 550]
        result = _run({"A": frame}, train_days=3, test_days=4)
        expected = [1.10, 1.21, 1.331]
        np.testing.assert_allclose(
            result["nav_df"]["nav"], expected, atol=_TOL, rtol=0
        )
        rows = result["per_window"][0]["factor_attr_log"]
        np.testing.assert_allclose(
            [row["demo"] for row in rows], expected, atol=_TOL, rtol=0
        )
        for key in ("total_return", "bench_total"):
            self.assertAlmostEqual(result["stats"][key], 0.331, delta=_TOL)

    def test_carry_and_factor_cannot_see_today(self) -> None:
        """A change at today's settlement affects only the next decision."""
        frame = _prices([0, 0, 0, 0.10, -0.10, 0.10])
        dates = frame["date"]
        reader = _CarryReader()
        carry = pd.DataFrame(
            {"date": dates.iloc[3:6], "roll_yield": [1, -1, 1]}
        )
        result = _run(
            {"A": frame},
            reader=reader,
            carry={"A": carry},
            train_days=3,
            test_days=4,
        )
        self.assertEqual(
            reader.seen, [list(dates.iloc[3:i]) for i in (4, 5, 6)]
        )
        self.assertEqual(result["weights_log"]["A"], [1, -1, 1])
        rows = result["per_window"][0]["factor_attr_log"]
        for row, value in zip(rows, [1.1, 1.21, 1.331], strict=True):
            for key in ("nav", "demo"):
                self.assertAlmostEqual(row[key], value, delta=_TOL)

    def test_carry_reset_includes_empty_and_future_only_series(self) -> None:
        """The previous instrument must never supply another one's signal."""
        frame = _prices([0, 0, 0.01, 0.02])
        carry = {
            "A": pd.DataFrame(
                {"date": [frame.at[1, "date"]], "roll_yield": [1]}
            ),
            "B": pd.DataFrame(
                {"date": [frame.at[4, "date"]], "roll_yield": [-1]}
            ),
        }
        frames = dict.fromkeys("ABC", frame)
        result = _run(frames, carry=carry, reader=_CarryReader())
        self.assertEqual(result["weights_log"]["A"], [0, 1, 1, 1])
        for symbol in "BC":
            self.assertEqual(result["weights_log"][symbol], [0] * 4)

    def test_undated_nonempty_carry_fails_before_direction(self) -> None:
        """The engine cannot establish an as-of boundary for undated rows."""
        reader = _CarryReader()
        with self.assertRaisesRegex(ValueError, "date"):
            _run(
                {"A": _prices([0, 0.02])},
                reader=reader,
                carry={"A": pd.DataFrame({"roll_yield": [1]})},
            )
        self.assertEqual(reader.seen, [])

    def test_missing_instrument_resets_shared_reader(self) -> None:
        """A sparse carry map cannot pass the prior instrument to the next."""
        frame = _prices([0.01, 0.02])
        dates = frame["date"]
        reader = _CarryReader()
        series = pd.Series([np.nan, 0.01, 0.02], index=dates)
        result = engine._run_date_loop(
            data=dict.fromkeys("AB", frame),
            roi=dict.fromkeys("AB", series),
            vol=dict.fromkeys("AB", series),
            dates=dates.tolist(),
            strat=reader,
            class_name="Demo",
            need_carry=True,
            carry_map={
                "A": pd.DataFrame({"date": [dates[0]], "roll_yield": [1]})
            },
            margin_ratios={"A": 0.1, "B": 0.1},
            risk_cfg={},
            commission=0.0,
            slippage=0.0,
            weight_method="equal",
            rebalance_days=1,
            attribution=False,
            n_vars=2,
        )
        self.assertEqual(reader.seen, [[dates[0]], []])
        self.assertEqual(result["weights_log"], {"A": [0, 1], "B": [0, 0]})

    def test_seeded_price_history_matches_daily_ledger(self) -> None:
        """A daily ledger keeps separate prior quotes for each source."""
        rng = random.Random(17041)
        for start in (0, 1, 17, 60):
            frame = _prices([0] * 59)
            closes = [rng.randint(80, 120) for _ in range(60)]
            settlements = [
                rng.randint(400, 600) if day >= start else 0
                for day in range(60)
            ]
            for values in (closes, settlements):
                for day in rng.sample(range(60), 8):
                    values[day] = 0
            frame["close"] = closes
            frame["settle"] = settlements
            prior = 0
            switched = False
            expected = []
            for close, settle in zip(closes, settlements, strict=True):
                quote = (settle if switched else close) or prior
                expected.append((quote - prior) / prior if prior else np.nan)
                if settle:
                    switched = True
                    prior = settle
                else:
                    prior = quote
            with self.subTest(start=start):
                np.testing.assert_allclose(
                    engine._roi_series(frame), expected, atol=_TOL, rtol=0
                )

    def test_future_shock_cannot_reweight_prior_window(self) -> None:
        """Earlier positions, costs and NAV must survive a longer replay."""
        rng = random.Random(17039)
        frames = {
            name: _prices([rng.uniform(-0.03, 0.03) for _ in range(107)])
            for name in "ABC"
        }
        frames["B"] = frames["B"].drop(index=[5, 19, 40, 57])

        def replay(sample: dict[str, pd.DataFrame]) -> dict:
            return _run(
                sample,
                method="decorr_vol_parity",
                train_days=20,
                test_days=24,
                step_days=24,
                commission=0.001,
                rebalance_days=3,
            )

        first = replay({k: df.loc[df.index < 44] for k, df in frames.items()})
        full = replay(frames)
        self.assertEqual(first["per_window"], full["per_window"][:1])
        for name, values in first["weights_log"].items():
            self.assertEqual(values, full["weights_log"][name][:23])
        for key in (
            "nav_df",
            "cost_series",
            "turnover_series",
            "margin_series",
        ):
            pd.testing.assert_frame_equal(
                first[key], full[key].iloc[:23], check_exact=True
            )

    def test_weight_history_excludes_today_but_keeps_training(self) -> None:
        """Two 60-day standard deviations are 1% and 3% before the shock."""
        frames = {
            "A": _prices([0.01, -0.01] * 30 + [0.20, 0.0]),
            "B": _prices([0.03, 0.03, -0.03, -0.03] * 15 + [-0.10, 0.0]),
        }
        result = _run(
            frames, method="decorr_vol_parity", train_days=60, test_days=3
        )
        # Orthogonal columns keep their own volatility. Inverse budgets
        # are 1/(0.01 + 0.05) and 1/(0.03 + 0.05), hence 4:3.
        self.assertAlmostEqual(result["weights_log"]["A"][0], 4 / 7, delta=_TOL)
        self.assertAlmostEqual(result["weights_log"]["B"][0], 3 / 7, delta=_TOL)
        self.assertAlmostEqual(
            result["nav_df"]["nav"].iloc[0], 1 + 0.50 / 7, delta=_TOL
        )
        self.assertLess(result["weights_log"]["A"][1], 4 / 7)

    def test_too_little_history_falls_back_despite_future_data(self) -> None:
        """Nine known returns must not borrow a tenth from today."""
        frames = {
            "A": _prices([0.01, -0.01] * 5 + [0.02] * 5),
            "B": _prices([0.03, -0.03] * 5 + [-0.05] * 5),
        }
        result = _run(frames, method="decorr_vol_parity")
        self.assertEqual(result["weights_log"]["A"][9], 0.5)
        self.assertEqual(result["weights_log"]["B"][9], 0.5)
        self.assertNotEqual(result["weights_log"]["A"][10], 0.5)
