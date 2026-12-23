"""Reconcile overlapping and gapped walks against one calendar of closes."""

from contextlib import ExitStack
from pathlib import Path
import random
import tempfile
import unittest
from unittest import mock

import pandas as pd

from jq_framework.backtest import walk_forward as stock
from research import attribution
from tests.test_walk_forward_liquidation import Factor

# Share and weight ledgers compound rounding in different orders.
_TOL = 1e-13


def _run(
    prices: list[float],
    *,
    size: int,
    step: int,
    layered: bool = False,
    inactive: tuple[int, ...] = (),
    record: bool = True,
    stop: float | None = None,
    stamp: float = 0.0,
    targets: dict[int, str] | None = None,
) -> tuple[dict, pd.DataFrame, list[int]]:
    """Drive the actual engine with synthetic prices and close rankings."""
    dates = pd.bdate_range("2025-01-02", periods=len(prices) + 2)
    bars = {}
    for symbol in ("A", "B"):
        marks = prices if symbol == "A" else [100.0] * len(prices)
        bars[symbol] = pd.DataFrame(
            {
                "date": dates,
                "open": [100.0, 100.0] + marks,
                "close": [100.0, 100.0] + marks,
                "volume": 1.0,
            }
        )
    cfg = {
        "multifactor": {
            "universe": "u",
            "benchmark": "u",
            "factors": {"slow": {"weight": 1}},
            "select": {"top_n": 1, "turnover_buffer": 0, "rebalance_days": 1},
            "layers": {"enabled": layered, "slow": {"top_n": 1}},
            "risk": {
                "target_vol": None,
                "stop_loss": stop,
                "take_profit": None,
            },
            "backtest": {
                "start": str(dates[0].date()),
                "end": str(dates[-1].date()),
                "cost": {
                    "commission": 0.0,
                    "stamp_duty": stamp,
                    "slippage": 0.0,
                },
            },
        }
    }
    factor = Factor("slow")
    trained = [(factor, 1.0, 1, 0.1, 1.0, 0.1)]
    count = (len(prices) - size) // step + 1
    signals: list[int] = []

    def score(
        current: dict, *args: object, **kwargs: object
    ) -> tuple | pd.Series:
        i = int(dates.get_loc(current["A"]["date"].iloc[-1])) - 2
        signals.append(i)
        symbol = (targets or {}).get(i, "A")
        values = pd.Series({symbol: 1.0})
        return (values, {"slow": values}) if record else values

    benchmark = pd.DataFrame({"date": dates, "nav": [100.0, 100.0] + prices})
    with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
        for name, value in {
            "load_factor": factor,
            "get_index_constituents": list(bars),
            "get_batch_daily": bars,
            "get_index_daily": benchmark,
            "describe_index_constituents": {},
            "_build_series_caches": {},
        }.items():
            stack.enter_context(
                mock.patch.object(stock, name, return_value=value)
            )
        stack.enter_context(
            mock.patch.object(stock, "composite_score", side_effect=score)
        )
        stack.enter_context(
            mock.patch.object(
                stock,
                "_train_factor_directions",
                side_effect=[
                    [] if i in inactive else trained for i in range(count)
                ],
            )
        )
        path = Path(temp) / "nav.parquet"
        result = stock.run_walk_forward(
            cfg,
            train_days=2,
            test_days=size,
            step_days=step,
            read_only=True,
            verbose=False,
            attribution=record,
            persist_nav=path,
            collect_exit_pnls=True,
            collect_exit_events=True,
        )
        frame = pd.read_parquet(path)
    return result, frame, signals


class WindowContinuityTest(unittest.TestCase):
    """Each session must be marked once, using only information to date."""

    def test_overlap_does_not_repeat_the_same_gain(self) -> None:
        """One 5% gain occurs on the first day shared by both windows."""
        prices = [100.0, 100.0, 105.0, 105.0, 105.0, 105.0]
        for layered in (False, True):
            with self.subTest(layered=layered):
                result, frame, signals = _run(
                    prices, size=4, step=2, layered=layered
                )
                self.assertEqual(result["n_days"], 6)
                self.assertEqual(signals, list(range(6)))
                self.assertEqual(len(frame), 6)
                self.assertTrue(frame["date"].is_unique)
                self.assertAlmostEqual(result["total_return"], 0.05, delta=_TOL)
                self.assertAlmostEqual(result["bench_total"], 0.05, delta=_TOL)

    def test_return_in_gap_counts_without_new_signals(self) -> None:
        """The held share and benchmark move even on days without a model."""
        prices = [100.0, 100.0, 100.0, 105.0, 108.0, 108.0, 108.0, 108.0]
        for layered in (False, True):
            with self.subTest(layered=layered):
                result, frame, signals = _run(
                    prices, size=3, step=5, layered=layered, record=False
                )
                self.assertEqual(signals, [0, 1, 2, 5, 6, 7])
                self.assertEqual(result["n_days"], 8)
                self.assertAlmostEqual(result["total_return"], 0.08, delta=_TOL)
                self.assertAlmostEqual(result["bench_total"], 0.08, delta=_TOL)
                self.assertEqual(len(frame), 8)

    def test_next_open_precedes_the_new_close_signal(self) -> None:
        """Switch into B at the boundary and back to A the following day."""
        prices = [100.0, 100.0, 100.0, 105.0, 105.0, 105.0]
        for layered in (False, True):
            with self.subTest(layered=layered):
                result, frame, _ = _run(
                    prices, size=4, step=2, layered=layered, targets={1: "B"}
                )
                tape = result["attribution_log"]
                self.assertEqual(
                    [s["window"] for s in tape["selection_scores"]],
                    [0, 0, 1, 1, 1, 1],
                )
                self.assertEqual(
                    [
                        (e["symbol"], e["sell_date"])
                        for e in result["exit_events"]
                    ],
                    [("A", frame.date[2]), ("B", frame.date[3])],
                )
                self.assertEqual(frame.nav.tolist(), [1.0] * 6)
                self.assertEqual(
                    result["direction_log"][1]["train_end"], frame.date[1]
                )

    def test_seeded_buy_and_hold_ends_at_last_complete_window(self) -> None:
        """One share per 100 units reconciles the daily and window accounts."""
        rng = random.Random(12031)
        prices = [100.0, 100.0]
        for _ in range(17):
            prices.append(prices[-1] * rng.uniform(0.98, 1.02))
        for step in (1, 3, 5, 7):
            for layered in (False, True):
                with self.subTest(step=step, layered=layered):
                    result, frame, signals = _run(
                        prices, size=5, step=step, layered=layered
                    )
                    starts = list(range(0, 15, step))
                    days = starts[-1] + 5
                    expected_dates = pd.bdate_range(
                        "2025-01-06", periods=days
                    ).tolist()
                    self.assertEqual(frame.date.tolist(), expected_dates)
                    covered = {
                        i for start in starts for i in range(start, start + 5)
                    }
                    self.assertEqual(signals, sorted(covered))
                    for key in ("nav", "bench_nav"):
                        for day, value in enumerate(frame[key]):
                            self.assertAlmostEqual(
                                value,
                                prices[day] / 100,
                                delta=_TOL,
                                msg=str(frame.date[day]),
                            )
                    reports = result["window_reports"]
                    self.assertEqual(len(reports), len(starts))
                    for report, start, end in zip(
                        reports, starts, starts[1:] + [days], strict=True
                    ):
                        self.assertEqual(report["n_days"], end - start)
                        self.assertEqual(
                            report.get("gap_days", 0), max(end - start - 5, 0)
                        )
                        self.assertEqual(
                            report["window_start"],
                            str(frame.date[start].date()),
                        )
                        self.assertEqual(
                            report["window_end"],
                            str(frame.date[end - 1].date()),
                        )
                        base = prices[start - 1] if start else 100.0
                        for key in ("window_return", "bench_window_return"):
                            self.assertAlmostEqual(
                                report[key],
                                prices[end - 1] / base - 1,
                                delta=_TOL,
                            )

    def test_statistical_inputs_must_be_in_chronological_order(self) -> None:
        """Reject duplicates and reversals even if both series agree."""
        for dates in ((1, 1), (2, 1)):
            with self.subTest(dates=dates):
                rows = [{"date": day, "nav": 1.0} for day in dates]
                with self.assertRaisesRegex(ValueError, "strictly increasing"):
                    stock.closing_nav_stats(rows, rows)

    def test_gap_retries_a_sale_but_discards_the_unexecuted_basket(
        self,
    ) -> None:
        """A blocked sale retries in the gap, without opening B."""
        prices = [100.0, 100.0, 90.0, 91.0, 92.0, 93.0, 93.0, 93.0]
        for layered in (False, True):
            with self.subTest(layered=layered):
                result, frame, _ = _run(
                    prices,
                    size=3,
                    step=5,
                    layered=layered,
                    targets={1: "B", 2: "B"},
                    stamp=0.01,
                )
                self.assertEqual(result["rejected_sells"], 1)
                self.assertEqual(
                    [event["sell_date"] for event in result["exit_events"]],
                    [frame.date[3]],
                )
                self.assertAlmostEqual(result["total_cost"], 0.01, delta=_TOL)
                self.assertAlmostEqual(frame.nav[3], 0.91 * 0.99, delta=_TOL)
                tape = result["attribution_log"]
                fills = tape["layer_fills" if layered else "open_fills"]
                self.assertEqual(
                    [
                        (e["symbol"], e["date"])
                        for e in fills
                        if e["side"] == "buy"
                    ],
                    [("A", frame.date[1]), ("A", frame.date[6])],
                )

    def test_inactive_window_liquidates_during_gap(self) -> None:
        """A failed model can complete its liquidation before the next fit."""
        prices = [100.0] * 5 + [90.0, 81.0, 72.9] + [75.0] * 5
        for layered in (False, True):
            with self.subTest(layered=layered):
                result, frame, signals = _run(
                    prices,
                    size=3,
                    step=5,
                    layered=layered,
                    inactive=(1,),
                    stamp=0.01,
                )
                self.assertEqual(result["rejected_sells"], 3)
                self.assertEqual(signals, [0, 1, 2, 10, 11, 12])
                self.assertEqual(
                    result["exit_events"][0]["sell_date"], frame.date[8]
                )
                self.assertEqual(result["window_reports"][1]["gap_days"], 2)
                self.assertAlmostEqual(frame.nav[8], 0.75 * 0.99, delta=_TOL)
                self.assertAlmostEqual(result["total_cost"], 0.01, delta=_TOL)

    def test_gap_stop_sells_once_and_keeps_cash(self) -> None:
        """After a 6% loss the portfolio misses the rebound in the gap."""
        prices = [100.0] * 3 + [94.0] + [100.0] * 4
        for layered in (False, True):
            with self.subTest(layered=layered):
                result, frame, _ = _run(
                    prices,
                    size=3,
                    step=5,
                    layered=layered,
                    stop=0.05,
                    stamp=0.01,
                )
                self.assertEqual(result["stop_count"]["stop_loss"], 1)
                self.assertEqual(
                    result["exit_events"][0]["sell_date"], frame.date[3]
                )
                self.assertAlmostEqual(result["total_cost"], 0.01, delta=_TOL)
                for value in frame.nav[3:]:
                    self.assertAlmostEqual(value, 0.94 * 0.99, delta=_TOL)

    def test_expired_signal_does_not_start_an_attribution_period(self) -> None:
        """Keep the canceled score for audit but assign gap returns to A."""
        for layered in (False, True):
            with self.subTest(layered=layered):
                result, frame, _ = _run(
                    [100.0] * 3 + [105.0] + [108.0] * 4,
                    size=3,
                    step=5,
                    layered=layered,
                    targets={2: "B"},
                )
                tape = result["attribution_log"]
                self.assertEqual(tape["selection_scores"][2]["selected"], ["B"])
                periods = attribution._build_periods(tape)
                # 每次实际执行都开启周期，空档前被撤销的 B 不在其中。
                self.assertEqual(
                    [p["rebal_date"] for p in periods],
                    frame.date.iloc[[0, 1, 5, 6]].tolist(),
                )
                for period, gain in zip(
                    periods, [0.0, 0.08, 0.0, 0.0], strict=True
                ):
                    self.assertEqual(period["holdings"], ["A"])
                    self.assertEqual(list(period["period_ret"]), ["A"])
                    self.assertAlmostEqual(
                        period["period_ret"]["A"], gain, delta=_TOL
                    )
