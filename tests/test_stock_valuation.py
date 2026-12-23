"""Verify single-layer valuations against independent share and cash ledgers."""

from contextlib import ExitStack
from pathlib import Path
import random
import tempfile
import unittest
from unittest import mock

import pandas as pd

from jq_framework.backtest import execution
from jq_framework.backtest import walk_forward as wf
from tests.test_walk_forward_liquidation import Factor

# Different operation orders for money and normalized weights accumulate
# floating-point rounding. The ledger starts at one unit of cash.
_TOL = 1e-13


def _run(
    bars: dict[str, list[tuple[float, float]]],
    orders: dict[int, list[str]],
    *,
    buy: float = 0.0,
    sell: float = 0.0,
    windows: tuple[bool, ...] = (True,),
    scale: float = 1.0,
    volumes: dict[str, pd.Series] | None = None,
) -> tuple[dict, list[float]]:
    """Use real execution and NAV updates, scripting only inputs and signals.

    Orders are indexed by execution day. Day zero forms the first signal.
    Missing orders leave the account alone. An empty list liquidates it.
    """
    n = len(next(iter(bars.values())))
    dates = pd.bdate_range("2024-01-02", periods=n + 2)
    prices = {}
    for symbol, rows in bars.items():
        frame = pd.DataFrame(
            [(100.0, 100.0)] * 2 + rows, columns=["open", "close"]
        )
        frame["date"] = dates
        if volumes and symbol in volumes:
            frame["volume"] = volumes[symbol]
        prices[symbol] = frame
    factor = Factor("test")
    trained = [(factor, 1.0, 1, 0.1, 1.0, 0.1)]
    cfg = {
        "multifactor": {
            "universe": "u",
            "benchmark": "u",
            "factors": {"test": {"weight": 1}},
            "select": {"top_n": 2, "rebalance_days": 1, "turnover_buffer": 0},
            "risk": {
                "stop_loss": None,
                "take_profit": None,
                "target_vol": None,
            },
            "backtest": {
                "start": str(dates[0].date()),
                "end": str(dates[-1].date()),
                "cost": {
                    "commission": buy,
                    "slippage": 0.0,
                    "stamp_duty": sell - buy,
                },
            },
        }
    }
    planned = {dates[i + 1]: names for i, names in orders.items()}

    def score(current: dict, directed: list, **kwargs: object) -> tuple:
        date = current["A"]["date"].iloc[-1]
        return pd.Series(1.0, index=["A"] if date in planned else []), {}

    size = n // len(windows)
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        for name, value in {
            "get_index_constituents": list(prices),
            "get_batch_daily": prices,
            "describe_index_constituents": {},
            "_build_series_caches": {},
            "get_index_daily": pd.DataFrame({"date": dates, "nav": 1.0}),
            "load_factor": factor,
        }.items():
            stack.enter_context(mock.patch.object(wf, name, return_value=value))
        for name, effect in {
            "_train_factor_directions": [
                trained if active else [] for active in windows
            ],
            "composite_score": score,
            "select_portfolio": [planned[d] for d in sorted(planned)],
        }.items():
            stack.enter_context(mock.patch.object(wf, name, side_effect=effect))
        if scale != 1.0:
            timer = stack.enter_context(mock.patch.object(wf, "CPPITimer"))
            timer.return_value.enabled = True
            timer.return_value.update.return_value = scale
        path = Path(tmp) / "nav.parquet"
        result = wf.run_walk_forward(
            cfg,
            train_days=2,
            test_days=size,
            step_days=size,
            read_only=True,
            verbose=False,
            attribution=True,
            persist_nav=path,
            collect_exit_pnls=True,
            collect_exit_events=True,
        )
        nav = pd.read_parquet(path)
    return result, nav["nav"].tolist()


class StockValuationTest(unittest.TestCase):
    """Use prices and shares to compute the expected account value."""

    def test_liquidation_requires_valid_volume_until_recovery(self) -> None:
        """Only the sellable holding pays a fee before the next window."""
        flat = (100.0, 100.0)
        bars = {
            "A": [flat, flat, (104, 108), (108, 106), (105, 111), flat],
            "B": [flat] * 6,
            "C": [flat] * 5 + [(100, 102)],
        }
        dates = pd.bdate_range("2024-01-02", periods=8)[2:]
        # B sells for 100 less 2. A remains until the model recovers.
        cash = 98 + 105 * 0.98
        expected = [200, 200, 206, 204, cash, cash * 1.02]
        for invalid, dtype in (
            (float("nan"), "float64"),
            (pd.NA, "Float64"),
            (-1.0, "float64"),
            (float("inf"), "float64"),
            (0.0, "float64"),
        ):
            with self.subTest(volume=invalid, dtype=dtype):
                volume = pd.Series(1.0, index=range(8), dtype=dtype)
                volume.iloc[4:6] = invalid
                result, nav = _run(
                    bars,
                    {1: ["A", "B"], 2: ["C"], 5: ["C"]},
                    sell=0.02,
                    windows=(True, False, True),
                    volumes={"A": volume},
                )
                self.assertEqual(result["rejected_sells"], 2)
                self.assertEqual(
                    [
                        (e["symbol"], e["sell_date"], e["sell_price"])
                        for e in result["exit_events"]
                    ],
                    [("B", dates[2], 100.0), ("A", dates[4], 105.0)],
                )
                self.assertAlmostEqual(
                    result["total_cost"], 2 / 204 + 2.1 / 203, delta=_TOL
                )
                for got, value in zip(nav, expected, strict=True):
                    self.assertAlmostEqual(got, value / 200, delta=_TOL)
                orders = result["attribution_log"]["rebalance_orders"]
                self.assertEqual(
                    [row["date"] for row in orders], [dates[1], dates[5]]
                )

    def test_locked_sale_preserves_cash_across_windows(self) -> None:
        """A sale releases only the value that can actually trade."""
        flat = (100.0, 100.0)
        bars = {
            "A": [flat, flat, (90, 90), (81, 81), (85, 91), flat],
            "B": [flat] * 6,
        }
        result, nav = _run(bars, {1: ["A", "B"], 2: []}, windows=(True, True))
        self.assertEqual(result["rejected_sells"], 2)
        for got, expected in zip(
            nav, [1, 1, 0.95, 0.905, 0.925, 0.925], strict=True
        ):
            self.assertAlmostEqual(got, expected, delta=_TOL)
        tape = result["attribution_log"]
        self.assertAlmostEqual(
            tape["rebalance_executions"][1]["weights"]["A"],
            0.45 / 0.95,
            delta=_TOL,
        )
        sales = [row for row in tape["open_fills"] if row["side"] == "sell"]
        self.assertEqual([row["symbol"] for row in sales], ["B", "A"])
        self.assertAlmostEqual(sales[0]["weight"], 0.5 / 0.95, delta=_TOL)
        self.assertAlmostEqual(sales[1]["weight"], 0.425 / 0.925, delta=_TOL)

    def test_intraday_and_overnight_before_partial_sale(self) -> None:
        """A rises, then B takes the proceeds of the rebalance net of fees."""
        flat = (100.0, 100.0)
        bars = {
            "A": [flat, (100, 108), (112, 105), (105, 105)],
            "B": [flat, flat, (100, 104), (104, 104)],
        }
        result, nav = _run(
            bars, {1: ["A", "B"], 2: ["A", "B"]}, buy=0.01, sell=0.02
        )
        # Start with 202 currency units. Buying one share of each costs 202.
        # Next open: A=112, B=100, target=106 each, sell six units of A.
        bought = 6.0 * 0.98 / 1.01
        close = 106 / 112 * 105 + (100 + bought) / 100 * 104
        for got, expected in zip(nav, [202, 208, close, close], strict=True):
            self.assertAlmostEqual(got, expected / 202, delta=_TOL)
        fills = result["attribution_log"]["open_fills"]
        self.assertEqual(
            [row["side"] for row in fills], ["buy", "buy", "sell", "buy"]
        )
        self.assertAlmostEqual(fills[2]["weight"], 6 / 212, delta=_TOL)
        self.assertAlmostEqual(fills[3]["weight"], bought / 212, delta=_TOL)
        self.assertAlmostEqual(
            result["total_cost"],
            2 / 202 + (6 * 0.02 + bought * 0.01) / 212,
            delta=_TOL,
        )

    def test_inactive_window_uses_last_close_once(self) -> None:
        """Transfer the marked book to forced liquidation, even across a gap."""
        flat = (100.0, 100.0)
        missing = float("nan")
        bars = {
            "A": [flat, (100, 108), (110, missing), (114, 118), flat, flat],
            "B": [flat] * 6,
        }
        result, nav = _run(
            bars, {1: ["A", "B"]}, sell=0.02, windows=(True, False)
        )
        self.assertEqual(len(result["exit_events"]), 2)
        for got, expected in zip(
            nav, [200, 208, 210] + [214 * 0.98] * 3, strict=True
        ):
            self.assertAlmostEqual(got, expected / 200, delta=_TOL)

    def test_missing_open_carries_basis_until_next_quote(self) -> None:
        """An unobserved session cannot reset the book to an unused close."""
        flat = (100.0, 100.0)
        bars = {
            "A": [flat, flat, (float("nan"), 95), (92, 94)],
            "B": [flat] * 4,
        }
        result, nav = _run(bars, {1: ["A", "B"], 2: []})
        self.assertEqual(result["rejected_sells"], 1)
        self.assertAlmostEqual(nav[2], 1.0, delta=_TOL)
        self.assertAlmostEqual(nav[3], 0.96, delta=_TOL)

    def test_unquoted_holding_keeps_value_while_other_prices_move(self) -> None:
        """Keep unquoted value and leave the original book intact."""
        date = pd.Timestamp("2024-01-02")
        old = {
            s: execution.StockPosition(
                weight=0.4, entry_price=100.0, entry_date=date
            )
            for s in ("A", "B")
        }
        marked = execution.revalue_stock_book(
            old, 0.04, [{"symbol": "B", "ret": 0.1}]
        )
        self.assertAlmostEqual(marked["A"]["weight"], 40 / 104, delta=_TOL)
        self.assertAlmostEqual(marked["B"]["weight"], 44 / 104, delta=_TOL)
        self.assertEqual([p["weight"] for p in old.values()], [0.4, 0.4])
        self.assertEqual(marked["B"]["entry_price"], 100.0)
        self.assertEqual(marked["B"]["entry_date"], date)

    def test_invalid_phase_value_cannot_become_a_weight(self) -> None:
        """Reject undefined NAV before sizing an order or carrying a book."""
        book = {
            "A": execution.StockPosition(
                weight=1.0, entry_price=100.0, entry_date="2024-01-02"
            )
        }
        for change in (-1.0, -1.05, float("nan"), float("inf")):
            with self.subTest(change=change):
                with self.assertRaisesRegex(ValueError, "NAV"):
                    execution.revalue_stock_book(book, change, [])

    def test_no_usable_mark_or_invalid_close(self) -> None:
        """A skipped bar cannot set the basis even if its close is available."""
        dates = pd.bdate_range("2024-01-02", periods=3)
        prices = {
            "A": pd.DataFrame(
                {
                    "date": dates,
                    "open": [0.0, 100.0, 105.0],
                    "close": [94.0, 0.0, 105.0],
                }
            )
        }
        book = {"A": 1.0}
        self.assertEqual(
            execution.execution_returns(
                book, book, dates[1], prices, carry_missing=True
            ),
            (0.0, []),
        )
        result, _ = execution.execution_returns(
            book, {}, dates[2], prices, carry_missing=True
        )
        self.assertAlmostEqual(result, 0.05, delta=_TOL)

    def test_daily_overlay_scales_return_once(self) -> None:
        """The overlay acts on the strategy return, not its internal weights."""
        flat = (100.0, 100.0)
        bars = {
            "A": [flat, (100, 108), (112, 116)],
            "B": [flat] * 3,
        }
        _, nav = _run(bars, {1: ["A", "B"]}, scale=0.5)
        self.assertAlmostEqual(nav[1], 1.02, delta=_TOL)
        self.assertAlmostEqual(nav[2], 1.02 * (1 + 0.5 * 8 / 208), delta=_TOL)

    def test_seeded_multi_day_cash_and_shares(self) -> None:
        """Rebuild the currency ledger using opening prices and fills."""
        rng = random.Random(671)
        n = 40
        bars: dict[str, list[tuple[float, float]]] = {}
        for symbol in "ABC":
            price = 100.0
            rows = []
            for _ in range(n):
                op = price * rng.uniform(0.96, 1.04)
                price = op * rng.uniform(0.96, 1.04)
                rows.append((op, price))
            bars[symbol] = rows
        orders = {i: rng.sample(list(bars), 2) for i in range(1, n, 3)}
        result, nav = _run(
            bars, orders, buy=0.001, sell=0.003, windows=(True,) * 4
        )
        tape = result["attribution_log"]
        fills = tape["open_fills"]
        cash = 1.0
        shares = dict.fromkeys(bars, 0.0)
        for i, date in enumerate(
            pd.bdate_range("2024-01-02", periods=n + 2)[2:]
        ):
            opening = cash + sum(shares[s] * bars[s][i][0] for s in bars)
            for row in fills:
                if row["date"] != date:
                    continue
                symbol = row["symbol"]
                buy = row["side"] == "buy"
                self.assertEqual(row["price"], bars[symbol][i][0])
                value = opening * row["weight"]
                shares[symbol] += (value if buy else -value) / row["price"]
                cash += value * (-1.001 if buy else 0.997)
                self.assertGreaterEqual(shares[symbol], -_TOL)
                self.assertGreaterEqual(cash, -_TOL)
            expected = cash + sum(shares[s] * bars[s][i][1] for s in bars)
            self.assertAlmostEqual(nav[i], expected, delta=_TOL, msg=date)
