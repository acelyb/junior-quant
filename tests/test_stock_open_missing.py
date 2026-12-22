"""Check missing price handling across stops, limits and return legs."""

import unittest

import pandas as pd

from jq_framework.backtest import execution
from jq_framework.risk import manager


class MissingOpenTest(unittest.TestCase):
    """A nullable quote has the same meaning as a floating-point NaN."""

    def test_missing_history_keeps_unsold_position_without_returns(
        self,
    ) -> None:
        """A missing quote must not create either a sale or a return leg."""
        dates = pd.bdate_range("2024-01-02", periods=2)
        book = {
            "A": {"weight": 0.5, "entry_price": 100.0, "entry_date": dates[0]}
        }
        risk = manager.RiskManager(stop_loss=0.05)
        for prices in ({}, {"A": pd.DataFrame(columns=["date", "open"])}):
            with self.subTest(symbols=list(prices)):
                report = execution.execute_stock_open(
                    book, {}, {}, dates[1], prices, risk, 0.001, 0.002
                )
                self.assertEqual(
                    report, (book, {"A": 0.0}, [], 0.0, {"buy": 0, "sell": 1})
                )
                self.assertEqual(
                    execution.execution_returns(
                        book, report[0], dates[1], prices
                    ),
                    (0.0, []),
                )

    def test_nullable_prices_match_nan(self) -> None:
        """Missing rows must neither invent a fill nor abort valuation."""
        dates = pd.bdate_range("2024-01-02", periods=2)
        book = {
            "A": {"weight": 0.5, "entry_price": 100.0, "entry_date": dates[0]}
        }
        risk = manager.RiskManager(stop_loss=0.05)

        def run(column: str, row: int, dtype: str) -> tuple:
            frame = pd.DataFrame(
                {"date": dates, "open": [100.0, 100.0], "close": [100.0, 101.0]}
            )
            frame[column] = frame[column].astype(dtype)
            frame.loc[row, column] = pd.NA
            prices = {"A": frame}
            report = execution.execute_stock_open(
                book, {"A": 0.75}, {}, dates[1], prices, risk, 0.0, 0.0
            )
            returns = execution.execution_returns(
                book, report[0], dates[1], prices
            )
            return report, returns

        for column, row, phases in [
            ("open", 1, []),
            ("close", 0, ["intraday"]),
            ("close", 1, ["overnight"]),
        ]:
            with self.subTest(column=column, row=row):
                expected = run(column, row, "float64")
                report, returns = run(column, row, "Float64")
                self.assertEqual((report, returns), expected)
                self.assertEqual([leg["phase"] for leg in returns[1]], phases)
                self.assertEqual(report[4]["buy"], int(column == "open"))
                self.assertEqual(len(report[2]), int(column == "close"))
