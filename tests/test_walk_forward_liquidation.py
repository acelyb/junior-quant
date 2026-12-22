import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from jq_framework.backtest import walk_forward as wf


class Factor:
    def __init__(self, name):
        self.layer = self.name = name


class CashWindowTest(unittest.TestCase):
    def test_retimed_close_preserves_previous_windows_pending_open(self):
        dates = pd.bdate_range("2022-01-03", periods=12)
        prices = {s: pd.DataFrame({"date": dates, "open": 100., "close": 100.}) for s in ("A", "B", "C")}
        prices["B"].loc[7, "close"] = 105.
        for layered in (False, True):
            for counter, next_signal in ((None, 10), (0, 11), (4, 7)):
                with self.subTest(layered=layered, counter=counter), ExitStack() as mocks:
                    factor = Factor("slow")
                    cfg = {"multifactor": {
                        "universe": "u", "benchmark": "u",
                        "backtest": {"start": str(dates[0].date()), "end": str(dates[-1].date()),
                                     "cost": {"commission": 0, "stamp_duty": 0, "slippage": 0}},
                        "select": {"top_n": 1, "rebalance_days": 4}, "factors": {"slow": {"weight": 1}},
                        "layers": {"enabled": layered, "slow": {}, "base": {"top_n": 1, "rebalance_days": 4}},
                        "risk": {"stop_loss": None, "take_profit": None, "target_vol": None},
                    }}
                    signals = []

                    def score(current, directed, **kwargs):
                        d = current["A"].date.iloc[-1]
                        signals.append(d)
                        sym = "A" if d < dates[6] else "B" if d == dates[6] else "C"
                        return pd.Series([1.], index=[sym]), {}

                    for name, value in {
                        "get_index_constituents": list(prices), "get_batch_daily": prices,
                        "describe_index_constituents": {}, "_build_series_caches": {},
                        "get_index_daily": pd.DataFrame({"date": dates, "nav": 1.}),
                        "load_factor": factor, "_train_factor_directions": [(factor, 1., 1, 0.1, 1., 0.1)],
                    }.items():
                        mocks.enter_context(patch.object(wf, name, return_value=value))
                    mocks.enter_context(patch.object(wf, "composite_score", side_effect=score))
                    result = wf.run_walk_forward(cfg, train_days=2, test_days=5, step_days=5, verbose=False,
                                                 attribution=True, rebalance_counter_at_refit=counter)
                    self.assertEqual(signals[:3], [dates[2], dates[6], dates[next_signal]])
                    if not layered:
                        tape = result["attribution_log"]
                        books = tape["rebalance_executions"]
                        opening = [r for r in books if r["date"] == dates[7]]
                        self.assertEqual(len(opening), 1)
                        self.assertEqual(opening[0]["signal_date"], dates[6])
                        self.assertEqual(list(opening[0]["weights"]), ["B"])
                    legs = result["attribution_log"]["daily_returns"]
                    intraday = [leg for leg in legs if leg["date"] == dates[7] and leg["phase"] == "intraday"]
                    self.assertEqual([leg["symbol"] for leg in intraday], ["B"])

    def test_locked_sale_across_windows_and_fresh_entry(self):
        for layered in (False, True):
            with self.subTest(layered=layered):
                self.verify_cash_flows(layered)

    def verify_cash_flows(self, layered):
        dates = pd.bdate_range("2022-01-03", periods=11)
        prices = {s: pd.DataFrame({"date": dates, "open": 100., "close": 100.})
                  for s in ("A", "B", "C")}
        prices["A"].loc[5, ["open", "close"]] = [110., 150.]
        prices["B"].loc[5, ["open", "close"]] = [90., 92.]  # locked
        if layered:
            prices["B"] = prices["B"].drop(6)  # no bar during the suspension
        else:
            prices["B"]["volume"] = 100
            prices["B"].loc[6, ["open", "close", "volume"]] = [92., 92., 0.]
        prices["B"].loc[7, ["open", "close"]] = [82.8, 82.8]  # still locked
        prices["B"].loc[8, ["open", "close"]] = [84., 101.]  # exit at the open
        factors = [Factor(name) for name in ("slow", "fast")]
        cfg = {"multifactor": {
            "universe": "u", "benchmark": "u",
            "backtest": {"start": str(dates[0].date()), "end": str(dates[-1].date()),
                         "cost": {"commission": 0, "stamp_duty": 0.02, "slippage": 0}},
            "select": {"top_n": 2, "rebalance_days": 1, "turnover_buffer": 0},
            "factors": {f.name: {"weight": 1} for f in factors},
            "risk": {"stop_loss": None, "take_profit": None, "target_vol": None},
            "layers": {"enabled": layered, "slow": {}, "fast": {}, "base": {"top_n": 2}},
        }}
        signal_dates = []

        def score(current, directed, **kwargs):
            date = current["A"]["date"].iloc[-1]
            signal_dates.append(date)
            names = ["A", "B"] if date < dates[4] else ["C"]
            return pd.Series(1., index=names), {}

        trained = [(f, 1., 1, 0.1, 1., 0.1) for f in factors]
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as mocks:
            for name, value in {
                "get_index_constituents": list(prices), "get_batch_daily": prices,
                "describe_index_constituents": {}, "_build_series_caches": {},
                "get_index_daily": pd.DataFrame({"date": dates, "nav": [1.01**i for i in range(11)]}),
            }.items():
                mocks.enter_context(patch.object(wf, name, return_value=value))
            mocks.enter_context(patch.object(wf, "load_factor", side_effect=factors))
            mocks.enter_context(patch.object(wf, "_train_factor_directions", side_effect=[trained, [], trained]))
            mocks.enter_context(patch.object(wf, "composite_score", side_effect=score))
            path = Path(tmp) / "nav.parquet"
            result = wf.run_walk_forward(cfg, train_days=2, test_days=3, step_days=3,
                                         verbose=False, attribution=True, collect_exit_pnls=True,
                                         collect_exit_events=True, persist_nav=path)
            nav = pd.read_parquet(path).set_index("date")
        self.assertEqual(nav.index.tolist(), list(dates[2:]))
        self.assertIn(dates[4], signal_dates)  # unfilled C order that must be cancelled
        self.assertIn(dates[8], signal_dates)  # fresh signal at the close after B sells
        self.assertFalse(set(signal_dates) & set(dates[5:8]))
        relative = nav.nav / nav.nav.loc[dates[4]]
        cash_a = 0.55 * 0.98
        for i, wealth in [(5, cash_a + 0.46), (6, cash_a + 0.46),
                          (7, cash_a + 0.414), (8, cash_a + 0.42 * 0.98)]:
            self.assertAlmostEqual(relative.loc[dates[i]], wealth)
        empty = result["window_reports"][1]
        self.assertEqual(empty["status"], "all_factors_insignificant")
        self.assertAlmostEqual(empty["window_return"], cash_a + 0.414 - 1)
        self.assertAlmostEqual(empty["bench_window_return"], 1.01**3 - 1)
        self.assertEqual(result["rejected_sells"], 3)
        fills = {(e["symbol"], e["sell_date"], e["sell_price"]) for e in result["exit_events"]}
        self.assertEqual(fills, {("A", dates[5], 110.), ("B", dates[8], 84.)})
        c_days = [leg["date"] for leg in result["attribution_log"]["daily_returns"] if leg["symbol"] == "C"]
        self.assertEqual(min(c_days), dates[9])
        if not layered:
            orders = {o["date"]: o["weights"] for o in result["attribution_log"]["rebalance_orders"]}
            self.assertEqual(orders[dates[3]], {"A": 0.5, "B": 0.5})
            self.assertFalse(set(orders) & set(dates[5:9]))
            self.assertEqual(orders[dates[9]], {"C": 1.0})


if __name__ == "__main__":
    unittest.main()
