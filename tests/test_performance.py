import math
import unittest
from copy import deepcopy
from statistics import stdev

import pandas as pd

from jq_framework.backtest import futures_walk_forward as cta, portfolio_runner, walk_forward


def closes(*values):
    return [dict(date=d, nav=v) for d, v in zip(pd.bdate_range("2025-01-02", periods=len(values)), values)]


class ClosingNavTest(unittest.TestCase):
    def test_first_loss_then_recovery_and_benchmark_gain(self):
        nav, bench = closes(.90, .99), closes(1.02, 1.02)
        original = deepcopy((nav, bench))
        rolling = walk_forward._stats(nav, bench, False)
        fixed = portfolio_runner._stats(nav, bench, [.2, .4], False)
        self.assertAlmostEqual(fixed.pop("avg_turnover"), .3)
        self.assertEqual(fixed, rolling)
        self.assertEqual(cta._stats(pd.DataFrame(nav), bench, False), rolling)
        self.assertEqual((nav, bench), original)
        self.assertEqual(rolling["n_days"], 2)
        self.assertAlmostEqual(rolling["total_return"], -.01)
        self.assertAlmostEqual(rolling["bench_total"], .02)
        self.assertAlmostEqual(rolling["ann_return"], .99**126 - 1)
        self.assertAlmostEqual(rolling["bench_ann"], 1.02**126 - 1)
        self.assertAlmostEqual(rolling["excess_annual"], .99**126 - 1.02**126)
        self.assertAlmostEqual(rolling["max_drawdown"], -.1)
        self.assertAlmostEqual(rolling["sharpe"], -.02 / (stdev([-.1, .1]) * math.sqrt(252)))
        self.assertAlmostEqual(rolling["bench_sharpe"], (2.52 - .02) / (stdev([.02, 0]) * math.sqrt(252)))

    def test_first_day_cash_is_a_real_observation(self):
        stats = walk_forward._stats(closes(1., 1.02), closes(1., 1.), False)
        self.assertAlmostEqual(stats["sharpe"], (2.52 - .02) / (stdev([0, .02]) * math.sqrt(252)))
        self.assertEqual(stats["bench_sharpe"], 0.)

    def test_one_day_exit(self):
        stats = walk_forward._stats(closes(.99), closes(1.01), False)
        self.assertEqual(stats["n_days"], 1)
        self.assertAlmostEqual(stats["total_return"], -.01)
        self.assertAlmostEqual(stats["ann_return"], .99**252 - 1)
        self.assertAlmostEqual(stats["max_drawdown"], -.01)
        self.assertAlmostEqual(stats["bench_total"], .01)
        self.assertEqual(stats["sharpe"], 0.)
        self.assertEqual(stats["bench_sharpe"], 0.)

    def test_empty_or_unpaired_sessions(self):
        self.assertEqual(walk_forward._stats([], [], False)["n_days"], 0)
        with self.assertRaises(ValueError):
            walk_forward._stats(closes(1.), [], False)
        with self.assertRaises(ValueError):
            walk_forward._stats(closes(1.), closes(1., 1.)[1:], False)
