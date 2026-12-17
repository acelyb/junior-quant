import unittest
from contextlib import ExitStack
from unittest.mock import patch

import pandas as pd

from jq_framework.backtest import portfolio_runner as portfolio, walk_forward as wf
from tests.test_walk_forward_liquidation import Factor


class RebalanceCalendarTest(unittest.TestCase):
    def exercise(self, runner, interval, missing=(), inactive=(), blocked=False, stop=False, layered=False, step=5):
        calendar = pd.bdate_range("2026-03-02", periods=23).delete(7)
        days = calendar[2:]  # 两个训练日，随后四个五日窗口
        bars = pd.DataFrame(dict(date=calendar,open=100.,close=100.,volume=100.))
        if blocked:
            bars.loc[3,"open"] = bars.loc[3,"close"] = 110.
        if stop:
            bars.loc[4:,["open","close"]] = 94.
        prices = {"A": bars}
        factor = Factor("slow")
        trained = [(factor,1.,1,.1,1.,.1)]
        cfg = {"multifactor": {
            "universe":"u","benchmark":"u","factors":{"slow":{"weight":1}},
            "select":{"top_n":1,"rebalance_days":42,"rebalance_by_universe":{"u":interval}},
            "layers":{"enabled":layered,"slow":{"rebalance_days":interval},"base":{"top_n":1}},
            "backtest":{"start":str((calendar[0] if runner is wf else days[0]).date()),"end":str(days[-1].date())},
            "risk":{"stop_loss":.05 if stop else None,"take_profit":None,"target_vol":.15},
        }}
        attempts, selected, orders = [],[],[]
        def score(current, *args, **kw):
            i = days.get_loc(current["A"].date.iloc[-1])
            attempts.append(i)
            values = pd.Series({"A":1.})
            if i in missing:
                values = pd.Series(dtype=float) if i % 2 else pd.Series({"A":float("nan")})
            if values.notna().any():
                selected.append(i)
            return (values,{"slow":values}) if kw.get("return_factors_cs") else values

        with ExitStack() as mocks:
            for name,value in dict(load_factor=factor,get_index_constituents=["A"],get_batch_daily=prices,
                                   get_index_daily=pd.DataFrame(dict(date=calendar,nav=1.01**pd.RangeIndex(len(calendar))))).items():
                mocks.enter_context(patch.object(runner,name,return_value=value))
            mocks.enter_context(patch.object(runner,"composite_score",side_effect=score))
            if runner is wf:
                for name,value in (("_build_series_caches",{}),("describe_index_constituents",{})):
                    mocks.enter_context(patch.object(wf,name,return_value=value))
                mocks.enter_context(patch.object(wf,"_train_factor_directions",
                                                 side_effect=[[] if w in inactive else trained for w in range(20)]))
                result=wf.run_walk_forward(cfg,train_days=2,test_days=5,step_days=step,attribution=True,verbose=False)
                if not layered:
                    orders=[days.get_loc(r["date"]) for r in result["attribution_log"].get("rebalance_orders",[])]
            else:
                mult=portfolio.vol_relative_weights
                def at_open(syms, date, *args, **kw):
                    orders.append(days.get_loc(date))
                    return mult(syms,date,*args,**kw)
                mocks.enter_context(patch.object(portfolio,"vol_relative_weights",side_effect=at_open))
                runner.run_portfolio_backtest(cfg,verbose=False)
        return attempts, selected, orders

    def test_exact_intervals_across_weekends_missing_market_day_and_windows(self):
        for n in (1,3,10):
            for runner in (wf,portfolio):
                with self.subTest(n=n,runner=runner.__name__):
                    attempted,selected,orders=self.exercise(runner,n,blocked=True)
                    self.assertEqual(attempted,list(range(0,20,n)))
                    self.assertEqual(orders,[d+1 for d in selected if d+1<20])

    def test_missing_ranking_retries_next_close_without_an_empty_order(self):
        for runner in (wf,portfolio):
            with self.subTest(runner=runner.__name__):
                attempts,selected,orders=self.exercise(runner,3,missing={3,4})
                self.assertEqual(attempts,[0,3,4,5,8,11,14,17])
                self.assertEqual(selected,[0,5,8,11,14,17])
                self.assertEqual(orders,[1,6,9,12,15,18])

    def test_unavailable_model_cancels_and_restores_schedule_for_each_path(self):
        for layered in (False,True):
            with self.subTest(layered=layered):
                _,selected,orders=self.exercise(wf,4,inactive={1},layered=layered)
                self.assertEqual(selected,[0,4,10,14,18])
                if not layered:
                    self.assertEqual(orders,[1,11,15,19])

    def test_window_gap_expires_the_previous_close_order(self):
        for layered in (False,True):
            with self.subTest(layered=layered):
                _,selected,orders=self.exercise(wf,4,layered=layered,step=7)
                self.assertEqual(selected,[0,4,7,11,14,18])
                if not layered:
                    self.assertEqual(orders,[1,8,15])

    def test_stop_out_does_not_restart_the_clock(self):
        for runner in (wf,portfolio):
            with self.subTest(runner=runner.__name__):
                _,_,orders=self.exercise(runner,4,stop=True)
                self.assertEqual(orders,[1,5,9,13,17])
