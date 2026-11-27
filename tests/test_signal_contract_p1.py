"""P1-11/12/13 回归：涨停口径收敛+相邻交易日检查 / 基本面注入降级不再静默 /
模型合同门禁补 universe 与 industry_neutral。

全部夹具用 2 位小数真实形态价格；临时目录在仓库根下（CacheTempMixin）。
运行：python3 -m unittest tests.test_signal_contract_p1 -v
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.cache_test_helpers import CacheTempMixin, mkdf
from jq_framework.backtest.limits import close_limit_up
from jq_framework.signals import ml_model_store as MS


def _mkcfg(universe="csi500", industry_neutral=False, models_dir=None,
           min_fund_cov=None):
    cfg = {"multifactor": {
        "universe": universe,
        "benchmark": "csi300",
        "industry_neutral": industry_neutral,
        "factors": {},
        "walk_forward": {"weighting": "static", "train_days": 252},
        "backtest": {"start": "2023-01-01"},
        "risk": {},
        "select": {"top_n": 2},
        "ml_serving": {"universe": universe, "horizon": 10},
    }, "data": {}}
    if models_dir is not None:
        cfg["multifactor"]["ml_serving"]["models_dir"] = str(models_dir)
    if min_fund_cov is not None:
        cfg["data"]["min_fundamental_coverage"] = min_fund_cov
    return cfg


class LimitUpConvergenceTests(unittest.TestCase):
    """P1-11：信号侧阈值收敛到 limits._limit_threshold（含 301 板、tol=0.001）。"""

    def test_main_board_true_limit_up_detected(self):
        # 20.00 → 21.99 = +9.95%（qfq 舍入后的真涨停形态）
        self.assertTrue(close_limit_up("600000", 21.99, 20.00))

    def test_main_board_normal_gain_not_blocked(self):
        self.assertFalse(close_limit_up("600000", 21.80, 20.00))  # +9.0%

    def test_301_board_uses_20pct_not_10pct(self):
        # 旧信号侧漏 301 板（按 0.095 判）：+12% 被误封。新口径 20% 板放行。
        self.assertFalse(close_limit_up("301001", 22.40, 20.00))  # +12%
        self.assertTrue(close_limit_up("301001", 23.99, 20.00))   # +19.95%

    def test_star_board_20pct(self):
        self.assertFalse(close_limit_up("688001", 22.40, 20.00))
        self.assertTrue(close_limit_up("688001", 23.99, 20.00))

    def test_invalid_prev_close_returns_false(self):
        self.assertFalse(close_limit_up("600000", 21.99, 0.0))
        self.assertFalse(close_limit_up("600000", 21.99, float("nan")))


class LimitUpAdjacencyTests(CacheTempMixin, unittest.TestCase):
    """P1-11：iloc[-2] 必须是市场上一交易日——停牌缺口/陈旧末行不得误封。"""

    def _run_signal(self, price_dfs):
        from jq_framework.signals import daily_portfolio as DP
        cfg = _mkcfg()
        syms = list(price_dfs)
        with mock.patch.object(DP, "get_index_constituents", return_value=syms), \
             mock.patch.object(DP, "get_batch_daily", return_value=price_dfs), \
             mock.patch.object(DP, "build_production_factors", return_value=[]), \
             mock.patch.object(DP, "composite_score",
                               return_value=pd.Series({s: 1.0 for s in syms})), \
             mock.patch.object(DP, "select_portfolio",
                               side_effect=lambda score, n, prev, buf: list(score.index[:n])), \
             mock.patch.object(DP, "_signal_weights",
                               side_effect=lambda target, *a, **k: {s: 1.0 / len(target) for s in target}):
            return DP.run_daily_portfolio(cfg, weighting="static", verbose=False,
                                          read_only=True, data_start="2023-01-01")

    def test_suspension_gap_and_stale_tail_not_blocked(self):
        d = pd.bdate_range("2023-06-01", periods=5)  # d0..d4 连续交易日
        flat = [20.00] * 4
        dfs = {
            # 正常主板真涨停 +9.95% → 封
            "600000": mkdf(d, flat + [21.99]),
            # 停牌 3 天后复牌补涨 +30%（iloc[-2]=d0，跨缺口）→ 不得封
            "600001": mkdf([d[0], d[4]], [20.00, 26.00]),
            # 301 板 +12%（20% 板）→ 不得封
            "301001": mkdf(d, flat + [22.40]),
            # 科创板真涨停 +19.95% → 封
            "688001": mkdf(d, flat + [23.99]),
            # 末行停在 d2（停牌中），d2 大涨 +30% → 不得持续误封
            "600002": mkdf(d[:3], [20.00, 20.00, 26.00]),
        }
        result = self._run_signal(dfs)
        self.assertEqual(result["limit_up"], {"600000", "688001"})
        self.assertEqual(result["executable_weights"]["600000"], 0.0)
        self.assertGreater(result["executable_weights"]["600001"], 0.0)


class _FakeFundFactor:
    is_fundamental = True
    name = "fake_ep"

    def set_fundamental_data(self, data):
        self.data = data


class FundamentalCoverageTests(CacheTempMixin, unittest.TestCase):
    """P1-12：基本面注入失败/覆盖不足——生产 fail-loud 带出口，read_only 降级留痕。"""

    def _build(self, cfg, fund_data, read_only, syms=None, exc=None):
        syms = syms or [f"6000{i:02d}" for i in range(10)]
        diag = {}
        target = "jq_framework.data.fetchers.fetcher_fundamental.build_fundamental_data"
        side = exc if exc is not None else (lambda *a, **k: fund_data)
        with mock.patch.object(MS, "load_factor", return_value=_FakeFundFactor()), \
             mock.patch.object(MS, "_production_factor_specs",
                               return_value=[{"module": "x", "class": "Y", "params": {}}]), \
             mock.patch(target, side_effect=side):
            factors = MS.build_production_factors(cfg, syms=syms, verbose=False,
                                                  read_only=read_only, diag=diag)
        return factors, diag

    def test_low_coverage_production_fails_with_exit_command(self):
        cfg = _mkcfg()
        fund = {f"6000{i:02d}": (mkdf(["2023-06-01"], [10.0]) if i < 5 else pd.DataFrame())
                for i in range(10)}
        with self.assertRaises(SystemExit):
            self._build(cfg, fund, read_only=False)

    def test_low_coverage_read_only_degrades_with_diag(self):
        cfg = _mkcfg()
        fund = {f"6000{i:02d}": (mkdf(["2023-06-01"], [10.0]) if i < 5 else pd.DataFrame())
                for i in range(10)}
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            _, diag = self._build(cfg, fund, read_only=True)
        self.assertTrue(diag.get("degraded"))
        self.assertEqual(diag["fundamental_coverage"]["ok"], 5)
        self.assertIn("prewarm_cache.py --fundamental", err.getvalue())

    def test_threshold_zero_accepts_degradation_but_records(self):
        cfg = _mkcfg(min_fund_cov=0)
        fund = {f"6000{i:02d}": pd.DataFrame() for i in range(10)}
        _, diag = self._build(cfg, fund, read_only=False)
        self.assertFalse(diag.get("degraded", False))
        self.assertEqual(diag["fundamental_coverage"]["coverage"], 0.0)

    def test_full_coverage_passes(self):
        cfg = _mkcfg()
        fund = {f"6000{i:02d}": mkdf(["2023-06-01"], [10.0]) for i in range(10)}
        _, diag = self._build(cfg, fund, read_only=False)
        self.assertFalse(diag.get("degraded", False))
        self.assertEqual(diag["fundamental_coverage"]["coverage"], 1.0)

    def test_fetch_exception_production_fails_read_only_degrades(self):
        cfg = _mkcfg()
        with self.assertRaises(SystemExit):
            self._build(cfg, {}, read_only=False, exc=RuntimeError("source down"))
        _, diag = self._build(cfg, {}, read_only=True, exc=RuntimeError("source down"))
        self.assertTrue(diag.get("degraded"))

    def test_industry_failure_production_fails_with_industry_flag(self):
        cfg = _mkcfg(industry_neutral=True)
        target = "jq_framework.data.fetchers.fetcher.get_stock_industry_map"
        err = io.StringIO()
        with mock.patch.object(MS, "load_factor", return_value=_FakeFundFactor()), \
             mock.patch.object(MS, "_production_factor_specs",
                               return_value=[{"module": "x", "class": "Y", "params": {}}]), \
             mock.patch(target, side_effect=RuntimeError("industry down")):
            with contextlib.redirect_stderr(err):
                with self.assertRaises(SystemExit) as ctx:
                    MS.build_production_factors(cfg, syms=[], verbose=False, read_only=False)
        self.assertEqual(ctx.exception.code, 1)
        msg = err.getvalue()
        self.assertIn("prewarm_cache.py --industry", msg)
        # 复审 B-P2-3：关闭开关的出口必须连带重训指引（只改 config 不重训会被
        # 加载门 1c 拒绝，形成死循环）。
        self.assertIn("private/experiments/train_ml_daily.py", msg)

    def test_industry_context_records_actual_result_not_intent(self):
        # 复审 B-P1-1：read_only 降级跳过中性化时上下文必须记 False（实际结果），
        # 否则 save_model_artifact 补记的 meta 撒谎、加载门放行偏斜模型。
        cfg = _mkcfg(industry_neutral=True)
        target = "jq_framework.data.fetchers.fetcher.get_stock_industry_map"

        class _PlainFactor:
            name = "mom"
            industry_neutral = False

            def set_industry_map(self, m):
                self.industry_map = m

        old = MS._LAST_INDUSTRY_NEUTRAL
        try:
            with mock.patch.object(MS, "load_factor", return_value=_PlainFactor()), \
                 mock.patch.object(MS, "_production_factor_specs",
                                   return_value=[{"module": "x", "class": "Y", "params": {}}]), \
                 mock.patch(target, side_effect=RuntimeError("industry down")), \
                 contextlib.redirect_stderr(io.StringIO()):
                MS.build_production_factors(cfg, syms=[], verbose=False, read_only=True)
            self.assertIs(MS._LAST_INDUSTRY_NEUTRAL, False)
            with mock.patch.object(MS, "load_factor", return_value=_PlainFactor()), \
                 mock.patch.object(MS, "_production_factor_specs",
                                   return_value=[{"module": "x", "class": "Y", "params": {}}]), \
                 mock.patch(target, return_value={"600000": "银行"}):
                MS.build_production_factors(cfg, syms=[], verbose=False, read_only=True)
            self.assertIs(MS._LAST_INDUSTRY_NEUTRAL, True)
        finally:
            MS._LAST_INDUSTRY_NEUTRAL = old


class ZeroFillTraceTests(unittest.TestCase):
    """P1-12：整列 NaN→0 填充必须留痕（每特征每进程一次，不刷热路径日志）。"""

    def setUp(self):
        from jq_framework.factors import composite_ml as CM
        self.CM = CM
        CM._ZERO_FILL_WARNED.clear()

    def test_all_nan_column_warns_once(self):
        class NanFactor:
            name = "value_ep"
            def calc_cross_section(self, price_dfs, series_cache=None):
                return pd.Series({s: np.nan for s in price_dfs})
        dfs = {"600000": mkdf(["2023-06-01"], [10.0]),
               "600001": mkdf(["2023-06-01"], [11.0])}
        factors = [(NanFactor(), 1.0)]
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            X, syms = self.CM._build_feature_matrix(dfs, factors, ["value_ep"])
            self.CM._build_feature_matrix(dfs, factors, ["value_ep"])
        self.assertTrue(np.all(X == 0.0))
        self.assertEqual(err.getvalue().count("FEATURE DEGRADED"), 1)
        self.assertIn("value_ep", err.getvalue())


def _tiny_lgb():
    import lightgbm as lgb
    X = np.arange(40, dtype=float).reshape(20, 2)
    y = X[:, 0] * 0.1
    ds = lgb.Dataset(X, label=y)
    return lgb.train({"objective": "regression", "num_leaves": 3, "verbose": -1,
                      "min_data_in_leaf": 1}, ds, num_boost_round=2)


class ModelContractGateTests(CacheTempMixin, unittest.TestCase):
    """P1-13：universe / industry_neutral 纳入合同门禁，拒绝须带可执行出口。"""

    def setUp(self):
        super().setUp()
        self.models_dir = self.tmp / "models"
        self._old_ctx = MS._LAST_INDUSTRY_NEUTRAL
        MS._LAST_INDUSTRY_NEUTRAL = None

    def tearDown(self):
        MS._LAST_INDUSTRY_NEUTRAL = self._old_ctx
        super().tearDown()

    def _save(self, meta_extra):
        meta = {"horizon": 10, "data_end": "2023-06-30", "factor_specs": [],
                "universe": "csi500", **meta_extra}
        return MS.save_model_artifact(_tiny_lgb(), ["f1"], meta, str(self.models_dir))

    def _load(self, cfg):
        return MS.load_model_artifact(cfg, available_dates=None)

    def test_universe_mismatch_refused_with_two_exits(self):
        self._save({})
        cfg = _mkcfg(universe="csi1000", models_dir=self.models_dir)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit):
                self._load(cfg)
        msg = err.getvalue()
        self.assertIn("private/experiments/train_ml_daily.py", msg)  # 出口①重训（真实训练器路径）
        self.assertIn("ml_serving.universe=csi500", msg)  # 出口②改回配置

    def test_universe_mismatch_follow_guidance_then_pass(self):
        # C/D 类出口合同：照指引改回配置一次 → 重跑必过
        self._save({})
        cfg = _mkcfg(universe="csi1000", models_dir=self.models_dir)
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                self._load(cfg)
        cfg["multifactor"]["ml_serving"]["universe"] = "csi500"
        model, feats, meta = self._load(cfg)
        self.assertEqual(feats, ["f1"])

    def test_universe_match_passes(self):
        self._save({})
        cfg = _mkcfg(universe="csi500", models_dir=self.models_dir)
        _, _, meta = self._load(cfg)
        self.assertEqual(meta["universe"], "csi500")

    def test_missing_universe_warns_not_refuses(self):
        d = self._save({})
        meta = json.loads((d / "meta.json").read_text())
        del meta["universe"]
        (d / "meta.json").write_text(json.dumps(meta))
        cfg = _mkcfg(models_dir=self.models_dir)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self._load(cfg)
        self.assertIn("未记录 universe", err.getvalue())

    def test_industry_neutral_flip_refused(self):
        self._save({"industry_neutral": False})
        cfg = _mkcfg(industry_neutral=True, models_dir=self.models_dir)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit):
                self._load(cfg)
        self.assertIn("industry_neutral", err.getvalue())

    def test_industry_neutral_missing_with_current_true_refused(self):
        self._save({})  # 旧 artifact 无此键
        cfg = _mkcfg(industry_neutral=True, models_dir=self.models_dir)
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                self._load(cfg)

    def test_industry_neutral_missing_with_current_false_passes(self):
        self._save({})
        cfg = _mkcfg(industry_neutral=False, models_dir=self.models_dir)
        self._load(cfg)

    def test_save_records_industry_neutral_from_assembly_context(self):
        # 训练器（submodule）meta 不含此键：装配上下文补记，重训出口不死路
        MS._LAST_INDUSTRY_NEUTRAL = True
        d = self._save({})
        meta = json.loads((d / "meta.json").read_text())
        self.assertIs(meta["industry_neutral"], True)
        cfg = _mkcfg(industry_neutral=True, models_dir=self.models_dir)
        self._load(cfg)  # 重训后合同一致 → 过


class SharedVolWeightsTests(unittest.TestCase):
    """P1-10：权重归一化收进 execution.vol_relative_weights，三处共享。"""

    class _Risk:
        def __init__(self, mults, fail=()):
            self._m, self._fail = mults, set(fail)

        def vol_weight_multiplier(self, sym, date, dfs):
            if sym in self._fail:
                raise RuntimeError("no data")
            return self._m[sym]

    def test_formula_matches_legacy_engine_and_signal_copies(self):
        from jq_framework.backtest.execution import vol_relative_weights
        rng = np.random.default_rng(7)
        for _ in range(50):
            syms = [f"6000{i:02d}" for i in range(6)]
            m = {s: float(rng.uniform(0.2, 3.0)) for s in syms}
            got = vol_relative_weights(syms, "2023-06-30", {}, self._Risk(m))
            # 旧引擎副本公式
            total = sum(m.values()) or 1.0
            eng = {s: (1.0 / len(syms)) * m[s] / (total / len(syms)) for s in syms}
            # 旧信号副本公式（正乘数前提下代数等价）
            sig_total = sum(v for v in m.values() if v > 0) or float(len(syms))
            sig = {s: max(m[s], 0.0) / sig_total for s in syms}
            for s in syms:
                self.assertAlmostEqual(got[s], eng[s], places=12)
                self.assertAlmostEqual(got[s], sig[s], places=12)
            self.assertAlmostEqual(sum(got.values()), 1.0, places=12)

    def test_engine_policy_raises_signal_policy_falls_back(self):
        from jq_framework.backtest.execution import vol_relative_weights
        risk = self._Risk({"a": 2.0, "b": 1.0}, fail=["b"])
        with self.assertRaises(RuntimeError):
            vol_relative_weights(["a", "b"], "2023-06-30", {}, risk)
        got = vol_relative_weights(["a", "b"], "2023-06-30", {}, risk,
                                   fallback_on_error=1.0)
        self.assertAlmostEqual(got["a"], 2.0 / 3.0, places=12)
        self.assertAlmostEqual(got["b"], 1.0 / 3.0, places=12)

    def test_empty_target_returns_empty(self):
        from jq_framework.backtest.execution import vol_relative_weights
        self.assertEqual(vol_relative_weights([], "2023-06-30", {}, self._Risk({})), {})

    def test_signal_side_uses_shared_helper(self):
        # 钉住接线：_signal_weights 必须委托共享实现（防第三份副本复活）
        from jq_framework.signals import daily_portfolio as DP
        with mock.patch.object(DP, "vol_relative_weights",
                               return_value={"a": 1.0}) as m:
            out = DP._signal_weights(["a"], {}, mock.Mock(), "2023-06-30")
        self.assertEqual(out, {"a": 1.0})
        m.assert_called_once()
        self.assertEqual(m.call_args.kwargs.get("fallback_on_error"), 1.0)


if __name__ == "__main__":
    unittest.main()