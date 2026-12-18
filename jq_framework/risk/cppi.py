"""按组合净值逐日计算恒定比例组合保险（CPPI）的仓位系数。

前一日净值超出保护底线的部分构成安全垫。用安全垫占净值的比例乘以
放大系数，再限制到 [w_min, w_max]。启用高水位锁定时，底线随净值新高上移。

系数作用在当日组合收益上，非调仓日也要更新。它不改变个股间的相对权重。
底线以下使用 w_min，若下限为零，组合可能长期保持空仓。

高水位由实例保存，跨窗口顺序更新。同一个实例不可同时用于多个独立回测。
"""
from __future__ import annotations

import numpy as np


class CPPITimer:
    """CPPI 仓位缩放器：回测中逐日 update(nav) 实时算总仓位系数 w。

    用法：
        timer = CPPITimer(cfg)       # cfg=None 或 cppi.enabled=false → no-op（恒返 1.0）
        w = timer.update(nav_t)      # 回测主循环每日调用，nav_t=t-1 收盘净值
        port_ret *= w                # 缩总仓位，现金 (1-w) 收益为 0

    门控：enabled=false 时 update 恒返 1.0（零开销，不破回归门，与 MarketTimer/intraday_filter 同范式）。
    状态（hwm/v0）跨窗口延续：run_walk_forward 内创建一次，nav 跨窗口累积不重置（walk_forward.py:485），
    CPPI 的 hwm 也必须跨窗口延续，否则每窗口 hwm 重置破坏 HWM 锁语义。
    """

    def __init__(self, cfg: dict | None = None):
        """cfg: multifactor.cppi 字典（config.yaml）。None 或 enabled=false → no-op。"""
        cfg = cfg or {}
        self.enabled = bool(cfg.get("enabled", False))
        self.floor_pct = float(cfg.get("floor_pct", 0.75))
        self.m_multiplier = float(cfg.get("m_multiplier", 4.0))
        self.w_max = float(cfg.get("w_max", 1.0))
        self.w_min = float(cfg.get("w_min", 0.20))
        self.lock_high_water = bool(cfg.get("lock_high_water", True))
        # 运行态
        self.v0: float | None = None      # 初始净值基准（lock_high_water=False 时 floor=v0×floor_pct）
        self.hwm: float | None = None     # 历史最高净值（lock_high_water=True 时 floor=hwm×floor_pct）
        # 诊断
        self._n_calls = 0
        self._w_sum = 0.0
        self._w_min_seen = self.w_max
        self._w_max_seen = self.w_min

    def update(self, nav_t: float) -> float:
        """用 t-1 收盘净值 nav_t 算 t 日总仓位系数 w（无未来函数）。

        enabled=false → 恒返 1.0（no-op）。nav_t<=0 → 返回 w_min（净值归零保守最低仓）。
        首次调用初始化 v0 与 hwm 为 nav_t。
        """
        if not self.enabled:
            return 1.0
        if nav_t is None or not np.isfinite(nav_t) or nav_t <= 0:
            return self.w_min
        if self.v0 is None:
            self.v0 = nav_t
        if self.hwm is None:
            self.hwm = nav_t
        else:
            self.hwm = max(self.hwm, nav_t)
        base = self.hwm if self.lock_high_water else self.v0
        floor = base * self.floor_pct
        cushion = max(nav_t - floor, 0.0)
        w = cushion / nav_t * self.m_multiplier
        w = float(np.clip(w, self.w_min, self.w_max))
        # 诊断累计
        self._n_calls += 1
        self._w_sum += w
        self._w_min_seen = min(self._w_min_seen, w)
        self._w_max_seen = max(self._w_max_seen, w)
        return w

    def get_multiplier(self, nav_t: float) -> float:
        """与 MarketTimer 同名接口（集成点统一调用），内部走 update 实时路径。

        MarketTimer.get_multiplier(date) 是查表（依赖外生指数预计算）；
        CPPI 无法查表（依赖内生 nav），故此接口直接转发 update(nav_t)。
        """
        return self.update(nav_t)

    def coverage(self) -> tuple[int, float, float, float]:
        """诊断：返回 (调用次数, 平均仓位, 最低仓位, 最高仓位)。未启用返 (0,1,1,1)。"""
        if not self.enabled or self._n_calls == 0:
            return (0, 1.0, 1.0, 1.0)
        n = self._n_calls
        return (n, self._w_sum / n, self._w_min_seen, self._w_max_seen)


def _smoke():
    """单元烟测：构造已知 nav 序列验证 update 行为，并对照 overlay_cppi.py 口径校准。"""
    # 场景：起始1.0 → 深跌到0.4 → 反弹到0.8 → 新高到1.5
    navs = [1.0, 0.7, 0.4, 0.8, 1.5]
    t = CPPITimer({"enabled": True, "floor_pct": 0.75, "m_multiplier": 4.0,
                   "w_max": 1.0, "w_min": 0.20, "lock_high_water": True})
    ws = [t.update(v) for v in navs]
    print("navs :", navs)
    print("w    :", [f"{w:.3f}" for w in ws])
    # 手算校验
    # t0: v0=hwm=1.0, floor=0.75, cushion=0.25, w=0.25/1.0*4=1.0 → clip 1.0
    # t1: nav=0.7, hwm=1.0, floor=0.75, cushion=0, w=0 → clip w_min=0.20 (cash-lock 修复)
    # t2: nav=0.4, hwm=1.0, floor=0.75, cushion=0, w=0 → 0.20
    # t3: nav=0.8, hwm=1.0, floor=0.75, cushion=0.05, w=0.05/0.8*4=0.25 → 0.25
    # t4: nav=1.5, hwm=1.5, floor=1.125, cushion=0.375, w=0.375/1.5*4=1.0 → 1.0 (HWM 锁：floor 随新高升)
    expected = [1.0, 0.20, 0.20, 0.25, 1.0]
    ok = all(abs(w - e) < 1e-9 for w, e in zip(ws, expected))
    print("expected:", expected, "PASS" if ok else "FAIL")
    assert ok, f"w mismatch: {ws} vs {expected}"
    cov = t.coverage()
    print(f"coverage: n={cov[0]} avg={cov[1]:.3f} min={cov[2]:.3f} max={cov[3]:.3f}")

    # no-op 门控
    t0 = CPPITimer({"enabled": False})
    assert all(t0.update(v) == 1.0 for v in navs), "disabled must return 1.0"
    print("no-op: PASS")

    # 对照 overlay_cppi.py:simulate_cppi 口径（逐日 w 序列应一致）
    try:
        import pandas as pd
        from overlay_cppi import simulate_cppi
        nav_series = pd.Series(navs)
        v_sim, w_sim = simulate_cppi(nav_series, floor_pct=0.75, m_multiplier=4.0,
                                     w_max=1.0, w_min=0.20, lock_high_water=True)
        # simulate_cppi: w[0] 在 lock_high_water=True 时设为 w_max=1.0，w[1:] 逐日算
        # CPPITimer.update: 每次调用算一次 w（含首点用 nav 自身初始化 hwm）
        # 首点口径：simulate w[0]=1.0(w_max)；timer w[0] 用 nav[0]=1.0 算得 1.0，一致
        # 后续点：simulate w[t] 用 V[t-1]；timer.update(navs[t-1]) 用 navs[t-1]，
        # 但 timer 是顺序调用 navs[0..4]，simulate 的 V[t-1] 是仿真净值非原始 nav。
        # 两者口径不同（timer 喂原始 nav 序列 vs simulate 喂满仓 nav 算仿真 V），
        # 故只在"满仓 nav 即原始 nav"的简化下可比——此处仅校验首点 w[0]=1.0 一致，
        # 该检查仅覆盖构造的净值序列。
        print(f"simulate_cppi w[0]={w_sim.iloc[0]:.3f} vs timer w[0]={ws[0]:.3f} "
              f"{'match' if abs(w_sim.iloc[0] - ws[0]) < 1e-9 else 'DIFFER(口径差异,见注释)'}")
    except ImportError:
        print("overlay_cppi 不可导入，跳过交叉校验（非阻断）")
    print("ALL PASS")


if __name__ == "__main__":
    _smoke()
