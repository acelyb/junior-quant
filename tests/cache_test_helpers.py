"""缓存测试共享夹具：2 位小数舍入的真实形态价格 + 仓库内临时目录隔离。

Phase 8 测试真实化：合成价格必须 np.round(..., 2)——真实 A 股价格只有 2 位
小数，复权换算必然产生 ~1e-4 量级抖动；精确乘法夹具会让"容差过紧"类 bug
（P0-2 的 1e-12 复验）在测试里永远测不出来。
临时目录建在仓库根下（测试结束即删），快照根指向其内，不碰 data/cache。
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def mkdf(dates, close, volume: float = 1000.0) -> pd.DataFrame:
    """按收盘价构 OHLCV 帧（价格 2 位小数，volume 恒定便于桥接校验）。"""
    close = np.round(np.asarray(close, dtype=float), 2)
    return pd.DataFrame({
        "date": pd.to_datetime(dates).astype("datetime64[ns]"),
        "open": close,
        "high": np.round(close * 1.01, 2),
        "low": np.round(close * 0.99, 2),
        "close": close,
        "volume": np.full(len(close), volume),
    })


def wavy_prices(n: int, level: float = 10.0) -> np.ndarray:
    """真实形态波动价格（2 位小数），level 控制价位量级。"""
    return np.round(level + np.sin(np.arange(n) / 5.0) * level * 0.08, 2)


class CacheTempMixin:
    """unittest mixin：仓库内临时缓存目录 + 快照根隔离 + 环境清理。"""

    def setUp(self):
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory(prefix=".test_cache_", dir=str(ROOT))
        self.tmp = Path(self._tmp.name)
        self.cache_dir = str(self.tmp / "cache")
        self.cache_min_dir = str(self.tmp / "cache_min")
        self.cfg = {"cache_dir": self.cache_dir,
                    "cache_min_dir": self.cache_min_dir,
                    "max_cache_days": 1, "full_refresh_days": 30,
                    "minute_max_cache_days": 1,
                    "fetch_workers": 2, "minute_fetch_workers": 2}
        self._env_patch = {
            "QUANT_SNAPSHOTS_ROOT": str(self.tmp / "snapshots"),
        }
        self._old_env = {}
        for k, v in self._env_patch.items():
            self._old_env[k] = os.environ.get(k)
            os.environ[k] = v
        self._old_rev = os.environ.pop("QUANT_ACCEPT_REVISIONS", None)
        # cwd 切到临时目录：失败清单等相对路径产物（reports/）不污染仓库
        self._old_cwd = os.getcwd()
        os.chdir(self.tmp)

    def tearDown(self):
        os.chdir(self._old_cwd)
        for k, v in self._old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        if self._old_rev is not None:
            os.environ["QUANT_ACCEPT_REVISIONS"] = self._old_rev
        self._tmp.cleanup()
        super().tearDown()

    def write_cache(self, key: str, df: pd.DataFrame, cache_dir: str | None = None):
        from jq_framework.data.fetchers import fetcher as F
        p = F._cache_path(cache_dir or self.cache_dir, key)
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(p, index=False)
        return p

    def revisions_log(self, cache_dir: str | None = None) -> dict:
        import json
        p = Path(cache_dir or self.cache_dir) / ".revisions.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def bridges_log(self, cache_dir: str | None = None) -> dict:
        import json
        p = Path(cache_dir or self.cache_dir) / ".adjustment_bridges.json"
        return json.loads(p.read_text()) if p.exists() else {}