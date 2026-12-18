"""计算过去 N 日收盘价与对数成交量的滚动相关性。

对应 Qlib Alpha158 的 CORR 算子。返回原始相关系数，方向由调用方确定。
"""
from __future__ import annotations

import pandas as pd
import numpy as np

from jq_framework.factors.base import FactorBase


class CorrFactor(FactorBase):
    name = "corr"
    process_method = "rank"

    def calc(self, df: pd.DataFrame) -> float | None:
        n = self.params.get("window", 10)
        if len(df) < n + 1:
            return None
        close = df["close"]
        logv = np.log(df["volume"] + 1)
        c = close.rolling(n, min_periods=n).corr(logv)
        v = c.iloc[-1]
        return None if (v is None or np.isnan(v)) else float(v)

    def calc_series(self, df: pd.DataFrame) -> pd.Series | None:
        """向量化：全历史一次算 rolling corr（无前视，全历史某日值==截断末值）。"""
        n = self.params.get("window", 10)
        if "date" in df.columns:
            df = df.set_index("date")
        close = df["close"]
        logv = np.log(df["volume"] + 1)
        return close.rolling(n, min_periods=n).corr(logv)
