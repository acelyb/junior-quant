"""Execution-time return decomposition for open-auction stock backtests.

Signals are formed after the close of T and orders are executed at the open of
T+1.  A position that existed before the open earns the close-to-open return;
the post-trade position earns the open-to-close return.  Keeping this logic in
one pure function prevents the portfolio and walk-forward engines from
silently using different timing conventions.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd


def execution_returns(
    pre_positions: Mapping[str, Mapping],
    post_positions: Mapping[str, Mapping],
    date,
    price_lookup: Mapping[str, pd.DataFrame],
) -> tuple[float, list[dict]]:
    """Return ``(raw_return, legs)`` for one open-to-close trading day.

    ``pre_positions`` are the weights immediately before the current open,
    while ``post_positions`` are the weights immediately after all open trades.
    Missing prices are skipped, matching the engines' existing missing-row
    behavior.  ``legs`` is a diagnostic/attribution payload.
    """
    overnight = 0.0
    intraday = 0.0
    legs: list[dict] = []
    for symbol, info in pre_positions.items():
        df = price_lookup.get(symbol)
        if df is None or df.empty:
            continue
        rows = df[df["date"] == date]
        previous = df[df["date"] < date]
        if rows.empty or previous.empty:
            continue
        op = rows["open"].iloc[0]
        prev_close = previous["close"].iloc[-1]
        weight = float(info.get("weight", 0.0) if isinstance(info, Mapping) else info)
        if not np.isfinite(op) or not np.isfinite(prev_close) or op <= 0 or prev_close <= 0:
            continue
        ret = float(op / prev_close - 1.0)
        overnight += weight * ret
        legs.append({"date": date, "symbol": symbol, "phase": "overnight",
                     "weight": weight, "ret": ret})

    for symbol, info in post_positions.items():
        df = price_lookup.get(symbol)
        if df is None or df.empty:
            continue
        rows = df[df["date"] == date]
        if rows.empty:
            continue
        op = rows["open"].iloc[0]
        close = rows["close"].iloc[0]
        weight = float(info.get("weight", 0.0) if isinstance(info, Mapping) else info)
        if not np.isfinite(op) or not np.isfinite(close) or op <= 0:
            continue
        ret = float(close / op - 1.0)
        intraday += weight * ret
        legs.append({"date": date, "symbol": symbol, "phase": "intraday",
                     "weight": weight, "ret": ret})
    # The portfolio is marked at the open before trades, then at the close
    # after trades.  The two wealth changes therefore compound; adding them
    # would make an unchanged position differ from close/previous-close.
    return (1.0 + overnight) * (1.0 + intraday) - 1.0, legs


def vol_relative_weights(
    symbols,
    date,
    price_lookup: Mapping[str, pd.DataFrame],
    risk,
    *,
    fallback_on_error: float | None = None,
) -> dict[str, float]:
    """个股波动率相对权重（Σmult>0 时和为 1）——信号/两回测引擎共享的唯一实现（P1-10）。

    此前三份独立副本（daily_portfolio._signal_weights / walk_forward /
    portfolio_runner）公式代数等价但异常路径已漂移：信号侧 try/except→1.0
    吞掉引擎侧会抛的异常。收进本模块后公式只有一份，异常政策由调用方显式
    声明而非藏在副本里：

    fallback_on_error=None（引擎缺省）：vol_weight_multiplier 抛异常向上传播
        （fail-loud，回测不静默换权重）。
    fallback_on_error=1.0（信号侧）：单票计算失败退化为等权乘数 1.0——日报
        不因单票数据缺口整体拒出，与既有信号行为逐字一致。

    公式与引擎原块逐字相同：target_w=1/n；total=Σmult（0 时兜底 1.0）；
    w_s = target_w × mult_s / (total/n) = mult_s / total。
    边界（复审 B-P2-7）：全部 mult=0 时兜底只防除零，权重和为 0——保留引擎
    "零乘数=零仓位"语义，不强行归一到 1。
    vol_weight_multiplier 内部已 clip 到正值，信号旧副本的 max(…,0) 钳位与
    "分母剔除非正乘数"在此前提下代数等价（二轮 200 组随机对照 0 差异）。
    不含组合目标波动/大盘择时/分钟过滤——那些是总仓位层，调用方另行串联。
    """
    syms = list(symbols)
    if not syms:
        return {}
    mults: dict[str, float] = {}
    for s in syms:
        try:
            mults[s] = float(risk.vol_weight_multiplier(s, date, price_lookup))
        except Exception:
            if fallback_on_error is None:
                raise
            mults[s] = float(fallback_on_error)
    target_w = 1.0 / len(syms)
    total_mult = sum(mults.values()) or 1.0
    avg_mult = total_mult / len(syms)
    return {s: target_w * mults[s] / avg_mult for s in syms}

