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

