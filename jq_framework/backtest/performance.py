"""Performance of daily closing NAVs, with unit capital before the first session."""

import numpy as np
import pandas as pd


def _metrics(closes):
    # The initial balance is a drawdown peak and return denominator, not a trading day.
    path = np.concatenate(([1.0], closes))
    returns = path[1:] / path[:-1] - 1.0
    volatility = returns.std(ddof=1) if len(returns) > 1 else 0.0
    sharpe = ((returns.mean() * 252 - 0.02) / (volatility * np.sqrt(252))
              if volatility > np.finfo(float).eps else 0.0)
    drawdown = (path / np.maximum.accumulate(path) - 1.0).min()
    return path[-1] - 1.0, path[-1] ** (252 / len(returns)) - 1.0, drawdown, sharpe


def closing_nav_stats(
    nav_series: list[dict] | pd.DataFrame,
    bench_series: list[dict] | pd.DataFrame,
) -> dict:
    """Measure aligned daily closes, starting from unit capital before day one.

    Raises:
        ValueError: Sessions differ, repeat or run backwards.
    """
    nav = pd.DataFrame(nav_series)
    bench = pd.DataFrame(bench_series)
    if len(nav) != len(bench):
        raise ValueError('Portfolio and benchmark must cover the same sessions')
    if nav.empty:
        return dict(total_return=0., ann_return=0., bench_total=0., bench_ann=0., excess_annual=0.,
                    max_drawdown=0., sharpe=0., bench_sharpe=0., n_days=0)
    sessions = pd.Index(nav["date"])
    if not sessions.equals(pd.Index(bench["date"])):
        raise ValueError('Portfolio and benchmark dates must align')
    if not sessions.is_monotonic_increasing or not sessions.is_unique:
        raise ValueError("Closing dates must be strictly increasing")
    total, annual, drawdown, sharpe = _metrics(nav['nav'].to_numpy(dtype=float))
    bench_total, bench_annual, _, bench_sharpe = _metrics(bench['nav'].to_numpy(dtype=float))
    return dict(total_return=total, ann_return=annual, bench_total=bench_total, bench_ann=bench_annual,
                excess_annual=annual - bench_annual, max_drawdown=drawdown, sharpe=sharpe,
                bench_sharpe=bench_sharpe, n_days=len(nav))


def print_performance(result):
    print(f"  累计收益     : 组合 {result['total_return']:+.2%}  | 基准 {result['bench_total']:+.2%}")
    print(f"  年化收益     : 组合 {result['ann_return']:+.2%}  | 基准 {result['bench_ann']:+.2%}")
    print(f"  超额年化     : {result['excess_annual']:+.2%}")
    print(f"  最大回撤     : {result['max_drawdown']:.2%}")
    print(f"  夏普比率     : 组合 {result['sharpe']:.2f}  | 基准 {result['bench_sharpe']:.2f}")
