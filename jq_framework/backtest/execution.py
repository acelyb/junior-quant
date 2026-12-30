"""Execution-time return decomposition for open-auction stock backtests.

Signals are formed after the close of T and orders are executed at the open of
T+1.  A position that existed before the open earns the close-to-open return;
the post-trade position earns the open-to-close return.  Keeping this logic in
one pure function prevents the portfolio and walk-forward engines from
silently using different timing conventions.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
import math
from typing import TypeAlias, TypedDict

import numpy as np
import pandas as pd

from jq_framework.backtest.limits import is_tradeable
from jq_framework.risk.manager import RiskManager

_Date: TypeAlias = str | pd.Timestamp


def _finite_price(value: float) -> bool:
    """Check for nullable pandas scalars before converting to a boolean."""
    return bool(pd.notna(value) and np.isfinite(value))


def _last_mark(previous: pd.DataFrame) -> float | None:
    """Find the last price used when sessions without an open were skipped."""
    opens = previous["open"]
    closes = previous["close"]
    for i in range(len(previous) - 1, -1, -1):
        op = opens.iat[i]
        if _finite_price(op) and op > 0:
            close = closes.iat[i]
            return close if _finite_price(close) and close > 0 else op
    return None


def execution_returns(
    pre_positions: Mapping[str, Mapping | float],
    post_positions: Mapping[str, Mapping | float],
    date: _Date,
    price_lookup: Mapping[str, pd.DataFrame],
    *,
    carry_missing: bool = False,
) -> tuple[float, list[dict]]:
    """Return ``(raw_return, legs)`` for one open-to-close trading day.

    ``pre_positions`` are the weights immediately before the current open,
    while ``post_positions`` are the weights immediately after all open trades.
    Each leg uses weights at the start of that phase. With carry_missing,
    value missing bars at the last usable mark until an open is available.
    A missing or nonpositive close retains that day's valid open. Other
    callers keep their previous-row convention. Legs retain their original
    weights for attribution even after the book has been revalued.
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
        prev_close = (
            _last_mark(previous)
            if carry_missing
            else previous["close"].iloc[-1]
        )
        weight = float(
            info.get("weight", 0.0) if isinstance(info, Mapping) else info
        )
        if (
            prev_close is None
            or not _finite_price(op)
            or not _finite_price(prev_close)
            or op <= 0
            or prev_close <= 0
        ):
            continue
        ret = float(op / prev_close - 1.0)
        overnight += weight * ret
        legs.append(
            {
                "date": date,
                "symbol": symbol,
                "phase": "overnight",
                "weight": weight,
                "ret": ret,
            }
        )

    for symbol, info in post_positions.items():
        df = price_lookup.get(symbol)
        if df is None or df.empty:
            continue
        rows = df[df["date"] == date]
        if rows.empty:
            continue
        op = rows["open"].iloc[0]
        close = rows["close"].iloc[0]
        weight = float(
            info.get("weight", 0.0) if isinstance(info, Mapping) else info
        )
        if (
            not _finite_price(op)
            or not _finite_price(close)
            or op <= 0
            or (carry_missing and close <= 0)
        ):
            continue
        ret = float(close / op - 1.0)
        intraday += weight * ret
        legs.append(
            {
                "date": date,
                "symbol": symbol,
                "phase": "intraday",
                "weight": weight,
                "ret": ret,
            }
        )
    # The portfolio is marked at the open before trades, then at the close
    # after trades.  The two wealth changes therefore compound; adding them
    # would make an unchanged position differ from close/previous-close.
    return (1.0 + overnight) * (1.0 + intraday) - 1.0, legs


def vol_relative_weights(
    symbols: Iterable[str],
    date: _Date,
    price_lookup: Mapping[str, pd.DataFrame],
    risk: RiskManager,
    *,
    fallback_on_error: float | None = None,
) -> dict[str, float]:
    """信号与两种回测引擎共用的个股波动率相对权重（P1-10）。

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
    "分母剔除非正乘数"在此前提下代数等价。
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


class StockPosition(TypedDict):
    """Single-layer holding with its original entry basis."""

    weight: float
    entry_price: float
    entry_date: _Date


_Book = dict[str, StockPosition]
_Weights = Mapping[str, float]
_Fill = tuple[str, str, float, float, str]
_Report = tuple[_Book, dict[str, float], list[_Fill], float, dict[str, int]]


def opening_price(frame: pd.DataFrame | None, date: _Date) -> float | None:
    """Return a usable opening price before checking directional limits.

    The first bar sets the price. If volume is available, every bar for
    that date must report positive finite volume. A rejected quote blocks
    trading only. Valuation still uses the available prices.
    """
    if frame is None:
        return None
    rows = frame[frame["date"] == date]
    if rows.empty:
        return None
    for volume in rows.get("volume", ()):
        if pd.isna(volume) or not math.isfinite(volume) or volume <= 0:
            return None
    price = rows["open"].iloc[0]
    if not _finite_price(price) or price <= 0:
        return None
    return float(price)


def revalue_stock_book(
    book: _Book, phase_return: float, legs: list[dict]
) -> _Book:
    """Return end-of-phase weights without changing shares or cash.

    Args:
        book: Positions at the start of one overnight or intraday phase.
        phase_return: Raw portfolio return for that phase, before overlays.
        legs: Per-symbol returns from the same execution_returns call.

    Returns:
        Positions in units of ending NAV. An unquoted position retains its
        value but its weight still changes when the rest of the book moves.

    Raises:
        ValueError: The ending NAV multiplier is nonpositive or nonfinite.
    """
    growth = 1.0 + phase_return
    if not math.isfinite(growth) or growth <= 0.0:
        raise ValueError("Stock valuation requires positive finite NAV")
    returns = {leg["symbol"]: leg["ret"] for leg in legs}
    marked = {}
    for symbol, position in book.items():
        updated = position.copy()
        updated["weight"] *= (1.0 + returns.get(symbol, 0.0)) / growth
        marked[symbol] = updated
    return marked


def _remaining_weight(limit: float, held: float) -> float:
    """Exclude cancellation noise only when subtracting occupied weight."""
    # Revaluation and fee normalization can leave several rounding units
    # of apparent room. A fill of that size can seed later reinvestment.
    remaining = limit - held
    if held > 0.0 and remaining <= 8 * math.ulp(limit):
        return 0.0
    return remaining


class _OpenAuction:
    """Keep the mutable ledger and quote cache local to a single open."""

    def __init__(
        self,
        holdings: Mapping[str, StockPosition],
        date: _Date,
        prices: dict[str, pd.DataFrame],
    ) -> None:
        self.holdings = holdings
        self.date = date
        self.prices = prices
        self.positions = {s: p.copy() for s, p in holdings.items()}
        self.quotes: dict[str, float | None] = {}
        self.reductions: dict[str, float] = {}
        self.blocked_stops: set[str] = set()
        self.fills: list[_Fill] = []
        self.rejected = {"buy": 0, "sell": 0}

    def _fill_price(self, symbol: str, side: str) -> float | None:
        # Only the raw price can be shared between a sale and a new buy.
        if symbol not in self.quotes:
            self.quotes[symbol] = opening_price(
                self.prices.get(symbol), self.date
            )
        price = self.quotes[symbol]
        if price is None or not is_tradeable(
            symbol, self.date, self.prices, side
        ):
            self.rejected[side] += 1
            return None
        return price

    def _sell(self, symbol: str, desired: float, reason: str | None) -> float:
        """Return sold notional and carry only unfilled target reductions."""
        weight = self.positions[symbol]["weight"]
        quantity = weight if reason else weight - desired
        if quantity <= 0:
            return 0.0
        price = self._fill_price(symbol, "sell")
        if price is None:
            if reason:
                self.blocked_stops.add(symbol)
            if desired < weight:
                self.reductions[symbol] = desired
            return 0.0
        if reason or desired == 0:
            del self.positions[symbol]
        else:
            self.positions[symbol]["weight"] = desired
        self.fills.append(
            (symbol, "sell", quantity, price, reason or "passive")
        )
        return quantity

    def sell(
        self,
        target: _Weights | None,
        deferred_sales: _Weights,
        risk: RiskManager,
        reinvest_stop_loss: bool,
        reinvest_take_profit: bool,
    ) -> tuple[float, float]:
        """Return gross sales and the subset eligible for interim purchases."""
        sold = reinvestable = 0.0
        for symbol, position in self.holdings.items():
            desired = (
                target.get(symbol, 0.0)
                if target is not None
                else deferred_sales.get(symbol, position["weight"])
            )
            reason = risk.check_stop_for_date(
                symbol,
                self.date,
                self.prices,
                position["entry_price"],
                position["entry_date"],
            )
            quantity = self._sell(symbol, desired, reason)
            sold += quantity
            if (reason == "take_profit" and reinvest_take_profit) or (
                reason == "stop_loss" and reinvest_stop_loss
            ):
                reinvestable += quantity
        return sold, reinvestable

    def _buy_plan(
        self,
        target: _Weights | None,
        buy_fee: float,
        sell_cost: float,
        net_proceeds: float,
    ) -> tuple[float, dict[str, float]]:
        """Return the spending cap and relative demand before quote checks."""
        held = math.fsum(p["weight"] for p in self.positions.values())
        cash = max(0.0, _remaining_weight(1.0, held) - sell_cost)
        if target is None:
            budget = min(cash, net_proceeds) / (1.0 + buy_fee)
            return budget, {
                s: p["weight"]
                for s, p in self.positions.items()
                if budget > 0 and s not in self.reductions
            }

        # Frozen positions consume both cash and target exposure.
        room = _remaining_weight(math.fsum(target.values()), held)
        budget = min(cash / (1.0 + buy_fee), room)
        increases = {}
        for symbol, weight in target.items():
            position = self.positions.get(symbol)
            increases[symbol] = weight - (
                position["weight"] if position else 0.0
            )
        return budget, increases

    def buy(
        self,
        target: _Weights | None,
        eligible_buys: Collection[str] | None,
        buy_fee: float,
        sell_cost: float,
        net_proceeds: float,
    ) -> float:
        """Allocate cash among tradable orders and cap target increases."""
        budget, demand = self._buy_plan(
            target, buy_fee, sell_cost, net_proceeds
        )
        orders = []
        for symbol, weight in demand.items():
            if eligible_buys is not None and symbol not in eligible_buys:
                continue
            if weight > 0 and budget > 0 and symbol not in self.blocked_stops:
                price = self._fill_price(symbol, "buy")
                if price is not None:
                    orders.append((symbol, weight, price))
        requested = sum(weight for _, weight, _ in orders)
        if not requested:
            return 0.0
        scale = budget / requested
        if target is not None:
            scale = min(1.0, scale)
        reason = "rebalance" if target is not None else "stop_reinvest"
        bought = 0.0
        for symbol, weight, price in orders:
            amount = weight * scale
            if symbol not in self.positions:
                self.positions[symbol] = {
                    "weight": 0.0,
                    "entry_price": price,
                    "entry_date": self.date,
                }
            self.positions[symbol]["weight"] += amount
            self.fills.append((symbol, "buy", amount, price, reason))
            bought += amount
        return bought

    def settle(self, fee: float) -> _Report:
        """Express holdings against net NAV. The caller debits the fee once."""
        if not 0.0 <= fee < 1.0:
            raise ValueError("Trading costs must leave positive opening NAV")
        if fee:
            for position in self.positions.values():
                position["weight"] /= 1.0 - fee
        return self.positions, self.reductions, self.fills, fee, self.rejected


def _check_weights(field: str, weights: Iterable[float]) -> None:
    """Reject invalid long-only inputs before a reduction can oversell."""
    total = 0.0
    for weight in weights:
        if pd.isna(weight) or weight < 0:
            raise ValueError(f"{field} weights must be finite and nonnegative")
        total += weight
    if not math.isfinite(total):
        raise ValueError(f"{field} weights must have a finite sum")


def validate_stock_fees(buy_fee: float, sell_fee: float) -> None:
    """Reject nonfinite or negative fees and sales exhausting the proceeds."""
    if pd.isna(buy_fee) or not math.isfinite(buy_fee) or buy_fee < 0:
        raise ValueError("buy_fee must be finite and nonnegative")
    if pd.isna(sell_fee) or not 0.0 <= sell_fee < 1.0:
        raise ValueError("sell_fee must be in [0, 1)")


def execute_stock_open(
    holdings: Mapping[str, StockPosition],
    target: _Weights | None,
    deferred_sales: _Weights,
    date: _Date,
    prices: dict[str, pd.DataFrame],
    risk: RiskManager,
    buy_fee: float,
    sell_fee: float,
    *,
    reinvest_stop_loss: bool = True,
    reinvest_take_profit: bool = True,
    eligible_buys: Collection[str] | None = None,
) -> _Report:
    """Execute a single-layer opening auction without changing the input book.

    Args:
        holdings: Pre-trade weights, entry prices and entry dates by symbol.
        target: New weights replacing pending reductions. An empty basket
            liquidates all holdings. None leaves pending reductions in force.
        deferred_sales: Remaining target weights for previously blocked sales.
        date: Execution session.
        prices: Daily bars by symbol.
        risk: Stop evaluator. Calculation errors propagate to the caller.
        buy_fee: Cost per unit bought.
        sell_fee: Cost per unit sold.
        reinvest_stop_loss: Reinvest stop-loss proceeds between baskets.
        reinvest_take_profit: Reinvest take-profit proceeds between baskets.
        eligible_buys: Symbols allowed to buy, or None for no restriction.

    Returns:
        Post-fee positions, pending reductions, ordered fills, total fee and
        rejection counts by side. Each fill contains symbol, side, amount,
        opening price and reason. Amounts and fees use pre-fee opening NAV.

    Raises:
        ValueError: A rate or active weight is negative or nonfinite, the
            sell rate reaches 100%, or trading costs exhaust opening NAV.
    """
    validate_stock_fees(buy_fee, sell_fee)
    _check_weights("holdings", (p["weight"] for p in holdings.values()))
    if target is None:
        _check_weights("deferred_sales", deferred_sales.values())
    else:
        _check_weights("target", target.values())

    auction = _OpenAuction(holdings, date, prices)
    sold, reinvestable = auction.sell(
        target,
        deferred_sales,
        risk,
        reinvest_stop_loss,
        reinvest_take_profit,
    )
    sell_cost = sold * sell_fee
    bought = auction.buy(
        target,
        eligible_buys,
        buy_fee,
        sell_cost,
        reinvestable * (1.0 - sell_fee),
    )
    return auction.settle(sell_cost + bought * buy_fee)
