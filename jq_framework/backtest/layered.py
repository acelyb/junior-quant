"""Opening settlement and valuation for independent stock layers."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math

import pandas as pd

from jq_framework.backtest import execution
from jq_framework.risk.manager import RiskManager

_Fill = tuple[str, str, float, float, str]
_Book = dict[str, execution.StockPosition]


@dataclass
class Layer:
    """Track a layer's share of account NAV and weights within that layer."""

    share: float
    holdings: _Book = field(default_factory=dict)
    deferred: dict[str, float] = field(default_factory=dict)
    liquidating: bool = False


@dataclass
class _Plan:
    """Tradable orders in units of the layer's pre-fee opening value."""

    layer: Layer
    positions: _Book
    reductions: dict[str, float]
    fills: list[_Fill]
    budget: float
    reinvest_only: bool
    scale: float = 1.0
    fee: float = 0.0


@dataclass
class Settlement:
    """Daily account movements before portfolio risk multipliers."""

    raw_return: float = 0.0
    cost: float = 0.0
    liquidated: float = 0.0
    legs: list[dict] = field(default_factory=list)
    rejected_buys: int = 0
    rejected_sells: int = 0
    exits: list[tuple[str, str, float, float]] = field(default_factory=list)
    fills: list[dict] = field(default_factory=list)


def weights(layers: dict[str, Layer]) -> dict[str, float]:
    """Combine separate positions in one symbol for return attribution."""
    result: dict[str, float] = defaultdict(float)
    for layer in layers.values():
        for symbol, position in layer.holdings.items():
            result[symbol] += layer.share * position["weight"]
    return dict(result)


def _external_fractions(
    plans: list[_Plan],
) -> dict[tuple[str, str], float]:
    """Net opposing basket trades only after both sides pass quote checks."""
    buys: dict[str, float] = defaultdict(float)
    sales: dict[str, float] = defaultdict(float)
    for plan in plans:
        for symbol, _, amount, _, reason in plan.fills:
            if reason == "rebalance":
                buys[symbol] += amount * plan.layer.share * plan.scale
            elif reason == "passive":
                sales[symbol] += amount * plan.layer.share
    fractions = {}
    for symbol in buys.keys() & sales.keys():
        bought, sold = buys[symbol], sales[symbol]
        # Only the larger side trades externally. Its total is the divisor.
        gross = max(bought, sold)
        fractions[symbol, "buy"] = max(bought - sold, 0.0) / gross
        fractions[symbol, "sell"] = max(sold - bought, 0.0) / gross
    return fractions


def _market_share(
    fractions: dict[tuple[str, str], float], trade: _Fill
) -> float:
    symbol, side, _, _, reason = trade
    if reason in ("passive", "rebalance"):
        return fractions.get((symbol, side), 1.0)
    # A stop and a subsequent purchase are separate risk decisions.
    return 1.0


def _price_orders(
    plans: list[_Plan], buy_fee: float, sell_fee: float
) -> dict[tuple[str, str], float]:
    """Reserve fees locally while matching concurrent orders across layers.

    The first pass starts with fee-free sizes. Less available cash can
    reduce purchases and therefore the matched portion of another sale.
    Reprice until the change is below rounding error in units of layer NAV.
    """
    for _ in range(64):
        fractions = _external_fractions(plans)
        difference = 0.0
        for plan in plans:
            buys = buy_cost = sell_cost = stop_cost = 0.0
            for trade in plan.fills:
                amount = trade[2]
                market = amount * _market_share(fractions, trade)
                if trade[1] == "buy":
                    buys += amount
                    buy_cost += market * buy_fee
                else:
                    sell_cost += market * sell_fee
                    if trade[4] != "passive":
                        stop_cost += market * sell_fee
            if buys:
                debit = stop_cost if plan.reinvest_only else sell_cost
                available = max(0.0, plan.budget - debit)
                scale = min(1.0, available / (buys + buy_cost))
                difference = max(difference, abs(scale - plan.scale))
                plan.scale = scale
            plan.fee = sell_cost + plan.scale * buy_cost
        if not fractions or difference <= 1e-15:
            return fractions
    raise ValueError("Layered opening fees did not converge")


def _mark(
    layers: dict[str, Layer],
    date: pd.Timestamp,
    prices: dict[str, pd.DataFrame],
    *,
    overnight: bool,
) -> tuple[float, list[dict]]:
    """Revalue fixed shares, including the relative size of each layer."""
    book = weights(layers)
    change, legs = execution.execution_returns(
        book if overnight else {},
        {} if overnight else book,
        date,
        prices,
        carry_missing=True,
    )
    if not math.isfinite(change) or change <= -1.0:
        raise ValueError("Layered valuation requires positive finite NAV")
    returns = {leg["symbol"]: leg["ret"] for leg in legs}
    for layer in layers.values():
        local = sum(
            p["weight"] * returns.get(s, 0.0) for s, p in layer.holdings.items()
        )
        layer.holdings = execution.revalue_stock_book(
            layer.holdings, local, legs
        )
        layer.share *= (1 + local) / (1 + change)
    return change, legs


def _plan_open(
    layer: Layer,
    basket: list[str] | None,
    date: pd.Timestamp,
    prices: dict[str, pd.DataFrame],
    risk: RiskManager,
    day: Settlement,
) -> _Plan:
    """Determine executable orders before charging net external fees."""
    target = None
    if layer.liquidating:
        target = {}
        risk = RiskManager(stop_loss=None, take_profit=None)
    elif basket is not None:
        target = {symbol: 1 / len(basket) for symbol in basket}

    positions, deferred, fills, _, rejected = execution.execute_stock_open(
        layer.holdings, target, layer.deferred, date, prices, risk, 0.0, 0.0
    )
    day.rejected_buys += rejected["buy"]
    if not layer.liquidating:
        day.rejected_sells += rejected["sell"]
    if target is not None:
        # Keep target order for the next turnover buffer, then blocked exits.
        positions = {
            s: positions[s]
            for s in dict.fromkeys([*target, *positions])
            if s in positions
        }
        cash = 1 - sum(p["weight"] for p in layer.holdings.values())
        budget = cash + sum(t[2] for t in fills if t[1] == "sell")
    else:
        # Ordinary reductions and idle cash never fund stop reinvestment.
        budget = sum(
            t[2] for t in fills if t[4] in ("stop_loss", "take_profit")
        )
    return _Plan(layer, positions, deferred, fills, budget, target is None)


def _settle(
    name: str,
    plan: _Plan,
    day: Settlement,
    fractions: dict[tuple[str, str], float],
    record: bool,
) -> None:
    """Pay costs from the originating layer and record actual quantities."""
    layer = plan.layer
    if not 0.0 <= plan.fee < 1.0:
        raise ValueError("Layer costs must leave positive opening NAV")
    day.cost += layer.share * plan.fee
    for trade in plan.fills:
        symbol, side, amount, price, reason = trade
        if side == "buy":
            position = plan.positions[symbol]
            retained = position["weight"] - amount
            amount *= plan.scale
            position["weight"] = retained + amount
        else:
            if layer.liquidating:
                day.liquidated += amount * layer.share
            prior = layer.holdings[symbol]
            if prior["weight"] == amount:
                day.exits.append((symbol, reason, price, prior["entry_price"]))
        if record:
            day.fills.append(
                {
                    "layer": name,
                    "symbol": symbol,
                    "side": side,
                    "price": price,
                    "weight": layer.share * amount,
                    "market_weight": (
                        layer.share * amount * _market_share(fractions, trade)
                    ),
                    "reason": reason,
                }
            )
    for position in plan.positions.values():
        position["weight"] /= 1 - plan.fee
    layer.holdings = plan.positions
    layer.deferred = plan.reductions
    layer.liquidating = layer.liquidating and bool(layer.holdings)
    layer.share *= 1 - plan.fee


def trade_day(
    layers: dict[str, Layer],
    baskets: dict[str, list[str] | None],
    date: pd.Timestamp,
    prices: dict[str, pd.DataFrame],
    risk: RiskManager,
    buy_fee: float,
    sell_fee: float,
    *,
    record: bool = False,
) -> Settlement:
    """Mark overnight, execute baskets, then carry closing positions forward.

    Args:
        layers: All layer accounts, updated in place.
        baskets: Pending targets by layer. None keeps prior reductions.
        date: Execution session.
        prices: Chronological daily bars by symbol.
        risk: Opening stop rules for active layers.
        buy_fee: Cost per unit of external purchases.
        sell_fee: Cost per unit of external sales.
        record: Include fills in units of pre-fee opening account NAV.

    Returns:
        Two-phase gross return, fees, attribution and execution diagnostics.

    Raises:
        ValueError: Invalid fees, nonpositive NAV or unstable order sizes.
    """
    execution.validate_stock_fees(buy_fee, sell_fee)
    day = Settlement()
    overnight, night_legs = _mark(layers, date, prices, overnight=True)
    plans = {
        name: _plan_open(layer, baskets[name], date, prices, risk, day)
        for name, layer in layers.items()
    }
    # A forced exit is one external sell per symbol, even for shared names.
    day.rejected_sells += len(
        {
            symbol
            for plan in plans.values()
            if plan.layer.liquidating
            for symbol in plan.reductions
        }
    )
    fractions = _price_orders(list(plans.values()), buy_fee, sell_fee)
    for name, plan in plans.items():
        _settle(name, plan, day, fractions, record)
    if not 0.0 <= day.cost < 1.0:
        raise ValueError("Account costs must leave positive opening NAV")
    for layer in layers.values():
        layer.share /= 1 - day.cost
    intraday, day_legs = _mark(layers, date, prices, overnight=False)
    day.raw_return = (1 + overnight) * (1 + intraday) - 1
    day.legs = night_legs + day_legs
    return day
