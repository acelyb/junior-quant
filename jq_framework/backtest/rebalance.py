"""调仓间隔以交易日序号计数，信号收盘与随后开盘各用各自的序号。"""


def rebalance_interval(select, universe):
    overrides = select.get("rebalance_by_universe") or {}
    return max(1, int(overrides.get(universe, select.get("rebalance_days", 1))))


def rebalance_due(session: int, last: int | None, interval: int) -> bool:
    return last is None or session - last >= interval
