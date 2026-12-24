"""按固定因子方向进行股票组合回测，收盘选股，下一交易日开盘成交。

与单层走步回测共享开盘成交和市值换算。目标权重只用于下单，
未成交的卖单保留持仓，净值与费用按实际成交结算。
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from jq_framework.backtest.execution import (
    StockPosition,
    execute_stock_open,
    execution_returns,
    revalue_stock_book,
    vol_relative_weights,
)
from jq_framework.backtest.intraday_filter import (
    filter_by_amplitude,
    filter_by_open_strength,
    filter_by_volume,
)
from jq_framework.backtest.performance import (
    closing_nav_stats,
    print_performance,
)
from jq_framework.backtest.rebalance import rebalance_due, rebalance_interval
from jq_framework.data.fetchers.fetcher import (
    get_batch_daily,
    get_index_constituents,
    get_index_daily,
    get_index_real_daily,
    get_stock_industry_map,
)
from jq_framework.data.fetchers.fetcher_fundamental import (
    build_fundamental_data,
)
from jq_framework.factors import base as factor_base
from jq_framework.factors.composite import (
    composite_score,
    compute_turnover,
    load_factor,
    select_portfolio,
)
from jq_framework.risk.manager import RiskManager
from jq_framework.risk.timing import MarketTimer


def load_config(path: str | None = None, market: str | None = None) -> dict:
    """加载指定配置，未指定路径时使用框架的配置查找顺序。"""
    from jq_framework.config.loader import load_config as _framework_load
    return _framework_load(path, market)


def run_portfolio_backtest(
    cfg: dict,
    universe: str | None = None,
    verbose: bool = True,
    valid_min: dict[str, pd.DataFrame] | None = None,
) -> dict:
    """运行固定因子方向的股票组合回测。

    Args:
        cfg: 包含 multifactor 配置的字典。
        universe: 覆盖配置中的股票池，默认使用配置值。
        verbose: 是否输出加载进度和回测摘要。
        valid_min: 按股票代码索引的分钟行情，缺省时跳过开盘强度过滤。

    Returns:
        组合与基准绩效、期末实际持仓名单、费用率之和、调仓和风控统计。
    """
    mf = cfg["multifactor"]
    if 'indicator_snapshot' in mf:
        raise ValueError('Use read-only walk_forward for indicator snapshots')
    universe = universe or mf["universe"]
    bt = mf["backtest"]

    # 1. 获取成分股 + 基准成分股
    if verbose:
        print(f"获取 {universe} 成分股 ...")
    syms = get_index_constituents(universe)
    bench_name = mf.get("benchmark", "csi300")
    bench_syms = get_index_constituents(bench_name)

    # 2. 批量拉日线
    if verbose:
        print(f"拉取 {len(syms)} 只股票日线 ...")
    # 固定输入顺序，避免不同进程的集合遍历顺序影响样本排列。
    all_syms = sorted(set(syms + bench_syms))
    price_dfs = get_batch_daily(all_syms, start=bt["start"], progress=verbose)

    # 3. 取各股票交易日的并集。
    valid = {s: df for s, df in price_dfs.items() if not df.empty}
    if verbose:
        print(f"有效股票: {len(valid)}/{len(all_syms)}")
    all_dates = sorted(set().union(*[set(df["date"]) for df in valid.values()]))
    dates = [d for d in all_dates if pd.Timestamp(bt["start"]) <= d <= pd.Timestamp(bt["end"])]
    if verbose:
        print(f"回测区间: {dates[0].date()} -> {dates[-1].date()}, 共 {len(dates)} 个交易日")

    # 4. 加载因子
    factors = [(load_factor(spec), spec.get("weight", 1.0))
               for spec in mf["factors"].values()]

    for factor, _ in factors:
        factor_base.bind_factor_inputs(factor, universe)

    # 行业中性化（可选）：拉申万一级行业映射，注入各因子
    industry_neutral = mf.get("industry_neutral", False)
    industry_map = None
    if industry_neutral:
        if verbose:
            print("拉取申万一级行业映射（用于行业中性化）...")
        try:
            industry_map = get_stock_industry_map()
            for factor, _ in factors:
                factor.industry_neutral = True
                factor.set_industry_map(industry_map)
            if verbose:
                print(f"  行业映射: {len(industry_map)} 只股票")
        except Exception as e:
            if verbose:
                print(f"  行业映射拉取失败，跳过中性化: {e}")
            industry_neutral = False

    # 基本面因子数据注入（若有任何 is_fundamental 因子）：拉估值+财务并注入
    has_fund = any(getattr(f, "is_fundamental", False) for f, _ in factors)
    if has_fund:
        if verbose:
            print("拉取基本面数据（估值+财务）注入基本面因子 ...")
        fund_data = build_fundamental_data(all_syms, progress=verbose)
        for factor, _ in factors:
            factor.set_fundamental_data(fund_data)
        if verbose:
            ok = sum(v is not None and not v.empty for v in fund_data.values())
            print(f"  基本面数据: {ok}/{len(all_syms)} 只股票就绪")

    # 5. 逐日回测（次日开盘成交 + 风控）
    top_n = mf["select"]["top_n"]
    buffer = mf["select"].get("turnover_buffer", 0)
    # 两层合成配置（None/flat=逐字复现旧 flat 逻辑；twolevel=族内正交+族间风险预算）
    combine_cfg = {k: mf.get(k) for k in ("combine", "families", "orthogonalize")}
    # 交易成本（单边费率）
    cost_cfg = bt.get("cost", {})
    cost_buy = cost_cfg.get("commission", 0.00025) + cost_cfg.get("slippage", 0.001)
    cost_sell = (cost_cfg.get("commission", 0.00025) + cost_cfg.get("slippage", 0.001)
                 + cost_cfg.get("stamp_duty", 0.0005))

    # 风控管理器
    risk_cfg = mf.get("risk", {})
    risk = RiskManager(
        stop_loss=risk_cfg.get("stop_loss", 0.10),
        take_profit=risk_cfg.get("take_profit", 0.30),
        target_vol=risk_cfg.get("target_vol", 0.15),
        lookback=risk_cfg.get("lookback", 20),
        max_leverage=risk_cfg.get("max_leverage", 1.5),
    )

    # 大盘择时（RSRS 仓位乘数，默认关闭→no-op 恒 1.0 不破回归门）
    market_timer = MarketTimer(mf.get("market_timing", {}))

    # 持仓状态：{symbol: {"weight":权重, "entry_price":买入价, "entry_date":买入日}}
    holdings: dict[str, StockPosition] = {}
    deferred_sales: dict[str, float] = {}
    pending_trade: list[str] | None = None  # T日产生、T+1开盘执行的信号
    last_signal_session = None
    rebalance_days = rebalance_interval(mf["select"], universe)
    # 严格调仓研究按上一次有效信号计时，默认空仓后当晚重试。
    retry_when_empty = mf["select"].get("retry_when_empty", True)
    nav = 1.0
    bench_nav = 1.0
    nav_series = []
    bench_series = []
    turnovers = []
    total_cost = 0.0
    stop_count = {"stop_loss": 0, "take_profit": 0}
    vol_filtered = 0     # 放量执行层过滤净剔除数（诊断）
    vol_backfilled = 0   # 放量过滤兜底补回数（诊断）
    os_filtered = 0      # 开盘强度执行层过滤净剔除数（诊断，第二日内因子）
    os_backfilled = 0    # 开盘强度过滤兜底补回数（诊断）
    amp_filtered = 0  # 振幅过滤净剔除数
    amp_backfilled = 0   # 振幅过滤兜底补回数（诊断）

    # 预构建基准日收益（等权）
    bench_df = get_index_daily(bench_syms, {s: valid.get(s, pd.DataFrame()) for s in bench_syms},
                               start=bt["start"])
    bench_ret = bench_df.set_index("date")["nav"].pct_change() if not bench_df.empty else pd.Series(dtype=float)

    # 大盘择时乘数预算：用真实指数日线（需 high/low，合成基准不可用）一次性算好全部日期
    # 的 RSRS 仓位乘数 → 查表字典。默认关闭时 no-op 不拉数据。start 早于回测起点以保证
    # z-score 标准化窗口 M=600 有足够历史预热。起点取 max(回测起点前推 M×2 日历日, 2009-01-01)：
    # M≈600交易日≈2.4年，前推留足 RSRS 的 N+M 滚动回归预热余量；2009 为 csi300 真实指数可拉最早。
    if market_timer.enabled and dates:
        warmup_days = market_timer.m * 2
        idx_start = (dates[0] - pd.Timedelta(days=warmup_days)).strftime("%Y-%m-%d")
        idx_start = max(idx_start, "2009-01-01")
        idx_df = get_index_real_daily(bench_name, start=idx_start,
                                      end=dates[-1].strftime("%Y-%m-%d"))
        market_timer.build(idx_df)
        if verbose:
            cov = market_timer.coverage()
            print(f"  RSRS 大盘择时: 覆盖{cov[0]}天 均仓{cov[1]:.2f} 满仓{cov[3]*100:.0f}%")

    for i, date in enumerate(dates):
        overnight, night_legs = execution_returns(
            holdings, {}, date, valid, carry_missing=True
        )
        opening = revalue_stock_book(holdings, overnight, night_legs)

        # None keeps pending sales alive. An empty target sells everything.
        new_weights = None
        if pending_trade is not None:
            new_syms = pending_trade
            target_w = 1.0 / len(new_syms) if new_syms else 0
            new_weights = {s: target_w for s in new_syms}
            # 波动率加权：高波动个股降权，低波动个股加权，总仓位不变
            if risk.target_vol is not None and new_syms:
                # P1-10：权重归一化唯一实现（与 walk_forward/信号侧共享）
                new_weights = vol_relative_weights(new_syms, date, valid, risk)
            # 先定个股相对权重，再用市场择时乘数缩放目标总仓位。
            if market_timer.enabled and new_syms:
                market_mult = market_timer.get_multiplier(date)
                new_weights = {
                    s: w * market_mult for s, w in new_weights.items()
                }

        holdings, deferred_sales, fills, day_cost, _ = execute_stock_open(
            opening,
            new_weights,
            deferred_sales,
            date,
            valid,
            risk,
            cost_buy,
            cost_sell,
        )
        if new_weights is not None:
            # Preserve ranking for the turnover buffer. Blocked exits outside
            # the basket must remain in the account until actually sold.
            holdings = {
                s: holdings[s]
                for s in dict.fromkeys([*new_weights, *holdings])
                if s in holdings
            }
        pending_trade = None
        total_cost += day_cost
        for _, side, _, _, reason in fills:
            if side == "sell" and reason in stop_count:
                stop_count[reason] += 1

        intraday, day_legs = execution_returns(
            {}, holdings, date, valid, carry_missing=True
        )
        holdings = revalue_stock_book(holdings, intraday, day_legs)
        nav *= (1 + overnight) * (1 - day_cost) * (1 + intraday)
        br = bench_ret.get(date, 0.0) if not bench_ret.empty else 0.0
        if br is None or (isinstance(br, float) and np.isnan(br)):
            br = 0.0
        bench_nav *= (1 + br)
        nav_series.append({"date": date, "nav": nav})
        bench_series.append({"date": date, "nav": bench_nav})

        # 收盘信号只在下一交易日开盘执行。
        if (retry_when_empty and not holdings) or rebalance_due(i, last_signal_session, rebalance_days):
            current = {s: df[df["date"] <= date] for s, df in valid.items()
                       if (df["date"] <= date).any()}
            # 基准成分仅用于计算收益，打分前将范围限制到选股池。
            current = {s: d for s, d in current.items() if s in set(syms)}
            score = composite_score(current, factors, combine_cfg=combine_cfg)
            score = score.dropna()
            if score.empty:
                continue  # 没有名单，下一个收盘继续尝试
            new_syms = select_portfolio(score, top_n, list(holdings.keys()), buffer)
            # 执行层过滤：链式 volume_surge → open_strength（T 日收盘信号 → T+1 开盘成交）。
            # 换手率按过滤后的目标名单统计，费用另按实际成交计算。
            ifilt = mf.get("intraday_filter", {})
            vs_cfg = ifilt.get("volume_surge", {}) if ifilt.get("enabled") else {}
            if vs_cfg.get("enabled", True) and vs_cfg:
                new_syms, vstats = filter_by_volume(
                    new_syms, date, valid, top_n,
                    threshold=vs_cfg.get("threshold", 1.0),
                    window=vs_cfg.get("window", 20),
                    min_keep_ratio=vs_cfg.get("min_keep_ratio", 0.8),
                )
                vol_filtered += vstats["filtered"]
                vol_backfilled += vstats["backfilled"]
            # 第二因子（链式）：open_strength 用分钟 valid_min
            os_cfg = ifilt.get("open_strength", {}) if ifilt.get("enabled") else {}
            if os_cfg.get("enabled", False) and os_cfg and valid_min is not None:
                new_syms, ostats = filter_by_open_strength(
                    new_syms, date, valid_min, top_n,
                    threshold=os_cfg.get("threshold", 0.0),
                    window=os_cfg.get("window", 48),
                    min_keep_ratio=os_cfg.get("min_keep_ratio", 0.8),
                )
                os_filtered += ostats["filtered"]
                os_backfilled += ostats["backfilled"]
            # 第三因子（链式）：amplitude 用分钟 valid_min
            amp_cfg = ifilt.get("amplitude", {}) if ifilt.get("enabled") else {}
            if amp_cfg.get("enabled", False) and amp_cfg and valid_min is not None:
                new_syms, astats = filter_by_amplitude(
                    new_syms, date, valid_min, top_n,
                    threshold=amp_cfg.get("threshold", 0.0),
                    window=amp_cfg.get("window", 48),
                    min_keep_ratio=amp_cfg.get("min_keep_ratio", 0.8),
                )
                amp_filtered += astats["filtered"]
                amp_backfilled += astats["backfilled"]
            if i > 0:
                turnovers.append(compute_turnover(new_syms, list(holdings.keys())))
            pending_trade = new_syms
            last_signal_session = i
        else:
            pending_trade = None  # 非调仓日不换仓，保持现持仓

    # 6. 绩效统计
    result = _stats(nav_series, bench_series, turnovers, verbose)
    result["final_holdings"] = list(holdings.keys())
    result["total_cost"] = total_cost
    result["stop_count"] = stop_count
    result["vol_filtered"] = vol_filtered
    result["vol_backfilled"] = vol_backfilled
    result["os_filtered"] = os_filtered
    result["os_backfilled"] = os_backfilled
    result["amp_filtered"] = amp_filtered
    result["amp_backfilled"] = amp_backfilled
    result["industry_neutral"] = industry_neutral
    if verbose:
        print(f"  每日交易费用率之和 {total_cost:.2%}")
        print(f"  止盈止损触发 : 止损{stop_count['stop_loss']}次 止盈{stop_count['take_profit']}次")
        if vol_filtered or vol_backfilled:
            print(f"  放量过滤     : 净剔除{vol_filtered}次 兜底补回{vol_backfilled}次")
        if os_filtered or os_backfilled:
            print(f"  开盘强度过滤 : 净剔除{os_filtered}次 兜底补回{os_backfilled}次")
        if amp_filtered or amp_backfilled:
            print(f"  振幅过滤     : 净剔除{amp_filtered}次 兜底补回{amp_backfilled}次")
        print(f"  行业中性化   : {'开启' if industry_neutral else '关闭'}")
    return result


def _stats(
    nav_series: list[dict],
    bench_series: list[dict],
    turnovers: list[float],
    verbose: bool,
) -> dict:
    result = closing_nav_stats(nav_series, bench_series)
    result["avg_turnover"] = np.mean(turnovers) if turnovers else 0.0
    if verbose:
        print("\n" + "=" * 50)
        print("  多因子组合回测绩效")
        print("=" * 50)
        print(f"  回测天数     : {result['n_days']}")
        print_performance(result)
        print(f"  平均换手率   : {result['avg_turnover']:.2%} (单边/日)")
        print("=" * 50)
    return result


def main() -> None:
    """从命令行读取配置并运行固定方向组合回测。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--universe", default=None, help="股票池: csi300/csi500/csi1000")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_portfolio_backtest(cfg, universe=args.universe)


if __name__ == "__main__":
    main()
