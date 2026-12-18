"""汇总前复权日线缓存的日期边界，定位起点过晚和末日滞后的股票。

每只股票合并比较不同起点文件的日期边界，包含带旧结束日的键。
两个边界可能来自不同文件，不保证区间连续或某个指定键可用。
"""

import argparse
from collections import Counter
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jq_framework.config import loader
from jq_framework.data.fetchers import fetcher


def _date_bounds(
    cache_dir: Path, symbol: str
) -> tuple[pd.Timestamp | None, pd.Timestamp | None, int]:
    """Return earliest date, latest date and total matching file count."""
    files = sorted(cache_dir.glob(f"stock_{symbol}_qfq_*.parquet"))
    first = last = None
    for path in files:
        try:
            frame = pd.read_parquet(path, columns=["date"])
            dates = pd.to_datetime(frame["date"], errors="coerce").dropna()
        except (OSError, ValueError, TypeError, KeyError) as error:
            print(f"跳过 {path.name}，读取失败 ({type(error).__name__})")
            continue
        if dates.empty:
            print(f"跳过 {path.name}，无可用日期")
            continue
        start, end = dates.min(), dates.max()
        first = start if first is None else min(first, start)
        last = end if last is None else max(last, end)
    return first, last, len(files)


def _summarize(
    rows: list[dict],
    since: pd.Timestamp,
    asof: pd.Timestamp | None,
) -> None:
    """Report each endpoint independently, including missing symbols."""
    ends = {
        row["sym"]: row["max_end"] for row in rows if row["max_end"] is not None
    }
    total = len(rows)
    print(f"扫描完成: {total} 只，无可用日线 {total - len(ends)} 只")
    if ends:
        print(
            f"末日范围: {min(ends.values()).date()} 至 "
            f"{max(ends.values()).date()}"
        )
        years = Counter(day.year for day in ends.values())
        print("按年:", dict(sorted(years.items())))

    starts = [row["min_start"] for row in rows if row["min_start"] is not None]
    early = sum(day <= since for day in starts)
    print(f"起点达标 {early}/{total} (最早日期 <= {since.date()})")
    if asof is None:
        return
    lagged = sorted((day, symbol) for symbol, day in ends.items() if day < asof)
    current = len(ends) - len(lagged)
    print(f"末日达标 {current}/{total} (最晚日期 >= {asof.date()})")
    for day, symbol in lagged[:30]:
        print(f"  {symbol} 滞后 {(asof - day).days} 天 @ {day.date()}")
    if len(lagged) > 30:
        print(f"  ... 其余 {len(lagged) - 30} 只")


def main() -> None:
    """Scan local daily files and write one CSV row per constituent."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="配置文件路径")
    parser.add_argument("--universe", default="csi1000")
    parser.add_argument("--asof", help="目标末日 YYYY-MM-DD")
    parser.add_argument("--history-since", default="2018-01-01")
    parser.add_argument("--sample", type=int, default=0, help="只扫前 N 只")
    parser.add_argument(
        "--read-only", action="store_true", help="只读缓存，仍写报告"
    )
    parser.add_argument("--out", type=Path, help="CSV 输出路径，已有文件会覆盖")
    args = parser.parse_args()
    since = pd.Timestamp(args.history_since)
    asof = pd.Timestamp(args.asof) if args.asof else None

    with loader.use_config(args.config):
        data = fetcher._load_config()
        cache_dir = loader.REPO_ROOT / data.get("cache_dir", "data/cache")
        print(f"扫描缓存目录: {cache_dir}", flush=True)
        symbols = fetcher.get_index_constituents(
            args.universe, read_only=args.read_only
        )
    if args.sample > 0:
        symbols = symbols[: args.sample]
    print(f"universe={args.universe} 成分 {len(symbols)} 只", flush=True)

    rows = []
    for index, symbol in enumerate(symbols, start=1):
        first, last, count = _date_bounds(cache_dir, symbol)
        rows.append(
            {
                "sym": symbol,
                "max_end": last,
                "files": count,
                "end_str": last.date().isoformat() if last is not None else "",
                "note": ""
                if last is not None
                else ("无可用日期" if count else "无日线文件"),
                "min_start": first,
            }
        )
        if index % 200 == 0:
            print(f"  扫描 {index}/{len(symbols)} ...", flush=True)

    _summarize(rows, since, asof)
    if rows:
        output = args.out or (
            loader.REPO_ROOT / "reports" / f"cache_coverage_{args.universe}.csv"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(output, index=False)
        print(f"已写 {output}")


if __name__ == "__main__":
    main()
