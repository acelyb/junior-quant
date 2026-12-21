"""
基本面数据层：估值(日频) + 财务指标(季频)，akshare 拉取 + parquet 缓存。

季度指标使用东方财富按报告期接口，保留完整响应。历史缓存仅追加新报告期，
未复核的新增值最早从实际采集收盘起使用。旧缓存日期不是历史版本正确的保证。
研究回测可通过 indicator_snapshot 指定已核实的公告版本表，缺失不回退。

缓存模式照搬 data/fetcher.py：parquet 存 data/cache，复用 _cache_path/_need_refresh/_load_config。
财务数据非日更，有效期用 config.data.fin_cache_days（默认 7 天）。
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
import hashlib
import logging
from pathlib import Path
import sqlite3

import pandas as pd

from . import financial_archive as archive

try:
    from jq_framework.data.fetchers import snapshot as _snapshot
except ImportError:  # 脚本直跑（无包上下文）
    from snapshot import _snapshot  # type: ignore

from .fetcher import _cache_path, _need_refresh, _load_config, _atomic_write_parquet, DataFetchError

_LOGGER = logging.getLogger(__name__)


# ============ 工具 ============

def _fin_cache_days() -> int:
    """基本面数据缓存有效期（天），默认 7。"""
    cfg = _load_config()
    return int(cfg.get("fin_cache_days", 7))


# ============ 估值（日频，天然无未来函数）============

# stock_value_em 中文列 → 英文标准列
_VAL_COL_MAP = {
    "数据日期": "date",
    "总市值": "market_cap",
    "流通市值": "circ_market_cap",
    "PE(TTM)": "pe_ttm",
    "PE(静)": "pe_static",
    "市净率": "pb",
    "市销率": "ps",
}


def get_valuation(symbol: str, read_only: bool = False) -> pd.DataFrame:
    """
    拉取单只股票估值序列（日频）。

    返回: DataFrame[date(datetime), market_cap, circ_market_cap, pe_ttm, pe_static, pb, ps]
    缓存: fin_value_em_{sym}.parquet，有效期 fin_cache_days（默认7天）

    read_only: True = cache-only（命中即读、不拉网不写）；未命中直接失败。
    """
    cfg = _load_config()
    cache_dir = cfg.get("cache_dir", "data/cache")
    path = _cache_path(cache_dir, f"fin_value_em_{symbol}")

    # 严格 cache-only（钉住回测用，QUANT_STRICT_CACHE=1）：命中即读、未命中 fail-loud，
    # 绝不回退拉网；read_only 同样是严格只读，二者都在缺失时 fail-loud。
    if cfg.get("strict_cache"):
        if not path.exists():
            raise _snapshot.StrictCacheMiss(f"严格缓存模式：快照缺 {path.name}（估值 {symbol}）")
        return pd.read_parquet(path)

    if read_only:
        if path.exists():
            return pd.read_parquet(path)
        raise _snapshot.StrictCacheMiss(
            f"只读模式缓存缺失: {path.name}（拒绝联网/写盘；修复：运行 python scripts/prewarm_cache.py --fundamental 预热后重跑）")
    elif not _need_refresh(path, _fin_cache_days()):
        return pd.read_parquet(path)

    try:
        import akshare as ak
        df = ak.stock_value_em(symbol=symbol)
        if df is None or df.empty:
            raise DataFetchError(f"估值接口返回空: {symbol}")
        # 只保留需要的列并重命名
        keep = [c for c in _VAL_COL_MAP if c in df.columns]
        df = df[keep].rename(columns={k: v for k, v in _VAL_COL_MAP.items() if k in keep})
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
    except DataFetchError:
        raise
    except Exception as e:
        raise DataFetchError(f"拉取估值 {symbol} 失败: {e}") from e

    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_parquet(path, df)
    return df


# ============ 季度指标：原文归档与兼容视图 ============

def get_financial_indicator(symbol: str, read_only: bool = False) -> pd.DataFrame:
    """
    拉取单只股票季度财务指标。

    symbol: 6位码
    返回: DataFrame[date(可用下界,datetime), report_date, roe, rev_yoy, netprofit_yoy]
    缓存: fin_indicator_em_{sym}.parquet，有效期 fin_cache_days（默认7天）

    注意：兼容缓存的旧值可能存在供应商修订，不能视为逐版核实的历史。

    read_only: True = cache-only（命中即读、不拉网不写）；未命中直接失败。
    """
    if len(symbol) != 6 or not symbol.isascii() or not symbol.isdigit():
        raise ValueError("Expected six-digit ticker")
    cfg = _load_config()
    cache_dir = cfg.get("cache_dir", "data/cache")
    path = _cache_path(cache_dir, f"fin_indicator_em_{symbol}")

    # 严格 cache-only（钉住回测用，QUANT_STRICT_CACHE=1）：命中即读、未命中 fail-loud
    if cfg.get("strict_cache"):
        if not path.exists():
            raise _snapshot.StrictCacheMiss(f"严格缓存模式：快照缺 {path.name}（财务指标 {symbol}）")
        return pd.read_parquet(path)

    if read_only:
        if path.exists():
            return pd.read_parquet(path)
        raise _snapshot.StrictCacheMiss(
            f"只读模式缓存缺失: {path.name}（拒绝联网/写盘；修复：运行 python scripts/prewarm_cache.py --fundamental 预热后重跑）")
    elif not _need_refresh(path, _fin_cache_days()):
        return pd.read_parquet(path)

    if _snapshot.is_snapshot_path(path):
        raise _snapshot.StrictCacheMiss(f"禁止刷新冻结快照: {path}")
    root = path.parent / 'financial_history'
    try:
        import requests
        with _snapshot._flock(root / 'locks' / (symbol + '.lock')):
            if not _need_refresh(path, _fin_cache_days()):
                return pd.read_parquet(path)
            existing = pd.DataFrame()
            if path.exists():
                raw = path.read_bytes()
                checks = root / 'checks' / symbol / hashlib.sha256(raw).hexdigest()
                if any(not _need_refresh(check, _fin_cache_days()) for check in checks.glob('*.ok')):
                    return pd.read_parquet(path)
                existing = pd.read_parquet(path)
                # Subsequent projections already have receipts for their added rows.
                if 'observed_at' not in existing:
                    archive.publish(root / 'baseline' / symbol, '.parquet', raw)
            with requests.Session() as client:
                receipt, observed, rows = archive.capture(root, symbol, client)
            df = archive.append_periods(existing, rows, observed)
            if df is existing:
                # Cache unchanged: record a successful check without touching its inode.
                archive.publish(checks, '.ok', receipt.name.encode())
            else:
                _atomic_write_parquet(path, df)
            return df
    except Exception as e:
        raise DataFetchError(f"拉取财务指标 {symbol} 失败: {e}") from e


def _reviewed_indicators(path, symbol):
    uri = Path(path).resolve().as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True)) as db:
        fin = pd.read_sql_query(
            'SELECT available AS date, period AS report_date, doc_id, roe, rev_yoy, indicator_available '
            'FROM indicator_timeline WHERE symbol=? ORDER BY available', db, params=(symbol,))
    fin['date'] = pd.to_datetime(fin.date)
    fin['report_date'] = pd.to_datetime(fin.report_date)
    fin['indicator_available'] = fin.indicator_available.astype(bool)
    fin['netprofit_yoy'] = float('nan')
    return fin


# ============ 合并构建基本面数据（防未来函数核心落点）============

def build_fundamental_data(symbols: list[str], progress: bool = True,
                           read_only: bool = False, *, allow_partial_cache: bool = False,
                           indicator_snapshot: str | Path | None = None) -> dict[str, pd.DataFrame]:
    """
    批量构建 {symbol: 合并基本面 df}，供基本面因子注入。

    对每只股票：
    1. 拉估值(日频, index=date) + 财务(季频, index=date=公告日)
    2. merge_asof(direction='backward') 把财务按公告日对齐到估值交易日
       —— 确保某交易日只能看到 <= 当日已公告的财报，这就是防未来函数的落点
    3. 财务字段在非公告日为 NaN → ffill 用最近一次公告值填充

    并发受 fetch_workers 限制。默认缺组件或取数失败时告警并返回该股空表。
    文件解析或合并异常向上传递。

    read_only: True = cache-only（透传 get_valuation/get_financial_indicator）。
        主进程预热后 worker 用此模式，杜绝并发写 parquet 竞态。见 plans 点3。
    indicator_snapshot: 指定只读 SQLite 公告时间表，禁止回退到旧指标缓存。
    allow_partial_cache: 只读研究模式允许单独使用日估值或公告指标。
        缺文件时其字段保持缺失；已存在但无法解析的文件会导致本次运行失败。
    """
    if indicator_snapshot is not None and not read_only:
        raise ValueError("A reviewed indicator snapshot requires read_only mode")
    if allow_partial_cache and not read_only:
        raise ValueError("Partial financial inputs require read_only mode")
    cfg = _load_config()
    workers = max(1, int(cfg.get("fetch_workers", 8)))

    out: dict[str, pd.DataFrame] = {}
    n = len(symbols)
    done = 0

    def read_component(loader, sym):
        try:
            return loader(sym, read_only=read_only)
        except _snapshot.StrictCacheMiss:
            if not allow_partial_cache:
                raise
            return pd.DataFrame()

    def _one(sym: str) -> tuple[str, pd.DataFrame]:
        try:
            val = read_component(get_valuation, sym)
            fin = (read_component(get_financial_indicator, sym) if indicator_snapshot is None
                   else _reviewed_indicators(indicator_snapshot, sym))
            versioned = fin is not None and "indicator_available" in fin
            if versioned:
                valid = fin["indicator_available"]
                if not pd.api.types.is_bool_dtype(valid) or valid.isna().any():
                    raise ValueError(f"Invalid indicator availability for {sym}")
                fin = fin.copy()
                metrics = fin.columns.intersection(["roe", "rev_yoy", "netprofit_yoy"])
                fin.loc[~valid, metrics] = float("nan")
            if val is None or val.empty:
                if allow_partial_cache and fin is not None and not fin.empty:
                    # Factors query the last available row as of the signal close.
                    # Disclosure dates suffice when there are no daily valuations.
                    return sym, fin.sort_values("date", kind="stable").assign(**{
                        c: float("nan") for c in _VAL_COL_MAP.values() if c != "date"})
                return sym, pd.DataFrame()
            # 统一 date 精度（估值 ms / 财务 us 不一致，merge_asof 要求完全相同）
            val = val.copy()
            val["date"] = pd.to_datetime(val["date"]).astype("datetime64[ns]")
            merged = val.sort_values("date").reset_index(drop=True)
            if fin is not None and not fin.empty:
                fin = fin.copy()
                fin["date"] = pd.to_datetime(fin["date"], errors="coerce").astype("datetime64[ns]")
                fin = fin.dropna(subset=["date"])  # merge_asof 要求右表 key 无空值
                fin = fin.sort_values("date", kind="stable").reset_index(drop=True)
                merged = pd.merge_asof(merged, fin, on="date", direction="backward")
                # 财务字段在非公告日为 NaN，用最近一次公告值填充
                fin_cols = [c for c in ["roe", "rev_yoy", "netprofit_yoy", "report_date"]
                            if c in merged.columns]
                # An explicitly unavailable version ends the older observation.
                # merge_asof already carries that state until the next release.
                if not versioned:
                    if "observed_at" in merged:
                        legacy = merged.observed_at.isna()
                        merged.loc[legacy, fin_cols] = merged.loc[legacy, fin_cols].ffill()
                    else:
                        merged[fin_cols] = merged[fin_cols].ffill()
            elif allow_partial_cache or indicator_snapshot is not None:
                for col in ("roe", "rev_yoy", "netprofit_yoy"):
                    merged[col] = float("nan")
            return sym, merged
        except (DataFetchError, _snapshot.StrictCacheMiss) as error:
            if allow_partial_cache or indicator_snapshot is not None:
                raise
            _LOGGER.warning(
                "%s 基本面取数失败（%s），该股返回空表",
                sym, type(error).__name__,
            )
            return sym, pd.DataFrame()

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(_one, sym): sym for sym in symbols}
        for fut in as_completed(futures):
            sym, df = fut.result()
            out[sym] = df
            done += 1
            if progress and (done % 50 == 0 or done == n):
                print(f"  [{done}/{n}] 基本面已处理...")
    # 键序确定性（2026-10-13，已知口径偏差 §10）：上方 as_completed 按线程完成序回填，
    # 键序逐调用随机；返回按输入 symbols 序重排（与 fetcher.get_batch_daily 同修）。
    return {sym: out[sym] for sym in symbols}


if __name__ == "__main__":
    # 自测：拉一只看合并结果
    print("构建 600519 基本面数据 ...")
    fund = build_fundamental_data(["600519"], progress=False)
    df = fund["600519"]
    print(f"  行数={len(df)}  日期范围={df['date'].iloc[0].date()}~{df['date'].iloc[-1].date()}")
    print(f"  列={list(df.columns)}")
    print(df[["date", "market_cap", "pe_ttm", "pb", "roe", "rev_yoy"]].tail(3).to_string())
