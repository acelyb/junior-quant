"""Append-only index constituent snapshots from AKShare.

AKShare's CSI endpoint returns one current constituent snapshot with a single
``日期`` value.  It is useful for building a history prospectively, but it is
not a historical adjustment table.  This module stores each retrieval as a
new immutable parquet file and never touches ``const_csi*.parquet``.
"""
from __future__ import annotations

import os
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

CSI_INDEX_CODES = {"csi300": "000300", "csi500": "000905", "csi1000": "000852"}


def normalize_snapshot(raw: pd.DataFrame, index_name: str,
                       retrieved_at: datetime | None = None) -> pd.DataFrame:
    """Validate and normalize one AKShare CSI snapshot without writing it."""
    required = {"日期", "指数代码", "成分券代码", "成分券名称", "交易所"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"AKShare 成分快照缺少字段: {sorted(missing)}")
    if raw.empty:
        raise ValueError(f"{index_name} 成分快照为空")
    dates = pd.to_datetime(raw["日期"], errors="coerce").dt.date
    if dates.isna().any() or dates.nunique() != 1:
        raise ValueError(f"{index_name} 成分快照日期非法或不唯一: {dates.dropna().unique()}")
    symbols = raw["成分券代码"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(6)
    if symbols.duplicated().any() or (~symbols.str.fullmatch(r"\d{6}")).any():
        raise ValueError(f"{index_name} 成分代码重复或格式非法")
    ts = retrieved_at or datetime.now(timezone.utc)
    out = pd.DataFrame({
        "index_name": index_name,
        "source_symbol": raw["指数代码"].astype(str).str.zfill(6),
        "snapshot_date": dates,
        "symbol": symbols,
        "name": raw["成分券名称"].astype(str),
        "exchange": raw["交易所"].astype(str),
        "retrieved_at_utc": ts.isoformat(),
    })
    if "成分券英文名称" in raw:
        out["name_en"] = raw["成分券英文名称"].astype(str)
    if "交易所英文名称" in raw:
        out["exchange_en"] = raw["交易所英文名称"].astype(str)
    return out.sort_values("symbol").reset_index(drop=True)


def write_snapshot(df: pd.DataFrame, output_dir: str | Path = "data/constituent_snapshots") -> Path:
    """Atomically write one new snapshot file; existing files are never replaced."""
    required = {"index_name", "snapshot_date", "symbol", "retrieved_at_utc"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"快照表缺少字段: {sorted(missing)}")
    index_name = str(df["index_name"].iloc[0])
    snap_date = pd.Timestamp(df["snapshot_date"].iloc[0]).strftime("%Y%m%d")
    retrieved = pd.Timestamp(df["retrieved_at_utc"].iloc[0])
    stamp = retrieved.strftime("%Y%m%dT%H%M%S%fZ")
    root = Path(output_dir) / index_name
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{index_name}_{snap_date}_{stamp}.parquet"
    if path.exists():
        raise FileExistsError(f"拒绝覆盖已有成分快照: {path}")
    fd, tmp_name = tempfile.mkstemp(prefix=".constituent_", suffix=".parquet", dir=root)
    os.close(fd)
    try:
        df.to_parquet(tmp_name, index=False)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return path


def load_snapshot_as_of(index_name: str, as_of: str | date,
                        output_dir: str | Path = "data/constituent_snapshots"
                        ) -> tuple[pd.DataFrame, Path]:
    """Load the latest immutable snapshot whose snapshot date is <= ``as_of``.

    The current AKShare endpoint only provides one snapshot per request, so this
    helper deliberately reads the append-only history directory and never falls
    back to the latest snapshot when it would be in the future.  A missing
    historical snapshot fails loudly; callers must decide whether to skip the
    point-in-time experiment or acquire more history.
    """
    if index_name not in CSI_INDEX_CODES:
        raise ValueError(f"不支持的中证指数: {index_name}，可选 {sorted(CSI_INDEX_CODES)}")
    cutoff = pd.Timestamp(as_of).date()
    root = Path(output_dir) / index_name
    candidates: list[tuple[date, Path]] = []
    for path in sorted(root.glob(f"{index_name}_*.parquet")):
        try:
            dates = pd.read_parquet(path, columns=["snapshot_date"])["snapshot_date"]
            parsed = pd.to_datetime(dates, errors="coerce").dt.date
        except Exception as exc:
            raise ValueError(f"无法读取成分快照 {path}: {exc}") from exc
        if parsed.isna().any() or parsed.nunique() != 1:
            raise ValueError(f"成分快照日期非法或不唯一: {path}")
        snap_date = parsed.iloc[0]
        if snap_date <= cutoff:
            candidates.append((snap_date, path))
    if not candidates:
        raise FileNotFoundError(
            f"{index_name} 在 {cutoff} 之前没有可用成分快照: {root}")
    _, selected = max(candidates, key=lambda item: (item[0], str(item[1])))
    out = pd.read_parquet(selected)
    if out.empty or out["symbol"].duplicated().any():
        raise ValueError(f"成分快照为空或代码重复: {selected}")
    return out, selected


def fetch_and_store(index_name: str,
                    output_dir: str | Path = "data/constituent_snapshots") -> tuple[pd.DataFrame, Path]:
    """Fetch one CSI current snapshot through AKShare and store it append-only."""
    code = CSI_INDEX_CODES.get(index_name)
    if code is None:
        raise ValueError(f"不支持的中证指数: {index_name}，可选 {sorted(CSI_INDEX_CODES)}")
    import akshare as ak
    raw = ak.index_stock_cons_csindex(symbol=code)
    normalized = normalize_snapshot(raw, index_name)
    return normalized, write_snapshot(normalized, output_dir)
