"""Bind a read-only disclosure timeline to research and serving factors."""

from contextlib import closing
from datetime import date
import hashlib
from pathlib import Path
import re
import sqlite3

import numpy as np
import pandas as pd

from jq_framework.data.fetchers import fetcher_fundamental as fund


def contract(cfg: dict) -> dict | None:
    """Return the portable model identity, excluding the local file path."""
    mf = cfg["multifactor"]
    if "indicator_snapshot" not in mf:
        return None
    spec = mf["indicator_snapshot"]
    if not isinstance(spec, dict) or set(spec) != {"path", "sha256", "through"}:
        raise ValueError("indicator_snapshot requires path, sha256 and through")
    if not isinstance(spec["sha256"], str) or not re.fullmatch(
        "[0-9a-f]{64}", spec["sha256"]
    ):
        raise ValueError("Invalid indicator snapshot SHA-256")
    through = date.fromisoformat(str(spec["through"])).isoformat()
    return {"sha256": spec["sha256"], "through": through}


def check_request(cfg: dict, read_only: bool, end: object = None) -> None:
    """Reject expired requests even if every security is suspended."""
    identity = contract(cfg)
    if not identity:
        return
    if not read_only:
        raise ValueError("Indicator snapshots require read_only=True")
    through = pd.Timestamp(identity["through"])
    if end is not None:
        cutoff = pd.Timestamp(end)
        if pd.isna(cutoff):
            raise ValueError("Missing disclosure request date")
        if cutoff > through:
            raise ValueError("Request exceeds the reviewed disclosure period")


def _read(path: Path, digest: str, symbols: list[str]) -> dict:
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            checksum.update(block)
    if checksum.hexdigest() != digest:
        raise ValueError("Indicator snapshot SHA-256 mismatch")
    uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        frame = pd.read_sql_query(
            "SELECT symbol, available AS date, period AS report_date, "
            "doc_id, roe, rev_yoy, indicator_available FROM indicator_timeline "
            "ORDER BY symbol, available",
            db,
        )
    frame = frame[frame.symbol.isin(symbols)].copy()
    for field in ("date", "report_date"):
        days = pd.to_datetime(frame[field], format="%Y-%m-%d")
        if (
            days.isna().any()
            or not days.dt.strftime("%Y-%m-%d").eq(frame[field]).all()
        ):
            raise ValueError("Invalid disclosure date")
        frame[field] = days
    active = frame.indicator_available.eq(1)
    if (
        frame.duplicated(["symbol", "date"]).any()
        or (frame.report_date > frame.date).any()
        or not frame.indicator_available.isin([0, 1]).all()
        or frame.loc[active, "doc_id"].fillna("").eq("").any()
    ):
        raise ValueError("Unusable disclosure timeline")
    for field in ("roe", "rev_yoy"):
        values = pd.to_numeric(frame[field], errors="raise").astype(float)
        if np.isinf(values).any():
            raise ValueError("Nonfinite indicator")
        frame[field] = values.where(active)
    return {sym: rows for sym, rows in frame.groupby("symbol", sort=False)}


def attach(
    cfg: dict, factors: list, symbols: list[str], *, read_only: bool
) -> None:
    """Inject disclosures independently of valuation dates."""
    identity = contract(cfg)
    if not read_only or not identity or not symbols:
        raise ValueError("Reviewed inputs require read-only data and symbols")
    required = [f for f, _ in factors if getattr(f, "is_fundamental", False)]
    for factor in required:
        if getattr(factor, "fundamental_field", None) not in {
            "roe",
            "rev_yoy",
            "market_cap",
        }:
            raise ValueError(f"No reviewed input for {factor.name}")
    path = Path(cfg["multifactor"]["indicator_snapshot"]["path"])
    indicators = _read(path, identity["sha256"], symbols)
    valuations = None
    for factor in required:
        if factor.fundamental_field == "market_cap":
            if valuations is None:
                valuations = {
                    sym: fund.get_valuation(sym, read_only=True).sort_values(
                        "date"
                    )
                    for sym in symbols
                }
            factor.set_fundamental_data(valuations)
        else:
            factor.set_fundamental_data(indicators)
            factor.reviewed_through = pd.Timestamp(identity["through"])
