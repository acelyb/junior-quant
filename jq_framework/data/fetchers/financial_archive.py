"""Append-only evidence for quarterly financial indicators, independent of the cache view."""
from __future__ import annotations

from datetime import datetime, time, timedelta
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from zoneinfo import ZoneInfo

import pandas as pd

ENDPOINT = 'https://datacenter.eastmoney.com/securities/api/data/get'
SHANGHAI = ZoneInfo('Asia/Shanghai')
FIELDS = {'NOTICE_DATE': 'date', 'REPORT_DATE': 'report_date', 'ROEJQ': 'roe',
          'TOTALOPERATEREVETZ': 'rev_yoy', 'PARENTNETPROFITTZ': 'netprofit_yoy'}


def publish(directory: Path, suffix: str, data: bytes) -> Path:
    """Publish complete, immutable bytes. Never truncate a concurrent writer's file."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (hashlib.sha256(data).hexdigest() + suffix)
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=directory) as temp:
            temp.write(data)
            temp.flush()
            try:
                os.link(temp.name, path)
            except FileExistsError:
                pass
    if path.read_bytes() != data:
        raise ValueError(f'Corrupt archive object: {path}')
    return path


def verified(path: Path) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != path.stem:
        raise ValueError(f'Invalid financial archive digest: {path}')
    return data


def close_day(observed: datetime):
    if observed.tzinfo is None:
        raise ValueError('Observation timestamp needs an explicit timezone')
    local = observed.astimezone(SHANGHAI)
    return local.date() + timedelta(days=local.time() > time(15))


def decode_pages(symbol, pages):
    rows = []
    total = None
    for raw in pages:
        result = json.loads(raw)['result']
        if not result or result['pages'] != len(pages) or not result['data']:
            raise ValueError('Incomplete financial response')
        if total is None:
            total = result['count']
        if total != result['count']:
            raise ValueError('Financial pagination changed')
        for r in result['data']:
            if r['SECURITY_CODE'] != symbol or not FIELDS.keys() <= r.keys():
                raise ValueError(f'Unexpected financial record: {symbol}')
            rows.append(r)
    if len(rows) != total:
        raise ValueError('Financial row count mismatch')
    return rows


def capture(root: Path, symbol: str, client):
    """The same report and parameters as AKShare's 按报告期, retaining original pages."""
    if not re.fullmatch(r'[0-9]{6}', symbol):
        raise ValueError('Expected six-digit ticker')
    code = symbol + ('.SH' if symbol.startswith('6') else '.SZ')
    params = dict(type='RPT_F10_FINANCE_MAINFINADATA', sty='APP_F10_MAINFINADATA',
                  quoteColumns='', filter=f'(SECUCODE="{code}")', ps=200, sr=-1,
                  st='REPORT_DATE', source='HSF10', client='PC')
    pages = []
    while True:
        response = client.get(ENDPOINT, params=dict(params, p=len(pages)+1), timeout=(8, 25))
        response.raise_for_status()
        pages.append(response.content)
        if len(pages) == 1:
            result = json.loads(pages[0]).get('result')
            if not result or not 1 <= result['pages'] <= 10:
                raise ValueError(f'No valid report pages: {symbol}')
            count = result['pages']
        if len(pages) == count:
            break
    observed = datetime.now(SHANGHAI)
    rows = decode_pages(symbol, pages)
    blobs = [publish(root / 'objects', '.gz', gzip.compress(raw, mtime=0)).name for raw in pages]
    record = dict(source='eastmoney', symbol=symbol, endpoint=ENDPOINT, params=params,
                  observed=observed.isoformat(), pages=blobs)
    path = publish(root / 'receipts' / symbol, '.json', json.dumps(record, sort_keys=True).encode())
    return path, observed, rows


def read_capture(path: Path):
    record = json.loads(verified(path))
    if record['source'] != 'eastmoney' or record['symbol'] != path.parent.name:
        raise ValueError('Unknown financial receipt')
    objects = path.parents[2] / 'objects'
    pages = [gzip.decompress(verified(objects / name)) for name in record['pages']]
    return record, decode_pages(record['symbol'], pages)


def append_periods(existing: pd.DataFrame, rows: list, observed: datetime) -> pd.DataFrame:
    """Compatibility view: preserve the existing prefix, never backdate new vendor values.

    Historical revisions and backfills remain in the archive until separately reviewed.
    If there is no baseline, only the latest observed period can be used prospectively.
    """
    new = pd.DataFrame(rows, columns=list(FIELDS)).rename(columns=FIELDS)
    for col in ('date', 'report_date'):
        new[col] = pd.to_datetime(new[col], errors='raise').dt.normalize()
    new = new.dropna(subset=['date', 'report_date']).drop_duplicates()
    if new.empty or (new.date < new.report_date).any():
        raise ValueError('No usable or invalid financial dates')
    if not existing.empty:
        if 'indicator_available' in existing or existing.report_date.isna().any():
            raise ValueError('Refuse to refresh a reviewed or undated financial cache')
        new = new[new.report_date > existing.report_date.max()]
    if new.empty:
        return existing
    # A reported old date alone is not evidence that this version existed then.
    new['source_notice'] = new.date
    new['observed_at'] = observed.isoformat()
    new['date'] = new.date.clip(lower=pd.Timestamp(close_day(observed)))
    if not existing.empty and new.date.min() < existing.date.max():
        raise ValueError('New period would precede existing history')
    if new.duplicated(['report_date']).any():
        raise ValueError('Conflicting editions require disclosure review')
    new = new.sort_values(['date', 'report_date'])
    if not new.report_date.is_monotonic_increasing:
        raise ValueError('Out-of-order periods require disclosure review')
    if existing.empty:
        return new.reset_index(drop=True)
    result = pd.concat([existing, new], ignore_index=True)
    pd.testing.assert_frame_equal(result.iloc[:len(existing)][existing.columns],
                                  existing.reset_index(drop=True), check_dtype=False, check_exact=True)
    return result
