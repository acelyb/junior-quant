"""Fetch current CSI constituent snapshots into an append-only history directory.

This does not modify data/cache/const_csi*.parquet.  The AKShare endpoint
returns one current snapshot date per request; it is not a historical
adjustment feed, so stored files are prospective evidence only.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jq_framework.data.fetchers.constituent_history import CSI_INDEX_CODES, fetch_and_store


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=",".join(CSI_INDEX_CODES),
                    help="逗号分隔的指数：csi300,csi500,csi1000")
    ap.add_argument("--output-dir", default="data/constituent_snapshots")
    args = ap.parse_args()
    for index_name in [x.strip() for x in args.index.split(",") if x.strip()]:
        df, path = fetch_and_store(index_name, args.output_dir)
        print(f"{index_name}: snapshot_date={df['snapshot_date'].iloc[0]} "
              f"n={len(df)} -> {path}", flush=True)


if __name__ == "__main__":
    main()
