"""Archive official CSI constituent-adjustment notices.

The downloaded files are raw evidence.  The command does not turn an
add/remove attachment into a complete PIT constituent snapshot.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jq_framework.data.fetchers.constituent_notices import (  # noqa: E402
    CSI_INDEX_CODES,
    download_notices,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="csi1000", choices=sorted(CSI_INDEX_CODES))
    ap.add_argument("--output-dir", default="data/constituent_snapshots")
    ap.add_argument("--start", default=None, help="公告发布日下限 YYYY-MM-DD")
    ap.add_argument("--end", default=None, help="公告发布日上限 YYYY-MM-DD")
    ap.add_argument("--metadata-only", action="store_true")
    args = ap.parse_args()
    rows, manifest = download_notices(args.index, args.output_dir, args.start, args.end,
                                      metadata_only=args.metadata_only)
    files = [f for row in rows for f in row['files']]
    missing = sum('error' in row for row in rows) + sum('error' in f for f in files)
    print(f"{len(rows)} candidate notices, {sum('sha256' in f for f in files)} archived attachments, "
          f'{missing} failed. Manifest {manifest}')
    if missing:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
