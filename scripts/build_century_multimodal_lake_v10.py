#!/usr/bin/env python3
"""Build the Century Multimodal Pre-2000 Data Lake (1926-1999 US & 1990-2005 CN)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from mars_titan.data.century_multimodal_harvester_v10 import (
    harvest_century_indices,
    harvest_century_kenneth_french,
    harvest_century_macro_and_news,
    harvest_cn_daily_1990_2005,
    harvest_us_daily_1962_1999,
    harvest_us_intraday_1992_1999,
    write_century_manifest,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Harvest real zero-synthetic 1926-1999 US & 1990-2005 CN multimodal data "
            "strictly separated from the 2000-2023 audited modern era."
        )
    )
    ap.add_argument("--prepared-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--local-raw-cache", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-skip-existing", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    ns = parse_args(argv)
    prepared_root = Path(ns.prepared_root).expanduser().resolve()
    out_dir = Path(ns.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_cache = Path(ns.local_raw_cache).expanduser().resolve() if ns.local_raw_cache else None
    skip = not ns.no_skip_existing
    w = max(1, int(ns.workers))

    payload: dict[str, Any] = {}
    print("[CENTURY] 1/6 Kenneth French CRSP zero-survivorship portfolios (1926+)...", flush=True)
    payload["kenneth_french_1926"] = harvest_century_kenneth_french(out_dir, skip_existing=skip)
    write_century_manifest(out_dir, payload)

    print("[CENTURY] 2/6 Shiller (1871+) + FRED (1854+) + GPR (1900+) + EPU (1985+)...", flush=True)
    payload["macro_and_news"] = harvest_century_macro_and_news(
        out_dir, local_raw_cache=raw_cache, skip_existing=skip
    )
    write_century_manifest(out_dir, payload)

    print("[CENTURY] 3/6 US Indices (1927+) & CN Indices (1990-12-19+)...", flush=True)
    payload["indices"] = harvest_century_indices(out_dir, skip_existing=skip)
    write_century_manifest(out_dir, payload)

    print("[CENTURY] 4/6 CN Individual Equities Daily/Monthly/Yearly (1990-2005)...", flush=True)
    payload["cn_daily_1990_2005"] = harvest_cn_daily_1990_2005(
        prepared_root, out_dir, skip_existing=skip, max_workers=max(4, w)
    )
    write_century_manifest(out_dir, payload)

    print("[CENTURY] 5/6 US Individual Equities Daily/Monthly/Yearly (1962-1999)...", flush=True)
    payload["us_daily_1962_1999"] = harvest_us_daily_1962_1999(
        prepared_root, out_dir, skip_existing=skip, max_workers=max(4, w)
    )
    write_century_manifest(out_dir, payload)

    print("[CENTURY] 6/6 US Intraday 1m..4h Tape (1992-1999, incl. delisted)...", flush=True)
    payload["us_intraday_1992_1999"] = harvest_us_intraday_1992_1999(
        prepared_root, out_dir, skip_existing=skip, max_workers=min(3, w)
    )
    mpath = write_century_manifest(out_dir, payload)
    print(f"[CENTURY][COMPLETE] Manifest written to {mpath}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
