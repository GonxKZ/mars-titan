#!/usr/bin/env python3
"""Build the zero-synthetic multi-resolution market lake (1m..1y) for US & CN."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from mars_titan.data.multiframe_market_harvester_v10 import (
    harvest_cn_multiframe_lake,
    harvest_fama_french_official,
    harvest_us_multiframe_lake,
    write_lake_manifest,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Harvest & organize real zero-synthetic 1m/5m/15m/30m/1h/4h/1d/1mo/1y "
            "data for US & CN."
        )
    )
    ap.add_argument(
        "--prepared-root",
        required=True,
        help="Read-only path to prepared-v3.1/prepared containing US/ and CN/ symbol folders.",
    )
    ap.add_argument(
        "--out-dir",
        required=True,
        help="Destination directory for the organized multiframe market lake.",
    )
    ap.add_argument(
        "--markets",
        default="CN,US",
        help="Comma-separated markets to build (default: CN,US).",
    )
    ap.add_argument(
        "--years",
        default="",
        help="Optional comma-separated US years to process (default: all 2000..2026).",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Max concurrent HTTP workers (default: 4, low-RAM streaming).",
    )
    ap.add_argument(
        "--no-skip-existing",
        action="store_true",
        help="Re-download and overwrite existing completed year files.",
    )
    ap.add_argument(
        "--with-fama-french",
        action="store_true",
        default=True,
        help=(
            "Also download official Kenneth French 5-Factor, Momentum & "
            "49-Industry daily/monthly tables."
        ),
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    ns = parse_args(argv)
    prepared_root = Path(ns.prepared_root).expanduser().resolve()
    out_dir = Path(ns.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    markets = [m.strip().upper() for m in ns.markets.split(",") if m.strip()]
    years = [int(y.strip()) for y in ns.years.split(",") if y.strip()] or None
    skip_existing = not ns.no_skip_existing

    payload: dict[str, Any] = {"markets": {}}
    if ns.with_fama_french:
        print(
            "[LAKE][FF] Harvesting official Kenneth French daily & monthly factor tables...",
            flush=True,
        )
        payload["fama_french"] = harvest_fama_french_official(out_dir)
        print(f"[LAKE][FF] Done: {list(payload['fama_french'].keys())}", flush=True)

    if "CN" in markets:
        print("[LAKE][CN] Starting CN 810-stock multi-resolution harvest (1m..1y)...", flush=True)
        payload["markets"]["CN"] = harvest_cn_multiframe_lake(
            prepared_root=prepared_root,
            out_dir=out_dir,
            skip_existing=skip_existing,
            max_workers=max(1, int(ns.workers)),
        )
        write_lake_manifest(out_dir, payload)

    if "US" in markets:
        print("[LAKE][US] Starting US 4,213-stock multi-resolution harvest (1m..1y)...", flush=True)
        payload["markets"]["US"] = harvest_us_multiframe_lake(
            prepared_root=prepared_root,
            out_dir=out_dir,
            years=years,
            skip_existing=skip_existing,
            max_workers=max(1, min(3, int(ns.workers))),
        )
        write_lake_manifest(out_dir, payload)

    mpath = write_lake_manifest(out_dir, payload)
    print(f"[LAKE][COMPLETE] Manifest written to {mpath}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
