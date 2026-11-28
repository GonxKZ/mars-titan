#!/usr/bin/env python3
"""Build the Extreme-Quality Point-in-Time Financial News & Transcripts Lake (v10)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from mars_titan.data.financial_news_lake_v10 import (
    harvest_cn_financial_news_and_reports,
    harvest_us_fnspid_streaming,
    harvest_us_wire_and_transcripts,
    write_news_manifest,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Harvest real, timestamped, strictly causal US & CN stock-market news, "
            "wire feeds, earnings transcripts, FOMC policy & CN broker research."
        )
    )
    ap.add_argument("--prepared-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-nasdaq-23gb", action="store_true")
    ap.add_argument("--no-skip-existing", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    ns = parse_args(argv)
    prepared_root = Path(ns.prepared_root).expanduser().resolve()
    out_dir = Path(ns.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    skip = not ns.no_skip_existing

    payload: dict[str, Any] = {}
    print(
        "[NEWS] 1/3 US Institutional Wires (Bloomberg/Reuters/2024) + S&P500 Transcripts + FOMC...",
        flush=True,
    )
    payload["us_wires_and_transcripts"] = harvest_us_wire_and_transcripts(
        prepared_root, out_dir, skip_existing=skip
    )
    write_news_manifest(out_dir, payload)

    print(
        "[NEWS] 2/3 CN Press (CLS/Jinshi/FinRpt) + Eastmoney 810-Stock Broker Research...",
        flush=True,
    )
    payload["cn_news_and_research"] = harvest_cn_financial_news_and_reports(
        prepared_root, out_dir, skip_existing=skip, max_workers=max(2, int(ns.workers))
    )
    write_news_manifest(out_dir, payload)

    print(
        "[NEWS] 3/3 US FNSPID 15.7M Stock News Streaming Ingestion (Benzinga/NASDAQ/Reuters)...",
        flush=True,
    )
    payload["us_fnspid_streaming"] = harvest_us_fnspid_streaming(
        prepared_root,
        out_dir,
        skip_existing=skip,
        include_nasdaq_23gb=not ns.skip_nasdaq_23gb,
    )
    mpath = write_news_manifest(out_dir, payload)
    print(f"[NEWS][COMPLETE] Manifest written to {mpath}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
