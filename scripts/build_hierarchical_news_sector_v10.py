#!/usr/bin/env python3
"""Build 3-Level Government Policy, 45-Category EMV & Sector Taxonomy (US 4213 + CN 810)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from mars_titan.data.hierarchical_news_sector_engine_v10 import (
    build_cn_sector_taxonomy,
    build_us_sector_taxonomy,
    harvest_government_policy_and_emv,
    write_hierarchy_manifest,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Harvest official Government Policy Uncertainty, 45-Category Newspaper EMV, "
            "China Mainland EPU/TPU, and official 12-Sector Taxonomy for US & CN."
        )
    )
    ap.add_argument("--prepared-root", required=True)
    ap.add_argument("--us-sec-metadata-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-skip-existing", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    ns = parse_args(argv)
    prepared_root = Path(ns.prepared_root).expanduser().resolve()
    sec_meta = Path(ns.us_sec_metadata_json).expanduser().resolve()
    out_dir = Path(ns.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    skip = not ns.no_skip_existing

    payload: dict[str, Any] = {}
    payload["government_policy_emv"] = harvest_government_policy_and_emv(
        out_dir, skip_existing=skip
    )
    payload["us_sector_taxonomy"] = build_us_sector_taxonomy(prepared_root, sec_meta, out_dir)
    payload["cn_sector_taxonomy"] = build_cn_sector_taxonomy(
        prepared_root, out_dir, skip_existing=skip, max_workers=max(2, int(ns.workers))
    )
    mpath = write_hierarchy_manifest(out_dir, payload)
    print(f"[HIERARCHY][COMPLETE] Manifest written to {mpath}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
