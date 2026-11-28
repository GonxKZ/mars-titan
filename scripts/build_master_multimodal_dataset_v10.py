#!/usr/bin/env python3
"""Build BOTH Master v10 Datasets:
- Dataset A: Master v10 Modern (2000-2023 US / 2006-2023 CN, drop-in for all 5 model families)
- Dataset B: Century Pre-2000 Panel (1926-1999 US / 1990-2005 CN, strict cut before 2000/2006)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from mars_titan.data.master_multimodal_fusion_v10_sota import (
    build_century_pre2000_panel_v10,
    build_master_v10_modern_dataset,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Build Dataset A (Master v10 Modern 2000-2023) & Dataset B (Century 1926-1999)."
    )
    ap.add_argument("--master-v9-dir", required=True)
    ap.add_argument("--lake-v10-dir", required=True)
    ap.add_argument("--prepared-root", required=True)
    ap.add_argument("--out-v10-dir", required=True)
    ap.add_argument("--out-century-dir", required=True)
    ap.add_argument("--markets", default="CN,US")
    ap.add_argument("--only-century", action="store_true")
    ap.add_argument("--only-modern", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    ns = parse_args(argv)
    v9_dir = Path(ns.master_v9_dir).expanduser().resolve()
    lake_dir = Path(ns.lake_v10_dir).expanduser().resolve()
    prep_root = Path(ns.prepared_root).expanduser().resolve()
    out_v10 = Path(ns.out_v10_dir).expanduser().resolve()
    out_cent = Path(ns.out_century_dir).expanduser().resolve()
    markets = [m.strip().upper() for m in ns.markets.split(",") if m.strip()]

    report: dict[str, Any] = {"modern_v10": {}, "century_pre2000": {}}
    for mkt in markets:
        if not ns.only_century:
            report["modern_v10"][mkt] = build_master_v10_modern_dataset(
                master_v9_dir=v9_dir,
                lake_v10_dir=lake_dir,
                prepared_root=prep_root,
                out_v10_dir=out_v10,
                market=mkt,
            )
        if not ns.only_modern:
            report["century_pre2000"][mkt] = build_century_pre2000_panel_v10(
                lake_v10_dir=lake_dir,
                out_century_dir=out_cent,
                market=mkt,
            )
    print(json.dumps({k: list(v.keys()) for k, v in report.items()}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
