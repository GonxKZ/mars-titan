#!/usr/bin/env python3
"""Package BOTH complete permanent modality-organized v10 datasets:
1. dataset_v10_moderno_2000_2023/   (US 2000-2023 & CN 2006-2023, organized by modality)
2. dataset_v10_continuo_1926_2023/  (US 1926-2023 & CN 1990-2023, UNBROKEN sin corte en 2000!)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mars_titan.data.dual_complete_datasets_v10 import build_two_complete_datasets_v10


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build BOTH permanent modality-organized v10 datasets (2000+ & 1926+)"
    )
    ap.add_argument("--v10-dir", required=True)
    ap.add_argument("--century-dir", required=True)
    ap.add_argument("--lake-dir", required=True)
    ap.add_argument("--out-modern-dir", required=True)
    ap.add_argument("--out-continuous-dir", required=True)
    ap.add_argument("--markets", default="US,CN")
    ns = ap.parse_args(argv)

    markets = tuple(m.strip().upper() for m in ns.markets.split(",") if m.strip())
    rep = build_two_complete_datasets_v10(
        v10_dir=Path(ns.v10_dir).expanduser().resolve(),
        century_dir=Path(ns.century_dir).expanduser().resolve(),
        lake_dir=Path(ns.lake_dir).expanduser().resolve(),
        out_modern_dir=Path(ns.out_modern_dir).expanduser().resolve(),
        out_continuous_dir=Path(ns.out_continuous_dir).expanduser().resolve(),
        markets=markets,
    )
    print(json.dumps(rep, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
