#!/usr/bin/env python3
"""CLI Builder for Isolated 3rd Market CRYPTO 24/7 Master Lake (pre2024 + sealed 2024).

Usage examples (zero hardcoded paths):
  1. Fast live verification (<90s: dynamic exchange catalog discovery + top 25 coins full real
     2014-2024 daily + 1w/1mo/1y + real Binance Futures funding + real 1m..4h archives +
     lagged FRED/GPR macro + FM-8 additive weekend macro bridge into US/CN equity datasets):
       CUDA_VISIBLE_DEVICES="" python scripts/build_crypto_24x7_master_dataset_v11.py \
         --universe all --max-symbols 25 \
         --out-pre2024-dir "$STATE_DIR/dataset_v11_crypto_24x7_pre2024" \
         --out-holdout-2024-dir "$STATE_DIR/dataset_v11_holdout_2024_crypto" \
         --local-macro-dir "$STATE_DIR/multiframe_market_lake_v10" \
         --bridge-equity-dirs "$STATE_DIR/dataset_v10_moderno_2000_2023" \
           "$STATE_DIR/dataset_v10_continuo_1926_2023"
  2. Full ALL-pairs x 1m..1y resumable historical harvest (all listed + delisted Binance
     Spot/Futures/Vision USDT pairs, 2017-08..2024-12 1m archives):
       CUDA_VISIBLE_DEVICES="" python scripts/build_crypto_24x7_master_dataset_v11.py \
         --universe all --max-symbols -1 --all-intraday-symbols --full-1m-backfill \
         --max-workers 8 \
         --out-pre2024-dir "$STATE_DIR/dataset_v11_crypto_24x7_pre2024" \
         --out-holdout-2024-dir "$STATE_DIR/dataset_v11_holdout_2024_crypto" \
         --local-macro-dir "$STATE_DIR/multiframe_market_lake_v10" \
         --bridge-equity-dirs "$STATE_DIR/dataset_v10_moderno_2000_2023" \
           "$STATE_DIR/dataset_v10_continuo_1926_2023"
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_SRC = REPO_ROOT / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from mars_titan.data.crypto_24x7_master_lake_v11 import (  # noqa: E402
    CRYPTO_TOP20_SYMBOLS,
    build_crypto_24x7_datasets_v11,
)


def _month_range(start_ym: str, end_ym: str) -> list[str]:
    sy, sm = (int(x) for x in start_ym.split("-"))
    ey, em = (int(x) for x in end_ym.split("-"))
    out: list[str] = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build isolated CRYPTO 24/7 pre2024 + sealed 2024 holdout datasets."
    )
    ap.add_argument("--out-pre2024-dir", required=True)
    ap.add_argument("--out-holdout-2024-dir", required=True)
    ap.add_argument("--local-macro-dir", default=None)
    ap.add_argument("--universe", default="top20", choices=("top20", "all"))
    ap.add_argument("--max-symbols", type=int, default=-1)
    ap.add_argument("--symbols", default=None)
    ap.add_argument("--intraday-symbols", default="BTCUSDT,ETHUSDT,BNBUSDT,SOLUSDT,XRPUSDT")
    ap.add_argument("--all-intraday-symbols", action="store_true")
    ap.add_argument("--intraday-months-pre2024", default="2023-12")
    ap.add_argument("--intraday-months-2024", default="2024-01")
    ap.add_argument("--bridge-equity-dirs", nargs="*", default=[])
    ap.add_argument("--full-1m-backfill", action="store_true")
    ap.add_argument("--skip-funding", action="store_true")
    ap.add_argument("--max-workers", type=int, default=6)
    ap.add_argument("--sleep-s", type=float, default=0.02)
    ns = ap.parse_args(argv)

    syms = (
        [s.strip().upper() for s in ns.symbols.split(",") if s.strip()]
        if ns.symbols
        else (None if ns.universe == "all" else list(CRYPTO_TOP20_SYMBOLS))
    )
    intra_syms = (
        None
        if ns.all_intraday_symbols
        else [s.strip().upper() for s in ns.intraday_symbols.split(",") if s.strip()]
    )
    m_pre = (
        _month_range("2017-08", "2023-12")
        if ns.full_1m_backfill
        else [x.strip() for x in ns.intraday_months_pre2024.split(",") if x.strip()]
    )
    m_24 = (
        _month_range("2024-01", "2024-12")
        if ns.full_1m_backfill
        else [x.strip() for x in ns.intraday_months_2024.split(",") if x.strip()]
    )

    rep = build_crypto_24x7_datasets_v11(
        out_pre2024_dir=Path(ns.out_pre2024_dir),
        out_holdout_2024_dir=Path(ns.out_holdout_2024_dir),
        local_macro_dir=Path(ns.local_macro_dir) if ns.local_macro_dir else None,
        symbols=syms,
        universe_mode=ns.universe,
        max_symbols=int(ns.max_symbols),
        intraday_symbols=intra_syms,
        intraday_months_pre2024=m_pre,
        intraday_months_2024=m_24,
        bridge_equity_dataset_dirs=[Path(p) for p in ns.bridge_equity_dirs],
        fetch_funding=not bool(ns.skip_funding),
        max_workers=int(ns.max_workers),
        sleep_s=float(ns.sleep_s),
    )
    compact = dict(
        discovered_exchange_catalog=rep["pre2024"].get("discovered_exchange_catalog"),
        n_symbols_built=len(rep["pre2024"]["symbols"]),
        endpoints_probed=rep["pre2024"]["endpoints_probed"],
        pre2024_post2023_rows=rep["pre2024"]["post_2023_rows"],
        pre2024_artifacts={
            k: dict(rows=v["rows"], min_date=v["min_date"], max_date=v["max_date"])
            for k, v in rep["pre2024"]["artifacts"].items()
        },
        holdout_2024_artifacts={
            k: dict(rows=v["rows"], min_date=v["min_date"], max_date=v["max_date"])
            for k, v in rep["holdout_2024"]["artifacts"].items()
        },
        crypto_macro_bridge=rep["pre2024"]["crypto_macro_bridge_us_cn"],
        equity_dataset_bridges=rep["pre2024"]["equity_dataset_bridges_materialized"],
    )
    print(json.dumps(compact, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
