#!/usr/bin/env python3
"""Materialize the survivorship-free ``crypto_context_v2`` block (Dataset V14).

Supports aligning to BOTH modern (2000+/2006+) AND continuous century (1926+/1993+)
session calendars, writing ``<out-root>/blocks/<MKT>/crypto_context_v2/`` via
``write_feature_block`` with strict ``< 2024-01-01`` seal, strict market-close UTC
cutoffs, FP32 features, explicit uint8 masks, and zero dead/constant columns.

Example:
    PYTHONPATH=src:scripts python scripts/materialize_crypto_context_v2_v14.py \
        --markets US,CN \
        --grid-root ~/.local/state/mars-titan/dataset_v14_complete/grid \
        --out-root ~/.local/state/mars-titan/dataset_v14_complete \
        --include-optional-derivs
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from mars_titan.data.crypto_context_v2_v14 import (  # noqa: E402
    BLOCK_NAME,
    compute_crypto_context_v2,
    load_crypto_v2_aligned_panel,
    write_crypto_context_v2_block,
)
from mars_titan.data.crypto_context_v13 import refuse_sealed_path  # noqa: E402
from mars_titan.data.dataset_v13 import load_grid  # noqa: E402

_STATE = Path.home() / ".local" / "state" / "mars-titan"
DEFAULT_BINANCE_VISION = _STATE / "external_v13" / "binance_vision"
DEFAULT_BINANCE_DERIVS = _STATE / "external_v14" / "binance_derivs"
DEFAULT_V11_DAILY = (
    _STATE
    / "dataset_v11_crypto_24x7_pre2024"
    / "CRYPTO"
    / "precios_multiresolucion"
    / "1d"
    / "all_days.parquet"
)
DEFAULT_V11_FUNDING = (
    _STATE
    / "dataset_v11_crypto_24x7_pre2024"
    / "CRYPTO"
    / "derivados"
    / "funding_rate_pre2024.parquet"
)


def _log(msg: str) -> None:
    print(f"[v14-crypto-v2 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _load_session_calendar(
    *,
    market: str,
    grid_root: Path | None,
    out_root: Path,
    century_calendar_npy: Path | None,
) -> np.ndarray:
    if century_calendar_npy is not None:
        p = refuse_sealed_path(century_calendar_npy)
        return np.asarray(np.load(p, allow_pickle=False), dtype=np.int64)
    if grid_root is not None:
        p = refuse_sealed_path(grid_root / market / "session_epochs.npy")
        return np.asarray(np.load(p, allow_pickle=False), dtype=np.int64)
    epochs, _ = load_grid(out_root, market)
    return epochs


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--markets", default="US,CN", help="comma-separated markets (US,CN)")
    ap.add_argument("--out-root", type=Path, required=True, help="dataset v14 output root")
    ap.add_argument(
        "--grid-root",
        type=Path,
        default=None,
        help="optional directory containing {MKT}/session_epochs.npy (defaults to <out-root>/grid)",
    )
    ap.add_argument(
        "--century-epochs-npy",
        type=Path,
        default=None,
        help="optional explicit continuous century session_epochs.npy (1926+/1993+)",
    )
    ap.add_argument("--block-name", default=BLOCK_NAME)
    ap.add_argument("--binance-vision-dir", type=Path, default=DEFAULT_BINANCE_VISION)
    ap.add_argument("--binance-derivs-dir", type=Path, default=DEFAULT_BINANCE_DERIVS)
    ap.add_argument("--v11-daily-parquet", type=Path, default=DEFAULT_V11_DAILY)
    ap.add_argument("--v11-funding-parquet", type=Path, default=DEFAULT_V11_FUNDING)
    ap.add_argument(
        "--include-optional-derivs",
        action="store_true",
        help="include non-dead external_v14/binance_derivs OI/basis/L-S channels when present",
    )
    ap.add_argument("--no-dst-aware", action="store_true", help="use fixed 21:00 UTC US cutoff")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args(argv)

    markets = [m.strip().upper() for m in args.markets.split(",") if m.strip()]
    for mkt in markets:
        t0 = time.monotonic()
        epochs = _load_session_calendar(
            market=mkt,
            grid_root=args.grid_root,
            out_root=args.out_root,
            century_calendar_npy=args.century_epochs_npy,
        )
        _log(
            f"[{mkt}] loading survivorship-free Binance Vision + v11 baseline "
            f"(sessions={epochs.size}, optional_derivs={args.include_optional_derivs})"
        )
        panel = load_crypto_v2_aligned_panel(
            mkt,
            binance_vision_dir=args.binance_vision_dir,
            v11_crypto_daily_path=args.v11_daily_parquet
            if args.v11_daily_parquet.is_file()
            else None,
            v11_crypto_funding_path=(
                args.v11_funding_parquet if args.v11_funding_parquet.is_file() else None
            ),
            binance_derivs_dir=(
                args.binance_derivs_dir
                if args.include_optional_derivs and args.binance_derivs_dir.is_dir()
                else None
            ),
            dst_aware=not args.no_dst_aware,
            threads=args.threads,
        )
        feats, mask, names, meta = compute_crypto_context_v2(
            epochs,
            panel,
            include_optional_derivs=args.include_optional_derivs,
            allow_dead_columns=False,
        )
        out_dir = refuse_sealed_path(args.out_root / "blocks" / mkt / args.block_name)
        manifest = write_crypto_context_v2_block(
            out_dir,
            features=feats,
            mask=mask,
            feature_names=names,
            session_epochs=epochs,
            extra={
                "block": args.block_name,
                "market": mkt,
                "crypto_v2_meta": meta,
            },
            allow_dead_columns=False,
        )
        dt_s = time.monotonic() - t0
        _log(
            f"[{mkt}] DONE {args.block_name}: shape={manifest['shape']} "
            f"obs_frac={manifest['observed_fraction']} elapsed={dt_s:.1f}s"
        )
        print(
            json.dumps(
                {
                    "market": mkt,
                    "block": args.block_name,
                    "shape": manifest["shape"],
                    "n_channels": len(names),
                    "observed_fraction": manifest["observed_fraction"],
                    "optional_derivs_included": meta["optional_derivs_included"],
                    "optional_derivs_omitted": meta["optional_derivs_omitted"],
                },
                indent=2,
                sort_keys=True,
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
