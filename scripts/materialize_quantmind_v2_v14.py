#!/usr/bin/env python3
"""Materialize the expanded observed-only CSR ``quantmind_v2`` block (Dataset V14).

Ingests all present pre-2024 multi-source news/filing/macro datasets across existing lakes
and ``external_v14``, enforces the fail-closed post-2024 blocklist (rejecting
``jevm_cls_jinshi_all``, ``finrpt_cn``, ``holdout_2024``, and ``>= 2024`` timestamps),
applies exact exchange-timezone market-close cutoffs (US ``16:00 ET`` / CN ``15:00 CST``),
and writes compact CSR ``v14_csr_block_1`` (``~15-50 MB`` instead of dense multi-GB!).

Example:
    CUDA_VISIBLE_DEVICES="" PYTHONPATH=src:scripts python scripts/materialize_quantmind_v2_v14.py \
        --markets US,CN \
        --out-root ~/.local/state/mars-titan/dataset_v14_complete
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

from mars_titan.data.crypto_context_v13 import refuse_sealed_path  # noqa: E402
from mars_titan.data.dataset_v13 import load_grid  # noqa: E402
from mars_titan.data.quantmind_v2_v14 import (  # noqa: E402
    BLOCK_NAME,
    assert_path_allowed,
    compute_quantmind_v2_csr,
    load_all_market_events_v2,
    write_quantmind_v2_csr,
)

_STATE = Path.home() / ".local" / "state" / "mars-titan"
DEFAULT_NEWS_DATASET = _STATE / "dataset_v10_moderno_2000_2023"
DEFAULT_LAKE_NEWS = _STATE / "multiframe_market_lake_v10" / "financial_news"
DEFAULT_FINMULTITIME = _STATE / "external_v13" / "finmultitime"
DEFAULT_EXTERNAL_V14 = _STATE / "external_v14"


def _log(msg: str) -> None:
    print(f"[v14-quantmind-v2 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _load_target_grid(
    market: str, out_root: Path, grid_root: Path | None
) -> tuple[np.ndarray, list[str]]:
    if grid_root is not None:
        gdir = refuse_sealed_path(grid_root / market)
        epochs = np.asarray(
            np.load(gdir / "session_epochs.npy", allow_pickle=False), dtype=np.int64
        )
        tickers = [str(t) for t in json.loads((gdir / "tickers.json").read_text(encoding="utf-8"))]
        return epochs, tickers
    return load_grid(out_root, market)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--markets", default="US,CN")
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--grid-root", type=Path, default=None)
    ap.add_argument(
        "--panels-root", type=Path, default=None, help="optional root with {MKT}/active_mask.npy"
    )
    ap.add_argument("--news-dataset-root", type=Path, default=DEFAULT_NEWS_DATASET)
    ap.add_argument("--lake-news-root", type=Path, default=DEFAULT_LAKE_NEWS)
    ap.add_argument("--finmultitime-root", type=Path, default=DEFAULT_FINMULTITIME)
    ap.add_argument("--external-v14-root", type=Path, default=DEFAULT_EXTERNAL_V14)
    ap.add_argument("--block-name", default=BLOCK_NAME)
    ap.add_argument("--decay-carry-sessions", type=int, default=21)
    ap.add_argument("--max-events-per-ticker-day", type=int, default=100)
    args = ap.parse_args(argv)

    markets = [m.strip().upper() for m in args.markets.split(",") if m.strip()]
    for mkt in markets:
        t0 = time.monotonic()
        epochs, tickers = _load_target_grid(mkt, args.out_root, args.grid_root)
        active = None
        if args.panels_root is not None:
            am_p = args.panels_root / mkt / "active_mask.npy"
            if am_p.is_file():
                active = np.load(am_p, mmap_mode="r")
        _log(
            f"[{mkt}] loading multi-source pre-2024 news/filings "
            f"(T={epochs.size}, N={len(tickers)})"
        )
        events, load_stats = load_all_market_events_v2(
            mkt,
            tickers=tickers,
            news_dataset_root=args.news_dataset_root if args.news_dataset_root.is_dir() else None,
            lake_news_root=args.lake_news_root if args.lake_news_root.is_dir() else None,
            finmultitime_root=args.finmultitime_root if args.finmultitime_root.is_dir() else None,
            external_v14_root=args.external_v14_root if args.external_v14_root.is_dir() else None,
        )
        _log(
            f"[{mkt}] loaded {len(events):,} sealed events in "
            f"{time.monotonic() - t0:.1f}s: {load_stats}"
        )
        csr = compute_quantmind_v2_csr(
            events,
            session_epochs=epochs,
            tickers=tickers,
            market=mkt,
            active_mask=active,
            max_events_per_ticker_day=args.max_events_per_ticker_day or None,
            decay_carry_sessions=args.decay_carry_sessions,
        )
        out_dir = assert_path_allowed(args.out_root / "blocks" / mkt / args.block_name)
        manifest = write_quantmind_v2_csr(
            out_dir,
            csr=csr,
            session_epochs=epochs,
            tickers=tickers,
            extra={
                "block": args.block_name,
                "market": mkt,
                "source_stats": load_stats,
                "csr_stats": csr.stats,
            },
            allow_dead_columns=False,
        )
        dt_s = time.monotonic() - t0
        _log(
            f"[{mkt}] {args.block_name} DONE: nnz={manifest['nnz']:,} "
            f"obs_frac={manifest['observed_fraction']} elapsed={dt_s:.1f}s"
        )
        print(
            json.dumps(
                {
                    "market": mkt,
                    "block": args.block_name,
                    "nnz": manifest["nnz"],
                    "n_channels": len(manifest["feature_names"]),
                    "observed_fraction": manifest["observed_fraction"],
                    "source_stats": load_stats,
                },
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
