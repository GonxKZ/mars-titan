#!/usr/bin/env python3
"""Materialize the V13 QuantMind news block on the exact panel grid of each market.

Writes ``<out-root>/blocks/<MKT>/quantmind/`` with ``features.npy`` [T, N, 14] float32,
``mask.npy`` [T, N] uint8 and ``manifest.json``, plus a coverage report in ``<out-root>/logs``.

Sessions and assets come from ``<out-root>/panels/<MKT>/{session_epochs.npy,tickers.json}``. The
news comes from the pre-2024 edition of the dataset; a row stamped on or after 2024-01-01 makes the
run fail. No LLM, no network.

Typical runs (shared machine):

    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 nice -n 10 systemd-run --user --scope -q \
        -p MemoryMax=8G -p MemorySwapMax=0 -- python scripts/materialize_quantmind_block_v13.py \
        --markets CN

    ... -p MemoryMax=16G ... python scripts/materialize_quantmind_block_v13.py \
        --markets US --asset-groups 16 --workers 4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from mars_titan.data.quantmind_block_v13 import (  # noqa: E402
    BLOCK_NAME,
    DEFAULT_NEWS_DATASET,
    DEFAULT_OUT_ROOT,
    coverage_by_year_cells,
    materialize_quantmind_block,
)


def existing_news_coverage(panel_dir: Path, session_epochs: np.ndarray) -> dict[str, Any]:
    """Coverage by year of the news already stored in the panel (for comparison only)."""
    out: dict[str, Any] = {}
    active = np.load(panel_dir / "active_mask.npy", mmap_mode="r")
    news_p, mod_p = panel_dir / "news_compact.npy", panel_dir / "mod_mask.npy"
    if news_p.is_file():
        news = np.load(news_p, mmap_mode="r")
        out["news_compact_shape"] = [int(x) for x in news.shape]
        per_channel: dict[str, Any] = {}
        for ch in range(int(news.shape[2])):
            nonzero = np.zeros(active.shape, dtype=bool)
            for lo in range(0, int(news.shape[0]), 256):
                nonzero[lo : lo + 256] = np.asarray(news[lo : lo + 256, :, ch]) != 0
            per_channel[f"channel_{ch}"] = {
                year: row["pct_of_active_cells"]
                for year, row in coverage_by_year_cells(nonzero, session_epochs, active).items()
            }
        out["news_compact_nonzero_pct_of_active_cells_by_year"] = per_channel
    if mod_p.is_file():
        mod = np.load(mod_p, mmap_mode="r")
        out["mod_mask_shape"] = [int(x) for x in mod.shape]
        out["mod_mask_pct_of_active_cells_by_year"] = {
            f"column_{k}": {
                year: row["pct_of_active_cells"]
                for year, row in coverage_by_year_cells(
                    np.asarray(mod[:, :, k]) != 0, session_epochs, active
                ).items()
            }
            for k in range(int(mod.shape[2]))
        }
    return out


def coverage_report(manifest: Mapping[str, Any], panel_dir: Path) -> dict[str, Any]:
    """Compact report: cells with events by year, events by category, previous news coverage."""
    epochs = np.load(panel_dir / "session_epochs.npy").astype(np.int64)
    stats = manifest["event_stats"]
    return {
        "block": manifest["block"],
        "market": manifest["market"],
        "generated_utc": manifest["generated_utc"],
        "shape": manifest["shape"],
        "files": manifest["files"],
        "observed_fraction": manifest["observed_fraction"],
        "coverage_cells_by_year": manifest["coverage_cells_by_year"],
        "events_by_source_and_year": stats.get("events_by_source_and_year", {}),
        "events_by_category": stats.get("events_by_category", {}),
        "events_by_category_and_year": stats.get("events_by_category_and_year", {}),
        "events_without_category": stats.get("events_without_category", 0),
        "timing_classes": stats.get("timing_classes", {}),
        "sources": manifest["sources"],
        "extractor": {k: v for k, v in manifest["extractor"].items() if k != "groups"},
        "existing_dataset_news": existing_news_coverage(panel_dir, epochs),
    }


def _summary(manifest: Mapping[str, Any]) -> str:
    files = manifest["files"]
    parts = [
        f"{name}: {info['bytes']} bytes sha256={info['sha256']}" for name, info in files.items()
    ]
    head = f"{manifest['block']} {manifest['market']} shape={manifest['shape']}"
    return f"{head} observed_fraction={manifest['observed_fraction']} | " + " | ".join(parts)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--markets", nargs="+", default=["CN", "US"], choices=("US", "CN"))
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--panels-root", type=Path, default=None, help="default <out-root>/panels")
    parser.add_argument("--news-root", type=Path, default=DEFAULT_NEWS_DATASET)
    parser.add_argument("--block-name", default=BLOCK_NAME)
    parser.add_argument("--asset-groups", type=int, default=1, help="1 = a single extractor call")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--max-events-per-ticker-day",
        type=int,
        default=200,
        help="drop a (ticker, UTC day) when the feed gives it more articles than this; 0 = off",
    )
    parser.add_argument("--no-gate-inactive", action="store_true")
    parser.add_argument("--verify-columns", type=int, default=64)
    parser.add_argument("--bridge-sample", type=int, default=2000)
    parser.add_argument("--report-dir", type=Path, default=None, help="default <out-root>/logs")
    args = parser.parse_args(argv)

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    report_dir = args.report_dir if args.report_dir is not None else args.out_root / "logs"
    panels_root = args.panels_root if args.panels_root is not None else args.out_root / "panels"
    for market in args.markets:
        manifest = materialize_quantmind_block(
            market,
            out_root=args.out_root,
            panels_root=panels_root,
            news_root=args.news_root,
            block_name=args.block_name,
            n_groups=args.asset_groups,
            workers=args.workers,
            max_events_per_ticker_day=args.max_events_per_ticker_day or None,
            gate_inactive=not args.no_gate_inactive,
            verify_columns=args.verify_columns,
            bridge_sample=args.bridge_sample,
        )
        print(f"[v13-quantmind] {_summary(manifest)}", flush=True)
        report = coverage_report(manifest, panels_root / market)
        report_dir.mkdir(parents=True, exist_ok=True)
        dst = report_dir / f"{args.block_name}_coverage_{market}.json"
        tmp = dst.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False), "utf-8")
        os.replace(tmp, dst)
        print(f"[v13-quantmind] coverage report: {dst}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
