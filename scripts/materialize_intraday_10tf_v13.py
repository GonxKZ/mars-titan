#!/usr/bin/env python
"""Materialize the strictly causal intraday blocks (v13) for US and CN.

``--block intraday_10tf`` (default) is the 10-timeframe microstructure tensor; ``--block
intraday_traj`` is its companion with the 30m intra-session trajectory (float32 ``[T, N, S, 6]``,
mask uint8 ``[T, N, S]``, S = 13 US / 8 CN). Each invocation touches one block only.

Writes, per market, ``<out-root>/blocks/<MKT>/intraday_10tf/`` with ``features.npy``, ``mask.npy``,
``axes.npz``, ``progress.json`` and ``manifest.json``. Work proceeds year by year (each year is
computed in memory and written once) and is resumable per (timeframe, year) unit; pass
``--timeframes`` to materialize the most valuable timeframes first (1d, 1w, 1mo, 1y, 4h, 1h, 30m,
15m, 5m, 1m). All paths are CLI arguments.

Example (bounded resources, no GPU):

    CUDA_VISIBLE_DEVICES="" PYTHONPATH=src:scripts nice -n 10 systemd-run --user --scope -q \
        -p MemoryMax=16G -p MemorySwapMax=0 -- python scripts/materialize_intraday_10tf_v13.py \
        --lake-root <lake> --weekly-root <dataset_a> --index-root <master_dataset> \
        --grid-root <dataset_v13_launch>/panels --out-root <dataset_v13_launch> \
        --threads 6 --workers 5 --memory-limit-gb 16
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from mars_titan.data import multires_10tf_vectorized_v13 as v13


def _config(ns: argparse.Namespace, market: str) -> v13.MaterializeConfig:
    return v13.MaterializeConfig(
        market=market,
        lake_root=Path(ns.lake_root),
        weekly_path=Path(ns.weekly_root)
        / market
        / "precios_multiresolucion"
        / "1w"
        / "all_weeks.parquet",
        index_path=Path(ns.index_root) / market / f"universe_index_{market}.npz",
        out_dir=Path(ns.out_root) / "blocks" / market / ns.block,
        threads=ns.threads,
        workers=ns.workers,
        memory_limit_gb=ns.memory_limit_gb,
        target_chunk_rows=ns.target_chunk_rows,
        grid_dir=Path(ns.grid_root) / market if ns.grid_root else None,
    )


def _log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--markets", default="CN,US")
    ap.add_argument(
        "--block",
        default="intraday_10tf",
        choices=("intraday_10tf", v13.TRAJ_BLOCK_NAME),
        help="which block to materialize, verify and describe",
    )
    ap.add_argument("--lake-root", required=True, help="multiframe lake root holding {MKT}/{tf}/")
    ap.add_argument(
        "--weekly-root",
        required=True,
        help="dataset root holding {MKT}/precios_multiresolucion/1w/",
    )
    ap.add_argument(
        "--index-root", required=True, help="root holding {MKT}/universe_index_{MKT}.npz"
    )
    ap.add_argument(
        "--grid-root",
        default="",
        help="optional root holding the canonical {MKT}/session_epochs.npy and tickers.json; "
        "the block must match it exactly once those files exist",
    )
    ap.add_argument(
        "--out-root", required=True, help="blocks/{MKT}/intraday_10tf is created below it"
    )
    ap.add_argument("--timeframes", default=",".join(v13.MATERIALIZATION_ORDER))
    ap.add_argument("--years", default="", help="comma-separated years (default: all index years)")
    ap.add_argument("--threads", type=int, default=6, help="total thread budget")
    ap.add_argument("--workers", type=int, default=1, help="worker processes for intraday chunks")
    ap.add_argument("--memory-limit-gb", type=float, default=16.0)
    ap.add_argument("--target-chunk-rows", type=int, default=6_000_000)
    ap.add_argument(
        "--verify-pairs", type=int, default=0, help="reference check on N random pairs per market"
    )
    ap.add_argument("--verify-seed", type=int, default=20261129)
    ap.add_argument(
        "--skip-materialize", action="store_true", help="only verify and/or write manifests"
    )
    ap.add_argument("--skip-manifest", action="store_true")
    ns = ap.parse_args(argv)

    markets = [m.strip().upper() for m in ns.markets.split(",") if m.strip()]
    wanted = [t.strip() for t in ns.timeframes.split(",") if t.strip()]
    years = [int(y) for y in ns.years.split(",") if y.strip()] or None
    configs = {m: _config(ns, m) for m in markets}
    trajectory = ns.block == v13.TRAJ_BLOCK_NAME

    if not ns.skip_materialize:
        t_all = time.monotonic()
        for market in markets:
            t0 = time.monotonic()
            if trajectory:
                v13.materialize_trajectory_block(configs[market], years=years, log=_log)
            else:
                v13.materialize_block(configs[market], timeframes=wanted, years=years, log=_log)
            _log(f"[{market}] finished in {time.monotonic() - t0:.1f}s")
        _log(f"materialization finished in {time.monotonic() - t_all:.1f}s")

    status = 0
    for market in markets:
        cfg = configs[market]
        verification = None
        if ns.verify_pairs > 0 and trajectory:
            verification = v13.verify_trajectory_against_reference(
                cfg, n_pairs=ns.verify_pairs, seed=ns.verify_seed
            )
            _log(
                f"[{market}] trajectory check: pairs={verification['n_pairs']} "
                f"slices={verification['n_slices_compared']} values={verification['n_values']} "
                f"exact={verification['n_exact']} max_abs={verification['max_abs_err']:.3e} "
                f"slot_mismatches={verification['slot_mismatches']}"
            )
        elif ns.verify_pairs > 0:
            verification = v13.verify_block_against_reference(
                cfg, n_pairs=ns.verify_pairs, seed=ns.verify_seed
            )
            _log(
                f"[{market}] reference check: pairs={verification['n_pairs']} "
                f"values={verification['n_values']} exact={verification['n_exact']} "
                f"max_abs={verification['max_abs_err']:.3e} "
                f"max_rel={verification['max_rel_err']:.3e} "
                f"mask_mismatches={verification['mask_mismatches']}"
            )
        if verification is not None and not verification["passed"]:
            status = 1
        if not ns.skip_manifest:
            finalize = v13.finalize_trajectory_manifest if trajectory else v13.finalize_manifest
            manifest = finalize(cfg, verification=verification)
            summary = dict(
                market=market,
                block=manifest["block"],
                complete=manifest["complete"],
                coverage=manifest["coverage_by_year" if trajectory else "coverage_by_timeframe"],
                files=manifest["files"],
                session_epochs_sha256=manifest["session_epochs_sha256"],
                tickers_sha256=manifest["tickers_sha256"],
                canonical_grid=manifest["canonical_grid"],
            )
            print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return status


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
