#!/usr/bin/env python3
"""Mark a v13 feature block as verified, writing the evidence next to it (VERIFIED.json).

A block is marked only if: every file hash matches its manifest, its train-only scaler is bound to
the current feature file, and the leakage screens (cross-sectional IC and, for market-wide
channels, time-series correlation with the next mean label) show no flag among its channels.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mars_titan.data.dataset_v13 import (  # noqa: E402
    SCALER_FILE,
    VERIFIED_MARKER,
    FeatureBlock,
    grid_tickers_sha256,
    load_grid,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Mark a v13 block as verified")
    ap.add_argument("--market", required=True, choices=("US", "CN", "CRYPTO"))
    ap.add_argument("--block", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--screen-json", action="append", default=[], help="validate_features output")
    ap.add_argument("--evidence", action="append", default=[], help="free text: command -> result")
    ns = ap.parse_args(argv)
    root = Path(ns.data_root)
    epochs, tickers = load_grid(root, ns.market)
    bdir = root / "blocks" / ns.market / ns.block
    blk = FeatureBlock(
        bdir,
        grid_epochs=epochs,
        n_assets=len(tickers),
        grid_tickers_sha=grid_tickers_sha256(root, ns.market),
        grid_tickers=tickers,
    )
    n_files = blk.verify_files()
    blk.load_scaler()
    prefix = f"{ns.block}:"
    screens: list[dict[str, Any]] = []
    for sp in ns.screen_json:
        rep = json.loads(Path(sp).read_text(encoding="utf-8"))
        if rep.get("market") != ns.market or ns.block not in (rep.get("blocks") or []):
            raise SystemExit(f"{sp}: not a screen of {ns.market}/{ns.block}")
        seen = (rep.get("block_files") or {}).get(ns.block) or {}
        if (
            seen.get("features_sha256") != blk.sha256.get("features.npy")
            or seen.get("mask_sha256") != blk.sha256.get("mask.npy")
            or seen.get("scaler_sha256") != blk.scaler_sha256
        ):
            raise SystemExit(f"{sp}: the screen was run on other files of {ns.block}; rerun it")
        rows = [
            r
            for r in rep["modalities"].get("physics_v4", [])
            if str(r.get("name", "")).startswith(prefix) and ":mask[" not in str(r.get("name"))
        ]
        if not rows:
            raise SystemExit(f"{sp}: no channel of {ns.block} was screened")
        bad = [r["name"] for r in rows if r.get("leakage_flag") or r.get("ts_leakage_flag")]
        nonfinite = sum(int(r.get("nonfinite_cells", 0)) for r in rows)
        if bad or nonfinite:
            raise SystemExit(f"{sp}: flags {bad} non-finite cells {nonfinite}; NOT verified")
        xs = [abs(r["ic_mean"]) for r in rows if r["ic_days"] > 0]
        ts = [abs(r["ts_corr_next_mean_label"]) for r in rows if r["ts_sessions"] > 0]
        screens.append(
            {
                "file": Path(sp).name,
                "part": rep.get("part"),
                "sessions_used": rep.get("sessions_used"),
                "rows_used": rep.get("rows_used"),
                "channels_screened": len(rows),
                "max_abs_cross_sectional_ic": max(xs) if xs else None,
                "max_abs_time_series_corr": max(ts) if ts else None,
                "leak_threshold": rep.get("leak_threshold"),
                "dataset_sha256": rep.get("dataset_sha256"),
            }
        )
    if not screens:
        raise SystemExit("at least one --screen-json is required")
    sc_raw = (bdir / SCALER_FILE).read_bytes()
    out = {
        "schema": "block_verified_v13",
        "market": ns.market,
        "block": ns.block,
        "verified_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "files_hash_checked": n_files,
        "features_sha256": blk.sha256.get("features.npy"),
        "mask_sha256": blk.sha256.get("mask.npy"),
        "scaler_sha256": hashlib.sha256(sc_raw).hexdigest(),
        "scaler_fit_before_epoch_day": json.loads(sc_raw.decode("utf-8"))["fit_before_epoch_day"],
        "on_panel_grid": blk.on_panel_grid,
        "per_asset": blk.per_asset,
        "feature_shape": list(blk.feat_shape),
        "mask_shape": list(blk.mask_shape),
        "leakage_screens": screens,
        "evidence": list(ns.evidence),
    }
    tmp = bdir / (VERIFIED_MARKER + ".tmp")
    tmp.write_text(json.dumps(out, indent=1), encoding="utf-8")
    tmp.replace(bdir / VERIFIED_MARKER)
    print(
        f"[VERIFIED][{ns.market}][{ns.block}] files={n_files} screens={len(screens)} "
        f"max|IC|={max((s['max_abs_cross_sectional_ic'] or 0.0) for s in screens):.4f} "
        f"max|ts|={max((s['max_abs_time_series_corr'] or 0.0) for s in screens):.4f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
