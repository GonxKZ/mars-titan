#!/usr/bin/env python3
"""Coverage and integrity report of the v13 dataset (no evaluation labels are read).

Per market: sessions and rows per year in each store, share of trading (session, asset) cells
with each base modality observed (from the panel masks), coverage of every feature block by
year, split sizes of the four arms and the content digests that identify the data exactly.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mars_titan.data.dataset_v13 import (  # noqa: E402
    BLOCK_ORDER,
    DATASET_ARMS,
    SCALER_FILE,
    VERIFIED_MARKER,
    load_v13_splits,
)
from mars_titan.data.session_store_v13 import SessionStore  # noqa: E402

_EPOCH = datetime.date(1970, 1, 1)
MODALITY_NAMES = ("prices", "fundamentals", "macro", "news", "charts")


def _years(days: np.ndarray) -> np.ndarray:
    return np.asarray([(_EPOCH + datetime.timedelta(days=int(d))).year for d in days])


def _store_by_year(store: SessionStore) -> dict[str, dict[str, int]]:
    yrs = _years(store.day_ints)
    rows = store.rows_per_session
    out: dict[str, dict[str, int]] = {}
    for y in np.unique(yrs):
        sel = yrs == y
        out[str(int(y))] = {
            "sessions": int(sel.sum()),
            "rows": int(rows[sel].sum()),
            "max_assets": int(rows[sel].max()),
        }
    return out


def _panel_modalities(panel_dir: Path) -> dict[str, dict[str, float]]:
    epochs = np.load(panel_dir / "session_epochs.npy")
    mm = np.load(panel_dir / "mod_mask.npy", mmap_mode="r")
    yrs = _years(epochs)
    out: dict[str, dict[str, float]] = {}
    for y in np.unique(yrs):
        m = np.asarray(mm[yrs == y])
        traded = m[:, :, 0] > 0
        n = max(int(traded.sum()), 1)
        row: dict[str, float] = {"trading_cells": float(traded.sum())}
        for k, name in enumerate(MODALITY_NAMES):
            if k == 0:
                continue
            row[f"{name}_pct"] = round(100.0 * float((m[:, :, k][traded] > 0).sum()) / n, 2)
        row["assets_trading_per_day"] = round(
            float(traded.sum()) / max(int((yrs == y).sum()), 1), 1
        )
        out[str(int(y))] = row
    return out


def build_report(data_root: Path) -> dict[str, Any]:
    rep: dict[str, Any] = {"schema": "dataset_v13_coverage", "markets": {}}
    for mkt in ("US", "CN"):
        sroot = data_root / "store" / mkt
        if not (sroot / "modern" / "manifest.json").is_file():
            continue
        m: dict[str, Any] = {"stores": {}, "blocks": {}, "arms": {}}
        for part in ("modern", "century", "century_gemini_d01"):
            if not (sroot / part / "manifest.json").is_file():
                continue
            st = SessionStore(sroot / part)
            days = st.day_ints
            m["stores"][part] = {
                "sessions": len(st),
                "rows": int(st.rows_per_session.sum()),
                "first_date": str(_EPOCH + datetime.timedelta(days=int(days[0]))),
                "last_date": str(_EPOCH + datetime.timedelta(days=int(days[-1]))),
                "max_assets_in_a_session": int(st.rows_per_session.max()),
                "content_sha256": st.content_sha256,
                "by_year": _store_by_year(st),
            }
        pdir = data_root / "panels" / mkt
        if (pdir / "mod_mask.npy").is_file():
            m["base_modalities_pct_of_trading_cells_by_year"] = _panel_modalities(pdir)
        for name in BLOCK_ORDER:
            bdir = data_root / "blocks" / mkt / name
            if not (bdir / "manifest.json").is_file():
                continue
            man = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
            m["blocks"][name] = {
                "shape": man.get("shape"),
                "observed_fraction": man.get("observed_fraction"),
                "first_date": man.get("min_session_date"),
                "last_date": man.get("max_session_date"),
                "features_sha256": (man.get("files") or {}).get("features.npy", {}).get("sha256"),
                "mask_sha256": (man.get("files") or {}).get("mask.npy", {}).get("sha256"),
                "has_scaler": (bdir / SCALER_FILE).is_file(),
                "verified": (bdir / VERIFIED_MARKER).is_file(),
                "n_channels": len(man.get("feature_names") or []),
            }
        for arm in DATASET_ARMS:
            try:
                sp = load_v13_splits(mkt, arm, data_root)
            except FileNotFoundError:
                continue
            m["arms"][arm] = {
                "train_sessions": len(sp["train"]),
                "val_sessions": len(sp["val"]),
                "cal_sessions": len(sp["cal"]),
                "eval_sessions": len(sp["eval"]),
                "train_rows": sp["train"].n_rows(),
                "first_train_day": int(sp["train"].day_ints()[0]),
                "first_val_day": int(sp["val"].day_ints()[0]),
                "first_eval_day": int(sp["eval"].day_ints()[0]),
                "last_eval_day": int(sp["eval"].day_ints()[-1]),
                "historical_sessions": int(sp.get("continuous_century_prepended", 0)),
                "purge_sessions": int(sp.get("purge_sessions", 0)),
                "dataset_sha256": sp["dataset_sha256"],
                "physics_dim": int(sp["dims"]["physics_dim"]),
            }
        rep["markets"][mkt] = m
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="v13 dataset coverage report")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ns = ap.parse_args(argv)
    rep = build_report(Path(ns.data_root))
    out = Path(ns.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    for mkt, m in rep["markets"].items():
        print(f"== {mkt}")
        for part, s in m["stores"].items():
            print(
                f"  store/{part:19s} {s['sessions']:6d} sessions {s['rows']:10d} rows "
                f"{s['first_date']}..{s['last_date']} max_assets={s['max_assets_in_a_session']}"
            )
        for arm, a in m["arms"].items():
            print(
                f"  arm {arm:18s} train={a['train_sessions']:6d} val={a['val_sessions']} "
                f"cal={a['cal_sessions']} eval={a['eval_sessions']} rows={a['train_rows']}"
            )
        for name, b in m["blocks"].items():
            print(
                f"  block {name:15s} shape={b['shape']} observed={b['observed_fraction']} "
                f"scaler={b['has_scaler']} verified={b['verified']}"
            )
        mod = m.get("base_modalities_pct_of_trading_cells_by_year") or {}
        ys = sorted(mod)
        for y in ys[:: max(1, len(ys) // 8)] + ys[-1:]:
            r = mod[y]
            print(
                f"  {y}: assets/day={r['assets_trading_per_day']:7.1f} "
                f"fundamentals={r['fundamentals_pct']:5.1f}% macro={r['macro_pct']:5.1f}% "
                f"news={r['news_pct']:5.1f}% charts={r['charts_pct']:5.1f}%"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
