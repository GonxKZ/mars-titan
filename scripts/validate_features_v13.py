#!/usr/bin/env python3
"""Screen every input channel of the v13 dataset before training (training sessions only).

Per channel and modality: coverage, non-finite values, cross-sectional outliers, daily
cross-sectional rank IC against the next-session label, quarterly stability (IC information
ratio, share of positive quarters) and a leakage flag (|mean daily IC| above a threshold needs an
explained mechanism). Evaluation sessions are never read.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mars_titan.data.dataset_v13 import (  # noqa: E402
    available_blocks,
    build_block_transforms,
    load_v13_splits,
)

MODALITIES: tuple[str, ...] = ("prices", "fundamentals", "macro", "news", "charts", "physics_v4")
_EPOCH = datetime.date(1970, 1, 1)


def _quarter_index(day_int: int) -> int:
    d = _EPOCH + datetime.timedelta(days=int(day_int))
    return d.year * 4 + (d.month - 1) // 3


def rank_ic_columns(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Spearman rank IC of every column of `x` [n, F] against `y` [n]; NaN if undefined."""
    n = x.shape[0]
    out = np.full(x.shape[1], np.nan, dtype=np.float64)
    if n < 8:
        return out
    ry = rankdata(y, method="average").astype(np.float64)
    ry -= ry.mean()
    sy = float(np.sqrt((ry * ry).sum()))
    if sy <= 0.0:
        return out
    varying = np.ptp(x, axis=0) > 0
    if not bool(varying.any()):
        return out
    rx = rankdata(x[:, varying], method="average", axis=0).astype(np.float64)
    rx -= rx.mean(axis=0, keepdims=True)
    sx = np.sqrt((rx * rx).sum(axis=0))
    ok = sx > 0
    ic = np.full(rx.shape[1], np.nan, dtype=np.float64)
    ic[ok] = (rx[:, ok] * ry[:, None]).sum(axis=0) / (sx[ok] * sy)
    out[varying] = ic
    return out


class _Acc:
    def __init__(self, width: int) -> None:
        self.n_sess = 0
        self.ic_sum = np.zeros(width)
        self.ic_sq = np.zeros(width)
        self.ic_cnt = np.zeros(width)
        self.cells = 0
        self.nonzero = np.zeros(width)
        self.nonfinite = np.zeros(width)
        self.out5 = np.zeros(width)
        self.q_sum: dict[int, np.ndarray] = {}
        self.q_cnt: dict[int, np.ndarray] = {}
        # market-wide (broadcast) channels have no cross-sectional IC: they are screened in time
        self.bcast_cnt = np.zeros(width)
        self.ts_first: list[np.ndarray] = []
        self.ts_ybar: list[float] = []
        self.ts_ydisp: list[float] = []

    def add(self, x: np.ndarray, y: np.ndarray, quarter: int) -> None:
        fin = np.isfinite(x)
        self.nonfinite += (~fin).sum(axis=0)
        xs = np.where(fin, x, 0.0)
        self.cells += x.shape[0]
        self.nonzero += (xs != 0).sum(axis=0)
        mu = xs.mean(axis=0, keepdims=True)
        sd = xs.std(axis=0, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            z = np.where(sd > 0, (xs - mu) / sd, 0.0)
        self.out5 += (np.abs(z) > 5.0).sum(axis=0)
        self.bcast_cnt += np.ptp(xs, axis=0) == 0
        self.ts_first.append(xs[0].astype(np.float32))
        self.ts_ybar.append(float(y.mean()))
        self.ts_ydisp.append(float(y.std()))
        ic = rank_ic_columns(xs, y)
        ok = np.isfinite(ic)
        self.ic_sum[ok] += ic[ok]
        self.ic_sq[ok] += ic[ok] ** 2
        self.ic_cnt[ok] += 1
        if quarter not in self.q_sum:
            self.q_sum[quarter] = np.zeros_like(self.ic_sum)
            self.q_cnt[quarter] = np.zeros_like(self.ic_sum)
        self.q_sum[quarter][ok] += ic[ok]
        self.q_cnt[quarter][ok] += 1
        self.n_sess += 1

    def _time_series_screen(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Rank correlation over sessions of each broadcast channel with the next-session
        cross-sectional mean label and with its dispersion (NaN for per-asset channels)."""
        width = self.ic_sum.shape[0]
        mean_c = np.full(width, np.nan)
        disp_c = np.full(width, np.nan)
        n_used = np.zeros(width)
        if self.n_sess < 30:
            return mean_c, disp_c, n_used
        first = np.stack(self.ts_first).astype(np.float64)
        ybar = np.asarray(self.ts_ybar)
        ydisp = np.asarray(self.ts_ydisp)
        bcast = self.bcast_cnt >= 0.9 * self.n_sess
        for j in np.nonzero(bcast)[0]:
            col = first[:, j]
            live = col != 0  # exact zero = not observed (masked) for these channels
            if int(live.sum()) < 30 or np.ptp(col[live]) == 0:
                continue
            mean_c[j] = rank_ic_columns(col[live, None], ybar[live])[0]
            disp_c[j] = rank_ic_columns(col[live, None], ydisp[live])[0]
            n_used[j] = int(live.sum())
        return mean_c, disp_c, n_used

    def table(self, leak_threshold: float, ts_leak_threshold: float = 0.15) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        ts_mean, ts_disp, ts_n = self._time_series_screen()
        quarters = sorted(self.q_sum)
        with np.errstate(invalid="ignore", divide="ignore"):
            q_mean = np.stack(
                [
                    np.where(self.q_cnt[q] >= 20, self.q_sum[q] / self.q_cnt[q], np.nan)
                    for q in quarters
                ]
            )
        for j in range(self.ic_sum.shape[0]):
            cnt = float(self.ic_cnt[j])
            mean = float(self.ic_sum[j] / cnt) if cnt > 0 else float("nan")
            var = float(self.ic_sq[j] / cnt - mean * mean) if cnt > 1 else float("nan")
            sd = float(np.sqrt(max(var, 0.0))) if np.isfinite(var) else float("nan")
            qm = q_mean[:, j]
            qm = qm[np.isfinite(qm)]
            q_ir = float(qm.mean() / qm.std()) if qm.size >= 4 and qm.std() > 0 else float("nan")
            rows.append(
                {
                    "col": j,
                    "ic_days": int(cnt),
                    "ic_mean": mean,
                    "ic_std": sd,
                    "ic_tstat": float(mean / sd * np.sqrt(cnt))
                    if cnt > 1 and sd > 0
                    else float("nan"),
                    "quarters": int(qm.size),
                    "ic_ir_quarterly": q_ir,
                    "pct_positive_quarters": float((qm > 0).mean()) if qm.size else float("nan"),
                    "nonzero_fraction": float(self.nonzero[j] / max(self.cells, 1)),
                    "nonfinite_cells": int(self.nonfinite[j]),
                    "beyond_5_sigma_fraction": float(self.out5[j] / max(self.cells, 1)),
                    "leakage_flag": bool(np.isfinite(mean) and abs(mean) > leak_threshold),
                    "broadcast_fraction": float(self.bcast_cnt[j] / max(self.n_sess, 1)),
                    "ts_sessions": int(ts_n[j]),
                    "ts_corr_next_mean_label": float(ts_mean[j]),
                    "ts_corr_next_label_dispersion": float(ts_disp[j]),
                    "ts_leakage_flag": bool(
                        np.isfinite(ts_mean[j]) and abs(ts_mean[j]) > ts_leak_threshold
                    ),
                }
            )
        return rows


def _physics_names(splits: dict[str, Any], width: int) -> list[str]:
    names = [f"physics[{j}]" for j in range(width)]
    for blk, entry in (splits.get("block_layout") or {}).items():
        off = entry.get("physics_offset")
        if off is None:
            continue
        fw, mw = int(entry["physics_feature_width"]), int(entry["physics_mask_width"])
        fn = list(entry.get("feature_names") or [])
        for k in range(fw):
            if len(fn) == fw:
                label = fn[k]
            elif fn and fw % len(fn) == 0:  # [groups, channels] blocks, e.g. 10 time frames x 16
                label = f"g{k // len(fn)}:{fn[k % len(fn)]}"
            else:
                label = f"f{k}"
            names[off + k] = f"{blk}:{label}"
        for k in range(mw):
            names[off + fw + k] = f"{blk}:mask[{k}]"
    return names


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="v13 feature screening on training sessions")
    ap.add_argument("--market", required=True, choices=("US", "CN"))
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--dataset-arm", default="v13_moderno_2000")
    ap.add_argument("--part", default="modern", choices=("modern", "century"))
    ap.add_argument("--blocks", default="all", help="all | verified | none | comma list")
    ap.add_argument("--stride", type=int, default=1, help="use one training session every N")
    ap.add_argument("--leak-threshold", type=float, default=0.10)
    ap.add_argument("--ts-leak-threshold", type=float, default=0.15)
    ap.add_argument(
        "--only-blocks",
        action="store_true",
        help="screen only the feature columns of the joined blocks (fast re-check of a block)",
    )
    ap.add_argument("--out", required=True)
    ns = ap.parse_args(argv)

    if ns.blocks == "none":
        names: list[str] = []
    elif ns.blocks in ("all", "verified"):
        names = available_blocks(ns.data_root, ns.market, verified_only=ns.blocks == "verified")
    else:
        names = [b.strip() for b in ns.blocks.split(",") if b.strip()]
    arm = "v13_continuo_1926" if ns.part == "century" else ns.dataset_arm
    transforms = (
        build_block_transforms(ns.market, ns.data_root, names, dataset_arm=arm) if names else []
    )
    splits = load_v13_splits(ns.market, arm, ns.data_root, transforms=transforms)
    train = splits["train"]
    n_cent = int(splits.get("continuous_century_prepended", 0))
    seq = train[:n_cent] if ns.part == "century" else train[n_cent:]
    seq = seq[:: max(1, int(ns.stride))]

    accs: dict[str, _Acc] = {}
    t0 = time.time()
    n_rows = 0
    block_cols: np.ndarray | None = None
    if ns.only_blocks:
        cols: list[int] = []
        for entry in (splits.get("block_layout") or {}).values():
            off = entry.get("physics_offset")
            if off is not None:
                cols.extend(range(int(off), int(off) + int(entry["physics_feature_width"])))
        if not cols:
            raise SystemExit("--only-blocks needs at least one block joined in physics mode")
        block_cols = np.asarray(sorted(cols), dtype=np.int64)
    for i, sess in enumerate(seq):
        y = sess["target_returns"][:, 0].numpy().astype(np.float64)
        valid = np.isfinite(y) & (sess["horizon_mask"][:, 0].numpy() > 0)
        if "target_valid_mask" in sess:
            valid &= sess["target_valid_mask"].numpy().astype(bool)
        if int(valid.sum()) < 16:
            continue
        q = _quarter_index(int(sess["day_int"]))
        for mod in MODALITIES:
            if mod not in sess or (block_cols is not None and mod != "physics_v4"):
                continue
            x = sess[mod].numpy().astype(np.float64)[valid]
            if block_cols is not None:
                x = x[:, block_cols]
            if mod not in accs:
                accs[mod] = _Acc(x.shape[1])
            accs[mod].add(x, y[valid], q)
        n_rows += int(valid.sum())
        if (i + 1) % 500 == 0:
            print(
                f"[SCREEN][{ns.market}] {i + 1}/{len(seq)} sessions ({time.time() - t0:.0f}s)",
                flush=True,
            )

    report: dict[str, Any] = {
        "market": ns.market,
        "part": ns.part,
        "dataset_arm": arm,
        "blocks": names,
        "sessions_used": int(next(iter(accs.values())).n_sess) if accs else 0,
        "rows_used": n_rows,
        "leak_threshold": ns.leak_threshold,
        "dataset_sha256": splits.get("dataset_sha256"),
        "block_files": {
            name: {
                "features_sha256": (entry.get("sha256") or {}).get("features.npy"),
                "mask_sha256": (entry.get("sha256") or {}).get("mask.npy"),
                "scaler_sha256": entry.get("scaler_sha256"),
            }
            for name, entry in (splits.get("block_layout") or {}).items()
        },
        "seconds": round(time.time() - t0, 1),
        "modalities": {},
    }
    flagged: list[tuple[str, float]] = []
    ts_flagged: list[tuple[str, float]] = []
    for mod, acc in accs.items():
        rows = acc.table(ns.leak_threshold, ns.ts_leak_threshold)
        if mod == "physics_v4":
            all_names = _physics_names(splits, int(splits["dims"]["physics_dim"]))
            labels = (
                [all_names[int(c)] for c in block_cols] if block_cols is not None else all_names
            )
        else:
            labels = [f"{mod}[{j}]" for j in range(len(rows))]
        for r, lab in zip(rows, labels, strict=True):
            r["name"] = lab
            if r["leakage_flag"]:
                flagged.append((lab, r["ic_mean"]))
            if r["ts_leakage_flag"]:
                ts_flagged.append((lab, r["ts_corr_next_mean_label"]))
        report["modalities"][mod] = rows
    report["flagged"] = [{"name": n, "ic_mean": v} for n, v in flagged]
    report["ts_flagged"] = [{"name": n, "ts_corr": v} for n, v in ts_flagged]
    Path(ns.out).parent.mkdir(parents=True, exist_ok=True)
    Path(ns.out).write_text(json.dumps(report, indent=1), encoding="utf-8")

    print(
        f"[SCREEN][{ns.market}][{ns.part}] sessions={report['sessions_used']} "
        f"rows={n_rows} in {report['seconds']}s"
    )
    for mod, rows in report["modalities"].items():
        ics = np.array([r["ic_mean"] for r in rows], dtype=np.float64)
        fin = np.isfinite(ics)
        nz = np.array([r["nonzero_fraction"] for r in rows])
        nf = sum(r["nonfinite_cells"] for r in rows)
        print(
            f"  {mod:13s} cols={len(rows):4d} with_xsec_IC={int(fin.sum()):4d} "
            f"max|IC|={np.nanmax(np.abs(ics)) if fin.any() else float('nan'):.4f} "
            f"all-zero cols={int((nz == 0).sum()):3d} non-finite cells={nf}"
        )
    allrows = [
        r for rows in report["modalities"].values() for r in rows if np.isfinite(r["ic_mean"])
    ]
    allrows.sort(key=lambda r: -abs(r["ic_mean"]))
    print("  top |IC| channels:")
    for r in allrows[:18]:
        print(
            f"    {r['name'][:44]:44s} IC={r['ic_mean']:+.4f} t={r['ic_tstat']:+7.1f} "
            f"IR_q={r['ic_ir_quarterly']:+.2f} pos_q={r['pct_positive_quarters']:.2f} "
            f"nz={r['nonzero_fraction']:.2f}"
        )
    print(f"  LEAKAGE FLAGS (|IC| > {ns.leak_threshold}): {len(flagged)} {flagged[:12]}")
    ts_rows = [r for rows in report["modalities"].values() for r in rows if r["ts_sessions"] > 0]
    ts_rows.sort(key=lambda r: -abs(r["ts_corr_next_mean_label"]))
    print(f"  market-wide channels screened in time: {len(ts_rows)}; strongest:")
    for r in ts_rows[:8]:
        print(
            f"    {r['name'][:44]:44s} corr(next mean label)={r['ts_corr_next_mean_label']:+.3f} "
            f"corr(next dispersion)={r['ts_corr_next_label_dispersion']:+.3f} n={r['ts_sessions']}"
        )
    print(
        f"  TIME-SERIES LEAKAGE FLAGS (|corr| > {ns.ts_leak_threshold}): "
        f"{len(ts_flagged)} {ts_flagged[:12]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
