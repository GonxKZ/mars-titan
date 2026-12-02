#!/usr/bin/env python3
"""Fit the train-only robust scaler of every v13 feature block (median and MAD scale).

Only sessions strictly before the first validation session of the modern store are read, so no
statistic of the validation, calibration or evaluation periods can reach a training input.
Unobserved cells (mask 0) never enter the statistics. The result is written next to the block as
`scaler_train.json` and is tied to the exact feature file through its SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mars_titan.data.dataset_v13 import (  # noqa: E402
    BLOCK_ORDER,
    DEFAULT_EMBARGO_SESSIONS,
    LABEL_HORIZON_SESSIONS,
    WINDOW_2020_TRAIN_START_DAY,
    WINDOW_2020_VAL_START_DAY,
    FeatureBlock,
    grid_tickers_sha256,
    load_grid,
    scaler_filename_for_arm,
    split_bounds,
    window_2020_2023_bounds,
)
from mars_titan.data.session_store_v13 import SessionStore  # noqa: E402

MAD_TO_SIGMA = 1.4826
MIN_OBSERVED = 200


def first_validation_day(data_root: Path, market: str) -> int:
    store = SessionStore(Path(data_root) / "store" / market.upper() / "modern")
    i_va, _i_ca, _i_ev = split_bounds(len(store))
    return int(store.day_ints[i_va])


def retained_train_selection(
    data_root: Path,
    market: str,
    *,
    dataset_arm: str = "v13_moderno_2000",
    purge_sessions: int = LABEL_HORIZON_SESSIONS,
    embargo_sessions: int = DEFAULT_EMBARGO_SESSIONS,
) -> dict[str, Any]:
    """Return exact train-only cutoff and retained epoch days for `dataset_arm`."""
    store = SessionStore(Path(data_root) / "store" / market.upper() / "modern")
    days = store.day_ints
    if dataset_arm == "v14_window_2020_2023":
        gap = int(purge_sessions) + int(embargo_sessions)
        i_tr, i_va, _i_ca, _i_ev, _i_end = window_2020_2023_bounds(days)
        tr_end = max(i_tr, i_va - gap)
        if tr_end <= i_tr:
            raise ValueError(
                f"v14_window_2020_2023 has 0 retained train sessions for {market} with gap={gap}"
            )
        retained_days = days[i_tr:tr_end].astype(np.int64, copy=True)
        return {
            "dataset_arm": dataset_arm,
            "fit_min_epoch_day": int(WINDOW_2020_TRAIN_START_DAY),
            "fit_before_epoch_day": int(WINDOW_2020_VAL_START_DAY),
            "retained_days": retained_days,
            "retained_train_days_sha256": hashlib.sha256(retained_days.tobytes()).hexdigest(),
            "purge_sessions": int(purge_sessions),
            "embargo_sessions": int(embargo_sessions),
        }
    if dataset_arm != "v13_moderno_2000":
        raise ValueError(f"unsupported scaler arm {dataset_arm!r}")
    i_va, _i_ca, _i_ev = split_bounds(len(store))
    return {
        "dataset_arm": dataset_arm,
        "fit_min_epoch_day": None,
        "fit_before_epoch_day": int(days[i_va]),
        "retained_days": None,
        "retained_train_days_sha256": "",
        "purge_sessions": int(purge_sessions),
        "embargo_sessions": int(embargo_sessions),
    }


def robust_center_scale(values: np.ndarray) -> tuple[float, float, str]:
    """Median and a positive robust scale of a 1-D sample (MAD, then IQR, then std, then 1).

    When a channel has a large point mass at its median (e.g. a mechanical floor or zero-inflated
    fraction), MAD can collapse near zero while IQR captures the true interquartile spread;
    whenever ``iqr > 4.0 * mad`` we promote the scale to ``iqr`` to prevent >15% clipping.
    """
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med))) * MAD_TO_SIGMA
    q25, q75 = np.quantile(values, [0.25, 0.75])
    iqr = float(q75 - q25) / 1.349
    if mad > 1e-12 and (iqr <= 1e-12 or iqr <= 4.0 * mad):
        return med, mad, "mad"
    if iqr > 1e-12:
        return med, iqr, "iqr"
    sd = float(np.std(values))
    if sd > 1e-12:
        return med, sd, "std"
    return med, 1.0, "constant"


def fit_block_scaler(
    block: FeatureBlock,
    block_epochs: np.ndarray,
    *,
    fit_before_day: int,
    fit_min_day: int | None = None,
    retained_days: np.ndarray | None = None,
    dataset_arm: str = "v13_moderno_2000",
    retained_train_days_sha256: str = "",
    purge_sessions: int = LABEL_HORIZON_SESSIONS,
    embargo_sessions: int = DEFAULT_EMBARGO_SESSIONS,
    max_sessions: int = 600,
    min_observed: int = MIN_OBSERVED,
) -> dict[str, Any]:
    if retained_days is not None:
        mask_r = np.isin(block_epochs, retained_days)
        if fit_min_day is not None:
            mask_r &= block_epochs >= int(fit_min_day)
        mask_r &= block_epochs < int(fit_before_day)
        rows = np.nonzero(mask_r)[0]
    else:
        mask_r = block_epochs < int(fit_before_day)
        if fit_min_day is not None:
            mask_r &= block_epochs >= int(fit_min_day)
        rows = np.nonzero(mask_r)[0]
    if rows.size == 0:
        raise ValueError(
            f"block {block.name}: no session in arm={dataset_arm!r} "
            f"[{fit_min_day}, {fit_before_day})"
        )
    # market-wide blocks are tiny: use every training session; per-asset blocks are subsampled
    # evenly in time (deterministic stride, no random numbers)
    stride = max(1, int(np.ceil(rows.size / max(1, int(max_sessions))))) if block.per_asset else 1
    rows = rows[::stride]
    width = block.feat_width
    samples: list[list[np.ndarray]] = [[] for _ in range(width)]
    for r in rows.tolist():
        f_row, m_row = block.raw_session_rows(r)
        if f_row.shape[0] == 0:
            continue
        obs = block.expand_mask(m_row) > 0
        for j in range(width):
            vals = f_row[obs[:, j], j]
            if vals.size:
                samples[j].append(vals)
    center = np.zeros(width, dtype=np.float64)
    scale = np.ones(width, dtype=np.float64)
    rule: list[str] = []
    n_obs: list[int] = []
    for j in range(width):
        if not samples[j]:
            rule.append("unobserved")
            n_obs.append(0)
            continue
        vals = np.concatenate(samples[j]).astype(np.float64)
        n_obs.append(int(vals.size))
        if vals.size < int(min_observed):
            rule.append("too_few")
            continue
        center[j], scale[j], how = robust_center_scale(vals)
        rule.append(how)
    payload: dict[str, Any] = {
        "schema": "block_scaler_v13",
        "block": block.name,
        "features_sha256": block.sha256.get("features.npy", ""),
        "fit_before_epoch_day": int(fit_before_day),
        "sessions_used": int(rows.size),
        "session_stride": int(stride),
        "first_session_day": int(block_epochs[rows[0]]),
        "last_session_day": int(block_epochs[rows[-1]]),
        "center": [float(np.float32(c)) for c in center],
        "scale": [float(np.float32(s)) for s in scale],
        "rule": rule,
        "observed_cells": n_obs,
    }
    if dataset_arm != "v13_moderno_2000":
        payload["dataset_arm"] = str(dataset_arm)
        if fit_min_day is not None:
            payload["fit_min_epoch_day"] = int(fit_min_day)
        payload["purge_sessions"] = int(purge_sessions)
        payload["embargo_sessions"] = int(embargo_sessions)
        if retained_days is not None:
            payload["retained_train_sessions"] = int(retained_days.size)
        if retained_train_days_sha256:
            payload["retained_train_days_sha256"] = str(retained_train_days_sha256)
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fit train-only scalers of v13 feature blocks")
    ap.add_argument("--market", required=True, choices=("US", "CN", "CRYPTO"))
    ap.add_argument("--data-root", required=True)
    ap.add_argument(
        "--arm",
        default="v13_moderno_2000",
        choices=("v13_moderno_2000", "v14_window_2020_2023"),
        help="dataset arm whose retained training split defines the scaler fit window",
    )
    ap.add_argument("--purge-sessions", type=int, default=LABEL_HORIZON_SESSIONS)
    ap.add_argument("--embargo-sessions", type=int, default=DEFAULT_EMBARGO_SESSIONS)
    ap.add_argument("--blocks", default="all")
    ap.add_argument("--max-sessions", type=int, default=600)
    ns = ap.parse_args(argv)
    root = Path(ns.data_root)
    mkt = ns.market
    epochs, tickers = load_grid(root, mkt)
    tk_sha = grid_tickers_sha256(root, mkt)
    sel = retained_train_selection(
        root,
        mkt,
        dataset_arm=ns.arm,
        purge_sessions=ns.purge_sessions,
        embargo_sessions=ns.embargo_sessions,
    )
    sc_file = scaler_filename_for_arm(ns.arm)
    names = (
        [b for b in BLOCK_ORDER if (root / "blocks" / mkt / b / "manifest.json").is_file()]
        if ns.blocks == "all"
        else [b.strip() for b in ns.blocks.split(",") if b.strip()]
    )
    for name in names:
        t0 = time.time()
        bdir = root / "blocks" / mkt / name
        blk = FeatureBlock(
            bdir,
            grid_epochs=epochs,
            n_assets=len(tickers),
            grid_tickers_sha=tk_sha,
            grid_tickers=tickers,
        )
        blk_epochs = np.asarray(sorted(blk._day_to_row), dtype=np.int64)  # noqa: SLF001
        res = fit_block_scaler(
            blk,
            blk_epochs,
            fit_before_day=sel["fit_before_epoch_day"],
            fit_min_day=sel["fit_min_epoch_day"],
            retained_days=sel["retained_days"],
            dataset_arm=ns.arm,
            retained_train_days_sha256=sel["retained_train_days_sha256"],
            purge_sessions=ns.purge_sessions,
            embargo_sessions=ns.embargo_sessions,
            max_sessions=ns.max_sessions,
        )
        tmp = bdir / (sc_file + ".tmp")
        tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
        tmp.replace(bdir / sc_file)
        rules = {r: res["rule"].count(r) for r in sorted(set(res["rule"]))}
        print(
            f"[SCALER][{mkt}][{name}] arm={ns.arm} channels={len(res['center'])} "
            f"fit<day {sel['fit_before_epoch_day']} "
            f"sessions={res['sessions_used']} rules={rules} ({time.time() - t0:.1f}s)",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
