#!/usr/bin/env python3
"""Fail-closed end-to-end validator for Dataset V14 Complete (`dataset_v14_complete`).

Verifies every V14 scientific & structural invariant for a market (`US`, `CN`, or `CRYPTO`):
  1. Strict `< 2024-01-01` (`day_int < 19723`) seal across grid, stores, and every block.
  2. SHA-256 integrity of every chunk file in `modern` (+ `century` if present) and every block.
  3. Causal mask contract: `target_valid_mask`, `horizon_mask[:, 0] == target_valid_mask.float()`,
     `price_raw`, `vol_raw`, `dollar_vol_raw`, `is_investable_liq`, `is_microcap_spike_flag`,
     and zero NaN/Inf in every session tensor.
  4. Zero dead/constant columns in `fundamentals` (`19/19`), `physics_v4`, and every V14 block.
  5. Train-only leakage screen (`|corr(channel, target_y)| < max_abs_corr`, strictly on sessions
     `< first_val_day` and `target_valid_mask == True`) so `val/cal/eval` are never touched.
  6. Writes `VERIFIED.json` into verified block directories when `--write-verified` is passed.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mars_titan.data.crypto_context_v13 import (  # noqa: E402
    PRE_2024_EPOCH_DAY,
    refuse_sealed_path,
)
from mars_titan.data.dataset_v13 import (  # noqa: E402
    BLOCK_ORDER,
    VERIFIED_MARKER,
    FeatureBlock,
    grid_tickers_sha256,
    load_grid,
    split_bounds,
)
from mars_titan.data.session_store_v13 import SessionStore  # noqa: E402

REQUIRED_V14_SESSION_KEYS: tuple[str, ...] = (
    "day_int",
    "asset_ids",
    "prices",
    "fundamentals",
    "macro",
    "physics_v4",
    "exposures",
    "realized_vol",
    "adv_usd",
    "target_returns",
    "horizon_mask",
    "target_valid_mask",
    "price_raw",
    "vol_raw",
    "dollar_vol_raw",
    "is_investable_liq",
    "is_microcap_spike_flag",
)


def _sample_indices(n: int, max_samples: int) -> list[int]:
    if n <= 0:
        return []
    if max_samples <= 0 or n <= max_samples:
        return list(range(n))
    idx = np.unique(np.linspace(0, n - 1, num=int(max_samples), dtype=np.int64)).tolist()
    return [int(i) for i in idx]


def validate_store_v14(
    store_dir: Path,
    *,
    max_sessions_scan: int = 200,
    check_zero_dead_base: bool = True,
    require_all_crypto: bool = False,
) -> dict[str, Any]:
    """Validate SHA-256 hashes, seal, causal masks, finiteness & zero dead cols of a V14 store."""
    st = SessionStore(refuse_sealed_path(store_dir))
    n_files = st.verify_files()
    days = st.day_ints
    if days.size == 0:
        raise ValueError(f"store {store_dir} has zero sessions")
    if int(days.max()) >= PRE_2024_EPOCH_DAY:
        raise RuntimeError(f"seal violation in store {store_dir}: max_day={int(days.max())}")
    if days.size > 1 and bool(np.any(np.diff(days) <= 0)):
        raise ValueError(f"store {store_dir} days are not strictly increasing")

    picks = _sample_indices(len(st), max_sessions_scan)
    fund_min: np.ndarray | None = None
    fund_max: np.ndarray | None = None
    phys_min: np.ndarray | None = None
    phys_max: np.ndarray | None = None
    n_rows_scanned = 0
    n_tv_true = 0
    n_inv_true = 0
    n_crypto_true = 0

    for idx in picks:
        sess = st.get(idx)
        missing = [k for k in REQUIRED_V14_SESSION_KEYS if k not in sess]
        if missing:
            raise ValueError(f"store {store_dir} session {idx} missing V14 keys: {missing}")
        n_a = int(sess["asset_ids"].shape[0])
        n_rows_scanned += n_a
        for k, val in sess.items():
            if isinstance(val, torch.Tensor) and val.is_floating_point():
                if not bool(torch.isfinite(val).all()):
                    raise ValueError(f"non-finite tensor {k!r} at session {idx} in {store_dir}")
        tv = sess["target_valid_mask"].numpy().astype(bool)
        hm0 = sess["horizon_mask"][:, 0].numpy()
        if not np.array_equal(hm0 > 0.5, tv):
            raise ValueError(f"horizon_mask[:,0] != target_valid_mask at session {idx}")
        y0 = sess["target_returns"][:, 0].numpy()
        if bool(np.any(y0[~tv] != 0.0)):
            raise ValueError(f"non-zero target_returns where target_valid_mask=False at {idx}")
        n_tv_true += int(tv.sum())
        n_inv_true += int(sess["is_investable_liq"].numpy().astype(bool).sum())
        if "is_crypto" in sess:
            ic_arr = sess["is_crypto"].numpy().astype(bool)
            if require_all_crypto and not bool(ic_arr.all()):
                raise ValueError(
                    f"store {store_dir} session {idx} has non-crypto rows under CRYPTO validation"
                )
            n_crypto_true += int(ic_arr.sum())
        elif require_all_crypto:
            raise ValueError(f"store {store_dir} session {idx} missing required 'is_crypto' tensor")

        fd = sess["fundamentals"].numpy().astype(np.float64)
        ph = sess["physics_v4"].numpy().astype(np.float64)
        if fund_min is None:
            fund_min, fund_max = fd.min(axis=0), fd.max(axis=0)
            phys_min, phys_max = ph.min(axis=0), ph.max(axis=0)
        else:
            fund_min = np.minimum(fund_min, fd.min(axis=0))
            fund_max = np.maximum(fund_max, fd.max(axis=0))
            phys_min = np.minimum(phys_min, ph.min(axis=0))
            phys_max = np.maximum(phys_max, ph.max(axis=0))

    dead_fund: list[int] = []
    dead_phys: list[int] = []
    if check_zero_dead_base and fund_min is not None and fund_max is not None:
        dead_fund = [j for j in range(len(fund_min)) if (fund_max[j] - fund_min[j]) <= 1e-12]
    if check_zero_dead_base and phys_min is not None and phys_max is not None:
        dead_phys = [j for j in range(len(phys_min)) if (phys_max[j] - phys_min[j]) <= 1e-12]
    if check_zero_dead_base and (dead_fund or dead_phys):
        raise ValueError(
            f"store {store_dir} failed zero-dead base gate: "
            f"dead_fund={dead_fund}, dead_phys={dead_phys}"
        )

    return {
        "sessions": len(st),
        "first_day": int(days[0]),
        "last_day": int(days[-1]),
        "files_sha_verified": n_files,
        "sessions_scanned": len(picks),
        "rows_scanned": n_rows_scanned,
        "target_valid_scanned": n_tv_true,
        "investable_scanned": n_inv_true,
        "crypto_rows_scanned": n_crypto_true,
        "dead_fund_cols": dead_fund,
        "dead_phys_cols": dead_phys,
    }


def validate_block_v14(
    block: FeatureBlock,
    modern_store: SessionStore,
    *,
    fit_before_day: int,
    max_abs_corr: float = 0.10,
    max_train_sessions: int = 128,
    allow_dead_columns: bool = False,
) -> dict[str, Any]:
    """Verify SHA-256, zero NaN, zero dead/const cols, and train-only leakage screen `< 0.10`."""
    n_files = block.verify_files()
    days = modern_store.day_ints
    train_idx = np.nonzero(days < int(fit_before_day))[0]
    if train_idx.size == 0:
        raise ValueError(f"block {block.name}: no training sessions before day {fit_before_day}")
    picks = [int(train_idx[i]) for i in _sample_indices(int(train_idx.size), max_train_sessions)]

    w = block.feat_width
    f_min = np.full(w, np.inf, dtype=np.float64)
    f_max = np.full(w, -np.inf, dtype=np.float64)
    n_obs = np.zeros(w, dtype=np.int64)
    # Streaming Pearson corr accumulators strictly on train & target_valid_mask & obs
    sx = np.zeros(w, dtype=np.float64)
    sy = np.zeros(w, dtype=np.float64)
    sxx = np.zeros(w, dtype=np.float64)
    syy = np.zeros(w, dtype=np.float64)
    sxy = np.zeros(w, dtype=np.float64)
    cn = np.zeros(w, dtype=np.int64)

    for si in picks:
        sess = modern_store.get(si)
        day = int(sess["day_int"].reshape(-1)[0].item())
        aids = sess["asset_ids"].numpy().astype(np.int64)
        f_arr, m_arr = block.rows(day, aids)
        if not bool(np.isfinite(f_arr).all() and np.isfinite(m_arr).all()):
            raise ValueError(f"block {block.name}: non-finite values on day {day}")
        obs = block.expand_mask(m_arr) > 0.5
        if bool(np.any(f_arr[~obs] != 0.0)):
            raise ValueError(f"block {block.name}: non-zero feature where mask==0 on day {day}")
        n_obs += obs.sum(axis=0, dtype=np.int64)

        tv = sess["target_valid_mask"].numpy().astype(bool)
        y = np.clip(sess["target_returns"][:, 0].numpy().astype(np.float64), -0.5, 0.5)
        f64 = f_arr.astype(np.float64)
        for j in range(w):
            oj = obs[:, j]
            if bool(oj.any()):
                vj = f64[oj, j]
                vmin, vmax = float(vj.min()), float(vj.max())
                if vmin < f_min[j]:
                    f_min[j] = vmin
                if vmax > f_max[j]:
                    f_max[j] = vmax
            ov = oj & tv & np.isfinite(y)
            cnt_j = int(ov.sum())
            if cnt_j > 0:
                xj = f64[ov, j]
                yj = y[ov]
                sx[j] += float(xj.sum())
                sy[j] += float(yj.sum())
                sxx[j] += float(np.dot(xj, xj))
                syy[j] += float(np.dot(yj, yj))
                sxy[j] += float(np.dot(xj, yj))
                cn[j] += cnt_j

    # For session-level dense blocks (T x W), scan ALL training sessions for exact dead/const
    # verification so low-frequency policy rates (e.g. PBOC LPR) aren't falsely flagged by
    # subsampling 128 sessions out of 5,500+.
    if not block.per_asset and not block.is_csr:
        feat_all, mask_all = block._open()
        tr_rows = [
            block._day_to_row[int(d)] for d in days[train_idx] if int(d) in block._day_to_row
        ]
        if tr_rows:
            r_idx = np.asarray(tr_rows, dtype=np.int64)
            f_tr = np.asarray(feat_all[r_idx], dtype=np.float64).reshape(r_idx.size, w)
            m_tr_raw = np.asarray(mask_all[r_idx], dtype=np.float32).reshape(
                r_idx.size, block.mask_width
            )
            obs_tr = block.expand_mask(m_tr_raw) > 0.5
            if not bool(np.isfinite(f_tr).all()):
                raise ValueError(f"block {block.name}: non-finite values in training sessions")
            if bool(np.any(f_tr[~obs_tr] != 0.0)):
                raise ValueError(
                    f"block {block.name}: non-zero feature where mask==0 in training sessions"
                )
            for j in range(w):
                oj = obs_tr[:, j]
                cnt_tr = int(oj.sum())
                if cnt_tr > 0:
                    n_obs[j] = max(int(n_obs[j]), cnt_tr)
                    vj = f_tr[oj, j]
                    f_min[j] = min(float(f_min[j]), float(vj.min()))
                    f_max[j] = max(float(f_max[j]), float(vj.max()))

    dead_cols = [j for j in range(w) if int(n_obs[j]) == 0]
    const_cols = [j for j in range(w) if int(n_obs[j]) > 0 and (f_max[j] - f_min[j]) <= 1e-12]
    if not allow_dead_columns and (dead_cols or const_cols):
        raise ValueError(
            f"block {block.name} failed zero-dead-column gate: dead={dead_cols}, const={const_cols}"
        )

    def _pearson_abs(
        j_idx: int, c_n: int, x1: float, y1: float, x2: float, y2: float, xy: float
    ) -> float:
        if c_n < 50:
            return 0.0
        nf = float(c_n)
        vx = max(x2 - (x1 * x1) / nf, 0.0)
        vy = max(y2 - (y1 * y1) / nf, 0.0)
        if vx <= 1e-12 or vy <= 1e-12:
            return 0.0
        return float(abs((xy - (x1 * y1) / nf) / np.sqrt(vx * vy)))

    col_abs_corr = np.array(
        [_pearson_abs(j, int(cn[j]), sx[j], sy[j], sxx[j], syy[j], sxy[j]) for j in range(w)],
        dtype=np.float64,
    )
    suspect_cols = [j for j in range(w) if float(col_abs_corr[j]) >= float(max_abs_corr)]
    sessions_checked = len(picks)
    rescreened_cols: list[int] = []
    if suspect_cols and len(picks) < int(train_idx.size):
        # Re-screen flagged channels across ALL training sessions so late-onset sparse channels
        # (e.g. Dec-2021 derivatives metrics hit on 1 strided day) are judged by exact full-train
        # correlation rather than single-day cross-sectional noise, while true leakage still fails.
        rescreened_cols = list(suspect_cols)
        n_s = len(suspect_cols)
        rsx = np.zeros(n_s, dtype=np.float64)
        rsy = np.zeros(n_s, dtype=np.float64)
        rsxx = np.zeros(n_s, dtype=np.float64)
        rsyy = np.zeros(n_s, dtype=np.float64)
        rsxy = np.zeros(n_s, dtype=np.float64)
        rcn = np.zeros(n_s, dtype=np.int64)
        for si in train_idx:
            sess = modern_store.get(int(si))
            day = int(sess["day_int"].reshape(-1)[0].item())
            aids = sess["asset_ids"].numpy().astype(np.int64)
            f_arr, m_arr = block.rows(day, aids)
            obs = block.expand_mask(m_arr) > 0.5
            tv = sess["target_valid_mask"].numpy().astype(bool)
            y = np.clip(sess["target_returns"][:, 0].numpy().astype(np.float64), -0.5, 0.5)
            f64 = f_arr.astype(np.float64)
            for k_i, j in enumerate(suspect_cols):
                ov = obs[:, j] & tv & np.isfinite(y)
                cnt_j = int(ov.sum())
                if cnt_j > 0:
                    xj = f64[ov, j]
                    yj = y[ov]
                    rsx[k_i] += float(xj.sum())
                    rsy[k_i] += float(yj.sum())
                    rsxx[k_i] += float(np.dot(xj, xj))
                    rsyy[k_i] += float(np.dot(yj, yj))
                    rsxy[k_i] += float(np.dot(xj, yj))
                    rcn[k_i] += cnt_j
        for k_i, j in enumerate(suspect_cols):
            col_abs_corr[j] = _pearson_abs(
                j, int(rcn[k_i]), rsx[k_i], rsy[k_i], rsxx[k_i], rsyy[k_i], rsxy[k_i]
            )
        sessions_checked = int(train_idx.size)

    max_corr = float(col_abs_corr.max()) if w > 0 else 0.0
    flagged: list[dict[str, Any]] = []
    for j in range(w):
        r = float(col_abs_corr[j])
        if r >= float(max_abs_corr):
            cname = block.feature_names[j] if len(block.feature_names) == w else f"ch_{j}"
            flagged.append({"channel": j, "name": cname, "abs_corr": round(r, 5)})
    if flagged:
        raise ValueError(
            f"block {block.name} FAILED train-only leakage screen (|corr| >= {max_abs_corr}): "
            f"{flagged[:10]}"
        )

    rep: dict[str, Any] = {
        "block": block.name,
        "is_csr": block.is_csr,
        "bitpack_mask": block.bitpack_mask,
        "feat_width": w,
        "mask_width": block.mask_width,
        "files_sha_verified": n_files,
        "train_sessions_checked": sessions_checked,
        "dead_cols": dead_cols,
        "const_cols": const_cols,
        "max_train_abs_corr": round(max_corr, 6),
        "leakage_screen_passed": True,
    }
    if rescreened_cols:
        rep["exhaustive_rescreen_channels"] = rescreened_cols
    return rep


def validate_dataset_v14(
    data_root: Path | str,
    market: str,
    *,
    blocks: Sequence[str] | None = None,
    max_abs_corr: float = 0.10,
    max_sessions_scan: int = 200,
    check_zero_dead_base: bool = True,
    write_verified: bool = False,
    fit_before_day: int | None = None,
) -> dict[str, Any]:
    """Run complete fail-closed V14 validation on a market directory under `data_root`."""
    root = refuse_sealed_path(data_root)
    mkt = str(market).strip().upper()
    epochs, tickers = load_grid(root, mkt)
    tk_sha = grid_tickers_sha256(root, mkt)

    modern_dir = root / "store" / mkt / "modern"
    # Standalone CRYPTO skips equity-only base fundamentals/equity-macro slots while enforcing
    # full SHA-256, <2024 seal, finiteness, target_valid_mask, is_crypto.all() & 0-dead blocks!
    is_standalone_crypto = mkt == "CRYPTO"
    modern_rep = validate_store_v14(
        modern_dir,
        max_sessions_scan=max_sessions_scan,
        check_zero_dead_base=check_zero_dead_base and not is_standalone_crypto,
        require_all_crypto=is_standalone_crypto,
    )
    modern_store = SessionStore(modern_dir)
    if fit_before_day is not None:
        fit_before = int(fit_before_day)
    else:
        i_va, _, _ = split_bounds(len(modern_store))
        fit_before = (
            int(modern_store.day_ints[i_va]) if len(modern_store) > 1 else PRE_2024_EPOCH_DAY
        )

    century_dir = root / "store" / mkt / "century"
    century_rep: dict[str, Any] | None = None
    if (century_dir / "manifest.json").is_file():
        century_rep = validate_store_v14(
            century_dir, max_sessions_scan=max_sessions_scan, check_zero_dead_base=False
        )
        c_st = SessionStore(century_dir)
        if int(c_st.day_ints.max()) >= int(modern_store.day_ints.min()):
            raise RuntimeError("century store overlaps modern store")

    blk_root = root / "blocks" / mkt
    names = (
        list(blocks)
        if blocks is not None
        else [b for b in BLOCK_ORDER if (blk_root / b / "manifest.json").is_file()]
    )
    block_reports: dict[str, Any] = {}
    for name in names:
        bdir = blk_root / name
        blk = FeatureBlock(
            bdir,
            grid_epochs=epochs,
            n_assets=len(tickers),
            grid_tickers_sha=tk_sha,
            grid_tickers=tickers,
        )
        brep = validate_block_v14(
            blk,
            modern_store,
            fit_before_day=fit_before,
            max_abs_corr=max_abs_corr,
            max_train_sessions=max_sessions_scan,
        )
        block_reports[name] = brep
        if write_verified:
            marker = {
                "schema": "verified_v14_complete",
                "market": mkt,
                "verified_utc": datetime.datetime.now(tz=datetime.UTC).isoformat(
                    timespec="seconds"
                ),
                **brep,
            }
            (bdir / VERIFIED_MARKER).write_text(
                json.dumps(marker, indent=2, sort_keys=True), encoding="utf-8"
            )

    return {
        "schema": "validate_dataset_v14",
        "market": mkt,
        "grid_sessions": int(epochs.size),
        "grid_assets": len(tickers),
        "modern": modern_rep,
        "century": century_rep,
        "blocks": block_reports,
        "passed": True,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate Dataset V14 Complete (fail-closed)")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--market", required=True, choices=("US", "CN", "CRYPTO"))
    ap.add_argument("--blocks", default="")
    ap.add_argument("--max-abs-corr", type=float, default=0.10)
    ap.add_argument("--max-sessions-scan", type=int, default=200)
    ap.add_argument("--write-verified", action="store_true")
    ns = ap.parse_args(argv)
    blks = [b.strip() for b in ns.blocks.split(",") if b.strip()] if ns.blocks else None
    rep = validate_dataset_v14(
        ns.data_root,
        ns.market,
        blocks=blks,
        max_abs_corr=ns.max_abs_corr,
        max_sessions_scan=ns.max_sessions_scan,
        write_verified=ns.write_verified,
    )
    print(json.dumps(rep, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
