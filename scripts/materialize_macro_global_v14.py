#!/usr/bin/env python3
"""Materialize the session-level ``macro_global_v14`` feature block (``[T, K]``).

Computes the 8 strictly causal systemic risk channels from the equity panel returns
(63d/252d Ledoit-Wolf Mahalanobis Turbulence, 252d PCA Absorption Ratio k=1/k=5/delta-21d,
cross-sectional skewness, excess kurtosis, and left-tail crash fraction) and merges all
available sealed pre-2024 external macro & factor series under ``external_v14/`` (plus any
optional ``external_v13`` macro / ``_raw_cache`` directories) with strict PIT release-lag
and vintage enforcement.

Writes ``features.npy`` (float32), ``mask.npy`` (uint8), and ``manifest.json`` via
:func:`mars_titan.data.crypto_context_v13.write_feature_block`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mars_titan.data.crypto_context_v13 import (  # noqa: E402
    SEALED_NAME_TOKEN,
    SealViolationError,
    assert_pre2024_days,
    epoch_day_to_iso,
    refuse_sealed_path,
)
from mars_titan.data.dataset_v13 import load_grid, split_bounds  # noqa: E402
from mars_titan.data.macro_global_v14 import (  # noqa: E402
    materialize_macro_global_v14,
)

_STATE = Path.home() / ".local" / "state" / "mars-titan"
DEFAULT_EXTERNAL_V14 = _STATE / "external_v14"
DEFAULT_LAKE = _STATE / "multiframe_market_lake_v10"
DEFAULT_V13_RAW_CACHE: Path | None = None
PRE_2024_ISO = "2024-01-01"


def _log(msg: str) -> None:
    print(f"[macro_global_v14 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_panel_returns(
    market: str,
    session_epochs: np.ndarray,
    tickers: Sequence[str],
    *,
    panel_dir: Path | None = None,
    lake_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray | None, str]:
    """Load strictly causal daily log-returns ``[T, N]`` (+ optional ``sector_ids``)."""
    mkt = str(market).strip().upper()
    se = np.asarray(session_epochs, dtype=np.int64)
    assert_pre2024_days(se, f"macro_global_v14 grid {mkt}")
    t_len, n_a = int(se.size), len(tickers)

    sector_ids: np.ndarray | None = None
    close: np.ndarray | None = None
    source = ""

    if panel_dir is not None:
        pdir = refuse_sealed_path(panel_dir)
        if (pdir / "sector_ids.npy").is_file():
            sector_ids = np.asarray(np.load(pdir / "sector_ids.npy", mmap_mode="r"), dtype=np.int64)
        if (pdir / "close_adj.npy").is_file():
            close = np.asarray(np.load(pdir / "close_adj.npy", mmap_mode="r"), dtype=np.float64)
            source = f"panel_dir:{pdir / 'close_adj.npy'}"
        elif (pdir / "close.npy").is_file():
            close = np.asarray(np.load(pdir / "close.npy", mmap_mode="r"), dtype=np.float64)
            source = f"panel_dir:{pdir / 'close.npy'}"
        elif (pdir / "returns.npy").is_file():
            rets = np.asarray(np.load(pdir / "returns.npy", mmap_mode="r"), dtype=np.float64)
            return rets, sector_ids, f"panel_dir:{pdir / 'returns.npy'}"

    if close is None:
        if lake_dir is None:
            raise FileNotFoundError(
                "Neither close.npy/returns.npy in --panel-dir nor --lake-dir is available"
            )
        lroot = refuse_sealed_path(lake_dir)
        if (lroot / mkt / "precios_multiresolucion" / "1d").is_dir():
            lroot = lroot / mkt / "precios_multiresolucion" / "1d"
        year_files = sorted(
            p
            for p in lroot.glob("*.parquet")
            if SEALED_NAME_TOKEN not in p.name
            and len(p.stem) == 4
            and p.stem.isdigit()
            and int(p.stem) <= 2023
        )
        if not year_files:
            raise FileNotFoundError(f"no pre-2024 year parquets found in {lroot}")
        session_dates = [epoch_day_to_iso(int(d)) for d in se]
        date_to_t = {d: i for i, d in enumerate(session_dates)}
        tick_to_a = {str(t): i for i, t in enumerate(tickers)}
        close = np.full((t_len, n_a), np.nan, dtype=np.float64)
        for yf in year_files:
            sch = set(pq.read_schema(yf).names)
            cols = ["session_date", "ticker", "close"]
            if "is_post_2023_extension" in sch:
                cols.append("is_post_2023_extension")
            tbl = pq.read_table(yf, columns=cols)
            if tbl.num_rows == 0:
                continue
            if str(pc.max(tbl.column("session_date")).as_py())[:10] >= PRE_2024_ISO:
                raise SealViolationError(f"2024 seal violation in {yf}")
            if "is_post_2023_extension" in sch and bool(
                pc.any(tbl.column("is_post_2023_extension")).as_py()
            ):
                raise SealViolationError(f"2024 seal violation: post-2023 extension in {yf}")
            d_list = tbl.column("session_date").to_pylist()
            tk_list = tbl.column("ticker").to_pylist()
            t_idx = np.fromiter((date_to_t.get(str(d)[:10], -1) for d in d_list), dtype=np.int64)
            a_idx = np.fromiter((tick_to_a.get(str(t), -1) for t in tk_list), dtype=np.int64)
            use = (t_idx >= 0) & (a_idx >= 0)
            if not bool(use.any()):
                continue
            c_v = tbl.column("close").to_numpy(zero_copy_only=False).astype(np.float64)[use]
            close[t_idx[use], a_idx[use]] = c_v
        source = f"lake_1d:{lroot}"

    if close.shape != (t_len, n_a):
        raise ValueError(f"close shape {close.shape} != {(t_len, n_a)}")
    valid = np.isfinite(close) & (close > 0.0)
    rets = np.full((t_len, n_a), np.nan, dtype=np.float64)
    if t_len > 1:
        pair = valid[1:] & valid[:-1]
        safe_c = np.where(valid, close, 1.0)
        rets[1:] = np.where(pair, np.clip(np.log(safe_c[1:] / safe_c[:-1]), -2.0, 2.0), np.nan)
    return rets, sector_ids, source


def materialize_macro_global_block(
    *,
    market: Literal["US", "CN"],
    data_root: Path,
    panel_dir: Path | None = None,
    lake_dir: Path | None = None,
    external_v14_dir: Path | None = None,
    extra_macro_dirs: Sequence[Path] = (),
    out_dir: Path | None = None,
    min_observed_sessions: int = 20,
    require_train_observed: bool = True,
    require_train_before_day: int | None = None,
) -> dict[str, Any]:
    """End-to-end driver writing ``blocks/{MKT}/macro_global_v14``."""
    t0 = time.monotonic()
    mkt: Literal["US", "CN"] = "US" if str(market).strip().upper() == "US" else "CN"
    root = refuse_sealed_path(data_root)
    epochs, tickers = load_grid(root, mkt)
    assert_pre2024_days(epochs, f"grid {mkt}")

    train_cut: int | None = require_train_before_day
    if train_cut is None and require_train_observed and len(epochs) > 1:
        i_va, _, _ = split_bounds(len(epochs))
        if i_va > int(min_observed_sessions):
            train_cut = int(epochs[i_va])

    if panel_dir is None and (root / "panels" / mkt).is_dir():
        panel_dir = root / "panels" / mkt

    rets, sector_ids, ret_src = load_panel_returns(
        mkt,
        epochs,
        tickers,
        panel_dir=panel_dir,
        lake_dir=lake_dir,
    )
    dest = refuse_sealed_path(out_dir or (root / "blocks" / mkt / "macro_global_v14"))
    _log(
        f"[{mkt}] building macro_global_v14 over {len(epochs)} sessions x {len(tickers)} assets "
        f"(external_v14={external_v14_dir}, require_train_before_day={train_cut})"
    )
    manifest = materialize_macro_global_v14(
        dest,
        session_epochs=epochs,
        panel_returns=rets,
        market=mkt,
        sector_ids=sector_ids,
        external_v14_dir=external_v14_dir,
        extra_macro_dirs=extra_macro_dirs,
        min_observed_sessions=min_observed_sessions,
        require_train_before_day=train_cut,
        extra={
            "panel_returns_source": ret_src,
            "elapsed_seconds": round(time.monotonic() - t0, 2),
        },
    )
    prov = manifest.get("provenance") or {}
    _log(
        f"[{mkt}] DONE {dest} channels={len(manifest['feature_names'])} "
        f"(systemic={prov.get('n_systemic_channels')}, external={prov.get('n_external_channels')}, "
        f"pruned={prov.get('n_pruned')}) obs_frac={manifest['observed_fraction']:.4f} "
        f"({time.monotonic() - t0:.1f}s)"
    )
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Materialize the session-level macro_global_v14 feature block"
    )
    ap.add_argument("--market", required=True, choices=("US", "CN"))
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--panel-dir", type=Path, default=None)
    ap.add_argument("--lake-dir", type=Path, default=DEFAULT_LAKE)
    ap.add_argument("--external-v14-dir", type=Path, default=DEFAULT_EXTERNAL_V14)
    ap.add_argument("--extra-macro-dir", type=Path, action="append", default=[])
    ap.add_argument(
        "--include-v13-raw-cache",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    ap.add_argument("--min-observed-sessions", type=int, default=20)
    ap.add_argument(
        "--require-train-observed",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Prune external channels unobserved/constant strictly before train/val split cutoff.",
    )
    ap.add_argument("--require-train-before-day", type=int, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ns = ap.parse_args(argv)

    extra_dirs: list[Path] = [p for p in ns.extra_macro_dir if p.exists()]
    if ns.include_v13_raw_cache and DEFAULT_V13_RAW_CACHE.is_dir():
        extra_dirs.append(DEFAULT_V13_RAW_CACHE)

    man = materialize_macro_global_block(
        market=ns.market,
        data_root=ns.data_root,
        panel_dir=ns.panel_dir,
        lake_dir=ns.lake_dir if ns.lake_dir and ns.lake_dir.exists() else None,
        external_v14_dir=ns.external_v14_dir
        if ns.external_v14_dir and ns.external_v14_dir.exists()
        else None,
        extra_macro_dirs=extra_dirs,
        out_dir=ns.out_dir,
        min_observed_sessions=ns.min_observed_sessions,
        require_train_observed=bool(ns.require_train_observed),
        require_train_before_day=ns.require_train_before_day,
    )
    print(
        json.dumps(
            {
                "out_dir": str(
                    ns.out_dir or (ns.data_root / "blocks" / ns.market / "macro_global_v14")
                ),
                "shape": man["shape"],
                "channels": len(man["feature_names"]),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
