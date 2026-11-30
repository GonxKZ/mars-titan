#!/usr/bin/env python3
"""Materialize ``quant34_v2``, ``intraday_10tf_v2``, and ``intraday_traj_v2`` (Dataset V14).

Writes sparse CSR ``v14_csr_block_1`` blocks with bit-packed masks, strict ``< 2024-01-01``
seal, unadjusted raw-tape Amihud (zero dividend back-adjustment leakage), and fail-closed
zero-dead-column verification across ALL channels.

Supports ``--reuse-v13-intraday-dir`` to stream-copy verified ``1m..30m`` intraday TFs and
``intraday_traj`` from existing v13 dense blocks while recomputing and fixing ``1h/4h/1d..1y``.

Example:
    PYTHONPATH=src:scripts python scripts/materialize_quant34_and_10tf_v14.py \
        --markets US,CN \
        --lake-root ~/.local/state/mars-titan/multiframe_market_lake_v10 \
        --out-root ~/.local/state/mars-titan/dataset_v14_complete \
        --reuse-v13-intraday-dir ~/.local/state/mars-titan/dataset_v13_launch/blocks
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mars_titan.data.crypto_context_v13 import refuse_sealed_path  # noqa: E402
from mars_titan.data.dataset_v13 import load_grid  # noqa: E402
from mars_titan.data.quant34_and_10tf_v14 import (  # noqa: E402
    INTRADAY_10TF_V2_BLOCK_NAME,
    INTRADAY_TRAJ_V2_BLOCK_NAME,
    QUANT34_BLOCK_NAME,
    compute_intraday_10tf_v2_from_daily_and_intraday,
    compute_quant34_v2,
    load_lake_daily_with_raw_tape,
    stream_upgrade_v13_intraday_10tf_to_csr,
    stream_upgrade_v13_traj_to_csr,
    write_intraday_10tf_v2_csr,
    write_quant34_v2_csr,
)

_STATE = Path.home() / ".local" / "state" / "mars-titan"
DEFAULT_LAKE = _STATE / "multiframe_market_lake_v10"
DEFAULT_RAW_MACRO_CACHE: Path | None = None
DEFAULT_EXTERNAL_V14 = _STATE / "external_v14"


def _log(msg: str) -> None:
    print(f"[v14-quant34-10tf {time.strftime('%H:%M:%S')}] {msg}", flush=True)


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


def _load_optional_macro(
    session_epochs: np.ndarray,
    raw_macro_cache: Path | None,
    external_v14_dir: Path | None = None,
) -> dict[str, np.ndarray] | None:
    if raw_macro_cache is not None and raw_macro_cache.is_dir():
        from scripts.materialize_feature_blocks_v13 import build_quant40_macro

        macro, _ = build_quant40_macro(session_epochs, raw_macro_cache)
        return macro
    if external_v14_dir is not None and (external_v14_dir / "macros_fred").is_dir():
        import pyarrow.parquet as pq

        from mars_titan.data.crypto_context_v13 import iso_dates_to_epoch_days
        from scripts.materialize_feature_blocks_v13 import align_daily_strictly_before

        fred = external_v14_dir / "macros_fred"
        cboe = external_v14_dir / "macros_cboe"
        out: dict[str, np.ndarray] = {}
        for key, cands in (
            ("yield_curve_10y2y", (fred / "T10Y3M.parquet",)),
            ("hy_credit_spread", (fred / "BAA10Y.parquet", fred / "DBAA.parquet")),
            ("vix", (fred / "VIXCLS.parquet", cboe / "VIX9D.parquet", cboe / "VXTLT.parquet")),
            ("dxy_ret", (fred / "DTWEXBGS.parquet",)),
        ):
            fp = next((p for p in cands if p.is_file()), None)
            if fp is None:
                continue
            sch = set(pq.read_schema(fp).names)
            vcol = "value" if "value" in sch else ("close" if "close" in sch else "")
            if not vcol:
                continue
            tbl = pq.read_table(fp, columns=["date", vcol])
            obs = iso_dates_to_epoch_days(np.asarray(tbl.column("date").to_pylist()))
            vals = tbl.column(vcol).to_numpy(zero_copy_only=False).astype(np.float64)
            ok = np.isfinite(vals)
            obs, vals = obs[ok], vals[ok]
            if key == "dxy_ret" and obs.size > 1:
                g = (np.diff(obs) <= 5) & (vals[1:] > 0.0) & (vals[:-1] > 0.0)
                vals = np.where(g, np.log(vals[1:] / np.where(g, vals[:-1], 1.0)), np.nan)
                obs = obs[1:]
            out[key] = align_daily_strictly_before(obs, vals, session_epochs, max_stale_days=14)
        if out:
            return out
    return None


def _overlay_v14_panel_daily(
    daily: dict[str, np.ndarray] | None,
    panel_dir: Path,
    *,
    n_t: int,
    n_a: int,
) -> dict[str, np.ndarray]:
    """Fill missing/delisted OHLCV & raw dollar volume from a V14 memmap panel directory."""
    pdir = refuse_sealed_path(panel_dir)
    if daily is None:
        daily = {
            k: np.full((n_t, n_a), np.nan, dtype=np.float64)
            for k in (
                "open",
                "high",
                "low",
                "close",
                "volume",
                "vwap",
                "raw_dollar_vol",
                "raw_close",
                "raw_volume",
                "n_bars_1m_rth",
                "rv_5m",
            )
        }
    mapping = (
        ("open", "open_adj.npy"),
        ("high", "high_adj.npy"),
        ("low", "low_adj.npy"),
        ("close", "close_adj.npy"),
        ("volume", "vol_adj.npy"),
        ("raw_close", "price_raw.npy"),
        ("raw_volume", "vol_raw.npy"),
        ("raw_dollar_vol", "dollar_vol_raw.npy"),
    )
    for dst_k, fname in mapping:
        fpath = pdir / fname
        if not fpath.is_file():
            continue
        src = np.asarray(np.load(fpath, mmap_mode="r"), dtype=np.float64)
        if src.shape != (n_t, n_a):
            continue
        cur = daily[dst_k]
        miss = (~np.isfinite(cur)) | (cur <= 0.0)
        ok_src = np.isfinite(src) & (src > 0.0)
        fill = miss & ok_src
        if bool(fill.any()):
            cur[fill] = src[fill]
    return daily


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--markets", default="US,CN")
    ap.add_argument(
        "--blocks",
        default="quant34_v2,intraday_10tf_v2,intraday_traj_v2",
        help="comma-separated subset of quant34_v2,intraday_10tf_v2,intraday_traj_v2",
    )
    ap.add_argument("--lake-root", type=Path, default=DEFAULT_LAKE)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--grid-root", type=Path, default=None)
    ap.add_argument(
        "--panels-root",
        type=Path,
        default=None,
        help="optional V14 panels root ({MKT}/open_adj.npy...) to fill delisted/BaoStock tickers",
    )
    ap.add_argument(
        "--raw-macro-cache",
        type=Path,
        default=DEFAULT_RAW_MACRO_CACHE,
        help="optional _raw_cache dir for quant34 macro channels 32-33",
    )
    ap.add_argument(
        "--external-v14-dir",
        type=Path,
        default=DEFAULT_EXTERNAL_V14,
        help="optional external_v14 dir fallback for quant34 macro channels 32-33",
    )
    ap.add_argument(
        "--reuse-v13-intraday-dir",
        type=Path,
        default=None,
        help=(
            "optional v13 blocks root holding {MKT}/{intraday_10tf,intraday_traj} "
            "for fast stream-copy"
        ),
    )
    ap.add_argument("--asset-chunk", type=int, default=256)
    ap.add_argument("--xsec-time-chunk", type=int, default=128)
    args = ap.parse_args(argv)

    markets = [m.strip().upper() for m in args.markets.split(",") if m.strip()]
    wanted = {b.strip() for b in args.blocks.split(",") if b.strip()}

    for mkt in markets:
        epochs, tickers = _load_target_grid(mkt, args.out_root, args.grid_root)
        _log(f"[{mkt}] grid loaded: T={epochs.size}, N={len(tickers)}")

        daily = None
        if QUANT34_BLOCK_NAME in wanted or INTRADAY_10TF_V2_BLOCK_NAME in wanted:
            t0 = time.monotonic()
            lake_1d = args.lake_root / mkt / "1d"
            if lake_1d.is_dir():
                daily = load_lake_daily_with_raw_tape(lake_1d, epochs, tickers)
            p_root = (
                args.panels_root if args.panels_root is not None else (args.out_root / "panels")
            )
            p_dir = p_root / mkt
            if p_dir.is_dir():
                daily = _overlay_v14_panel_daily(
                    daily, p_dir, n_t=int(epochs.size), n_a=len(tickers)
                )
            if daily is None:
                raise FileNotFoundError(f"neither {lake_1d} nor {p_dir} found for {mkt}")
            _log(f"[{mkt}] loaded daily + unadjusted raw tape in {time.monotonic() - t0:.1f}s")

        if QUANT34_BLOCK_NAME in wanted and daily is not None:
            t0 = time.monotonic()
            macro = _load_optional_macro(epochs, args.raw_macro_cache, args.external_v14_dir)
            f34, m34 = compute_quant34_v2(
                daily,
                market=mkt,
                raw_dollar_vol=daily["raw_dollar_vol"],
                macro=macro,
                asset_chunk=args.asset_chunk,
                xsec_time_chunk=args.xsec_time_chunk,
            )
            man = write_quant34_v2_csr(
                args.out_root / "blocks" / mkt / QUANT34_BLOCK_NAME,
                features=f34,
                mask=m34,
                session_epochs=epochs,
                tickers=tickers,
                extra={"block": QUANT34_BLOCK_NAME, "market": mkt},
                allow_dead_columns=False,
            )
            _log(
                f"[{mkt}] {QUANT34_BLOCK_NAME} DONE: nnz={man['nnz']:,} "
                f"obs={man['observed_fraction']} ({time.monotonic() - t0:.1f}s)"
            )
            del f34, m34
            gc.collect()

        if INTRADAY_10TF_V2_BLOCK_NAME in wanted and daily is not None:
            t0 = time.monotonic()
            out_10tf = args.out_root / "blocks" / mkt / INTRADAY_10TF_V2_BLOCK_NAME
            if args.reuse_v13_intraday_dir is not None:
                v13_dir = args.reuse_v13_intraday_dir / mkt / "intraday_10tf"
                man = stream_upgrade_v13_intraday_10tf_to_csr(
                    market=mkt,
                    v13_10tf_dir=v13_dir,
                    target_session_epochs=epochs,
                    target_tickers=tickers,
                    daily_panel=daily,
                    raw_dollar_vol=daily["raw_dollar_vol"],
                    out_dir=out_10tf,
                    n_bars_1m_rth=daily["n_bars_1m_rth"],
                    rv_5m=daily["rv_5m"],
                    adj_vwap=daily["vwap"],
                    allow_dead_columns=False,
                )
            else:
                f10, m10 = compute_intraday_10tf_v2_from_daily_and_intraday(
                    market=mkt,
                    session_epochs=epochs,
                    daily_panel=daily,
                    raw_dollar_vol=daily["raw_dollar_vol"],
                    n_bars_1m_rth=daily["n_bars_1m_rth"],
                    rv_5m=daily["rv_5m"],
                    adj_vwap=daily["vwap"],
                )
                man = write_intraday_10tf_v2_csr(
                    out_10tf,
                    features=f10,
                    mask=m10,
                    session_epochs=epochs,
                    tickers=tickers,
                    extra={"block": INTRADAY_10TF_V2_BLOCK_NAME, "market": mkt},
                    allow_dead_columns=False,
                )
            _log(
                f"[{mkt}] {INTRADAY_10TF_V2_BLOCK_NAME} DONE: nnz={man['nnz']:,} "
                f"n_assets_sub={man['n_assets']} ({time.monotonic() - t0:.1f}s)"
            )

        if INTRADAY_TRAJ_V2_BLOCK_NAME in wanted:
            if args.reuse_v13_intraday_dir is None:
                raise ValueError(
                    "--reuse-v13-intraday-dir is required for CLI intraday_traj_v2 stream upgrade "
                    "(or call compute_intraday_traj_v2_csr directly from 30m bars)"
                )
            t0 = time.monotonic()
            v13_traj = args.reuse_v13_intraday_dir / mkt / "intraday_traj"
            man = stream_upgrade_v13_traj_to_csr(
                market=mkt,
                v13_traj_dir=v13_traj,
                target_session_epochs=epochs,
                target_tickers=tickers,
                out_dir=args.out_root / "blocks" / mkt / INTRADAY_TRAJ_V2_BLOCK_NAME,
                allow_dead_columns=False,
            )
            _log(
                f"[{mkt}] {INTRADAY_TRAJ_V2_BLOCK_NAME} DONE: nnz={man['nnz']:,} "
                f"n_assets_sub={man['n_assets']} ({time.monotonic() - t0:.1f}s)"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
