#!/usr/bin/env python3
"""Build dedicated standalone V14 ``CRYPTO/modern`` (24/7, Sat-Sun included, ``< 2024-01-01``).

Materializes a complete, fail-closed V14 dataset root for Protocol 3 Cross-Market evaluation:
  * ``grid/CRYPTO/{session_epochs.npy, tickers.json}`` (all calendar days ``2014-09-17..2023-12-31``
    with >= ``min_traded_assets`` active coins, strictly ``day_int < 19723``).
  * ``store/CRYPTO/modern`` (``SessionStore`` with ``dedup_broadcast=True``, exact V14 session
    keys + ``is_crypto=True`` on every row, ``periods_per_year=365``).
  * ``blocks/CRYPTO/`` (strict 0 dead / 0 constant / 0 duplicate channels across ALL 6/6 blocks):
      - ``crypto_context_v2``       (48 live market-wide channels on 24/7 calendar; exact-1.0
                                     weekend-gap duplicates cleanly pruned)
      - ``crypto_asset_derivs_v14`` (8 per-coin derivatives channels, bit-packed CSR, 0 dead)
      - ``quant34_v2``              (32 live per-coin quant channels; 2 equity-macro cols pruned)
      - ``ta_stat_factor_v14``      (67 live per-coin TA/Stat/Risk/Factor channels; 7 GAAP pruned)
      - ``intraday_10tf_v2``        (6x16=96 live multiresolution CSR ``1h..1y``; sub-1h pruned)
      - ``intraday_traj_v2``        (12x6=72 24h trajectory CSR, bit-packed CSR, 0 dead)
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mars_titan.data.crypto_context_v2_v14 import (  # noqa: E402
    CryptoV2AlignedPanel,
    compute_crypto_context_v2,
    write_crypto_context_v2_block,
)
from mars_titan.data.crypto_context_v13 import (  # noqa: E402
    PRE_2024_EPOCH_DAY,
    assert_pre2024_days,
    refuse_sealed_path,
)
from mars_titan.data.crypto_unified_v14 import (  # noqa: E402
    CRYPTO_ASSET_DERIVS_BLOCK_NAME,
    CRYPTO_INTRADAY_6TF_FLAT_NAMES,
    CRYPTO_LIVE_TF_INDICES_6,
    CRYPTO_QUANT34_EQUITY_ONLY_COLS,
    CRYPTO_TA_STAT_EQUITY_ONLY_COLS,
    CRYPTO_TRAJ_SLICES_BY_MARKET,
    UnifiedCryptoPanel,
    compute_crypto_base_tensors,
    compute_crypto_per_asset_blocks,
    load_unified_crypto_panel,
    write_crypto_asset_derivs_csr,
)
from mars_titan.data.csr_block_v14 import write_csr_feature_block  # noqa: E402
from mars_titan.data.multires_10tf_vectorized_v13 import TRAJ_FEATURES_6  # noqa: E402
from mars_titan.data.quant34_and_10tf_v14 import (  # noqa: E402
    QUANT34_FEATURE_NAMES,
    dense_panel_to_csr,
)
from mars_titan.data.session_store_v13 import SessionStoreWriter  # noqa: E402
from mars_titan.data.ta_stat_factor_v14 import TA_STAT_FACTOR_NAMES  # noqa: E402

_STATE = Path.home() / ".local" / "state" / "mars-titan"
DEFAULT_BINANCE_VISION = _STATE / "external_v13" / "binance_vision"
DEFAULT_BINANCE_DERIVS = _STATE / "external_v14" / "binance_derivs"
DEFAULT_V11_DAILY = (
    _STATE
    / "dataset_v11_crypto_24x7_pre2024"
    / "CRYPTO"
    / "precios_multiresolucion"
    / "1d"
    / "all_days.parquet"
)
DEFAULT_V11_FUNDING = (
    _STATE
    / "dataset_v11_crypto_24x7_pre2024"
    / "CRYPTO"
    / "derivados"
    / "funding_rate_pre2024.parquet"
)

_EPOCH_ORIGIN = dt.date(1970, 1, 1)
DEFAULT_FIRST_DATE = "2014-09-17"
DEFAULT_LAST_DATE = "2023-12-31"


def _iso_to_epoch(date_str: str) -> int:
    return (dt.date.fromisoformat(str(date_str)[:10]) - _EPOCH_ORIGIN).days


def _content_sha(store_root: Path) -> str:
    man = json.loads((store_root / "manifest.json").read_text(encoding="utf-8"))
    h = hashlib.sha256()
    for ch in man["chunks"]:
        for fname in sorted(ch["sha256"]):
            h.update(f"{ch['dir']}/{fname}:{ch['sha256'][fname]}\n".encode())
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Any) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _panel_to_crypto_v2_context_panel(panel: UnifiedCryptoPanel) -> CryptoV2AlignedPanel:
    """Convert a daily-contiguous 24/7 ``UnifiedCryptoPanel`` into ``CryptoV2AlignedPanel``."""
    se = panel.session_epochs
    if se.size > 1 and not bool(np.all(np.diff(se) == 1)):
        # Reindex onto contiguous daily calendar [se[0]..se[-1]]
        first_d, last_d = int(se[0]), int(se[-1])
        d_len = last_d - first_d + 1
        rel = se - first_d

        def _pad2(arr: np.ndarray, fill: Any) -> np.ndarray:
            out = np.full((d_len, arr.shape[1]), fill, dtype=arr.dtype)
            out[rel] = arr
            return out

        sc = _pad2(panel.close_p, np.nan)
        sh = _pad2(panel.high_p, np.nan)
        sl = _pad2(panel.low_p, np.nan)
        sq = _pad2(panel.quote_vol, np.nan)
        stb = _pad2(panel.taker_buy_qv, np.nan)
        srv = _pad2(panel.rv_1h, np.nan)
        ssrc = _pad2(np.where(panel.source_code >= 1, 1, panel.source_code).astype(np.int8), -1)
        pc = _pad2(panel.perp_close, np.nan)
        pf = _pad2(panel.perp_funding_24h, np.nan)
        prem = _pad2(panel.prem_index_close, np.nan)
        oi = _pad2(panel.oi_value, np.nan)
        tt = _pad2(panel.toptrader_ls_pos, np.nan)
        tk = _pad2(panel.taker_ls_vol_ratio, np.nan)
    else:
        first_d = int(se[0])
        sc = panel.close_p
        sh = panel.high_p
        sl = panel.low_p
        sq = panel.quote_vol
        stb = panel.taker_buy_qv
        srv = panel.rv_1h
        ssrc = np.where(panel.source_code >= 1, 1, panel.source_code).astype(np.int8)
        pc = panel.perp_close
        pf = panel.perp_funding_24h
        prem = panel.prem_index_close
        oi = panel.oi_value
        tt = panel.toptrader_ls_pos
        tk = panel.taker_ls_vol_ratio

    # Market aggregates for optional Binance derivs
    btc_idx = panel.symbols.index("BTCUSDT") if "BTCUSDT" in panel.symbols else -1
    prem_btc = prem[:, btc_idx].copy() if btc_idx >= 0 else np.full(sc.shape[0], np.nan)
    prem_med = np.full(sc.shape[0], np.nan, dtype=np.float64)
    oi_tot = np.full(sc.shape[0], np.nan, dtype=np.float64)
    tt_med = np.full(sc.shape[0], np.nan, dtype=np.float64)
    tk_med = np.full(sc.shape[0], np.nan, dtype=np.float64)
    for t in range(sc.shape[0]):
        p_ok = prem[t][np.isfinite(prem[t])]
        if p_ok.size:
            prem_med[t] = float(np.median(p_ok))
        o_ok = oi[t][np.isfinite(oi[t]) & (oi[t] > 0.0)]
        if o_ok.size:
            oi_tot[t] = float(np.sum(o_ok))
        tt_ok = tt[t][np.isfinite(tt[t]) & (tt[t] > 0.0)]
        if tt_ok.size:
            tt_med[t] = float(np.median(np.log(np.maximum(tt_ok, 1e-6))))
        tk_ok = tk[t][np.isfinite(tk[t]) & (tk[t] > 0.0)]
        if tk_ok.size:
            tk_med[t] = float(np.median(np.log(np.maximum(tk_ok, 1e-6))))

    has_derivs = bool(np.isfinite(prem_med).any() or np.isfinite(oi_tot).any())
    # Perp quote vol proxy: quote_vol where perp_close is finite
    perp_qv = np.where(np.isfinite(pc), sq, np.nan)
    return CryptoV2AlignedPanel(
        market="CRYPTO",
        first_day=first_d,
        spot_symbols=panel.symbols,
        perp_symbols=panel.symbols,
        spot_close=sc,
        spot_high=sh,
        spot_low=sl,
        spot_quote_vol=sq,
        spot_taker_buy_qv=stb,
        spot_rv_1h=srv,
        spot_source_code=ssrc,
        perp_close=pc,
        perp_quote_vol=perp_qv,
        perp_funding_24h=pf,
        derivs_prem_btc=prem_btc if has_derivs else None,
        derivs_prem_med=prem_med if has_derivs else None,
        derivs_oi_val_total=oi_tot if has_derivs else None,
        derivs_toptrader_ls_med=tt_med if has_derivs else None,
        derivs_taker_ls_vol_med=tk_med if has_derivs else None,
        metadata=dict(panel.metadata),
    )


def build_crypto_24x7_store_and_blocks_v14(
    *,
    panel: UnifiedCryptoPanel,
    out_root: Path | str,
    min_traded_assets: int = 2,
    chunk_rows: int = 200_000,
    device: str = "cpu",
    min_adv_usd: float = 100_000.0,
    allow_dead_on_derivs: bool = False,
    allow_dead_on_context: bool = False,
    allow_dead_on_per_asset: bool = False,
) -> dict[str, Any]:
    """Materialize standalone V14 ``CRYPTO/modern`` store, grid, and all applicable blocks."""
    t0 = time.monotonic()
    root = refuse_sealed_path(out_root)
    assert_pre2024_days(panel.session_epochs, "CRYPTO 24x7 session_epochs")
    if panel.market != "CRYPTO":
        raise ValueError(f"expected panel.market=='CRYPTO'; got {panel.market!r}")

    base = compute_crypto_base_tensors(panel, device=device, min_adv_usd=min_adv_usd)
    blk_tensors = compute_crypto_per_asset_blocks(panel, device=device)

    # Filter sessions to those with >= min_traded_assets active coins
    traded_mask = base["traded_mask"]
    counts = traded_mask.sum(axis=1)
    keep_s = np.flatnonzero(counts >= int(min_traded_assets))
    if keep_s.size == 0:
        raise RuntimeError(f"zero CRYPTO sessions with >= {min_traded_assets} traded assets")
    kept_epochs = panel.session_epochs[keep_s].astype(np.int64)
    assert_pre2024_days(kept_epochs, "CRYPTO 24x7 kept_epochs")

    # 1. Write store/CRYPTO/modern
    store_dir = root / "store" / "CRYPTO" / "modern"
    writer = SessionStoreWriter(store_dir, chunk_rows=chunk_rows, dedup_broadcast=True)
    for ti in keep_s.tolist():
        day_val = int(panel.session_epochs[ti])
        idx_a = np.nonzero(traded_mask[ti])[0]
        n_a = int(idx_a.size)

        px = np.asarray(base["base_prices"][ti, idx_a], dtype=np.float32)
        mc_1d = np.asarray(base["d2_regime_18"][ti], dtype=np.float32)
        mc = np.repeat(mc_1d[None, :], n_a, axis=0)
        phys = np.concatenate(
            (
                np.asarray(base["d2_asset_31"][ti, idx_a], dtype=np.float32),
                np.asarray(base["v2_full_33"][ti, idx_a], dtype=np.float32),
                np.asarray(base["noise_purity_16"][ti, idx_a], dtype=np.float32),
            ),
            axis=-1,
        )
        exp_s = np.asarray(base["exposures"][ti, idx_a], dtype=np.float32)
        rmt_s = np.asarray(base["rmt_loadings"][ti, idx_a], dtype=np.float32)
        ctx = np.concatenate((np.repeat(mc_1d[:4][None, :], n_a, axis=0), exp_s), axis=-1).astype(
            np.float32
        )

        y_row = np.asarray(base["target_y"][ti, idx_a], dtype=np.float32)
        tv = np.asarray(base["target_valid_mask"][ti, idx_a], dtype=bool) & np.isfinite(y_row)
        y6 = np.zeros((n_a, 6), dtype=np.float32)
        y6[:, 0] = np.where(tv, y_row, np.float32(0.0)).astype(np.float32)
        h6 = np.zeros((n_a, 6), dtype=np.float32)
        h6[:, 0] = tv.astype(np.float32)

        sess = {
            "day_int": torch.tensor(day_val, dtype=torch.int64),
            "asset_ids": torch.from_numpy(idx_a.astype(np.int64)),
            "prices": torch.from_numpy(px),
            "fundamentals": torch.zeros((n_a, 19), dtype=torch.float32),
            "macro": torch.from_numpy(mc),
            "news": torch.zeros((n_a, 8), dtype=torch.float32),
            "charts": torch.zeros((n_a, 16), dtype=torch.float32),
            "physics_v4": torch.from_numpy(phys),
            "high_snr_context": torch.from_numpy(ctx),
            "exposures": torch.from_numpy(exp_s),
            "rmt_loadings": torch.from_numpy(rmt_s),
            "modality_mask": torch.from_numpy(np.asarray(base["mod_mask"][ti, idx_a], dtype=bool)),
            "modality_age": torch.ones((n_a, 5), dtype=torch.float32),
            "realized_vol": torch.from_numpy(
                np.asarray(base["realized_vol"][ti, idx_a], dtype=np.float32)
            ),
            "adv_usd": torch.from_numpy(np.asarray(base["adv_usd"][ti, idx_a], dtype=np.float32)),
            "target_returns": torch.from_numpy(y6),
            "horizon_mask": torch.from_numpy(h6),
            "target_valid_mask": torch.from_numpy(tv.astype(bool)),
            "price_raw": torch.from_numpy(
                np.asarray(base["price_raw"][ti, idx_a], dtype=np.float32)
            ),
            "vol_raw": torch.from_numpy(np.asarray(base["vol_raw"][ti, idx_a], dtype=np.float32)),
            "dollar_vol_raw": torch.from_numpy(
                np.asarray(base["dollar_vol_raw"][ti, idx_a], dtype=np.float32)
            ),
            "is_investable_liq": torch.from_numpy(
                np.asarray(base["is_investable_liq"][ti, idx_a], dtype=bool)
            ),
            "is_microcap_spike_flag": torch.from_numpy(
                np.asarray(base["is_microcap_spike_flag"][ti, idx_a], dtype=bool)
            ),
            "is_crypto": torch.ones((n_a,), dtype=torch.bool),
        }
        writer.append(sess)

    dims = {
        "prices_dim": 24,
        "fundamentals_dim": 19,
        "macro_dim": 18,
        "news_dim": 8,
        "charts_dim": 16,
        "physics_dim": 80,
        "context_dim": 8,
        "exposures_dim": 4,
        "rmt_dim": 5,
    }
    writer._meta.update(  # noqa: SLF001
        {
            "market": "CRYPTO",
            "schema": "dataset_v14_complete",
            "dedup_broadcast": True,
            "periods_per_year": 365,
            "splits_meta": {
                "market": "CRYPTO",
                "enrichment_mode": "V14_CRYPTO_24X7",
                "periods_per_year": 365,
                "tickers": list(panel.symbols),
                "dims": dims,
                "dataset_sha256": hashlib.sha256(
                    json.dumps(list(panel.symbols)).encode("utf-8")
                ).hexdigest(),
            },
            "crypto_meta": dict(panel.metadata),
        }
    )
    store_man = writer.close()

    # 2. Write grid/CRYPTO
    gdir = root / "grid" / "CRYPTO"
    gdir.mkdir(parents=True, exist_ok=True)
    np.save(gdir / "session_epochs.npy", kept_epochs)
    (gdir / "tickers.json").write_text(json.dumps(list(panel.symbols)), encoding="utf-8")

    # 3. Materialize blocks/CRYPTO/* (aligned strictly to kept_epochs)
    b_root = root / "blocks" / "CRYPTO"
    b_root.mkdir(parents=True, exist_ok=True)
    block_reports: dict[str, Any] = {}

    # 3a. Session-level crypto_context_v2 (drops 2 exact-1.0 weekend-gap duplicates on 24/7!)
    ctx_panel = _panel_to_crypto_v2_context_panel(panel)
    c_f, c_m, c_names, c_meta = compute_crypto_context_v2(
        kept_epochs,
        ctx_panel,
        include_optional_derivs=True,
        allow_dead_columns=True,
        drop_weekend_gap_on_24x7=True,
    )
    # Drop any remaining structurally dead/constant channels cleanly (0 dead on live data)
    live_cols: list[int] = []
    pruned_cols: list[str] = list(c_meta.get("pruned_weekend_gap_channels", []))
    for j, nm in enumerate(c_names):
        obs_j = c_m[:, j] > 0
        if bool(obs_j.any()) and (float(c_f[obs_j, j].max()) - float(c_f[obs_j, j].min())) > 1e-12:
            live_cols.append(j)
        else:
            pruned_cols.append(nm)
    if live_cols:
        c_f_live = np.ascontiguousarray(c_f[:, live_cols], dtype=np.float32)
        c_m_live = np.ascontiguousarray(c_m[:, live_cols], dtype=np.uint8)
        c_names_live = tuple(c_names[j] for j in live_cols)
        ctx_man = write_crypto_context_v2_block(
            b_root / "crypto_context_v2",
            features=c_f_live,
            mask=c_m_live,
            feature_names=c_names_live,
            session_epochs=kept_epochs,
            extra={
                "block": "crypto_context_v2",
                "market": "CRYPTO",
                "pruned_24x7_channels": pruned_cols,
                "crypto_v2_meta": c_meta,
            },
            allow_dead_columns=allow_dead_on_context,
        )
        block_reports["crypto_context_v2"] = {
            "shape": ctx_man["shape"],
            "pruned_channels": pruned_cols,
        }

    # 3b. Per-coin CSR blocks (standalone CRYPTO ONLY: prune structurally unobserved equity-GAAP,
    # equity-macro & sub-1h TF slots so ALL 6/6 blocks pass strict zero-dead-column validation!)
    s_cnt = CRYPTO_TRAJ_SLICES_BY_MARKET["CRYPTO"]
    traj_names = tuple(f"s{s:02d}:{ch}" for s in range(s_cnt) for ch in TRAJ_FEATURES_6)
    q34_keep_idx = [
        j for j, nm in enumerate(QUANT34_FEATURE_NAMES) if nm not in CRYPTO_QUANT34_EQUITY_ONLY_COLS
    ]
    q34_live_names = tuple(QUANT34_FEATURE_NAMES[j] for j in q34_keep_idx)
    ta_keep_idx = [
        j for j, nm in enumerate(TA_STAT_FACTOR_NAMES) if nm not in CRYPTO_TA_STAT_EQUITY_ONLY_COLS
    ]
    ta_live_names = tuple(TA_STAT_FACTOR_NAMES[j] for j in ta_keep_idx)
    tf6_idx = np.asarray(CRYPTO_LIVE_TF_INDICES_6, dtype=np.int64)

    csr_specs: list[tuple[str, tuple[str, ...], list[str], bool]] = [
        (
            "quant34_v2",
            q34_live_names,
            list(CRYPTO_QUANT34_EQUITY_ONLY_COLS),
            allow_dead_on_per_asset,
        ),
        (
            "ta_stat_factor_v14",
            ta_live_names,
            list(CRYPTO_TA_STAT_EQUITY_ONLY_COLS),
            allow_dead_on_per_asset,
        ),
        (
            "intraday_10tf_v2",
            CRYPTO_INTRADAY_6TF_FLAT_NAMES,
            ["1m", "5m", "15m", "30m"],
            allow_dead_on_per_asset,
        ),
        ("intraday_traj_v2", traj_names, [], allow_dead_on_per_asset),
    ]
    for bname, fnames, pruned_meta, allow_dead in csr_specs:
        f_arr, m_arr = blk_tensors[bname]
        f_sub = np.ascontiguousarray(f_arr[keep_s])
        m_sub = np.ascontiguousarray(m_arr[keep_s])
        if bname == "quant34_v2":
            f_sub = np.ascontiguousarray(f_sub[..., q34_keep_idx])
            m_sub = np.ascontiguousarray(m_sub[..., q34_keep_idx])
        elif bname == "ta_stat_factor_v14":
            f_sub = np.ascontiguousarray(f_sub[..., ta_keep_idx])
            m_sub = np.ascontiguousarray(m_sub[..., ta_keep_idx])
        elif bname == "intraday_10tf_v2":
            f_sub = np.ascontiguousarray(f_sub[:, :, tf6_idx, :])
            m_sub = np.ascontiguousarray(m_sub[:, :, tf6_idx])
        indptr, aids, f_csr, m_csr = dense_panel_to_csr(f_sub, m_sub)
        extra_meta: dict[str, Any] = {"block": bname, "market": "CRYPTO"}
        if pruned_meta:
            extra_meta["pruned_equity_only_channels"] = pruned_meta
        man = write_csr_feature_block(
            b_root / bname,
            indptr=indptr,
            asset_ids=aids,
            features=f_csr,
            mask=m_csr,
            feature_names=fnames,
            session_epochs=kept_epochs,
            n_assets=len(panel.symbols),
            bitpack_mask=True,
            tickers=panel.symbols,
            extra=extra_meta,
            allow_dead_columns=allow_dead,
        )
        block_reports[bname] = {
            "nnz": man["nnz"],
            "shape": man["shape"],
            "pruned_channels": pruned_meta,
        }

    # 3c. Standalone per-coin crypto_asset_derivs_v14 (8 channels, strict allow_dead_on_derivs)
    df, dm = blk_tensors[CRYPTO_ASSET_DERIVS_BLOCK_NAME]
    d_man = write_crypto_asset_derivs_csr(
        b_root / CRYPTO_ASSET_DERIVS_BLOCK_NAME,
        features=np.ascontiguousarray(df[keep_s]),
        mask=np.ascontiguousarray(dm[keep_s]),
        session_epochs=kept_epochs,
        crypto_symbols=panel.symbols,
        extra={"market": "CRYPTO"},
        allow_dead_columns=allow_dead_on_derivs,
    )
    block_reports[CRYPTO_ASSET_DERIVS_BLOCK_NAME] = {"nnz": d_man["nnz"], "shape": d_man["shape"]}

    report = {
        "market": "CRYPTO",
        "schema": "dataset_v14_complete",
        "periods_per_year": 365,
        "n_symbols": len(panel.symbols),
        "modern": {
            "sessions": int(store_man["n_sessions"]),
            "rows": int(store_man["n_rows"]),
            "first_day": int(store_man["first_day"]),
            "last_day": int(store_man["last_day"]),
            "chunks": len(store_man["chunks"]),
            "content_sha256": _content_sha(store_dir),
        },
        "blocks": block_reports,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
    }
    _atomic_write_json(root / "store" / "CRYPTO" / "build_report.json", report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--first-date", default=DEFAULT_FIRST_DATE)
    ap.add_argument("--last-date", default=DEFAULT_LAST_DATE)
    ap.add_argument("--min-traded-assets", type=int, default=2)
    ap.add_argument("--chunk-rows", type=int, default=200_000)
    ap.add_argument("--binance-vision-dir", type=Path, default=DEFAULT_BINANCE_VISION)
    ap.add_argument("--binance-derivs-dir", type=Path, default=DEFAULT_BINANCE_DERIVS)
    ap.add_argument("--v11-daily-parquet", type=Path, default=DEFAULT_V11_DAILY)
    ap.add_argument("--v11-funding-parquet", type=Path, default=DEFAULT_V11_FUNDING)
    ap.add_argument("--include-usd-stables", action="store_true")
    ap.add_argument("--no-um-perp-only", action="store_true")
    ap.add_argument("--min-adv-usd", type=float, default=100_000.0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args(argv)

    d0 = _iso_to_epoch(args.first_date)
    d1 = _iso_to_epoch(args.last_date)
    if d1 >= PRE_2024_EPOCH_DAY:
        raise RuntimeError(f"2024 seal violation: last_date={args.last_date} >= 2024-01-01")
    cal_epochs = np.arange(d0, d1 + 1, dtype=np.int64)
    panel = load_unified_crypto_panel(
        "CRYPTO",
        cal_epochs,
        binance_vision_dir=args.binance_vision_dir,
        v11_crypto_daily_path=args.v11_daily_parquet if args.v11_daily_parquet.is_file() else None,
        v11_crypto_funding_path=(
            args.v11_funding_parquet if args.v11_funding_parquet.is_file() else None
        ),
        binance_derivs_dir=args.binance_derivs_dir if args.binance_derivs_dir.is_dir() else None,
        exclude_usd_stables=not args.include_usd_stables,
        include_um_perp_only=not args.no_um_perp_only,
        threads=args.threads,
    )
    rep = build_crypto_24x7_store_and_blocks_v14(
        panel=panel,
        out_root=args.out_root,
        min_traded_assets=args.min_traded_assets,
        chunk_rows=args.chunk_rows,
        device=args.device,
        min_adv_usd=args.min_adv_usd,
    )
    print(json.dumps(rep, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
