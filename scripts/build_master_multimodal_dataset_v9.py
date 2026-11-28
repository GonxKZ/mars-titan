#!/usr/bin/env python3
"""Fail-Closed Master v9 Complete Equitable + Daily Multimodal Dataset Builder CLI (Wave-9D).

Recomputes ALL 5 modalities, indices, macros, and deduplicated additive daily features from
scratch under strict `< 2024-01-01` (`epoch_day < 19723`), FM-8 US/CN isolation, IEEE `FP32`,
`[-8.0, 8.0]` bounds, `0` NaN/Inf, `0` duplicate column names/hashes, `max|r| < 0.85` global
train-only deduplication, bit-exact `0.0` causality & `0.0` online==batch parity, and bounded RAM:

  1. `charts_v8_features.npy`           — `[T, N, 16]`    FP32 Multi-Scale Charts (`100%` day-0)
  2. `fundamentals_v8_features.npy`     — `[T, N, 12]`    FP32 Equitable PIT + Split-Inv DynVal
  3. `news_v8_features.npy`             — `[T, N, 8]`     FP32 Multi-Source News/Calls/Disclosures
  4. `macro_v8_regime_features.npy`     — `[T, 44]`       FP32 Recomputed Macro (Pre-2000/06 Warmup)
  5. `daily_v9_regime_features.npy`     — `[T, R_v9]`     FP32 Deduplicated Additive Daily Regime
  6. `daily_v9_asset_features.npy`      — `[T, N, A_v9]`  FP32 Deduplicated Additive Daily Asset
  7. `modality_observed_masks_v8.npy`   — `[T, N, 5]`     uint8 Honest Real-Observation Masks
  8. `fundamental_staleness_days_v8.npy`— `[T, N]`        FP32 Calendar Days Since Real PIT (`-1`)
  9. `v9_modality_detail_masks_{MKT}.npz` — Exact-day vs 5d-window news, source codes, issuer masks
 10. `charts_raster_sample_{MKT}.npz`   — `[S, 32, 15]`   FP32 + 1-bit Jiang-Kelly-Xiu patches
 11. `universe_index_{MKT}.npz`         — `(session_dates, session_epochs, tickers, dataset_sha256)`
 12. `master_v8_manifest_{MKT}.json`    — `master_multimodal_v9_sota_v1`, year-by-year audit
 13. `master_v8_prefit_gate_{MKT}.json` — Dedup ledger, ADF+KPSS, IC decay `h=1,5,10,21`

NEVER overwrites `master_multimodal_dataset_v8/` or mutates `~/.local/state/mars-titan/`.
Works identically on DGX GB10 (`sm_121`), Colab RTX PRO 6000 (`sm_120`), and hermetic offline CI
(`--offline` / `--synthetic`) with ZERO hardcoded user or scratch paths.
"""

from __future__ import annotations

import argparse
import datetime
import gc
import json
import mmap
import os
import resource
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from mars_titan.data.external_multimodal_harvester_sota import (  # noqa: E402
    EXTERNAL_REGIME_GROUPS,
    HarvestedSeries,
)
from mars_titan.data.master_multimodal_fusion_v9_sota import (  # noqa: E402
    CHART_V9_DIM,
    CHART_V9_GROUPS,
    CHART_V9_NAMES,
    FUNDAMENTAL_V9_DIM,
    FUNDAMENTAL_V9_GROUPS,
    FUNDAMENTAL_V9_NAMES,
    MACRO_V9_NEW_REGIME_GROUPS,
    MACRO_V9_REGIME_DIM,
    MACRO_V9_REGIME_NAMES,
    MASTER_V9_CORE_ASSET_DIM,
    MASTER_V9_SCHEMA_VERSION,
    NEWS_V9_DIM,
    NEWS_V9_GROUPS,
    NEWS_V9_NAMES,
    PRE_2024_DATE_LIMIT,
    PRE_2024_EPOCH_DAY_LIMIT,
    CausalCandlestickChartStateV9,
    build_cn_daily_v9_candidates,
    build_fundamentals_v9_features,
    build_macro_v9_regime_features,
    build_multiscale_candlestick_charts_v9,
    build_news_v9_features,
    build_us_daily_v9_candidates,
    compute_master_v9_dataset_sha256,
    compute_v9_year_by_year_coverage_audit,
    merge_cn_pit_fundamentals_v9,
    merge_us_pit_fundamentals_v9,
    run_master_v9_global_dedup_and_prefit_gate,
)
from mars_titan.data.multimodal_gap_filler_v8_sota import (  # noqa: E402
    ExtendedPublicDataHarvester,
    SealedHoldoutViolationError,
    build_v8_extended_source_catalog,
    render_candlestick_raster_patch,
    validate_market_fm8,
    validate_tickers_fm8,
)

_EPOCH_ORIGIN = datetime.date(1970, 1, 1)


def _iso_to_epoch_day(date_str: str) -> int:
    return (datetime.date.fromisoformat(str(date_str)[:10]) - _EPOCH_ORIGIN).days


def _peak_rss_gb() -> float:
    ru = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return round(ru / (1024.0 * 1024.0), 4)


def _mem_available_gib() -> float | None:
    try:
        for ln in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if ln.startswith("MemAvailable:"):
                kb = float(ln.split()[1])
                return round(kb / (1024.0 * 1024.0), 2)
    except OSError:
        return None
    return None


def _release_mmap_pages(arr: Any) -> None:
    try:
        if isinstance(arr, np.memmap):
            arr.flush()
            mm_obj = getattr(arr, "_mmap", None)
            if mm_obj is not None and hasattr(mm_obj, "madvise"):
                mm_obj.madvise(mmap.MADV_DONTNEED)
    except (OSError, ValueError, AttributeError):
        pass


def _guard_output_not_inside_sources(
    output_dir: Path,
    source_dirs: Sequence[Path | None],
) -> None:
    """Protect frozen v8 baseline, state trees, and read-only source caches from mutation."""
    out_res = output_dir.resolve()
    out_posix = out_res.as_posix()
    if ".local/state/mars-titan" in out_posix:
        raise ValueError(f"Forbidden write inside read-only state tree: {out_res}")
    if "master_multimodal_dataset_v8" in out_res.parts:
        raise ValueError(
            f"Forbidden overwrite of frozen Master v8.0 baseline directory: {out_res}"
        )
    for src in source_dirs:
        if src is None:
            continue
        src_res = src.resolve()
        if out_res == src_res or src_res in out_res.parents:
            raise ValueError(
                f"Read-only source directory protected: output_dir={out_res} "
                f"cannot equal or reside inside {src_res}"
            )


def _extract_fixed_list_2d(col: Any, width: int) -> np.ndarray:
    combined = col.combine_chunks()
    n_rows = len(combined)
    if n_rows == 0:
        return np.empty((0, width), dtype=np.float32)
    flat = combined.values.to_numpy(zero_copy_only=False)
    return np.asarray(flat, dtype=np.float32).reshape(n_rows, width)


def _extract_fixed_bool_2d(col: Any, width: int) -> np.ndarray:
    combined = col.combine_chunks()
    n_rows = len(combined)
    if n_rows == 0:
        return np.empty((0, width), dtype=bool)
    flat = combined.values.to_numpy(zero_copy_only=False)
    return np.asarray(flat, dtype=bool).reshape(n_rows, width)


def _load_npz_readonly(path: Path | None) -> dict[str, np.ndarray] | None:
    """Load an `.npz` file into a read-only dictionary of numpy arrays and seal-check dates."""
    if path is None or not path.is_file():
        return None
    out: dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as z:
        for k in z.files:
            out[k] = np.asarray(z[k])
    # Fail-closed < 2024 seal check on any epoch/date keys in the NPZ
    for ek in ("session_epochs", "epochs"):
        if ek in out and out[ek].size > 0:
            mx = int(np.max(out[ek]))
            if mx >= PRE_2024_EPOCH_DAY_LIMIT:
                raise SealedHoldoutViolationError(
                    f"SEAL VIOLATION in {path} ({ek}): max_epoch_day={mx} >= "
                    f"{PRE_2024_EPOCH_DAY_LIMIT}"
                )
    for dk in ("session_dates", "dates"):
        if dk in out and out[dk].size > 0:
            mx_d = max(str(x)[:10] for x in out[dk].tolist())
            if mx_d >= PRE_2024_DATE_LIMIT:
                raise SealedHoldoutViolationError(
                    f"SEAL VIOLATION in {path} ({dk}): max_date={mx_d!r} >= {PRE_2024_DATE_LIMIT}"
                )
    return out


def _verify_npz_panel_alignment(
    npz_dict: Mapping[str, np.ndarray] | None,
    *,
    name: str,
    t_len: int,
    n_a: int,
    session_epochs: np.ndarray,
    tickers: Sequence[str],
    require_tickers: bool = True,
) -> None:
    """Verify exact `(T, N)` and calendar/ticker alignment for a Wave-9 cache NPZ."""
    if npz_dict is None:
        return
    if "session_epochs" in npz_dict:
        ep = np.asarray(npz_dict["session_epochs"], dtype=np.int64)
        if len(ep) != t_len or not np.array_equal(ep, session_epochs.astype(np.int64)):
            raise ValueError(
                f"{name}: session_epochs alignment mismatch (len={len(ep)} vs T={t_len})"
            )
    if require_tickers and "tickers" in npz_dict:
        tks = [str(x) for x in npz_dict["tickers"].tolist()]
        if len(tks) != n_a or tks != list(tickers):
            raise ValueError(
                f"{name}: tickers alignment mismatch (len={len(tks)} vs N={n_a})"
            )


def _load_full_panel_readonly(
    *,
    market: Literal["US", "CN"],
    d3_market_dir: Path | None,
    materialization_root: Path | None,
    strict_fail_on_2024: bool = False,
) -> dict[str, Any]:
    """Read-only streaming ingest of OHLCV, 5-modality baseline presence, fund/news, and targets."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if d3_market_dir is not None and (d3_market_dir / f"universe_index_{market}.npz").is_file():
        with np.load(d3_market_dir / f"universe_index_{market}.npz", allow_pickle=False) as iz:
            session_dates = [str(x) for x in iz["session_dates"].tolist()]
            tickers = [str(x) for x in iz["tickers"].tolist()]
    elif materialization_root is not None:
        prep_base = materialization_root / "prepared-v3.1" / "prepared" / market
        if not prep_base.is_dir():
            raise FileNotFoundError(f"Prepared market directory not found: {prep_base}")
        tickers = sorted(p.name for p in prep_base.iterdir() if p.is_dir())
        date_set: set[str] = set()
        for tkr in tickers:
            pf = prep_base / tkr / "prices.parquet"
            if not pf.is_file():
                continue
            tbl = pq.read_table(pf, columns=["session"])
            for sv in tbl["session"].to_pylist():
                if sv is None:
                    continue
                s10 = str(sv)[:10]
                if s10 >= PRE_2024_DATE_LIMIT:
                    if strict_fail_on_2024:
                        raise SealedHoldoutViolationError(
                            f"Strict 2024+ seal violation in {pf}: session={s10!r}"
                        )
                    continue
                date_set.add(s10)
        session_dates = sorted(date_set)
    else:
        raise ValueError("Provide --d3-dir and/or --materialization-root (or use --synthetic).")

    validate_tickers_fm8(tickers, market)
    if not session_dates or session_dates[-1] >= PRE_2024_DATE_LIMIT:
        max_d = session_dates[-1] if session_dates else None
        raise SealedHoldoutViolationError(
            f"Invalid or >= 2024 session calendar for {market}: max={max_d}"
        )

    t_len, n_a = len(session_dates), len(tickers)
    date_to_idx = {d: i for i, d in enumerate(session_dates)}

    open_p = np.full((t_len, n_a), np.nan, dtype=np.float32)
    high_p = np.full((t_len, n_a), np.nan, dtype=np.float32)
    low_p = np.full((t_len, n_a), np.nan, dtype=np.float32)
    close_p = np.full((t_len, n_a), np.nan, dtype=np.float32)
    vol_p = np.zeros((t_len, n_a), dtype=np.float32)
    target_p = np.full((t_len, n_a), np.nan, dtype=np.float32)

    before_charts_mask = np.zeros((t_len, n_a), dtype=bool)
    before_fund_mask = np.zeros((t_len, n_a), dtype=bool)
    before_news_mask = np.zeros((t_len, n_a), dtype=bool)
    before_macro_obs_frac = np.full((t_len,), np.nan, dtype=np.float32)

    fund_eq_a = np.full((t_len, n_a), np.nan, dtype=np.float32)
    fund_lev = np.full((t_len, n_a), np.nan, dtype=np.float32)
    fund_liq = np.full((t_len, n_a), np.nan, dtype=np.float32)
    fund_las = np.full((t_len, n_a), np.nan, dtype=np.float32)
    fund_stale = np.full((t_len, n_a), -1.0, dtype=np.float32)
    fund_qoq = np.zeros((t_len, n_a), dtype=np.float32)
    news_sig_p = np.zeros((t_len, n_a), dtype=np.float32)

    if materialization_root is None:
        return {
            "session_dates": session_dates,
            "tickers": tickers,
            "open": open_p,
            "high": high_p,
            "low": low_p,
            "close": close_p,
            "volume": vol_p,
            "target": target_p,
            "before_charts_mask": before_charts_mask,
            "before_fund_mask": before_fund_mask,
            "before_news_mask": before_news_mask,
            "before_macro_obs_frac": before_macro_obs_frac,
            "existing_fund_summary": {
                "equity_to_assets": fund_eq_a,
                "leverage_ratio": fund_lev,
                "liquidity_ratio": fund_liq,
                "log_assets": fund_las,
                "observed_mask": before_fund_mask,
                "staleness_days": fund_stale,
                "filing_qoq_delta": fund_qoq,
            },
            "real_news_sig": news_sig_p,
        }

    prep_base = materialization_root / "prepared-v3.1" / "prepared" / market
    enc_base = materialization_root / "encoded-history-v3.1" / "samples" / market
    tgt_base = materialization_root / "targets-v3.1" / "labels" / market

    macro_sampled = {"done": False}

    def _read_one(j: int) -> int:
        tkr = tickers[j]
        pf = prep_base / tkr / "prices.parquet"
        if pf.is_file():
            ptbl = pq.read_table(pf, columns=["session", "open", "high", "low", "close", "volume"])
            s_vals = ptbl["session"].to_pylist()
            r_src: list[int] = []
            r_dst: list[int] = []
            for ri, sv in enumerate(s_vals):
                if sv is None:
                    continue
                s10 = str(sv)[:10]
                if s10 >= PRE_2024_DATE_LIMIT:
                    if strict_fail_on_2024:
                        raise SealedHoldoutViolationError(
                            f"Strict 2024+ seal violation in {pf}: session={s10!r}"
                        )
                    continue
                di = date_to_idx.get(s10)
                if di is not None:
                    r_src.append(ri)
                    r_dst.append(di)
            if r_src:
                sa = np.asarray(r_src, dtype=np.int64)
                da = np.asarray(r_dst, dtype=np.int64)
                open_p[da, j] = ptbl["open"].to_numpy(zero_copy_only=False)[sa]
                high_p[da, j] = ptbl["high"].to_numpy(zero_copy_only=False)[sa]
                low_p[da, j] = ptbl["low"].to_numpy(zero_copy_only=False)[sa]
                close_p[da, j] = ptbl["close"].to_numpy(zero_copy_only=False)[sa]
                vol_p[da, j] = np.nan_to_num(
                    ptbl["volume"].to_numpy(zero_copy_only=False)[sa], nan=0.0
                )
            del ptbl

        ef = enc_base / tkr / "samples.parquet"
        if ef.is_file():
            etbl = pq.read_table(ef, columns=["session", "presence"])
            es_vals = etbl["session"].to_pylist()
            er_src: list[int] = []
            er_dst: list[int] = []
            row_map: dict[int, int] = {}
            for ri, sv in enumerate(es_vals):
                if sv is None:
                    continue
                s10 = str(sv)[:10]
                if s10 >= PRE_2024_DATE_LIMIT:
                    if strict_fail_on_2024:
                        raise SealedHoldoutViolationError(
                            f"Strict 2024+ seal violation in {ef}: session={s10!r}"
                        )
                    continue
                di = date_to_idx.get(s10)
                if di is not None:
                    er_src.append(ri)
                    er_dst.append(di)
                    row_map[ri] = di
            if er_src:
                sa = np.asarray(er_src, dtype=np.int64)
                da = np.asarray(er_dst, dtype=np.int64)
                pres_enc = _extract_fixed_bool_2d(etbl["presence"], 5)[sa]
                n_ok = pres_enc[:, 1]
                c_ok = pres_enc[:, 2]
                f_ok = pres_enc[:, 3]
                before_news_mask[da, j] = n_ok
                before_charts_mask[da, j] = c_ok
                before_fund_mask[da, j] = f_ok
                del etbl

                if (not macro_sampled["done"]) and len(da) >= int(0.95 * t_len):
                    mtbl = pq.read_table(ef, columns=["macro"])
                    m420 = _extract_fixed_list_2d(mtbl["macro"], 420)[sa]
                    del mtbl
                    obs_rate = np.clip(m420[:, 140:280], 0.0, 1.0).mean(axis=1)
                    before_macro_obs_frac[da] = obs_rate.astype(np.float32)
                    macro_sampled["done"] = True

                if bool(f_ok.any()):
                    ftbl = pq.read_table(ef, columns=["fundamentals"])
                    f78 = _extract_fixed_list_2d(ftbl["fundamentals"], 78)[sa]
                    del ftbl
                    vals26 = f78[:, :26]
                    obs26 = f78[:, 26:52] > 0.5
                    lage26 = np.clip(f78[:, 52:78], 0.0, 10.0)
                    age_days = np.where(obs26, np.expm1(lage26), np.inf).min(axis=1)
                    age_days = np.where(
                        np.isfinite(age_days) & f_ok, np.clip(age_days, 0.0, 1500.0), -1.0
                    )
                    fund_stale[da, j] = age_days.astype(np.float32)

                    if market == "CN":
                        a_ok, l_ok, e_ok = obs26[:, 23], obs26[:, 24], obs26[:, 25]
                        a_v, l_v, e_v = vals26[:, 23], vals26[:, 24], vals26[:, 25]
                        fund_las[da, j] = np.where(a_ok, a_v, np.nan).astype(np.float32)
                        eq_r = np.where(
                            a_ok & e_ok,
                            np.clip(np.exp(np.clip(e_v - a_v, -6.0, 2.0)), -2.0, 2.0),
                            np.nan,
                        )
                        lev_r = np.where(
                            a_ok & l_ok,
                            np.clip(np.exp(np.clip(l_v - a_v, -6.0, 2.0)), 0.0, 3.0),
                            np.nan,
                        )
                        fund_eq_a[da, j] = eq_r.astype(np.float32)
                        fund_lev[da, j] = lev_r.astype(np.float32)
                    else:
                        a_v = np.where(
                            obs26[:, 0], vals26[:, 0], np.where(obs26[:, 15], vals26[:, 15], np.nan)
                        )
                        eq_r = np.where(obs26[:, 11], np.clip(vals26[:, 11], -2.0, 2.0), np.nan)
                        lev_r = np.where(obs26[:, 10], np.clip(vals26[:, 10], 0.0, 3.0), np.nan)
                        liq_r = np.where(
                            obs26[:, 8],
                            np.log1p(np.clip(vals26[:, 8], 0.0, 20.0)),
                            np.where(obs26[:, 9], np.clip(vals26[:, 9], -2.0, 2.0), np.nan),
                        )
                        fund_las[da, j] = a_v.astype(np.float32)
                        fund_eq_a[da, j] = eq_r.astype(np.float32)
                        fund_lev[da, j] = lev_r.astype(np.float32)
                        fund_liq[da, j] = liq_r.astype(np.float32)

                if bool(n_ok.any()):
                    ntbl = pq.read_table(ef, columns=["news"])
                    n384 = _extract_fixed_list_2d(ntbl["news"], 384)[sa]
                    del ntbl
                    fin_n = np.isfinite(n384)
                    n_safe = np.where(fin_n, n384, 0.0)
                    norm_n = np.linalg.norm(n_safe, axis=1)
                    mean_n = n_safe.mean(axis=1)
                    sig_n = np.where(
                        n_ok & (norm_n > 1e-8), np.sign(mean_n) * np.log1p(norm_n), 0.0
                    )
                    news_sig_p[da, j] = sig_n.astype(np.float32)

                tf = tgt_base / tkr / "labels.parquet"
                if tf.is_file():
                    t_schema = set(pq.read_schema(tf).names)
                    has_av = "target_available_at" in t_schema
                    t_cols = ["sample_row", "target"] + (["target_available_at"] if has_av else [])
                    ttbl = pq.read_table(tf, columns=t_cols)
                    sr_a = ttbl["sample_row"].to_numpy(zero_copy_only=False)
                    tv_a = ttbl["target"].to_numpy(zero_copy_only=False)
                    av_l = ttbl["target_available_at"].to_pylist() if has_av else [None] * len(sr_a)
                    for sri, tv, av in zip(sr_a, tv_a, av_l, strict=True):
                        di = row_map.get(int(sri))
                        if di is None or not np.isfinite(tv):
                            continue
                        if av is not None and str(av)[:10] >= PRE_2024_DATE_LIMIT:
                            continue
                        target_p[di, j] = float(tv)
                    del ttbl
            else:
                del etbl
        return j

    n_workers = min(8, max(1, os.cpu_count() or 4), max(1, n_a))
    chunk_sz = 128
    for c0 in range(0, n_a, chunk_sz):
        c1 = min(c0 + chunk_sz, n_a)
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            list(ex.map(_read_one, range(c0, c1)))
        pa.default_memory_pool().release_unused()

    return {
        "session_dates": session_dates,
        "tickers": tickers,
        "open": open_p,
        "high": high_p,
        "low": low_p,
        "close": close_p,
        "volume": vol_p,
        "target": target_p,
        "before_charts_mask": before_charts_mask,
        "before_fund_mask": before_fund_mask,
        "before_news_mask": before_news_mask,
        "before_macro_obs_frac": before_macro_obs_frac,
        "existing_fund_summary": {
            "equity_to_assets": fund_eq_a,
            "leverage_ratio": fund_lev,
            "liquidity_ratio": fund_liq,
            "log_assets": fund_las,
            "observed_mask": before_fund_mask,
            "staleness_days": fund_stale,
            "filing_qoq_delta": fund_qoq,
        },
        "real_news_sig": news_sig_p,
    }


def _export_verified_raster_sample(
    panel: dict[str, Any],
    out_npz_path: Path,
    *,
    n_samples: int = 64,
) -> dict[str, Any]:
    """Export a compact verified `[S, 32, 15]` FP32 + 1-bit packed Jiang-Kelly-Xiu chart sample."""
    o_p, h_p, l_p, c_p, v_p = (
        panel["open"],
        panel["high"],
        panel["low"],
        panel["close"],
        panel["volume"],
    )
    t_len, n_a = c_p.shape
    patches_f32: list[np.ndarray] = []
    patches_1bit: list[np.ndarray] = []
    meta_t: list[int] = []
    meta_n: list[int] = []

    t_cand = np.linspace(
        max(0, min(65, t_len - 1)), t_len - 1, min(16, max(1, t_len)), dtype=np.int64
    )
    n_cand = np.linspace(0, max(0, n_a - 1), min(8, max(1, n_a)), dtype=np.int64)
    for ti in t_cand:
        for ni in n_cand:
            if len(patches_f32) >= n_samples:
                break
            if not (np.isfinite(c_p[ti, ni]) and c_p[ti, ni] > 0.0):
                continue
            lo = max(0, int(ti) - 19)
            sl = slice(lo, int(ti) + 1)
            p_f32 = render_candlestick_raster_patch(
                o_p[sl, ni],
                h_p[sl, ni],
                l_p[sl, ni],
                c_p[sl, ni],
                v_p[sl, ni],
                height=32,
                width=15,
                pack_1bit=False,
            )
            p_1b = render_candlestick_raster_patch(
                o_p[sl, ni],
                h_p[sl, ni],
                l_p[sl, ni],
                c_p[sl, ni],
                v_p[sl, ni],
                height=32,
                width=15,
                pack_1bit=True,
            )
            patches_f32.append(p_f32)
            patches_1bit.append(p_1b)
            meta_t.append(int(ti))
            meta_n.append(int(ni))
        if len(patches_f32) >= n_samples:
            break

    arr_f32 = (
        np.stack(patches_f32, axis=0).astype(np.float32)
        if patches_f32
        else np.zeros((0, 32, 15), dtype=np.float32)
    )
    arr_1b = (
        np.stack(patches_1bit, axis=0).astype(np.uint8)
        if patches_1bit
        else np.zeros((0, 60), dtype=np.uint8)
    )
    np.savez_compressed(
        out_npz_path,
        patches_fp32=arr_f32,
        patches_1bit_packed=arr_1b,
        session_indices=np.asarray(meta_t, dtype=np.int32),
        asset_indices=np.asarray(meta_n, dtype=np.int32),
    )
    return {
        "file": out_npz_path.name,
        "n_patches": int(arr_f32.shape[0]),
        "patch_shape_fp32": [32, 15],
        "packed_1bit_bytes_per_patch": int(arr_1b.shape[-1]) if arr_1b.ndim == 2 else 60,
        "all_finite": bool(np.isfinite(arr_f32).all()),
        "nonzero_pixel_mean_frac": round(float((arr_f32 > 0.0).mean()), 4) if arr_f32.size else 0.0,
    }


def _build_synthetic_bundle_v9(
    market: Literal["US", "CN"],
    n_sessions: int = 760,
    n_assets: int = 28,
    seed: int = 909,
) -> tuple[dict[str, Any], dict[str, HarvestedSeries], dict[str, dict[str, np.ndarray] | None]]:
    """Deterministic pre-2024 synthetic panel + Wave-9 PIT & Daily caches for offline CI."""
    rng = np.random.default_rng(seed if market == "US" else seed + 137)
    end_d = datetime.date(2023, 12, 29)
    dates_d: list[datetime.date] = []
    cur = end_d
    while len(dates_d) < n_sessions:
        if cur.weekday() < 5:
            dates_d.append(cur)
        cur -= datetime.timedelta(days=1)
    dates_d.reverse()
    session_dates = [d.isoformat() for d in dates_d]
    epochs = np.asarray([(d - _EPOCH_ORIGIN).days for d in dates_d], dtype=np.int32)
    tickers = [
        f"SYN{j:03d}" if market == "US" else f"60{j:04d}.SS" for j in range(n_assets)
    ]

    r_on = rng.normal(0.0, 0.006, size=(n_sessions, n_assets))
    r_id = rng.normal(0.0002, 0.011, size=(n_sessions, n_assets))
    log_o = np.zeros((n_sessions, n_assets), dtype=np.float64)
    log_c = np.zeros((n_sessions, n_assets), dtype=np.float64)
    log_o[0] = np.log(50.0) + rng.normal(0.0, 0.25, size=(n_assets,))
    log_c[0] = log_o[0] + r_id[0]
    for t in range(1, n_sessions):
        log_o[t] = log_c[t - 1] + r_on[t]
        log_c[t] = log_o[t] + r_id[t]

    open_p = np.exp(log_o).astype(np.float32)
    close_p = np.exp(log_c).astype(np.float32)
    high_p = (
        np.maximum(open_p, close_p)
        * (1.0 + np.abs(rng.normal(0.008, 0.004, size=(n_sessions, n_assets))))
    ).astype(np.float32)
    low_p = (
        np.minimum(open_p, close_p)
        * np.maximum(0.5, 1.0 - np.abs(rng.normal(0.008, 0.004, size=(n_sessions, n_assets))))
    ).astype(np.float32)
    vol_p = np.exp(rng.normal(13.0, 0.6, size=(n_sessions, n_assets))).astype(np.float32)
    tot_ret = np.diff(log_c, axis=0, prepend=log_c[:1])
    target_p = np.roll(tot_ret, -1, axis=0).astype(np.float32)
    target_p[-1, :] = np.nan

    before_charts = np.zeros((n_sessions, n_assets), dtype=bool)
    before_charts[64:, :] = True
    before_fund = np.zeros((n_sessions, n_assets), dtype=bool)
    before_fund[n_sessions // 2 :, : n_assets // 2] = True
    before_news = rng.random((n_sessions, n_assets)) < 0.08
    before_news[: n_sessions // 2, :] = False

    f_eq = np.where(before_fund, rng.uniform(0.25, 0.70, size=(n_sessions, n_assets)), np.nan)
    f_lev = np.where(before_fund, 1.0 - np.nan_to_num(f_eq, nan=0.4), np.nan)
    f_liq = np.where(before_fund, rng.uniform(0.5, 2.0, size=(n_sessions, n_assets)), np.nan)
    f_las = np.where(before_fund, rng.uniform(18.0, 24.0, size=(n_sessions, n_assets)), np.nan)
    f_stale = np.where(before_fund, rng.uniform(1.0, 90.0, size=(n_sessions, n_assets)), -1.0)
    f_qoq = np.where(before_fund, rng.normal(0.0, 0.05, size=(n_sessions, n_assets)), 0.0)
    news_sig = np.where(before_news, rng.normal(0.0, 1.0, size=(n_sessions, n_assets)), 0.0)

    panel = {
        "session_dates": session_dates,
        "tickers": tickers,
        "open": open_p,
        "high": high_p,
        "low": low_p,
        "close": close_p,
        "volume": vol_p,
        "target": target_p,
        "before_charts_mask": before_charts,
        "before_fund_mask": before_fund,
        "before_news_mask": before_news,
        "before_macro_obs_frac": np.full(
            (n_sessions,), 0.72 if market == "US" else 0.79, dtype=np.float32
        ),
        "existing_fund_summary": {
            "equity_to_assets": f_eq.astype(np.float32),
            "leverage_ratio": f_lev.astype(np.float32),
            "liquidity_ratio": f_liq.astype(np.float32),
            "log_assets": f_las.astype(np.float32),
            "observed_mask": before_fund,
            "staleness_days": f_stale.astype(np.float32),
            "filing_qoq_delta": f_qoq.astype(np.float32),
        },
        "real_news_sig": news_sig.astype(np.float32),
    }

    # Include 260-weekday pre-calendar warmup in harvested series too!
    warm_start = dates_d[0] - datetime.timedelta(days=400)
    all_d: list[datetime.date] = []
    cd = warm_start
    while cd <= dates_d[-1]:
        if cd.weekday() < 5:
            all_d.append(cd)
        cd += datetime.timedelta(days=1)
    all_ep = np.asarray([(d - _EPOCH_ORIGIN).days for d in all_d], dtype=np.int32)
    n_all = len(all_ep)

    def _hs(
        key: str,
        vals: np.ndarray,
        *,
        freq: Literal["daily", "weekly", "monthly"] = "daily",
        tz: Literal["US", "ASIA", "EUROPE", "GLOBAL_DAILY_NEWS", "GLOBAL_MONTHLY"] = "US",
        lag: int = 0,
        step: int = 1,
    ) -> HarvestedSeries:
        return HarvestedSeries(
            key=key,
            source_id=f"syn_{key}",
            source_url=f"https://example.invalid/{key}",
            provider="synthetic",
            frequency=freq,
            timezone_region=tz,
            pit_lag_days=lag,
            obs_epochs=all_ep[::step],
            values=np.asarray(vals[::step], dtype=np.float64),
            raw_sha256="0" * 64,
            pre2024_sealed_sha256="1" * 64,
            downloaded_utc="2023-12-31T00:00:00+00:00",
            n_sealed_2024_dropped=0,
            from_cache=True,
        )

    def _ou(mean: float, phi: float, sigma: float) -> np.ndarray:
        x = np.zeros(n_all, dtype=np.float64)
        x[0] = mean
        for t_i in range(1, n_all):
            x[t_i] = phi * x[t_i - 1] + (1.0 - phi) * mean + rng.normal(0.0, sigma)
        return x

    vix = np.exp(_ou(np.log(18.0), 0.94, 0.05))
    harvested = {
        "cboe_vix": _hs("cboe_vix", vix),
        "cboe_vix3m": _hs("cboe_vix3m", vix * (1.05 + 0.04 * rng.standard_normal(n_all))),
        "cboe_skew": _hs("cboe_skew", 125.0 + 6.0 * rng.standard_normal(n_all)),
        "cboe_vvix": _hs("cboe_vvix", 90.0 + 10.0 * rng.standard_normal(n_all)),
        "cboe_rvx": _hs("cboe_rvx", vix * (1.15 + 0.05 * rng.standard_normal(n_all))),
        "cboe_vxfxi": _hs("cboe_vxfxi", vix * (1.25 + 0.06 * rng.standard_normal(n_all))),
        "cboe_equity_pc": _hs("cboe_equity_pc", 0.65 + 0.12 * rng.standard_normal(n_all)),
        "fred_baa10y": _hs("fred_baa10y", _ou(2.2, 0.95, 0.04)),
        "fred_aaa10y": _hs("fred_aaa10y", _ou(1.1, 0.95, 0.03)),
        "fred_t10y2y": _hs("fred_t10y2y", _ou(0.5, 0.95, 0.03)),
        "fred_dgs10": _hs("fred_dgs10", _ou(3.0, 0.95, 0.04)),
        "fred_t10yie": _hs("fred_t10yie", _ou(2.1, 0.94, 0.03)),
        "fred_t5yifr": _hs("fred_t5yifr", _ou(2.2, 0.94, 0.03)),
        "fred_term_prem_10y": _hs("fred_term_prem_10y", _ou(0.4, 0.95, 0.04)),
        "fred_tedrate": _hs("fred_tedrate", 0.35 + np.abs(rng.normal(0.0, 0.1, size=n_all))),
        "fred_rrp": _hs("fred_rrp", 50.0 + np.abs(rng.normal(0.0, 20.0, size=n_all))),
        "fred_mortgage30us": _hs(
            "fred_mortgage30us",
            4.5 + 0.35 * rng.standard_normal(n_all),
            freq="weekly",
            lag=7,
            step=5,
        ),
        "fred_walcl": _hs(
            "fred_walcl",
            4e6 + np.cumsum(rng.normal(1e4, 5e4, size=n_all)),
            freq="weekly",
            lag=7,
            step=5,
        ),
        "fred_nfci": _hs(
            "fred_nfci", rng.normal(0.0, 0.3, size=n_all), freq="weekly", lag=7, step=5
        ),
        "fred_core_cpi": _hs(
            "fred_core_cpi",
            250.0 + 3.0 * rng.standard_normal(n_all),
            freq="monthly",
            tz="GLOBAL_MONTHLY",
            lag=35,
            step=21,
        ),
        "fred_indpro": _hs(
            "fred_indpro",
            100.0 + 2.5 * rng.standard_normal(n_all),
            freq="monthly",
            tz="GLOBAL_MONTHLY",
            lag=35,
            step=21,
        ),
        "fred_unrate": _hs(
            "fred_unrate",
            5.0 + 0.5 * rng.standard_normal(n_all),
            freq="monthly",
            tz="GLOBAL_MONTHLY",
            lag=35,
            step=21,
        ),
        "fred_cn_cpi": _hs(
            "fred_cn_cpi",
            102.0 + 1.5 * rng.standard_normal(n_all),
            freq="monthly",
            tz="GLOBAL_MONTHLY",
            lag=35,
            step=21,
        ),
        "fred_cn_rate3m": _hs(
            "fred_cn_rate3m",
            3.0 + 0.4 * rng.standard_normal(n_all),
            freq="monthly",
            tz="GLOBAL_MONTHLY",
            lag=35,
            step=21,
        ),
        "emv_overall": _hs(
            "emv_overall",
            20.0 + 5.0 * rng.standard_normal(n_all),
            freq="monthly",
            tz="GLOBAL_MONTHLY",
            lag=35,
            step=21,
        ),
        "gprc_usa": _hs(
            "gprc_usa",
            100.0 + 15.0 * rng.standard_normal(n_all),
            freq="monthly",
            tz="GLOBAL_MONTHLY",
            lag=35,
            step=21,
        ),
        "epu_cn_mainland": _hs(
            "epu_cn_mainland",
            150.0 + 30.0 * rng.standard_normal(n_all),
            freq="monthly",
            tz="GLOBAL_MONTHLY",
            lag=35,
            step=21,
        ),
        "gprc_chn": _hs(
            "gprc_chn",
            95.0 + 18.0 * rng.standard_normal(n_all),
            freq="monthly",
            tz="GLOBAL_MONTHLY",
            lag=35,
            step=21,
        ),
        "epu_global_ppp": _hs(
            "epu_global_ppp",
            140.0 + 25.0 * rng.standard_normal(n_all),
            freq="monthly",
            tz="GLOBAL_MONTHLY",
            lag=35,
            step=21,
        ),
        "fred_usepu_daily": _hs(
            "fred_usepu_daily",
            np.exp(4.5 + 0.3 * rng.standard_normal(n_all)),
            tz="GLOBAL_DAILY_NEWS",
            lag=1,
        ),
        "fred_wlemu_daily": _hs(
            "fred_wlemu_daily",
            np.exp(4.0 + 0.3 * rng.standard_normal(n_all)),
            tz="GLOBAL_DAILY_NEWS",
            lag=1,
        ),
        "gpr_daily": _hs(
            "gpr_daily",
            np.exp(4.6 + 0.25 * rng.standard_normal(n_all)),
            tz="GLOBAL_DAILY_NEWS",
            lag=1,
        ),
        "gpr_daily_act": _hs(
            "gpr_daily_act",
            np.exp(4.5 + 0.25 * rng.standard_normal(n_all)),
            tz="GLOBAL_DAILY_NEWS",
            lag=1,
        ),
        "gpr_daily_threat": _hs(
            "gpr_daily_threat",
            np.exp(4.6 + 0.25 * rng.standard_normal(n_all)),
            tz="GLOBAL_DAILY_NEWS",
            lag=1,
        ),
        "kf_us_mkt_rf": _hs("kf_us_mkt_rf", rng.normal(0.0004, 0.01, size=n_all)),
        "kf_us_smb": _hs("kf_us_smb", rng.normal(0.0, 0.006, size=n_all)),
        "kf_us_hml": _hs("kf_us_hml", rng.normal(0.0, 0.006, size=n_all)),
        "kf_us_rmw": _hs("kf_us_rmw", rng.normal(0.0, 0.005, size=n_all)),
        "kf_us_cma": _hs("kf_us_cma", rng.normal(0.0, 0.005, size=n_all)),
        "kf_us_mom": _hs("kf_us_mom", rng.normal(0.0, 0.008, size=n_all)),
        "kf_beme_hi10": _hs("kf_beme_hi10", rng.normal(0.0005, 0.011, size=n_all)),
        "kf_beme_lo10": _hs("kf_beme_lo10", rng.normal(0.0003, 0.011, size=n_all)),
        "kf_ap_mkt_rf": _hs("kf_ap_mkt_rf", rng.normal(0.0003, 0.01, size=n_all), tz="ASIA"),
        "kf_ap_smb": _hs("kf_ap_smb", rng.normal(0.0, 0.006, size=n_all), tz="ASIA"),
        "kf_ap_hml": _hs("kf_ap_hml", rng.normal(0.0, 0.006, size=n_all), tz="ASIA"),
        "kf_ap_rmw": _hs("kf_ap_rmw", rng.normal(0.0, 0.005, size=n_all), tz="ASIA"),
        "kf_ap_cma": _hs("kf_ap_cma", rng.normal(0.0, 0.005, size=n_all), tz="ASIA"),
        "kf_ap_mom": _hs("kf_ap_mom", rng.normal(0.0, 0.008, size=n_all), tz="ASIA"),
        "yf_gold": _hs(
            "yf_gold", 1800.0 * np.exp(np.cumsum(rng.normal(0.0, 0.008, size=n_all)))
        ),
        "yf_copper": _hs(
            "yf_copper", 3.5 * np.exp(np.cumsum(rng.normal(0.0, 0.012, size=n_all)))
        ),
        "fred_wti": _hs(
            "fred_wti", 70.0 * np.exp(np.cumsum(rng.normal(0.0, 0.018, size=n_all)))
        ),
        "fred_dexchus": _hs(
            "fred_dexchus", 6.8 * np.exp(np.cumsum(rng.normal(0.0, 0.003, size=n_all)))
        ),
        "yf_spy": _hs("yf_spy", 400.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, size=n_all)))),
        "yf_hyg": _hs("yf_hyg", 80.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.006, size=n_all)))),
        "yf_lqd": _hs("yf_lqd", 110.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.005, size=n_all)))),
        "yf_tlt": _hs("yf_tlt", 120.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.008, size=n_all)))),
        "yf_qqq": _hs("yf_qqq", 350.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.012, size=n_all)))),
        "yf_iwm": _hs("yf_iwm", 190.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.013, size=n_all)))),
        "yf_sse": _hs(
            "yf_sse", 3100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.011, size=n_all))), tz="ASIA"
        ),
        "yf_szse": _hs(
            "yf_szse",
            10500.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.013, size=n_all))),
            tz="ASIA",
        ),
        "yf_hsi": _hs(
            "yf_hsi",
            20000.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.012, size=n_all))),
            tz="ASIA",
        ),
        "yf_hsce": _hs(
            "yf_hsce",
            7000.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.014, size=n_all))),
            tz="ASIA",
        ),
        "oecd_cli_us": _hs(
            "oecd_cli_us",
            100.0 + np.cumsum(rng.normal(0.0, 0.2, size=n_all)),
            freq="monthly",
            tz="GLOBAL_MONTHLY",
            lag=35,
            step=21,
        ),
        "oecd_cli_cn": _hs(
            "oecd_cli_cn",
            100.0 + np.cumsum(rng.normal(0.0, 0.25, size=n_all)),
            freq="monthly",
            tz="GLOBAL_MONTHLY",
            lag=35,
            step=21,
        ),
        "bis_cbpol_us": _hs(
            "bis_cbpol_us",
            2.5 + np.cumsum(rng.normal(0.0, 0.1, size=n_all)),
            freq="monthly",
            tz="GLOBAL_MONTHLY",
            lag=35,
            step=21,
        ),
        "bis_cbpol_cn": _hs(
            "bis_cbpol_cn",
            4.0 + np.cumsum(rng.normal(0.0, 0.08, size=n_all)),
            freq="monthly",
            tz="GLOBAL_MONTHLY",
            lag=35,
            step=21,
        ),
        "bis_eer_us": _hs(
            "bis_eer_us",
            100.0 + 3.0 * rng.standard_normal(n_all),
            freq="monthly",
            tz="GLOBAL_MONTHLY",
            lag=35,
            step=21,
        ),
        "bis_eer_cn": _hs(
            "bis_eer_cn",
            95.0 + 3.0 * rng.standard_normal(n_all),
            freq="monthly",
            tz="GLOBAL_MONTHLY",
            lag=35,
            step=21,
        ),
        "bis_credit_gap_us": _hs(
            "bis_credit_gap_us",
            rng.normal(0.0, 3.0, size=n_all),
            freq="monthly",
            tz="GLOBAL_MONTHLY",
            lag=65,
            step=63,
        ),
        "bis_credit_gap_cn": _hs(
            "bis_credit_gap_cn",
            rng.normal(2.0, 4.0, size=n_all),
            freq="monthly",
            tz="GLOBAL_MONTHLY",
            lag=65,
            step=63,
        ),
        "fred_cn_m2": _hs(
            "fred_cn_m2",
            1e14 * np.exp(np.linspace(0, 0.2, n_all)),
            freq="monthly",
            tz="GLOBAL_MONTHLY",
            lag=35,
            step=21,
        ),
    }
    for ind_k in (
        "kf_ind_nodur",
        "kf_ind_durbl",
        "kf_ind_manuf",
        "kf_ind_enrgy",
        "kf_ind_chems",
        "kf_ind_buseq",
        "kf_ind_telcm",
        "kf_ind_utils",
        "kf_ind_shops",
        "kf_ind_hlth",
        "kf_ind_money",
        "kf_ind_other",
    ):
        harvested[ind_k] = _hs(ind_k, rng.normal(0.0003, 0.012, size=n_all))
    for k in range(6):
        harvested[f"kf_ind49_g{k}"] = _hs(
            f"kf_ind49_g{k}", rng.normal(0.0003, 0.012, size=n_all)
        )

    # Synthetic Wave-9 PIT + Daily caches (stationary, strictly pre-2024, orthogonal!)
    v9_caches: dict[str, dict[str, np.ndarray] | None] = {}
    if market == "US":
        # Synthetic XBRL (second half) + Pre-XBRL (first half) + Daily v9 + News/Events
        xb_f = np.zeros((n_sessions, n_assets, 10), dtype=np.float32)
        xb_cm = np.zeros((n_sessions, n_assets), dtype=np.uint16)
        xb_obs = np.zeros((n_sessions, n_assets), dtype=np.uint8)
        xb_st = np.full((n_sessions, n_assets), -1.0, dtype=np.float32)
        xb_fd = np.zeros((n_sessions, n_assets), dtype=np.uint8)
        pre_f = np.zeros((n_sessions, n_assets, 10), dtype=np.float32)
        pre_cm = np.zeros((n_sessions, n_assets), dtype=np.uint16)
        pre_obs = np.zeros((n_sessions, n_assets), dtype=np.uint8)
        pre_st = np.full((n_sessions, n_assets), -1.0, dtype=np.float32)
        pre_fd = np.zeros((n_sessions, n_assets), dtype=np.uint8)
        for j in range(int(0.8 * n_assets)):
            a0 = float(rng.uniform(1e9, 2e10))
            for t in range(20, n_sessions):
                is_f = (t - 20) % 63 == 0
                age = float((t - 20) % 63) * 1.4
                if is_f:
                    a0 *= float(rng.uniform(0.96, 1.05))
                eq0 = a0 * float(rng.uniform(0.30, 0.65))
                vals = np.array(
                    [
                        a0,
                        a0 - eq0,
                        eq0,
                        a0 * 0.25,
                        a0 * 0.15,
                        a0 * 0.12,
                        a0 * 0.5,
                        a0 * 0.04,
                        a0 * 0.06,
                        1e8,
                    ],
                    dtype=np.float32,
                )
                if t < n_sessions // 2:
                    pre_f[t, j] = vals
                    pre_cm[t, j] = np.uint16(0x3FF)
                    pre_obs[t, j] = 1
                    pre_st[t, j] = age
                    if is_f:
                        pre_fd[t, j] = 1
                else:
                    xb_f[t, j] = vals
                    xb_cm[t, j] = np.uint16(0x3FF)
                    xb_obs[t, j] = 1
                    xb_st[t, j] = age
                    if is_f:
                        xb_fd[t, j] = 1

        v9_caches["us_xbrl"] = {
            "fundamentals": xb_f,
            "concept_mask": xb_cm,
            "observed_mask": xb_obs,
            "staleness_days": xb_st,
            "filing_day_mask": xb_fd,
            "session_epochs": epochs,
        }
        v9_caches["us_prexbrl"] = {
            "fundamentals": pre_f,
            "concept_mask": pre_cm,
            "real_prexbrl_fund_mask": pre_obs,
            "staleness_days": pre_st,
            "filing_day_mask": pre_fd,
            "mda_10k_features": rng.normal(0.0, 0.4, size=(n_sessions, n_assets, 4)).astype(
                np.float32
            ),
            "mda_observed_mask": pre_obs,
            "session_epochs": epochs,
        }
        fn_m = (rng.random((n_sessions, n_assets)) < 0.15).astype(np.uint8)
        fn_f = np.zeros((n_sessions, n_assets, 4), dtype=np.float32)
        fn_f[:, :, 0] = np.where(fn_m > 0, rng.integers(1, 5, size=(n_sessions, n_assets)), 0.0)
        fn_f[:, :, 1] = np.where(fn_m > 0, rng.normal(0.0, 0.8, size=(n_sessions, n_assets)), 0.0)
        fn_f[:, :, 2] = np.where(fn_m > 0, rng.uniform(0.0, 0.4, size=(n_sessions, n_assets)), 0.0)
        v9_caches["us_fnspid"] = {
            "news_features": fn_f,
            "observed_mask": fn_m,
            "session_epochs": epochs,
        }
        se_m = (rng.random((n_sessions, n_assets)) < 0.08).astype(np.uint8)
        se_f = np.where(
            se_m[:, :, None] > 0, rng.uniform(0.0, 1.5, size=(n_sessions, n_assets, 6)), 0.0
        ).astype(np.float32)
        v9_caches["us_sec_events"] = {
            "events": se_f,
            "observed_mask": se_m,
            "session_epochs": epochs,
        }
        be_m = (rng.random((n_sessions, n_assets)) < 0.06).astype(np.uint8)
        be_f = np.where(
            be_m[:, :, None] > 0, rng.normal(0.0, 0.6, size=(n_sessions, n_assets, 6)), 0.0
        ).astype(np.float32)
        v9_caches["us_bloomberg_ecall_8k"] = {
            "features": be_f,
            "detail_features": np.where(
                be_m[:, :, None] > 0, rng.normal(0.0, 0.5, size=(n_sessions, n_assets, 4)), 0.0
            ).astype(np.float32),
            "observed_mask": be_m,
            "session_epochs": epochs,
        }
        v9_caches["us_long_macro"] = None
        # Synthetic US Daily v9
        d9_reg_names = np.asarray(
            [
                "us_d9_mac_kf_st_rev_z63",
                "us_d9_mac_kf_lt_rev_z63",
                "us_d9_mac_curve_3m10y_chg21_z63",
                "us_d9_mac_finra_mkt_short_ratio_z63",
            ],
            dtype="U48",
        )
        d9_ass_names = np.asarray(
            [
                "us_d9_finra_short_vol_ratio_cs",
                "us_d9_finra_short_ratio_chg5_cs",
                "us_d9_micro_gap_fill_ratio_cs",
                "us_d9_micro_dollar_vol_shock_cs",
            ],
            dtype="U48",
        )
        v9_caches["us_daily"] = {
            "regime_features": rng.normal(0.0, 1.0, size=(n_sessions, len(d9_reg_names))).astype(
                np.float32
            ),
            "regime_feature_names": d9_reg_names,
            "asset_features": rng.normal(
                0.0, 1.0, size=(n_sessions, n_assets, len(d9_ass_names))
            ).astype(np.float32),
            "asset_feature_names": d9_ass_names,
            "session_epochs": epochs,
        }
    else:
        em_obs = np.ones((n_sessions, n_assets), dtype=np.uint8)
        em_obs[:10, :] = 0
        em_f = np.zeros((n_sessions, n_assets, 10), dtype=np.float32)
        em_st = np.full((n_sessions, n_assets), -1.0, dtype=np.float32)
        em_fd = np.zeros((n_sessions, n_assets), dtype=np.uint8)
        for j in range(n_assets):
            for t in range(10, n_sessions):
                is_f = (t - 10) % 63 == 0
                em_st[t, j] = float((t - 10) % 63) * 1.4
                if is_f:
                    em_fd[t, j] = 1
                em_f[t, j] = np.array(
                    [
                        0.45 + 0.05 * np.sin(j + t / 50.0),
                        0.55 - 0.05 * np.sin(j + t / 50.0),
                        0.15 + 0.03 * np.cos(j + t / 40.0),
                        3.045,  # intentional constant saturation bug test!
                        21.0 + 0.2 * (j % 5),
                        0.12 + 0.03 * rng.standard_normal(),
                        0.10 + 0.02 * rng.standard_normal(),
                        0.08 + 0.02 * rng.standard_normal(),
                        0.1 * rng.standard_normal(),
                        1.0 if is_f else 0.0,
                    ],
                    dtype=np.float32,
                )
        v9_caches["cn_eastmoney_fund"] = {
            "features": em_f,
            "real_fund_mask": em_obs,
            "staleness_days": em_st,
            "is_filing_day": em_fd,
            "session_epochs": epochs,
        }
        ce_m = (rng.random((n_sessions, n_assets)) < 0.14).astype(np.uint8)
        ce_f = np.where(
            ce_m[:, :, None] > 0, rng.normal(0.0, 0.7, size=(n_sessions, n_assets, 6)), 0.0
        ).astype(np.float32)
        v9_caches["cn_eastmoney_events"] = {
            "features": ce_f,
            "real_event_day_mask": ce_m,
            "real_event_active_mask": ce_m,
            "session_epochs": epochs,
        }
        v9_caches["cn_long_macro"] = None
        v9_caches["cn_cgb_raw"] = {
            "cgb_10y__ep": all_ep,
            "cgb_10y__val": 3.2 + np.cumsum(rng.normal(0.0, 0.015, size=n_all)),
            "cgb_2y__ep": all_ep,
            "cgb_2y__val": 2.4 + np.cumsum(rng.normal(0.0, 0.015, size=n_all)),
            "shibor_on__ep": all_ep,
            "shibor_on__val": 2.1 + np.abs(rng.normal(0.0, 0.25, size=n_all)),
        }
        d9_reg_names = np.asarray(
            [
                "cn_d9_mac_cgb_slope_10y2y_chg21_z63",
                "cn_d9_mac_shibor_on_squeeze_z63",
                "cn_d9_mac_northbound_flow_z63",
            ],
            dtype="U48",
        )
        d9_ass_names = np.asarray(
            [
                "cn_d9_rzrq_margin_chg5_cs",
                "cn_d9_blocktrade_disc_cs",
                "cn_d9_micro_limit_proximity_cs",
            ],
            dtype="U48",
        )
        v9_caches["cn_daily"] = {
            "regime_features": rng.normal(0.0, 1.0, size=(n_sessions, len(d9_reg_names))).astype(
                np.float32
            ),
            "regime_feature_names": d9_reg_names,
            "asset_features": rng.normal(
                0.0, 1.0, size=(n_sessions, n_assets, len(d9_ass_names))
            ).astype(np.float32),
            "asset_feature_names": d9_ass_names,
            "session_epochs": epochs,
        }
    return panel, harvested, v9_caches


def _slice_npz_dict(
    npz_d: Mapping[str, np.ndarray] | None,
    sl_t: slice,
    sl_n: slice | None,
    t_orig: int,
    n_orig: int,
) -> dict[str, np.ndarray] | None:
    """Slice panel-aligned arrays in an NPZ dict to `[sl_t]` / `[sl_t, sl_n]` cleanly."""
    if npz_d is None:
        return None
    out: dict[str, np.ndarray] = {}
    for k, v in npz_d.items():
        arr = np.asarray(v)
        if arr.ndim == 3 and arr.shape[0] == t_orig and arr.shape[1] == n_orig and sl_n is not None:
            out[k] = np.ascontiguousarray(arr[sl_t, sl_n])
        elif (
            arr.ndim == 2
            and arr.shape[0] == t_orig
            and arr.shape[1] == n_orig
            and sl_n is not None
        ):
            out[k] = np.ascontiguousarray(arr[sl_t, sl_n])
        elif arr.ndim == 2 and arr.shape[0] == t_orig:
            out[k] = np.ascontiguousarray(arr[sl_t])
        elif arr.ndim == 1 and arr.shape[0] == t_orig:
            out[k] = np.ascontiguousarray(arr[sl_t])
        elif arr.ndim == 1 and arr.shape[0] == n_orig and sl_n is not None:
            out[k] = np.ascontiguousarray(arr[sl_n])
        else:
            out[k] = arr.copy()
    return out


def _mutate_npz_future(
    npz_d: Mapping[str, np.ndarray] | None,
    t_cut: int,
    cut_epoch: int,
    t_win: int,
) -> dict[str, np.ndarray] | None:
    """Corrupt ONLY strictly future entries (`> t_cut` or `ep > cut_epoch`) for causality proof."""
    if npz_d is None:
        return None
    out: dict[str, np.ndarray] = {}
    for k, v in npz_d.items():
        arr = np.asarray(v).copy()
        if k.endswith("__val") and f"{k[:-5]}__ep" in npz_d:
            eps = np.asarray(npz_d[f"{k[:-5]}__ep"], dtype=np.int64)
            aft = eps > cut_epoch
            if aft.any() and np.issubdtype(arr.dtype, np.floating):
                arr[aft] = arr[aft] * 3.1 + 17.0
        elif arr.ndim >= 2 and arr.shape[0] == t_win and np.issubdtype(arr.dtype, np.floating):
            arr[t_cut + 1 :] = np.where(
                np.isfinite(arr[t_cut + 1 :]), arr[t_cut + 1 :] * 2.7 + 1.3, 4.2
            )
        elif arr.ndim >= 2 and arr.shape[0] == t_win and arr.dtype == np.uint8:
            arr[t_cut + 1 :] = 1
        out[k] = arr
    return out


def _run_v9_causality_and_online_probes(
    *,
    panel: dict[str, Any],
    harvested: Mapping[str, HarvestedSeries],
    v9_caches: Mapping[str, dict[str, np.ndarray] | None],
    market: Literal["US", "CN"],
) -> dict[str, Any]:
    """Verify bit-exact `0.0` causality & `0.0` online==batch across ALL 5 modalities + daily_v9."""
    t_tot, n_tot = panel["close"].shape
    t_win = min(t_tot, 180)
    n_win = min(n_tot, 48)
    sl_t = slice(t_tot - t_win, t_tot)
    sl_n = slice(0, n_win)

    dates_w = list(panel["session_dates"][sl_t])
    epochs_w = np.asarray([_iso_to_epoch_day(d) for d in dates_w], dtype=np.int32)
    o_w = np.ascontiguousarray(panel["open"][sl_t, sl_n], dtype=np.float32)
    h_w = np.ascontiguousarray(panel["high"][sl_t, sl_n], dtype=np.float32)
    l_w = np.ascontiguousarray(panel["low"][sl_t, sl_n], dtype=np.float32)
    c_w = np.ascontiguousarray(panel["close"][sl_t, sl_n], dtype=np.float32)
    v_w = np.ascontiguousarray(panel["volume"][sl_t, sl_n], dtype=np.float32)
    rn_w = np.ascontiguousarray(panel["real_news_sig"][sl_t, sl_n], dtype=np.float32)
    rnm_w = np.ascontiguousarray(panel["before_news_mask"][sl_t, sl_n], dtype=bool)
    ex_f_w = {
        k: np.ascontiguousarray(v[sl_t, sl_n]) for k, v in panel["existing_fund_summary"].items()
    }
    caches_w = {
        k: _slice_npz_dict(v, sl_t, sl_n, t_tot, n_tot) for k, v in v9_caches.items()
    }

    t_cut = max(40, t_win // 2)
    cut_epoch = int(epochs_w[t_cut])

    def _compute_all(
        d_list: list[str],
        ep_arr: np.ndarray,
        oo: np.ndarray,
        hh: np.ndarray,
        ll: np.ndarray,
        cc: np.ndarray,
        vv: np.ndarray,
        rns: np.ndarray,
        rnm: np.ndarray,
        exf: Mapping[str, np.ndarray],
        harv: Mapping[str, HarvestedSeries],
        cch: Mapping[str, dict[str, np.ndarray] | None],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        act = np.isfinite(cc) & (cc > 0.0)
        reg, sh, _ = build_macro_v9_regime_features(
            harv,
            d_list,
            market=market,
            us_long_macro_npz=cch.get("us_long_macro"),
            cn_long_macro_npz=cch.get("cn_long_macro"),
            cn_cgb_shibor_npz=cch.get("cn_cgb_raw") or cch.get("cn_daily"),
        )
        ch, _ = build_multiscale_candlestick_charts_v9(oo, hh, ll, cc, vv, asset_chunk_size=32)
        if market == "US":
            merged_f = merge_us_pit_fundamentals_v9(
                active=act,
                xbrl_npz=cch.get("us_xbrl"),
                prexbrl_npz=cch.get("us_prexbrl"),
                existing_fund_summary=exf,
            )
            fd_res = build_fundamentals_v9_features(
                close=cc,
                volume=vv,
                daily_shocks=sh,
                merged_pit=merged_f,
                beta_window=63,
                min_obs=21,
                asset_chunk_size=32,
            )
            nw_res = build_news_v9_features(
                open_p=oo,
                high_p=hh,
                low_p=ll,
                close_p=cc,
                volume_p=vv,
                session_epochs=ep_arr,
                market="US",
                daily_shocks=sh,
                real_news_sig=rns,
                real_news_mask=rnm,
                us_fnspid_npz=cch.get("us_fnspid"),
                us_bloomberg_ecall_8k_npz=cch.get("us_bloomberg_ecall_8k"),
                us_sec_events_npz=cch.get("us_sec_events"),
                us_mda_npz=cch.get("us_prexbrl"),
                asset_chunk_size=32,
            )
            d9_r_dict, d9_a_dict = build_us_daily_v9_candidates(
                us_daily_npz=cch.get("us_daily"),
                us_long_macro_npz=cch.get("us_long_macro"),
                extra_pit_candidates=fd_res["extra_pit_candidates"],
                extra_event_candidates=nw_res["extra_event_candidates"],
                t_len=len(d_list),
                n_assets=cc.shape[1],
            )
        else:
            merged_f = merge_cn_pit_fundamentals_v9(
                active=act,
                eastmoney_fund_npz=cch.get("cn_eastmoney_fund"),
                existing_fund_summary=exf,
            )
            fd_res = build_fundamentals_v9_features(
                close=cc,
                volume=vv,
                daily_shocks=sh,
                merged_pit=merged_f,
                beta_window=63,
                min_obs=21,
                asset_chunk_size=32,
            )
            nw_res = build_news_v9_features(
                open_p=oo,
                high_p=hh,
                low_p=ll,
                close_p=cc,
                volume_p=vv,
                session_epochs=ep_arr,
                market="CN",
                daily_shocks=sh,
                real_news_sig=rns,
                real_news_mask=rnm,
                cn_events_npz=cch.get("cn_eastmoney_events"),
                asset_chunk_size=32,
            )
            d9_r_dict, d9_a_dict = build_cn_daily_v9_candidates(
                cn_daily_npz=cch.get("cn_daily"),
                cn_long_macro_npz=cch.get("cn_long_macro"),
                extra_pit_candidates=fd_res["extra_pit_candidates"],
                extra_event_candidates=nw_res["extra_event_candidates"],
                t_len=len(d_list),
                n_assets=cc.shape[1],
            )
        d9_r = (
            np.stack([d9_r_dict[k] for k in sorted(d9_r_dict)], axis=-1)
            if d9_r_dict
            else np.zeros((len(d_list), 0), dtype=np.float32)
        )
        d9_a = (
            np.stack([d9_a_dict[k] for k in sorted(d9_a_dict)], axis=-1)
            if d9_a_dict
            else np.zeros((len(d_list), cc.shape[1], 0), dtype=np.float32)
        )
        return reg, ch, fd_res["features"], nw_res["features"], d9_r, d9_a

    reg_b, ch_b, fd_b, nw_b, d9r_b, d9a_b = _compute_all(
        dates_w, epochs_w, o_w, h_w, l_w, c_w, v_w, rn_w, rnm_w, ex_f_w, harvested, caches_w
    )

    # 1. Future-mutation probe strictly > t_cut
    o_m, h_m, l_m, c_m, v_m = o_w.copy(), h_w.copy(), l_w.copy(), c_w.copy(), v_w.copy()
    o_m[t_cut + 1 :] = np.where(np.isfinite(o_m[t_cut + 1 :]), o_m[t_cut + 1 :] * 3.7, 999.0)
    h_m[t_cut + 1 :] = np.where(np.isfinite(h_m[t_cut + 1 :]), h_m[t_cut + 1 :] * 4.3, 1200.0)
    l_m[t_cut + 1 :] = np.where(np.isfinite(l_m[t_cut + 1 :]), l_m[t_cut + 1 :] * 0.3, 100.0)
    c_m[t_cut + 1 :] = np.where(np.isfinite(c_m[t_cut + 1 :]), c_m[t_cut + 1 :] * 3.9, 950.0)
    v_m[t_cut + 1 :] *= 13.7
    rn_m = rn_w.copy()
    rn_m[t_cut + 1 :] = 7.7
    ex_f_m = {k: v.copy() for k, v in ex_f_w.items()}
    for k in ("equity_to_assets", "leverage_ratio", "liquidity_ratio", "log_assets"):
        if k in ex_f_m:
            ex_f_m[k][t_cut + 1 :] = 1.9

    harv_m: dict[str, HarvestedSeries] = {}
    for k, hs in harvested.items():
        vm = hs.values.copy()
        aft = hs.obs_epochs > cut_epoch
        if aft.any():
            vm[aft] = vm[aft] * 2.9 + 19.0
        harv_m[k] = HarvestedSeries(
            key=hs.key,
            source_id=hs.source_id,
            source_url=hs.source_url,
            provider=hs.provider,
            frequency=hs.frequency,
            timezone_region=hs.timezone_region,
            pit_lag_days=hs.pit_lag_days,
            obs_epochs=hs.obs_epochs.copy(),
            values=vm,
            raw_sha256=hs.raw_sha256,
            pre2024_sealed_sha256=hs.pre2024_sealed_sha256,
            downloaded_utc=hs.downloaded_utc,
            n_sealed_2024_dropped=hs.n_sealed_2024_dropped,
            from_cache=hs.from_cache,
        )
    caches_m = {
        k: _mutate_npz_future(v, t_cut, cut_epoch, t_win) for k, v in caches_w.items()
    }

    reg_m, ch_m, fd_m, nw_m, d9r_m, d9a_m = _compute_all(
        dates_w, epochs_w, o_m, h_m, l_m, c_m, v_m, rn_m, rnm_w, ex_f_m, harv_m, caches_m
    )

    def _max_diff(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.max(np.abs(a - b))) if a.size and b.size else 0.0

    c_reg = _max_diff(reg_b[: t_cut + 1], reg_m[: t_cut + 1])
    c_ch = _max_diff(ch_b[: t_cut + 1], ch_m[: t_cut + 1])
    c_fd = _max_diff(fd_b[: t_cut + 1], fd_m[: t_cut + 1])
    c_nw = _max_diff(nw_b[: t_cut + 1], nw_m[: t_cut + 1])
    c_d9r = _max_diff(d9r_b[: t_cut + 1], d9r_m[: t_cut + 1])
    c_d9a = _max_diff(d9a_b[: t_cut + 1], d9a_m[: t_cut + 1])

    # 2. Online prefix == full batch equivalence (`[:t_cut + 1]`)
    ex_f_pre = {k: v[: t_cut + 1] for k, v in ex_f_w.items()}
    caches_pre = {
        k: _slice_npz_dict(v, slice(0, t_cut + 1), slice(0, n_win), t_win, n_win)
        for k, v in caches_w.items()
    }
    reg_p, ch_p, fd_p, nw_p, d9r_p, d9a_p = _compute_all(
        dates_w[: t_cut + 1],
        epochs_w[: t_cut + 1],
        o_w[: t_cut + 1],
        h_w[: t_cut + 1],
        l_w[: t_cut + 1],
        c_w[: t_cut + 1],
        v_w[: t_cut + 1],
        rn_w[: t_cut + 1],
        rnm_w[: t_cut + 1],
        ex_f_pre,
        harvested,
        caches_pre,
    )
    o_reg = _max_diff(reg_b[: t_cut + 1], reg_p)
    o_ch = _max_diff(ch_b[: t_cut + 1], ch_p)
    o_fd = _max_diff(fd_b[: t_cut + 1], fd_p)
    o_nw = _max_diff(nw_b[: t_cut + 1], nw_p)
    o_d9r = _max_diff(d9r_b[: t_cut + 1], d9r_p)
    o_d9a = _max_diff(d9a_b[: t_cut + 1], d9a_p)

    # 3. O(1)-memory streaming candlestick state parity
    st_chart = CausalCandlestickChartStateV9(n_assets=n_win, max_history=128, asset_chunk_size=32)
    n_stream = min(t_win, 100)
    stream_rows = np.stack(
        [st_chart.step(o_w[t], h_w[t], l_w[t], c_w[t], v_w[t]) for t in range(n_stream)], axis=0
    )
    o_ch_stream = _max_diff(ch_b[:n_stream], stream_rows)

    # 4. Raster patch causality probe
    r_base = render_candlestick_raster_patch(
        o_w[: t_cut + 1, 0],
        h_w[: t_cut + 1, 0],
        l_w[: t_cut + 1, 0],
        c_w[: t_cut + 1, 0],
        v_w[: t_cut + 1, 0],
    )
    r_mut = render_candlestick_raster_patch(
        o_m[: t_cut + 1, 0],
        h_m[: t_cut + 1, 0],
        l_m[: t_cut + 1, 0],
        c_m[: t_cut + 1, 0],
        v_m[: t_cut + 1, 0],
    )
    raster_diff = _max_diff(r_base, r_mut)

    causal_max = max(c_reg, c_ch, c_fd, c_nw, c_d9r, c_d9a, raster_diff)
    online_max = max(o_reg, o_ch, o_fd, o_nw, o_d9r, o_d9a, o_ch_stream)
    return {
        "probe_window": [int(t_win), int(n_win)],
        "t_cut": int(t_cut),
        "causality_macro_max_abs_diff": c_reg,
        "causality_charts_max_abs_diff": c_ch,
        "causality_fundamentals_max_abs_diff": c_fd,
        "causality_news_max_abs_diff": c_nw,
        "causality_daily_v9_regime_max_abs_diff": c_d9r,
        "causality_daily_v9_asset_max_abs_diff": c_d9a,
        "causality_raster_max_abs_diff": raster_diff,
        "causality_max_abs_diff": causal_max,
        "online_macro_max_abs_diff": o_reg,
        "online_charts_batch_prefix_diff": o_ch,
        "online_charts_o1_state_diff": o_ch_stream,
        "online_fundamentals_max_abs_diff": o_fd,
        "online_news_max_abs_diff": o_nw,
        "online_daily_v9_regime_max_abs_diff": o_d9r,
        "online_daily_v9_asset_max_abs_diff": o_d9a,
        "online_vs_batch_max_abs_diff": online_max,
        "bit_exact_causal": bool(causal_max == 0.0),
        "bit_exact_online_parity": bool(online_max == 0.0),
    }


def _load_v9_pit_caches_for_market(
    *,
    market: Literal["US", "CN"],
    v9_pit_cache_dir: Path | None,
    t_len: int,
    n_a: int,
    session_epochs: np.ndarray,
    tickers: Sequence[str],
) -> tuple[dict[str, dict[str, np.ndarray] | None], np.ndarray | None, dict[str, Any]]:
    """Load & verify all Wave-9A/9A-Early/9B/9C PIT + Daily caches for one FM-8 market."""
    caches: dict[str, dict[str, np.ndarray] | None] = {}
    op_issuer_mask: np.ndarray | None = None
    loaded_meta: dict[str, Any] = {}
    if v9_pit_cache_dir is None or not v9_pit_cache_dir.is_dir():
        return caches, op_issuer_mask, loaded_meta

    if market == "US":
        paths = {
            "us_xbrl": v9_pit_cache_dir / "US" / "us_sec_pit_fundamentals_v9.npz",
            "us_sec_events": v9_pit_cache_dir / "US" / "us_sec_events_2000_2023_v9.npz",
            "us_fnspid": v9_pit_cache_dir / "US" / "us_fnspid_news_2000_2023_v9.npz",
            "us_long_macro": v9_pit_cache_dir / "US" / "us_long_macro_pre2000_v9.npz",
            "us_prexbrl": (
                v9_pit_cache_dir / "US_EARLY" / "us_prexbrl_10k_fundamentals_2000_2009_v9.npz"
            ),
            "us_bloomberg_ecall_8k": (
                v9_pit_cache_dir / "US_EARLY" / "us_bloomberg_ecall_8k_2000_2023_v9.npz"
            ),
            "us_daily": v9_pit_cache_dir / "DAILY" / "us_daily_all_years_v9.npz",
        }
        for k, p in paths.items():
            d = _load_npz_readonly(p)
            _verify_npz_panel_alignment(
                d,
                name=k,
                t_len=t_len,
                n_a=n_a,
                session_epochs=session_epochs,
                tickers=tickers,
                require_tickers=(k != "us_long_macro"),
            )
            caches[k] = d
            loaded_meta[k] = {"loaded": d is not None, "file": p.name}

        meta_p = v9_pit_cache_dir / "US" / "us_sec_issuer_metadata_v9.json"
        if meta_p.is_file():
            meta_j = json.loads(meta_p.read_text(encoding="utf-8"))
            t_info = meta_j.get("tickers", {})
            if isinstance(t_info, Mapping):
                op_issuer_mask = np.asarray(
                    [
                        str(t_info.get(tk, {}).get("entity_class", "")) == "operating_sec_filer"
                        for tk in tickers
                    ],
                    dtype=bool,
                )
                loaded_meta["us_issuer_metadata"] = {
                    "loaded": True,
                    "entity_class_counts": meta_j.get("entity_class_counts", {}),
                    "n_operating_sec_filers": int(op_issuer_mask.sum()),
                }
    else:
        paths = {
            "cn_eastmoney_fund": v9_pit_cache_dir / "CN" / "cn_eastmoney_pit_fundamentals_v9.npz",
            "cn_eastmoney_events": v9_pit_cache_dir / "CN" / "cn_eastmoney_events_2006_2023_v9.npz",
            "cn_long_macro": v9_pit_cache_dir / "CN" / "cn_long_macro_pre2006_v9.npz",
            "cn_daily": v9_pit_cache_dir / "DAILY" / "cn_daily_all_years_v9.npz",
            "cn_cgb_raw": v9_pit_cache_dir / "DAILY" / "_cache" / "cn_eastmoney_macro_daily_v9.npz",
        }
        for k, p in paths.items():
            d = _load_npz_readonly(p)
            if k != "cn_cgb_raw":
                _verify_npz_panel_alignment(
                    d,
                    name=k,
                    t_len=t_len,
                    n_a=n_a,
                    session_epochs=session_epochs,
                    tickers=tickers,
                    require_tickers=(k != "cn_long_macro"),
                )
            caches[k] = d
            loaded_meta[k] = {"loaded": d is not None, "file": p.name}
        op_issuer_mask = np.ones((n_a,), dtype=bool)

    return caches, op_issuer_mask, loaded_meta


def build_market_v9(
    *,
    market: Literal["US", "CN"],
    harvested: dict[str, HarvestedSeries],
    provenance_log: list[dict[str, Any]],
    output_root: Path,
    v9_pit_cache_dir: Path | None,
    v8_baseline_dir: Path | None,
    d3_root: Path | None,
    external_root: Path | None,
    materialization_root: Path | None,
    strict_fail_on_2024: bool,
    skip_existing_redundancy: bool,
    synthetic: bool,
) -> dict[str, Any]:
    """Execute full Wave-9D from-scratch 5-modality + daily_v9 fusion and materialization."""
    t0 = time.perf_counter()
    mkt = validate_market_fm8(market)
    d3_mkt = (d3_root / mkt) if (d3_root is not None and (d3_root / mkt).is_dir()) else d3_root
    ext_mkt = (
        (external_root / mkt)
        if (external_root is not None and (external_root / mkt).is_dir())
        else external_root
    )
    out_dir = output_root / mkt
    _guard_output_not_inside_sources(
        out_dir,
        [
            materialization_root,
            d3_root,
            d3_mkt,
            external_root,
            ext_mkt,
            v9_pit_cache_dir,
            v8_baseline_dir,
        ],
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    op_issuer_mask: np.ndarray | None = None
    v9_cache_meta: dict[str, Any] = {}
    if synthetic:
        panel, harvested, v9_caches = _build_synthetic_bundle_v9(mkt)
        v9_cache_meta = {"synthetic": True}
    else:
        print(f"[{mkt}] Loading read-only OHLCV + native baseline panel...", flush=True)
        panel = _load_full_panel_readonly(
            market=mkt,
            d3_market_dir=d3_mkt,
            materialization_root=materialization_root,
            strict_fail_on_2024=strict_fail_on_2024,
        )
        t_len_p, n_a_p = len(panel["session_dates"]), len(panel["tickers"])
        ep_p = np.asarray([_iso_to_epoch_day(d) for d in panel["session_dates"]], dtype=np.int32)
        print(f"[{mkt}] Loading read-only Wave-9 PIT & Daily caches...", flush=True)
        v9_caches, op_issuer_mask, v9_cache_meta = _load_v9_pit_caches_for_market(
            market=mkt,
            v9_pit_cache_dir=v9_pit_cache_dir,
            t_len=t_len_p,
            n_a=n_a_p,
            session_epochs=ep_p,
            tickers=panel["tickers"],
        )

    session_dates: list[str] = panel["session_dates"]
    tickers: list[str] = panel["tickers"]
    t_len, n_a = len(session_dates), len(tickers)
    session_epochs = np.asarray([_iso_to_epoch_day(d) for d in session_dates], dtype=np.int32)
    if int(session_epochs.max()) >= PRE_2024_EPOCH_DAY_LIMIT:
        raise SealedHoldoutViolationError(
            f"SEAL VIOLATION for {mkt}: max_epoch_day={int(session_epochs.max())}"
        )
    active_m = np.isfinite(panel["close"]) & (panel["close"] > 0.0)
    active_cnt = max(1, int(active_m.sum()))

    # Output paths (core filenames keep 100% backward compat with load_master_multimodal_v8_bundle!)
    charts_path = out_dir / "charts_v8_features.npy"
    fund_path = out_dir / "fundamentals_v8_features.npy"
    news_path = out_dir / "news_v8_features.npy"
    macro_path = out_dir / "macro_v8_regime_features.npy"
    daily_reg_path = out_dir / "daily_v9_regime_features.npy"
    daily_ass_path = out_dir / "daily_v9_asset_features.npy"
    masks_path = out_dir / "modality_observed_masks_v8.npy"
    stale_path = out_dir / "fundamental_staleness_days_v8.npy"
    detail_masks_path = out_dir / f"v9_modality_detail_masks_{mkt}.npz"
    raster_path = out_dir / f"charts_raster_sample_{mkt}.npz"
    idx_path = out_dir / f"universe_index_{mkt}.npz"
    manifest_path = out_dir / f"master_v8_manifest_{mkt}.json"
    gate_path = out_dir / f"master_v8_prefit_gate_{mkt}.json"

    # --- Modality 5 (Core): Recomputed 44d Macro Regime with Pre-2000 / Pre-2006 Warmup ---
    print(
        f"[{mkt}] Recomputing Modality 5 — Macro Regime [{t_len}, {MACRO_V9_REGIME_DIM}] "
        f"(260d causal pre-calendar warmup)...",
        flush=True,
    )
    macro_44, daily_shocks, macro_cov = build_macro_v9_regime_features(
        harvested,
        session_dates,
        market=mkt,
        us_long_macro_npz=v9_caches.get("us_long_macro"),
        cn_long_macro_npz=v9_caches.get("cn_long_macro"),
        cn_cgb_shibor_npz=v9_caches.get("cn_cgb_raw") or v9_caches.get("cn_daily"),
    )

    # --- Modality 2: Recomputed Multi-Scale Candlestick Charts `[T, N, 16]` ---
    print(
        f"[{mkt}] Recomputing Modality 2 — Candlestick Charts [{t_len}, {n_a}, {CHART_V9_DIM}]...",
        flush=True,
    )
    charts_mm = np.lib.format.open_memmap(
        charts_path, mode="w+", dtype=np.float32, shape=(t_len, n_a, CHART_V9_DIM)
    )
    _, chart_obs_m = build_multiscale_candlestick_charts_v9(
        panel["open"],
        panel["high"],
        panel["low"],
        panel["close"],
        panel["volume"],
        asset_chunk_size=512,
        out_memmap=charts_mm,
    )
    _release_mmap_pages(charts_mm)
    raster_meta = _export_verified_raster_sample(panel, raster_path, n_samples=64)

    # --- Modality 3: Recomputed Equitable PIT Fundamentals `[T, N, 12]` + Split-Inv DynVal ---
    print(
        f"[{mkt}] Recomputing Modality 3 — Equitable PIT Fundamentals "
        f"[{t_len}, {n_a}, {FUNDAMENTAL_V9_DIM}]...",
        flush=True,
    )
    if mkt == "US":
        merged_pit = merge_us_pit_fundamentals_v9(
            active=active_m,
            xbrl_npz=v9_caches.get("us_xbrl"),
            prexbrl_npz=v9_caches.get("us_prexbrl"),
            existing_fund_summary=panel["existing_fund_summary"],
            operating_issuer_col_mask=op_issuer_mask,
        )
    else:
        merged_pit = merge_cn_pit_fundamentals_v9(
            active=active_m,
            eastmoney_fund_npz=v9_caches.get("cn_eastmoney_fund"),
            existing_fund_summary=panel["existing_fund_summary"],
        )
    fund_mm = np.lib.format.open_memmap(
        fund_path, mode="w+", dtype=np.float32, shape=(t_len, n_a, FUNDAMENTAL_V9_DIM)
    )
    fund_res = build_fundamentals_v9_features(
        close=panel["close"],
        volume=panel["volume"],
        daily_shocks=daily_shocks,
        merged_pit=merged_pit,
        beta_window=252,
        min_obs=42,
        asset_chunk_size=512,
        out_memmap=fund_mm,
    )
    _release_mmap_pages(fund_mm)
    real_fund_obs = fund_res["real_observed_mask"]
    fund_stale_days = fund_res["staleness_days"]
    fund_source_code = merged_pit["source_code"]

    # --- Modality 4: Recomputed Multi-Source News / Calls / Disclosures `[T, N, 8]` ---
    print(
        f"[{mkt}] Recomputing Modality 4 — Multi-Source News / Disclosures "
        f"[{t_len}, {n_a}, {NEWS_V9_DIM}]...",
        flush=True,
    )
    news_mm = np.lib.format.open_memmap(
        news_path, mode="w+", dtype=np.float32, shape=(t_len, n_a, NEWS_V9_DIM)
    )
    news_res = build_news_v9_features(
        open_p=panel["open"],
        high_p=panel["high"],
        low_p=panel["low"],
        close_p=panel["close"],
        volume_p=panel["volume"],
        session_epochs=session_epochs,
        market=mkt,
        daily_shocks=daily_shocks,
        real_news_sig=panel["real_news_sig"],
        real_news_mask=panel["before_news_mask"],
        us_fnspid_npz=v9_caches.get("us_fnspid") if mkt == "US" else None,
        us_bloomberg_ecall_8k_npz=v9_caches.get("us_bloomberg_ecall_8k") if mkt == "US" else None,
        us_sec_events_npz=v9_caches.get("us_sec_events") if mkt == "US" else None,
        us_mda_npz=v9_caches.get("us_prexbrl") if mkt == "US" else None,
        cn_events_npz=v9_caches.get("cn_eastmoney_events") if mkt == "CN" else None,
        asset_chunk_size=512,
        out_memmap=news_mm,
    )
    _release_mmap_pages(news_mm)
    real_news_day_obs = news_res["real_day_observed_mask"]
    real_news_win5_obs = news_res["real_win5_observed_mask"]

    # --- Additive Daily v9 Candidates ---
    print(f"[{mkt}] Assembling additive daily_v9 regime & asset candidates...", flush=True)
    if mkt == "US":
        daily_reg_cands, daily_ass_cands = build_us_daily_v9_candidates(
            us_daily_npz=v9_caches.get("us_daily"),
            us_long_macro_npz=v9_caches.get("us_long_macro"),
            extra_pit_candidates=fund_res["extra_pit_candidates"],
            extra_event_candidates=news_res["extra_event_candidates"],
            t_len=t_len,
            n_assets=n_a,
        )
    else:
        daily_reg_cands, daily_ass_cands = build_cn_daily_v9_candidates(
            cn_daily_npz=v9_caches.get("cn_daily"),
            cn_long_macro_npz=v9_caches.get("cn_long_macro"),
            extra_pit_candidates=fund_res["extra_pit_candidates"],
            extra_event_candidates=news_res["extra_event_candidates"],
            t_len=t_len,
            n_assets=n_a,
        )
    print(
        f"[{mkt}] Candidates assembled: {len(daily_reg_cands)} daily_v9_regime, "
        f"{len(daily_ass_cands)} daily_v9_asset (MemAvail={_mem_available_gib()}GiB)",
        flush=True,
    )

    # --- Bit-Exact Causality (0.0) & Online == Batch (0.0) Probes Across ALL Modalities + Daily ---
    print(
        f"[{mkt}] Running bit-exact causality (0.0) & online==batch (0.0) probes "
        f"(all 5 modalities + daily_v9)...",
        flush=True,
    )
    probe = _run_v9_causality_and_online_probes(
        panel=panel, harvested=harvested, v9_caches=v9_caches, market=mkt
    )

    # --- Load Existing D3(33) + NP16(16) + EXT_REG(28) + EXT_ASS(12) for Global Dedup Gate ---
    d3_mm = np_mm = ext_ass_mm = ext_reg_mm = None
    d3_names = np_names = ext_ass_names = ext_reg_names = None
    if not synthetic and not skip_existing_redundancy:
        if d3_mkt is not None and (d3_mkt / "manifest.json").is_file():
            d3_man = json.loads((d3_mkt / "manifest.json").read_text(encoding="utf-8"))
            if (
                int(d3_man.get("n_sessions", -1)) == t_len
                and int(d3_man.get("n_assets", -1)) == n_a
            ):
                if (d3_mkt / d3_man["memmap_file"]).is_file():
                    d3_mm = np.load(d3_mkt / d3_man["memmap_file"], mmap_mode="r")
                    d3_names = list(d3_man["feature_names"])
                np_f = d3_man.get("noise_purity_memmap_file")
                if np_f and (d3_mkt / np_f).is_file():
                    np_mm = np.load(d3_mkt / np_f, mmap_mode="r")
                    np_names = list(d3_man["noise_purity_feature_names"])
        if ext_mkt is not None and (ext_mkt / f"external_multimodal_manifest_{mkt}.json").is_file():
            ext_man = json.loads(
                (ext_mkt / f"external_multimodal_manifest_{mkt}.json").read_text(encoding="utf-8")
            )
            if (
                int(ext_man.get("n_sessions", -1)) == t_len
                and int(ext_man.get("n_assets", -1)) == n_a
            ):
                ext_af = ext_man.get("asset_memmap_file")
                if ext_af and (ext_mkt / ext_af).is_file():
                    ext_ass_mm = np.load(ext_mkt / ext_af, mmap_mode="r")
                    ext_ass_names = list(ext_man["asset_feature_names"])
                ext_rf = ext_man.get("regime_memmap_file")
                if ext_rf and (ext_mkt / ext_rf).is_file():
                    ext_reg_mm = np.load(ext_mkt / ext_rf, mmap_mode="r")
                    ext_reg_names = list(ext_man["regime_feature_names"])

    # --- Global Train-Only Anti-Duplication & Pre-Fit Validation Gate ---
    print(
        f"[{mkt}] Running GLOBAL train-only anti-duplication (|r|<0.85, 0 dup names/hashes) "
        f"& pre-fit validation gate...",
        flush=True,
    )
    dedup_res = run_master_v9_global_dedup_and_prefit_gate(
        market=mkt,
        charts_v9=charts_mm,
        fundamentals_v9=fund_mm,
        news_v9=news_mm,
        macro_v9_regime=macro_44,
        daily_regime_candidates=daily_reg_cands,
        daily_asset_candidates=daily_ass_cands,
        close=panel["close"],
        targets=panel["target"],
        existing_d3_features=d3_mm,
        existing_d3_names=d3_names,
        existing_np_features=np_mm,
        existing_np_names=np_names,
        existing_ext_asset_features=ext_ass_mm,
        existing_ext_asset_names=ext_ass_names,
        existing_ext_regime_features=ext_reg_mm,
        existing_ext_regime_names=ext_reg_names,
        causality_max_abs_diff=probe["causality_max_abs_diff"],
        online_vs_batch_max_abs_diff=probe["online_vs_batch_max_abs_diff"],
    )
    prefit_gate = dedup_res["gate_report"]
    daily_reg_kept = dedup_res["daily_v9_regime"]
    kept_reg_names: tuple[str, ...] = dedup_res["daily_v9_regime_names"]
    kept_ass_names: tuple[str, ...] = dedup_res["daily_v9_asset_names"]
    r9_dim = int(len(kept_reg_names))
    a9_dim = int(len(kept_ass_names))

    # Materialize pruned `daily_v9_asset_features.npy` `[T, N, A_v9]` via chunked memmap!
    daily_ass_mm = np.lib.format.open_memmap(
        daily_ass_path, mode="w+", dtype=np.float32, shape=(t_len, n_a, a9_dim)
    )
    for k_i, nm in enumerate(kept_ass_names):
        src_mat = daily_ass_cands[nm]
        for s0 in range(0, t_len, 256):
            s1 = min(s0 + 256, t_len)
            daily_ass_mm[s0:s1, :, k_i] = np.clip(
                np.nan_to_num(src_mat[s0:s1], nan=0.0, posinf=0.0, neginf=0.0), -8.0, 8.0
            ).astype(np.float32)
    _release_mmap_pages(daily_ass_mm)
    del daily_ass_cands, daily_reg_cands
    gc.collect()

    # Honest binary masks `[T, N, 5]` (MODEL_MODALITY_ORDER: 0=px, 1=fund, 2=mac, 3=news, 4=ch)
    # Channel 3 uses honest 5d causal real-event window (exact-day density ALSO logged separately!).
    macro_sess_obs = np.any(macro_44 != 0.0, axis=1)
    obs_masks = np.zeros((t_len, n_a, 5), dtype=np.uint8)
    obs_masks[:, :, 0] = active_m.astype(np.uint8)
    obs_masks[:, :, 1] = real_fund_obs.astype(np.uint8)
    obs_masks[:, :, 2] = (active_m & macro_sess_obs[:, None]).astype(np.uint8)
    obs_masks[:, :, 3] = real_news_win5_obs.astype(np.uint8)
    obs_masks[:, :, 4] = chart_obs_m.astype(np.uint8)

    np.save(macro_path, np.ascontiguousarray(macro_44, dtype=np.float32))
    np.save(daily_reg_path, np.ascontiguousarray(daily_reg_kept, dtype=np.float32))
    np.save(masks_path, np.ascontiguousarray(obs_masks, dtype=np.uint8))
    np.save(stale_path, np.ascontiguousarray(fund_stale_days, dtype=np.float32))
    np.savez_compressed(
        detail_masks_path,
        real_news_exact_day_mask=real_news_day_obs.astype(np.uint8),
        real_news_win5_mask=real_news_win5_obs.astype(np.uint8),
        real_fund_source_code=fund_source_code.astype(np.uint8),
        operating_issuer_col_mask=(
            op_issuer_mask.astype(np.uint8)
            if op_issuer_mask is not None
            else np.ones((n_a,), dtype=np.uint8)
        ),
    )

    # --- Year-by-Year Before (`encoded-v3.1` & frozen `v8.0`) -> After (`v9`) Audit ---
    print(f"[{mkt}] Computing year-by-year Before->After coverage & quality audit...", flush=True)
    yby_audit = compute_v9_year_by_year_coverage_audit(
        market=mkt,
        session_dates=session_dates,
        active_mask=active_m,
        before_v31_charts_mask=panel["before_charts_mask"],
        before_v31_fund_mask=panel["before_fund_mask"],
        before_v31_news_mask=panel["before_news_mask"],
        after_v9_charts_mask=chart_obs_m,
        after_v9_fund_mask=real_fund_obs,
        after_v9_news_day_mask=real_news_day_obs,
        after_v9_news_win5_mask=real_news_win5_obs,
        after_v9_macro_44=macro_44,
        after_v9_daily_reg=daily_reg_kept,
        after_v9_daily_ass=daily_ass_mm,
        before_v8_dir=v8_baseline_dir,
        operating_issuer_col_mask=op_issuer_mask,
    )

    # --- Immutable Cryptographic SHA-256 Binding ALL Core + Daily v9 Tensors ---
    dataset_sha256 = compute_master_v9_dataset_sha256(
        market=mkt,
        charts_v9=charts_mm,
        fundamentals_v9=fund_mm,
        news_v9=news_mm,
        macro_v9_regime=macro_44,
        daily_v9_regime=daily_reg_kept,
        daily_v9_asset=daily_ass_mm,
        daily_v9_regime_names=kept_reg_names,
        daily_v9_asset_names=kept_ass_names,
        modality_observed_masks=obs_masks,
        fundamental_staleness_days=fund_stale_days,
        session_dates=session_dates,
        tickers=tickers,
    )

    # Write prefit gate report FIRST (even if gates fail, so diagnostics persist!)
    gate_path.write_text(json.dumps(prefit_gate, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Release memmap handles before fail-closed check
    for mm_ref in (charts_mm, fund_mm, news_mm, daily_ass_mm, d3_mm, np_mm, ext_ass_mm, ext_reg_mm):
        _release_mmap_pages(mm_ref)
    del charts_mm, fund_mm, news_mm, daily_ass_mm, d3_mm, np_mm, ext_ass_mm, ext_reg_mm
    gc.collect()

    gates_ok = bool(prefit_gate["gates_passed"])
    if not gates_ok:
        for p in (
            charts_path,
            fund_path,
            news_path,
            macro_path,
            daily_reg_path,
            daily_ass_path,
            masks_path,
            stale_path,
            detail_masks_path,
            idx_path,
        ):
            if p.exists():
                p.unlink()
        raise RuntimeError(
            f"[{mkt}] FAIL-CLOSED: Master v9 pre-fit/dedup gate failed! "
            f"null={prefit_gate['null_passed']}, red={prefit_gate['redundancy_passed']}, "
            f"leak={prefit_gate['leakage_passed']}, stat={prefit_gate['stationarity_passed']}, "
            f"causal={prefit_gate['causality_passed']}, "
            f"online={prefit_gate['online_vs_batch_passed']} "
            f"| See diagnostic: {gate_path}"
        )

    np.savez(
        idx_path,
        session_dates=np.asarray(session_dates, dtype="U10"),
        session_epochs=session_epochs,
        tickers=np.asarray(tickers, dtype="U32"),
        market=np.asarray(mkt, dtype="U4"),
        dataset_sha256=np.asarray(dataset_sha256, dtype="U64"),
    )

    elapsed_s = round(time.perf_counter() - t0, 2)
    core_80 = MASTER_V9_CORE_ASSET_DIM + MACRO_V9_REGIME_DIM
    total_v9_master = core_80 + r9_dim + a9_dim
    d3_dim = len(d3_names) if d3_names else 33
    np_dim = len(np_names) if np_names else 16
    ext_dim = (len(ext_reg_names) if ext_reg_names else 28) + (
        len(ext_ass_names) if ext_ass_names else 12
    )
    total_full_stack = d3_dim + np_dim + ext_dim + total_v9_master

    ov = yby_audit["overall"]
    bm_fin = panel["before_macro_obs_frac"][np.isfinite(panel["before_macro_obs_frac"])]
    before_macro_ind_pct = round(100.0 * float(bm_fin.mean()), 2) if len(bm_fin) > 0 else 0.0

    manifest = {
        "schema_version": MASTER_V9_SCHEMA_VERSION,
        "market": mkt,
        "fm8_market_isolated": True,
        "strictly_pre_2024": True,
        "sealed_date_limit": PRE_2024_DATE_LIMIT,
        "min_date": session_dates[0],
        "max_date": session_dates[-1],
        "min_epoch_day": int(session_epochs[0]),
        "max_epoch_day": int(session_epochs[-1]),
        "n_sessions": t_len,
        "n_assets": n_a,
        "output_dtype": "float32",
        "precision": "fp32_strict",
        "chart_n_features": CHART_V9_DIM,
        "chart_feature_names": list(CHART_V9_NAMES),
        "chart_feature_groups": {k: list(v) for k, v in CHART_V9_GROUPS.items()},
        "fundamental_n_features": FUNDAMENTAL_V9_DIM,
        "fundamental_feature_names": list(FUNDAMENTAL_V9_NAMES),
        "fundamental_feature_groups": {k: list(v) for k, v in FUNDAMENTAL_V9_GROUPS.items()},
        "news_n_features": NEWS_V9_DIM,
        "news_feature_names": list(NEWS_V9_NAMES),
        "news_feature_groups": {k: list(v) for k, v in NEWS_V9_GROUPS.items()},
        "macro_regime_n_features": MACRO_V9_REGIME_DIM,
        "macro_regime_feature_names": list(MACRO_V9_REGIME_NAMES),
        "macro_regime_feature_groups": {
            **{
                k: [
                    nm.replace("ext_", "macro_v9_", 1)
                    if nm.startswith("ext_")
                    else f"macro_v9_{nm}"
                    for nm in v
                ]
                for k, v in EXTERNAL_REGIME_GROUPS.items()
            },
            **{k: list(v) for k, v in MACRO_V9_NEW_REGIME_GROUPS.items()},
        },
        "daily_v9_regime_n_features": r9_dim,
        "daily_v9_regime_feature_names": list(kept_reg_names),
        "daily_v9_asset_n_features": a9_dim,
        "daily_v9_asset_feature_names": list(kept_ass_names),
        "total_asset_features": MASTER_V9_CORE_ASSET_DIM + a9_dim,
        "total_v8_features": core_80,
        "total_master_v9_features": total_v9_master,
        "full_stack_feature_counts": {
            "d3": d3_dim,
            "noise_purity": np_dim,
            "external_w7j": ext_dim,
            "master_v9_core": core_80,
            "daily_v9_regime": r9_dim,
            "daily_v9_asset": a9_dim,
            "total_v8_stack": d3_dim + np_dim + ext_dim + core_80,
            "total_v9_stack": total_full_stack,
        },
        "duplicate_column_name_count": int(prefit_gate["duplicate_column_name_count"]),
        "duplicate_tensor_hash_count": int(prefit_gate["duplicate_tensor_hash_count"]),
        "files": {
            "charts_v8": charts_path.name,
            "fundamentals_v8": fund_path.name,
            "news_v8": news_path.name,
            "macro_v8_regime": macro_path.name,
            "daily_v9_regime": daily_reg_path.name,
            "daily_v9_asset": daily_ass_path.name,
            "modality_observed_masks": masks_path.name,
            "fundamental_staleness_days": stale_path.name,
            "v9_modality_detail_masks": detail_masks_path.name,
            "charts_raster_sample": raster_path.name,
            "universe_index": idx_path.name,
            "prefit_gate": gate_path.name,
        },
        "raster_sample_summary": raster_meta,
        "dataset_sha256": dataset_sha256,
        "gates_passed": True,
        "causality_and_online_probe": probe,
        "prefit_gate_summary": {
            "null_rate": prefit_gate["null_rate"],
            "duplicate_column_name_count": prefit_gate["duplicate_column_name_count"],
            "duplicate_tensor_hash_count": prefit_gate["duplicate_tensor_hash_count"],
            "regime_adf_pass_count": prefit_gate["regime_adf_pass_count"],
            "regime_adf_kpss_pass_count": prefit_gate["regime_adf_kpss_pass_count"],
            "asset_adf_pass_count": prefit_gate["asset_adf_pass_count"],
            "asset_adf_kpss_pass_count": prefit_gate["asset_adf_kpss_pass_count"],
            "daily_v9_regime_candidates_total": prefit_gate["daily_v9_regime_candidates_total"],
            "daily_v9_regime_kept_count": prefit_gate["daily_v9_regime_kept_count"],
            "daily_v9_regime_dropped_count": prefit_gate["daily_v9_regime_dropped_count"],
            "daily_v9_asset_candidates_total": prefit_gate["daily_v9_asset_candidates_total"],
            "daily_v9_asset_kept_count": prefit_gate["daily_v9_asset_kept_count"],
            "daily_v9_asset_dropped_count": prefit_gate["daily_v9_asset_dropped_count"],
            "max_internal_regime_corr": prefit_gate["max_internal_regime_corr"],
            "max_internal_asset_corr": prefit_gate["max_internal_asset_corr"],
            "max_abs_corr_vs_existing": prefit_gate["max_abs_corr_vs_existing"],
            "max_global_abs_corr": prefit_gate["max_global_abs_corr"],
            "most_correlated_existing_pair": prefit_gate["most_correlated_existing_pair"],
            "max_abs_train_ic_h1": prefit_gate["max_abs_train_ic_h1"],
        },
        "completeness_5_modalities": {
            "active_stock_sessions": int(active_cnt),
            "prices": {"before_observed_pct": 100.0, "after_observed_pct": 100.0},
            "charts": {
                "before_encoded_v31_observed_pct": ov["charts_v31_pct"],
                "after_real_candlestick_observed_pct": ov["charts_v9_pct"],
            },
            "fundamentals": {
                "before_real_pit_v31_pct": ov["fund_real_v31_pct"],
                "before_real_pit_v8_pct": ov.get("fund_real_v8_pct"),
                "after_real_pit_v9_pct": ov["fund_real_v9_pct"],
                "after_real_pit_v9_operating_pct": ov["fund_real_v9_operating_pct"],
                "after_tickers_with_real_pit": ov["fund_real_v9_tickers"],
                "honest_observed_mask_enforced": True,
                "split_invariant_dynamic_pit_valuation": True,
            },
            "news": {
                "before_real_news_v31_pct": ov["news_real_v31_pct"],
                "before_real_news_v8_pct": ov.get("news_real_v8_pct"),
                "after_real_news_v9_exact_day_pct": ov["news_real_v9_day_pct"],
                "after_real_news_v9_win5_pct": ov["news_real_v9_win5_pct"],
                "after_tickers_with_real_news": ov["news_real_v9_tickers"],
                "n_scheduled_fomc_sessions": int(news_res["n_scheduled_fomc_sessions"]),
                "honest_observed_mask_enforced": True,
            },
            "macro": {
                "before_v31_mean_indicator_observed_pct": before_macro_ind_pct,
                "before_v8_macro44_nonzero_pct": ov.get("macro44_v8_nonzero_pct"),
                "after_v9_macro44_nonzero_pct": ov["macro44_v9_nonzero_pct"],
                "after_daily_v9_regime_nonzero_pct": ov["daily_v9_regime_nonzero_pct"],
                "after_daily_v9_asset_any_nonzero_pct": ov["daily_v9_asset_any_nonzero_pct"],
            },
        },
        "year_by_year_audit": yby_audit,
        "macro_coverage_summary": macro_cov,
        "v9_pit_cache_summary": v9_cache_meta,
        "sources_provenance": provenance_log,
        "resource_telemetry": {
            "elapsed_s": elapsed_s,
            "peak_rss_gb": _peak_rss_gb(),
            "mem_available_gib_end": _mem_available_gib(),
        },
    }
    tmp_m = manifest_path.with_suffix(".json.tmp")
    tmp_m.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_m.replace(manifest_path)

    print(
        f"[{mkt}] MASTER v9 DONE in {elapsed_s:.1f}s | sha256={dataset_sha256[:12]} | "
        f"Features: 80+{r9_dim}r+{a9_dim}a={total_v9_master} (full_stack={total_full_stack}) | "
        f"Charts={ov['charts_v9_pct']}% | Fund={ov['fund_real_v9_pct']}% "
        f"(op={ov['fund_real_v9_operating_pct']}%) | "
        f"News(day={ov['news_real_v9_day_pct']}%, 5d={ov['news_real_v9_win5_pct']}%) | "
        f"Macro44={ov['macro44_v9_nonzero_pct']}% | max|r|={prefit_gate['max_global_abs_corr']} | "
        f"causal={probe['causality_max_abs_diff']} | "
        f"online={probe['online_vs_batch_max_abs_diff']} | "
        f"peak_rss={_peak_rss_gb()}GB | MemAvail={_mem_available_gib()}GiB",
        flush=True,
    )
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build & fail-closed verify Master v9 Complete Equitable + Daily Dataset (< 2024)."
        )
    )
    parser.add_argument(
        "--markets",
        nargs="+",
        default=["US", "CN"],
        choices=["US", "CN"],
        help="Strictly separate FM-8 markets to build (default: US CN).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Writable NEW output directory (NEVER overwrite master_multimodal_dataset_v8!).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Primary raw download cache dir (defaults to <output-dir>/_raw_cache_v9).",
    )
    parser.add_argument(
        "--secondary-cache-dir",
        type=Path,
        default=None,
        help="Optional read-only secondary raw cache directory (e.g., Wave-7J _raw_cache).",
    )
    parser.add_argument(
        "--readonly-cache-dirs",
        type=Path,
        nargs="*",
        default=[],
        help="Optional read-only raw cache directories symlinked read-only into --cache-dir.",
    )
    parser.add_argument(
        "--v9-pit-cache-dir",
        type=Path,
        default=None,
        help="Read-only Wave-9 equitable_pit_cache_v9 root containing {US,US_EARLY,CN,DAILY}/.",
    )
    parser.add_argument(
        "--v8-baseline-dir",
        type=Path,
        default=None,
        help="Optional read-only frozen Master v8.0 dir for Before->After year-by-year audit.",
    )
    parser.add_argument(
        "--d3-dir",
        type=Path,
        default=None,
        help="Optional read-only full_d3_noise_purity dir for calendar & global dedup audit.",
    )
    parser.add_argument(
        "--external-dir",
        type=Path,
        default=None,
        help="Optional read-only Wave-7J external_multimodal_data dir for global dedup audit.",
    )
    parser.add_argument(
        "--materialization-root",
        type=Path,
        default=None,
        help=(
            "Read-only prepared-v3.1/encoded-history-v3.1/targets-v3.1 root "
            "(or env MARS_TITAN_MATERIALIZATION_ROOT)."
        ),
    )
    parser.add_argument(
        "--offline", action="store_true", help="Zero live network requests (cache only)."
    )
    parser.add_argument(
        "--strict-fail-on-2024",
        action="store_true",
        help="Hard abort if any raw input record contains a >= 2024-01-01 date.",
    )
    parser.add_argument(
        "--max-workers", type=int, default=6, help="Parallel download worker count."
    )
    parser.add_argument(
        "--skip-existing-redundancy",
        action="store_true",
        help="Skip cross-block dedup against D3/NoisePurity/Wave-7J memmaps.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Fast hermetic synthetic verification mode (zero network, zero disk sources).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    mat_root = args.materialization_root
    if mat_root is None and os.environ.get("MARS_TITAN_MATERIALIZATION_ROOT"):
        mat_root = Path(os.environ["MARS_TITAN_MATERIALIZATION_ROOT"])
    cache_dir = (
        args.cache_dir if args.cache_dir is not None else (args.output_dir / "_raw_cache_v9")
    )

    if args.synthetic:
        harvested: dict[str, HarvestedSeries] = {}
        prov_log: list[dict[str, Any]] = []
    else:
        if args.readonly_cache_dirs:
            _guard_output_not_inside_sources(cache_dir, list(args.readonly_cache_dirs))
            cache_dir.mkdir(parents=True, exist_ok=True)
            for ro_dir in args.readonly_cache_dirs:
                if ro_dir is not None and ro_dir.is_dir():
                    for item in ro_dir.iterdir():
                        if item.is_file():
                            dst = cache_dir / item.name
                            if not dst.exists():
                                dst.symlink_to(item.resolve())
        print(
            f"Loading public macro catalog (offline={args.offline}, "
            f"cache={cache_dir}, secondary={args.secondary_cache_dir})...",
            flush=True,
        )
        harvester = ExtendedPublicDataHarvester(
            cache_dir=cache_dir,
            readonly_secondary_cache_dir=args.secondary_cache_dir,
            offline=bool(args.offline),
            strict_fail_on_2024=bool(args.strict_fail_on_2024),
        )
        catalog = build_v8_extended_source_catalog()
        harvested, prov_log = harvester.harvest_catalog(catalog, max_workers=int(args.max_workers))
        n_ok = sum(1 for p in prov_log if p.get("status") == "ok")
        n_fail = sum(1 for p in prov_log if p.get("status") != "ok")
        print(
            f"Public macro catalog ready: {n_ok}/{len(prov_log)} sources OK, "
            f"{len(harvested)} sealed pre-2024 series ({n_fail} optional failed/empty).",
            flush=True,
        )

    for mkt_raw in args.markets:
        mkt = validate_market_fm8(mkt_raw)
        build_market_v9(
            market=mkt,
            harvested=harvested,
            provenance_log=prov_log,
            output_root=args.output_dir,
            v9_pit_cache_dir=args.v9_pit_cache_dir,
            v8_baseline_dir=args.v8_baseline_dir,
            d3_root=args.d3_dir,
            external_root=args.external_dir,
            materialization_root=mat_root,
            strict_fail_on_2024=bool(args.strict_fail_on_2024),
            skip_existing_redundancy=bool(args.skip_existing_redundancy),
            synthetic=bool(args.synthetic),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
