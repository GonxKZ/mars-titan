#!/usr/bin/env python3
"""Fail-Closed Master v8 5-Modality Ultra-Complete Dataset Builder CLI (Wave-8A).

Builds & verifies strictly `< 2024-01-01` (`epoch_day < 19723`), FM-8 strictly separated
`US` (`2000-2023`, `6,037 x 4,213`) and `CN` (`2006-2023`, `4,372 x 810`) Master v8 5-modality
tensors in strict IEEE `FP32` under bounded RAM (`MemAvailable >= 24 GiB`):
  1. `charts_v8_features.npy`           — `[T, N, 16]` FP32 Multi-Scale Charts (`0%` missing)
  2. `fundamentals_v8_features.npy`     — `[T, N, 12]` FP32 Honest Dual-Track PIT Fundamentals
  3. `news_v8_features.npy`             — `[T, N, 8]`  FP32 News / Shock / EPU-GPR / FOMC
  4. `macro_v8_regime_features.npy`     — `[T, 44]`    FP32 Expanded Macro (28 W7J + 16 W8A)
  5. `modality_observed_masks_v8.npy`   — `[T, N, 5]`  uint8 Honest REAL-obs masks (`0`/`1`)
  6. `fundamental_staleness_days_v8.npy`— `[T, N]`     FP32 Days since last real PIT filing
  7. `charts_raster_sample_{MKT}.npz`   — `[S, 32, 15]` FP32 + 1-bit Jiang-Kelly-Xiu patches
  8. `universe_index_{MKT}.npz`         — `(session_dates, session_epochs, tickers, sha256)`
  9. `master_v8_manifest_{MKT}.json`    — Provenance, Before->After coverage, `dataset_sha256`
 10. `master_v8_prefit_gate_{MKT}.json` — Train-only ADF+KPSS, `|r| < 0.85`, IC decay

Works identically on local DGX GB10 (`sm_121`), Google Colab RTX PRO 6000 (`sm_120`), and
hermetic offline CI (`--offline` / `--synthetic`) with ZERO hardcoded user/scratch paths and
strict read-only protection of all source directories.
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
from mars_titan.data.multimodal_gap_filler_v8_sota import (  # noqa: E402
    CHART_V8_DIM,
    CHART_V8_GROUPS,
    CHART_V8_NAMES,
    FUNDAMENTAL_V8_DIM,
    FUNDAMENTAL_V8_GROUPS,
    FUNDAMENTAL_V8_NAMES,
    MACRO_V8_NEW_REGIME_GROUPS,
    MACRO_V8_REGIME_DIM,
    MACRO_V8_REGIME_NAMES,
    MASTER_V8_ASSET_DIM,
    MASTER_V8_SCHEMA_VERSION,
    NEWS_V8_DIM,
    NEWS_V8_GROUPS,
    NEWS_V8_NAMES,
    PRE_2024_DATE_LIMIT,
    PRE_2024_EPOCH_DAY_LIMIT,
    CausalCandlestickChartState,
    ExtendedPublicDataHarvester,
    SealedHoldoutViolationError,
    SecEdgarPitHarvester,
    SecPitFilingRecord,
    align_sec_edgar_pit_to_panel,
    build_fundamentals_v8_features,
    build_macro_v8_regime_features,
    build_multiscale_candlestick_charts_v8,
    build_news_v8_features,
    build_v8_extended_source_catalog,
    compute_master_v8_dataset_sha256,
    render_candlestick_raster_patch,
    run_master_v8_prefit_gate,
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
    """Protect read-only materialization / D3 / state trees from accidental writes."""
    out_res = output_dir.resolve()
    # Hard safety guard: never write inside `.local/state/mars-titan`
    if ".local/state/mars-titan" in out_res.as_posix():
        raise ValueError(f"Forbidden write inside read-only state tree: {out_res}")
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


def _load_full_panel_readonly(
    *,
    market: Literal["US", "CN"],
    d3_market_dir: Path | None,
    materialization_root: Path | None,
    strict_fail_on_2024: bool = False,
) -> dict[str, Any]:
    """Read-only streaming ingest of OHLCV, 5-modality presence, compact fund/news, and targets.

    Memory stays strictly bounded (`< 3.5 GB` peak for full US `6,037 x 4,213`) because heavy
    `384-d` news and `512-d` chart arrays are NEVER held simultaneously across tickers!
    """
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

    # Exact BEFORE real-modality presence masks (from encoded-history-v3.1)
    before_charts_mask = np.zeros((t_len, n_a), dtype=bool)
    before_fund_mask = np.zeros((t_len, n_a), dtype=bool)
    before_news_mask = np.zeros((t_len, n_a), dtype=bool)
    before_macro_obs_frac = np.full((t_len,), np.nan, dtype=np.float32)

    # Compact extracted real PIT accounting summary (from encoded-history-v3.1 78-d fundamentals)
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
            "missing_fund_tickers": list(tickers),
        }

    prep_base = materialization_root / "prepared-v3.1" / "prepared" / market
    enc_base = materialization_root / "encoded-history-v3.1" / "samples" / market
    tgt_base = materialization_root / "targets-v3.1" / "labels" / market

    # Concept indices in encoded-history-v3.1 78-d `[vals:26, obs:26, log_age:26]`:
    # US: 0=Assets:USD, 5=Cash:USD, 8=current_ratio, 10=liab/assets, 11=eq/assets (15=Assets:CAD)
    # CN: 23=cn-reported:Assets:CNY, 24=Liabilities:CNY, 25=Equity:CNY
    macro_sampled = {"done": False}
    macro_lock = np.zeros((1,), dtype=np.int8)
    _ = macro_lock

    def _read_one(j: int) -> tuple[int, bool]:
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

        has_any_fund = False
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
                # encoded presence order: (0=prices, 1=news, 2=charts, 3=fundamentals, 4=macro)
                pres_enc = _extract_fixed_bool_2d(etbl["presence"], 5)[sa]
                n_ok = pres_enc[:, 1]
                c_ok = pres_enc[:, 2]
                f_ok = pres_enc[:, 3]
                before_news_mask[da, j] = n_ok
                before_charts_mask[da, j] = c_ok
                before_fund_mask[da, j] = f_ok
                has_any_fund = bool(f_ok.any())
                del etbl

                # Sample existing macro indicator observation rate from longest-history tickers
                if (not macro_sampled["done"]) and len(da) >= int(0.95 * t_len):
                    mtbl = pq.read_table(ef, columns=["macro"])
                    m420 = _extract_fixed_list_2d(mtbl["macro"], 420)[sa]
                    del mtbl
                    obs_rate = np.clip(m420[:, 140:280], 0.0, 1.0).mean(axis=1)
                    before_macro_obs_frac[da] = obs_rate.astype(np.float32)
                    macro_sampled["done"] = True

                # Extract compact real PIT fundamentals ONLY when observed
                if has_any_fund:
                    ftbl = pq.read_table(ef, columns=["fundamentals"])
                    f78 = _extract_fixed_list_2d(ftbl["fundamentals"], 78)[sa]
                    del ftbl
                    vals26 = f78[:, :26]
                    obs26 = f78[:, 26:52] > 0.5
                    lage26 = np.clip(f78[:, 52:78], 0.0, 10.0)
                    # Convert log1p(age_days) back to calendar days using minimum observed age
                    age_days = np.where(obs26, np.expm1(lage26), np.inf).min(axis=1)
                    age_days = np.where(
                        np.isfinite(age_days) & f_ok, np.clip(age_days, 0.0, 1500.0), -1.0
                    )
                    fund_stale[da, j] = age_days.astype(np.float32)

                    if market == "CN":
                        # CN concepts: 23=Assets(log), 24=Liabilities(log), 25=Equity(log)
                        a_ok = obs26[:, 23]
                        l_ok = obs26[:, 24]
                        e_ok = obs26[:, 25]
                        a_v = vals26[:, 23]
                        l_v = vals26[:, 24]
                        e_v = vals26[:, 25]
                        fund_las[da, j] = np.where(a_ok, a_v, np.nan).astype(np.float32)
                        # Values are log-scaled CNY -> exp(e - a) estimates ratio cleanly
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
                        # US: 0=Assets:USD (15=CAD), 8=current_ratio, 10=liab/assets, 11=eq/assets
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

                    # Strictly causal filing freshness delta when a new filing drops age
                    prev_eq = np.nan
                    last_delta = 0.0
                    for idx_r in range(len(da)):
                        if not f_ok[idx_r]:
                            continue
                        cur_e = float(fund_eq_a[da[idx_r], j])
                        cur_a = float(age_days[idx_r])
                        if np.isfinite(cur_e):
                            if np.isfinite(prev_eq) and abs(cur_e - prev_eq) > 1e-6:
                                last_delta = max(-2.0, min(2.0, cur_e - prev_eq))
                            prev_eq = cur_e
                        if cur_a >= 0.0:
                            fund_qoq[da[idx_r], j] = np.float32(last_delta * np.exp(-cur_a / 14.0))

                # Extract compact scalar directional news ONLY when observed (0 384-d RAM bloat!)
                if bool(n_ok.any()):
                    ntbl = pq.read_table(ef, columns=["news"])
                    n384 = _extract_fixed_list_2d(ntbl["news"], 384)[sa]
                    del ntbl
                    fin_n = np.isfinite(n384)
                    n_safe = np.where(fin_n, n384, 0.0)
                    # Mean-projected cosine-style directional tone * L2 norm (strictly per-session!)
                    norm_n = np.linalg.norm(n_safe, axis=1)
                    mean_n = n_safe.mean(axis=1)
                    sig_n = np.where(
                        n_ok & (norm_n > 1e-8), np.sign(mean_n) * np.log1p(norm_n), 0.0
                    )
                    news_sig_p[da, j] = sig_n.astype(np.float32)

                # Read strictly pre-2024 targets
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

        return j, has_any_fund

    n_workers = min(8, max(1, os.cpu_count() or 4), max(1, n_a))
    missing_fund_tickers: list[str] = []
    chunk_sz = 128
    for c0 in range(0, n_a, chunk_sz):
        c1 = min(c0 + chunk_sz, n_a)
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            for j_idx, has_f in ex.map(_read_one, range(c0, c1)):
                if not has_f:
                    missing_fund_tickers.append(tickers[j_idx])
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
        "missing_fund_tickers": missing_fund_tickers,
    }


def _build_synthetic_panel_v8(
    market: Literal["US", "CN"],
    n_sessions: int = 760,
    n_assets: int = 28,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, HarvestedSeries], dict[str, list[SecPitFilingRecord]]]:
    """Deterministic strictly pre-2024 synthetic panel + external + SEC filings for CI/preflight."""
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
    tickers = [f"{market}_{j:04d}" for j in range(n_assets)]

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
    before_news = rng.random((n_sessions, n_assets)) < 0.15
    before_news[: n_sessions // 2, :] = False

    f_eq = np.where(before_fund, rng.uniform(0.2, 0.7, size=(n_sessions, n_assets)), np.nan).astype(
        np.float32
    )
    f_lev = np.where(before_fund, 1.0 - np.nan_to_num(f_eq, nan=0.4), np.nan).astype(np.float32)
    f_liq = np.where(
        before_fund, rng.uniform(0.5, 2.0, size=(n_sessions, n_assets)), np.nan
    ).astype(np.float32)
    f_las = np.where(
        before_fund, rng.uniform(18.0, 24.0, size=(n_sessions, n_assets)), np.nan
    ).astype(np.float32)
    f_stale = np.where(
        before_fund, rng.uniform(1.0, 90.0, size=(n_sessions, n_assets)), -1.0
    ).astype(np.float32)
    f_qoq = np.where(before_fund, rng.normal(0.0, 0.05, size=(n_sessions, n_assets)), 0.0).astype(
        np.float32
    )
    news_sig = np.where(before_news, rng.normal(0.0, 1.0, size=(n_sessions, n_assets)), 0.0).astype(
        np.float32
    )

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
            "equity_to_assets": f_eq,
            "leverage_ratio": f_lev,
            "liquidity_ratio": f_liq,
            "log_assets": f_las,
            "observed_mask": before_fund,
            "staleness_days": f_stale,
            "filing_qoq_delta": f_qoq,
        },
        "real_news_sig": news_sig,
        "missing_fund_tickers": tickers[n_assets // 2 :],
    }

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
            obs_epochs=epochs[::step],
            values=np.asarray(vals[::step], dtype=np.float64),
            raw_sha256="0" * 64,
            pre2024_sealed_sha256="1" * 64,
            downloaded_utc="2023-12-31T00:00:00+00:00",
            n_sealed_2024_dropped=0,
            from_cache=True,
        )

    vix = 18.0 * np.exp(np.cumsum(rng.normal(0.0, 0.04, size=n_sessions)))
    harvested = {
        "cboe_vix": _hs("cboe_vix", vix),
        "cboe_vix3m": _hs("cboe_vix3m", vix * (1.05 + 0.03 * rng.standard_normal(n_sessions))),
        "cboe_skew": _hs("cboe_skew", 125.0 + 6.0 * rng.standard_normal(n_sessions)),
        "cboe_vvix": _hs("cboe_vvix", 90.0 + 10.0 * rng.standard_normal(n_sessions)),
        "cboe_rvx": _hs("cboe_rvx", vix * 1.15),
        "cboe_vxfxi": _hs("cboe_vxfxi", vix * 1.25),
        "cboe_equity_pc": _hs("cboe_equity_pc", 0.65 + 0.12 * rng.standard_normal(n_sessions)),
        "fred_baa10y": _hs("fred_baa10y", 2.2 + np.cumsum(rng.normal(0.0, 0.03, size=n_sessions))),
        "fred_aaa10y": _hs("fred_aaa10y", 1.1 + np.cumsum(rng.normal(0.0, 0.02, size=n_sessions))),
        "fred_t10y2y": _hs("fred_t10y2y", 0.5 + np.cumsum(rng.normal(0.0, 0.02, size=n_sessions))),
        "fred_dgs10": _hs("fred_dgs10", 3.0 + np.cumsum(rng.normal(0.0, 0.03, size=n_sessions))),
        "fred_t10yie": _hs("fred_t10yie", 2.1 + np.cumsum(rng.normal(0.0, 0.02, size=n_sessions))),
        "fred_t5yifr": _hs("fred_t5yifr", 2.2 + np.cumsum(rng.normal(0.0, 0.02, size=n_sessions))),
        "fred_term_prem_10y": _hs(
            "fred_term_prem_10y", 0.4 + np.cumsum(rng.normal(0.0, 0.03, size=n_sessions))
        ),
        "fred_tedrate": _hs("fred_tedrate", 0.35 + np.abs(rng.normal(0.0, 0.1, size=n_sessions))),
        "fred_rrp": _hs("fred_rrp", 50.0 + np.abs(rng.normal(0.0, 20.0, size=n_sessions))),
        "fred_mortgage30us": _hs(
            "fred_mortgage30us",
            4.5 + np.cumsum(rng.normal(0.0, 0.02, size=n_sessions)),
            freq="weekly",
            lag=7,
            step=5,
        ),
        "fred_walcl": _hs(
            "fred_walcl",
            4e6 + np.cumsum(rng.normal(1e4, 5e4, size=n_sessions)),
            freq="weekly",
            lag=7,
            step=5,
        ),
        "fred_nfci": _hs(
            "fred_nfci", rng.normal(0.0, 0.3, size=n_sessions), freq="weekly", lag=7, step=5
        ),
        "fred_usepu_daily": _hs(
            "fred_usepu_daily",
            np.exp(4.5 + 0.3 * rng.standard_normal(n_sessions)),
            tz="GLOBAL_DAILY_NEWS",
            lag=1,
        ),
        "fred_wlemu_daily": _hs(
            "fred_wlemu_daily",
            np.exp(4.0 + 0.3 * rng.standard_normal(n_sessions)),
            tz="GLOBAL_DAILY_NEWS",
            lag=1,
        ),
        "gpr_daily": _hs(
            "gpr_daily",
            np.exp(4.6 + 0.25 * rng.standard_normal(n_sessions)),
            tz="GLOBAL_DAILY_NEWS",
            lag=1,
        ),
        "gpr_daily_act": _hs(
            "gpr_daily_act",
            np.exp(4.5 + 0.25 * rng.standard_normal(n_sessions)),
            tz="GLOBAL_DAILY_NEWS",
            lag=1,
        ),
        "gpr_daily_threat": _hs(
            "gpr_daily_threat",
            np.exp(4.6 + 0.25 * rng.standard_normal(n_sessions)),
            tz="GLOBAL_DAILY_NEWS",
            lag=1,
        ),
        "kf_us_mkt_rf": _hs("kf_us_mkt_rf", rng.normal(0.0004, 0.01, size=n_sessions)),
        "kf_us_smb": _hs("kf_us_smb", rng.normal(0.0, 0.006, size=n_sessions)),
        "kf_us_hml": _hs("kf_us_hml", rng.normal(0.0, 0.006, size=n_sessions)),
        "kf_us_rmw": _hs("kf_us_rmw", rng.normal(0.0, 0.005, size=n_sessions)),
        "kf_us_cma": _hs("kf_us_cma", rng.normal(0.0, 0.005, size=n_sessions)),
        "kf_us_mom": _hs("kf_us_mom", rng.normal(0.0, 0.008, size=n_sessions)),
        "kf_beme_hi10": _hs("kf_beme_hi10", rng.normal(0.0005, 0.011, size=n_sessions)),
        "kf_beme_lo10": _hs("kf_beme_lo10", rng.normal(0.0003, 0.011, size=n_sessions)),
        "kf_ap_mkt_rf": _hs("kf_ap_mkt_rf", rng.normal(0.0003, 0.01, size=n_sessions), tz="ASIA"),
        "kf_ap_smb": _hs("kf_ap_smb", rng.normal(0.0, 0.006, size=n_sessions), tz="ASIA"),
        "kf_ap_hml": _hs("kf_ap_hml", rng.normal(0.0, 0.006, size=n_sessions), tz="ASIA"),
        "kf_ap_rmw": _hs("kf_ap_rmw", rng.normal(0.0, 0.005, size=n_sessions), tz="ASIA"),
        "kf_ap_cma": _hs("kf_ap_cma", rng.normal(0.0, 0.005, size=n_sessions), tz="ASIA"),
        "kf_ap_mom": _hs("kf_ap_mom", rng.normal(0.0, 0.008, size=n_sessions), tz="ASIA"),
        "yf_gold": _hs(
            "yf_gold", 1800.0 * np.exp(np.cumsum(rng.normal(0.0, 0.008, size=n_sessions)))
        ),
        "yf_copper": _hs(
            "yf_copper", 3.5 * np.exp(np.cumsum(rng.normal(0.0, 0.012, size=n_sessions)))
        ),
        "fred_wti": _hs(
            "fred_wti", 70.0 * np.exp(np.cumsum(rng.normal(0.0, 0.018, size=n_sessions)))
        ),
        "fred_dexchus": _hs(
            "fred_dexchus", 6.8 * np.exp(np.cumsum(rng.normal(0.0, 0.003, size=n_sessions)))
        ),
        "yf_spy": _hs(
            "yf_spy", 400.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, size=n_sessions)))
        ),
        "yf_hyg": _hs(
            "yf_hyg", 80.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.006, size=n_sessions)))
        ),
        "yf_lqd": _hs(
            "yf_lqd", 110.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.005, size=n_sessions)))
        ),
        "yf_tlt": _hs(
            "yf_tlt", 120.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.008, size=n_sessions)))
        ),
        "yf_qqq": _hs(
            "yf_qqq", 350.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.012, size=n_sessions)))
        ),
        "yf_iwm": _hs(
            "yf_iwm", 190.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.013, size=n_sessions)))
        ),
        "yf_sse": _hs(
            "yf_sse",
            3100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.011, size=n_sessions))),
            tz="ASIA",
        ),
        "yf_szse": _hs(
            "yf_szse",
            10500.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.013, size=n_sessions))),
            tz="ASIA",
        ),
        "yf_hsi": _hs(
            "yf_hsi",
            20000.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.012, size=n_sessions))),
            tz="ASIA",
        ),
        "yf_hsce": _hs(
            "yf_hsce",
            7000.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.014, size=n_sessions))),
            tz="ASIA",
        ),
        "oecd_cli_us": _hs(
            "oecd_cli_us",
            100.0 + np.cumsum(rng.normal(0.0, 0.2, size=n_sessions)),
            freq="monthly",
            tz="GLOBAL_MONTHLY",
            lag=35,
            step=21,
        ),
        "oecd_cli_cn": _hs(
            "oecd_cli_cn",
            100.0 + np.cumsum(rng.normal(0.0, 0.25, size=n_sessions)),
            freq="monthly",
            tz="GLOBAL_MONTHLY",
            lag=35,
            step=21,
        ),
        "bis_cbpol_us": _hs(
            "bis_cbpol_us",
            2.5 + np.cumsum(rng.normal(0.0, 0.1, size=n_sessions)),
            freq="monthly",
            tz="GLOBAL_MONTHLY",
            lag=35,
            step=21,
        ),
        "bis_cbpol_cn": _hs(
            "bis_cbpol_cn",
            4.0 + np.cumsum(rng.normal(0.0, 0.08, size=n_sessions)),
            freq="monthly",
            tz="GLOBAL_MONTHLY",
            lag=35,
            step=21,
        ),
        "bis_eer_us": _hs(
            "bis_eer_us",
            100.0 + np.cumsum(rng.normal(0.0, 0.5, size=n_sessions)),
            freq="monthly",
            tz="GLOBAL_MONTHLY",
            lag=35,
            step=21,
        ),
        "bis_eer_cn": _hs(
            "bis_eer_cn",
            95.0 + np.cumsum(rng.normal(0.0, 0.5, size=n_sessions)),
            freq="monthly",
            tz="GLOBAL_MONTHLY",
            lag=35,
            step=21,
        ),
        "bis_credit_gap_us": _hs(
            "bis_credit_gap_us",
            rng.normal(0.0, 3.0, size=n_sessions),
            freq="monthly",
            tz="GLOBAL_MONTHLY",
            lag=65,
            step=63,
        ),
        "bis_credit_gap_cn": _hs(
            "bis_credit_gap_cn",
            rng.normal(2.0, 4.0, size=n_sessions),
            freq="monthly",
            tz="GLOBAL_MONTHLY",
            lag=65,
            step=63,
        ),
        "fred_cn_m2": _hs(
            "fred_cn_m2",
            1e14 * np.exp(np.linspace(0, 0.2, n_sessions)),
            freq="monthly",
            tz="GLOBAL_MONTHLY",
            lag=35,
            step=21,
        ),
    }
    for k in range(6):
        harvested[f"kf_ind49_g{k}"] = _hs(
            f"kf_ind49_g{k}", rng.normal(0.0003, 0.012, size=n_sessions)
        )

    sec_recs: dict[str, list[SecPitFilingRecord]] = {}
    if market == "US":
        for tk in tickers[n_assets // 2 : n_assets // 2 + 6]:
            recs_t: list[SecPitFilingRecord] = []
            for s_i in range(40, n_sessions - 10, 63):
                f_ep = int(epochs[s_i])
                recs_t.append(
                    SecPitFilingRecord(
                        filed_epoch=f_ep,
                        available_epoch=f_ep + 1,
                        end_epoch=f_ep - 30,
                        form="10-Q",
                        assets=1e9 * float(rng.uniform(1.0, 10.0)),
                        assets_current=4e8 * float(rng.uniform(1.0, 3.0)),
                        liabilities=5e8 * float(rng.uniform(1.0, 5.0)),
                        liabilities_current=2e8 * float(rng.uniform(1.0, 2.0)),
                        equity=4e8 * float(rng.uniform(1.0, 5.0)),
                        cash=1e8 * float(rng.uniform(1.0, 3.0)),
                    )
                )
            sec_recs[tk] = recs_t
    return panel, harvested, sec_recs


def _run_v8_causality_and_online_probes(
    *,
    panel: dict[str, Any],
    harvested: dict[str, HarvestedSeries],
    sec_records: Mapping[str, Sequence[SecPitFilingRecord]],
    market: Literal["US", "CN"],
) -> dict[str, Any]:
    """Verify `0.0` future-mutation causality & `0.0` online==batch across ALL 5 modalities."""
    t_tot, n_tot = panel["close"].shape
    t_win = min(t_tot, 180)
    n_win = min(n_tot, 48)
    sl_t = slice(t_tot - t_win, t_tot)
    sl_n = slice(0, n_win)

    dates_w = list(panel["session_dates"][sl_t])
    epochs_w = np.asarray([_iso_to_epoch_day(d) for d in dates_w], dtype=np.int32)
    tickers_w = list(panel["tickers"][sl_n])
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
        sec_r: Mapping[str, Sequence[SecPitFilingRecord]],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        reg, sh, _ = build_macro_v8_regime_features(harv, d_list, market=market)
        ch, _ = build_multiscale_candlestick_charts_v8(oo, hh, ll, cc, vv, asset_chunk_size=32)
        sec_al = align_sec_edgar_pit_to_panel(sec_r, tickers_w, ep_arr)
        fd = build_fundamentals_v8_features(
            close=cc,
            volume=vv,
            daily_shocks=sh,
            existing_fund_summary=exf,
            sec_aligned=sec_al,
            beta_window=63,
            min_obs=21,
            asset_chunk_size=32,
        )["features"]
        nw = build_news_v8_features(
            open_p=oo,
            close_p=cc,
            volume_p=vv,
            session_epochs=ep_arr,
            market=market,
            daily_shocks=sh,
            real_news_sig=rns,
            real_news_mask=rnm,
            sec_filing_day_mask=sec_al["is_filing_day"],
            asset_chunk_size=32,
        )["features"]
        return reg, ch, fd, nw

    reg_b, ch_b, fd_b, nw_b = _compute_all(
        dates_w, epochs_w, o_w, h_w, l_w, c_w, v_w, rn_w, rnm_w, ex_f_w, harvested, sec_records
    )

    # 1. Future-mutation probe: corrupt prices, news, fundamentals, macro & SEC strictly > t_cut
    o_m, h_m, l_m, c_m, v_m = o_w.copy(), h_w.copy(), l_w.copy(), c_w.copy(), v_w.copy()
    o_m[t_cut + 1 :] = np.where(np.isfinite(o_m[t_cut + 1 :]), o_m[t_cut + 1 :] * 3.7, 999.0)
    h_m[t_cut + 1 :] = np.where(np.isfinite(h_m[t_cut + 1 :]), h_m[t_cut + 1 :] * 4.3, 1200.0)
    l_m[t_cut + 1 :] = np.where(np.isfinite(l_m[t_cut + 1 :]), l_m[t_cut + 1 :] * 0.3, 100.0)
    c_m[t_cut + 1 :] = np.where(np.isfinite(c_m[t_cut + 1 :]), c_m[t_cut + 1 :] * 3.9, 950.0)
    v_m[t_cut + 1 :] *= 13.7
    rn_m = rn_w.copy()
    rn_m[t_cut + 1 :] = 7.7
    ex_f_m = {k: v.copy() for k, v in ex_f_w.items()}
    for k in (
        "equity_to_assets",
        "leverage_ratio",
        "liquidity_ratio",
        "log_assets",
        "filing_qoq_delta",
    ):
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
    sec_m: dict[str, list[SecPitFilingRecord]] = {}
    for tk, recs in sec_records.items():
        sec_m[tk] = [
            (
                SecPitFilingRecord(
                    filed_epoch=r.filed_epoch,
                    available_epoch=r.available_epoch,
                    end_epoch=r.end_epoch,
                    form=r.form,
                    assets=(r.assets * 9.0 if r.assets is not None else None),
                    equity=(r.equity * 0.1 if r.equity is not None else None),
                    liabilities=r.liabilities,
                    assets_current=r.assets_current,
                    liabilities_current=r.liabilities_current,
                    cash=r.cash,
                    revenue=r.revenue,
                    net_income=r.net_income,
                )
                if r.available_epoch > cut_epoch
                else r
            )
            for r in recs
        ]

    reg_m, ch_m, fd_m, nw_m = _compute_all(
        dates_w, epochs_w, o_m, h_m, l_m, c_m, v_m, rn_m, rnm_w, ex_f_m, harv_m, sec_m
    )
    c_reg = float(np.max(np.abs(reg_b[: t_cut + 1] - reg_m[: t_cut + 1])))
    c_ch = float(np.max(np.abs(ch_b[: t_cut + 1] - ch_m[: t_cut + 1])))
    c_fd = float(np.max(np.abs(fd_b[: t_cut + 1] - fd_m[: t_cut + 1])))
    c_nw = float(np.max(np.abs(nw_b[: t_cut + 1] - nw_m[: t_cut + 1])))
    causal_max = max(c_reg, c_ch, c_fd, c_nw)

    # 2. Online prefix == full batch equivalence (`[:t_cut + 1]`)
    ex_f_pre = {k: v[: t_cut + 1] for k, v in ex_f_w.items()}
    reg_p, ch_p, fd_p, nw_p = _compute_all(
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
        sec_records,
    )
    o_reg = float(np.max(np.abs(reg_b[: t_cut + 1] - reg_p)))
    o_ch = float(np.max(np.abs(ch_b[: t_cut + 1] - ch_p)))
    o_fd = float(np.max(np.abs(fd_b[: t_cut + 1] - fd_p)))
    o_nw = float(np.max(np.abs(nw_b[: t_cut + 1] - nw_p)))

    # 3. O(1)-memory streaming `CausalCandlestickChartState` bit-exactness vs batch charts!
    st_chart = CausalCandlestickChartState(n_assets=n_win, max_history=128, asset_chunk_size=32)
    n_stream = min(t_win, 100)
    stream_rows = np.stack(
        [st_chart.step(o_w[t], h_w[t], l_w[t], c_w[t], v_w[t]) for t in range(n_stream)], axis=0
    )
    o_ch_stream = float(np.max(np.abs(ch_b[:n_stream] - stream_rows)))

    # 4. Raster mini-chart causality probe (`[32, 15]` patch unchanged when future mutated!)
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
    raster_diff = float(np.max(np.abs(r_base - r_mut)))

    online_max = max(o_reg, o_ch, o_fd, o_nw, o_ch_stream)
    return {
        "probe_window": [int(t_win), int(n_win)],
        "t_cut": int(t_cut),
        "causality_macro_max_abs_diff": c_reg,
        "causality_charts_max_abs_diff": c_ch,
        "causality_fundamentals_max_abs_diff": c_fd,
        "causality_news_max_abs_diff": c_nw,
        "causality_raster_max_abs_diff": raster_diff,
        "causality_max_abs_diff": max(causal_max, raster_diff),
        "online_macro_max_abs_diff": o_reg,
        "online_charts_batch_prefix_diff": o_ch,
        "online_charts_o1_state_diff": o_ch_stream,
        "online_fundamentals_max_abs_diff": o_fd,
        "online_news_max_abs_diff": o_nw,
        "online_vs_batch_max_abs_diff": online_max,
        "bit_exact_causal": bool(max(causal_max, raster_diff) == 0.0),
        "bit_exact_online_parity": bool(online_max == 0.0),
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


def build_market_v8(
    *,
    market: Literal["US", "CN"],
    harvested: dict[str, HarvestedSeries],
    provenance_log: list[dict[str, Any]],
    output_root: Path,
    cache_dir: Path,
    d3_root: Path | None,
    external_root: Path | None,
    materialization_root: Path | None,
    offline: bool,
    strict_fail_on_2024: bool,
    sec_max_tickers: int,
    sec_user_agent: str,
    skip_sec_edgar: bool,
    skip_existing_redundancy: bool,
    synthetic: bool,
) -> dict[str, Any]:
    """Execute Wave-8A 5-modality gap closure, validation, and materialization for one market."""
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
        out_dir, [materialization_root, d3_root, d3_mkt, external_root, ext_mkt]
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    sec_records: dict[str, list[SecPitFilingRecord]] = {}
    sec_stats: dict[str, Any] = {"enabled": False, "n_tickers_with_pre2024_pit_filings": 0}

    if synthetic:
        panel, harvested, sec_records = _build_synthetic_panel_v8(mkt)
        sec_stats = {
            "enabled": bool(mkt == "US"),
            "synthetic": True,
            "n_tickers_with_pre2024_pit_filings": len(sec_records),
            "total_pre2024_filings": int(sum(len(v) for v in sec_records.values())),
        }
    else:
        print(f"[{mkt}] Loading read-only OHLCV + native 5-modality baseline...", flush=True)
        panel = _load_full_panel_readonly(
            market=mkt,
            d3_market_dir=d3_mkt,
            materialization_root=materialization_root,
            strict_fail_on_2024=strict_fail_on_2024,
        )
        if mkt == "US" and not skip_sec_edgar:
            sec_cache = cache_dir / "sec_edgar"
            n_miss_f = len(panel["missing_fund_tickers"])
            print(
                f"[{mkt}] Harvesting SEC EDGAR public PIT companyfacts (filed+1d) for "
                f"{n_miss_f} missing-fund US tickers (cap={sec_max_tickers})...",
                flush=True,
            )
            sec_harv = SecEdgarPitHarvester(
                cache_dir=sec_cache,
                offline=offline,
                user_agent=sec_user_agent,
                max_rps=7.0,
                strict_fail_on_2024=strict_fail_on_2024,
            )
            sec_records, sec_stats = sec_harv.harvest_tickers_pit(
                panel["missing_fund_tickers"],
                max_tickers=int(sec_max_tickers),
            )
            sec_stats["enabled"] = True
            n_rec_tk = sec_stats["n_tickers_with_pre2024_pit_filings"]
            n_rec_fl = sec_stats["total_pre2024_filings"]
            n_sec_drp = sec_stats["n_sealed_2024_dropped"]
            print(
                f"[{mkt}] SEC EDGAR PIT harvest: {n_rec_tk} previously-missing tickers "
                f"recovered ({n_rec_fl} pre-2024 filings, {n_sec_drp} >=2024 dropped)!",
                flush=True,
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

    # --- Modality 4: Expanded Macro/Regime `[T, 44]` ---
    print(
        f"[{mkt}] Building Modality 4 — Expanded Macro/Regime [{t_len}, {MACRO_V8_REGIME_DIM}]...",
        flush=True,
    )
    macro_44, daily_shocks, macro_cov = build_macro_v8_regime_features(
        harvested, session_dates, market=mkt
    )

    # --- Materialize memmaps under bounded RAM ---
    charts_path = out_dir / "charts_v8_features.npy"
    fund_path = out_dir / "fundamentals_v8_features.npy"
    news_path = out_dir / "news_v8_features.npy"
    macro_path = out_dir / "macro_v8_regime_features.npy"
    masks_path = out_dir / "modality_observed_masks_v8.npy"
    stale_path = out_dir / "fundamental_staleness_days_v8.npy"
    raster_path = out_dir / f"charts_raster_sample_{mkt}.npz"
    idx_path = out_dir / f"universe_index_{mkt}.npz"
    manifest_path = out_dir / f"master_v8_manifest_{mkt}.json"
    gate_path = out_dir / f"master_v8_prefit_gate_{mkt}.json"

    # --- Modality 1: Multi-Scale Candlestick Charts `[T, N, 16]` (0% missing!) ---
    print(
        f"[{mkt}] Building Modality 1 — Candlestick Charts [{t_len}, {n_a}, {CHART_V8_DIM}]...",
        flush=True,
    )
    charts_mm = np.lib.format.open_memmap(
        charts_path, mode="w+", dtype=np.float32, shape=(t_len, n_a, CHART_V8_DIM)
    )
    _, chart_obs_m = build_multiscale_candlestick_charts_v8(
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

    # --- Modality 2: Honest Dual-Track PIT Fundamentals `[T, N, 12]` ---
    print(
        f"[{mkt}] Building Modality 2 — PIT Fundamentals [{t_len}, {n_a}, {FUNDAMENTAL_V8_DIM}]...",
        flush=True,
    )
    sec_aligned = align_sec_edgar_pit_to_panel(sec_records, tickers, session_epochs)
    fund_mm = np.lib.format.open_memmap(
        fund_path, mode="w+", dtype=np.float32, shape=(t_len, n_a, FUNDAMENTAL_V8_DIM)
    )
    fund_res = build_fundamentals_v8_features(
        close=panel["close"],
        volume=panel["volume"],
        daily_shocks=daily_shocks,
        existing_fund_summary=panel["existing_fund_summary"],
        sec_aligned=sec_aligned,
        beta_window=252,
        min_obs=42,
        asset_chunk_size=512,
        out_memmap=fund_mm,
    )
    _release_mmap_pages(fund_mm)
    real_fund_obs = fund_res["real_observed_mask"]
    sec_recov_mask = fund_res["sec_recovered_mask"]
    fund_stale_days = fund_res["staleness_days"]

    # --- Modality 3: Causal News / Event / Shock `[T, N, 8]` ---
    print(
        f"[{mkt}] Building Modality 3 — News / Shock / FOMC [{t_len}, {n_a}, {NEWS_V8_DIM}]...",
        flush=True,
    )
    news_mm = np.lib.format.open_memmap(
        news_path, mode="w+", dtype=np.float32, shape=(t_len, n_a, NEWS_V8_DIM)
    )
    news_res = build_news_v8_features(
        open_p=panel["open"],
        close_p=panel["close"],
        volume_p=panel["volume"],
        session_epochs=session_epochs,
        market=mkt,
        daily_shocks=daily_shocks,
        real_news_sig=panel["real_news_sig"],
        real_news_mask=panel["before_news_mask"],
        sec_filing_day_mask=sec_aligned["is_filing_day"],
        asset_chunk_size=512,
        out_memmap=news_mm,
    )
    _release_mmap_pages(news_mm)
    real_news_obs = news_res["real_observed_mask"]

    # Save Modality 4 macro regime & honest binary masks `[T, N, 5]` (MODEL_MODALITY_ORDER!)
    # Order: 0=prices, 1=real_pit_fundamentals, 2=macro, 3=real_news, 4=charts
    macro_sess_obs = np.any(macro_44 != 0.0, axis=1)
    obs_masks = np.zeros((t_len, n_a, 5), dtype=np.uint8)
    obs_masks[:, :, 0] = active_m.astype(np.uint8)
    obs_masks[:, :, 1] = real_fund_obs.astype(np.uint8)
    obs_masks[:, :, 2] = (active_m & macro_sess_obs[:, None]).astype(np.uint8)
    obs_masks[:, :, 3] = real_news_obs.astype(np.uint8)
    obs_masks[:, :, 4] = chart_obs_m.astype(np.uint8)

    np.save(macro_path, np.ascontiguousarray(macro_44, dtype=np.float32))
    np.save(masks_path, np.ascontiguousarray(obs_masks, dtype=np.uint8))
    np.save(stale_path, np.ascontiguousarray(fund_stale_days, dtype=np.float32))

    # --- Bit-Exact Causality (0.0) & Online == Batch Parity (0.0) Probes ---
    print(f"[{mkt}] Running bit-exact causality (0.0) & online==batch (0.0) probes...", flush=True)
    probe = _run_v8_causality_and_online_probes(
        panel=panel, harvested=harvested, sec_records=sec_records, market=mkt
    )

    # --- Optional Redundancy Audit vs Existing D3 (33) + NoisePurity (16) + Wave-7J (12) ---
    d3_mm = np_mm = ext_mm = None
    d3_names = np_names = ext_names = None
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
                ext_f = ext_man.get("asset_memmap_file")
                if ext_f and (ext_mkt / ext_f).is_file():
                    ext_mm = np.load(ext_mkt / ext_f, mmap_mode="r")
                    ext_names = list(ext_man["asset_feature_names"])

    print(
        f"[{mkt}] Running train-only pre-fit validation gate (ADF+KPSS, |r|<0.85, IC decay)...",
        flush=True,
    )
    prefit_gate = run_master_v8_prefit_gate(
        market=mkt,
        charts_v8=charts_mm,
        fundamentals_v8=fund_mm,
        news_v8=news_mm,
        macro_v8_regime=macro_44,
        close=panel["close"],
        targets=panel["target"],
        existing_d3_features=d3_mm,
        existing_d3_names=d3_names,
        existing_np_features=np_mm,
        existing_np_names=np_names,
        existing_ext_asset_features=ext_mm,
        existing_ext_asset_names=ext_names,
        causality_max_abs_diff=probe["causality_max_abs_diff"],
        online_vs_batch_max_abs_diff=probe["online_vs_batch_max_abs_diff"],
    )

    # --- Exact Before -> After 5-Modality Completeness Audit (100% Honest!) ---
    def _any_nonzero_active_pct(mm_arr: np.ndarray, cols: Sequence[int] | None = None) -> float:
        nz = 0
        for s0 in range(0, t_len, 256):
            s1 = min(s0 + 256, t_len)
            sl = mm_arr[s0:s1] if cols is None else mm_arr[s0:s1, :, list(cols)]
            nz += int((np.any(sl != 0.0, axis=-1) & active_m[s0:s1]).sum())
        return round(100.0 * float(nz) / float(active_cnt), 2)

    before_charts_pct = round(
        100.0 * float((panel["before_charts_mask"] & active_m).sum()) / float(active_cnt), 2
    )
    after_charts_real_pct = round(
        100.0 * float((chart_obs_m & active_m).sum()) / float(active_cnt), 2
    )
    after_charts_nz_pct = _any_nonzero_active_pct(charts_mm)

    before_fund_real_pct = round(
        100.0 * float((panel["before_fund_mask"] & active_m).sum()) / float(active_cnt), 2
    )
    after_fund_real_pct = round(
        100.0 * float((real_fund_obs & active_m).sum()) / float(active_cnt), 2
    )
    sec_recovered_rows_pct = round(
        100.0 * float((sec_recov_mask & active_m).sum()) / float(active_cnt), 2
    )
    after_fund_gap_filled_pct = _any_nonzero_active_pct(fund_mm, cols=[5, 6, 7, 8, 9, 10, 11])

    before_news_real_pct = round(
        100.0 * float((panel["before_news_mask"] & active_m).sum()) / float(active_cnt), 2
    )
    after_news_real_pct = round(
        100.0 * float((real_news_obs & active_m).sum()) / float(active_cnt), 2
    )
    after_news_gap_filled_pct = _any_nonzero_active_pct(news_mm)

    bm_fin = panel["before_macro_obs_frac"][np.isfinite(panel["before_macro_obs_frac"])]
    before_macro_ind_pct = round(100.0 * float(bm_fin.mean()), 2) if len(bm_fin) > 0 else 0.0
    after_macro_44_pct = float(macro_cov["macro_44_mean_nonzero_pct"])

    completeness_5mod = {
        "active_stock_sessions": int(active_cnt),
        "total_panel_cells": int(t_len * n_a),
        "prices": {
            "before_observed_pct": 100.0,
            "after_observed_pct": 100.0,
            "after_missing_pct": 0.0,
        },
        "charts": {
            "before_encoded_v31_observed_pct": before_charts_pct,
            "before_missing_pct": round(100.0 - before_charts_pct, 2),
            "after_real_candlestick_observed_pct": after_charts_real_pct,
            "after_nonzero_active_pct": after_charts_nz_pct,
            "after_missing_pct": round(100.0 - after_charts_real_pct, 2),
            "before_tickers_with_charts": int(panel["before_charts_mask"].any(axis=0).sum()),
            "after_tickers_with_charts": int(chart_obs_m.any(axis=0).sum()),
        },
        "fundamentals": {
            "before_real_pit_observed_pct": before_fund_real_pct,
            "before_real_pit_missing_pct": round(100.0 - before_fund_real_pct, 2),
            "after_real_pit_observed_pct": after_fund_real_pct,
            "sec_edgar_newly_recovered_rows_pct": sec_recovered_rows_pct,
            "before_tickers_with_real_pit": int(panel["before_fund_mask"].any(axis=0).sum()),
            "after_tickers_with_real_pit": int(real_fund_obs.any(axis=0).sum()),
            "after_causal_dual_track_gap_filled_pct": after_fund_gap_filled_pct,
            "after_dual_track_missing_pct": round(100.0 - after_fund_gap_filled_pct, 2),
            "honest_observed_mask_enforced": True,
        },
        "news": {
            "before_real_news_observed_pct": before_news_real_pct,
            "before_real_news_missing_pct": round(100.0 - before_news_real_pct, 2),
            "after_real_news_plus_sec_events_pct": after_news_real_pct,
            "after_causal_gap_filled_pct": after_news_gap_filled_pct,
            "after_gap_filled_missing_pct": round(100.0 - after_news_gap_filled_pct, 2),
            "n_scheduled_fomc_sessions": int(news_res["n_scheduled_fomc_sessions"]),
            "honest_observed_mask_enforced": True,
        },
        "macro": {
            "before_v31_mean_indicator_observed_pct": before_macro_ind_pct,
            "before_v31_mean_indicator_missing_pct": round(100.0 - before_macro_ind_pct, 2),
            "after_macro_v8_44_mean_nonzero_pct": after_macro_44_pct,
            "after_macro_v8_44_missing_pct": round(100.0 - after_macro_44_pct, 2),
            "after_session_coverage_pct": round(100.0 * float(macro_sess_obs.mean()), 2),
        },
    }

    # --- Immutable Master v8 SHA-256 ---
    dataset_sha256 = compute_master_v8_dataset_sha256(
        market=mkt,
        charts_v8=charts_mm,
        fundamentals_v8=fund_mm,
        news_v8=news_mm,
        macro_v8_regime=macro_44,
        modality_observed_masks=obs_masks,
        fundamental_staleness_days=fund_stale_days,
        session_dates=session_dates,
        tickers=tickers,
    )
    for mm_ref in (charts_mm, fund_mm, news_mm, d3_mm, np_mm, ext_mm):
        _release_mmap_pages(mm_ref)
    del charts_mm, fund_mm, news_mm, d3_mm, np_mm, ext_mm
    gc.collect()

    gate_path.write_text(json.dumps(prefit_gate, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    gates_ok = bool(prefit_gate["gates_passed"])
    if not gates_ok:
        for p in (charts_path, fund_path, news_path, macro_path, masks_path, stale_path, idx_path):
            if p.exists():
                p.unlink()
        raise RuntimeError(
            f"[{mkt}] FAIL-CLOSED: Master v8 pre-fit gate failed! See diagnostic: {gate_path}"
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
    manifest = {
        "schema_version": MASTER_V8_SCHEMA_VERSION,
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
        "chart_n_features": CHART_V8_DIM,
        "chart_feature_names": list(CHART_V8_NAMES),
        "chart_feature_groups": {k: list(v) for k, v in CHART_V8_GROUPS.items()},
        "fundamental_n_features": FUNDAMENTAL_V8_DIM,
        "fundamental_feature_names": list(FUNDAMENTAL_V8_NAMES),
        "fundamental_feature_groups": {k: list(v) for k, v in FUNDAMENTAL_V8_GROUPS.items()},
        "news_n_features": NEWS_V8_DIM,
        "news_feature_names": list(NEWS_V8_NAMES),
        "news_feature_groups": {k: list(v) for k, v in NEWS_V8_GROUPS.items()},
        "macro_regime_n_features": MACRO_V8_REGIME_DIM,
        "macro_regime_feature_names": list(MACRO_V8_REGIME_NAMES),
        "macro_regime_feature_groups": {
            **{k: list(v) for k, v in EXTERNAL_REGIME_GROUPS.items()},
            **{k: list(v) for k, v in MACRO_V8_NEW_REGIME_GROUPS.items()},
        },
        "total_asset_features": MASTER_V8_ASSET_DIM,
        "total_v8_features": MASTER_V8_ASSET_DIM + MACRO_V8_REGIME_DIM,
        "files": {
            "charts_v8": charts_path.name,
            "fundamentals_v8": fund_path.name,
            "news_v8": news_path.name,
            "macro_v8_regime": macro_path.name,
            "modality_observed_masks": masks_path.name,
            "fundamental_staleness_days": stale_path.name,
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
            "regime_adf_pass_count": prefit_gate["regime_adf_pass_count"],
            "regime_adf_kpss_pass_count": prefit_gate["regime_adf_kpss_pass_count"],
            "asset_adf_pass_count": prefit_gate["asset_adf_pass_count"],
            "asset_adf_kpss_pass_count": prefit_gate["asset_adf_kpss_pass_count"],
            "max_internal_regime_corr": prefit_gate["max_internal_regime_corr"],
            "max_internal_asset_corr": prefit_gate["max_internal_asset_corr"],
            "max_abs_corr_vs_existing": prefit_gate["max_abs_corr_vs_existing"],
            "most_correlated_existing_pair": prefit_gate["most_correlated_existing_pair"],
            "max_abs_train_ic_h1": prefit_gate["max_abs_train_ic_h1"],
        },
        "completeness_5_modalities": completeness_5mod,
        "macro_coverage_summary": macro_cov,
        "sec_edgar_harvest_summary": sec_stats,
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

    max_r_ex = prefit_gate["max_abs_corr_vs_existing"]
    c_diff = probe["causality_max_abs_diff"]
    o_diff = probe["online_vs_batch_max_abs_diff"]
    print(
        f"[{mkt}] MASTER v8 DONE in {elapsed_s:.1f}s | sha256={dataset_sha256[:12]} | "
        f"Charts={after_charts_real_pct}% | "
        f"Fund(real={before_fund_real_pct}%->{after_fund_real_pct}%, "
        f"dual={after_fund_gap_filled_pct}%) | "
        f"News(real={before_news_real_pct}%->{after_news_real_pct}%, "
        f"gap={after_news_gap_filled_pct}%) | Macro44={after_macro_44_pct}% | "
        f"max|r|={max_r_ex} | causal={c_diff} | online={o_diff} | "
        f"peak_rss={_peak_rss_gb()}GB | MemAvail={_mem_available_gib()}GiB",
        flush=True,
    )
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build & fail-closed verify Master v8 5-Modality Dataset (< 2024)."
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
        help="Writable output directory (outside read-only source trees and outside git repo).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Primary raw download cache dir (defaults to <output-dir>/_raw_cache_v8).",
    )
    parser.add_argument(
        "--secondary-cache-dir",
        type=Path,
        default=None,
        help="Optional read-only Wave-7J _raw_cache directory to reuse already-downloaded files.",
    )
    parser.add_argument(
        "--d3-dir",
        type=Path,
        default=None,
        help="Optional read-only full_d3_noise_purity dir containing {US,CN}/universe_index_*.npz.",
    )
    parser.add_argument(
        "--external-dir",
        type=Path,
        default=None,
        help="Optional read-only Wave-7J external_multimodal_data dir for redundancy audit.",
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
        "--sec-max-tickers",
        type=int,
        default=700,
        help="Max missing-fund US tickers to harvest from SEC EDGAR companyfacts (0=all).",
    )
    parser.add_argument(
        "--sec-user-agent",
        type=str,
        default="MARS-TITAN-AcademicResearch/1.0 (research@mars-titan.edu)",
        help="Compliant SEC EDGAR Fair-Access User-Agent header.",
    )
    parser.add_argument(
        "--skip-sec-edgar",
        action="store_true",
        help="Skip SEC EDGAR harvest (use existing PIT filings + causal proxies only).",
    )
    parser.add_argument(
        "--skip-existing-redundancy",
        action="store_true",
        help="Skip cross-block correlation audit against D3/NoisePurity/Wave-7J memmaps.",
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
        args.cache_dir if args.cache_dir is not None else (args.output_dir / "_raw_cache_v8")
    )

    if args.synthetic:
        harvested: dict[str, HarvestedSeries] = {}
        prov_log: list[dict[str, Any]] = []
    else:
        print(
            f"Harvesting Wave-8A extended public catalog (offline={args.offline}, "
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
            f"Extended public catalog harvest complete: {n_ok}/{len(prov_log)} sources OK, "
            f"{len(harvested)} sealed pre-2024 series ready ({n_fail} optional failed/empty).",
            flush=True,
        )

    for mkt_raw in args.markets:
        mkt = validate_market_fm8(mkt_raw)
        build_market_v8(
            market=mkt,
            harvested=harvested,
            provenance_log=prov_log,
            output_root=args.output_dir,
            cache_dir=cache_dir,
            d3_root=args.d3_dir,
            external_root=args.external_dir,
            materialization_root=mat_root,
            offline=bool(args.offline),
            strict_fail_on_2024=bool(args.strict_fail_on_2024),
            sec_max_tickers=int(args.sec_max_tickers),
            sec_user_agent=str(args.sec_user_agent),
            skip_sec_edgar=bool(args.skip_sec_edgar),
            skip_existing_redundancy=bool(args.skip_existing_redundancy),
            synthetic=bool(args.synthetic),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
