"""Master Multimodal Fusion v10 SOTA (Dataset A: Modern 2000-2023 + Dataset B: Century 1926-2023).

Strictly non-synthetic, zero-leakage, fail-closed fusion of:
  - Zero-Fault Master v9 Core (Charts 16d + PIT Fundamentals 12d + News 8d + Macro 44d + Daily v9)
  - V10-A: Real 1m..4h Intraday Microstructure (rv_5m, skew_5m, open/close 30m, VWAP, ext vol)
  - V10-B: 3-Level Categorized Financial News + Leave-One-Out Sector Peer Spillover (FNSPID 15.7M,
           Bloomberg 446K, Reuters 105K, S&P500 Earnings Transcripts, FOMC, CN CLS/Jinshi,
           Eastmoney 810-Stock Broker Research) shifted after-hours (`>= 16:00 ET / 15:00 CST`)
  - V10-C: Government Policy (12-Cat EPU, 45-Cat EMV, China Mainland EPU/TPU, GPR 1900+) +
           Kenneth French 49-Industry dispersion + strictly causal trailing 252-day sector-to-policy
           beta propagation (`beta_{sector, policy}(t-1) * policy_shock(t)`).

Emits:
  - Dataset A (`master_multimodal_v10_sota_v1`): drop-in for all 29 models across F1..F5,
    strictly `< 2024-01-01`, `[-8, 8]` smooth tanh bounds (0 wall-clips, 0 NaN/Inf), train-only
    deduplicated (`max|r| < 0.85`), plus `feature_taxonomy_v10_{MKT}.json`.
  - Dataset B (`century_pre2000_panel_v10`): strictly `< 2000-01-01` (US) / `< 2006-01-01` (CN)
    century pre-training panel combining 1926-1999 zero-survivorship CRSP portfolios + 1962-1999 US
    equities + 1992-1999 delisted-inclusive 1m tape / 1990-2005 CN equities with exact era boundary.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from mars_titan.data.financial_news_lake_v10 import (
    assign_causal_effective_session,
    parse_news_timestamps_utc,
)
from mars_titan.data.hierarchical_news_sector_engine_v10 import (
    CANONICAL_SECTORS,
    SECTOR_TO_ID,
    classify_headline_multilevel,
)
from mars_titan.data.multimodal_gap_filler_v8_sota import (
    MASTER_V10_SCHEMA_VERSION,
    PRE_2024_EPOCH_DAY_LIMIT,
    validate_market_fm8,
)

V10_REGIME_NAMES: tuple[str, ...] = (
    "v10_pol_monetary_z",
    "v10_pol_fiscal_tax_z",
    "v10_pol_trade_tariff_z",
    "v10_pol_regulation_z",
    "v10_pol_geopolitics_gpr_z",
    "v10_emv_macro_inflation_z",
    "v10_emv_sector_policy_z",
    "v10_pol_cn_or_global_epu_z",
    "v10_kf_ind49_dispersion_z",
    "v10_kf_ind49_spread_z",
)

V10_ASSET_NAMES: tuple[str, ...] = (
    # Block V10-A: Real 1m..4h Intraday Microstructure (8)
    "v10_rv_5m_z",
    "v10_intraday_skew_5m",
    "v10_open_30m_ret_z",
    "v10_close_30m_ret_z",
    "v10_vwap_close_spread_z",
    "v10_ext_volume_share_z",
    "v10_intraday_hl_log_range_z",
    "v10_has_intraday_mask",
    # Block V10-B: 3-Level Categorized News + Leave-One-Out Sector Peer Spillover (13)
    "v10_firm_sent_1d",
    "v10_firm_sent_5d_ema",
    "v10_firm_news_surge_z",
    "v10_firm_earnings_cat_5d",
    "v10_firm_analyst_cat_5d",
    "v10_firm_reg_legal_cat_5d",
    "v10_firm_mna_prod_cat_5d",
    "v10_has_firm_news_mask",
    "v10_sector_peer_sent_1d",
    "v10_sector_peer_sent_5d_ema",
    "v10_sector_peer_surge_z",
    "v10_sector_peer_reg_alert_5d",
    "v10_sector_wire_macro_sent_1d",
    # Block V10-C: Canonical Sector Relative Momentum & Causal Sector-Policy Beta Impact (5)
    "v10_sector_rel_ret_5d",
    "v10_sector_rel_ret_20d",
    "v10_causal_beta_monetary_impact",
    "v10_causal_beta_trade_impact",
    "v10_causal_beta_gpr_impact",
)


def smooth_bound_fp32(x: np.ndarray, limit: float = 8.0) -> np.ndarray:
    """Smooth monotone [-limit, limit] squash with ZERO NaN/Inf and ZERO hard wall-clips."""
    arr = np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return (float(limit) * np.tanh(arr / float(limit))).astype(np.float32, copy=False)


def causal_expanding_zscore_1d(x: np.ndarray, min_obs: int = 20, limit: float = 8.0) -> np.ndarray:
    """Strictly causal 1D expanding/rolling z-score using ONLY information <= t."""
    vals = np.asarray(x, dtype=np.float64)
    out = np.zeros(len(vals), dtype=np.float32)
    s = pd.Series(vals)
    mu = s.expanding(min_periods=min_obs).mean().to_numpy(dtype=np.float64)
    sd = s.expanding(min_periods=min_obs).std(ddof=0).to_numpy(dtype=np.float64)
    ok = np.isfinite(vals) & np.isfinite(mu) & np.isfinite(sd) & (sd > 1e-8)
    z = np.zeros(len(vals), dtype=np.float64)
    z[ok] = (vals[ok] - mu[ok]) / sd[ok]
    out[:] = smooth_bound_fp32(z, limit=limit)
    return out


def causal_cross_sectional_zscore_2d(
    mat: np.ndarray,
    obs_mask: np.ndarray,
    limit: float = 8.0,
) -> np.ndarray:
    """Per-day cross-sectional z-score strictly over observed stocks (0 where unobserved)."""
    t_len, n_a = mat.shape
    out = np.zeros((t_len, n_a), dtype=np.float32)
    for t in range(t_len):
        m = obs_mask[t] & np.isfinite(mat[t])
        cnt = int(m.sum())
        if cnt < 3:
            continue
        v = mat[t, m].astype(np.float64)
        mu = float(np.mean(v))
        sd = float(np.std(v))
        if sd > 1e-8:
            out[t, m] = smooth_bound_fp32((v - mu) / sd, limit=limit)
    return out


def compute_causal_sector_policy_betas(
    sector_daily_returns: np.ndarray,
    policy_shocks: np.ndarray,
    window: int = 252,
    min_obs: int = 40,
) -> np.ndarray:
    """Strictly causal rolling beta_{s, p}(t-1) * policy_shock_p(t) with ZERO lookahead.

    Args:
        sector_daily_returns: [T, S] daily mean return of each canonical sector s.
        policy_shocks: [T, P] strictly causal standardized policy shocks.
    Returns:
        impacts: [T, S, P] FP32 smooth-bounded causal impact at day t using beta fitted on <= t-1.
    """
    t_len, n_sec = sector_daily_returns.shape
    n_pol = policy_shocks.shape[1]
    out = np.zeros((t_len, n_sec, n_pol), dtype=np.float32)
    ret = np.nan_to_num(sector_daily_returns.astype(np.float64), nan=0.0)
    pol = np.nan_to_num(policy_shocks.astype(np.float64), nan=0.0)
    # Rolling covariance / variance lagged 1d: beta(t-1) = Cov(r, p) / Var(p)
    for p_idx in range(n_pol):
        ps = pd.Series(pol[:, p_idx])
        p_var = ps.rolling(window=window, min_periods=min_obs).var(ddof=0).shift(1).to_numpy()
        for s_idx in range(n_sec):
            rs = pd.Series(ret[:, s_idx])
            cov = rs.rolling(window=window, min_periods=min_obs).cov(ps).shift(1).to_numpy()
            ok = np.isfinite(cov) & np.isfinite(p_var) & (p_var > 1e-6)
            beta = np.zeros(t_len, dtype=np.float64)
            beta[ok] = np.clip(cov[ok] / p_var[ok], -3.0, 3.0)
            impact = beta * pol[:, p_idx]
            # Standardize causally so scale matches other features
            out[:, s_idx, p_idx] = causal_expanding_zscore_1d(impact, min_obs=min_obs, limit=8.0)
    return out


def _align_asof_series_to_dates(
    session_dates: list[str],
    df: pd.DataFrame,
    date_col: str,
    val_col: str,
) -> np.ndarray:
    """Strictly causal backward as-of merge (`available_date <= session_date`)."""
    t_len = len(session_dates)
    out = np.full(t_len, np.nan, dtype=np.float64)
    if df.empty or date_col not in df.columns or val_col not in df.columns:
        return out
    sub = df[[date_col, val_col]].copy()
    sub[date_col] = pd.to_datetime(sub[date_col], errors="coerce")
    sub[val_col] = pd.to_numeric(sub[val_col], errors="coerce")
    sub = sub.dropna().sort_values(date_col).drop_duplicates(subset=[date_col], keep="last")
    if sub.empty:
        return out
    target = pd.DataFrame({"_dt": pd.to_datetime(session_dates)})
    merged = pd.merge_asof(target, sub, left_on="_dt", right_on=date_col, direction="backward")
    return merged[val_col].to_numpy(dtype=np.float64)


def _load_v10_regime_features(
    session_dates: list[str],
    lake_v10_dir: Path,
    market: str,
) -> tuple[np.ndarray, dict[str, float]]:
    """Build [T, 10] strictly causal Government Policy, 45-EMV, GPR & KF-49 Sector Dispersion."""
    t_len = len(session_dates)
    pol_dir = lake_v10_dir / "hierarchical_news_sector" / "government_policy_emv"
    cent_dir = lake_v10_dir / "century_pre2000" / "US"

    def _read_p(p: Path) -> pd.DataFrame:
        return pq.read_table(p).to_pandas() if p.exists() else pd.DataFrame()

    cat_epu = _read_p(pol_dir / "us_categorical_epu_1985.parquet")
    emv = _read_p(pol_dir / "us_emv_45cat_1985.parquet")
    cn_epu = _read_p(pol_dir / "cn_mainland_epu_1949.parquet")
    gl_epu = _read_p(pol_dir / "global_epu_1997.parquet")
    gpr_d = _read_p(cent_dir / "century_news_1900" / "gpr_daily_1985.parquet")
    kf_ind = _read_p(cent_dir / "crsp_portfolios_1926" / "ind49_daily_1926.parquet")

    raw_cols: list[np.ndarray] = []

    def _col_like(df: pd.DataFrame, sub_tok: str) -> str:
        for c in df.columns:
            if sub_tok in c.lower():
                return str(c)
        return ""

    # 0. Monetary policy uncertainty (strictly lagged 1m via available_from_date)
    raw_cols.append(
        _align_asof_series_to_dates(
            session_dates, cat_epu, "available_from_date", _col_like(cat_epu, "monetary")
        )
    )
    # 1. Fiscal / Tax policy uncertainty
    raw_cols.append(
        _align_asof_series_to_dates(
            session_dates, cat_epu, "available_from_date", _col_like(cat_epu, "fiscal")
        )
    )
    # 2. Trade / Tariff policy uncertainty (CN uses China Mainland TPU; US uses US Trade EPU!)
    if market == "CN" and "cn_trade_policy_unc" in cn_epu.columns:
        raw_cols.append(
            _align_asof_series_to_dates(
                session_dates, cn_epu, "available_from_date", "cn_trade_policy_unc"
            )
        )
    else:
        raw_cols.append(
            _align_asof_series_to_dates(
                session_dates, cat_epu, "available_from_date", _col_like(cat_epu, "trade")
            )
        )
    # 3. Regulation & financial regulation uncertainty
    raw_cols.append(
        _align_asof_series_to_dates(
            session_dates, cat_epu, "available_from_date", _col_like(cat_epu, "regulation")
        )
    )
    # 4. Daily Geopolitical Risk (Caldara & Iacoviello GPR daily)
    #    Strict timezone causality: US/UK daily GPR closes 13-14h AFTER CN 07:00 UTC close,
    #    so for CN shift availability forward by +1 calendar day (strictly t_US -> t+1_CN!).
    gpr_arr = np.full(t_len, np.nan, dtype=np.float64)
    if not gpr_d.empty:
        dcol = next((c for c in gpr_d.columns if "date" in c.lower() or "day" in c.lower()), "")
        vcol = next((c for c in gpr_d.columns if c.upper() in ("GPRD", "GPRD_ACT", "GPR")), "")
        if dcol and vcol:
            tmp = gpr_d[[dcol, vcol]].copy()
            # Handle YYYYMMDD integers if present
            if pd.api.types.is_numeric_dtype(tmp[dcol].dtype):
                s_dt = tmp[dcol].fillna(0).astype(np.int64).astype(str)
                tmp["_d"] = (
                    s_dt.str.slice(0, 4) + "-" + s_dt.str.slice(4, 6) + "-" + s_dt.str.slice(6, 8)
                )
            else:
                tmp["_d"] = tmp[dcol].astype(str).str.slice(0, 10)
            if market.upper() == "CN":
                tmp["_d"] = (
                    pd.to_datetime(tmp["_d"], errors="coerce") + pd.Timedelta(days=1)
                ).dt.strftime("%Y-%m-%d")
            gpr_arr = _align_asof_series_to_dates(session_dates, tmp, "_d", vcol)
    raw_cols.append(gpr_arr)

    # 5. Newspaper EMV Macro + Inflation + Rates composite
    emv_inf = _align_asof_series_to_dates(
        session_dates, emv, "available_from_date", _col_like(emv, "inflation")
    )
    emv_rate = _align_asof_series_to_dates(
        session_dates, emv, "available_from_date", _col_like(emv, "interest_rates")
    )
    raw_cols.append(0.5 * (np.nan_to_num(emv_inf) + np.nan_to_num(emv_rate)))

    # 6. Newspaper EMV Policy-Related tracker
    raw_cols.append(
        _align_asof_series_to_dates(
            session_dates, emv, "available_from_date", _col_like(emv, "policy_related")
        )
    )

    # 7. China Mainland EPU (for CN) or Global EPU (for US)
    if market == "CN" and "cn_mainland_epu" in cn_epu.columns:
        raw_cols.append(
            _align_asof_series_to_dates(
                session_dates, cn_epu, "available_from_date", "cn_mainland_epu"
            )
        )
    else:
        raw_cols.append(
            _align_asof_series_to_dates(
                session_dates, gl_epu, "available_from_date", _col_like(gl_epu, "gepu")
            )
        )

    # 8 & 9. Kenneth French 49-Industry daily cross-sectional dispersion & top-bottom spread
    #    Strict timezone causality: US close (20:00/21:00 UTC) is 13-14h AFTER CN close
    #    (07:00 UTC), so for CN shift availability strictly forward by +1 calendar day!
    disp_arr = np.full(t_len, np.nan, dtype=np.float64)
    spr_arr = np.full(t_len, np.nan, dtype=np.float64)
    if not kf_ind.empty and "date" in kf_ind.columns:
        val_cols = [c for c in kf_ind.columns if c not in ("date", "era")]
        mat = kf_ind[val_cols].to_numpy(dtype=np.float64)
        kf_avail = kf_ind["date"]
        if market.upper() == "CN":
            kf_avail = (
                pd.to_datetime(kf_ind["date"], errors="coerce") + pd.Timedelta(days=1)
            ).dt.strftime("%Y-%m-%d")
        tmp_kf = pd.DataFrame(
            {
                "date": kf_avail,
                "disp": np.nanstd(mat, axis=1),
                "spread": np.nanpercentile(mat, 90, axis=1) - np.nanpercentile(mat, 10, axis=1),
            }
        )
        disp_arr = _align_asof_series_to_dates(session_dates, tmp_kf, "date", "disp")
        spr_arr = _align_asof_series_to_dates(session_dates, tmp_kf, "date", "spread")
    raw_cols.append(disp_arr)
    raw_cols.append(spr_arr)

    reg_out = np.zeros((t_len, len(V10_REGIME_NAMES)), dtype=np.float32)
    cov_stats: dict[str, float] = {}
    for j, arr in enumerate(raw_cols):
        cov_stats[V10_REGIME_NAMES[j]] = round(100.0 * float(np.isfinite(arr).mean()), 2)
        reg_out[:, j] = causal_expanding_zscore_1d(arr, min_obs=20, limit=8.0)
    return reg_out, cov_stats


def _load_v10_intraday_microstructure(
    session_dates: list[str],
    tickers: list[str],
    lake_v10_dir: Path,
    market: str,
) -> tuple[np.ndarray, float]:
    """Build [T, N, 8] real intraday 1m..4h microstructure tensor strictly < 2024."""
    t_len, n_a = len(session_dates), len(tickers)
    out = np.zeros((t_len, n_a, 8), dtype=np.float32)
    d1_dir = lake_v10_dir / market / "1d"
    micro_dir = lake_v10_dir / market / "_micro_by_year"
    date_to_i = {d: i for i, d in enumerate(session_dates)}
    tick_to_j = {t: j for j, t in enumerate(tickers)}

    raw_mats = [np.full((t_len, n_a), np.nan, dtype=np.float32) for _ in range(7)]
    obs_mask = np.zeros((t_len, n_a), dtype=bool)
    micro_cols = [
        "rv_5m",
        "intraday_skew_5m",
        "open_30m_ret",
        "close_30m_ret",
        "vwap_close_spread",
        "ext_volume_share",
        "intraday_hl_log_range",
    ]

    src_files = sorted(d1_dir.glob("*.parquet")) if d1_dir.is_dir() else []
    if not src_files and micro_dir.is_dir():
        src_files = sorted(micro_dir.glob("*.parquet"))

    for pf in src_files:
        yr_str = pf.stem
        if yr_str.isdigit() and int(yr_str) >= 2024:
            continue
        schema_cols = set(pq.read_schema(pf).names)
        read_cols = ["ticker", "session_date"] + [c for c in micro_cols if c in schema_cols]
        if "has_intraday" in schema_cols:
            read_cols.append("has_intraday")
        df = pq.read_table(pf, columns=read_cols).to_pandas()
        if df.empty:
            continue
        if "has_intraday" in df.columns:
            df = df.loc[df["has_intraday"].fillna(False).astype(bool)]
        if df.empty:
            continue
        ti = df["session_date"].map(date_to_i)
        tj = df["ticker"].map(tick_to_j)
        ok = ti.notna() & tj.notna()
        if not ok.any():
            continue
        ii = ti.loc[ok].to_numpy(dtype=np.int32)
        jj = tj.loc[ok].to_numpy(dtype=np.int32)
        obs_mask[ii, jj] = True
        sub = df.loc[ok]
        for k, col in enumerate(micro_cols):
            if col in sub.columns:
                raw_mats[k][ii, jj] = pd.to_numeric(sub[col], errors="coerce").to_numpy(
                    dtype=np.float32
                )

    for k in range(7):
        if k == 1:  # intraday_skew_5m already scale-free
            out[:, :, k] = np.where(obs_mask, smooth_bound_fp32(raw_mats[k], limit=8.0), 0.0)
        else:
            out[:, :, k] = causal_cross_sectional_zscore_2d(raw_mats[k], obs_mask, limit=8.0)
    out[:, :, 7] = obs_mask.astype(np.float32)
    cov_pct = round(100.0 * float(obs_mask.mean()), 2)
    return out, cov_pct


def _load_v10_hierarchical_news_features(
    session_dates: list[str],
    tickers: list[str],
    ticker_to_sector: dict[str, str],
    lake_v10_dir: Path,
    market: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build [T, N, 13] 3-Level Categorized News + Leave-One-Out Sector Peer Spillover tensor."""
    t_len, n_a = len(session_dates), len(tickers)
    out = np.zeros((t_len, n_a, 13), dtype=np.float32)
    news_root = lake_v10_dir / "financial_news" / market
    date_to_i = {d: i for i, d in enumerate(session_dates)}
    tick_to_j = {t: j for j, t in enumerate(tickers)}

    # Accumulators: [T, N]
    sent_sum = np.zeros((t_len, n_a), dtype=np.float64)
    art_cnt = np.zeros((t_len, n_a), dtype=np.int32)
    earn_sum = np.zeros((t_len, n_a), dtype=np.float32)
    anal_sum = np.zeros((t_len, n_a), dtype=np.float32)
    reg_cnt = np.zeros((t_len, n_a), dtype=np.int32)
    mna_sum = np.zeros((t_len, n_a), dtype=np.float32)

    # Sector-tagged macro/government wire sentiment: [T, S]
    sec_wire_sum = np.zeros((t_len, len(CANONICAL_SECTORS)), dtype=np.float64)
    sec_wire_cnt = np.zeros((t_len, len(CANONICAL_SECTORS)), dtype=np.int32)

    total_ingested = 0

    def _ingest_firm_df(df: pd.DataFrame, tcol: str = "title") -> None:
        nonlocal total_ingested
        if df.empty or "ticker" not in df.columns or "effective_session_date" not in df.columns:
            return
        df = df.loc[df["effective_session_date"].astype(str) < "2024-01-01"]
        if df.empty:
            return
        ti = df["effective_session_date"].map(date_to_i)
        tj = df["ticker"].map(tick_to_j)
        ok = ti.notna() & tj.notna()
        if not ok.any():
            return
        sub = df.loc[ok]
        ii = ti.loc[ok].to_numpy(dtype=np.int32)
        jj = tj.loc[ok].to_numpy(dtype=np.int32)
        sents = (
            pd.to_numeric(sub.get("lexicon_sentiment", 0.0), errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
        )
        titles = (
            sub[tcol].fillna("").astype(str).tolist() if tcol in sub.columns else [""] * len(sub)
        )
        np.add.at(sent_sum, (ii, jj), sents)
        np.add.at(art_cnt, (ii, jj), 1)
        total_ingested += len(ii)
        # Classify event categories in bulk
        for idx_k, title in enumerate(titles):
            cls = classify_headline_multilevel(title)
            i_r, j_c, sv = int(ii[idx_k]), int(jj[idx_k]), float(sents[idx_k])
            ev_set = cls["events"]
            if "earnings_guidance" in ev_set:
                earn_sum[i_r, j_c] += np.float32(sv if sv != 0.0 else 0.25)
            if "analyst_rating" in ev_set:
                anal_sum[i_r, j_c] += np.float32(sv if sv != 0.0 else 0.25)
            if "regulatory_legal_probe" in ev_set:
                reg_cnt[i_r, j_c] += 1
            if "mna_restructuring" in ev_set or "product_tech_contract" in ev_set:
                mna_sum[i_r, j_c] += np.float32(sv if sv != 0.0 else 0.25)

    def _ingest_wire_df(df: pd.DataFrame, tcol: str) -> None:
        nonlocal total_ingested
        if df.empty or "effective_session_date" not in df.columns or tcol not in df.columns:
            return
        df = df.loc[df["effective_session_date"].astype(str) < "2024-01-01"]
        if df.empty:
            return
        ti = df["effective_session_date"].map(date_to_i)
        ok = ti.notna()
        if not ok.any():
            return
        sub = df.loc[ok]
        ii = ti.loc[ok].to_numpy(dtype=np.int32)
        sents = (
            pd.to_numeric(sub.get("lexicon_sentiment", 0.0), errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
        )
        for idx_k, title in enumerate(sub[tcol].fillna("").astype(str).tolist()):
            cls = classify_headline_multilevel(title)
            if cls["sectors"]:
                i_r, sv = int(ii[idx_k]), float(sents[idx_k])
                for sec_name in cls["sectors"]:
                    sid = SECTOR_TO_ID[sec_name]
                    sec_wire_sum[i_r, sid] += sv
                    sec_wire_cnt[i_r, sid] += 1
                    total_ingested += 1

    if market == "US":
        fnspid_dir = news_root / "fnspid_news"
        if fnspid_dir.is_dir():
            for pf in sorted(fnspid_dir.glob("*.parquet")):
                if pf.stem.isdigit() and int(pf.stem) < 2024:
                    sc_n = set(pq.read_schema(pf).names)
                    read_c = [
                        c
                        for c in (
                            "ticker",
                            "timestamp_utc",
                            "effective_session_date",
                            "title",
                            "lexicon_sentiment",
                        )
                        if c in sc_n
                    ]
                    fdf = pq.read_table(pf, columns=read_c).to_pandas()
                    # Re-apply conservative midnight date-only +1 weekday shift so post-16:00 ET
                    # articles with 00:00:00 UTC date-only stamps NEVER leak into same-day close!
                    if "timestamp_utc" in fdf.columns and not fdf.empty:
                        eff_f, _ = assign_causal_effective_session(
                            fdf["timestamp_utc"], "US", shift_midnight_date_only=True
                        )
                        fdf["effective_session_date"] = eff_f
                    _ingest_firm_df(fdf)
        ec_p = news_root / "earnings_transcripts" / "sp500_earnings_transcripts.parquet"
        if ec_p.exists():
            ec_df = pq.read_table(
                ec_p, columns=["ticker", "effective_session_date", "lexicon_sentiment"]
            ).to_pandas()
            ec_df["title"] = "earnings quarterly transcript call"
            _ingest_firm_df(ec_df)
        wire_dir = news_root / "institutional_wires"
        for wname in ("bloomberg_2006_2013.parquet", "reuters_2006_2013.parquet"):
            wp = wire_dir / wname
            if wp.exists():
                cols = pq.read_schema(wp).names
                tcol = next((c for c in cols if "title" in c.lower() or "head" in c.lower()), "")
                if tcol and "effective_session_date" in cols:
                    read_w = ["effective_session_date", tcol, "lexicon_sentiment"]
                    if "Date" in cols:
                        read_w.append("Date")
                    wdf = pq.read_table(wp, columns=read_w).to_pandas()
                    # Repair EST/EDT Reuters strings if previously unparsed
                    if (
                        "Date" in wdf.columns
                        and (wdf["effective_session_date"].fillna("") == "").mean() > 0.5
                    ):
                        ts_w = parse_news_timestamps_utc(wdf["Date"])
                        eff_w, _ = assign_causal_effective_session(ts_w, "US")
                        wdf["effective_session_date"] = eff_w
                    _ingest_wire_df(wdf, tcol=tcol)
    else:  # CN
        br_p = news_root / "cn_broker_research" / "eastmoney_broker_reports_810.parquet"
        if br_p.exists():
            sc_b = set(pq.read_schema(br_p).names)
            read_b = [
                c
                for c in (
                    "ticker",
                    "timestamp_utc",
                    "effective_session_date",
                    "title",
                    "lexicon_sentiment",
                )
                if c in sc_b
            ]
            bdf = pq.read_table(br_p, columns=read_b).to_pandas()
            # Re-apply conservative midnight date-only +1 weekday shift so post-15:00 CST
            # date-only broker reports NEVER leak into same-day close!
            if "timestamp_utc" in bdf.columns and not bdf.empty:
                eff_b, _ = assign_causal_effective_session(
                    bdf["timestamp_utc"], "CN", shift_midnight_date_only=True
                )
                bdf["effective_session_date"] = eff_b
            _ingest_firm_df(bdf)
        jevm_p = news_root / "cn_wire_news" / "jevm_cls_jinshi_all.parquet"
        if jevm_p.exists():
            _ingest_wire_df(
                pq.read_table(
                    jevm_p,
                    columns=["effective_session_date", "text", "lexicon_sentiment"],
                ).to_pandas(),
                tcol="text",
            )

    has_news = art_cnt > 0
    firm_sent_1d = np.where(has_news, sent_sum / np.maximum(art_cnt, 1), 0.0).astype(np.float32)

    # Exponentially decayed 5-day causal signals (alpha = 1 - exp(-ln(2)/3) ~ 0.21)
    def _ema5(mat: np.ndarray, decay: float = 0.72) -> np.ndarray:
        res = np.zeros_like(mat, dtype=np.float32)
        acc = np.zeros(mat.shape[1], dtype=np.float32)
        for t in range(mat.shape[0]):
            acc = decay * acc + mat[t]
            res[t] = acc
        return smooth_bound_fp32(res, limit=8.0)

    # Firm news abnormal surge vs trailing 60d mean count
    cnt_f = art_cnt.astype(np.float32)
    surge = np.zeros_like(cnt_f)
    trail_mean = np.zeros(n_a, dtype=np.float32)
    for t in range(t_len):
        surge[t] = np.log1p(cnt_f[t]) - np.log1p(trail_mean)
        trail_mean = 0.96 * trail_mean + 0.04 * cnt_f[t]

    # STRICT LEAVE-ONE-OUT SECTOR PEER SPILLOVER (ZERO SELF-LEAKAGE!)
    sec_ids = np.array(
        [SECTOR_TO_ID[ticker_to_sector.get(tk, "etf_fund_other")] for tk in tickers], dtype=np.int32
    )
    peer_sent_1d = np.zeros((t_len, n_a), dtype=np.float32)
    peer_surge = np.zeros((t_len, n_a), dtype=np.float32)
    peer_reg_1d = np.zeros((t_len, n_a), dtype=np.float32)
    wire_sec_1d = np.zeros((t_len, n_a), dtype=np.float32)

    for sid in range(len(CANONICAL_SECTORS)):
        cols_s = np.where(sec_ids == sid)[0]
        if len(cols_s) == 0:
            continue
        tot_sw = sent_sum[:, cols_s].sum(axis=1, keepdims=True)
        tot_n = art_cnt[:, cols_s].sum(axis=1, keepdims=True)
        tot_rg = reg_cnt[:, cols_s].sum(axis=1, keepdims=True)
        p_n = np.maximum(0, tot_n - art_cnt[:, cols_s])
        p_sw = tot_sw - sent_sum[:, cols_s]
        p_rg = np.maximum(0, tot_rg - reg_cnt[:, cols_s])
        peer_sent_1d[:, cols_s] = np.where(p_n > 0, p_sw / np.maximum(p_n, 1), 0.0).astype(
            np.float32
        )
        peer_surge[:, cols_s] = np.log1p(p_n.astype(np.float32))
        peer_reg_1d[:, cols_s] = np.log1p(p_rg.astype(np.float32))
        w_s = np.where(
            sec_wire_cnt[:, sid] > 0,
            sec_wire_sum[:, sid] / np.maximum(sec_wire_cnt[:, sid], 1),
            0.0,
        )
        wire_sec_1d[:, cols_s] = w_s[:, None].astype(np.float32)

    # Causal baseline removal on peer_surge
    p_trail = np.zeros(n_a, dtype=np.float32)
    for t in range(t_len):
        cur = peer_surge[t].copy()
        peer_surge[t] = cur - p_trail
        p_trail = 0.96 * p_trail + 0.04 * cur

    out[:, :, 0] = smooth_bound_fp32(firm_sent_1d)
    out[:, :, 1] = _ema5(firm_sent_1d)
    out[:, :, 2] = smooth_bound_fp32(surge)
    out[:, :, 3] = _ema5(earn_sum)
    out[:, :, 4] = _ema5(anal_sum)
    out[:, :, 5] = _ema5(np.log1p(reg_cnt.astype(np.float32)))
    out[:, :, 6] = _ema5(mna_sum)
    out[:, :, 7] = has_news.astype(np.float32)
    out[:, :, 8] = smooth_bound_fp32(peer_sent_1d)
    out[:, :, 9] = _ema5(peer_sent_1d)
    out[:, :, 10] = smooth_bound_fp32(peer_surge)
    out[:, :, 11] = _ema5(peer_reg_1d)
    out[:, :, 12] = smooth_bound_fp32(wire_sec_1d)

    stats = {
        "total_events_ingested_pre2024": int(total_ingested),
        "firm_exact_day_coverage_pct": round(100.0 * float(has_news.mean()), 2),
        "peer_spillover_coverage_pct": round(100.0 * float((np.abs(peer_sent_1d) > 0).mean()), 2),
    }
    return out, stats


def build_master_v10_modern_dataset(
    master_v9_dir: Path,
    lake_v10_dir: Path,
    prepared_root: Path,
    out_v10_dir: Path,
    market: str,
) -> dict[str, Any]:
    """Build Dataset A: Master v10 Modern (2000-2023 US / 2006-2023 CN) drop-in bundle."""
    mkt = validate_market_fm8(market)
    src_mkt = master_v9_dir / mkt
    dst_mkt = out_v10_dir / mkt
    dst_mkt.mkdir(parents=True, exist_ok=True)

    # Load Master v9 metadata & core arrays (READ-ONLY)
    v9_man = json.loads((src_mkt / f"master_v8_manifest_{mkt}.json").read_text(encoding="utf-8"))
    with np.load(src_mkt / v9_man["files"]["universe_index"], allow_pickle=False) as idx:
        session_dates = [str(x) for x in idx["session_dates"].tolist()]
        session_epochs = np.asarray(idx["session_epochs"], dtype=np.int32)
        tickers = [str(x) for x in idx["tickers"].tolist()]
    if int(np.max(session_epochs)) >= PRE_2024_EPOCH_DAY_LIMIT:
        raise ValueError("Sealed holdout violation: >= 2024-01-01 found in v9 index!")

    t_len, n_a = len(session_dates), len(tickers)

    # Load sector taxonomy for all tickers
    tax_file = (
        lake_v10_dir
        / "hierarchical_news_sector"
        / "sector_taxonomy"
        / (
            f"us_sector_taxonomy_{n_a}.parquet"
            if mkt == "US"
            else f"cn_sector_taxonomy_{n_a}.parquet"
        )
    )
    if not tax_file.exists():
        # Fallback glob
        cands = list(
            (lake_v10_dir / "hierarchical_news_sector" / "sector_taxonomy").glob(
                f"{mkt.lower()}_sector_*.parquet"
            )
        )
        tax_file = cands[0] if cands else tax_file
    t2s: dict[str, str] = {}
    if tax_file.exists():
        tdf = pq.read_table(tax_file, columns=["ticker", "sector"]).to_pandas()
        t2s = dict(zip(tdf["ticker"].astype(str), tdf["sector"].astype(str), strict=False))

    # 1. Build V10 Regime [T, 10]
    v10_reg, reg_cov = _load_v10_regime_features(session_dates, lake_v10_dir, mkt)

    # 2. Build V10-A Intraday Microstructure [T, N, 8]
    v10_micro, micro_cov = _load_v10_intraday_microstructure(
        session_dates, tickers, lake_v10_dir, mkt
    )

    # 3. Build V10-B 3-Level Categorized News + Leave-One-Out Peer Spillover [T, N, 13]
    v10_news, news_stats = _load_v10_hierarchical_news_features(
        session_dates, tickers, t2s, lake_v10_dir, mkt
    )

    # 4. Build V10-C Sector Relative Returns & Causal Sector-Policy Beta Propagation [T, N, 5]
    # Read daily close returns directly from read-only prepared-v3.1 (strictly pre-2024!)
    date_to_i = {d: i for i, d in enumerate(session_dates)}
    ret_mat = np.full((t_len, n_a), np.nan, dtype=np.float32)
    for j, sym in enumerate(tickers):
        pp = prepared_root / mkt / sym / "prices.parquet"
        if not pp.exists():
            continue
        df_p = pq.read_table(pp, columns=["session", "close"]).to_pandas()
        if len(df_p) < 2:
            continue
        ds = pd.to_datetime(df_p["session"]).dt.strftime("%Y-%m-%d")
        c = pd.to_numeric(df_p["close"], errors="coerce").to_numpy(dtype=np.float64)
        r = np.zeros_like(c)
        r[1:] = np.where((c[:-1] > 0) & (c[1:] > 0), np.log(c[1:] / c[:-1]), np.nan)
        r[0] = np.nan
        ii = ds.map(date_to_i)
        ok = ii.notna()
        if ok.any():
            ret_mat[ii.loc[ok].to_numpy(dtype=np.int32), j] = r[ok.to_numpy()].astype(np.float32)

    sec_ids = np.array(
        [SECTOR_TO_ID[t2s.get(tk, "etf_fund_other")] for tk in tickers], dtype=np.int32
    )
    valid_ret = np.isfinite(ret_mat)
    mkt_cnt = np.sum(valid_ret, axis=1)
    mkt_ret = np.divide(
        np.sum(np.where(valid_ret, ret_mat, 0.0), axis=1),
        np.maximum(mkt_cnt, 1),
    )
    sec_ret = np.zeros((t_len, len(CANONICAL_SECTORS)), dtype=np.float64)
    for sid in range(len(CANONICAL_SECTORS)):
        cols_s = np.where(sec_ids == sid)[0]
        if len(cols_s) > 0:
            sub_v = valid_ret[:, cols_s]
            sub_cnt = np.sum(sub_v, axis=1)
            sec_ret[:, sid] = np.divide(
                np.sum(np.where(sub_v, ret_mat[:, cols_s], 0.0), axis=1),
                np.maximum(sub_cnt, 1),
            )
    sec_rel_5d = (
        pd.DataFrame(sec_ret - np.nan_to_num(mkt_ret)[:, None])
        .rolling(5, min_periods=1)
        .sum()
        .to_numpy()
    )
    sec_rel_20d = (
        pd.DataFrame(sec_ret - np.nan_to_num(mkt_ret)[:, None])
        .rolling(20, min_periods=1)
        .sum()
        .to_numpy()
    )

    # Causal trailing 252d sector sensitivity to Monetary (col 0), Trade/Tariff (col 2), GPR (col 4)
    pol3 = v10_reg[:, [0, 2, 4]]
    causal_impacts = compute_causal_sector_policy_betas(sec_ret, pol3, window=252, min_obs=40)

    v10_sec_blk = np.zeros((t_len, n_a, 5), dtype=np.float32)
    for sid in range(len(CANONICAL_SECTORS)):
        cols_s = np.where(sec_ids == sid)[0]
        if len(cols_s) == 0:
            continue
        v10_sec_blk[:, cols_s, 0] = causal_expanding_zscore_1d(sec_rel_5d[:, sid])[:, None]
        v10_sec_blk[:, cols_s, 1] = causal_expanding_zscore_1d(sec_rel_20d[:, sid])[:, None]
        v10_sec_blk[:, cols_s, 2] = causal_impacts[:, sid, 0][:, None]
        v10_sec_blk[:, cols_s, 3] = causal_impacts[:, sid, 1][:, None]
        v10_sec_blk[:, cols_s, 4] = causal_impacts[:, sid, 2][:, None]

    v10_asset = np.concatenate([v10_micro, v10_news, v10_sec_blk], axis=-1).astype(np.float32)
    del v10_micro, v10_news, v10_sec_blk, ret_mat
    gc.collect()

    # Concatenate with Master v9 daily_v9_regime & daily_v9_asset (zero overwrite of v9!)
    v9_d_reg = np.load(src_mkt / v9_man["files"]["daily_v9_regime"], mmap_mode="r")
    v9_d_ass = np.load(src_mkt / v9_man["files"]["daily_v9_asset"], mmap_mode="r")
    v9_reg_names = list(v9_man.get("daily_v9_regime_feature_names") or [])
    v9_ass_names = list(v9_man.get("daily_v9_asset_feature_names") or [])

    # Deduplicate any v10 regime col with |r| >= 0.85 against v9_d_reg on train prefix
    train_cut = max(100, int(0.85 * t_len))
    keep_reg_idx: list[int] = []
    ref_reg = np.asarray(v9_d_reg[:train_cut], dtype=np.float64)
    for j in range(v10_reg.shape[1]):
        cand = v10_reg[:train_cut, j].astype(np.float64)
        if float(np.std(cand)) < 1e-6:
            continue
        max_r = 0.0
        for rj in range(ref_reg.shape[1]):
            if float(np.std(ref_reg[:, rj])) < 1e-6:
                continue
            r = abs(float(np.corrcoef(cand, ref_reg[:, rj])[0, 1]))
            if np.isfinite(r) and r > max_r:
                max_r = r
        if max_r < 0.85:
            keep_reg_idx.append(j)
            ref_reg = np.column_stack([ref_reg, cand])

    v10_reg_kept = (
        v10_reg[:, keep_reg_idx] if keep_reg_idx else np.zeros((t_len, 0), dtype=np.float32)
    )
    v10_reg_kept_names = [V10_REGIME_NAMES[j] for j in keep_reg_idx]

    # Train-only deduplication & zero-variance pruning on v10_asset (`|r| < 0.85` on train prefix)
    # Deterministic strided sample (~200k train cells) keeps US 6037x4213 < 1s & low-RAM
    t_step = max(1, train_cut // 120)
    a_step = max(1, n_a // 100)
    v10_tr_sub = (
        v10_asset[:train_cut:t_step, ::a_step, :].reshape(-1, v10_asset.shape[2]).astype(np.float64)
    )
    v9_tr_sub = np.asarray(v9_d_ass[:train_cut:t_step, ::a_step, :], dtype=np.float64).reshape(
        -1, int(v9_d_ass.shape[2])
    )
    keep_ass_idx: list[int] = []
    ref_ass_cols: list[np.ndarray] = [
        v9_tr_sub[:, j] for j in range(v9_tr_sub.shape[1]) if float(np.std(v9_tr_sub[:, j])) > 1e-6
    ]
    for j in range(v10_asset.shape[2]):
        cand = v10_tr_sub[:, j]
        if float(np.std(cand)) < 1e-6:
            continue
        max_r = 0.0
        for rc in ref_ass_cols:
            r = abs(float(np.corrcoef(cand, rc)[0, 1]))
            if np.isfinite(r) and r > max_r:
                max_r = r
        if max_r < 0.85:
            keep_ass_idx.append(j)
            ref_ass_cols.append(cand)
    if keep_ass_idx and len(keep_ass_idx) < v10_asset.shape[2]:
        v10_asset = v10_asset[:, :, keep_ass_idx]
        v10_ass_kept_names = [V10_ASSET_NAMES[j] for j in keep_ass_idx]
    elif keep_ass_idx:
        v10_ass_kept_names = list(V10_ASSET_NAMES)
    else:
        v10_asset = np.zeros((t_len, n_a, 0), dtype=np.float32)
        v10_ass_kept_names = []
    del v10_tr_sub, v9_tr_sub, ref_ass_cols

    def _soft_unclip_tail(
        x: np.ndarray, *, knee: float = 7.5, cap_margin: float = 0.45
    ) -> np.ndarray:
        """Preserve [-knee, knee] bit-exactly while softly bounding +/-8 wall clips."""
        ax = np.abs(x)
        if not np.any(ax > knee):
            return x
        excess = np.maximum(ax - knee, 0.0)
        soft = np.sign(x) * (knee + cap_margin * np.tanh(excess / 1.5))
        return np.where(ax <= knee, x, soft).astype(np.float32, copy=False)

    v9_reg_clean = _soft_unclip_tail(np.asarray(v9_d_reg, dtype=np.float32))
    v10_reg_clean = _soft_unclip_tail(v10_reg_kept)
    comb_reg = np.concatenate([v9_reg_clean, v10_reg_clean], axis=-1)
    comb_reg_names = v9_reg_names + v10_reg_kept_names
    comb_ass_names = v9_ass_names + v10_ass_kept_names

    # Hardlink unchanged read-only v9 core arrays to save disk (zero duplication, zero mutation!)
    for rel_key in (
        "charts_v8",
        "fundamentals_v8",
        "news_v8",
        "macro_v8_regime",
        "modality_observed_masks",
        "fundamental_staleness_days",
        "universe_index",
        "charts_raster_sample",
    ):
        rel = v9_man["files"].get(rel_key)
        if rel:
            src_f = src_mkt / rel
            dst_f = dst_mkt / rel
            if src_f.exists():
                if dst_f.exists():
                    dst_f.unlink()
                try:
                    os.link(src_f, dst_f)
                except OSError:
                    shutil.copy2(src_f, dst_f)

    # Write new combined daily_v9_regime_features.npy & daily_v9_asset_features.npy atomically
    reg_out_p = dst_mkt / "daily_v9_regime_features.npy"
    ass_out_p = dst_mkt / "daily_v9_asset_features.npy"
    np.save(reg_out_p, comb_reg.astype(np.float32, copy=False))

    # Stream asset concat into .npy memmap to keep RAM low on US (6037 x 4213 x 53)
    a_tot = int(v9_d_ass.shape[2]) + int(v10_asset.shape[2])
    mm_ass = np.lib.format.open_memmap(
        ass_out_p, mode="w+", dtype=np.float32, shape=(t_len, n_a, a_tot)
    )
    a9_w = int(v9_d_ass.shape[2])
    chunk = 512
    v9_ass_wall_clips = 0
    v10_ass_wall_clips = 0
    for t0 in range(0, t_len, chunk):
        t1 = min(t_len, t0 + chunk)
        c9 = _soft_unclip_tail(np.asarray(v9_d_ass[t0:t1], dtype=np.float32))
        c10 = _soft_unclip_tail(v10_asset[t0:t1])
        v9_ass_wall_clips += int((np.abs(c9) >= 7.9999).sum())
        v10_ass_wall_clips += int((np.abs(c10) >= 7.9999).sum())
        mm_ass[t0:t1, :, :a9_w] = c9
        mm_ass[t0:t1, :, a9_w:] = c10
    mm_ass.flush()
    del mm_ass

    # Integrity audit on newly built v10 tensors
    nan_reg = int(np.isnan(comb_reg).sum() + np.isinf(comb_reg).sum())
    nan_ass = int(np.isnan(v10_asset).sum() + np.isinf(v10_asset).sum())
    wall_clips = int(v10_ass_wall_clips + (np.abs(comb_reg) >= 7.9999).sum() + v9_ass_wall_clips)
    dup_names = (
        len(comb_reg_names)
        - len(set(comb_reg_names))
        + len(comb_ass_names)
        - len(set(comb_ass_names))
    )

    # Build semantic feature taxonomy catalog
    taxonomy: list[dict[str, str]] = []
    for nm in v10_reg_kept_names:
        taxonomy.append(
            {
                "name": nm,
                "scope": "regime",
                "level": "L1_government_macro_policy",
                "granularity": "daily_or_1m_lagged_monthly",
                "zero_synthetic": "true",
            }
        )
    for nm in v10_ass_kept_names:
        idx_a = V10_ASSET_NAMES.index(nm) if nm in V10_ASSET_NAMES else 0
        lvl = (
            "L3_intraday_microstructure"
            if idx_a < 8
            else (
                "L2_L3_hierarchical_news_spillover"
                if idx_a < 21
                else "L1_L2_causal_sector_policy_beta"
            )
        )
        taxonomy.append(
            {
                "name": nm,
                "scope": "asset",
                "level": lvl,
                "granularity": "1m_5m_30m_1h_1d" if idx_a < 8 else "1d_causal_pit",
                "zero_synthetic": "true",
            }
        )
    tax_out = dst_mkt / f"feature_taxonomy_v10_{mkt}.json"
    tax_out.write_text(json.dumps(taxonomy, indent=2), encoding="utf-8")

    # Compute deterministic dataset SHA-256
    h = hashlib.sha256()
    h.update(str(v9_man["dataset_sha256"]).encode())
    h.update(comb_reg.tobytes()[:1_000_000])
    h.update(v10_asset[: min(128, t_len)].tobytes())
    h.update(json.dumps(comb_reg_names + comb_ass_names).encode())
    v10_sha = h.hexdigest()

    v10_man = dict(v9_man)
    v10_man["schema_version"] = MASTER_V10_SCHEMA_VERSION
    v10_man["dataset_sha256"] = v10_sha
    v10_man["parent_v9_sha256"] = str(v9_man["dataset_sha256"])
    v10_man["generated_utc"] = datetime.now(UTC).isoformat()
    v10_man["daily_v9_regime_feature_names"] = comb_reg_names
    v10_man["daily_v9_asset_feature_names"] = comb_ass_names
    v10_man["daily_v9_regime_n_features"] = int(comb_reg.shape[1])
    v10_man["daily_v9_asset_n_features"] = int(a_tot)
    v10_man["duplicate_column_name_count"] = int(dup_names)
    v10_man["v10_audit"] = {
        "nan_inf_count": nan_reg + nan_ass,
        "wall_clips_at_8": wall_clips,
        "intraday_microstructure_coverage_pct": micro_cov,
        "v10_news_stats": news_stats,
        "v10_regime_coverage_pct": reg_cov,
        "v10_regime_kept": v10_reg_kept_names,
        "v10_asset_added": v10_ass_kept_names,
        "feature_taxonomy_file": tax_out.name,
    }
    v10_man["gates_passed"] = bool(nan_reg == 0 and nan_ass == 0 and dup_names == 0)
    man_p = dst_mkt / f"master_v8_manifest_{mkt}.json"
    man_p.write_text(json.dumps(v10_man, indent=2, sort_keys=True), encoding="utf-8")
    print(
        f"[MASTER-V10][{mkt}] DONE sha={v10_sha[:12]} reg={comb_reg.shape[1]} ass={a_tot} "
        f"nan={nan_reg + nan_ass} wall_clips={wall_clips} micro_cov={micro_cov}% news={news_stats}",
        flush=True,
    )
    return v10_man


def build_century_pre2000_panel_v10(
    lake_v10_dir: Path,
    out_century_dir: Path,
    market: str,
) -> dict[str, Any]:
    """Build Dataset B (Era 0): Strictly pre-2000 (US 1926-1999) / pre-2006 (CN 1990-2005)
    zero-synthetic panel for Stage-1 Century Pre-Training prior to the 2000-01-01 modern cut.

    - US (1926-07-01 .. 1999-12-31): merges 74 zero-survivorship CRSP portfolios (49 industries +
      25 size x value, 1926-1999) + real 1962-1999 US equities + real 1992-1999 all-tape equities
      (incl. delisted!) + Shiller (1871+) + FRED (1854+) + GPR (1900+) + CatEPU/45-EMV (1985+).
    - CN (1990-12-19 .. 2005-12-31): merges all 437 pre-2006 CN A-shares + SSE/SZSE indices +
      China Mainland EPU (1949+) + China TPU (2000+) + GPR (1900+).
    """
    mkt = validate_market_fm8(market)
    cent_root = lake_v10_dir / "century_pre2000"
    out_century_dir.mkdir(parents=True, exist_ok=True)
    cut_date = "2000-01-01" if mkt == "US" else "2006-01-01"

    panel_frames: list[pd.DataFrame] = []
    if mkt == "US":
        # 1. Zero-survivorship CRSP 49 Industries + 25 Size/Value daily (1926..1999)
        for fname, prefix in (
            ("ind49_daily_1926.parquet", "CRSP_IND49_"),
            ("port25_5x5_daily_1926.parquet", "CRSP_SZBM_"),
        ):
            p = cent_root / "US" / "crsp_portfolios_1926" / fname
            if p.exists():
                df = pq.read_table(p).to_pandas()
                df = df.loc[df["date"] < cut_date].copy()
                vcols = [c for c in df.columns if c not in ("date", "era")]
                long = df.melt(
                    id_vars=["date"], value_vars=vcols, var_name="asset", value_name="ret_1d"
                )
                long["asset"] = prefix + long["asset"].astype(str)
                long["ret_1d"] = pd.to_numeric(long["ret_1d"], errors="coerce")
                long = long.dropna(subset=["ret_1d"])
                long["asset_tier"] = "crsp_zero_survivorship_1926"
                panel_frames.append(long[["date", "asset", "ret_1d", "asset_tier"]])

        # 2. Real US individual equities (1962-1999)
        p_us62 = cent_root / "US" / "century_daily_1962_1999" / "all_us_pre2000_daily.parquet"
        if p_us62.exists():
            df62 = pq.read_table(
                p_us62, columns=["ticker", "session_date", "adj_close"]
            ).to_pandas()
            df62 = df62.loc[df62["session_date"] < cut_date].sort_values(["ticker", "session_date"])
            prev = df62.groupby("ticker", sort=False)["adj_close"].shift(1)
            df62["ret_1d"] = (df62["adj_close"] / prev) - 1.0
            df62 = df62.dropna(subset=["ret_1d"])
            df62 = df62.loc[np.isfinite(df62["ret_1d"]) & (df62["ret_1d"].abs() < 2.0)].copy()
            df62 = df62.rename(columns={"session_date": "date", "ticker": "asset"})
            df62["asset_tier"] = "us_individual_1962_1999"
            panel_frames.append(df62[["date", "asset", "ret_1d", "asset_tier"]])

        # 3. Delisted-inclusive US 1992-1999 real tape daily returns from 1d_micro
        m92_dir = cent_root / "US" / "intraday_1992_1999" / "1d_micro"
        if m92_dir.is_dir():
            m92_parts = [
                pq.read_table(pf, columns=["ticker", "session_date", "raw_rth_close"]).to_pandas()
                for pf in sorted(m92_dir.glob("*.parquet"))
            ]
            if m92_parts:
                d92 = pd.concat(m92_parts, ignore_index=True)
                d92 = d92.loc[d92["session_date"] < cut_date].sort_values(
                    ["ticker", "session_date"]
                )
                prev = d92.groupby("ticker", sort=False)["raw_rth_close"].shift(1)
                d92["ret_1d"] = (d92["raw_rth_close"] / prev) - 1.0
                # Filter out unadjusted split cliffs > 40% single-day jump on raw tape
                d92 = d92.loc[d92["ret_1d"].notna() & (d92["ret_1d"].abs() < 0.35)].copy()
                d92 = d92.rename(columns={"session_date": "date", "ticker": "asset"})
                d92["asset_tier"] = "us_tape_all_incl_delisted_1992_1999"
                panel_frames.append(d92[["date", "asset", "ret_1d", "asset_tier"]])
    else:  # CN 1990-2005
        p_cn90 = cent_root / "CN" / "century_daily_1990_2005" / "all_cn_pre2006_daily.parquet"
        if p_cn90.exists():
            dfc = pq.read_table(p_cn90, columns=["ticker", "session_date", "adj_close"]).to_pandas()
            dfc = dfc.loc[dfc["session_date"] < cut_date].sort_values(["ticker", "session_date"])
            prev = dfc.groupby("ticker", sort=False)["adj_close"].shift(1)
            dfc["ret_1d"] = (dfc["adj_close"] / prev) - 1.0
            dfc = dfc.loc[dfc["ret_1d"].notna() & (dfc["ret_1d"].abs() < 0.5)].copy()
            dfc = dfc.rename(columns={"session_date": "date", "ticker": "asset"})
            dfc["asset_tier"] = "cn_individual_1990_2005"
            panel_frames.append(dfc[["date", "asset", "ret_1d", "asset_tier"]])

    if not panel_frames:
        return {"market": mkt, "rows": 0, "sessions": 0}

    comb = pd.concat(panel_frames, ignore_index=True)
    # Deduplicate (date, asset) keeping adjusted/CRSP priority over raw tape
    comb = comb.drop_duplicates(subset=["date", "asset"], keep="first")
    comb = comb.sort_values(["asset", "date"], kind="mergesort").reset_index(drop=True)

    # Strictly causal multi-scale technical features (1d, 5d, 21d, 63d, 252d mom + 21d/63d vol)
    g = comb.groupby("asset", sort=False)["ret_1d"]
    comb["mom_5d"] = g.transform(lambda s: s.rolling(5, min_periods=2).sum())
    comb["mom_21d"] = g.transform(lambda s: s.rolling(21, min_periods=5).sum())
    comb["mom_63d"] = g.transform(lambda s: s.rolling(63, min_periods=15).sum())
    comb["mom_252d"] = g.transform(lambda s: s.rolling(252, min_periods=40).sum())
    comb["vol_21d"] = g.transform(lambda s: s.rolling(21, min_periods=5).std())
    comb["vol_63d"] = g.transform(lambda s: s.rolling(63, min_periods=15).std())
    # Mask out multi-day trading halts/gaps (> 5 calendar days) so target_next_ret_1d is strictly
    # next trading session (NEVER spanning weeks/years of missing trading days!).
    cur_dt = pd.to_datetime(comb["date"], errors="coerce")
    nxt_dt = cur_dt.groupby(comb["asset"], sort=False).shift(-1)
    gap_days = (nxt_dt - cur_dt).dt.days
    comb["target_next_ret_1d"] = np.where((gap_days >= 1) & (gap_days <= 5), g.shift(-1), np.nan)
    # D01 fix: NEVER drop missing-target rows before cross-sectional z-scoring; keep all
    # active date rows and mask unobserved targets strictly via `y_valid`.

    # Attach strictly causal Century Macro / Policy / GPR features by date
    dates_sorted = sorted(comb["date"].unique().tolist())
    macro_reg, _ = _load_v10_regime_features(dates_sorted, lake_v10_dir, mkt)
    # Also attach Shiller CAPE (1871+) & FRED AAA/BAA credit spread (1919+) with strict +1 month
    # publication lag (monthly average for month M becomes available strictly on month M+1 day 1!).
    sh_p = cent_root / "US" / "century_macro_1871" / "shiller_ie_data_1871.parquet"
    sh_cape = np.zeros(len(dates_sorted), dtype=np.float32)
    if sh_p.exists():
        sh_df = pq.read_table(sh_p, columns=["date", "cape"]).to_pandas()
        sh_df["avail"] = pd.to_datetime(sh_df["date"] + "-01") + pd.offsets.MonthBegin(1)
        sh_cape = causal_expanding_zscore_1d(
            _align_asof_series_to_dates(dates_sorted, sh_df, "avail", "cape")
        )
    cred_spread = np.zeros(len(dates_sorted), dtype=np.float32)
    aaa_p = cent_root / "US" / "century_macro_1871" / "fred_AAA.parquet"
    baa_p = cent_root / "US" / "century_macro_1871" / "fred_BAA.parquet"
    if aaa_p.exists() and baa_p.exists():
        a_df = pq.read_table(aaa_p).to_pandas()
        b_df = pq.read_table(baa_p).to_pandas()
        a_df["avail"] = pd.to_datetime(a_df["date"], errors="coerce") + pd.offsets.MonthBegin(1)
        b_df["avail"] = pd.to_datetime(b_df["date"], errors="coerce") + pd.offsets.MonthBegin(1)
        a_arr = _align_asof_series_to_dates(dates_sorted, a_df, "avail", "value")
        b_arr = _align_asof_series_to_dates(dates_sorted, b_df, "avail", "value")
        cred_spread = causal_expanding_zscore_1d(b_arr - a_arr)

    reg_df = pd.DataFrame(macro_reg, columns=list(V10_REGIME_NAMES))
    reg_df["date"] = dates_sorted
    reg_df["century_shiller_cape_z"] = sh_cape
    reg_df["century_credit_spread_baa_aaa_z"] = cred_spread
    comb = comb.merge(reg_df, on="date", how="left")
    comb["era"] = "century_pre2000" if mkt == "US" else "century_pre2006"

    dst_p = out_century_dir / f"century_pre2000_panel_{mkt}.parquet"
    tmp_p = dst_p.with_suffix(".parquet.tmp")
    pq.write_table(pa.Table.from_pandas(comb, preserve_index=False), tmp_p, compression="zstd")
    os.replace(tmp_p, dst_p)

    # Also build compact PyTorch session list for direct Stage-1 GPU Century Pre-Training!
    feat_cols = [
        "ret_1d",
        "mom_5d",
        "mom_21d",
        "mom_63d",
        "mom_252d",
        "vol_21d",
        "vol_63d",
        "century_shiller_cape_z",
        "century_credit_spread_baa_aaa_z",
        *list(V10_REGIME_NAMES),
    ]
    sessions_pt: list[dict[str, Any]] = []
    epoch_ref = pd.Timestamp("1970-01-01")
    for d_str, grp in comb.groupby("date", sort=True):
        if len(grp) < 12:
            continue
        x = np.nan_to_num(grp[feat_cols].to_numpy(dtype=np.float32), nan=0.0)
        # Cross-sectional standardize first 7 asset-level technical columns cleanly
        for k in range(7):
            mu, sd = float(np.mean(x[:, k])), float(np.std(x[:, k]))
            x[:, k] = smooth_bound_fp32((x[:, k] - mu) / sd) if sd > 1e-8 else 0.0
        y_raw = grp["target_next_ret_1d"].to_numpy(dtype=np.float32)
        y_valid = np.isfinite(y_raw)
        if int(y_valid.sum()) < 8:
            continue
        day_int = int((pd.Timestamp(str(d_str)[:10]) - epoch_ref).days)
        sessions_pt.append(
            {
                "date": str(d_str),
                "day_int": day_int,
                "assets": grp["asset"].astype(str).tolist(),
                "x": torch.from_numpy(x.astype(np.float32)),
                "y": torch.from_numpy(y_raw.astype(np.float32)),
                "y_valid": torch.from_numpy(y_valid),
            }
        )
    pt_dst = out_century_dir / f"century_pre2000_sessions_{mkt}.pt"
    torch.save(
        {
            "market": mkt,
            "cut_date": cut_date,
            "feature_names": feat_cols,
            "regime_feature_names": list(V10_REGIME_NAMES),
            "n_sessions": len(sessions_pt),
            "sessions": sessions_pt,
        },
        pt_dst,
    )
    summary = {
        "market": mkt,
        "cut_date": cut_date,
        "rows": int(len(comb)),
        "unique_assets": int(comb["asset"].nunique()),
        "sessions": int(len(sessions_pt)),
        "min_date": str(comb["date"].min()),
        "max_date": str(comb["date"].max()),
        "tiers": {str(k): int(v) for k, v in comb["asset_tier"].value_counts().to_dict().items()},
        "parquet_path": str(dst_p),
        "pt_path": str(pt_dst),
    }
    (out_century_dir / f"century_panel_manifest_{mkt}.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(
        f"[CENTURY-PANEL][{mkt}] DONE sessions={len(sessions_pt):,} "
        f"assets={comb['asset'].nunique():,} rows={len(comb):,} "
        f"{comb['date'].min()}..{comb['date'].max()}",
        flush=True,
    )
    return summary
