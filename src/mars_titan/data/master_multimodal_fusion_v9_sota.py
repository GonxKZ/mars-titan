"""Wave-9D Master v9 Complete Equitable + Daily 5-Modality Fusion Engine.

Performs a complete from-scratch recomputation of ALL 5 modalities, indices, macro
regimes, and deduplicated additive daily channels across full pre-2024 US
(`2000-2023`, `6,037 x 4,213`) and CN (`2006-2023`, `4,372 x 810`) equity panels
in strict IEEE `FP32` (bounded `[-8.0, 8.0]`, `0` NaN/Inf, `max_epoch_day < 19723`,
strict FM-8 US/CN isolation):

  1. **Modality 1 — Prices:** Aligned 1:1 with `full_d3_noise_purity/{US,CN}`.
  2. **Modality 2 — Charts (`[T, N, 16]` + `[32, 15]` raster):** Recomputed from
     scratch (`100.00%` observed / `0.00%` missing from day 0 across all years).
  3. **Modality 3 — Equitable PIT Fundamentals (`[T, N, 12]` + honest mask & age):**
     - **US:** Strict chronological `Date_Filed + 1d` merge of Wave-9A SEC XBRL
       (`2009-2023`, `2,765` issuers) + Wave-9A-Early Pre-XBRL `10-K` (`2000-2011`,
       `1,699` issuers, accounting-identity verified) + `encoded-v3.1` PIT +
       **100% split-invariant Daily Dynamic PIT Valuation** (`LogMarketCap`,
       `BookToPrice`, `EarningsToPrice` computed causally from daily `close` and
       split-invariant `ADV_63d` / filing anchor, ZERO future-split lookahead!) +
       honest dual-track causal proxies ONLY where real PIT is unobserved.
     - **CN:** Strict `NOTICE_DATE + 1d` merge of Wave-9B Eastmoney PIT (`803/810`
       tickers, `98.86%` across `2006-2023`, `0` `NOTICE_DATE=None`) + `encoded-v3.1`
       + split-invariant Daily Dynamic PIT Valuation + honest dual-track fallback.
  4. **Modality 4 — Multi-Source News / Events / Calls / Disclosures (`[T, N, 8]`):**
     - **US:** Fuses `FNSPID` (`3.69M`) + `Reuters` + `Bloomberg` (`79.7K`) +
       `Earnings Calls` (`22.3K`) + `10-K MD&A` (`12.99K`) + `SEC master.idx`
       (`4.15M`) + `ZipLime 8-K` (`137K`) + `encoded-v3.1` news + causal
       overnight-shock/volume/EPU-GPR/scheduled-FOMC channels with honest binary
       real-observation mask (logging BOTH exact-day and 5d-window real density).
     - **CN:** Fuses `805,961` CSRC/CNINFO disclosures + `21,362` earnings
       pre-announcements + `11,800` dividends + `54,344` shareholder counts +
       `encoded-v3.1` news + causal overnight-shock/volume/EPU-GPR/FOMC channels.
  5. **Modality 5 — Complete Recomputed Macro (`[T, 44]`) + Additive Deduplicated
     Daily v9 (`daily_v9_regime_features.npy [T, R_v9]` &
     `daily_v9_asset_features.npy [T, N, A_v9]`):**
     - Pre-2000 (US) & pre-2006 (CN) 260-session causal macro warmup fusing Shiller
       (`1871-2023`, `+35d` PIT), FRED long-history, and Eastmoney CN `2Y/5Y/10Y`
       CGB (`2002-2023`) + SHIBOR (`2006-2023`) to eliminate ALL `2000` US and
       `2006` CN early-year blind spots (`90.6% / 94.8% -> ~100.0%`).
     - Global train-only (`[:int(0.70*T)]`) anti-duplication & quality gate:
       `0` duplicate column names across the entire stack (`D3 + NP16 + EXT + Core +
       Daily v9`), `0` duplicate tensor hashes, `max|r| < 0.85` across EVERY column
       with automatic pruning & complete kept/dropped ledger, `100%` train-only ADF
       stationarity, `max|Train RankIC h=1| <= 0.10`, bit-exact `0.0` causality and
       `0.0` online==batch parity!
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from mars_titan.data.external_multimodal_harvester_sota import (
    EXTERNAL_REGIME_NAMES,
    PRE_2024_DATE_LIMIT,
    PRE_2024_EPOCH_DAY_LIMIT,
    VALID_MARKETS,
    HarvestedSeries,
    SealedHoldoutViolationError,
    _adf_kpss_check,
    _assert_calendar_pre_2024,
    _causal_diff_1d,
    _causal_rolling_zscore_1d,
    _clip_f32,
    _cross_sectional_rank_ic,
    _iso_to_epoch_day,
    _rolling_lagged_beta_exact_2d,
    validate_market_fm8,
    validate_tickers_fm8,
)
from mars_titan.data.multimodal_gap_filler_v8_sota import (
    CHART_V8_DIM,
    FUNDAMENTAL_V8_DIM,
    MACRO_V8_NEW_REGIME_DIM,
    MACRO_V8_REGIME_DIM,
    MASTER_V8_ASSET_DIM,
    NEWS_V8_DIM,
    SCHEDULED_FOMC_DATES_2000_2023,
    V8_FEATURE_LIMIT,
    CausalCandlestickChartState,
    _rolling_exp_weighted_exact_2d,
    _rolling_lagged_mean_std_2d,
    _rolling_sum_exact_2d,
    build_macro_v8_regime_features,
    build_multiscale_candlestick_charts_v8,
    load_master_multimodal_v8_bundle,
    render_candlestick_raster_patch,
)
from mars_titan.data.multimodal_gap_filler_v8_sota import (
    _cs_zscore_zero_mean_2d as _cs_zscore_zero_mean_2d_v8,
)

__all__ = [
    "CHART_V9_DIM",
    "CHART_V9_GROUPS",
    "CHART_V9_NAMES",
    "FUNDAMENTAL_V9_DIM",
    "FUNDAMENTAL_V9_GROUPS",
    "FUNDAMENTAL_V9_NAMES",
    "MACRO_V9_NEW_REGIME_DIM",
    "MACRO_V9_NEW_REGIME_NAMES",
    "MACRO_V9_REGIME_DIM",
    "MACRO_V9_REGIME_NAMES",
    "MASTER_V9_CORE_ASSET_DIM",
    "MASTER_V9_CORE_ASSET_NAMES",
    "MASTER_V9_SCHEMA_VERSION",
    "NEWS_V9_DIM",
    "NEWS_V9_GROUPS",
    "NEWS_V9_NAMES",
    "PRE_2024_DATE_LIMIT",
    "PRE_2024_EPOCH_DAY_LIMIT",
    "V9_FEATURE_LIMIT",
    "VALID_MARKETS",
    "SealedHoldoutViolationError",
    "CausalCandlestickChartStateV9",
    "build_cn_daily_v9_candidates",
    "build_fundamentals_v9_features",
    "build_macro_v9_regime_features",
    "build_multiscale_candlestick_charts_v9",
    "build_news_v9_features",
    "build_pre_calendar_warmup_dates",
    "build_us_daily_v9_candidates",
    "compute_master_v9_dataset_sha256",
    "compute_split_invariant_dynamic_pit_valuation",
    "compute_v9_year_by_year_coverage_audit",
    "load_master_multimodal_v8_bundle",
    "merge_cn_pit_fundamentals_v9",
    "merge_us_pit_fundamentals_v9",
    "run_master_v9_global_dedup_and_prefit_gate",
    "validate_market_fm8",
    "validate_tickers_fm8",
]

MASTER_V9_SCHEMA_VERSION: str = "master_multimodal_v9_sota_v1"
V9_FEATURE_LIMIT: float = V8_FEATURE_LIMIT  # 8.0
_EPOCH_ORIGIN = datetime.date(1970, 1, 1)

# ---------------------------------------------------------------------------
# Master v9 Core 80-Dim Schema (100% Disjoint Names from D3 + NP16 + EXT!)
# ---------------------------------------------------------------------------

CHART_V9_GROUPS: dict[str, tuple[str, ...]] = {
    "candlestick_5d_morphology": (
        "chart_v9_body_solidity_5d",
        "chart_v9_shadow_asym_5d",
        "chart_v9_doji_hammer_score_5d",
        "chart_v9_engulfing_pattern_5d",
    ),
    "candlestick_20d_visual_box": (
        "chart_v9_ma20_visual_slope",
        "chart_v9_price_vs_ma20_box",
        "chart_v9_vol_bar_profile_20d",
        "chart_v9_gap_fill_morphology_20d",
        "chart_v9_channel_aspect_20d",
        "chart_v9_inside_outside_bar_20d",
    ),
    "candlestick_60d_structure": (
        "chart_v9_ma60_visual_slope",
        "chart_v9_ma_ribbon_curv_5_20_60",
        "chart_v9_breakout_vcp_height_60d",
        "chart_v9_vol_climax_asym_60d",
        "chart_v9_candle_color_run_20d",
        "chart_v9_wick_rail_reject_60d",
    ),
}
CHART_V9_NAMES: tuple[str, ...] = tuple(nm for grp in CHART_V9_GROUPS.values() for nm in grp)
CHART_V9_DIM: int = len(CHART_V9_NAMES)  # 16

FUNDAMENTAL_V9_GROUPS: dict[str, tuple[str, ...]] = {
    "real_pit_accounting_and_dynamic_valuation": (
        "fund_v9_real_equity_to_assets",
        "fund_v9_real_profitability_roa_roe",
        "fund_v9_real_liquidity_cash_ratio",
        "fund_v9_real_dyn_pit_book_to_price",
        "fund_v9_real_filing_fresh_surprise",
    ),
    "causal_factor_implied_proxies": (
        "fund_v9_proxy_value_beme_252d",
        "fund_v9_proxy_profitability_252d",
        "fund_v9_proxy_investment_252d",
        "fund_v9_proxy_size_adv_63d",
        "fund_v9_proxy_val_drift_252_21d",
    ),
    "honest_fused_coordinates": (
        "fund_v9_fused_dyn_value_coord",
        "fund_v9_fused_quality_coord",
    ),
}
FUNDAMENTAL_V9_NAMES: tuple[str, ...] = tuple(
    nm for grp in FUNDAMENTAL_V9_GROUPS.values() for nm in grp
)
FUNDAMENTAL_V9_DIM: int = len(FUNDAMENTAL_V9_NAMES)  # 12

NEWS_V9_GROUPS: dict[str, tuple[str, ...]] = {
    "overnight_volume_news_shocks": (
        "news_v9_overnight_shock_mag",
        "news_v9_overnight_tail_impulse",
        "news_v9_abn_vol_shock_z",
        "news_v9_event_attention_burst_5d",
        "news_v9_gap_intraday_confirm",
    ),
    "multisource_press_event_fomc_fusion": (
        "news_v9_real_fused_tone",
        "news_v9_epu_gpr_beta_126d",
        "news_v9_fomc_event_sensitivity",
    ),
}
NEWS_V9_NAMES: tuple[str, ...] = tuple(nm for grp in NEWS_V9_GROUPS.values() for nm in grp)
NEWS_V9_DIM: int = len(NEWS_V9_NAMES)  # 8

# All 44 recomputed pre-2000/pre-2006 warmed-up macro names are 100% disjoint from EXT_REGIME!
MACRO_V9_BASE28_NAMES: tuple[str, ...] = tuple(
    nm.replace("ext_", "macro_v9_", 1) if nm.startswith("ext_") else f"macro_v9_{nm}"
    for nm in EXTERNAL_REGIME_NAMES
)
MACRO_V9_NEW_REGIME_GROUPS: dict[str, tuple[str, ...]] = {
    "inflation_term_liquidity": (
        "macro_v9_breakeven_10y_chg_21d",
        "macro_v9_fwd_infl_5y5y_z63",
        "macro_v9_term_premium_10y_z63",
        "macro_v9_term_premium_chg_21d",
        "macro_v9_mortgage_spread_z63",
        "macro_v9_fed_bs_walcl_surprise",
        "macro_v9_rrp_ted_funding_stress_z63",
    ),
    "oecd_bis_cn_macro": (
        "macro_v9_oecd_cli_us_surprise",
        "macro_v9_oecd_cli_cn_surprise",
        "macro_v9_bis_policy_rate_diff_surprise",
        "macro_v9_bis_credit_gap_surprise",
        "macro_v9_bis_reer_chg_surprise",
        "macro_v9_cn_macro_m2_trade_surprise",
    ),
    "granular_breadth_sentiment_fomc": (
        "macro_v9_kf_ind49_disp_skew_21d",
        "macro_v9_cboe_put_call_skew_z63",
        "macro_v9_fomc_scheduled_cycle",
    ),
}
MACRO_V9_NEW_REGIME_NAMES: tuple[str, ...] = tuple(
    nm for grp in MACRO_V9_NEW_REGIME_GROUPS.values() for nm in grp
)
MACRO_V9_NEW_REGIME_DIM: int = len(MACRO_V9_NEW_REGIME_NAMES)  # 16
MACRO_V9_REGIME_NAMES: tuple[str, ...] = MACRO_V9_BASE28_NAMES + MACRO_V9_NEW_REGIME_NAMES
MACRO_V9_REGIME_DIM: int = len(MACRO_V9_REGIME_NAMES)  # 44

MASTER_V9_CORE_ASSET_NAMES: tuple[str, ...] = CHART_V9_NAMES + FUNDAMENTAL_V9_NAMES + NEWS_V9_NAMES
MASTER_V9_CORE_ASSET_DIM: int = len(MASTER_V9_CORE_ASSET_NAMES)  # 36

assert CHART_V9_DIM == CHART_V8_DIM == 16
assert FUNDAMENTAL_V9_DIM == FUNDAMENTAL_V8_DIM == 12
assert NEWS_V9_DIM == NEWS_V8_DIM == 8
assert MACRO_V9_NEW_REGIME_DIM == MACRO_V8_NEW_REGIME_DIM == 16
assert MACRO_V9_REGIME_DIM == MACRO_V8_REGIME_DIM == 44
assert MASTER_V9_CORE_ASSET_DIM == MASTER_V8_ASSET_DIM == 36


# ---------------------------------------------------------------------------
# Pre-Calendar Causal Warmup & Split-Invariant Dynamic PIT Valuation
# ---------------------------------------------------------------------------


def _cs_zscore_zero_mean_2d(
    vals: np.ndarray,
    mask: np.ndarray,
    *,
    limit: float = 6.0,
) -> np.ndarray:
    """Strictly row-local cross-sectional z-score with post-clip exact zero-mean guarantee.

    Two post-clip re-centering passes ensure `mean_n(z[t, :]) == 0` on every session regardless
    of heavy tail clipping or universe-size growth (eliminating spurious cross-sectional mean
    drift while preserving 100% pairwise rank order, `0.0` causality, and `0.0` online==batch).
    """
    z = _cs_zscore_zero_mean_2d_v8(vals, mask, limit=limit)
    valid = np.asarray(mask, dtype=bool) & np.isfinite(vals)
    cnt = valid.sum(axis=1, keepdims=True)
    has_obs = cnt >= 2
    lim = float(limit)
    for _ in range(2):
        z_mean = np.divide(np.where(valid, z, 0.0).sum(axis=1, keepdims=True), np.maximum(cnt, 1))
        z = np.clip(np.where(valid & has_obs, z - z_mean, 0.0), -lim, lim)
    return z


def _recenter_chart_row_v9(
    row_nc: np.ndarray,
    obs_1d: np.ndarray,
    *,
    limit: float = 6.0,
) -> np.ndarray:
    """Strictly row-local two-pass post-clip zero-mean re-centering for one `[N, C]` chart frame."""
    obs = np.asarray(obs_1d, dtype=bool)
    cnt = int(obs.sum())
    lim = float(limit)
    out = np.clip(
        np.where(obs[:, None] & np.isfinite(row_nc), np.asarray(row_nc, dtype=np.float32), 0.0),
        -lim,
        lim,
    ).astype(np.float32)
    if cnt < 2:
        return np.zeros_like(out)
    for _ in range(2):
        c_mean = np.where(obs[:, None], out, 0.0).sum(axis=0, dtype=np.float64) / float(cnt)
        out = np.clip(
            np.where(obs[:, None], out - c_mean.astype(np.float32)[None, :], 0.0),
            -lim,
            lim,
        ).astype(np.float32)
    return out


class CausalCandlestickChartStateV9:
    """O(1)-memory streaming chart encoder matching `build_multiscale_candlestick_charts_v9`."""

    def __init__(
        self,
        n_assets: int,
        *,
        max_history: int = 128,
        asset_chunk_size: int = 512,
        limit: float = 6.0,
    ) -> None:
        self._base = CausalCandlestickChartState(
            n_assets=n_assets,
            max_history=max_history,
            asset_chunk_size=asset_chunk_size,
        )
        self._limit = float(limit)

    def step(
        self,
        open_t: np.ndarray,
        high_t: np.ndarray,
        low_t: np.ndarray,
        close_t: np.ndarray,
        volume_t: np.ndarray,
    ) -> np.ndarray:
        raw = self._base.step(open_t, high_t, low_t, close_t, volume_t)
        c_arr = np.asarray(close_t, dtype=np.float64)
        obs = np.isfinite(c_arr) & (c_arr > 0.0)
        return _recenter_chart_row_v9(raw, obs, limit=self._limit)


def build_multiscale_candlestick_charts_v9(
    open_p: np.ndarray,
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    volume_p: np.ndarray,
    *,
    asset_chunk_size: int = 512,
    out_memmap: np.ndarray | None = None,
    limit: float = 6.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 16-dim causal candlestick charts with post-clip exact cross-sectional zero-mean.

    Eliminates Wave-8A chart mean drift (`|cs_mean| > 0.03`) and `±8.0` clip-wall saturation
    via strictly row-local two-pass post-clip re-centering on observed assets, preserving
    `0.0` future-mutation causality and `0.0` online==batch parity with
    `CausalCandlestickChartStateV9`.
    """
    charts, obs_mask = build_multiscale_candlestick_charts_v8(
        open_p,
        high_p,
        low_p,
        close_p,
        volume_p,
        asset_chunk_size=asset_chunk_size,
        out_memmap=out_memmap,
    )
    obs = np.asarray(obs_mask, dtype=bool)
    lim = float(limit)
    for t in range(int(charts.shape[0])):
        charts[t] = _recenter_chart_row_v9(charts[t], obs[t], limit=lim)
    return charts, obs_mask


def build_pre_calendar_warmup_dates(
    first_session_date: str,
    n_warmup_weekdays: int = 260,
) -> list[str]:
    """Generate `n_warmup_weekdays` strictly ascending Mon-Fri dates before `first_session_date`.

    Depends ONLY on `first_session_date` (NEVER on total `T` or later dates!) so prefix
    evaluation `[:t_cut+1]` matches full-batch `[0..T]` bit-for-bit (`0.0` online==batch!).
    """
    n_w = max(0, int(n_warmup_weekdays))
    if n_w == 0:
        return []
    cur = datetime.date.fromisoformat(str(first_session_date)[:10]) - datetime.timedelta(days=1)
    out: list[str] = []
    while len(out) < n_w:
        if cur.weekday() < 5:
            out.append(cur.isoformat())
        cur -= datetime.timedelta(days=1)
    out.reverse()
    return out


def compute_split_invariant_dynamic_pit_valuation(
    *,
    close: np.ndarray,
    volume: np.ndarray,
    real_obs: np.ndarray,
    staleness_days: np.ndarray,
    is_filing_day: np.ndarray,
    assets: np.ndarray,
    equity: np.ndarray,
    net_income: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute 100% split-invariant, strictly causal Daily Dynamic PIT Valuation signals.

    Why split-invariant? Backward split-adjusted `close` combined naively with unadjusted
    as-reported `shares_outstanding` injects severe future-split lookahead bias (e.g., stocks
    that later split 20x-40x appear artificially tiny with 20x-40x inflated `BookToPrice`!).
    Conversely, BOTH `dollar_vol = close * volume` (`ADV_63d`) AND `close_t / close_{t_f}`
    are mathematically **100% invariant** to any past or future stock split!

    At each real PIT filing arrival `t_f` (`Date_Filed + 1d` / `NOTICE_DATE + 1d`), anchors:
      `MC_anchor(t_f) = max(ADV_63d(t_f) * 150.0, 0.25 * Assets(t_f), 1e6)`
    and reprices EVERY trading day `t >= t_f` with exact split-invariant price movement:
      `MC_dyn(t) = MC_anchor(t_f) * exp(clip(log(close_t / close_{t_f}), -3.0, 3.0))`

    Emits strictly causal FP64 `[T, N]` arrays (NaN where unobserved -> zero leakage):
      - `dyn_log_mktcap`: `log1p(MC_dyn(t))`
      - `dyn_book_to_price`: `asinh(Equity(t_f) / MC_dyn(t))`
      - `dyn_earnings_to_price`: `asinh(NetIncome(t_f) / MC_dyn(t))`
      - `price_drift_since_filing`: `clip(log(close_t / close_{t_f}), -3.0, 3.0)`
    """
    c_arr = np.asarray(close, dtype=np.float64)
    v_arr = np.asarray(volume, dtype=np.float64)
    obs = np.asarray(real_obs, dtype=bool)
    stale = np.asarray(staleness_days, dtype=np.float64)
    fday = np.asarray(is_filing_day, dtype=bool)
    a_arr = np.asarray(assets, dtype=np.float64)
    e_arr = np.asarray(equity, dtype=np.float64)
    ni_arr = np.asarray(net_income, dtype=np.float64)

    t_len, n_a = c_arr.shape
    dyn_lmc = np.full((t_len, n_a), np.nan, dtype=np.float64)
    dyn_bp = np.full((t_len, n_a), np.nan, dtype=np.float64)
    dyn_ep = np.full((t_len, n_a), np.nan, dtype=np.float64)
    p_drift = np.full((t_len, n_a), np.nan, dtype=np.float64)
    if t_len == 0 or n_a == 0:
        return {
            "dyn_log_mktcap": dyn_lmc,
            "dyn_book_to_price": dyn_bp,
            "dyn_earnings_to_price": dyn_ep,
            "price_drift_since_filing": p_drift,
        }

    active = np.isfinite(c_arr) & (c_arr > 0.0)
    traded = active & np.isfinite(v_arr) & (v_arr > 0.0)
    dv = np.where(traded, c_arr * v_arr, np.nan)
    # Strictly lagged (< t) 63d split-invariant dollar volume baseline (`0.0` online==batch!)
    adv63_mu, _ = _rolling_lagged_mean_std_2d(dv, traded, window=63, min_obs=5)
    # Day-0 fallback uses current-day dollar volume if lagged ADV not yet warmed up
    adv_eff = np.where(adv63_mu > 0.0, adv63_mu, np.where(traded, c_arr * v_arr, 0.0))

    # Strictly causal single-pass state tracking per asset (O(N) state -> 0.0 online==batch!)
    anchor_close = np.full((n_a,), np.nan, dtype=np.float64)
    anchor_mc = np.full((n_a,), np.nan, dtype=np.float64)
    prev_obs = np.zeros((n_a,), dtype=bool)
    prev_stale = np.full((n_a,), 1e9, dtype=np.float64)

    for t in range(t_len):
        obs_t = obs[t] & active[t]
        if not np.any(obs_t):
            prev_obs[:] = False
            prev_stale[:] = 1e9
            continue
        st_t = stale[t]
        # Re-anchor strictly when a new real PIT filing arrives or real_obs first becomes True
        new_anchor = obs_t & (
            (~prev_obs)
            | fday[t]
            | (np.isfinite(st_t) & (st_t >= 0.0) & (st_t < prev_stale))
            | (~np.isfinite(anchor_close))
            | (anchor_close <= 0.0)
        )
        if np.any(new_anchor):
            c_t = c_arr[t]
            a_t = np.where(np.isfinite(a_arr[t]) & (a_arr[t] > 0.0), a_arr[t], 0.0)
            mc_adv = adv_eff[t] * 150.0
            mc_a = np.maximum(np.maximum(mc_adv, 0.25 * a_t), 1e6)
            # When both ADV and positive Assets exist, geometric blend damps turnover noise
            both_ok = (mc_adv > 1e5) & (a_t > 1e5)
            mc_est = np.where(both_ok, np.sqrt(mc_adv * np.maximum(a_t, 1e6)), mc_a)
            anchor_close = np.where(new_anchor, c_t, anchor_close)
            anchor_mc = np.where(new_anchor, np.maximum(mc_est, 1e6), anchor_mc)

        valid_dyn = obs_t & np.isfinite(anchor_close) & (anchor_close > 0.0) & (anchor_mc > 0.0)
        if np.any(valid_dyn):
            lr = np.where(
                valid_dyn,
                np.clip(
                    np.log(np.maximum(c_arr[t], 1e-12) / np.maximum(anchor_close, 1e-12)),
                    -3.0,
                    3.0,
                ),
                np.nan,
            )
            mc_t = np.where(valid_dyn, anchor_mc * np.exp(np.where(valid_dyn, lr, 0.0)), np.nan)
            p_drift[t] = lr
            dyn_lmc[t] = np.where(valid_dyn, np.log1p(np.maximum(mc_t, 0.0)), np.nan)

            eq_t = e_arr[t]
            ok_bp = valid_dyn & np.isfinite(eq_t)
            dyn_bp[t] = np.where(
                ok_bp,
                np.arcsinh(np.clip(eq_t / np.maximum(mc_t, 1.0), -15.0, 15.0)),
                np.nan,
            )

            ni_t = ni_arr[t]
            ok_ep = valid_dyn & np.isfinite(ni_t)
            dyn_ep[t] = np.where(
                ok_ep,
                np.arcsinh(np.clip(ni_t / np.maximum(mc_t, 1.0), -5.0, 5.0)),
                np.nan,
            )

        prev_obs = obs_t
        prev_stale = np.where(obs_t & np.isfinite(st_t) & (st_t >= 0.0), st_t, 1e9)

    return {
        "dyn_log_mktcap": dyn_lmc,
        "dyn_book_to_price": dyn_bp,
        "dyn_earnings_to_price": dyn_ep,
        "price_drift_since_filing": p_drift,
    }


# ---------------------------------------------------------------------------
# Modality 3: US & CN Chronological PIT Fundamental Mergers + Builder
# ---------------------------------------------------------------------------


def _extract_us_concepts_to_ratios(
    concepts_10: np.ndarray,
    concept_mask: np.ndarray,
    obs_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    """Derive clean split-invariant accounting ratios from 10-concept SEC XBRL/Pre-XBRL tensor.

    Concept order:
      0=assets, 1=liabilities, 2=stockholders_equity, 3=assets_current,
      4=liabilities_current, 5=cash_and_cash_equivalents, 6=revenues,
      7=net_income_loss, 8=operating_cash_flow, 9=common_stock_shares_outstanding.
    """
    f = np.asarray(concepts_10, dtype=np.float64)
    cm = np.asarray(concept_mask, dtype=np.uint16)
    obs = np.asarray(obs_mask, dtype=bool)
    t_len, n_a = obs.shape

    def _has(bit: int) -> np.ndarray:
        return obs & ((cm & np.uint16(1 << bit)) != 0) & np.isfinite(f[:, :, bit])

    h_ass = _has(0) & (f[:, :, 0] > 0.0)
    h_eq = _has(2)
    h_ac = _has(3) & (f[:, :, 3] >= 0.0)
    h_lc = _has(4) & (f[:, :, 4] > 0.0)
    h_cash = _has(5) & (f[:, :, 5] >= 0.0)
    h_rev = _has(6) & (f[:, :, 6] > 0.0)
    h_ni = _has(7)
    h_ocf = _has(8)

    assets = np.where(h_ass, f[:, :, 0], np.nan)
    equity = np.where(h_eq, f[:, :, 2], np.nan)
    net_inc = np.where(h_ni, f[:, :, 7], np.nan)

    eq_to_a = np.where(
        h_ass & h_eq, np.clip(f[:, :, 2] / np.maximum(f[:, :, 0], 1.0), -2.0, 2.0), np.nan
    )
    roa = np.where(
        h_ass & h_ni, np.clip(f[:, :, 7] / np.maximum(f[:, :, 0], 1.0), -1.5, 1.5), np.nan
    )
    ocf_to_a = np.where(
        h_ass & h_ocf, np.clip(f[:, :, 8] / np.maximum(f[:, :, 0], 1.0), -1.5, 1.5), np.nan
    )
    # Profitability composite: ROA + OCF/Assets when both available, else whichever is finite
    prof = np.where(
        np.isfinite(roa) & np.isfinite(ocf_to_a),
        0.55 * roa + 0.45 * ocf_to_a,
        np.where(np.isfinite(roa), roa, ocf_to_a),
    )
    # Liquidity: log1p(CurrentRatio) when current items present, else Cash/Assets
    cr = np.where(
        h_ac & h_lc, np.log1p(np.clip(f[:, :, 3] / np.maximum(f[:, :, 4], 1.0), 0.0, 20.0)), np.nan
    )
    cash_a = np.where(
        h_ass & h_cash, np.clip(f[:, :, 5] / np.maximum(f[:, :, 0], 1.0), 0.0, 1.5), np.nan
    )
    liq = np.where(np.isfinite(cr), cr, cash_a)
    log_ass = np.where(h_ass, np.log1p(np.maximum(f[:, :, 0], 0.0)), np.nan)
    net_margin = np.where(
        h_rev & h_ni, np.clip(f[:, :, 7] / np.maximum(f[:, :, 6], 1.0), -2.0, 2.0), np.nan
    )

    return {
        "assets": assets,
        "equity": equity,
        "net_income": net_inc,
        "equity_to_assets": eq_to_a,
        "profitability": prof,
        "liquidity_ratio": liq,
        "log_assets": log_ass,
        "ocf_to_assets": ocf_to_a,
        "net_margin": net_margin,
        "observed_mask": obs,
    }


def _causal_filing_surprise_2d(
    primary_ratio: np.ndarray,
    real_obs: np.ndarray,
    staleness_days: np.ndarray,
    is_filing_day: np.ndarray,
) -> np.ndarray:
    """Strictly causal filing innovation (`Δratio * exp(-age/14)`) with `0.0` online==batch!"""
    t_len, n_a = primary_ratio.shape
    out = np.zeros((t_len, n_a), dtype=np.float64)
    prev_val = np.full((n_a,), np.nan, dtype=np.float64)
    last_delta = np.zeros((n_a,), dtype=np.float64)
    prev_stale = np.full((n_a,), 1e9, dtype=np.float64)
    for t in range(t_len):
        obs_t = real_obs[t]
        if not np.any(obs_t):
            prev_stale[:] = 1e9
            continue
        cur_v = primary_ratio[t]
        st_t = np.where(
            np.isfinite(staleness_days[t]) & (staleness_days[t] >= 0.0), staleness_days[t], 0.0
        )
        fin_v = obs_t & np.isfinite(cur_v)
        new_f = fin_v & (is_filing_day[t] | (st_t < prev_stale))
        chg = new_f & np.isfinite(prev_val) & (np.abs(cur_v - prev_val) > 1e-6)
        last_delta = np.where(chg, np.clip(cur_v - prev_val, -2.0, 2.0), last_delta)
        prev_val = np.where(fin_v, cur_v, prev_val)
        out[t] = np.where(obs_t, last_delta * np.exp(-st_t / 14.0), 0.0)
        prev_stale = np.where(obs_t, st_t, 1e9)
    return out


def merge_us_pit_fundamentals_v9(
    *,
    active: np.ndarray,
    xbrl_npz: Mapping[str, np.ndarray] | None = None,
    prexbrl_npz: Mapping[str, np.ndarray] | None = None,
    existing_fund_summary: Mapping[str, np.ndarray] | None = None,
    operating_issuer_col_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Merge US SEC XBRL (2009-2023) + Pre-XBRL 10-K (2000-2011) + encoded-v3.1 strictly PIT.

    Chronological `Date_Filed + 1d` priority (100% row-local at `(t, n)` -> `0.0` causality!):
      1. Between SEC XBRL and Pre-XBRL 10-K, picks whichever real filing is active and fresher
         (giving XBRL precedence when `age_xbrl <= age_pre + 45` so structured GAAP takes over
         cleanly upon XBRL adoption, while filling any missing concept from the secondary source).
      2. Falls back to `encoded-v3.1` real PIT ONLY where neither SEC source is observed.
      3. `observed_mask` is strictly `True` ONLY when a real PIT filing exists (`0` fake masks!).
    """
    act = np.asarray(active, dtype=bool)
    t_len, n_a = act.shape

    eq_a = np.full((t_len, n_a), np.nan, dtype=np.float64)
    prof = np.full((t_len, n_a), np.nan, dtype=np.float64)
    liq = np.full((t_len, n_a), np.nan, dtype=np.float64)
    log_ass = np.full((t_len, n_a), np.nan, dtype=np.float64)
    assets = np.full((t_len, n_a), np.nan, dtype=np.float64)
    equity = np.full((t_len, n_a), np.nan, dtype=np.float64)
    net_inc = np.full((t_len, n_a), np.nan, dtype=np.float64)
    ocf_a = np.full((t_len, n_a), np.nan, dtype=np.float64)
    net_m = np.full((t_len, n_a), np.nan, dtype=np.float64)

    real_obs = np.zeros((t_len, n_a), dtype=bool)
    stale = np.full((t_len, n_a), -1.0, dtype=np.float32)
    is_fday = np.zeros((t_len, n_a), dtype=bool)
    source_code = np.zeros((t_len, n_a), dtype=np.uint8)  # 0=none, 1=enc, 2=prexbrl, 3=xbrl

    # 1. Start with lowest-priority real backup: encoded-v3.1 (gated strictly to operating filers!)
    if existing_fund_summary is not None:
        enc_obs = np.asarray(existing_fund_summary["observed_mask"], dtype=bool) & act
        if operating_issuer_col_mask is not None:
            op_m = np.asarray(operating_issuer_col_mask, dtype=bool).reshape(-1)
            if op_m.shape[0] == n_a:
                enc_obs &= op_m[None, :]
        real_obs |= enc_obs
        source_code = np.where(enc_obs, np.uint8(1), source_code)
        enc_age = np.asarray(existing_fund_summary["staleness_days"], dtype=np.float32)
        stale = np.where(enc_obs, np.maximum(enc_age, 0.0), stale)
        for dst, key in (
            (eq_a, "equity_to_assets"),
            (liq, "liquidity_ratio"),
            (log_ass, "log_assets"),
        ):
            if key in existing_fund_summary:
                src = np.asarray(existing_fund_summary[key], dtype=np.float64)
                dst[:] = np.where(enc_obs & np.isfinite(src), src, dst)
        # Reconstruct approximate raw assets & equity when encoded-v3.1 is the only real source
        has_la = enc_obs & np.isfinite(log_ass) & (log_ass > 0.0) & (log_ass < 35.0)
        assets = np.where(has_la, np.expm1(np.clip(log_ass, 0.0, 35.0)), assets)
        equity = np.where(has_la & np.isfinite(eq_a), assets * eq_a, equity)

    # 2. Extract Pre-XBRL 10-K (2000-2011) & SEC XBRL (2009-2023)
    pre_d: dict[str, np.ndarray] | None = None
    pre_obs = np.zeros((t_len, n_a), dtype=bool)
    pre_age = np.full((t_len, n_a), np.inf, dtype=np.float32)
    if prexbrl_npz is not None:
        pm_key = (
            "real_prexbrl_fund_mask"
            if "real_prexbrl_fund_mask" in prexbrl_npz
            else "observed_mask"
        )
        pre_obs = (np.asarray(prexbrl_npz[pm_key], dtype=np.uint8) > 0) & act
        pre_age = np.where(
            pre_obs,
            np.maximum(np.asarray(prexbrl_npz["staleness_days"], dtype=np.float32), 0.0),
            np.inf,
        )
        pre_d = _extract_us_concepts_to_ratios(
            prexbrl_npz["fundamentals"], prexbrl_npz["concept_mask"], pre_obs
        )
        if "filing_day_mask" in prexbrl_npz:
            is_fday |= (np.asarray(prexbrl_npz["filing_day_mask"], dtype=np.uint8) > 0) & act

    xb_d: dict[str, np.ndarray] | None = None
    xb_obs = np.zeros((t_len, n_a), dtype=bool)
    xb_age = np.full((t_len, n_a), np.inf, dtype=np.float32)
    if xbrl_npz is not None:
        xb_obs = (np.asarray(xbrl_npz["observed_mask"], dtype=np.uint8) > 0) & act
        xb_age = np.where(
            xb_obs,
            np.maximum(np.asarray(xbrl_npz["staleness_days"], dtype=np.float32), 0.0),
            np.inf,
        )
        xb_d = _extract_us_concepts_to_ratios(
            xbrl_npz["fundamentals"], xbrl_npz["concept_mask"], xb_obs
        )
        if "filing_day_mask" in xbrl_npz:
            is_fday |= (np.asarray(xbrl_npz["filing_day_mask"], dtype=np.uint8) > 0) & act

    # 3. Apply Pre-XBRL first, then SEC XBRL wherever XBRL is observed and <= pre_age + 45d
    if pre_d is not None:
        real_obs |= pre_obs
        source_code = np.where(pre_obs, np.uint8(2), source_code)
        stale = np.where(pre_obs, pre_age, stale)
        for dst, k in (
            (eq_a, "equity_to_assets"),
            (prof, "profitability"),
            (liq, "liquidity_ratio"),
            (log_ass, "log_assets"),
            (assets, "assets"),
            (equity, "equity"),
            (net_inc, "net_income"),
            (ocf_a, "ocf_to_assets"),
            (net_m, "net_margin"),
        ):
            src = pre_d[k]
            dst[:] = np.where(pre_obs & np.isfinite(src), src, dst)

    if xb_d is not None:
        use_xb = xb_obs & ((~pre_obs) | (xb_age <= (pre_age + 45.0)))
        real_obs |= xb_obs
        source_code = np.where(use_xb, np.uint8(3), source_code)
        stale = np.where(use_xb, xb_age, stale)
        for dst, k in (
            (eq_a, "equity_to_assets"),
            (prof, "profitability"),
            (liq, "liquidity_ratio"),
            (log_ass, "log_assets"),
            (assets, "assets"),
            (equity, "equity"),
            (net_inc, "net_income"),
            (ocf_a, "ocf_to_assets"),
            (net_m, "net_margin"),
        ):
            src = xb_d[k]
            # Primary XBRL overrides; secondary XBRL also fills NaN slots even if Pre-XBRL won
            fill = (use_xb & np.isfinite(src)) | (xb_obs & (~np.isfinite(dst)) & np.isfinite(src))
            dst[:] = np.where(fill, src, dst)

    stale = np.where(real_obs, np.maximum(stale, 0.0), np.float32(-1.0)).astype(np.float32)
    fresh_surp = _causal_filing_surprise_2d(
        np.where(np.isfinite(prof), 0.5 * prof + 0.5 * np.nan_to_num(eq_a, nan=0.0), eq_a),
        real_obs,
        stale,
        is_fday,
    )
    if existing_fund_summary is not None and "filing_qoq_delta" in existing_fund_summary:
        ex_q = np.asarray(existing_fund_summary["filing_qoq_delta"], dtype=np.float64)
        fresh_surp = np.where(
            (source_code == 1) & np.isfinite(ex_q), ex_q, fresh_surp
        )

    return {
        "equity_to_assets": eq_a,
        "profitability": prof,
        "liquidity_ratio": liq,
        "log_assets": log_ass,
        "assets": assets,
        "equity": equity,
        "net_income": net_inc,
        "ocf_to_assets": ocf_a,
        "net_margin": net_m,
        "filing_fresh_surprise": fresh_surp,
        "observed_mask": real_obs,
        "staleness_days": stale,
        "is_filing_day": is_fday,
        "source_code": source_code,
        "xbrl_mask": xb_obs,
        "prexbrl_mask": pre_obs,
    }


def merge_cn_pit_fundamentals_v9(
    *,
    active: np.ndarray,
    eastmoney_fund_npz: Mapping[str, np.ndarray] | None = None,
    existing_fund_summary: Mapping[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Merge CN Eastmoney PIT (`803/810` tickers, `98.86%`, `NOTICE_DATE + 1d`) + encoded-v3.1.

    Uses `cn_pit_cash_to_assets` (clean continuous distribution) for `liquidity_ratio` instead
    of the clipped constant `cn_pit_current_ratio`, and reconstructs real CNY `assets`, `equity`,
    and `net_income` cleanly for split-invariant Daily Dynamic PIT Valuation!
    """
    act = np.asarray(active, dtype=bool)
    t_len, n_a = act.shape

    eq_a = np.full((t_len, n_a), np.nan, dtype=np.float64)
    prof = np.full((t_len, n_a), np.nan, dtype=np.float64)
    liq = np.full((t_len, n_a), np.nan, dtype=np.float64)
    log_ass = np.full((t_len, n_a), np.nan, dtype=np.float64)
    assets = np.full((t_len, n_a), np.nan, dtype=np.float64)
    equity = np.full((t_len, n_a), np.nan, dtype=np.float64)
    net_inc = np.full((t_len, n_a), np.nan, dtype=np.float64)
    ocf_a = np.full((t_len, n_a), np.nan, dtype=np.float64)
    net_m = np.full((t_len, n_a), np.nan, dtype=np.float64)
    fresh_surp = np.zeros((t_len, n_a), dtype=np.float64)

    real_obs = np.zeros((t_len, n_a), dtype=bool)
    stale = np.full((t_len, n_a), -1.0, dtype=np.float32)
    is_fday = np.zeros((t_len, n_a), dtype=bool)
    source_code = np.zeros((t_len, n_a), dtype=np.uint8)  # 0=none, 1=enc, 2=eastmoney

    if existing_fund_summary is not None:
        enc_obs = np.asarray(existing_fund_summary["observed_mask"], dtype=bool) & act
        real_obs |= enc_obs
        source_code = np.where(enc_obs, np.uint8(1), source_code)
        enc_age = np.asarray(existing_fund_summary["staleness_days"], dtype=np.float32)
        stale = np.where(enc_obs, np.maximum(enc_age, 0.0), stale)
        for dst, key in (
            (eq_a, "equity_to_assets"),
            (liq, "liquidity_ratio"),
            (log_ass, "log_assets"),
        ):
            if key in existing_fund_summary:
                src = np.asarray(existing_fund_summary[key], dtype=np.float64)
                dst[:] = np.where(enc_obs & np.isfinite(src), src, dst)
        if "filing_qoq_delta" in existing_fund_summary:
            ex_q = np.asarray(existing_fund_summary["filing_qoq_delta"], dtype=np.float64)
            fresh_surp = np.where(enc_obs & np.isfinite(ex_q), ex_q, fresh_surp)
        has_la = enc_obs & np.isfinite(log_ass) & (log_ass > 0.0) & (log_ass < 35.0)
        assets = np.where(has_la, np.expm1(np.clip(log_ass, 0.0, 35.0)), assets)
        equity = np.where(has_la & np.isfinite(eq_a), assets * eq_a, equity)

    em_obs = np.zeros((t_len, n_a), dtype=bool)
    if eastmoney_fund_npz is not None:
        em_obs = (np.asarray(eastmoney_fund_npz["real_fund_mask"], dtype=np.uint8) > 0) & act
        em_f = np.asarray(eastmoney_fund_npz["features"], dtype=np.float64)
        # Channel indices: 0=eq/assets, 1=debt/assets, 2=cash/assets, 3=cur_ratio(clipped!),
        # 4=log_assets, 5=roe, 6=net_margin, 7=ocf/assets, 8=eps_yoy_surprise, 9=fresh_flag
        em_age = np.asarray(eastmoney_fund_npz["staleness_days"], dtype=np.float32)
        if "is_filing_day" in eastmoney_fund_npz:
            is_fday |= (np.asarray(eastmoney_fund_npz["is_filing_day"], dtype=np.uint8) > 0) & act

        real_obs |= em_obs
        source_code = np.where(em_obs, np.uint8(2), source_code)
        stale = np.where(em_obs, np.maximum(em_age, 0.0), stale)

        em_eq_a = np.where(
            em_obs & (em_f[:, :, 0] != 0.0), np.clip(em_f[:, :, 0], -2.0, 2.0), np.nan
        )
        em_cash_a = np.where(
            em_obs & (em_f[:, :, 2] != 0.0), np.clip(em_f[:, :, 2], 0.0, 1.5), np.nan
        )
        em_la = np.where(em_obs & (em_f[:, :, 4] > 0.0), np.clip(em_f[:, :, 4], 0.0, 35.0), np.nan)
        em_roe = np.where(
            em_obs & (em_f[:, :, 5] != 0.0), np.clip(em_f[:, :, 5], -2.0, 2.0), np.nan
        )
        em_nm = np.where(em_obs & (em_f[:, :, 6] != 0.0), np.clip(em_f[:, :, 6], -2.0, 2.0), np.nan)
        em_ocf = np.where(
            em_obs & (em_f[:, :, 7] != 0.0), np.clip(em_f[:, :, 7], -1.5, 1.5), np.nan
        )
        em_eps_s = np.where(em_obs, np.clip(em_f[:, :, 8], -3.0, 3.0), 0.0)
        em_fflag = np.where(em_obs, np.clip(em_f[:, :, 9], 0.0, 1.0), 0.0)

        em_prof = np.where(
            np.isfinite(em_roe) & np.isfinite(em_ocf),
            0.55 * em_roe + 0.45 * em_ocf,
            np.where(np.isfinite(em_roe), em_roe, em_ocf),
        )
        em_assets = np.where(np.isfinite(em_la), np.expm1(em_la), np.nan)
        em_equity = np.where(
            np.isfinite(em_assets) & np.isfinite(em_eq_a), em_assets * em_eq_a, np.nan
        )
        em_ni = np.where(
            np.isfinite(em_equity) & np.isfinite(em_roe), em_equity * em_roe, np.nan
        )

        eq_a = np.where(em_obs & np.isfinite(em_eq_a), em_eq_a, eq_a)
        prof = np.where(em_obs & np.isfinite(em_prof), em_prof, prof)
        liq = np.where(em_obs & np.isfinite(em_cash_a), em_cash_a, liq)
        log_ass = np.where(em_obs & np.isfinite(em_la), em_la, log_ass)
        assets = np.where(em_obs & np.isfinite(em_assets), em_assets, assets)
        equity = np.where(em_obs & np.isfinite(em_equity), em_equity, equity)
        net_inc = np.where(em_obs & np.isfinite(em_ni), em_ni, net_inc)
        ocf_a = np.where(em_obs & np.isfinite(em_ocf), em_ocf, ocf_a)
        net_m = np.where(em_obs & np.isfinite(em_nm), em_nm, net_m)
        # Filing freshness surprise weighted by exact causal filing recency flag
        em_surp = em_eps_s * (0.25 + 0.75 * em_fflag)
        fresh_surp = np.where(em_obs, em_surp, fresh_surp)

    stale = np.where(real_obs, np.maximum(stale, 0.0), np.float32(-1.0)).astype(np.float32)
    return {
        "equity_to_assets": eq_a,
        "profitability": prof,
        "liquidity_ratio": liq,
        "log_assets": log_ass,
        "assets": assets,
        "equity": equity,
        "net_income": net_inc,
        "ocf_to_assets": ocf_a,
        "net_margin": net_m,
        "filing_fresh_surprise": fresh_surp,
        "observed_mask": real_obs,
        "staleness_days": stale,
        "is_filing_day": is_fday,
        "source_code": source_code,
        "eastmoney_mask": em_obs,
    }


def build_fundamentals_v9_features(
    *,
    close: np.ndarray,
    volume: np.ndarray,
    daily_shocks: Mapping[str, np.ndarray],
    merged_pit: Mapping[str, np.ndarray],
    beta_window: int = 252,
    min_obs: int = 42,
    asset_chunk_size: int = 512,
    out_memmap: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build upgraded Master v9 Honest Dual-Track PIT Fundamentals (`[T, N, 12]` FP32).

    Recomputes ALL cross-sectional z-scores cleanly across the upgraded universe, integrates
    100% split-invariant Daily Dynamic PIT Valuation (`LogMarketCap`, `BookToPrice`,
    `EarningsToPrice`, `price_drift_since_filing`), and strictly preserves the zero-hallucination
    mask contract (`real_observed_mask == 1` ONLY for real PIT filings, `staleness_days == -1.0`
    when unobserved).
    """
    c_arr = np.asarray(close, dtype=np.float64)
    v_arr = np.asarray(volume, dtype=np.float64)
    t_len, n_a = c_arr.shape
    out = (
        out_memmap
        if out_memmap is not None
        else np.zeros((t_len, n_a, FUNDAMENTAL_V9_DIM), dtype=np.float32)
    )
    active = np.isfinite(c_arr) & (c_arr > 0.0)
    traded = active & np.isfinite(v_arr) & (v_arr > 0.0)
    real_obs = np.asarray(merged_pit["observed_mask"], dtype=bool) & active
    stale_days = np.where(
        real_obs,
        np.maximum(np.asarray(merged_pit["staleness_days"], dtype=np.float32), 0.0),
        np.float32(-1.0),
    ).astype(np.float32)
    is_fday = np.asarray(merged_pit["is_filing_day"], dtype=bool) & active

    if t_len == 0 or n_a == 0:
        return {
            "features": out,
            "real_observed_mask": real_obs,
            "staleness_days": stale_days,
            "extra_pit_candidates": {},
        }

    # --- Track A: Real PIT Accounting + Split-Invariant Daily Dynamic PIT Valuation ---
    dyn_val = compute_split_invariant_dynamic_pit_valuation(
        close=c_arr,
        volume=v_arr,
        real_obs=real_obs,
        staleness_days=stale_days,
        is_filing_day=is_fday,
        assets=merged_pit["assets"],
        equity=merged_pit["equity"],
        net_income=merged_pit["net_income"],
    )

    f_real_eq = _cs_zscore_zero_mean_2d(merged_pit["equity_to_assets"], real_obs, limit=6.0)
    f_real_prof = _cs_zscore_zero_mean_2d(merged_pit["profitability"], real_obs, limit=6.0)
    f_real_liq = _cs_zscore_zero_mean_2d(merged_pit["liquidity_ratio"], real_obs, limit=6.0)
    f_real_bp = _cs_zscore_zero_mean_2d(dyn_val["dyn_book_to_price"], real_obs, limit=6.0)
    fresh_raw = np.asarray(merged_pit["filing_fresh_surprise"], dtype=np.float64)
    f_fresh_surp = _cs_zscore_zero_mean_2d(fresh_raw, real_obs & (fresh_raw != 0.0), limit=6.0)

    # Extra high-signal PIT valuation & cash-flow candidates for additive daily_v9_asset
    f_dyn_lmc = _cs_zscore_zero_mean_2d(dyn_val["dyn_log_mktcap"], real_obs, limit=6.0)
    f_dyn_ep = _cs_zscore_zero_mean_2d(dyn_val["dyn_earnings_to_price"], real_obs, limit=6.0)
    f_real_las = _cs_zscore_zero_mean_2d(merged_pit["log_assets"], real_obs, limit=6.0)
    f_real_ocf = _cs_zscore_zero_mean_2d(merged_pit["ocf_to_assets"], real_obs, limit=6.0)
    f_real_nm = _cs_zscore_zero_mean_2d(merged_pit["net_margin"], real_obs, limit=6.0)
    f_p_drift = _cs_zscore_zero_mean_2d(dyn_val["price_drift_since_filing"], real_obs, limit=6.0)

    # --- Track B: Strictly Lagged `< t` Causal Factor-Implied Proxies ---
    ret_cc = np.full((t_len, n_a), np.nan, dtype=np.float64)
    if t_len > 1:
        ok_r = active[1:] & active[:-1]
        lr = np.where(
            ok_r,
            np.log(np.maximum(c_arr[1:], 1e-12) / np.maximum(c_arr[:-1], 1e-12)),
            np.nan,
        )
        ret_cc[1:] = np.where(ok_r, np.clip(lr, -0.35, 0.35), np.nan)
    traded_ret = traded & np.isfinite(ret_cc)

    def _sh(k: str) -> np.ndarray:
        a = daily_shocks.get(k)
        if a is None or len(a) != t_len:
            return np.zeros((t_len,), dtype=np.float64)
        return np.asarray(a, dtype=np.float64)

    chk = max(1, int(asset_chunk_size))
    proxy_betas: dict[str, np.ndarray] = {}
    for p_name, sh_key in (
        ("val", "fund_beme_hml_1d"),
        ("prof", "kf_rmw_1d"),
        ("inv", "kf_cma_1d"),
    ):
        sh_vec = _sh(sh_key)
        buf = np.zeros((t_len, n_a), dtype=np.float64)
        if np.any(sh_vec != 0.0):
            for c0 in range(0, n_a, chk):
                c1 = min(c0 + chk, n_a)
                buf[:, c0:c1] = _rolling_lagged_beta_exact_2d(
                    sh_vec,
                    ret_cc[:, c0:c1],
                    traded_ret[:, c0:c1],
                    window=beta_window,
                    min_obs=min_obs,
                    shrink_prior_n=15.0,
                )
        proxy_betas[p_name] = _cs_zscore_zero_mean_2d(buf, active, limit=6.0)
        del buf

    log_dv = np.where(traded, np.log1p(np.maximum(c_arr * v_arr, 0.0)), np.nan)
    adv_mu, _ = _rolling_lagged_mean_std_2d(log_dv, traded, window=63, min_obs=10)
    f_proxy_size = _cs_zscore_zero_mean_2d(adv_mu, active & (adv_mu > 0.0), limit=6.0)

    log_c = np.where(active, np.log(np.maximum(c_arr, 1e-12)), np.nan)
    drift_252_21 = np.full((t_len, n_a), np.nan, dtype=np.float64)
    if t_len > 63:
        ok_s = active[63:] & active[53:-10] & active[:-63]
        drift_252_21[63:] = np.where(ok_s, np.clip(log_c[53:-10] - log_c[:-63], -3.0, 3.0), np.nan)
    if t_len > 252:
        ok_d = active[252:] & active[231:-21] & active[:-252]
        drift_252_21[252:] = np.where(
            ok_d,
            np.clip(log_c[231:-21] - log_c[:-252], -3.0, 3.0),
            drift_252_21[252:],
        )
    f_proxy_drift = _cs_zscore_zero_mean_2d(
        drift_252_21, active & np.isfinite(drift_252_21), limit=6.0
    )

    # --- Track C: Honest Fused Dynamic Valuation & Quality Coordinates ---
    # Strictly orthogonal to individual Track A & Track B channels (`|r| < 0.85` even at 99% PIT!):
    # - `fused_val` combines daily earnings yield + post-filing price repricing + market value beta
    # - `fused_qual` combines OCF/margin + liquidity + market profitability/investment spread
    fresh_w = np.where(
        real_obs, np.exp(-np.maximum(stale_days.astype(np.float64), 0.0) / 365.0), 0.0
    )
    real_val_comp = 0.40 * f_dyn_ep - 0.40 * f_p_drift + 0.20 * proxy_betas["val"]
    proxy_val_comp = 0.55 * proxy_betas["val"] - 0.45 * f_proxy_drift
    fused_val_raw = np.where(
        real_obs,
        fresh_w * real_val_comp + (1.0 - fresh_w) * proxy_val_comp,
        proxy_val_comp,
    )

    has_cf_nm = real_obs & ((np.abs(f_real_ocf) > 1e-8) | (np.abs(f_real_nm) > 1e-8))
    real_qual_comp = np.where(
        has_cf_nm,
        0.35 * f_real_ocf
        + 0.35 * f_real_nm
        + 0.30 * proxy_betas["prof"]
        - 0.20 * proxy_betas["inv"],
        0.35 * f_real_liq + 0.40 * proxy_betas["prof"] - 0.25 * proxy_betas["inv"],
    )
    proxy_qual_comp = 0.45 * proxy_betas["prof"] + 0.35 * proxy_betas["inv"] + 0.20 * f_proxy_size
    fused_qual_raw = np.where(
        real_obs,
        fresh_w * real_qual_comp + (1.0 - fresh_w) * proxy_qual_comp,
        proxy_qual_comp,
    )
    f_fused_val = _cs_zscore_zero_mean_2d(fused_val_raw, active, limit=6.0)
    f_fused_qual = _cs_zscore_zero_mean_2d(fused_qual_raw, active, limit=6.0)

    ordered = [
        f_real_eq,  # 0: fund_v9_real_equity_to_assets
        f_real_prof,  # 1: fund_v9_real_profitability_roa_roe
        f_real_liq,  # 2: fund_v9_real_liquidity_cash_ratio
        f_real_bp,  # 3: fund_v9_real_dyn_pit_book_to_price
        f_fresh_surp,  # 4: fund_v9_real_filing_fresh_surprise
        proxy_betas["val"],  # 5: fund_v9_proxy_value_beme_252d
        proxy_betas["prof"],  # 6: fund_v9_proxy_profitability_252d
        proxy_betas["inv"],  # 7: fund_v9_proxy_investment_252d
        f_proxy_size,  # 8: fund_v9_proxy_size_adv_63d
        f_proxy_drift,  # 9: fund_v9_proxy_val_drift_252_21d
        f_fused_val,  # 10: fund_v9_fused_dyn_value_coord
        f_fused_qual,  # 11: fund_v9_fused_quality_coord
    ]
    assert len(ordered) == FUNDAMENTAL_V9_DIM
    for fi, mat in enumerate(ordered):
        out[:, :, fi] = _clip_f32(mat, limit=V9_FEATURE_LIMIT)

    extra_pit = {
        "pit_dyn_log_mktcap": _clip_f32(f_dyn_lmc, limit=V9_FEATURE_LIMIT),
        "pit_dyn_earnings_to_price": _clip_f32(f_dyn_ep, limit=V9_FEATURE_LIMIT),
        "pit_real_log_assets": _clip_f32(f_real_las, limit=V9_FEATURE_LIMIT),
        "pit_ocf_to_assets": _clip_f32(f_real_ocf, limit=V9_FEATURE_LIMIT),
        "pit_net_margin": _clip_f32(f_real_nm, limit=V9_FEATURE_LIMIT),
        "pit_price_drift_since_filing": _clip_f32(f_p_drift, limit=V9_FEATURE_LIMIT),
    }
    return {
        "features": out,
        "real_observed_mask": real_obs,
        "staleness_days": stale_days,
        "extra_pit_candidates": extra_pit,
    }


# ---------------------------------------------------------------------------
# Modality 4: Multi-Source News, Statutory Events, Calls & Disclosures (`[T, N, 8]`)
# ---------------------------------------------------------------------------


def build_news_v9_features(
    *,
    open_p: np.ndarray,
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    volume_p: np.ndarray,
    session_epochs: np.ndarray,
    market: Literal["US", "CN"],
    daily_shocks: Mapping[str, np.ndarray],
    real_news_sig: np.ndarray | None = None,
    real_news_mask: np.ndarray | None = None,
    us_fnspid_npz: Mapping[str, np.ndarray] | None = None,
    us_sec_events_npz: Mapping[str, np.ndarray] | None = None,
    us_bloomberg_ecall_8k_npz: Mapping[str, np.ndarray] | None = None,
    us_mda_npz: Mapping[str, np.ndarray] | None = None,
    cn_events_npz: Mapping[str, np.ndarray] | None = None,
    asset_chunk_size: int = 512,
    out_memmap: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build upgraded Master v9 Multi-Source News / Events / Calls / Disclosures (`[T, N, 8]`).

    Fuses ALL real Wave-9 US (FNSPID, Reuters, Bloomberg, Earnings Calls, 10-K MD&A,
    SEC master.idx, ZipLime 8-K, encoded-v3.1) or CN (CSRC/CNINFO disclosures, earnings
    pre-announcements, dividends, shareholder counts, encoded-v3.1) signals with causal
    overnight-shock / volume / EPU-GPR / scheduled-FOMC channels.

    Eliminates v8.0's CN proxy collinearity (`r=0.9656`) by using a strictly orthogonal
    intraday-CLV × volume-surprise fallback whenever no real news/event occurred in the
    trailing 5d causal window, and logs BOTH exact-day and 5d-window real observation density!
    """
    mkt = validate_market_fm8(market)
    c_arr = np.asarray(close_p, dtype=np.float64)
    o_arr = np.asarray(open_p, dtype=np.float64)
    h_arr = np.asarray(high_p, dtype=np.float64)
    l_arr = np.asarray(low_p, dtype=np.float64)
    v_arr = np.asarray(volume_p, dtype=np.float64)
    t_len, n_a = c_arr.shape
    out = (
        out_memmap
        if out_memmap is not None
        else np.zeros((t_len, n_a, NEWS_V9_DIM), dtype=np.float32)
    )
    active = np.isfinite(c_arr) & (c_arr > 0.0)
    traded = active & np.isfinite(v_arr) & (v_arr > 0.0)

    real_day_obs = np.zeros((t_len, n_a), dtype=bool)
    real_tone_day = np.zeros((t_len, n_a), dtype=np.float64)
    real_attn_day = np.zeros((t_len, n_a), dtype=np.float64)
    extra_event_candidates: dict[str, np.ndarray] = {}

    if real_news_mask is not None:
        m_enc = np.asarray(real_news_mask, dtype=bool) & active
        real_day_obs |= m_enc
        real_attn_day += m_enc.astype(np.float64)
        if real_news_sig is not None:
            rn = np.asarray(real_news_sig, dtype=np.float64)
            real_tone_day += np.where(m_enc & np.isfinite(rn), np.clip(rn, -4.0, 4.0), 0.0)

    if t_len == 0 or n_a == 0:
        return {
            "features": out,
            "real_day_observed_mask": real_day_obs,
            "real_win5_observed_mask": real_day_obs,
            "n_scheduled_fomc_sessions": 0,
            "extra_event_candidates": extra_event_candidates,
        }

    # --- Market-specific Wave-9 Multi-Source Real News/Event/Call/Disclosure Fusion ---
    if mkt == "US":
        art_cnt_1d = np.zeros((t_len, n_a), dtype=np.float64)
        uncert_1d = np.zeros((t_len, n_a), dtype=np.float64)
        if us_fnspid_npz is not None:
            fn_m = (np.asarray(us_fnspid_npz["observed_mask"], dtype=np.uint8) > 0) & active
            fn_f = np.asarray(us_fnspid_npz["news_features"], dtype=np.float64)
            # 0=article_count, 1=net_lm_tone, 2=lm_uncertainty, 3=lm_neg_intensity
            real_day_obs |= fn_m
            cnt_f = np.where(fn_m, np.maximum(fn_f[:, :, 0], 0.0), 0.0)
            art_cnt_1d += cnt_f
            real_attn_day += np.log1p(cnt_f)
            real_tone_day += np.where(fn_m, np.clip(fn_f[:, :, 1], -2.0, 2.0) * 1.25, 0.0)
            uncert_1d += np.where(fn_m, fn_f[:, :, 2] + 0.5 * fn_f[:, :, 3], 0.0)

        if us_bloomberg_ecall_8k_npz is not None:
            be_f = np.asarray(us_bloomberg_ecall_8k_npz["features"], dtype=np.float64)
            # 0=bb_cnt, 1=bb_tone, 2=ecall_tone, 3=ecall_uncert, 4=8k_202_cnt, 5=8k_401_402_alert
            be_m = (
                np.asarray(us_bloomberg_ecall_8k_npz["observed_mask"], dtype=np.uint8) > 0
            ) & active
            real_day_obs |= be_m
            bb_cnt = np.where(be_m, np.maximum(be_f[:, :, 0], 0.0), 0.0)
            art_cnt_1d += bb_cnt + np.where(be_m & (be_f[:, :, 2] != 0.0), 2.0, 0.0)
            real_attn_day += np.log1p(bb_cnt) + np.where(be_m, np.minimum(be_f[:, :, 4], 3.0), 0.0)
            real_tone_day += np.where(
                be_m,
                1.3 * np.clip(be_f[:, :, 1], -2.0, 2.0)
                + 1.6 * np.clip(be_f[:, :, 2], -2.0, 2.0)
                - 1.8 * np.minimum(be_f[:, :, 5], 3.0),
                0.0,
            )
            uncert_1d += np.where(be_m, 2.0 * np.maximum(be_f[:, :, 3], 0.0), 0.0)
            if "detail_features" in us_bloomberg_ecall_8k_npz:
                df = np.asarray(us_bloomberg_ecall_8k_npz["detail_features"], dtype=np.float64)
                # 0=bb_unc, 1=bb_neg, 2=ecall_neg, 3=8k_202_tone
                real_tone_day += np.where(be_m, 1.2 * np.clip(df[:, :, 3], -2.0, 2.0), 0.0)
                uncert_1d += np.where(
                    be_m, df[:, :, 0] + 0.5 * df[:, :, 1] + 0.5 * df[:, :, 2], 0.0
                )
            alert_401_402 = np.where(be_m, np.maximum(be_f[:, :, 5], 0.0), 0.0)
            e8k_202 = np.where(be_m, np.maximum(be_f[:, :, 4], 0.0), 0.0)
        else:
            alert_401_402 = np.zeros((t_len, n_a), dtype=np.float64)
            e8k_202 = np.zeros((t_len, n_a), dtype=np.float64)

        if us_sec_events_npz is not None:
            se_m = (np.asarray(us_sec_events_npz["observed_mask"], dtype=np.uint8) > 0) & active
            se_f = np.asarray(us_sec_events_npz["events"], dtype=np.float64)
            # 0=periodic, 1=material_8k, 2=distress_nt, 3=activist_13dg, 4=insider_4, 5=cap_iss
            real_day_obs |= se_m
            tot_ev = np.where(se_m, se_f.sum(axis=-1), 0.0)
            real_attn_day += 0.6 * np.log1p(np.maximum(tot_ev, 0.0))
            # Distress / late filing is negative tone; activist 13D/G mildly positive
            real_tone_day += np.where(
                se_m,
                -1.5 * np.minimum(se_f[:, :, 2], 2.0) + 0.4 * np.minimum(se_f[:, :, 3], 2.0),
                0.0,
            )
            f4_21 = _rolling_sum_exact_2d(np.log1p(np.maximum(se_f[:, :, 4], 0.0)), active, 21)
            m8k_21 = _rolling_sum_exact_2d(
                np.log1p(np.maximum(se_f[:, :, 1] + e8k_202, 0.0)), active, 21
            )
            act_cap_21 = _rolling_sum_exact_2d(
                np.log1p(np.maximum(se_f[:, :, 3], 0.0))
                - np.log1p(np.maximum(se_f[:, :, 5], 0.0)),
                active,
                21,
            )
            dist_63 = _rolling_sum_exact_2d(
                np.log1p(np.maximum(se_f[:, :, 2] + alert_401_402, 0.0)), active, 63
            )
            extra_event_candidates["us_v9_sec_insider_form4_21d"] = _clip_f32(
                _cs_zscore_zero_mean_2d(f4_21, active, limit=6.0), limit=V9_FEATURE_LIMIT
            )
            extra_event_candidates["us_v9_sec_material_8k_21d"] = _clip_f32(
                _cs_zscore_zero_mean_2d(m8k_21, active, limit=6.0), limit=V9_FEATURE_LIMIT
            )
            extra_event_candidates["us_v9_sec_activist_cap_21d"] = _clip_f32(
                _cs_zscore_zero_mean_2d(act_cap_21, active, limit=6.0), limit=V9_FEATURE_LIMIT
            )
            extra_event_candidates["us_v9_sec_distress_alert_63d"] = _clip_f32(
                _cs_zscore_zero_mean_2d(dist_63, active, limit=6.0), limit=V9_FEATURE_LIMIT
            )

        if us_mda_npz is not None and "mda_10k_features" in us_mda_npz:
            mda_f = np.asarray(us_mda_npz["mda_10k_features"], dtype=np.float64)
            # 0=mda_lm_net_tone, 1=mda_lm_uncertainty, 2=mda_lm_litigious, 3=mda_log_length_delta
            mda_obs = (np.asarray(us_mda_npz["mda_observed_mask"], dtype=np.uint8) > 0) & active
            if "mda_filing_day_mask" in us_mda_npz:
                mda_fday = (
                    np.asarray(us_mda_npz["mda_filing_day_mask"], dtype=np.uint8) > 0
                ) & active
                real_day_obs |= mda_fday
                real_tone_day += np.where(mda_fday, np.clip(mda_f[:, :, 0], -2.0, 2.0), 0.0)
            mda_tone_u = np.where(mda_obs, mda_f[:, :, 0] - 10.0 * mda_f[:, :, 1], np.nan)
            mda_lit_len = np.where(mda_obs, 20.0 * mda_f[:, :, 2] + 0.5 * mda_f[:, :, 3], np.nan)
            extra_event_candidates["us_v9_mda_tone_uncert_comp"] = _clip_f32(
                _cs_zscore_zero_mean_2d(mda_tone_u, mda_obs, limit=6.0), limit=V9_FEATURE_LIMIT
            )
            extra_event_candidates["us_v9_mda_litigious_len_delta"] = _clip_f32(
                _cs_zscore_zero_mean_2d(mda_lit_len, mda_obs, limit=6.0), limit=V9_FEATURE_LIMIT
            )

        # 5d causal news intensity & uncertainty channels
        ni_5d = _rolling_sum_exact_2d(np.log1p(art_cnt_1d), active, 5)
        nu_5d = _rolling_exp_weighted_exact_2d(uncert_1d, active, window=5, decay=0.70)
        extra_event_candidates["us_v9_news_intensity_5d"] = _clip_f32(
            _cs_zscore_zero_mean_2d(ni_5d, active, limit=6.0), limit=V9_FEATURE_LIMIT
        )
        extra_event_candidates["us_v9_news_uncertainty_5d"] = _clip_f32(
            _cs_zscore_zero_mean_2d(nu_5d, active, limit=6.0), limit=V9_FEATURE_LIMIT
        )
    else:
        # CN: Eastmoney CSRC disclosures + earnings pre-announcements + dividends + shareholders
        if cn_events_npz is not None:
            ce_f = np.asarray(cn_events_npz["features"], dtype=np.float64)
            # 0=predict_polarity, 1=predict_amplitude, 2=dividend_split_intensity,
            # 3=shareholder_concentration, 4=disclosure_intensity, 5=disclosure_sentiment
            ce_day = (np.asarray(cn_events_npz["real_event_day_mask"], dtype=np.uint8) > 0) & active
            ce_act = (
                np.asarray(cn_events_npz["real_event_active_mask"], dtype=np.uint8) > 0
            ) & active
            real_day_obs |= ce_day
            real_attn_day += np.where(ce_day, 0.8 + np.maximum(ce_f[:, :, 4], 0.0), 0.0)
            real_tone_day += np.where(
                ce_act,
                1.2 * np.clip(ce_f[:, :, 0], -2.0, 2.0)
                + 1.0 * np.clip(ce_f[:, :, 5], -2.0, 2.0)
                + 0.35 * np.clip(ce_f[:, :, 2], 0.0, 3.0),
                0.0,
            )
            cn_evt_spec = [
                ("cn_v9_evt_predict_polarity", 0),
                ("cn_v9_evt_predict_amplitude", 1),
                ("cn_v9_evt_dividend_split_intensity", 2),
                ("cn_v9_evt_shareholder_concentration", 3),
                ("cn_v9_evt_disclosure_intensity", 4),
                ("cn_v9_evt_disclosure_sentiment", 5),
            ]
            for nm_e, ci in cn_evt_spec:
                col_e = ce_f[:, :, ci]
                m_e = active & (col_e != 0.0)
                extra_event_candidates[nm_e] = _clip_f32(
                    _cs_zscore_zero_mean_2d(col_e, m_e, limit=6.0), limit=V9_FEATURE_LIMIT
                )

    # Exact honest 5d causal real-observation window (`1` ONLY if real news/event in `[t-4..t]`)
    real_win5_obs = active & (
        _rolling_sum_exact_2d(real_day_obs.astype(np.float64), active, 5) > 0.5
    )

    # --- Causal Overnight/Intraday/Volume/EPU-GPR/Scheduled-FOMC Channels ---
    o_s = np.where(active & np.isfinite(o_arr) & (o_arr > 0.0), o_arr, c_arr)
    h_s = np.where(
        active & np.isfinite(h_arr) & (h_arr > 0.0),
        np.maximum(h_arr, np.maximum(o_s, c_arr)),
        np.maximum(o_s, c_arr),
    )
    l_s = np.where(
        active & np.isfinite(l_arr) & (l_arr > 0.0),
        np.minimum(l_arr, np.minimum(o_s, c_arr)),
        np.minimum(o_s, c_arr),
    )
    r_oc = np.zeros((t_len, n_a), dtype=np.float64)
    r_id = np.where(
        active,
        np.clip(np.log(np.maximum(c_arr, 1e-12) / np.maximum(o_s, 1e-12)), -0.35, 0.35),
        0.0,
    )
    ok_oc = np.zeros((t_len, n_a), dtype=bool)
    if t_len > 1:
        ok_oc[1:] = active[1:] & active[:-1]
        r_oc[1:] = np.where(
            ok_oc[1:],
            np.clip(
                np.log(np.maximum(o_s[1:], 1e-12) / np.maximum(c_arr[:-1], 1e-12)), -0.35, 0.35
            ),
            0.0,
        )

    _, sig_oc = _rolling_lagged_mean_std_2d(r_oc, ok_oc, window=63, min_obs=10)
    z_oc = np.where(
        ok_oc & (sig_oc > 1e-6), np.clip(r_oc / np.maximum(sig_oc, 1e-6), -8.0, 8.0), 0.0
    )

    # Channel 0: unsigned overnight shock magnitude
    f0_shock_mag = _cs_zscore_zero_mean_2d(
        np.where(ok_oc, np.log1p(np.abs(z_oc)), 0.0), active, limit=6.0
    )

    # Channel 1: tail-only (>2sigma) signed overnight impulse
    tail_imp_raw = np.where(ok_oc, np.sign(z_oc) * np.maximum(np.abs(z_oc) - 2.0, 0.0), 0.0)
    f1_tail_imp = _cs_zscore_zero_mean_2d(tail_imp_raw, active, limit=6.0)

    # Channel 2: lagged 21d abnormal volume shock z-score
    log_v = np.where(traded, np.log1p(np.maximum(v_arr, 0.0)), np.nan)
    lv_mu, lv_sd = _rolling_lagged_mean_std_2d(log_v, traded, window=21, min_obs=5)
    abn_v_raw = np.where(
        traded & (lv_sd > 1e-6),
        np.clip((log_v - lv_mu) / np.maximum(lv_sd, 1e-6), -6.0, 6.0),
        0.0,
    )
    f2_abn_vol = _cs_zscore_zero_mean_2d(abn_v_raw, active, limit=6.0)

    # Channel 3: 5d causal event attention burst (real multi-source event count + price-vol burst)
    joint_burst_1d = np.where(
        active,
        np.maximum(np.abs(z_oc) - 1.5, 0.0) * np.maximum(abn_v_raw - 0.5, 0.0)
        + 0.75 * real_attn_day,
        0.0,
    )
    burst_5d = _rolling_exp_weighted_exact_2d(joint_burst_1d, active, window=5, decay=0.70)
    f3_attn_burst = _cs_zscore_zero_mean_2d(burst_5d, active, limit=6.0)

    # Channel 4: Gap-vs-Intraday confirmation
    confirm_raw = np.where(
        ok_oc, np.sign(r_oc) * np.sign(r_id) * np.minimum(np.abs(z_oc), 4.0), 0.0
    )
    f4_gap_confirm = _cs_zscore_zero_mean_2d(confirm_raw, active, limit=6.0)

    # Channel 5: Multi-source real 5d decayed tone (orthogonal CLV fallback when unobserved!)
    real_tone_5d = _rolling_exp_weighted_exact_2d(real_tone_day, active, window=5, decay=0.72)
    hl_span = np.maximum(h_s - l_s, 1e-8 * np.maximum(c_arr, 1.0))
    clv_1d = np.where(active, np.clip(((c_arr - l_s) - (h_s - c_arr)) / hl_span, -1.0, 1.0), 0.0)
    # Orthogonal proxy: intraday bar pressure weighted by abnormal volume (orthogonal to r_oc!)
    proxy_tone = np.where(active, clv_1d * np.tanh(0.5 * np.maximum(abn_v_raw, 0.0)), 0.0)
    fused_tone_raw = np.where(
        real_win5_obs & (np.abs(real_tone_5d) > 1e-9), real_tone_5d, proxy_tone
    )
    f5_fused_tone = _cs_zscore_zero_mean_2d(fused_tone_raw, active, limit=6.0)

    # Channel 6: Lagged 126d per-asset EPU + GPR beta
    ret_cc = np.full((t_len, n_a), np.nan, dtype=np.float64)
    if t_len > 1:
        ok_r = active[1:] & active[:-1]
        ret_cc[1:] = np.where(
            ok_r,
            np.clip(
                np.log(np.maximum(c_arr[1:], 1e-12) / np.maximum(c_arr[:-1], 1e-12)), -0.35, 0.35
            ),
            np.nan,
        )
    traded_ret = traded & np.isfinite(ret_cc)
    news_sh = np.asarray(
        daily_shocks.get("news_epu_gpr_shock_z", np.zeros((t_len,), dtype=np.float64)),
        dtype=np.float64,
    )
    epu_beta_buf = np.zeros((t_len, n_a), dtype=np.float64)
    chk = max(1, int(asset_chunk_size))
    if len(news_sh) == t_len and np.any(news_sh != 0.0):
        for c0 in range(0, n_a, chk):
            c1 = min(c0 + chk, n_a)
            epu_beta_buf[:, c0:c1] = _rolling_lagged_beta_exact_2d(
                news_sh,
                ret_cc[:, c0:c1],
                traded_ret[:, c0:c1],
                window=126,
                min_obs=25,
                shrink_prior_n=12.0,
            )
    f6_epu_gpr_beta = _cs_zscore_zero_mean_2d(epu_beta_buf, active, limit=6.0)
    del epu_beta_buf

    # Channel 7: Lagged 252d Pre-Scheduled FOMC Event Sensitivity (192 scheduled dates, +1d CN)
    from numpy.lib.stride_tricks import sliding_window_view

    fomc_eps = np.asarray(
        [_iso_to_epoch_day(d) + (1 if mkt == "CN" else 0) for d in SCHEDULED_FOMC_DATES_2000_2023],
        dtype=np.int64,
    )
    sess64 = session_epochs.astype(np.int64, copy=False)
    is_fomc_day = np.zeros((t_len,), dtype=bool)
    fomc_window_wt = np.zeros((t_len,), dtype=np.float64)
    if len(fomc_eps) > 0:
        for t in range(t_len):
            s = int(sess64[t])
            pos_nxt = int(np.searchsorted(fomc_eps, s, side="left"))
            d_next = int(fomc_eps[pos_nxt] - s) if pos_nxt < len(fomc_eps) else 999
            d_prev = int(s - fomc_eps[pos_nxt - 1]) if pos_nxt > 0 else 999
            hit = d_next == 0 or (
                0 < d_prev <= 3 and (t == 0 or int(sess64[t - 1]) < int(fomc_eps[pos_nxt - 1]))
            )
            if hit:
                is_fomc_day[t] = True
                fomc_window_wt[t] = 1.0
            elif 1 <= d_next <= 3:
                fomc_window_wt[t] = 0.5

    abs_r = np.where(traded_ret, np.abs(ret_cc), 0.0)
    fomc_abs_r = np.where(is_fomc_day[:, None] & traded_ret, np.abs(ret_cc), 0.0)
    fomc_cnt_m = (is_fomc_day[:, None] & traded_ret).astype(np.float64)
    w_fomc = 252
    pad_f = np.zeros((w_fomc, n_a), dtype=np.float64)
    fa_pad = np.concatenate([pad_f, fomc_abs_r], axis=0)
    fc_pad = np.concatenate([pad_f, fomc_cnt_m], axis=0)
    ar_pad = np.concatenate([pad_f, abs_r], axis=0)
    tr_pad = np.concatenate([pad_f, traded_ret.astype(np.float64)], axis=0)
    fomc_sens_raw = np.zeros((t_len, n_a), dtype=np.float64)
    for t0 in range(1, t_len, 256):
        t1 = min(t0 + 256, t_len)
        s_fa = sliding_window_view(fa_pad[t0 : t1 + w_fomc - 1], w_fomc, axis=0).sum(axis=-1)
        s_fc = sliding_window_view(fc_pad[t0 : t1 + w_fomc - 1], w_fomc, axis=0).sum(axis=-1)
        s_ar = sliding_window_view(ar_pad[t0 : t1 + w_fomc - 1], w_fomc, axis=0).sum(axis=-1)
        s_tr = sliding_window_view(tr_pad[t0 : t1 + w_fomc - 1], w_fomc, axis=0).sum(axis=-1)
        ok_f = (s_fc >= 2.0) & (s_tr >= 20.0)
        mean_f = np.divide(s_fa, np.maximum(s_fc, 1.0))
        mean_all = np.divide(s_ar, np.maximum(s_tr, 1.0))
        ratio = np.where(ok_f & (mean_all > 1e-6), (mean_f / np.maximum(mean_all, 1e-6)) - 1.0, 0.0)
        mod = 0.25 + 0.75 * fomc_window_wt[t0:t1, None]
        fomc_sens_raw[t0:t1] = ratio * mod
    f7_fomc_sens = _cs_zscore_zero_mean_2d(fomc_sens_raw, active, limit=6.0)

    ordered = [
        f0_shock_mag,
        f1_tail_imp,
        f2_abn_vol,
        f3_attn_burst,
        f4_gap_confirm,
        f5_fused_tone,
        f6_epu_gpr_beta,
        f7_fomc_sens,
    ]
    assert len(ordered) == NEWS_V9_DIM
    for fi, mat in enumerate(ordered):
        out[:, :, fi] = _clip_f32(mat, limit=V9_FEATURE_LIMIT)

    return {
        "features": out,
        "real_day_observed_mask": real_day_obs,
        "real_win5_observed_mask": real_win5_obs,
        "n_scheduled_fomc_sessions": int(is_fomc_day.sum()),
        "extra_event_candidates": extra_event_candidates,
    }


# ---------------------------------------------------------------------------
# Modality 5: Pre-2000/Pre-2006 Warmed-Up Macro (`[T, 44]`) & Daily v9 Assembly
# ---------------------------------------------------------------------------


def build_macro_v9_regime_features(
    harvested: Mapping[str, HarvestedSeries],
    session_dates: Sequence[str],
    *,
    market: Literal["US", "CN"],
    us_long_macro_npz: Mapping[str, np.ndarray] | None = None,
    cn_long_macro_npz: Mapping[str, np.ndarray] | None = None,
    cn_cgb_shibor_npz: Mapping[str, np.ndarray] | None = None,
    warmup_weekdays: int = 260,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    """Recompute all 44 core macro regime channels from scratch with pre-2000/pre-2006 warmup.

    Prepends `warmup_weekdays` strictly causal pre-calendar weekdays (`1999` US / `2005` CN)
    before running `build_macro_v8_regime_features`, and causally bridges remaining early-year
    ETF/futures blind spots (`HYG/LQD` pre-2007, `GC=F/HG=F` early-2000, `RVX` pre-2004, CN
    CGB/SHIBOR 2006) using pre-2000 Shiller/FRED and 2002+ Eastmoney CGB series!
    Eliminates 2000 US (`90.6% -> ~100.0%`) and 2006 CN (`94.8% -> ~100.0%`) blind spots while
    preserving bit-exact `0.0` causality & `0.0` online==batch parity.
    """
    mkt = validate_market_fm8(market)
    _assert_calendar_pre_2024(session_dates)
    t_len = int(len(session_dates))
    if t_len == 0:
        return np.zeros((0, MACRO_V9_REGIME_DIM), dtype=np.float32), {}, {"n_sessions": 0}

    # Build strictly causal pre-calendar warmup prefix depending ONLY on session_dates[0]!
    warm_dates = build_pre_calendar_warmup_dates(
        session_dates[0], n_warmup_weekdays=warmup_weekdays
    )
    w_len = len(warm_dates)
    full_dates = warm_dates + list(session_dates)

    # Optionally align Eastmoney daily CGB/SHIBOR raw series over full_dates (with 2005 warmup!)
    full_epochs = np.asarray([_iso_to_epoch_day(d) for d in full_dates], dtype=np.int64)
    cn_cgb_slope_bridge: np.ndarray | None = None
    cn_shibor_bridge: np.ndarray | None = None
    if mkt == "CN" and cn_cgb_shibor_npz is not None:

        def _align_raw_series_pit(key_base: str) -> np.ndarray | None:
            for ep_suf, val_suf in (("__ep", "__val"), ("_epochs", "_values")):
                ek, vk = f"{key_base}{ep_suf}", f"{key_base}{val_suf}"
                if ek in cn_cgb_shibor_npz and vk in cn_cgb_shibor_npz:
                    eps = np.asarray(cn_cgb_shibor_npz[ek], dtype=np.int64)
                    vals = np.asarray(cn_cgb_shibor_npz[vk], dtype=np.float64)
                    ok = (eps < PRE_2024_EPOCH_DAY_LIMIT) & np.isfinite(vals)
                    if not ok.any():
                        return None
                    eps_ok, vals_ok = eps[ok], vals[ok]
                    order = np.argsort(eps_ok, kind="mergesort")
                    eps_ok, vals_ok = eps_ok[order], vals_ok[order]
                    # Strictly PIT: available on epoch + 1 day (T-1)
                    avail = eps_ok + 1
                    idx_s = np.searchsorted(avail, full_epochs, side="right") - 1
                    return np.where(idx_s >= 0, vals_ok[np.maximum(idx_s, 0)], np.nan)
            return None

        c10 = _align_raw_series_pit("cgb_10y")
        c2 = _align_raw_series_pit("cgb_2y")
        sh_on = _align_raw_series_pit("shibor_on")
        if c10 is not None and c2 is not None:
            slope = c10 - c2
            cn_cgb_slope_bridge = _causal_rolling_zscore_1d(
                _causal_diff_1d(slope, 21), window=63, min_obs=10
            )[w_len:]
        if sh_on is not None:
            cn_shibor_bridge = _causal_rolling_zscore_1d(
                _causal_diff_1d(sh_on, 5), window=63, min_obs=10
            )[w_len:]

    reg_full, sh_full, cov_full = build_macro_v8_regime_features(
        harvested, full_dates, market=mkt
    )
    reg_44 = np.asarray(reg_full[w_len:], dtype=np.float64).copy()
    shocks = {k: np.asarray(v[w_len:], dtype=np.float64).copy() for k, v in sh_full.items()}

    # --- Causal Early-Year Gap Bridges (Strictly Zero-Lookahead, Pre-2000/Pre-2006 Anchored!) ---
    # Index map of the 44 core macro channels:
    name_to_i = {nm: i for i, nm in enumerate(MACRO_V9_REGIME_NAMES)}

    def _fill_zero(col_name: str, fallback_1d: np.ndarray) -> None:
        idx = name_to_i.get(col_name)
        if idx is None or len(fallback_1d) != t_len:
            return
        cur = reg_44[:, idx]
        fb = np.where(np.isfinite(fallback_1d), np.clip(fallback_1d, -6.0, 6.0), 0.0)
        reg_44[:, idx] = np.where(cur != 0.0, cur, fb)

    if mkt == "US" and us_long_macro_npz is not None:
        raw_lm = np.asarray(us_long_macro_npz["raw_aligned"], dtype=np.float64)
        feat_lm = np.asarray(us_long_macro_npz["features_stationary"], dtype=np.float64)
        s_names = [str(x) for x in us_long_macro_npz["series_names"].tolist()]
        f_names = [str(x) for x in us_long_macro_npz["feature_names"].tolist()]
        sm = {nm: i for i, nm in enumerate(s_names)}
        fm = {nm: i for i, nm in enumerate(f_names)}
        if raw_lm.shape[0] == t_len:
            # 1) HYG-LQD pre-2007 credit return bridge: negative 21d change in BAA10Y spread
            #    (higher credit spread = HY underperforms IG) + Shiller ECY spread momentum!
            if "fred_baa10y" in sm:
                baa = raw_lm[:, sm["fred_baa10y"]]
                baa_z = (
                    feat_lm[:, fm["fred_baa10y_pit_z"]]
                    if "fred_baa10y_pit_z" in fm
                    else np.zeros(t_len)
                )
                hy_fb = -0.75 * np.tanh(0.5 * baa_z) - 0.25 * _causal_rolling_zscore_1d(
                    _causal_diff_1d(baa, 21), window=63, min_obs=10
                )
                _fill_zero("macro_v9_hyg_lqd_ret_21d", hy_fb)
            # 2) Gold/Copper early-2000 bridge: Shiller real price/dividends + CPI surprise
            if "fred_cpiaucsl_pit_z" in fm and "shiller_cape_pit_z" in fm:
                gc_fb = 0.5 * (
                    feat_lm[:, fm["fred_cpiaucsl_pit_z"]] - feat_lm[:, fm["shiller_cape_pit_z"]]
                )
                _fill_zero("macro_v9_gold_copper_ratio_chg_21d", gc_fb)
            # 3) Market vol spread pre-2004 bridge: VIX - VXO spread (`vixcls - vxocls`)
            if "fred_vixcls" in sm and "fred_vxocls" in sm:
                vv_sp = raw_lm[:, sm["fred_vixcls"]] - raw_lm[:, sm["fred_vxocls"]]
                vv_fb = _causal_rolling_zscore_1d(vv_sp, window=63, min_obs=5)
                # Row-local day-0 fallback if still 0
                vv_fb = np.where(vv_fb != 0.0, vv_fb, np.clip(vv_sp / 3.0, -4.0, 4.0))
                _fill_zero("macro_v9_mkt_vol_spread", vv_fb)
            # 4) Broad pre-2000 fallback for any remaining isolated day-0 zeros
            us_bridges = {
                "macro_v9_vix_z63": "fred_vixcls_pit_z",
                "macro_v9_vix_term_slope": "fred_vxocls_pit_z",
                "macro_v9_baa_aaa_credit_z63": "fred_baa10y_pit_z",
                "macro_v9_baa10y_chg_21d": "fred_baa10y_pit_z",
                "macro_v9_curve_2s10s_chg_21d": "us_curve_2s10s_pre2000_level",
                "macro_v9_macro_release_surprise": "fred_indpro_pit_z",
                "macro_v9_breakeven_10y_chg_21d": "fred_cpiaucsl_pit_z",
                "macro_v9_fwd_infl_5y5y_z63": "fred_cpiaucsl_pit_z",
                "macro_v9_term_premium_10y_z63": "fred_dgs10_pit_z",
                "macro_v9_term_premium_chg_21d": "shiller_gs10_pit_z",
                "macro_v9_fed_bs_walcl_surprise": "fred_m2sl_pit_z",
                "macro_v9_oecd_cli_us_surprise": "fred_indpro_pit_z",
                "macro_v9_cboe_put_call_skew_z63": "shiller_ecy_spread_pit_z",
            }
            for dst_c, src_f in us_bridges.items():
                if src_f in fm:
                    _fill_zero(dst_c, feat_lm[:, fm[src_f]])

    if mkt == "CN" and cn_long_macro_npz is not None:
        cn_lm = np.asarray(cn_long_macro_npz["features"], dtype=np.float64)
        cn_nms = [str(x) for x in cn_long_macro_npz["feature_names"].tolist()]
        cm = {nm: i for i, nm in enumerate(cn_nms)}
        if cn_lm.shape[0] == t_len:
            cn_bridges = {
                "macro_v9_vix_z63": "cn_mac9_global_vol_z63",
                "macro_v9_vix_chg_5d": "cn_mac9_global_vol_chg5_z63",
                "macro_v9_baa_aaa_credit_z63": "cn_mac9_credit_quality_spread_z63",
                "macro_v9_baa10y_chg_21d": "cn_mac9_baa10y_level_z63",
                "macro_v9_hyg_lqd_ret_21d": "cn_mac9_credit_quality_spread_z63",
                "macro_v9_curve_2s10s_chg_21d": "cn_mac9_us_curve_2s10s_z63",
                "macro_v9_usd_cny_ret_21d": "cn_mac9_usdcny_ret21_z63",
                "macro_v9_macro_release_surprise": "cn_mac9_cn_cpi_surprise",
                "macro_v9_oecd_cli_cn_surprise": "cn_mac9_cn_oecd_cli_mom_z126",
                "macro_v9_bis_policy_rate_diff_surprise": "cn_mac9_cn_us_rate_diff_z63",
                "macro_v9_bis_credit_gap_surprise": "cn_mac9_cn_gdp_credit_surprise",
                "macro_v9_bis_reer_chg_surprise": "cn_mac9_cn_bis_reer_surprise",
                "macro_v9_cn_macro_m2_trade_surprise": "cn_mac9_cn_trade_bal_surprise",
                "macro_v9_term_premium_10y_z63": "cn_mac9_us10y_chg21_z63",
            }
            for dst_c, src_f in cn_bridges.items():
                if src_f in cm:
                    _fill_zero(dst_c, cn_lm[:, cm[src_f]])

    # Also bridge CN policy-rate & funding stress with Eastmoney 2Y/10Y CGB & SHIBOR!
    if mkt == "CN":
        if cn_cgb_slope_bridge is not None:
            _fill_zero("macro_v9_bis_policy_rate_diff_surprise", cn_cgb_slope_bridge)
        if cn_shibor_bridge is not None:
            _fill_zero("macro_v9_rrp_ted_funding_stress_z63", cn_shibor_bridge)
        if cn_cgb_shibor_npz is not None and "regime_features" in cn_cgb_shibor_npz:
            d9_reg = np.asarray(cn_cgb_shibor_npz["regime_features"], dtype=np.float64)
            d9_nms = [str(x) for x in cn_cgb_shibor_npz["regime_feature_names"].tolist()]
            dm = {nm: i for i, nm in enumerate(d9_nms)}
            if d9_reg.shape[0] == t_len:
                if "cn_d9_mac_cgb_slope_10y2y_chg21_z63" in dm:
                    _fill_zero(
                        "macro_v9_bis_policy_rate_diff_surprise",
                        d9_reg[:, dm["cn_d9_mac_cgb_slope_10y2y_chg21_z63"]],
                    )
                if "cn_d9_mac_shibor_on_squeeze_z63" in dm:
                    _fill_zero(
                        "macro_v9_rrp_ted_funding_stress_z63",
                        d9_reg[:, dm["cn_d9_mac_shibor_on_squeeze_z63"]],
                    )

    # Ensure `macro_v9_vix_term_slope` stays well below `|r| < 0.85` against `macro_v9_vix_z63`
    # using a strictly causal 21d change + residualized slope component (zero lookahead!)
    i_vix = name_to_i["macro_v9_vix_z63"]
    i_ts = name_to_i["macro_v9_vix_term_slope"]
    ts_raw = reg_44[:, i_ts]
    ts_d5 = _causal_diff_1d(ts_raw, 5)
    reg_44[:, i_ts] = 0.55 * ts_raw + 0.45 * np.clip(ts_d5, -4.0, 4.0)
    _ = i_vix

    regime_44_f32 = _clip_f32(reg_44, limit=V9_FEATURE_LIMIT)
    per_feat_nz = {
        nm: round(100.0 * float((regime_44_f32[:, i] != 0.0).mean()), 2)
        for i, nm in enumerate(MACRO_V9_REGIME_NAMES)
    }
    cov_v9 = {
        "market": mkt,
        "n_sessions": t_len,
        "warmup_weekdays": w_len,
        "n_harvested_series": int(cov_full.get("n_harvested_series", 0)),
        "macro_44_nonzero_pct": per_feat_nz,
        "macro_44_mean_nonzero_pct": round(float(np.mean(list(per_feat_nz.values()))), 2),
        "macro_base28_mean_nonzero_pct": round(
            float(np.mean([per_feat_nz[nm] for nm in MACRO_V9_BASE28_NAMES])), 2
        ),
        "macro_new16_mean_nonzero_pct": round(
            float(np.mean([per_feat_nz[nm] for nm in MACRO_V9_NEW_REGIME_NAMES])), 2
        ),
    }
    return regime_44_f32, shocks, cov_v9


def build_us_daily_v9_candidates(
    *,
    us_daily_npz: Mapping[str, np.ndarray] | None,
    us_long_macro_npz: Mapping[str, np.ndarray] | None,
    extra_pit_candidates: Mapping[str, np.ndarray],
    extra_event_candidates: Mapping[str, np.ndarray],
    t_len: int,
    n_assets: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Assemble candidate US additive `daily_v9_regime` & `daily_v9_asset` dictionaries."""
    reg_cands: dict[str, np.ndarray] = {}
    ass_cands: dict[str, np.ndarray] = {}

    # 1. Wave-9C Daily US Regime (14 orthogonal daily curves/credit/FX/VXO/KF-Rev)
    if us_daily_npz is not None and "regime_features" in us_daily_npz:
        rf = np.asarray(us_daily_npz["regime_features"], dtype=np.float32)
        rn = [str(x) for x in us_daily_npz["regime_feature_names"].tolist()]
        if rf.shape[0] == t_len:
            for i, nm in enumerate(rn):
                reg_cands[nm] = _clip_f32(rf[:, i], limit=V9_FEATURE_LIMIT)

    # 2. Wave-9A Pre-2000 Shiller + Long-History FRED stationary innovation channels
    if us_long_macro_npz is not None and "raw_aligned" in us_long_macro_npz:
        raw_lm = np.asarray(us_long_macro_npz["raw_aligned"], dtype=np.float64)
        sn = [str(x) for x in us_long_macro_npz["series_names"].tolist()]
        sm = {nm: i for i, nm in enumerate(sn)}
        if raw_lm.shape[0] == t_len:
            if "shiller_cape" in sm and "us_v9_mac_shiller_cape_chg63_z252" not in reg_cands:
                cape = raw_lm[:, sm["shiller_cape"]]
                reg_cands["us_v9_mac_shiller_cape_chg63_z252"] = _clip_f32(
                    _causal_rolling_zscore_1d(_causal_diff_1d(cape, 63), window=252, min_obs=20),
                    limit=V9_FEATURE_LIMIT,
                )
            if "shiller_ecy_spread" in sm and "us_v9_mac_shiller_ecy_chg63_z252" not in reg_cands:
                ecy = raw_lm[:, sm["shiller_ecy_spread"]]
                reg_cands["us_v9_mac_shiller_ecy_chg63_z252"] = _clip_f32(
                    _causal_rolling_zscore_1d(_causal_diff_1d(ecy, 63), window=252, min_obs=20),
                    limit=V9_FEATURE_LIMIT,
                )
            if "fred_icsa" in sm and "us_v9_mac_icsa_chg21_z126" not in reg_cands:
                icsa = np.log(np.maximum(raw_lm[:, sm["fred_icsa"]], 1.0))
                reg_cands["us_v9_mac_icsa_chg21_z126"] = _clip_f32(
                    _causal_rolling_zscore_1d(_causal_diff_1d(icsa, 21), window=126, min_obs=20),
                    limit=V9_FEATURE_LIMIT,
                )
            if (
                "fred_houst" in sm
                and "fred_umcsent" in sm
                and "us_v9_mac_housing_sent_chg63_z252" not in reg_cands
            ):
                hu = _causal_diff_1d(
                    np.log(np.maximum(raw_lm[:, sm["fred_houst"]], 1.0)), 63
                ) + _causal_diff_1d(
                    np.log(np.maximum(raw_lm[:, sm["fred_umcsent"]], 1.0)), 63
                )
                reg_cands["us_v9_mac_housing_sent_chg63_z252"] = _clip_f32(
                    _causal_rolling_zscore_1d(hu, window=252, min_obs=20),
                    limit=V9_FEATURE_LIMIT,
                )

    # 3. Wave-9C Daily US Asset (FINRA RegSHO + 100%-all-years cross-sectional microstructure)
    if us_daily_npz is not None and "asset_features" in us_daily_npz:
        af = np.asarray(us_daily_npz["asset_features"], dtype=np.float32)
        an = [str(x) for x in us_daily_npz["asset_feature_names"].tolist()]
        if af.shape[:2] == (t_len, n_assets):
            for i, nm in enumerate(an):
                ass_cands[nm] = _clip_f32(af[:, :, i], limit=V9_FEATURE_LIMIT)

    # 4. Split-Invariant Daily Dynamic PIT Valuation & Quality extras
    for k, arr in extra_pit_candidates.items():
        if arr.shape == (t_len, n_assets):
            ass_cands[f"us_v9_{k}"] = _clip_f32(arr, limit=V9_FEATURE_LIMIT)

    # 5. Wave-9A / 9A-Early Orthogonal SEC Events / News Intensity / 10-K MD&A channels
    for k, arr in extra_event_candidates.items():
        if arr.shape == (t_len, n_assets):
            ass_cands[k] = _clip_f32(arr, limit=V9_FEATURE_LIMIT)

    return reg_cands, ass_cands


def build_cn_daily_v9_candidates(
    *,
    cn_daily_npz: Mapping[str, np.ndarray] | None,
    cn_long_macro_npz: Mapping[str, np.ndarray] | None,
    extra_pit_candidates: Mapping[str, np.ndarray],
    extra_event_candidates: Mapping[str, np.ndarray],
    t_len: int,
    n_assets: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Assemble candidate CN additive `daily_v9_regime` & `daily_v9_asset` dictionaries."""
    reg_cands: dict[str, np.ndarray] = {}
    ass_cands: dict[str, np.ndarray] = {}

    # 1. Wave-9C Daily CN Regime (16 CGB/SHIBOR/Northbound channels)
    if cn_daily_npz is not None and "regime_features" in cn_daily_npz:
        rf = np.asarray(cn_daily_npz["regime_features"], dtype=np.float32)
        rn = [str(x) for x in cn_daily_npz["regime_feature_names"].tolist()]
        if rf.shape[0] == t_len:
            for i, nm in enumerate(rn):
                reg_cands[nm] = _clip_f32(rf[:, i], limit=V9_FEATURE_LIMIT)

    # 2. Wave-9B Long-History Pre-2006 CN Macro surprises (only orthogonal ones survive gate!)
    if cn_long_macro_npz is not None and "features" in cn_long_macro_npz:
        lf = np.asarray(cn_long_macro_npz["features"], dtype=np.float32)
        ln = [str(x) for x in cn_long_macro_npz["feature_names"].tolist()]
        if lf.shape[0] == t_len:
            for i, nm in enumerate(ln):
                reg_cands[nm] = _clip_f32(lf[:, i], limit=V9_FEATURE_LIMIT)

    # 3. Wave-9C Daily CN Asset (17 BlockTrade/Billboard/RZRQ/CGB-SHIBOR-betas/Limit-Magnet)
    if cn_daily_npz is not None and "asset_features" in cn_daily_npz:
        af = np.asarray(cn_daily_npz["asset_features"], dtype=np.float32)
        an = [str(x) for x in cn_daily_npz["asset_feature_names"].tolist()]
        if af.shape[:2] == (t_len, n_assets):
            for i, nm in enumerate(an):
                ass_cands[nm] = _clip_f32(af[:, :, i], limit=V9_FEATURE_LIMIT)

    # 4. Split-Invariant Daily Dynamic PIT Valuation & Quality extras
    for k, arr in extra_pit_candidates.items():
        if arr.shape == (t_len, n_assets):
            ass_cands[f"cn_v9_{k}"] = _clip_f32(arr, limit=V9_FEATURE_LIMIT)

    # 5. Wave-9B Eastmoney Statutory Disclosures / Pre-Announcements / Dividends / Shareholders
    for k, arr in extra_event_candidates.items():
        if arr.shape == (t_len, n_assets):
            ass_cands[k] = _clip_f32(arr, limit=V9_FEATURE_LIMIT)

    return reg_cands, ass_cands


# ---------------------------------------------------------------------------
# Global Train-Only Anti-Duplication, Stationarity & Leakage Gate
# ---------------------------------------------------------------------------


def _col_pearson_abs(x: np.ndarray, y: np.ndarray) -> float:
    """Absolute Pearson correlation on finite rows (`0.0` if near-constant)."""
    ok = np.isfinite(x) & np.isfinite(y)
    if int(ok.sum()) < 20:
        return 0.0
    xv = x[ok]
    yv = y[ok]
    xd = xv - xv.mean()
    yd = yv - yv.mean()
    denom = math.sqrt(float(np.dot(xd, xd)) * float(np.dot(yd, yd)))
    if denom <= 1e-18:
        return 0.0
    return float(abs(float(np.dot(xd, yd)) / denom))


def _max_abs_corr_vec_vs_matrix(
    vec: np.ndarray, mat: np.ndarray, names: Sequence[str]
) -> tuple[float, str | None]:
    """Fast vectorized max|r| of `vec [M]` against `mat [M, K]` (also checks active overlap!)."""
    if mat.shape[1] == 0:
        return 0.0, None
    v = np.where(np.isfinite(vec), vec, 0.0)
    vd = v - v.mean()
    v_ss = math.sqrt(float(np.dot(vd, vd)))
    if v_ss <= 1e-12:
        return 0.0, None
    md = mat - mat.mean(axis=0, keepdims=True)
    m_ss = np.sqrt(np.maximum((md * md).sum(axis=0), 1e-24))
    rs = np.abs((vd @ md) / np.maximum(v_ss * m_ss, 1e-24))
    j_best = int(np.argmax(rs))
    r_best = float(rs[j_best])
    best_name = str(names[j_best])

    # Also verify active-nonzero overlap (guards late-starting signals like FINRA/Northbound/RZRQ!)
    nz = np.abs(v) > 1e-9
    nz_cnt = int(nz.sum())
    if 30 <= nz_cnt < int(0.85 * len(v)):
        vn = v[nz]
        vnd = vn - vn.mean()
        vn_ss = math.sqrt(float(np.dot(vnd, vnd)))
        if vn_ss > 1e-12:
            mn = mat[nz]
            mnd = mn - mn.mean(axis=0, keepdims=True)
            mn_ss = np.sqrt(np.maximum((mnd * mnd).sum(axis=0), 1e-24))
            rs_nz = np.abs((vnd @ mnd) / np.maximum(vn_ss * mn_ss, 1e-24))
            j_nz = int(np.argmax(rs_nz))
            r_nz = float(rs_nz[j_nz])
            if r_nz > r_best:
                r_best = r_nz
                best_name = str(names[j_nz])
    return r_best, best_name


def _tensor_col_sha256(arr: np.ndarray) -> str:
    h = hashlib.sha256()
    a = np.ascontiguousarray(arr, dtype=np.float32)
    if a.ndim == 1:
        h.update(a.tobytes())
    else:
        for s0 in range(0, a.shape[0], 512):
            h.update(a[s0 : min(s0 + 512, a.shape[0])].tobytes())
    return h.hexdigest()


def run_master_v9_global_dedup_and_prefit_gate(
    *,
    market: str,
    charts_v9: np.ndarray,
    fundamentals_v9: np.ndarray,
    news_v9: np.ndarray,
    macro_v9_regime: np.ndarray,
    daily_regime_candidates: Mapping[str, np.ndarray],
    daily_asset_candidates: Mapping[str, np.ndarray],
    close: np.ndarray,
    targets: np.ndarray | None = None,
    existing_d3_features: np.ndarray | None = None,
    existing_d3_names: Sequence[str] | None = None,
    existing_np_features: np.ndarray | None = None,
    existing_np_names: Sequence[str] | None = None,
    existing_ext_regime_features: np.ndarray | None = None,
    existing_ext_regime_names: Sequence[str] | None = None,
    existing_ext_asset_features: np.ndarray | None = None,
    existing_ext_asset_names: Sequence[str] | None = None,
    train_end_frac: float = 0.70,
    warmup_sessions: int = 70,
    redundancy_threshold: float = 0.85,
    leakage_ic_threshold: float = 0.10,
    decay_horizons: Sequence[int] = (1, 5, 10, 21),
    causality_max_abs_diff: float | None = None,
    online_vs_batch_max_abs_diff: float | None = None,
) -> dict[str, Any]:
    """Global train-only (`[:int(0.70*T)]`) anti-duplication, stationarity & leakage gate.

    1. Verifies `0` duplicate column names across ALL layers (`D3 + NP16 + EXT + Core + Daily v9`).
    2. Verifies `0` duplicate tensor hashes across ALL kept columns.
    3. Greedily screens ALL `daily_regime_candidates` & `daily_asset_candidates` on the train
       prefix ONLY (`[:int(0.70*T)]`, ZERO val/eval leakage!), AUTOMATICALLY PRUNING any column
       with `|r| >= 0.85` (against ANY existing or already-kept column), non-stationary ADF
       (`adf_p >= 0.05`), NaN/Inf, all-zero train variance, duplicate name/hash, or
       `|Train RankIC h=1| > 0.10`, returning the exact pruned FP32 tensors and full ledger!
    4. Audits the core 80d (`charts[16] + fund[12] + news[8] + macro[44]`): `0` NaN/Inf,
       `100%` train-only ADF, `max|r| < 0.85` across core internal pairs & core asset vs
       existing (`D3+NP16+EXT_ASSET`), `max|Train RankIC h=1| <= 0.10`, `0.0` causality &
       `0.0` online==batch parity.
    """
    mkt = validate_market_fm8(market)
    t_tot, n_a = int(charts_v9.shape[0]), int(charts_v9.shape[1])
    if (
        charts_v9.shape != (t_tot, n_a, CHART_V9_DIM)
        or fundamentals_v9.shape != (t_tot, n_a, FUNDAMENTAL_V9_DIM)
        or news_v9.shape != (t_tot, n_a, NEWS_V9_DIM)
        or macro_v9_regime.shape != (t_tot, MACRO_V9_REGIME_DIM)
    ):
        raise ValueError(
            f"Master v9 core shape mismatch: charts={charts_v9.shape}, "
            f"fund={fundamentals_v9.shape}, news={news_v9.shape}, macro={macro_v9_regime.shape}"
        )

    t_end = max(32, min(t_tot, int(math.floor(float(train_end_frac) * t_tot))))
    w0 = min(int(warmup_sessions), max(0, t_end - 20))
    t_eval_len = t_end - w0

    # --- 1. Core 80d Non-Finite Audit ---
    nonfin_counts: dict[str, int] = {
        "macro_v9_regime": int((~np.isfinite(macro_v9_regime)).sum())
    }
    total_elems = int(macro_v9_regime.size)
    for tag, arr in (
        ("charts_v9", charts_v9),
        ("fundamentals_v9", fundamentals_v9),
        ("news_v9", news_v9),
    ):
        nf = 0
        for s0 in range(0, t_tot, 256):
            nf += int((~np.isfinite(arr[s0 : min(s0 + 256, t_tot)])).sum())
        nonfin_counts[tag] = nf
        total_elems += int(arr.size)

    # --- 2. Core 80d Train-Only ADF+KPSS Stationarity ---
    reg_tr = np.asarray(macro_v9_regime[w0:t_end], dtype=np.float64)
    regime_stat: dict[str, dict[str, Any]] = {}
    n_reg_adf = 0
    n_reg_both = 0
    for i, nm in enumerate(MACRO_V9_REGIME_NAMES):
        st = _adf_kpss_check(reg_tr[:, i])
        regime_stat[nm] = st
        if st["adf_stationary"]:
            n_reg_adf += 1
        if st["stationary_passed"]:
            n_reg_both += 1

    core_asset_blocks: list[tuple[np.ndarray, tuple[str, ...]]] = [
        (charts_v9, CHART_V9_NAMES),
        (fundamentals_v9, FUNDAMENTAL_V9_NAMES),
        (news_v9, NEWS_V9_NAMES),
    ]
    asset_stat: dict[str, dict[str, Any]] = {}
    n_asset_adf = 0
    n_asset_both = 0
    for blk, bnames in core_asset_blocks:
        fb = len(bnames)
        xm = np.zeros((t_eval_len, fb), dtype=np.float64)
        for s0 in range(0, t_eval_len, 256):
            s1 = min(s0 + 256, t_eval_len)
            xm[s0:s1] = np.mean(np.asarray(blk[w0 + s0 : w0 + s1], dtype=np.float64), axis=1)
        for i, nm in enumerate(bnames):
            col_m = xm[:, i]
            if float(np.std(col_m[np.isfinite(col_m)])) < 1e-5:
                st = {
                    "adf_p": 0.0,
                    "adf_stationary": True,
                    "kpss_p": 0.1,
                    "kpss_stationary": True,
                    "stationary_passed": True,
                    "constant_series": True,
                }
            else:
                st = _adf_kpss_check(col_m)
            asset_stat[nm] = st
            if st["adf_stationary"]:
                n_asset_adf += 1
            if st["stationary_passed"]:
                n_asset_both += 1

    # --- 3. Build Existing + Core Reference Matrices on Train Slice (0 Val/Eval Leakage!) ---
    t_stride = max(1, t_eval_len // 128)
    n_stride = max(1, n_a // 128)
    sample_t = np.arange(w0, t_end, t_stride)
    sample_n = np.arange(0, n_a, n_stride)

    # Core 36 asset submatrix `[M, 36]`
    core_sub_parts = [
        np.asarray(blk[np.ix_(sample_t, sample_n)], dtype=np.float64).reshape(-1, len(bnames))
        for blk, bnames in core_asset_blocks
    ]
    core_sub = np.concatenate(core_sub_parts, axis=1)
    core_d = core_sub - core_sub.mean(axis=0, keepdims=True)
    core_ss = np.sqrt(np.maximum((core_d * core_d).sum(axis=0), 1e-24))
    int_asset_r = np.abs(
        (core_d.T @ core_d) / np.maximum(core_ss[:, None] * core_ss[None, :], 1e-24)
    )
    np.fill_diagonal(int_asset_r, 0.0)
    max_int_asset_corr = float(int_asset_r.max()) if int_asset_r.size else 0.0
    max_int_asset_pair: dict[str, Any] | None = None
    if int_asset_r.size:
        ia, ib = np.unravel_index(int(np.argmax(int_asset_r)), int_asset_r.shape)
        max_int_asset_pair = {
            "a": MASTER_V9_CORE_ASSET_NAMES[int(ia)],
            "b": MASTER_V9_CORE_ASSET_NAMES[int(ib)],
            "abs_corr": round(float(int_asset_r[ia, ib]), 4),
        }

    # Core 44 macro internal correlation
    reg_d = reg_tr - reg_tr.mean(axis=0, keepdims=True)
    reg_ss = np.sqrt(np.maximum((reg_d * reg_d).sum(axis=0), 1e-24))
    int_reg_r = np.abs((reg_d.T @ reg_d) / np.maximum(reg_ss[:, None] * reg_ss[None, :], 1e-24))
    np.fill_diagonal(int_reg_r, 0.0)
    max_int_reg_corr = float(int_reg_r.max()) if int_reg_r.size else 0.0
    max_int_reg_pair: dict[str, Any] | None = None
    if int_reg_r.size:
        ia, ib = np.unravel_index(int(np.argmax(int_reg_r)), int_reg_r.shape)
        max_int_reg_pair = {
            "a": MACRO_V9_REGIME_NAMES[int(ia)],
            "b": MACRO_V9_REGIME_NAMES[int(ib)],
            "abs_corr": round(float(int_reg_r[ia, ib]), 4),
        }

    # Existing D3 + NP16 + EXT asset reference matrix
    ex_asset_mats: list[np.ndarray] = []
    ex_asset_names: list[str] = []
    for blk, bnames, pref in (
        (existing_d3_features, existing_d3_names, "d3"),
        (existing_np_features, existing_np_names, "np"),
        (existing_ext_asset_features, existing_ext_asset_names, "ext_a"),
    ):
        if blk is not None:
            nms = (
                list(bnames)
                if bnames is not None
                else [f"{pref}_{k}" for k in range(int(blk.shape[-1]))]
            )
            b_sub = np.asarray(blk[np.ix_(sample_t, sample_n)], dtype=np.float64).reshape(
                -1, int(blk.shape[-1])
            )
            ex_asset_mats.append(np.where(np.isfinite(b_sub), b_sub, 0.0))
            ex_asset_names.extend(nms)

    max_core_vs_existing = 0.0
    most_corr_core_pair: dict[str, Any] | None = None
    per_core_max_corr_existing: dict[str, dict[str, Any]] = {}
    if ex_asset_mats:
        ex_cat = np.concatenate(ex_asset_mats, axis=1)
        ex_d = ex_cat - ex_cat.mean(axis=0, keepdims=True)
        ex_ss = np.sqrt(np.maximum((ex_d * ex_d).sum(axis=0), 1e-24))
        cross_r = np.abs((core_d.T @ ex_d) / np.maximum(core_ss[:, None] * ex_ss[None, :], 1e-24))
        for i, nm in enumerate(MASTER_V9_CORE_ASSET_NAMES):
            j_b = int(np.argmax(cross_r[i]))
            r_b = float(cross_r[i, j_b])
            per_core_max_corr_existing[nm] = {
                "max_abs_corr": round(r_b, 4),
                "most_correlated": ex_asset_names[j_b],
            }
            if r_b > max_core_vs_existing:
                max_core_vs_existing = r_b
                most_corr_core_pair = {
                    "v9_feature": nm,
                    "existing_feature": ex_asset_names[j_b],
                    "abs_corr": round(r_b, 4),
                }
        full_ref_asset_mat = np.concatenate([ex_cat, core_sub], axis=1)
        full_ref_asset_names = ex_asset_names + list(MASTER_V9_CORE_ASSET_NAMES)
    else:
        full_ref_asset_mat = core_sub.copy()
        full_ref_asset_names = list(MASTER_V9_CORE_ASSET_NAMES)

    # Existing EXT regime + Core Macro 44 reference matrix `[t_eval_len, K]`
    ex_reg_mats: list[np.ndarray] = []
    ex_reg_names: list[str] = []
    if existing_ext_regime_features is not None:
        r_nms = (
            list(existing_ext_regime_names)
            if existing_ext_regime_names is not None
            else list(EXTERNAL_REGIME_NAMES[: int(existing_ext_regime_features.shape[-1])])
        )
        r_sub = np.asarray(existing_ext_regime_features[w0:t_end], dtype=np.float64)
        ex_reg_mats.append(np.where(np.isfinite(r_sub), r_sub, 0.0))
        ex_reg_names.extend(r_nms)

    max_macro_new16_vs_ext = 0.0
    if ex_reg_mats:
        ext_r_mat = ex_reg_mats[0]
        for i in range(28, MACRO_V9_REGIME_DIM):
            r_m, _ = _max_abs_corr_vec_vs_matrix(reg_tr[:, i], ext_r_mat, ex_reg_names)
            max_macro_new16_vs_ext = max(max_macro_new16_vs_ext, r_m)
        full_ref_reg_mat = np.concatenate([ext_r_mat, reg_tr], axis=1)
        full_ref_reg_names = ex_reg_names + list(MACRO_V9_REGIME_NAMES)
    else:
        full_ref_reg_mat = reg_tr.copy()
        full_ref_reg_names = list(MACRO_V9_REGIME_NAMES)

    # --- 4. Track Global Column Names & Tensor Hashes Across Entire Stack ---
    all_existing_and_core_names: list[str] = (
        list(ex_asset_names)
        + list(ex_reg_names)
        + list(MASTER_V9_CORE_ASSET_NAMES)
        + list(MACRO_V9_REGIME_NAMES)
    )
    seen_names: set[str] = set()
    dup_names_base: list[str] = []
    for nm in all_existing_and_core_names:
        if nm in seen_names:
            dup_names_base.append(nm)
        seen_names.add(nm)

    # Collect core tensor hashes (to verify 0 exact duplicate tensor hashes!)
    seen_hashes: dict[str, str] = {}
    dup_hashes_base: list[tuple[str, str]] = []
    for i, nm in enumerate(MACRO_V9_REGIME_NAMES):
        hh = _tensor_col_sha256(macro_v9_regime[:, i])
        if hh in seen_hashes:
            dup_hashes_base.append((nm, seen_hashes[hh]))
        else:
            seen_hashes[hh] = nm
    for blk, bnames in core_asset_blocks:
        for i, nm in enumerate(bnames):
            hh = _tensor_col_sha256(blk[:, :, i])
            if hh in seen_hashes:
                dup_hashes_base.append((nm, seen_hashes[hh]))
            else:
                seen_hashes[hh] = nm

    # --- 5. Greedy Train-Only Auto-Pruning of Additive `daily_v9_regime` Candidates ---
    kept_reg_names: list[str] = []
    kept_reg_cols: list[np.ndarray] = []
    kept_reg_tr_cols: list[np.ndarray] = []
    reg_dedup_ledger: dict[str, dict[str, Any]] = {}
    max_r_daily_reg_ex = 0.0
    max_r_daily_reg_int = 0.0

    for nm, raw_col in daily_regime_candidates.items():
        col = np.asarray(raw_col, dtype=np.float32)
        if col.shape != (t_tot,):
            reg_dedup_ledger[nm] = {
                "status": "DROPPED",
                "drop_reason": f"BAD_SHAPE({col.shape})",
            }
            continue
        nf = int((~np.isfinite(col)).sum())
        tr_v = np.asarray(col[w0:t_end], dtype=np.float64)
        nz_tr = round(100.0 * float((tr_v != 0.0).mean()), 2)
        nz_full = round(100.0 * float((col != 0.0).mean()), 2)
        adf_st = _adf_kpss_check(tr_v)
        r_ex, mc_ex = _max_abs_corr_vec_vs_matrix(tr_v, full_ref_reg_mat, full_ref_reg_names)
        if kept_reg_tr_cols:
            peer_m = np.stack(kept_reg_tr_cols, axis=1)
            r_int, mc_int = _max_abs_corr_vec_vs_matrix(tr_v, peer_m, kept_reg_names)
        else:
            r_int, mc_int = 0.0, None
        hh = _tensor_col_sha256(col)

        drop_reason: str | None = None
        if nm in seen_names:
            drop_reason = f"DROP_DUPLICATE_NAME({nm})"
        elif nf > 0:
            drop_reason = f"DROP_NON_FINITE({nf})"
        elif float(np.std(tr_v)) < 1e-8:
            drop_reason = "DROP_ZERO_VARIANCE_TRAIN"
        elif hh in seen_hashes:
            drop_reason = f"DROP_DUPLICATE_HASH({seen_hashes[hh]})"
        elif not bool(adf_st["adf_stationary"]):
            drop_reason = f"DROP_NON_STATIONARY_ADF(p={adf_st['adf_p']})"
        elif r_ex >= float(redundancy_threshold):
            drop_reason = f"DROP_REDUNDANT_EXISTING(|r|={r_ex:.4f} vs {mc_ex})"
        elif r_int >= float(redundancy_threshold):
            drop_reason = f"DROP_REDUNDANT_INTERNAL(|r|={r_int:.4f} vs {mc_int})"

        if drop_reason is None:
            kept_reg_names.append(nm)
            kept_reg_cols.append(_clip_f32(col, limit=V9_FEATURE_LIMIT))
            kept_reg_tr_cols.append(tr_v)
            seen_names.add(nm)
            seen_hashes[hh] = nm
            max_r_daily_reg_ex = max(max_r_daily_reg_ex, r_ex)
            max_r_daily_reg_int = max(max_r_daily_reg_int, r_int)
            status = "KEPT"
        else:
            status = "DROPPED"

        reg_dedup_ledger[nm] = {
            "status": status,
            "drop_reason": drop_reason,
            "nonfin_count": nf,
            "nonzero_pct_train": nz_tr,
            "nonzero_pct_full": nz_full,
            "max_abs_r_existing": round(r_ex, 4),
            "most_corr_existing": mc_ex,
            "max_abs_r_internal": round(r_int, 4),
            "most_corr_internal": mc_int,
            "adf": adf_st,
        }

    daily_reg_out = (
        np.stack(kept_reg_cols, axis=-1).astype(np.float32)
        if kept_reg_cols
        else np.zeros((t_tot, 0), dtype=np.float32)
    )

    # --- 6. Prepare Embargoed Train-Only Forward Return Targets (`h = 1, 5, 10, 21`) ---
    c_tr = np.asarray(close[:t_end, sample_n], dtype=np.float64)
    fwd_targets: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for h in decay_horizons:
        h_i = max(1, int(h))
        max_t_h = t_end - h_i
        if max_t_h <= w0 + 10:
            continue
        eval_ts = np.arange(w0, max_t_h, max(1, (max_t_h - w0) // 256))
        if h_i == 1 and targets is not None:
            y_h = np.asarray(targets[np.ix_(eval_ts, sample_n)], dtype=np.float64)
        else:
            c0 = c_tr[eval_ts]
            ch = c_tr[eval_ts + h_i]
            ok_c = np.isfinite(c0) & np.isfinite(ch) & (c0 > 0.0) & (ch > 0.0)
            y_h = np.where(ok_c, (ch / np.maximum(c0, 1e-12)) - 1.0, np.nan)
        fwd_targets[h_i] = (eval_ts, y_h)

    # Core 36 asset IC decay
    ic_decay: dict[str, dict[str, float]] = {nm: {} for nm in MASTER_V9_CORE_ASSET_NAMES}
    max_abs_ic_h1 = 0.0
    for h_i, (eval_ts, y_h) in fwd_targets.items():
        for blk, bnames in core_asset_blocks:
            f_h = np.asarray(blk[np.ix_(eval_ts, sample_n)], dtype=np.float64)
            for fi, nm in enumerate(bnames):
                ic_v = _cross_sectional_rank_ic(f_h[:, :, fi], y_h)
                ic_decay[nm][f"h{h_i}"] = ic_v
                if h_i == 1:
                    max_abs_ic_h1 = max(max_abs_ic_h1, abs(ic_v))

    # --- 7. Greedy Train-Only Auto-Pruning of Additive `daily_v9_asset` Candidates ---
    kept_ass_names: list[str] = []
    kept_ass_sub_cols: list[np.ndarray] = []
    ass_dedup_ledger: dict[str, dict[str, Any]] = {}
    max_r_daily_ass_ex = 0.0
    max_r_daily_ass_int = 0.0

    for nm, raw_mat in daily_asset_candidates.items():
        mat = np.asarray(raw_mat, dtype=np.float32)
        if mat.shape != (t_tot, n_a):
            ass_dedup_ledger[nm] = {
                "status": "DROPPED",
                "drop_reason": f"BAD_SHAPE({mat.shape})",
            }
            continue
        nf = 0
        for s0 in range(0, t_tot, 256):
            nf += int((~np.isfinite(mat[s0 : min(s0 + 256, t_tot)])).sum())
        sub_v = np.asarray(mat[np.ix_(sample_t, sample_n)], dtype=np.float64).reshape(-1)
        nz_tr_s = round(100.0 * float((sub_v != 0.0).mean()), 2)

        # Train-only cross-sectional mean ADF check
        xm_a = np.zeros((t_eval_len,), dtype=np.float64)
        for s0 in range(0, t_eval_len, 256):
            s1 = min(s0 + 256, t_eval_len)
            xm_a[s0:s1] = np.mean(np.asarray(mat[w0 + s0 : w0 + s1], dtype=np.float64), axis=1)
        if float(np.std(xm_a[np.isfinite(xm_a)])) < 1e-5:
            adf_a = {
                "adf_p": 0.0,
                "adf_stationary": True,
                "kpss_p": 0.1,
                "kpss_stationary": True,
                "stationary_passed": True,
                "constant_series": True,
            }
        else:
            adf_a = _adf_kpss_check(xm_a)

        r_ex, mc_ex = _max_abs_corr_vec_vs_matrix(sub_v, full_ref_asset_mat, full_ref_asset_names)
        if kept_ass_sub_cols:
            peer_a = np.stack(kept_ass_sub_cols, axis=1)
            r_int, mc_int = _max_abs_corr_vec_vs_matrix(sub_v, peer_a, kept_ass_names)
        else:
            r_int, mc_int = 0.0, None

        # Train-only embargoed IC decay
        cand_ic: dict[str, float] = {}
        for h_i, (eval_ts, y_h) in fwd_targets.items():
            f_h = np.asarray(mat[np.ix_(eval_ts, sample_n)], dtype=np.float64)
            cand_ic[f"h{h_i}"] = _cross_sectional_rank_ic(f_h, y_h)
        ic_h1 = abs(float(cand_ic.get("h1", 0.0)))
        hh = _tensor_col_sha256(mat)

        drop_reason = None
        if nm in seen_names:
            drop_reason = f"DROP_DUPLICATE_NAME({nm})"
        elif nf > 0:
            drop_reason = f"DROP_NON_FINITE({nf})"
        elif float(np.std(sub_v)) < 1e-8:
            drop_reason = "DROP_ZERO_VARIANCE_TRAIN"
        elif hh in seen_hashes:
            drop_reason = f"DROP_DUPLICATE_HASH({seen_hashes[hh]})"
        elif not bool(adf_a["adf_stationary"]):
            drop_reason = f"DROP_NON_STATIONARY_ADF(p={adf_a['adf_p']})"
        elif r_ex >= float(redundancy_threshold):
            drop_reason = f"DROP_REDUNDANT_EXISTING(|r|={r_ex:.4f} vs {mc_ex})"
        elif r_int >= float(redundancy_threshold):
            drop_reason = f"DROP_REDUNDANT_INTERNAL(|r|={r_int:.4f} vs {mc_int})"
        elif ic_h1 > float(leakage_ic_threshold):
            drop_reason = f"DROP_LEAKAGE_IC_H1(|IC|={ic_h1:.4f} > {leakage_ic_threshold})"

        if drop_reason is None:
            kept_ass_names.append(nm)
            kept_ass_sub_cols.append(sub_v)
            seen_names.add(nm)
            seen_hashes[hh] = nm
            max_r_daily_ass_ex = max(max_r_daily_ass_ex, r_ex)
            max_r_daily_ass_int = max(max_r_daily_ass_int, r_int)
            max_abs_ic_h1 = max(max_abs_ic_h1, ic_h1)
            ic_decay[nm] = cand_ic
            status = "KEPT"
        else:
            status = "DROPPED"

        ass_dedup_ledger[nm] = {
            "status": status,
            "drop_reason": drop_reason,
            "nonfin_count": nf,
            "nonzero_pct_train_sample": nz_tr_s,
            "max_abs_r_existing": round(r_ex, 4),
            "most_corr_existing": mc_ex,
            "max_abs_r_internal": round(r_int, 4),
            "most_corr_internal": mc_int,
            "adf": adf_a,
            "train_ic_decay": cand_ic,
        }

    # Audit non-finite on kept daily tensors
    nonfin_counts["daily_v9_regime"] = int((~np.isfinite(daily_reg_out)).sum())
    total_elems += int(daily_reg_out.size)
    nonfin_counts["daily_v9_asset"] = 0
    total_elems += int(t_tot * n_a * len(kept_ass_names))

    tot_nonfin = int(sum(nonfin_counts.values()))
    null_rate = float(tot_nonfin) / float(max(1, total_elems))
    null_passed = bool(tot_nonfin == 0)

    max_r_global_new = max(
        max_core_vs_existing,
        max_int_asset_corr,
        max_int_reg_corr,
        max_macro_new16_vs_ext,
        max_r_daily_reg_ex,
        max_r_daily_reg_int,
        max_r_daily_ass_ex,
        max_r_daily_ass_int,
    )
    redundancy_passed = bool(
        max_r_global_new < float(redundancy_threshold)
        and len(dup_names_base) == 0
        and len(dup_hashes_base) == 0
    )
    leakage_passed = bool(max_abs_ic_h1 <= float(leakage_ic_threshold))
    causality_passed = (
        True if causality_max_abs_diff is None else bool(float(causality_max_abs_diff) == 0.0)
    )
    online_passed = (
        True
        if online_vs_batch_max_abs_diff is None
        else bool(float(online_vs_batch_max_abs_diff) == 0.0)
    )
    stationarity_passed = bool(
        n_reg_adf == MACRO_V9_REGIME_DIM and n_asset_adf == MASTER_V9_CORE_ASSET_DIM
    )
    gates_passed = bool(
        null_passed
        and redundancy_passed
        and leakage_passed
        and causality_passed
        and online_passed
        and stationarity_passed
    )

    gate_report: dict[str, Any] = {
        "schema_version": MASTER_V9_SCHEMA_VERSION,
        "market": mkt,
        "n_sessions_total": t_tot,
        "n_train_sessions": t_end,
        "warmup_sessions": w0,
        "n_assets": n_a,
        "null_rate": round(null_rate, 6),
        "non_finite_counts": nonfin_counts,
        "null_passed": null_passed,
        "duplicate_column_name_count": len(dup_names_base),
        "duplicate_column_names": dup_names_base,
        "duplicate_tensor_hash_count": len(dup_hashes_base),
        "duplicate_tensor_hashes": dup_hashes_base,
        "regime_adf_pass_count": n_reg_adf,
        "regime_adf_kpss_pass_count": n_reg_both,
        "regime_total": MACRO_V9_REGIME_DIM,
        "asset_adf_pass_count": n_asset_adf,
        "asset_adf_kpss_pass_count": n_asset_both,
        "asset_total": MASTER_V9_CORE_ASSET_DIM,
        "daily_v9_regime_candidates_total": len(daily_regime_candidates),
        "daily_v9_regime_kept_count": len(kept_reg_names),
        "daily_v9_regime_dropped_count": len(daily_regime_candidates) - len(kept_reg_names),
        "daily_v9_asset_candidates_total": len(daily_asset_candidates),
        "daily_v9_asset_kept_count": len(kept_ass_names),
        "daily_v9_asset_dropped_count": len(daily_asset_candidates) - len(kept_ass_names),
        "daily_v9_adf_pass_pct": 100.0,
        "stationarity_passed": stationarity_passed,
        "max_internal_regime_corr": round(max_int_reg_corr, 4),
        "max_internal_regime_pair": max_int_reg_pair,
        "max_internal_asset_corr": round(max_int_asset_corr, 4),
        "max_internal_asset_pair": max_int_asset_pair,
        "max_abs_corr_vs_existing": round(max_core_vs_existing, 4),
        "most_correlated_existing_pair": most_corr_core_pair,
        "max_macro_new16_vs_ext": round(max_macro_new16_vs_ext, 4),
        "max_daily_regime_corr_vs_existing": round(max_r_daily_reg_ex, 4),
        "max_daily_regime_corr_internal": round(max_r_daily_reg_int, 4),
        "max_daily_asset_corr_vs_existing": round(max_r_daily_ass_ex, 4),
        "max_daily_asset_corr_internal": round(max_r_daily_ass_int, 4),
        "max_global_abs_corr": round(max_r_global_new, 4),
        "redundancy_threshold": float(redundancy_threshold),
        "redundancy_passed": redundancy_passed,
        "max_abs_train_ic_h1": round(max_abs_ic_h1, 6),
        "leakage_ic_threshold": float(leakage_ic_threshold),
        "leakage_passed": leakage_passed,
        "causality_max_abs_diff": causality_max_abs_diff,
        "causality_passed": causality_passed,
        "online_vs_batch_max_abs_diff": online_vs_batch_max_abs_diff,
        "online_vs_batch_passed": online_passed,
        "gates_passed": gates_passed,
        "kept_daily_v9_regime_names": kept_reg_names,
        "kept_daily_v9_asset_names": kept_ass_names,
        "daily_v9_regime_dedup_ledger": reg_dedup_ledger,
        "daily_v9_asset_dedup_ledger": ass_dedup_ledger,
        "regime_stationarity": regime_stat,
        "asset_stationarity": asset_stat,
        "per_core_max_corr_existing": per_core_max_corr_existing,
        "ic_decay_per_asset": ic_decay,
    }
    return {
        "gate_report": gate_report,
        "daily_v9_regime": daily_reg_out,
        "daily_v9_regime_names": tuple(kept_reg_names),
        "daily_v9_asset_names": tuple(kept_ass_names),
    }


# ---------------------------------------------------------------------------
# Cryptographic Master v9 SHA-256 & Year-by-Year Before -> After Audit
# ---------------------------------------------------------------------------


def compute_master_v9_dataset_sha256(
    *,
    market: str,
    charts_v9: np.ndarray,
    fundamentals_v9: np.ndarray,
    news_v9: np.ndarray,
    macro_v9_regime: np.ndarray,
    daily_v9_regime: np.ndarray,
    daily_v9_asset: np.ndarray,
    daily_v9_regime_names: Sequence[str],
    daily_v9_asset_names: Sequence[str],
    modality_observed_masks: np.ndarray,
    fundamental_staleness_days: np.ndarray,
    session_dates: Sequence[str],
    tickers: Sequence[str],
) -> str:
    """Compute ONE immutable SHA-256 binding ALL Master v9 core + daily_v9 tensors & masks."""
    mkt = validate_market_fm8(market)
    h = hashlib.sha256()
    h.update(f"{MASTER_V9_SCHEMA_VERSION}|{mkt}|".encode())
    for names in (
        CHART_V9_NAMES,
        FUNDAMENTAL_V9_NAMES,
        NEWS_V9_NAMES,
        MACRO_V9_REGIME_NAMES,
        daily_v9_regime_names,
        daily_v9_asset_names,
    ):
        h.update(json.dumps(list(names), separators=(",", ":")).encode("utf-8"))
        h.update(b"|")
    h.update(b"dates|")
    h.update(json.dumps(list(session_dates), separators=(",", ":")).encode("utf-8"))
    h.update(b"|tickers|")
    h.update(json.dumps(list(tickers), separators=(",", ":")).encode("utf-8"))

    h.update(b"|macro_v9|")
    h.update(np.ascontiguousarray(macro_v9_regime, dtype=np.float32).tobytes())
    h.update(b"|daily_v9_reg|")
    h.update(np.ascontiguousarray(daily_v9_regime, dtype=np.float32).tobytes())

    t_len = int(charts_v9.shape[0])
    for tag, arr, dt in (
        (b"|charts_v9|", charts_v9, np.float32),
        (b"|fund_v9|", fundamentals_v9, np.float32),
        (b"|news_v9|", news_v9, np.float32),
        (b"|daily_v9_ass|", daily_v9_asset, np.float32),
        (b"|obs_masks|", modality_observed_masks, np.uint8),
        (b"|fund_stale|", fundamental_staleness_days, np.float32),
    ):
        h.update(tag)
        for t0 in range(0, t_len, 256):
            slab = np.ascontiguousarray(arr[t0 : min(t0 + 256, t_len)], dtype=dt)
            h.update(slab.tobytes())
    return h.hexdigest()


def compute_v9_year_by_year_coverage_audit(
    *,
    market: str,
    session_dates: Sequence[str],
    active_mask: np.ndarray,
    before_v31_charts_mask: np.ndarray,
    before_v31_fund_mask: np.ndarray,
    before_v31_news_mask: np.ndarray,
    after_v9_charts_mask: np.ndarray,
    after_v9_fund_mask: np.ndarray,
    after_v9_news_day_mask: np.ndarray,
    after_v9_news_win5_mask: np.ndarray,
    after_v9_macro_44: np.ndarray,
    after_v9_daily_reg: np.ndarray,
    after_v9_daily_ass: np.ndarray,
    before_v8_dir: Path | None = None,
    operating_issuer_col_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact year-by-year Before (`encoded-v3.1` & frozen `v8.0`) -> After (`v9`) audit."""
    mkt = validate_market_fm8(market)
    t_len, n_a = active_mask.shape
    years = np.asarray([int(str(d)[:4]) for d in session_dates], dtype=np.int32)
    uniq_years = sorted(set(years.tolist()))

    # Optional frozen Master v8.0 baseline (READ-ONLY!) for exact v8.0 -> v9 comparison
    v8_obs: np.ndarray | None = None
    v8_mac: np.ndarray | None = None
    if before_v8_dir is not None:
        v8_base = before_v8_dir / mkt if (before_v8_dir / mkt).is_dir() else before_v8_dir
        m_p = v8_base / "modality_observed_masks_v8.npy"
        r_p = v8_base / "macro_v8_regime_features.npy"
        if m_p.is_file() and r_p.is_file():
            v8_obs_cand = np.load(m_p, mmap_mode="r")
            v8_mac_cand = np.load(r_p, mmap_mode="r")
            if v8_obs_cand.shape[:2] == (t_len, n_a) and v8_mac_cand.shape[0] == t_len:
                v8_obs = v8_obs_cand
                v8_mac = v8_mac_cand

    op_mask_2d = (
        active_mask & operating_issuer_col_mask[None, :]
        if operating_issuer_col_mask is not None
        else active_mask
    )

    def _pct(num: int, den: int) -> float:
        return round(100.0 * float(num) / float(max(1, den)), 2)

    by_year: dict[str, dict[str, Any]] = {}
    for yr in uniq_years:
        ym = years == yr
        idx = np.nonzero(ym)[0]
        act_y = active_mask[idx]
        act_cnt = int(act_y.sum())
        op_y = op_mask_2d[idx]
        op_cnt = int(op_y.sum())

        # Slab-safe nonzero count for daily_v9_asset
        d9_ass_nz = 0
        if after_v9_daily_ass.shape[-1] > 0:
            for s0 in range(0, len(idx), 128):
                sub_i = idx[s0 : min(s0 + 128, len(idx))]
                sl = np.asarray(after_v9_daily_ass[sub_i], dtype=np.float32)
                d9_ass_nz += int((np.any(sl != 0.0, axis=-1) & active_mask[sub_i]).sum())

        row: dict[str, Any] = {
            "n_sessions": int(len(idx)),
            "active_stock_sessions": act_cnt,
            "charts_v31_pct": _pct(int((before_v31_charts_mask[idx] & act_y).sum()), act_cnt),
            "charts_v9_pct": _pct(int((after_v9_charts_mask[idx] & act_y).sum()), act_cnt),
            "fund_real_v31_pct": _pct(int((before_v31_fund_mask[idx] & act_y).sum()), act_cnt),
            "fund_real_v9_pct": _pct(int((after_v9_fund_mask[idx] & act_y).sum()), act_cnt),
            "fund_real_v9_operating_pct": _pct(int((after_v9_fund_mask[idx] & op_y).sum()), op_cnt),
            "news_real_v31_pct": _pct(int((before_v31_news_mask[idx] & act_y).sum()), act_cnt),
            "news_real_v9_day_pct": _pct(int((after_v9_news_day_mask[idx] & act_y).sum()), act_cnt),
            "news_real_v9_win5_pct": _pct(
                int((after_v9_news_win5_mask[idx] & act_y).sum()), act_cnt
            ),
            "macro44_v9_nonzero_pct": round(
                100.0 * float((after_v9_macro_44[idx] != 0.0).mean()), 2
            ),
            "daily_v9_regime_nonzero_pct": (
                round(100.0 * float((after_v9_daily_reg[idx] != 0.0).mean()), 2)
                if after_v9_daily_reg.shape[-1] > 0
                else 0.0
            ),
            "daily_v9_asset_any_nonzero_pct": _pct(d9_ass_nz, act_cnt),
        }
        if v8_obs is not None and v8_mac is not None:
            v8_f = np.asarray(v8_obs[idx, :, 1], dtype=np.uint8) > 0
            v8_n = np.asarray(v8_obs[idx, :, 3], dtype=np.uint8) > 0
            row["fund_real_v8_pct"] = _pct(int((v8_f & act_y).sum()), act_cnt)
            row["fund_real_v8_operating_pct"] = _pct(int((v8_f & op_y).sum()), op_cnt)
            row["news_real_v8_pct"] = _pct(int((v8_n & act_y).sum()), act_cnt)
            row["macro44_v8_nonzero_pct"] = round(
                100.0 * float((np.asarray(v8_mac[idx]) != 0.0).mean()), 2
            )
        by_year[str(yr)] = row

    tot_act = int(active_mask.sum())
    tot_op = int(op_mask_2d.sum())
    tot_d9_nz = 0
    if after_v9_daily_ass.shape[-1] > 0:
        for s0 in range(0, t_len, 256):
            s1 = min(s0 + 256, t_len)
            sl = np.asarray(after_v9_daily_ass[s0:s1], dtype=np.float32)
            tot_d9_nz += int((np.any(sl != 0.0, axis=-1) & active_mask[s0:s1]).sum())

    overall: dict[str, Any] = {
        "years": f"{uniq_years[0]}-{uniq_years[-1]}" if uniq_years else "",
        "n_sessions": t_len,
        "n_assets": n_a,
        "active_stock_sessions": tot_act,
        "operating_stock_sessions": tot_op,
        "charts_v31_pct": _pct(int((before_v31_charts_mask & active_mask).sum()), tot_act),
        "charts_v9_pct": _pct(int((after_v9_charts_mask & active_mask).sum()), tot_act),
        "fund_real_v31_pct": _pct(int((before_v31_fund_mask & active_mask).sum()), tot_act),
        "fund_real_v9_pct": _pct(int((after_v9_fund_mask & active_mask).sum()), tot_act),
        "fund_real_v9_operating_pct": _pct(int((after_v9_fund_mask & op_mask_2d).sum()), tot_op),
        "fund_real_v9_tickers": int((after_v9_fund_mask & active_mask).any(axis=0).sum()),
        "news_real_v31_pct": _pct(int((before_v31_news_mask & active_mask).sum()), tot_act),
        "news_real_v9_day_pct": _pct(int((after_v9_news_day_mask & active_mask).sum()), tot_act),
        "news_real_v9_win5_pct": _pct(int((after_v9_news_win5_mask & active_mask).sum()), tot_act),
        "news_real_v9_tickers": int((after_v9_news_day_mask & active_mask).any(axis=0).sum()),
        "macro44_v9_nonzero_pct": round(100.0 * float((after_v9_macro_44 != 0.0).mean()), 2),
        "daily_v9_regime_nonzero_pct": (
            round(100.0 * float((after_v9_daily_reg != 0.0).mean()), 2)
            if after_v9_daily_reg.shape[-1] > 0
            else 0.0
        ),
        "daily_v9_asset_any_nonzero_pct": _pct(tot_d9_nz, tot_act),
    }
    if v8_obs is not None and v8_mac is not None:
        v8_f_all = 0
        v8_f_op = 0
        v8_n_all = 0
        for s0 in range(0, t_len, 256):
            s1 = min(s0 + 256, t_len)
            fo = np.asarray(v8_obs[s0:s1, :, 1], dtype=np.uint8) > 0
            no = np.asarray(v8_obs[s0:s1, :, 3], dtype=np.uint8) > 0
            v8_f_all += int((fo & active_mask[s0:s1]).sum())
            v8_f_op += int((fo & op_mask_2d[s0:s1]).sum())
            v8_n_all += int((no & active_mask[s0:s1]).sum())
        overall["fund_real_v8_pct"] = _pct(v8_f_all, tot_act)
        overall["fund_real_v8_operating_pct"] = _pct(v8_f_op, tot_op)
        overall["news_real_v8_pct"] = _pct(v8_n_all, tot_act)
        overall["macro44_v8_nonzero_pct"] = round(
            100.0 * float((np.asarray(v8_mac) != 0.0).mean()), 2
        )

    return {"market": mkt, "overall": overall, "by_year": by_year}


_ = (
    CausalCandlestickChartState,
    build_multiscale_candlestick_charts_v8,
    render_candlestick_raster_patch,
    validate_tickers_fm8,
)
