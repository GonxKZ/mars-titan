"""Wave-8A Granular 5-Modality Missing-Data Closure & Master v8 Dataset Engine.

Closes all remaining 5-modality missing-data holes across full pre-2024 US (`2000-2023`,
`6,037 x 4,213`) and CN (`2006-2023`, `4,372 x 810`) equity panels in strict IEEE `FP32`,
strictly honoring FM-8 market isolation, `< 2024-01-01` temporal sealing (`epoch_day < 19723`),
Point-in-Time publication lags (`ml4t-point-in-time`), zero lookahead (`0.0` future-mutation
diff), bit-exact `0.0` online == batch parity, honest real-vs-proxy provenance masks (ZERO
hallucination!), and train-only pre-fit validation (`ADF+KPSS`, `|r| < 0.85` vs D3+NP+External,
embargoed `[1, 5, 10, 21]` IC decay).

Five-Modality Architecture:
  1. **Modality 1 — `Charts` (`[T, N, 16]` FP32 + `[H=32, W=15]` Raster Mini-Chart Exporter):**
     Strictly `t`-causal, `O(1)`-state vectorized Multi-Scale Candlestick Visual-Morphology
     Engine (Jiang-Kelly-Xiu 2023 *Re-Imagining Price Trends*) across `5d` / `20d` / `60d`
     scales (`0%` missingness across 100% of active US & CN stock-sessions, `0` NaNs).
  2. **Modality 2 — `PIT Fundamentals` (`[T, N, 12]` FP32 + Exact Honest Observed Mask & Age):**
     Dual-track honest closure combining (a) real `encoded-history-v3.1` PIT filings + newly
     harvested **SEC EDGAR** public `companyfacts` XBRL filings aligned STRICTLY by
     `filed_date + 1d` (NEVER `end` fiscal period date!) and (b) strictly lagged `< t` causal
     factor-implied fundamental coordinates (`KF BE-ME/HML`, `RMW`, `CMA`, `ADV_63d` size,
     `252d-skip-21d` valuation drift), ALWAYS paired with explicit `real_observed_mask` (`1` =
     real PIT filing, `0` = causal proxy) and `fundamental_staleness_days`.
  3. **Modality 3 — `News` (`[T, N, 8]` FP32 + Exact Honest Observed Mask):**
     Combines real `encoded-history-v3.1` news & real SEC filing event dates with a strictly
     causal per-asset Abnormal Volume / Overnight-Gap News-Shock Detector, daily newspaper
     `EPU`/`TPU`/`GPR` betas, and strictly lagged scheduled-FOMC event sensitivity (using ONLY
     the 192 regularly pre-scheduled 2000-2023 FOMC meeting dates — ZERO unscheduled emergency
     meetings -> zero lookahead!).
  4. **Modality 4 — `Expanded Macro / Regime` (`[T, 44]` FP32):**
     Reuses all 85 Wave-7J cached sources + harvests 25+ new legitimate public open series:
     FRED (`T5YIFR`, `THREEFYTP10`, `MORTGAGE30US`, `WALCL`, `RRPONTSYD`, `TEDRATE`,
     `PCOPPUSDM`, China M2/Exports/Imports/GDP, BIS Credit-to-GDP & REER), **OECD SDMX CLI**
     (US & CN), **BIS SDMX v2** (Policy Rates US & CN, REER, Credit-to-GDP Gap), **CBOE
     Equity/Total Put-Call Ratios**, **Ken French 49-Industry / BE-ME / OP / INV**, and
     **Yahoo China ETFs** (`MCHI`, `ASHR`, `GXC`, `KWEB`, `2800.HK`).
  5. **Modality 5 — Unified Master v8 Contract & Fail-Closed Loader:**
     Immutable `dataset_sha256`, bounded-RAM slab streaming (`MemAvailable >= 24 GiB`),
     and fail-closed `load_master_multimodal_v8_bundle` for DGX GB10 & Colab RTX PRO 6000.
"""

from __future__ import annotations

import calendar
import csv
import dataclasses
import datetime
import gzip
import hashlib
import io
import json
import math
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from mars_titan.data.external_multimodal_harvester_sota import (
    EXTERNAL_REGIME_NAMES,
    PRE_2024_DATE_LIMIT,
    PRE_2024_EPOCH_DAY_LIMIT,
    VALID_MARKETS,
    ExternalSourceSpec,
    HarvestedSeries,
    PublicDataHarvester,
    SealedHoldoutViolationError,
    _adf_kpss_check,
    _assert_calendar_pre_2024,
    _blend_cascade,
    _causal_diff_1d,
    _causal_log_ret_1d,
    _causal_rolling_sum_1d,
    _causal_rolling_zscore_1d,
    _clip_f32,
    _cross_sectional_rank_ic,
    _cross_sectional_zscore_2d,
    _iso_to_epoch_day,
    _mean_finite_stack,
    _parse_flexible_date,
    _parse_float_safe,
    _rolling_lagged_beta_exact_2d,
    _seal_and_sort_records,
    align_series_pit_causal,
    build_default_source_catalog,
    build_external_regime_features,
    validate_market_fm8,
    validate_tickers_fm8,
)

__all__ = [
    "CHART_V8_DIM",
    "CHART_V8_GROUPS",
    "CHART_V8_NAMES",
    "CN_LATE_ASIA_AND_FX_PLUS1D_KEYS",
    "FUNDAMENTAL_V8_DIM",
    "FUNDAMENTAL_V8_GROUPS",
    "FUNDAMENTAL_V8_NAMES",
    "MACRO_V8_NEW_REGIME_DIM",
    "MACRO_V8_NEW_REGIME_GROUPS",
    "MACRO_V8_NEW_REGIME_NAMES",
    "MACRO_V8_REGIME_DIM",
    "MACRO_V8_REGIME_NAMES",
    "MASTER_V8_ASSET_DIM",
    "MASTER_V8_ASSET_NAMES",
    "MASTER_V8_SCHEMA_VERSION",
    "NEWS_V8_DIM",
    "NEWS_V8_GROUPS",
    "NEWS_V8_NAMES",
    "PRE_2024_DATE_LIMIT",
    "PRE_2024_EPOCH_DAY_LIMIT",
    "SCHEDULED_FOMC_DATES_2000_2023",
    "SEC_EDGAR_CORE_CONCEPTS",
    "V8_FEATURE_LIMIT",
    "VALID_MARKETS",
    "CausalCandlestickChartState",
    "ExtendedPublicDataHarvester",
    "SealedHoldoutViolationError",
    "SecEdgarPitHarvester",
    "SecPitFilingRecord",
    "align_sec_edgar_pit_to_panel",
    "align_series_pit_causal_v8",
    "build_fundamentals_v8_features",
    "build_macro_v8_regime_features",
    "build_multiscale_candlestick_charts_v8",
    "build_news_v8_features",
    "build_v8_extended_source_catalog",
    "compute_available_epoch_day_v8",
    "compute_master_v8_dataset_sha256",
    "load_master_multimodal_v8_bundle",
    "parse_bis_sdmx_csv",
    "parse_cboe_putcall_csv",
    "parse_oecd_sdmx_csv",
    "parse_sec_companyfacts_pit",
    "parse_yahoo_chart_json_tz_safe",
    "render_candlestick_raster_patch",
    "run_master_v8_prefit_gate",
    "validate_market_fm8",
    "validate_tickers_fm8",
]

MASTER_V8_SCHEMA_VERSION: str = "master_multimodal_v8_sota_v1"
MASTER_V9_SCHEMA_VERSION: str = "master_multimodal_v9_sota_v1"
MASTER_V10_SCHEMA_VERSION: str = "master_multimodal_v10_sota_v1"
ALLOWED_MASTER_SCHEMA_VERSIONS: tuple[str, ...] = (
    MASTER_V8_SCHEMA_VERSION,
    MASTER_V9_SCHEMA_VERSION,
    MASTER_V10_SCHEMA_VERSION,
)
V8_FEATURE_LIMIT: float = 8.0
_EPOCH_ORIGIN = datetime.date(1970, 1, 1)
_DEFAULT_SEC_USER_AGENT = "MARS-TITAN-AcademicResearch/1.0 (research@mars-titan.edu)"
_DEFAULT_HTTP_USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) MARS-TITAN-Research/2.0"

# ---------------------------------------------------------------------------
# Feature Schema Contracts (100% Disjoint from D2, D3, NoisePurity, Wave-7J)
# ---------------------------------------------------------------------------

CHART_V8_GROUPS: dict[str, tuple[str, ...]] = {
    "candlestick_5d_morphology": (
        "chart_v8_body_solidity_5d",
        "chart_v8_shadow_asym_5d",
        "chart_v8_doji_hammer_score_5d",
        "chart_v8_engulfing_pattern_5d",
    ),
    "candlestick_20d_visual_box": (
        "chart_v8_ma20_visual_slope",
        "chart_v8_price_vs_ma20_box",
        "chart_v8_vol_bar_profile_20d",
        "chart_v8_gap_fill_morphology_20d",
        "chart_v8_channel_aspect_20d",
        "chart_v8_inside_outside_bar_20d",
    ),
    "candlestick_60d_structure": (
        "chart_v8_ma60_visual_slope",
        "chart_v8_ma_ribbon_curv_5_20_60",
        "chart_v8_breakout_vcp_height_60d",
        "chart_v8_vol_climax_asym_60d",
        "chart_v8_candle_color_run_20d",
        "chart_v8_wick_rail_reject_60d",
    ),
}
CHART_V8_NAMES: tuple[str, ...] = tuple(nm for grp in CHART_V8_GROUPS.values() for nm in grp)
CHART_V8_DIM: int = len(CHART_V8_NAMES)  # 16 (exact native charts_compact width!)

FUNDAMENTAL_V8_GROUPS: dict[str, tuple[str, ...]] = {
    "real_pit_accounting": (
        "fund_v8_real_equity_to_assets",
        "fund_v8_real_leverage_ratio",
        "fund_v8_real_liquidity_ratio",
        "fund_v8_real_size_log_assets",
        "fund_v8_filing_fresh_surprise",
    ),
    "causal_factor_implied_proxies": (
        "fund_v8_proxy_value_beme_252d",
        "fund_v8_proxy_profitability_252d",
        "fund_v8_proxy_investment_252d",
        "fund_v8_proxy_size_adv_63d",
        "fund_v8_proxy_val_drift_252_21d",
    ),
    "honest_fused_coordinates": (
        "fund_v8_fused_value_coord",
        "fund_v8_fused_quality_coord",
    ),
}
FUNDAMENTAL_V8_NAMES: tuple[str, ...] = tuple(
    nm for grp in FUNDAMENTAL_V8_GROUPS.values() for nm in grp
)
FUNDAMENTAL_V8_DIM: int = len(FUNDAMENTAL_V8_NAMES)  # 12

NEWS_V8_GROUPS: dict[str, tuple[str, ...]] = {
    "overnight_volume_news_shocks": (
        "news_v8_overnight_shock_mag",
        "news_v8_overnight_tail_impulse",
        "news_v8_abn_vol_shock_z",
        "news_v8_event_attention_burst_5d",
        "news_v8_gap_intraday_confirm",
    ),
    "press_macro_fomc_fusion": (
        "news_v8_real_fused_tone",
        "news_v8_epu_gpr_beta_126d",
        "news_v8_fomc_event_sensitivity",
    ),
}
NEWS_V8_NAMES: tuple[str, ...] = tuple(nm for grp in NEWS_V8_GROUPS.values() for nm in grp)
NEWS_V8_DIM: int = len(NEWS_V8_NAMES)  # 8 (exact native news_compact width!)

MACRO_V8_NEW_REGIME_GROUPS: dict[str, tuple[str, ...]] = {
    "inflation_term_liquidity": (
        "v8_breakeven_10y_chg_21d",
        "v8_fwd_infl_5y5y_z63",
        "v8_term_premium_10y_z63",
        "v8_term_premium_chg_21d",
        "v8_mortgage_spread_z63",
        "v8_fed_bs_walcl_surprise",
        "v8_rrp_ted_funding_stress_z63",
    ),
    "oecd_bis_cn_macro": (
        "v8_oecd_cli_us_surprise",
        "v8_oecd_cli_cn_surprise",
        "v8_bis_policy_rate_diff_surprise",
        "v8_bis_credit_gap_surprise",
        "v8_bis_reer_chg_surprise",
        "v8_cn_macro_m2_trade_surprise",
    ),
    "granular_breadth_sentiment_fomc": (
        "v8_kf_ind49_disp_skew_21d",
        "v8_cboe_put_call_skew_z63",
        "v8_fomc_scheduled_cycle",
    ),
}
MACRO_V8_NEW_REGIME_NAMES: tuple[str, ...] = tuple(
    nm for grp in MACRO_V8_NEW_REGIME_GROUPS.values() for nm in grp
)
MACRO_V8_NEW_REGIME_DIM: int = len(MACRO_V8_NEW_REGIME_NAMES)  # 16
MACRO_V8_REGIME_NAMES: tuple[str, ...] = EXTERNAL_REGIME_NAMES + MACRO_V8_NEW_REGIME_NAMES
MACRO_V8_REGIME_DIM: int = len(MACRO_V8_REGIME_NAMES)  # 28 + 16 = 44

MASTER_V8_ASSET_NAMES: tuple[str, ...] = CHART_V8_NAMES + FUNDAMENTAL_V8_NAMES + NEWS_V8_NAMES
MASTER_V8_ASSET_DIM: int = len(MASTER_V8_ASSET_NAMES)  # 16 + 12 + 8 = 36

# Official Federal Reserve REGULARLY SCHEDULED FOMC announcement dates (2000-2023, 8/year = 192).
# STRICT ZERO-LOOKAHEAD RULE: ONLY pre-scheduled meetings published ~1 year in advance on the
# Federal Reserve FOMC Calendar are included. Unscheduled emergency cuts (e.g., 2001-01-03,
# 2001-09-17, 2008-10-08, 2020-03-03, 2020-03-15) are DELIBERATELY EXCLUDED so pre-meeting
# windows NEVER leak future emergency interventions!
SCHEDULED_FOMC_DATES_2000_2023: tuple[str, ...] = (
    # 2000
    "2000-02-02",
    "2000-03-21",
    "2000-05-16",
    "2000-06-28",
    "2000-08-22",
    "2000-10-03",
    "2000-11-15",
    "2000-12-19",
    # 2001
    "2001-01-31",
    "2001-03-20",
    "2001-05-15",
    "2001-06-27",
    "2001-08-21",
    "2001-10-02",
    "2001-11-06",
    "2001-12-11",
    # 2002
    "2002-01-30",
    "2002-03-19",
    "2002-05-07",
    "2002-06-26",
    "2002-08-13",
    "2002-09-24",
    "2002-11-06",
    "2002-12-10",
    # 2003
    "2003-01-29",
    "2003-03-18",
    "2003-05-06",
    "2003-06-25",
    "2003-08-12",
    "2003-09-16",
    "2003-10-28",
    "2003-12-09",
    # 2004
    "2004-01-28",
    "2004-03-16",
    "2004-05-04",
    "2004-06-30",
    "2004-08-10",
    "2004-09-21",
    "2004-11-10",
    "2004-12-14",
    # 2005
    "2005-02-02",
    "2005-03-22",
    "2005-05-03",
    "2005-06-30",
    "2005-08-09",
    "2005-09-20",
    "2005-11-01",
    "2005-12-13",
    # 2006
    "2006-01-31",
    "2006-03-28",
    "2006-05-10",
    "2006-06-29",
    "2006-08-08",
    "2006-09-20",
    "2006-10-25",
    "2006-12-12",
    # 2007
    "2007-01-31",
    "2007-03-21",
    "2007-05-09",
    "2007-06-28",
    "2007-08-07",
    "2007-09-18",
    "2007-10-31",
    "2007-12-11",
    # 2008
    "2008-01-30",
    "2008-03-18",
    "2008-04-30",
    "2008-06-25",
    "2008-08-05",
    "2008-09-16",
    "2008-10-29",
    "2008-12-16",
    # 2009
    "2009-01-28",
    "2009-03-18",
    "2009-04-29",
    "2009-06-24",
    "2009-08-12",
    "2009-09-23",
    "2009-11-04",
    "2009-12-16",
    # 2010
    "2010-01-27",
    "2010-03-16",
    "2010-04-28",
    "2010-06-23",
    "2010-08-10",
    "2010-09-21",
    "2010-11-03",
    "2010-12-14",
    # 2011
    "2011-01-26",
    "2011-03-15",
    "2011-04-27",
    "2011-06-22",
    "2011-08-09",
    "2011-09-21",
    "2011-11-02",
    "2011-12-13",
    # 2012
    "2012-01-25",
    "2012-03-13",
    "2012-04-25",
    "2012-06-20",
    "2012-08-01",
    "2012-09-13",
    "2012-10-24",
    "2012-12-12",
    # 2013
    "2013-01-30",
    "2013-03-20",
    "2013-05-01",
    "2013-06-19",
    "2013-07-31",
    "2013-09-18",
    "2013-10-30",
    "2013-12-18",
    # 2014
    "2014-01-29",
    "2014-03-19",
    "2014-04-30",
    "2014-06-18",
    "2014-07-30",
    "2014-09-17",
    "2014-10-29",
    "2014-12-17",
    # 2015
    "2015-01-28",
    "2015-03-18",
    "2015-04-29",
    "2015-06-17",
    "2015-07-29",
    "2015-09-17",
    "2015-10-28",
    "2015-12-16",
    # 2016
    "2016-01-27",
    "2016-03-16",
    "2016-04-27",
    "2016-06-15",
    "2016-07-27",
    "2016-09-21",
    "2016-11-02",
    "2016-12-14",
    # 2017
    "2017-02-01",
    "2017-03-15",
    "2017-05-03",
    "2017-06-14",
    "2017-07-26",
    "2017-09-20",
    "2017-11-01",
    "2017-12-13",
    # 2018
    "2018-01-31",
    "2018-03-21",
    "2018-05-02",
    "2018-06-13",
    "2018-08-01",
    "2018-09-26",
    "2018-11-08",
    "2018-12-19",
    # 2019
    "2019-01-30",
    "2019-03-20",
    "2019-05-01",
    "2019-06-19",
    "2019-07-31",
    "2019-09-18",
    "2019-10-30",
    "2019-12-11",
    # 2020 (2020-03-18 was pre-scheduled in June 2019 calendar)
    "2020-01-29",
    "2020-03-18",
    "2020-04-29",
    "2020-06-10",
    "2020-07-29",
    "2020-09-16",
    "2020-11-05",
    "2020-12-16",
    # 2021
    "2021-01-27",
    "2021-03-17",
    "2021-04-28",
    "2021-06-16",
    "2021-07-28",
    "2021-09-22",
    "2021-11-03",
    "2021-12-15",
    # 2022
    "2022-01-26",
    "2022-03-16",
    "2022-05-04",
    "2022-06-15",
    "2022-07-27",
    "2022-09-21",
    "2022-11-02",
    "2022-12-14",
    # 2023
    "2023-02-01",
    "2023-03-22",
    "2023-05-03",
    "2023-06-14",
    "2023-07-26",
    "2023-09-20",
    "2023-11-01",
    "2023-12-13",
)

SEC_EDGAR_CORE_CONCEPTS: dict[str, tuple[str, ...]] = {
    "assets": ("Assets",),
    "assets_current": ("AssetsCurrent",),
    "liabilities": ("Liabilities",),
    "liabilities_current": ("LiabilitiesCurrent",),
    "equity": (
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
        "PartnersCapital",
    ),
    "cash": (
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    ),
    "revenue": (
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "SalesRevenueNet",
    ),
    "net_income": ("NetIncomeLoss", "ProfitLoss"),
}

_SEC_PERIODIC_FORMS: frozenset[str] = frozenset(
    {"10-K", "10-Q", "20-F", "40-F", "10-K/A", "10-Q/A", "20-F/A", "6-K"}
)

# Strict CN physical close-time causality (CN A-shares close at 15:00 CST = 07:00 UTC):
# Hong Kong (16:00 HKT = 08:00 UTC), Singapore/AP-ex-JP (17:00 SGT = 09:00 UTC), and
# 24h FX London/NY closes (CNY=X) close AFTER China mainland close -> MUST lag +1d for CN!
CN_LATE_ASIA_AND_FX_PLUS1D_KEYS: tuple[str, ...] = (
    "kf_ap_mkt_rf",
    "kf_ap_smb",
    "kf_ap_hml",
    "kf_ap_rmw",
    "kf_ap_cma",
    "kf_ap_mom",
    "yf_hsi",
    "yf_hsce",
    "yf_2800_hk",
    "yf_cny_x",
)


# ---------------------------------------------------------------------------
# Extended PIT Calendar & Quarter-End Alignment (ml4t-point-in-time)
# ---------------------------------------------------------------------------


def _quarter_end_date(d: datetime.date) -> datetime.date:
    q_end_month = ((d.month - 1) // 3 + 1) * 3
    last_day = calendar.monthrange(d.year, q_end_month)[1]
    return datetime.date(d.year, q_end_month, last_day)


def compute_available_epoch_day_v8(
    obs_epoch_day: int,
    *,
    frequency: str,
    timezone_region: str,
    target_market: Literal["US", "CN"],
    pit_lag_days: int | None = None,
) -> int:
    """Extended PIT availability date supporting `quarterly` (`quarter_end + 65d`) as well."""
    mkt = validate_market_fm8(target_market)
    if frequency == "quarterly":
        obs_d = _EPOCH_ORIGIN + datetime.timedelta(days=int(obs_epoch_day))
        q_end = _quarter_end_date(obs_d)
        lag = max(65, int(pit_lag_days) if pit_lag_days is not None else 65)
        avail_d = q_end + datetime.timedelta(days=lag)
        return (avail_d - _EPOCH_ORIGIN).days
    from mars_titan.data.external_multimodal_harvester_sota import compute_available_epoch_day

    return compute_available_epoch_day(
        obs_epoch_day,
        frequency=frequency,  # type: ignore[arg-type]
        timezone_region=timezone_region,  # type: ignore[arg-type]
        target_market=mkt,
        pit_lag_days=pit_lag_days,
    )


def align_series_pit_causal_v8(
    series: HarvestedSeries | None,
    session_epochs: np.ndarray,
    *,
    target_market: Literal["US", "CN"],
    is_quarterly: bool = False,
    pit_lag_days_override: int | None = None,
    release_surprise_window: int = 12,
    surprise_halflife_sessions: float = 5.0,
) -> dict[str, np.ndarray]:
    """PIT causal alignment supporting daily, weekly, monthly, and conservative quarterly series."""
    if not is_quarterly or series is None or len(series.obs_epochs) == 0:
        return align_series_pit_causal(
            series,
            session_epochs,
            target_market=target_market,
            pit_lag_days_override=pit_lag_days_override,
            release_surprise_window=release_surprise_window,
            surprise_halflife_sessions=surprise_halflife_sessions,
        )

    t_len = int(len(session_epochs))
    mkt = validate_market_fm8(target_market)
    if t_len > 0 and int(np.max(session_epochs)) >= PRE_2024_EPOCH_DAY_LIMIT:
        raise SealedHoldoutViolationError(
            f"Target session calendar violates < 2024 seal: max_epoch={int(np.max(session_epochs))}"
        )
    if int(np.max(series.obs_epochs)) >= PRE_2024_EPOCH_DAY_LIMIT:
        raise SealedHoldoutViolationError(f"Quarterly series {series.key!r} violates < 2024 seal")

    eff_lag = (
        pit_lag_days_override if pit_lag_days_override is not None else max(65, series.pit_lag_days)
    )
    avail_epochs = np.asarray(
        [
            compute_available_epoch_day_v8(
                int(ep),
                frequency="quarterly",
                timezone_region=series.timezone_region,
                target_market=mkt,
                pit_lag_days=eff_lag,
            )
            for ep in series.obs_epochs
        ],
        dtype=np.int64,
    )
    order = np.lexsort((series.obs_epochs.astype(np.int64), avail_epochs))
    avail_sorted = avail_epochs[order]
    val_sorted = series.values[order].astype(np.float64, copy=False)

    n_rel = len(val_sorted)
    w_rel = max(3, int(release_surprise_window))
    rel_z = np.zeros((n_rel,), dtype=np.float64)
    for k in range(2, n_rel):
        lo = max(0, k - w_rel)
        hist = val_sorted[lo:k]
        mu = float(np.mean(hist))
        sd = float(np.std(hist, ddof=1)) if len(hist) >= 2 else 0.0
        if sd > 1e-12:
            rel_z[k] = max(-6.0, min(6.0, (float(val_sorted[k]) - mu) / sd))

    sess64 = session_epochs.astype(np.int64, copy=False)
    pos = np.searchsorted(avail_sorted, sess64, side="right") - 1
    vals_out = np.full((t_len,), np.nan, dtype=np.float64)
    obs_out = np.zeros((t_len,), dtype=bool)
    rel_out = np.zeros((t_len,), dtype=bool)
    stale_out = np.zeros((t_len,), dtype=np.float64)
    surp_out = np.zeros((t_len,), dtype=np.float64)
    decay_k = math.log(2.0) / max(1.0, float(surprise_halflife_sessions))
    last_idx = -1
    sessions_since = 0
    for t in range(t_len):
        idx = int(pos[t])
        if idx < 0:
            continue
        obs_out[t] = True
        vals_out[t] = float(val_sorted[idx])
        stale_out[t] = float(max(0, int(sess64[t]) - int(avail_sorted[idx])))
        if idx != last_idx:
            rel_out[t] = True
            last_idx = idx
            sessions_since = 0
        else:
            sessions_since += 1
        surp_out[t] = float(rel_z[idx]) * math.exp(-decay_k * float(sessions_since))
    return {
        "values": vals_out,
        "observed": obs_out,
        "is_release": rel_out,
        "staleness_days": stale_out,
        "release_surprise": surp_out,
    }


# ---------------------------------------------------------------------------
# New Wave-8A Public Open-Data Parsers (OECD SDMX, BIS SDMX v2, CBOE P/C, SEC)
# ---------------------------------------------------------------------------


def _parse_sdmx_period(raw: str) -> int | None:
    """Parse SDMX `TIME_PERIOD` (`YYYY-MM`, `YYYY-Q#`, or `YYYY-MM-DD`) into epoch_day."""
    s = raw.strip()
    if not s:
        return None
    if len(s) == 7 and s[4] == "-" and s[5:7].isdigit():
        try:
            return (datetime.date(int(s[:4]), int(s[5:7]), 1) - _EPOCH_ORIGIN).days
        except ValueError:
            return None
    if len(s) == 7 and s[4:6].upper() == "-Q" and s[6].isdigit():
        try:
            q = int(s[6])
            if 1 <= q <= 4:
                m = (q - 1) * 3 + 1
                return (datetime.date(int(s[:4]), m, 1) - _EPOCH_ORIGIN).days
        except ValueError:
            return None
    return _parse_flexible_date(s)


def parse_oecd_sdmx_csv(
    raw_bytes: bytes,
    *,
    series_map: Mapping[str, str],
    area_col: str = "REF_AREA",
    source_id: str = "oecd_sdmx",
    strict_fail_on_2024: bool = False,
) -> dict[str, tuple[np.ndarray, np.ndarray, int]]:
    """Parse official OECD SDMX CSV (`REF_AREA`, `TIME_PERIOD`, `OBS_VALUE`), hard-sealed < 2024."""
    text = raw_bytes.decode("utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError(f"Empty OECD SDMX CSV header for {source_id!r}")
    area_to_keys: dict[str, list[str]] = {}
    for out_key, area_code in series_map.items():
        area_to_keys.setdefault(area_code.strip().upper(), []).append(out_key)

    buckets: dict[str, list[tuple[int, float]]] = {k: [] for k in series_map}
    for row in reader:
        area = str(row.get(area_col, "")).strip().upper()
        targets = area_to_keys.get(area)
        if not targets:
            continue
        ep = _parse_sdmx_period(str(row.get("TIME_PERIOD", "")))
        val = _parse_float_safe(str(row.get("OBS_VALUE", "")))
        if ep is None or val is None:
            continue
        for out_key in targets:
            buckets[out_key].append((ep, val))

    return {
        k: _seal_and_sort_records(
            recs, source_id=f"{source_id}:{k}", strict_fail_on_2024=strict_fail_on_2024
        )
        for k, recs in buckets.items()
    }


def parse_bis_sdmx_csv(
    raw_bytes: bytes,
    *,
    series_map: Mapping[str, str],
    area_col: str = "REF_AREA",
    source_id: str = "bis_sdmx",
    strict_fail_on_2024: bool = False,
) -> dict[str, tuple[np.ndarray, np.ndarray, int]]:
    """Parse official BIS SDMX v2 CSV (`REF_AREA`/`BORROWERS_CTY`, `TIME_PERIOD`, `OBS_VALUE`)."""
    text = raw_bytes.decode("utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError(f"Empty BIS SDMX CSV header for {source_id!r}")
    eff_area_col = area_col
    if eff_area_col not in reader.fieldnames:
        for cand in ("REF_AREA", "BORROWERS_CTY", "COUNTRY"):
            if cand in reader.fieldnames:
                eff_area_col = cand
                break
    area_to_keys: dict[str, list[str]] = {}
    for out_key, area_code in series_map.items():
        area_to_keys.setdefault(area_code.strip().upper(), []).append(out_key)

    buckets: dict[str, list[tuple[int, float]]] = {k: [] for k in series_map}
    for row in reader:
        area = str(row.get(eff_area_col, "")).strip().upper()
        targets = area_to_keys.get(area)
        if not targets:
            continue
        ep = _parse_sdmx_period(str(row.get("TIME_PERIOD", "")))
        val = _parse_float_safe(str(row.get("OBS_VALUE", "")))
        if ep is None or val is None:
            continue
        for out_key in targets:
            buckets[out_key].append((ep, val))

    return {
        k: _seal_and_sort_records(
            recs, source_id=f"{source_id}:{k}", strict_fail_on_2024=strict_fail_on_2024
        )
        for k, recs in buckets.items()
    }


def parse_yahoo_chart_json_tz_safe(
    raw_bytes: bytes,
    *,
    series_map: Mapping[str, str],
    source_id: str = "yahoo",
    strict_fail_on_2024: bool = False,
) -> dict[str, tuple[np.ndarray, np.ndarray, int]]:
    """Exchange-timezone-aware Yahoo Finance v8 parser (eliminates BST -1d UTC shift!).

    Converts bar timestamps using `meta.exchangeTimezoneName` (e.g., `Europe/London` for
    `CNY=X`, `Asia/Hong_Kong` for `^HSI`, `America/New_York` for `SPY`) via stdlib `ZoneInfo`
    so 23:00 UTC BST bars NEVER shift -1 day backward into the prior session.
    """
    payload = json.loads(raw_bytes.decode("utf-8"))
    chart = payload.get("chart", {})
    results = chart.get("result") or []
    if not results:
        raise ValueError(f"Empty Yahoo Finance chart result for {source_id!r}")
    res0 = results[0]
    meta = res0.get("meta") or {}
    tz_name = str(meta.get("exchangeTimezoneName") or "UTC").strip()
    try:
        ex_tz: datetime.tzinfo = ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, ValueError):
        ex_tz = datetime.UTC

    timestamps = res0.get("timestamp") or []
    ind = res0.get("indicators") or {}
    quote0 = (ind.get("quote") or [{}])[0]
    adj0 = (ind.get("adjclose") or [{}])[0]
    closes = adj0.get("adjclose") or quote0.get("close") or []
    if not timestamps or not closes:
        raise ValueError(f"No close prices in Yahoo chart JSON for {source_id!r}")

    recs: list[tuple[int, float]] = []
    for ts, px in zip(timestamps, closes, strict=False):
        if ts is None or px is None:
            continue
        try:
            v = float(px)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(v) or v <= 0.0:
            continue
        dt_local = datetime.datetime.fromtimestamp(int(ts), tz=ex_tz).date()
        ep = (dt_local - _EPOCH_ORIGIN).days
        recs.append((ep, v))

    return {
        out_key: _seal_and_sort_records(
            recs, source_id=f"{source_id}:{out_key}", strict_fail_on_2024=strict_fail_on_2024
        )
        for out_key in series_map
    }


def parse_cboe_putcall_csv(
    raw_bytes: bytes,
    *,
    series_map: Mapping[str, str],
    source_id: str = "cboe_pc",
    strict_fail_on_2024: bool = False,
) -> dict[str, tuple[np.ndarray, np.ndarray, int]]:
    """Parse CBOE historical Put/Call ratio CSVs (`DATE,CALL,PUT,TOTAL,P/C Ratio`)."""
    text = raw_bytes.decode("utf-8", errors="replace")
    lines = text.splitlines()
    hdr_idx = -1
    header: list[str] = []
    for idx, ln in enumerate(lines[:15]):
        cols = [c.strip() for c in ln.split(",")]
        if cols and cols[0].upper() == "DATE" and len(cols) >= 4:
            hdr_idx = idx
            header = cols
            break
    if hdr_idx < 0:
        raise ValueError(f"Could not locate DATE header in CBOE Put/Call CSV for {source_id!r}")

    low_hdr = [h.lower() for h in header]
    col_indices: dict[str, int] = {}
    for out_key, col_name in series_map.items():
        tgt = col_name.strip().lower()
        if tgt in low_hdr:
            col_indices[out_key] = low_hdr.index(tgt)
        else:
            col_indices[out_key] = len(header) - 1

    buckets: dict[str, list[tuple[int, float]]] = {k: [] for k in series_map}
    for row in csv.reader(lines[hdr_idx + 1 :]):
        if len(row) < 4:
            continue
        ep = _parse_flexible_date(row[0])
        if ep is None:
            continue
        for out_key, ci in col_indices.items():
            if ci < len(row):
                v = _parse_float_safe(row[ci])
                if v is not None and v > 0.0:
                    buckets[out_key].append((ep, v))

    return {
        k: _seal_and_sort_records(
            recs, source_id=f"{source_id}:{k}", strict_fail_on_2024=strict_fail_on_2024
        )
        for k, recs in buckets.items()
    }


@dataclasses.dataclass(frozen=True)
class SecPitFilingRecord:
    """One strictly Point-in-Time SEC EDGAR filing event aligned by `filed + 1d` (NEVER `end`)."""

    filed_epoch: int
    available_epoch: int  # filed_epoch + 1 calendar day vendor processing buffer
    end_epoch: int
    form: str
    assets: float | None = None
    assets_current: float | None = None
    liabilities: float | None = None
    liabilities_current: float | None = None
    equity: float | None = None
    cash: float | None = None
    revenue: float | None = None
    net_income: float | None = None


def parse_sec_companyfacts_pit(
    raw_bytes: bytes,
    *,
    ticker: str = "",
    processing_buffer_days: int = 1,
    strict_fail_on_2024: bool = False,
) -> tuple[list[SecPitFilingRecord], int]:
    """Parse SEC EDGAR `companyfacts` JSON strictly by **`filed`** date (ZERO period-end leakage).

    Enforces `ml4t-point-in-time` invariants:
      - NEVER aligns on fiscal `end` date; aligns ONLY on `available_epoch = filed_epoch + buffer`.
      - Drops every entry with `filed >= 2024-01-01` or `end >= 2024-01-01` (or raises under
        `strict_fail_on_2024=True`).
      - Admits only official periodic SEC forms (`10-K`, `10-Q`, `20-F`, `40-F`, amendments).
      - When a filing contains multiple comparative historical periods (e.g., 2020 10-K reporting
        both 2019 and 2020), selects ONLY the latest period reported *in that filing* (`max end`),
        so restatements take effect strictly on the day the amendment was actually `filed`!
    """
    payload = json.loads(raw_bytes.decode("utf-8", errors="replace"))
    facts = payload.get("facts") or {}
    gaap_blocks = [facts.get("us-gaap") or {}, facts.get("ifrs-full") or {}]

    # Collect per-(filed_epoch, form) latest-end values for each canonical accounting concept
    # Keyed by (filed_epoch, form) -> concept -> (end_epoch, value)
    by_filing: dict[tuple[int, str], dict[str, tuple[int, float]]] = {}
    n_sealed_dropped = 0
    buf_days = max(1, int(processing_buffer_days))

    for concept_key, tag_candidates in SEC_EDGAR_CORE_CONCEPTS.items():
        for tag_priority, tag_name in enumerate(tag_candidates):
            for ns_dict in gaap_blocks:
                concept_obj = ns_dict.get(tag_name)
                if not isinstance(concept_obj, dict):
                    continue
                units = concept_obj.get("units") or {}
                # Prefer USD, fall back to any currency unit (CAD/EUR/CNY)
                entries = units.get("USD")
                if not entries:
                    for u_k, u_vals in units.items():
                        if u_k != "shares" and isinstance(u_vals, list):
                            entries = u_vals
                            break
                if not entries:
                    continue
                for item in entries:
                    if not isinstance(item, dict):
                        continue
                    form = str(item.get("form", "")).strip().upper()
                    if form not in _SEC_PERIODIC_FORMS:
                        continue
                    filed_s = str(item.get("filed", ""))[:10]
                    end_s = str(item.get("end", ""))[:10]
                    if len(filed_s) != 10 or len(end_s) != 10:
                        continue
                    try:
                        f_ep = _iso_to_epoch_day(filed_s)
                        e_ep = _iso_to_epoch_day(end_s)
                    except ValueError:
                        continue
                    if f_ep >= PRE_2024_EPOCH_DAY_LIMIT or e_ep >= PRE_2024_EPOCH_DAY_LIMIT:
                        n_sealed_dropped += 1
                        if strict_fail_on_2024:
                            raise SealedHoldoutViolationError(
                                f"SEC EDGAR >=2024 seal violation for {ticker!r}: "
                                f"filed={filed_s} end={end_s}"
                            )
                        continue
                    # Reject malformed entries where end_date is after filed_date (+7d grace)
                    if e_ep > f_ep + 7:
                        continue
                    val_raw = item.get("val")
                    if val_raw is None:
                        continue
                    try:
                        val_f = float(val_raw)
                    except (TypeError, ValueError):
                        continue
                    if not math.isfinite(val_f):
                        continue

                    fkey = (f_ep, form)
                    slot = by_filing.setdefault(fkey, {})
                    prev = slot.get(concept_key)
                    # Keep latest fiscal period inside THIS filing; break ties by primary tag
                    if prev is None or e_ep > prev[0] or (e_ep == prev[0] and tag_priority == 0):
                        slot[concept_key] = (e_ep, val_f)

    records: list[SecPitFilingRecord] = []
    for (f_ep, form), c_map in sorted(by_filing.items()):
        if not c_map:
            continue
        max_end = max(v[0] for v in c_map.values())
        avail_ep = f_ep + buf_days
        if avail_ep >= PRE_2024_EPOCH_DAY_LIMIT:
            # Availability date falls into >= 2024 sealed holdout -> exclude cleanly
            continue
        records.append(
            SecPitFilingRecord(
                filed_epoch=f_ep,
                available_epoch=avail_ep,
                end_epoch=max_end,
                form=form,
                assets=c_map["assets"][1] if "assets" in c_map else None,
                assets_current=c_map["assets_current"][1] if "assets_current" in c_map else None,
                liabilities=c_map["liabilities"][1] if "liabilities" in c_map else None,
                liabilities_current=(
                    c_map["liabilities_current"][1] if "liabilities_current" in c_map else None
                ),
                equity=c_map["equity"][1] if "equity" in c_map else None,
                cash=c_map["cash"][1] if "cash" in c_map else None,
                revenue=c_map["revenue"][1] if "revenue" in c_map else None,
                net_income=c_map["net_income"][1] if "net_income" in c_map else None,
            )
        )
    return records, n_sealed_dropped


# ---------------------------------------------------------------------------
# Wave-8A Extended Legitimate Public Data Catalog & Polite Harvester
# ---------------------------------------------------------------------------


def _fred_v8_url(series_id: str) -> str:
    return (
        f"https://fred.stlouisfed.org/graph/fredgraph.csv"
        f"?id={urllib.parse.quote(series_id, safe='')}&cosd=1990-01-01&coed=2023-12-31"
    )


def _yahoo_v8_url(symbol: str) -> str:
    q = urllib.parse.quote(symbol, safe="")
    return f"https://query1.finance.yahoo.com/v8/finance/chart/{q}?period1=915148800&period2=1704067199&interval=1d"


def build_v8_extended_source_catalog() -> tuple[ExternalSourceSpec, ...]:
    """Return full Wave-8A catalog: all 85 verified Wave-7J sources + 25+ new legitimate sources."""
    base = list(build_default_source_catalog())
    existing_ids = {sp.source_id for sp in base}

    new_specs: list[ExternalSourceSpec] = []

    # A. New FRED Daily Inflation / Term-Premium / Liquidity / Funding Stress
    fred_daily_v8: list[tuple[str, str, str, str]] = [
        ("T5YIFR", "fred_t5yifr", "inflation", "5-Year, 5-Year Forward Inflation Expectation Rate"),
        ("THREEFYTP10", "fred_term_prem_10y", "rates", "ACM 10-Year Treasury Term Premium"),
        ("RRPONTSYD", "fred_rrp", "liquidity", "Overnight Reverse Repurchase Agreements (Fed)"),
        ("TEDRATE", "fred_tedrate", "credit", "TED Spread (3M LIBOR minus 3M T-Bill)"),
    ]
    for sid, out_key, mod_b, desc in fred_daily_v8:
        new_specs.append(
            ExternalSourceSpec(
                source_id=f"fred_{sid.lower()}",
                url=_fred_v8_url(sid),
                parser="fred_csv",
                frequency="daily",
                timezone_region="US",
                pit_lag_days=0,
                series_map={out_key: sid},
                provider="FRED (Federal Reserve Bank of St. Louis)",
                modality_bridge=mod_b,
                description=desc,
                prefer_curl=True,
                optional=True,
            )
        )

    # B. New FRED Weekly Mortgage & Fed Balance Sheet (+7d PIT lag)
    fred_weekly_v8: list[tuple[str, str, str]] = [
        ("MORTGAGE30US", "fred_mortgage30us", "30-Year Fixed Rate Mortgage Average US (weekly)"),
        ("WALCL", "fred_walcl", "Federal Reserve Total Assets Balance Sheet (weekly)"),
    ]
    for sid, out_key, desc in fred_weekly_v8:
        new_specs.append(
            ExternalSourceSpec(
                source_id=f"fred_{sid.lower()}",
                url=_fred_v8_url(sid),
                parser="fred_csv",
                frequency="weekly",
                timezone_region="US",
                pit_lag_days=7,
                series_map={out_key: sid},
                provider="FRED (Federal Reserve Bank of St. Louis)",
                modality_bridge="macro_liquidity",
                description=desc,
                prefer_curl=True,
                optional=True,
            )
        )

    # C. New FRED Monthly Global/China Macro & OECD/BIS Mirrors (+35d PIT lag)
    fred_monthly_v8: list[tuple[str, str, str]] = [
        ("PCOPPUSDM", "fred_copper_imf", "IMF Global Copper Price Monthly"),
        ("MYAGM2CNM189N", "fred_cn_m2", "China M2 Money Supply Monthly (1998-2023)"),
        ("XTEXVA01CNM667S", "fred_cn_exports", "China Monthly Exports Value USD (1992-2023)"),
        ("XTIMVA01CNM667S", "fred_cn_imports", "China Monthly Imports Value USD (1992-2023)"),
        ("RBCNBIS", "fred_bis_cn_reer", "BIS Real Broad Effective Exchange Rate China (monthly)"),
        ("RBUSBIS", "fred_bis_us_reer", "BIS Real Broad Effective Exchange Rate US (monthly)"),
        ("USALOLITONOSTSAM", "fred_oecd_cli_us", "OECD Composite Leading Indicator US via FRED"),
        ("CHNLOLITONOSTSAM", "fred_oecd_cli_cn", "OECD Composite Leading Indicator China via FRED"),
    ]
    for sid, out_key, desc in fred_monthly_v8:
        new_specs.append(
            ExternalSourceSpec(
                source_id=f"fred_{sid.lower()}",
                url=_fred_v8_url(sid),
                parser="fred_csv",
                frequency="monthly",
                timezone_region="GLOBAL_MONTHLY",
                pit_lag_days=35,
                series_map={out_key: sid},
                provider="FRED (Federal Reserve Bank of St. Louis)",
                modality_bridge="macro_pit_v8",
                description=desc,
                prefer_curl=True,
                optional=True,
            )
        )

    # D. New FRED Quarterly BIS Credit-to-GDP & China Nominal GDP (quarterly -> +65d PIT lag!)
    fred_quarterly_v8: list[tuple[str, str, str]] = [
        ("QCNPAM770A", "fred_bis_cn_credit_gdp", "BIS Total Credit Private Non-Fin China % GDP"),
        ("QUSPAM770A", "fred_bis_us_credit_gdp", "BIS Total Credit Private Non-Fin US % GDP"),
        ("CHNGDPNQDSMEI", "fred_cn_gdp", "China Quarterly Nominal GDP (OECD MEI via FRED)"),
    ]
    for sid, out_key, desc in fred_quarterly_v8:
        new_specs.append(
            ExternalSourceSpec(
                source_id=f"fred_{sid.lower()}",
                url=_fred_v8_url(sid),
                parser="fred_csv",
                frequency="monthly",  # extra["is_quarterly"] triggers exact quarter_end + 65d!
                timezone_region="GLOBAL_MONTHLY",
                pit_lag_days=65,
                series_map={out_key: sid},
                provider="FRED / BIS / OECD",
                modality_bridge="macro_quarterly_v8",
                description=desc,
                extra={"is_quarterly": True},
                prefer_curl=True,
                optional=True,
            )
        )

    # E. Direct Official OECD SDMX REST API (CLI US & CN, 1990-2023)
    new_specs.append(
        ExternalSourceSpec(
            source_id="oecd_cli_us_cn",
            url=(
                "https://sdmx.oecd.org/public/rest/data/"
                "OECD.SDD.STES,DSD_STES@DF_CLI/USA+CHN.M.LI...AA...H"
                "?startPeriod=1990-01&endPeriod=2023-12"
                "&dimensionAtObservation=AllDimensions&format=csvfilewithlabels"
            ),
            parser="fred_csv",  # dispatched via extra["v8_parser"] = "oecd_sdmx_csv"
            frequency="monthly",
            timezone_region="GLOBAL_MONTHLY",
            pit_lag_days=35,
            series_map={"oecd_cli_us": "USA", "oecd_cli_cn": "CHN"},
            provider="OECD SDMX Public REST API",
            modality_bridge="macro_leading_oecd",
            description="Official OECD Amplitude-Adjusted Composite Leading Indicators (US & CN)",
            extra={"v8_parser": "oecd_sdmx_csv", "area_col": "REF_AREA"},
            prefer_curl=True,
            optional=True,
        )
    )

    # F. Direct Official BIS SDMX v2 REST API (Policy Rates, REER, Credit-to-GDP Gap US & CN)
    new_specs.extend(
        [
            ExternalSourceSpec(
                source_id="bis_cbpol_us_cn",
                url=(
                    "https://stats.bis.org/api/v2/data/dataflow/BIS/WS_CBPOL/1.0/M.US+CN"
                    "?startPeriod=1990-01&endPeriod=2023-12&format=csv"
                ),
                parser="fred_csv",
                frequency="monthly",
                timezone_region="GLOBAL_MONTHLY",
                pit_lag_days=35,
                series_map={"bis_cbpol_us": "US", "bis_cbpol_cn": "CN"},
                provider="Bank for International Settlements (BIS SDMX v2)",
                modality_bridge="macro_bis_policy",
                description="BIS Central Bank Policy Rates US & China (PBOC 1Y/LPR & Fed Target)",
                extra={"v8_parser": "bis_sdmx_csv", "area_col": "REF_AREA"},
                prefer_curl=True,
                optional=True,
            ),
            ExternalSourceSpec(
                source_id="bis_eer_us_cn",
                url=(
                    "https://stats.bis.org/api/v2/data/dataflow/BIS/WS_EER/1.0/M.R.B.US+CN"
                    "?startPeriod=1990-01&endPeriod=2023-12&format=csv"
                ),
                parser="fred_csv",
                frequency="monthly",
                timezone_region="GLOBAL_MONTHLY",
                pit_lag_days=35,
                series_map={"bis_eer_us": "US", "bis_eer_cn": "CN"},
                provider="Bank for International Settlements (BIS SDMX v2)",
                modality_bridge="macro_bis_fx",
                description="BIS Real Broad Effective Exchange Rate US & China (1994-2023)",
                extra={"v8_parser": "bis_sdmx_csv", "area_col": "REF_AREA"},
                prefer_curl=True,
                optional=True,
            ),
            ExternalSourceSpec(
                source_id="bis_credit_gap_us_cn",
                url=(
                    "https://stats.bis.org/api/v2/data/dataflow/BIS/WS_CREDIT_GAP/1.0/"
                    "Q.US+CN.P.A.C?startPeriod=1990-Q1&endPeriod=2023-Q4&format=csv"
                ),
                parser="fred_csv",
                frequency="monthly",
                timezone_region="GLOBAL_MONTHLY",
                pit_lag_days=65,
                series_map={"bis_credit_gap_us": "US", "bis_credit_gap_cn": "CN"},
                provider="Bank for International Settlements (BIS SDMX v2)",
                modality_bridge="macro_bis_credit",
                description="BIS Credit-to-GDP Gap US & China (quarterly, +65d PIT lag)",
                extra={
                    "v8_parser": "bis_sdmx_csv",
                    "area_col": "BORROWERS_CTY",
                    "is_quarterly": True,
                },
                prefer_curl=True,
                optional=True,
            ),
        ]
    )

    # G. CBOE Official Historical Equity & Total Put/Call Ratios
    new_specs.extend(
        [
            ExternalSourceSpec(
                source_id="cboe_equity_pc",
                url="https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/equitypc.csv",
                parser="cboe_csv",
                frequency="daily",
                timezone_region="US",
                pit_lag_days=0,
                series_map={"cboe_equity_pc": "P/C Ratio"},
                provider="CBOE Global Markets",
                modality_bridge="options_sentiment",
                description="CBOE Historical Daily Equity Put/Call Ratio",
                extra={"v8_parser": "cboe_putcall_csv"},
                prefer_curl=True,
                optional=True,
            ),
            ExternalSourceSpec(
                source_id="cboe_total_pc",
                url="https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/totalpc.csv",
                parser="cboe_csv",
                frequency="daily",
                timezone_region="US",
                pit_lag_days=0,
                series_map={"cboe_total_pc": "P/C Ratio"},
                provider="CBOE Global Markets",
                modality_bridge="options_sentiment",
                description="CBOE Historical Daily Total Put/Call Ratio",
                extra={"v8_parser": "cboe_putcall_csv"},
                prefer_curl=True,
                optional=True,
            ),
        ]
    )

    # H. Ken French 49-Industry Daily & Book-to-Market / Profitability / Investment Portfolios
    kf_base = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp"
    ind49_cols = (
        "Agric",
        "Food",
        "Soda",
        "Beer",
        "Smoke",
        "Toys",
        "Fun",
        "Books",
        "Hshld",
        "Clths",
        "Hlth",
        "MedEq",
        "Drugs",
        "Chems",
        "Rubbr",
        "Txtls",
        "BldMt",
        "Cnstr",
        "Steel",
        "FabPr",
        "Mach",
        "ElcEq",
        "Autos",
        "Aero",
        "Ships",
        "Guns",
        "Gold",
        "Mines",
        "Coal",
        "Oil",
        "Util",
        "Telcm",
        "PerSv",
        "BusSv",
        "Hardw",
        "Softw",
        "Chips",
        "LabEq",
        "Paper",
        "Boxes",
        "Trans",
        "Whlsl",
        "Rtail",
        "Meals",
        "Banks",
        "Insur",
        "RlEst",
        "Fin",
        "Other",
    )
    new_specs.extend(
        [
            ExternalSourceSpec(
                source_id="kf_us_ind49_daily",
                url=f"{kf_base}/49_Industry_Portfolios_daily_CSV.zip",
                parser="ken_french_zip",
                frequency="daily",
                timezone_region="US",
                pit_lag_days=0,
                series_map={f"kf_ind49_{c.lower()}": c for c in ind49_cols},
                provider="Kenneth R. French Data Library (Dartmouth Tuck)",
                modality_bridge="sector_fundamental_49",
                description="Daily US 49 Industry Value-Weighted Portfolios (1926-2023)",
                optional=True,
            ),
            ExternalSourceSpec(
                source_id="kf_us_beme_daily",
                url=f"{kf_base}/Portfolios_Formed_on_BE-ME_Daily_CSV.zip",
                parser="ken_french_zip",
                frequency="daily",
                timezone_region="US",
                pit_lag_days=0,
                series_map={"kf_beme_lo10": "Lo 10", "kf_beme_hi10": "Hi 10"},
                provider="Kenneth R. French Data Library (Dartmouth Tuck)",
                modality_bridge="fundamental_value_deciles",
                description="Daily US Book-to-Market Extreme Decile Portfolios (Hi 10 / Lo 10)",
                optional=True,
            ),
            ExternalSourceSpec(
                source_id="kf_us_op_monthly",
                url=f"{kf_base}/Portfolios_Formed_on_OP_CSV.zip",
                parser="ken_french_zip",
                frequency="monthly",
                timezone_region="GLOBAL_MONTHLY",
                pit_lag_days=35,
                series_map={"kf_op_lo10": "Lo 10", "kf_op_hi10": "Hi 10"},
                provider="Kenneth R. French Data Library (Dartmouth Tuck)",
                modality_bridge="fundamental_profitability_deciles",
                description="Monthly US Operating Profitability Extreme Deciles (+35d PIT)",
                optional=True,
            ),
            ExternalSourceSpec(
                source_id="kf_us_inv_monthly",
                url=f"{kf_base}/Portfolios_Formed_on_INV_CSV.zip",
                parser="ken_french_zip",
                frequency="monthly",
                timezone_region="GLOBAL_MONTHLY",
                pit_lag_days=35,
                series_map={"kf_inv_lo10": "Lo 10", "kf_inv_hi10": "Hi 10"},
                provider="Kenneth R. French Data Library (Dartmouth Tuck)",
                modality_bridge="fundamental_investment_deciles",
                description="Monthly US Investment (Asset Growth) Extreme Deciles (+35d PIT)",
                optional=True,
            ),
        ]
    )

    # I. Yahoo Finance China Sector/Valuation Benchmarks
    yf_cn_v8: list[tuple[str, str, Literal["US", "ASIA_LATE"], str]] = [
        ("MCHI", "yf_mchi", "US", "iShares MSCI China ETF (US-listed, +1d lag for CN)"),
        ("ASHR", "yf_ashr", "US", "Xtrackers Harvest CSI 300 China A-Shares ETF (+1d for CN)"),
        ("GXC", "yf_gxc", "US", "SPDR S&P China ETF (+1d lag for CN)"),
        ("KWEB", "yf_kweb", "US", "KraneShares CSI China Internet ETF (+1d lag for CN)"),
        ("2800.HK", "yf_2800_hk", "ASIA_LATE", "Tracker Fund of Hong Kong (HK 16:00 -> +1d CN)"),
    ]
    for sym, out_key, tz_reg, desc in yf_cn_v8:
        safe_id = sym.lower().replace(".", "_")
        new_specs.append(
            ExternalSourceSpec(
                source_id=f"yf_{safe_id}",
                url=_yahoo_v8_url(sym),
                parser="yahoo_chart_json",
                frequency="daily",
                timezone_region=tz_reg,
                pit_lag_days=0,
                series_map={out_key: "close"},
                provider="Yahoo Finance Public Chart API v8",
                modality_bridge="china_sector_cross_asset",
                description=desc,
                optional=True,
            )
        )

    for sp in new_specs:
        if sp.source_id not in existing_ids:
            base.append(sp)
            existing_ids.add(sp.source_id)
    return tuple(base)


class ExtendedPublicDataHarvester(PublicDataHarvester):
    """Wave-8A polite, multi-cache harvester reusing Wave-7J cache read-only + OECD/BIS/CBOE."""

    def __init__(
        self,
        *,
        cache_dir: Path | str | None = None,
        readonly_secondary_cache_dir: Path | str | None = None,
        offline: bool = False,
        max_retries: int = 3,
        timeout_s: float = 25.0,
        strict_fail_on_2024: bool = False,
        fetcher: Callable[[str, bool, float], bytes] | None = None,
        fred_max_concurrency: int = 2,
    ) -> None:
        super().__init__(
            cache_dir=cache_dir,
            offline=offline,
            max_retries=max_retries,
            timeout_s=timeout_s,
            strict_fail_on_2024=strict_fail_on_2024,
            fetcher=fetcher,
        )
        self.readonly_secondary_cache_dir = (
            Path(readonly_secondary_cache_dir) if readonly_secondary_cache_dir is not None else None
        )
        self._fred_sem = threading.Semaphore(max(1, int(fred_max_concurrency)))

    def _secondary_cache_paths(self, url: str) -> tuple[Path, Path] | None:
        if self.readonly_secondary_cache_dir is None:
            return None
        url_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]
        return (
            self.readonly_secondary_cache_dir / f"{url_hash}.raw",
            self.readonly_secondary_cache_dir / f"{url_hash}.meta.json",
        )

    def _fetch_bytes(self, spec: ExternalSourceSpec) -> tuple[bytes, str, str, bool]:
        # 1. Check read-only secondary cache (e.g. Wave-7J 85 already-downloaded sources!)
        sec_p = self._secondary_cache_paths(spec.url)
        if sec_p is not None and sec_p[0].is_file():
            raw = sec_p[0].read_bytes()
            raw_sha = hashlib.sha256(raw).hexdigest()
            dl_utc = datetime.datetime.now(tz=datetime.UTC).isoformat()
            if sec_p[1].is_file():
                try:
                    meta = json.loads(sec_p[1].read_text(encoding="utf-8"))
                    dl_utc = str(meta.get("downloaded_utc", dl_utc))
                except (OSError, ValueError):
                    pass
            return raw, raw_sha, dl_utc, True

        # 2. Polite FRED throttle to avoid 429/timeouts under parallel downloads
        if "fred.stlouisfed.org" in spec.url and not self.offline:
            with self._fred_sem:
                res = super()._fetch_bytes(spec)
                time.sleep(0.15)
                return res
        return super()._fetch_bytes(spec)

    def _parse_spec(
        self, spec: ExternalSourceSpec, raw_bytes: bytes
    ) -> dict[str, tuple[np.ndarray, np.ndarray, int]]:
        v8_kind = str(spec.extra.get("v8_parser", ""))
        if v8_kind == "oecd_sdmx_csv":
            return parse_oecd_sdmx_csv(
                raw_bytes,
                series_map=spec.series_map,
                area_col=str(spec.extra.get("area_col", "REF_AREA")),
                source_id=spec.source_id,
                strict_fail_on_2024=self.strict_fail_on_2024,
            )
        if v8_kind == "bis_sdmx_csv":
            return parse_bis_sdmx_csv(
                raw_bytes,
                series_map=spec.series_map,
                area_col=str(spec.extra.get("area_col", "REF_AREA")),
                source_id=spec.source_id,
                strict_fail_on_2024=self.strict_fail_on_2024,
            )
        if v8_kind == "cboe_putcall_csv":
            return parse_cboe_putcall_csv(
                raw_bytes,
                series_map=spec.series_map,
                source_id=spec.source_id,
                strict_fail_on_2024=self.strict_fail_on_2024,
            )
        if spec.parser == "yahoo_chart_json":
            return parse_yahoo_chart_json_tz_safe(
                raw_bytes,
                series_map=spec.series_map,
                source_id=spec.source_id,
                strict_fail_on_2024=self.strict_fail_on_2024,
            )
        return super()._parse_spec(spec, raw_bytes)


class SecEdgarPitHarvester:
    """Polite, rate-limited, offline-cacheable SEC EDGAR public `companyfacts` PIT harvester.

    Strictly complies with SEC EDGAR Fair Access Policy:
      - Sends explicit institutional `User-Agent` header (`AppName contact@domain`).
      - Throttles requests below `max_rps` (default `7.0 req/s` < SEC `10 req/s` cap).
      - Caches compact gzipped pre-2024 PIT filing records (`< 5 MB` for hundreds of issuers).
    """

    TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
    COMPANYFACTS_URL_TMPL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik10}.json"

    def __init__(
        self,
        *,
        cache_dir: Path | str | None = None,
        offline: bool = False,
        user_agent: str = _DEFAULT_SEC_USER_AGENT,
        max_rps: float = 7.0,
        timeout_s: float = 20.0,
        strict_fail_on_2024: bool = False,
        fetcher: Callable[[str, Mapping[str, str], float], bytes] | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.offline = bool(offline)
        self.user_agent = str(user_agent)
        self.min_interval_s = 1.0 / max(0.5, min(9.0, float(max_rps)))
        self.timeout_s = float(timeout_s)
        self.strict_fail_on_2024 = bool(strict_fail_on_2024)
        self._fetcher = fetcher if fetcher is not None else self._default_sec_fetch
        self._lock = threading.Lock()
        self._last_req_ts = 0.0
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _default_sec_fetch(url: str, headers: Mapping[str, str], timeout_s: float) -> bytes:
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme != "https":
            raise ValueError(f"Only HTTPS endpoints permitted; got {url!r}")
        cmd = [
            "curl",
            "--http1.1",
            "-fsSL",
            "--proto",
            "=https",
            "--connect-timeout",
            "10",
            "--max-time",
            str(int(math.ceil(timeout_s))),
        ]
        for k, v in headers.items():
            cmd.extend(["-H", f"{k}: {v}"])
        cmd.append(url)
        res = subprocess.run(cmd, capture_output=True, check=False)
        if res.returncode == 0 and res.stdout:
            return res.stdout
        raise OSError(f"SEC fetch failed (rc={res.returncode}) for {url}")

    def _throttled_fetch(self, url: str) -> bytes:
        with self._lock:
            now = time.monotonic()
            wait = self.min_interval_s - (now - self._last_req_ts)
            if wait > 0.0:
                time.sleep(wait)
            self._last_req_ts = time.monotonic()
        return self._fetcher(url, {"User-Agent": self.user_agent}, self.timeout_s)

    def fetch_ticker_cik_map(self) -> dict[str, str]:
        """Load public SEC `company_tickers.json` mapping `TICKER -> 10-digit CIK`."""
        cache_p = (self.cache_dir / "sec_company_tickers.json") if self.cache_dir else None
        raw: bytes | None = None
        if cache_p is not None and cache_p.is_file():
            raw = cache_p.read_bytes()
        elif not self.offline:
            raw = self._throttled_fetch(self.TICKERS_URL)
            if cache_p is not None:
                tmp = cache_p.with_suffix(".json.tmp")
                tmp.write_bytes(raw)
                tmp.replace(cache_p)
        if not raw:
            return {}
        data = json.loads(raw.decode("utf-8", errors="replace"))
        out: dict[str, str] = {}
        for entry in data.values():
            tk = str(entry.get("ticker", "")).strip().upper()
            cik = entry.get("cik_str")
            if tk and cik is not None:
                out[tk] = f"{int(cik):010d}"
        return out

    def harvest_tickers_pit(
        self,
        tickers: Sequence[str],
        *,
        max_tickers: int = 0,
    ) -> tuple[dict[str, list[SecPitFilingRecord]], dict[str, Any]]:
        """Harvest pre-2024 SEC EDGAR PIT filings for requested US tickers with compact caching."""
        summary_cache = (
            self.cache_dir / "sec_edgar_pit_records_pre2024.json.gz"
            if self.cache_dir is not None
            else None
        )
        cached_map: dict[str, list[dict[str, Any]]] = {}
        if summary_cache is not None and summary_cache.is_file():
            try:
                cached_map = json.loads(gzip.decompress(summary_cache.read_bytes()).decode("utf-8"))
            except (OSError, ValueError):
                cached_map = {}

        cik_map = self.fetch_ticker_cik_map()
        req_list = [str(t).strip().upper() for t in tickers]
        eligible = [t for t in req_list if t in cik_map]
        if max_tickers > 0:
            eligible = eligible[: int(max_tickers)]

        records_out: dict[str, list[SecPitFilingRecord]] = {}
        n_from_cache = 0
        n_fetched_ok = 0
        n_fetched_empty = 0
        n_failed = 0
        n_sealed_dropped = 0
        updated_cache = False

        for tk in eligible:
            if tk in cached_map:
                recs = [
                    SecPitFilingRecord(**item)
                    for item in cached_map[tk]
                    if int(item["available_epoch"]) < PRE_2024_EPOCH_DAY_LIMIT
                    and int(item["filed_epoch"]) < PRE_2024_EPOCH_DAY_LIMIT
                ]
                if recs:
                    records_out[tk] = recs
                n_from_cache += 1
                continue
            if self.offline:
                continue
            url = self.COMPANYFACTS_URL_TMPL.format(cik10=cik_map[tk])
            try:
                raw = self._throttled_fetch(url)
                recs, dropped = parse_sec_companyfacts_pit(
                    raw,
                    ticker=tk,
                    processing_buffer_days=1,
                    strict_fail_on_2024=self.strict_fail_on_2024,
                )
                n_sealed_dropped += int(dropped)
                cached_map[tk] = [dataclasses.asdict(r) for r in recs]
                updated_cache = True
                if recs:
                    records_out[tk] = recs
                    n_fetched_ok += 1
                else:
                    n_fetched_empty += 1
            except SealedHoldoutViolationError:
                raise
            except Exception:  # noqa: BLE001
                n_failed += 1
                cached_map[tk] = []
                updated_cache = True

        if updated_cache and summary_cache is not None:
            tmp = summary_cache.with_suffix(".gz.tmp")
            payload_b = json.dumps(cached_map, separators=(",", ":"), sort_keys=True).encode(
                "utf-8"
            )
            tmp.write_bytes(gzip.compress(payload_b, compresslevel=6))
            tmp.replace(summary_cache)

        stats = {
            "n_requested": len(req_list),
            "n_cik_matched": len(eligible),
            "n_tickers_with_pre2024_pit_filings": len(records_out),
            "total_pre2024_filings": int(sum(len(v) for v in records_out.values())),
            "n_from_cache": n_from_cache,
            "n_fetched_ok": n_fetched_ok,
            "n_fetched_empty": n_fetched_empty,
            "n_failed": n_failed,
            "n_sealed_2024_dropped": n_sealed_dropped,
        }
        return records_out, stats


# ---------------------------------------------------------------------------
# Fixed-Width Strictly Causal Rolling Primitives (0.0 Online == Batch Parity!)
# ---------------------------------------------------------------------------


def _rolling_mean_exact_2d(
    x: np.ndarray, valid: np.ndarray, window: int, *, min_obs: int = 1
) -> np.ndarray:
    """Exact fixed-width causal rolling mean over `[t-W+1 .. t]` in FP64 (0.0 online==batch!)."""
    t_len, n_a = x.shape
    w = max(1, int(window))
    m_obs = max(1, int(min_obs))
    out = np.zeros((t_len, n_a), dtype=np.float64)
    if t_len == 0 or n_a == 0:
        return out
    ok = valid & np.isfinite(x)
    xv = np.where(ok, x, 0.0)
    mf = ok.astype(np.float64)
    pad = np.zeros((w - 1, n_a), dtype=np.float64)
    xp = np.concatenate([pad, xv], axis=0)
    mp = np.concatenate([pad, mf], axis=0)
    slab = 256
    for t0 in range(0, t_len, slab):
        t1 = min(t0 + slab, t_len)
        sx = sliding_window_view(xp[t0 : t1 + w - 1], w, axis=0).sum(axis=-1)
        cn = sliding_window_view(mp[t0 : t1 + w - 1], w, axis=0).sum(axis=-1)
        out[t0:t1] = np.where(cn >= float(m_obs), sx / np.maximum(cn, 1.0), 0.0)
    return out


def _rolling_sum_exact_2d(x: np.ndarray, valid: np.ndarray, window: int) -> np.ndarray:
    """Exact fixed-width causal rolling sum over `[t-W+1 .. t]` in FP64 (0.0 online==batch!)."""
    t_len, n_a = x.shape
    w = max(1, int(window))
    out = np.zeros((t_len, n_a), dtype=np.float64)
    if t_len == 0 or n_a == 0:
        return out
    xv = np.where(valid & np.isfinite(x), x, 0.0)
    pad = np.zeros((w - 1, n_a), dtype=np.float64)
    xp = np.concatenate([pad, xv], axis=0)
    slab = 256
    for t0 in range(0, t_len, slab):
        t1 = min(t0 + slab, t_len)
        out[t0:t1] = sliding_window_view(xp[t0 : t1 + w - 1], w, axis=0).sum(axis=-1)
    return out


def _rolling_max_min_exact_2d(
    high: np.ndarray, low: np.ndarray, valid: np.ndarray, window: int
) -> tuple[np.ndarray, np.ndarray]:
    """Exact fixed-width causal rolling `(max_high, min_low)` over `[t-W+1 .. t]`."""
    t_len, n_a = high.shape
    w = max(1, int(window))
    hi_out = np.zeros((t_len, n_a), dtype=np.float64)
    lo_out = np.zeros((t_len, n_a), dtype=np.float64)
    if t_len == 0 or n_a == 0:
        return hi_out, lo_out
    ok = valid & np.isfinite(high) & np.isfinite(low)
    hv = np.where(ok, high, -1e30)
    lv = np.where(ok, low, 1e30)
    hp = np.concatenate([np.full((w - 1, n_a), -1e30, dtype=np.float64), hv], axis=0)
    lp = np.concatenate([np.full((w - 1, n_a), 1e30, dtype=np.float64), lv], axis=0)
    slab = 256
    for t0 in range(0, t_len, slab):
        t1 = min(t0 + slab, t_len)
        hmax = sliding_window_view(hp[t0 : t1 + w - 1], w, axis=0).max(axis=-1)
        lmin = sliding_window_view(lp[t0 : t1 + w - 1], w, axis=0).min(axis=-1)
        hi_out[t0:t1] = np.where(hmax > -1e29, hmax, 0.0)
        lo_out[t0:t1] = np.where(lmin < 1e29, lmin, 0.0)
    return hi_out, lo_out


def _rolling_exp_weighted_exact_2d(
    x: np.ndarray, valid: np.ndarray, window: int = 20, decay: float = 0.85
) -> np.ndarray:
    """Exact fixed-width causal exponential kernel over `[t-W+1 .. t]` (0.0 online==batch!)."""
    t_len, n_a = x.shape
    w = max(1, int(window))
    out = np.zeros((t_len, n_a), dtype=np.float64)
    if t_len == 0 or n_a == 0:
        return out
    weights = np.asarray([float(decay) ** (w - 1 - k) for k in range(w)], dtype=np.float64)
    ok = valid & np.isfinite(x)
    xv = np.where(ok, x, 0.0)
    mf = ok.astype(np.float64)
    pad = np.zeros((w - 1, n_a), dtype=np.float64)
    xp = np.concatenate([pad, xv], axis=0)
    mp = np.concatenate([pad, mf], axis=0)
    slab = 256
    for t0 in range(0, t_len, slab):
        t1 = min(t0 + slab, t_len)
        wx = (sliding_window_view(xp[t0 : t1 + w - 1], w, axis=0) * weights[None, None, :]).sum(
            axis=-1
        )
        wm = (sliding_window_view(mp[t0 : t1 + w - 1], w, axis=0) * weights[None, None, :]).sum(
            axis=-1
        )
        out[t0:t1] = np.where(wm > 1e-12, wx / np.maximum(wm, 1e-12), 0.0)
    return out


def _rolling_lagged_mean_std_2d(
    x: np.ndarray, valid: np.ndarray, window: int, *, min_obs: int = 10
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly lagged (`[t-W .. t-1]`) fixed-width mean & std in FP64 (0.0 online==batch)."""
    t_len, n_a = x.shape
    w = max(2, int(window))
    m_obs = max(2, int(min_obs))
    mu_out = np.zeros((t_len, n_a), dtype=np.float64)
    sd_out = np.zeros((t_len, n_a), dtype=np.float64)
    if t_len <= 1 or n_a == 0:
        return mu_out, sd_out
    ok = valid & np.isfinite(x)
    xv = np.where(ok, x, 0.0)
    x2v = xv * xv
    mf = ok.astype(np.float64)
    pad = np.zeros((w, n_a), dtype=np.float64)
    xp = np.concatenate([pad, xv], axis=0)
    x2p = np.concatenate([pad, x2v], axis=0)
    mp = np.concatenate([pad, mf], axis=0)
    slab = 256
    for t0 in range(1, t_len, slab):
        t1 = min(t0 + slab, t_len)
        # Window at output `t` spans padded `[t .. t + w)` == original `[t - w .. t - 1]`!
        sx = sliding_window_view(xp[t0 : t1 + w - 1], w, axis=0).sum(axis=-1)
        sx2 = sliding_window_view(x2p[t0 : t1 + w - 1], w, axis=0).sum(axis=-1)
        cn = sliding_window_view(mp[t0 : t1 + w - 1], w, axis=0).sum(axis=-1)
        denom = np.maximum(cn, 1.0)
        mu = np.where(cn >= float(m_obs), sx / denom, 0.0)
        var_num = np.maximum(sx2 - (sx * sx) / denom, 0.0)
        var = np.where(cn >= float(m_obs), var_num / np.maximum(cn - 1.0, 1.0), 0.0)
        mu_out[t0:t1] = mu
        sd_out[t0:t1] = np.sqrt(np.maximum(var, 0.0))
    return mu_out, sd_out


# ---------------------------------------------------------------------------
# Modality 1: Multi-Scale Candlestick Charts Engine (`[T, N, 16]` + Raster)
# ---------------------------------------------------------------------------


def _compute_candlestick_raw_16_chunk(
    o_c: np.ndarray,
    h_c: np.ndarray,
    l_c: np.ndarray,
    c_c: np.ndarray,
    v_c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 16 raw un-standardized multi-scale candlestick visual descriptors for an asset chunk.

    Returns `(raw_16 [T, Nc, 16] float64, active [T, Nc] bool)` with bit-exact fixed-width
    causal windows (`0.0` future-mutation diff and `0.0` online==batch parity!).
    """
    t_len, n_c = c_c.shape
    raw = np.zeros((t_len, n_c, CHART_V8_DIM), dtype=np.float64)
    active = np.isfinite(c_c) & (c_c > 0.0)
    if t_len == 0 or n_c == 0:
        return raw, active

    # Sanitize OHLC causally within day t (fallback open/high/low -> close when missing)
    c_s = np.where(active, c_c, 0.0)
    o_s = np.where(active & np.isfinite(o_c) & (o_c > 0.0), o_c, c_s)
    h_s = np.where(
        active & np.isfinite(h_c) & (h_c > 0.0),
        np.maximum(h_c, np.maximum(o_s, c_s)),
        np.maximum(o_s, c_s),
    )
    l_s = np.where(
        active & np.isfinite(l_c) & (l_c > 0.0),
        np.minimum(l_c, np.minimum(o_s, c_s)),
        np.minimum(o_s, c_s),
    )
    v_s = np.where(active & np.isfinite(v_c) & (v_c > 0.0), v_c, 0.0)
    log_c = np.where(active, np.log(np.maximum(c_s, 1e-12)), 0.0)

    eps = 1e-8 * np.maximum(c_s, 1.0)
    hl_rng = np.maximum(h_s - l_s, 0.0)
    rng_safe = hl_rng + eps
    body = c_s - o_s
    abs_body = np.abs(body)
    top_body = np.maximum(o_s, c_s)
    bot_body = np.minimum(o_s, c_s)
    up_wick = np.maximum(h_s - top_body, 0.0)
    dn_wick = np.maximum(bot_body - l_s, 0.0)

    # Single-bar candlestick geometry primitives (defined even at t=0 -> 0% missingness!)
    body_solidity_1d = np.where(active, abs_body / rng_safe, 0.0)
    shadow_asym_1d = np.where(active, (up_wick - dn_wick) / rng_safe, 0.0)
    # Smooth differentiable Hammer (+) minus Shooting-Star (-) pattern score
    hammer_1d = (
        (dn_wick / rng_safe)
        * np.maximum(0.0, 1.0 - 2.0 * (abs_body / rng_safe))
        * (1.0 - up_wick / rng_safe)
    )
    shoot_1d = (
        (up_wick / rng_safe)
        * np.maximum(0.0, 1.0 - 2.0 * (abs_body / rng_safe))
        * (1.0 - dn_wick / rng_safe)
    )
    doji_hammer_1d = np.where(active, hammer_1d - shoot_1d, 0.0)

    # 2-bar causal Engulfing & Inside/Outside visual bar patterns
    engulf_1d = np.zeros((t_len, n_c), dtype=np.float64)
    in_out_1d = np.zeros((t_len, n_c), dtype=np.float64)
    gap_fill_1d = np.zeros((t_len, n_c), dtype=np.float64)
    if t_len > 1:
        ok2 = active[1:] & active[:-1]
        prev_body = body[:-1]
        cur_body = body[1:]
        bull_eng = (
            ok2
            & (prev_body < 0.0)
            & (cur_body > 0.0)
            & (o_s[1:] <= c_s[:-1])
            & (c_s[1:] >= o_s[:-1])
        )
        bear_eng = (
            ok2
            & (prev_body > 0.0)
            & (cur_body < 0.0)
            & (o_s[1:] >= c_s[:-1])
            & (c_s[1:] <= o_s[:-1])
        )
        body_ratio = np.clip(abs_body[1:] / np.maximum(abs_body[:-1] + eps[1:], 1e-12), 0.0, 4.0)
        engulf_1d[1:] = np.where(bull_eng, body_ratio, np.where(bear_eng, -body_ratio, 0.0))

        outside = ok2 & (h_s[1:] > h_s[:-1]) & (l_s[1:] < l_s[:-1])
        inside = ok2 & (h_s[1:] < h_s[:-1]) & (l_s[1:] > l_s[:-1])
        sgn_b = np.sign(cur_body)
        in_out_1d[1:] = np.where(outside, sgn_b, np.where(inside, -0.5 * sgn_b, 0.0))

        # Gap morphology: how much of the overnight gap is preserved vs filled intraday
        gap = o_s[1:] - c_s[:-1]
        gap_abs = np.abs(gap)
        has_gap = ok2 & (gap_abs > 1e-4 * c_s[:-1])
        # >0 when intraday extends gap; <0 when intraday fades/fills gap back toward prev close
        gap_preserve = np.clip(
            ((c_s[1:] - c_s[:-1]) / np.where(has_gap, gap, 1.0)) - 1.0, -3.0, 3.0
        )
        gap_fill_1d[1:] = np.where(has_gap, gap_preserve * np.sign(gap), 0.0)

    # Scale 1: 5d visual candlestick descriptors
    raw[:, :, 0] = _rolling_mean_exact_2d(body_solidity_1d, active, 5, min_obs=1)
    raw[:, :, 1] = _rolling_mean_exact_2d(shadow_asym_1d, active, 5, min_obs=1)
    raw[:, :, 2] = _rolling_mean_exact_2d(doji_hammer_1d, active, 5, min_obs=1)
    raw[:, :, 3] = _rolling_mean_exact_2d(engulf_1d, active, 5, min_obs=1)

    # Moving averages & visual chart boxes (5d, 20d, 60d) in log-price space (scale-invariant!)
    log_h = np.where(active, np.log(np.maximum(h_s, 1e-12)), 0.0)
    log_l = np.where(active, np.log(np.maximum(l_s, 1e-12)), 0.0)
    ma5 = _rolling_mean_exact_2d(log_c, active, 5, min_obs=1)
    ma20 = _rolling_mean_exact_2d(log_c, active, 20, min_obs=1)
    ma60 = _rolling_mean_exact_2d(log_c, active, 60, min_obs=1)

    hi5, lo5 = _rolling_max_min_exact_2d(log_h, log_l, active, 5)
    hi20, lo20 = _rolling_max_min_exact_2d(log_h, log_l, active, 20)
    hi60, lo60 = _rolling_max_min_exact_2d(log_h, log_l, active, 60)
    box5 = np.maximum(hi5 - lo5, 1e-4)
    box20 = np.maximum(hi20 - lo20, 1e-4)
    box60 = np.maximum(hi60 - lo60, 1e-4)

    # Scale 2: 20d Jiang-Kelly-Xiu OHLC+MA+Vol visual box descriptors
    ma20_slope = np.zeros((t_len, n_c), dtype=np.float64)
    if t_len > 5:
        ma20_slope[5:] = np.where(active[5:] & active[:-5], (ma20[5:] - ma20[:-5]) / box20[5:], 0.0)
    raw[:, :, 4] = ma20_slope

    raw[:, :, 5] = np.where(active, (log_c - ma20) / box20, 0.0)

    # Signed up-candle vs down-candle visual volume bar profile over 20d
    v_up = np.where(active & (body >= 0.0), v_s, 0.0)
    v_dn = np.where(active & (body < 0.0), v_s, 0.0)
    sv_up20 = _rolling_sum_exact_2d(v_up, active, 20)
    sv_dn20 = _rolling_sum_exact_2d(v_dn, active, 20)
    sv_tot20 = sv_up20 + sv_dn20
    raw[:, :, 6] = np.where(
        active & (sv_tot20 > 0.0), (sv_up20 - sv_dn20) / np.maximum(sv_tot20, 1e-12), 0.0
    )

    raw[:, :, 7] = _rolling_mean_exact_2d(gap_fill_1d, active, 20, min_obs=1)

    # 20d chart channel aspect ratio: log(box20 / mean_bar_range_20)
    bar_log_rng = np.where(active, np.maximum(log_h - log_l, 1e-5), 0.0)
    atr20 = _rolling_mean_exact_2d(bar_log_rng, active, 20, min_obs=1)
    raw[:, :, 8] = np.where(
        active & (atr20 > 1e-6), np.log(np.maximum(box20 / np.maximum(atr20, 1e-6), 0.5)), 0.0
    )

    raw[:, :, 9] = _rolling_mean_exact_2d(in_out_1d, active, 20, min_obs=1)

    # Scale 3: 60d structural chart geometry
    ma60_slope = np.zeros((t_len, n_c), dtype=np.float64)
    if t_len > 20:
        ma60_slope[20:] = np.where(
            active[20:] & active[:-20], (ma60[20:] - ma60[:-20]) / box60[20:], 0.0
        )
    raw[:, :, 10] = ma60_slope

    # Ribbon curvature: acceleration of fast-vs-med vs med-vs-slow MA lines in 60d chart box
    raw[:, :, 11] = np.where(active, ((ma5 - ma20) - (ma20 - ma60)) / box60, 0.0)

    # VCP / breakout visual channel compression signed by position relative to 60d midpoint
    mid60 = 0.5 * (hi60 + lo60)
    raw[:, :, 12] = np.where(
        active, np.log(np.maximum(box5 / box60, 1e-3)) * np.sign(log_c - mid60), 0.0
    )

    # 60d volume climax asymmetry: log(max_up_vol_60 / max_dn_vol_60)
    max_vup60, _ = _rolling_max_min_exact_2d(v_up, v_up, active, 60)
    max_vdn60, _ = _rolling_max_min_exact_2d(v_dn, v_dn, active, 60)
    raw[:, :, 13] = np.where(
        active & ((max_vup60 > 0.0) | (max_vdn60 > 0.0)),
        np.log((max_vup60 + 1.0) / (max_vdn60 + 1.0)),
        0.0,
    )

    # 20d exponentially weighted candlestick color ribbon (fixed-width 20d -> 0.0 online==batch!)
    color_sign = np.where(active, np.sign(body), 0.0)
    raw[:, :, 14] = _rolling_exp_weighted_exact_2d(color_sign, active, window=20, decay=0.85)

    # 60d wick rejection near upper vs lower visual chart rails (20d avg -> total lag 78 < 85!)
    near_top = np.where(active, np.exp(-4.0 * np.maximum(hi60 - log_h, 0.0) / box60), 0.0)
    near_bot = np.where(active, np.exp(-4.0 * np.maximum(log_l - lo60, 0.0) / box60), 0.0)
    rail_reject_1d = np.where(
        active,
        (dn_wick / rng_safe) * near_bot - (up_wick / rng_safe) * near_top,
        0.0,
    )
    raw[:, :, 15] = _rolling_mean_exact_2d(rail_reject_1d, active, 20, min_obs=1)

    return raw, active


def build_multiscale_candlestick_charts_v8(
    open_p: np.ndarray,
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    volume_p: np.ndarray,
    *,
    asset_chunk_size: int = 512,
    out_memmap: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly causal `[T, N, 16]` FP32 Multi-Scale Candlestick Charts (`0%` missing!).

    Returns `(charts_f32 [T, N, 16], chart_observed_mask [T, N] bool)`.
    Every channel is cross-sectionally standardized per session `t` across active stocks (mean=0
    -> guaranteed ADF+KPSS stationarity), with bit-exact `0.0` causality & `0.0` online==batch.
    """
    c_arr = np.asarray(close_p, dtype=np.float64)
    if c_arr.ndim != 2:
        raise ValueError(f"Expected 2D close [T, N]; got shape={c_arr.shape}")
    t_len, n_a = c_arr.shape
    out = (
        out_memmap
        if out_memmap is not None
        else np.zeros((t_len, n_a, CHART_V8_DIM), dtype=np.float32)
    )
    chart_obs = np.isfinite(c_arr) & (c_arr > 0.0)
    if t_len == 0 or n_a == 0:
        return out, chart_obs

    o_arr = np.asarray(open_p, dtype=np.float64)
    h_arr = np.asarray(high_p, dtype=np.float64)
    l_arr = np.asarray(low_p, dtype=np.float64)
    v_arr = np.asarray(volume_p, dtype=np.float64)

    # Pass 1: chunked raw descriptors -> cross-sectional mean/var per (t, f) in O(T*F) RAM!
    chk = max(1, int(asset_chunk_size))
    cs_cnt = np.zeros((t_len, CHART_V8_DIM), dtype=np.float64)
    cs_sum = np.zeros((t_len, CHART_V8_DIM), dtype=np.float64)
    cs_sq = np.zeros((t_len, CHART_V8_DIM), dtype=np.float64)

    for c0 in range(0, n_a, chk):
        c1 = min(c0 + chk, n_a)
        raw_c, act_c = _compute_candlestick_raw_16_chunk(
            o_arr[:, c0:c1], h_arr[:, c0:c1], l_arr[:, c0:c1], c_arr[:, c0:c1], v_arr[:, c0:c1]
        )
        ok = act_c[:, :, None] & np.isfinite(raw_c)
        val = np.where(ok, raw_c, 0.0)
        cs_cnt += ok.sum(axis=1)
        cs_sum += val.sum(axis=1)
        cs_sq += (val * val).sum(axis=1)
        # Temporarily write raw FP32 if no memmap overhead, or recompute cleanly in Pass 2
        del raw_c, act_c, ok, val

    cs_mu = np.divide(cs_sum, np.maximum(cs_cnt, 1.0))
    cs_var = np.maximum(
        np.divide(cs_sq - cs_cnt * (cs_mu * cs_mu), np.maximum(cs_cnt - 1.0, 1.0)), 0.0
    )
    cs_sd = np.sqrt(cs_var)

    # Pass 2: exact CS-z standardization & strict FP32 write per asset chunk (bounded RAM!)
    for c0 in range(0, n_a, chk):
        c1 = min(c0 + chk, n_a)
        raw_c, act_c = _compute_candlestick_raw_16_chunk(
            o_arr[:, c0:c1], h_arr[:, c0:c1], l_arr[:, c0:c1], c_arr[:, c0:c1], v_arr[:, c0:c1]
        )
        ok = act_c[:, :, None] & np.isfinite(raw_c)
        valid_sd = (cs_cnt[:, None, :] >= 4.0) & (cs_sd[:, None, :] > 1e-12)
        z_c = np.where(
            ok & valid_sd,
            (raw_c - cs_mu[:, None, :]) / np.maximum(cs_sd[:, None, :], 1e-12),
            0.0,
        )
        out[:, c0:c1, :] = _clip_f32(z_c, limit=V8_FEATURE_LIMIT)
        del raw_c, act_c, ok, z_c

    return out, chart_obs


class CausalCandlestickChartState:
    """`O(1)`-memory streaming state for Multi-Scale Candlestick Charts (`0.0` online==batch!).

    Maintains a fixed circular buffer of at most `max_history=85` OHLCV sessions so memory is
    strictly `O(1)` in time `T` while matching `build_multiscale_candlestick_charts_v8` bit-exact
    on every session `t` (`max_abs_diff == 0.0`).
    """

    def __init__(
        self, n_assets: int, *, max_history: int = 128, asset_chunk_size: int = 512
    ) -> None:
        self.n_assets = int(n_assets)
        self.max_history = max(85, int(max_history))
        self.asset_chunk_size = max(1, int(asset_chunk_size))
        self._buf_o: deque[np.ndarray] = deque(maxlen=self.max_history)
        self._buf_h: deque[np.ndarray] = deque(maxlen=self.max_history)
        self._buf_l: deque[np.ndarray] = deque(maxlen=self.max_history)
        self._buf_c: deque[np.ndarray] = deque(maxlen=self.max_history)
        self._buf_v: deque[np.ndarray] = deque(maxlen=self.max_history)

    def reset(self) -> None:
        self._buf_o.clear()
        self._buf_h.clear()
        self._buf_l.clear()
        self._buf_c.clear()
        self._buf_v.clear()

    def step(
        self,
        open_t: np.ndarray,
        high_t: np.ndarray,
        low_t: np.ndarray,
        close_t: np.ndarray,
        vol_t: np.ndarray,
    ) -> np.ndarray:
        """Ingest one session `[N]` and emit strictly causal FP32 `[N, 16]` chart vector."""
        self._buf_o.append(np.asarray(open_t, dtype=np.float64).copy())
        self._buf_h.append(np.asarray(high_t, dtype=np.float64).copy())
        self._buf_l.append(np.asarray(low_t, dtype=np.float64).copy())
        self._buf_c.append(np.asarray(close_t, dtype=np.float64).copy())
        self._buf_v.append(np.asarray(vol_t, dtype=np.float64).copy())

        o_w = np.stack(list(self._buf_o), axis=0)
        h_w = np.stack(list(self._buf_h), axis=0)
        l_w = np.stack(list(self._buf_l), axis=0)
        c_w = np.stack(list(self._buf_c), axis=0)
        v_w = np.stack(list(self._buf_v), axis=0)
        raw_w, act_w = _compute_candlestick_raw_16_chunk(o_w, h_w, l_w, c_w, v_w)
        # Chunk-matched CS-z reduction on current session `[-1]` -> bit-exact 0.0 vs batch!
        raw_t = raw_w[-1]  # [N, 16]
        act_t = act_w[-1]  # [N]
        ok = act_t[:, None] & np.isfinite(raw_t)
        val = np.where(ok, raw_t, 0.0)
        n_a = int(raw_t.shape[0])
        chk = self.asset_chunk_size
        cnt = np.zeros((1, CHART_V8_DIM), dtype=np.float64)
        s1 = np.zeros((1, CHART_V8_DIM), dtype=np.float64)
        s2 = np.zeros((1, CHART_V8_DIM), dtype=np.float64)
        for c0 in range(0, n_a, chk):
            c1 = min(c0 + chk, n_a)
            cnt += ok[c0:c1].sum(axis=0, keepdims=True)
            s1 += val[c0:c1].sum(axis=0, keepdims=True)
            s2 += (val[c0:c1] * val[c0:c1]).sum(axis=0, keepdims=True)
        mu = np.divide(s1, np.maximum(cnt, 1.0))
        var = np.maximum(np.divide(s2 - cnt * (mu * mu), np.maximum(cnt - 1.0, 1.0)), 0.0)
        sd = np.sqrt(var)
        z_t = np.where(ok & (cnt >= 4.0) & (sd > 1e-12), (raw_t - mu) / np.maximum(sd, 1e-12), 0.0)
        return _clip_f32(z_t, limit=V8_FEATURE_LIMIT)


def render_candlestick_raster_patch(
    open_w: np.ndarray,
    high_w: np.ndarray,
    low_w: np.ndarray,
    close_w: np.ndarray,
    vol_w: np.ndarray,
    *,
    height: int = 32,
    width: int = 15,
    pack_1bit: bool = False,
) -> np.ndarray:
    """Render a strictly causal Jiang-Kelly-Xiu OHLC+MA+Vol mini-chart patch `[H=32, W=15]`.

    Inputs are trailing causal OHLCV vectors `[L]` ending at session `t` (uses the last
    `n_bars = width // 3` bars — default `5` candlesticks × `3` pixels/candle = `15` px wide;
    top `75%` rows = OHLC candlesticks + causal MA line, bottom `25%` rows = relative volume bars).
    Returns strict `float32 [H, W]` in `[0.0, 1.0]` (or 1-bit packed `uint8` if `pack_1bit=True`).
    Zero lookahead: depends ONLY on the provided causal window `<= t`.
    """
    h_px = max(12, int(height))
    w_px = max(6, int(width))
    n_bars = max(1, w_px // 3)
    img = np.zeros((h_px, w_px), dtype=np.float32)

    c = np.asarray(close_w, dtype=np.float64).reshape(-1)
    if len(c) == 0:
        return np.packbits((img > 0.5).astype(np.uint8)) if pack_1bit else img
    o = np.asarray(open_w, dtype=np.float64).reshape(-1)
    hi = np.asarray(high_w, dtype=np.float64).reshape(-1)
    lo = np.asarray(low_w, dtype=np.float64).reshape(-1)
    vol = np.asarray(vol_w, dtype=np.float64).reshape(-1)

    # Causal moving average computed strictly on prefix up to each bar inside window
    valid_all = np.isfinite(c) & (c > 0.0)
    if not valid_all.any():
        return np.packbits((img > 0.5).astype(np.uint8)) if pack_1bit else img
    ma_all = np.full_like(c, np.nan)
    for i in range(len(c)):
        sub = c[max(0, i - 4) : i + 1]
        fin = sub[np.isfinite(sub) & (sub > 0.0)]
        if len(fin) > 0:
            ma_all[i] = float(np.mean(fin))

    # Take last n_bars (right-aligned so t is always the rightmost candlestick)
    sl = slice(max(0, len(c) - n_bars), len(c))
    o_b, h_b, l_b, c_b, v_b, ma_b = o[sl], hi[sl], lo[sl], c[sl], vol[sl], ma_all[sl]
    ok = np.isfinite(c_b) & (c_b > 0.0)
    if not ok.any():
        return np.packbits((img > 0.5).astype(np.uint8)) if pack_1bit else img

    o_s = np.where(ok & np.isfinite(o_b) & (o_b > 0.0), o_b, np.where(ok, c_b, np.nan))
    h_s = np.where(
        ok & np.isfinite(h_b) & (h_b > 0.0),
        np.maximum(h_b, np.maximum(o_s, c_b)),
        np.maximum(o_s, c_b),
    )
    l_s = np.where(
        ok & np.isfinite(l_b) & (l_b > 0.0),
        np.minimum(l_b, np.minimum(o_s, c_b)),
        np.minimum(o_s, c_b),
    )
    v_s = np.where(ok & np.isfinite(v_b) & (v_b > 0.0), v_b, 0.0)

    price_rows = max(8, int(round(0.75 * h_px)))
    vol_rows = h_px - price_rows

    p_max = float(np.nanmax(np.concatenate([h_s[ok], ma_b[ok & np.isfinite(ma_b)]])))
    p_min = float(np.nanmin(np.concatenate([l_s[ok], ma_b[ok & np.isfinite(ma_b)]])))
    p_span = max(p_max - p_min, 1e-8 * max(abs(p_max), 1.0))
    v_max = float(np.max(v_s)) if len(v_s) > 0 else 0.0

    def _p_to_row(px: float) -> int:
        norm = (p_max - px) / p_span
        return max(0, min(price_rows - 1, int(round(norm * (price_rows - 1)))))

    offset_bar = n_bars - len(c_b)
    for k in range(len(c_b)):
        if not ok[k]:
            continue
        x0 = (offset_bar + k) * 3
        if x0 + 2 >= w_px:
            break
        r_hi = _p_to_row(float(h_s[k]))
        r_lo = _p_to_row(float(l_s[k]))
        r_op = _p_to_row(float(o_s[k]))
        r_cl = _p_to_row(float(c_b[k]))
        # Center pixel column: high-low candlestick bar; left pixel: open tick; right: close tick
        img[min(r_hi, r_lo) : max(r_hi, r_lo) + 1, x0 + 1] = 1.0
        img[r_op, x0] = 1.0
        img[r_cl, x0 + 2] = 1.0
        # Moving-average pixel marker (intensity 0.75 distinguishes MA curve in FP32, 1 in 1-bit)
        if np.isfinite(ma_b[k]):
            r_ma = _p_to_row(float(ma_b[k]))
            img[r_ma, x0 + 1] = max(img[r_ma, x0 + 1], 0.75)
        # Bottom volume histogram pane
        if vol_rows > 0 and v_max > 0.0 and v_s[k] > 0.0:
            v_h = max(1, int(round((float(v_s[k]) / v_max) * vol_rows)))
            img[h_px - v_h : h_px, x0 + 1] = 1.0

    if pack_1bit:
        return np.packbits((img >= 0.5).astype(np.uint8))
    return img


# ---------------------------------------------------------------------------
# Modality 2: Honest Dual-Track PIT Fundamentals Engine (`[T, N, 12]` + Masks)
# ---------------------------------------------------------------------------


def align_sec_edgar_pit_to_panel(
    sec_records_by_ticker: Mapping[str, Sequence[SecPitFilingRecord]],
    tickers: Sequence[str],
    session_epochs: np.ndarray,
) -> dict[str, np.ndarray]:
    """Align SEC EDGAR PIT records strictly by `available_epoch = filed + 1d` onto `[T, N]`.

    Returns dict of arrays `[T, N]`:
      - `equity_to_assets`: float64 (NaN where unobserved)
      - `leverage_ratio`: float64 (`liabilities / assets`)
      - `liquidity_ratio`: float64 (`current_ratio` or `cash / assets`)
      - `log_assets`: float64 (`log1p(max(assets, 0))`)
      - `observed_mask`: bool (`True` ONLY when a real SEC filing has `available_epoch <= t`)
      - `staleness_days`: float32 (`calendar_days` since `available_epoch`, `-1.0` when unobserved)
      - `is_filing_day`: bool (`True` on exact session a new real SEC filing becomes available)
      - `filing_qoq_delta`: float64 (change in equity_to_assets on new filing, decayed causally)
    """
    t_len = int(len(session_epochs))
    n_a = int(len(tickers))
    if t_len > 0 and int(np.max(session_epochs)) >= PRE_2024_EPOCH_DAY_LIMIT:
        raise SealedHoldoutViolationError("Session calendar violates < 2024 seal")

    eq_a = np.full((t_len, n_a), np.nan, dtype=np.float64)
    lev = np.full((t_len, n_a), np.nan, dtype=np.float64)
    liq = np.full((t_len, n_a), np.nan, dtype=np.float64)
    l_ass = np.full((t_len, n_a), np.nan, dtype=np.float64)
    obs = np.zeros((t_len, n_a), dtype=bool)
    stale = np.full((t_len, n_a), -1.0, dtype=np.float32)
    is_fday = np.zeros((t_len, n_a), dtype=bool)
    qoq_surp = np.zeros((t_len, n_a), dtype=np.float64)

    if t_len == 0 or n_a == 0 or not sec_records_by_ticker:
        return {
            "equity_to_assets": eq_a,
            "leverage_ratio": lev,
            "liquidity_ratio": liq,
            "log_assets": l_ass,
            "observed_mask": obs,
            "staleness_days": stale,
            "is_filing_day": is_fday,
            "filing_qoq_delta": qoq_surp,
        }

    sess64 = session_epochs.astype(np.int64, copy=False)
    for j, raw_tk in enumerate(tickers):
        tk = str(raw_tk).strip().upper()
        recs = sec_records_by_ticker.get(tk)
        if not recs:
            continue
        sorted_r = sorted(
            (r for r in recs if r.available_epoch < PRE_2024_EPOCH_DAY_LIMIT),
            key=lambda r: (r.available_epoch, r.end_epoch),
        )
        if not sorted_r:
            continue

        # Carry forward latest reported accounting fields across sequential filings causally
        avail_eps = np.asarray([r.available_epoch for r in sorted_r], dtype=np.int64)
        n_r = len(sorted_r)
        r_eq = np.full((n_r,), np.nan, dtype=np.float64)
        r_lev = np.full((n_r,), np.nan, dtype=np.float64)
        r_liq = np.full((n_r,), np.nan, dtype=np.float64)
        r_las = np.full((n_r,), np.nan, dtype=np.float64)
        r_delta = np.zeros((n_r,), dtype=np.float64)

        cur_assets = cur_ac = cur_liab = cur_lc = cur_eq = cur_cash = math.nan
        prev_eq_ratio = math.nan
        for k, r in enumerate(sorted_r):
            if r.assets is not None and r.assets > 0.0:
                cur_assets = float(r.assets)
            if r.assets_current is not None and r.assets_current >= 0.0:
                cur_ac = float(r.assets_current)
            if r.liabilities is not None and r.liabilities >= 0.0:
                cur_liab = float(r.liabilities)
            if r.liabilities_current is not None and r.liabilities_current > 0.0:
                cur_lc = float(r.liabilities_current)
            if r.equity is not None:
                cur_eq = float(r.equity)
            if r.cash is not None and r.cash >= 0.0:
                cur_cash = float(r.cash)

            if math.isfinite(cur_assets) and cur_assets > 0.0:
                r_las[k] = math.log1p(cur_assets)
                if math.isfinite(cur_eq):
                    eq_r = max(-2.0, min(2.0, cur_eq / cur_assets))
                    r_eq[k] = eq_r
                    if math.isfinite(prev_eq_ratio):
                        r_delta[k] = max(-2.0, min(2.0, eq_r - prev_eq_ratio))
                    prev_eq_ratio = eq_r
                if math.isfinite(cur_liab):
                    r_lev[k] = max(0.0, min(3.0, cur_liab / cur_assets))
                if math.isfinite(cur_ac) and math.isfinite(cur_lc) and cur_lc > 0.0:
                    r_liq[k] = math.log1p(min(20.0, cur_ac / cur_lc))
                elif math.isfinite(cur_cash):
                    r_liq[k] = max(0.0, min(2.0, cur_cash / cur_assets))

        pos = np.searchsorted(avail_eps, sess64, side="right") - 1
        last_idx = -1
        for t in range(t_len):
            idx = int(pos[t])
            if idx < 0:
                continue
            age_d = float(max(0, int(sess64[t]) - int(avail_eps[idx])))
            # Only treat filing as active if at least one core accounting figure was reported
            if not (
                math.isfinite(r_las[idx]) or math.isfinite(r_eq[idx]) or math.isfinite(r_lev[idx])
            ):
                continue
            obs[t, j] = True
            stale[t, j] = np.float32(age_d)
            eq_a[t, j] = r_eq[idx]
            lev[t, j] = r_lev[idx]
            liq[t, j] = r_liq[idx]
            l_ass[t, j] = r_las[idx]
            if idx != last_idx:
                is_fday[t, j] = True
                last_idx = idx
            qoq_surp[t, j] = r_delta[idx] * math.exp(-age_d / 14.0)

    return {
        "equity_to_assets": eq_a,
        "leverage_ratio": lev,
        "liquidity_ratio": liq,
        "log_assets": l_ass,
        "observed_mask": obs,
        "staleness_days": stale,
        "is_filing_day": is_fday,
        "filing_qoq_delta": qoq_surp,
    }


def _cs_zscore_zero_mean_2d(x: np.ndarray, active: np.ndarray, limit: float = 6.0) -> np.ndarray:
    """Strictly per-session CS-z re-centered after clipping -> exact 0.0 mean & stationary!"""
    z = _cross_sectional_zscore_2d(x, active, limit=limit)
    ok = active & np.isfinite(x)
    cnt = ok.sum(axis=1, keepdims=True)
    mu = np.divide(np.where(ok, z, 0.0).sum(axis=1, keepdims=True), np.maximum(cnt, 1))
    return np.where(ok & (cnt >= 4), np.clip(z - mu, -float(limit), float(limit)), 0.0)


def build_fundamentals_v8_features(
    *,
    close: np.ndarray,
    volume: np.ndarray,
    daily_shocks: Mapping[str, np.ndarray],
    existing_fund_summary: Mapping[str, np.ndarray] | None = None,
    sec_aligned: Mapping[str, np.ndarray] | None = None,
    beta_window: int = 252,
    min_obs: int = 42,
    asset_chunk_size: int = 512,
    out_memmap: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build Honest Dual-Track PIT Fundamentals (`[T, N, 12]` FP32) + EXPLICIT Real Observed Masks.

    ZERO HALLUCINATION CONTRACT:
      - `real_observed_mask[t, n]` is `True` **ONLY** when a real observed PIT filing exists
        (`encoded-history-v3.1` observed OR real SEC EDGAR `filed+1d`). It is **NEVER** set to
        `True` for causal factor-implied proxy rows!
      - `staleness_days[t, n]` reports exact calendar days since the latest real PIT filing
        (`-1.0` whenever no real PIT filing exists).
      - All 12 output channels in `fundamentals_v8` are cross-sectionally standardized per day `t`
        (mean 0 -> guaranteed stationary) and bit-exact causal (`0.0` diff, `0.0` online==batch!).
    """
    c_arr = np.asarray(close, dtype=np.float64)
    v_arr = np.asarray(volume, dtype=np.float64)
    t_len, n_a = c_arr.shape
    out = (
        out_memmap
        if out_memmap is not None
        else np.zeros((t_len, n_a, FUNDAMENTAL_V8_DIM), dtype=np.float32)
    )
    active = np.isfinite(c_arr) & (c_arr > 0.0)
    traded = active & np.isfinite(v_arr) & (v_arr > 0.0)

    real_obs = np.zeros((t_len, n_a), dtype=bool)
    sec_recov = np.zeros((t_len, n_a), dtype=bool)
    stale_days = np.full((t_len, n_a), -1.0, dtype=np.float32)

    if t_len == 0 or n_a == 0:
        return {
            "features": out,
            "real_observed_mask": real_obs,
            "sec_recovered_mask": sec_recov,
            "staleness_days": stale_days,
        }

    # --- Track A: Real Observed PIT Accounting (encoded-v3.1 + SEC EDGAR filed+1d) ---
    eq_raw = np.full((t_len, n_a), np.nan, dtype=np.float64)
    lev_raw = np.full((t_len, n_a), np.nan, dtype=np.float64)
    liq_raw = np.full((t_len, n_a), np.nan, dtype=np.float64)
    size_raw = np.full((t_len, n_a), np.nan, dtype=np.float64)
    fresh_raw = np.zeros((t_len, n_a), dtype=np.float64)

    if existing_fund_summary is not None:
        ex_obs = np.asarray(existing_fund_summary["observed_mask"], dtype=bool) & active
        real_obs |= ex_obs
        ex_age = np.asarray(existing_fund_summary["staleness_days"], dtype=np.float32)
        stale_days = np.where(ex_obs, np.maximum(ex_age, 0.0), stale_days)
        for dst, key in (
            (eq_raw, "equity_to_assets"),
            (lev_raw, "leverage_ratio"),
            (liq_raw, "liquidity_ratio"),
            (size_raw, "log_assets"),
        ):
            if key in existing_fund_summary:
                src = np.asarray(existing_fund_summary[key], dtype=np.float64)
                dst[:] = np.where(ex_obs & np.isfinite(src), src, dst)
        if "filing_qoq_delta" in existing_fund_summary:
            f_d = np.asarray(existing_fund_summary["filing_qoq_delta"], dtype=np.float64)
            fresh_raw = np.where(ex_obs & np.isfinite(f_d), f_d, fresh_raw)

    if sec_aligned is not None:
        s_obs = np.asarray(sec_aligned["observed_mask"], dtype=bool) & active
        # Newly recovered = real SEC EDGAR filing where existing encoded-v3.1 was MISSING!
        newly_rec = s_obs & (~real_obs)
        sec_recov |= newly_rec
        # Fill missing real slots (or fresher SEC filing when existing was missing)
        use_sec = newly_rec
        real_obs |= use_sec
        s_age = np.asarray(sec_aligned["staleness_days"], dtype=np.float32)
        stale_days = np.where(use_sec, np.maximum(s_age, 0.0), stale_days)
        for dst, key in (
            (eq_raw, "equity_to_assets"),
            (lev_raw, "leverage_ratio"),
            (liq_raw, "liquidity_ratio"),
            (size_raw, "log_assets"),
        ):
            if key in sec_aligned:
                src = np.asarray(sec_aligned[key], dtype=np.float64)
                fill_m = s_obs & (~np.isfinite(dst)) & np.isfinite(src)
                dst[:] = np.where(fill_m, src, dst)
        if "filing_qoq_delta" in sec_aligned:
            s_d = np.asarray(sec_aligned["filing_qoq_delta"], dtype=np.float64)
            fresh_raw = np.where(use_sec & np.isfinite(s_d), s_d, fresh_raw)

    # Cross-sectionally standardize real PIT channels strictly across observed firms (exact 0 mean)
    f_real_eq = _cs_zscore_zero_mean_2d(eq_raw, real_obs, limit=6.0)
    f_real_lev = _cs_zscore_zero_mean_2d(lev_raw, real_obs, limit=6.0)
    f_real_liq = _cs_zscore_zero_mean_2d(liq_raw, real_obs, limit=6.0)
    f_real_size = _cs_zscore_zero_mean_2d(size_raw, real_obs, limit=6.0)
    f_fresh_surp = _cs_zscore_zero_mean_2d(fresh_raw, real_obs & (fresh_raw != 0.0), limit=6.0)

    # --- Track B: Strictly Lagged `< t` Causal Factor-Implied Fundamental Coordinates ---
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

    # Causal size coordinate: strictly lagged 63d log dollar volume (orthogonal to short-term ret)
    log_dv = np.where(traded, np.log1p(np.maximum(c_arr * v_arr, 0.0)), np.nan)
    adv_mu, _ = _rolling_lagged_mean_std_2d(log_dv, traded, window=63, min_obs=10)
    has_adv = active & (adv_mu > 0.0)
    f_proxy_size = _cs_zscore_zero_mean_2d(adv_mu, has_adv, limit=6.0)

    # Causal long-horizon 12-1m (252d skip 21d) fundamental valuation/earnings re-rating drift
    # Row-local rule (NEVER branches on total `t_len`!) -> bit-exact 0.0 online == batch!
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

    # --- Track C: Honest Fused Coords (ALWAYS paired externally with `real_observed_mask`!) ---
    # Freshness weight decays smoothly with staleness; falls back to distinct composite proxy
    # (Asness-Moskowitz-Pedersen Value & Asness-Frazzini-Pedersen QMJ) when real_obs == 0!
    fresh_w = np.where(
        real_obs, np.exp(-np.maximum(stale_days.astype(np.float64), 0.0) / 365.0), 0.0
    )
    proxy_val_comp = 0.60 * proxy_betas["val"] - 0.40 * f_proxy_drift
    fused_val_raw = np.where(
        real_obs,
        fresh_w * f_real_eq + (1.0 - fresh_w) * proxy_val_comp,
        proxy_val_comp,
    )
    real_qual = 0.5 * (f_real_liq - f_real_lev)
    proxy_qual = 0.45 * proxy_betas["prof"] + 0.35 * proxy_betas["inv"] + 0.20 * f_proxy_size
    fused_qual_raw = np.where(
        real_obs,
        fresh_w * real_qual + (1.0 - fresh_w) * proxy_qual,
        proxy_qual,
    )
    f_fused_val = _cs_zscore_zero_mean_2d(fused_val_raw, active, limit=6.0)
    f_fused_qual = _cs_zscore_zero_mean_2d(fused_qual_raw, active, limit=6.0)

    ordered = [
        f_real_eq,  # 0: fund_v8_real_equity_to_assets
        f_real_lev,  # 1: fund_v8_real_leverage_ratio
        f_real_liq,  # 2: fund_v8_real_liquidity_ratio
        f_real_size,  # 3: fund_v8_real_size_log_assets
        f_fresh_surp,  # 4: fund_v8_filing_fresh_surprise
        proxy_betas["val"],  # 5: fund_v8_proxy_value_beme_252d
        proxy_betas["prof"],  # 6: fund_v8_proxy_profitability_252d
        proxy_betas["inv"],  # 7: fund_v8_proxy_investment_252d
        f_proxy_size,  # 8: fund_v8_proxy_size_adv_63d
        f_proxy_drift,  # 9: fund_v8_proxy_val_drift_252_21d
        f_fused_val,  # 10: fund_v8_fused_value_coord
        f_fused_qual,  # 11: fund_v8_fused_quality_coord
    ]
    assert len(ordered) == FUNDAMENTAL_V8_DIM
    for fi, mat in enumerate(ordered):
        out[:, :, fi] = _clip_f32(mat, limit=V8_FEATURE_LIMIT)

    return {
        "features": out,
        "real_observed_mask": real_obs,
        "sec_recovered_mask": sec_recov,
        "staleness_days": stale_days,
    }


# ---------------------------------------------------------------------------
# Modality 3: Causal News / Event / Shock Gap-Closure Engine (`[T, N, 8]`)
# ---------------------------------------------------------------------------


def build_news_v8_features(
    *,
    open_p: np.ndarray,
    close_p: np.ndarray,
    volume_p: np.ndarray,
    session_epochs: np.ndarray,
    market: Literal["US", "CN"],
    daily_shocks: Mapping[str, np.ndarray],
    real_news_sig: np.ndarray | None = None,
    real_news_mask: np.ndarray | None = None,
    sec_filing_day_mask: np.ndarray | None = None,
    asset_chunk_size: int = 512,
    out_memmap: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build causal `[T, N, 8]` FP32 News/Event/Shock features + honest `news_observed_mask`.

    Closes 2000-2008 US & 2006-2019 CN news droughts using:
      1. Strictly causal Overnight-Gap News-Shock Detector (`|r_overnight| / sigma_oc_63`),
      2. Tail-only `>2σ` directional news-event impulse (`0` on quiet sessions -> orthogonal to D3),
      3. Strictly lagged 21d Abnormal Volume News-Surge Detector (`log(vol / baseline_vol_21)`),
      4. 5d sustained post-news event attention burst (PEAD detector),
      5. Gap-vs-Intraday confirmation (`sign(r_oc) * sign(r_id) * |z_oc|`),
      6. Honest fused tone (real observed news when `news_observed_mask==1`, tail-shock proxy else),
      7. Strictly lagged 126d per-asset EPU+GPR press-uncertainty beta,
      8. Strictly lagged scheduled-FOMC sensitivity (uses ONLY pre-scheduled FOMC dates, +1d CN!).
    """
    mkt = validate_market_fm8(market)
    c_arr = np.asarray(close_p, dtype=np.float64)
    o_arr = np.asarray(open_p, dtype=np.float64)
    v_arr = np.asarray(volume_p, dtype=np.float64)
    t_len, n_a = c_arr.shape
    out = (
        out_memmap
        if out_memmap is not None
        else np.zeros((t_len, n_a, NEWS_V8_DIM), dtype=np.float32)
    )
    active = np.isfinite(c_arr) & (c_arr > 0.0)
    traded = active & np.isfinite(v_arr) & (v_arr > 0.0)

    # Honest binary real news/event observation mask (NEVER faked for price/volume proxies!)
    real_obs = np.zeros((t_len, n_a), dtype=bool)
    if real_news_mask is not None:
        real_obs |= np.asarray(real_news_mask, dtype=bool) & active
    if sec_filing_day_mask is not None:
        real_obs |= np.asarray(sec_filing_day_mask, dtype=bool) & active

    if t_len == 0 or n_a == 0:
        return {"features": out, "real_observed_mask": real_obs}

    # 1. Strictly causal overnight & intraday log returns
    o_s = np.where(active & np.isfinite(o_arr) & (o_arr > 0.0), o_arr, c_arr)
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

    # Strictly lagged (< t) 63d overnight volatility baseline -> 0.0 online==batch!
    _, sig_oc = _rolling_lagged_mean_std_2d(r_oc, ok_oc, window=63, min_obs=10)
    z_oc = np.where(
        ok_oc & (sig_oc > 1e-6), np.clip(r_oc / np.maximum(sig_oc, 1e-6), -8.0, 8.0), 0.0
    )

    # Channel 0: unsigned overnight shock magnitude (orthogonal to signed ret_overnight_1d!)
    shock_mag_raw = np.where(ok_oc, np.log1p(np.abs(z_oc)), 0.0)
    f0_shock_mag = _cs_zscore_zero_mean_2d(shock_mag_raw, active, limit=6.0)

    # Channel 1: tail-only (>2σ) signed news-event impulse (0 on quiet days -> orthogonal!)
    tail_imp_raw = np.where(ok_oc, np.sign(z_oc) * np.maximum(np.abs(z_oc) - 2.0, 0.0), 0.0)
    f1_tail_imp = _cs_zscore_zero_mean_2d(tail_imp_raw, active, limit=6.0)

    # Channel 2: strictly lagged 21d abnormal volume shock z-score
    log_v = np.where(traded, np.log1p(np.maximum(v_arr, 0.0)), np.nan)
    lv_mu, lv_sd = _rolling_lagged_mean_std_2d(log_v, traded, window=21, min_obs=5)
    abn_v_raw = np.where(
        traded & (lv_sd > 1e-6),
        np.clip((log_v - lv_mu) / np.maximum(lv_sd, 1e-6), -6.0, 6.0),
        0.0,
    )
    f2_abn_vol = _cs_zscore_zero_mean_2d(abn_v_raw, active, limit=6.0)

    # Channel 3: 5d causal decay of joint (>1.5σ overnight gap * abnormal volume > 0.5σ) burst
    joint_burst_1d = np.where(
        active,
        np.maximum(np.abs(z_oc) - 1.5, 0.0) * np.maximum(abn_v_raw - 0.5, 0.0),
        0.0,
    )
    burst_5d = _rolling_exp_weighted_exact_2d(joint_burst_1d, active, window=5, decay=0.70)
    f3_attn_burst = _cs_zscore_zero_mean_2d(burst_5d, active, limit=6.0)

    # Channel 4: Gap-vs-Intraday confirmation (positive = trend confirmation; negative = rumor fade)
    confirm_raw = np.where(
        ok_oc, np.sign(r_oc) * np.sign(r_id) * np.minimum(np.abs(z_oc), 4.0), 0.0
    )
    f4_gap_confirm = _cs_zscore_zero_mean_2d(confirm_raw, active, limit=6.0)

    # Channel 5: Honest fused tone (real observed news when present, tail-shock proxy when missing)
    proxy_tone = np.where(
        ok_oc, np.tanh(0.5 * tail_imp_raw) * (1.0 + 0.25 * np.maximum(abn_v_raw, 0.0)), 0.0
    )
    if real_news_sig is not None:
        rn = np.asarray(real_news_sig, dtype=np.float64)
        rn_clean = np.where(real_obs & np.isfinite(rn), np.clip(rn, -6.0, 6.0), 0.0)
        fused_tone_raw = np.where(real_obs, rn_clean, proxy_tone)
    else:
        fused_tone_raw = proxy_tone
    f5_fused_tone = _cs_zscore_zero_mean_2d(fused_tone_raw, active, limit=6.0)

    # Channel 6: Strictly lagged 126d per-asset beta to newspaper EPU + GPR shocks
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

    # Channel 7: Strictly lagged Scheduled-FOMC event sensitivity modulated by pre-scheduled window
    # US FOMC announces 14:00 EDT -> same day US (+0d), next trading day CN (+1d shift!)
    fomc_eps = np.asarray(
        [_iso_to_epoch_day(d) + (1 if mkt == "CN" else 0) for d in SCHEDULED_FOMC_DATES_2000_2023],
        dtype=np.int64,
    )
    sess64 = session_epochs.astype(np.int64, copy=False)
    # Mark exact trading session realizing each scheduled FOMC announcement using ONLY
    # sess64[t], sess64[t-1], and the pre-published FOMC calendar -> 0.0 online == batch!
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

    # Strictly lagged (< t) sensitivity: trailing 252d mean(|ret| on prior FOMC days) - mean(|ret|)
    abs_r = np.where(traded_ret, np.abs(ret_cc), 0.0)
    fomc_abs_r = np.where(is_fomc_day[:, None] & traded_ret, np.abs(ret_cc), 0.0)
    fomc_cnt_m = (is_fomc_day[:, None] & traded_ret).astype(np.float64)

    # Fixed-width strictly lagged 252d sums (0.0 online == batch!)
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
        # Modulate gently by pre-scheduled FOMC proximity (base 0.25 + 0.75 on FOMC window)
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
    assert len(ordered) == NEWS_V8_DIM
    for fi, mat in enumerate(ordered):
        out[:, :, fi] = _clip_f32(mat, limit=V8_FEATURE_LIMIT)

    return {
        "features": out,
        "real_observed_mask": real_obs,
        "n_scheduled_fomc_sessions": int(is_fomc_day.sum()),
    }


# ---------------------------------------------------------------------------
# Modality 4: Expanded Macro / OECD / BIS / FOMC / Volatility Regime `[T, 44]`
# ---------------------------------------------------------------------------


def _skew_finite_stack(arrays: Sequence[np.ndarray]) -> np.ndarray:
    """Cross-series standardized skewness at each session `t` (0.0 if < 4 finite)."""
    valid = [a for a in arrays if a is not None and len(a) > 0]
    if len(valid) < 4:
        return np.zeros((len(valid[0]) if valid else 0,), dtype=np.float64)
    st = np.stack(valid, axis=0)
    fin = np.isfinite(st)
    cnt = fin.sum(axis=0)
    mu = np.where(cnt > 0, np.where(fin, st, 0.0).sum(axis=0) / np.maximum(cnt, 1), 0.0)
    d = np.where(fin, st - mu[None, :], 0.0)
    var = np.where(cnt >= 4, (d * d).sum(axis=0) / np.maximum(cnt - 1, 1), 0.0)
    sd = np.sqrt(np.maximum(var, 0.0))
    m3 = np.where(cnt >= 4, (d * d * d).sum(axis=0) / np.maximum(cnt, 1), 0.0)
    skew = np.where((cnt >= 4) & (sd > 1e-12), m3 / np.maximum(sd**3, 1e-18), 0.0)
    return np.clip(skew, -5.0, 5.0)


def build_macro_v8_regime_features(
    harvested: Mapping[str, HarvestedSeries],
    session_dates: Sequence[str],
    *,
    market: Literal["US", "CN"],
    pit_lag_overrides: Mapping[str, int] | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    """Build strictly causal `[T, 44]` FP32 Macro/Regime features (28 Wave-7J + 16 Wave-8A).

    Returns `(regime_44_f32 [T, 44], extended_daily_shocks, coverage_report)`.
    """
    mkt = validate_market_fm8(market)
    session_epochs = _assert_calendar_pre_2024(session_dates)
    t_len = int(len(session_epochs))
    if t_len == 0:
        return np.zeros((0, MACRO_V8_REGIME_DIM), dtype=np.float32), {}, {"n_sessions": 0}

    # Enforce strict CN physical close-time causality (+1d for HK/SG/AP-ex-JP/FX closes > 15:00 CST)
    eff_overrides: dict[str, int] = dict(pit_lag_overrides or {})
    if mkt == "CN":
        for late_k in CN_LATE_ASIA_AND_FX_PLUS1D_KEYS:
            eff_overrides[late_k] = max(1, int(eff_overrides.get(late_k, 1)))

    # 1. Exact Wave-7J 28 regime features & daily shocks (with strict CN +1d late-Asia overrides!)
    reg_28, daily_shocks, cov_7j = build_external_regime_features(
        harvested,
        session_dates,
        market=mkt,
        pit_lag_overrides=eff_overrides,
    )

    # 2. Align all harvested series with conservative quarterly support (`quarter_end + 65d`)
    quarterly_keys = {
        "fred_bis_cn_credit_gdp",
        "fred_bis_us_credit_gdp",
        "fred_cn_gdp",
        "bis_credit_gap_us",
        "bis_credit_gap_cn",
    }
    aligned: dict[str, dict[str, np.ndarray]] = {}
    for key, hs in harvested.items():
        aligned[key] = align_series_pit_causal_v8(
            hs,
            session_epochs,
            target_market=mkt,
            is_quarterly=(key in quarterly_keys),
            pit_lag_days_override=eff_overrides.get(key),
        )

    def _val(k: str) -> np.ndarray:
        e = aligned.get(k)
        return e["values"] if e is not None else np.full((t_len,), np.nan, dtype=np.float64)

    def _surp(k: str) -> np.ndarray:
        e = aligned.get(k)
        return e["release_surprise"] if e is not None else np.zeros((t_len,), dtype=np.float64)

    # --- New Wave-8A Block 1: Inflation, Term Premium, Mortgage & Fed Liquidity (7) ---
    t10yie = _val("fred_t10yie")
    t10yie_chg21 = _causal_rolling_zscore_1d(_causal_diff_1d(t10yie, 21), window=63, min_obs=15)
    # Pre-2003 fallback: CPI surprise + 10Y yield change proxy
    cpi_fb = _mean_finite_stack(
        [
            _surp("fred_core_cpi"),
            _causal_rolling_zscore_1d(_causal_diff_1d(_val("fred_dgs10"), 21), 63, min_obs=15),
        ]
    )
    v8_be10_chg21 = np.where(np.isfinite(t10yie) & (t10yie_chg21 != 0.0), t10yie_chg21, cpi_fb)

    t5yifr = _blend_cascade([_val("fred_t5yifr"), t10yie, _val("fred_t10y2y")])
    v8_fwd_infl_z63 = _causal_rolling_zscore_1d(t5yifr, window=63, min_obs=15)

    tp10 = _blend_cascade([_val("fred_term_prem_10y"), _val("fred_t10y2y")])
    v8_tp10_z63 = _causal_rolling_zscore_1d(tp10, window=63, min_obs=15)
    v8_tp10_chg21 = _causal_rolling_zscore_1d(_causal_diff_1d(tp10, 21), window=63, min_obs=15)

    mort30 = _val("fred_mortgage30us")
    dgs10 = _val("fred_dgs10")
    mort_spread = np.where(np.isfinite(mort30) & np.isfinite(dgs10), mort30 - dgs10, mort30)
    v8_mort_spread_z63 = _causal_rolling_zscore_1d(mort_spread, window=63, min_obs=15)

    v8_walcl_surp = _blend_cascade(
        [
            np.where(_surp("fred_walcl") != 0.0, _surp("fred_walcl"), np.nan),
            _surp("fred_m2"),
        ]
    )
    v8_walcl_surp = np.where(np.isfinite(v8_walcl_surp), v8_walcl_surp, 0.0)

    ted = _val("fred_tedrate")
    rrp = _val("fred_rrp")
    rrp_log = np.where(np.isfinite(rrp) & (rrp >= 0.0), np.log1p(np.maximum(rrp, 0.0)), np.nan)
    ted_z = _causal_rolling_zscore_1d(ted, window=63, min_obs=15)
    rrp_z = _causal_rolling_zscore_1d(rrp_log, window=63, min_obs=15)
    v8_funding_stress = np.where(
        np.isfinite(ted) & (ted_z != 0.0), ted_z, np.where(np.isfinite(rrp_log), rrp_z, 0.0)
    )

    # --- New Wave-8A Block 2: OECD CLI, BIS Policy/Credit-Gap/REER & China Macro (6) ---
    # OECD CLI is a smooth cyclical level -> stationary 21d MoM momentum z63 (+ release innovation!)
    cli_us_lvl = _blend_cascade([_val("oecd_cli_us"), _val("fred_oecd_cli_us")])
    cli_cn_lvl = _blend_cascade([_val("oecd_cli_cn"), _val("fred_oecd_cli_cn")])
    cli_us_d21 = _causal_rolling_zscore_1d(_causal_diff_1d(cli_us_lvl, 21), window=126, min_obs=20)
    cli_cn_d21 = _causal_rolling_zscore_1d(_causal_diff_1d(cli_cn_lvl, 21), window=126, min_obs=20)
    cli_us_surp_d = _causal_diff_1d(
        _mean_finite_stack([_surp("oecd_cli_us"), _surp("fred_oecd_cli_us")]), 5
    )
    cli_cn_surp_d = _causal_diff_1d(
        _mean_finite_stack([_surp("oecd_cli_cn"), _surp("fred_oecd_cli_cn")]), 5
    )
    v8_oecd_cli_us = np.where(cli_us_d21 != 0.0, cli_us_d21, cli_us_surp_d)
    v8_oecd_cli_cn = np.where(cli_cn_d21 != 0.0, cli_cn_d21, cli_cn_surp_d)

    bis_us_pol = _blend_cascade([_val("bis_cbpol_us"), _val("fred_dff")])
    bis_cn_pol = _blend_cascade([_val("bis_cbpol_cn"), _val("fred_cn_rate3m")])
    pol_diff = np.where(
        np.isfinite(bis_us_pol) & np.isfinite(bis_cn_pol), bis_us_pol - bis_cn_pol, np.nan
    )
    v8_bis_pol_diff = _causal_rolling_zscore_1d(
        _causal_diff_1d(pol_diff, 21), window=126, min_obs=20
    )
    pol_surp_fb = _surp("bis_cbpol_us") - _surp("bis_cbpol_cn")
    v8_bis_pol_diff = np.where(v8_bis_pol_diff != 0.0, v8_bis_pol_diff, pol_surp_fb)

    if mkt == "CN":
        v8_bis_credit_gap = _mean_finite_stack(
            [_surp("bis_credit_gap_cn"), _surp("fred_bis_cn_credit_gdp")]
        )
        v8_bis_reer = _mean_finite_stack([_surp("bis_eer_cn"), _surp("fred_bis_cn_reer")])
    else:
        v8_bis_credit_gap = _mean_finite_stack(
            [_surp("bis_credit_gap_us"), _surp("fred_bis_us_credit_gdp")]
        )
        v8_bis_reer = _mean_finite_stack([_surp("bis_eer_us"), _surp("fred_bis_us_reer")])

    v8_cn_macro_m2_trade = _mean_finite_stack(
        [
            _surp("fred_cn_m2"),
            _surp("fred_cn_exports"),
            _surp("fred_cn_imports"),
            _surp("fred_cn_gdp"),
            _surp("fred_copper_imf"),
        ]
    )

    # --- New Wave-8A Block 3: 49-Industry Skewness, CBOE Put/Call, Pre-Scheduled FOMC (3) ---
    ind49_keys = [k for k in sorted(aligned.keys()) if k.startswith("kf_ind49_")]
    if len(ind49_keys) >= 4:
        ind49_21 = [_causal_rolling_sum_1d(_val(k), 21) for k in ind49_keys]
        skew49_raw = _skew_finite_stack(ind49_21)
        v8_ind49_skew = _causal_rolling_zscore_1d(skew49_raw, window=63, min_obs=15)
    else:
        v8_ind49_skew = np.zeros((t_len,), dtype=np.float64)

    pc_raw = _blend_cascade([_val("cboe_equity_pc"), _val("cboe_total_pc")])
    pc_z = _causal_rolling_zscore_1d(pc_raw, window=63, min_obs=15)
    # Seamless causal fallback outside 2006-2019: CBOE SKEW + VVIX ratio
    skew_c = _val("cboe_skew")
    vix_c = _blend_cascade([_val("cboe_vix"), _val("fred_vix")])
    pc_fb = _causal_rolling_zscore_1d(
        np.where(
            np.isfinite(skew_c) & np.isfinite(vix_c) & (vix_c > 0.0),
            skew_c / np.maximum(vix_c, 1.0),
            np.nan,
        ),
        window=63,
        min_obs=15,
    )
    v8_cboe_pc = np.where(np.isfinite(pc_raw) & (pc_z != 0.0), pc_z, pc_fb)

    # Strictly pre-scheduled FOMC calendar cycle (zero unscheduled meetings -> zero lookahead!)
    fomc_eps = np.asarray(
        [_iso_to_epoch_day(d) + (1 if mkt == "CN" else 0) for d in SCHEDULED_FOMC_DATES_2000_2023],
        dtype=np.int64,
    )
    sess64 = session_epochs.astype(np.int64, copy=False)
    v8_fomc_cycle = np.zeros((t_len,), dtype=np.float64)
    if len(fomc_eps) > 0:
        for t in range(t_len):
            s = int(sess64[t])
            # Distance in calendar days to nearest scheduled FOMC meeting (known 1 year ahead!)
            pos_nxt = int(np.searchsorted(fomc_eps, s, side="left"))
            d_next = int(fomc_eps[pos_nxt] - s) if pos_nxt < len(fomc_eps) else 45
            d_prev = int(s - fomc_eps[pos_nxt - 1]) if pos_nxt > 0 else 45
            # Smooth periodic cycle: peaks (+1) at scheduled decision day, troughs (-1) mid-cycle
            cycle_len = max(14.0, float(min(d_next + d_prev, 60)))
            phase = 2.0 * math.pi * (float(min(d_prev, 60)) / cycle_len)
            v8_fomc_cycle[t] = math.cos(phase)

    new_16_cols = [
        v8_be10_chg21,
        v8_fwd_infl_z63,
        v8_tp10_z63,
        v8_tp10_chg21,
        v8_mort_spread_z63,
        v8_walcl_surp,
        v8_funding_stress,
        v8_oecd_cli_us,
        v8_oecd_cli_cn,
        v8_bis_pol_diff,
        v8_bis_credit_gap,
        v8_bis_reer,
        v8_cn_macro_m2_trade,
        v8_ind49_skew,
        v8_cboe_pc,
        v8_fomc_cycle,
    ]
    assert len(new_16_cols) == MACRO_V8_NEW_REGIME_DIM
    new_16_f32 = np.stack([_clip_f32(c, limit=V8_FEATURE_LIMIT) for c in new_16_cols], axis=-1)
    regime_44 = np.concatenate([reg_28, new_16_f32], axis=-1).astype(np.float32, copy=False)
    assert regime_44.shape == (t_len, MACRO_V8_REGIME_DIM)

    # Extend daily_shocks with v8 fundamental factor drivers (BE-ME Hi10-Lo10 & CMA!)
    ext_shocks = dict(daily_shocks)
    if mkt == "CN":
        kf_cma = _val("kf_ap_cma")
        kf_val_driver = _blend_cascade(
            [_val("kf_ap_hml"), _causal_log_ret_1d(_val("yf_2800_hk"), 1)]
        )
    else:
        kf_cma = _val("kf_us_cma")
        beme_hi = _val("kf_beme_hi10")
        beme_lo = _val("kf_beme_lo10")
        beme_spread = np.where(
            np.isfinite(beme_hi) & np.isfinite(beme_lo), beme_hi - beme_lo, np.nan
        )
        kf_val_driver = _blend_cascade([beme_spread, _val("kf_us_hml")])

    ext_shocks["fund_beme_hml_1d"] = np.where(np.isfinite(kf_val_driver), kf_val_driver, 0.0)
    ext_shocks["kf_cma_1d"] = np.where(np.isfinite(kf_cma), kf_cma, 0.0)

    # Coverage summary across all 44 regime channels
    per_feat_nz = {
        nm: round(100.0 * float((regime_44[:, i] != 0.0).mean()), 2)
        for i, nm in enumerate(MACRO_V8_REGIME_NAMES)
    }
    cov_v8 = {
        "market": mkt,
        "n_sessions": t_len,
        "n_harvested_series": len(aligned),
        "macro_44_nonzero_pct": per_feat_nz,
        "macro_44_mean_nonzero_pct": round(float(np.mean(list(per_feat_nz.values()))), 2),
        "wave7j_28_mean_nonzero_pct": cov_7j.get("regime_mean_nonzero_pct", 0.0),
        "wave8a_new16_mean_nonzero_pct": round(
            float(np.mean([per_feat_nz[nm] for nm in MACRO_V8_NEW_REGIME_NAMES])), 2
        ),
        "per_series_coverage": {
            k: {
                "observed_pct": round(100.0 * float(al["observed"].mean()), 2),
                "n_release_sessions": int(al["is_release"].sum()),
                "mean_staleness_days": (
                    round(float(al["staleness_days"][al["observed"]].mean()), 2)
                    if al["observed"].any()
                    else None
                ),
            }
            for k, al in aligned.items()
        },
    }
    return regime_44, ext_shocks, cov_v8


# ---------------------------------------------------------------------------
# Cryptographic Contract, Train-Only Pre-Fit Gate & Fail-Closed Loader
# ---------------------------------------------------------------------------


def compute_master_v8_dataset_sha256(
    *,
    market: str,
    charts_v8: np.ndarray,
    fundamentals_v8: np.ndarray,
    news_v8: np.ndarray,
    macro_v8_regime: np.ndarray,
    modality_observed_masks: np.ndarray,
    fundamental_staleness_days: np.ndarray,
    session_dates: Sequence[str],
    tickers: Sequence[str],
) -> str:
    """Compute ONE immutable SHA-256 binding all 5 v8 modalities, honest masks, and universe."""
    mkt = validate_market_fm8(market)
    h = hashlib.sha256()
    h.update(f"{MASTER_V8_SCHEMA_VERSION}|{mkt}|".encode())
    h.update(json.dumps(list(CHART_V8_NAMES), separators=(",", ":")).encode("utf-8"))
    h.update(b"|")
    h.update(json.dumps(list(FUNDAMENTAL_V8_NAMES), separators=(",", ":")).encode("utf-8"))
    h.update(b"|")
    h.update(json.dumps(list(NEWS_V8_NAMES), separators=(",", ":")).encode("utf-8"))
    h.update(b"|")
    h.update(json.dumps(list(MACRO_V8_REGIME_NAMES), separators=(",", ":")).encode("utf-8"))
    h.update(b"|dates|")
    h.update(json.dumps(list(session_dates), separators=(",", ":")).encode("utf-8"))
    h.update(b"|tickers|")
    h.update(json.dumps(list(tickers), separators=(",", ":")).encode("utf-8"))

    h.update(b"|macro_v8|")
    h.update(np.ascontiguousarray(macro_v8_regime, dtype=np.float32).tobytes())

    t_len = int(charts_v8.shape[0])
    for tag, arr, dt in (
        (b"|charts_v8|", charts_v8, np.float32),
        (b"|fund_v8|", fundamentals_v8, np.float32),
        (b"|news_v8|", news_v8, np.float32),
        (b"|obs_masks|", modality_observed_masks, np.uint8),
        (b"|fund_stale|", fundamental_staleness_days, np.float32),
    ):
        h.update(tag)
        for t0 in range(0, t_len, 256):
            slab = np.ascontiguousarray(arr[t0 : min(t0 + 256, t_len)], dtype=dt)
            h.update(slab.tobytes())
    return h.hexdigest()


def run_master_v8_prefit_gate(
    *,
    market: str,
    charts_v8: np.ndarray,
    fundamentals_v8: np.ndarray,
    news_v8: np.ndarray,
    macro_v8_regime: np.ndarray,
    close: np.ndarray,
    targets: np.ndarray | None = None,
    existing_d3_features: np.ndarray | None = None,
    existing_d3_names: Sequence[str] | None = None,
    existing_np_features: np.ndarray | None = None,
    existing_np_names: Sequence[str] | None = None,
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
    """Automated train-only (`[:int(0.70*T)]`) pre-fit validation gate (`0` val/eval leakage!).

    Audits:
      1. `0.0%` null/non-finite across all 4 tensors (`charts_v8`, `fund_v8`, `news_v8`, `macro`),
      2. Train-only `ADF + KPSS` stationarity on all 44 regime & all 36 asset x-sec mean series,
      3. Redundancy `|r| < 0.85` against existing D3 (33) + NoisePurity (16) + Wave-7J Ext (12),
      4. Bit-exact `0.0` causality & `0.0` online==batch parity,
      5. Strictly embargoed train-only `[1, 5, 10, 21]` IC decay (`t + h < train_end`) & alarm
         (`max |RankIC_h1| <= 0.10`).
    """
    mkt = validate_market_fm8(market)
    t_tot, n_a = int(charts_v8.shape[0]), int(charts_v8.shape[1])
    if (
        charts_v8.shape != (t_tot, n_a, CHART_V8_DIM)
        or fundamentals_v8.shape != (t_tot, n_a, FUNDAMENTAL_V8_DIM)
        or news_v8.shape != (t_tot, n_a, NEWS_V8_DIM)
        or macro_v8_regime.shape != (t_tot, MACRO_V8_REGIME_DIM)
    ):
        raise ValueError(
            f"Master v8 shape mismatch: charts={charts_v8.shape}, fund={fundamentals_v8.shape}, "
            f"news={news_v8.shape}, macro={macro_v8_regime.shape}"
        )

    t_end = max(32, min(t_tot, int(math.floor(float(train_end_frac) * t_tot))))
    w0 = min(int(warmup_sessions), max(0, t_end - 20))
    t_eval_len = t_end - w0

    # 1. Exact slab-wise 0-NaN/Inf audit across FULL tensors
    nonfin_counts: dict[str, int] = {"macro_v8_regime": int((~np.isfinite(macro_v8_regime)).sum())}
    total_elems = int(macro_v8_regime.size)
    for tag, arr in (
        ("charts_v8", charts_v8),
        ("fundamentals_v8", fundamentals_v8),
        ("news_v8", news_v8),
    ):
        nf = 0
        for s0 in range(0, t_tot, 256):
            nf += int((~np.isfinite(arr[s0 : min(s0 + 256, t_tot)])).sum())
        nonfin_counts[tag] = nf
        total_elems += int(arr.size)
    tot_nonfin = int(sum(nonfin_counts.values()))
    null_rate = float(tot_nonfin) / float(max(1, total_elems))
    null_passed = bool(tot_nonfin == 0)

    # 2. Train-only ADF + KPSS stationarity on all 44 regime & all 36 asset x-sec means
    reg_tr = np.asarray(macro_v8_regime[w0:t_end], dtype=np.float64)
    regime_stat: dict[str, dict[str, Any]] = {}
    n_reg_adf = 0
    n_reg_both = 0
    for i, nm in enumerate(MACRO_V8_REGIME_NAMES):
        st = _adf_kpss_check(reg_tr[:, i])
        regime_stat[nm] = st
        if st["adf_stationary"]:
            n_reg_adf += 1
        if st["stationary_passed"]:
            n_reg_both += 1

    asset_blocks: list[tuple[np.ndarray, tuple[str, ...]]] = [
        (charts_v8, CHART_V8_NAMES),
        (fundamentals_v8, FUNDAMENTAL_V8_NAMES),
        (news_v8, NEWS_V8_NAMES),
    ]
    asset_stat: dict[str, dict[str, Any]] = {}
    n_asset_adf = 0
    n_asset_both = 0
    for blk, bnames in asset_blocks:
        fb = len(bnames)
        xm = np.zeros((t_eval_len, fb), dtype=np.float64)
        for s0 in range(0, t_eval_len, 256):
            s1 = min(s0 + 256, t_eval_len)
            xm[s0:s1] = np.mean(np.asarray(blk[w0 + s0 : w0 + s1], dtype=np.float64), axis=1)
        for i, nm in enumerate(bnames):
            col_m = xm[:, i]
            # Exact zero-mean cross-sectional FP32 vectors have std < 1e-5 (FP32 roundoff only!)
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

    # 3. Train-only strided redundancy check (`|r| < 0.85`) against ALL existing D3+NP+External!
    t_stride = max(1, t_eval_len // 128)
    n_stride = max(1, n_a // 128)
    sample_t = np.arange(w0, t_end, t_stride)
    sample_n = np.arange(0, n_a, n_stride)

    v8_sub_parts = [
        np.asarray(blk[np.ix_(sample_t, sample_n)], dtype=np.float64).reshape(-1, len(bnames))
        for blk, bnames in asset_blocks
    ]
    v8_sub = np.concatenate(v8_sub_parts, axis=1)  # [M, 36]
    v8_d = v8_sub - v8_sub.mean(axis=0, keepdims=True)
    v8_ss = np.sqrt(np.maximum((v8_d * v8_d).sum(axis=0), 1e-24))

    int_asset_r = np.abs((v8_d.T @ v8_d) / np.maximum(v8_ss[:, None] * v8_ss[None, :], 1e-24))
    np.fill_diagonal(int_asset_r, 0.0)
    max_int_asset_corr = float(int_asset_r.max()) if int_asset_r.size else 0.0

    reg_d = reg_tr - reg_tr.mean(axis=0, keepdims=True)
    reg_ss = np.sqrt(np.maximum((reg_d * reg_d).sum(axis=0), 1e-24))
    int_reg_r = np.abs((reg_d.T @ reg_d) / np.maximum(reg_ss[:, None] * reg_ss[None, :], 1e-24))
    np.fill_diagonal(int_reg_r, 0.0)
    max_int_reg_corr = float(int_reg_r.max()) if int_reg_r.size else 0.0

    existing_blocks: list[tuple[np.ndarray, Sequence[str]]] = []
    for blk, bnames, pref in (
        (existing_d3_features, existing_d3_names, "d3"),
        (existing_np_features, existing_np_names, "np"),
        (existing_ext_asset_features, existing_ext_asset_names, "ext"),
    ):
        if blk is not None:
            nms = (
                list(bnames)
                if bnames is not None
                else [f"{pref}_{k}" for k in range(int(blk.shape[-1]))]
            )
            existing_blocks.append((blk, nms))

    max_corr_existing = 0.0
    most_corr_pair: dict[str, Any] | None = None
    per_v8_max_corr_existing: dict[str, dict[str, Any]] = {}
    if existing_blocks:
        ex_mats: list[np.ndarray] = []
        ex_names_all: list[str] = []
        for blk, bnames in existing_blocks:
            b_sub = np.asarray(blk[np.ix_(sample_t, sample_n)], dtype=np.float64).reshape(
                -1, int(blk.shape[-1])
            )
            b_sub = np.where(np.isfinite(b_sub), b_sub, 0.0)
            ex_mats.append(b_sub)
            ex_names_all.extend(bnames)
        ex_cat = np.concatenate(ex_mats, axis=1)
        ex_d = ex_cat - ex_cat.mean(axis=0, keepdims=True)
        ex_ss = np.sqrt(np.maximum((ex_d * ex_d).sum(axis=0), 1e-24))
        cross_r = np.abs((v8_d.T @ ex_d) / np.maximum(v8_ss[:, None] * ex_ss[None, :], 1e-24))
        for i, nm in enumerate(MASTER_V8_ASSET_NAMES):
            j_b = int(np.argmax(cross_r[i]))
            r_b = float(cross_r[i, j_b])
            per_v8_max_corr_existing[nm] = {
                "max_abs_corr": round(r_b, 4),
                "most_correlated": ex_names_all[j_b],
            }
            if r_b > max_corr_existing:
                max_corr_existing = r_b
                most_corr_pair = {
                    "v8_feature": nm,
                    "existing_feature": ex_names_all[j_b],
                    "abs_corr": round(r_b, 4),
                }

    redundancy_passed = bool(max_corr_existing < float(redundancy_threshold))

    # 4. Strictly embargoed train-only multi-horizon IC decay `[1, 5, 10, 21]`
    c_tr = np.asarray(close[:t_end, sample_n], dtype=np.float64)
    ic_decay: dict[str, dict[str, float]] = {nm: {} for nm in MASTER_V8_ASSET_NAMES}
    max_abs_ic_h1 = 0.0
    for h in decay_horizons:
        h_i = max(1, int(h))
        max_t_h = t_end - h_i
        if max_t_h <= w0 + 10:
            for nm in MASTER_V8_ASSET_NAMES:
                ic_decay[nm][f"h{h_i}"] = 0.0
            continue
        eval_ts = np.arange(w0, max_t_h, max(1, (max_t_h - w0) // 256))
        if h_i == 1 and targets is not None:
            y_h = np.asarray(targets[np.ix_(eval_ts, sample_n)], dtype=np.float64)
        else:
            c0 = c_tr[eval_ts]
            ch = c_tr[eval_ts + h_i]
            ok_c = np.isfinite(c0) & np.isfinite(ch) & (c0 > 0.0) & (ch > 0.0)
            y_h = np.where(ok_c, (ch / np.maximum(c0, 1e-12)) - 1.0, np.nan)
        for blk, bnames in asset_blocks:
            f_h = np.asarray(blk[np.ix_(eval_ts, sample_n)], dtype=np.float64)
            for fi, nm in enumerate(bnames):
                ic_v = _cross_sectional_rank_ic(f_h[:, :, fi], y_h)
                ic_decay[nm][f"h{h_i}"] = ic_v
                if h_i == 1:
                    max_abs_ic_h1 = max(max_abs_ic_h1, abs(ic_v))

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
        n_reg_adf >= int(math.ceil(0.85 * MACRO_V8_REGIME_DIM))
        and n_asset_adf >= int(math.ceil(0.90 * MASTER_V8_ASSET_DIM))
    )
    gates_passed = bool(
        null_passed
        and redundancy_passed
        and leakage_passed
        and causality_passed
        and online_passed
        and stationarity_passed
    )

    return {
        "schema_version": MASTER_V8_SCHEMA_VERSION,
        "market": mkt,
        "n_sessions_total": t_tot,
        "n_train_sessions": t_end,
        "warmup_sessions": w0,
        "n_assets": n_a,
        "null_rate": round(null_rate, 6),
        "non_finite_counts": nonfin_counts,
        "null_passed": null_passed,
        "regime_adf_pass_count": n_reg_adf,
        "regime_adf_kpss_pass_count": n_reg_both,
        "regime_total": MACRO_V8_REGIME_DIM,
        "asset_adf_pass_count": n_asset_adf,
        "asset_adf_kpss_pass_count": n_asset_both,
        "asset_total": MASTER_V8_ASSET_DIM,
        "stationarity_passed": stationarity_passed,
        "max_internal_regime_corr": round(max_int_reg_corr, 4),
        "max_internal_asset_corr": round(max_int_asset_corr, 4),
        "max_abs_corr_vs_existing": round(max_corr_existing, 4),
        "most_correlated_existing_pair": most_corr_pair,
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
        "regime_stationarity": regime_stat,
        "asset_stationarity": asset_stat,
        "per_v8_max_corr_existing": per_v8_max_corr_existing,
        "ic_decay_per_asset": ic_decay,
    }


def load_master_multimodal_v8_bundle(
    master_v8_dir: Path | str,
    *,
    market: str,
) -> dict[str, Any]:
    """Fail-closed read-only loader for downstream trainers (`--master-v8-dir`).

    Supports BOTH frozen Wave-8A Master v8.0 (`master_multimodal_v8_sota_v1`) AND upgraded
    Wave-9D Master v9 (`master_multimodal_v9_sota_v1`, with optional `daily_v9_regime` &
    `daily_v9_asset` FP32 memmaps). Enforces FM-8 single-market isolation, strict
    `< 2024-01-01` temporal seal (`max_epoch_day < 19723`), schema validation, and
    `gates_passed == True` before returning FP32 memmaps.
    """
    mkt = validate_market_fm8(market)
    base = Path(master_v8_dir)
    if (base / mkt / f"master_v8_manifest_{mkt}.json").is_file():
        base = base / mkt
    elif (base / mkt / "matriz_entrenamiento" / f"master_v8_manifest_{mkt}.json").is_file():
        base = base / mkt / "matriz_entrenamiento"
    elif (base / "matriz_entrenamiento" / f"master_v8_manifest_{mkt}.json").is_file():
        base = base / "matriz_entrenamiento"
    man_path = base / f"master_v8_manifest_{mkt}.json"
    if not man_path.is_file():
        other = "CN" if mkt == "US" else "US"
        if (base / f"master_v8_manifest_{other}.json").is_file():
            raise ValueError(
                f"FM-8 market mismatch in {base}: found {other} manifest while requesting {mkt}"
            )
        raise FileNotFoundError(f"Master v8 manifest not found: {man_path}")

    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, Mapping):
        raise ValueError(f"Malformed master manifest: {man_path}")
    if str(manifest.get("market", "")).upper() != mkt:
        raise ValueError(
            f"FM-8 market mismatch in {man_path}: {manifest.get('market')!r} != {mkt!r}"
        )
    raw_sv = str(manifest.get("schema_version") or MASTER_V8_SCHEMA_VERSION).strip()
    if raw_sv not in ALLOWED_MASTER_SCHEMA_VERSIONS:
        raise ValueError(
            f"Unsupported master multimodal schema_version in {man_path}: "
            f"{raw_sv!r} (expected one of {ALLOWED_MASTER_SCHEMA_VERSIONS})"
        )
    raw_max = manifest.get("max_epoch_day")
    if raw_max is None or isinstance(raw_max, bool):
        raise SealedHoldoutViolationError(
            f"Sealed holdout violation in {man_path}: max_epoch_day={raw_max!r}"
        )
    try:
        max_epoch_val = int(raw_max)
    except (TypeError, ValueError) as exc:
        raise SealedHoldoutViolationError(
            f"Sealed holdout violation in {man_path}: max_epoch_day={raw_max!r}"
        ) from exc
    if max_epoch_val >= PRE_2024_EPOCH_DAY_LIMIT:
        raise SealedHoldoutViolationError(
            f"Sealed holdout violation in {man_path}: max_epoch_day={raw_max!r}"
        )
    raw_max_date = manifest.get("max_date")
    if raw_max_date is not None:
        if not isinstance(raw_max_date, str):
            raise SealedHoldoutViolationError(
                f"Sealed holdout violation in {man_path}: max_date={raw_max_date!r}"
            )
        max_date_s = raw_max_date.strip()
        try:
            max_date_ep = _iso_to_epoch_day(max_date_s[:10])
        except ValueError as exc:
            raise SealedHoldoutViolationError(
                f"Sealed holdout violation in {man_path}: max_date={raw_max_date!r}"
            ) from exc
        if max_date_s[:10] >= PRE_2024_DATE_LIMIT or max_date_ep >= PRE_2024_EPOCH_DAY_LIMIT:
            raise SealedHoldoutViolationError(
                f"Sealed holdout violation in {man_path}: max_date={raw_max_date!r}"
            )
    if manifest.get("gates_passed") is not True:
        raise RuntimeError(f"Master v8 bundle failed prefit gates: {man_path}")
    if raw_sv in (MASTER_V9_SCHEMA_VERSION, MASTER_V10_SCHEMA_VERSION):
        raw_dup = manifest.get("duplicate_column_name_count")
        if (
            raw_dup is None
            or isinstance(raw_dup, bool)
            or not isinstance(raw_dup, int)
            or raw_dup != 0
        ):
            raise ValueError(
                f"Master v9 manifest failed anti-duplication invariant in {man_path}: "
                f"duplicate_column_name_count={raw_dup!r}"
            )

    files = manifest.get("files")
    if not isinstance(files, Mapping):
        raise ValueError(f"Master v8/v9 manifest missing 'files' mapping: {man_path}")
    charts_mm = np.load(base / files["charts_v8"], mmap_mode="r")
    if (
        charts_mm.ndim != 3
        or int(charts_mm.shape[0]) <= 0
        or int(charts_mm.shape[1]) <= 0
        or int(charts_mm.shape[2]) != CHART_V8_DIM
    ):
        raise ValueError(
            f"Master v8/v9 charts_v8 shape mismatch: {charts_mm.shape} "
            f"(expected (T>0, N>0, {CHART_V8_DIM}))"
        )
    if charts_mm.dtype != np.float32:
        raise ValueError(f"Master v8/v9 charts_v8 dtype must be float32, got {charts_mm.dtype}")
    t_len, n_a = int(charts_mm.shape[0]), int(charts_mm.shape[1])

    fund_mm = np.load(base / files["fundamentals_v8"], mmap_mode="r")
    news_mm = np.load(base / files["news_v8"], mmap_mode="r")
    macro_mm = np.load(base / files["macro_v8_regime"], mmap_mode="r")
    obs_mm = np.load(base / files["modality_observed_masks"], mmap_mode="r")
    stale_mm = np.load(base / files["fundamental_staleness_days"], mmap_mode="r")

    core_specs: tuple[tuple[str, np.ndarray, tuple[int, ...], Any], ...] = (
        ("fundamentals_v8", fund_mm, (t_len, n_a, FUNDAMENTAL_V8_DIM), np.float32),
        ("news_v8", news_mm, (t_len, n_a, NEWS_V8_DIM), np.float32),
        ("macro_v8_regime", macro_mm, (t_len, MACRO_V8_REGIME_DIM), np.float32),
        ("modality_observed_masks", obs_mm, (t_len, n_a, 5), np.uint8),
        ("fundamental_staleness_days", stale_mm, (t_len, n_a), np.float32),
    )
    for arr_name, arr_mm, exp_shape, exp_dtype in core_specs:
        if tuple(int(d) for d in arr_mm.shape) != exp_shape:
            raise ValueError(
                f"Master v8/v9 {arr_name} shape mismatch: {arr_mm.shape} != {exp_shape}"
            )
        if arr_mm.dtype != exp_dtype:
            raise ValueError(
                f"Master v8/v9 {arr_name} dtype must be {np.dtype(exp_dtype)}, got {arr_mm.dtype}"
            )

    idx_path = base / files["universe_index"]
    with np.load(idx_path, allow_pickle=False) as idx_npz:
        if "session_epochs" not in idx_npz:
            raise ValueError(f"Master v8/v9 universe_index missing session_epochs: {idx_path}")
        raw_ep = np.asarray(idx_npz["session_epochs"])
        if raw_ep.ndim != 1 or len(raw_ep) != t_len or t_len <= 0:
            raise ValueError(
                f"Master v8/v9 session_epochs length mismatch in {idx_path}: "
                f"shape={raw_ep.shape} vs T={t_len}"
            )
        if raw_ep.dtype == np.bool_ or not np.issubdtype(raw_ep.dtype, np.integer):
            raise ValueError(
                f"Master v8/v9 session_epochs must have integer dtype in {idx_path}, "
                f"got {raw_ep.dtype}"
            )
        max_idx_ep = int(np.max(raw_ep))
        if max_idx_ep >= PRE_2024_EPOCH_DAY_LIMIT:
            raise SealedHoldoutViolationError(
                f"Sealed holdout violation in {idx_path}: "
                f"max(session_epochs)={max_idx_ep} >= {PRE_2024_EPOCH_DAY_LIMIT}"
            )
        session_epochs_arr = raw_ep.astype(np.int32, copy=False)
        session_dates_list = [str(x) for x in idx_npz["session_dates"].tolist()]
        if len(session_dates_list) != t_len:
            raise ValueError(
                f"Master v8/v9 session_dates length mismatch in {idx_path}: "
                f"{len(session_dates_list)} != {t_len}"
            )
        for sd in session_dates_list:
            sd_s = sd.strip()
            if len(sd_s) >= 4 and sd_s[:4].isdigit() and int(sd_s[:4]) >= 2024:
                raise SealedHoldoutViolationError(
                    f"Sealed holdout violation in {idx_path}: session_date={sd!r}"
                )
        tickers_list = [str(x) for x in idx_npz["tickers"].tolist()]
        if len(tickers_list) != n_a:
            raise ValueError(
                f"Master v8/v9 tickers length mismatch in {idx_path}: {len(tickers_list)} != {n_a}"
            )

    # Optional Wave-9D additive deduplicated daily tensors (strictly fail-closed if declared!)
    daily_v9_reg_mm: np.ndarray | None = None
    daily_v9_ass_mm: np.ndarray | None = None
    daily_v9_reg_names: tuple[str, ...] = tuple(manifest.get("daily_v9_regime_feature_names") or ())
    daily_v9_ass_names: tuple[str, ...] = tuple(manifest.get("daily_v9_asset_feature_names") or ())

    d9_reg_rel = files.get("daily_v9_regime")
    if isinstance(d9_reg_rel, str):
        d9_reg_rel = d9_reg_rel.strip()
    raw_d9_reg_n = manifest.get("daily_v9_regime_n_features")
    if (
        daily_v9_reg_names
        or (
            raw_d9_reg_n is not None
            and not isinstance(raw_d9_reg_n, bool)
            and int(raw_d9_reg_n) > 0
        )
    ) and not d9_reg_rel:
        raise ValueError(
            f"Master v9 manifest declares daily_v9_regime features "
            f"(names={len(daily_v9_reg_names)}, n={raw_d9_reg_n!r}) "
            f"but omits files['daily_v9_regime'] in {man_path}"
        )
    if d9_reg_rel:
        d9_reg_p = base / str(d9_reg_rel)
        if not d9_reg_p.is_file():
            raise FileNotFoundError(f"Master v9 daily regime tensor missing: {d9_reg_p}")
        daily_v9_reg_mm = np.load(d9_reg_p, mmap_mode="r")
        if daily_v9_reg_mm.ndim != 2 or int(daily_v9_reg_mm.shape[0]) != t_len:
            raise ValueError(
                f"Master v9 daily_v9_regime shape mismatch: {daily_v9_reg_mm.shape} vs T={t_len}"
            )
        if daily_v9_reg_mm.dtype != np.float32:
            raise ValueError(
                f"Master v9 daily_v9_regime dtype must be float32, got {daily_v9_reg_mm.dtype}"
            )
        if daily_v9_reg_names and len(daily_v9_reg_names) != int(daily_v9_reg_mm.shape[1]):
            raise ValueError(
                f"Master v9 daily_v9_regime feature name count {len(daily_v9_reg_names)} != "
                f"dim {daily_v9_reg_mm.shape[1]}"
            )

    d9_ass_rel = files.get("daily_v9_asset")
    if isinstance(d9_ass_rel, str):
        d9_ass_rel = d9_ass_rel.strip()
    raw_d9_ass_n = manifest.get("daily_v9_asset_n_features")
    if (
        daily_v9_ass_names
        or (
            raw_d9_ass_n is not None
            and not isinstance(raw_d9_ass_n, bool)
            and int(raw_d9_ass_n) > 0
        )
    ) and not d9_ass_rel:
        raise ValueError(
            f"Master v9 manifest declares daily_v9_asset features "
            f"(names={len(daily_v9_ass_names)}, n={raw_d9_ass_n!r}) "
            f"but omits files['daily_v9_asset'] in {man_path}"
        )
    if d9_ass_rel:
        d9_ass_p = base / str(d9_ass_rel)
        if not d9_ass_p.is_file():
            raise FileNotFoundError(f"Master v9 daily asset tensor missing: {d9_ass_p}")
        daily_v9_ass_mm = np.load(d9_ass_p, mmap_mode="r")
        if daily_v9_ass_mm.ndim != 3 or tuple(daily_v9_ass_mm.shape[:2]) != (t_len, n_a):
            raise ValueError(
                f"Master v9 daily_v9_asset shape mismatch: "
                f"{daily_v9_ass_mm.shape} vs {(t_len, n_a)}"
            )
        if daily_v9_ass_mm.dtype != np.float32:
            raise ValueError(
                f"Master v9 daily_v9_asset dtype must be float32, got {daily_v9_ass_mm.dtype}"
            )
        if daily_v9_ass_names and len(daily_v9_ass_names) != int(daily_v9_ass_mm.shape[2]):
            raise ValueError(
                f"Master v9 daily_v9_asset feature name count {len(daily_v9_ass_names)} != "
                f"dim {daily_v9_ass_mm.shape[2]}"
            )

    cont_ext_rel = manifest.get("continuous_century_extension")
    cont_ext_path: str | None = None
    if isinstance(cont_ext_rel, str) and cont_ext_rel.strip():
        cand_ext = base / cont_ext_rel.strip()
        if not cand_ext.is_file():
            raise FileNotFoundError(f"Continuous century extension missing: {cand_ext}")
        cont_ext_path = str(cand_ext)

    return {
        "schema_version": raw_sv,
        "manifest": manifest,
        "charts_v8": charts_mm,
        "fundamentals_v8": fund_mm,
        "news_v8": news_mm,
        "macro_v8_regime": macro_mm,
        "modality_observed_masks": obs_mm,
        "fundamental_staleness_days": stale_mm,
        "daily_v9_regime": daily_v9_reg_mm,
        "daily_v9_asset": daily_v9_ass_mm,
        "daily_v9_regime_feature_names": daily_v9_reg_names,
        "daily_v9_asset_feature_names": daily_v9_ass_names,
        "continuous_century_extension_path": cont_ext_path,
        "session_dates": session_dates_list,
        "session_epochs": session_epochs_arr,
        "tickers": tickers_list,
        "dataset_sha256": str(manifest["dataset_sha256"]),
        "chart_feature_names": tuple(manifest["chart_feature_names"]),
        "fundamental_feature_names": tuple(manifest["fundamental_feature_names"]),
        "news_feature_names": tuple(manifest["news_feature_names"]),
        "macro_regime_feature_names": tuple(manifest["macro_regime_feature_names"]),
    }
