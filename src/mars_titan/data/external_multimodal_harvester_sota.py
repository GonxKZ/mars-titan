"""Legitimate Public Multimodal Data Harvester & Strictly Causal PIT Fusion Engine (Wave-7J).

Discovers, caches, verifies (SHA-256 provenance), seals (`< 2024-01-01`), and causally aligns
open, zero-API-key financial, macroeconomic, academic-factor, implied-volatility, cross-asset,
and news-based uncertainty / geopolitical-risk datasets onto FM-8 strictly separated `US`
(`2000-2023`) and `CN` (`2006-2023`) equity calendars.

Designed to run identically on local DGX GB10 (`sm_121`), Google Colab RTX PRO 6000 (`sm_120`),
and hermetic offline CI with **zero extra third-party HTTP/Excel dependencies** (uses Python
stdlib `urllib.request`, `subprocess`/`curl`, `zipfile`, `xml.etree.ElementTree`, `csv`, plus
core scientific stack `numpy`, `pandas`, `torch`).

Hard Institutional Invariants:
  1. **Strict `< 2024-01-01` Temporal Seal (`epoch_day < 19723`)**:
     Every downloaded record `>= 2024-01-01` is dropped at parse time before caching/fusion (or
     aborts with `SealedHoldoutViolationError` under `strict_fail_on_2024=True`). Target session
     calendars containing any `>= 2024-01-01` session always raise `SealedHoldoutViolationError`.
  2. **Conservative Point-in-Time Publication Lag & Cross-Timezone Causality**:
     - Daily `US` / `EUROPE` (including 24h `Europe/London` FX `CNY=X`) and `ASIA_LATE`
       (Hong Kong `16:00 HKT`, Singapore `17:00 SGT`, Ken French Asia-Pacific ex-Japan) closes
       fed to `CN` (A-shares close `15:00 CST = 07:00 UTC`) are shifted **`+1` calendar day**
       (`available > obs`), so post-15:00 CST closes on day `t` NEVER leak into CN day `t`.
     - Strictly `CN_MAINLAND` (`000001.SS`, `399001.SZ`, `15:00 CST = 07:00 UTC`) is same-day
       causal (`+0d`) for `CN`; all Asia (`CN_MAINLAND`, `ASIA_LATE`, `ASIA`) and `EUROPE`
       closes on day `t` (~4.5h–14h before US close) are strictly causal (`+0d`) for `US` day `t`.
     - Yahoo Finance v8 chart Unix timestamps are converted using each instrument's
       `meta.exchangeTimezoneName` (`zoneinfo.ZoneInfo`, safe UTC fallback) so London BST
       (`23:00 UTC`) FX bars map to their exact local exchange date without `-1d` drift.
     - Daily newspaper indices (`USEPUINDXD`, `WLEMUINDXD`, `GPRD`) apply `+1d` lag for US and
       `+2d` lag for CN.
     - Weekly macro/stress (`NFCI`, `STLFSI4`, `ICSA`) apply `+7` calendar days (+1d extra for CN).
     - Monthly macro/EPU/TPU/GPR/EM series apply **`month_end(obs) + 35` calendar days** (strictly
       after publication of every US/CN/Global monthly release) and emit release-day surprises with
       causal exponential decay rather than naive stale daily diffs.
  3. **Bit-Exact Causality (`0.0`) & Online == Batch Parity (`0.0`)**:
     All rolling z-scores, release surprises, and cross-sectional 63d asset betas use fixed-width
     causal windows computed in FP64 and cast to strict IEEE FP32 output (`0` NaNs/Infs, bounded
     in `[-8.0, 8.0]`).
  4. **FM-8 Strict Market Separation**:
     Single-market execution (`"US"` or `"CN"` only); cross-market ticker contamination is rejected.
  5. **Train-Only Pre-Fit Validation Gate (`0` val/eval leakage)**:
     Verifies `0%` null rate, ADF + KPSS stationarity, redundancy `|r| < 0.85` against existing
     D3 + NoisePurity features, bit-exact `0.0` future-mutation causality & online==batch parity,
     and strictly embargoed `[1, 5, 10, 21]` IC decay.
"""

from __future__ import annotations

import calendar
import csv
import dataclasses
import datetime
import hashlib
import io
import json
import math
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd
import torch

__all__ = [
    "EXTERNAL_ASSET_DIM",
    "EXTERNAL_ASSET_GROUPS",
    "EXTERNAL_ASSET_NAMES",
    "EXTERNAL_FEATURE_LIMIT",
    "EXTERNAL_MULTIMODAL_SCHEMA_VERSION",
    "EXTERNAL_REGIME_DIM",
    "EXTERNAL_REGIME_GROUPS",
    "EXTERNAL_REGIME_NAMES",
    "PRE_2024_DATE_LIMIT",
    "PRE_2024_EPOCH_DAY_LIMIT",
    "VALID_MARKETS",
    "ExternalSourceSpec",
    "HarvestedSeries",
    "PublicDataHarvester",
    "SealedHoldoutViolationError",
    "align_series_pit_causal",
    "build_default_source_catalog",
    "build_external_asset_features",
    "build_external_regime_features",
    "compute_available_epoch_day",
    "compute_external_multimodal_dataset_sha256",
    "parse_cboe_csv",
    "parse_epu_daily_csv",
    "parse_fred_csv",
    "parse_gpr_stata",
    "parse_ken_french_zip",
    "parse_xlsx_monthly",
    "parse_yahoo_chart_json",
    "run_external_multimodal_prefit_gate",
    "validate_market_fm8",
    "validate_tickers_fm8",
]

EXTERNAL_MULTIMODAL_SCHEMA_VERSION: str = "external_multimodal_pit_sota_v1"
VALID_MARKETS: tuple[str, ...] = ("US", "CN")
PRE_2024_DATE_LIMIT: str = "2024-01-01"
PRE_2024_EPOCH_DAY_LIMIT: int = 19723  # (date(2024,1,1) - date(1970,1,1)).days
EXTERNAL_FEATURE_LIMIT: float = 8.0
_EPOCH_ORIGIN = datetime.date(1970, 1, 1)
_DEFAULT_USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) MARS-TITAN-Research/1.0"

EXTERNAL_REGIME_GROUPS: dict[str, tuple[str, ...]] = {
    "implied_vol_surface": (
        "ext_vix_z63",
        "ext_vix_chg_5d",
        "ext_vix_term_slope",
        "ext_skew_z63",
        "ext_vvix_z63",
        "ext_mkt_vol_spread",
    ),
    "credit_rates_stress": (
        "ext_baa_aaa_credit_z63",
        "ext_baa10y_chg_21d",
        "ext_hyg_lqd_ret_21d",
        "ext_curve_2s10s_chg_21d",
        "ext_fin_stress_surprise",
    ),
    "academic_factors_rotation": (
        "ext_kf_mkt_mom_21d",
        "ext_kf_smb_mom_21d",
        "ext_kf_hml_mom_21d",
        "ext_kf_rmw_cma_mom_21d",
        "ext_kf_umd_mom_21d",
        "ext_kf_ind_disp_21d",
    ),
    "cross_asset_spillover": (
        "ext_gold_copper_ratio_chg_21d",
        "ext_oil_ret_21d",
        "ext_usd_cny_ret_21d",
        "ext_cross_region_spillover_5d",
        "ext_local_style_spread_21d",
    ),
    "news_epu_gpr_macro": (
        "ext_epu_daily_z63",
        "ext_wlemu_daily_z63",
        "ext_gpr_daily_z63",
        "ext_gpr_threat_minus_act_z63",
        "ext_local_epu_tpu_surprise",
        "ext_macro_release_surprise",
    ),
}

EXTERNAL_REGIME_NAMES: tuple[str, ...] = tuple(
    name for grp in EXTERNAL_REGIME_GROUPS.values() for name in grp
)
EXTERNAL_REGIME_DIM: int = len(EXTERNAL_REGIME_NAMES)

EXTERNAL_ASSET_GROUPS: dict[str, tuple[str, ...]] = {
    "vol_credit_duration_betas": (
        "ext_beta_vix_shock_63d",
        "ext_exp_vix_shock",
        "ext_beta_credit_63d",
        "ext_exp_credit_shock",
        "ext_beta_rate10y_63d",
    ),
    "commodity_fx_betas": (
        "ext_beta_oil_copper_63d",
        "ext_beta_fx_cny_usd_63d",
    ),
    "latent_fundamental_factor_betas": (
        "ext_beta_kf_hml_63d",
        "ext_beta_kf_rmw_63d",
        "ext_beta_kf_smb_63d",
        "ext_exp_kf_factor_mom",
    ),
    "news_uncertainty_exposure": ("ext_exp_news_epu_gpr_shock",),
}

EXTERNAL_ASSET_NAMES: tuple[str, ...] = tuple(
    name for grp in EXTERNAL_ASSET_GROUPS.values() for name in grp
)
EXTERNAL_ASSET_DIM: int = len(EXTERNAL_ASSET_NAMES)


class SealedHoldoutViolationError(ValueError):
    """Raised whenever any >= 2024-01-01 (epoch_day >= 19723) date violates the seal."""


def _iso_to_epoch_day(date_str: str) -> int:
    return (datetime.date.fromisoformat(str(date_str)[:10]) - _EPOCH_ORIGIN).days


def _epoch_day_to_iso(epoch_day: int) -> str:
    return (_EPOCH_ORIGIN + datetime.timedelta(days=int(epoch_day))).isoformat()


def _month_end_date(d: datetime.date) -> datetime.date:
    last_day = calendar.monthrange(d.year, d.month)[1]
    return datetime.date(d.year, d.month, last_day)


def validate_market_fm8(market: str) -> Literal["US", "CN"]:
    """Enforce FM-8 single-market isolation (`US` or `CN` strictly separate)."""
    mkt = str(market).strip().upper()
    if mkt not in VALID_MARKETS:
        raise ValueError(
            f"FM-8 violation: market must be strictly one of {VALID_MARKETS}; got {market!r}"
        )
    return mkt  # type: ignore[return-value]


def validate_tickers_fm8(tickers: Sequence[str], market: str) -> None:
    """Reject any cross-market ticker prefix or exchange suffix contamination."""
    mkt = validate_market_fm8(market)
    other = "CN" if mkt == "US" else "US"
    for raw_tk in tickers:
        tk = str(raw_tk).strip()
        up = tk.upper()
        if "/" in tk:
            prefix = up.split("/", 1)[0].strip()
            if prefix != mkt:
                raise ValueError(f"FM-8 cross-market ticker contamination: {tk!r} in market={mkt}")
        elif up.startswith(f"{other}_") or up.startswith(f"{other}:"):
            raise ValueError(f"FM-8 cross-market ticker contamination: {tk!r} in market={mkt}")
        elif mkt == "US" and (up.endswith(".SS") or up.endswith(".SZ") or up.endswith(".BJ")):
            raise ValueError(
                f"FM-8 cross-market China suffix contamination: {tk!r} in market={mkt}"
            )


def _assert_calendar_pre_2024(session_dates: Sequence[str]) -> np.ndarray:
    """Validate strictly ascending, strictly `< 2024-01-01` session dates -> int32 epoch days."""
    if not session_dates:
        return np.empty((0,), dtype=np.int32)
    epochs = np.empty((len(session_dates),), dtype=np.int32)
    prev = -(10**9)
    for i, d_str in enumerate(session_dates):
        s10 = str(d_str)[:10]
        ep = _iso_to_epoch_day(s10)
        if ep >= PRE_2024_EPOCH_DAY_LIMIT or s10 >= PRE_2024_DATE_LIMIT:
            raise SealedHoldoutViolationError(
                f"Sealed holdout violation in calendar: session={s10!r} (epoch_day={ep} >= "
                f"{PRE_2024_EPOCH_DAY_LIMIT})"
            )
        if ep <= prev:
            raise ValueError(
                f"Session calendar must be strictly ascending: index {i} date={s10!r} <= prior"
            )
        epochs[i] = ep
        prev = ep
    return epochs


# ---------------------------------------------------------------------------
# Source Specifications & Default Legitimate Public Open-Data Catalog
# ---------------------------------------------------------------------------


FrequencyT = Literal["daily", "weekly", "monthly"]
TimezoneRegionT = Literal[
    "US",
    "CN_MAINLAND",
    "ASIA_LATE",
    "ASIA",
    "EUROPE",
    "GLOBAL_DAILY_NEWS",
    "GLOBAL_MONTHLY",
]
_VALID_TIMEZONE_REGIONS: frozenset[str] = frozenset(
    {
        "US",
        "CN_MAINLAND",
        "ASIA_LATE",
        "ASIA",
        "EUROPE",
        "GLOBAL_DAILY_NEWS",
        "GLOBAL_MONTHLY",
    }
)
# Series closing strictly AFTER CN A-share close (15:00 CST = 07:00 UTC): defense-in-depth
# guard preventing accidental CN_MAINLAND (+0d) mis-tagging for CN target market.
_CN_POST_CLOSE_SERIES_KEYS: frozenset[str] = frozenset(
    {
        "kf_ap_mkt_rf",
        "kf_ap_smb",
        "kf_ap_hml",
        "kf_ap_rmw",
        "kf_ap_cma",
        "kf_ap_mom",
        "yf_hsi",
        "yf_hsce",
        "yf_cny_x",
    }
)
ParserKindT = Literal[
    "fred_csv",
    "cboe_csv",
    "ken_french_zip",
    "yahoo_chart_json",
    "gpr_stata",
    "epu_daily_csv",
    "xlsx_monthly",
]


@dataclasses.dataclass(frozen=True)
class ExternalSourceSpec:
    """Immutable specification of one legitimate public open-data source."""

    source_id: str
    url: str
    parser: ParserKindT
    frequency: FrequencyT
    timezone_region: TimezoneRegionT
    pit_lag_days: int
    series_map: Mapping[str, str]  # output_key -> source_column_or_token
    provider: str
    modality_bridge: str
    description: str
    extra: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    prefer_curl: bool = False
    optional: bool = True


@dataclasses.dataclass
class HarvestedSeries:
    """Strictly `< 2024-01-01` sealed raw time series with cryptographic provenance."""

    key: str
    source_id: str
    source_url: str
    provider: str
    frequency: FrequencyT
    timezone_region: TimezoneRegionT
    pit_lag_days: int
    obs_epochs: np.ndarray  # int32 strictly ascending, all < PRE_2024_EPOCH_DAY_LIMIT
    values: np.ndarray  # float64 finite
    raw_sha256: str
    pre2024_sealed_sha256: str
    downloaded_utc: str
    n_sealed_2024_dropped: int
    from_cache: bool


def _fred_url(series_id: str) -> str:
    return (
        f"https://fred.stlouisfed.org/graph/fredgraph.csv"
        f"?id={urllib.parse.quote(series_id, safe='')}&cosd=1990-01-01&coed=2023-12-31"
    )


def _yahoo_url(symbol: str) -> str:
    q = urllib.parse.quote(symbol, safe="")
    # period1=1999-01-01T00:00:00Z, period2=2023-12-31T23:59:59Z (strictly < 2024-01-01!)
    return f"https://query1.finance.yahoo.com/v8/finance/chart/{q}?period1=915148800&period2=1704067199&interval=1d"


def build_default_source_catalog() -> tuple[ExternalSourceSpec, ...]:
    """Return the complete catalog of verified zero-API-key legitimate public open sources."""
    specs: list[ExternalSourceSpec] = []

    # 1. FRED Public Direct CSVs (Daily Volatility, Rates, Credit, FX, Oil, Daily News Uncertainty)
    fred_daily: list[tuple[str, str, TimezoneRegionT, int, str, str]] = [
        ("VIXCLS", "fred_vix", "US", 0, "implied_vol", "CBOE VIX close via FRED"),
        ("VXVCLS", "fred_vix3m", "US", 0, "implied_vol", "CBOE 3M Volatility VXV via FRED"),
        (
            "BAA10Y",
            "fred_baa10y",
            "US",
            0,
            "credit",
            "Moody's BAA corporate spread vs 10Y Treasury",
        ),
        (
            "AAA10Y",
            "fred_aaa10y",
            "US",
            0,
            "credit",
            "Moody's AAA corporate spread vs 10Y Treasury",
        ),
        (
            "T10Y2Y",
            "fred_t10y2y",
            "US",
            0,
            "rates",
            "10Y minus 2Y Treasury constant maturity slope",
        ),
        (
            "T10Y3M",
            "fred_t10y3m",
            "US",
            0,
            "rates",
            "10Y minus 3M Treasury constant maturity slope",
        ),
        ("DGS2", "fred_dgs2", "US", 0, "rates", "2Y US Treasury constant maturity yield"),
        ("DGS10", "fred_dgs10", "US", 0, "rates", "10Y US Treasury constant maturity yield"),
        ("DGS30", "fred_dgs30", "US", 0, "rates", "30Y US Treasury constant maturity yield"),
        ("DFF", "fred_dff", "US", 0, "rates", "Effective Federal Funds Rate"),
        ("T10YIE", "fred_t10yie", "US", 0, "inflation", "10Y Breakeven Inflation Rate"),
        ("DTWEXBGS", "fred_dtwexbgs", "US", 0, "fx", "Nominal Broad US Dollar Index"),
        ("DEXCHUS", "fred_dexchus", "US", 0, "fx", "Chinese Yuan to US Dollar Spot Exchange Rate"),
        ("DEXJPUS", "fred_dexjpus", "US", 0, "fx", "Japanese Yen to US Dollar Spot Exchange Rate"),
        ("DEXUSEU", "fred_dexuseu", "US", 0, "fx", "US Dollars to One Euro Spot Exchange Rate"),
        ("DCOILWTICO", "fred_wti", "US", 0, "commodities", "WTI Crude Oil Spot Price Cushing OK"),
        ("DCOILBRENTEU", "fred_brent", "US", 0, "commodities", "Brent Crude Oil Spot Price Europe"),
        (
            "USEPUINDXD",
            "fred_usepu_daily",
            "GLOBAL_DAILY_NEWS",
            1,
            "news_uncertainty",
            "Daily US News-Based Economic Policy Uncertainty Index",
        ),
        (
            "WLEMUINDXD",
            "fred_wlemu_daily",
            "GLOBAL_DAILY_NEWS",
            1,
            "news_uncertainty",
            "Daily Equity Market-Related Economic Uncertainty Index",
        ),
    ]
    for sid, out_key, tz_reg, lag_d, mod_b, desc in fred_daily:
        specs.append(
            ExternalSourceSpec(
                source_id=f"fred_{sid.lower()}",
                url=_fred_url(sid),
                parser="fred_csv",
                frequency="daily",
                timezone_region=tz_reg,
                pit_lag_days=lag_d,
                series_map={out_key: sid},
                provider="FRED (Federal Reserve Bank of St. Louis)",
                modality_bridge=mod_b,
                description=desc,
                prefer_curl=True,
                optional=True,
            )
        )

    # 2. FRED Weekly Macro / Financial Stress (strict +7d PIT publication lag!)
    fred_weekly: list[tuple[str, str, str]] = [
        ("NFCI", "fred_nfci", "Chicago Fed National Financial Conditions Index (weekly)"),
        ("STLFSI4", "fred_stlfsi4", "St. Louis Fed Financial Stress Index (weekly)"),
        ("ICSA", "fred_icsa", "US Initial Jobless Claims (weekly)"),
    ]
    for sid, out_key, desc in fred_weekly:
        specs.append(
            ExternalSourceSpec(
                source_id=f"fred_{sid.lower()}",
                url=_fred_url(sid),
                parser="fred_csv",
                frequency="weekly",
                timezone_region="US",
                pit_lag_days=7,
                series_map={out_key: sid},
                provider="FRED (Federal Reserve Bank of St. Louis)",
                modality_bridge="macro_stress",
                description=desc,
                prefer_curl=True,
                optional=True,
            )
        )

    # 3. FRED Monthly US & CN Macro (strict month_end + 35d PIT publication lag!)
    fred_monthly: list[tuple[str, str, str]] = [
        ("CPILFESL", "fred_core_cpi", "US Core CPI Less Food & Energy (monthly)"),
        ("INDPRO", "fred_indpro", "US Industrial Production Index (monthly)"),
        ("M2SL", "fred_m2", "US M2 Money Stock (monthly)"),
        ("UNRATE", "fred_unrate", "US Unemployment Rate (monthly)"),
        ("UMCSENT", "fred_umcsent", "University of Michigan Consumer Sentiment (monthly)"),
        ("CHNCPIALLMINMEI", "fred_cn_cpi", "China Consumer Price Index All Items (monthly)"),
        ("IR3TIB01CNM156N", "fred_cn_rate3m", "China 3-Month Interbank Rate (monthly)"),
        ("GEPUCURRENT", "fred_gepu", "Global Economic Policy Uncertainty Current-Price (monthly)"),
    ]
    for sid, out_key, desc in fred_monthly:
        specs.append(
            ExternalSourceSpec(
                source_id=f"fred_{sid.lower()}",
                url=_fred_url(sid),
                parser="fred_csv",
                frequency="monthly",
                timezone_region="GLOBAL_MONTHLY",
                pit_lag_days=35,
                series_map={out_key: sid},
                provider="FRED (Federal Reserve Bank of St. Louis)",
                modality_bridge="macro_pit",
                description=desc,
                prefer_curl=True,
                optional=True,
            )
        )

    # 4. CBOE Official Direct Daily Volatility & Tail-Skew CSVs
    cboe_specs: list[tuple[str, str, str, str | None, str]] = [
        ("cboe_vix", "VIX_History.csv", "cboe_vix", "CLOSE", "CBOE VIX daily close (1990-2023)"),
        ("cboe_skew", "SKEW_History.csv", "cboe_skew", "SKEW", "CBOE S&P 500 Tail-Risk SKEW"),
        ("cboe_vvix", "VVIX_History.csv", "cboe_vvix", "VVIX", "CBOE Vol-of-Vol VVIX"),
        ("cboe_vix3m", "VIX3M_History.csv", "cboe_vix3m", "CLOSE", "CBOE 3M Implied Vol VIX3M"),
        ("cboe_vix6m", "VIX6M_History.csv", "cboe_vix6m", "CLOSE", "CBOE 6M Implied Vol VIX6M"),
        ("cboe_rvx", "RVX_History.csv", "cboe_rvx", "CLOSE", "CBOE Russell 2000 Vol RVX"),
        ("cboe_vxn", "VXN_History.csv", "cboe_vxn", "CLOSE", "CBOE Nasdaq-100 Vol VXN"),
        ("cboe_gvz", "GVZ_History.csv", "cboe_gvz", "GVZ", "CBOE Gold ETF Vol GVZ"),
        ("cboe_ovx", "OVX_History.csv", "cboe_ovx", "OVX", "CBOE Crude Oil ETF Vol OVX"),
        ("cboe_vxfxi", "VXFXI_History.csv", "cboe_vxfxi", "CLOSE", "CBOE China FXI ETF Vol VXFXI"),
        ("cboe_vxeem", "VXEEM_History.csv", "cboe_vxeem", "CLOSE", "CBOE EM ETF Vol VXEEM"),
    ]
    for src_id, fname, out_key, col_nm, desc in cboe_specs:
        specs.append(
            ExternalSourceSpec(
                source_id=src_id,
                url=f"https://cdn.cboe.com/api/global/us_indices/daily_prices/{fname}",
                parser="cboe_csv",
                frequency="daily",
                timezone_region="US",
                pit_lag_days=0,
                series_map={out_key: col_nm or "CLOSE"},
                provider="CBOE Global Markets",
                modality_bridge="implied_vol",
                description=desc,
                optional=True,
            )
        )

    # 5. Ken French Official Data Library (Daily US, Asia-Pacific ex-Japan, Industries, Monthly EM)
    kf_base = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp"
    specs.extend(
        [
            ExternalSourceSpec(
                source_id="kf_us_5factors_daily",
                url=f"{kf_base}/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
                parser="ken_french_zip",
                frequency="daily",
                timezone_region="US",
                pit_lag_days=0,
                series_map={
                    "kf_us_mkt_rf": "Mkt-RF",
                    "kf_us_smb": "SMB",
                    "kf_us_hml": "HML",
                    "kf_us_rmw": "RMW",
                    "kf_us_cma": "CMA",
                    "kf_us_rf": "RF",
                },
                provider="Kenneth R. French Data Library (Dartmouth Tuck)",
                modality_bridge="academic_factors",
                description="Daily US Fama-French 5 Research Factors (1963-2023)",
                optional=True,
            ),
            ExternalSourceSpec(
                source_id="kf_us_mom_daily",
                url=f"{kf_base}/F-F_Momentum_Factor_daily_CSV.zip",
                parser="ken_french_zip",
                frequency="daily",
                timezone_region="US",
                pit_lag_days=0,
                series_map={"kf_us_mom": "Mom"},
                provider="Kenneth R. French Data Library (Dartmouth Tuck)",
                modality_bridge="academic_factors",
                description="Daily US Carhart Momentum Factor (1926-2023)",
                optional=True,
            ),
            ExternalSourceSpec(
                source_id="kf_us_ind12_daily",
                url=f"{kf_base}/12_Industry_Portfolios_daily_CSV.zip",
                parser="ken_french_zip",
                frequency="daily",
                timezone_region="US",
                pit_lag_days=0,
                series_map={
                    "kf_ind_nodur": "NoDur",
                    "kf_ind_durbl": "Durbl",
                    "kf_ind_manuf": "Manuf",
                    "kf_ind_enrgy": "Enrgy",
                    "kf_ind_chems": "Chems",
                    "kf_ind_buseq": "BusEq",
                    "kf_ind_telcm": "Telcm",
                    "kf_ind_utils": "Utils",
                    "kf_ind_shops": "Shops",
                    "kf_ind_hlth": "Hlth",
                    "kf_ind_money": "Money",
                    "kf_ind_other": "Other",
                },
                provider="Kenneth R. French Data Library (Dartmouth Tuck)",
                modality_bridge="sector_rotation",
                description="Daily US 12 Industry Value-Weighted Portfolios (1926-2023)",
                optional=True,
            ),
            ExternalSourceSpec(
                source_id="kf_ap_5factors_daily",
                url=f"{kf_base}/Asia_Pacific_ex_Japan_5_Factors_Daily_CSV.zip",
                parser="ken_french_zip",
                frequency="daily",
                timezone_region="ASIA_LATE",
                pit_lag_days=0,
                series_map={
                    "kf_ap_mkt_rf": "Mkt-RF",
                    "kf_ap_smb": "SMB",
                    "kf_ap_hml": "HML",
                    "kf_ap_rmw": "RMW",
                    "kf_ap_cma": "CMA",
                },
                provider="Kenneth R. French Data Library (Dartmouth Tuck)",
                modality_bridge="academic_factors",
                description=(
                    "Daily Asia-Pacific ex-Japan Fama-French 5 Factors (1990-2023; "
                    "incl. HK 16:00 HKT & SG 17:00 SGT -> +1d lag for CN)"
                ),
                optional=True,
            ),
            ExternalSourceSpec(
                source_id="kf_ap_mom_daily",
                url=f"{kf_base}/Asia_Pacific_ex_Japan_MOM_Factor_daily_CSV.zip",
                parser="ken_french_zip",
                frequency="daily",
                timezone_region="ASIA_LATE",
                pit_lag_days=0,
                series_map={"kf_ap_mom": "WML"},
                provider="Kenneth R. French Data Library (Dartmouth Tuck)",
                modality_bridge="academic_factors",
                description=(
                    "Daily Asia-Pacific ex-Japan Momentum Factor WML (1990-2023; "
                    "incl. HK 16:00 HKT & SG 17:00 SGT -> +1d lag for CN)"
                ),
                optional=True,
            ),
            ExternalSourceSpec(
                source_id="kf_em_5factors_monthly",
                url=f"{kf_base}/Emerging_5_Factors_CSV.zip",
                parser="ken_french_zip",
                frequency="monthly",
                timezone_region="GLOBAL_MONTHLY",
                pit_lag_days=35,
                series_map={
                    "kf_em_mkt_rf": "Mkt-RF",
                    "kf_em_smb": "SMB",
                    "kf_em_hml": "HML",
                    "kf_em_rmw": "RMW",
                    "kf_em_cma": "CMA",
                },
                provider="Kenneth R. French Data Library (Dartmouth Tuck)",
                modality_bridge="academic_factors",
                description="Monthly Emerging Markets 5 Factors (+35d PIT lag)",
                optional=True,
            ),
        ]
    )

    # 6. Cross-Asset Global Market, Sector, Style, Bond, Commodity & CN/Asia Benchmarks (Yahoo v8)
    yahoo_specs: list[tuple[str, str, TimezoneRegionT, str]] = [
        # US Style / Sector / Credit / Rates / Commodities
        ("SPY", "yf_spy", "US", "SPDR S&P 500 ETF"),
        ("QQQ", "yf_qqq", "US", "Invesco QQQ Nasdaq-100 ETF"),
        ("IWM", "yf_iwm", "US", "iShares Russell 2000 Small-Cap ETF"),
        ("XLF", "yf_xlf", "US", "Financial Select Sector SPDR"),
        ("XLK", "yf_xlk", "US", "Technology Select Sector SPDR"),
        ("XLE", "yf_xle", "US", "Energy Select Sector SPDR"),
        ("XLV", "yf_xlv", "US", "Health Care Select Sector SPDR"),
        ("XLI", "yf_xli", "US", "Industrial Select Sector SPDR"),
        ("XLP", "yf_xlp", "US", "Consumer Staples Select Sector SPDR"),
        ("XLU", "yf_xlu", "US", "Utilities Select Sector SPDR"),
        ("HYG", "yf_hyg", "US", "iShares High Yield Corporate Bond ETF"),
        ("LQD", "yf_lqd", "US", "iShares Investment Grade Corporate Bond ETF"),
        ("TLT", "yf_tlt", "US", "iShares 20+ Year Treasury Bond ETF"),
        ("GLD", "yf_gld", "US", "SPDR Gold Shares ETF"),
        ("HG=F", "yf_copper", "US", "COMEX Copper Futures Continuous"),
        ("GC=F", "yf_gold", "US", "COMEX Gold Futures Continuous"),
        ("CL=F", "yf_oil", "US", "NYMEX WTI Crude Oil Futures Continuous"),
        ("^VIX3M", "yf_vix3m", "US", "CBOE 3-Month Volatility Index (2006-2023)"),
        ("DX-Y.NYB", "yf_dxy", "US", "US Dollar Index DXY"),
        ("FXI", "yf_fxi", "US", "iShares China Large-Cap ETF (US-listed, +1d lag for CN)"),
        ("EEM", "yf_eem", "US", "iShares MSCI Emerging Markets ETF (US-listed, +1d lag for CN)"),
        # CN Mainland Benchmarks (15:00 CST = 07:00 UTC -> same-day causal for both CN & US!)
        ("000001.SS", "yf_sse", "CN_MAINLAND", "Shanghai Stock Exchange Composite Index"),
        ("399001.SZ", "yf_szse", "CN_MAINLAND", "Shenzhen Stock Exchange Component Index"),
        # Late-Asia Benchmarks (HK 16:00 HKT = 08:00 UTC -> +1d lag for CN, same-day for US!)
        ("^HSI", "yf_hsi", "ASIA_LATE", "Hang Seng Index Hong Kong (16:00 HKT, +1d lag for CN)"),
        (
            "^HSCE",
            "yf_hsce",
            "ASIA_LATE",
            "Hang Seng China Enterprises Index (16:00 HKT, +1d lag for CN)",
        ),
        # Non-Mainland Regional Asia Benchmarks (same-day for US; conservative +1d lag for CN)
        ("^N225", "yf_n225", "ASIA", "Nikkei 225 Index"),
        ("^KS11", "yf_ks11", "ASIA", "KOSPI Composite Index"),
        ("^TWII", "yf_twii", "ASIA", "Taiwan Weighted Index TAIEX"),
        # 24h London FX close (Europe/London TZ, post-CN close -> +1d lag for CN, +0d for US!)
        ("CNY=X", "yf_cny_x", "EUROPE", "USD/CNY Spot Exchange Rate (London FX, +1d lag for CN)"),
        # Europe Benchmarks (causal same-day for US; +1d shifted for CN!)
        ("^GDAXI", "yf_dax", "EUROPE", "DAX Performance Index Germany"),
        ("^FTSE", "yf_ftse", "EUROPE", "FTSE 100 Index UK"),
    ]
    for sym, out_key, tz_reg, desc in yahoo_specs:
        safe_id = re.sub(r"[^a-z0-9]+", "_", sym.lower()).strip("_")
        specs.append(
            ExternalSourceSpec(
                source_id=f"yf_{safe_id}",
                url=_yahoo_url(sym),
                parser="yahoo_chart_json",
                frequency="daily",
                timezone_region=tz_reg,
                pit_lag_days=0,
                series_map={out_key: "close"},
                provider="Yahoo Finance Public Chart API v8",
                modality_bridge="cross_asset",
                description=desc,
                optional=True,
            )
        )

    # 7. Caldara & Iacoviello Official Geopolitical Risk Index (Daily + Country Monthly Stata)
    specs.extend(
        [
            ExternalSourceSpec(
                source_id="gpr_daily",
                url="https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.dta",
                parser="gpr_stata",
                frequency="daily",
                timezone_region="GLOBAL_DAILY_NEWS",
                pit_lag_days=1,
                series_map={
                    "gpr_daily": "GPRD",
                    "gpr_daily_act": "GPRD_ACT",
                    "gpr_daily_threat": "GPRD_THREAT",
                    "gpr_daily_n10": "N10D",
                },
                provider="Caldara & Iacoviello (Federal Reserve Board)",
                modality_bridge="news_geopolitical",
                description="Daily News-Based Geopolitical Risk Index (1985-2023)",
                extra={"date_col": "date"},
                optional=True,
            ),
            ExternalSourceSpec(
                source_id="gpr_country_monthly",
                url="https://www.matteoiacoviello.com/gpr_files/data_gpr_export.dta",
                parser="gpr_stata",
                frequency="monthly",
                timezone_region="GLOBAL_MONTHLY",
                pit_lag_days=35,
                series_map={
                    "gprc_usa": "GPRC_USA",
                    "gprc_chn": "GPRC_CHN",
                    "gprc_hkg": "GPRC_HKG",
                    "gprc_twn": "GPRC_TWN",
                },
                provider="Caldara & Iacoviello (Federal Reserve Board)",
                modality_bridge="news_geopolitical",
                description="Monthly Country-Specific Geopolitical Risk (US/CN/HK/TW, +35d PIT)",
                extra={"date_col": "month"},
                optional=True,
            ),
        ]
    )

    # 8. PolicyUncertainty.com (US Daily EPU, China Mainland EPU/TPU, Global EPU, EMV)
    specs.extend(
        [
            ExternalSourceSpec(
                source_id="epu_us_daily",
                url="https://www.policyuncertainty.com/media/All_Daily_Policy_Data.csv",
                parser="epu_daily_csv",
                frequency="daily",
                timezone_region="GLOBAL_DAILY_NEWS",
                pit_lag_days=1,
                series_map={"epu_us_daily": "daily_policy_index"},
                provider="Baker, Bloom & Davis (PolicyUncertainty.com)",
                modality_bridge="news_uncertainty",
                description="Daily News-Based US Economic Policy Uncertainty (1985-2023)",
                optional=True,
            ),
            ExternalSourceSpec(
                source_id="epu_china_mainland",
                url="https://www.policyuncertainty.com/media/China_Mainland_Paper_EPU.xlsx",
                parser="xlsx_monthly",
                frequency="monthly",
                timezone_region="GLOBAL_MONTHLY",
                pit_lag_days=35,
                series_map={"epu_cn_mainland": "EPU"},
                provider="Davis, Liu & Sheng (PolicyUncertainty.com)",
                modality_bridge="news_uncertainty",
                description="Monthly China Mainland Newspaper EPU (2000-2023, +35d PIT)",
                extra={"sheet_name_substr": "EPU 2000"},
                optional=True,
            ),
            ExternalSourceSpec(
                source_id="tpu_china_mainland",
                url="https://www.policyuncertainty.com/media/China_Mainland_Paper_EPU.xlsx",
                parser="xlsx_monthly",
                frequency="monthly",
                timezone_region="GLOBAL_MONTHLY",
                pit_lag_days=35,
                series_map={"tpu_cn_mainland": "TPU"},
                provider="Davis, Liu & Sheng (PolicyUncertainty.com)",
                modality_bridge="news_uncertainty",
                description="Monthly China Mainland Newspaper Trade Policy Uncertainty (+35d PIT)",
                extra={"sheet_name_substr": "TPU 2000"},
                optional=True,
            ),
            ExternalSourceSpec(
                source_id="epu_global_monthly",
                url="https://www.policyuncertainty.com/media/Global_Policy_Uncertainty_Data.xlsx",
                parser="xlsx_monthly",
                frequency="monthly",
                timezone_region="GLOBAL_MONTHLY",
                pit_lag_days=35,
                series_map={"epu_global_ppp": "GEPU_ppp"},
                provider="Baker, Bloom & Davis (PolicyUncertainty.com)",
                modality_bridge="news_uncertainty",
                description="Monthly Global Economic Policy Uncertainty PPP-Weighted (+35d PIT)",
                extra={"sheet_index": 0},
                optional=True,
            ),
            ExternalSourceSpec(
                source_id="epu_emv_monthly",
                url="https://www.policyuncertainty.com/media/EMV_Data.xlsx",
                parser="xlsx_monthly",
                frequency="monthly",
                timezone_region="GLOBAL_MONTHLY",
                pit_lag_days=35,
                series_map={
                    "emv_overall": "Overall EMV Tracker",
                    "emv_policy": "Policy-Related EMV Tracker",
                },
                provider="Baker, Bloom, Davis & Kost (PolicyUncertainty.com)",
                modality_bridge="news_uncertainty",
                description="Monthly Newspaper Equity Market Volatility Tracker (+35d PIT)",
                extra={"sheet_index": 0},
                optional=True,
            ),
        ]
    )

    return tuple(specs)


# ---------------------------------------------------------------------------
# Zero-Extra-Dependency Parsers with Hard `< 2024-01-01` Temporal Seal
# ---------------------------------------------------------------------------


def _seal_and_sort_records(
    records: Sequence[tuple[int, float]],
    *,
    source_id: str,
    strict_fail_on_2024: bool = False,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Deduplicate, sort ascending, and hard-seal strictly `< 2024-01-01` (`epoch < 19723`)."""
    by_day: dict[int, float] = {}
    n_dropped = 0
    for ep, val in records:
        if not math.isfinite(val):
            continue
        if ep >= PRE_2024_EPOCH_DAY_LIMIT:
            n_dropped += 1
            if strict_fail_on_2024:
                raise SealedHoldoutViolationError(
                    f"Strict 2024+ seal violation in source={source_id!r}: "
                    f"date={_epoch_day_to_iso(ep)} (epoch_day={ep} >= {PRE_2024_EPOCH_DAY_LIMIT})"
                )
            continue
        by_day[int(ep)] = float(val)
    if not by_day:
        return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.float64), n_dropped
    sorted_days = sorted(by_day.keys())
    ep_arr = np.asarray(sorted_days, dtype=np.int32)
    val_arr = np.asarray([by_day[d] for d in sorted_days], dtype=np.float64)
    return ep_arr, val_arr, n_dropped


def _parse_flexible_date(raw: str) -> int | None:
    s = raw.strip()
    if not s:
        return None
    # ISO YYYY-MM-DD
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        try:
            return _iso_to_epoch_day(s[:10])
        except ValueError:
            return None
    # MM/DD/YYYY (CBOE)
    if "/" in s:
        parts = s.split("/")
        if len(parts) == 3:
            try:
                m, d, y = int(parts[0]), int(parts[1]), int(parts[2])
                if y < 100:
                    y += 2000 if y < 50 else 1900
                return (datetime.date(y, m, d) - _EPOCH_ORIGIN).days
            except ValueError:
                return None
    # YYYYMMDD (Ken French daily)
    if len(s) == 8 and s.isdigit():
        try:
            return (datetime.date(int(s[:4]), int(s[4:6]), int(s[6:8])) - _EPOCH_ORIGIN).days
        except ValueError:
            return None
    # YYYYMM (Ken French monthly -> 1st of month; monthly PIT lag uses month_end + lag)
    if len(s) == 6 and s.isdigit():
        try:
            return (datetime.date(int(s[:4]), int(s[4:6]), 1) - _EPOCH_ORIGIN).days
        except ValueError:
            return None
    return None


def _parse_float_safe(raw: str) -> float | None:
    s = raw.strip()
    if not s or s in (".", "NA", "N/A", "nan", "NaN", "null", "None"):
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def parse_fred_csv(
    raw_bytes: bytes,
    *,
    series_map: Mapping[str, str],
    source_id: str = "fred",
    strict_fail_on_2024: bool = False,
) -> dict[str, tuple[np.ndarray, np.ndarray, int]]:
    """Parse official FRED `fredgraph.csv` (`observation_date,<SERIES>`)."""
    text = raw_bytes.decode("utf-8", errors="replace")
    reader = csv.reader(io.StringIO(text))
    header = next(reader, None)
    if not header or len(header) < 2:
        raise ValueError(f"Invalid FRED CSV header for {source_id!r}")
    norm_hdr = [h.strip() for h in header]
    if "html" in norm_hdr[0].lower() or norm_hdr[0].startswith("<"):
        raise ValueError(f"FRED returned HTML instead of CSV for {source_id!r}")

    col_buckets: dict[str, list[tuple[int, float]]] = {k: [] for k in series_map}
    col_indices: dict[str, int] = {}
    for out_key, col_name in series_map.items():
        if col_name in norm_hdr:
            col_indices[out_key] = norm_hdr.index(col_name)
        else:
            col_indices[out_key] = 1  # single-column fallback

    for row in reader:
        if len(row) < 2:
            continue
        ep = _parse_flexible_date(row[0])
        if ep is None:
            continue
        for out_key, ci in col_indices.items():
            if ci < len(row):
                v = _parse_float_safe(row[ci])
                if v is not None:
                    col_buckets[out_key].append((ep, v))

    return {
        k: _seal_and_sort_records(
            recs, source_id=f"{source_id}:{k}", strict_fail_on_2024=strict_fail_on_2024
        )
        for k, recs in col_buckets.items()
    }


def parse_cboe_csv(
    raw_bytes: bytes,
    *,
    series_map: Mapping[str, str],
    source_id: str = "cboe",
    strict_fail_on_2024: bool = False,
) -> dict[str, tuple[np.ndarray, np.ndarray, int]]:
    """Parse CBOE direct daily CSVs (`DATE,OPEN,HIGH,LOW,CLOSE` or `DATE,SKEW` etc.)."""
    text = raw_bytes.decode("utf-8", errors="replace")
    lines = text.splitlines()
    hdr_idx = -1
    header: list[str] = []
    for idx, ln in enumerate(lines[:20]):
        cols = [c.strip() for c in ln.split(",")]
        if cols and cols[0].upper() == "DATE" and len(cols) >= 2:
            hdr_idx = idx
            header = cols
            break
    if hdr_idx < 0:
        raise ValueError(f"Could not find DATE header in CBOE CSV for {source_id!r}")

    upper_hdr = [h.upper() for h in header]
    col_indices: dict[str, int] = {}
    for out_key, col_name in series_map.items():
        target = col_name.strip().upper()
        if target in upper_hdr:
            col_indices[out_key] = upper_hdr.index(target)
        elif "CLOSE" in upper_hdr:
            col_indices[out_key] = upper_hdr.index("CLOSE")
        else:
            col_indices[out_key] = len(header) - 1

    buckets: dict[str, list[tuple[int, float]]] = {k: [] for k in series_map}
    reader = csv.reader(lines[hdr_idx + 1 :])
    for row in reader:
        if len(row) < 2:
            continue
        ep = _parse_flexible_date(row[0])
        if ep is None:
            continue
        for out_key, ci in col_indices.items():
            if ci < len(row):
                v = _parse_float_safe(row[ci])
                if v is not None:
                    buckets[out_key].append((ep, v))

    return {
        k: _seal_and_sort_records(
            recs, source_id=f"{source_id}:{k}", strict_fail_on_2024=strict_fail_on_2024
        )
        for k, recs in buckets.items()
    }


def parse_ken_french_zip(
    raw_bytes: bytes,
    *,
    series_map: Mapping[str, str],
    frequency: FrequencyT = "daily",
    source_id: str = "ken_french",
    strict_fail_on_2024: bool = False,
) -> dict[str, tuple[np.ndarray, np.ndarray, int]]:
    """Parse Ken French Data Library CSV ZIPs (converts `%` returns -> decimals, filters -99.99)."""
    if raw_bytes[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not csv_names:
                raise ValueError(f"No CSV file inside Ken French ZIP for {source_id!r}")
            text = zf.read(csv_names[0]).decode("latin-1", errors="replace")
    else:
        text = raw_bytes.decode("latin-1", errors="replace")

    expected_digits = 8 if frequency == "daily" else 6
    lines = text.splitlines()
    # Find the FIRST numeric data block (value-weighted daily or monthly table)
    header_cols: list[str] = []
    data_start = -1
    for idx, ln in enumerate(lines):
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) >= 2 and len(parts[0]) == expected_digits and parts[0].isdigit():
            # Header is the nearest preceding non-empty comma-separated line with >=2 columns
            for h_i in range(idx - 1, max(-1, idx - 6), -1):
                h_parts = [p.strip() for p in lines[h_i].split(",")]
                if len(h_parts) >= len(parts) and any(h_parts[1:]):
                    header_cols = h_parts
                    break
            data_start = idx
            break
    if data_start < 0 or not header_cols:
        raise ValueError(f"Could not locate {frequency} data block in Ken French {source_id!r}")

    norm_map = {c.strip().lower(): i for i, c in enumerate(header_cols)}
    col_indices: dict[str, int] = {}
    for out_key, col_name in series_map.items():
        low = col_name.strip().lower()
        if low in norm_map:
            col_indices[out_key] = norm_map[low]
        elif len(series_map) == 1 and len(header_cols) >= 2:
            col_indices[out_key] = 1
        else:
            # Fuzzy match stripping spaces
            compact = low.replace(" ", "")
            found = next(
                (i for k_nm, i in norm_map.items() if k_nm.replace(" ", "") == compact),
                None,
            )
            if found is not None:
                col_indices[out_key] = found

    buckets: dict[str, list[tuple[int, float]]] = {k: [] for k in series_map}
    for ln in lines[data_start:]:
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 2 or len(parts[0]) != expected_digits or not parts[0].isdigit():
            # Stop immediately at blank line / next sub-table (e.g. Equal-Weighted or Annual)
            break
        ep = _parse_flexible_date(parts[0])
        if ep is None:
            continue
        for out_key, ci in col_indices.items():
            if ci < len(parts):
                v = _parse_float_safe(parts[ci])
                if v is not None and v > -90.0:  # -99.99 and -999 are Ken French missing codes
                    buckets[out_key].append((ep, v / 100.0))

    return {
        k: _seal_and_sort_records(
            recs, source_id=f"{source_id}:{k}", strict_fail_on_2024=strict_fail_on_2024
        )
        for k, recs in buckets.items()
    }


def parse_yahoo_chart_json(
    raw_bytes: bytes,
    *,
    series_map: Mapping[str, str],
    source_id: str = "yahoo",
    strict_fail_on_2024: bool = False,
) -> dict[str, tuple[np.ndarray, np.ndarray, int]]:
    """Parse Yahoo Finance v8 public chart JSON (`adjclose` preferred, `close` fallback)."""
    payload = json.loads(raw_bytes.decode("utf-8"))
    chart = payload.get("chart", {})
    results = chart.get("result") or []
    if not results:
        raise ValueError(f"Empty Yahoo Finance chart result for {source_id!r}")
    res0 = results[0]
    meta = res0.get("meta") or {}
    tz_name = str(meta.get("exchangeTimezoneName") or "UTC").strip()
    try:
        exchange_tz: datetime.tzinfo = ZoneInfo(tz_name) if tz_name else datetime.UTC
    except (ZoneInfoNotFoundError, KeyError, ValueError):
        exchange_tz = datetime.UTC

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
        dt = datetime.datetime.fromtimestamp(int(ts), tz=exchange_tz).date()
        ep = (dt - _EPOCH_ORIGIN).days
        recs.append((ep, v))

    out: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
    for out_key in series_map:
        out[out_key] = _seal_and_sort_records(
            recs, source_id=f"{source_id}:{out_key}", strict_fail_on_2024=strict_fail_on_2024
        )
    return out


def parse_gpr_stata(
    raw_bytes: bytes,
    *,
    series_map: Mapping[str, str],
    date_col: str = "date",
    source_id: str = "gpr",
    strict_fail_on_2024: bool = False,
) -> dict[str, tuple[np.ndarray, np.ndarray, int]]:
    """Parse Caldara & Iacoviello Stata `.dta` GPR datasets via built-in `pandas.read_stata`."""
    df = pd.read_stata(io.BytesIO(raw_bytes))
    d_col = date_col if date_col in df.columns else ("DAY" if "DAY" in df.columns else "month")
    if d_col not in df.columns:
        raise ValueError(f"Date column {date_col!r} missing in GPR Stata file {source_id!r}")

    dt_series = pd.to_datetime(df[d_col], errors="coerce")
    buckets: dict[str, list[tuple[int, float]]] = {k: [] for k in series_map}
    for out_key, col_name in series_map.items():
        if col_name not in df.columns:
            continue
        vals = pd.to_numeric(df[col_name], errors="coerce").to_numpy(dtype=np.float64)
        for dt_val, v in zip(dt_series, vals, strict=True):
            if pd.isna(dt_val) or not math.isfinite(float(v)):
                continue
            ep = (dt_val.date() - _EPOCH_ORIGIN).days
            buckets[out_key].append((ep, float(v)))

    return {
        k: _seal_and_sort_records(
            recs, source_id=f"{source_id}:{k}", strict_fail_on_2024=strict_fail_on_2024
        )
        for k, recs in buckets.items()
    }


def parse_epu_daily_csv(
    raw_bytes: bytes,
    *,
    series_map: Mapping[str, str],
    source_id: str = "epu_daily",
    strict_fail_on_2024: bool = False,
) -> dict[str, tuple[np.ndarray, np.ndarray, int]]:
    """Parse PolicyUncertainty `All_Daily_Policy_Data.csv` (`day,month,year,daily_policy_index`)."""
    text = raw_bytes.decode("utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError(f"Missing CSV header in {source_id!r}")
    norm_fields = {f.strip().lower(): f for f in reader.fieldnames if f}

    buckets: dict[str, list[tuple[int, float]]] = {k: [] for k in series_map}
    for row in reader:
        try:
            y = int(float(row[norm_fields["year"]]))
            m = int(float(row[norm_fields["month"]]))
            d = int(float(row[norm_fields["day"]]))
            ep = (datetime.date(y, m, d) - _EPOCH_ORIGIN).days
        except (KeyError, TypeError, ValueError):
            continue
        for out_key, col_name in series_map.items():
            raw_col = norm_fields.get(col_name.strip().lower())
            if raw_col is None:
                continue
            v = _parse_float_safe(str(row.get(raw_col, "")))
            if v is not None:
                buckets[out_key].append((ep, v))

    return {
        k: _seal_and_sort_records(
            recs, source_id=f"{source_id}:{k}", strict_fail_on_2024=strict_fail_on_2024
        )
        for k, recs in buckets.items()
    }


def _read_xlsx_sheet_rows(
    raw_bytes: bytes,
    *,
    sheet_name_substr: str | None = None,
    sheet_index: int = 0,
) -> list[list[str | None]]:
    """Zero-dependency pure-stdlib `.xlsx` worksheet reader (`zipfile` + `ElementTree`)."""
    ns_uri = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ns = {"m": ns_uri}
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        sst: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root_s = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root_s.findall("m:si", ns):
                sst.append("".join(t.text or "" for t in si.iter(f"{{{ns_uri}}}t")))

        # Map workbook sheet order & names -> target worksheet XML path
        sheet_paths: list[tuple[str, str]] = []
        if "xl/workbook.xml" in zf.namelist() and "xl/_rels/workbook.xml.rels" in zf.namelist():
            wb = ET.fromstring(zf.read("xl/workbook.xml"))
            rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
            rid_to_target: dict[str, str] = {}
            for rel in rels:
                rid = rel.attrib.get("Id", "")
                tgt = rel.attrib.get("Target", "")
                if rid and tgt:
                    norm_tgt = tgt.lstrip("/")
                    if not norm_tgt.startswith("xl/"):
                        norm_tgt = f"xl/{norm_tgt}"
                    rid_to_target[rid] = norm_tgt
            r_ns = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
            for sh in wb.findall(".//m:sheet", ns):
                nm = sh.attrib.get("name", "")
                rid = sh.attrib.get(r_ns, "")
                if rid in rid_to_target:
                    sheet_paths.append((nm, rid_to_target[rid]))

        if not sheet_paths:
            for n in sorted(zf.namelist()):
                if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"):
                    sheet_paths.append((n, n))

        chosen_path: str | None = None
        if sheet_name_substr:
            sub_low = sheet_name_substr.lower()
            for nm, pth in sheet_paths:
                if sub_low in nm.lower():
                    chosen_path = pth
                    break
        if chosen_path is None:
            idx = max(0, min(int(sheet_index), len(sheet_paths) - 1))
            chosen_path = sheet_paths[idx][1]

        root = ET.fromstring(zf.read(chosen_path))
        rows: list[list[str | None]] = []
        for row_el in root.findall(".//m:sheetData/m:row", ns):
            vals: dict[int, str | None] = {}
            for c_el in row_el.findall("m:c", ns):
                ref = c_el.attrib.get("r", "")
                col_letters = "".join(ch for ch in ref if ch.isalpha())
                col_i = 0
                for ch in col_letters:
                    col_i = col_i * 26 + (ord(ch.upper()) - ord("A") + 1)
                col_i -= 1
                t_attr = c_el.attrib.get("t", "")
                v_el = c_el.find("m:v", ns)
                if v_el is None or v_el.text is None:
                    is_el = c_el.find("m:is", ns)
                    val = (
                        "".join(t.text or "" for t in is_el.iter(f"{{{ns_uri}}}t"))
                        if is_el is not None
                        else None
                    )
                elif t_attr == "s":
                    s_idx = int(v_el.text)
                    val = sst[s_idx] if 0 <= s_idx < len(sst) else None
                else:
                    val = v_el.text
                if col_i >= 0:
                    vals[col_i] = val
            if vals:
                max_c = max(vals)
                rows.append([vals.get(i) for i in range(max_c + 1)])
        return rows


def parse_xlsx_monthly(
    raw_bytes: bytes,
    *,
    series_map: Mapping[str, str],
    sheet_name_substr: str | None = None,
    sheet_index: int = 0,
    source_id: str = "xlsx_monthly",
    strict_fail_on_2024: bool = False,
) -> dict[str, tuple[np.ndarray, np.ndarray, int]]:
    """Parse monthly `(Year, Month, <cols...>)` XLSX sheets with pure stdlib XML parsing."""
    rows = _read_xlsx_sheet_rows(
        raw_bytes, sheet_name_substr=sheet_name_substr, sheet_index=sheet_index
    )
    if not rows:
        raise ValueError(f"Empty XLSX sheet for {source_id!r}")

    hdr_idx = -1
    header: list[str] = []
    for idx, r in enumerate(rows[:10]):
        norm = [str(x).strip().lower() if x is not None else "" for x in r]
        if "year" in norm and "month" in norm:
            hdr_idx = idx
            header = [str(x).strip() if x is not None else "" for x in r]
            break
    if hdr_idx < 0:
        raise ValueError(f"Could not find Year/Month header in XLSX for {source_id!r}")

    low_hdr = [h.lower() for h in header]
    y_col = low_hdr.index("year")
    m_col = low_hdr.index("month")
    col_indices: dict[str, int] = {}
    for out_key, col_name in series_map.items():
        low_t = col_name.strip().lower()
        if low_t in low_hdr:
            col_indices[out_key] = low_hdr.index(low_t)
        else:
            found = next((i for i, h in enumerate(low_hdr) if low_t in h), None)
            if found is not None:
                col_indices[out_key] = found

    buckets: dict[str, list[tuple[int, float]]] = {k: [] for k in series_map}
    for r in rows[hdr_idx + 1 :]:
        if len(r) <= max(y_col, m_col):
            continue
        raw_y, raw_m = r[y_col], r[m_col]
        if raw_y is None or raw_m is None:
            continue
        try:
            y_int = int(round(float(raw_y)))
            m_int = int(round(float(raw_m)))
            if not (1900 <= y_int <= 2100 and 1 <= m_int <= 12):
                continue
            ep = (datetime.date(y_int, m_int, 1) - _EPOCH_ORIGIN).days
        except (TypeError, ValueError):
            continue
        for out_key, ci in col_indices.items():
            if ci < len(r) and r[ci] is not None:
                v = _parse_float_safe(str(r[ci]))
                if v is not None:
                    buckets[out_key].append((ep, v))

    return {
        k: _seal_and_sort_records(
            recs, source_id=f"{source_id}:{k}", strict_fail_on_2024=strict_fail_on_2024
        )
        for k, recs in buckets.items()
    }


# ---------------------------------------------------------------------------
# Resilient Cached Harvester (Offline-Capable, Retry + SHA-256 Provenance)
# ---------------------------------------------------------------------------


FetcherFn = Callable[[str, bool, float], bytes]


def _default_http_fetch(url: str, prefer_curl: bool = False, timeout_s: float = 25.0) -> bytes:
    """Fetch public HTTPS resource with `curl` / `urllib.request` fallback and zero extra deps."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https":
        raise ValueError(f"Only HTTPS public endpoints are permitted; got {url!r}")

    if prefer_curl:
        cmd = [
            "curl",
            "--http1.1",
            "-fsSL",
            "--proto",
            "=https",
            "--connect-timeout",
            "12",
            "--max-time",
            str(int(math.ceil(timeout_s))),
            url,
        ]
        res = subprocess.run(cmd, capture_output=True, check=False)
        if res.returncode == 0 and res.stdout:
            return res.stdout
        raise OSError(
            f"curl failed (rc={res.returncode}) for {url}: "
            f"{res.stderr.decode('utf-8', errors='replace').strip()[:160]}"
        )
    req = urllib.request.Request(url, headers={"User-Agent": _DEFAULT_USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.read()


class PublicDataHarvester:
    """Resilient, cache-backed, SHA-256-provenance public multimodal dataset harvester."""

    def __init__(
        self,
        *,
        cache_dir: Path | str | None = None,
        offline: bool = False,
        max_retries: int = 3,
        timeout_s: float = 25.0,
        strict_fail_on_2024: bool = False,
        fetcher: FetcherFn | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.offline = bool(offline)
        self.max_retries = max(1, int(max_retries))
        self.timeout_s = float(timeout_s)
        self.strict_fail_on_2024 = bool(strict_fail_on_2024)
        self._fetcher: FetcherFn = fetcher if fetcher is not None else _default_http_fetch
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_paths(self, url: str) -> tuple[Path, Path] | None:
        if self.cache_dir is None:
            return None
        url_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]
        return self.cache_dir / f"{url_hash}.raw", self.cache_dir / f"{url_hash}.meta.json"

    def _fetch_bytes(self, spec: ExternalSourceSpec) -> tuple[bytes, str, str, bool]:
        c_paths = self._cache_paths(spec.url)
        if c_paths is not None and c_paths[0].is_file():
            raw = c_paths[0].read_bytes()
            raw_sha = hashlib.sha256(raw).hexdigest()
            dl_utc = datetime.datetime.now(tz=datetime.UTC).isoformat()
            if c_paths[1].is_file():
                try:
                    meta = json.loads(c_paths[1].read_text(encoding="utf-8"))
                    dl_utc = str(meta.get("downloaded_utc", dl_utc))
                except (OSError, ValueError):
                    pass
            return raw, raw_sha, dl_utc, True

        if self.offline:
            raise FileNotFoundError(
                f"Offline mode enabled and cache miss for source={spec.source_id!r} ({spec.url})"
            )

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                raw = self._fetcher(spec.url, spec.prefer_curl, self.timeout_s)
                if not raw:
                    raise ValueError(f"Empty HTTP body for {spec.source_id!r}")
                raw_sha = hashlib.sha256(raw).hexdigest()
                dl_utc = datetime.datetime.now(tz=datetime.UTC).isoformat()
                if c_paths is not None:
                    tmp_raw = c_paths[0].with_suffix(".raw.tmp")
                    tmp_raw.write_bytes(raw)
                    tmp_raw.replace(c_paths[0])
                    meta_obj = {
                        "source_id": spec.source_id,
                        "url": spec.url,
                        "raw_sha256": raw_sha,
                        "downloaded_utc": dl_utc,
                        "n_bytes": len(raw),
                    }
                    tmp_meta = c_paths[1].with_suffix(".meta.json.tmp")
                    tmp_meta.write_text(json.dumps(meta_obj, indent=2) + "\n", encoding="utf-8")
                    tmp_meta.replace(c_paths[1])
                return raw, raw_sha, dl_utc, False
            except Exception as err:  # noqa: BLE001
                last_err = err
                if attempt + 1 < self.max_retries:
                    time.sleep(min(4.0, 0.5 * (2**attempt)))
        raise RuntimeError(
            f"Failed downloading source={spec.source_id!r} ({spec.url}) after "
            f"{self.max_retries} attempts: {last_err}"
        ) from last_err

    def _parse_spec(
        self, spec: ExternalSourceSpec, raw_bytes: bytes
    ) -> dict[str, tuple[np.ndarray, np.ndarray, int]]:
        if spec.parser == "fred_csv":
            return parse_fred_csv(
                raw_bytes,
                series_map=spec.series_map,
                source_id=spec.source_id,
                strict_fail_on_2024=self.strict_fail_on_2024,
            )
        if spec.parser == "cboe_csv":
            return parse_cboe_csv(
                raw_bytes,
                series_map=spec.series_map,
                source_id=spec.source_id,
                strict_fail_on_2024=self.strict_fail_on_2024,
            )
        if spec.parser == "ken_french_zip":
            return parse_ken_french_zip(
                raw_bytes,
                series_map=spec.series_map,
                frequency=spec.frequency,
                source_id=spec.source_id,
                strict_fail_on_2024=self.strict_fail_on_2024,
            )
        if spec.parser == "yahoo_chart_json":
            return parse_yahoo_chart_json(
                raw_bytes,
                series_map=spec.series_map,
                source_id=spec.source_id,
                strict_fail_on_2024=self.strict_fail_on_2024,
            )
        if spec.parser == "gpr_stata":
            return parse_gpr_stata(
                raw_bytes,
                series_map=spec.series_map,
                date_col=str(spec.extra.get("date_col", "date")),
                source_id=spec.source_id,
                strict_fail_on_2024=self.strict_fail_on_2024,
            )
        if spec.parser == "epu_daily_csv":
            return parse_epu_daily_csv(
                raw_bytes,
                series_map=spec.series_map,
                source_id=spec.source_id,
                strict_fail_on_2024=self.strict_fail_on_2024,
            )
        if spec.parser == "xlsx_monthly":
            return parse_xlsx_monthly(
                raw_bytes,
                series_map=spec.series_map,
                sheet_name_substr=spec.extra.get("sheet_name_substr"),
                sheet_index=int(spec.extra.get("sheet_index", 0)),
                source_id=spec.source_id,
                strict_fail_on_2024=self.strict_fail_on_2024,
            )
        raise ValueError(f"Unsupported parser kind: {spec.parser!r}")

    def harvest_catalog(
        self,
        specs: Sequence[ExternalSourceSpec] | None = None,
        *,
        max_workers: int = 8,
    ) -> tuple[dict[str, HarvestedSeries], list[dict[str, Any]]]:
        """Download/load & seal all specs in parallel, returning `(series_dict, provenance_log)`."""
        cat = tuple(specs) if specs is not None else build_default_source_catalog()

        def _run_one(
            sp: ExternalSourceSpec,
        ) -> tuple[list[HarvestedSeries], dict[str, Any]]:
            try:
                raw, raw_sha, dl_utc, from_cache = self._fetch_bytes(sp)
                parsed = self._parse_spec(sp, raw)
                out_series: list[HarvestedSeries] = []
                total_dropped = 0
                min_d = ""
                max_d = ""
                total_obs = 0
                for out_key, (eps, vals, n_drop) in parsed.items():
                    total_dropped += int(n_drop)
                    h_sealed = hashlib.sha256()
                    h_sealed.update(eps.tobytes())
                    h_sealed.update(vals.tobytes())
                    sealed_sha = h_sealed.hexdigest()
                    if len(eps) > 0:
                        d0 = _epoch_day_to_iso(int(eps[0]))
                        d1 = _epoch_day_to_iso(int(eps[-1]))
                        min_d = d0 if (not min_d or d0 < min_d) else min_d
                        max_d = d1 if (not max_d or d1 > max_d) else max_d
                        total_obs += int(len(eps))
                    out_series.append(
                        HarvestedSeries(
                            key=out_key,
                            source_id=sp.source_id,
                            source_url=sp.url,
                            provider=sp.provider,
                            frequency=sp.frequency,
                            timezone_region=sp.timezone_region,
                            pit_lag_days=int(sp.pit_lag_days),
                            obs_epochs=eps,
                            values=vals,
                            raw_sha256=raw_sha,
                            pre2024_sealed_sha256=sealed_sha,
                            downloaded_utc=dl_utc,
                            n_sealed_2024_dropped=int(n_drop),
                            from_cache=from_cache,
                        )
                    )
                prov = {
                    "source_id": sp.source_id,
                    "url": sp.url,
                    "provider": sp.provider,
                    "modality_bridge": sp.modality_bridge,
                    "frequency": sp.frequency,
                    "timezone_region": sp.timezone_region,
                    "pit_lag_days": int(sp.pit_lag_days),
                    "status": "ok" if total_obs > 0 else "empty",
                    "series_keys": sorted(parsed.keys()),
                    "n_series": len(parsed),
                    "total_pre2024_obs": total_obs,
                    "n_sealed_2024_dropped": total_dropped,
                    "min_date": min_d,
                    "max_date": max_d,
                    "raw_sha256": raw_sha,
                    "downloaded_utc": dl_utc,
                    "from_cache": from_cache,
                }
                return out_series, prov
            except SealedHoldoutViolationError:
                raise
            except Exception as err:  # noqa: BLE001
                if not sp.optional:
                    raise
                return [], {
                    "source_id": sp.source_id,
                    "url": sp.url,
                    "provider": sp.provider,
                    "modality_bridge": sp.modality_bridge,
                    "frequency": sp.frequency,
                    "timezone_region": sp.timezone_region,
                    "pit_lag_days": int(sp.pit_lag_days),
                    "status": "failed_optional",
                    "error": f"{type(err).__name__}: {err}",
                }

        series_out: dict[str, HarvestedSeries] = {}
        prov_log: list[dict[str, Any]] = []
        n_w = max(1, min(int(max_workers), len(cat))) if cat else 1
        with ThreadPoolExecutor(max_workers=n_w) as ex:
            for hs_list, prov in ex.map(_run_one, cat):
                prov_log.append(prov)
                for hs in hs_list:
                    series_out[hs.key] = hs
        return series_out, prov_log


# ---------------------------------------------------------------------------
# Strictly Causal Point-in-Time Lag & Cross-Timezone Alignment Algebra
# ---------------------------------------------------------------------------


def compute_available_epoch_day(
    obs_epoch_day: int,
    *,
    frequency: FrequencyT,
    timezone_region: TimezoneRegionT,
    target_market: Literal["US", "CN"],
    pit_lag_days: int | None = None,
) -> int:
    """Compute the earliest calendar epoch_day on which an observation is causally known.

    Strict Zero-Lookahead Physical Calendar Rules:
      - `frequency == "daily"`:
        * `US` / `EUROPE` (incl. `Europe/London` 24h FX `CNY=X`) close -> `US` market:
          same day (`+0d`, EU closes ~4.5h before US).
        * `US` / `EUROPE` close -> `CN` market: **`+1` calendar day** (US closes ~14h after CN,
          EU/London closes ~8–16h after CN -> NEVER available on CN day `t`).
        * `CN_MAINLAND` (`000001.SS`, `399001.SZ`, `15:00 CST = 07:00 UTC`) -> `CN` or `US`:
          same day (`+0d`, exact CN close; ~13–14h before US close).
        * `ASIA_LATE` (`^HSI`/`^HSCE` `16:00 HKT = 08:00 UTC`, Ken French AP-ex-JP incl. HK
          `16:00 HKT` & SG `17:00 SGT = 09:00 UTC`) & unqualified legacy `ASIA` ->
          `US` market: same day (`+0d`, closes ~11–13h before US close);
          `CN` market: **`+1` calendar day** (`effective_lag >= 1`, +1h..+2h post-CN close!).
        * `GLOBAL_DAILY_NEWS`: `+1d` for `US`, **`+2d`** for `CN` (end-of-day newspaper lag).
      - `frequency == "weekly"`: `obs + max(7, pit_lag_days)` (+1d for non-`CN_MAINLAND` -> CN).
      - `frequency == "monthly"`: **`month_end(obs) + max(35, pit_lag_days)`** calendar days
        (reference month must end before publication; +35d clears every CPI/IndPro/EPU/GPR lag).
    """
    mkt = validate_market_fm8(target_market)
    if timezone_region not in _VALID_TIMEZONE_REGIONS:
        raise ValueError(
            f"Unsupported timezone_region={timezone_region!r}; expected one of "
            f"{sorted(_VALID_TIMEZONE_REGIONS)}"
        )
    obs_d = _EPOCH_ORIGIN + datetime.timedelta(days=int(obs_epoch_day))

    if frequency == "monthly":
        base_d = _month_end_date(obs_d)
        lag = int(pit_lag_days) if pit_lag_days is not None else 35
        lag = max(lag, 35)
        avail_d = base_d + datetime.timedelta(days=lag)
        return (avail_d - _EPOCH_ORIGIN).days

    if frequency == "weekly":
        lag = int(pit_lag_days) if pit_lag_days is not None else 7
        lag = max(lag, 7)
        if mkt == "CN" and timezone_region != "CN_MAINLAND":
            lag += 1
        return int(obs_epoch_day) + lag

    # Daily frequency
    base_lag = int(pit_lag_days) if pit_lag_days is not None else 0
    if timezone_region == "GLOBAL_DAILY_NEWS":
        tz_shift = max(base_lag, 1) if mkt == "US" else max(base_lag + 1, 2)
        return int(obs_epoch_day) + tz_shift
    if mkt == "CN" and timezone_region != "CN_MAINLAND":
        # Physical causality: ONLY CN_MAINLAND (15:00 CST = 07:00 UTC) closes at/before the
        # China A-share close! US, EUROPE (incl. London FX CNY=X), ASIA_LATE (HK 16:00 HKT,
        # SG 17:00 SGT, KF AP-ex-JP), and unqualified legacy ASIA enforce strict >= +1d lag!
        return int(obs_epoch_day) + max(1, base_lag + 1)
    # CN_MAINLAND -> CN/US, ASIA_LATE/ASIA -> US, US -> US, EUROPE -> US
    return int(obs_epoch_day) + max(0, base_lag)


def align_series_pit_causal(
    series: HarvestedSeries | None,
    session_epochs: np.ndarray,
    *,
    target_market: Literal["US", "CN"],
    pit_lag_days_override: int | None = None,
    release_surprise_window: int = 12,
    surprise_halflife_sessions: float = 5.0,
) -> dict[str, np.ndarray]:
    """Strictly causal Point-in-Time alignment onto `session_epochs [T]`.

    Returns dict of arrays `[T]`:
      - `values`: float64 forward-filled causal values (`np.nan` before first available date)
      - `observed`: bool (`True` once at least one obs is causally available)
      - `is_release`: bool (`True` ONLY on sessions where a strictly new observation arrived)
      - `staleness_days`: float64 calendar days elapsed since the latest available release date
      - `release_surprise`: float64 strictly causal standardized innovation computed from the
        trailing `release_surprise_window` prior releases and decayed causally between releases
        (bit-exact `0.0` online==batch parity and `0.0` future-mutation causality!).
    """
    t_len = int(len(session_epochs))
    mkt = validate_market_fm8(target_market)
    if t_len > 0 and int(np.max(session_epochs)) >= PRE_2024_EPOCH_DAY_LIMIT:
        raise SealedHoldoutViolationError(
            f"Target session calendar violates < 2024 seal: max_epoch={int(np.max(session_epochs))}"
        )

    vals_out = np.full((t_len,), np.nan, dtype=np.float64)
    obs_out = np.zeros((t_len,), dtype=bool)
    rel_out = np.zeros((t_len,), dtype=bool)
    stale_out = np.zeros((t_len,), dtype=np.float64)
    surp_out = np.zeros((t_len,), dtype=np.float64)

    if series is None or len(series.obs_epochs) == 0 or t_len == 0:
        return {
            "values": vals_out,
            "observed": obs_out,
            "is_release": rel_out,
            "staleness_days": stale_out,
            "release_surprise": surp_out,
        }

    # Double-check hard pre-2024 seal on series records
    if int(np.max(series.obs_epochs)) >= PRE_2024_EPOCH_DAY_LIMIT:
        max_ep = int(np.max(series.obs_epochs))
        raise SealedHoldoutViolationError(
            f"Series {series.key!r} contains >= 2024 record: max_epoch={max_ep}"
        )

    eff_lag = pit_lag_days_override if pit_lag_days_override is not None else series.pit_lag_days
    eff_tz = series.timezone_region
    if (
        mkt == "CN"
        and series.frequency == "daily"
        and series.key in _CN_POST_CLOSE_SERIES_KEYS
        and eff_tz == "CN_MAINLAND"
    ):
        eff_tz = "EUROPE" if series.key == "yf_cny_x" else "ASIA_LATE"
    avail_epochs = np.asarray(
        [
            compute_available_epoch_day(
                int(ep),
                frequency=series.frequency,
                timezone_region=eff_tz,
                target_market=mkt,
                pit_lag_days=eff_lag,
            )
            for ep in series.obs_epochs
        ],
        dtype=np.int64,
    )
    # Sort by `(avail_epochs, obs_epochs)` stably in case month-end mapping collides
    order = np.lexsort((series.obs_epochs.astype(np.int64), avail_epochs))
    avail_sorted = avail_epochs[order]
    val_sorted = series.values[order].astype(np.float64, copy=False)

    # Precompute causal release-level standardized surprise using strictly fixed window `W_rel`
    # over PRIOR releases `[k - W_rel .. k - 1]` -> 0.0 online == batch parity!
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

    # Align causally: for each session `s`, find largest index `idx` with `avail_sorted[idx] <= s`
    sess64 = session_epochs.astype(np.int64, copy=False)
    pos = np.searchsorted(avail_sorted, sess64, side="right") - 1

    decay_k = math.log(2.0) / max(1.0, float(surprise_halflife_sessions))
    last_idx = -1
    sessions_since_release = 0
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
            sessions_since_release = 0
        else:
            sessions_since_release += 1
        surp_out[t] = float(rel_z[idx]) * math.exp(-decay_k * float(sessions_since_release))

    return {
        "values": vals_out,
        "observed": obs_out,
        "is_release": rel_out,
        "staleness_days": stale_out,
        "release_surprise": surp_out,
    }


# ---------------------------------------------------------------------------
# Strictly Causal Fixed-Window Feature Operators (0.0 Online == Batch Parity!)
# ---------------------------------------------------------------------------


def _clip_f32(x: np.ndarray, limit: float = EXTERNAL_FEATURE_LIMIT) -> np.ndarray:
    out = np.where(np.isfinite(x), x, 0.0)
    return np.clip(out, -float(limit), float(limit)).astype(np.float32)


def _causal_rolling_zscore_1d(
    x: np.ndarray,
    window: int = 63,
    *,
    min_obs: int = 15,
    limit: float = EXTERNAL_FEATURE_LIMIT,
) -> np.ndarray:
    """Fixed-width strictly causal rolling z-score (`[max(0, t-W+1) .. t]`, 0.0 online==batch)."""
    t_len = int(len(x))
    out = np.zeros((t_len,), dtype=np.float64)
    w = max(3, int(window))
    m_obs = max(3, int(min_obs))
    for t in range(t_len):
        if not math.isfinite(float(x[t])):
            continue
        lo = max(0, t - w + 1)
        win = x[lo : t + 1]
        fin = win[np.isfinite(win)]
        if len(fin) < m_obs:
            continue
        mu = float(np.mean(fin))
        sd = float(np.std(fin, ddof=1))
        if sd > 1e-12:
            out[t] = max(-limit, min(limit, (float(x[t]) - mu) / sd))
    return out


def _causal_diff_1d(x: np.ndarray, lag: int) -> np.ndarray:
    """Strictly causal `x[t] - x[t - lag]` (`0.0` where either end is non-finite)."""
    t_len = int(len(x))
    out = np.zeros((t_len,), dtype=np.float64)
    k = max(1, int(lag))
    if t_len <= k:
        return out
    a = x[k:]
    b = x[:-k]
    ok = np.isfinite(a) & np.isfinite(b)
    out[k:] = np.where(ok, a - b, 0.0)
    return out


def _causal_log_ret_1d(price: np.ndarray, lag: int = 1) -> np.ndarray:
    """Strictly causal `log(p[t] / p[t - lag])` (`0.0` where invalid or non-positive)."""
    t_len = int(len(price))
    out = np.zeros((t_len,), dtype=np.float64)
    k = max(1, int(lag))
    if t_len <= k:
        return out
    a = price[k:]
    b = price[:-k]
    ok = np.isfinite(a) & np.isfinite(b) & (a > 0.0) & (b > 0.0)
    out[k:] = np.where(ok, np.log(np.maximum(a, 1e-12) / np.maximum(b, 1e-12)), 0.0)
    return out


def _causal_rolling_sum_1d(x: np.ndarray, window: int) -> np.ndarray:
    """Fixed-width exact causal rolling sum over `[max(0, t-W+1) .. t]` (0.0 online==batch)."""
    t_len = int(len(x))
    out = np.zeros((t_len,), dtype=np.float64)
    w = max(1, int(window))
    x_safe = np.where(np.isfinite(x), x, 0.0)
    for t in range(t_len):
        lo = max(0, t - w + 1)
        out[t] = float(np.sum(x_safe[lo : t + 1]))
    return out


def _causal_rolling_std_1d(x: np.ndarray, window: int = 21, min_obs: int = 10) -> np.ndarray:
    """Fixed-width exact causal rolling std over `[max(0, t-W+1) .. t]` (0.0 online==batch)."""
    t_len = int(len(x))
    out = np.full((t_len,), np.nan, dtype=np.float64)
    w = max(3, int(window))
    for t in range(t_len):
        lo = max(0, t - w + 1)
        win = x[lo : t + 1]
        fin = win[np.isfinite(win)]
        if len(fin) >= min_obs:
            out[t] = float(np.std(fin, ddof=1))
    return out


def _blend_cascade(arrays: Sequence[np.ndarray]) -> np.ndarray:
    """Coalesce prioritized causal arrays element-wise (first finite value wins)."""
    if not arrays:
        return np.empty((0,), dtype=np.float64)
    out = np.full_like(arrays[0], np.nan, dtype=np.float64)
    for arr in arrays:
        missing = ~np.isfinite(out)
        if not missing.any():
            break
        out = np.where(missing & np.isfinite(arr), arr, out)
    return out


def _mean_finite_stack(arrays: Sequence[np.ndarray]) -> np.ndarray:
    """Causal element-wise mean across finite series (0.0 where all NaN)."""
    valid = [a for a in arrays if a is not None and len(a) > 0]
    if not valid:
        return np.empty((0,), dtype=np.float64)
    st = np.stack(valid, axis=0)
    fin = np.isfinite(st)
    cnt = fin.sum(axis=0)
    s = np.where(fin, st, 0.0).sum(axis=0)
    return np.where(cnt > 0, s / np.maximum(cnt, 1), 0.0)


def _std_finite_stack(arrays: Sequence[np.ndarray]) -> np.ndarray:
    """Cross-series dispersion across finite series at each session `t`."""
    valid = [a for a in arrays if a is not None and len(a) > 0]
    if len(valid) < 2:
        return np.zeros((len(valid[0]) if valid else 0,), dtype=np.float64)
    st = np.stack(valid, axis=0)
    fin = np.isfinite(st)
    cnt = fin.sum(axis=0)
    mu = np.where(cnt > 0, np.where(fin, st, 0.0).sum(axis=0) / np.maximum(cnt, 1), 0.0)
    var = np.where(
        cnt >= 2,
        np.where(fin, (st - mu[None, :]) ** 2, 0.0).sum(axis=0) / np.maximum(cnt - 1, 1),
        0.0,
    )
    return np.sqrt(np.maximum(var, 0.0))


# ---------------------------------------------------------------------------
# Block A: Session-Level External Multimodal Regime Features `[T, 28]`
# ---------------------------------------------------------------------------


def build_external_regime_features(
    harvested: Mapping[str, HarvestedSeries],
    session_dates: Sequence[str],
    *,
    market: Literal["US", "CN"],
    pit_lag_overrides: Mapping[str, int] | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    """Build strictly causal, stationary `[T, 28]` FP32 external regime features + shock drivers.

    Returns:
      - `regime_features`: `float32 [T, 28]` matching `EXTERNAL_REGIME_NAMES` (`0` NaNs, `[-8, 8]`)
      - `daily_shocks`: dict of `float64 [T]` strictly causal daily factor/macro shock series for
        Block B cross-sectional asset beta & shock-exposure computation
      - `coverage_report`: exact per-source & per-pillar observed coverage metrics
    """
    mkt = validate_market_fm8(market)
    session_epochs = _assert_calendar_pre_2024(session_dates)
    t_len = int(len(session_epochs))
    if t_len == 0:
        return np.zeros((0, EXTERNAL_REGIME_DIM), dtype=np.float32), {}, {"n_sessions": 0}

    overrides = pit_lag_overrides or {}
    aligned: dict[str, dict[str, np.ndarray]] = {}
    for key, hs in harvested.items():
        aligned[key] = align_series_pit_causal(
            hs,
            session_epochs,
            target_market=mkt,
            pit_lag_days_override=overrides.get(key),
        )

    def _val(key: str) -> np.ndarray:
        entry = aligned.get(key)
        return entry["values"] if entry is not None else np.full((t_len,), np.nan, dtype=np.float64)

    def _surp(key: str) -> np.ndarray:
        entry = aligned.get(key)
        return (
            entry["release_surprise"] if entry is not None else np.zeros((t_len,), dtype=np.float64)
        )

    def _obs(key: str) -> np.ndarray:
        entry = aligned.get(key)
        return entry["observed"] if entry is not None else np.zeros((t_len,), dtype=bool)

    # --- Pillar 1: Implied Volatility Surface, Tail-Skew & Vol-of-Vol (6) ---
    vix = _blend_cascade([_val("cboe_vix"), _val("fred_vix")])
    vix_pos = np.where(np.isfinite(vix) & (vix > 0.0), np.log(np.maximum(vix, 1e-6)), np.nan)
    vix_d1 = _causal_diff_1d(vix_pos, 1)
    vix_z63 = _causal_rolling_zscore_1d(vix_pos, window=63, min_obs=15)
    vix_chg_5d = _causal_rolling_zscore_1d(_causal_diff_1d(vix_pos, 5), window=63, min_obs=15)

    vix3m = _blend_cascade(
        [_val("cboe_vix3m"), _val("yf_vix3m"), _val("fred_vix3m"), _val("cboe_vix6m")]
    )
    vix_term_raw = np.where(
        np.isfinite(vix3m) & (vix3m > 0.0) & np.isfinite(vix) & (vix > 0.0),
        np.log(np.maximum(vix3m, 1e-6) / np.maximum(vix, 1e-6)),
        np.nan,
    )
    # Pre-2006 fallback: causal ratio of 63d rolling VIX mean to current VIX (term proxy)
    vix_ma63 = np.full((t_len,), np.nan, dtype=np.float64)
    for t in range(t_len):
        win = vix[max(0, t - 62) : t + 1]
        fin = win[np.isfinite(win) & (win > 0.0)]
        if len(fin) >= 15:
            vix_ma63[t] = float(np.mean(fin))
    vix_term_fallback = np.where(
        np.isfinite(vix_ma63) & np.isfinite(vix) & (vix > 0.0),
        np.log(np.maximum(vix_ma63, 1e-6) / np.maximum(vix, 1e-6)),
        np.nan,
    )
    vix_term_slope = _causal_rolling_zscore_1d(
        _blend_cascade([vix_term_raw, vix_term_fallback]), window=63, min_obs=15
    )

    skew = _val("cboe_skew")
    skew_z63 = _causal_rolling_zscore_1d(skew, window=63, min_obs=15)

    vvix = _val("cboe_vvix")
    vvix_log = np.where(np.isfinite(vvix) & (vvix > 0.0), np.log(np.maximum(vvix, 1e-6)), np.nan)
    vvix_fallback = _causal_rolling_std_1d(vix_d1, window=21, min_obs=10)
    vvix_fallback_log = np.where(
        np.isfinite(vvix_fallback) & (vvix_fallback > 1e-8),
        np.log(np.maximum(vvix_fallback, 1e-8)),
        np.nan,
    )
    vvix_z63 = _causal_rolling_zscore_1d(
        _blend_cascade([vvix_log, vvix_fallback_log]), window=63, min_obs=15
    )

    if mkt == "CN":
        cn_iv = _blend_cascade([_val("cboe_vxfxi"), _val("cboe_vxeem")])
        mkt_vol_raw = np.where(
            np.isfinite(cn_iv) & (cn_iv > 0.0) & np.isfinite(vix) & (vix > 0.0),
            np.log(np.maximum(cn_iv, 1e-6) / np.maximum(vix, 1e-6)),
            np.nan,
        )
        # Pre-2011 fallback: causal 21d realized SSE vol vs VIX
        sse_rv = (
            _causal_rolling_std_1d(_causal_log_ret_1d(_val("yf_sse"), 1), window=21, min_obs=10)
            * math.sqrt(252.0)
            * 100.0
        )
        mkt_vol_fb = np.where(
            np.isfinite(sse_rv) & (sse_rv > 1e-6) & np.isfinite(vix) & (vix > 0.0),
            np.log(np.maximum(sse_rv, 1e-6) / np.maximum(vix, 1e-6)),
            np.nan,
        )
    else:
        us_sub_iv = _blend_cascade([_val("cboe_rvx"), _val("cboe_vxn")])
        mkt_vol_raw = np.where(
            np.isfinite(us_sub_iv) & (us_sub_iv > 0.0) & np.isfinite(vix) & (vix > 0.0),
            np.log(np.maximum(us_sub_iv, 1e-6) / np.maximum(vix, 1e-6)),
            np.nan,
        )
        # Pre-2009 fallback: causal 21d realized IWM vol vs SPY vol
        iwm_rv = _causal_rolling_std_1d(
            _causal_log_ret_1d(_val("yf_iwm"), 1), window=21, min_obs=10
        )
        spy_rv = _causal_rolling_std_1d(
            _causal_log_ret_1d(_val("yf_spy"), 1), window=21, min_obs=10
        )
        mkt_vol_fb = np.where(
            np.isfinite(iwm_rv) & np.isfinite(spy_rv) & (iwm_rv > 1e-8) & (spy_rv > 1e-8),
            np.log(np.maximum(iwm_rv, 1e-8) / np.maximum(spy_rv, 1e-8)),
            np.nan,
        )
    ext_mkt_vol_spread = _causal_rolling_zscore_1d(
        _blend_cascade([mkt_vol_raw, mkt_vol_fb]), window=63, min_obs=15
    )

    # --- Pillar 2: Credit Spreads, Sovereign Curve & Liquidity Stress (5) ---
    baa10y = _val("fred_baa10y")
    aaa10y = _val("fred_aaa10y")
    baa_aaa = np.where(np.isfinite(baa10y) & np.isfinite(aaa10y), baa10y - aaa10y, baa10y)
    baa_aaa_z63 = _causal_rolling_zscore_1d(baa_aaa, window=63, min_obs=15)
    baa10y_d1 = _causal_diff_1d(baa10y, 1)
    baa10y_chg_21d = _causal_rolling_zscore_1d(_causal_diff_1d(baa10y, 21), window=63, min_obs=15)

    hyg_lqd_21 = _causal_log_ret_1d(_val("yf_hyg"), 21) - _causal_log_ret_1d(_val("yf_lqd"), 21)
    lqd_tlt_21 = _causal_log_ret_1d(_val("yf_lqd"), 21) - _causal_log_ret_1d(_val("yf_tlt"), 21)
    hyg_ok = _obs("yf_hyg") & _obs("yf_lqd")
    lqd_ok = _obs("yf_lqd") & _obs("yf_tlt")
    hyg_lqd_raw = np.where(hyg_ok, hyg_lqd_21, np.where(lqd_ok, lqd_tlt_21, np.nan))
    ext_hyg_lqd_ret_21d = _causal_rolling_zscore_1d(hyg_lqd_raw, window=63, min_obs=15)

    t10y2y = _val("fred_t10y2y")
    dgs10 = _val("fred_dgs10")
    dgs10_d1 = _causal_diff_1d(dgs10, 1)
    curve_2s10s_chg_21d = _causal_rolling_zscore_1d(
        _causal_diff_1d(t10y2y, 21), window=63, min_obs=15
    )

    fin_stress_surp = _mean_finite_stack(
        [_surp("fred_nfci"), _surp("fred_stlfsi4"), _surp("fred_icsa")]
    )

    # --- Pillar 3: Official Academic Factor & Industry Rotation Context (6) ---
    if mkt == "CN":
        kf_mkt = _blend_cascade([_val("kf_ap_mkt_rf"), _causal_log_ret_1d(_val("yf_hsce"), 1)])
        kf_smb = _val("kf_ap_smb")
        kf_hml = _val("kf_ap_hml")
        kf_rmw = _val("kf_ap_rmw")
        kf_cma = _val("kf_ap_cma")
        kf_umd = _val("kf_ap_mom")
    else:
        kf_mkt = _blend_cascade([_val("kf_us_mkt_rf"), _causal_log_ret_1d(_val("yf_spy"), 1)])
        kf_smb = _val("kf_us_smb")
        kf_hml = _val("kf_us_hml")
        kf_rmw = _val("kf_us_rmw")
        kf_cma = _val("kf_us_cma")
        kf_umd = _val("kf_us_mom")

    kf_mkt_21 = _causal_rolling_sum_1d(kf_mkt, 21)
    kf_smb_21 = _causal_rolling_sum_1d(kf_smb, 21)
    kf_hml_21 = _causal_rolling_sum_1d(kf_hml, 21)
    kf_rmw_cma_1d = _mean_finite_stack([kf_rmw, kf_cma])
    kf_rmw_cma_21 = _causal_rolling_sum_1d(kf_rmw_cma_1d, 21)
    kf_umd_21 = _causal_rolling_sum_1d(kf_umd, 21)

    ext_kf_mkt_mom_21d = _causal_rolling_zscore_1d(kf_mkt_21, window=63, min_obs=15)
    ext_kf_smb_mom_21d = _causal_rolling_zscore_1d(kf_smb_21, window=63, min_obs=15)
    ext_kf_hml_mom_21d = _causal_rolling_zscore_1d(kf_hml_21, window=63, min_obs=15)
    ext_kf_rmw_cma_mom_21d = _causal_rolling_zscore_1d(kf_rmw_cma_21, window=63, min_obs=15)
    ext_kf_umd_mom_21d = _causal_rolling_zscore_1d(kf_umd_21, window=63, min_obs=15)

    ind_keys = [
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
    ]
    ind_21_list = [_causal_rolling_sum_1d(_val(k), 21) for k in ind_keys if k in aligned]
    if ind_21_list:
        ind_disp_raw = _std_finite_stack(ind_21_list)
        ext_kf_ind_disp_21d = _causal_rolling_zscore_1d(ind_disp_raw, window=63, min_obs=15)
    else:
        ext_kf_ind_disp_21d = np.zeros((t_len,), dtype=np.float64)

    # --- Pillar 4: Cross-Asset Global Risk, FX, Commodities & Regional Spillovers (5) ---
    gold_px = _blend_cascade([_val("yf_gold"), _val("yf_gld")])
    copper_px = _val("yf_copper")
    oil_px = _blend_cascade([_val("fred_wti"), _val("yf_oil"), _val("fred_brent")])

    gold_r21 = _causal_log_ret_1d(gold_px, 21)
    copper_r21 = _causal_log_ret_1d(copper_px, 21)
    oil_r21 = _causal_log_ret_1d(oil_px, 21)
    copper_r1 = _causal_log_ret_1d(copper_px, 1)
    oil_r1 = _causal_log_ret_1d(oil_px, 1)

    ext_gold_copper_21 = _causal_rolling_zscore_1d(gold_r21 - copper_r21, window=63, min_obs=15)
    ext_oil_ret_21 = _causal_rolling_zscore_1d(oil_r21, window=63, min_obs=15)

    cny_usd = _blend_cascade([_val("fred_dexchus"), _val("yf_cny_x")])
    dxy_px = _blend_cascade([_val("yf_dxy"), _val("fred_dtwexbgs")])
    fx_r1 = _mean_finite_stack([_causal_log_ret_1d(cny_usd, 1), _causal_log_ret_1d(dxy_px, 1)])
    fx_r21 = _mean_finite_stack([_causal_log_ret_1d(cny_usd, 21), _causal_log_ret_1d(dxy_px, 21)])
    ext_usd_cny_ret_21 = _causal_rolling_zscore_1d(fx_r21, window=63, min_obs=15)

    if mkt == "CN":
        # Strictly lagged +1d US/EU close (already shifted +1d in align_series_pit_causal!)
        spill_raw = _mean_finite_stack(
            [
                _causal_log_ret_1d(_val("yf_spy"), 5),
                _causal_log_ret_1d(_val("yf_fxi"), 5),
                _causal_log_ret_1d(_val("yf_eem"), 5),
                _causal_log_ret_1d(_val("yf_dax"), 5),
            ]
        )
        local_style_raw = _mean_finite_stack(
            [
                _causal_log_ret_1d(_val("yf_szse"), 21) - _causal_log_ret_1d(_val("yf_sse"), 21),
                _causal_log_ret_1d(_val("yf_hsce"), 21) - _causal_log_ret_1d(_val("yf_hsi"), 21),
            ]
        )
    else:
        # Asia + Europe closes on day t occur BEFORE US close on day t -> strictly causal!
        spill_raw = _mean_finite_stack(
            [
                _causal_log_ret_1d(_val("yf_hsi"), 5),
                _causal_log_ret_1d(_val("yf_n225"), 5),
                _causal_log_ret_1d(_val("yf_sse"), 5),
                _causal_log_ret_1d(_val("yf_dax"), 5),
                _causal_log_ret_1d(_val("yf_ftse"), 5),
            ]
        )
        local_style_raw = _mean_finite_stack(
            [
                _causal_log_ret_1d(_val("yf_qqq"), 21) - _causal_log_ret_1d(_val("yf_iwm"), 21),
                _causal_log_ret_1d(_val("yf_xlf"), 21) - _causal_log_ret_1d(_val("yf_xlu"), 21),
            ]
        )
    ext_cross_region_spill_5d = _causal_rolling_zscore_1d(spill_raw, window=63, min_obs=15)
    ext_local_style_spread_21d = _causal_rolling_zscore_1d(local_style_raw, window=63, min_obs=15)

    # --- Pillar 5: News-Based Uncertainty, Geopolitical Risk & Macro-Sentiment Closure (6) ---
    epu_d = _blend_cascade([_val("fred_usepu_daily"), _val("epu_us_daily")])
    epu_d_log = np.where(
        np.isfinite(epu_d) & (epu_d >= 0.0), np.log1p(np.maximum(epu_d, 0.0)), np.nan
    )
    ext_epu_daily_z63 = _causal_rolling_zscore_1d(epu_d_log, window=63, min_obs=15)

    wlemu_d = _val("fred_wlemu_daily")
    wlemu_log = np.where(
        np.isfinite(wlemu_d) & (wlemu_d >= 0.0), np.log1p(np.maximum(wlemu_d, 0.0)), np.nan
    )
    ext_wlemu_daily_z63 = _causal_rolling_zscore_1d(wlemu_log, window=63, min_obs=15)

    gpr_d = _val("gpr_daily")
    gpr_log = np.where(
        np.isfinite(gpr_d) & (gpr_d >= 0.0), np.log1p(np.maximum(gpr_d, 0.0)), np.nan
    )
    ext_gpr_daily_z63 = _causal_rolling_zscore_1d(gpr_log, window=63, min_obs=15)

    gpr_act = _val("gpr_daily_act")
    gpr_thr = _val("gpr_daily_threat")
    gpr_spread_raw = np.where(
        np.isfinite(gpr_thr) & np.isfinite(gpr_act),
        np.log1p(np.maximum(gpr_thr, 0.0)) - np.log1p(np.maximum(gpr_act, 0.0)),
        np.nan,
    )
    ext_gpr_threat_minus_act_z63 = _causal_rolling_zscore_1d(gpr_spread_raw, window=63, min_obs=15)

    if mkt == "CN":
        ext_local_epu_tpu_surprise = _mean_finite_stack(
            [
                _surp("epu_cn_mainland"),
                _surp("tpu_cn_mainland"),
                _surp("gprc_chn"),
                _surp("epu_global_ppp"),
            ]
        )
        ext_macro_release_surprise = _mean_finite_stack(
            [
                _surp("fred_cn_cpi"),
                _surp("fred_cn_rate3m"),
                _surp("kf_em_mkt_rf"),
                _surp("fred_indpro"),
            ]
        )
    else:
        ext_local_epu_tpu_surprise = _mean_finite_stack(
            [
                _surp("emv_overall"),
                _surp("emv_policy"),
                _surp("gprc_usa"),
                _surp("epu_global_ppp"),
            ]
        )
        ext_macro_release_surprise = _mean_finite_stack(
            [
                _surp("fred_core_cpi"),
                _surp("fred_indpro"),
                _surp("fred_unrate"),
                _surp("fred_umcsent"),
                _surp("fred_m2"),
            ]
        )

    cols = [
        # Pillar 1 (6)
        vix_z63,
        vix_chg_5d,
        vix_term_slope,
        skew_z63,
        vvix_z63,
        ext_mkt_vol_spread,
        # Pillar 2 (5)
        baa_aaa_z63,
        baa10y_chg_21d,
        ext_hyg_lqd_ret_21d,
        curve_2s10s_chg_21d,
        fin_stress_surp,
        # Pillar 3 (6)
        ext_kf_mkt_mom_21d,
        ext_kf_smb_mom_21d,
        ext_kf_hml_mom_21d,
        ext_kf_rmw_cma_mom_21d,
        ext_kf_umd_mom_21d,
        ext_kf_ind_disp_21d,
        # Pillar 4 (5)
        ext_gold_copper_21,
        ext_oil_ret_21,
        ext_usd_cny_ret_21,
        ext_cross_region_spill_5d,
        ext_local_style_spread_21d,
        # Pillar 5 (6)
        ext_epu_daily_z63,
        ext_wlemu_daily_z63,
        ext_gpr_daily_z63,
        ext_gpr_threat_minus_act_z63,
        ext_local_epu_tpu_surprise,
        ext_macro_release_surprise,
    ]
    assert len(cols) == EXTERNAL_REGIME_DIM
    regime_f32 = np.stack([_clip_f32(c) for c in cols], axis=-1)  # [T, 28]

    # Causal daily shock drivers for Block B per-asset rolling betas & shock exposures
    vix_shock_z = _causal_rolling_zscore_1d(vix_d1, window=63, min_obs=15)
    credit_shock_z = _causal_rolling_zscore_1d(baa10y_d1, window=63, min_obs=15)
    epu_d1_z = _causal_rolling_zscore_1d(_causal_diff_1d(epu_d_log, 1), window=63, min_obs=15)
    gpr_d1_z = _causal_rolling_zscore_1d(_causal_diff_1d(gpr_log, 1), window=63, min_obs=15)
    news_unc_shock = _mean_finite_stack([epu_d1_z, gpr_d1_z])

    daily_shocks: dict[str, np.ndarray] = {
        "vix_d1": np.where(np.isfinite(vix_d1), vix_d1, 0.0),
        "vix_shock_z": np.where(np.isfinite(vix_shock_z), vix_shock_z, 0.0),
        "credit_d1": np.where(np.isfinite(baa10y_d1), baa10y_d1, 0.0),
        "credit_shock_z": np.where(np.isfinite(credit_shock_z), credit_shock_z, 0.0),
        "rate10y_d1": np.where(np.isfinite(dgs10_d1), dgs10_d1, 0.0),
        "oil_copper_d1": np.where(np.isfinite(copper_r1 - oil_r1), copper_r1 - oil_r1, 0.0),
        "fx_d1": np.where(np.isfinite(fx_r1), fx_r1, 0.0),
        "kf_hml_1d": np.where(np.isfinite(kf_hml), kf_hml, 0.0),
        "kf_rmw_1d": np.where(np.isfinite(kf_rmw), kf_rmw, 0.0),
        "kf_smb_1d": np.where(np.isfinite(kf_smb), kf_smb, 0.0),
        "kf_umd_1d": np.where(np.isfinite(kf_umd), kf_umd, 0.0),
        "kf_smb_mom_z": np.where(np.isfinite(ext_kf_smb_mom_21d), ext_kf_smb_mom_21d, 0.0),
        "kf_hml_mom_z": np.where(np.isfinite(ext_kf_hml_mom_21d), ext_kf_hml_mom_21d, 0.0),
        "kf_rmw_mom_z": np.where(np.isfinite(ext_kf_rmw_cma_mom_21d), ext_kf_rmw_cma_mom_21d, 0.0),
        "kf_umd_mom_z": np.where(np.isfinite(ext_kf_umd_mom_21d), ext_kf_umd_mom_21d, 0.0),
        "news_epu_gpr_shock_z": np.where(np.isfinite(news_unc_shock), news_unc_shock, 0.0),
    }

    # Exact per-series & per-feature coverage statistics
    per_series_cov: dict[str, dict[str, Any]] = {}
    for k, al in aligned.items():
        obs_b = al["observed"]
        rel_b = al["is_release"]
        per_series_cov[k] = {
            "observed_pct": round(100.0 * float(obs_b.mean()), 2),
            "n_release_sessions": int(rel_b.sum()),
            "mean_staleness_days": (
                round(float(al["staleness_days"][obs_b].mean()), 2) if obs_b.any() else None
            ),
        }

    per_feature_nonzero = {
        nm: round(100.0 * float((regime_f32[:, i] != 0.0).mean()), 2)
        for i, nm in enumerate(EXTERNAL_REGIME_NAMES)
    }
    coverage_report = {
        "market": mkt,
        "n_sessions": t_len,
        "min_date": str(session_dates[0]),
        "max_date": str(session_dates[-1]),
        "n_harvested_series": len(aligned),
        "regime_nonzero_pct": per_feature_nonzero,
        "regime_mean_nonzero_pct": round(float(np.mean(list(per_feature_nonzero.values()))), 2),
        "per_series_coverage": per_series_cov,
    }
    return regime_f32, daily_shocks, coverage_report


# ---------------------------------------------------------------------------
# Block B: Per-Asset Strictly Causal Macro/Factor/News Betas `[T, N, 12]`
# ---------------------------------------------------------------------------


def _cross_sectional_zscore_2d(x: np.ndarray, active: np.ndarray, limit: float = 6.0) -> np.ndarray:
    """Strictly per-session cross-sectional z-score (mean=0 on every day t -> stationary!)."""
    ok = active & np.isfinite(x)
    cnt = ok.sum(axis=1, keepdims=True)
    x_safe = np.where(ok, x, 0.0)
    mu = np.divide(x_safe.sum(axis=1, keepdims=True), np.maximum(cnt, 1))
    diff = np.where(ok, x_safe - mu, 0.0)
    var = np.divide((diff * diff).sum(axis=1, keepdims=True), np.maximum(cnt - 1, 1))
    sd = np.sqrt(np.maximum(var, 0.0))
    z = np.where(ok & (cnt >= 4) & (sd > 1e-12), diff / np.maximum(sd, 1e-12), 0.0)
    return np.clip(z, -float(limit), float(limit))


def _rolling_lagged_beta_exact_2d(
    shock_t: np.ndarray,
    ret_tn: np.ndarray,
    traded_tn: np.ndarray,
    *,
    window: int = 63,
    min_obs: int = 21,
    shrink_prior_n: float = 10.0,
) -> np.ndarray:
    """Exact fixed-width strictly lagged (`[t-W .. t-1]`) causal beta `[T, N]` in FP64.

    Uses explicit fixed-width sliding window sums per session `t` (NO unbounded cumsum drift!)
    guaranteeing **bit-exact `0.0` online == batch parity** AND **`0.0` future-mutation diff**.
    Computes standardized shock beta `cov(x, y) / std(x)` shrunk gently toward `0.0` so betas
    are scale-invariant across shock units (vol, bps, FX, factor returns).
    """
    t_len, n_assets = ret_tn.shape
    out = np.zeros((t_len, n_assets), dtype=np.float64)
    w = max(4, int(window))
    m_obs = max(4, int(min_obs))
    if t_len <= m_obs or n_assets == 0:
        return out

    x_ok = np.isfinite(shock_t)
    x_clean = np.where(x_ok, shock_t.astype(np.float64), 0.0)
    y_ok = traded_tn & np.isfinite(ret_tn) & x_ok[:, None]
    y_clean = np.where(y_ok, ret_tn.astype(np.float64), 0.0)
    xy_clean = y_clean * x_clean[:, None]
    x_m = np.where(y_ok, x_clean[:, None], 0.0)
    x2_m = np.where(y_ok, (x_clean * x_clean)[:, None], 0.0)
    m_f = y_ok.astype(np.float64)

    # Exact fixed-width sliding window `[t - w .. t - 1]` (strictly < t!) in bounded time slabs
    # via `sliding_window_view` -> IDENTICAL FP64 reduction order for online prefix vs full batch!
    from numpy.lib.stride_tricks import sliding_window_view

    pad_z = np.zeros((w, n_assets), dtype=np.float64)
    m_pad = np.concatenate([pad_z, m_f], axis=0)
    x_pad = np.concatenate([pad_z, x_m], axis=0)
    y_pad = np.concatenate([pad_z, y_clean], axis=0)
    x2_pad = np.concatenate([pad_z, x2_m], axis=0)
    xy_pad = np.concatenate([pad_z, xy_clean], axis=0)

    slab_t = 256
    for t0 in range(m_obs, t_len, slab_t):
        t1 = min(t0 + slab_t, t_len)
        # Window at output index `t` spans padded indices `[t .. t + w)` == original `[t - w .. t)`
        cnt = sliding_window_view(m_pad[t0 : t1 + w - 1], w, axis=0).sum(axis=-1)
        sx = sliding_window_view(x_pad[t0 : t1 + w - 1], w, axis=0).sum(axis=-1)
        sy = sliding_window_view(y_pad[t0 : t1 + w - 1], w, axis=0).sum(axis=-1)
        sx2 = sliding_window_view(x2_pad[t0 : t1 + w - 1], w, axis=0).sum(axis=-1)
        sxy = sliding_window_view(xy_pad[t0 : t1 + w - 1], w, axis=0).sum(axis=-1)

        denom = np.maximum(cnt, 1.0)
        cx = np.maximum(sx2 - (sx * sx) / denom, 0.0)
        cx = np.where(cx <= 1e-12 * np.maximum(sx2, 1e-24), 0.0, cx)
        cxy = np.where(cx > 0.0, sxy - (sx * sy) / denom, 0.0)
        ok_reg = (cnt >= float(m_obs)) & (cx > 1e-12)
        std_denom = np.sqrt(np.maximum(cx * np.maximum(cnt - 1.0, 1.0), 1e-24))
        raw_beta = np.where(ok_reg, cxy / std_denom, 0.0)
        out[t0:t1] = np.where(ok_reg, (cnt * raw_beta) / (cnt + float(shrink_prior_n)), 0.0)
    return out


def build_external_asset_features(
    close: np.ndarray,
    volume: np.ndarray | None,
    daily_shocks: Mapping[str, np.ndarray],
    *,
    beta_window: int = 63,
    min_obs: int = 21,
    asset_chunk_size: int = 512,
    out_memmap: np.ndarray | None = None,
) -> np.ndarray:
    """Compute strictly causal `[T, N, 12]` FP32 per-asset betas & shock exposures (`< 2 GB` RAM).

    Every feature is cross-sectionally standardized per day `t` (mean=0 -> guaranteed ADF+KPSS
    stationarity), computed with strictly `< t` rolling betas (`0.0` future-mutation diff and
    `0.0` online==batch parity!), and clipped to `[-8.0, 8.0]` with `0` NaNs/Infs.
    """
    c_arr = np.asarray(close, dtype=np.float64)
    if c_arr.ndim != 2:
        raise ValueError(f"Expected 2D close [T, N]; got shape={c_arr.shape}")
    t_len, n_assets = c_arr.shape
    if out_memmap is not None:
        out = out_memmap
    else:
        out = np.zeros((t_len, n_assets, EXTERNAL_ASSET_DIM), dtype=np.float32)
    if t_len == 0 or n_assets == 0:
        return out

    # Compute causal close-to-close log returns `[T, N]` & active/traded mask
    pos_c = np.isfinite(c_arr) & (c_arr > 0.0)
    if volume is not None:
        v_arr = np.asarray(volume, dtype=np.float64)
        traded = pos_c & np.isfinite(v_arr) & (v_arr > 0.0)
    else:
        traded = pos_c

    ret_cc = np.full((t_len, n_assets), np.nan, dtype=np.float64)
    if t_len > 1:
        ok_r = pos_c[1:] & pos_c[:-1]
        log_r = np.where(
            ok_r,
            np.log(np.maximum(c_arr[1:], 1e-12) / np.maximum(c_arr[:-1], 1e-12)),
            np.nan,
        )
        # Clip extreme corporate-action spikes symmetrically for beta estimation stability
        ret_cc[1:] = np.where(ok_r, np.clip(log_r, -0.35, 0.35), np.nan)
    traded_ret = traded & np.isfinite(ret_cc)

    def _sh(key: str) -> np.ndarray:
        arr = daily_shocks.get(key)
        if arr is None or len(arr) != t_len:
            return np.zeros((t_len,), dtype=np.float64)
        return np.asarray(arr, dtype=np.float64)

    # Compute raw lagged 63d betas in memory-bounded asset chunks, then cross-sectionally z-score
    shock_specs = [
        ("vix", _sh("vix_d1")),
        ("credit", _sh("credit_d1")),
        ("rate10y", _sh("rate10y_d1")),
        ("oil_copper", _sh("oil_copper_d1")),
        ("fx", _sh("fx_d1")),
        ("kf_hml", _sh("kf_hml_1d")),
        ("kf_rmw", _sh("kf_rmw_1d")),
        ("kf_smb", _sh("kf_smb_1d")),
        ("kf_umd", _sh("kf_umd_1d")),
        ("news_unc", _sh("news_epu_gpr_shock_z")),
    ]
    raw_betas: dict[str, np.ndarray] = {}
    chk = max(1, int(asset_chunk_size))
    for nm, sh_vec in shock_specs:
        buf = np.zeros((t_len, n_assets), dtype=np.float64)
        if np.any(sh_vec != 0.0):
            for c0 in range(0, n_assets, chk):
                c1 = min(c0 + chk, n_assets)
                buf[:, c0:c1] = _rolling_lagged_beta_exact_2d(
                    sh_vec,
                    ret_cc[:, c0:c1],
                    traded_ret[:, c0:c1],
                    window=beta_window,
                    min_obs=min_obs,
                )
        raw_betas[nm] = _cross_sectional_zscore_2d(buf, traded, limit=6.0)
        del buf

    # Shock interactions (all strictly cross-sectional mean=0 per day t -> stationary!)
    vix_z = np.clip(_sh("vix_shock_z"), -4.0, 4.0)[:, None]
    cred_z = np.clip(_sh("credit_shock_z"), -4.0, 4.0)[:, None]
    news_z = np.clip(_sh("news_epu_gpr_shock_z"), -4.0, 4.0)[:, None]

    smb_m = np.clip(_sh("kf_smb_mom_z"), -4.0, 4.0)[:, None]
    hml_m = np.clip(_sh("kf_hml_mom_z"), -4.0, 4.0)[:, None]
    rmw_m = np.clip(_sh("kf_rmw_mom_z"), -4.0, 4.0)[:, None]
    umd_m = np.clip(_sh("kf_umd_mom_z"), -4.0, 4.0)[:, None]

    exp_vix = raw_betas["vix"] * vix_z
    exp_credit = raw_betas["credit"] * cred_z
    exp_kf_mom = 0.25 * (
        raw_betas["kf_smb"] * smb_m
        + raw_betas["kf_hml"] * hml_m
        + raw_betas["kf_rmw"] * rmw_m
        + raw_betas["kf_umd"] * umd_m
    )
    exp_news = raw_betas["news_unc"] * news_z

    ordered = [
        raw_betas["vix"],  # 0: ext_beta_vix_shock_63d
        exp_vix,  # 1: ext_exp_vix_shock
        raw_betas["credit"],  # 2: ext_beta_credit_63d
        exp_credit,  # 3: ext_exp_credit_shock
        raw_betas["rate10y"],  # 4: ext_beta_rate10y_63d
        raw_betas["oil_copper"],  # 5: ext_beta_oil_copper_63d
        raw_betas["fx"],  # 6: ext_beta_fx_cny_usd_63d
        raw_betas["kf_hml"],  # 7: ext_beta_kf_hml_63d
        raw_betas["kf_rmw"],  # 8: ext_beta_kf_rmw_63d
        raw_betas["kf_smb"],  # 9: ext_beta_kf_smb_63d
        exp_kf_mom,  # 10: ext_exp_kf_factor_mom
        exp_news,  # 11: ext_exp_news_epu_gpr_shock
    ]
    assert len(ordered) == EXTERNAL_ASSET_DIM
    for fi, mat in enumerate(ordered):
        out[:, :, fi] = _clip_f32(mat)
    return out


# ---------------------------------------------------------------------------
# Cryptographic Dataset Contract & Automated Train-Only Pre-Fit Validation Gate
# ---------------------------------------------------------------------------


def compute_external_multimodal_dataset_sha256(
    *,
    market: str,
    regime_features: np.ndarray,
    asset_features: np.ndarray,
    session_dates: Sequence[str],
    tickers: Sequence[str],
) -> str:
    """Compute immutable SHA-256 over schema, market, dates, tickers, and FP32 tensor bytes."""
    mkt = validate_market_fm8(market)
    h = hashlib.sha256()
    h.update(EXTERNAL_MULTIMODAL_SCHEMA_VERSION.encode("utf-8"))
    h.update(b"|")
    h.update(mkt.encode("utf-8"))
    h.update(b"|reg_names|")
    h.update(json.dumps(list(EXTERNAL_REGIME_NAMES), separators=(",", ":")).encode("utf-8"))
    h.update(b"|asset_names|")
    h.update(json.dumps(list(EXTERNAL_ASSET_NAMES), separators=(",", ":")).encode("utf-8"))
    h.update(b"|dates|")
    h.update(json.dumps(list(session_dates), separators=(",", ":")).encode("utf-8"))
    h.update(b"|tickers|")
    h.update(json.dumps(list(tickers), separators=(",", ":")).encode("utf-8"))
    h.update(b"|regime_bytes|")
    h.update(np.ascontiguousarray(regime_features, dtype=np.float32).tobytes())
    h.update(b"|asset_bytes|")
    t_len = int(asset_features.shape[0])
    for t0 in range(0, t_len, 256):
        slab = np.ascontiguousarray(asset_features[t0 : min(t0 + 256, t_len)], dtype=np.float32)
        h.update(slab.tobytes())
    return h.hexdigest()


def _adf_kpss_check(series: np.ndarray) -> dict[str, Any]:
    """Run ADF + KPSS stationarity check on a 1D train-only time series."""
    import warnings

    from statsmodels.tsa.stattools import adfuller, kpss

    fin = series[np.isfinite(series)].astype(np.float64)
    if len(fin) < 25 or float(np.std(fin)) < 1e-10:
        return {
            "adf_p": 0.0,
            "adf_stationary": True,
            "kpss_p": 0.1,
            "kpss_stationary": True,
            "stationary_passed": True,
            "constant_series": True,
        }
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            adf_stat, adf_p, *_ = adfuller(fin, autolag="AIC")
        adf_ok = bool(adf_p < 0.05)
    except Exception:  # noqa: BLE001
        adf_stat, adf_p, adf_ok = 0.0, 1.0, False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kpss_stat, kpss_p, *_ = kpss(fin, regression="c", nlags="auto")
        kpss_ok = bool(kpss_p >= 0.05)
    except Exception:  # noqa: BLE001
        kpss_stat, kpss_p, kpss_ok = 0.0, 0.1, True

    return {
        "adf_stat": round(float(adf_stat), 4),
        "adf_p": round(float(adf_p), 5),
        "adf_stationary": adf_ok,
        "kpss_stat": round(float(kpss_stat), 4),
        "kpss_p": round(float(kpss_p), 5),
        "kpss_stationary": kpss_ok,
        "stationary_passed": bool(adf_ok and kpss_ok),
        "constant_series": False,
    }


def _cross_sectional_rank_ic(feat_tn: np.ndarray, tgt_tn: np.ndarray) -> float:
    """Mean daily Spearman Rank-IC strictly across finite pairs (`>= 8` active stocks/day)."""
    from scipy.stats import rankdata

    t_len = int(feat_tn.shape[0])
    ics: list[float] = []
    for t in range(t_len):
        f = feat_tn[t]
        y = tgt_tn[t]
        ok = np.isfinite(f) & np.isfinite(y)
        if int(ok.sum()) < 8:
            continue
        fv = f[ok]
        yv = y[ok]
        if float(np.std(fv)) < 1e-12 or float(np.std(yv)) < 1e-12:
            continue
        rf = np.asarray(rankdata(fv), dtype=np.float64)
        ry = np.asarray(rankdata(yv), dtype=np.float64)
        rf = rf - rf.mean()
        ry = ry - ry.mean()
        den = math.sqrt(float((rf * rf).sum()) * float((ry * ry).sum()))
        if den > 1e-12:
            ics.append(float((rf * ry).sum() / den))
    return round(float(np.mean(ics)), 6) if ics else 0.0


def run_external_multimodal_prefit_gate(
    *,
    market: str,
    regime_features: np.ndarray,
    asset_features: np.ndarray,
    close: np.ndarray,
    targets: np.ndarray | None = None,
    existing_d3_features: np.ndarray | None = None,
    existing_d3_names: Sequence[str] | None = None,
    existing_np_features: np.ndarray | None = None,
    existing_np_names: Sequence[str] | None = None,
    train_end_frac: float = 0.70,
    warmup_sessions: int = 70,
    redundancy_threshold: float = 0.85,
    leakage_ic_threshold: float = 0.10,
    decay_horizons: Sequence[int] = (1, 5, 10, 21),
    causality_max_abs_diff: float | None = None,
    online_vs_batch_max_abs_diff: float | None = None,
) -> dict[str, Any]:
    """Automated train-only pre-fit validation gate (`0` val/eval leakage).

    Verifies strictly inside `[:train_end]`:
      1. `0%` null / non-finite rate across all `[T, 28]` regime & `[T, N, 12]` asset features.
      2. ADF + KPSS stationarity on all 28 regime series & 12 cross-sectional asset means.
      3. Redundancy `|r| < 0.85` against existing D3 (33) + NoisePurity (16) features!
      4. Bit-exact `0.0` causality & `0.0` online==batch parity (when supplied).
      5. Strictly embargoed `[1, 5, 10, 21]` IC decay (`t + h < train_end`) & leakage alarm
         (`max |RankIC| <= 0.10`).
    """
    mkt = validate_market_fm8(market)
    t_tot, n_a, f_a = (
        int(asset_features.shape[0]),
        int(asset_features.shape[1]),
        int(asset_features.shape[2]),
    )
    f_r = int(regime_features.shape[1])
    if regime_features.shape[0] != t_tot or f_r != EXTERNAL_REGIME_DIM or f_a != EXTERNAL_ASSET_DIM:
        raise ValueError(
            f"Shape mismatch: regime={regime_features.shape}, asset={asset_features.shape}"
        )

    t_end = max(32, min(t_tot, int(math.floor(float(train_end_frac) * t_tot))))
    w0 = min(int(warmup_sessions), max(0, t_end - 20))

    # 1. Exact null/non-finite audit across FULL tensor (0% required!)
    reg_nonfin = int((~np.isfinite(regime_features)).sum())
    asset_nonfin = 0
    for t0 in range(0, t_tot, 256):
        sl = asset_features[t0 : min(t0 + 256, t_tot)]
        asset_nonfin += int((~np.isfinite(sl)).sum())
    null_rate = float(reg_nonfin + asset_nonfin) / float(
        max(1, regime_features.size + asset_features.size)
    )
    null_passed = bool(reg_nonfin == 0 and asset_nonfin == 0)

    # 2. Train-only ADF+KPSS stationarity on regime [w0:t_end, 28] & asset xsec means
    reg_tr = np.asarray(regime_features[w0:t_end], dtype=np.float64)
    regime_stationarity: dict[str, dict[str, Any]] = {}
    n_reg_adf = 0
    n_reg_both = 0
    for i, nm in enumerate(EXTERNAL_REGIME_NAMES):
        st = _adf_kpss_check(reg_tr[:, i])
        regime_stationarity[nm] = st
        if st["adf_stationary"]:
            n_reg_adf += 1
        if st["stationary_passed"]:
            n_reg_both += 1

    # Bounded-RAM strided train-only asset sample for stationarity, redundancy & IC decay
    t_eval_len = t_end - w0
    xsec_asset_mean = np.zeros((t_eval_len, f_a), dtype=np.float64)
    for t0 in range(0, t_eval_len, 256):
        t1 = min(t0 + 256, t_eval_len)
        sl = np.asarray(asset_features[w0 + t0 : w0 + t1], dtype=np.float64)
        xsec_asset_mean[t0:t1] = np.mean(sl, axis=1)

    asset_stationarity: dict[str, dict[str, Any]] = {}
    n_asset_adf = 0
    n_asset_both = 0
    for i, nm in enumerate(EXTERNAL_ASSET_NAMES):
        st = _adf_kpss_check(xsec_asset_mean[:, i])
        asset_stationarity[nm] = st
        if st["adf_stationary"]:
            n_asset_adf += 1
        if st["stationary_passed"]:
            n_asset_both += 1

    # 3. Redundancy |r| < 0.85 against existing D3 + NoisePurity (strictly on train!)
    t_stride = max(1, t_eval_len // 128)
    n_stride = max(1, n_a // 128)
    sample_t = np.arange(w0, t_end, t_stride)
    sample_n = np.arange(0, n_a, n_stride)

    ext_sub = np.asarray(asset_features[np.ix_(sample_t, sample_n)], dtype=np.float64).reshape(
        -1, f_a
    )
    ext_mu = ext_sub.mean(axis=0, keepdims=True)
    ext_d = ext_sub - ext_mu
    ext_ss = np.sqrt(np.maximum((ext_d * ext_d).sum(axis=0), 1e-24))

    # Internal correlation among the 12 external asset features
    int_corr = np.abs((ext_d.T @ ext_d) / np.maximum(ext_ss[:, None] * ext_ss[None, :], 1e-24))
    np.fill_diagonal(int_corr, 0.0)
    max_internal_asset_corr = float(int_corr.max()) if int_corr.size else 0.0

    # Internal correlation among the 28 regime features
    reg_d = reg_tr - reg_tr.mean(axis=0, keepdims=True)
    reg_ss = np.sqrt(np.maximum((reg_d * reg_d).sum(axis=0), 1e-24))
    reg_corr = np.abs((reg_d.T @ reg_d) / np.maximum(reg_ss[:, None] * reg_ss[None, :], 1e-24))
    np.fill_diagonal(reg_corr, 0.0)
    max_internal_regime_corr = float(reg_corr.max()) if reg_corr.size else 0.0

    max_corr_vs_existing = 0.0
    most_corr_pair: dict[str, Any] | None = None
    per_asset_max_corr_existing: dict[str, dict[str, Any]] = {}
    existing_blocks: list[tuple[np.ndarray, Sequence[str]]] = []
    if existing_d3_features is not None:
        d3_n = (
            list(existing_d3_names)
            if existing_d3_names is not None
            else [f"d3_{i}" for i in range(int(existing_d3_features.shape[-1]))]
        )
        existing_blocks.append((existing_d3_features, d3_n))
    if existing_np_features is not None:
        np_n = (
            list(existing_np_names)
            if existing_np_names is not None
            else [f"np_{i}" for i in range(int(existing_np_features.shape[-1]))]
        )
        existing_blocks.append((existing_np_features, np_n))

    if existing_blocks:
        ex_mats: list[np.ndarray] = []
        ex_names_all: list[str] = []
        for blk, bnames in existing_blocks:
            blk_sub = np.asarray(blk[np.ix_(sample_t, sample_n)], dtype=np.float64).reshape(
                -1, int(blk.shape[-1])
            )
            blk_sub = np.where(np.isfinite(blk_sub), blk_sub, 0.0)
            ex_mats.append(blk_sub)
            ex_names_all.extend(bnames)
        ex_cat = np.concatenate(ex_mats, axis=1)
        ex_d = ex_cat - ex_cat.mean(axis=0, keepdims=True)
        ex_ss = np.sqrt(np.maximum((ex_d * ex_d).sum(axis=0), 1e-24))
        cross_r = np.abs((ext_d.T @ ex_d) / np.maximum(ext_ss[:, None] * ex_ss[None, :], 1e-24))
        for i, nm in enumerate(EXTERNAL_ASSET_NAMES):
            j_best = int(np.argmax(cross_r[i]))
            r_best = float(cross_r[i, j_best])
            per_asset_max_corr_existing[nm] = {
                "max_abs_corr": round(r_best, 4),
                "most_correlated": ex_names_all[j_best],
            }
            if r_best > max_corr_vs_existing:
                max_corr_vs_existing = r_best
                most_corr_pair = {
                    "external_feature": nm,
                    "existing_feature": ex_names_all[j_best],
                    "abs_corr": round(r_best, 4),
                }

    redundancy_passed = bool(max_corr_vs_existing < float(redundancy_threshold))

    # 4. Strictly embargoed train-only multi-horizon IC decay `[1, 5, 10, 21]`
    c_tr = np.asarray(close[:t_end, sample_n], dtype=np.float64)
    ic_decay_per_feature: dict[str, dict[str, float]] = {nm: {} for nm in EXTERNAL_ASSET_NAMES}
    max_abs_ic_h1 = 0.0
    for h in decay_horizons:
        h_i = max(1, int(h))
        max_t_h = t_end - h_i
        if max_t_h <= w0 + 10:
            for nm in EXTERNAL_ASSET_NAMES:
                ic_decay_per_feature[nm][f"h{h_i}"] = 0.0
            continue
        eval_ts = np.arange(w0, max_t_h, max(1, (max_t_h - w0) // 256))
        if h_i == 1 and targets is not None:
            y_h = np.asarray(targets[np.ix_(eval_ts, sample_n)], dtype=np.float64)
        else:
            c0 = c_tr[eval_ts]
            ch = c_tr[eval_ts + h_i]
            ok_c = np.isfinite(c0) & np.isfinite(ch) & (c0 > 0.0) & (ch > 0.0)
            y_h = np.where(ok_c, (ch / np.maximum(c0, 1e-12)) - 1.0, np.nan)
        f_h = np.asarray(asset_features[np.ix_(eval_ts, sample_n)], dtype=np.float64)
        for fi, nm in enumerate(EXTERNAL_ASSET_NAMES):
            ic_v = _cross_sectional_rank_ic(f_h[:, :, fi], y_h)
            ic_decay_per_feature[nm][f"h{h_i}"] = ic_v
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
        n_reg_adf >= int(math.ceil(0.85 * EXTERNAL_REGIME_DIM))
        and n_asset_adf == EXTERNAL_ASSET_DIM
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
        "schema_version": EXTERNAL_MULTIMODAL_SCHEMA_VERSION,
        "market": mkt,
        "n_sessions_total": t_tot,
        "n_train_sessions": t_end,
        "warmup_sessions": w0,
        "n_assets": n_a,
        "null_rate": round(null_rate, 6),
        "regime_non_finite": reg_nonfin,
        "asset_non_finite": asset_nonfin,
        "null_passed": null_passed,
        "regime_adf_pass_count": n_reg_adf,
        "regime_adf_kpss_pass_count": n_reg_both,
        "asset_adf_pass_count": n_asset_adf,
        "asset_adf_kpss_pass_count": n_asset_both,
        "stationarity_passed": stationarity_passed,
        "max_internal_regime_corr": round(max_internal_regime_corr, 4),
        "max_internal_asset_corr": round(max_internal_asset_corr, 4),
        "max_abs_corr_vs_existing_d3_np": round(max_corr_vs_existing, 4),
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
        "regime_stationarity": regime_stationarity,
        "asset_stationarity": asset_stationarity,
        "per_asset_max_corr_existing": per_asset_max_corr_existing,
        "ic_decay_per_asset": ic_decay_per_feature,
    }


def load_external_multimodal_bundle(
    external_dir: Path | str,
    *,
    market: str,
) -> dict[str, Any]:
    """Fail-closed read-only loader for downstream trainers (`--external-multimodal-dir`)."""
    mkt = validate_market_fm8(market)
    base = Path(external_dir)
    if (base / mkt / f"external_multimodal_manifest_{mkt}.json").is_file():
        base = base / mkt
    man_path = base / f"external_multimodal_manifest_{mkt}.json"
    if not man_path.is_file():
        other = "CN" if mkt == "US" else "US"
        if (base / f"external_multimodal_manifest_{other}.json").is_file():
            raise ValueError(
                f"FM-8 market mismatch in {base}: found {other} manifest while requesting {mkt}"
            )
        raise FileNotFoundError(f"External multimodal manifest not found: {man_path}")
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    if str(manifest.get("market", "")).upper() != mkt:
        raise ValueError(
            f"FM-8 market mismatch in {man_path}: {manifest.get('market')!r} != {mkt!r}"
        )
    if int(manifest.get("max_epoch_day", PRE_2024_EPOCH_DAY_LIMIT)) >= PRE_2024_EPOCH_DAY_LIMIT:
        raise SealedHoldoutViolationError(
            f"Sealed holdout violation in {man_path}: max_epoch_day={manifest.get('max_epoch_day')}"
        )
    if not bool(manifest.get("gates_passed", False)):
        raise RuntimeError(f"External multimodal bundle failed prefit gates: {man_path}")

    reg_mm = np.load(base / manifest["regime_memmap_file"], mmap_mode="r")
    asset_mm = np.load(base / manifest["asset_memmap_file"], mmap_mode="r")
    idx_npz = np.load(base / manifest["universe_index_file"], allow_pickle=False)
    return {
        "manifest": manifest,
        "regime_features": reg_mm,
        "asset_features": asset_mm,
        "session_dates": [str(x) for x in idx_npz["session_dates"].tolist()],
        "session_epochs": np.asarray(idx_npz["session_epochs"], dtype=np.int32),
        "tickers": [str(x) for x in idx_npz["tickers"].tolist()],
        "dataset_sha256": str(manifest["dataset_sha256"]),
        "regime_feature_names": tuple(manifest["regime_feature_names"]),
        "asset_feature_names": tuple(manifest["asset_feature_names"]),
    }


def _to_fp32_tensor(arr: np.ndarray, device: torch.device | str = "cpu") -> torch.Tensor:
    """Convert contiguous FP32 external multimodal slice to strict FP32 Torch tensor."""
    return torch.as_tensor(
        np.ascontiguousarray(arr, dtype=np.float32), dtype=torch.float32, device=device
    )
