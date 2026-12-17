"""V15 Tier B Part 9: High-Density Orthogonal Public Data Layer & Unified 2-Dataset Connector.

Clean-room, zero-leakage, pure FP64/FP32 implementation of 5 orthogonal real-world public data
packs designed to enrich ``Unified2DatasetTape`` (``DATASET_1926_UNIFIED`` &
``DATASET_2000_UNIFIED``) across US equities (``US_EQ``), China A-shares (``CN_A``), and Crypto
24/7 (``CRYPTO_24X7``):

1. **Pack 1 — Fed Net Liquidity, Financial Conditions, Distressed Credit & Cross-Market FX /
   Commodities (Official FRED CSVs, 19 series):**
   - Exact USD reconciliation: ``fed_net_liquidity_usd = WALCL*1e6 - WTREGEN*1e6 - RRPONTSYD*1e9``
     aligned strictly on ``max(avail_ts_ns)`` (H.4.1 Wednesday levels released Thursday 16:30 ET;
     equities wait until strictly next US trading session open!).
   - Financial conditions (``NFCI``, ``ANFCI``, ``STLFSI4``), funding stress (``SOFR``, ``DFF``,
     ``TEDRATE``), distressed credit (``BAMLH0A3HYC``), inflation expectations (``T10YIE``,
     ``T5YIFR``), FX (``DEXCHUS``, ``DEXJPUS``, ``DEXUSEU``), commodities (``DCOILWTICO``,
     ``DCOILBRENTEU``, ``PCOPPUSDM`` PIT+30d), and daily US EPU (``USEPUINDXD``).
2. **Pack 2 — CFTC Commitments of Traders (COT, 1986->2023+, Official ``cftc.gov`` ZIPs):**
   - Legacy Futures-Only (1986+), Traders in Financial Futures (TFF, 2006+), and Disaggregated
     Futures-Only (2006+) across 11 canonical macro contracts (S&P 500, Nasdaq-100, 10Y/30Y UST,
     Gold, WTI Crude, Copper, EUR, JPY, USD Index, CME Bitcoin).
   - Exact DST-aware ``America/New_York`` Friday 15:30 ET release clock (shifted to next XNYS
     session on Friday holidays): ``CRYPTO_24X7`` sees ``>= release_ts_ns``; equity sessions wait
     until strictly next US trading session open (``avail_ts_ns``).
3. **Pack 3 — Official Ken French Data Library Daily Factor Benchmarks (1926->2023+, Dartmouth):**
   - 3-Factor (1926+), 5-Factor (1963+), Momentum (1926+), Short-Term Reversal (1926+), and
     Long-Term Reversal (1930+), converted from percent to exact FP64 decimals, tagged
     ``OBSERVED_EXTERNAL_BENCHMARK``, ``US_EQ`` only, ``avail_ts_ns`` strictly T+1 US open.
4. **Pack 4 — Historical Binance Vision UM Perpetual Funding Rates (2020->2023+, ``.CHECKSUM``):**
   - 20 liquid perpetual pairs verified fail-closed via SHA-256 ``.CHECKSUM`` on every archive,
     exact 8h settlement ``avail_ts_ns`` (never rounded backwards), strictly ``CRYPTO_24X7`` +
     ``CRYPTO_PERP`` FM-8 partition (53), plus market-wide crypto funding heat/dispersion
     aggregate stamped at exact ``max(constituent avail_ts_ns)``.
5. **Pack 5 — Multi-Year Historical FINRA RegSHO CNMS Daily Short Sale Volume (2018-08->2023-12):**
   - Daily US market-wide short-volume breadth & pressure AND compact ZSTD-9 per-symbol daily
     short-volume table deduplicated on ``(obs_date, symbol)`` with exact ``int64`` volumes and
     FP64 ratios, strictly ``US_EQ`` only, ``avail_ts_ns`` strictly next US trading session open
     (NEVER same-day!).

Precision & security invariants:
- Pure IEEE FP64 / exact int64 for all PIT clocks, ratios, and aggregations; pure IEEE FP32
  (``np.float32``) for exported neural feature tensors.
- Strict HTTPS allowlist (SSRF protection), challenge-page fail-closed detection (zero bypass),
  ZIP path-traversal & decompression-bomb protection, and atomic Mode A ``< 2024-01-01T00:00:00Z``
  cryptographic seal.
"""

from __future__ import annotations

import bisect
import calendar
import contextlib
import datetime as dt
import functools
import hashlib
import io
import json
import math
import os
import re
import subprocess
import threading
import time
import urllib.parse
import uuid
import zipfile
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from mars_titan.v15.contracts.types import (
    ERA_ABSENT,
    INT64_MIN,
    PADDING_ASSET_UID,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    EraTag,
    InstrumentType,
    LabelAbsentReason,
    MarketId,
    SealViolationError,
)
from mars_titan.v15.kernels.exact_numerics import neumaier_sum_fp64
from mars_titan.v15.tier_b.unified_2dataset_tape import (
    UNIFIED_DATASET_SPECS,
    UnifiedDatasetId,
    UnifiedMarketBatch,
    as_checked_int64_1d,
    canonical_session_landmark_ts_ns,
    coerce_data_mode,
    compute_fm8_partition_codes,
    enforce_mode_a_timestamps,
    parse_unified_dataset_id,
)

__all__ = [
    "ALLOWED_PUBLIC_HOSTS",
    "CFTC_KNOWN_OUTAGE_RELEASE_OVERRIDES",
    "DISK_BUDGET_BYTES",
    "HIGH_DENSITY_FEATURE_NAMES",
    "NON_STRICT_PIT_FEATURE_SET",
    "PACK1_FRED_SERIES",
    "PACK1_FRED_SPECS",
    "PACK1_LOW_COVERAGE_MODE_A_SERIES",
    "PACK2_CFTC_MACRO_CONTRACTS",
    "PACK3_KEN_FRENCH_FILES",
    "PACK4_BINANCE_UM_SYMBOLS",
    "PACK4_KNOWN_DELIST_CUTOFF_ISO",
    "SEAL_DATE_ISO",
    "ChecksumMismatchError",
    "FredSeriesSpec",
    "HarvestReceipt",
    "HighDensityAlignedResult",
    "HighDensitySourceBundle",
    "HostRateLimiter",
    "align_high_density_sources_to_unified_tape",
    "assert_high_density_mode_a_sealed",
    "build_binance_funding_market_aggregate",
    "build_cross_market_fx_stress_bridge",
    "build_fed_net_liquidity_composite",
    "causal_rolling_zscore_fp64",
    "compute_cftc_pit_clocks",
    "compute_fred_pit_clocks",
    "curl_fetch_https_ipv4",
    "datetime_to_utc_ns",
    "et_clock_to_utc_ns",
    "harvest_binance_um_funding_pack4",
    "harvest_cftc_cot_pack2",
    "harvest_finra_regsho_pack5",
    "harvest_fred_pack1",
    "harvest_ken_french_pack3",
    "is_challenge_page",
    "is_us_federal_business_day",
    "is_us_federal_holiday",
    "is_us_trading_session",
    "next_us_federal_and_xnys_business_day",
    "next_us_trading_session",
    "parse_binance_checksum",
    "parse_binance_funding_zip",
    "parse_cftc_disagg_zip",
    "parse_cftc_legacy_zip",
    "parse_cftc_tff_zip",
    "parse_finra_cnms_txt",
    "parse_fred_pack1_csv",
    "parse_ken_french_daily_zip",
    "sha256_bytes",
    "sha256_file",
    "split_high_density_mode_a_mode_b",
    "us_session_open_ns",
    "validate_public_source_url",
    "verify_binance_zip_checksum",
    "write_parquet_zstd_atomic",
]

# ---------------------------------------------------------------------------
# Constants, Security Allowlists & Pack Specifications
# ---------------------------------------------------------------------------

SEAL_DATE_ISO: str = "2024-01-01"
DISK_BUDGET_BYTES: int = 450 * 1024 * 1024  # 471_859_200 bytes (hard 450 MiB cap)
_NS_PER_SECOND: int = 1_000_000_000
_NS_PER_HOUR: int = 3_600 * _NS_PER_SECOND
_NS_PER_DAY: int = 86_400 * _NS_PER_SECOND
_NS_PER_8H: int = 8 * _NS_PER_HOUR
_EPOCH_UTC = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
_EPOCH_DATE = dt.date(1970, 1, 1)
_NY_TZ = ZoneInfo("America/New_York")
_MIN_VALID_TS_NS: int = -3_786_825_600_000_000_000  # 1850-01-01T00:00:00Z

ALLOWED_PUBLIC_HOSTS: frozenset[str] = frozenset(
    {
        "fred.stlouisfed.org",
        "www.cftc.gov",
        "mba.tuck.dartmouth.edu",
        "data.binance.vision",
        "cdn.finra.org",
    }
)

_RESEARCH_UA: str = "Mozilla/5.0 (compatible; MARS-TITAN-V15-Research/1.0)"
_MAX_HTTP_PAYLOAD_BYTES: int = 64 * 1024 * 1024  # 64 MiB per archive
_MAX_ZIP_UNCOMPRESSED_BYTES: int = 512 * 1024 * 1024  # 512 MiB zip-bomb ceiling

_CHALLENGE_MARKERS: tuple[bytes, ...] = (
    b"cf-chl-",
    b"just a moment...",
    b"g-recaptcha",
    b"hcaptcha",
    b"cf-turnstile",
    b"enable javascript and cookies to continue",
)


class ChecksumMismatchError(RuntimeError):
    """Raised fail-closed if a Binance Vision archive fails SHA-256 ``.CHECKSUM`` verification."""


@dataclass(frozen=True, slots=True)
class FredSeriesSpec:
    """Metadata and PIT release calendar law for a Pack 1 FRED series."""

    series_id: str
    cadence: str  # "daily", "weekly_h41_wed", "weekly_nfci_fri", "weekly_stlfsi_fri", "monthly_30d"
    unit: str
    usd_multiplier: float | None  # non-None for USD balance-sheet components
    vintage_provenance: str
    is_strict_pit_eligible: bool
    coverage_status: str = "FULL_MODE_A"


PACK1_FRED_SPECS: Mapping[str, FredSeriesSpec] = {
    "WALCL": FredSeriesSpec(
        "WALCL", "weekly_h41_wed", "millions_usd", 1_000_000.0, "TRUE_PIT_FED_H41_WEEKLY", True
    ),
    "WTREGEN": FredSeriesSpec(
        "WTREGEN", "weekly_h41_wed", "millions_usd", 1_000_000.0, "TRUE_PIT_FED_H41_WEEKLY", True
    ),
    "RRPONTSYD": FredSeriesSpec(
        "RRPONTSYD",
        "daily",
        "billions_usd",
        1_000_000_000.0,
        "TRUE_PIT_NYFED_DAILY_T_PLUS_1",
        True,
    ),
    "SOFR": FredSeriesSpec("SOFR", "daily", "percent", None, "TRUE_PIT_NYFED_DAILY_T_PLUS_1", True),
    "DFF": FredSeriesSpec("DFF", "daily", "percent", None, "TRUE_PIT_FED_DAILY_T_PLUS_1", True),
    "TEDRATE": FredSeriesSpec(
        "TEDRATE", "daily", "percent", None, "TRUE_PIT_MARKET_DAILY_T_PLUS_1", True
    ),
    "NFCI": FredSeriesSpec(
        "NFCI", "weekly_nfci_fri", "index_z", None, "REVISED_HISTORICAL_PROXY", False
    ),
    "ANFCI": FredSeriesSpec(
        "ANFCI", "weekly_nfci_fri", "index_z", None, "REVISED_HISTORICAL_PROXY", False
    ),
    "STLFSI4": FredSeriesSpec(
        "STLFSI4", "weekly_stlfsi_fri", "index_z", None, "REVISED_HISTORICAL_PROXY", False
    ),
    "BAMLH0A3HYC": FredSeriesSpec(
        "BAMLH0A3HYC",
        "daily",
        "percent_oas",
        None,
        "TRUE_PIT_MARKET_DAILY_T_PLUS_1",
        True,
        "LOW_COVERAGE_MODE_A",
    ),
    "DBAA": FredSeriesSpec(
        "DBAA", "daily", "percent", None, "TRUE_PIT_MARKET_DAILY_T_PLUS_1", True
    ),
    "DAAA": FredSeriesSpec(
        "DAAA", "daily", "percent", None, "TRUE_PIT_MARKET_DAILY_T_PLUS_1", True
    ),
    "T10YIE": FredSeriesSpec(
        "T10YIE", "daily", "percent", None, "TRUE_PIT_MARKET_DAILY_T_PLUS_1", True
    ),
    "T5YIFR": FredSeriesSpec(
        "T5YIFR", "daily", "percent", None, "TRUE_PIT_MARKET_DAILY_T_PLUS_1", True
    ),
    "DEXCHUS": FredSeriesSpec(
        "DEXCHUS", "daily", "cny_per_usd", None, "OBSERVED_H10_NOON_FX_SPOT_PROXY", True
    ),
    "DEXJPUS": FredSeriesSpec(
        "DEXJPUS", "daily", "jpy_per_usd", None, "OBSERVED_H10_NOON_FX_SPOT_PROXY", True
    ),
    "DEXUSEU": FredSeriesSpec(
        "DEXUSEU", "daily", "usd_per_eur", None, "OBSERVED_H10_NOON_FX_SPOT_PROXY", True
    ),
    "DCOILWTICO": FredSeriesSpec(
        "DCOILWTICO", "daily", "usd_per_bbl", None, "TRUE_PIT_MARKET_DAILY_T_PLUS_1", True
    ),
    "DCOILBRENTEU": FredSeriesSpec(
        "DCOILBRENTEU", "daily", "usd_per_bbl", None, "TRUE_PIT_MARKET_DAILY_T_PLUS_1", True
    ),
    "PCOPPUSDM": FredSeriesSpec(
        "PCOPPUSDM", "monthly_30d", "usd_per_mt", None, "REVISED_HISTORICAL_PROXY", False
    ),
    "USEPUINDXD": FredSeriesSpec(
        "USEPUINDXD", "daily", "index", None, "REVISED_HISTORICAL_PROXY", False
    ),
}

PACK1_FRED_SERIES: tuple[str, ...] = tuple(PACK1_FRED_SPECS.keys())

# C4-DATA-P1-2 (CARBON-XSEAM-P1-4): Honest LOW_COVERAGE_MODE_A registry for the 3 ICE BofA OAS
# series exposed only on a short Dec-2023 window in local Mode A cache (17-18 rows vs 9,536
# daily rows 1986-2023 for Moody's DBAA - DAAA causal spread `p1_moodys_baa_aaa_spread_pct`).
PACK1_LOW_COVERAGE_MODE_A_SERIES: Mapping[str, Mapping[str, Any]] = {
    "BAMLC0A0CM": {
        "coverage_status": "LOW_COVERAGE_MODE_A",
        "mode_a_observed_rows": 18,
        "causal_full_history_proxy": "p1_moodys_baa_aaa_spread_pct",
    },
    "BAMLH0A0HYM2": {
        "coverage_status": "LOW_COVERAGE_MODE_A",
        "mode_a_observed_rows": 18,
        "causal_full_history_proxy": "p1_moodys_baa_aaa_spread_pct",
    },
    "BAMLH0A3HYC": {
        "coverage_status": "LOW_COVERAGE_MODE_A",
        "mode_a_observed_rows": 17,
        "causal_full_history_proxy": "p1_moodys_baa_aaa_spread_pct",
    },
}

# Canonical Pack 2 CFTC macro contracts: key -> priority-ordered CFTC Contract Market Codes
# (higher-liquidity modern contract preferred when overlapping; dimensionless net_spec_pct_oi is
# contract-multiplier invariant across historical contract transitions!).
PACK2_CFTC_MACRO_CONTRACTS: Mapping[str, tuple[str, ...]] = {
    "SP500": ("13874A", "138741"),
    "NASDAQ100": ("209742", "209741"),
    "UST_10Y": ("043602",),
    "UST_30Y": ("020601",),
    "GOLD": ("088691",),
    "WTI_CRUDE": ("067651",),
    "COPPER": ("085692", "085691"),
    "EUR_FX": ("099741",),
    "JPY_FX": ("097741",),
    "USD_INDEX": ("098662",),
    "CME_BTC": ("133741",),
}
_CFTC_CODE_TO_CONTRACT: Mapping[str, tuple[str, int]] = {
    code: (key, prio)
    for key, codes in PACK2_CFTC_MACRO_CONTRACTS.items()
    for prio, code in enumerate(codes)
}

PACK3_KEN_FRENCH_FILES: Mapping[str, str] = {
    "ff3_daily": "F-F_Research_Data_Factors_daily_CSV.zip",
    "ff5_daily": "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
    "mom_daily": "F-F_Momentum_Factor_daily_CSV.zip",
    "st_rev_daily": "F-F_ST_Reversal_Factor_daily_CSV.zip",
    "lt_rev_daily": "F-F_LT_Reversal_Factor_daily_CSV.zip",
}

PACK4_BINANCE_UM_SYMBOLS: tuple[str, ...] = (
    "BTCUSDT",
    "ETHUSDT",
    "BNBUSDT",
    "SOLUSDT",
    "XRPUSDT",
    "ADAUSDT",
    "DOGEUSDT",
    "AVAXUSDT",
    "LINKUSDT",
    "MATICUSDT",
    "DOTUSDT",
    "LTCUSDT",
    "ATOMUSDT",
    "UNIUSDT",
    "NEARUSDT",
    "TRXUSDT",
    "ETCUSDT",
    "FILUSDT",
    "APTUSDT",
    "ARBUSDT",
)

# Mode B delisted perpetuals where Binance Vision continues emitting frozen 0.0001 zombie rows
# post-delisting (e.g. MATICUSDT delisted 2024-09-04 during POL migration; Mode A <2024 unaffected).
PACK4_KNOWN_DELIST_CUTOFF_ISO: Mapping[str, str] = {
    "MATICUSDT": "2024-09-05",
}

# Canonical 56-feature high-density orthogonal schema aligned to Unified2DatasetTape!
HIGH_DENSITY_FEATURE_NAMES: tuple[str, ...] = (
    # Pack 1: Fed Net Liquidity, Financial Conditions, Credit, FX, Commodities, EPU (19)
    "p1_fed_net_liq_bn",
    "p1_fed_net_liq_pct_chg_20d",
    "p1_sofr_minus_dff_bps",
    "p1_dff_pct",
    "p1_tedrate_pct",
    "p1_nfci",
    "p1_anfci",
    "p1_stlfsi4",
    "p1_ccc_hy_oas_pct",
    "p1_moodys_baa_aaa_spread_pct",
    "p1_t10yie_pct",
    "p1_t5yifr_pct",
    "p1_usdcny_log_ret_5d",
    "p1_usdjpy_log_ret_5d",
    "p1_eurusd_log_ret_5d",
    "p1_wti_brent_spread_usd",
    "p1_wti_log_ret_20d",
    "p1_copper_log_ret_3m",
    "p1_usepu_log_level",
    # Pack 2: CFTC COT Positioning (Legacy 1986+, TFF 2006+, Disagg 2006+) (15)
    "p2_cot_sp500_net_spec_pct_oi",
    "p2_cot_sp500_z156w",
    "p2_cot_nasdaq_net_spec_pct_oi",
    "p2_cot_ust10y_net_spec_pct_oi",
    "p2_cot_ust30y_net_spec_pct_oi",
    "p2_cot_gold_net_spec_pct_oi",
    "p2_cot_wti_net_spec_pct_oi",
    "p2_cot_copper_net_spec_pct_oi",
    "p2_cot_eur_net_spec_pct_oi",
    "p2_cot_jpy_net_spec_pct_oi",
    "p2_cot_usd_net_spec_pct_oi",
    "p2_cot_tff_sp500_lev_pct_oi",
    "p2_cot_tff_sp500_am_pct_oi",
    "p2_cot_disagg_gold_mmoney_pct_oi",
    "p2_cot_btc_net_spec_pct_oi",
    # Pack 3: Ken French Daily Factor Benchmarks (US_EQ only, 1926+) (9)
    "p3_kf_mkt_rf",
    "p3_kf_smb",
    "p3_kf_hml",
    "p3_kf_rmw",
    "p3_kf_cma",
    "p3_kf_mom",
    "p3_kf_st_rev",
    "p3_kf_lt_rev",
    "p3_kf_rf",
    # Pack 4: Binance Vision UM Perpetual Funding (CRYPTO_24X7 only; sym=CRYPTO_PERP only) (6)
    "p4_binance_mkt_funding_mean",
    "p4_binance_mkt_funding_dispersion",
    "p4_binance_mkt_funding_pct_pos",
    "p4_binance_mkt_funding_ann_carry",
    "p4_binance_sym_funding_rate",
    "p4_binance_sym_funding_ann_carry",
    # Pack 5: FINRA RegSHO Daily Short Sale Volume (US_EQ only; sym=stock/ETF only) (7)
    "p5_finra_mkt_short_ratio_vw",
    "p5_finra_mkt_short_ratio_ew",
    "p5_finra_mkt_exempt_ratio",
    "p5_finra_mkt_pct_short_gt_50",
    "p5_finra_sym_short_ratio",
    "p5_finra_sym_exempt_ratio",
    "p5_finra_sym_log_short_vol",
)

# Strict FM-8 market eligibility sets (immutable module constants for clear audit & testing)
_PACK3_ELIGIBLE_MARKETS: frozenset[MarketId] = frozenset({MarketId.US_EQ})
_PACK4_ELIGIBLE_MARKETS: frozenset[MarketId] = frozenset({MarketId.CRYPTO_24X7})
_PACK4_SYM_ELIGIBLE_INSTRUMENTS: frozenset[InstrumentType] = frozenset({InstrumentType.CRYPTO_PERP})
_PACK5_ELIGIBLE_MARKETS: frozenset[MarketId] = frozenset({MarketId.US_EQ})
_PACK5_SYM_ELIGIBLE_INSTRUMENTS: frozenset[InstrumentType] = frozenset(
    {InstrumentType.SINGLE_STOCK_US, InstrumentType.INDEX_ETF_HEDGE}
)

_PER_SYMBOL_FEATURE_SET: frozenset[str] = frozenset(
    {
        "p4_binance_sym_funding_rate",
        "p4_binance_sym_funding_ann_carry",
        "p5_finra_sym_short_ratio",
        "p5_finra_sym_exempt_ratio",
        "p5_finra_sym_log_short_vol",
    }
)

# Features backed by full-sample re-estimated / retroactively revised historical sources
# (quarantined to ERA_ABSENT when require_strict_pit=True)
NON_STRICT_PIT_FEATURE_SET: frozenset[str] = frozenset(
    {
        "p1_nfci",
        "p1_anfci",
        "p1_stlfsi4",
        "p1_copper_log_ret_3m",
        "p1_usepu_log_level",
        "p3_kf_mkt_rf",
        "p3_kf_smb",
        "p3_kf_hml",
        "p3_kf_rmw",
        "p3_kf_cma",
        "p3_kf_mom",
        "p3_kf_st_rev",
        "p3_kf_lt_rev",
        "p3_kf_rf",
    }
)

# Documented official CFTC operational outage catch-up release dates (obs_date -> release_date):
# - Oct 2013 US Federal Government Shutdown
# - Dec 2018 - Jan 2019 US Federal Government Shutdown (CFTC Press Release 7864-19)
# - Feb - Mar 2023 ION Cleared Derivatives Cyberattack (CFTC Press Release 8662-23)
CFTC_KNOWN_OUTAGE_RELEASE_OVERRIDES: Mapping[dt.date, dt.date] = {
    # 2013 US Federal Government Shutdown (Oct 1..16, 2013)
    dt.date(2013, 10, 1): dt.date(2013, 10, 21),
    dt.date(2013, 10, 8): dt.date(2013, 10, 28),
    dt.date(2013, 10, 15): dt.date(2013, 11, 1),
    dt.date(2013, 10, 22): dt.date(2013, 11, 5),
    dt.date(2013, 10, 29): dt.date(2013, 11, 8),
    # 2018-2019 US Federal Government Shutdown (CFTC PR 7864-19: Fri Feb 1, then Tue/Fri)
    dt.date(2018, 12, 24): dt.date(2019, 2, 1),
    dt.date(2018, 12, 31): dt.date(2019, 2, 5),
    dt.date(2019, 1, 8): dt.date(2019, 2, 8),
    dt.date(2019, 1, 15): dt.date(2019, 2, 12),
    dt.date(2019, 1, 22): dt.date(2019, 2, 15),
    dt.date(2019, 1, 29): dt.date(2019, 2, 19),
    dt.date(2019, 2, 5): dt.date(2019, 2, 22),
    dt.date(2019, 2, 12): dt.date(2019, 2, 26),
    dt.date(2019, 2, 19): dt.date(2019, 3, 1),
    dt.date(2019, 2, 26): dt.date(2019, 3, 5),
    dt.date(2019, 3, 5): dt.date(2019, 3, 8),
    # 2023 ION Cleared Derivatives Cyberattack (CFTC PR 8662-23: resumed Fri Feb 24, 2023)
    dt.date(2023, 1, 31): dt.date(2023, 2, 24),
    dt.date(2023, 2, 7): dt.date(2023, 3, 3),
    dt.date(2023, 2, 14): dt.date(2023, 3, 7),
    dt.date(2023, 2, 21): dt.date(2023, 3, 10),
    dt.date(2023, 2, 28): dt.date(2023, 3, 14),
    dt.date(2023, 3, 7): dt.date(2023, 3, 17),
    dt.date(2023, 3, 14): dt.date(2023, 3, 21),
}


@dataclass
class HarvestReceipt:
    """Transparent audit receipt for one harvested high-density dataset/series."""

    pack: str
    series_id: str
    status: str  # "ok", "partial", "blocked_by_challenge", "unavailable", "error"
    url: str
    rows_mode_a: int = 0
    rows_mode_b: int = 0
    mode_a_first_date: str | None = None
    mode_a_last_date: str | None = None
    mode_b_first_date: str | None = None
    mode_b_last_date: str | None = None
    mode_a_rel_path: str | None = None
    mode_b_rel_path: str | None = None
    mode_a_sha256: str | None = None
    mode_b_sha256: str | None = None
    mode_a_bytes: int = 0
    mode_b_bytes: int = 0
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)
    notes_mode_a: str | None = None
    extra_mode_a: dict[str, Any] | None = None

    @staticmethod
    def _sanitize_mode_a_extra(raw_extra: Mapping[str, Any]) -> dict[str, Any]:
        """Strip any Mode B / post-2023 keys or archive hashes from Mode A audit metadata."""
        clean: dict[str, Any] = {}
        post_re = re.compile(r"(?:202[4-9]|203\d|mode_?b)", re.IGNORECASE)
        for k, v in raw_extra.items():
            if post_re.search(str(k)):
                continue
            if isinstance(v, dict):
                sub = {sk: sv for sk, sv in v.items() if not post_re.search(str(sk))}
                clean[k] = sub
            elif isinstance(v, list):
                clean[k] = [item for item in v if not post_re.search(str(item))]
            else:
                clean[k] = v
        return clean

    def to_dict(self, *, include_mode_b: bool = True) -> dict[str, Any]:
        if include_mode_b:
            eff_notes = self.notes
            eff_extra = dict(self.extra)
        else:
            eff_notes = self.notes_mode_a if self.notes_mode_a is not None else self.notes
            base_extra = self.extra_mode_a if self.extra_mode_a is not None else self.extra
            eff_extra = self._sanitize_mode_a_extra(base_extra)
        out: dict[str, Any] = {
            "pack": self.pack,
            "series_id": self.series_id,
            "status": self.status,
            "url": self.url,
            "rows_mode_a": self.rows_mode_a,
            "mode_a_first_date": self.mode_a_first_date,
            "mode_a_last_date": self.mode_a_last_date,
            "mode_a_rel_path": self.mode_a_rel_path,
            "mode_a_sha256": self.mode_a_sha256,
            "mode_a_bytes": self.mode_a_bytes,
            "notes": eff_notes,
            "extra": eff_extra,
        }
        if include_mode_b:
            out.update(
                {
                    "rows_mode_b": self.rows_mode_b,
                    "mode_b_first_date": self.mode_b_first_date,
                    "mode_b_last_date": self.mode_b_last_date,
                    "mode_b_rel_path": self.mode_b_rel_path,
                    "mode_b_sha256": self.mode_b_sha256,
                    "mode_b_bytes": self.mode_b_bytes,
                }
            )
        return out


# ---------------------------------------------------------------------------
# Security Hardening, Transport, Hashing & Atomic Parquet I/O
# ---------------------------------------------------------------------------


def _reject_json_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant forbidden: {token!r}")


def validate_public_source_url(url: str) -> str:
    """Fail-closed HTTPS + strict official-host allowlist validation (SSRF & glob protection)."""
    if type(url) is not str or not url.strip():
        raise ValueError("URL must be a non-empty string")
    if any(
        ord(ch) <= 0x20 or ord(ch) == 0x7F or (0x80 <= ord(ch) <= 0x9F) or ch.isspace()
        for ch in url
    ):
        raise ValueError(f"URL contains forbidden whitespace/control chars: {url!r}")
    if any(ch in "{}[]" for ch in url):
        raise ValueError(f"URL contains forbidden curl glob characters: {url!r}")
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"Only HTTPS URLs are permitted, got scheme {parsed.scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("URL credentials/userinfo are forbidden")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"URL contains invalid port: {url!r}") from exc
    if port not in (None, 443):
        raise ValueError(f"Only default HTTPS port 443 is permitted, got port {port}")
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_PUBLIC_HOSTS:
        raise ValueError(
            f"Host {host!r} is not in allowlisted public sources {sorted(ALLOWED_PUBLIC_HOSTS)}"
        )
    return url


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_bytes):
            h.update(chunk)
    return h.hexdigest()


def is_challenge_page(body: bytes) -> bool:
    """Detect Cloudflare / CAPTCHA / anti-bot HTML gates fail-closed (NEVER bypass!)."""
    sample = body[:4096].lower()
    if b"<html" not in sample and b"<!doctype html" not in sample:
        return False
    return any(marker in sample for marker in _CHALLENGE_MARKERS)


class HostRateLimiter:
    """Thread-safe per-host polite minimum-interval rate limiter."""

    def __init__(self, min_interval_sec: float = 0.08) -> None:
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self._lock = threading.Lock()
        self._last_ts: dict[str, float] = {}

    def wait(self, url: str) -> None:
        if self.min_interval_sec <= 0.0:
            return
        host = (urllib.parse.urlparse(url).hostname or "").lower()
        with self._lock:
            now = time.monotonic()
            prev = self._last_ts.get(host, 0.0)
            wait_s = self.min_interval_sec - (now - prev)
            if wait_s > 0.0:
                time.sleep(wait_s)
            self._last_ts[host] = time.monotonic()


FetchFn = Callable[[str], tuple[int, bytes, str]]


def curl_fetch_https_ipv4(
    url: str,
    *,
    timeout: int = 35,
    retries: int = 3,
    rate_limiter: HostRateLimiter | None = None,
    use_research_ua: bool = False,
    max_redirects: int = 5,
) -> tuple[int, bytes, str]:
    """Fetch allowlisted HTTPS public URL via ``curl -4`` with hop-by-hop redirect SSRF guards."""
    validate_public_source_url(url)
    # CN-P2-08: Validate strict non-bool finite positive timeout & non-negative int retry bounds.
    if isinstance(timeout, (bool, np.bool_, np.timedelta64, np.datetime64)):
        raise TypeError(
            f"timeout must be finite positive real scalar, got {type(timeout).__name__}"
        )
    if type(timeout) is int:
        if timeout.bit_length() > 64:
            raise ValueError(f"timeout out of range (<int bit_length={timeout.bit_length()}>)")
        timeout_f = float(timeout)
    elif type(timeout) is float:
        timeout_f = timeout
    elif isinstance(timeout, np.signedinteger) and timeout.dtype.kind == "i":
        timeout_f = float(timeout)
    elif isinstance(timeout, np.floating) and timeout.dtype in (
        np.dtype(np.float32),
        np.dtype(np.float64),
    ):
        timeout_f = float(timeout)
    else:
        raise TypeError(
            f"timeout must be finite positive real scalar, got {type(timeout).__name__}"
        )
    if not math.isfinite(timeout_f) or timeout_f <= 0.0 or timeout_f > 86400.0:
        raise ValueError(f"timeout must be finite in (0, 86400], got {timeout_f!r}")

    def _req_nonneg_int(val: Any, name: str, *, max_val: int) -> int:
        if not (type(val) is int or (isinstance(val, np.signedinteger) and val.dtype.kind == "i")):
            raise TypeError(f"{name} must be strict signed int, got {type(val).__name__}")
        iv = int(val)
        if iv < 0 or iv > max_val:
            vr = f"<int bit_length={iv.bit_length()}>" if iv.bit_length() > 128 else str(iv)
            raise ValueError(f"{name} must be in [0, {max_val}], got {vr}")
        return iv

    retries_i = _req_nonneg_int(retries, "retries", max_val=100)
    max_redirects_i = _req_nonneg_int(max_redirects, "max_redirects", max_val=50)
    if type(use_research_ua) is not bool:
        raise TypeError(
            f"use_research_ua must be strict bool, got {type(use_research_ua).__name__}"
        )
    retries = retries_i
    max_redirects = max_redirects_i
    code_marker = b"\n__V15_HD_HTTP_CODE__:"
    redir_marker = b"\n__V15_HD_REDIR_URL__:"
    eff_marker = b"\n__V15_HD_EFF_URL__:"
    write_out = (
        "\n__V15_HD_HTTP_CODE__:%{http_code}"
        "\n__V15_HD_REDIR_URL__:%{redirect_url}"
        "\n__V15_HD_EFF_URL__:%{url_effective}"
    )

    last_code = 0
    last_err = ""
    for attempt in range(retries + 1):
        cur_url = url
        transient_fail = False
        for _hop in range(max_redirects + 1):
            validate_public_source_url(cur_url)
            if rate_limiter is not None:
                rate_limiter.wait(cur_url)
            # Deliberately NO -L: validate every redirect hop against ALLOWED_PUBLIC_HOSTS
            # BEFORE curl connects to the target (blocks both full and blind redirect SSRF!).
            cmd = [
                "curl",
                "-4",
                "-g",
                "-sS",
                "--tlsv1.2",
                "--proto",
                "=https",
                "--max-filesize",
                str(_MAX_HTTP_PAYLOAD_BYTES),
                "-m",
                str(timeout),
            ]
            if use_research_ua:
                cmd.extend(["-A", _RESEARCH_UA])
            cmd.extend(["-w", write_out, "--", cur_url])
            try:
                proc = subprocess.run(cmd, capture_output=True, timeout=timeout + 10)
            except subprocess.TimeoutExpired:
                last_code = 0
                last_err = "timeout"
                transient_fail = True
                break

            raw = proc.stdout
            eff_url = cur_url
            redir_url = ""
            if eff_marker in raw:
                raw, eff_raw = raw.rsplit(eff_marker, 1)
                eff_url = eff_raw.decode("utf-8", "replace").strip() or cur_url
            if redir_marker in raw:
                raw, redir_raw = raw.rsplit(redir_marker, 1)
                redir_url = redir_raw.decode("utf-8", "replace").strip()
            if code_marker in raw:
                body, code_raw = raw.rsplit(code_marker, 1)
                try:
                    code = int(code_raw.strip())
                except ValueError:
                    code = 0
            else:
                body = raw
                code = 0

            # Defense-in-depth effective URL validation
            try:
                validate_public_source_url(eff_url)
            except ValueError as exc:
                return 403, b"", f"redirect_ssrf_blocked:{exc}"

            if proc.returncode == 0 and code in (301, 302, 303, 307, 308):
                if not redir_url:
                    return code, b"", "redirect_missing_location"
                next_url = urllib.parse.urljoin(cur_url, redir_url)
                try:
                    validate_public_source_url(next_url)
                except ValueError as exc:
                    return 403, b"", f"redirect_ssrf_blocked:{exc}"
                cur_url = next_url
                continue

            if len(body) > _MAX_HTTP_PAYLOAD_BYTES:
                return 413, b"", "payload_exceeds_cap"
            if is_challenge_page(body):
                return 403, b"", "blocked_by_challenge"
            if code == 200 and proc.returncode == 0:
                return 200, body, ""
            if code in (400, 401, 403, 404, 410):
                return code, b"", proc.stderr.decode("utf-8", "replace").strip() or f"http_{code}"

            last_code = code
            last_err = (
                proc.stderr.decode("utf-8", "replace").strip()
                or f"http_{code}_rc_{proc.returncode}"
            )
            transient_fail = True
            break
        else:
            return 310, b"", "too_many_redirects"

        if transient_fail and attempt < retries:
            time.sleep(min(1.2 * (2**attempt), 10.0))
    return last_code, b"", last_err


def _safe_read_single_zip_member(
    zip_bytes: bytes,
    *,
    max_uncompressed_bytes: int = _MAX_ZIP_UNCOMPRESSED_BYTES,
) -> tuple[str, bytes]:
    """Read primary text/CSV ZIP member via bounded streaming (blocks spoofed-header ZIP bombs)."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        infos = [info for info in zf.infolist() if not info.is_dir()]
        if not infos:
            raise ValueError("Empty ZIP archive")
        for info in infos:
            name = info.filename
            if (
                name.startswith("/")
                or name.startswith("\\")
                or ".." in Path(name).parts
                or "\x00" in name
            ):
                raise ValueError(f"Unsafe ZIP member path rejected: {name!r}")

        # Skip macOS resource-fork metadata entries (__MACOSX/ or ._*) and pick primary CSV/TXT!
        candidates = [
            info
            for info in infos
            if not info.filename.startswith("__MACOSX/")
            and not Path(info.filename).name.startswith("._")
        ]
        if not candidates:
            raise ValueError("ZIP archive contains only metadata entries")
        data_members = [
            info for info in candidates if Path(info.filename).suffix.lower() in (".csv", ".txt")
        ]
        pool = data_members if data_members else candidates
        pool.sort(key=lambda i: i.filename)
        target = pool[0]

        if target.file_size > max_uncompressed_bytes:
            raise ValueError(
                f"ZIP member {target.filename!r} uncompressed size {target.file_size} "
                f"exceeds safety cap {max_uncompressed_bytes}"
            )
        # Fixed 64 KiB chunked bounded streaming defeats spoofed-header ZIP bombs without OOM!
        out_buf = bytearray()
        with zf.open(target, "r") as member_fh:
            while len(out_buf) <= max_uncompressed_bytes:
                remaining = (max_uncompressed_bytes + 1) - len(out_buf)
                chunk = member_fh.read(min(65536, remaining))
                if not chunk:
                    break
                out_buf.extend(chunk)
        if len(out_buf) > max_uncompressed_bytes:
            raise ValueError(
                f"ZIP member {target.filename!r} streamed bytes exceed "
                f"safety cap {max_uncompressed_bytes}"
            )
        return target.filename, bytes(out_buf)


def write_parquet_zstd_atomic(
    df: pd.DataFrame,
    path: Path,
    *,
    compression_level: int = 9,
    dictionary_cols: Sequence[str] | None = None,
) -> tuple[str, int]:
    """Write ZSTD-compressed Parquet atomically and return ``(sha256, size_bytes)``.

    Uses an exclusive ``O_CREAT|O_EXCL|O_NOFOLLOW`` ``uuid4`` temp file, flushes + ``os.fsync``s
    the temp file, hashes & stats ``tmp`` **before** ``os.replace`` (zero post-replace TOCTOU),
    cleans up orphan ``.tmp`` files on any error, and best-effort ``fsync``s the parent dir.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    table = pa.Table.from_pandas(df, preserve_index=False)
    use_dict: bool | list[str] = True
    if dictionary_cols is not None:
        use_dict = [c for c in dictionary_cols if c in df.columns]
    open_flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(tmp, open_flags, 0o600)
    replaced = False
    try:
        try:
            with os.fdopen(fd, "wb") as fh:
                fd = -1
                pq.write_table(
                    table,
                    fh,
                    compression="zstd",
                    compression_level=int(compression_level),
                    use_dictionary=use_dict,
                )
                fh.flush()
                os.fsync(fh.fileno())
        finally:
            if fd >= 0:
                os.close(fd)
        digest = sha256_file(tmp)
        size_bytes = int(tmp.stat().st_size)
        os.replace(tmp, path)
        replaced = True
    except BaseException:
        if not replaced:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
        raise
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    with contextlib.suppress(OSError):
        dir_fd = os.open(path.parent, dir_flags)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    return digest, size_bytes


# ---------------------------------------------------------------------------
# Exact Integer UTC Nanosecond Clocks & XNYS Exchange Calendar Helpers
# ---------------------------------------------------------------------------


def datetime_to_utc_ns(t: dt.datetime) -> int:
    """Convert timezone-aware datetime to exact signed int64 UTC ns (zero float rounding!)."""
    if t.tzinfo is None:
        raise ValueError("datetime_to_utc_ns requires timezone-aware datetime")
    u = t.astimezone(dt.UTC)
    delta = u - _EPOCH_UTC
    return (delta.days * 86_400 + delta.seconds) * _NS_PER_SECOND + delta.microseconds * 1_000


def iso_date_to_utc_ns(iso_date: str, hour: int = 0, minute: int = 0, second: int = 0) -> int:
    d = dt.date.fromisoformat(iso_date[:10])
    return datetime_to_utc_ns(
        dt.datetime(d.year, d.month, d.day, hour, minute, second, tzinfo=dt.UTC)
    )


def et_clock_to_utc_ns(d: dt.date | str, hour: int, minute: int, second: int = 0) -> int:
    """Exact DST-aware ``America/New_York`` wall-clock -> signed int64 UTC nanoseconds."""
    day = dt.date.fromisoformat(d[:10]) if isinstance(d, str) else d
    local_dt = dt.datetime(day.year, day.month, day.day, hour, minute, second, tzinfo=_NY_TZ)
    return datetime_to_utc_ns(local_dt)


_XNYS_DATES_CACHE: tuple[list[dt.date], frozenset[dt.date]] | None = None
_XNYS_LOCK = threading.Lock()


def _get_verified_xnys_dates() -> tuple[list[dt.date], frozenset[dt.date]]:
    """Load exact XNYS sessions aligned 100% with ``canonical_session_landmark_ts_ns``."""
    global _XNYS_DATES_CACHE
    if _XNYS_DATES_CACHE is not None:
        return _XNYS_DATES_CACHE
    with _XNYS_LOCK:
        if _XNYS_DATES_CACHE is not None:
            return _XNYS_DATES_CACHE
        import exchange_calendars as xcals

        from mars_titan.v15.tier_b.unified_2dataset_tape import (
            _get_xnys_pre1970_regular_holidays,
        )

        cal = xcals.get_calendar("XNYS", start="1926-01-01", end="2027-12-31")
        pre70_hols = _get_xnys_pre1970_regular_holidays()
        dates = [
            ts.date() for ts in cal.sessions if not (ts.year < 1970 and ts.date() in pre70_hols)
        ]
        _XNYS_DATES_CACHE = (dates, frozenset(dates))
        return _XNYS_DATES_CACHE


def is_us_trading_session(d: dt.date) -> bool:
    """Return True iff ``d`` is a verified open XNYS regular trading session."""
    dates, date_set = _get_verified_xnys_dates()
    if dates[0] <= d <= dates[-1]:
        return d in date_set
    return d.weekday() < 5


def next_us_trading_session(d: dt.date) -> dt.date:
    """Return the strictly next verified open XNYS trading session after ``d``."""
    dates, _ = _get_verified_xnys_dates()
    if d < dates[-1]:
        pos = bisect.bisect_right(dates, d)
        if pos < len(dates) and (d >= dates[0] - dt.timedelta(days=10)):
            return dates[pos]
    nxt = d + dt.timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += dt.timedelta(days=1)
    return nxt


def us_session_open_ns(d: dt.date) -> int:
    """Exact DST-aware XNYS session open UTC ns aligned with ``Unified2DatasetTape``."""
    dates, date_set = _get_verified_xnys_dates()
    if dates[0] <= d <= dates[-1] and d in date_set:
        return canonical_session_landmark_ts_ns(MarketId.US_EQ, d, event="open")
    return et_clock_to_utc_ns(d, 9, 30, 0)


@functools.lru_cache(maxsize=256)
def _us_federal_holidays_for_year(year: int) -> frozenset[dt.date]:
    """Return all OPM-observed US Federal Government holidays falling in calendar ``year``."""
    hols: set[dt.date] = set()

    def _obs(y: int, m: int, day: int) -> dt.date:
        d = dt.date(y, m, day)
        if d.weekday() == 5:  # Saturday -> observed Friday (incl. Fri Dec 31 for Sat Jan 1!)
            return d - dt.timedelta(days=1)
        if d.weekday() == 6:  # Sunday -> observed Monday
            return d + dt.timedelta(days=1)
        return d

    def _nth_weekday(y: int, m: int, weekday: int, n: int) -> dt.date:
        first = dt.date(y, m, 1)
        offset = (weekday - first.weekday()) % 7
        return first + dt.timedelta(days=offset + 7 * (n - 1))

    def _last_weekday(y: int, m: int, weekday: int) -> dt.date:
        last_day = calendar.monthrange(y, m)[1]
        last = dt.date(y, m, last_day)
        offset = (last.weekday() - weekday) % 7
        return last - dt.timedelta(days=offset)

    # 1. New Year's Day (Jan 1 observed; Saturday Jan 1 of year+1 is observed Fri Dec 31 of year!)
    nyd = _obs(year, 1, 1)
    if nyd.year == year:
        hols.add(nyd)
    next_nyd = _obs(year + 1, 1, 1)
    if next_nyd.year == year:
        hols.add(next_nyd)

    # 2. Birthday of Martin Luther King, Jr. (3rd Monday Jan, since 1986)
    if year >= 1986:
        hols.add(_nth_weekday(year, 1, 0, 3))

    # 3. Washington's Birthday / Presidents' Day (3rd Mon Feb since 1971; Feb 22 prior)
    if year >= 1971:
        hols.add(_nth_weekday(year, 2, 0, 3))
    else:
        hols.add(_obs(year, 2, 22))

    # 4. Memorial Day (last Mon May since 1971; May 30 prior)
    if year >= 1971:
        hols.add(_last_weekday(year, 5, 0))
    else:
        hols.add(_obs(year, 5, 30))

    # 5. Juneteenth National Independence Day (June 19 observed, since 2021 -> Fri 2021-06-18!)
    if year >= 2021:
        hols.add(_obs(year, 6, 19))

    # 6. Independence Day (July 4 observed)
    hols.add(_obs(year, 7, 4))

    # 7. Labor Day (1st Mon Sep)
    hols.add(_nth_weekday(year, 9, 0, 1))

    # 8. Columbus Day (2nd Mon Oct since 1971; Oct 12 observed 1937..1970)
    if year >= 1971:
        hols.add(_nth_weekday(year, 10, 0, 2))
    elif year >= 1937:
        hols.add(_obs(year, 10, 12))

    # 9. Veterans Day (Nov 11 observed; temporarily 4th Mon Oct during 1971..1977)
    if 1971 <= year <= 1977:
        hols.add(_nth_weekday(year, 10, 0, 4))
    elif year >= 1938:
        hols.add(_obs(year, 11, 11))

    # 10. Thanksgiving Day (4th Thu Nov)
    hols.add(_nth_weekday(year, 11, 3, 4))

    # 11. Christmas Day (Dec 25 observed)
    hols.add(_obs(year, 12, 25))

    return frozenset(hols)


def is_us_federal_holiday(d: dt.date) -> bool:
    """Return True iff ``d`` is an OPM-observed US Federal Government holiday."""
    return d in _us_federal_holidays_for_year(d.year)


def is_us_federal_business_day(d: dt.date) -> bool:
    """Return True iff ``d`` is a Mon-Fri weekday that is NOT a US Federal holiday."""
    return d.weekday() < 5 and not is_us_federal_holiday(d)


def next_us_federal_and_xnys_business_day(d: dt.date) -> dt.date:
    """Return strictly next date after ``d`` that is BOTH a US Federal business day & XNYS open."""
    nxt = d + dt.timedelta(days=1)
    while not (is_us_federal_business_day(nxt) and is_us_trading_session(nxt)):
        nxt += dt.timedelta(days=1)
    return nxt


def _utc_ns_to_iso_date(ts_ns: int) -> str:
    """Exact integer conversion from signed int64 UTC ns to ISO ``YYYY-MM-DD`` (zero float)."""
    days = int(ts_ns) // _NS_PER_DAY
    return (_EPOCH_DATE + dt.timedelta(days=days)).isoformat()


def _month_end_date(year: int, month: int) -> dt.date:
    return dt.date(year, month, calendar.monthrange(year, month)[1])


def compute_fred_pit_clocks(
    series_id: str,
    obs_date: dt.date,
) -> tuple[dt.date, int, dt.date, int]:
    """Compute exact ``(release_date, release_ts_ns, equity_avail_date, equity_avail_ts_ns)``.

    Uses a dedicated US Federal OPM business-day calendar intersected with XNYS so Federal Reserve
    Board / regional Fed release holidays (including Veterans Day, Columbus Day, Juneteenth 2021,
    Thanksgiving, and Dec 31 observed NYD where XNYS may be open) NEVER cause lookahead:
    - ``WALCL`` / ``WTREGEN`` (H.4.1 Wed obs): released Thu 16:30 ET (shifted to next US federal &
      XNYS business day 16:30 ET on Thu holidays like Veterans Day/Thanksgiving); equities wait
      strictly until next XNYS open!
    - ``NFCI`` / ``ANFCI`` (Fri obs): Chicago Fed releases Wed 09:30 ET (shifted to next US
      federal & XNYS business day on Wed holidays) -> next XNYS open.
    - ``STLFSI4`` (Fri obs): St. Louis Fed releases Thu 12:00 ET (shifted to next US federal &
      XNYS business day on Thu holidays) -> next XNYS open.
    - ``PCOPPUSDM`` (monthly): ``next_us_trading_session(month_end(obs) + 30d)`` US open.
    - ``SOFR`` / ``DFF`` (NY Fed T+1 publication): next US federal & XNYS business day open.
    - Other daily market/FX/oil/EPU: strictly ``next_us_trading_session(obs_date)`` US open!
    """
    spec = PACK1_FRED_SPECS.get(series_id)
    cadence = spec.cadence if spec is not None else "daily"
    if cadence == "weekly_h41_wed":
        rel_d = next_us_federal_and_xnys_business_day(obs_date)
        rel_ns = et_clock_to_utc_ns(rel_d, 16, 30, 0)
        eq_d = next_us_trading_session(rel_d)
        eq_ns = us_session_open_ns(eq_d)
        return rel_d, rel_ns, eq_d, eq_ns
    if cadence == "weekly_nfci_fri":
        cand = obs_date + dt.timedelta(days=5)  # Wednesday
        rel_d = (
            cand
            if (is_us_federal_business_day(cand) and is_us_trading_session(cand))
            else next_us_federal_and_xnys_business_day(cand)
        )
        eq_d = next_us_trading_session(rel_d)
        eq_ns = us_session_open_ns(eq_d)
        return eq_d, eq_ns, eq_d, eq_ns
    if cadence == "weekly_stlfsi_fri":
        cand = obs_date + dt.timedelta(days=6)  # Thursday
        rel_d = (
            cand
            if (is_us_federal_business_day(cand) and is_us_trading_session(cand))
            else next_us_federal_and_xnys_business_day(cand)
        )
        eq_d = next_us_trading_session(rel_d)
        eq_ns = us_session_open_ns(eq_d)
        return eq_d, eq_ns, eq_d, eq_ns
    if cadence == "monthly_30d":
        anchor = _month_end_date(obs_date.year, obs_date.month) + dt.timedelta(days=30)
        eq_d = next_us_trading_session(anchor)
        eq_ns = us_session_open_ns(eq_d)
        return eq_d, eq_ns, eq_d, eq_ns
    if series_id in ("SOFR", "DFF"):
        # NY Fed does not publish SOFR/EFFR/DFF on US Federal holidays (e.g. Columbus/Veterans Day)
        eq_d = next_us_federal_and_xnys_business_day(obs_date)
        eq_ns = us_session_open_ns(eq_d)
        return eq_d, eq_ns, eq_d, eq_ns
    # Daily market series: strictly next XNYS session open (T+1, never same-day!)
    eq_d = next_us_trading_session(obs_date)
    eq_ns = us_session_open_ns(eq_d)
    return eq_d, eq_ns, eq_d, eq_ns


def compute_cftc_pit_clocks(obs_date: dt.date) -> tuple[dt.date, int, dt.date, int]:
    """Compute exact DST-aware CFTC COT clocks ``(release_date, release_ts_ns, eq_date, eq_ns)``.

    Enforces:
    1. Exact historical operational outage overrides (2013 shutdown, 2018-2019 shutdown per
       CFTC Press Release 7864-19, Feb-Mar 2023 ION cyberattack per CFTC PR 8662-23).
    2. Pre-Oct 1992 semi-monthly era (``obs_date < 1992-10-01``): conservative ``>= 12`` calendar
       day lag to the next open US Federal & XNYS business day.
    3. Weekly era (``>= 1992-10-01``): 3 full US Federal & XNYS business days strictly after
       ``obs_date``, publishing at 15:30 ``America/New_York`` (shifting past Wed/Thu/Fri federal
       holidays such as Thanksgiving, Veterans Day, Juneteenth, Dec 31 observed NYD, Good Friday).
    - ``release_ts_ns``: exact release date 15:30 ET -> UTC ns (visible to ``CRYPTO_24X7`` &
      ``CN_A`` after public UTC release).
    - ``equity_avail_ts_ns``: strictly next XNYS trading session open after ``release_date``
      (visible to ``US_EQ``).
    """
    override = CFTC_KNOWN_OUTAGE_RELEASE_OVERRIDES.get(obs_date)
    if override is not None:
        rel_d = override
    elif obs_date < dt.date(1992, 10, 1):
        # Pre-Oct 1992 semi-monthly COT reports had ~11-13 calendar day publication lags!
        rel_d = next_us_federal_and_xnys_business_day(obs_date + dt.timedelta(days=11))
    else:
        rel_d = obs_date
        for _ in range(3):
            rel_d = next_us_federal_and_xnys_business_day(rel_d)
        # When obs_date is Monday (e.g. Tuesday July 4th / Veterans Day holiday week),
        # conservatively shift past Friday to the next US Federal & XNYS business day if any
        # weekday in (obs..Fri] is a federal holiday or XNYS closure.
        if obs_date.weekday() == 0:
            fri = obs_date + dt.timedelta(days=4)
            has_midweek_closure = any(
                not (
                    is_us_federal_business_day(obs_date + dt.timedelta(days=k))
                    and is_us_trading_session(obs_date + dt.timedelta(days=k))
                )
                for k in range(1, 5)
            )
            if has_midweek_closure:
                post_fri = next_us_federal_and_xnys_business_day(fri)
                if post_fri > rel_d:
                    rel_d = post_fri
    rel_ns = et_clock_to_utc_ns(rel_d, 15, 30, 0)
    eq_d = next_us_trading_session(rel_d)
    eq_ns = us_session_open_ns(eq_d)
    return rel_d, rel_ns, eq_d, eq_ns


# ---------------------------------------------------------------------------
# Fail-Closed Mode A Seal & Mode A / Mode B Split Validators
# ---------------------------------------------------------------------------

_CLOCK_COLUMNS: tuple[str, ...] = (
    "obs_ts_ns",
    "release_ts_ns",
    "avail_ts_ns",
    "equity_avail_ts_ns",
    "crypto_avail_ts_ns",
    "period_end_ts_ns",
)

_DATE_COLUMNS: tuple[str, ...] = (
    "obs_date",
    "release_date",
    "avail_date",
    "equity_avail_date",
    "period_end_date",
)


def _validate_signed_i64_clock_series(col_s: pd.Series, col_name: str) -> np.ndarray:
    """Require strict signed integer dtype on clock Series — even when empty!"""
    arr = col_s.to_numpy()
    if arr.dtype.kind != "i":
        raise SealViolationError(
            f"Mode A seal violated on {col_name}: non-signed-integer clock dtype {arr.dtype} "
            "(bool/uint/float/object/datetime forbidden)"
        )
    if bool(col_s.isna().any()):
        raise SealViolationError(f"Mode A seal violated on {col_name}: null/NaT values detected")
    return arr.astype(np.int64, copy=False)


def assert_high_density_mode_a_sealed(
    df: pd.DataFrame,
    *,
    seal_ts_ns: int = SEAL_CUTOFF_TS_NS,
    seal_iso: str = SEAL_DATE_ISO,
) -> None:
    """Fail-closed Mode A seal check across ALL timestamp and ISO date columns."""
    clocks: dict[str, np.ndarray] = {}
    for col in _CLOCK_COLUMNS:
        if col in df.columns:
            clocks[col] = _validate_signed_i64_clock_series(df[col], col)
    if len(df) == 0:
        return
    if "avail_ts_ns" not in clocks:
        raise SealViolationError("Mode A seal violated: required 'avail_ts_ns' column missing")
    for col, arr in clocks.items():
        if int(arr.max()) >= seal_ts_ns:
            raise SealViolationError(
                f"Mode A seal violated on {col}: max={int(arr.max())} >= {seal_ts_ns}"
            )
        if int(arr.min()) < _MIN_VALID_TS_NS:
            raise SealViolationError(
                f"Mode A seal violated on {col}: min={int(arr.min())} < {_MIN_VALID_TS_NS}"
            )
    av = clocks["avail_ts_ns"]
    if "obs_ts_ns" in clocks and bool(np.any(av < clocks["obs_ts_ns"])):
        raise SealViolationError("Mode A causality violation: avail_ts_ns < obs_ts_ns")
    if "release_ts_ns" in clocks:
        rel = clocks["release_ts_ns"]
        if "obs_ts_ns" in clocks and bool(np.any(rel < clocks["obs_ts_ns"])):
            raise SealViolationError("Mode A causality violation: release_ts_ns < obs_ts_ns")
        if bool(np.any(av < rel)):
            raise SealViolationError("Mode A causality violation: avail_ts_ns < release_ts_ns")
    for col in df.columns:
        if col.endswith("__avail_ts_ns") or col.endswith("__oldest_avail_ts_ns"):
            sub_arr = _validate_signed_i64_clock_series(df[col], col)
            present = sub_arr != INT64_MIN
            if bool(np.any(present)):
                if int(sub_arr[present].max()) >= seal_ts_ns:
                    raise SealViolationError(
                        f"Mode A seal violated on {col}: "
                        f"max={int(sub_arr[present].max())} >= {seal_ts_ns}"
                    )
                if int(sub_arr[present].min()) < _MIN_VALID_TS_NS:
                    raise SealViolationError(
                        f"Mode A seal violated on {col}: "
                        f"min={int(sub_arr[present].min())} < {_MIN_VALID_TS_NS}"
                    )
                if bool(np.any(sub_arr[present] > av[present])):
                    raise SealViolationError(
                        f"Mode A causality violation on {col}: "
                        "per-feature avail_ts_ns > avail_ts_ns"
                    )
    for dcol in _DATE_COLUMNS:
        if dcol in df.columns:
            vals = df[dcol].dropna().astype(str).str.slice(0, 10)
            vals = vals[vals.str.match(r"^\d{4}-\d{2}-\d{2}$")]
            if len(vals) > 0 and str(vals.max()) >= seal_iso:
                raise SealViolationError(
                    f"Mode A seal violated on ISO date {dcol!r}: max={vals.max()} >= {seal_iso}"
                )


def split_high_density_mode_a_mode_b(
    df: pd.DataFrame,
    *,
    seal_ts_ns: int = SEAL_CUTOFF_TS_NS,
    seal_iso: str = SEAL_DATE_ISO,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Partition DataFrame strictly into sealed Mode A (< 2024-01-01Z) and Mode B (>= 2024)."""
    clocks: dict[str, np.ndarray] = {}
    for col in _CLOCK_COLUMNS:
        if col in df.columns:
            clocks[col] = _validate_signed_i64_clock_series(df[col], col)
    if len(df) == 0:
        return df.copy(), df.copy()
    if "avail_ts_ns" not in clocks:
        raise ValueError("DataFrame must contain 'avail_ts_ns' column")

    is_a = np.ones(len(df), dtype=np.bool_)
    for arr in clocks.values():
        is_a &= arr < seal_ts_ns
    for dcol in _DATE_COLUMNS:
        if dcol in df.columns:
            ds = df[dcol].astype(str).str.slice(0, 10)
            is_a &= (ds < seal_iso).to_numpy(dtype=np.bool_)

    df_a = df.loc[is_a].reset_index(drop=True)
    df_b = df.loc[~is_a].reset_index(drop=True)
    assert_high_density_mode_a_sealed(df_a, seal_ts_ns=seal_ts_ns, seal_iso=seal_iso)
    return df_a, df_b


# ---------------------------------------------------------------------------
# Pure FP64 Scale-Safe Causal Rolling Z-Score (2^-500 .. 1e308!)
# ---------------------------------------------------------------------------


def causal_rolling_zscore_fp64(
    values: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    window: int = 252,
    min_periods: int = 12,
    clip_limit: float = 8.0,
) -> np.ndarray:
    """Strictly causal (``shift(1)``) dyadic-prescaled FP64 rolling z-score.

    For each active position ``t``:
    - Uses ONLY the strictly preceding ``<= window`` valid observations ``j < t`` (never ``t``
      itself -> zero self-dampening and zero future leak!).
    - Prescales the trailing window by an exact power of two (``ldexp(1.0, exp)``) so variance
      accumulation never overflows at ``1e300`` nor underflows at ``2^-500`` AND exact power-of-2
      scaling of input preserves mantissa bits identically!
    - Emits ``0.0`` when fewer than ``min_periods`` strictly prior valid observations exist or
      when prior variance is identically zero.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"values must be 1D, got shape {arr.shape}")
    n = arr.shape[0]
    if window <= 0:
        raise ValueError(f"window must be positive, got {window}")
    if min_periods < 2:
        raise ValueError(f"min_periods must be >= 2, got {min_periods}")
    if clip_limit <= 0.0 or not math.isfinite(clip_limit):
        raise ValueError(f"clip_limit must be positive finite, got {clip_limit}")

    vm = (
        np.isfinite(arr)
        if valid_mask is None
        else (np.asarray(valid_mask, dtype=np.bool_) & np.isfinite(arr))
    )
    if vm.shape != (n,):
        raise ValueError(f"valid_mask shape {vm.shape} != ({n},)")

    out = np.zeros(n, dtype=np.float64)
    history: list[float] = []
    for i in range(n):
        if not vm[i]:
            continue
        x_i = float(arr[i])
        k = len(history)
        if k >= min_periods:
            win = np.asarray(history[-window:], dtype=np.float64)
            m = win.shape[0]
            max_abs = float(np.max(np.abs(win)))
            if max_abs > 0.0:
                _, exp_w = math.frexp(max_abs)
                w_s = np.ldexp(win, -exp_w)
                mean_s = float(neumaier_sum_fp64(w_s)) / float(m)
                diff_s = w_s - mean_s
                var_s = max(float(neumaier_sum_fp64(diff_s * diff_s)) / float(m), 0.0)
                if var_s > 0.0:
                    std_s = math.sqrt(var_s)
                    x_abs = abs(x_i)
                    if x_abs > 0.0 and (math.frexp(x_abs)[1] - exp_w) > 500:
                        # |x_i| exceeds prior window scale by > 2^500 -> exact clip saturation!
                        out[i] = math.copysign(clip_limit, x_i)
                    else:
                        x_s = math.ldexp(x_i, -exp_w)
                        z = (x_s - mean_s) / std_s
                        if math.isfinite(z):
                            if z > clip_limit:
                                z = clip_limit
                            elif z < -clip_limit:
                                z = -clip_limit
                            out[i] = z
                        elif x_i != 0.0:
                            out[i] = math.copysign(clip_limit, x_i)
        history.append(x_i)
    return out


# ---------------------------------------------------------------------------
# Pack 1: FRED Series Parser, Fed Net Liquidity & Cross-Market FX/Stress Bridge
# ---------------------------------------------------------------------------


def parse_fred_pack1_csv(csv_bytes: bytes, series_id: str) -> pd.DataFrame:
    """Parse an official FRED CSV into exact int64 UTC clocks & FP64 values."""
    text = csv_bytes.decode("utf-8", "replace").strip()
    if not text or "\n" not in text:
        return pd.DataFrame()
    df_raw = pd.read_csv(io.StringIO(text))
    if df_raw.shape[1] < 2:
        return pd.DataFrame()
    d_col, v_col = df_raw.columns[0], df_raw.columns[1]
    obs_s = df_raw[d_col].astype(str).str.strip().str.slice(0, 10)
    vals = pd.to_numeric(df_raw[v_col], errors="coerce")
    ok = obs_s.str.match(r"^\d{4}-\d{2}-\d{2}$") & vals.notna() & np.isfinite(vals)
    dates_list = obs_s[ok].tolist()
    vals_arr = vals[ok].to_numpy(dtype=np.float64)
    if not dates_list:
        return pd.DataFrame()

    spec = PACK1_FRED_SPECS.get(series_id)
    prov = spec.vintage_provenance if spec is not None else "TRUE_PIT_MARKET_DAILY_T_PLUS_1"
    strict_ok = spec.is_strict_pit_eligible if spec is not None else True
    unit = spec.unit if spec is not None else "raw"

    obs_ts_list: list[int] = []
    rel_dates: list[str] = []
    rel_ts_list: list[int] = []
    av_dates: list[str] = []
    av_ts_list: list[int] = []
    for od_iso in dates_list:
        od = dt.date.fromisoformat(od_iso)
        obs_ts_list.append(et_clock_to_utc_ns(od, 16, 0, 0))
        rel_d, rel_ns, eq_d, eq_ns = compute_fred_pit_clocks(series_id, od)
        rel_dates.append(rel_d.isoformat())
        rel_ts_list.append(rel_ns)
        av_dates.append(eq_d.isoformat())
        av_ts_list.append(eq_ns)

    out = pd.DataFrame(
        {
            "series_id": series_id,
            "obs_date": dates_list,
            "release_date": rel_dates,
            "avail_date": av_dates,
            "obs_ts_ns": np.asarray(obs_ts_list, dtype=np.int64),
            "release_ts_ns": np.asarray(rel_ts_list, dtype=np.int64),
            "avail_ts_ns": np.asarray(av_ts_list, dtype=np.int64),
            "value": vals_arr,
            "unit": unit,
            "vintage_provenance": prov,
            "is_strict_pit_eligible": strict_ok,
        }
    )
    return (
        out.drop_duplicates(subset=["obs_date"], keep="last")
        .sort_values(["avail_ts_ns", "obs_date"])
        .reset_index(drop=True)
    )


def _backward_asof_table(
    source_ts: np.ndarray,
    query_ts: np.ndarray,
) -> np.ndarray:
    """Return index of last ``source_ts[j] <= query_ts[i]``, or ``-1`` if none exists."""
    if source_ts.size == 0 or query_ts.size == 0:
        return np.full(query_ts.shape[0], -1, dtype=np.int64)
    pos = np.searchsorted(source_ts, query_ts, side="right").astype(np.int64) - 1
    return pos


def build_fed_net_liquidity_composite(
    walcl_df: pd.DataFrame,
    wtregen_df: pd.DataFrame,
    rrp_df: pd.DataFrame,
) -> pd.DataFrame:
    """Construct strictly causal ``fed_net_liquidity_usd = WALCL*1e6 - WTREGEN*1e6 - RRP*1e9``.

    Aligned strictly on ``max(component release_ts_ns)`` and ``max(component avail_ts_ns)``:
    Wednesday H.4.1 balance-sheet levels are NEVER aligned before Thursday 16:30 ET release
    (for Crypto) or Friday US session open (for Equities)!
    """
    if len(walcl_df) == 0 or len(wtregen_df) == 0 or len(rrp_df) == 0:
        return pd.DataFrame()

    w = walcl_df.sort_values(["release_ts_ns", "avail_ts_ns"], kind="mergesort").reset_index(
        drop=True
    )
    t = wtregen_df.sort_values(["release_ts_ns", "avail_ts_ns"], kind="mergesort").reset_index(
        drop=True
    )
    r = rrp_df.sort_values(["release_ts_ns", "avail_ts_ns"], kind="mergesort").reset_index(
        drop=True
    )

    w_rel = w["release_ts_ns"].to_numpy(dtype=np.int64)
    t_rel = t["release_ts_ns"].to_numpy(dtype=np.int64)
    r_rel = r["release_ts_ns"].to_numpy(dtype=np.int64)

    grid = np.unique(np.concatenate([w_rel, t_rel, r_rel]))
    iw = _backward_asof_table(w_rel, grid)
    it = _backward_asof_table(t_rel, grid)
    ir = _backward_asof_table(r_rel, grid)
    ok = (iw >= 0) & (it >= 0) & (ir >= 0)
    if not bool(np.any(ok)):
        return pd.DataFrame()

    iw, it, ir = iw[ok], it[ok], ir[ok]
    w_usd = w["value"].to_numpy(dtype=np.float64)[iw] * 1_000_000.0
    t_usd = t["value"].to_numpy(dtype=np.float64)[it] * 1_000_000.0
    r_usd = r["value"].to_numpy(dtype=np.float64)[ir] * 1_000_000_000.0
    net_usd = w_usd - t_usd - r_usd
    net_bn = net_usd / 1_000_000_000.0

    obs_ts = np.maximum(
        np.maximum(
            w["obs_ts_ns"].to_numpy(dtype=np.int64)[iw],
            t["obs_ts_ns"].to_numpy(dtype=np.int64)[it],
        ),
        r["obs_ts_ns"].to_numpy(dtype=np.int64)[ir],
    )
    rel_ts = np.maximum(
        np.maximum(w_rel[iw], t_rel[it]),
        r_rel[ir],
    )
    av_ts = np.maximum(
        np.maximum(
            w["avail_ts_ns"].to_numpy(dtype=np.int64)[iw],
            t["avail_ts_ns"].to_numpy(dtype=np.int64)[it],
        ),
        r["avail_ts_ns"].to_numpy(dtype=np.int64)[ir],
    )
    # Causal 20-calendar-day lagged reference strictly using release_ts_ns <= rel_ts - 20d
    lag_target = rel_ts - 20 * _NS_PER_DAY
    ilag = _backward_asof_table(rel_ts, lag_target)
    chg_20d_bn = np.full(len(net_bn), np.nan, dtype=np.float64)
    pct_20d = np.full(len(net_bn), np.nan, dtype=np.float64)
    has_lag = ilag >= 0
    if bool(np.any(has_lag)):
        prev_bn = net_bn[ilag[has_lag]]
        chg_20d_bn[has_lag] = net_bn[has_lag] - prev_bn
        nz = np.abs(prev_bn) > 1e-9
        pct_tmp = np.full(prev_bn.shape, np.nan, dtype=np.float64)
        pct_tmp[nz] = (net_bn[has_lag][nz] - prev_bn[nz]) / np.abs(prev_bn[nz])
        pct_20d[has_lag] = pct_tmp

    obs_dates = [_utc_ns_to_iso_date(int(ts)) for ts in obs_ts]
    rel_dates = [_utc_ns_to_iso_date(int(ts)) for ts in rel_ts]
    av_dates = [_utc_ns_to_iso_date(int(ts)) for ts in av_ts]
    out = pd.DataFrame(
        {
            "obs_date": obs_dates,
            "release_date": rel_dates,
            "avail_date": av_dates,
            "obs_ts_ns": obs_ts.astype(np.int64),
            "release_ts_ns": rel_ts.astype(np.int64),
            "avail_ts_ns": av_ts.astype(np.int64),
            "walcl_usd": w_usd,
            "wtregen_usd": t_usd,
            "rrp_usd": r_usd,
            "fed_net_liquidity_usd": net_usd,
            "fed_net_liquidity_bn": net_bn,
            "fed_net_liq_chg_20d_bn": chg_20d_bn,
            "fed_net_liq_pct_chg_20d": pct_20d,
            "vintage_provenance": "TRUE_PIT_FED_NET_LIQUIDITY_MAX_AVAIL",
        }
    )
    return (
        out.sort_values(["release_ts_ns", "avail_ts_ns"], kind="mergesort")
        .drop_duplicates(subset=["release_ts_ns", "avail_ts_ns"], keep="last")
        .reset_index(drop=True)
    )


def _causal_log_return_by_obs_lag(values: np.ndarray, lag: int) -> np.ndarray:
    """Strictly causal log(x[t] / x[t - lag]) with positive finite checks."""
    n = values.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= lag:
        return out
    cur = values[lag:]
    prv = values[:-lag]
    ok = np.isfinite(cur) & np.isfinite(prv) & (cur > 0.0) & (prv > 0.0)
    res = np.full(cur.shape, np.nan, dtype=np.float64)
    res[ok] = np.log(cur[ok] / prv[ok])
    out[lag:] = res
    return out


def build_cross_market_fx_stress_bridge(
    fred_frames: Mapping[str, pd.DataFrame],
    fed_net_liq_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build strictly causal cross-market FX/credit/conditions/commodity event-time bridge."""
    series_ts_list: list[np.ndarray] = []
    prepared: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _prep(sid: str, transform: str = "level") -> None:
        df = fred_frames.get(sid)
        if df is None or len(df) == 0:
            return
        sort_cols = [c for c in ("avail_ts_ns", "release_ts_ns", "obs_ts_ns") if c in df.columns]
        d = df.sort_values(sort_cols, kind="mergesort").drop_duplicates(
            subset=["avail_ts_ns"], keep="last"
        )
        av = d["avail_ts_ns"].to_numpy(dtype=np.int64)
        obs = d["obs_ts_ns"].to_numpy(dtype=np.int64)
        v = d["value"].to_numpy(dtype=np.float64)
        if transform == "log_ret_5":
            v = _causal_log_return_by_obs_lag(v, 5)
        elif transform == "log_ret_20":
            v = _causal_log_return_by_obs_lag(v, 20)
        elif transform == "log_ret_3":
            v = _causal_log_return_by_obs_lag(v, 3)
        elif transform == "log1p_pos":
            v = np.where(np.isfinite(v) & (v >= 0.0), np.log1p(np.maximum(v, 0.0)), np.nan)
        ok = np.isfinite(v)
        if bool(np.any(ok)):
            prepared[f"{sid}:{transform}"] = (av[ok], obs[ok], v[ok])
            series_ts_list.append(av[ok])

    for sid, tr in (
        ("SOFR", "level"),
        ("DFF", "level"),
        ("TEDRATE", "level"),
        ("NFCI", "level"),
        ("ANFCI", "level"),
        ("STLFSI4", "level"),
        ("BAMLH0A3HYC", "level"),
        ("DBAA", "level"),
        ("DAAA", "level"),
        ("T10YIE", "level"),
        ("T5YIFR", "level"),
        ("DEXCHUS", "log_ret_5"),
        ("DEXJPUS", "log_ret_5"),
        ("DEXUSEU", "log_ret_5"),
        ("DCOILWTICO", "level"),
        ("DCOILBRENTEU", "level"),
        ("DCOILWTICO", "log_ret_20"),
        ("PCOPPUSDM", "log_ret_3"),
        ("USEPUINDXD", "log1p_pos"),
    ):
        _prep(sid, tr)

    if fed_net_liq_df is not None and len(fed_net_liq_df) > 0:
        # Deterministic mergesort on (avail_ts_ns, release_ts_ns) guarantees duplicate Friday
        # equity avail_ts_ns ALWAYS selects the fresher Friday-RRP release (fixes P0-3!).
        sort_fl = [
            c for c in ("avail_ts_ns", "release_ts_ns", "obs_ts_ns") if c in fed_net_liq_df.columns
        ]
        f = fed_net_liq_df.sort_values(sort_fl, kind="mergesort").drop_duplicates(
            subset=["avail_ts_ns"], keep="last"
        )
        av_f = f["avail_ts_ns"].to_numpy(dtype=np.int64)
        obs_f = f["obs_ts_ns"].to_numpy(dtype=np.int64)
        v_bn = f["fed_net_liquidity_bn"].to_numpy(dtype=np.float64)
        v_p20 = f["fed_net_liq_pct_chg_20d"].to_numpy(dtype=np.float64)
        ok_bn = np.isfinite(v_bn)
        if bool(np.any(ok_bn)):
            prepared["FED_NET_LIQ:bn"] = (av_f[ok_bn], obs_f[ok_bn], v_bn[ok_bn])
            series_ts_list.append(av_f[ok_bn])
        ok_p20 = np.isfinite(v_p20)
        if bool(np.any(ok_p20)):
            prepared["FED_NET_LIQ:pct20"] = (av_f[ok_p20], obs_f[ok_p20], v_p20[ok_p20])
            series_ts_list.append(av_f[ok_p20])

    if not series_ts_list:
        return pd.DataFrame()

    grid = np.unique(np.concatenate(series_ts_list))
    n = grid.shape[0]
    obs_max = np.full(n, _MIN_VALID_TS_NS, dtype=np.int64)

    def _align_key(key: str) -> tuple[np.ndarray, np.ndarray]:
        if key not in prepared:
            return np.full(n, np.nan, dtype=np.float64), np.full(n, INT64_MIN, dtype=np.int64)
        av_s, obs_s, val_s = prepared[key]
        idx = _backward_asof_table(av_s, grid)
        vals = np.full(n, np.nan, dtype=np.float64)
        matched_av = np.full(n, INT64_MIN, dtype=np.int64)
        hit = idx >= 0
        vals[hit] = val_s[idx[hit]]
        matched_av[hit] = av_s[idx[hit]]
        obs_max[hit] = np.maximum(obs_max[hit], obs_s[idx[hit]])
        return vals, matched_av

    fed_bn, av_fed_bn = _align_key("FED_NET_LIQ:bn")
    fed_p20, av_fed_p20 = _align_key("FED_NET_LIQ:pct20")
    sofr, av_sofr = _align_key("SOFR:level")
    dff, av_dff = _align_key("DFF:level")
    ted, av_ted = _align_key("TEDRATE:level")
    nfci, av_nfci = _align_key("NFCI:level")
    anfci, av_anfci = _align_key("ANFCI:level")
    stlfsi, av_stlfsi = _align_key("STLFSI4:level")
    ccc, av_ccc = _align_key("BAMLH0A3HYC:level")
    dbaa, av_dbaa = _align_key("DBAA:level")
    daaa, av_daaa = _align_key("DAAA:level")
    t10yie, av_t10yie = _align_key("T10YIE:level")
    t5yifr, av_t5yifr = _align_key("T5YIFR:level")
    cny_r5, av_cny_r5 = _align_key("DEXCHUS:log_ret_5")
    jpy_r5, av_jpy_r5 = _align_key("DEXJPUS:log_ret_5")
    eur_r5, av_eur_r5 = _align_key("DEXUSEU:log_ret_5")
    wti, av_wti = _align_key("DCOILWTICO:level")
    brent, av_brent = _align_key("DCOILBRENTEU:level")
    wti_r20, av_wti_r20 = _align_key("DCOILWTICO:log_ret_20")
    cop_r3, av_cop_r3 = _align_key("PCOPPUSDM:log_ret_3")
    usepu, av_usepu = _align_key("USEPUINDXD:log1p_pos")

    ok_sd = np.isfinite(sofr) & np.isfinite(dff) & (av_sofr != INT64_MIN) & (av_dff != INT64_MIN)
    sofr_dff_bps = np.where(ok_sd, (sofr - dff) * 100.0, np.nan)
    av_sofr_dff = np.where(ok_sd, np.maximum(av_sofr, av_dff), INT64_MIN).astype(np.int64)
    oldest_sofr_dff = np.where(ok_sd, np.minimum(av_sofr, av_dff), INT64_MIN).astype(np.int64)

    ok_wb = np.isfinite(wti) & np.isfinite(brent) & (av_wti != INT64_MIN) & (av_brent != INT64_MIN)
    wti_brent_spread = np.where(ok_wb, wti - brent, np.nan)
    av_wti_brent = np.where(ok_wb, np.maximum(av_wti, av_brent), INT64_MIN).astype(np.int64)
    oldest_wti_brent = np.where(ok_wb, np.minimum(av_wti, av_brent), INT64_MIN).astype(np.int64)

    ok_moody = (
        np.isfinite(dbaa) & np.isfinite(daaa) & (av_dbaa != INT64_MIN) & (av_daaa != INT64_MIN)
    )
    moody_spread_pct = np.where(ok_moody, dbaa - daaa, np.nan)
    av_moody = np.where(ok_moody, np.maximum(av_dbaa, av_daaa), INT64_MIN).astype(np.int64)
    oldest_moody = np.where(ok_moody, np.minimum(av_dbaa, av_daaa), INT64_MIN).astype(np.int64)

    # Ensure obs_ts_ns <= avail_ts_ns cleanly even if a component has obs_max unset
    obs_ts = np.minimum(obs_max, grid)
    obs_dates = [_utc_ns_to_iso_date(int(ts)) for ts in obs_ts]
    av_dates = [_utc_ns_to_iso_date(int(ts)) for ts in grid]

    return pd.DataFrame(
        {
            "obs_date": obs_dates,
            "avail_date": av_dates,
            "obs_ts_ns": obs_ts.astype(np.int64),
            "avail_ts_ns": grid.astype(np.int64),
            "p1_fed_net_liq_bn": fed_bn,
            "p1_fed_net_liq_bn__avail_ts_ns": av_fed_bn,
            "p1_fed_net_liq_pct_chg_20d": fed_p20,
            "p1_fed_net_liq_pct_chg_20d__avail_ts_ns": av_fed_p20,
            "p1_sofr_minus_dff_bps": sofr_dff_bps,
            "p1_sofr_minus_dff_bps__avail_ts_ns": av_sofr_dff,
            "p1_sofr_minus_dff_bps__oldest_avail_ts_ns": oldest_sofr_dff,
            "p1_dff_pct": dff,
            "p1_dff_pct__avail_ts_ns": av_dff,
            "p1_tedrate_pct": ted,
            "p1_tedrate_pct__avail_ts_ns": av_ted,
            "p1_nfci": nfci,
            "p1_nfci__avail_ts_ns": av_nfci,
            "p1_anfci": anfci,
            "p1_anfci__avail_ts_ns": av_anfci,
            "p1_stlfsi4": stlfsi,
            "p1_stlfsi4__avail_ts_ns": av_stlfsi,
            "p1_ccc_hy_oas_pct": ccc,
            "p1_ccc_hy_oas_pct__avail_ts_ns": av_ccc,
            "p1_moodys_baa_aaa_spread_pct": moody_spread_pct,
            "p1_moodys_baa_aaa_spread_pct__avail_ts_ns": av_moody,
            "p1_moodys_baa_aaa_spread_pct__oldest_avail_ts_ns": oldest_moody,
            "p1_t10yie_pct": t10yie,
            "p1_t10yie_pct__avail_ts_ns": av_t10yie,
            "p1_t5yifr_pct": t5yifr,
            "p1_t5yifr_pct__avail_ts_ns": av_t5yifr,
            "p1_usdcny_log_ret_5d": cny_r5,
            "p1_usdcny_log_ret_5d__avail_ts_ns": av_cny_r5,
            "p1_usdjpy_log_ret_5d": jpy_r5,
            "p1_usdjpy_log_ret_5d__avail_ts_ns": av_jpy_r5,
            "p1_eurusd_log_ret_5d": eur_r5,
            "p1_eurusd_log_ret_5d__avail_ts_ns": av_eur_r5,
            "p1_wti_brent_spread_usd": wti_brent_spread,
            "p1_wti_brent_spread_usd__avail_ts_ns": av_wti_brent,
            "p1_wti_brent_spread_usd__oldest_avail_ts_ns": oldest_wti_brent,
            "p1_wti_log_ret_20d": wti_r20,
            "p1_wti_log_ret_20d__avail_ts_ns": av_wti_r20,
            "p1_copper_log_ret_3m": cop_r3,
            "p1_copper_log_ret_3m__avail_ts_ns": av_cop_r3,
            "p1_usepu_log_level": usepu,
            "p1_usepu_log_level__avail_ts_ns": av_usepu,
        }
    )


# ---------------------------------------------------------------------------
# Pack 2: CFTC COT Parsers (Legacy 1986+, TFF 2006+, Disaggregated 2006+)
# ---------------------------------------------------------------------------


def _find_col(cols: Sequence[str], candidates: Sequence[str]) -> str:
    norm_map = {re.sub(r"[^a-z0-9]+", "", c.lower()): c for c in cols}
    for cand in candidates:
        key = re.sub(r"[^a-z0-9]+", "", cand.lower())
        if key in norm_map:
            return norm_map[key]
    raise KeyError(f"None of candidate columns {candidates!r} found in {list(cols)[:25]}")


def _normalize_cftc_date(raw_series: pd.Series) -> pd.Series:
    s = raw_series.astype(str).str.strip().str.slice(0, 10)
    ok_iso = s.str.match(r"^\d{4}-\d{2}-\d{2}$")
    if bool(ok_iso.all()):
        return s
    out = s.copy()
    bad_mask = ~ok_iso
    parsed = pd.to_datetime(
        raw_series.loc[bad_mask].astype(str).str.strip(), format="mixed", errors="coerce"
    )
    out.loc[bad_mask] = parsed.dt.strftime("%Y-%m-%d")
    return out


def _extract_cftc_common(
    zip_bytes: bytes,
    *,
    report_kind: str,
) -> pd.DataFrame:
    _, raw_bytes = _safe_read_single_zip_member(zip_bytes)
    text = raw_bytes.decode("utf-8", "replace")
    df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False, low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]

    name_col = _find_col(df.columns, ("Market and Exchange Names", "Market_and_Exchange_Names"))
    date_col = _find_col(
        df.columns,
        ("As of Date in Form YYYY-MM-DD", "Report_Date_as_YYYY-MM-DD"),
    )
    code_col = _find_col(
        df.columns,
        ("CFTC Contract Market Code", "CFTC_Contract_Market_Code"),
    )

    codes_clean = (
        df[code_col]
        .astype(str)
        .str.strip()
        .map(lambda c: c.zfill(6) if c.isdigit() and len(c) < 6 else c)
    )
    matched = codes_clean.map(_CFTC_CODE_TO_CONTRACT)
    keep_mask = matched.notna()
    if not bool(keep_mask.any()):
        return pd.DataFrame()

    sub = df.loc[keep_mask].copy()
    sub["_contract_key"] = [m[0] for m in matched[keep_mask].tolist()]
    sub["_prio"] = np.asarray([m[1] for m in matched[keep_mask].tolist()], dtype=np.int64)
    sub["_cftc_code"] = codes_clean[keep_mask].to_numpy()
    sub["_market_name"] = sub[name_col].astype(str).str.strip()
    sub["_obs_date"] = _normalize_cftc_date(sub[date_col])
    sub = sub.loc[
        sub["_obs_date"].notna() & sub["_obs_date"].str.match(r"^\d{4}-\d{2}-\d{2}$")
    ].reset_index(drop=True)
    if len(sub) == 0:
        return pd.DataFrame()

    # Compute exact US Federal & XNYS PIT clocks per unique obs_date (zero redundant calendar work)
    clock_map: dict[str, tuple[int, str, int, str, int]] = {}
    for od_iso in sub["_obs_date"].unique().tolist():
        od = dt.date.fromisoformat(od_iso)
        obs_ns = et_clock_to_utc_ns(od, 16, 0, 0)
        rel_d, rel_ns, eq_d, eq_ns = compute_cftc_pit_clocks(od)
        clock_map[od_iso] = (obs_ns, rel_d.isoformat(), rel_ns, eq_d.isoformat(), eq_ns)

    od_list = sub["_obs_date"].tolist()
    sub["report_kind"] = report_kind
    sub["obs_date"] = sub["_obs_date"]
    sub["release_date"] = [clock_map[d][1] for d in od_list]
    sub["avail_date"] = [clock_map[d][3] for d in od_list]
    sub["obs_ts_ns"] = np.asarray([clock_map[d][0] for d in od_list], dtype=np.int64)
    sub["release_ts_ns"] = np.asarray([clock_map[d][2] for d in od_list], dtype=np.int64)
    sub["avail_ts_ns"] = np.asarray([clock_map[d][4] for d in od_list], dtype=np.int64)
    return sub


def _deduplicate_cftc_by_oi_and_priority(df: pd.DataFrame) -> pd.DataFrame:
    """Causally stitch overlapping CFTC codes per ``(contract_key, obs_date)`` by highest OI.

    Selects the contract code with the largest observed ``open_interest`` on that report date
    (eliminating newborn low-OI E-Mini launch flicker such as 1997-1998 SP500 13874A vs 138741!),
    breaking exact ties deterministically by ``_prio`` asc then ``_archive_idx`` desc via
    stable ``mergesort``.
    """
    if len(df) == 0:
        return df
    work = df.copy()
    if "_prio" not in work.columns:
        work["_prio"] = 0
    if "_archive_idx" not in work.columns:
        work["_archive_idx"] = 0
    work = work.sort_values(
        ["contract_key", "obs_date", "open_interest", "_prio", "_archive_idx"],
        ascending=[True, True, False, True, False],
        kind="mergesort",
    ).drop_duplicates(subset=["contract_key", "obs_date"], keep="first")
    return work.reset_index(drop=True)


def _safe_ratio_fp64(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.full(num.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(num) & np.isfinite(den) & (den > 0.0)
    out[ok] = num[ok] / den[ok]
    return out


def _add_causal_cot_zscores(df: pd.DataFrame, ratio_cols: Sequence[str]) -> pd.DataFrame:
    """Compute strictly causal 156-week (3-year) rolling z-scores per contract in pure FP64."""
    if len(df) == 0:
        return df
    out = df.sort_values(["contract_key", "obs_date"]).reset_index(drop=True)
    for col in ratio_cols:
        z_arr = np.zeros(len(out), dtype=np.float64)
        for _ck, grp in out.groupby("contract_key", sort=False):
            idx = grp.index.to_numpy(dtype=np.int64)
            vals = grp[col].to_numpy(dtype=np.float64)
            z_arr[idx] = causal_rolling_zscore_fp64(
                vals, window=156, min_periods=12, clip_limit=8.0
            )
        out[f"{col}_z156w"] = z_arr
    return out


def parse_cftc_legacy_zip(zip_bytes: bytes, *, deduplicate: bool = True) -> pd.DataFrame:
    """Parse CFTC Legacy Futures-Only ZIP into canonical macro COT DataFrame."""
    sub = _extract_cftc_common(zip_bytes, report_kind="LEGACY_FUT")
    if len(sub) == 0:
        return pd.DataFrame()
    oi = pd.to_numeric(
        sub[_find_col(sub.columns, ("Open Interest (All)",))], errors="coerce"
    ).to_numpy(dtype=np.float64)
    nc_l = pd.to_numeric(
        sub[_find_col(sub.columns, ("Noncommercial Positions-Long (All)",))], errors="coerce"
    ).to_numpy(dtype=np.float64)
    nc_s = pd.to_numeric(
        sub[_find_col(sub.columns, ("Noncommercial Positions-Short (All)",))], errors="coerce"
    ).to_numpy(dtype=np.float64)
    nc_sp = pd.to_numeric(
        sub[_find_col(sub.columns, ("Noncommercial Positions-Spreading (All)",))], errors="coerce"
    ).to_numpy(dtype=np.float64)
    cm_l = pd.to_numeric(
        sub[_find_col(sub.columns, ("Commercial Positions-Long (All)",))], errors="coerce"
    ).to_numpy(dtype=np.float64)
    cm_s = pd.to_numeric(
        sub[_find_col(sub.columns, ("Commercial Positions-Short (All)",))], errors="coerce"
    ).to_numpy(dtype=np.float64)

    ok = (
        np.isfinite(oi)
        & (oi > 0.0)
        & np.isfinite(nc_l)
        & np.isfinite(nc_s)
        & np.isfinite(cm_l)
        & np.isfinite(cm_s)
    )
    if not bool(np.any(ok)):
        return pd.DataFrame()
    sub = sub.loc[ok].reset_index(drop=True)
    oi, nc_l, nc_s, nc_sp, cm_l, cm_s = oi[ok], nc_l[ok], nc_s[ok], nc_sp[ok], cm_l[ok], cm_s[ok]
    net_spec = nc_l - nc_s
    net_comm = cm_l - cm_s
    out = pd.DataFrame(
        {
            "report_kind": "LEGACY_FUT",
            "contract_key": sub["_contract_key"].to_numpy(),
            "cftc_code": sub["_cftc_code"].to_numpy(),
            "market_name": sub["_market_name"].to_numpy(),
            "obs_date": sub["obs_date"].to_numpy(),
            "release_date": sub["release_date"].to_numpy(),
            "avail_date": sub["avail_date"].to_numpy(),
            "obs_ts_ns": sub["obs_ts_ns"].to_numpy(dtype=np.int64),
            "release_ts_ns": sub["release_ts_ns"].to_numpy(dtype=np.int64),
            "avail_ts_ns": sub["avail_ts_ns"].to_numpy(dtype=np.int64),
            "open_interest": oi,
            "noncomm_long": nc_l,
            "noncomm_short": nc_s,
            "noncomm_spread": np.where(np.isfinite(nc_sp), nc_sp, 0.0),
            "comm_long": cm_l,
            "comm_short": cm_s,
            "net_spec_contracts": net_spec,
            "net_comm_contracts": net_comm,
            "net_spec_pct_oi": _safe_ratio_fp64(net_spec, oi),
            "net_comm_pct_oi": _safe_ratio_fp64(net_comm, oi),
            "vintage_provenance": "TRUE_PIT_CFTC_COT_FRI_1530_ET",
            "_prio": sub["_prio"].to_numpy(dtype=np.int64),
        }
    )
    if not deduplicate:
        return out
    out = _deduplicate_cftc_by_oi_and_priority(out).drop(columns=["_prio", "_archive_idx"])
    return _add_causal_cot_zscores(out, ("net_spec_pct_oi", "net_comm_pct_oi"))


def parse_cftc_tff_zip(zip_bytes: bytes, *, deduplicate: bool = True) -> pd.DataFrame:
    """Parse CFTC Traders in Financial Futures (TFF) ZIP into canonical macro DataFrame."""
    sub = _extract_cftc_common(zip_bytes, report_kind="TFF_FUT")
    if len(sub) == 0:
        return pd.DataFrame()
    oi = pd.to_numeric(
        sub[_find_col(sub.columns, ("Open_Interest_All",))], errors="coerce"
    ).to_numpy(dtype=np.float64)
    dl_l = pd.to_numeric(
        sub[_find_col(sub.columns, ("Dealer_Positions_Long_All",))], errors="coerce"
    ).to_numpy(dtype=np.float64)
    dl_s = pd.to_numeric(
        sub[_find_col(sub.columns, ("Dealer_Positions_Short_All",))], errors="coerce"
    ).to_numpy(dtype=np.float64)
    am_l = pd.to_numeric(
        sub[_find_col(sub.columns, ("Asset_Mgr_Positions_Long_All",))], errors="coerce"
    ).to_numpy(dtype=np.float64)
    am_s = pd.to_numeric(
        sub[_find_col(sub.columns, ("Asset_Mgr_Positions_Short_All",))], errors="coerce"
    ).to_numpy(dtype=np.float64)
    lv_l = pd.to_numeric(
        sub[_find_col(sub.columns, ("Lev_Money_Positions_Long_All",))], errors="coerce"
    ).to_numpy(dtype=np.float64)
    lv_s = pd.to_numeric(
        sub[_find_col(sub.columns, ("Lev_Money_Positions_Short_All",))], errors="coerce"
    ).to_numpy(dtype=np.float64)

    ok = (
        np.isfinite(oi)
        & (oi > 0.0)
        & np.isfinite(am_l)
        & np.isfinite(am_s)
        & np.isfinite(lv_l)
        & np.isfinite(lv_s)
    )
    if not bool(np.any(ok)):
        return pd.DataFrame()
    sub = sub.loc[ok].reset_index(drop=True)
    oi, dl_l, dl_s, am_l, am_s, lv_l, lv_s = (
        oi[ok],
        dl_l[ok],
        dl_s[ok],
        am_l[ok],
        am_s[ok],
        lv_l[ok],
        lv_s[ok],
    )
    out = pd.DataFrame(
        {
            "report_kind": "TFF_FUT",
            "contract_key": sub["_contract_key"].to_numpy(),
            "cftc_code": sub["_cftc_code"].to_numpy(),
            "market_name": sub["_market_name"].to_numpy(),
            "obs_date": sub["obs_date"].to_numpy(),
            "release_date": sub["release_date"].to_numpy(),
            "avail_date": sub["avail_date"].to_numpy(),
            "obs_ts_ns": sub["obs_ts_ns"].to_numpy(dtype=np.int64),
            "release_ts_ns": sub["release_ts_ns"].to_numpy(dtype=np.int64),
            "avail_ts_ns": sub["avail_ts_ns"].to_numpy(dtype=np.int64),
            "open_interest": oi,
            "dealer_long": np.where(np.isfinite(dl_l), dl_l, 0.0),
            "dealer_short": np.where(np.isfinite(dl_s), dl_s, 0.0),
            "asset_mgr_long": am_l,
            "asset_mgr_short": am_s,
            "lev_money_long": lv_l,
            "lev_money_short": lv_s,
            "net_lev_pct_oi": _safe_ratio_fp64(lv_l - lv_s, oi),
            "net_asset_mgr_pct_oi": _safe_ratio_fp64(am_l - am_s, oi),
            "vintage_provenance": "TRUE_PIT_CFTC_TFF_FRI_1530_ET",
            "_prio": sub["_prio"].to_numpy(dtype=np.int64),
        }
    )
    if not deduplicate:
        return out
    out = _deduplicate_cftc_by_oi_and_priority(out).drop(columns=["_prio", "_archive_idx"])
    return _add_causal_cot_zscores(out, ("net_lev_pct_oi", "net_asset_mgr_pct_oi"))


def parse_cftc_disagg_zip(zip_bytes: bytes, *, deduplicate: bool = True) -> pd.DataFrame:
    """Parse CFTC Disaggregated Futures-Only ZIP into canonical macro commodity DataFrame."""
    sub = _extract_cftc_common(zip_bytes, report_kind="DISAGG_FUT")
    if len(sub) == 0:
        return pd.DataFrame()
    oi = pd.to_numeric(
        sub[_find_col(sub.columns, ("Open_Interest_All",))], errors="coerce"
    ).to_numpy(dtype=np.float64)
    pm_l = pd.to_numeric(
        sub[_find_col(sub.columns, ("Prod_Merc_Positions_Long_All",))], errors="coerce"
    ).to_numpy(dtype=np.float64)
    pm_s = pd.to_numeric(
        sub[_find_col(sub.columns, ("Prod_Merc_Positions_Short_All",))], errors="coerce"
    ).to_numpy(dtype=np.float64)
    sw_l = pd.to_numeric(
        sub[_find_col(sub.columns, ("Swap_Positions_Long_All",))], errors="coerce"
    ).to_numpy(dtype=np.float64)
    sw_s = pd.to_numeric(
        sub[_find_col(sub.columns, ("Swap__Positions_Short_All", "Swap_Positions_Short_All"))],
        errors="coerce",
    ).to_numpy(dtype=np.float64)
    mm_l = pd.to_numeric(
        sub[_find_col(sub.columns, ("M_Money_Positions_Long_All",))], errors="coerce"
    ).to_numpy(dtype=np.float64)
    mm_s = pd.to_numeric(
        sub[_find_col(sub.columns, ("M_Money_Positions_Short_All",))], errors="coerce"
    ).to_numpy(dtype=np.float64)

    ok = (
        np.isfinite(oi)
        & (oi > 0.0)
        & np.isfinite(pm_l)
        & np.isfinite(pm_s)
        & np.isfinite(mm_l)
        & np.isfinite(mm_s)
    )
    if not bool(np.any(ok)):
        return pd.DataFrame()
    sub = sub.loc[ok].reset_index(drop=True)
    oi, pm_l, pm_s, sw_l, sw_s, mm_l, mm_s = (
        oi[ok],
        pm_l[ok],
        pm_s[ok],
        sw_l[ok],
        sw_s[ok],
        mm_l[ok],
        mm_s[ok],
    )
    out = pd.DataFrame(
        {
            "report_kind": "DISAGG_FUT",
            "contract_key": sub["_contract_key"].to_numpy(),
            "cftc_code": sub["_cftc_code"].to_numpy(),
            "market_name": sub["_market_name"].to_numpy(),
            "obs_date": sub["obs_date"].to_numpy(),
            "release_date": sub["release_date"].to_numpy(),
            "avail_date": sub["avail_date"].to_numpy(),
            "obs_ts_ns": sub["obs_ts_ns"].to_numpy(dtype=np.int64),
            "release_ts_ns": sub["release_ts_ns"].to_numpy(dtype=np.int64),
            "avail_ts_ns": sub["avail_ts_ns"].to_numpy(dtype=np.int64),
            "open_interest": oi,
            "prod_merc_long": pm_l,
            "prod_merc_short": pm_s,
            "swap_long": np.where(np.isfinite(sw_l), sw_l, 0.0),
            "swap_short": np.where(np.isfinite(sw_s), sw_s, 0.0),
            "m_money_long": mm_l,
            "m_money_short": mm_s,
            "net_mmoney_pct_oi": _safe_ratio_fp64(mm_l - mm_s, oi),
            "net_prod_merc_pct_oi": _safe_ratio_fp64(pm_l - pm_s, oi),
            "vintage_provenance": "TRUE_PIT_CFTC_DISAGG_FRI_1530_ET",
            "_prio": sub["_prio"].to_numpy(dtype=np.int64),
        }
    )
    if not deduplicate:
        return out
    out = _deduplicate_cftc_by_oi_and_priority(out).drop(columns=["_prio", "_archive_idx"])
    return _add_causal_cot_zscores(out, ("net_mmoney_pct_oi", "net_prod_merc_pct_oi"))


# ---------------------------------------------------------------------------
# Pack 3: Ken French Data Library Daily Factor Parser (1926 -> 2023+)
# ---------------------------------------------------------------------------

_KF_COL_RENAMES: Mapping[str, str] = {
    "MKT-RF": "mkt_rf",
    "SMB": "smb",
    "HML": "hml",
    "RMW": "rmw",
    "CMA": "cma",
    "RF": "rf",
    "MOM": "mom",
    "ST_REV": "st_rev",
    "LT_REV": "lt_rev",
}


def parse_ken_french_daily_zip(zip_bytes: bytes, dataset_key: str) -> pd.DataFrame:
    """Parse Ken French daily factor ZIP (% -> decimal FP64, -99.99/-999 -> NaN, T+1 open)."""
    _, raw_bytes = _safe_read_single_zip_member(zip_bytes)
    lines = raw_bytes.decode("utf-8", "replace").splitlines()

    header_idx: int | None = None
    col_names: list[str] = []
    date_re = re.compile(r"^\s*\d{8}\s*,")
    for idx, ln in enumerate(lines):
        if date_re.match(ln):
            if idx > 0:
                hdr_line = lines[idx - 1].strip()
                parts = [p.strip().upper() for p in hdr_line.split(",")]
                col_names = [
                    _KF_COL_RENAMES.get(p, re.sub(r"[^a-z0-9]+", "_", p.lower()).strip("_"))
                    for p in parts[1:]
                ]
            header_idx = idx
            break
    if header_idx is None or not col_names:
        raise ValueError(f"Could not locate daily YYYYMMDD table in Ken French {dataset_key!r}")

    obs_dates: list[str] = []
    numeric_rows: list[list[float]] = []
    for ln in lines[header_idx:]:
        if not date_re.match(ln):
            break  # Stop cleanly before annual table or copyright footer!
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 1 + len(col_names):
            continue
        ymd = parts[0]
        obs_dates.append(f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}")
        row_vals: list[float] = []
        for tok in parts[1 : 1 + len(col_names)]:
            try:
                v = float(tok)
            except ValueError:
                row_vals.append(float("nan"))
                continue
            if not math.isfinite(v) or v <= -99.0:
                row_vals.append(float("nan"))
            else:
                row_vals.append(v / 100.0)
        numeric_rows.append(row_vals)

    if not obs_dates:
        return pd.DataFrame()

    obs_ts_list: list[int] = []
    av_dates: list[str] = []
    av_ts_list: list[int] = []
    for od_iso in obs_dates:
        od = dt.date.fromisoformat(od_iso)
        obs_ts_list.append(et_clock_to_utc_ns(od, 16, 0, 0))
        av_d = next_us_trading_session(od)
        av_dates.append(av_d.isoformat())
        av_ts_list.append(us_session_open_ns(av_d))

    data: dict[str, Any] = {
        "obs_date": obs_dates,
        "avail_date": av_dates,
        "obs_ts_ns": np.asarray(obs_ts_list, dtype=np.int64),
        "avail_ts_ns": np.asarray(av_ts_list, dtype=np.int64),
        "market_id": np.full(len(obs_dates), int(MarketId.US_EQ), dtype=np.int64),
        "vintage_provenance": "OBSERVED_EXTERNAL_BENCHMARK",
    }
    arr = np.asarray(numeric_rows, dtype=np.float64)
    for j, cname in enumerate(col_names):
        data[cname] = arr[:, j]
    return (
        pd.DataFrame(data)
        .drop_duplicates(subset=["obs_date"], keep="last")
        .sort_values("obs_date")
        .reset_index(drop=True)
    )


def merge_ken_french_daily_tables(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Outer-merge all 5 Ken French daily factor tables onto one deduplicated US_EQ panel."""
    valid_keys = [k for k, df in tables.items() if df is not None and len(df) > 0]
    if not valid_keys:
        return pd.DataFrame()
    all_dates = sorted({d for k in valid_keys for d in tables[k]["obs_date"].tolist()})
    base = pd.DataFrame({"obs_date": all_dates})

    obs_ts_list: list[int] = []
    av_dates: list[str] = []
    av_ts_list: list[int] = []
    for od_iso in all_dates:
        od = dt.date.fromisoformat(od_iso)
        obs_ts_list.append(et_clock_to_utc_ns(od, 16, 0, 0))
        av_d = next_us_trading_session(od)
        av_dates.append(av_d.isoformat())
        av_ts_list.append(us_session_open_ns(av_d))
    base["avail_date"] = av_dates
    base["obs_ts_ns"] = np.asarray(obs_ts_list, dtype=np.int64)
    base["avail_ts_ns"] = np.asarray(av_ts_list, dtype=np.int64)
    base["market_id"] = np.full(len(all_dates), int(MarketId.US_EQ), dtype=np.int64)
    base["vintage_provenance"] = "OBSERVED_EXTERNAL_BENCHMARK"

    # Prefer 3-Factor (1926+) for Mkt-RF/SMB/HML/RF; add RMW/CMA (1963+) + Mom/ST_Rev/LT_Rev!
    col_sources: list[tuple[str, Sequence[str]]] = [
        ("ff3_daily", ("mkt_rf", "smb", "hml", "rf")),
        ("ff5_daily", ("rmw", "cma")),
        ("mom_daily", ("mom",)),
        ("st_rev_daily", ("st_rev",)),
        ("lt_rev_daily", ("lt_rev",)),
    ]
    for src_key, cols in col_sources:
        df_s = tables.get(src_key)
        if df_s is None or len(df_s) == 0:
            for c in cols:
                base[c] = np.nan
            continue
        use_cols = ["obs_date", *[c for c in cols if c in df_s.columns]]
        merged = base[["obs_date"]].merge(df_s[use_cols], on="obs_date", how="left")
        for c in cols:
            base[c] = (
                merged[c].to_numpy(dtype=np.float64)
                if c in merged.columns
                else np.full(len(base), np.nan, dtype=np.float64)
            )
    return base.sort_values("obs_date").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Pack 4: Binance Vision UM Perpetual Funding (.CHECKSUM Verified!)
# ---------------------------------------------------------------------------


def parse_binance_checksum(checksum_bytes: bytes) -> str:
    txt = checksum_bytes.decode("utf-8", "replace").strip()
    parts = txt.split()
    if not parts or not re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
        raise ValueError(f"Malformed Binance .CHECKSUM payload: {txt[:80]!r}")
    return parts[0].lower()


def verify_binance_zip_checksum(zip_bytes: bytes, checksum_bytes: bytes, label: str = "") -> str:
    """Fail-closed SHA-256 verification of Binance Vision ZIP against its ``.CHECKSUM``."""
    expected = parse_binance_checksum(checksum_bytes)
    actual = sha256_bytes(zip_bytes)
    if actual != expected:
        raise ChecksumMismatchError(
            f"Binance Vision checksum mismatch for {label}: expected {expected}, got {actual}"
        )
    return actual


def parse_binance_funding_zip(zip_bytes: bytes, symbol: str) -> pd.DataFrame:
    """Parse verified Binance Vision UM monthly fundingRate ZIP (exact int64 settlement ns)."""
    _, raw_bytes = _safe_read_single_zip_member(zip_bytes)
    text = raw_bytes.decode("utf-8", "replace").strip()
    if not text or "\n" not in text:
        return pd.DataFrame()
    df = pd.read_csv(io.StringIO(text))
    df.columns = [str(c).strip().lower() for c in df.columns]
    ct_col = "calc_time" if "calc_time" in df.columns else df.columns[0]
    fr_col = "last_funding_rate" if "last_funding_rate" in df.columns else df.columns[-1]
    ih_col = "funding_interval_hours" if "funding_interval_hours" in df.columns else None

    ct_s = pd.to_numeric(df[ct_col], errors="coerce")
    fr_s = pd.to_numeric(df[fr_col], errors="coerce")
    ok = ct_s.notna() & np.isfinite(ct_s) & fr_s.notna() & np.isfinite(fr_s)
    if not bool(ok.any()):
        return pd.DataFrame()

    ct_ms = ct_s.loc[ok].to_numpy(dtype=np.int64)
    ts_ns = (ct_ms * 1_000_000).astype(np.int64)
    fr = fr_s.loc[ok].to_numpy(dtype=np.float64)
    if ih_col is not None:
        ih_vals = (
            pd.to_numeric(df.loc[ok, ih_col], errors="coerce").fillna(8).to_numpy(dtype=np.int64)
        )
        ih_vals = np.where(ih_vals > 0, ih_vals, 8).astype(np.int64)
    else:
        ih_vals = np.full(len(ts_ns), 8, dtype=np.int64)

    ih_fp64 = ih_vals.astype(np.float64)
    fr_8h_equiv = fr * (8.0 / ih_fp64)
    ann_carry = fr * (24.0 / ih_fp64) * 365.0

    dates_iso = [_utc_ns_to_iso_date(int(ts)) for ts in ts_ns]
    fm8 = int(MarketId.CRYPTO_24X7) * 16 + int(InstrumentType.CRYPTO_PERP)
    return (
        pd.DataFrame(
            {
                "symbol": symbol.strip().upper(),
                "market_id": np.full(len(ts_ns), int(MarketId.CRYPTO_24X7), dtype=np.int64),
                "instrument_type": np.full(
                    len(ts_ns), int(InstrumentType.CRYPTO_PERP), dtype=np.int64
                ),
                "fm8_partition_id": np.full(len(ts_ns), fm8, dtype=np.int64),
                "obs_date": dates_iso,
                "avail_date": dates_iso,
                "obs_ts_ns": ts_ns,
                "avail_ts_ns": ts_ns,
                "funding_rate": fr,
                "funding_interval_hours": ih_vals,
                "funding_rate_8h_equiv": fr_8h_equiv,
                "annualized_carry": ann_carry,
                "vintage_provenance": "TRUE_PIT_EXCHANGE_ARCHIVE_CHECKSUM_VERIFIED",
            }
        )
        .drop_duplicates(subset=["symbol", "avail_ts_ns"], keep="last")
        .sort_values(["symbol", "avail_ts_ns"], kind="mergesort")
        .reset_index(drop=True)
    )


def build_binance_funding_market_aggregate(sym_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate 8h-boundary UM perp funding normalized to 8h-equivalent rate at ``max(avail)``.

    Filters strictly to settlements within 10 minutes of canonical 00:00/08:00/16:00 UTC 8h
    boundaries (so 2h/4h stress intervals like Nov 2022 FTX ``SOLUSDT`` never delay the market
    aggregate by +6h!) and normalizes rates by ``8.0 / funding_interval_hours`` before computing
    cross-sectional dispersion and annualized carry.
    """
    if len(sym_df) == 0:
        return pd.DataFrame()
    work = sym_df.copy()
    av_arr = work["avail_ts_ns"].to_numpy(dtype=np.int64)
    bucket_arr = (av_arr // _NS_PER_8H) * _NS_PER_8H
    work["bucket_ts_ns"] = bucket_arr
    # Keep strictly 8h-boundary settlements (<= 10m past 00:00/08:00/16:00 UTC)
    boundary_tol_ns = 10 * 60 * _NS_PER_SECOND
    work = work.loc[(av_arr - bucket_arr) <= boundary_tol_ns].copy()
    if len(work) == 0:
        return pd.DataFrame()
    if "funding_rate_8h_equiv" not in work.columns:
        fr_w = work["funding_rate"].to_numpy(dtype=np.float64)
        if "funding_interval_hours" in work.columns:
            ih_w = work["funding_interval_hours"].to_numpy(dtype=np.float64)
            ih_w = np.where(np.isfinite(ih_w) & (ih_w > 0.0), ih_w, 8.0)
        else:
            ih_w = np.full(len(work), 8.0, dtype=np.float64)
        work["funding_rate_8h_equiv"] = fr_w * (8.0 / ih_w)

    fm8 = int(MarketId.CRYPTO_24X7) * 16 + int(InstrumentType.CRYPTO_PERP)

    rows: list[dict[str, Any]] = []
    for b_ts, grp in work.groupby("bucket_ts_ns", sort=True):
        # Take each symbol's earliest settlement anchored at the 8h boundary (never +6h later!)
        g = grp.sort_values(["symbol", "avail_ts_ns"], kind="mergesort").drop_duplicates(
            subset=["symbol"], keep="first"
        )
        rates = g["funding_rate_8h_equiv"].to_numpy(dtype=np.float64)
        cnt = int(rates.size)
        if cnt == 0:
            continue
        max_av = int(g["avail_ts_ns"].max())
        min_obs = int(g["obs_ts_ns"].min())
        mean_r = float(neumaier_sum_fp64(rates)) / float(cnt)
        diff = rates - mean_r
        std_r = math.sqrt(max(float(neumaier_sum_fp64(diff * diff)) / float(cnt), 0.0))
        d_iso = _utc_ns_to_iso_date(max_av)
        rows.append(
            {
                "bucket_ts_ns": int(b_ts),
                "obs_date": d_iso,
                "avail_date": d_iso,
                "obs_ts_ns": min_obs,
                "avail_ts_ns": max_av,  # STRICTLY >= every constituent's avail_ts_ns!
                "market_id": int(MarketId.CRYPTO_24X7),
                "instrument_type": int(InstrumentType.CRYPTO_PERP),
                "fm8_partition_id": fm8,
                "n_active_perps": cnt,
                "mean_funding_rate": mean_r,
                "median_funding_rate": float(np.median(rates)),
                "std_funding_rate": std_r,
                "min_funding_rate": float(np.min(rates)),
                "max_funding_rate": float(np.max(rates)),
                "max_abs_funding_rate": float(np.max(np.abs(rates))),
                "pct_positive_funding": float(np.sum(rates > 0.0)) / float(cnt),
                "annualized_carry_mean": mean_r * 3.0 * 365.0,
                "vintage_provenance": "TRUE_PIT_EXCHANGE_ARCHIVE_CHECKSUM_VERIFIED",
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("avail_ts_ns", kind="mergesort").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Pack 5: FINRA RegSHO Daily Short Sale Volume (STRICT T+1 US Session Open!)
# ---------------------------------------------------------------------------


def parse_finra_cnms_txt(txt_bytes: bytes) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse FINRA CNMS daily short-volume file -> ``(symbol_daily_df, market_breadth_df)``.

    Enforces:
    - Exact ``(obs_date, symbol)`` deduplication summing exact ``int64`` volumes.
    - STRICT PIT LAW: ``avail_ts_ns`` is ALWAYS strictly ``next_us_trading_session(obs_date)`` open
      (``T+1`` 09:30 ET -> UTC ns) — NEVER same-day!
    """
    text = txt_bytes.decode("utf-8", "replace")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and "|" in ln]
    if len(lines) < 2:
        return pd.DataFrame(), pd.DataFrame()
    # keep_default_na=False is mandatory so real Nasdaq ticker "NA" (Nano Labs) & "NULL" are kept!
    df = pd.read_csv(io.StringIO("\n".join(lines)), sep="|", dtype=str, keep_default_na=False)
    df.columns = [str(c).strip() for c in df.columns]
    req = {"Date", "Symbol", "ShortVolume", "ShortExemptVolume", "TotalVolume"}
    if not req.issubset(df.columns):
        return pd.DataFrame(), pd.DataFrame()

    d_str = df["Date"].astype(str).str.strip()
    ok_d = d_str.str.fullmatch(r"\d{8}")
    df = df.loc[ok_d].copy()
    if len(df) == 0:
        return pd.DataFrame(), pd.DataFrame()

    sv = pd.to_numeric(df["ShortVolume"], errors="coerce").to_numpy(dtype=np.float64)
    sev = pd.to_numeric(df["ShortExemptVolume"], errors="coerce").to_numpy(dtype=np.float64)
    tv = pd.to_numeric(df["TotalVolume"], errors="coerce").to_numpy(dtype=np.float64)
    ok_v = (
        np.isfinite(sv)
        & np.isfinite(sev)
        & np.isfinite(tv)
        & (tv > 0.0)
        & (sv >= 0.0)
        & (sev >= 0.0)
        & (sv <= tv)
        & (sev <= sv)
    )
    if not bool(np.any(ok_v)):
        return pd.DataFrame(), pd.DataFrame()

    df = df.loc[ok_v].copy()
    d_clean = df["Date"].astype(str).str.strip()
    df["obs_date"] = (
        d_clean.str.slice(0, 4) + "-" + d_clean.str.slice(4, 6) + "-" + d_clean.str.slice(6, 8)
    )
    df["symbol"] = df["Symbol"].astype(str).str.strip().str.upper()
    df = df.loc[df["symbol"].str.len() > 0].copy()
    if len(df) == 0:
        return pd.DataFrame(), pd.DataFrame()

    df["short_vol"] = np.rint(pd.to_numeric(df["ShortVolume"]).to_numpy(dtype=np.float64)).astype(
        np.int64
    )
    df["short_exempt_vol"] = np.rint(
        pd.to_numeric(df["ShortExemptVolume"]).to_numpy(dtype=np.float64)
    ).astype(np.int64)
    df["total_vol"] = np.rint(pd.to_numeric(df["TotalVolume"]).to_numpy(dtype=np.float64)).astype(
        np.int64
    )

    # Exact (obs_date, symbol) aggregation summing int64 volumes!
    grouped = df.groupby(["obs_date", "symbol"], sort=True, as_index=False)[
        ["short_vol", "short_exempt_vol", "total_vol"]
    ].sum()
    grouped = grouped.loc[grouped["total_vol"] > 0].reset_index(drop=True)
    if len(grouped) == 0:
        return pd.DataFrame(), pd.DataFrame()

    # Exact T+1 XNYS open clocks per unique obs_date
    clock_map: dict[str, tuple[str, int, int]] = {}
    for od_iso in grouped["obs_date"].unique().tolist():
        od = dt.date.fromisoformat(od_iso)
        obs_ns = et_clock_to_utc_ns(od, 16, 0, 0)
        av_d = next_us_trading_session(od)
        av_ns = us_session_open_ns(av_d)
        clock_map[od_iso] = (av_d.isoformat(), obs_ns, av_ns)

    av_dates = [clock_map[d][0] for d in grouped["obs_date"].tolist()]
    obs_ts = np.asarray([clock_map[d][1] for d in grouped["obs_date"].tolist()], dtype=np.int64)
    av_ts = np.asarray([clock_map[d][2] for d in grouped["obs_date"].tolist()], dtype=np.int64)

    sv_i = grouped["short_vol"].to_numpy(dtype=np.int64)
    sev_i = grouped["short_exempt_vol"].to_numpy(dtype=np.int64)
    tv_i = grouped["total_vol"].to_numpy(dtype=np.int64)
    sr_f = sv_i.astype(np.float64) / tv_i.astype(np.float64)

    sym_df = pd.DataFrame(
        {
            "symbol": grouped["symbol"].to_numpy(),
            "obs_date": grouped["obs_date"].to_numpy(),
            "avail_date": av_dates,
            "obs_ts_ns": obs_ts,
            "avail_ts_ns": av_ts,
            "short_vol": sv_i,
            "short_exempt_vol": sev_i,
            "total_vol": tv_i,
            "short_ratio": sr_f,
        }
    )

    mkt_rows: list[dict[str, Any]] = []
    for od_iso, g in sym_df.groupby("obs_date", sort=True):
        av_d_iso, obs_ns, av_ns = clock_map[od_iso]
        g_sv = g["short_vol"].to_numpy(dtype=np.int64)
        g_sev = g["short_exempt_vol"].to_numpy(dtype=np.int64)
        g_tv = g["total_vol"].to_numpy(dtype=np.int64)
        g_sr = g["short_ratio"].to_numpy(dtype=np.float64)
        tot_sv = int(np.sum(g_sv))
        tot_sev = int(np.sum(g_sev))
        tot_tv = int(np.sum(g_tv))
        n_tick = int(g_sr.size)
        mkt_rows.append(
            {
                "obs_date": od_iso,
                "avail_date": av_d_iso,
                "obs_ts_ns": obs_ns,
                "avail_ts_ns": av_ns,
                "market_id": int(MarketId.US_EQ),
                "short_ratio_vw": float(tot_sv) / float(tot_tv),
                "short_ratio_ew": float(neumaier_sum_fp64(g_sr)) / float(n_tick),
                "exempt_ratio": float(tot_sev) / float(tot_tv),
                "n_tickers": n_tick,
                "pct_tickers_short_gt_50": float(np.sum(g_sr > 0.5)) / float(n_tick),
                "total_short_vol": tot_sv,
                "total_exempt_vol": tot_sev,
                "total_vol": tot_tv,
                "vintage_provenance": "TRUE_PIT_FINRA_REGSHO_T_PLUS_1_OPEN",
            }
        )
    mkt_df = pd.DataFrame(mkt_rows).sort_values("obs_date").reset_index(drop=True)
    return sym_df, mkt_df


# ---------------------------------------------------------------------------
# Live Harvester Runners (Packs 1..5, Mode A Sealed + Isolated Mode B)
# ---------------------------------------------------------------------------


def _persist_pack_split(
    df: pd.DataFrame,
    *,
    mode_a_root: Path | None,
    mode_b_root: Path | None,
    rel_path: str,
    pack: str,
    series_id: str,
    url: str,
    notes: str = "",
    extra: dict[str, Any] | None = None,
    notes_mode_a: str | None = None,
    extra_mode_a: dict[str, Any] | None = None,
    dictionary_cols: Sequence[str] | None = None,
) -> HarvestReceipt:
    df_a, df_b = split_high_density_mode_a_mode_b(df)
    rec = HarvestReceipt(
        pack=pack,
        series_id=series_id,
        status="ok",
        url=url,
        rows_mode_a=int(len(df_a)) if mode_a_root is not None else 0,
        rows_mode_b=int(len(df_b)) if mode_b_root is not None else 0,
        notes=notes,
        extra=dict(extra or {}),
        notes_mode_a=notes_mode_a,
        extra_mode_a=dict(extra_mode_a) if extra_mode_a is not None else None,
    )
    if mode_a_root is not None and len(df_a) > 0:
        p_a = mode_a_root / rel_path
        sha_a, sz_a = write_parquet_zstd_atomic(df_a, p_a, dictionary_cols=dictionary_cols)
        rec.mode_a_rel_path = rel_path
        rec.mode_a_sha256 = sha_a
        rec.mode_a_bytes = sz_a
        if "obs_date" in df_a.columns:
            rec.mode_a_first_date = str(df_a["obs_date"].min())[:10]
            rec.mode_a_last_date = str(df_a["obs_date"].max())[:10]
    if mode_b_root is not None and len(df_b) > 0:
        p_b = mode_b_root / rel_path
        sha_b, sz_b = write_parquet_zstd_atomic(df_b, p_b, dictionary_cols=dictionary_cols)
        rec.mode_b_rel_path = rel_path
        rec.mode_b_sha256 = sha_b
        rec.mode_b_bytes = sz_b
        if "obs_date" in df_b.columns:
            rec.mode_b_first_date = str(df_b["obs_date"].min())[:10]
            rec.mode_b_last_date = str(df_b["obs_date"].max())[:10]
    return rec


def harvest_fred_pack1(
    mode_a_root: Path | None,
    mode_b_root: Path | None = None,
    *,
    series_ids: Sequence[str] = PACK1_FRED_SERIES,
    rate_limiter: HostRateLimiter | None = None,
    fetch_fn: FetchFn | None = None,
    max_workers: int = 4,
) -> list[HarvestReceipt]:
    """Live-harvest Pack 1 FRED series + Fed Net Liquidity + FX/stress bridge."""
    rl = rate_limiter or HostRateLimiter(0.12)
    frames: dict[str, pd.DataFrame] = {}
    receipts: list[HarvestReceipt] = []

    def _one(sid: str) -> tuple[str, pd.DataFrame | None, HarvestReceipt]:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        code, body, err = (
            fetch_fn(url)
            if fetch_fn is not None
            else curl_fetch_https_ipv4(url, rate_limiter=rl, use_research_ua=False)
        )
        if code != 200 or not body:
            st = "blocked_by_challenge" if err == "blocked_by_challenge" else "unavailable"
            return (
                sid,
                None,
                HarvestReceipt(
                    pack="pack1_fred",
                    series_id=sid,
                    status=st,
                    url=url,
                    notes=f"FRED fetch failed (http={code}, err={err})",
                ),
            )
        df = parse_fred_pack1_csv(body, sid)
        if len(df) == 0:
            return (
                sid,
                None,
                HarvestReceipt(
                    pack="pack1_fred",
                    series_id=sid,
                    status="error",
                    url=url,
                    notes="parsed 0 valid rows",
                ),
            )
        note = ""
        if sid == "BAMLH0A3HYC":
            note = (
                "ICE BofA FRED public window exposes rolling ~3-year history (honestly documented)"
            )
        elif sid == "TEDRATE":
            note = (
                "Discontinued 2022-01-21 (LIBOR cessation); "
                "complete pre-cessation history preserved"
            )
        rec = _persist_pack_split(
            df,
            mode_a_root=mode_a_root,
            mode_b_root=mode_b_root,
            rel_path=f"pack1_fred/fred_{sid}.parquet",
            pack="pack1_fred",
            series_id=sid,
            url=url,
            notes=note,
            extra={"raw_csv_sha256": sha256_bytes(body)},
        )
        return sid, df, rec

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as ex:
        futs = [ex.submit(_one, sid) for sid in series_ids]
        for fut in as_completed(futs):
            sid, df, rec = fut.result()
            if df is not None:
                frames[sid] = df
            receipts.append(rec)

    # Derived composites computed strictly from Mode A frames for Mode A and full frames for Mode B!
    fed_liq_full = pd.DataFrame()
    if {"WALCL", "WTREGEN", "RRPONTSYD"}.issubset(frames):
        fed_liq_full = build_fed_net_liquidity_composite(
            frames["WALCL"], frames["WTREGEN"], frames["RRPONTSYD"]
        )
        if len(fed_liq_full) > 0:
            receipts.append(
                _persist_pack_split(
                    fed_liq_full,
                    mode_a_root=mode_a_root,
                    mode_b_root=mode_b_root,
                    rel_path="pack1_fred/fed_net_liquidity.parquet",
                    pack="pack1_fred",
                    series_id="FED_NET_LIQUIDITY",
                    url=(
                        "https://fred.stlouisfed.org/graph/fredgraph.csv?id=WALCL,WTREGEN,RRPONTSYD"
                    ),
                    notes=(
                        "Exact USD WALCL*1e6 - WTREGEN*1e6 - RRPONTSYD*1e9 "
                        "aligned strictly on max(avail_ts_ns)"
                    ),
                )
            )

    bridge_full = build_cross_market_fx_stress_bridge(
        frames, fed_liq_full if len(fed_liq_full) > 0 else None
    )
    if len(bridge_full) > 0:
        receipts.append(
            _persist_pack_split(
                bridge_full,
                mode_a_root=mode_a_root,
                mode_b_root=mode_b_root,
                rel_path="pack1_fred/cross_market_fx_stress_bridge.parquet",
                pack="pack1_fred",
                series_id="CROSS_MARKET_FX_STRESS_BRIDGE",
                url="https://fred.stlouisfed.org/graph/fredgraph.csv",
                notes="Strictly causal Pack 1 macro/liquidity/FX/commodity/stress UTC bridge",
            )
        )
    receipts.sort(key=lambda r: r.series_id)
    return receipts


def harvest_cftc_cot_pack2(
    mode_a_root: Path | None,
    mode_b_root: Path | None = None,
    *,
    include_mode_b_years: tuple[int, ...] = (2024, 2025, 2026),
    rate_limiter: HostRateLimiter | None = None,
    fetch_fn: FetchFn | None = None,
    max_workers: int = 3,
) -> list[HarvestReceipt]:
    """Live-harvest Pack 2 CFTC COT historical ZIPs (Legacy 1986+, TFF 2006+, Disagg 2006+)."""
    rl = rate_limiter or HostRateLimiter(0.25)
    mode_b_yrs = include_mode_b_years if mode_b_root is not None else ()

    legacy_urls = [
        "https://www.cftc.gov/files/dea/history/deacot1986_2016.zip",
        *[f"https://www.cftc.gov/files/dea/history/deacot{yr}.zip" for yr in range(2017, 2024)],
        *[f"https://www.cftc.gov/files/dea/history/deacot{yr}.zip" for yr in mode_b_yrs],
    ]
    tff_urls = [
        "https://www.cftc.gov/files/dea/history/fin_fut_txt_2006_2016.zip",
        *[
            f"https://www.cftc.gov/files/dea/history/fut_fin_txt_{yr}.zip"
            for yr in range(2017, 2024)
        ],
        *[f"https://www.cftc.gov/files/dea/history/fut_fin_txt_{yr}.zip" for yr in mode_b_yrs],
    ]
    disagg_urls = [
        "https://www.cftc.gov/files/dea/history/fut_disagg_txt_hist_2006_2016.zip",
        *[
            f"https://www.cftc.gov/files/dea/history/fut_disagg_txt_{yr}.zip"
            for yr in range(2017, 2024)
        ],
        *[f"https://www.cftc.gov/files/dea/history/fut_disagg_txt_{yr}.zip" for yr in mode_b_yrs],
    ]

    def _run_family(
        series_id: str,
        rel_path: str,
        urls: list[str],
        n_mode_a_urls: int,
        parser: Callable[..., pd.DataFrame],
        ratio_cols: tuple[str, ...],
    ) -> HarvestReceipt:
        frames_by_idx: dict[int, pd.DataFrame] = {}
        ok_indices: list[int] = []
        failed: list[dict[str, Any]] = []
        failed_a: list[dict[str, Any]] = []
        raw_shas: dict[str, str] = {}
        raw_shas_a: dict[str, str] = {}

        def _fetch_one(idx: int, u: str) -> tuple[int, str, int, bytes, str]:
            if fetch_fn is not None:
                c, b, e = fetch_fn(u)
            else:
                c, b, e = curl_fetch_https_ipv4(
                    u, timeout=60, rate_limiter=rl, use_research_ua=True
                )
            return idx, u, c, b, e

        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as ex:
            futs = [ex.submit(_fetch_one, idx, u) for idx, u in enumerate(urls)]
            for fut in as_completed(futs):
                idx, u, code, body, err = fut.result()
                is_mode_a_url = idx < n_mode_a_urls
                if code == 200 and body[:2] == b"PK":
                    try:
                        df_part = parser(body, deduplicate=False)
                        if len(df_part) > 0:
                            df_part = df_part.copy()
                            df_part["_archive_idx"] = int(idx)
                            frames_by_idx[idx] = df_part
                            ok_indices.append(idx)
                            bname = Path(urllib.parse.urlparse(u).path).name
                            sha = sha256_bytes(body)
                            raw_shas[bname] = sha
                            if is_mode_a_url:
                                raw_shas_a[bname] = sha
                        else:
                            item = {"url": u, "http": code, "err": "0_matched_macro_rows"}
                            failed.append(item)
                            if is_mode_a_url:
                                failed_a.append(item)
                    except Exception as exc:
                        item = {"url": u, "http": code, "err": f"parse:{exc}"}
                        failed.append(item)
                        if is_mode_a_url:
                            failed_a.append(item)
                else:
                    item = {"url": u, "http": code, "err": err or f"http_{code}"}
                    failed.append(item)
                    if is_mode_a_url:
                        failed_a.append(item)

        if not frames_by_idx:
            st = (
                "blocked_by_challenge"
                if any(f.get("err") == "blocked_by_challenge" for f in failed)
                else "unavailable"
            )
            return HarvestReceipt(
                pack="pack2_cftc_cot",
                series_id=series_id,
                status=st,
                url=urls[0],
                notes=f"0/{len(urls)} CFTC archives harvested",
                extra={"failed_archives": failed},
                notes_mode_a=f"0/{n_mode_a_urls} pre-2024 CFTC archives harvested",
                extra_mode_a={"failed_archives": failed_a},
            )

        # Concatenate strictly in deterministic URL index order, stitch by highest OI + _prio
        # BEFORE computing full-history causal 156w rolling z-scores (fixes P1-7(b,c)!).
        ordered_frames = [frames_by_idx[i] for i in sorted(frames_by_idx)]
        full = _deduplicate_cftc_by_oi_and_priority(
            pd.concat(ordered_frames, ignore_index=True)
        ).drop(columns=["_prio", "_archive_idx"])
        full = _add_causal_cot_zscores(full, ratio_cols)

        ok_a_count = sum(1 for i in ok_indices if i < n_mode_a_urls)
        df_a_preview, _ = split_high_density_mode_a_mode_b(full)
        contracts_a = (
            sorted(df_a_preview["contract_key"].unique().tolist()) if len(df_a_preview) > 0 else []
        )
        raw_shas = dict(sorted(raw_shas.items()))
        raw_shas_a = dict(sorted(raw_shas_a.items()))
        rec = _persist_pack_split(
            full,
            mode_a_root=mode_a_root,
            mode_b_root=mode_b_root,
            rel_path=rel_path,
            pack="pack2_cftc_cot",
            series_id=series_id,
            url=urls[0],
            notes=(
                f"Harvested {len(ok_indices)}/{len(urls)} official CFTC archives "
                "(US Federal & XNYS DST 15:30 ET PIT; causal highest-OI contract stitch)"
            ),
            extra={
                "archives_ok": len(ok_indices),
                "archives_requested": len(urls),
                "failed_archives": failed,
                "contracts": sorted(full["contract_key"].unique().tolist()),
                "raw_zip_sha256": raw_shas,
            },
            notes_mode_a=(
                f"Harvested {ok_a_count}/{n_mode_a_urls} official pre-2024 CFTC archives "
                "(US Federal & XNYS DST 15:30 ET PIT; causal highest-OI contract stitch)"
            ),
            extra_mode_a={
                "archives_ok": ok_a_count,
                "archives_requested": n_mode_a_urls,
                "failed_archives": failed_a,
                "contracts": contracts_a,
                "raw_zip_sha256": raw_shas_a,
            },
            dictionary_cols=("report_kind", "contract_key", "cftc_code", "market_name"),
        )
        if failed and any(str(f.get("url", "")).find("2026") < 0 for f in failed):
            rec.status = "partial"
        return rec

    n_pre2024_urls = 1 + (2024 - 2017)
    return [
        _run_family(
            "CFTC_COT_LEGACY",
            "pack2_cftc_cot/cftc_cot_legacy_macro.parquet",
            legacy_urls,
            n_pre2024_urls,
            parse_cftc_legacy_zip,
            ("net_spec_pct_oi", "net_comm_pct_oi"),
        ),
        _run_family(
            "CFTC_COT_TFF",
            "pack2_cftc_cot/cftc_cot_tff_macro.parquet",
            tff_urls,
            n_pre2024_urls,
            parse_cftc_tff_zip,
            ("net_lev_pct_oi", "net_asset_mgr_pct_oi"),
        ),
        _run_family(
            "CFTC_COT_DISAGG",
            "pack2_cftc_cot/cftc_cot_disagg_macro.parquet",
            disagg_urls,
            n_pre2024_urls,
            parse_cftc_disagg_zip,
            ("net_mmoney_pct_oi", "net_prod_merc_pct_oi"),
        ),
    ]


def harvest_ken_french_pack3(
    mode_a_root: Path | None,
    mode_b_root: Path | None = None,
    *,
    rate_limiter: HostRateLimiter | None = None,
    fetch_fn: FetchFn | None = None,
) -> list[HarvestReceipt]:
    """Live-harvest Pack 3 Ken French 5 daily factor ZIPs into unified US_EQ benchmark Parquet."""
    rl = rate_limiter or HostRateLimiter(0.15)
    tables: dict[str, pd.DataFrame] = {}
    raw_shas: dict[str, str] = {}
    failed: list[dict[str, Any]] = []
    receipts: list[HarvestReceipt] = []

    for key, fname in PACK3_KEN_FRENCH_FILES.items():
        url = f"https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{fname}"
        code, body, err = (
            fetch_fn(url)
            if fetch_fn is not None
            else curl_fetch_https_ipv4(url, rate_limiter=rl, use_research_ua=False)
        )
        if code != 200 or not body:
            st = "blocked_by_challenge" if err == "blocked_by_challenge" else "unavailable"
            failed.append({"key": key, "url": url, "http": code, "err": err})
            receipts.append(
                HarvestReceipt(
                    pack="pack3_ken_french",
                    series_id=f"KF_{key.upper()}",
                    status=st,
                    url=url,
                    notes=f"Ken French fetch failed (http={code}, err={err})",
                )
            )
            continue
        df = parse_ken_french_daily_zip(body, key)
        tables[key] = df
        raw_shas[fname] = sha256_bytes(body)
        receipts.append(
            _persist_pack_split(
                df,
                mode_a_root=mode_a_root,
                mode_b_root=mode_b_root,
                rel_path=f"pack3_ken_french/kf_{key}.parquet",
                pack="pack3_ken_french",
                series_id=f"KF_{key.upper()}",
                url=url,
                notes="OBSERVED_EXTERNAL_BENCHMARK (US_EQ, T+1 XNYS open, decimal FP64)",
                extra={"raw_zip_sha256": raw_shas[fname]},
            )
        )

    merged = merge_ken_french_daily_tables(tables)
    if len(merged) > 0:
        rec_m = _persist_pack_split(
            merged,
            mode_a_root=mode_a_root,
            mode_b_root=mode_b_root,
            rel_path="pack3_ken_french/ken_french_daily_factors.parquet",
            pack="pack3_ken_french",
            series_id="KF_DAILY_FACTORS_MERGED",
            url="https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/",
            notes=(
                "Unified 1926+ US equity factor benchmarks "
                "(Mkt-RF,SMB,HML,RMW,CMA,Mom,ST_Rev,LT_Rev,RF)"
            ),
            extra={"raw_zip_sha256": raw_shas, "failed": failed},
        )
        if failed:
            rec_m.status = "partial"
        receipts.append(rec_m)
    return receipts


def _iter_year_months(start_ym: str, end_ym: str) -> list[str]:
    sy, sm = int(start_ym[:4]), int(start_ym[5:7])
    ey, em = int(end_ym[:4]), int(end_ym[5:7])
    out: list[str] = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1
    return out


def harvest_binance_um_funding_pack4(
    mode_a_root: Path | None,
    mode_b_root: Path | None = None,
    *,
    symbols: Sequence[str] = PACK4_BINANCE_UM_SYMBOLS,
    start_ym: str = "2019-09",
    mode_a_end_ym: str = "2023-12",
    mode_b_end_ym: str | None = None,
    rate_limiter: HostRateLimiter | None = None,
    fetch_fn: FetchFn | None = None,
    max_workers: int = 8,
) -> list[HarvestReceipt]:
    """Live-harvest Pack 4 full Binance Vision UM perpetual funding rates (.CHECKSUM verified!)."""
    rl = rate_limiter or HostRateLimiter(0.03)
    end_ym = mode_a_end_ym
    if mode_b_root is not None:
        if mode_b_end_ym is not None:
            end_ym = mode_b_end_ym
        else:
            today = dt.date.today()
            prev_m_last = dt.date(today.year, today.month, 1) - dt.timedelta(days=1)
            end_ym = f"{prev_m_last.year:04d}-{prev_m_last.month:02d}"

    months = _iter_year_months(start_ym, end_ym)
    tasks = [(sym, ym) for sym in symbols for ym in months]

    frames_by_key: dict[tuple[str, str], pd.DataFrame] = {}
    verified_count = 0
    verified_count_a = 0
    skipped_404 = 0
    skipped_404_a = 0
    error_list: list[str] = []
    error_list_a: list[str] = []

    def _one(sym: str, ym: str) -> tuple[str, str, str, pd.DataFrame | None, str]:
        url = (
            f"https://data.binance.vision/data/futures/um/monthly/fundingRate/"
            f"{sym}/{sym}-fundingRate-{ym}.zip"
        )
        c_z, b_z, e_z = (
            fetch_fn(url)
            if fetch_fn is not None
            else curl_fetch_https_ipv4(url, timeout=25, retries=2, rate_limiter=rl)
        )
        if c_z == 404:
            return sym, ym, "404", None, ""
        if c_z != 200 or not b_z:
            return sym, ym, "err", None, f"{sym}-{ym}:zip_http_{c_z}_{e_z}"
        c_c, b_c, e_c = (
            fetch_fn(url + ".CHECKSUM")
            if fetch_fn is not None
            else curl_fetch_https_ipv4(url + ".CHECKSUM", timeout=20, retries=2, rate_limiter=rl)
        )
        if c_c != 200 or not b_c:
            return sym, ym, "err", None, f"{sym}-{ym}:csum_http_{c_c}_{e_c}"
        # Fail-closed SHA-256 verification!
        verify_binance_zip_checksum(b_z, b_c, f"{sym}-fundingRate-{ym}")
        df_m = parse_binance_funding_zip(b_z, sym)
        return sym, ym, "ok", df_m, ""

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as ex:
        futs = [ex.submit(_one, sym, ym) for sym, ym in tasks]
        for fut in as_completed(futs):
            sym, ym, tag, df_m, msg = fut.result()
            is_a_ym = ym <= mode_a_end_ym
            if tag == "ok" and df_m is not None and len(df_m) > 0:
                frames_by_key[(sym, ym)] = df_m
                verified_count += 1
                if is_a_ym:
                    verified_count_a += 1
            elif tag == "404":
                skipped_404 += 1
                if is_a_ym:
                    skipped_404_a += 1
            elif msg:
                error_list.append(msg)
                if is_a_ym:
                    error_list_a.append(msg)

    base_url = "https://data.binance.vision/data/futures/um/monthly/fundingRate/{SYM}/"
    if not frames_by_key:
        return [
            HarvestReceipt(
                pack="pack4_binance_funding",
                series_id="BINANCE_UM_FUNDING_PER_SYMBOL",
                status="unavailable",
                url=base_url,
                notes=f"0 archives verified (404={skipped_404}, errors={len(error_list)})",
                extra={"errors": error_list[:20]},
                notes_mode_a=(
                    f"0 pre-2024 archives verified "
                    f"(404={skipped_404_a}, errors={len(error_list_a)})"
                ),
                extra_mode_a={"errors": error_list_a[:20]},
            )
        ]

    ordered_frames = [frames_by_key[k] for k in sorted(frames_by_key)]
    sym_full = (
        pd.concat(ordered_frames, ignore_index=True)
        .drop_duplicates(subset=["symbol", "avail_ts_ns"], keep="last")
        .sort_values(["symbol", "avail_ts_ns"], kind="mergesort")
        .reset_index(drop=True)
    )

    # Filter known post-delist frozen-rate zombie rows (e.g. MATICUSDT after 2024-09-04 delist)
    delist_rows_dropped = 0
    for d_sym, cutoff_iso in PACK4_KNOWN_DELIST_CUTOFF_ISO.items():
        zombie_mask = (sym_full["symbol"] == d_sym) & (sym_full["obs_date"] >= cutoff_iso)
        n_z = int(zombie_mask.sum())
        if n_z > 0:
            sym_full = sym_full.loc[~zombie_mask].reset_index(drop=True)
            delist_rows_dropped += n_z

    agg_full = build_binance_funding_market_aggregate(sym_full)
    sym_a_preview, _ = split_high_density_mode_a_mode_b(sym_full)
    agg_a_preview, _ = split_high_density_mode_a_mode_b(agg_full)
    symbols_a = sorted(sym_a_preview["symbol"].unique().tolist()) if len(sym_a_preview) > 0 else []

    rec_sym = _persist_pack_split(
        sym_full,
        mode_a_root=mode_a_root,
        mode_b_root=mode_b_root,
        rel_path="pack4_binance_funding/binance_um_funding_per_symbol.parquet",
        pack="pack4_binance_funding",
        series_id="BINANCE_UM_FUNDING_PER_SYMBOL",
        url=base_url,
        notes=(
            f"SHA-256 .CHECKSUM verified on {verified_count} monthly archives across "
            f"{sym_full['symbol'].nunique()} symbols (pre-listing 404s skipped={skipped_404}, "
            f"post-delist zombie rows filtered={delist_rows_dropped})"
        ),
        extra={
            "archives_checksum_verified": verified_count,
            "prelisting_404_skipped": skipped_404,
            "delist_zombie_rows_filtered": delist_rows_dropped,
            "errors_count": len(error_list),
            "symbols_present": sorted(sym_full["symbol"].unique().tolist()),
        },
        notes_mode_a=(
            f"SHA-256 .CHECKSUM verified on {verified_count_a} pre-2024 monthly archives across "
            f"{len(symbols_a)} symbols (pre-listing 404s skipped={skipped_404_a})"
        ),
        extra_mode_a={
            "archives_checksum_verified": verified_count_a,
            "prelisting_404_skipped": skipped_404_a,
            "errors_count": len(error_list_a),
            "symbols_present": symbols_a,
        },
        dictionary_cols=("symbol", "obs_date", "avail_date", "vintage_provenance"),
    )
    rec_agg = _persist_pack_split(
        agg_full,
        mode_a_root=mode_a_root,
        mode_b_root=mode_b_root,
        rel_path="pack4_binance_funding/binance_um_funding_market_aggregate.parquet",
        pack="pack4_binance_funding",
        series_id="BINANCE_UM_FUNDING_MARKET_AGG",
        url=base_url,
        notes=(
            "8h-boundary 8h-equivalent cross-sectional crypto perp funding heat/dispersion "
            "at exact max(avail_ts_ns)"
        ),
        extra={"n_buckets_total": int(len(agg_full))},
        notes_mode_a=(
            "Pre-2024 8h-boundary 8h-equivalent cross-sectional crypto perp funding "
            "heat/dispersion at exact max(avail_ts_ns)"
        ),
        extra_mode_a={"n_buckets_mode_a": int(len(agg_a_preview))},
    )
    if error_list:
        rec_sym.status = "partial"
    return [rec_sym, rec_agg]


def harvest_finra_regsho_pack5(
    mode_a_root: Path | None,
    mode_b_root: Path | None = None,
    *,
    start_date: dt.date = dt.date(2018, 8, 1),
    mode_a_last_obs_date: dt.date = dt.date(2023, 12, 29),
    mode_b_end_date: dt.date | None = None,
    rate_limiter: HostRateLimiter | None = None,
    fetch_fn: FetchFn | None = None,
    max_workers: int = 10,
) -> list[HarvestReceipt]:
    """Live-harvest Pack 5 multi-year FINRA RegSHO CNMS daily short volume (T+1 US open PIT!).

    Streams daily responses strictly in memory (ZERO temporary TXT files in ``/tmp``!), writing
    compact ZSTD-9 Parquets sorted by ``(symbol, obs_date)`` with dictionary encoding.
    """
    rl = rate_limiter or HostRateLimiter(0.025)
    dates_all, _ = _get_verified_xnys_dates()
    end_d = mode_a_last_obs_date
    if mode_b_root is not None:
        end_d = mode_b_end_date or min(dt.date.today() - dt.timedelta(days=1), dates_all[-1])

    target_dates = [d for d in dates_all if start_date <= d <= end_d]
    mode_a_date_set = {
        d.isoformat() for d in target_dates if next_us_trading_session(d) < dt.date(2024, 1, 1)
    }
    sym_frames_a: list[pd.DataFrame] = []
    sym_frames_b: list[pd.DataFrame] = []
    mkt_frames_a: list[pd.DataFrame] = []
    mkt_frames_b: list[pd.DataFrame] = []
    ok_days = 0
    ok_days_a = 0
    missing_days: list[str] = []
    missing_days_a: list[str] = []

    def _one_day(d: dt.date) -> tuple[str, pd.DataFrame | None, pd.DataFrame | None, str]:
        ymd = d.strftime("%Y%m%d")
        url = f"https://cdn.finra.org/equity/regsho/daily/CNMSshvol{ymd}.txt"
        code, body, err = (
            fetch_fn(url)
            if fetch_fn is not None
            else curl_fetch_https_ipv4(url, timeout=25, retries=2, rate_limiter=rl)
        )
        if code != 200 or not body:
            return d.isoformat(), None, None, err or f"http_{code}"
        s_df, m_df = parse_finra_cnms_txt(body)
        if len(s_df) == 0:
            return d.isoformat(), None, None, "empty_parse"
        return d.isoformat(), s_df, m_df, ""

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as ex:
        futs = [ex.submit(_one_day, d) for d in target_dates]
        for fut in as_completed(futs):
            d_iso, s_df, m_df, err = fut.result()
            if s_df is not None and m_df is not None:
                sa, sb = split_high_density_mode_a_mode_b(s_df)
                ma, mb = split_high_density_mode_a_mode_b(m_df)
                if mode_a_root is not None and len(sa) > 0:
                    sym_frames_a.append(sa)
                    mkt_frames_a.append(ma)
                if mode_b_root is not None and len(sb) > 0:
                    sym_frames_b.append(sb)
                    mkt_frames_b.append(mb)
                ok_days += 1
                if d_iso in mode_a_date_set:
                    ok_days_a += 1
            else:
                missing_days.append(f"{d_iso}:{err}")
                if d_iso in mode_a_date_set:
                    missing_days_a.append(f"{d_iso}:{err}")

    base_url = "https://cdn.finra.org/equity/regsho/daily/CNMSshvol{YYYYMMDD}.txt"
    missing_days.sort()
    missing_days_a.sort()
    if ok_days == 0:
        return [
            HarvestReceipt(
                pack="pack5_finra_regsho",
                series_id="FINRA_CNMS_MARKET_BREADTH",
                status="unavailable",
                url=base_url,
                notes=f"0/{len(target_dates)} FINRA CNMS daily files fetched",
                extra={"missing_sample": missing_days[:20]},
                notes_mode_a=f"0/{len(mode_a_date_set)} pre-2024 FINRA CNMS daily files fetched",
                extra_mode_a={"missing_sample": missing_days_a[:20]},
            )
        ]

    # Persist market breadth (Mode A & Mode B)
    rec_mkt = HarvestReceipt(
        pack="pack5_finra_regsho",
        series_id="FINRA_CNMS_MARKET_BREADTH",
        status="ok" if not missing_days else "partial",
        url=base_url,
        notes=(
            f"Fetched {ok_days}/{len(target_dates)} XNYS trading days "
            "(strict T+1 XNYS session open PIT clock; 0 same-day lookahead!)"
        ),
        extra={
            "days_requested": len(target_dates),
            "days_ok": ok_days,
            "days_missing": len(missing_days),
            "missing_sample": missing_days[:25],
        },
        notes_mode_a=(
            f"Fetched {ok_days_a}/{len(mode_a_date_set)} pre-2024 XNYS trading days "
            "(strict T+1 XNYS session open PIT clock; 0 same-day lookahead!)"
        ),
        extra_mode_a={
            "days_requested": len(mode_a_date_set),
            "days_ok": ok_days_a,
            "days_missing": len(missing_days_a),
            "missing_sample": missing_days_a[:25],
        },
    )
    if mode_a_root is not None and mkt_frames_a:
        m_a = (
            pd.concat(mkt_frames_a, ignore_index=True)
            .sort_values("obs_date", kind="mergesort")
            .reset_index(drop=True)
        )
        assert_high_density_mode_a_sealed(m_a)
        rel = "pack5_finra_regsho/finra_cnms_market_breadth.parquet"
        sha_a, sz_a = write_parquet_zstd_atomic(m_a, mode_a_root / rel)
        rec_mkt.rows_mode_a = int(len(m_a))
        rec_mkt.mode_a_first_date = str(m_a["obs_date"].min())[:10]
        rec_mkt.mode_a_last_date = str(m_a["obs_date"].max())[:10]
        rec_mkt.mode_a_rel_path = rel
        rec_mkt.mode_a_sha256 = sha_a
        rec_mkt.mode_a_bytes = sz_a
    if mode_b_root is not None and mkt_frames_b:
        m_b = (
            pd.concat(mkt_frames_b, ignore_index=True)
            .sort_values("obs_date", kind="mergesort")
            .reset_index(drop=True)
        )
        rel = "pack5_finra_regsho/finra_cnms_market_breadth.parquet"
        sha_b, sz_b = write_parquet_zstd_atomic(m_b, mode_b_root / rel)
        rec_mkt.rows_mode_b = int(len(m_b))
        rec_mkt.mode_b_first_date = str(m_b["obs_date"].min())[:10]
        rec_mkt.mode_b_last_date = str(m_b["obs_date"].max())[:10]
        rec_mkt.mode_b_rel_path = rel
        rec_mkt.mode_b_sha256 = sha_b
        rec_mkt.mode_b_bytes = sz_b

    # Persist compact ZSTD-9 per-symbol daily short volume (sorted by symbol, obs_date!)
    sym_cols = [
        "symbol",
        "obs_date",
        "avail_date",
        "obs_ts_ns",
        "avail_ts_ns",
        "short_vol",
        "short_exempt_vol",
        "total_vol",
        "short_ratio",
    ]
    rec_sym = HarvestReceipt(
        pack="pack5_finra_regsho",
        series_id="FINRA_CNMS_SYMBOL_DAILY",
        status="ok" if not missing_days else "partial",
        url=base_url,
        notes=(
            "Compact ZSTD-9 per-symbol daily FINRA CNMS short volume "
            "(int64 vols + FP64 ratio, T+1 open)"
        ),
        extra={"days_ok": ok_days, "days_missing": len(missing_days)},
        notes_mode_a=(
            "Compact ZSTD-9 pre-2024 per-symbol daily FINRA CNMS short volume "
            "(int64 vols + FP64 ratio, T+1 open)"
        ),
        extra_mode_a={"days_ok": ok_days_a, "days_missing": len(missing_days_a)},
    )
    if mode_a_root is not None and sym_frames_a:
        s_a = (
            pd.concat(sym_frames_a, ignore_index=True)[sym_cols]
            .sort_values(["symbol", "obs_date"], kind="mergesort")
            .reset_index(drop=True)
        )
        assert_high_density_mode_a_sealed(s_a)
        rel = "pack5_finra_regsho/finra_cnms_symbol_daily.parquet"
        sha_a, sz_a = write_parquet_zstd_atomic(
            s_a,
            mode_a_root / rel,
            compression_level=9,
            dictionary_cols=("symbol", "obs_date", "avail_date", "obs_ts_ns", "avail_ts_ns"),
        )
        rec_sym.rows_mode_a = int(len(s_a))
        rec_sym.mode_a_first_date = str(s_a["obs_date"].min())[:10]
        rec_sym.mode_a_last_date = str(s_a["obs_date"].max())[:10]
        rec_sym.mode_a_rel_path = rel
        rec_sym.mode_a_sha256 = sha_a
        rec_sym.mode_a_bytes = sz_a
        uniq_a = int(s_a["symbol"].nunique())
        rec_sym.extra["unique_symbols_mode_a"] = uniq_a
        if rec_sym.extra_mode_a is None:
            raise RuntimeError("Missing required rec_sym.extra_mode_a metadata")
        rec_sym.extra_mode_a["unique_symbols_mode_a"] = uniq_a
        del s_a
    sym_frames_a.clear()

    if mode_b_root is not None and sym_frames_b:
        s_b = (
            pd.concat(sym_frames_b, ignore_index=True)[sym_cols]
            .sort_values(["symbol", "obs_date"], kind="mergesort")
            .reset_index(drop=True)
        )
        rel = "pack5_finra_regsho/finra_cnms_symbol_daily.parquet"
        sha_b, sz_b = write_parquet_zstd_atomic(
            s_b,
            mode_b_root / rel,
            compression_level=9,
            dictionary_cols=("symbol", "obs_date", "avail_date", "obs_ts_ns", "avail_ts_ns"),
        )
        rec_sym.rows_mode_b = int(len(s_b))
        rec_sym.mode_b_first_date = str(s_b["obs_date"].min())[:10]
        rec_sym.mode_b_last_date = str(s_b["obs_date"].max())[:10]
        rec_sym.mode_b_rel_path = rel
        rec_sym.mode_b_sha256 = sha_b
        rec_sym.mode_b_bytes = sz_b
        rec_sym.extra["unique_symbols_mode_b"] = int(s_b["symbol"].nunique())
        del s_b
    sym_frames_b.clear()

    return [rec_mkt, rec_sym]


# ---------------------------------------------------------------------------
# Unified 2-Dataset Connector: HighDensitySourceBundle & Causal Alignment
# ---------------------------------------------------------------------------


@dataclass
class HighDensitySourceBundle:
    """Deduplicated in-memory bundle of all 5 V15 high-density orthogonal public data packs."""

    data_mode: DataMode
    fred_bridge: pd.DataFrame = field(default_factory=pd.DataFrame)
    fed_net_liquidity: pd.DataFrame = field(default_factory=pd.DataFrame)
    cot_legacy: pd.DataFrame = field(default_factory=pd.DataFrame)
    cot_tff: pd.DataFrame = field(default_factory=pd.DataFrame)
    cot_disagg: pd.DataFrame = field(default_factory=pd.DataFrame)
    ken_french_daily: pd.DataFrame = field(default_factory=pd.DataFrame)
    binance_funding_symbol: pd.DataFrame = field(default_factory=pd.DataFrame)
    binance_funding_aggregate: pd.DataFrame = field(default_factory=pd.DataFrame)
    finra_market_breadth: pd.DataFrame = field(default_factory=pd.DataFrame)
    finra_symbol_daily: pd.DataFrame = field(default_factory=pd.DataFrame)
    source_hashes: dict[str, str] = field(default_factory=dict)
    bundle_sha256: str = ""

    def __post_init__(self) -> None:
        self.data_mode = coerce_data_mode(self.data_mode)
        if self.data_mode == DataMode.MODE_A_PRE2024:
            for name in (
                "fred_bridge",
                "fed_net_liquidity",
                "cot_legacy",
                "cot_tff",
                "cot_disagg",
                "ken_french_daily",
                "binance_funding_symbol",
                "binance_funding_aggregate",
                "finra_market_breadth",
                "finra_symbol_daily",
            ):
                df = getattr(self, name)
                if isinstance(df, pd.DataFrame) and len(df) > 0:
                    assert_high_density_mode_a_sealed(df)
        if not self.bundle_sha256:
            h = hashlib.sha256()
            h.update(self.data_mode.name.encode("utf-8"))
            for k in sorted(self.source_hashes):
                h.update(f"{k}:{self.source_hashes[k]}".encode())
            for name in (
                "fred_bridge",
                "fed_net_liquidity",
                "cot_legacy",
                "cot_tff",
                "cot_disagg",
                "ken_french_daily",
                "binance_funding_symbol",
                "binance_funding_aggregate",
                "finra_market_breadth",
                "finra_symbol_daily",
            ):
                df = getattr(self, name)
                n_rows = len(df) if isinstance(df, pd.DataFrame) else 0
                max_av = (
                    int(df["avail_ts_ns"].max())
                    if isinstance(df, pd.DataFrame) and n_rows > 0 and "avail_ts_ns" in df.columns
                    else -1
                )
                h.update(f"|{name}:{n_rows}:{max_av}".encode())
            self.bundle_sha256 = h.hexdigest()

    @classmethod
    def load_from_root(
        cls,
        state_root: Path | str,
        *,
        data_mode: DataMode | str | int = DataMode.MODE_A_PRE2024,
        verify_hashes: bool = True,
        load_finra_symbols: bool = True,
        finra_symbols_filter: Sequence[str] | None = None,
    ) -> HighDensitySourceBundle:
        """Load bundle from disk enforcing strict Mode A physical isolation & SHA-256 hashes."""
        mode = coerce_data_mode(data_mode)
        root = Path(state_root)
        mode_a_dir = root / "modeA_pre2024"
        if not mode_a_dir.is_dir():
            raise FileNotFoundError(f"Mode A directory not found: {mode_a_dir}")

        def _load_verified_manifest(base_dir: Path, tag: str) -> dict[str, Any]:
            mf_path = base_dir / "manifest_sha256.json"
            if mf_path.is_file():
                sidecar_path = base_dir / "manifest_sha256.sha256"
                if not sidecar_path.is_file():
                    raise FileNotFoundError(
                        f"{tag} manifest SHA-256 sidecar missing (fail-closed): {sidecar_path}"
                    )
                sidecar_tokens = sidecar_path.read_text(encoding="utf-8").strip().split()
                if not sidecar_tokens:
                    raise ChecksumMismatchError(f"{tag} manifest sidecar is empty: {sidecar_path}")
                expected_mf_sha = sidecar_tokens[0].lower()
                actual_mf_sha = sha256_file(mf_path)
                if actual_mf_sha != expected_mf_sha:
                    raise ChecksumMismatchError(
                        f"{tag} manifest sidecar SHA-256 mismatch: "
                        f"expected {expected_mf_sha}, got {actual_mf_sha}"
                    )
                return dict(
                    json.loads(
                        mf_path.read_text(encoding="utf-8"),
                        parse_constant=_reject_json_nonfinite,
                    ).get("files", {})
                )

            # Standalone sealed corpus layout: verify README_SEAL-pinned consolidated manifest
            sealed_root = root.parent
            sealed_mf_name = (
                "manifest_modeA_pre2024_sha256.json"
                if tag == "modeA"
                else "manifest_modeB_2024plus_sha256.json"
            )
            sealed_mf_path = sealed_root / "manifests" / sealed_mf_name
            readme_path = sealed_root / "README_SEAL.json"
            if sealed_mf_path.is_file() and readme_path.is_file():
                readme_doc = json.loads(
                    readme_path.read_text(encoding="utf-8"),
                    parse_constant=_reject_json_nonfinite,
                )
                readme_key = "mode_a_sha256" if tag == "modeA" else "mode_b_sha256"
                expected_mf_sha = (
                    str(readme_doc.get("manifests", {}).get(readme_key, "")).strip().lower()
                )
                if len(expected_mf_sha) != 64:
                    raise ChecksumMismatchError(
                        f"{tag} README_SEAL.json missing valid {readme_key}: {readme_path}"
                    )
                actual_mf_sha = sha256_file(sealed_mf_path)
                if actual_mf_sha != expected_mf_sha:
                    raise ChecksumMismatchError(
                        f"{tag} sealed manifest SHA-256 mismatch against README_SEAL.json: "
                        f"expected {expected_mf_sha}, got {actual_mf_sha}"
                    )
                sealed_doc = json.loads(
                    sealed_mf_path.read_text(encoding="utf-8"),
                    parse_constant=_reject_json_nonfinite,
                )
                prefix = f"{root.name}/{base_dir.name}/"
                files_map: dict[str, Any] = {}
                for ent in sealed_doc.get("entries", []):
                    rel_p = str(ent.get("rel_path", ""))
                    if rel_p.startswith(prefix):
                        files_map[rel_p[len(prefix) :]] = {
                            "sha256": str(ent["sha256"]),
                            "size_bytes": int(ent["size_bytes"]),
                        }
                if not files_map:
                    raise FileNotFoundError(
                        f"{tag} sealed manifest has 0 entries for {prefix!r}: {sealed_mf_path}"
                    )
                return files_map

            raise FileNotFoundError(f"{tag} manifest missing: {mf_path}")

        manifest_a: dict[str, Any] = {}
        if verify_hashes:
            manifest_a = _load_verified_manifest(mode_a_dir, "modeA")

        mode_b_dir: Path | None = None
        manifest_b: dict[str, Any] = {}
        if mode == DataMode.MODE_B_LIVE_T0:
            cand_b = root / "modeB_2024plus"
            if cand_b.is_dir():
                mode_b_dir = cand_b
                if verify_hashes and (
                    (cand_b / "manifest_sha256.json").is_file()
                    or (root.parent / "manifests" / "manifest_modeB_2024plus_sha256.json").is_file()
                ):
                    manifest_b = _load_verified_manifest(cand_b, "modeB")

        hashes: dict[str, str] = {}

        def _read_part(
            base_dir: Path,
            rel_path: str,
            manifest_files: Mapping[str, Any],
            *,
            tag: str,
            sym_filter: Sequence[str] | None = None,
        ) -> pd.DataFrame:
            fp = base_dir / rel_path
            if not fp.is_file():
                return pd.DataFrame()
            actual = sha256_file(fp)
            if verify_hashes:
                if rel_path not in manifest_files:
                    raise ChecksumMismatchError(
                        f"Unmanifested parquet rejected fail-closed: {tag}/{rel_path}"
                    )
                expected = str(manifest_files[rel_path]["sha256"])
                if actual != expected:
                    raise ChecksumMismatchError(
                        f"SHA-256 mismatch for {tag}/{rel_path}: expected {expected}, got {actual}"
                    )
            hashes[f"{tag}/{rel_path}"] = actual
            if sym_filter is not None:
                filt_set = sorted({str(s).strip().upper() for s in sym_filter if str(s).strip()})
                if not filt_set:
                    return pd.DataFrame()
                tbl = pq.read_table(fp, filters=[("symbol", "in", filt_set)])
                return tbl.to_pandas()
            return pd.read_parquet(fp)

        def _load_rel(
            rel_path: str,
            dedup_cols: list[str],
            *,
            sym_filter: Sequence[str] | None = None,
        ) -> pd.DataFrame:
            df_a = _read_part(mode_a_dir, rel_path, manifest_a, tag="modeA", sym_filter=sym_filter)
            if mode == DataMode.MODE_A_PRE2024 or mode_b_dir is None:
                return df_a
            df_b = _read_part(mode_b_dir, rel_path, manifest_b, tag="modeB", sym_filter=sym_filter)
            if len(df_a) == 0:
                return df_b
            if len(df_b) == 0:
                return df_a
            merged = pd.concat([df_a, df_b], ignore_index=True)
            keep_cols = [c for c in dedup_cols if c in merged.columns]
            if keep_cols:
                merged = merged.drop_duplicates(subset=keep_cols, keep="last")
            sort_cols = [
                c
                for c in (
                    "avail_ts_ns",
                    "release_ts_ns",
                    "obs_ts_ns",
                    "obs_date",
                    "symbol",
                    "contract_key",
                )
                if c in merged.columns
            ]
            if sort_cols:
                merged = merged.sort_values(sort_cols, kind="mergesort")
            return merged.reset_index(drop=True)

        finra_sym_df = (
            _load_rel(
                "pack5_finra_regsho/finra_cnms_symbol_daily.parquet",
                ["symbol", "obs_date"],
                sym_filter=finra_symbols_filter,
            )
            if load_finra_symbols
            else pd.DataFrame()
        )
        return cls(
            data_mode=mode,
            fred_bridge=_load_rel(
                "pack1_fred/cross_market_fx_stress_bridge.parquet", ["avail_ts_ns"]
            ),
            fed_net_liquidity=_load_rel(
                "pack1_fred/fed_net_liquidity.parquet", ["release_ts_ns", "avail_ts_ns"]
            ),
            cot_legacy=_load_rel(
                "pack2_cftc_cot/cftc_cot_legacy_macro.parquet", ["contract_key", "obs_date"]
            ),
            cot_tff=_load_rel(
                "pack2_cftc_cot/cftc_cot_tff_macro.parquet", ["contract_key", "obs_date"]
            ),
            cot_disagg=_load_rel(
                "pack2_cftc_cot/cftc_cot_disagg_macro.parquet", ["contract_key", "obs_date"]
            ),
            ken_french_daily=_load_rel(
                "pack3_ken_french/ken_french_daily_factors.parquet", ["obs_date"]
            ),
            binance_funding_symbol=_load_rel(
                "pack4_binance_funding/binance_um_funding_per_symbol.parquet",
                ["symbol", "avail_ts_ns"],
            ),
            binance_funding_aggregate=_load_rel(
                "pack4_binance_funding/binance_um_funding_market_aggregate.parquet",
                ["avail_ts_ns"],
            ),
            finra_market_breadth=_load_rel(
                "pack5_finra_regsho/finra_cnms_market_breadth.parquet", ["obs_date"]
            ),
            finra_symbol_daily=finra_sym_df,
            source_hashes=hashes,
        )


@dataclass(frozen=True)
class HighDensityAlignedResult:
    """Zero-leakage aligned high-density features + tri-state flags + FP32 neural tensors."""

    dataset_id: UnifiedDatasetId
    data_mode: DataMode
    feature_names: tuple[str, ...]
    raw_features_fp64: np.ndarray  # [N, F] float64 (absent cells strictly 0.0)
    scaled_features_fp32: np.ndarray  # [N, F] pure IEEE float32 (absent cells strictly 0.0f)
    presence_i8: np.ndarray  # [N, F] int8 (-1=ERA_ABSENT, 0=STALE_PIT, +1=FRESH)
    absent_reason_i16: np.ndarray  # [N, F] int16 LabelAbsentReason codes
    source_avail_ts_ns: np.ndarray  # [N, F] int64 matched source avail_ts_ns (INT64_MIN if absent)
    fm8_partition_id: np.ndarray  # [N] int64 (-1 on padding / pre-inception market)
    provenance_manifest: dict[str, Any]


def _causal_rolling_zscore_at_indices_fp64(
    values_finite: np.ndarray,
    indices: np.ndarray,
    *,
    window: int = 252,
    min_periods: int = 12,
    clip_limit: float = 8.0,
) -> np.ndarray:
    """Bit-exact ``causal_rolling_zscore_fp64(values_finite)[indices]`` in ``O(U_hit * window)``.

    Evaluates strictly causal (``shift(1)``) dyadic-prescaled FP64 rolling z-scores at the source
    series' native observation clock so both ``T=1`` live inference batches and ``1m`` intraday
    panels inherit exact 252-observation historical z-scores without variance collapse!
    """
    if indices.size == 0:
        return np.zeros(0, dtype=np.float64)
    uniq_idx, inv = np.unique(indices, return_inverse=True)
    z_uniq = np.zeros(uniq_idx.shape[0], dtype=np.float64)
    for u_pos, j_int in enumerate(uniq_idx.tolist()):
        if j_int < min_periods:
            continue
        lo = 0 if j_int <= window else (j_int - window)
        win = values_finite[lo:j_int]
        m = win.shape[0]
        max_abs = float(np.max(np.abs(win)))
        if max_abs <= 0.0:
            continue
        _, exp_w = math.frexp(max_abs)
        w_s = np.ldexp(win, -exp_w)
        mean_s = float(neumaier_sum_fp64(w_s)) / float(m)
        diff_s = w_s - mean_s
        var_s = max(float(neumaier_sum_fp64(diff_s * diff_s)) / float(m), 0.0)
        if var_s <= 0.0:
            continue
        std_s = math.sqrt(var_s)
        x_i = float(values_finite[j_int])
        x_abs = abs(x_i)
        if x_abs > 0.0 and (math.frexp(x_abs)[1] - exp_w) > 500:
            z_uniq[u_pos] = math.copysign(clip_limit, x_i)
        else:
            x_s = math.ldexp(x_i, -exp_w)
            z = (x_s - mean_s) / std_s
            if math.isfinite(z):
                if z > clip_limit:
                    z = clip_limit
                elif z < -clip_limit:
                    z = -clip_limit
                z_uniq[u_pos] = z
            elif x_i != 0.0:
                z_uniq[u_pos] = math.copysign(clip_limit, x_i)
    return z_uniq[inv]


def _asof_lookup_scalar_series(
    avail_ts_ns: np.ndarray,
    values: np.ndarray,
    query_ts_ns: np.ndarray,
    *,
    eligible_mask: np.ndarray,
    max_staleness_ns: int,
    true_avail_ts_ns: np.ndarray | None = None,
    staleness_avail_ts_ns: np.ndarray | None = None,
    deduplicate_on_true_avail: bool = False,
    rolling_window: int = 252,
    min_periods: int = 12,
    clip_limit: float = 8.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal backward as-of lookup ``avail_ts_ns <= query_ts_ns`` + native-clock z-score.

    Returns ``(raw_fp64, scaled_fp64, presence_i8, reason_i16, source_avail_ts_ns)``:
    - When ``true_avail_ts_ns`` is supplied (e.g. per-series clocks inside a forward-filled macro
      bridge), ``source_avail_ts_ns`` reports the exact series availability timestamp and staleness
      age uses ``staleness_avail_ts_ns`` (defaulting to ``true_avail_ts_ns``) so forward-filled
      grids NEVER forge fresh clocks or defeat ``STALE_PIT`` TTL enforcement.
    - When ``deduplicate_on_true_avail=True``, forward-filled union-grid repeats are collapsed to
      true native updates so causal z-scores use native daily/weekly/monthly observations (zero
      forward-fill variance collapse!).
    """
    n = query_ts_ns.shape[0]
    raw_out = np.zeros(n, dtype=np.float64)
    scaled_out = np.zeros(n, dtype=np.float64)
    pres_out = np.full(n, np.int8(ERA_ABSENT), dtype=np.int8)
    reason_out = np.full(n, np.int16(LabelAbsentReason.ERA_ABSENT), dtype=np.int16)
    src_ts_out = np.full(n, INT64_MIN, dtype=np.int64)

    if avail_ts_ns.size == 0 or not bool(np.any(eligible_mask)):
        return raw_out, scaled_out, pres_out, reason_out, src_ts_out

    ok_src = np.isfinite(values)
    if true_avail_ts_ns is not None:
        ok_src = ok_src & (true_avail_ts_ns != INT64_MIN)
    if staleness_avail_ts_ns is not None:
        ok_src = ok_src & (staleness_avail_ts_ns != INT64_MIN)
    if not bool(np.any(ok_src)):
        return raw_out, scaled_out, pres_out, reason_out, src_ts_out

    av = avail_ts_ns[ok_src]
    va = values[ok_src]
    tr_av = true_avail_ts_ns[ok_src] if true_avail_ts_ns is not None else av
    st_av = staleness_avail_ts_ns[ok_src] if staleness_avail_ts_ns is not None else tr_av
    if deduplicate_on_true_avail and true_avail_ts_ns is not None:
        ord_tr = np.lexsort((av, tr_av))
        av = av[ord_tr]
        va = va[ord_tr]
        tr_av = tr_av[ord_tr]
        st_av = st_av[ord_tr]
        _, first_u = np.unique(tr_av, return_index=True)
        av = av[first_u]
        va = va[first_u]
        tr_av = tr_av[first_u]
        st_av = st_av[first_u]
    if av.size > 1 and bool(np.any(av[1:] < av[:-1])):
        order = np.argsort(av, kind="mergesort")
        av = av[order]
        va = va[order]
        tr_av = tr_av[order]
        st_av = st_av[order]

    elig_idx = np.flatnonzero(eligible_mask)
    q_sub = query_ts_ns[elig_idx]
    pos = np.searchsorted(av, q_sub, side="right").astype(np.int64) - 1
    hit = pos >= 0
    if not bool(np.any(hit)):
        return raw_out, scaled_out, pres_out, reason_out, src_ts_out

    rows = elig_idx[hit]
    matched_pos = pos[hit]
    matched_true_av = tr_av[matched_pos]
    matched_stale_av = st_av[matched_pos]
    matched_val = va[matched_pos]
    age_ns = query_ts_ns[rows] - matched_stale_av
    fresh = age_ns <= max_staleness_ns

    raw_out[rows] = matched_val
    scaled_out[rows] = _causal_rolling_zscore_at_indices_fp64(
        va,
        matched_pos,
        window=rolling_window,
        min_periods=min_periods,
        clip_limit=clip_limit,
    )
    src_ts_out[rows] = matched_true_av
    pres_out[rows] = np.where(fresh, np.int8(EraTag.FRESH), np.int8(EraTag.STALE_PIT))
    reason_out[rows] = np.int16(LabelAbsentReason.OK)
    return raw_out, scaled_out, pres_out, reason_out, src_ts_out


def _require_positive_int(val: Any, name: str) -> int:
    """Validate strictly positive non-bool integer parameter fail-closed."""
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or int(val) <= 0:
        raise ValueError(f"{name} must be a positive integer (> 0), got {val!r}")
    return int(val)


def align_high_density_sources_to_unified_tape(
    bundle: HighDensitySourceBundle,
    *,
    unified_batch: UnifiedMarketBatch | None = None,
    dataset_id: UnifiedDatasetId | str | None = None,
    data_mode: DataMode | str | int | None = None,
    decision_ts_ns: np.ndarray | None = None,
    market_id: np.ndarray | None = None,
    instrument_type: np.ndarray | None = None,
    asset_uid: np.ndarray | None = None,
    symbols: Sequence[str] | None = None,
    asset_uid_to_symbol: Mapping[int, str] | None = None,
    require_strict_pit: bool = False,
    rolling_window: int = 252,
    min_periods: int = 12,
    clip_limit: float = 8.0,
    daily_staleness_days: int = 10,
    weekly_staleness_days: int = 21,
    monthly_staleness_days: int = 75,
    crypto_funding_staleness_hours: int = 24,
) -> HighDensityAlignedResult:
    """Align all 5 high-density orthogonal packs strictly causally to ``Unified2DatasetTape``.

    Guarantees:
    - Strict ``avail_ts_ns <= decision_ts_ns`` causal prefix alignment (``0.000e+00`` drift).
    - Strict ``MODE_A_PRE2024`` seal (``< 2024-01-01T00:00:00Z``) fail-closed.
    - Literal ``0.000e+00`` FM-8 ``(market_id, instrument_type)`` cross-market bleed.
    - Native-source-clock causal rolling FP64->FP32 standardization (eliminates ``<12``-bar
      live inference wipeout AND ``1m`` intraday constant-window variance collapse!).
    - Optional ``require_strict_pit=True`` quarantine gating all revised/CRSP-reconstituted
      proxies (``NON_STRICT_PIT_FEATURE_SET``) to ``ERA_ABSENT (-1)``.
    - Honest tri-state ``FRESH (+1) / STALE_PIT (0) / ERA_ABSENT (-1)``.
    - Pure IEEE FP32 neural feature tensors derived from scale-safe FP64 causal rolling stats.
    """
    if unified_batch is not None:
        ds_id = unified_batch.dataset_id
        mode = unified_batch.data_mode
        if dataset_id is not None:
            req_ds = parse_unified_dataset_id(dataset_id)
            if req_ds != ds_id:
                raise ValueError(
                    f"dataset_id mismatch: explicit {req_ds.value!r} != "
                    f"unified_batch.dataset_id {ds_id.value!r}"
                )
        if data_mode is not None:
            req_mode = coerce_data_mode(data_mode)
            if req_mode != mode:
                if req_mode == DataMode.MODE_A_PRE2024 or mode == DataMode.MODE_A_PRE2024:
                    raise SealViolationError(
                        f"MODE_A_PRE2024 SEAL VIOLATION: explicit data_mode={req_mode.name} "
                        f"conflicts with unified_batch.data_mode={mode.name}"
                    )
                raise ValueError(
                    f"data_mode mismatch: explicit {req_mode.name} != "
                    f"unified_batch.data_mode={mode.name}"
                )
        dec = as_checked_int64_1d(unified_batch.decision_ts_ns, "decision_ts_ns")
        mkt = as_checked_int64_1d(
            unified_batch.market_id,
            "market_id",
            expected_len=dec.shape[0],
            expected_enum_cls=MarketId,
        )
        inst = as_checked_int64_1d(
            unified_batch.instrument_type,
            "instrument_type",
            expected_len=dec.shape[0],
            expected_enum_cls=InstrumentType,
        )
        uid = as_checked_int64_1d(unified_batch.asset_uid, "asset_uid", expected_len=dec.shape[0])
    else:
        if (
            dataset_id is None
            or decision_ts_ns is None
            or market_id is None
            or instrument_type is None
            or asset_uid is None
        ):
            raise ValueError(
                "Provide either unified_batch or explicit (dataset_id, decision_ts_ns, market_id, "
                "instrument_type, asset_uid)"
            )
        ds_id = parse_unified_dataset_id(dataset_id)
        mode = coerce_data_mode(bundle.data_mode if data_mode is None else data_mode)
        dec = as_checked_int64_1d(decision_ts_ns, "decision_ts_ns")
        n_in = dec.shape[0]
        mkt = as_checked_int64_1d(
            market_id, "market_id", expected_len=n_in, expected_enum_cls=MarketId
        )
        inst = as_checked_int64_1d(
            instrument_type, "instrument_type", expected_len=n_in, expected_enum_cls=InstrumentType
        )
        uid = as_checked_int64_1d(asset_uid, "asset_uid", expected_len=n_in)

    if mode == DataMode.MODE_A_PRE2024 and bundle.data_mode != DataMode.MODE_A_PRE2024:
        raise SealViolationError(
            "MODE_A_PRE2024 SEAL VIOLATION: cannot align a MODE_B_LIVE_T0 bundle in Mode A!"
        )

    spec = UNIFIED_DATASET_SPECS[ds_id]
    enforce_mode_a_timestamps(
        mode,
        decision_ts_ns=dec,
        earliest_ts_ns=spec.earliest_ts_ns,
    )

    n = dec.shape[0]
    n_feat = len(HIGH_DENSITY_FEATURE_NAMES)
    not_pad = uid != PADDING_ASSET_UID
    fm8_raw = compute_fm8_partition_codes(
        mkt,
        inst,
        valid_mask=not_pad,
        allowed_instruments=spec.allowed_instruments,
    )
    # Structural market inception mask aligned 100% with Unified2DatasetTape!
    is_us = mkt == int(MarketId.US_EQ)
    is_cn = mkt == int(MarketId.CN_A)
    is_cr = mkt == int(MarketId.CRYPTO_24X7)
    in_market_era = not_pad & (
        (is_us & (dec >= spec.market_start_ts_ns[MarketId.US_EQ]))
        | (is_cn & (dec >= spec.market_start_ts_ns[MarketId.CN_A]))
        | (is_cr & (dec >= spec.market_start_ts_ns[MarketId.CRYPTO_24X7]))
    )
    fm8_codes = np.where(in_market_era, fm8_raw, -1)

    # Resolve per-row symbols from explicit symbols, asset_uid_to_symbol, or unified_batch.symbols
    symbols_provided = False
    if symbols is not None:
        sym_norm: list[str] = [str(s).strip().upper() for s in symbols]
        symbols_provided = True
    elif asset_uid_to_symbol is not None:
        sym_norm = [str(asset_uid_to_symbol.get(int(u), "")).strip().upper() for u in uid.tolist()]
        symbols_provided = True
    elif (
        unified_batch is not None
        and (batch_syms := getattr(unified_batch, "symbols", None)) is not None
    ):
        sym_norm = [str(s).strip().upper() for s in batch_syms]
        symbols_provided = True
    else:
        sym_norm = [""] * n
    if len(sym_norm) != n:
        raise ValueError(f"symbols length ({len(sym_norm)}) != n_rows ({n})")

    raw_fp64 = np.zeros((n, n_feat), dtype=np.float64)
    scaled_fp64 = np.zeros((n, n_feat), dtype=np.float64)
    pres_i8 = np.full((n, n_feat), np.int8(ERA_ABSENT), dtype=np.int8)
    reason_i16 = np.full((n, n_feat), np.int16(LabelAbsentReason.ERA_ABSENT), dtype=np.int16)
    src_av_ns = np.full((n, n_feat), INT64_MIN, dtype=np.int64)
    col_idx = {name: i for i, name in enumerate(HIGH_DENSITY_FEATURE_NAMES)}

    daily_ttl_ns = _require_positive_int(daily_staleness_days, "daily_staleness_days") * _NS_PER_DAY
    weekly_ttl_ns = (
        _require_positive_int(weekly_staleness_days, "weekly_staleness_days") * _NS_PER_DAY
    )
    monthly_ttl_ns = (
        _require_positive_int(monthly_staleness_days, "monthly_staleness_days") * _NS_PER_DAY
    )
    funding_ttl_ns = (
        _require_positive_int(crypto_funding_staleness_hours, "crypto_funding_staleness_hours")
        * _NS_PER_HOUR
    )
    rolling_window = _require_positive_int(rolling_window, "rolling_window")
    min_periods = _require_positive_int(min_periods, "min_periods")
    if min_periods < 2:
        raise ValueError(f"min_periods must be >= 2, got {min_periods}")
    if isinstance(clip_limit, bool) or clip_limit <= 0.0 or not math.isfinite(float(clip_limit)):
        raise ValueError(f"clip_limit must be positive finite, got {clip_limit!r}")
    clip_lim = float(clip_limit)
    strict_pit = bool(require_strict_pit)

    z_kw: dict[str, Any] = {
        "rolling_window": rolling_window,
        "min_periods": min_periods,
        "clip_limit": clip_lim,
    }

    def _assign_col(
        fname: str,
        r_vals: np.ndarray,
        z_vals: np.ndarray,
        p_vals: np.ndarray,
        rs_vals: np.ndarray,
        ts_vals: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> None:
        if strict_pit and fname in NON_STRICT_PIT_FEATURE_SET:
            return
        ci = col_idx[fname]
        if mask is None:
            raw_fp64[:, ci] = r_vals
            scaled_fp64[:, ci] = z_vals
            pres_i8[:, ci] = p_vals
            reason_i16[:, ci] = rs_vals
            src_av_ns[:, ci] = ts_vals
        else:
            raw_fp64[mask, ci] = r_vals[mask]
            scaled_fp64[mask, ci] = z_vals[mask]
            pres_i8[mask, ci] = p_vals[mask]
            reason_i16[mask, ci] = rs_vals[mask]
            src_av_ns[mask, ci] = ts_vals[mask]

    # --- Pack 1: FRED Macro / Fed Net Liquidity / Stress / FX / Commodities ---
    # US_EQ waits for next XNYS open (avail_ts_ns); CN_A & CRYPTO read public UTC release_ts_ns!
    us_rel_mask = in_market_era & is_us
    utc_rel_mask = in_market_era & (is_cr | is_cn)
    if len(bundle.fed_net_liquidity) > 0:
        fl = bundle.fed_net_liquidity
        # Deterministic mergesort + dedup on avail_ts_ns guarantees duplicate Friday equity
        # avail_ts_ns ALWAYS selects the fresher Friday-RRP release with zero double-counting!
        fl_eq_cols = [c for c in ("avail_ts_ns", "release_ts_ns", "obs_ts_ns") if c in fl.columns]
        fl_eq = (
            fl.sort_values(fl_eq_cols, kind="mergesort")
            .drop_duplicates(subset=["avail_ts_ns"], keep="last")
            .reset_index(drop=True)
        )
        rel_col = "release_ts_ns" if "release_ts_ns" in fl.columns else "avail_ts_ns"
        fl_utc_cols = [c for c in (rel_col, "avail_ts_ns", "obs_ts_ns") if c in fl.columns]
        fl_utc = (
            fl.sort_values(fl_utc_cols, kind="mergesort")
            .drop_duplicates(subset=[rel_col], keep="last")
            .reset_index(drop=True)
        )
        for col_f, src_col in (
            ("p1_fed_net_liq_bn", "fed_net_liquidity_bn"),
            ("p1_fed_net_liq_pct_chg_20d", "fed_net_liq_pct_chg_20d"),
        ):
            if src_col not in fl.columns:
                continue
            r_eq, z_eq, p_eq, rs_eq, ts_eq = _asof_lookup_scalar_series(
                fl_eq["avail_ts_ns"].to_numpy(dtype=np.int64),
                fl_eq[src_col].to_numpy(dtype=np.float64),
                dec,
                eligible_mask=us_rel_mask,
                max_staleness_ns=weekly_ttl_ns,
                **z_kw,
            )
            _assign_col(col_f, r_eq, z_eq, p_eq, rs_eq, ts_eq, mask=us_rel_mask)
            r_u, z_u, p_u, rs_u, ts_u = _asof_lookup_scalar_series(
                fl_utc[rel_col].to_numpy(dtype=np.int64),
                fl_utc[src_col].to_numpy(dtype=np.float64),
                dec,
                eligible_mask=utc_rel_mask,
                max_staleness_ns=weekly_ttl_ns,
                **z_kw,
            )
            _assign_col(col_f, r_u, z_u, p_u, rs_u, ts_u, mask=utc_rel_mask)

    if len(bundle.fred_bridge) > 0:
        fb = bundle.fred_bridge
        fb_av = fb["avail_ts_ns"].to_numpy(dtype=np.int64)
        pack1_ttls: dict[str, int] = {
            "p1_sofr_minus_dff_bps": daily_ttl_ns,
            "p1_dff_pct": daily_ttl_ns,
            "p1_tedrate_pct": daily_ttl_ns,
            "p1_nfci": weekly_ttl_ns,
            "p1_anfci": weekly_ttl_ns,
            "p1_stlfsi4": weekly_ttl_ns,
            "p1_ccc_hy_oas_pct": daily_ttl_ns,
            "p1_moodys_baa_aaa_spread_pct": daily_ttl_ns,
            "p1_t10yie_pct": daily_ttl_ns,
            "p1_t5yifr_pct": daily_ttl_ns,
            "p1_usdcny_log_ret_5d": daily_ttl_ns,
            "p1_usdjpy_log_ret_5d": daily_ttl_ns,
            "p1_eurusd_log_ret_5d": daily_ttl_ns,
            "p1_wti_brent_spread_usd": daily_ttl_ns,
            "p1_wti_log_ret_20d": daily_ttl_ns,
            "p1_copper_log_ret_3m": monthly_ttl_ns,
            "p1_usepu_log_level": daily_ttl_ns,
        }
        for fname, ttl in pack1_ttls.items():
            if strict_pit and fname in NON_STRICT_PIT_FEATURE_SET:
                continue
            if fname in fb.columns:
                true_col = f"{fname}__avail_ts_ns"
                oldest_col = f"{fname}__oldest_avail_ts_ns"
                true_av = fb[true_col].to_numpy(dtype=np.int64) if true_col in fb.columns else None
                stale_av = (
                    fb[oldest_col].to_numpy(dtype=np.int64) if oldest_col in fb.columns else true_av
                )
                r_v, z_v, p_v, rs_v, ts_v = _asof_lookup_scalar_series(
                    fb_av,
                    fb[fname].to_numpy(dtype=np.float64),
                    dec,
                    eligible_mask=in_market_era,
                    max_staleness_ns=ttl,
                    true_avail_ts_ns=true_av,
                    staleness_avail_ts_ns=stale_av,
                    deduplicate_on_true_avail=(true_av is not None),
                    **z_kw,
                )
                _assign_col(fname, r_v, z_v, p_v, rs_v, ts_v)

    # --- Pack 2: CFTC COT Positioning (US_EQ=avail_ts_ns; CN_A & CRYPTO=public release_ts_ns) ---
    def _align_cot_series(
        df_cot: pd.DataFrame,
        contract_key: str,
        val_col: str,
        target_fname: str,
    ) -> None:
        if len(df_cot) == 0 or val_col not in df_cot.columns:
            return
        sub = df_cot.loc[df_cot["contract_key"] == contract_key]
        if len(sub) == 0:
            return
        vals = sub[val_col].to_numpy(dtype=np.float64)
        av_eq = sub["avail_ts_ns"].to_numpy(dtype=np.int64)
        av_utc = sub["release_ts_ns"].to_numpy(dtype=np.int64)
        r_e, z_e, p_e, rs_e, ts_e = _asof_lookup_scalar_series(
            av_eq,
            vals,
            dec,
            eligible_mask=us_rel_mask,
            max_staleness_ns=weekly_ttl_ns,
            **z_kw,
        )
        _assign_col(target_fname, r_e, z_e, p_e, rs_e, ts_e, mask=us_rel_mask)
        r_u, z_u, p_u, rs_u, ts_u = _asof_lookup_scalar_series(
            av_utc,
            vals,
            dec,
            eligible_mask=utc_rel_mask,
            max_staleness_ns=weekly_ttl_ns,
            **z_kw,
        )
        _assign_col(target_fname, r_u, z_u, p_u, rs_u, ts_u, mask=utc_rel_mask)

    for c_key, v_col, t_name in (
        ("SP500", "net_spec_pct_oi", "p2_cot_sp500_net_spec_pct_oi"),
        ("SP500", "net_spec_pct_oi_z156w", "p2_cot_sp500_z156w"),
        ("NASDAQ100", "net_spec_pct_oi", "p2_cot_nasdaq_net_spec_pct_oi"),
        ("UST_10Y", "net_spec_pct_oi", "p2_cot_ust10y_net_spec_pct_oi"),
        ("UST_30Y", "net_spec_pct_oi", "p2_cot_ust30y_net_spec_pct_oi"),
        ("GOLD", "net_spec_pct_oi", "p2_cot_gold_net_spec_pct_oi"),
        ("WTI_CRUDE", "net_spec_pct_oi", "p2_cot_wti_net_spec_pct_oi"),
        ("COPPER", "net_spec_pct_oi", "p2_cot_copper_net_spec_pct_oi"),
        ("EUR_FX", "net_spec_pct_oi", "p2_cot_eur_net_spec_pct_oi"),
        ("JPY_FX", "net_spec_pct_oi", "p2_cot_jpy_net_spec_pct_oi"),
        ("USD_INDEX", "net_spec_pct_oi", "p2_cot_usd_net_spec_pct_oi"),
        ("CME_BTC", "net_spec_pct_oi", "p2_cot_btc_net_spec_pct_oi"),
    ):
        _align_cot_series(bundle.cot_legacy, c_key, v_col, t_name)
    _align_cot_series(bundle.cot_tff, "SP500", "net_lev_pct_oi", "p2_cot_tff_sp500_lev_pct_oi")
    _align_cot_series(bundle.cot_tff, "SP500", "net_asset_mgr_pct_oi", "p2_cot_tff_sp500_am_pct_oi")
    _align_cot_series(
        bundle.cot_disagg, "GOLD", "net_mmoney_pct_oi", "p2_cot_disagg_gold_mmoney_pct_oi"
    )

    # --- Pack 3: Ken French Daily Factors (STRICTLY US_EQ ONLY; quarantined if strict_pit!) ---
    pack3_mask = in_market_era & np.isin(mkt, [int(m) for m in _PACK3_ELIGIBLE_MARKETS])
    if (not strict_pit) and len(bundle.ken_french_daily) > 0 and bool(np.any(pack3_mask)):
        kf = bundle.ken_french_daily
        kf_av = kf["avail_ts_ns"].to_numpy(dtype=np.int64)
        for src_col, t_name in (
            ("mkt_rf", "p3_kf_mkt_rf"),
            ("smb", "p3_kf_smb"),
            ("hml", "p3_kf_hml"),
            ("rmw", "p3_kf_rmw"),
            ("cma", "p3_kf_cma"),
            ("mom", "p3_kf_mom"),
            ("st_rev", "p3_kf_st_rev"),
            ("lt_rev", "p3_kf_lt_rev"),
            ("rf", "p3_kf_rf"),
        ):
            if src_col in kf.columns:
                r_v, z_v, p_v, rs_v, ts_v = _asof_lookup_scalar_series(
                    kf_av,
                    kf[src_col].to_numpy(dtype=np.float64),
                    dec,
                    eligible_mask=pack3_mask,
                    max_staleness_ns=daily_ttl_ns,
                    **z_kw,
                )
                _assign_col(t_name, r_v, z_v, p_v, rs_v, ts_v)

    # --- Pack 4: Binance Vision UM Perpetual Funding (STRICTLY FM-8 = 53 CRYPTO_PERP ONLY!) ---
    pack4_mkt_mask = (
        in_market_era
        & np.isin(mkt, [int(m) for m in _PACK4_ELIGIBLE_MARKETS])
        & np.isin(inst, [int(it) for it in _PACK4_SYM_ELIGIBLE_INSTRUMENTS])
    )
    if len(bundle.binance_funding_aggregate) > 0 and bool(np.any(pack4_mkt_mask)):
        ba = bundle.binance_funding_aggregate
        ba_av = ba["avail_ts_ns"].to_numpy(dtype=np.int64)
        for src_col, t_name in (
            ("mean_funding_rate", "p4_binance_mkt_funding_mean"),
            ("std_funding_rate", "p4_binance_mkt_funding_dispersion"),
            ("pct_positive_funding", "p4_binance_mkt_funding_pct_pos"),
            ("annualized_carry_mean", "p4_binance_mkt_funding_ann_carry"),
        ):
            if src_col in ba.columns:
                r_v, z_v, p_v, rs_v, ts_v = _asof_lookup_scalar_series(
                    ba_av,
                    ba[src_col].to_numpy(dtype=np.float64),
                    dec,
                    eligible_mask=pack4_mkt_mask,
                    max_staleness_ns=funding_ttl_ns,
                    **z_kw,
                )
                _assign_col(t_name, r_v, z_v, p_v, rs_v, ts_v)

    pack4_sym_mask = pack4_mkt_mask
    if len(bundle.binance_funding_symbol) > 0 and bool(np.any(pack4_sym_mask)):
        bs = bundle.binance_funding_symbol
        has_ann_col = "annualized_carry" in bs.columns
        has_ih_col = "funding_interval_hours" in bs.columns
        sym_groups: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for s, g in bs.groupby("symbol", sort=False):
            av_g = g["avail_ts_ns"].to_numpy(dtype=np.int64)
            fr_g = g["funding_rate"].to_numpy(dtype=np.float64)
            if has_ann_col:
                ann_g = g["annualized_carry"].to_numpy(dtype=np.float64)
            elif has_ih_col:
                ih_g = g["funding_interval_hours"].to_numpy(dtype=np.float64)
                ih_g = np.where(np.isfinite(ih_g) & (ih_g > 0.0), ih_g, 8.0)
                ann_g = fr_g * (24.0 / ih_g) * 365.0
            else:
                ann_g = fr_g * 3.0 * 365.0
            sym_groups[str(s)] = (av_g, fr_g, ann_g)
        eligible_sym_rows = np.flatnonzero(pack4_sym_mask)
        by_sym: dict[str, list[int]] = {}
        for row_i in eligible_sym_rows.tolist():
            s = sym_norm[row_i]
            if s in sym_groups:
                by_sym.setdefault(s, []).append(row_i)
        c_fr = col_idx["p4_binance_sym_funding_rate"]
        c_ann = col_idx["p4_binance_sym_funding_ann_carry"]
        for s, row_list in by_sym.items():
            av_s, fr_s, ann_s = sym_groups[s]
            r_idx = np.asarray(row_list, dtype=np.int64)
            sub_mask = np.zeros(n, dtype=np.bool_)
            sub_mask[r_idx] = True
            r_v, z_v, p_v, rs_v, ts_v = _asof_lookup_scalar_series(
                av_s, fr_s, dec, eligible_mask=sub_mask, max_staleness_ns=funding_ttl_ns, **z_kw
            )
            raw_fp64[r_idx, c_fr] = r_v[r_idx]
            scaled_fp64[r_idx, c_fr] = z_v[r_idx]
            pres_i8[r_idx, c_fr] = p_v[r_idx]
            reason_i16[r_idx, c_fr] = rs_v[r_idx]
            src_av_ns[r_idx, c_fr] = ts_v[r_idx]

            r_a, z_a, p_a, rs_a, ts_a = _asof_lookup_scalar_series(
                av_s, ann_s, dec, eligible_mask=sub_mask, max_staleness_ns=funding_ttl_ns, **z_kw
            )
            raw_fp64[r_idx, c_ann] = r_a[r_idx]
            scaled_fp64[r_idx, c_ann] = z_a[r_idx]
            pres_i8[r_idx, c_ann] = p_a[r_idx]
            reason_i16[r_idx, c_ann] = rs_a[r_idx]
            src_av_ns[r_idx, c_ann] = ts_a[r_idx]

    # --- Pack 5: FINRA RegSHO Daily Short Sale Volume (STRICTLY US_EQ ONLY!) ---
    pack5_mkt_mask = in_market_era & np.isin(mkt, [int(m) for m in _PACK5_ELIGIBLE_MARKETS])
    if len(bundle.finra_market_breadth) > 0 and bool(np.any(pack5_mkt_mask)):
        fm = bundle.finra_market_breadth
        fm_av = fm["avail_ts_ns"].to_numpy(dtype=np.int64)
        for src_col, t_name in (
            ("short_ratio_vw", "p5_finra_mkt_short_ratio_vw"),
            ("short_ratio_ew", "p5_finra_mkt_short_ratio_ew"),
            ("exempt_ratio", "p5_finra_mkt_exempt_ratio"),
            ("pct_tickers_short_gt_50", "p5_finra_mkt_pct_short_gt_50"),
        ):
            if src_col in fm.columns:
                r_v, z_v, p_v, rs_v, ts_v = _asof_lookup_scalar_series(
                    fm_av,
                    fm[src_col].to_numpy(dtype=np.float64),
                    dec,
                    eligible_mask=pack5_mkt_mask,
                    max_staleness_ns=daily_ttl_ns,
                    **z_kw,
                )
                _assign_col(t_name, r_v, z_v, p_v, rs_v, ts_v)

    pack5_sym_mask = pack5_mkt_mask & np.isin(
        inst, [int(it) for it in _PACK5_SYM_ELIGIBLE_INSTRUMENTS]
    )
    if len(bundle.finra_symbol_daily) > 0 and bool(np.any(pack5_sym_mask)):
        fs = bundle.finra_symbol_daily
        eligible_finra_rows = np.flatnonzero(pack5_sym_mask)
        # Support both exact tickers AND class-share syntax (BRK.B / BRK-B -> FINRA BRK/B)!
        cand_syms: set[str] = set()
        for row_i in eligible_finra_rows.tolist():
            s = sym_norm[row_i]
            if s:
                cand_syms.add(s)
                if "." in s:
                    cand_syms.add(s.replace(".", "/"))
                if "-" in s:
                    cand_syms.add(s.replace("-", "/"))
        if cand_syms:
            fs_sub = fs.loc[fs["symbol"].isin(cand_syms)]
            present_finra_syms = set(fs_sub["symbol"].unique().tolist())
            by_sym_f: dict[str, list[int]] = {}
            for row_i in eligible_finra_rows.tolist():
                s = sym_norm[row_i]
                if not s:
                    continue
                if s in present_finra_syms:
                    resolved = s
                elif "." in s and s.replace(".", "/") in present_finra_syms:
                    resolved = s.replace(".", "/")
                elif "-" in s and s.replace("-", "/") in present_finra_syms:
                    resolved = s.replace("-", "/")
                else:
                    continue
                by_sym_f.setdefault(resolved, []).append(row_i)
            c_sr = col_idx["p5_finra_sym_short_ratio"]
            c_er = col_idx["p5_finra_sym_exempt_ratio"]
            c_lv = col_idx["p5_finra_sym_log_short_vol"]
            for s, g in fs_sub.groupby("symbol", sort=False):
                s_str = str(s)
                if s_str not in by_sym_f:
                    continue
                r_idx = np.asarray(by_sym_f[s_str], dtype=np.int64)
                sub_mask = np.zeros(n, dtype=np.bool_)
                sub_mask[r_idx] = True
                av_s = g["avail_ts_ns"].to_numpy(dtype=np.int64)
                sr_s = g["short_ratio"].to_numpy(dtype=np.float64)
                sv_s = g["short_vol"].to_numpy(dtype=np.float64)
                sev_s = g["short_exempt_vol"].to_numpy(dtype=np.float64)
                tv_s = g["total_vol"].to_numpy(dtype=np.float64)
                er_s = _safe_ratio_fp64(sev_s, tv_s)
                lv_s = np.log1p(np.maximum(sv_s, 0.0))

                for ci_t, arr_s in ((c_sr, sr_s), (c_er, er_s), (c_lv, lv_s)):
                    r_v, z_v, p_v, rs_v, ts_v = _asof_lookup_scalar_series(
                        av_s,
                        arr_s,
                        dec,
                        eligible_mask=sub_mask,
                        max_staleness_ns=daily_ttl_ns,
                        **z_kw,
                    )
                    raw_fp64[r_idx, ci_t] = r_v[r_idx]
                    scaled_fp64[r_idx, ci_t] = z_v[r_idx]
                    pres_i8[r_idx, ci_t] = p_v[r_idx]
                    reason_i16[r_idx, ci_t] = rs_v[r_idx]
                    src_av_ns[r_idx, ci_t] = ts_v[r_idx]

    # Defensive hard causality & Mode A assertion over ALL emitted non-absent cells!
    valid_cells = pres_i8 >= 0
    if bool(np.any(valid_cells)):
        dec_2d = np.broadcast_to(dec[:, None], src_av_ns.shape)
        if bool(np.any(src_av_ns[valid_cells] > dec_2d[valid_cells])):
            raise ValueError(
                "CAUSAL LOOKAHEAD VIOLATION: matched source_avail_ts_ns > decision_ts_ns"
            )
        if mode == DataMode.MODE_A_PRE2024 and bool(
            np.any(src_av_ns[valid_cells] >= SEAL_CUTOFF_TS_NS)
        ):
            raise SealViolationError(
                "MODE_A_PRE2024 SEAL VIOLATION: matched source_avail_ts_ns >= SEAL_CUTOFF_TS_NS"
            )

    # Zero absent cells strictly and cast native-clock causal FP64 z-scores -> pure IEEE FP32!
    raw_fp64 = np.where(valid_cells, raw_fp64, 0.0)
    scaled_fp32 = np.where(valid_cells, scaled_fp64, 0.0).astype(np.float32)

    out_h = hashlib.sha256()
    out_h.update(bundle.bundle_sha256.encode("utf-8"))
    out_h.update(scaled_fp32.tobytes())
    out_h.update(pres_i8.tobytes())
    out_h.update(src_av_ns.tobytes())

    manifest = {
        "dataset_id": ds_id.value,
        "data_mode": mode.name,
        "require_strict_pit": strict_pit,
        "symbols_provided": symbols_provided,
        "non_strict_pit_features": sorted(NON_STRICT_PIT_FEATURE_SET),
        "bundle_sha256": bundle.bundle_sha256,
        "output_sha256": out_h.hexdigest(),
        "n_rows": int(n),
        "n_features": int(n_feat),
        "fm8_partitions": sorted(int(c) for c in np.unique(fm8_codes).tolist() if int(c) >= 0),
        "fresh_fraction": float(np.mean(pres_i8 == EraTag.FRESH)) if pres_i8.size else 0.0,
        "stale_fraction": float(np.mean(pres_i8 == EraTag.STALE_PIT)) if pres_i8.size else 0.0,
        "era_absent_fraction": float(np.mean(pres_i8 == EraTag.ERA_ABSENT))
        if pres_i8.size
        else 0.0,
        "source_hashes": dict(bundle.source_hashes),
    }

    return HighDensityAlignedResult(
        dataset_id=ds_id,
        data_mode=mode,
        feature_names=HIGH_DENSITY_FEATURE_NAMES,
        raw_features_fp64=raw_fp64,
        scaled_features_fp32=scaled_fp32,
        presence_i8=pres_i8,
        absent_reason_i16=reason_i16,
        source_avail_ts_ns=src_av_ns,
        fm8_partition_id=fm8_codes,
        provenance_manifest=manifest,
    )
