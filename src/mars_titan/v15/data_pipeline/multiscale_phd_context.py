"""Clean-room FP64 Multi-Scale PhD Context Engine covering ALL 12 Horizons (1m to 1y).

Implements a strictly causal, bare-metal IEEE binary64 (Neumaier/Welford) multi-scale
context router spanning the canonical 12-horizon superset:
    ``ALL_12_HORIZONS = ("H_1M", "H_5M", "H_15M", "H_30M", "H_1H", "H_4H",
                         "H_1D", "H_O2O", "H_1W", "H_1MTH", "H_3MTH", "H_1Y")``

Organized across four strictly synchronized epistemic layers:
1. **Perspective 1 — Ultra-Short Microstructure (``1m, 5m, 15m, 30m``):**
   - Exact ``O(T)`` exponential-kernel Hawkes self-exciting intensity recursion
     (Hawkes 1971; Ogata 1981; Bacry, Mastromatteo, Muzy 2015) across multi-scale
     decays ``tau in {5m, 15m, 60m, 1d}``, parity-verified against ``O(T^2)`` direct sum
     (``max_abs_err <= 1e-12``).
   - Strictly causal Bulk Volume Classification (Easley, Lopez de Prado, O'Hara 2012,
     2016) using strictly lagged Welford volatility ``sigma_{t-1}`` (NEVER contemporaneous
     or full-window volatility!) + volume-clock VPIN order-flow toxicity proxy.
   - Barndorff-Nielsen & Shephard (2004) bipower variation & Patton & Sheppard (2015)
     signed jump variation (``RS^+ - RS^-``) + news arrival impulse decay strictly after
     ``max(pub_ts_ns, arrival_ts_ns) <= decision_ts_ns``.
2. **Perspective 2 — Intraday-to-Overnight (``1h, 4h, 1d, O2O``):**
   - Exact Lou, Polk, Skouras (2019, JFE) overnight (``r_CO``) vs intraday (``r_OC``)
     tug-of-war decomposition with exact log-additivity (``r_CO + r_OC == r_CC`` to
     ``<= 1e-13``), opening gap z-score, and strictly open-observable gap-fill state.
   - Options-implied volatility term structure (``VIX1D/VIX9D/VIX/VIX3M`` slopes &
     curvature, contango ratio), strictly lagged Welford ``VVIX``/``SKEW`` z-scores,
     matched-unit Variance Risk Premium (Bollerslev, Tauchen, Zhou 2009), and Binance
     USD-M official 8-hour perpetual funding/basis carry (Ackerer, Hugonnier, Jermann
     2024; He, Manela, Ross, von Wachter 2022).
   - FINRA Reg SHO daily short-volume ratio (``avail >= 18:00 ET``) & exchange halt /
     CN ``±10%/±20%`` price-limit proximity.
3. **Calendar & Cross-Market UTC Synchronization:**
   - Strictly causal ``ex-i`` Leave-One-Out (LOO) cross-asset & cross-market UTC-gated
     lead-lag shock transmission via ``O(N)`` exclusive prefix-suffix Neumaier scans
     (``0.000e+00`` self-leakage and ``0.000e+00`` cross-timezone future leakage!).
   - Known-in-advance scheduled event countdown encoder (FOMC, CPI, NFP, OpEx,
     month/quarter-end, half-days, deterministic 8h funding resets) strictly separating
     pre-known schedule timestamps (``schedule_known_ts_ns <= decision_ts_ns``) from
     post-event exponential impulse decay (``event_avail_ts_ns <= decision_ts_ns``).
4. **Perspective 3 — Multi-Day to Annual Macro/Factor/Systemic (``7d, 1mth, 3mth, 1y``):**
   - Strictly PIT-gated routing for yield-curve slope, credit OAS, ALFRED/RTDSM release
     innovation shocks, Shiller ``+4M`` CAPE, factor term-structure momentum/crowding,
     RMT absorption ratio, Mahalanobis turbulence, rough-volatility Hurst ``H_t``,
     PEAD/8-K/CNINFO corporate impulse, and delisting ``p_ruin`` hazard.
   - Honest ``[ERA_ABSENT] = -1`` masking for pre-1992 intraday/options/CN/crypto streams
     and fail-closed ``MODE_A_PRE2024`` (``< 2024-01-01T00:00:00Z``) temporal seal.
"""

from __future__ import annotations

import calendar
import datetime as dt
import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, localcontext
from enum import Enum
from fractions import Fraction
from typing import Any

import numpy as np

from mars_titan.v15.contracts.types import (
    EARLIEST_VALID_TS_NS,
    INT64_MAX,
    INT64_MIN,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    EraTag,
    MarketId,
    SealViolationError,
    assert_utc_ns_int64,
)

__all__ = [
    "ALL_12_HORIZONS",
    "BINANCE_CLAMP_BOUND",
    "BINANCE_FUNDING_INTERVAL_HOURS",
    "BINANCE_FUNDING_PERIODS_PER_YEAR",
    "BINANCE_INTEREST_RATE_8H",
    "CANONICAL_12_HORIZONS",
    "CONTEXT_FEATURE_NAMES",
    "DEFAULT_EVENT_TYPES",
    "DEFAULT_HAWKES_TAUS_SEC",
    "ERA_ABSENT",
    "ERA_FRESH",
    "ERA_STALE",
    "EXTERNAL_TARGET_IDX",
    "HORIZON_BAND_SPECS",
    "INTRADAY_OVERNIGHT_HORIZONS",
    "MACRO_MULTI_DAY_HORIZONS",
    "NS_PER_DAY",
    "NS_PER_HOUR",
    "NS_PER_SEC",
    "PRE_1992_ERA_CUTOFF_YEAR",
    "ULTRA_SHORT_HORIZONS",
    "HorizonBandSpec",
    "MultiScaleContextResult",
    "MultiScaleContextRouter",
    "MultiScaleContextStreams",
    "ScheduledEventV15",
    "binance_funding_rate_from_premium_fp64",
    "bns_signed_jump_variation_fp64",
    "bvc_volume_clock_toxicity_fp64",
    "coerce_data_mode",
    "cross_asset_causal_lead_lag_fp64",
    "hawkes_causal_intensity_fp64",
    "hawkes_naive_reference_fp64",
    "known_event_calendar_encoder_fp64",
    "overnight_intraday_tug_of_war_fp64",
    "vol_term_structure_and_carry_fp64",
]

# ---------------------------------------------------------------------------
# Canonical Constants, 12-Horizon Superset & Era Honesty Specs
# ---------------------------------------------------------------------------

ALL_12_HORIZONS: tuple[str, ...] = (
    "H_1M",
    "H_5M",
    "H_15M",
    "H_30M",
    "H_1H",
    "H_4H",
    "H_1D",
    "H_O2O",
    "H_1W",
    "H_1MTH",
    "H_3MTH",
    "H_1Y",
)
CANONICAL_12_HORIZONS: tuple[str, ...] = ALL_12_HORIZONS

ULTRA_SHORT_HORIZONS: tuple[str, ...] = ("H_1M", "H_5M", "H_15M", "H_30M")
INTRADAY_OVERNIGHT_HORIZONS: tuple[str, ...] = ("H_1H", "H_4H", "H_1D", "H_O2O")
MACRO_MULTI_DAY_HORIZONS: tuple[str, ...] = ("H_1W", "H_1MTH", "H_3MTH", "H_1Y")

ERA_ABSENT: int = int(EraTag.ERA_ABSENT)  # -1
ERA_STALE: int = int(EraTag.STALE_PIT)  # 0
ERA_FRESH: int = int(EraTag.FRESH)  # 1
EXTERNAL_TARGET_IDX: int = -1  # Reserved solely for explicit cross-market external targets

PRE_1992_ERA_CUTOFF_YEAR: int = 1992

NS_PER_SEC: int = 1_000_000_000
NS_PER_MIN: int = 60 * NS_PER_SEC
NS_PER_HOUR: int = 3_600 * NS_PER_SEC
NS_PER_DAY: int = 86_400 * NS_PER_SEC

DEFAULT_HAWKES_TAUS_SEC: tuple[float, ...] = (300.0, 900.0, 3600.0, 86400.0)
DEFAULT_EVENT_TYPES: tuple[str, ...] = (
    "FOMC",
    "CPI",
    "NFP",
    "OPEX",
    "MONTH_END",
    "QUARTER_END",
    "HALF_DAY",
    "FUNDING_8H",
)

# Official Binance USD-M perpetual funding parameters
BINANCE_FUNDING_INTERVAL_HOURS: int = 8
BINANCE_FUNDING_PERIODS_PER_YEAR: float = 3.0 * 365.0  # 1095 settlements/year
BINANCE_INTEREST_RATE_8H: float = 0.0001  # 0.01% per 8h (0.03% daily)
BINANCE_CLAMP_BOUND: float = 0.0005  # +/- 0.05%

_SQRT_2: float = math.sqrt(2.0)
_HALF_PI: float = 0.5 * math.pi
_EXP_UNDERFLOW_LIMIT: float = 709.0
_EPOCH_1970 = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)


@dataclass(frozen=True, slots=True)
class HorizonBandSpec:
    """Immutable metadata for each horizon in ``ALL_12_HORIZONS``."""

    horizon_code: str
    slot_index: int
    band: str  # "microstructure", "intraday_overnight", "macro_factor"
    duration_sec_equity: int
    duration_sec_crypto: int
    requires_intraday: bool
    forbids_c2c_legacy: bool
    min_era_year_us: int
    min_era_year_cn: int
    min_era_year_crypto: int

    def min_era_year(self, market_id: MarketId) -> int:
        if market_id == MarketId.US_EQ:
            return self.min_era_year_us
        if market_id == MarketId.CN_A:
            return self.min_era_year_cn
        if market_id == MarketId.CRYPTO_24X7:
            return self.min_era_year_crypto
        raise ValueError(f"Unsupported market_id={market_id!r}")


HORIZON_BAND_SPECS: Mapping[str, HorizonBandSpec] = {
    "H_1M": HorizonBandSpec("H_1M", 0, "microstructure", 60, 60, True, True, 1992, 2006, 2017),
    "H_5M": HorizonBandSpec("H_5M", 1, "microstructure", 300, 300, True, True, 1992, 2006, 2017),
    "H_15M": HorizonBandSpec("H_15M", 2, "microstructure", 900, 900, True, True, 1992, 2006, 2017),
    "H_30M": HorizonBandSpec(
        "H_30M", 3, "microstructure", 1800, 1800, True, True, 1992, 2006, 2017
    ),
    "H_1H": HorizonBandSpec(
        "H_1H", 4, "intraday_overnight", 3600, 3600, True, True, 1992, 2006, 2017
    ),
    "H_4H": HorizonBandSpec(
        "H_4H", 5, "intraday_overnight", 14400, 14400, True, True, 1992, 2006, 2017
    ),
    "H_1D": HorizonBandSpec(
        "H_1D", 6, "intraday_overnight", 86400, 86400, False, False, 1926, 1992, 2014
    ),
    "H_O2O": HorizonBandSpec(
        "H_O2O", 7, "intraday_overnight", 86400, 86400, False, True, 1992, 1992, 2014
    ),
    "H_1W": HorizonBandSpec(
        "H_1W", 8, "macro_factor", 5 * 86400, 7 * 86400, False, False, 1926, 1992, 2014
    ),
    "H_1MTH": HorizonBandSpec(
        "H_1MTH", 9, "macro_factor", 21 * 86400, 30 * 86400, False, False, 1926, 1992, 2014
    ),
    "H_3MTH": HorizonBandSpec(
        "H_3MTH", 10, "macro_factor", 63 * 86400, 90 * 86400, False, False, 1926, 1992, 2014
    ),
    "H_1Y": HorizonBandSpec(
        "H_1Y", 11, "macro_factor", 252 * 86400, 365 * 86400, False, False, 1926, 1992, 2014
    ),
}

# Canonical 36 single-unit PhD context channels across all 3 perspectives + calendar sync
CONTEXT_FEATURE_NAMES: tuple[str, ...] = (
    # Perspective 1 — Ultra-Short Microstructure (indices 0..8)
    "hawkes_intensity_5m",
    "hawkes_intensity_15m",
    "hawkes_intensity_60m",
    "hawkes_intensity_1d",
    "bvc_order_imbalance",
    "bvc_vpin_toxicity",
    "bns_signed_jump_var",
    "bns_jump_share",
    "news_impulse_decay",
    # Perspective 2 — Intraday-to-Overnight, Vol/Carry & Market Micro-Regimes (indices 9..21)
    "lps_tug_of_war_spread",
    "lps_opening_gap_ratio",
    "lps_gap_fill_rate",
    "vix_slope_3m_1m",
    "vix_slope_1m_9d",
    "vix_slope_9d_1d",
    "vix_curvature",
    "vvix_zscore",
    "skew_zscore",
    "vrp_matched",
    "crypto_funding_ann_carry",
    "finra_short_vol_ratio",
    "exchange_limit_halt_proximity",
    # Calendar & Cross-Market UTC Synchronization (indices 22..25)
    "event_calendar_proximity",
    "event_post_impulse_decay",
    "cross_asset_loo_lead_shock",
    "cross_asset_loo_vol_spillover",
    # Perspective 3 — Multi-Day to Annual Macro/Factor/Systemic (indices 26..35)
    "yield_curve_slope_10y_2y",
    "credit_spread_oas",
    "pit_macro_innovation_shock",
    "real_rate_pit",
    "shiller_cape_pit4m",
    "factor_term_momentum",
    "factor_crowding_dispersion",
    "rmt_absorption_ratio",
    "mahalanobis_turbulence",
    "delist_p_ruin_hazard",
)

# Per-channel group classification for horizon-band relevance routing
_FEATURE_GROUP_BY_IDX: tuple[str, ...] = (
    "micro",
    "micro",
    "micro",
    "micro",
    "micro",
    "micro",
    "micro",
    "micro",
    "micro",
    "overnight",
    "overnight",
    "overnight",
    "overnight",
    "overnight",
    "overnight",
    "overnight",
    "overnight",
    "overnight",
    "overnight",
    "overnight",
    "overnight",
    "overnight",
    "sync",
    "sync",
    "sync",
    "sync",
    "macro",
    "macro",
    "macro",
    "macro",
    "macro",
    "macro",
    "macro",
    "macro",
    "macro",
    "macro",
)

# Band-to-group relevance routing weights (cleanly emphasizes matched timescale while
# retaining causal conditioning from slower macro/vol regimes without leaking faster ticks)
_BAND_GROUP_WEIGHTS: Mapping[str, Mapping[str, float]] = {
    "microstructure": {"micro": 1.0, "sync": 0.85, "overnight": 0.50, "macro": 0.25},
    "intraday_overnight": {"micro": 0.50, "sync": 1.0, "overnight": 1.0, "macro": 0.60},
    "macro_factor": {"micro": 0.15, "sync": 0.75, "overnight": 0.65, "macro": 1.0},
}


def _utc_ts_ns(year: int, month: int, day: int) -> int:
    """Exact signed int64 UTC midnight nanosecond timestamp (1926..2262)."""
    delta = dt.datetime(year, month, day, tzinfo=dt.UTC) - _EPOCH_1970
    return (delta.days * 86_400 + delta.seconds) * NS_PER_SEC


# Exact market-aware UTC inception timestamps per channel (honest pre-inception ERA_ABSENT=-1)
_CHANNEL_GLOBAL_MIN_TS_NS: Mapping[str, int] = {
    "hawkes_intensity_5m": _utc_ts_ns(1992, 1, 1),
    "hawkes_intensity_15m": _utc_ts_ns(1992, 1, 1),
    "hawkes_intensity_60m": _utc_ts_ns(1992, 1, 1),
    "hawkes_intensity_1d": _utc_ts_ns(1992, 1, 1),
    "bvc_order_imbalance": _utc_ts_ns(1992, 1, 1),
    "bvc_vpin_toxicity": _utc_ts_ns(1992, 1, 1),
    "bns_signed_jump_var": _utc_ts_ns(1992, 1, 1),
    "bns_jump_share": _utc_ts_ns(1992, 1, 1),
    "news_impulse_decay": _utc_ts_ns(1979, 1, 1),
    "lps_tug_of_war_spread": _utc_ts_ns(1992, 1, 1),
    "lps_opening_gap_ratio": _utc_ts_ns(1992, 1, 1),
    "lps_gap_fill_rate": _utc_ts_ns(1992, 1, 1),
    "vix_slope_3m_1m": _utc_ts_ns(2009, 9, 18),  # Exact CBOE VIX3M inception
    "vix_slope_1m_9d": _utc_ts_ns(2011, 1, 4),  # Exact CBOE VIX9D inception
    "vix_slope_9d_1d": _utc_ts_ns(2022, 5, 13),  # Exact CBOE VIX1D inception
    "vix_curvature": _utc_ts_ns(2011, 1, 4),  # Requires VIX9D + VIX3M
    "vvix_zscore": _utc_ts_ns(2006, 3, 6),  # Exact CBOE VVIX inception
    "skew_zscore": _utc_ts_ns(1990, 1, 2),  # Exact CBOE SKEW inception
    "vrp_matched": _utc_ts_ns(1990, 1, 2),  # Exact CBOE VIX inception
    "crypto_funding_ann_carry": _utc_ts_ns(2020, 1, 1),
    "finra_short_vol_ratio": _utc_ts_ns(2009, 8, 3),  # Exact FINRA Reg SHO daily inception
    "exchange_limit_halt_proximity": _utc_ts_ns(1992, 1, 1),
    "event_calendar_proximity": _utc_ts_ns(1926, 1, 1),
    "event_post_impulse_decay": _utc_ts_ns(1926, 1, 1),
    "cross_asset_loo_lead_shock": _utc_ts_ns(1926, 1, 1),
    "cross_asset_loo_vol_spillover": _utc_ts_ns(1926, 1, 1),
    "yield_curve_slope_10y_2y": _utc_ts_ns(1976, 6, 1),  # Exact FRED DGS2 inception
    "credit_spread_oas": _utc_ts_ns(1983, 1, 3),  # Exact FRED DAAA inception
    "pit_macro_innovation_shock": _utc_ts_ns(1964, 1, 1),
    "real_rate_pit": _utc_ts_ns(1947, 1, 1),
    "shiller_cape_pit4m": _utc_ts_ns(1926, 1, 1),
    "factor_term_momentum": _utc_ts_ns(1926, 1, 1),
    "factor_crowding_dispersion": _utc_ts_ns(1926, 1, 1),
    "rmt_absorption_ratio": _utc_ts_ns(1926, 1, 1),
    "mahalanobis_turbulence": _utc_ts_ns(1926, 1, 1),
    "delist_p_ruin_hazard": _utc_ts_ns(1926, 1, 1),
}

_MICROSTRUCTURE_CHANNELS: frozenset[str] = frozenset(
    {
        "hawkes_intensity_5m",
        "hawkes_intensity_15m",
        "hawkes_intensity_60m",
        "hawkes_intensity_1d",
        "bvc_order_imbalance",
        "bvc_vpin_toxicity",
        "bns_signed_jump_var",
        "bns_jump_share",
    }
)

_MARKET_CHANNEL_MIN_TS_NS: Mapping[MarketId, Mapping[str, int]] = {
    MarketId.US_EQ: {},
    MarketId.CN_A: {
        **{ch: _utc_ts_ns(2006, 1, 1) for ch in _MICROSTRUCTURE_CHANNELS},
        "factor_term_momentum": _utc_ts_ns(1993, 1, 1),
        "factor_crowding_dispersion": _utc_ts_ns(1993, 1, 1),
        "rmt_absorption_ratio": _utc_ts_ns(1992, 1, 1),
        "mahalanobis_turbulence": _utc_ts_ns(1992, 1, 1),
        "cross_asset_loo_lead_shock": _utc_ts_ns(1992, 1, 1),
        "cross_asset_loo_vol_spillover": _utc_ts_ns(1992, 1, 1),
    },
    MarketId.CRYPTO_24X7: {
        **{ch: _utc_ts_ns(2017, 1, 1) for ch in _MICROSTRUCTURE_CHANNELS},
        "lps_tug_of_war_spread": _utc_ts_ns(2014, 1, 1),
        "lps_opening_gap_ratio": _utc_ts_ns(2014, 1, 1),
        "lps_gap_fill_rate": _utc_ts_ns(2014, 1, 1),
        "exchange_limit_halt_proximity": _utc_ts_ns(2014, 1, 1),
        "factor_term_momentum": _utc_ts_ns(2014, 1, 1),
        "factor_crowding_dispersion": _utc_ts_ns(2014, 1, 1),
        "rmt_absorption_ratio": _utc_ts_ns(2014, 1, 1),
        "mahalanobis_turbulence": _utc_ts_ns(2014, 1, 1),
        "cross_asset_loo_lead_shock": _utc_ts_ns(2014, 1, 1),
        "cross_asset_loo_vol_spillover": _utc_ts_ns(2014, 1, 1),
    },
}


def _channel_inception_ts_ns(ch_name: str, market_id: MarketId) -> int:
    """Return exact market-aware UTC inception timestamp for a canonical context channel."""
    base_ts = _CHANNEL_GLOBAL_MIN_TS_NS[ch_name]
    mkt_ts = _MARKET_CHANNEL_MIN_TS_NS.get(market_id, {}).get(ch_name, base_ts)
    return max(base_ts, mkt_ts)


# Minimum full session duration required before an unclocked open timestamp can confirm EOD close
_MIN_SESSION_CLOSE_DURATION_NS: Mapping[MarketId, int] = {
    MarketId.US_EQ: 7 * NS_PER_HOUR,  # 6.5h regular session + 30m margin
    MarketId.CN_A: 6 * NS_PER_HOUR,  # 5.5h regular session + 30m margin
    MarketId.CRYPTO_24X7: NS_PER_DAY,  # Full 24h continuous daily bar
}


# ---------------------------------------------------------------------------
# Bare-Metal FP64 Compensated Numerics & Seal Guards
# ---------------------------------------------------------------------------


def _neumaier_sum_1d(values: np.ndarray | Sequence[float]) -> float:
    """Neumaier (1974) compensated summation in IEEE binary64."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    total = 0.0
    comp = 0.0
    for val in arr:
        v = float(val)
        if not math.isfinite(v):
            continue
        t = total + v
        if abs(total) >= abs(v):
            comp += (total - t) + v
        else:
            comp += (v - t) + total
        total = t
    return total + comp


def _neumaier_prefix_suffix_1d(
    values: np.ndarray,
    valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exclusive ``O(N)`` FP64 Neumaier prefix & suffix sums (bit-exact ``ex-i`` LOO).

    ``values[i]`` NEVER enters ``pref[i]`` or ``suff[i]``, guaranteeing literal
    ``0.000e+00`` self-perturbation invariance even if ``|values[i]| >> sum_{j!=i} |values[j]|``.
    """
    n = values.shape[0]
    pref = np.zeros(n, dtype=np.float64)
    suff = np.zeros(n, dtype=np.float64)
    if n <= 1:
        return pref, suff

    s = 0.0
    c = 0.0
    for i in range(n):
        pref[i] = s + c
        if valid[i]:
            v = float(values[i])
            t = s + v
            if abs(s) >= abs(v):
                c += (s - t) + v
            else:
                c += (v - t) + s
            s = t

    s = 0.0
    c = 0.0
    for i in range(n - 1, -1, -1):
        suff[i] = s + c
        if valid[i]:
            v = float(values[i])
            t = s + v
            if abs(s) >= abs(v):
                c += (s - t) + v
            else:
                c += (v - t) + s
            s = t
    return pref, suff


def _ldexp_power_of_two_scalar(val: float, exp_shift: int) -> float:
    """Exact multi-step power-of-2 scaling ``val * 2**exp_shift`` (0 ULP, subnormal-safe)."""
    if val == 0.0 or not math.isfinite(val) or exp_shift == 0:
        return val
    out = float(val)
    rem = int(exp_shift)
    if out == 0.0 or not math.isfinite(out):
        return out
    if rem < -2200:
        return 0.0
    if rem > 2200:
        return math.copysign(math.inf, out)
    try:
        # Single-step C math.ldexp avoids intermediate subnormal double-rounding!
        return math.ldexp(out, rem)
    except OverflowError:
        return math.copysign(math.inf, val)


def _ldexp_power_of_two_array(arr: np.ndarray, exp_shift: int) -> np.ndarray:
    """Exact multi-step power-of-2 array scaling ``arr * 2**exp_shift`` (0 ULP, subnormal-safe)."""
    out = np.asarray(arr, dtype=np.float64).copy()
    if out.size == 0 or exp_shift == 0:
        return out
    rem = int(exp_shift)
    if rem < -2200:
        return np.where(np.isfinite(out), 0.0, out)
    if rem > 2200:
        return np.where(~np.isfinite(out) | (out == 0.0), out, np.copysign(np.inf, out))
    while rem > 512:
        out = np.ldexp(out, 512)
        rem -= 512
    while rem < -512:
        out = np.ldexp(out, -512)
        rem += 512
    return np.ldexp(out, rem)


_LN2: float = math.log(2.0)
_LN2_HI: float = 0.6931471803691238
_LN2_LO: float = 1.9082149292705877e-10


def _as_float64_masked_to_nan(values: Any) -> np.ndarray:
    """Convert numeric payload to float64, filling MaskedArray & masked-sequence cells with NaN."""
    if isinstance(values, np.ma.MaskedArray):
        mask = np.ma.getmaskarray(values)
        data = np.asarray(values.data)
        if data.dtype == object:
            out = np.full(data.shape, np.nan, dtype=np.float64)
            for idx in np.ndindex(data.shape):
                if not bool(mask[idx]):
                    elem = data[idx]
                    out[idx] = math.nan if elem is np.ma.masked else float(elem)
            return out
        out = np.asarray(data, dtype=np.float64).copy()
        out[mask] = np.nan
        return out
    if isinstance(values, Sequence) and not isinstance(values, (str, bytes, bytearray)):

        def _clean_seq(seq: Any) -> Any:
            if seq is np.ma.masked:
                return math.nan
            if isinstance(seq, np.ma.MaskedArray):
                return _as_float64_masked_to_nan(seq)
            if isinstance(seq, (list, tuple)):
                return [_clean_seq(x) for x in seq]
            return seq

        return np.asarray(_clean_seq(values), dtype=np.float64)
    return np.asarray(values, dtype=np.float64)


def _fraction_to_fp64_safe(q: Fraction) -> float:
    """Convert exact Fraction to float64 without secondary OverflowError on sign extraction."""
    try:
        return float(q)
    except OverflowError:
        return math.inf if q > 0 else -math.inf


def _fraction_to_mant_exp(q: Fraction) -> tuple[float, int]:
    """Convert non-negative exact Fraction into normalized ``(mantissa, exp)`` without underflow."""
    if q <= 0:
        return 0.0, 0
    shift = q.numerator.bit_length() - q.denominator.bit_length()
    if shift > 0:
        norm = float(q / (1 << shift))
    elif shift < 0:
        norm = float(q * (1 << (-shift)))
    else:
        norm = float(q)
    m, dm = math.frexp(norm)
    return m, shift + dm


def _fraction_mul_float_to_fp64(q: Fraction, factor: float) -> float:
    """Compute ``float(q) * factor`` via power-of-2 bit-length normalization (no under/overflow)."""
    if q == 0 or factor == 0.0:
        return 0.0
    if not math.isfinite(factor):
        return math.copysign(factor, 1.0 if q > 0 else -1.0)
    sign = -1.0 if q < 0 else 1.0
    m, e = _fraction_to_mant_exp(abs(q))
    mf, ef = math.frexp(factor)
    return sign * _ldexp_power_of_two_scalar(m * mf, e + ef)


def _scale_mul_mant_exp(m: float, e: int, factor: float) -> tuple[float, int]:
    """Multiply non-negative ``(m * 2**e) * factor`` in scaled ``(mant, exp)`` form."""
    if m <= 0.0 or factor <= 0.0:
        return 0.0, 0
    mf, ef = math.frexp(factor)
    m_out, dm = math.frexp(m * mf)
    return m_out, e + ef + dm


def _scale_add_mant_exp(m1: float, e1: int, m2: float, e2: int) -> tuple[float, int]:
    """Add two non-negative scaled numbers ``m1*2**e1 + m2*2**e2`` in ``(mant, exp)`` form."""
    if m1 <= 0.0:
        return (m2, e2) if m2 > 0.0 else (0.0, 0)
    if m2 <= 0.0:
        return m1, e1
    if e1 >= e2:
        tot = m1 + _ldexp_power_of_two_scalar(m2, e2 - e1)
        m_out, dm = math.frexp(tot)
        return m_out, e1 + dm
    tot = m2 + _ldexp_power_of_two_scalar(m1, e1 - e2)
    m_out, dm = math.frexp(tot)
    return m_out, e2 + dm


def _scale_mul_fp64(m: float, e: int, factor: float) -> float:
    """Compute ``(m * 2**e) * factor`` directly in scaled exponent form before float64 rounding."""
    if m == 0.0 or factor == 0.0:
        return 0.0
    if not math.isfinite(factor):
        return math.copysign(factor, m)
    mf, ef = math.frexp(factor)
    return _ldexp_power_of_two_scalar(m * mf, e + ef)


def _hawkes_scaled_lag_fp64(t_hi: float, t_lo: float, tau: float) -> float:
    """Compute ``(t_hi - t_lo) / tau`` safely even when ``t_hi - t_lo`` overflows binary64."""
    dt = t_hi - t_lo
    if math.isfinite(dt):
        return dt / tau
    q_hi = t_hi / tau
    q_lo = t_lo / tau
    if math.isfinite(q_hi) and math.isfinite(q_lo):
        return q_hi - q_lo
    try:
        return float((Fraction(t_hi) - Fraction(t_lo)) / Fraction(tau))
    except OverflowError:
        return math.inf


def _exact_finite_sum_fp64(values: Sequence[float] | np.ndarray) -> float:
    """Exact overflow-safe sum of finite binary64 floats (Shewchuk fsum + Fraction fallback)."""
    fin = [float(x) for x in values if math.isfinite(float(x))]
    if not fin:
        return 0.0
    try:
        return math.fsum(fin)
    except OverflowError:
        tot_q = sum((Fraction(x) for x in fin), Fraction(0))
        return _fraction_to_fp64_safe(tot_q)


def _sum_signed_scaled_fp64(terms: Sequence[tuple[float, float, int]]) -> float:
    """Sum signed scaled ``(sign, m, e)`` terms at common ``e_max`` preserving ``±inf``/``NaN``."""
    if not terms:
        return 0.0
    pos_inf = False
    neg_inf = False
    finite_terms: list[tuple[float, float, int]] = []
    for sign, m, e in terms:
        if math.isnan(m) or math.isnan(sign):
            return math.nan
        if m == 0.0:
            continue
        if math.isinf(m):
            if sign > 0.0:
                pos_inf = True
            else:
                neg_inf = True
        else:
            finite_terms.append((sign, m, e))
    if pos_inf and neg_inf:
        return math.nan
    if pos_inf:
        return math.inf
    if neg_inf:
        return -math.inf
    if not finite_terms:
        return 0.0
    e_max = max(e for _, _, e in finite_terms)
    norm_vals = [sign * _ldexp_power_of_two_scalar(m, e - e_max) for sign, m, e in finite_terms]
    tot_norm = _exact_finite_sum_fp64(norm_vals)
    if tot_norm == 0.0:
        return 0.0
    return _ldexp_power_of_two_scalar(tot_norm, e_max)


def _decay_scaled_fp64(
    acc: float,
    scale_e: int,
    u: float,
    *,
    u_exact_q: Fraction | None = None,
) -> tuple[float, int]:
    """Compute ``(acc * 2**scale_e) * exp(-u)`` as full-53-bit normalized ``(mant, exp)``."""
    if acc <= 0.0:
        return 0.0, 0
    if not math.isfinite(u):
        if math.isnan(u):
            return math.nan, 0
        return (0.0, 0) if u > 0.0 else (math.inf, 0)
    m0, e0 = math.frexp(acc)
    eff_e = scale_e + e0
    if u == 0.0:
        return m0, eff_e
    neg_ratio = -u / _LN2
    if not math.isfinite(neg_ratio):
        return (0.0, 0) if u > 0.0 else (math.inf, 0)
    q = int(math.floor(neg_ratio))
    # Below -2200 even multiplying by alpha <= DBL_MAX (2**1024) underflows strictly to 0.0!
    if eff_e + q < -2200:
        return 0.0, 0
    if eff_e + q > 2200:
        return math.inf, 0
    r = (-u - float(q) * _LN2_HI) - float(q) * _LN2_LO
    val = m0 * math.exp(r)
    m, e = math.frexp(val)
    e_out = eff_e + q + e
    # Never flush prematurely to subnormal binary64! Only resolve exact power-of-2 boundary
    # ties (m == 0.5, e.g. u=2*math.log(2.0)) in 80-digit Decimal while keeping full 53-bit m!
    if m == 0.5 and abs(u) < 1e6:
        uq = u_exact_q if u_exact_q is not None else Fraction(u)
        with localcontext() as ctx:
            ctx.prec = 80
            u_dec = Decimal(uq.numerator) / Decimal(uq.denominator)
            r_dec = -u_dec - Decimal(q) * Decimal(2).ln()
            val_dec = Decimal(m0) * r_dec.exp()
            half_scaled = Decimal(2) ** (e - 1)
            if val_dec > half_scaled:
                m = math.nextafter(0.5, 1.0)
            elif val_dec < half_scaled:
                m = math.nextafter(1.0, 0.0)
                e_out -= 1
    return m, e_out


def _mul_exp_neg_fp64(val: float, u: float, *, u_exact_q: Fraction | None = None) -> float:
    """Compute ``val * exp(-u)`` continuously across ``u in [-inf, +inf]`` & ``2^-1074..2^1023``."""
    if val == 0.0 or not math.isfinite(val):
        return 0.0 if val == 0.0 else val
    if not math.isfinite(u):
        if math.isnan(u):
            return math.nan
        return 0.0 if u > 0.0 else math.copysign(math.inf, val)
    if u == 0.0:
        return val
    m, e = _decay_scaled_fp64(abs(val), 0, u, u_exact_q=u_exact_q)
    return math.copysign(_ldexp_power_of_two_scalar(m, e), val)


def _welford_mean_std_var_1d(
    values: np.ndarray | Sequence[float],
    *,
    ddof: int = 1,
) -> tuple[int, float, float, float]:
    """Shift- & scale-invariant FP64 Welford returning ``(count, mean, std, var)``.

    Computes unscaled exact mean via ``_exact_finite_sum_fp64`` (preserving cancellation
    residuals even on ``[2**500, 2**-600, -2**500] -> 2**-600/3``!) and scales ``std``
    directly by ``2**(pre_exp + d_exp)`` so representable standard deviations NEVER overflow
    via intermediate ``var = scale**2`` (e.g. ``VVIX = [1, 2**600, 1]``).
    """
    arr = _as_float64_masked_to_nan(values).ravel()
    fin = arr[np.isfinite(arr)]
    count = int(fin.size)
    if count == 0:
        return 0, float("nan"), float("nan"), float("nan")
    if count == 1:
        x0 = float(fin[0])
        return (1, x0, 0.0, 0.0) if ddof == 0 else (1, x0, float("nan"), float("nan"))

    # Exact unscaled mean via Fraction (preserves [2**53, 1, 0] -> 3002399751580331,
    # [2**500, 2**-600, -2**500] -> 2**-600/3, AND [2**1023]*3 -> 2**1023!)
    tot_q = sum((Fraction(float(x)) for x in fin), Fraction(0))
    mean_val = _fraction_to_fp64_safe(tot_q / count)
    if count <= ddof:
        return count, mean_val, float("nan"), float("nan")

    max_abs_x = float(np.max(np.abs(fin)))
    pre_exp = 0
    if max_abs_x > 1e150:
        _, pre_exp = math.frexp(max_abs_x)
        work = _ldexp_power_of_two_array(fin, -pre_exp)
    else:
        work = fin

    # Anchor to first finite observation for exact +2^53 shift-invariant variance & std
    anchor = float(work[0])
    shifted = work - anchor
    max_abs_d = float(np.max(np.abs(shifted)))
    if max_abs_d == 0.0:
        return count, mean_val, 0.0, 0.0

    _, d_exp = math.frexp(max_abs_d)
    scaled = _ldexp_power_of_two_array(shifted, -d_exp)

    mean_s = 0.0
    m2_s = 0.0
    for idx in range(count):
        v = float(scaled[idx])
        delta = v - mean_s
        mean_s += delta / float(idx + 1)
        delta2 = v - mean_s
        m2_s += delta * delta2

    var_s = max(0.0, m2_s / float(count - ddof))
    std_val = _ldexp_power_of_two_scalar(math.sqrt(var_s), pre_exp + d_exp)
    var_val = _ldexp_power_of_two_scalar(var_s, 2 * (pre_exp + d_exp))
    return count, mean_val, std_val, var_val


def _welford_mean_var_1d(
    values: np.ndarray | Sequence[float],
    *,
    ddof: int = 1,
) -> tuple[int, float, float]:
    """Shift- & scale-invariant FP64 Welford (1962) mean & variance (2^-1074..1e300, +2^53 safe)."""
    cnt, mu, _sd, var = _welford_mean_std_var_1d(values, ddof=ddof)
    return cnt, mu, var


def _welford_corr_1d(
    x: np.ndarray,
    y: np.ndarray,
    *,
    min_obs: int = 4,
    eps: float = 1e-12,
) -> float:
    """Affine-invariant FP64 Welford/Pebay Pearson correlation (2^-1074..1e300, +2^53 safe)."""
    n = min(x.shape[0], y.shape[0])
    if n < min_obs:
        return float("nan")
    xv = np.asarray(x[:n], dtype=np.float64)
    yv = np.asarray(y[:n], dtype=np.float64)
    mask = np.isfinite(xv) & np.isfinite(yv)
    count = int(mask.sum())
    if count < min_obs:
        return float("nan")
    xf = xv[mask]
    yf = yv[mask]

    def _normalize_axis(arr: np.ndarray) -> np.ndarray | None:
        m_abs = float(np.max(np.abs(arr)))
        w = _ldexp_power_of_two_array(arr, -math.frexp(m_abs)[1]) if m_abs > 1e150 else arr
        d = w - float(w[0])
        md = float(np.max(np.abs(d)))
        if md == 0.0:
            return None
        return _ldexp_power_of_two_array(d, -math.frexp(md)[1])

    xs = _normalize_axis(xf)
    ys = _normalize_axis(yf)
    if xs is None or ys is None:
        return 0.0

    mx = 0.0
    my = 0.0
    m2x = 0.0
    m2y = 0.0
    cxy = 0.0
    for i in range(count):
        vx = float(xs[i])
        vy = float(ys[i])
        dx = vx - mx
        dy = vy - my
        inv_c = 1.0 / float(i + 1)
        mx += dx * inv_c
        my += dy * inv_c
        dx2 = vx - mx
        dy2 = vy - my
        m2x += dx * dx2
        m2y += dy * dy2
        cxy += dx * dy2
    denom = math.sqrt(max(0.0, m2x) * max(0.0, m2y))
    if denom <= eps:
        return 0.0
    return max(-1.0, min(1.0, cxy / denom))


def _rolling_lagged_welford_mean_std(
    values: np.ndarray,
    window: int,
    *,
    min_obs: int = 5,
    ddof: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly lagged rolling ``[max(0, t - window), t - 1]`` Welford mean & std.

    Index ``t`` NEVER observes ``values[t]`` or any ``values[s]`` for ``s > t``.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D array, got shape {arr.shape}")
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    t_len = arr.shape[0]
    mu_out = np.full(t_len, np.nan, dtype=np.float64)
    sd_out = np.full(t_len, np.nan, dtype=np.float64)
    req = max(min_obs, ddof + 1)
    for t in range(1, t_len):
        lo = max(0, t - window)
        cnt, mu, sd, _var = _welford_mean_std_var_1d(arr[lo:t], ddof=ddof)
        if cnt >= req and math.isfinite(sd):
            mu_out[t] = mu
            sd_out[t] = sd
    return mu_out, sd_out


def _standard_normal_cdf_fp64(z: float) -> float:
    """Exact overflow-free IEEE FP64 standard normal CDF ``Phi(z)`` preserving subnormal tails."""
    if math.isnan(z):
        return 0.5
    if z >= 38.0:
        return 1.0
    return 0.5 * math.erfc(-z / _SQRT_2)


def _standard_normal_sf_fp64(z: float) -> float:
    """Exact IEEE FP64 standard normal survival function ``1 - Phi(z) = Phi(-z)``."""
    if math.isnan(z):
        return 0.5
    if z <= -38.0:
        return 1.0
    return 0.5 * math.erfc(z / _SQRT_2)


def _mul_normal_tail_fp64(vol: float, z: float, *, upper: bool) -> float:
    """Compute ``vol * Phi(-z)`` (``upper=True``) or ``vol * Phi(z)`` without extreme underflow."""
    if vol <= 0.0 or not math.isfinite(vol):
        return 0.0
    if math.isnan(z):
        return 0.5 * vol
    # Asymptotic Mills-ratio expansion is accurate to < 1e-15 for |z| > 37, avoiding tail
    # underflow BEFORE multiplication by large volumes (e.g. z=40, vol=2**1023 -> 3.286e-42)!
    if (upper and z > 37.0) or ((not upper) and z < -37.0):
        x = abs(z)
        if not math.isfinite(x):
            return 0.0
        inv_x2 = 1.0 / (x * x)
        series = 1.0 + inv_x2 * (
            -1.0 + inv_x2 * (3.0 + inv_x2 * (-15.0 + inv_x2 * (105.0 - 945.0 * inv_x2)))
        )
        coeff = (vol / (math.sqrt(2.0 * math.pi) * x)) * series
        return _mul_exp_neg_fp64(coeff, 0.5 * x * x)
    prob = _standard_normal_sf_fp64(z) if upper else _standard_normal_cdf_fp64(z)
    return vol * prob


def _safe_exp_neg(arg: float) -> float:
    """Underflow-safe ``exp(-arg)`` for ``arg >= 0`` preserving representable subnormal tails."""
    if arg <= 0.0:
        return 1.0
    if not math.isfinite(arg):
        return 0.0
    m, e = _decay_scaled_fp64(1.0, 0, arg)
    return _ldexp_power_of_two_scalar(m, e)


def _safe_log_ratio_fp64(num: float, den: float) -> float:
    """Overflow/underflow-free & near-equal-exact ``log(num / den)`` for positive binary64."""
    if not (math.isfinite(num) and math.isfinite(den) and num > 0.0 and den > 0.0):
        return float("nan")
    if num == den:
        return 0.0
    ratio = num / den
    if 0.5 <= ratio <= 2.0:
        # Sterbenz's lemma: (num - den) is EXACT in IEEE 754 -> full precision near ratio == 1!
        return math.log1p((num - den) / den)
    if 1e-300 <= ratio <= 1e300:
        return math.log(ratio)
    return math.log(num) - math.log(den)


_MODE_A_LABELS: frozenset[str] = frozenset({"MODE_A_PRE2024", "RESEARCH_HISTORICAL"})
_MODE_B_LABELS: frozenset[str] = frozenset({"MODE_B_LIVE_T0", "LIVE_PRODUCTION"})
_RECOGNIZED_DATA_MODE_ENUM_QUALNAMES: frozenset[tuple[str, str]] = frozenset(
    {
        ("mars_titan.v15.contracts.types", "DataMode"),
        ("mars_titan.v15.families.dataset_era_adapter", "DataMode"),
    }
)
_RECOGNIZED_MARKET_ID_ENUM_QUALNAMES: frozenset[tuple[str, str]] = frozenset(
    {
        ("mars_titan.v15.contracts.types", "MarketId"),
        ("mars_titan.v15.families.dataset_era_adapter", "MarketId"),
    }
)


def coerce_data_mode(data_mode: DataMode | Enum | str | int) -> DataMode:
    """Normalize supported V15 ``DataMode`` values strictly and fail-closed.

    Accepts ONLY:
    - ``mars_titan.v15.contracts.types.DataMode``
    - ``mars_titan.v15.families.dataset_era_adapter.DataMode``
    - Exact ``str`` in ``{"MODE_A_PRE2024", "RESEARCH_HISTORICAL", "MODE_B_LIVE_T0",
      "LIVE_PRODUCTION"}`` (case-insensitive)
    - Exact ``int`` (``type(x) is int``) in ``{0, 1}``

    Explicitly rejects ANY unrelated ``enum.Enum`` subclass (e.g. ``MarketId.US_EQ == 1``),
    ``bool``, ``None``, unknown strings, or out-of-range integers.
    """
    if isinstance(data_mode, DataMode):
        return data_mode
    if isinstance(data_mode, Enum):
        cls = type(data_mode)
        if (cls.__module__, cls.__qualname__) not in _RECOGNIZED_DATA_MODE_ENUM_QUALNAMES:
            raise TypeError(
                f"Unrecognized Enum type for data_mode: {cls.__module__}.{cls.__qualname__} "
                f"(value={data_mode!r}); expected contracts/families DataMode"
            )
        name_u = str(data_mode.name).strip().upper()
        if name_u in _MODE_A_LABELS:
            return DataMode.MODE_A_PRE2024
        if name_u in _MODE_B_LABELS:
            return DataMode.MODE_B_LIVE_T0
        raise ValueError(f"Unsupported DataMode member: {data_mode!r}")
    if type(data_mode) is str:
        key = data_mode.strip().upper()
        if key in _MODE_A_LABELS:
            return DataMode.MODE_A_PRE2024
        if key in _MODE_B_LABELS:
            return DataMode.MODE_B_LIVE_T0
        raise ValueError(f"Unknown data_mode string: {data_mode!r}")
    if type(data_mode) is int:
        if data_mode in (0, 1):
            return DataMode(data_mode)
        raise ValueError(f"Unknown data_mode integer: {data_mode!r}")
    raise TypeError(f"Unsupported data_mode type: {type(data_mode).__name__}")


def _validate_strict_signed_int_elem(elem: Any, name: str) -> int:
    """Validate a single scalar timestamp/index is an exact signed int in [INT64_MIN, INT64_MAX]."""
    if isinstance(elem, bool) or isinstance(
        elem, (np.bool_, np.unsignedinteger, np.timedelta64, np.datetime64)
    ):
        raise TypeError(
            f"{name} contains non-signed-integer element {elem!r} ({type(elem).__name__})"
        )
    if not isinstance(elem, (int, np.signedinteger)):
        raise TypeError(f"{name} contains non-integer element {elem!r} ({type(elem).__name__})")
    iv = int(elem)
    if iv < INT64_MIN or iv > INT64_MAX:
        raise ValueError(f"{name} element {iv} overflows signed int64")
    return iv


def _validate_nested_signed_int_seq(seq: Any, name: str) -> None:
    """Recursively validate Python sequence/memoryview/ndarray elements BEFORE np.asarray."""
    if isinstance(seq, np.ma.MaskedArray):
        raise TypeError(f"{name} must not be a MaskedArray; resolve masks explicitly")
    if isinstance(seq, memoryview):
        if seq.format not in ("b", "h", "i", "l", "q"):
            raise TypeError(
                f"{name} memoryview format {seq.format!r} is not a signed integer format"
            )
        return
    if isinstance(seq, np.ndarray):
        if seq.dtype.kind == "i":
            return
        if seq.dtype.kind == "O":
            for elem in seq.ravel():
                _validate_strict_signed_int_elem(elem, name)
            return
        raise TypeError(
            f"{name} must have signed integer dtype (kind=='i'), "
            f"got {seq.dtype} (kind={seq.dtype.kind!r})"
        )
    if isinstance(seq, Sequence) and not isinstance(seq, (str, bytes, bytearray)):
        if hasattr(seq, "typecode") and seq.typecode not in ("b", "h", "i", "l", "q"):
            raise TypeError(f"{name} array typecode {seq.typecode!r} is not a signed integer type")
        for item in seq:
            if isinstance(item, (Sequence, np.ndarray, memoryview)) and not isinstance(
                item, (str, bytes, bytearray)
            ):
                _validate_nested_signed_int_seq(item, name)
            else:
                _validate_strict_signed_int_elem(item, name)
        return
    _validate_strict_signed_int_elem(seq, name)


def _to_strict_int64_ts_array(
    ts_ns: np.ndarray | Sequence[int],
    name: str,
) -> np.ndarray:
    """Strictly convert signed integer timestamps to ``int64`` (rejects MaskedArray/bool/uint/td).

    Accepts ONLY:
    - Unmasked NumPy signed integer arrays (``dtype.kind == "i"``), explicitly rejecting
      ``np.ma.MaskedArray``, ``timedelta64`` (``kind == "m"``), ``datetime64`` (``kind == "M"``),
      ``uint*`` (``kind == "u"``), ``bool`` (``kind == "b"``), and ``float*`` (``kind == "f"``).
    - Python sequences whose elements are validated BEFORE ``np.asarray`` promotion
      (so ``[True, t + 1]`` raises ``TypeError`` instead of coercing ``True -> 1``!).
    """
    if isinstance(ts_ns, np.ma.MaskedArray):
        raise TypeError(f"{name} must not be a MaskedArray; resolve masks explicitly")
    if not isinstance(ts_ns, np.ndarray):
        _validate_nested_signed_int_seq(ts_ns, name)
        arr = np.asarray(ts_ns)
        if arr.size == 0:
            return np.empty(arr.shape, dtype=np.int64)
        return arr.astype(np.int64, copy=False)

    arr = ts_ns
    if arr.dtype.kind == "i":
        return arr.astype(np.int64, copy=False)
    if arr.dtype.kind == "O":
        flat_vals = [_validate_strict_signed_int_elem(elem, name) for elem in arr.ravel()]
        return np.array(flat_vals, dtype=np.int64).reshape(arr.shape)
    raise TypeError(
        f"{name} must have signed integer dtype (kind=='i'), "
        f"got {arr.dtype} (kind={arr.dtype.kind!r})"
    )


def _assert_mode_a_ts_array(
    ts_ns: np.ndarray | Sequence[int],
    data_mode: DataMode | Enum | str | int,
    name: str,
) -> np.ndarray:
    """Validate int64 UTC ns array and enforce fail-closed Mode A ``< 2024-01-01`` seal."""
    mode = coerce_data_mode(data_mode)
    arr64 = _to_strict_int64_ts_array(ts_ns, name)
    if arr64.size == 0:
        return arr64
    min_ts = int(arr64.min())
    max_ts = int(arr64.max())
    if min_ts < EARLIEST_VALID_TS_NS:
        raise ValueError(f"{name} min={min_ts} precedes EARLIEST_VALID_TS_NS")
    if mode == DataMode.MODE_A_PRE2024 and max_ts >= SEAL_CUTOFF_TS_NS:
        raise SealViolationError(
            f"{name} max={max_ts} violates Mode A pre-2024 seal (< {SEAL_CUTOFF_TS_NS})"
        )
    return arr64


def _coerce_market_id(market_id: MarketId | Enum | int | str) -> MarketId:
    if isinstance(market_id, MarketId):
        return market_id
    if isinstance(market_id, Enum):
        cls = type(market_id)
        if (cls.__module__, cls.__qualname__) not in _RECOGNIZED_MARKET_ID_ENUM_QUALNAMES:
            raise TypeError(
                f"Unrecognized Enum type for market_id: {cls.__module__}.{cls.__qualname__} "
                f"(value={market_id!r}); expected contracts/families MarketId"
            )
        return MarketId(int(market_id.value))
    if type(market_id) is str:
        key = market_id.strip().upper()
        aliases = {
            "US": MarketId.US_EQ,
            "US_EQ": MarketId.US_EQ,
            "CN": MarketId.CN_A,
            "CN_A": MarketId.CN_A,
            "CRYPTO": MarketId.CRYPTO_24X7,
            "CRYPTO_24X7": MarketId.CRYPTO_24X7,
        }
        if key in aliases:
            return aliases[key]
        raise ValueError(f"Unknown market_id string: {market_id!r}")
    if type(market_id) is int:
        return MarketId(market_id)
    raise TypeError(f"Unsupported market_id type: {type(market_id).__name__}")


def _utc_datetime_from_ns(ts_ns: int) -> dt.datetime:
    """Exact signed-int64 UTC nanosecond -> timezone-aware UTC datetime (1926..2262)."""
    sec, rem_ns = divmod(int(ts_ns), NS_PER_SEC)
    return _EPOCH_1970 + dt.timedelta(seconds=sec, microseconds=rem_ns // 1000)


# ---------------------------------------------------------------------------
# 1. Perspective 1: Multi-Scale Hawkes Recursion & BNS Signed Jump Variation
# ---------------------------------------------------------------------------


def _real_scalar_to_exact_fraction(elem: Any, idx: int) -> Fraction:
    """Convert a strict real numeric scalar to exact Fraction (rejecting str/bool/complex)."""
    if isinstance(
        elem,
        (
            bool,
            np.bool_,
            np.timedelta64,
            np.datetime64,
            np.ma.MaskedArray,
            str,
            bytes,
            bytearray,
            complex,
        ),
    ):
        raise TypeError(f"event_times_sec[{idx}] has invalid type {type(elem).__name__}")
    if isinstance(elem, np.complexfloating):
        raise TypeError(f"event_times_sec[{idx}] has invalid complex type {type(elem).__name__}")
    if isinstance(elem, Fraction):
        return elem
    if isinstance(elem, Decimal):
        if not elem.is_finite():
            raise ValueError("event_times_sec must contain only finite timestamps")
        return Fraction(elem)
    if isinstance(elem, (int, np.integer)) and not isinstance(
        elem, (bool, np.bool_, np.timedelta64, np.datetime64)
    ):
        return Fraction(int(elem))
    if isinstance(elem, np.longdouble) and np.finfo(np.longdouble).nmant > 52:
        if not np.isfinite(elem):
            raise ValueError("event_times_sec must contain only finite timestamps")
        if elem == 0:
            return Fraction(0)
        sign = -1 if elem < 0 else 1
        m_ld, e_ld = np.frexp(abs(elem))
        nm = int(np.finfo(np.longdouble).nmant) + 1
        m_int = int(np.ldexp(m_ld, nm))
        exp_net = int(e_ld) - nm
        if exp_net >= 0:
            return Fraction(sign * (m_int << exp_net), 1)
        return Fraction(sign * m_int, 1 << (-exp_net))
    if isinstance(elem, (float, np.floating)):
        fv = float(elem)
        if not math.isfinite(fv):
            raise ValueError("event_times_sec must contain only finite timestamps")
        return Fraction(fv)
    raise TypeError(f"event_times_sec[{idx}] has unsupported type {type(elem).__name__}")


def _parse_hawkes_exact_times(event_times_sec: Any) -> list[Fraction]:
    """Validate strict numeric types, finiteness, and exact rational monotonicity BEFORE cast."""
    if isinstance(event_times_sec, np.ma.MaskedArray):
        raise TypeError("event_times_sec must not be a MaskedArray; resolve masks explicitly")
    if isinstance(event_times_sec, (str, bytes, bytearray)):
        raise TypeError("event_times_sec must be a 1D numeric sequence")
    if isinstance(event_times_sec, np.ndarray):
        if event_times_sec.ndim != 1:
            raise ValueError(f"event_times_sec must be 1D, got shape {event_times_sec.shape}")
        if event_times_sec.dtype.kind not in ("i", "u", "f", "O"):
            raise TypeError(f"event_times_sec has unsupported dtype {event_times_sec.dtype}")
        raw_seq: Any = event_times_sec
    else:
        raw_seq = list(event_times_sec)

    out_q: list[Fraction] = []
    prev_q: Fraction | None = None
    for idx, elem in enumerate(raw_seq):
        q_val = _real_scalar_to_exact_fraction(elem, idx)
        # Ensure timestamp is finite in binary64 too (consistent with float64 domain)
        if not math.isfinite(_fraction_to_fp64_safe(q_val)):
            raise ValueError("event_times_sec must contain only finite timestamps")
        if prev_q is not None and q_val < prev_q:
            raise ValueError("event_times_sec must be monotonic non-decreasing")
        prev_q = q_val
        out_q.append(q_val)
    return out_q


def hawkes_causal_intensity_fp64(
    event_times_sec: np.ndarray | Sequence[float],
    marks: np.ndarray | Sequence[float] | None = None,
    *,
    taus_sec: Sequence[float] = DEFAULT_HAWKES_TAUS_SEC,
    baseline_mu: float = 0.0,
    alphas: Sequence[float] | None = None,
    times_are_ns: bool = False,
    eps: float = 1e-12,
) -> dict[str, np.ndarray]:
    """Exact ``O(T * S)`` FP64 exponential-kernel Hawkes conditional intensity recursion.

    Implements Ogata (1981) / Bacry-Mastromatteo-Muzy (2015) multi-scale exponential
    excitation for decay timescales ``tau_s in taus_sec`` (default ``5m, 15m, 60m, 1d``):

    .. math::
        R_s^-(k) = \\sum_{j < k} m_j \\exp\\!\\left(-\\frac{t_k - t_j}{\\tau_s}\\right)
                 = \\exp\\!\\left(-\\frac{t_k - t_{k-1}}{\\tau_s}\\right) R_s^+(k-1),
        \\quad R_s^+(k) = R_s^-(k) + m_k

    .. math::
        \\lambda^-(t_k) = \\mu + \\sum_{s=1}^S \\alpha_s R_s^-(k),
        \\quad \\lambda^+(t_k) = \\mu + \\sum_{s=1}^S \\alpha_s R_s^+(k).

    Uses consecutive differences ``dt_k = t_k - t_{k-1}`` (exact int64 subtraction when
    ``times_are_ns=True``) to eliminate epoch-offset floating-point cancellation.
    """
    if baseline_mu < 0.0 or not math.isfinite(baseline_mu):
        raise ValueError(f"baseline_mu must be finite and >= 0, got {baseline_mu!r}")
    taus = _as_float64_masked_to_nan(taus_sec)
    if taus.ndim != 1 or taus.size == 0 or np.any(~np.isfinite(taus)) or np.any(taus <= 0.0):
        raise ValueError(f"taus_sec must be non-empty positive finite floats, got {taus_sec!r}")
    n_scales = int(taus.shape[0])

    if alphas is None:
        alpha_arr = np.ones(n_scales, dtype=np.float64)
    else:
        alpha_arr = _as_float64_masked_to_nan(alphas)
        if (
            alpha_arr.shape != (n_scales,)
            or np.any(~np.isfinite(alpha_arr))
            or np.any(alpha_arr < 0.0)
        ):
            raise ValueError("alphas must match taus_sec length with finite non-negative weights")

    if times_are_ns:
        t_raw_ns = _to_strict_int64_ts_array(event_times_sec, "event_times_sec")
        if t_raw_ns.ndim != 1:
            raise ValueError(f"event_times_sec must be 1D, got shape {t_raw_ns.shape}")
        t_len = int(t_raw_ns.shape[0])
        if t_len > 1 and np.any(t_raw_ns[1:] < t_raw_ns[:-1]):
            raise ValueError("event_times_sec must be monotonic non-decreasing")
        t_q_list: list[Fraction] = []
    else:
        t_q_list = _parse_hawkes_exact_times(event_times_sec)
        t_len = len(t_q_list)
        t_raw_ns = np.empty(0, dtype=np.int64)

    if marks is None:
        m_arr = np.ones(t_len, dtype=np.float64)
    else:
        m_arr = _as_float64_masked_to_nan(marks)
        if m_arr.shape != (t_len,):
            raise ValueError(f"marks shape {m_arr.shape} != ({t_len},)")
        if not np.isfinite(m_arr).all() or np.any(m_arr < 0.0):
            raise ValueError("marks must be finite and non-negative")

    state_pre = np.zeros((t_len, n_scales), dtype=np.float64)
    state_post = np.zeros((t_len, n_scales), dtype=np.float64)
    per_scale_pre = np.full((t_len, n_scales), baseline_mu, dtype=np.float64)
    per_scale_post = np.full((t_len, n_scales), baseline_mu, dtype=np.float64)
    intensity_pre = np.full(t_len, baseline_mu, dtype=np.float64)
    intensity_post = np.full(t_len, baseline_mu, dtype=np.float64)
    endo_ratio = np.zeros(t_len, dtype=np.float64)

    if t_len == 0:
        return {
            "taus_sec": taus.copy(),
            "kernel_state_pre": state_pre,
            "kernel_state_post": state_post,
            "per_scale_intensity_pre": per_scale_pre,
            "per_scale_intensity_post": per_scale_post,
            "intensity_pre": intensity_pre,
            "intensity_post": intensity_post,
            "endogeneity_ratio": endo_ratio,
        }

    # Log/Power-of-2 Anchored Neumaier-compensated O(T * S) Hawkes recursion:
    # Represents R_s(t) = 2^{scale_e[s]} * exp(-(t - t_anchor_s)/tau_s) * (acc_sum + acc_comp)
    # using Cody-Waite range reduction for exp(-u) = 2^q * exp(r) (zero overflow even at 2**1023
    # and zero premature underflow even at 2**1023 * exp(-710) = 0.40235!) while preserving exact
    # 1ns integer anchors across multi-decade tapes and 1-ULP parity on standard scales!
    reanchor_thresh = 20.0
    max_exact_fp64_ns = 1 << 50  # <= 2^50 < 2^53 guarantees exact integer->FP64 conversion
    tau_q = [Fraction(float(taus[s])) for s in range(n_scales)]
    anchor_ns = (
        np.full(n_scales, int(t_raw_ns[0]), dtype=np.int64)
        if times_are_ns
        else np.zeros(n_scales, dtype=np.int64)
    )
    anchor_q: list[Fraction] = (
        [Fraction(0)] * n_scales if times_are_ns else [t_q_list[0]] * n_scales
    )
    acc_sum = np.zeros(n_scales, dtype=np.float64)
    acc_comp = np.zeros(n_scales, dtype=np.float64)
    scale_exp = [0] * n_scales
    cur_pre = np.zeros(n_scales, dtype=np.float64)
    cur_post = np.zeros(n_scales, dtype=np.float64)

    for k in range(t_len):
        mk = float(m_arr[k])
        tk_ns = int(t_raw_ns[k]) if times_are_ns else 0
        tk_q = Fraction(0) if times_are_ns else t_q_list[k]
        mk_m, mk_e = math.frexp(mk) if mk > 0.0 else (0.0, 0)
        w_pre_me: list[tuple[float, int]] = []
        w_post_me: list[tuple[float, int]] = []
        for s in range(n_scales):
            tau_s = float(taus[s])
            if times_are_ns:
                dt_ns = tk_ns - int(anchor_ns[s])
                u_q = Fraction(dt_ns, NS_PER_SEC) / tau_q[s]
                u = (float(dt_ns) * 1e-9) / tau_s
                need_reanchor = u > reanchor_thresh or dt_ns > max_exact_fp64_ns
            else:
                u_q = (tk_q - anchor_q[s]) / tau_q[s]
                u = _fraction_to_fp64_safe(u_q)
                need_reanchor = u > reanchor_thresh

            cur_acc = float(acc_sum[s]) + float(acc_comp[s])
            sc_e = scale_exp[s]
            if cur_acc <= 0.0:
                m_pre, e_pre, r_pre_s = 0.0, 0, 0.0
            else:
                m_pre, e_pre = _decay_scaled_fp64(cur_acc, sc_e, u, u_exact_q=u_q)
                r_pre_s = _ldexp_power_of_two_scalar(m_pre, e_pre)

            cur_pre[s] = r_pre_s
            cur_post[s] = r_pre_s + mk
            alpha_s = float(alpha_arr[s])
            wm_pre, we_pre = _scale_mul_mant_exp(m_pre, e_pre, alpha_s)
            m_post_s, e_post_s = _scale_add_mant_exp(m_pre, e_pre, mk_m, mk_e)
            wm_post, we_post = _scale_mul_mant_exp(m_post_s, e_post_s, alpha_s)
            w_pre_me.append((wm_pre, we_pre))
            w_post_me.append((wm_post, we_post))
            per_scale_pre[k, s] = baseline_mu + _ldexp_power_of_two_scalar(wm_pre, we_pre)
            per_scale_post[k, s] = baseline_mu + _ldexp_power_of_two_scalar(wm_post, we_post)

            if not need_reanchor and cur_acc > 0.0:
                if abs(cur_acc) > 1e150 or abs(cur_acc) < 1e-150:
                    need_reanchor = True
            if not need_reanchor and mk > 0.0:
                if cur_acc == 0.0:
                    need_reanchor = mk_e > 500 or mk_e < -500
                elif not math.isfinite(u) or abs((mk_e - sc_e) + u / _LN2) > 400.0:
                    need_reanchor = True

            if need_reanchor:
                if times_are_ns:
                    anchor_ns[s] = tk_ns
                else:
                    anchor_q[s] = tk_q
                u = 0.0
                if m_pre > 0.0:
                    acc_sum[s] = m_pre
                    acc_comp[s] = 0.0
                    scale_exp[s] = e_pre
                else:
                    acc_sum[s] = 0.0
                    acc_comp[s] = 0.0
                    scale_exp[s] = 0

            if mk > 0.0:
                s_old = float(acc_sum[s])
                c_old = float(acc_comp[s])
                mm, me = mk_m, mk_e
                if s_old == 0.0 and c_old == 0.0:
                    if -200 <= me <= 200 and u <= reanchor_thresh:
                        scale_exp[s] = 0
                        acc_sum[s] = mk * math.exp(u)
                        acc_comp[s] = 0.0
                    else:
                        if times_are_ns:
                            anchor_ns[s] = tk_ns
                        else:
                            anchor_q[s] = tk_q
                        scale_exp[s] = me
                        acc_sum[s] = mm
                        acc_comp[s] = 0.0
                else:
                    sc_cur = scale_exp[s]
                    rel_e = me - sc_cur
                    if rel_e > 100:
                        s_old = _ldexp_power_of_two_scalar(s_old, -rel_e)
                        c_old = _ldexp_power_of_two_scalar(c_old, -rel_e)
                        scale_exp[s] = me
                        rel_e = 0
                    term = _ldexp_power_of_two_scalar(mm * math.exp(u), rel_e)
                    t_new = s_old + term
                    if abs(s_old) >= abs(term):
                        c_old += (s_old - t_new) + term
                    else:
                        c_old += (term - t_new) + s_old
                    acc_sum[s] = t_new
                    acc_comp[s] = c_old
                    if t_new != 0.0 and (abs(t_new) > 1e30 or abs(t_new) < 1e-30):
                        _, ne = math.frexp(abs(t_new))
                        acc_sum[s] = _ldexp_power_of_two_scalar(t_new, -ne)
                        acc_comp[s] = _ldexp_power_of_two_scalar(c_old, -ne)
                        scale_exp[s] += ne

        state_pre[k] = cur_pre
        state_post[k] = cur_post

        # Combine weighted per-scale excitations in scaled (mant, exp) BEFORE float64 rounding!
        pos_pre = [(m, e) for m, e in w_pre_me if m > 0.0]
        if pos_pre:
            e_max_pre = max(e for _, e in pos_pre)
            sum_pre = math.fsum(_ldexp_power_of_two_scalar(m, e - e_max_pre) for m, e in pos_pre)
            exc_m, dm_p = math.frexp(sum_pre)
            exc_e = e_max_pre + dm_p
            exc_pre = _ldexp_power_of_two_scalar(exc_m, exc_e)
        else:
            exc_m, exc_e, exc_pre = 0.0, 0, 0.0

        tot_pre = baseline_mu + exc_pre
        intensity_pre[k] = tot_pre
        if exc_m > 0.0:
            if baseline_mu > 0.0:
                mu_m, mu_e = math.frexp(baseline_mu)
                e_top = max(exc_e, mu_e)
                exc_sc = _ldexp_power_of_two_scalar(exc_m, exc_e - e_top)
                mu_sc = _ldexp_power_of_two_scalar(mu_m, mu_e - e_top)
                tot_sc = mu_sc + exc_sc
            else:
                e_top = exc_e
                exc_sc = exc_m
                tot_sc = exc_m
            tot_val = _ldexp_power_of_two_scalar(tot_sc, e_top)
            if math.isfinite(tot_val) and tot_val < eps:
                endo_ratio[k] = exc_pre / eps
            else:
                endo_ratio[k] = exc_sc / tot_sc
        else:
            endo_ratio[k] = 0.0

        pos_post = [(m, e) for m, e in w_post_me if m > 0.0]
        if pos_post:
            e_max_post = max(e for _, e in pos_post)
            sum_post = math.fsum(_ldexp_power_of_two_scalar(m, e - e_max_post) for m, e in pos_post)
            exc_post = _ldexp_power_of_two_scalar(sum_post, e_max_post)
        else:
            exc_post = 0.0
        intensity_post[k] = baseline_mu + exc_post

    return {
        "taus_sec": taus.copy(),
        "kernel_state_pre": state_pre,
        "kernel_state_post": state_post,
        "per_scale_intensity_pre": per_scale_pre,
        "per_scale_intensity_post": per_scale_post,
        "intensity_pre": intensity_pre,
        "intensity_post": intensity_post,
        "endogeneity_ratio": endo_ratio,
    }


def hawkes_naive_reference_fp64(
    event_times_sec: np.ndarray | Sequence[float],
    marks: np.ndarray | Sequence[float] | None = None,
    *,
    taus_sec: Sequence[float] = DEFAULT_HAWKES_TAUS_SEC,
    baseline_mu: float = 0.0,
    alphas: Sequence[float] | None = None,
    times_are_ns: bool = False,
) -> dict[str, np.ndarray]:
    """Exact ``O(T^2 * S)`` direct-sum FP64 reference for verifying Hawkes ``O(T)`` parity."""
    if baseline_mu < 0.0 or not math.isfinite(baseline_mu):
        raise ValueError(f"baseline_mu must be finite and >= 0, got {baseline_mu!r}")
    taus = _as_float64_masked_to_nan(taus_sec)
    if taus.ndim != 1 or taus.size == 0 or np.any(~np.isfinite(taus)) or np.any(taus <= 0.0):
        raise ValueError(f"taus_sec must be non-empty positive finite floats, got {taus_sec!r}")
    n_scales = int(taus.shape[0])
    alpha_arr = (
        np.ones(n_scales, dtype=np.float64) if alphas is None else _as_float64_masked_to_nan(alphas)
    )
    if alpha_arr.shape != (n_scales,) or np.any(~np.isfinite(alpha_arr)) or np.any(alpha_arr < 0.0):
        raise ValueError("alphas must match taus_sec length with finite non-negative weights")
    if times_are_ns:
        t_ns = _to_strict_int64_ts_array(event_times_sec, "event_times_sec")
        if t_ns.ndim != 1:
            raise ValueError(f"event_times_sec must be 1D, got shape {t_ns.shape}")
        t_len = int(t_ns.shape[0])
        if t_len > 1 and np.any(t_ns[1:] < t_ns[:-1]):
            raise ValueError("event_times_sec must be monotonic non-decreasing")
        t_q_list: list[Fraction] = []
    else:
        t_q_list = _parse_hawkes_exact_times(event_times_sec)
        t_len = len(t_q_list)
        t_ns = np.empty(0, dtype=np.int64)

    m_arr = np.ones(t_len, dtype=np.float64) if marks is None else _as_float64_masked_to_nan(marks)
    if m_arr.shape != (t_len,):
        raise ValueError(f"marks shape {m_arr.shape} != ({t_len},)")
    if not np.isfinite(m_arr).all() or np.any(m_arr < 0.0):
        raise ValueError("marks must be finite and non-negative")

    state_pre = np.zeros((t_len, n_scales), dtype=np.float64)
    state_post = np.zeros((t_len, n_scales), dtype=np.float64)
    intensity_pre = np.full(t_len, baseline_mu, dtype=np.float64)
    intensity_post = np.full(t_len, baseline_mu, dtype=np.float64)
    tau_q = [Fraction(float(taus[s])) for s in range(n_scales)]

    for k in range(t_len):
        mk = float(m_arr[k])
        mk_m, mk_e = math.frexp(mk) if mk > 0.0 else (0.0, 0)
        w_pre_me: list[tuple[float, int]] = []
        w_post_me: list[tuple[float, int]] = []
        # Group identical exact prior timestamps so subnormal aggregates survive decay cleanly!
        grouped_prior: list[tuple[int | Fraction, Fraction]] = []
        for j in range(k):
            mj = float(m_arr[j])
            if mj <= 0.0:
                continue
            tj: int | Fraction = int(t_ns[j]) if times_are_ns else t_q_list[j]
            if grouped_prior and grouped_prior[-1][0] == tj:
                grouped_prior[-1] = (tj, grouped_prior[-1][1] + Fraction(mj))
            else:
                grouped_prior.append((tj, Fraction(mj)))

        for s in range(n_scales):
            alpha_s = float(alpha_arr[s])
            m_tot, e_tot = 0.0, 0
            if grouped_prior:
                scaled_terms: list[tuple[float, int]] = []
                for tj, mq in grouped_prior:
                    mg, eg = _fraction_to_mant_exp(mq)
                    if times_are_ns:
                        u_q = Fraction(int(t_ns[k]) - int(tj), NS_PER_SEC) / tau_q[s]
                    else:
                        if not isinstance(tj, Fraction):
                            raise TypeError(
                                "Expected Fraction timestamp when times_are_ns=False, "
                                f"got {type(tj).__name__}"
                            )
                        u_q = (t_q_list[k] - tj) / tau_q[s]
                    u_j = _fraction_to_fp64_safe(u_q)
                    md, ed = _decay_scaled_fp64(mg, eg, u_j, u_exact_q=u_q)
                    if md > 0.0:
                        scaled_terms.append((md, ed))
                if scaled_terms:
                    e_max = max(ed for _, ed in scaled_terms)
                    norm_sum = math.fsum(
                        _ldexp_power_of_two_scalar(md, ed - e_max) for md, ed in scaled_terms
                    )
                    if norm_sum > 0.0:
                        m_tot, dm = math.frexp(norm_sum)
                        e_tot = e_max + dm
            r_pre_s = _ldexp_power_of_two_scalar(m_tot, e_tot)
            state_pre[k, s] = r_pre_s
            state_post[k, s] = r_pre_s + mk
            w_pre_me.append(_scale_mul_mant_exp(m_tot, e_tot, alpha_s))
            m_post_s, e_post_s = _scale_add_mant_exp(m_tot, e_tot, mk_m, mk_e)
            w_post_me.append(_scale_mul_mant_exp(m_post_s, e_post_s, alpha_s))

        pos_pre = [(m, e) for m, e in w_pre_me if m > 0.0]
        if pos_pre:
            e_max_pre = max(e for _, e in pos_pre)
            exc_pre = _ldexp_power_of_two_scalar(
                math.fsum(_ldexp_power_of_two_scalar(m, e - e_max_pre) for m, e in pos_pre),
                e_max_pre,
            )
        else:
            exc_pre = 0.0
        pos_post = [(m, e) for m, e in w_post_me if m > 0.0]
        if pos_post:
            e_max_post = max(e for _, e in pos_post)
            exc_post = _ldexp_power_of_two_scalar(
                math.fsum(_ldexp_power_of_two_scalar(m, e - e_max_post) for m, e in pos_post),
                e_max_post,
            )
        else:
            exc_post = 0.0
        intensity_pre[k] = baseline_mu + exc_pre
        intensity_post[k] = baseline_mu + exc_post

    return {
        "kernel_state_pre": state_pre,
        "kernel_state_post": state_post,
        "intensity_pre": intensity_pre,
        "intensity_post": intensity_post,
    }


def bns_signed_jump_variation_fp64(
    log_returns: np.ndarray | Sequence[float],
    *,
    window: int = 30,
    min_obs: int = 5,
    eps: float = 1e-12,
) -> dict[str, np.ndarray]:
    """Barndorff-Nielsen & Shephard (2004) bipower variation & Patton-Sheppard (2015) SJV.

    Strictly causal rolling window ``[max(0, t - window + 1), t]`` in compensated FP64.
    Adjacent bipower pairs are formed strictly on the ORIGINAL timeline (missing/``NaN``
    bars are NEVER compressed away to fabricate synthetic adjacent pairs):
    - ``rv``: Realized variance ``sum r_j^2`` over finite observations
    - ``bv``: Bipower variation ``(pi / 2) * (m_fin / n_pairs) * sum_{adj finite} |r_j||r_{j-1}|``
    - ``jump_var``: ``max(rv - bv, 0)``
    - ``jump_share``: scale-invariant ``jump_var / rv`` in ``[0, 1]`` (``0.0`` if ``rv == 0``)
    - ``rs_pos``, ``rs_neg``: upside / downside realized semivariances
    - ``signed_jump_var``: exact ``rs_pos - rs_neg`` (Patton & Sheppard 2015)
    """
    r = _as_float64_masked_to_nan(log_returns)
    if r.ndim != 1:
        raise ValueError(f"log_returns must be 1D, got shape {r.shape}")
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}")
    t_len = int(r.shape[0])

    rv = np.full(t_len, np.nan, dtype=np.float64)
    bv = np.full(t_len, np.nan, dtype=np.float64)
    jump_var = np.full(t_len, np.nan, dtype=np.float64)
    jump_share = np.full(t_len, np.nan, dtype=np.float64)
    rs_pos = np.full(t_len, np.nan, dtype=np.float64)
    rs_neg = np.full(t_len, np.nan, dtype=np.float64)
    sjv = np.full(t_len, np.nan, dtype=np.float64)

    req = max(2, min_obs)
    half_pi_q = Fraction(_HALF_PI)
    for t in range(t_len):
        lo = max(0, t - window + 1)
        seg = r[lo : t + 1]
        fin_mask = np.isfinite(seg)
        m_fin = int(fin_mask.sum())
        if m_fin < req:
            continue

        fin = seg[fin_mask]
        max_abs = float(np.max(np.abs(fin)))
        if max_abs == 0.0:
            rv[t] = 0.0
            rs_pos[t] = 0.0
            rs_neg[t] = 0.0
            sjv[t] = 0.0
            pair_mask = fin_mask[1:] & fin_mask[:-1]
            if int(pair_mask.sum()) >= 1:
                bv[t] = 0.0
                jump_var[t] = 0.0
                jump_share[t] = 0.0
            continue

        # Exact unscaled Fraction realized variance, upside/downside semivariances, and SJV
        # (eliminates BOTH scaled underflow on [2**500, -2**-50] -> rs_neg=2**-100 AND
        # overflow sign bugs on [0, 2**512, -2**512] -> final sjv=0.0!)
        pos_q = Fraction(0)
        neg_q = Fraction(0)
        for val_f in fin:
            xf = float(val_f)
            if xf > 0.0:
                xq = Fraction(xf)
                pos_q += xq * xq
            elif xf < 0.0:
                xq = Fraction(xf)
                neg_q += xq * xq
        rv_q = pos_q + neg_q
        sjv_q = pos_q - neg_q

        rv[t] = _fraction_to_fp64_safe(rv_q)
        rs_pos[t] = _fraction_to_fp64_safe(pos_q)
        rs_neg[t] = _fraction_to_fp64_safe(neg_q)
        sjv[t] = _fraction_to_fp64_safe(sjv_q)

        # Form adjacent pairs strictly on the ORIGINAL timeline in exact unscaled Fraction
        # (preserves [2**500, 2**-600] -> bv = pi * 2**-100 without downscaling underflow!)
        pair_mask = fin_mask[1:] & fin_mask[:-1]
        n_pairs = int(pair_mask.sum())
        if n_pairs < 1:
            continue
        adj_q = Fraction(0)
        for idx_p in range(pair_mask.size):
            if pair_mask[idx_p]:
                adj_q += abs(Fraction(float(seg[idx_p + 1]))) * abs(Fraction(float(seg[idx_p])))
        bv_base_q = adj_q * Fraction(m_fin, n_pairs)
        bv_q = bv_base_q * half_pi_q
        jv_q = rv_q - bv_q if rv_q > bv_q else Fraction(0)
        bv[t] = _fraction_to_fp64_safe(bv_q)
        jump_var[t] = _fraction_to_fp64_safe(jv_q)
        jump_share[t] = max(0.0, min(1.0, float(jv_q / rv_q))) if rv_q > 0 else 0.0

    return {
        "rv": rv,
        "bv": bv,
        "jump_var": jump_var,
        "jump_share": jump_share,
        "rs_pos": rs_pos,
        "rs_neg": rs_neg,
        "signed_jump_var": sjv,
    }


# ---------------------------------------------------------------------------
# 2. Perspective 1: Causal Bulk Volume Classification & Volume-Clock VPIN
# ---------------------------------------------------------------------------


def bvc_volume_clock_toxicity_fp64(
    close: np.ndarray | Sequence[float],
    volume: np.ndarray | Sequence[float],
    *,
    vol_window: int = 30,
    min_vol_obs: int = 5,
    bucket_volume: float | None = None,
    vol_bucket_window: int = 50,
    bucket_vol_mult: float = 2.0,
    n_vpin_buckets: int = 20,
    use_log_returns: bool = True,
    eps: float = 1e-12,
) -> dict[str, np.ndarray]:
    """Strictly causal Bulk Volume Classification (BVC) & volume-clock VPIN toxicity proxy.

    Eliminates the full-sample/contemporaneous volatility lookahead present in naive
    BVC implementations by scaling bar ``t``'s price change ``Delta P_t`` exclusively by
    the strictly lagged Welford volatility ``sigma_{t-1}`` computed over
    ``[max(1, t - vol_window), t - 1]``:

    .. math::
        p_t^B = \\Phi\\!\\left(\\frac{\\Delta P_t}{\\hat{\\sigma}_{\\Delta P, t-1}}\\right),
        \\quad V_t^B = V_t p_t^B, \\quad V_t^S = V_t (1 - p_t^B).

    Volume-clock buckets also use either a fixed positive ``bucket_volume`` or strictly
    lagged rolling mean volume ``mean(V[t - vol_bucket_window : t]) * bucket_vol_mult``.
    """
    c = _as_float64_masked_to_nan(close)
    v = _as_float64_masked_to_nan(volume)
    if c.ndim != 1 or v.ndim != 1 or c.shape != v.shape:
        raise ValueError(f"close {c.shape} and volume {v.shape} must be matching 1D arrays")
    if vol_window < 2 or n_vpin_buckets < 1 or vol_bucket_window < 1:
        raise ValueError("vol_window must be >= 2, vol_bucket_window >= 1, n_vpin_buckets >= 1")
    if not math.isfinite(bucket_vol_mult) or bucket_vol_mult <= 0.0:
        raise ValueError(f"bucket_vol_mult must be positive finite, got {bucket_vol_mult!r}")
    if bucket_volume is not None and (not math.isfinite(bucket_volume) or bucket_volume <= 0.0):
        raise ValueError(f"bucket_volume must be positive finite or None, got {bucket_volume!r}")

    t_len = int(c.shape[0])
    delta_p = np.zeros(t_len, dtype=np.float64)
    lagged_sigma = np.full(t_len, np.nan, dtype=np.float64)
    buy_prob = np.full(t_len, 0.5, dtype=np.float64)
    buy_vol = np.zeros(t_len, dtype=np.float64)
    sell_vol = np.zeros(t_len, dtype=np.float64)
    signed_ofi = np.zeros(t_len, dtype=np.float64)
    imb_ratio = np.zeros(t_len, dtype=np.float64)
    vpin_vc = np.full(t_len, np.nan, dtype=np.float64)
    vpin_bar = np.full(t_len, np.nan, dtype=np.float64)
    buckets_cum = np.zeros(t_len, dtype=np.int64)
    presence = np.full(t_len, ERA_STALE, dtype=np.int8)

    vpin_vc_presence = np.full(t_len, ERA_ABSENT, dtype=np.int8)
    vpin_bar_presence = np.full(t_len, ERA_ABSENT, dtype=np.int8)

    if t_len == 0:
        return {
            "delta_p": delta_p,
            "lagged_sigma": lagged_sigma,
            "buy_prob": buy_prob,
            "buy_volume": buy_vol,
            "sell_volume": sell_vol,
            "signed_order_flow": signed_ofi,
            "order_imbalance_ratio": imb_ratio,
            "vpin_volume_clock": vpin_vc,
            "vpin_bar_proxy": vpin_bar,
            "completed_buckets_cum": buckets_cum,
            "presence_mask": presence,
            "vpin_vc_presence_mask": vpin_vc_presence,
            "vpin_bar_presence_mask": vpin_bar_presence,
        }

    # Step 1: Strictly causal price increments (bar 0 is NaN when close[0] is missing/invalid!)
    has_valid_dp = np.zeros(t_len, dtype=bool)
    raw_pair_ok = np.zeros(t_len, dtype=bool)
    raw_dp_q: list[Fraction | None] = [None] * t_len
    c0 = float(c[0])
    if not math.isfinite(c0) or (use_log_returns and c0 <= 0.0):
        delta_p[0] = np.nan
    else:
        has_valid_dp[0] = True
    for t in range(1, t_len):
        c_prev = float(c[t - 1])
        c_curr = float(c[t])
        if math.isfinite(c_prev) and math.isfinite(c_curr):
            if use_log_returns:
                if c_prev > 0.0 and c_curr > 0.0:
                    delta_p[t] = _safe_log_ratio_fp64(c_curr, c_prev)
                    has_valid_dp[t] = True
                else:
                    delta_p[t] = np.nan
            else:
                delta_p[t] = c_curr - c_prev
                has_valid_dp[t] = True
                raw_pair_ok[t] = True
                raw_dp_q[t] = Fraction(c_curr) - Fraction(c_prev)
        else:
            delta_p[t] = np.nan

    # Step 2: Strictly lagged Welford volatility over delta_p[1 : t] (excludes bar t!)
    # If any valid raw-price increment overflowed binary64 (e.g. [-A, A, A, 0]), compute
    # sample std directly from exact Fraction differences with bit-length power-of-2 scaling!
    req = max(2, min_vol_obs)
    for t in range(2, t_len):
        lo = max(1, t - vol_window)
        seg_dp = delta_p[lo:t]
        has_raw_ovf = (not use_log_returns) and any(
            bool(raw_pair_ok[j]) and not math.isfinite(float(delta_p[j])) for j in range(lo, t)
        )
        if has_raw_ovf:
            qs = [raw_dp_q[j] for j in range(lo, t) if raw_dp_q[j] is not None]
            cnt = len(qs)
            if cnt >= req:
                mean_q = sum(qs, Fraction(0)) / cnt
                var_q = sum((q - mean_q) * (q - mean_q) for q in qs) / (cnt - 1)
                if var_q == 0:
                    lagged_sigma[t] = 0.0
                else:
                    sh = (var_q.numerator.bit_length() - var_q.denominator.bit_length()) // 2 * 2
                    norm_v = float(var_q / (1 << sh)) if sh > 0 else float(var_q * (1 << (-sh)))
                    sd = _ldexp_power_of_two_scalar(math.sqrt(norm_v), sh // 2)
                    if math.isfinite(sd):
                        lagged_sigma[t] = sd
        else:
            cnt, _mu, sd, _var = _welford_mean_std_var_1d(seg_dp, ddof=1)
            if cnt >= req and math.isfinite(sd):
                lagged_sigma[t] = sd

    # Step 3: Causal BVC classification & amortized-O(1) RLE exact-rational VPIN
    clean_v = np.where(np.isfinite(v) & (v > 0.0), v, 0.0)
    bar_v_q_arr: list[Fraction] = [Fraction(0)] * t_len
    bar_wimb_q_arr: list[Fraction] = [Fraction(0)] * t_len
    bar_v_sum_q = Fraction(0)
    bar_wimb_sum_q = Fraction(0)
    bar_fresh_win_count = 0

    # Run-length encoded rolling window with O(1) running exact Fraction readout and
    # amortized O(1) deque ops per bar (each run is pushed once and popped at most once!).
    rle_buckets: deque[list[Any]] = deque()
    rle_total_count = 0
    rle_fresh_count = 0
    rle_weighted_sum_q = Fraction(0)

    def _rle_push(val: float, is_fresh_bkt: bool, count: int) -> None:
        nonlocal rle_total_count, rle_fresh_count, rle_weighted_sum_q
        if count <= 0:
            return
        val_q = Fraction(val)
        if count >= n_vpin_buckets:
            rle_buckets.clear()
            rle_buckets.append([val_q, is_fresh_bkt, n_vpin_buckets])
            rle_total_count = n_vpin_buckets
            rle_fresh_count = n_vpin_buckets if is_fresh_bkt else 0
            rle_weighted_sum_q = val_q * n_vpin_buckets
            return
        if rle_buckets and rle_buckets[-1][0] == val_q and rle_buckets[-1][1] == is_fresh_bkt:
            rle_buckets[-1][2] += count
        else:
            rle_buckets.append([val_q, is_fresh_bkt, count])
        rle_total_count += count
        rle_weighted_sum_q += val_q * count
        if is_fresh_bkt:
            rle_fresh_count += count
        excess = rle_total_count - n_vpin_buckets
        while excess > 0 and rle_buckets:
            head = rle_buckets[0]
            take = min(excess, int(head[2]))
            head[2] -= take
            rle_total_count -= take
            rle_weighted_sum_q -= head[0] * take
            if head[1]:
                rle_fresh_count -= take
            excess -= take
            if head[2] == 0:
                rle_buckets.popleft()

    cur_bucket_buy_q = Fraction(0)
    cur_bucket_sell_q = Fraction(0)
    cur_bucket_filled = Fraction(0)
    cur_bucket_has_fresh = False
    total_completed = 0
    mult_q = Fraction(float(bucket_vol_mult))
    fixed_v_bkt_q = Fraction(float(bucket_volume)) if bucket_volume is not None else None

    for t in range(t_len):
        vt = float(clean_v[t])
        has_vol = vt > 0.0
        dp = float(delta_p[t])
        sig = float(lagged_sigma[t])
        dp_available = bool(has_valid_dp[t])
        price_classified = dp_available and math.isfinite(sig) and sig > eps
        if price_classified and has_vol:
            if math.isfinite(dp):
                z_val = dp / sig
            elif raw_pair_ok[t]:
                # Exact scale-safe ratio when raw close difference overflows binary64!
                diff_q = Fraction(float(c[t])) - Fraction(float(c[t - 1]))
                z_val = _fraction_to_fp64_safe(diff_q / Fraction(sig))
            else:
                z_val = float("nan")
            pb = _standard_normal_cdf_fp64(z_val)
            ps = _standard_normal_sf_fp64(z_val)
            presence[t] = ERA_FRESH
        elif not has_vol or not dp_available:
            z_val = 0.0
            pb = 0.5
            ps = 0.5
            presence[t] = ERA_ABSENT
        else:
            z_val = 0.0
            pb = 0.5
            ps = 0.5
            presence[t] = ERA_STALE

        # Exact normalized imbalance via math.erf(z/sqrt(2)) (preserves z=2**-60 -> 6.92e-19!)
        raw_imb = (
            math.erf(z_val / _SQRT_2)
            if (has_vol and price_classified and not math.isnan(z_val))
            else 0.0
        )
        vb = (
            _mul_normal_tail_fp64(vt, z_val, upper=False)
            if (price_classified and has_vol)
            else vt * pb
        )
        vs = (
            _mul_normal_tail_fp64(vt, z_val, upper=True)
            if (price_classified and has_vol)
            else vt * ps
        )
        ofi = vt * raw_imb if (has_vol and price_classified) else 0.0
        buy_prob[t] = pb
        buy_vol[t] = vb
        sell_vol[t] = vs
        signed_ofi[t] = ofi
        imb_ratio[t] = raw_imb
        abs_imb_t = abs(raw_imb)

        # O(1) exact-rational sliding window for bar-level rolling toxicity proxy:
        # Preserves subnormal weights even alongside unit bars ([0, 0, 1, 2^-1074] -> 2^-1074)!
        vt_q = Fraction(vt) if has_vol else Fraction(0)
        wimb_q = vt_q * Fraction(abs_imb_t) if abs_imb_t > 0.0 else Fraction(0)
        bar_v_q_arr[t] = vt_q
        bar_wimb_q_arr[t] = wimb_q
        bar_v_sum_q += vt_q
        bar_wimb_sum_q += wimb_q
        if presence[t] == ERA_FRESH:
            bar_fresh_win_count += 1
        drop_idx = t - vol_window
        if drop_idx >= 0:
            bar_v_sum_q -= bar_v_q_arr[drop_idx]
            bar_wimb_sum_q -= bar_wimb_q_arr[drop_idx]
            if presence[drop_idx] == ERA_FRESH:
                bar_fresh_win_count -= 1
        if bar_v_sum_q > 0:
            vpin_bar[t] = max(0.0, min(1.0, float(bar_wimb_sum_q / bar_v_sum_q)))
            vpin_bar_presence[t] = ERA_FRESH if bar_fresh_win_count > 0 else ERA_ABSENT

        # Determine causal bucket volume threshold V_bucket strictly in exact Fraction
        # using ALL lagged bars in [max(0, t - vol_bucket_window), t) (including 0-vol bars),
        # falling back to vt * bucket_vol_mult only when the lagged window sum is 0.
        if fixed_v_bkt_q is not None:
            v_bkt_q = fixed_v_bkt_q
        elif t >= 1:
            lo_v = max(0, t - vol_bucket_window)
            hist_v = clean_v[lo_v:t]
            hist_sum_q = sum((Fraction(float(x)) for x in hist_v), Fraction(0))
            if hist_sum_q > 0:
                v_bkt_q = (hist_sum_q / int(hist_v.size)) * mult_q
            else:
                v_bkt_q = Fraction(vt) * mult_q if vt > 0.0 else Fraction(0)
        else:
            v_bkt_q = Fraction(vt) * mult_q if vt > 0.0 else Fraction(0)

        # Stream bar volume forward into volume-clock buckets in O(1) exact rational arithmetic:
        # Check WHOLE-BAR INT64_MAX overflow FIRST before ANY bucket/RLE state update!
        if v_bkt_q > 0 and (vt > 0.0 or cur_bucket_filled >= v_bkt_q):
            rem_q = Fraction(vt)
            n_bar_total_int, _ = divmod(cur_bucket_filled + rem_q, v_bkt_q)
            if total_completed + int(n_bar_total_int) > INT64_MAX:
                raise OverflowError(
                    f"completed_buckets_cum={total_completed + int(n_bar_total_int)} exceeds "
                    f"signed INT64_MAX ({INT64_MAX}); choose a larger bucket_volume"
                )

            bar_fresh = presence[t] == ERA_FRESH
            if has_vol and price_classified and abs(z_val) <= 1.0:
                imb_q = Fraction(raw_imb)
                pb_q = (Fraction(1) + imb_q) / 2
                ps_q = (Fraction(1) - imb_q) / 2
            elif z_val >= 0.0:
                ps_q = Fraction(ps)
                pb_q = Fraction(1) - ps_q
            else:
                pb_q = Fraction(pb)
                ps_q = Fraction(1) - pb_q

            def _bucket_imb_q(buy_q: Fraction, sell_q: Fraction) -> float:
                tot_q = buy_q + sell_q
                if tot_q <= 0:
                    return 0.0
                return max(0.0, min(1.0, float(abs(buy_q - sell_q) / tot_q)))

            # If adaptive v_bkt shrank below accumulated partial volume, drain ALL full
            # buckets via exact divmod(cur_bucket_filled, v_bkt_q) preserving exact remainder!
            if cur_bucket_filled >= v_bkt_q:
                n_prev_int, prev_rem_q = divmod(cur_bucket_filled, v_bkt_q)
                n_prev = int(n_prev_int)
                prev_imb = _bucket_imb_q(cur_bucket_buy_q, cur_bucket_sell_q)
                total_completed += n_prev
                _rle_push(prev_imb, cur_bucket_has_fresh, n_prev)
                if prev_rem_q > 0:
                    frac_left = prev_rem_q / cur_bucket_filled
                    cur_bucket_buy_q = cur_bucket_buy_q * frac_left
                    cur_bucket_sell_q = cur_bucket_sell_q * frac_left
                    cur_bucket_filled = prev_rem_q
                else:
                    cur_bucket_buy_q = Fraction(0)
                    cur_bucket_sell_q = Fraction(0)
                    cur_bucket_filled = Fraction(0)
                    cur_bucket_has_fresh = False

            # Now invariant 0 <= cur_bucket_filled < v_bkt_q holds strictly!
            if rem_q > 0 and cur_bucket_filled > 0:
                needed_q = v_bkt_q - cur_bucket_filled
                if rem_q >= needed_q:
                    bkt_buy_q = cur_bucket_buy_q + needed_q * pb_q
                    bkt_sell_q = cur_bucket_sell_q + needed_q * ps_q
                    _rle_push(
                        _bucket_imb_q(bkt_buy_q, bkt_sell_q),
                        cur_bucket_has_fresh or bar_fresh,
                        1,
                    )
                    total_completed += 1
                    rem_q -= needed_q
                    cur_bucket_buy_q = Fraction(0)
                    cur_bucket_sell_q = Fraction(0)
                    cur_bucket_filled = Fraction(0)
                    cur_bucket_has_fresh = False
                else:
                    cur_bucket_buy_q += rem_q * pb_q
                    cur_bucket_sell_q += rem_q * ps_q
                    cur_bucket_filled += rem_q
                    cur_bucket_has_fresh = cur_bucket_has_fresh or bar_fresh
                    rem_q = Fraction(0)

            if rem_q > 0:
                if rem_q >= v_bkt_q:
                    n_full_int, rem_after_q = divmod(rem_q, v_bkt_q)
                    n_full = int(n_full_int)
                else:
                    n_full = 0
                    rem_after_q = rem_q

                if n_full > 0:
                    pure_imb = max(0.0, min(1.0, abs_imb_t))
                    total_completed += n_full
                    _rle_push(pure_imb, bar_fresh, n_full)

                if rem_after_q > 0:
                    cur_bucket_buy_q = rem_after_q * pb_q
                    cur_bucket_sell_q = rem_after_q * ps_q
                    cur_bucket_filled = rem_after_q
                    cur_bucket_has_fresh = bar_fresh

        buckets_cum[t] = total_completed
        if rle_total_count > 0:
            vpin_vc[t] = max(0.0, min(1.0, float(rle_weighted_sum_q / rle_total_count)))
            vpin_vc_presence[t] = ERA_FRESH if rle_fresh_count > 0 else ERA_ABSENT

    return {
        "delta_p": delta_p,
        "lagged_sigma": lagged_sigma,
        "buy_prob": buy_prob,
        "buy_volume": buy_vol,
        "sell_volume": sell_vol,
        "signed_order_flow": signed_ofi,
        "order_imbalance_ratio": imb_ratio,
        "vpin_volume_clock": vpin_vc,
        "vpin_bar_proxy": vpin_bar,
        "completed_buckets_cum": buckets_cum,
        "presence_mask": presence,
        "vpin_vc_presence_mask": vpin_vc_presence,
        "vpin_bar_presence_mask": vpin_bar_presence,
    }


# ---------------------------------------------------------------------------
# 3. Perspective 2: Lou-Polk-Skouras Overnight vs Intraday Tug-of-War
# ---------------------------------------------------------------------------


def overnight_intraday_tug_of_war_fp64(
    open_p: np.ndarray | Sequence[float],
    close_p: np.ndarray | Sequence[float],
    *,
    window: int = 20,
    min_obs: int = 5,
    gap_eps: float = 1e-6,
    eps: float = 1e-12,
) -> dict[str, np.ndarray]:
    """Exact Lou, Polk, Skouras (2019, JFE) overnight vs intraday decomposition & gap-fill.

    Separates strictly open-observable signals (for ``H_O2O`` decisions at market open
    ``O_t``, ZERO dependency on ``C_t``!) from EOD close-observable signals (``H_1D``):
    - Exact log-additivity: ``|r_CO[t] + r_OC[t] - r_CC[t]| <= 1e-12 * max(1, |r_CO| + |r_OC|)``
      in FP64 (``<= 1e-13`` on realistic price grids).
    - ``tug_of_war_rolling_open[t]``: rolling ``sum_{s=t-W}^{t-1} (r_CO[s] - r_OC[s])``.
    - ``opening_gap_ratio[t]``: ``r_CO[t] / max(sigma_CC[t-1], eps)`` (open-observable!).
    - ``gap_fill_rate_open[t]``: strictly lagged rolling fraction of prior gaps filled
      at least 50% intraday over ``[t-W, t-1]`` (open-observable!).
    - ``overnight_persistence_eod``, ``intraday_persistence_eod``, ``tug_reversal_corr_eod``:
      Welford causal rolling correlations capturing LPS clientele persistence & reversal.
    """
    o = _as_float64_masked_to_nan(open_p)
    c = _as_float64_masked_to_nan(close_p)
    if o.ndim != 1 or c.ndim != 1 or o.shape != c.shape:
        raise ValueError(f"open_p {o.shape} and close_p {c.shape} must be matching 1D arrays")
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}")

    t_len = int(c.shape[0])
    r_co = np.full(t_len, np.nan, dtype=np.float64)
    r_oc = np.full(t_len, np.nan, dtype=np.float64)
    r_cc = np.full(t_len, np.nan, dtype=np.float64)
    add_err = np.zeros(t_len, dtype=np.float64)
    tug_daily = np.full(t_len, np.nan, dtype=np.float64)
    tug_roll_eod = np.full(t_len, np.nan, dtype=np.float64)
    tug_roll_open = np.full(t_len, np.nan, dtype=np.float64)
    on_pers = np.full(t_len, np.nan, dtype=np.float64)
    id_pers = np.full(t_len, np.nan, dtype=np.float64)
    rev_corr = np.full(t_len, np.nan, dtype=np.float64)
    gap_ratio = np.full(t_len, np.nan, dtype=np.float64)
    gap_fill_frac = np.full(t_len, np.nan, dtype=np.float64)
    gap_filled_ind = np.full(t_len, np.nan, dtype=np.float64)
    gap_fill_rate_open = np.full(t_len, np.nan, dtype=np.float64)
    presence = np.full(t_len, ERA_ABSENT, dtype=np.int8)
    open_obs_mask = np.full(t_len, ERA_ABSENT, dtype=np.int8)

    for t in range(t_len):
        ot = float(o[t])
        ct = float(c[t])
        has_o = math.isfinite(ot) and ot > 0.0
        has_c = math.isfinite(ct) and ct > 0.0
        if has_o and has_c:
            r_oc[t] = _safe_log_ratio_fp64(ct, ot)
            presence[t] = ERA_FRESH
        if t >= 1:
            c_prev = float(c[t - 1])
            if math.isfinite(c_prev) and c_prev > 0.0:
                if has_o:
                    r_co[t] = _safe_log_ratio_fp64(ot, c_prev)
                    open_obs_mask[t] = ERA_FRESH
                if has_c:
                    r_cc[t] = _safe_log_ratio_fp64(ct, c_prev)
        if math.isfinite(r_co[t]) and math.isfinite(r_oc[t]):
            tug_daily[t] = r_co[t] - r_oc[t]
            if math.isfinite(r_cc[t]):
                add_err[t] = abs((r_co[t] + r_oc[t]) - r_cc[t])
            if abs(r_co[t]) > gap_eps:
                fill_f = max(-2.0, min(2.0, -r_oc[t] / r_co[t]))
                gap_fill_frac[t] = fill_f
                gap_filled_ind[t] = 1.0 if fill_f >= 0.5 else 0.0
            else:
                gap_fill_frac[t] = 0.0

    # Strictly lagged close-to-close vol sigma_{CC, t-1} for open-observable gap ratio
    _mu_cc, sd_cc_lag = _rolling_lagged_welford_mean_std(r_cc, window, min_obs=min_obs, ddof=1)
    req = max(2, min_obs)

    for t in range(t_len):
        # Open-observable opening gap ratio (uses O_t and C_{<=t-1} only; honors max(sigma, eps)!)
        if math.isfinite(r_co[t]) and math.isfinite(sd_cc_lag[t]):
            gap_ratio[t] = r_co[t] / max(sd_cc_lag[t], eps)

        # Open-observable lagged tug-of-war & gap-fill rate over [max(1, t - window), t - 1]
        if t >= 2:
            lo_lag = max(1, t - window)
            seg_tug_lag = tug_daily[lo_lag:t]
            fin_tug_lag = seg_tug_lag[np.isfinite(seg_tug_lag)]
            if fin_tug_lag.size >= req:
                tug_roll_open[t] = _neumaier_sum_1d(fin_tug_lag)

            seg_gf_lag = gap_filled_ind[lo_lag:t]
            fin_gf_lag = seg_gf_lag[np.isfinite(seg_gf_lag)]
            if fin_gf_lag.size >= 1:
                gap_fill_rate_open[t] = _neumaier_sum_1d(fin_gf_lag) / float(fin_gf_lag.size)

        # EOD-observable rolling tug-of-war & persistence/reversal correlations over [lo, t]
        lo_eod = max(1, t - window + 1)
        seg_tug = tug_daily[lo_eod : t + 1]
        fin_tug = seg_tug[np.isfinite(seg_tug)]
        if fin_tug.size >= req:
            tug_roll_eod[t] = _neumaier_sum_1d(fin_tug)

        if t - lo_eod + 1 >= req:
            rev_corr[t] = _welford_corr_1d(
                r_co[lo_eod : t + 1], r_oc[lo_eod : t + 1], min_obs=req, eps=eps
            )
        if t - lo_eod >= req:
            on_pers[t] = _welford_corr_1d(
                r_co[lo_eod + 1 : t + 1], r_co[lo_eod:t], min_obs=req, eps=eps
            )
            id_pers[t] = _welford_corr_1d(
                r_oc[lo_eod + 1 : t + 1], r_oc[lo_eod:t], min_obs=req, eps=eps
            )

    return {
        "r_co": r_co,
        "r_oc": r_oc,
        "r_cc": r_cc,
        "log_additivity_err": add_err,
        "tug_of_war_daily": tug_daily,
        "tug_of_war_rolling_eod": tug_roll_eod,
        "tug_of_war_rolling_open": tug_roll_open,
        "overnight_persistence_eod": on_pers,
        "intraday_persistence_eod": id_pers,
        "tug_reversal_corr_eod": rev_corr,
        "opening_gap_ratio": gap_ratio,
        "gap_fill_fraction_eod": gap_fill_frac,
        "gap_fill_rate_open": gap_fill_rate_open,
        "has_real_open_mask": presence,
        "has_open_observable_mask": open_obs_mask,
    }


# ---------------------------------------------------------------------------
# 4. Cross-Asset & Cross-Market Strictly Causal LOO (ex-i) UTC Lead-Lag
# ---------------------------------------------------------------------------


def cross_asset_causal_lead_lag_fp64(
    source_values: np.ndarray,
    source_avail_ts_ns: np.ndarray,
    decision_ts_ns: np.ndarray | Sequence[int],
    *,
    source_weights: np.ndarray | None = None,
    target_asset_indices: np.ndarray | Sequence[int] | None = None,
    same_universe_loo: bool = True,
    max_staleness_ns: int | None = None,
    data_mode: DataMode | Enum | str | int = DataMode.MODE_A_PRE2024,
    eps: float = 1e-12,
) -> dict[str, np.ndarray]:
    """Strictly causal ``ex-i`` LOO cross-asset & UTC-gated cross-market lead-lag engine.

    Guarantees simultaneously:
    1. **Bit-exact ``0.000e+00`` self-leakage (``ex-i``):** Uses ``O(N)`` exclusive
       Neumaier prefix-suffix scans so asset ``i``'s own return/weight NEVER enters its
       peer aggregate (immune to dominant-weight cancellation!).
    2. **Bit-exact ``0.000e+00`` cross-timezone future leakage:** Every source stream ``m``
       exposes ONLY the latest observation satisfying ``source_avail_ts_ns[j, m] <= t_dec``.
       Any US/CN/Crypto bar whose UTC availability timestamp exceeds ``t_dec`` is blocked.
    3. **Fail-closed Mode A seal:** Rejects any timestamp ``>= 2024-01-01T00:00:00Z`` under
       ``DataMode.MODE_A_PRE2024`` (including cross-package ``DataMode`` enums/strings).
    """
    mode = coerce_data_mode(data_mode)
    vals = _as_float64_masked_to_nan(source_values)
    if vals.ndim == 1:
        vals = vals[:, None]
    if vals.ndim != 2:
        raise ValueError(f"source_values must be 1D or 2D [T_src, N_src], got {vals.shape}")
    t_src, n_src = vals.shape

    avail_raw = _assert_mode_a_ts_array(source_avail_ts_ns, mode, "source_avail_ts_ns")
    if avail_raw.ndim == 1:
        if avail_raw.shape[0] != t_src:
            raise ValueError(
                f"1D source_avail_ts_ns length {avail_raw.shape[0]} != T_src ({t_src})"
            )
        avail_2d = np.broadcast_to(avail_raw[:, None], (t_src, n_src))
    elif avail_raw.ndim == 2:
        if avail_raw.shape != (t_src, n_src):
            raise ValueError(f"2D source_avail_ts_ns shape {avail_raw.shape} != {(t_src, n_src)}")
        avail_2d = avail_raw
    else:
        raise ValueError(f"source_avail_ts_ns must be 1D or 2D, got {avail_raw.ndim}D")

    # Verify per-column monotonic non-decreasing UTC availability timestamps (overflow-free)
    for m in range(n_src):
        if t_src > 1 and np.any(avail_2d[1:, m] < avail_2d[:-1, m]):
            raise ValueError(f"source_avail_ts_ns column {m} must be monotonic non-decreasing")

    dec_ts = _assert_mode_a_ts_array(decision_ts_ns, mode, "decision_ts_ns")
    if dec_ts.ndim != 1:
        raise ValueError(f"decision_ts_ns must be 1D, got shape {dec_ts.shape}")
    t_dec = int(dec_ts.shape[0])

    if source_weights is None:
        w_2d = np.ones((t_src, n_src), dtype=np.float64)
    else:
        w_arr = _as_float64_masked_to_nan(source_weights)
        if w_arr.ndim == 1 and w_arr.shape[0] == n_src:
            w_2d = np.broadcast_to(w_arr[None, :], (t_src, n_src))
        elif w_arr.shape == (t_src, n_src):
            w_2d = w_arr
        else:
            raise ValueError(
                f"source_weights shape {w_arr.shape} incompatible with {(t_src, n_src)}"
            )

    if target_asset_indices is not None:
        tgt_idx = _to_strict_int64_ts_array(target_asset_indices, "target_asset_indices")
        if tgt_idx.ndim != 1:
            raise ValueError("target_asset_indices must be 1D")
        for idx_val in tgt_idx:
            src_i = int(idx_val)
            if same_universe_loo:
                if not (0 <= src_i < n_src):
                    raise ValueError(
                        f"same_universe_loo=True requires target index in [0, {n_src - 1}], "
                        f"got {src_i} (set same_universe_loo=False with EXTERNAL_TARGET_IDX=-1 "
                        "for external cross-market targets)"
                    )
            else:
                if src_i != EXTERNAL_TARGET_IDX and not (0 <= src_i < n_src):
                    raise ValueError(
                        f"target index {src_i} out of range: expected EXTERNAL_TARGET_IDX (-1) "
                        f"or [0, {n_src - 1}]"
                    )
    elif same_universe_loo:
        tgt_idx = np.arange(n_src, dtype=np.int64)
    else:
        tgt_idx = np.array([EXTERNAL_TARGET_IDX], dtype=np.int64)
    n_tgt = int(tgt_idx.shape[0])

    if max_staleness_ns is not None and (
        isinstance(max_staleness_ns, (bool, np.bool_, np.timedelta64, np.datetime64))
        or not isinstance(max_staleness_ns, (int, np.integer))
        or int(max_staleness_ns) < 0
    ):
        raise ValueError(
            f"max_staleness_ns must be a non-negative integer or None, got {max_staleness_ns!r}"
        )

    lead_shock = np.zeros((t_dec, n_tgt), dtype=np.float64)
    vol_spillover = np.zeros((t_dec, n_tgt), dtype=np.float64)
    peer_count = np.zeros((t_dec, n_tgt), dtype=np.int64)
    mean_staleness_sec = np.full((t_dec, n_tgt), np.nan, dtype=np.float64)
    presence = np.full((t_dec, n_tgt), ERA_ABSENT, dtype=np.int8)

    if t_src == 0 or n_src == 0 or t_dec == 0 or n_tgt == 0:
        return {
            "lead_shock": lead_shock,
            "peer_abs_shock": vol_spillover,
            "peer_count": peer_count,
            "mean_staleness_sec": mean_staleness_sec,
            "presence_mask": presence,
        }

    # Pre-compute causal searchsorted indices per source column [t_dec, n_src]
    latest_idx = np.empty((t_dec, n_src), dtype=np.int64)
    for m in range(n_src):
        latest_idx[:, m] = np.searchsorted(avail_2d[:, m], dec_ts, side="right") - 1

    for k in range(t_dec):
        t_k = int(dec_ts[k])
        row_v_q: list[Fraction] = [Fraction(0)] * n_src
        row_abs_q: list[Fraction] = [Fraction(0)] * n_src
        row_w_q: list[Fraction] = [Fraction(0)] * n_src
        row_age_ns: list[int] = [0] * n_src
        row_ok = np.zeros(n_src, dtype=bool)

        for m in range(n_src):
            j = int(latest_idx[k, m])
            if j < 0:
                continue
            age_ns = t_k - int(avail_2d[j, m])
            if age_ns < 0:
                continue
            if max_staleness_ns is not None and age_ns > max_staleness_ns:
                continue
            vm = float(vals[j, m])
            wm = float(w_2d[j, m])
            if math.isfinite(vm) and math.isfinite(wm) and wm > 0.0:
                wq = Fraction(wm)
                vq = Fraction(vm)
                row_v_q[m] = wq * vq
                row_abs_q[m] = wq * abs(vq)
                row_w_q[m] = wq
                row_age_ns[m] = int(age_ns)
                row_ok[m] = True

        # Exact O(N) rational exclusive prefix-suffix scans:
        # 1) Literal 0.000e+00 self-leakage (target i never enters pref[i] or suff[i]), AND
        # 2) Bit-exact peer-permutation invariance under extreme cancellation ([2^55, 1, -2^55])!
        pref_v: list[Fraction] = [Fraction(0)] * n_src
        suff_v: list[Fraction] = [Fraction(0)] * n_src
        pref_abs: list[Fraction] = [Fraction(0)] * n_src
        suff_abs: list[Fraction] = [Fraction(0)] * n_src
        pref_w: list[Fraction] = [Fraction(0)] * n_src
        suff_w: list[Fraction] = [Fraction(0)] * n_src
        pref_age: list[int] = [0] * n_src
        suff_age: list[int] = [0] * n_src
        pref_cnt: list[int] = [0] * n_src
        suff_cnt: list[int] = [0] * n_src

        sv = Fraction(0)
        sa = Fraction(0)
        sw = Fraction(0)
        sage = 0
        scnt = 0
        for m in range(n_src):
            pref_v[m] = sv
            pref_abs[m] = sa
            pref_w[m] = sw
            pref_age[m] = sage
            pref_cnt[m] = scnt
            if row_ok[m]:
                sv += row_v_q[m]
                sa += row_abs_q[m]
                sw += row_w_q[m]
                sage += row_age_ns[m]
                scnt += 1
        tot_v_q, tot_abs_q, tot_w_q, tot_age_ns, tot_cnt = sv, sa, sw, sage, scnt

        sv = Fraction(0)
        sa = Fraction(0)
        sw = Fraction(0)
        sage = 0
        scnt = 0
        for m in range(n_src - 1, -1, -1):
            suff_v[m] = sv
            suff_abs[m] = sa
            suff_w[m] = sw
            suff_age[m] = sage
            suff_cnt[m] = scnt
            if row_ok[m]:
                sv += row_v_q[m]
                sa += row_abs_q[m]
                sw += row_w_q[m]
                sage += row_age_ns[m]
                scnt += 1

        for i in range(n_tgt):
            src_i = int(tgt_idx[i])
            if 0 <= src_i < n_src:
                cnt_i = pref_cnt[src_i] + suff_cnt[src_i]
                w_sum_q = pref_w[src_i] + suff_w[src_i]
                v_sum_q = pref_v[src_i] + suff_v[src_i]
                a_sum_q = pref_abs[src_i] + suff_abs[src_i]
                age_sum_ns = pref_age[src_i] + suff_age[src_i]
            else:
                cnt_i = tot_cnt
                w_sum_q = tot_w_q
                v_sum_q = tot_v_q
                a_sum_q = tot_abs_q
                age_sum_ns = tot_age_ns

            peer_count[k, i] = cnt_i
            if cnt_i > 0 and w_sum_q > 0:
                lead_shock[k, i] = float(v_sum_q / w_sum_q)
                vol_spillover[k, i] = float(a_sum_q / w_sum_q)
                mean_staleness_sec[k, i] = (float(age_sum_ns) / float(cnt_i)) * 1e-9
                presence[k, i] = ERA_FRESH

    return {
        "lead_shock": lead_shock,
        "peer_abs_shock": vol_spillover,
        "peer_count": peer_count,
        "mean_staleness_sec": mean_staleness_sec,
        "presence_mask": presence,
    }


# ---------------------------------------------------------------------------
# 5. Strictly Causal Known-Event Calendar Encoder & Post-Event Impulse Decay
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ScheduledEventV15:
    """PIT-safe scheduled macro/calendar/corporate event record.

    Strictly separates:
    - ``schedule_known_ts_ns``: when the scheduled timestamp became publicly known
      (allowing pre-event countdowns ONLY for ``schedule_known_ts_ns <= decision_ts_ns``).
    - ``event_avail_ts_ns``: when the realized outcome/surprise became publicly observable
      (allowing post-event impulse decay ONLY for ``event_avail_ts_ns <= decision_ts_ns``).
    """

    event_type: str
    scheduled_ts_ns: int
    schedule_known_ts_ns: int
    event_avail_ts_ns: int | None = None
    surprise_value: float = 0.0

    def __post_init__(self) -> None:
        if not str(self.event_type).strip():
            raise ValueError("event_type must be non-empty")
        assert_utc_ns_int64(self.scheduled_ts_ns, "scheduled_ts_ns")
        assert_utc_ns_int64(self.schedule_known_ts_ns, "schedule_known_ts_ns")
        if self.event_avail_ts_ns is not None:
            assert_utc_ns_int64(self.event_avail_ts_ns, "event_avail_ts_ns")
            if self.event_avail_ts_ns < self.schedule_known_ts_ns:
                raise ValueError(
                    "event_avail_ts_ns cannot precede schedule_known_ts_ns "
                    f"({self.event_avail_ts_ns} < {self.schedule_known_ts_ns})"
                )
        if not math.isfinite(float(self.surprise_value)):
            raise ValueError(f"surprise_value must be finite, got {self.surprise_value!r}")


def _is_third_friday(d: dt.date) -> bool:
    return d.weekday() == 4 and 15 <= d.day <= 21


def _is_month_end_window(d: dt.date) -> bool:
    last_day = calendar.monthrange(d.year, d.month)[1]
    return d.day >= last_day - 2


def known_event_calendar_encoder_fp64(
    decision_ts_ns: np.ndarray | Sequence[int],
    events: Sequence[ScheduledEventV15] = (),
    *,
    event_types: tuple[str, ...] = DEFAULT_EVENT_TYPES,
    countdown_half_life_hours: float = 24.0,
    post_event_tau_hours: float = 12.0,
    pre_event_window_hours: float = 24.0,
    max_countdown_hours: float = 720.0,
    data_mode: DataMode | Enum | str | int = DataMode.MODE_A_PRE2024,
) -> dict[str, Any]:
    """Strictly causal known-event countdown & post-event exponential impulse encoder.

    - Countdown features at ``t_dec`` consider ONLY scheduled events satisfying
      ``ev.schedule_known_ts_ns <= t_dec <= ev.scheduled_ts_ns`` (unscheduled emergency
      announcements NEVER leak into pre-event countdowns!).
    - Deterministic fallback for ``FUNDING_8H`` is decided strictly per timestamp from
      records ALREADY known at ``t_dec`` (``schedule_known_ts_ns <= t_dec``), so appending
      any future-announced event record causes literal ``0.000e+00`` change at ``t_dec``.
    - Post-event surprise & activity impulse decay consider ONLY realized events
      satisfying ``ev.event_avail_ts_ns is not None and ev.event_avail_ts_ns <= t_dec``.
    """
    mode = coerce_data_mode(data_mode)
    dec_ts = _assert_mode_a_ts_array(decision_ts_ns, mode, "decision_ts_ns")
    if dec_ts.ndim != 1:
        raise ValueError(f"decision_ts_ns must be 1D, got shape {dec_ts.shape}")
    if not (
        math.isfinite(countdown_half_life_hours)
        and countdown_half_life_hours > 0.0
        and math.isfinite(post_event_tau_hours)
        and post_event_tau_hours > 0.0
    ):
        raise ValueError(
            "countdown_half_life_hours and post_event_tau_hours must be finite and > 0"
        )
    if not (math.isfinite(pre_event_window_hours) and pre_event_window_hours >= 0.0):
        raise ValueError(
            f"pre_event_window_hours must be finite and >= 0, got {pre_event_window_hours!r}"
        )
    if not (math.isfinite(max_countdown_hours) and max_countdown_hours > 0.0):
        raise ValueError(f"max_countdown_hours must be finite and > 0, got {max_countdown_hours!r}")

    t_len = int(dec_ts.shape[0])
    e_types = tuple(str(et).strip().upper() for et in event_types)
    type_to_idx = {et: i for i, et in enumerate(e_types)}
    n_types = len(e_types)

    # Validate Mode A seal on realized events & partition by event_type
    sched_by_type: list[list[tuple[int, int]]] = [[] for _ in range(n_types)]
    real_by_type: list[list[tuple[int, float]]] = [[] for _ in range(n_types)]
    for ev in events:
        if mode == DataMode.MODE_A_PRE2024:
            if ev.schedule_known_ts_ns >= SEAL_CUTOFF_TS_NS:
                raise SealViolationError(
                    f"Event ({ev.event_type}) schedule_known_ts_ns={ev.schedule_known_ts_ns} "
                    f"violates Mode A pre-2024 seal (< {SEAL_CUTOFF_TS_NS})"
                )
            if ev.event_avail_ts_ns is not None and ev.event_avail_ts_ns >= SEAL_CUTOFF_TS_NS:
                raise SealViolationError(
                    f"Realized event ({ev.event_type}) avail_ts_ns={ev.event_avail_ts_ns} "
                    f"violates Mode A pre-2024 seal (< {SEAL_CUTOFF_TS_NS})"
                )
        et_key = str(ev.event_type).strip().upper()
        if et_key not in type_to_idx:
            continue
        idx = type_to_idx[et_key]
        sched_by_type[idx].append((int(ev.schedule_known_ts_ns), int(ev.scheduled_ts_ns)))
        if ev.event_avail_ts_ns is not None:
            real_by_type[idx].append((int(ev.event_avail_ts_ns), float(ev.surprise_value)))

    hours_to_next = np.full((t_len, n_types), np.nan, dtype=np.float64)
    proximity_decay = np.zeros((t_len, n_types), dtype=np.float64)
    in_pre_window = np.zeros((t_len, n_types), dtype=np.float64)
    post_impulse = np.zeros((t_len, n_types), dtype=np.float64)
    post_activity = np.zeros((t_len, n_types), dtype=np.float64)
    presence = np.full((t_len, n_types), ERA_ABSENT, dtype=np.int8)
    countdown_presence = np.full((t_len, n_types), ERA_ABSENT, dtype=np.int8)
    post_presence = np.full((t_len, n_types), ERA_ABSENT, dtype=np.int8)

    funding_hours = np.zeros(t_len, dtype=np.float64)
    funding_rem_ns = np.zeros(t_len, dtype=np.int64)
    funding_sin = np.zeros(t_len, dtype=np.float64)
    funding_cos = np.zeros(t_len, dtype=np.float64)
    is_opex = np.zeros(t_len, dtype=np.float64)
    is_month_end = np.zeros(t_len, dtype=np.float64)
    is_quarter_end = np.zeros(t_len, dtype=np.float64)

    ns_per_8h = BINANCE_FUNDING_INTERVAL_HOURS * NS_PER_HOUR
    hl_ns_q = Fraction(float(countdown_half_life_hours)) * NS_PER_HOUR
    pre_window_ns_q = Fraction(float(pre_event_window_hours)) * NS_PER_HOUR
    tau_post_ns_q = Fraction(float(post_event_tau_hours)) * NS_PER_HOUR

    def _proximity_from_ns(diff_ns: int) -> float:
        if diff_ns <= 0:
            return 1.0
        # Exact rational half-life floor k + frac in [0, 1):
        # Near the subnormal boundary (k >= 1020), evaluate 2**(-ratio_q) in 80-digit Decimal
        # for single IEEE 754 rounding (both 1075d - 1ns -> s AND 31h hl subnormal cliff -> s)!
        ratio_q = Fraction(diff_ns) / hl_ns_q
        k_int = int(ratio_q)
        if k_int >= 1075:
            return 0.0
        if k_int >= 1020:
            with localcontext() as ctx:
                ctx.prec = 80
                r_dec = Decimal(ratio_q.numerator) / Decimal(ratio_q.denominator)
                ln2_dec = Decimal(2).ln()
                return float((-r_dec * ln2_dec).exp())
        frac_q = ratio_q - k_int
        return _ldexp_power_of_two_scalar(math.exp(-float(frac_q) * _LN2), -k_int)

    for k in range(t_len):
        tk = int(dec_ts[k])
        # Deterministic 8h funding clock (00:00, 08:00, 16:00 UTC)
        mod_ns = tk % ns_per_8h
        rem_ns = ns_per_8h - mod_ns if mod_ns != 0 else ns_per_8h
        funding_rem_ns[k] = rem_ns
        hrs_rem = float(rem_ns) / float(NS_PER_HOUR)
        phase = 2.0 * math.pi * (float(mod_ns) / float(ns_per_8h))
        funding_hours[k] = hrs_rem
        funding_sin[k] = math.sin(phase)
        funding_cos[k] = math.cos(phase)

        d_utc = _utc_datetime_from_ns(tk).date()
        is_opex[k] = 1.0 if _is_third_friday(d_utc) else 0.0
        me = _is_month_end_window(d_utc)
        is_month_end[k] = 1.0 if me else 0.0
        is_quarter_end[k] = 1.0 if (me and d_utc.month in (3, 6, 9, 12)) else 0.0

    # Pre-event countdowns & post-event exponential impulse per event_type.
    # Group equal-timestamp realized events in exact Fraction BEFORE common decay so exact
    # cancellations like [2**53 + 2, -2**53, -2] at age 1*tau yield exact 0.0, AND reduce
    # cross-type totals per decision k on the fly in O(T + E) memory (zero quadratic storage!).
    def _group_realized_by_ts(
        items: list[tuple[int, float]],
    ) -> list[tuple[int, Fraction, int]]:
        if not items:
            return []
        srt = sorted(items, key=lambda x: x[0])
        grouped: list[tuple[int, Fraction, int]] = []
        for av_ns, surp in srt:
            sq = Fraction(surp) if math.isfinite(surp) else Fraction(0)
            if grouped and grouped[-1][0] == av_ns:
                prev_av, prev_sq, prev_cnt = grouped[-1]
                grouped[-1] = (prev_av, prev_sq + sq, prev_cnt + 1)
            else:
                grouped.append((av_ns, sq, 1))
        return grouped

    all_real_raw: list[tuple[int, float]] = []
    for e_idx, et_name in enumerate(e_types):
        sched_list = sched_by_type[e_idx]
        real_grouped = _group_realized_by_ts(real_by_type[e_idx])
        all_real_raw.extend(real_by_type[e_idx])

        for k in range(t_len):
            tk = int(dec_ts[k])
            # Strictly filter schedule records ALREADY KNOWN at tk (known_ns <= tk)
            any_known_at_tk = False
            best_diff_ns: int | None = None
            for known_ns, sched_ns in sched_list:
                if known_ns <= tk:
                    any_known_at_tk = True
                    if tk <= sched_ns:
                        diff_ns = sched_ns - tk
                        if best_diff_ns is None or diff_ns < best_diff_ns:
                            best_diff_ns = diff_ns

            # FUNDING_8H falls back to deterministic UTC 8h clock strictly when NO explicit
            # FUNDING_8H schedule record is known at tk (zero dependence on future records!)
            if et_name == "FUNDING_8H" and not any_known_at_tk:
                rem_k = int(funding_rem_ns[k])
                hours_to_next[k, e_idx] = min(max_countdown_hours, float(funding_hours[k]))
                proximity_decay[k, e_idx] = _proximity_from_ns(rem_k)
                in_pre_window[k, e_idx] = 1.0 if Fraction(rem_k) <= pre_window_ns_q else 0.0
                countdown_presence[k, e_idx] = ERA_FRESH
                presence[k, e_idx] = ERA_FRESH
            elif best_diff_ns is not None:
                raw_hrs = float(best_diff_ns) / float(NS_PER_HOUR)
                hours_to_next[k, e_idx] = min(max_countdown_hours, raw_hrs)
                proximity_decay[k, e_idx] = _proximity_from_ns(best_diff_ns)
                # Exact integer-ns membership check (200d + 1ns stays outside 4800h window!)
                in_pre_window[k, e_idx] = 1.0 if Fraction(best_diff_ns) <= pre_window_ns_q else 0.0
                countdown_presence[k, e_idx] = ERA_FRESH
                presence[k, e_idx] = ERA_FRESH

            # Strictly causal post-event impulse decay: ONLY event_avail_ts_ns <= tk
            if real_grouped:
                s_scaled: list[tuple[float, float, int]] = []
                a_terms: list[float] = []
                for avail_ns, surp_sum_q, ev_cnt in real_grouped:
                    if avail_ns > tk:
                        break
                    dt_q = Fraction(tk - avail_ns) / tau_post_ns_q
                    u_post = _fraction_to_fp64_safe(dt_q)
                    if surp_sum_q != 0:
                        m_sq, e_sq = _fraction_to_mant_exp(abs(surp_sum_q))
                        md, ed = _decay_scaled_fp64(m_sq, e_sq, u_post, u_exact_q=dt_q)
                        if md != 0.0:
                            s_scaled.append((1.0 if surp_sum_q > 0 else -1.0, md, ed))
                    a_terms.append(_mul_exp_neg_fp64(float(ev_cnt), u_post, u_exact_q=dt_q))
                if a_terms:
                    post_impulse[k, e_idx] = _sum_signed_scaled_fp64(s_scaled)
                    post_activity[k, e_idx] = _exact_finite_sum_fp64(a_terms)
                    post_presence[k, e_idx] = ERA_FRESH
                    presence[k, e_idx] = ERA_FRESH

    # O(T + E) memory cross-type realized impulse total (equal-age scores summed in Fraction first!)
    all_real_grouped = _group_realized_by_ts(all_real_raw)
    post_impulse_total = np.zeros(t_len, dtype=np.float64)
    if all_real_grouped:
        for k in range(t_len):
            tk = int(dec_ts[k])
            tot_scaled: list[tuple[float, float, int]] = []
            for avail_ns, surp_sum_q, _ev_cnt in all_real_grouped:
                if avail_ns > tk:
                    break
                if surp_sum_q == 0:
                    continue
                dt_q = Fraction(tk - avail_ns) / tau_post_ns_q
                u_post = _fraction_to_fp64_safe(dt_q)
                m_sq, e_sq = _fraction_to_mant_exp(abs(surp_sum_q))
                md, ed = _decay_scaled_fp64(m_sq, e_sq, u_post, u_exact_q=dt_q)
                if md != 0.0:
                    tot_scaled.append((1.0 if surp_sum_q > 0 else -1.0, md, ed))
            if tot_scaled:
                post_impulse_total[k] = _sum_signed_scaled_fp64(tot_scaled)

    return {
        "event_types": e_types,
        "hours_to_next": hours_to_next,
        "proximity_decay": proximity_decay,
        "in_pre_window": in_pre_window,
        "post_event_impulse": post_impulse,
        "post_event_impulse_total": post_impulse_total,
        "post_event_activity": post_activity,
        "funding_8h_hours_to_reset": funding_hours,
        "funding_8h_phase_sin": funding_sin,
        "funding_8h_phase_cos": funding_cos,
        "is_opex_day": is_opex,
        "is_month_end_window": is_month_end,
        "is_quarter_end_window": is_quarter_end,
        "presence_mask": presence,
        "countdown_presence_mask": countdown_presence,
        "post_event_presence_mask": post_presence,
    }


# ---------------------------------------------------------------------------
# 6. Perspective 2: Options Vol Term Structure, VRP & Crypto 8h Funding Carry
# ---------------------------------------------------------------------------


def binance_funding_rate_from_premium_fp64(
    premium_index: np.ndarray | Sequence[float],
    *,
    interest_rate_8h: float = BINANCE_INTEREST_RATE_8H,
    clamp_bound: float = BINANCE_CLAMP_BOUND,
) -> np.ndarray:
    """Official Binance USD-M 8h funding formula: ``F = P + clamp(I - P, -0.05%, +0.05%)``."""
    p = _as_float64_masked_to_nan(premium_index)
    clamped = np.clip(float(interest_rate_8h) - p, -float(clamp_bound), float(clamp_bound))
    return np.where(np.isfinite(p), p + clamped, np.nan)


def vol_term_structure_and_carry_fp64(
    *,
    vix: np.ndarray | Sequence[float] | None = None,
    rv_21d_ann: np.ndarray | Sequence[float] | None = None,
    vix1d: np.ndarray | Sequence[float] | None = None,
    vix9d: np.ndarray | Sequence[float] | None = None,
    vix3m: np.ndarray | Sequence[float] | None = None,
    vvix: np.ndarray | Sequence[float] | None = None,
    skew: np.ndarray | Sequence[float] | None = None,
    funding_rate_8h: np.ndarray | Sequence[float] | None = None,
    premium_index_8h: np.ndarray | Sequence[float] | None = None,
    timestamps_ns: np.ndarray | Sequence[int] | None = None,
    zscore_window: int = 252,
    min_zscore_obs: int = 21,
    funding_cum_window_8h: int = 21,
    data_mode: DataMode | Enum | str | int = DataMode.MODE_A_PRE2024,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Strictly causal FP64 options vol term structure, VRP & Crypto 8h funding carry.

    - Slopes: ``log(VIX3M/VIX)``, ``log(VIX/VIX9D)``, ``log(VIX9D/VIX1D)``
    - Contango ratio: ``(VIX3M - VIX) / max(VIX, eps)``
    - Curvature (30d butterfly): ``log(VIX) - 0.5 * (log(VIX9D) + log(VIX3M))``
    - ``VVIX`` / ``SKEW`` z-scores: strictly lagged ``[t - W, t - 1]`` Welford stats
      (zero contemporaneous or future distribution leak!)
    - Matched-unit VRP (Bollerslev-Tauchen-Zhou 2009): ``(VIX/100)^2 - rv_21d_ann^2``
    - Crypto 8h funding carry: exact simple (``1095 * F_8h``), compounded
      (``expm1(1095 * log1p(F_8h))``), 7d cumulative Neumaier drag, and lagged z-score.
    """
    mode = coerce_data_mode(data_mode)
    candidates = [
        arr
        for arr in (
            vix,
            rv_21d_ann,
            vix1d,
            vix9d,
            vix3m,
            vvix,
            skew,
            funding_rate_8h,
            premium_index_8h,
            timestamps_ns,
        )
        if arr is not None
    ]
    if not candidates:
        raise ValueError("At least one volatility or funding carry series must be provided")

    t_len = int(np.asarray(candidates[0]).shape[0])
    ts_arr: np.ndarray | None = None
    if timestamps_ns is not None:
        ts_arr = _assert_mode_a_ts_array(timestamps_ns, mode, "timestamps_ns")
        if ts_arr.shape != (t_len,):
            raise ValueError(f"timestamps_ns shape {ts_arr.shape} != ({t_len},)")
        if ts_arr.size > 1 and np.any(ts_arr[1:] < ts_arr[:-1]):
            raise ValueError("timestamps_ns must be monotonic non-decreasing")

    def _to_1d(arr: np.ndarray | Sequence[float] | None, label: str) -> np.ndarray | None:
        if arr is None:
            return None
        a = _as_float64_masked_to_nan(arr)
        if a.shape != (t_len,):
            raise ValueError(f"{label} shape {a.shape} != ({t_len},)")
        return a

    vix_a = _to_1d(vix, "vix")
    rv_a = _to_1d(rv_21d_ann, "rv_21d_ann")
    vix1d_a = _to_1d(vix1d, "vix1d")
    vix9d_a = _to_1d(vix9d, "vix9d")
    vix3m_a = _to_1d(vix3m, "vix3m")
    vvix_a = _to_1d(vvix, "vvix")
    skew_a = _to_1d(skew, "skew")
    fund_a = _to_1d(funding_rate_8h, "funding_rate_8h")
    prem_a = _to_1d(premium_index_8h, "premium_index_8h")

    def _log_ratio(a: np.ndarray | None, b: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        if a is None or b is None:
            return (
                np.full(t_len, np.nan, dtype=np.float64),
                np.full(t_len, ERA_ABSENT, dtype=np.int8),
            )
        val = np.full(t_len, np.nan, dtype=np.float64)
        msk = np.full(t_len, ERA_ABSENT, dtype=np.int8)
        for i in range(t_len):
            lr = _safe_log_ratio_fp64(float(a[i]), float(b[i]))
            if math.isfinite(lr):
                val[i] = lr
                msk[i] = ERA_FRESH
        return val, msk

    def _lagged_zscore(a: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        if a is None:
            return (
                np.full(t_len, np.nan, dtype=np.float64),
                np.full(t_len, ERA_ABSENT, dtype=np.int8),
            )
        _mu_l, sd_l = _rolling_lagged_welford_mean_std(
            a, zscore_window, min_obs=min_zscore_obs, ddof=1
        )
        req_z = max(min_zscore_obs, 2)
        val = np.full(t_len, np.nan, dtype=np.float64)
        for i in range(1, t_len):
            xi = float(a[i])
            sdi = float(sd_l[i])
            if not (math.isfinite(xi) and math.isfinite(sdi) and sdi > eps):
                continue
            lo = max(0, i - zscore_window)
            win = a[lo:i]
            win_fin = win[np.isfinite(win)]
            cnt = int(win_fin.size)
            if cnt < req_z:
                continue
            # Exact centered difference in Fraction (invariant to +2**53 common offset AND 2**600!)
            xi_q = Fraction(xi)
            diff_q = sum((xi_q - Fraction(float(w)) for w in win_fin), Fraction(0)) / cnt
            z_i = _fraction_to_fp64_safe(diff_q / Fraction(sdi))
            if math.isfinite(z_i):
                val[i] = z_i
        msk = np.where(
            np.isfinite(val), ERA_FRESH, np.where(np.isfinite(a), ERA_STALE, ERA_ABSENT)
        ).astype(np.int8)
        return val, msk

    slope_3m_1m, m_3m_1m = _log_ratio(vix3m_a, vix_a)
    slope_1m_9d, m_1m_9d = _log_ratio(vix_a, vix9d_a)
    slope_9d_1d, m_9d_1d = _log_ratio(vix9d_a, vix1d_a)

    # Contango ratio (VIX3M - VIX) / max(VIX, eps) (matching documented formula, -W error safe!)
    if vix3m_a is not None and vix_a is not None:
        ok_c = np.isfinite(vix3m_a) & np.isfinite(vix_a) & (vix3m_a > 0.0) & (vix_a > 0.0)
        v3_safe = np.where(ok_c, vix3m_a, 1.0)
        v_safe = np.where(ok_c, vix_a, 1.0)
        denom_c = np.maximum(v_safe, eps)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            contango = np.where(ok_c, (v3_safe - v_safe) / denom_c, np.nan)
    else:
        contango = np.full(t_len, np.nan, dtype=np.float64)

    # Curvature butterfly: log(VIX) - 0.5*(log(VIX9D) + log(VIX3M)) = 0.5*log(VIX^2 / (VIX9D*VIX3M))
    # Exact Fraction relative difference near equality (e.g. 100, 100+2**-46, 100 -> 1.421e-16)!
    if vix_a is not None and vix9d_a is not None and vix3m_a is not None:
        curvature = np.full(t_len, np.nan, dtype=np.float64)
        m_curv = np.full(t_len, ERA_ABSENT, dtype=np.int8)
        for i in range(t_len):
            v_i = float(vix_a[i])
            v9_i = float(vix9d_a[i])
            v3_i = float(vix3m_a[i])
            if not (
                math.isfinite(v_i)
                and math.isfinite(v9_i)
                and math.isfinite(v3_i)
                and v_i > 0.0
                and v9_i > 0.0
                and v3_i > 0.0
            ):
                continue
            q_num = Fraction(v_i) * Fraction(v_i)
            q_den = Fraction(v9_i) * Fraction(v3_i)
            if q_num == q_den:
                c_i = 0.0
            else:
                q_diff = q_num - q_den
                if abs(q_diff) <= q_den:
                    rel = float(q_diff / q_den)
                    c_i = (
                        0.5 * math.log1p(rel)
                        if -0.5 <= rel <= 1.0
                        else 0.5
                        * (_safe_log_ratio_fp64(v_i, v9_i) + _safe_log_ratio_fp64(v_i, v3_i))
                    )
                else:
                    c_i = 0.5 * (_safe_log_ratio_fp64(v_i, v9_i) + _safe_log_ratio_fp64(v_i, v3_i))
            if math.isfinite(c_i):
                curvature[i] = c_i
                m_curv[i] = ERA_FRESH
    else:
        curvature = np.full(t_len, np.nan, dtype=np.float64)
        m_curv = np.full(t_len, ERA_ABSENT, dtype=np.int8)

    vvix_z, m_vvix = _lagged_zscore(vvix_a)
    skew_z, m_skew = _lagged_zscore(skew_a)

    # Matched-unit Variance Risk Premium: factored (iv - rv) * (iv + rv) prevents inf - inf = NaN!
    if vix_a is not None and rv_a is not None:
        vrp = np.full(t_len, np.nan, dtype=np.float64)
        vrp_log = np.full(t_len, np.nan, dtype=np.float64)
        m_vrp = np.full(t_len, ERA_ABSENT, dtype=np.int8)
        for i in range(t_len):
            vx_i = float(vix_a[i])
            rv_i = float(rv_a[i])
            if not (math.isfinite(vx_i) and math.isfinite(rv_i) and vx_i > 0.0 and rv_i >= 0.0):
                continue
            iv_q = Fraction(vx_i) / 100
            rv_q = Fraction(rv_i)
            vrp_q = (iv_q - rv_q) * (iv_q + rv_q)
            vrp_i = _fraction_to_fp64_safe(vrp_q)
            iv_i = vx_i / 100.0
            vrp_log_i = _safe_log_ratio_fp64(max(iv_i, 1e-6), max(rv_i, 1e-4))
            if math.isfinite(vrp_i):
                vrp[i] = vrp_i
                vrp_log[i] = vrp_log_i
                m_vrp[i] = ERA_FRESH
    else:
        vrp = np.full(t_len, np.nan, dtype=np.float64)
        vrp_log = np.full(t_len, np.nan, dtype=np.float64)
        m_vrp = np.full(t_len, ERA_ABSENT, dtype=np.int8)

    # Crypto 8h annualized funding carry (exact published formula, zero silent 0.5 clipping,
    # and true 7-day elapsed timestamp window whenever timestamps_ns is supplied!)
    if fund_a is not None:
        eff_fund = fund_a
    elif prem_a is not None:
        eff_fund = binance_funding_rate_from_premium_fp64(prem_a)
    else:
        eff_fund = None

    if eff_fund is not None:
        if (
            isinstance(funding_cum_window_8h, bool)
            or not isinstance(funding_cum_window_8h, int)
            or funding_cum_window_8h < 1
        ):
            raise ValueError(
                f"funding_cum_window_8h must be an integer >= 1, got {funding_cum_window_8h!r}"
            )
        ok_f = np.isfinite(eff_fund)
        valid_domain_f = ok_f & (eff_fund > -1.0)
        eff_safe = np.where(ok_f, eff_fund, 0.0)
        with np.errstate(over="ignore", invalid="ignore"):
            fund_ann_simple = np.where(ok_f, eff_safe * BINANCE_FUNDING_PERIODS_PER_YEAR, np.nan)
        fund_ann_comp = np.full(t_len, np.nan, dtype=np.float64)
        for t in range(t_len):
            ft = float(eff_fund[t])
            if not math.isfinite(ft) or ft <= -1.0:
                # Out-of-domain for real-valued log1p(F): keep NaN & ERA_ABSENT!
                continue
            exponent = BINANCE_FUNDING_PERIODS_PER_YEAR * math.log1p(ft)
            if exponent > 709.782712893384:
                fund_ann_comp[t] = math.inf
            elif exponent < -745.0:
                fund_ann_comp[t] = -1.0
            else:
                fund_ann_comp[t] = math.expm1(exponent)

        fund_cum_7d = np.full(t_len, np.nan, dtype=np.float64)
        window_ns = int(funding_cum_window_8h) * BINANCE_FUNDING_INTERVAL_HOURS * NS_PER_HOUR
        for t in range(t_len):
            if ts_arr is not None:
                # Half-open (ts[t] - window_ns, ts[t]]: exactly 21 settlements on an 8h grid!
                lo_cutoff = int(ts_arr[t]) - window_ns
                lo = (
                    0
                    if lo_cutoff < INT64_MIN
                    else int(np.searchsorted(ts_arr, lo_cutoff, side="right"))
                )
            else:
                lo = max(0, t - funding_cum_window_8h + 1)
            seg = eff_fund[lo : t + 1]
            fin = [float(x) for x in seg if math.isfinite(float(x))]
            if fin:
                fund_cum_7d[t] = _exact_finite_sum_fp64(fin)
        fund_z, _ = _lagged_zscore(fund_ann_simple)
        m_fund_simple = np.where(np.isfinite(fund_ann_simple), ERA_FRESH, ERA_ABSENT).astype(
            np.int8
        )
        m_fund_comp = np.where(
            valid_domain_f & np.isfinite(fund_ann_comp), ERA_FRESH, ERA_ABSENT
        ).astype(np.int8)
        m_fund = m_fund_comp
    else:
        eff_fund = np.full(t_len, np.nan, dtype=np.float64)
        fund_ann_simple = np.full(t_len, np.nan, dtype=np.float64)
        fund_ann_comp = np.full(t_len, np.nan, dtype=np.float64)
        fund_cum_7d = np.full(t_len, np.nan, dtype=np.float64)
        fund_z = np.full(t_len, np.nan, dtype=np.float64)
        m_fund_simple = np.full(t_len, ERA_ABSENT, dtype=np.int8)
        m_fund_comp = np.full(t_len, ERA_ABSENT, dtype=np.int8)
        m_fund = np.full(t_len, ERA_ABSENT, dtype=np.int8)

    return {
        "vix_slope_3m_1m": slope_3m_1m,
        "vix_slope_1m_9d": slope_1m_9d,
        "vix_slope_9d_1d": slope_9d_1d,
        "vix_contango_ratio": contango,
        "vix_curvature": curvature,
        "vvix_zscore": vvix_z,
        "skew_zscore": skew_z,
        "vrp": vrp,
        "vrp_log": vrp_log,
        "funding_rate_8h_effective": eff_fund,
        "funding_ann_simple": fund_ann_simple,
        "funding_ann_compounded": fund_ann_comp,
        "funding_cum_7d": fund_cum_7d,
        "funding_carry_zscore": fund_z,
        "presence_masks": {
            "vix_slope_3m_1m": m_3m_1m,
            "vix_slope_1m_9d": m_1m_9d,
            "vix_slope_9d_1d": m_9d_1d,
            "vix_curvature": m_curv,
            "vvix_zscore": m_vvix,
            "skew_zscore": m_skew,
            "vrp": m_vrp,
            "funding_carry": m_fund,
            "funding_simple": m_fund_simple,
            "funding_compounded": m_fund_comp,
        },
    }


# ---------------------------------------------------------------------------
# 7. Unified MultiScaleContextRouter (ALL 12 Horizons + Era Honesty + Mode A)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MultiScaleContextStreams:
    """Container of raw causal input streams with explicit UTC ``avail_ts_ns`` timestamps.

    Every stream is optional; omitted streams deterministically emit ``ERA_ABSENT = -1``
    masks and ``0.0`` finite values in the routed tensor.
    """

    # Perspective 1: Intraday bars & Hawkes / news streams
    intraday_avail_ts_ns: np.ndarray | None = None
    intraday_close: np.ndarray | None = None
    intraday_volume: np.ndarray | None = None
    hawkes_event_ts_ns: np.ndarray | None = None
    hawkes_marks: np.ndarray | None = None
    news_avail_ts_ns: np.ndarray | None = None
    news_impulse_scores: np.ndarray | None = None

    # Perspective 2: Daily OHLC (for LPS overnight vs intraday), vol term structure & carry
    daily_avail_ts_ns: np.ndarray | None = None
    daily_open: np.ndarray | None = None
    daily_close: np.ndarray | None = None
    daily_is_open_decision: bool = False  # True -> at open O_t (strictly blocks C_t!)
    daily_open_avail_ts_ns: np.ndarray | None = None
    daily_close_avail_ts_ns: np.ndarray | None = None

    vol_avail_ts_ns: np.ndarray | None = None
    vix: np.ndarray | None = None
    rv_21d_ann: np.ndarray | None = None
    vix1d: np.ndarray | None = None
    vix9d: np.ndarray | None = None
    vix3m: np.ndarray | None = None
    vvix: np.ndarray | None = None
    skew: np.ndarray | None = None

    funding_avail_ts_ns: np.ndarray | None = None
    funding_rate_8h: np.ndarray | None = None
    premium_index_8h: np.ndarray | None = None

    short_vol_avail_ts_ns: np.ndarray | None = None
    short_vol_ratio: np.ndarray | None = None

    limit_halt_avail_ts_ns: np.ndarray | None = None
    limit_halt_proximity: np.ndarray | None = None

    # Calendar & Cross-Asset / Cross-Market UTC Lead-Lag
    scheduled_events: Sequence[ScheduledEventV15] = ()
    cross_asset_avail_ts_ns: np.ndarray | None = None
    cross_asset_returns: np.ndarray | None = None
    cross_asset_weights: np.ndarray | None = None
    target_asset_idx: int = -1  # >= 0 enforces ex-i LOO; -1 for cross-market aggregate

    # Perspective 3: Multi-Day to Annual PIT Macro / Factor / Systemic Risk streams
    macro_avail_ts_ns: np.ndarray | None = None
    yield_curve_slope_10y_2y: np.ndarray | None = None
    credit_spread_oas: np.ndarray | None = None
    pit_macro_innovation_shock: np.ndarray | None = None
    real_rate_pit: np.ndarray | None = None
    shiller_cape_pit4m: np.ndarray | None = None

    factor_avail_ts_ns: np.ndarray | None = None
    factor_term_momentum: np.ndarray | None = None
    factor_crowding_dispersion: np.ndarray | None = None
    rmt_absorption_ratio: np.ndarray | None = None
    mahalanobis_turbulence: np.ndarray | None = None
    delist_p_ruin_hazard: np.ndarray | None = None


@dataclass(frozen=True)
class MultiScaleContextResult:
    """Clean, typed, 100%-finite routed multi-scale context tensor across ALL 12 horizons."""

    horizons: tuple[str, ...]
    feature_names: tuple[str, ...]
    tensor: np.ndarray  # [H, F] float64, guaranteed 100% finite
    presence_mask: np.ndarray  # [H, F] int8 in {-1 (ERA_ABSENT), 0 (STALE_PIT), 1 (FRESH)}
    horizon_active_mask: np.ndarray  # [H] int8 in {-1, 1}
    horizon_band_weights: np.ndarray  # [H, F] float64
    decision_ts_ns: int
    market_id: MarketId
    era_year: int
    data_mode: DataMode
    schema_version: str = "v15.multiscale_phd_ctx.1"

    def route_horizon_slice(self, horizon_code: str) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(values[F], presence_mask[F])`` for a single horizon code."""
        idx = self.horizons.index(horizon_code)
        return self.tensor[idx].copy(), self.presence_mask[idx].copy()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "decision_ts_ns": self.decision_ts_ns,
            "market_id": self.market_id.name,
            "era_year": self.era_year,
            "data_mode": self.data_mode.name,
            "horizons": list(self.horizons),
            "feature_names": list(self.feature_names),
            "horizon_active_mask": self.horizon_active_mask.tolist(),
            "n_fresh_slots": int(np.sum(self.presence_mask == ERA_FRESH)),
            "n_absent_slots": int(np.sum(self.presence_mask == ERA_ABSENT)),
            "all_finite": bool(np.isfinite(self.tensor).all()),
        }


class MultiScaleContextRouter:
    """Unified strictly-causal FP64 multi-scale context router across ALL 12 horizons.

    Enforces:
    1. Hard ``MODE_A_PRE2024`` seal (rejects ``decision_ts_ns >= 2024-01-01`` AND any
       stream timestamp ``>= 2024-01-01`` under Mode A).
    2. Strict ``avail_ts_ns <= decision_ts_ns`` slicing on every single input stream
       (mutating any bar/event with ``avail_ts_ns > decision_ts_ns`` changes output by
       literal ``0.000e+00`` across ALL 12 horizons!).
    3. Honest ``[ERA_ABSENT] = -1`` masking for pre-1992 horizons/channels and missing
       streams, with 100% finite FP64 output tensors (zero NaN / ±Inf).
    """

    def __init__(
        self,
        *,
        horizons: Sequence[str] = ALL_12_HORIZONS,
        hawkes_taus_sec: Sequence[float] = DEFAULT_HAWKES_TAUS_SEC,
        news_tau_sec: float = 3600.0,
        bvc_window: int = 20,
        bvc_min_obs: int = 5,
        lps_window: int = 20,
        lps_min_obs: int = 5,
        vol_zscore_window: int = 60,
        vol_min_zscore_obs: int = 10,
        max_lead_lag_staleness_ns: int | None = 3 * NS_PER_DAY,
    ) -> None:
        h_tup = tuple(horizons)
        if not h_tup:
            raise ValueError("horizons must be non-empty")
        for hc in h_tup:
            if hc not in HORIZON_BAND_SPECS:
                raise ValueError(f"Unknown horizon code {hc!r}; expected subset of ALL_12_HORIZONS")
        self.horizons: tuple[str, ...] = h_tup
        taus_tup = tuple(float(t) for t in hawkes_taus_sec)
        if taus_tup != DEFAULT_HAWKES_TAUS_SEC:
            raise ValueError(
                f"MultiScaleContextRouter canonical channels hawkes_intensity_{{5m,15m,60m,1d}} "
                f"require hawkes_taus_sec == {DEFAULT_HAWKES_TAUS_SEC}, got {taus_tup!r}; "
                "call hawkes_causal_intensity_fp64() directly for custom decay scales"
            )
        self._hawkes_taus_sec: tuple[float, ...] = taus_tup
        if isinstance(news_tau_sec, bool):
            raise TypeError("news_tau_sec must be a finite positive float, got bool")
        nt_val = float(news_tau_sec)
        if not math.isfinite(nt_val) or nt_val <= 0.0:
            raise ValueError(f"news_tau_sec must be finite and > 0, got {news_tau_sec!r}")
        self._news_tau_sec: float = nt_val
        for p_name, p_val in (
            ("bvc_window", bvc_window),
            ("bvc_min_obs", bvc_min_obs),
            ("lps_window", lps_window),
            ("lps_min_obs", lps_min_obs),
            ("vol_zscore_window", vol_zscore_window),
            ("vol_min_zscore_obs", vol_min_zscore_obs),
        ):
            if isinstance(p_val, bool) or not isinstance(p_val, int) or p_val < 2:
                raise ValueError(f"{p_name} must be an integer >= 2, got {p_val!r}")
        if max_lead_lag_staleness_ns is not None and (
            isinstance(max_lead_lag_staleness_ns, bool)
            or not isinstance(max_lead_lag_staleness_ns, int)
            or max_lead_lag_staleness_ns < 0
        ):
            raise ValueError(
                f"max_lead_lag_staleness_ns must be int >= 0 or None, "
                f"got {max_lead_lag_staleness_ns!r}"
            )
        self.bvc_window: int = int(bvc_window)
        self.bvc_min_obs: int = int(bvc_min_obs)
        self.lps_window: int = int(lps_window)
        self.lps_min_obs: int = int(lps_min_obs)
        self.vol_zscore_window: int = int(vol_zscore_window)
        self.vol_min_zscore_obs: int = int(vol_min_zscore_obs)
        self.max_lead_lag_staleness_ns: int | None = max_lead_lag_staleness_ns

    @property
    def hawkes_taus_sec(self) -> tuple[float, ...]:
        """Read-only canonical Hawkes decay periods ``(300, 900, 3600, 86400)``."""
        return self._hawkes_taus_sec

    @property
    def news_tau_sec(self) -> float:
        """Read-only validated positive finite news exponential decay constant (seconds)."""
        return self._news_tau_sec

    @staticmethod
    def _prefix_slice_by_avail(
        avail_ts_ns: np.ndarray,
        decision_ts_ns: int,
        data_mode: DataMode,
        name: str,
    ) -> tuple[np.ndarray, int]:
        """Validate Mode A seal & monotonicity; return ``(ts_int64, causal_prefix_len)``."""
        ts = _assert_mode_a_ts_array(avail_ts_ns, data_mode, name)
        if ts.ndim != 1:
            raise ValueError(f"{name} must be 1D, got shape {ts.shape}")
        if ts.size > 1 and np.any(ts[1:] < ts[:-1]):
            raise ValueError(f"{name} must be monotonic non-decreasing")
        return ts, int(np.searchsorted(ts, decision_ts_ns, side="right"))

    @staticmethod
    def _latest_causal_scalar(
        avail_ts_ns: np.ndarray | None,
        values: np.ndarray | None,
        decision_ts_ns: int,
        data_mode: DataMode,
        name: str,
        *,
        min_avail_ts_ns: int | None = None,
    ) -> tuple[float, int]:
        if avail_ts_ns is None or values is None:
            return 0.0, ERA_ABSENT
        ts, n_ok = MultiScaleContextRouter._prefix_slice_by_avail(
            avail_ts_ns, decision_ts_ns, data_mode, f"{name}_avail_ts_ns"
        )
        v_arr = _as_float64_masked_to_nan(values)
        if v_arr.shape != ts.shape:
            raise ValueError(f"{name} length mismatch vs avail_ts_ns")
        lo = (
            0
            if min_avail_ts_ns is None
            else int(np.searchsorted(ts[:n_ok], min_avail_ts_ns, side="left"))
        )
        if n_ok <= lo:
            return 0.0, ERA_ABSENT
        # Walk backward inside post-inception causal prefix to last finite observation!
        for idx in range(n_ok - 1, lo - 1, -1):
            val = float(v_arr[idx])
            if math.isfinite(val):
                return val, ERA_FRESH
        return 0.0, ERA_ABSENT

    def route(
        self,
        streams: MultiScaleContextStreams,
        *,
        decision_ts_ns: int,
        market_id: MarketId | Enum | int | str,
        era_year: int | None = None,
        data_mode: DataMode | Enum | str | int = DataMode.MODE_A_PRE2024,
    ) -> MultiScaleContextResult:
        """Compute & route strictly causal multi-scale PhD context tensor ``[H, 36]``."""
        mode = coerce_data_mode(data_mode)
        dec_ns = assert_utc_ns_int64(decision_ts_ns, "decision_ts_ns", data_mode=mode)
        mkt = _coerce_market_id(market_id)
        derived_year = _utc_datetime_from_ns(dec_ns).year
        if era_year is not None:
            if isinstance(era_year, bool) or not isinstance(era_year, int):
                raise TypeError("era_year must be int or None")
            if era_year != derived_year:
                raise ValueError(
                    f"era_year={era_year} contradicts decision_ts_ns UTC year {derived_year}"
                )
        eff_year = derived_year

        # Enforce hard Mode A (< 2024-01-01Z) and strict signed-int64 clock hygiene on EVERY
        # supplied *_avail_ts_ns / *_ts_ns clock array EVEN when paired value arrays are omitted!
        for clock_name, clock_arr in (
            ("hawkes_event_ts_ns", streams.hawkes_event_ts_ns),
            ("intraday_avail_ts_ns", streams.intraday_avail_ts_ns),
            ("news_avail_ts_ns", streams.news_avail_ts_ns),
            ("daily_avail_ts_ns", streams.daily_avail_ts_ns),
            ("daily_open_avail_ts_ns", streams.daily_open_avail_ts_ns),
            ("daily_close_avail_ts_ns", streams.daily_close_avail_ts_ns),
            ("vol_avail_ts_ns", streams.vol_avail_ts_ns),
            ("funding_avail_ts_ns", streams.funding_avail_ts_ns),
            ("short_vol_avail_ts_ns", streams.short_vol_avail_ts_ns),
            ("limit_halt_avail_ts_ns", streams.limit_halt_avail_ts_ns),
            ("cross_asset_avail_ts_ns", streams.cross_asset_avail_ts_ns),
            ("macro_avail_ts_ns", streams.macro_avail_ts_ns),
            ("factor_avail_ts_ns", streams.factor_avail_ts_ns),
        ):
            if clock_arr is not None:
                _assert_mode_a_ts_array(clock_arr, mode, clock_name)

        n_h = len(self.horizons)
        n_f = len(CONTEXT_FEATURE_NAMES)
        feat_vals = np.zeros(n_f, dtype=np.float64)
        feat_mask = np.full(n_f, ERA_ABSENT, dtype=np.int8)
        idx_of = {name: i for i, name in enumerate(CONTEXT_FEATURE_NAMES)}

        def _set_channel(name: str, val: float, status: int) -> None:
            fi = idx_of[name]
            if status == ERA_ABSENT or not math.isfinite(val):
                feat_vals[fi] = 0.0
                feat_mask[fi] = ERA_ABSENT
            else:
                feat_vals[fi] = 0.0 if val == 0.0 else float(val)
                feat_mask[fi] = int(status)

        # ---- 1. Hawkes multi-scale intensity (strictly inception <= ts <= dec_ns) ----
        if streams.hawkes_event_ts_ns is not None:
            hk_ts_all, n_hk = self._prefix_slice_by_avail(
                streams.hawkes_event_ts_ns, dec_ns, mode, "hawkes_event_ts_ns"
            )
            hk_m_all: np.ndarray | None = None
            if streams.hawkes_marks is not None:
                hk_m_all = _as_float64_masked_to_nan(streams.hawkes_marks)
                if hk_m_all.shape != hk_ts_all.shape:
                    raise ValueError("hawkes_marks length mismatch vs hawkes_event_ts_ns")
            hk_min_ts = _channel_inception_ts_ns("hawkes_intensity_5m", mkt)
            hk_lo = int(np.searchsorted(hk_ts_all[:n_hk], hk_min_ts, side="left"))
            if n_hk > hk_lo:
                hk_ts = hk_ts_all[hk_lo:n_hk]
                hk_m = (
                    hk_m_all[hk_lo:n_hk]
                    if hk_m_all is not None
                    else np.ones(n_hk - hk_lo, dtype=np.float64)
                )
                # Evaluate intensity right at decision_ts_ns by appending zero-mark query at dec_ns
                q_ts = np.append(hk_ts, np.int64(dec_ns))
                q_m = np.append(hk_m, 0.0)
                hk_res = hawkes_causal_intensity_fp64(
                    q_ts,
                    q_m,
                    taus_sec=self._hawkes_taus_sec,
                    times_are_ns=True,
                )
                hk_names = (
                    "hawkes_intensity_5m",
                    "hawkes_intensity_15m",
                    "hawkes_intensity_60m",
                    "hawkes_intensity_1d",
                )
                for s_i, ch_name in enumerate(hk_names):
                    if s_i < hk_res["kernel_state_pre"].shape[1]:
                        _set_channel(ch_name, float(hk_res["kernel_state_pre"][-1, s_i]), ERA_FRESH)

        # ---- 2. Intraday BVC toxicity & price-only BNS signed jump variation ----
        if streams.intraday_avail_ts_ns is not None and streams.intraday_close is not None:
            id_ts_all, n_id = self._prefix_slice_by_avail(
                streams.intraday_avail_ts_ns, dec_ns, mode, "intraday_avail_ts_ns"
            )
            id_c_all = _as_float64_masked_to_nan(streams.intraday_close)
            if id_c_all.shape != id_ts_all.shape:
                raise ValueError("intraday_close length mismatch vs intraday_avail_ts_ns")
            id_min_ts = _channel_inception_ts_ns("bns_signed_jump_var", mkt)
            id_lo = int(np.searchsorted(id_ts_all[:n_id], id_min_ts, side="left"))
            if n_id - id_lo >= 2:
                id_c = id_c_all[id_lo:n_id]
                if streams.intraday_volume is not None:
                    id_v_all = _as_float64_masked_to_nan(streams.intraday_volume)
                    if id_v_all.shape != id_ts_all.shape:
                        raise ValueError("intraday_volume length mismatch vs intraday_avail_ts_ns")
                    id_v = id_v_all[id_lo:n_id]
                    bvc = bvc_volume_clock_toxicity_fp64(
                        id_c,
                        id_v,
                        vol_window=self.bvc_window,
                        min_vol_obs=self.bvc_min_obs,
                    )
                    last_st = int(bvc["presence_mask"][-1])
                    _set_channel(
                        "bvc_order_imbalance", float(bvc["order_imbalance_ratio"][-1]), last_st
                    )
                    vpin_val = float(bvc["vpin_volume_clock"][-1])
                    vpin_st = int(bvc["vpin_vc_presence_mask"][-1])
                    if not math.isfinite(vpin_val) or vpin_st == ERA_ABSENT:
                        vpin_val = float(bvc["vpin_bar_proxy"][-1])
                        vpin_st = int(bvc["vpin_bar_presence_mask"][-1])
                    if math.isfinite(vpin_val) and vpin_st != ERA_ABSENT:
                        _set_channel("bvc_vpin_toxicity", vpin_val, vpin_st)
                    delta_p_bns = bvc["delta_p"][1:]
                else:
                    # Price-only BNS: volume is NOT required to compute log-return jump variation!
                    delta_p_bns = np.full(id_c.size - 1, np.nan, dtype=np.float64)
                    for j in range(1, id_c.size):
                        c_prev = float(id_c[j - 1])
                        c_curr = float(id_c[j])
                        if (
                            math.isfinite(c_prev)
                            and math.isfinite(c_curr)
                            and c_prev > 0.0
                            and c_curr > 0.0
                        ):
                            delta_p_bns[j - 1] = _safe_log_ratio_fp64(c_curr, c_prev)

                bns = bns_signed_jump_variation_fp64(
                    delta_p_bns, window=self.bvc_window, min_obs=self.bvc_min_obs
                )
                if bns["signed_jump_var"].size > 0 and math.isfinite(
                    float(bns["signed_jump_var"][-1])
                ):
                    _set_channel(
                        "bns_signed_jump_var", float(bns["signed_jump_var"][-1]), ERA_FRESH
                    )
                    _set_channel("bns_jump_share", float(bns["jump_share"][-1]), ERA_FRESH)

        # ---- 3. News arrival impulse decay (strictly inception <= avail_ts_ns <= dec_ns) ----
        if streams.news_avail_ts_ns is not None and streams.news_impulse_scores is not None:
            nw_ts_all, n_nw = self._prefix_slice_by_avail(
                streams.news_avail_ts_ns, dec_ns, mode, "news_avail_ts_ns"
            )
            nw_sc_all = _as_float64_masked_to_nan(streams.news_impulse_scores)
            if nw_sc_all.shape != nw_ts_all.shape:
                raise ValueError("news_impulse_scores length mismatch vs news_avail_ts_ns")
            nw_min_ts = _channel_inception_ts_ns("news_impulse_decay", mkt)
            nw_lo = int(np.searchsorted(nw_ts_all[:n_nw], nw_min_ts, side="left"))
            if n_nw > nw_lo:
                # Group identical news availability timestamps in exact Fraction BEFORE decay!
                nw_grouped: list[tuple[int, Fraction]] = []
                any_fin_nw = False
                for j in range(nw_lo, n_nw):
                    sc_j = float(nw_sc_all[j])
                    if not math.isfinite(sc_j):
                        continue
                    any_fin_nw = True
                    ts_j = int(nw_ts_all[j])
                    if nw_grouped and nw_grouped[-1][0] == ts_j:
                        nw_grouped[-1] = (ts_j, nw_grouped[-1][1] + Fraction(sc_j))
                    else:
                        nw_grouped.append((ts_j, Fraction(sc_j)))
                if any_fin_nw:
                    tau_nw_q = Fraction(self._news_tau_sec)
                    scaled_terms: list[tuple[float, float, int]] = []
                    for ts_j, sc_sum_q in nw_grouped:
                        if sc_sum_q == 0:
                            continue
                        dt_ns = dec_ns - ts_j
                        u_q = Fraction(dt_ns, NS_PER_SEC) / tau_nw_q if dt_ns > 0 else Fraction(0)
                        u_j = _fraction_to_fp64_safe(u_q)
                        m_sq, e_sq = _fraction_to_mant_exp(abs(sc_sum_q))
                        md, ed = _decay_scaled_fp64(m_sq, e_sq, u_j, u_exact_q=u_q)
                        if md != 0.0:
                            scaled_terms.append((1.0 if sc_sum_q > 0 else -1.0, md, ed))
                    _set_channel(
                        "news_impulse_decay", _sum_signed_scaled_fp64(scaled_terms), ERA_FRESH
                    )

        # ---- 4. Lou-Polk-Skouras Overnight vs Intraday Tug-of-War ----
        # Fail-closed open/close clock separation across ALL 12 horizons:
        # - If explicit ``daily_close_avail_ts_ns`` is supplied, row j close C_j is
        #   observable iff ``daily_close_avail_ts_ns[j] <= dec_ns`` (and not open-decision).
        # - If ``daily_close_avail_ts_ns`` is omitted (legacy single ``daily_avail_ts_ns``
        #   and/or ``daily_open_avail_ts_ns`` only), a same-day timestamp NEVER proves EOD
        #   close availability: row j close C_j is strictly blinded to NaN across ALL 12
        #   horizons (including H_1D, H_O2O, H_1W..H_1Y) unless row j is strictly prior
        #   both in timestamp (``ts < dec_ns``) AND in UTC calendar day
        #   (``ts // NS_PER_DAY < dec_ns // NS_PER_DAY``).
        o2o_lps_override: dict[str, tuple[float, int]] | None = None
        open_ts_src = (
            streams.daily_open_avail_ts_ns
            if streams.daily_open_avail_ts_ns is not None
            else (
                streams.daily_avail_ts_ns
                if streams.daily_avail_ts_ns is not None
                else streams.daily_close_avail_ts_ns
            )
        )
        if (
            open_ts_src is not None
            and streams.daily_open is not None
            and streams.daily_close is not None
        ):
            d_open_all = _as_float64_masked_to_nan(streams.daily_open)
            d_close_all = _as_float64_masked_to_nan(streams.daily_close)
            if (
                d_open_all.ndim != 1
                or d_close_all.ndim != 1
                or d_open_all.shape != d_close_all.shape
            ):
                raise ValueError("daily_open and daily_close must be matching 1D arrays")

            open_ts_arr = _assert_mode_a_ts_array(open_ts_src, mode, "daily_open_avail_ts_ns")
            if open_ts_arr.ndim != 1:
                raise ValueError("daily_open_avail_ts_ns must be 1D")
            if open_ts_arr.size > 1 and np.any(open_ts_arr[1:] < open_ts_arr[:-1]):
                raise ValueError("daily_open_avail_ts_ns must be monotonic non-decreasing")
            if open_ts_arr.shape != d_open_all.shape:
                raise ValueError("daily_open_avail_ts_ns length mismatch vs daily_open")
            n_dy = int(np.searchsorted(open_ts_arr, dec_ns, side="right"))

            legacy_ts_arr: np.ndarray | None = None
            if streams.daily_avail_ts_ns is not None:
                legacy_ts_arr = _assert_mode_a_ts_array(
                    streams.daily_avail_ts_ns, mode, "daily_avail_ts_ns"
                )
                if legacy_ts_arr.ndim != 1 or legacy_ts_arr.shape != d_close_all.shape:
                    raise ValueError("daily_avail_ts_ns length mismatch vs daily_close")
                if legacy_ts_arr.size > 1 and np.any(legacy_ts_arr[1:] < legacy_ts_arr[:-1]):
                    raise ValueError("daily_avail_ts_ns must be monotonic non-decreasing")
                if streams.daily_open_avail_ts_ns is not None and np.any(
                    legacy_ts_arr < open_ts_arr
                ):
                    raise ValueError("daily_avail_ts_ns cannot precede daily_open_avail_ts_ns")

            explicit_close_ts_arr: np.ndarray | None = None
            if streams.daily_close_avail_ts_ns is not None:
                explicit_close_ts_arr = _assert_mode_a_ts_array(
                    streams.daily_close_avail_ts_ns, mode, "daily_close_avail_ts_ns"
                )
                if (
                    explicit_close_ts_arr.ndim != 1
                    or explicit_close_ts_arr.shape != d_close_all.shape
                ):
                    raise ValueError("daily_close_avail_ts_ns length mismatch vs daily_close")
                if explicit_close_ts_arr.size > 1 and np.any(
                    explicit_close_ts_arr[1:] < explicit_close_ts_arr[:-1]
                ):
                    raise ValueError("daily_close_avail_ts_ns must be monotonic non-decreasing")
                if np.any(explicit_close_ts_arr < open_ts_arr):
                    raise ValueError("daily_close_avail_ts_ns cannot precede open availability")

            lps_min_ts = _channel_inception_ts_ns("lps_tug_of_war_spread", mkt)
            dy_lo = int(np.searchsorted(open_ts_arr[:n_dy], lps_min_ts, side="left"))
            if n_dy - dy_lo >= 2:
                d_o = d_open_all[dy_lo:n_dy]
                d_c_raw = d_close_all[dy_lo:n_dy].copy()

                if explicit_close_ts_arr is not None:
                    c_avail_slice = explicit_close_ts_arr[dy_lo:n_dy]
                    c_ok = c_avail_slice <= dec_ns
                    d_c_raw = np.where(c_ok, d_c_raw, np.nan)
                    if streams.daily_is_open_decision:
                        d_c_raw[-1] = np.nan
                    last_close_avail = (not streams.daily_is_open_decision) and bool(c_ok[-1])
                else:
                    # No explicit close clock: fail closed on ANY unfinished session across ALL
                    # 12 horizons! For 24h Crypto bars (which can cross UTC midnight), require a
                    # full 24h elapsed (ts <= dec_ns - NS_PER_DAY); for US/CN equity sessions,
                    # require BOTH prior UTC calendar day AND full minimum session duration!
                    min_dur_ns = _MIN_SESSION_CLOSE_DURATION_NS[mkt]
                    cutoff_ns = dec_ns - min_dur_ns
                    dec_day = dec_ns // NS_PER_DAY
                    o_slice = open_ts_arr[dy_lo:n_dy]
                    if mkt == MarketId.CRYPTO_24X7:
                        c_ok = o_slice <= cutoff_ns
                    else:
                        c_ok = (o_slice <= cutoff_ns) & ((o_slice // NS_PER_DAY) < dec_day)
                    if legacy_ts_arr is not None:
                        leg_slice = legacy_ts_arr[dy_lo:n_dy]
                        if mkt == MarketId.CRYPTO_24X7:
                            c_ok = c_ok & (leg_slice <= cutoff_ns)
                        else:
                            c_ok = (
                                c_ok
                                & (leg_slice <= cutoff_ns)
                                & ((leg_slice // NS_PER_DAY) < dec_day)
                            )
                    d_c_raw = np.where(c_ok, d_c_raw, np.nan)
                    if streams.daily_is_open_decision:
                        d_c_raw[-1] = np.nan
                    last_close_avail = (not streams.daily_is_open_decision) and bool(c_ok[-1])

                # Open-clock view for H_O2O: strictly blind C_t unless explicit
                # daily_close_avail_ts_ns proves C_t <= dec_ns AND daily_is_open_decision is False
                o2o_has_explicit_close = explicit_close_ts_arr is not None and last_close_avail
                d_c_open = d_c_raw.copy()
                if streams.daily_is_open_decision or not o2o_has_explicit_close:
                    d_c_open[-1] = np.nan

                lps_open = overnight_intraday_tug_of_war_fp64(
                    d_o, d_c_open, window=self.lps_window, min_obs=self.lps_min_obs
                )
                o2o_lps_override = {}
                if int(lps_open["has_open_observable_mask"][-1]) == ERA_FRESH:
                    for ch_k, src_k in (
                        ("lps_tug_of_war_spread", "tug_of_war_rolling_open"),
                        ("lps_opening_gap_ratio", "opening_gap_ratio"),
                        ("lps_gap_fill_rate", "gap_fill_rate_open"),
                    ):
                        v_o = float(lps_open[src_k][-1])
                        o2o_lps_override[ch_k] = (
                            (v_o, ERA_FRESH) if math.isfinite(v_o) else (0.0, ERA_ABSENT)
                        )
                else:
                    for ch_k in (
                        "lps_tug_of_war_spread",
                        "lps_opening_gap_ratio",
                        "lps_gap_fill_rate",
                    ):
                        o2o_lps_override[ch_k] = (0.0, ERA_ABSENT)

                # Shared / non-O2O view blinds C_t whenever daily_is_open_decision OR
                # close availability is unconfirmed across ALL 12 horizons!
                use_open_for_shared = streams.daily_is_open_decision or (not last_close_avail)
                if use_open_for_shared:
                    for ch_k, (v_o, st_o) in o2o_lps_override.items():
                        _set_channel(ch_k, v_o, st_o)
                else:
                    lps_eod = overnight_intraday_tug_of_war_fp64(
                        d_o, d_c_raw, window=self.lps_window, min_obs=self.lps_min_obs
                    )
                    if int(lps_eod["has_real_open_mask"][-1]) == ERA_FRESH:
                        tv = float(lps_eod["tug_of_war_rolling_eod"][-1])
                        if math.isfinite(tv):
                            _set_channel("lps_tug_of_war_spread", tv, ERA_FRESH)
                        gr = float(lps_eod["opening_gap_ratio"][-1])
                        if math.isfinite(gr):
                            _set_channel("lps_opening_gap_ratio", gr, ERA_FRESH)
                        gfr = float(lps_eod["gap_fill_rate_open"][-1])
                        if math.isfinite(gfr):
                            _set_channel("lps_gap_fill_rate", gfr, ERA_FRESH)

        # ---- 5. Vol Term Structure & VRP (per-series exact UTC inception masking) ----
        if streams.vol_avail_ts_ns is not None:
            v_ts_all, n_vl = self._prefix_slice_by_avail(
                streams.vol_avail_ts_ns, dec_ns, mode, "vol_avail_ts_ns"
            )
            if n_vl > 0:
                v_ts = v_ts_all[:n_vl]

                def _slc(arr: np.ndarray | None, min_ts_ns: int) -> np.ndarray | None:
                    if arr is None:
                        return None
                    a = _as_float64_masked_to_nan(arr)
                    if a.shape != v_ts_all.shape:
                        raise ValueError("vol stream length mismatch vs vol_avail_ts_ns")
                    sub = a[:n_vl].copy()
                    sub[v_ts < min_ts_ns] = np.nan
                    return sub

                v_res = vol_term_structure_and_carry_fp64(
                    vix=_slc(streams.vix, _channel_inception_ts_ns("vrp_matched", mkt)),
                    rv_21d_ann=_slc(
                        streams.rv_21d_ann, _channel_inception_ts_ns("vrp_matched", mkt)
                    ),
                    vix1d=_slc(streams.vix1d, _channel_inception_ts_ns("vix_slope_9d_1d", mkt)),
                    vix9d=_slc(streams.vix9d, _channel_inception_ts_ns("vix_slope_1m_9d", mkt)),
                    vix3m=_slc(streams.vix3m, _channel_inception_ts_ns("vix_slope_3m_1m", mkt)),
                    vvix=_slc(streams.vvix, _channel_inception_ts_ns("vvix_zscore", mkt)),
                    skew=_slc(streams.skew, _channel_inception_ts_ns("skew_zscore", mkt)),
                    timestamps_ns=v_ts,
                    zscore_window=self.vol_zscore_window,
                    min_zscore_obs=self.vol_min_zscore_obs,
                    data_mode=mode,
                )
                pm = v_res["presence_masks"]
                for out_ch, src_k, mask_k in (
                    ("vix_slope_3m_1m", "vix_slope_3m_1m", "vix_slope_3m_1m"),
                    ("vix_slope_1m_9d", "vix_slope_1m_9d", "vix_slope_1m_9d"),
                    ("vix_slope_9d_1d", "vix_slope_9d_1d", "vix_slope_9d_1d"),
                    ("vix_curvature", "vix_curvature", "vix_curvature"),
                    ("vvix_zscore", "vvix_zscore", "vvix_zscore"),
                    ("skew_zscore", "skew_zscore", "skew_zscore"),
                    ("vrp_matched", "vrp", "vrp"),
                ):
                    _set_channel(out_ch, float(v_res[src_k][-1]), int(pm[mask_k][-1]))

        # ---- 6. Crypto 8h Funding Carry (strictly inception <= avail_ts_ns <= dec_ns) ----
        if streams.funding_avail_ts_ns is not None and (
            streams.funding_rate_8h is not None or streams.premium_index_8h is not None
        ):
            f_ts_all, n_fd = self._prefix_slice_by_avail(
                streams.funding_avail_ts_ns, dec_ns, mode, "funding_avail_ts_ns"
            )
            fd_min_ts = _channel_inception_ts_ns("crypto_funding_ann_carry", mkt)
            fd_lo = int(np.searchsorted(f_ts_all[:n_fd], fd_min_ts, side="left"))
            if n_fd > fd_lo:
                f_ts = f_ts_all[fd_lo:n_fd]
                fr_slice: np.ndarray | None = None
                if streams.funding_rate_8h is not None:
                    fr_all = _as_float64_masked_to_nan(streams.funding_rate_8h)
                    if fr_all.shape != f_ts_all.shape:
                        raise ValueError("funding_rate_8h length mismatch vs funding_avail_ts_ns")
                    fr_slice = fr_all[fd_lo:n_fd]
                pr_slice: np.ndarray | None = None
                if streams.premium_index_8h is not None:
                    pr_all = _as_float64_masked_to_nan(streams.premium_index_8h)
                    if pr_all.shape != f_ts_all.shape:
                        raise ValueError("premium_index_8h length mismatch vs funding_avail_ts_ns")
                    pr_slice = pr_all[fd_lo:n_fd]
                f_res = vol_term_structure_and_carry_fp64(
                    funding_rate_8h=fr_slice,
                    premium_index_8h=pr_slice,
                    timestamps_ns=f_ts,
                    zscore_window=self.vol_zscore_window,
                    min_zscore_obs=self.vol_min_zscore_obs,
                    data_mode=mode,
                )
                _set_channel(
                    "crypto_funding_ann_carry",
                    float(f_res["funding_ann_simple"][-1]),
                    int(f_res["presence_masks"]["funding_simple"][-1]),
                )

        # ---- 7. FINRA Short-Vol & Exchange Halt/Limit Proximity ----
        sv_v, sv_st = self._latest_causal_scalar(
            streams.short_vol_avail_ts_ns,
            streams.short_vol_ratio,
            dec_ns,
            mode,
            "short_vol",
            min_avail_ts_ns=_channel_inception_ts_ns("finra_short_vol_ratio", mkt),
        )
        _set_channel("finra_short_vol_ratio", sv_v, sv_st)

        lh_v, lh_st = self._latest_causal_scalar(
            streams.limit_halt_avail_ts_ns,
            streams.limit_halt_proximity,
            dec_ns,
            mode,
            "limit_halt",
            min_avail_ts_ns=_channel_inception_ts_ns("exchange_limit_halt_proximity", mkt),
        )
        _set_channel("exchange_limit_halt_proximity", lh_v, lh_st)

        # ---- 8. Known-Event Calendar Encoder (distinct countdown vs realized post-event) ----
        ev_min_ts = _channel_inception_ts_ns("event_post_impulse_decay", mkt)
        elig_events = tuple(
            ev
            for ev in streams.scheduled_events
            if ev.event_avail_ts_ns is None or int(ev.event_avail_ts_ns) >= ev_min_ts
        )
        ev_res = known_event_calendar_encoder_fp64(
            np.array([dec_ns], dtype=np.int64),
            elig_events,
            data_mode=mode,
        )
        prox_row = ev_res["proximity_decay"][0]
        cd_pres_row = ev_res["countdown_presence_mask"][0]
        if np.any(cd_pres_row == ERA_FRESH):
            _set_channel("event_calendar_proximity", float(np.max(prox_row)), ERA_FRESH)
        post_pres_row = ev_res["post_event_presence_mask"][0]
        if np.any(post_pres_row == ERA_FRESH):
            _set_channel(
                "event_post_impulse_decay",
                float(ev_res["post_event_impulse_total"][0]),
                ERA_FRESH,
            )

        # ---- 9. Cross-Asset / Cross-Market LOO Lead-Lag ----
        if streams.cross_asset_avail_ts_ns is not None and streams.cross_asset_returns is not None:
            tgt_scalar = _validate_strict_signed_int_elem(
                streams.target_asset_idx, "target_asset_idx"
            )
            ca_avail = _assert_mode_a_ts_array(
                streams.cross_asset_avail_ts_ns, mode, "cross_asset_avail_ts_ns"
            )
            ca_ret = _as_float64_masked_to_nan(streams.cross_asset_returns).copy()
            ca_min_ts = _channel_inception_ts_ns("cross_asset_loo_lead_shock", mkt)
            # Normalize 1D returns to 2D [T_src, 1] BEFORE masking ([9] + [[inception-1s]] caught!)
            ca_ret_2d = ca_ret[:, None] if ca_ret.ndim == 1 else ca_ret
            if ca_ret_2d.ndim == 2:
                if ca_avail.ndim == 1 and ca_avail.shape[0] == ca_ret_2d.shape[0]:
                    ca_ret_2d[ca_avail < ca_min_ts, :] = np.nan
                elif ca_avail.ndim == 2 and ca_avail.shape == ca_ret_2d.shape:
                    ca_ret_2d[ca_avail < ca_min_ts] = np.nan
            is_same_univ = tgt_scalar != EXTERNAL_TARGET_IDX
            ll_res = cross_asset_causal_lead_lag_fp64(
                ca_ret_2d,
                ca_avail,
                np.array([dec_ns], dtype=np.int64),
                source_weights=streams.cross_asset_weights,
                target_asset_indices=np.array([tgt_scalar], dtype=np.int64),
                same_universe_loo=is_same_univ,
                max_staleness_ns=self.max_lead_lag_staleness_ns,
                data_mode=mode,
            )
            ll_st = int(ll_res["presence_mask"][0, 0])
            _set_channel("cross_asset_loo_lead_shock", float(ll_res["lead_shock"][0, 0]), ll_st)
            _set_channel(
                "cross_asset_loo_vol_spillover", float(ll_res["peer_abs_shock"][0, 0]), ll_st
            )

        # ---- 10. Perspective 3: Macro / Factor / Systemic Risk PIT Streams ----
        for ch_name, series in (
            ("yield_curve_slope_10y_2y", streams.yield_curve_slope_10y_2y),
            ("credit_spread_oas", streams.credit_spread_oas),
            ("pit_macro_innovation_shock", streams.pit_macro_innovation_shock),
            ("real_rate_pit", streams.real_rate_pit),
            ("shiller_cape_pit4m", streams.shiller_cape_pit4m),
        ):
            v_s, st_s = self._latest_causal_scalar(
                streams.macro_avail_ts_ns,
                series,
                dec_ns,
                mode,
                ch_name,
                min_avail_ts_ns=_channel_inception_ts_ns(ch_name, mkt),
            )
            _set_channel(ch_name, v_s, st_s)

        for ch_name, series in (
            ("factor_term_momentum", streams.factor_term_momentum),
            ("factor_crowding_dispersion", streams.factor_crowding_dispersion),
            ("rmt_absorption_ratio", streams.rmt_absorption_ratio),
            ("mahalanobis_turbulence", streams.mahalanobis_turbulence),
            ("delist_p_ruin_hazard", streams.delist_p_ruin_hazard),
        ):
            v_s, st_s = self._latest_causal_scalar(
                streams.factor_avail_ts_ns,
                series,
                dec_ns,
                mode,
                ch_name,
                min_avail_ts_ns=_channel_inception_ts_ns(ch_name, mkt),
            )
            _set_channel(ch_name, v_s, st_s)

        # ---- 11. Honest Era & Market Gating + 12-Horizon Band Routing ----
        # Enforce exact market-aware UTC inception timestamps (e.g. VIX1D 2022-05-13,
        # CN Hawkes 2006-01-01, pre-1992 US microstructure -> ERA_ABSENT=-1)
        for fi, ch_name in enumerate(CONTEXT_FEATURE_NAMES):
            if dec_ns < _channel_inception_ts_ns(ch_name, mkt):
                feat_vals[fi] = 0.0
                feat_mask[fi] = ERA_ABSENT

        tensor = np.zeros((n_h, n_f), dtype=np.float64)
        presence_2d = np.full((n_h, n_f), ERA_ABSENT, dtype=np.int8)
        horizon_active = np.full(n_h, ERA_ABSENT, dtype=np.int8)
        band_weights = np.zeros((n_h, n_f), dtype=np.float64)

        for hi, h_code in enumerate(self.horizons):
            spec = HORIZON_BAND_SPECS[h_code]
            w_map = _BAND_GROUP_WEIGHTS[spec.band]
            for fi in range(n_f):
                band_weights[hi, fi] = w_map[_FEATURE_GROUP_BY_IDX[fi]]

            if eff_year < spec.min_era_year(mkt):
                horizon_active[hi] = ERA_ABSENT
                presence_2d[hi, :] = ERA_ABSENT
                tensor[hi, :] = 0.0
                continue

            horizon_active[hi] = ERA_FRESH
            for fi, ch_name in enumerate(CONTEXT_FEATURE_NAMES):
                if (
                    h_code == "H_O2O"
                    and o2o_lps_override is not None
                    and ch_name in o2o_lps_override
                    and dec_ns >= _channel_inception_ts_ns(ch_name, mkt)
                ):
                    raw_val, st = o2o_lps_override[ch_name]
                else:
                    raw_val = float(feat_vals[fi])
                    st = int(feat_mask[fi])
                presence_2d[hi, fi] = st
                if st != ERA_ABSENT:
                    val = raw_val * float(band_weights[hi, fi])
                    tensor[hi, fi] = val if math.isfinite(val) else 0.0
                else:
                    tensor[hi, fi] = 0.0

        return MultiScaleContextResult(
            horizons=self.horizons,
            feature_names=CONTEXT_FEATURE_NAMES,
            tensor=tensor,
            presence_mask=presence_2d,
            horizon_active_mask=horizon_active,
            horizon_band_weights=band_weights,
            decision_ts_ns=dec_ns,
            market_id=mkt,
            era_year=eff_year,
            data_mode=mode,
        )
