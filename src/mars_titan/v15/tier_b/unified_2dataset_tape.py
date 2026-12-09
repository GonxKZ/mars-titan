"""V15 Tier B Unified 2-Dataset Multi-Market Tape (`dataset_1926_unified` & `dataset_2000_unified`).

Clean-room standalone Tier B multi-market tape uniting US, CN, and Crypto streams inside two
canonical unified worlds while preserving literal ``0.000e+00`` FM-8 cross-market contamination
and ``0.000e+00`` same-day cross-timezone UTC lookahead:

1. ``DATASET_1926_UNIFIED``:
   - US equities (`1926-01-01Z -> HOY`, intraday 1m `[ERA_ABSENT]=-1` pre-1992 & KF portfolios)
   - CN A-shares (`1990-12-19T01:30:00Z -> HOY`, verified XSHG first opening; honest
     `[ERA_ABSENT]=-1` pre-opening across ALL streams; intraday 1m `[ERA_ABSENT]=-1` pre-2006)
   - Crypto 24/7 (`2014-01-01Z -> HOY`, honest `[ERA_ABSENT]=-1` pre-2014 across ALL streams;
     intraday 1m `[ERA_ABSENT]=-1` pre-2017)
2. ``DATASET_2000_UNIFIED``:
   - US equities (`2000-01-01Z -> HOY`, `CRSP_PORTFOLIO_1926` forbidden)
   - CN A-shares (`2000-01-01Z -> HOY`, intraday 1m `[ERA_ABSENT]=-1` pre-2006)
   - Crypto 24/7 (`2014-01-01Z -> HOY`, honest `[ERA_ABSENT]=-1` pre-2014)

Defense-in-depth invariants:
- Layer 1 (Boundary & Type Safety): strict foreign-enum rejection BEFORE integer coercion,
  pre-cast signed `int64` range checking (rejecting `uint64` wrap-around & `INT64_MIN` /
  out-of-range `[1926-01-01Z, 2^62)` sentinels), valid 62-bit `asset_uid`, legal `(market_id,
  instrument_type)` pairings, and fail-closed `MODE_A_PRE2024` (`< 2024-01-01T00:00:00Z`) seal
  on observation, publication, AND label maturity clocks.
- Layer 2 (Feature-Level Era Honesty): maps every feature column to its modality stream,
  preserves genuine tri-state `STALE_PIT`/`ERA_ABSENT` declarations (never promoting them to
  `FRESH`), rejects nonzero finite values inside structurally `ERA_ABSENT` cells fail-closed,
  and passes exact 2D `[N, F]` feature presence masks into scaling.
- Layer 3 (Hard FM-8 Partitioning): independent `PurgedScalerV15` per `(market_id,
  instrument_type)` partition with boundary nonfinite rejection & dyadic power-of-2 overflow
  prescaling, snapshot-grouped cross-sectional ranks, and per-market exchange laws.
- Layer 4 (Strict UTC Causal Context Bridge): exact `exchange_calendars` XNYS/XSHG schedules
  (accurate historical closes incl. Black Friday `1992-11-27 19:00Z`, rejecting non-sessions)
  gated strictly by `source_avail_ts_ns <= query_decision_ts_ns`.
"""

from __future__ import annotations

import bisect
import datetime as dt
import functools
import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum, StrEnum
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Literal
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import numpy as np
import pandas as pd

from mars_titan.v15.contracts.horizon_labels import (
    NS_PER_DAY,
    session_close_ts_ns,
    session_open_ts_ns,
)
from mars_titan.v15.contracts.types import (
    EARLIEST_VALID_TS_NS,
    ERA_ABSENT,
    INT64_MAX,
    INT64_MIN,
    INTRADAY_ERA_START_TS_NS,
    PADDING_ASSET_UID,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    EraTag,
    InstrumentType,
    LabelAbsentReason,
    MarketId,
    SealViolationError,
    assert_finite_fp64,
    assert_utc_ns_int64,
)
from mars_titan.v15.kernels.exact_numerics import neumaier_sum_fp64

if TYPE_CHECKING:
    from mars_titan.v15.tier_b.high_density_public_sources import (
        HighDensityAlignedResult,
        HighDensitySourceBundle,
    )
from mars_titan.v15.rl_worlds.exchange_laws import (
    CNAshareExchangeLaw,
    CNOrderValidationResult,
    CNTPlusOneLotLedger,
    CryptoExchangeLaw,
    USEquityExchangeLaw,
)
from mars_titan.v15.stats.purged_scaler_v15 import (
    IQR_TO_SIGMA,
    MAD_TO_SIGMA,
    MAX_VALID_TS_NS,
    PurgedScalerV15,
    ScalerCertificationReceipt,
)

__all__ = [
    "ALL_UNIFIED_MARKETS",
    "CN_EXCHANGE_START_TS_NS",
    "CN_INTRADAY_1M_START_TS_NS",
    "CONTEXT_CHANNELS_PER_MARKET",
    "CONTEXT_FEATURE_DIM",
    "CONTEXT_MARKET_SLOT_ORDER",
    "CRYPTO_INTRADAY_1M_START_TS_NS",
    "CRYPTO_START_TS_NS",
    "DAILY_ONLY_FEATURE_SCHEMA",
    "EARLIEST_PRE_1926_TS_NS",
    "INSTITUTIONAL_LAW_DIM",
    "INSTITUTIONAL_LAW_NAMES",
    "INTRADAY_1M_START_TS_NS",
    "LEGAL_FM8_MARKET_INSTRUMENT_PAIRS",
    "MARKET_EXCHANGE_LAW_PROFILES",
    "MARKET_INCEPTION_TS_NS",
    "MARKET_INTRADAY_START_TS_NS",
    "MAX_VALID_ASSET_UID",
    "MAX_VALID_TS_NS",
    "MODERN_2000_START_TS_NS",
    "NS_PER_HOUR",
    "PADDING_TS_NS",
    "STREAM_CROSS_MARKET_UTC",
    "STREAM_FUNDAMENTALS_PIT",
    "STREAM_INTRADAY_1M",
    "STREAM_MACRO_PIT",
    "STREAM_NEWS_EVENTS",
    "STREAM_PRICES_DAILY",
    "UNIFIED_DATASET_SPECS",
    "UNIFIED_MODALITY_STREAMS",
    "US_CENTURY_START_TS_NS",
    "CrossMarketContextSnapshot",
    "CrossMarketLandmark",
    "CrossMarketUTCContextBridge",
    "FM8PartitionedScalerBank",
    "MarketExchangeLawProfile",
    "Unified2DatasetTape",
    "UnifiedDatasetId",
    "UnifiedDatasetSpec",
    "UnifiedMarketBatch",
    "as_checked_int64_1d",
    "as_checked_int64_nd",
    "as_checked_tristate_i8",
    "build_fm8_cross_sectional_partitions",
    "build_institutional_law_conditioning",
    "canonical_session_landmark_ts_ns",
    "coerce_data_mode",
    "coerce_instrument_type",
    "coerce_market_id",
    "compute_cross_market_gradient_cosine",
    "compute_fm8_cross_sectional_ranks",
    "compute_fm8_partition_codes",
    "compute_unified_era_presence",
    "enforce_mode_a_timestamps",
    "parse_unified_dataset_id",
    "resolve_exchange_session_ordinals",
    "validate_partition_exchange_sessions",
    "validate_partition_fold_boundaries",
    "_downgrade_scaler_cert_ineligible",
    "_exchange_session_open_close_ns",
]

# ---------------------------------------------------------------------------
# Canonical Exact Signed int64 UTC Nanosecond Era Boundaries
# ---------------------------------------------------------------------------

NS_PER_HOUR: int = 3_600 * 1_000_000_000
MAX_VALID_ASSET_UID: int = (1 << 62) - 1  # 0x3FFFFFFFFFFFFFFF (§12.2 62-bit canonical UID)
PADDING_TS_NS: int = INT64_MIN + 1  # Explicit padding clock distinct from INT64_MIN (NaT)
EARLIEST_PRE_1926_TS_NS: int = -3_786_825_600_000_000_000  # 1850-01-01T00:00:00Z (macro PIT)

US_CENTURY_START_TS_NS: int = EARLIEST_VALID_TS_NS  # 1926-01-01T00:00:00Z
CN_EXCHANGE_START_TS_NS: int = 661_570_200_000_000_000  # 1990-12-19T01:30:00Z (XSHG first open)
INTRADAY_1M_START_TS_NS: int = INTRADAY_ERA_START_TS_NS  # 1992-01-01T00:00:00Z
MODERN_2000_START_TS_NS: int = 946_684_800_000_000_000  # 2000-01-01T00:00:00Z
CN_INTRADAY_1M_START_TS_NS: int = 1_136_073_600_000_000_000  # 2006-01-01T00:00:00Z
CRYPTO_START_TS_NS: int = 1_388_534_400_000_000_000  # 2014-01-01T00:00:00Z
CRYPTO_INTRADAY_1M_START_TS_NS: int = 1_483_228_800_000_000_000  # 2017-01-01T00:00:00Z

# Dynamic prescaling threshold (safely below sqrt(float64.max) ~= 1.34e154).
_DYADIC_PRESCALE_TRIGGER: float = 1e120

ALL_UNIFIED_MARKETS: tuple[MarketId, ...] = (
    MarketId.US_EQ,
    MarketId.CN_A,
    MarketId.CRYPTO_24X7,
)

MARKET_INCEPTION_TS_NS: Mapping[MarketId, int] = {
    MarketId.US_EQ: US_CENTURY_START_TS_NS,
    MarketId.CN_A: CN_EXCHANGE_START_TS_NS,
    MarketId.CRYPTO_24X7: CRYPTO_START_TS_NS,
}

MARKET_INTRADAY_START_TS_NS: Mapping[MarketId, int] = {
    MarketId.US_EQ: INTRADAY_1M_START_TS_NS,
    MarketId.CN_A: CN_INTRADAY_1M_START_TS_NS,
    MarketId.CRYPTO_24X7: CRYPTO_INTRADAY_1M_START_TS_NS,
}

UNIFIED_MODALITY_STREAMS: tuple[str, ...] = (
    "prices_daily",  # 0: US 1926+, CN 1990+, CRYPTO 2014+
    "intraday_1m",  # 1: US 1992+, CN 2006+, CRYPTO 2017+ (ERA_ABSENT pre-1992 globally)
    "macro_pit",  # 2: 1926+ PIT macro (ERA_ABSENT on pre-inception market slots)
    "fundamentals_pit",  # 3: 2000+ equities (ERA_ABSENT pre-2000, KF portfolios, or CRYPTO)
    "news_events",  # 4: 2000+ PIT news (ERA_ABSENT pre-2000 or KF portfolios)
    "cross_market_utc",  # 5: causal foreign UTC context (ERA_ABSENT before 2nd market exists)
)
_STREAM_NAME_TO_IDX: Mapping[str, int] = {
    name: idx for idx, name in enumerate(UNIFIED_MODALITY_STREAMS)
}

STREAM_PRICES_DAILY: int = 0
STREAM_INTRADAY_1M: int = 1
STREAM_MACRO_PIT: int = 2
STREAM_FUNDAMENTALS_PIT: int = 3
STREAM_NEWS_EVENTS: int = 4
STREAM_CROSS_MARKET_UTC: int = 5

LEGAL_FM8_MARKET_INSTRUMENT_PAIRS: frozenset[tuple[MarketId, InstrumentType]] = frozenset(
    {
        (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US),
        (MarketId.US_EQ, InstrumentType.CRSP_PORTFOLIO_1926),
        (MarketId.US_EQ, InstrumentType.INDEX_ETF_HEDGE),
        (MarketId.US_EQ, InstrumentType.INDEX_FUTURE_HEDGE),
        (MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN),
        (MarketId.CN_A, InstrumentType.INDEX_ETF_HEDGE),
        (MarketId.CN_A, InstrumentType.INDEX_FUTURE_HEDGE),
        (MarketId.CRYPTO_24X7, InstrumentType.CRYPTO_SPOT),
        (MarketId.CRYPTO_24X7, InstrumentType.CRYPTO_PERP),
    }
)

# Canonical 3-market UTC context vector layout (8 channels per market = 24 FP64 channels).
CONTEXT_MARKET_SLOT_ORDER: tuple[MarketId, ...] = ALL_UNIFIED_MARKETS
CONTEXT_CHANNEL_NAMES: tuple[str, ...] = (
    "latest_mean_return",
    "latest_realized_vol",
    "latest_breadth",
    "latest_tail_stress",
    "latest_dispersion",
    "ewma_return_impulse",
    "ewma_tail_stress",
    "log1p_age_hours",
)
CONTEXT_CHANNELS_PER_MARKET: int = len(CONTEXT_CHANNEL_NAMES)
CONTEXT_FEATURE_DIM: int = len(CONTEXT_MARKET_SLOT_ORDER) * CONTEXT_CHANNELS_PER_MARKET

INSTITUTIONAL_LAW_NAMES: tuple[str, ...] = (
    "allows_same_day_sell",
    "has_daily_price_limit",
    "daily_price_limit_bound",
    "is_continuous_24x7",
    "session_minutes_frac",
    "log1p_min_buy_lot",
)
INSTITUTIONAL_LAW_DIM: int = len(INSTITUTIONAL_LAW_NAMES)


# ---------------------------------------------------------------------------
# Strict Type-Safe Enum & Integer Coercion (Closing P0-B1-5 Completely!)
# ---------------------------------------------------------------------------


class UnifiedDatasetId(StrEnum):
    """Canonical 2-Dataset Unified Multi-Market identifiers."""

    DATASET_1926_UNIFIED = "dataset_1926_unified"
    DATASET_2000_UNIFIED = "dataset_2000_unified"


_DATASET_ID_ALIASES: Mapping[str, UnifiedDatasetId] = {
    "dataset_1926_unified": UnifiedDatasetId.DATASET_1926_UNIFIED,
    "1926_unified": UnifiedDatasetId.DATASET_1926_UNIFIED,
    "1926": UnifiedDatasetId.DATASET_1926_UNIFIED,
    "dataset_2000_unified": UnifiedDatasetId.DATASET_2000_UNIFIED,
    "2000_unified": UnifiedDatasetId.DATASET_2000_UNIFIED,
    "2000": UnifiedDatasetId.DATASET_2000_UNIFIED,
}

_DATA_MODE_NAMES: Mapping[str, DataMode] = {
    "MODE_A_PRE2024": DataMode.MODE_A_PRE2024,
    "MODE_A": DataMode.MODE_A_PRE2024,
    "RESEARCH_HISTORICAL": DataMode.MODE_A_PRE2024,
    "MODE_B_LIVE_T0": DataMode.MODE_B_LIVE_T0,
    "MODE_B": DataMode.MODE_B_LIVE_T0,
    "LIVE_PRODUCTION": DataMode.MODE_B_LIVE_T0,
}

_MARKET_NAMES: Mapping[str, MarketId] = {
    "US_EQ": MarketId.US_EQ,
    "US": MarketId.US_EQ,
    "CN_A": MarketId.CN_A,
    "CN": MarketId.CN_A,
    "CRYPTO_24X7": MarketId.CRYPTO_24X7,
    "CRYPTO": MarketId.CRYPTO_24X7,
}

_INSTRUMENT_NAMES: Mapping[str, InstrumentType] = {m.name: m for m in InstrumentType}


def parse_unified_dataset_id(value: UnifiedDatasetId | str) -> UnifiedDatasetId:
    """Parse a canonical unified 2-dataset identifier fail-closed (rejects foreign enums)."""
    if isinstance(value, UnifiedDatasetId):
        return value
    if isinstance(value, Enum) or not isinstance(value, str):
        raise TypeError(f"dataset_id must be UnifiedDatasetId or str, got {type(value).__name__}")
    raw = value.strip().lower()
    if raw not in _DATASET_ID_ALIASES:
        raise ValueError(
            f"Unsupported unified dataset_id {value!r}; expected 'dataset_1926_unified' "
            "or 'dataset_2000_unified'"
        )
    return _DATASET_ID_ALIASES[raw]


def coerce_data_mode(value: DataMode | Enum | str | int) -> DataMode:
    """Coerce recognized V15 DataMode enums, canonical names, or raw 0/1 ints fail-closed.

    Rejects booleans AND any unrelated Enum subclass (e.g. ``MarketId.US_EQ``) BEFORE integer
    coercion so a foreign IntEnum can never silently unlock ``MODE_B_LIVE_T0``!
    """
    if isinstance(value, bool):
        raise TypeError("data_mode cannot be bool")
    if isinstance(value, DataMode):
        # Tier A ``ExecutionMode`` is the identical class object (``ExecutionMode = DataMode``).
        return value
    if isinstance(value, Enum):
        # P0-B1-5 (Pass 2A): allowlist by CLASS IDENTITY only — never trust class/member names
        # (a foreign ``IntEnum("DataMode", {"MODE_B_LIVE_T0": 0})`` must NOT unlock Mode B!).
        raise TypeError(
            f"Foreign enum {type(value).__module__}.{type(value).__qualname__}.{value.name} "
            "rejected for data_mode (must be the canonical DataMode class, canonical string, "
            "or raw int 0/1)"
        )
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        if iv == 0:
            return DataMode.MODE_A_PRE2024
        if iv == 1:
            return DataMode.MODE_B_LIVE_T0
        raise ValueError(f"Unsupported integer data_mode={iv!r}; expected 0 or 1")
    if isinstance(value, str):
        norm = value.strip().upper()
        if norm in _DATA_MODE_NAMES:
            return _DATA_MODE_NAMES[norm]
        if norm == "0":
            return DataMode.MODE_A_PRE2024
        if norm == "1":
            return DataMode.MODE_B_LIVE_T0
        raise ValueError(
            f"Unsupported data_mode {value!r}; expected MODE_A_PRE2024 or MODE_B_LIVE_T0"
        )
    raise TypeError(f"Unsupported data_mode type {type(value).__name__}")


def coerce_market_id(value: MarketId | Enum | int | str) -> MarketId:
    """Validate and coerce ``MarketId`` fail-closed (rejecting foreign Enum subclasses)."""
    if isinstance(value, bool):
        raise TypeError("market_id cannot be bool")
    if isinstance(value, MarketId):
        return value
    if isinstance(value, Enum):
        raise TypeError(
            f"Foreign enum {type(value).__module__}.{type(value).__qualname__}.{value.name} "
            "rejected for market_id (class identity allowlist: MarketId only)"
        )
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        try:
            return MarketId(iv)
        except ValueError as exc:
            raise ValueError(f"FM-8 INVALID MARKET_ID: {iv}") from exc
    if isinstance(value, str):
        norm = value.strip().upper()
        if norm in _MARKET_NAMES:
            return _MARKET_NAMES[norm]
        raise ValueError(f"FM-8 INVALID MARKET_ID string: {value!r}")
    raise TypeError(f"Unsupported market_id type {type(value).__name__}")


def coerce_instrument_type(value: InstrumentType | Enum | int | str) -> InstrumentType:
    """Validate and coerce ``InstrumentType`` fail-closed (rejecting foreign Enum subclasses)."""
    if isinstance(value, bool):
        raise TypeError("instrument_type cannot be bool")
    if isinstance(value, InstrumentType):
        return value
    if isinstance(value, Enum):
        raise TypeError(
            f"Foreign enum {type(value).__module__}.{type(value).__qualname__}.{value.name} "
            "rejected for instrument_type (class identity allowlist: InstrumentType only)"
        )
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        try:
            return InstrumentType(iv)
        except ValueError as exc:
            raise ValueError(f"FM-8 INVALID INSTRUMENT_TYPE: {iv}") from exc
    if isinstance(value, str):
        norm = value.strip().upper()
        if norm in _INSTRUMENT_NAMES:
            return _INSTRUMENT_NAMES[norm]
        raise ValueError(f"FM-8 INVALID INSTRUMENT_TYPE string: {value!r}")
    raise TypeError(f"Unsupported instrument_type type {type(value).__name__}")


def _check_nested_sequence_elems(
    values: Any,
    name: str,
    expected_enum_cls: type[Enum] | None,
) -> None:
    """Recursively reject bools and foreign Enum objects inside nested Python sequences."""
    if isinstance(values, (list, tuple)):
        for elem in values:
            if isinstance(elem, (list, tuple)):
                _check_nested_sequence_elems(elem, name, expected_enum_cls)
            elif isinstance(elem, bool):
                raise TypeError(f"{name} must not contain bool elements")
            elif isinstance(elem, Enum):
                if expected_enum_cls is None or not isinstance(elem, expected_enum_cls):
                    raise TypeError(
                        f"{name} contains foreign enum {type(elem).__name__}.{elem.name}"
                    )


def as_checked_int64_nd(
    values: Any,
    name: str,
    *,
    allowed_ndims: tuple[int, ...] = (1,),
    expected_len0: int | None = None,
    min_val: int | None = None,
    max_val: int | None = None,
    expected_enum_cls: type[Enum] | None = None,
) -> np.ndarray:
    """Convert an integer array/sequence to signed ``int64`` WITH pre-cast overflow/enum checks.

    Prevents ``uint64(2**64 - 1)`` from silently wrapping to ``-1`` (a valid 1969 timestamp!)
    and rejects floats, booleans, and foreign Python Enum objects at ANY sequence nesting depth!
    """
    _check_nested_sequence_elems(values, name, expected_enum_cls)
    arr = np.asarray(values)
    if arr.dtype == np.bool_:
        raise TypeError(f"{name} must have integer dtype (int64), got bool")
    if arr.dtype == object:
        # Handle Python arbitrary-precision int lists without silent wrap-around!
        flat = arr.reshape(-1).tolist()
        checked_vals: list[int] = []
        for elem in flat:
            if isinstance(elem, bool):
                raise TypeError(f"{name} must not contain bool elements")
            if isinstance(elem, Enum):
                if expected_enum_cls is None or not isinstance(elem, expected_enum_cls):
                    raise TypeError(
                        f"{name} contains foreign enum {type(elem).__name__}.{elem.name}"
                    )
                iv = int(elem.value)
            elif isinstance(elem, (int, np.integer)):
                iv = int(elem)
            else:
                raise TypeError(f"{name} must contain exact ints, got {type(elem).__name__}")
            if iv < INT64_MIN or iv > INT64_MAX:
                raise ValueError(f"{name} value {iv} overflows signed int64 range")
            checked_vals.append(iv)
        arr_i64 = np.asarray(checked_vals, dtype=np.int64).reshape(arr.shape)
    else:
        if arr.dtype.kind not in ("i", "u"):
            raise TypeError(f"{name} must have integer dtype (int64), got {arr.dtype}")
        if arr.dtype.kind == "u" and arr.size > 0:
            max_u = int(np.max(arr))
            if max_u > INT64_MAX:
                raise ValueError(
                    f"{name} unsigned value {max_u} exceeds signed int64 max ({INT64_MAX}); "
                    "unsigned wrap-around rejected fail-closed"
                )
        arr_i64 = arr.astype(np.int64, copy=False)

    if arr_i64.ndim not in allowed_ndims:
        raise ValueError(f"{name} must have ndim in {allowed_ndims}, got shape {arr_i64.shape}")
    if expected_len0 is not None and arr_i64.shape[0] != expected_len0:
        raise ValueError(f"{name} length {arr_i64.shape[0]} != expected {expected_len0}")
    if arr_i64.size > 0:
        if min_val is not None and int(np.min(arr_i64)) < int(min_val):
            raise ValueError(
                f"{name} contains invalid value {int(np.min(arr_i64))} < min allowed {min_val}"
            )
        if max_val is not None and int(np.max(arr_i64)) > int(max_val):
            raise ValueError(
                f"{name} contains invalid value {int(np.max(arr_i64))} > max allowed {max_val}"
            )
    return arr_i64


def as_checked_int64_1d(
    values: Any,
    name: str,
    *,
    expected_len: int | None = None,
    min_val: int | None = None,
    max_val: int | None = None,
    expected_enum_cls: type[Enum] | None = None,
) -> np.ndarray:
    """1D wrapper around ``as_checked_int64_nd``."""
    return as_checked_int64_nd(
        values,
        name,
        allowed_ndims=(1,),
        expected_len0=expected_len,
        min_val=min_val,
        max_val=max_val,
        expected_enum_cls=expected_enum_cls,
    )


def as_checked_tristate_i8(values: Any, name: str) -> np.ndarray:
    """Validate an integer tri-state ``{-1, 0, +1}`` array BEFORE narrowing to ``int8``.

    P0-B1-4 (Pass 2A): range checks run on the ORIGINAL integer width so e.g. ``int16(257)``
    fails closed instead of wrapping to ``int8(1) == FRESH``.
    """
    _check_nested_sequence_elems(values, name, None)
    arr = np.asarray(values)
    if arr.dtype == np.bool_ or arr.dtype.kind not in ("i", "u"):
        raise TypeError(f"{name} must have integer dtype, got {arr.dtype}")
    if arr.ndim not in (1, 2):
        raise ValueError(f"{name} must be 1D or 2D, got shape {arr.shape}")
    if arr.size > 0:
        lo = int(np.min(arr))
        hi = int(np.max(arr))
        if lo < -1 or hi > 1:
            raise ValueError(
                f"{name} values must lie strictly in {{-1, 0, +1}} (got range [{lo}, {hi}]; "
                "validated before int8 narrowing)"
            )
    return arr.astype(np.int8, copy=False)


def _check_canonical_utc_scalar(
    ts_ns: Any,
    name: str,
    *,
    data_mode: DataMode | None = None,
    earliest_ts_ns: int | None = None,
    allow_pre_1926: bool = False,
    forbid_zero_sentinel: bool = False,
) -> int:
    """Validate scalar signed int64 UTC ns timestamp in ``[earliest_ts_ns, 2^62)``."""
    if not isinstance(allow_pre_1926, bool):
        raise TypeError(f"allow_pre_1926 must be strict bool, got {type(allow_pre_1926).__name__}")
    if not isinstance(forbid_zero_sentinel, bool):
        raise TypeError(
            f"forbid_zero_sentinel must be strict bool, got {type(forbid_zero_sentinel).__name__}"
        )
    if isinstance(ts_ns, (bool, Enum)) or not isinstance(ts_ns, (int, np.integer)):
        raise TypeError(f"{name} must be exact signed int, got {type(ts_ns).__name__}")
    floor_bound = EARLIEST_PRE_1926_TS_NS if allow_pre_1926 else EARLIEST_VALID_TS_NS
    if earliest_ts_ns is None:
        eff_earliest = floor_bound
    else:
        if isinstance(earliest_ts_ns, (bool, Enum)) or not isinstance(
            earliest_ts_ns, (int, np.integer)
        ):
            raise TypeError(
                f"earliest_ts_ns must be exact int or None, got {type(earliest_ts_ns).__name__}"
            )
        eff_earliest = int(earliest_ts_ns)
        if eff_earliest < floor_bound:
            raise ValueError(
                f"earliest_ts_ns={eff_earliest} precedes minimum allowed UTC bound ({floor_bound})"
            )
    ts = assert_utc_ns_int64(int(ts_ns), name, data_mode=data_mode, allow_pre_1926=allow_pre_1926)
    if ts == INT64_MIN or ts == PADDING_TS_NS:
        raise ValueError(
            f"{name}={ts} is a forbidden sentinel timestamp (INT64_MIN or PADDING_TS_NS)"
        )
    if ts < eff_earliest or ts >= MAX_VALID_TS_NS:
        raise ValueError(
            f"{name}={ts} outside canonical signed UTC range [{eff_earliest}, {MAX_VALID_TS_NS})"
        )
    if forbid_zero_sentinel and ts == 0:
        raise ValueError(f"{name}=0 is rejected as an uninitialized zero timestamp sentinel")
    return ts


# ---------------------------------------------------------------------------
# Dataset Specs & Exchange Law Profiles
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class UnifiedDatasetSpec:
    """Immutable specification of a unified multi-market dataset world."""

    dataset_id: UnifiedDatasetId
    earliest_ts_ns: int
    markets: tuple[MarketId, ...]
    allowed_instruments: tuple[InstrumentType, ...]
    market_start_ts_ns: Mapping[MarketId, int]
    intraday_1m_start_ts_ns: Mapping[MarketId, int]
    modality_streams: tuple[str, ...] = UNIFIED_MODALITY_STREAMS


UNIFIED_DATASET_SPECS: Mapping[UnifiedDatasetId, UnifiedDatasetSpec] = {
    UnifiedDatasetId.DATASET_1926_UNIFIED: UnifiedDatasetSpec(
        dataset_id=UnifiedDatasetId.DATASET_1926_UNIFIED,
        earliest_ts_ns=US_CENTURY_START_TS_NS,
        markets=ALL_UNIFIED_MARKETS,
        allowed_instruments=(
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.CRSP_PORTFOLIO_1926,
            InstrumentType.SINGLE_STOCK_CN,
            InstrumentType.CRYPTO_SPOT,
            InstrumentType.CRYPTO_PERP,
            InstrumentType.INDEX_ETF_HEDGE,
            InstrumentType.INDEX_FUTURE_HEDGE,
        ),
        market_start_ts_ns={
            MarketId.US_EQ: US_CENTURY_START_TS_NS,
            MarketId.CN_A: CN_EXCHANGE_START_TS_NS,
            MarketId.CRYPTO_24X7: CRYPTO_START_TS_NS,
        },
        intraday_1m_start_ts_ns={
            MarketId.US_EQ: INTRADAY_1M_START_TS_NS,
            MarketId.CN_A: CN_INTRADAY_1M_START_TS_NS,
            MarketId.CRYPTO_24X7: CRYPTO_INTRADAY_1M_START_TS_NS,
        },
    ),
    UnifiedDatasetId.DATASET_2000_UNIFIED: UnifiedDatasetSpec(
        dataset_id=UnifiedDatasetId.DATASET_2000_UNIFIED,
        earliest_ts_ns=MODERN_2000_START_TS_NS,
        markets=ALL_UNIFIED_MARKETS,
        allowed_instruments=(
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.SINGLE_STOCK_CN,
            InstrumentType.CRYPTO_SPOT,
            InstrumentType.CRYPTO_PERP,
            InstrumentType.INDEX_ETF_HEDGE,
            InstrumentType.INDEX_FUTURE_HEDGE,
        ),
        market_start_ts_ns={
            MarketId.US_EQ: MODERN_2000_START_TS_NS,
            MarketId.CN_A: MODERN_2000_START_TS_NS,
            MarketId.CRYPTO_24X7: CRYPTO_START_TS_NS,
        },
        intraday_1m_start_ts_ns={
            MarketId.US_EQ: MODERN_2000_START_TS_NS,
            MarketId.CN_A: CN_INTRADAY_1M_START_TS_NS,
            MarketId.CRYPTO_24X7: CRYPTO_INTRADAY_1M_START_TS_NS,
        },
    ),
}


@dataclass(frozen=True, slots=True)
class MarketExchangeLawProfile:
    """Canonical per-market microstructure & exchange-law profile (strict FM-8 separation)."""

    market_id: MarketId
    timezone_iana: str
    settlement_trading_rule: str
    allows_same_day_sell: bool
    daily_price_limit_main_pct: float | None
    daily_price_limit_growth_pct: float | None
    min_buy_lot_shares: int
    active_session_minutes_regular: int
    active_session_minutes_half_day: int | None
    continuous_24x7: bool
    funding_interval_hours: int | None


MARKET_EXCHANGE_LAW_PROFILES: Mapping[MarketId, MarketExchangeLawProfile] = {
    MarketId.US_EQ: MarketExchangeLawProfile(
        market_id=MarketId.US_EQ,
        timezone_iana="America/New_York",
        settlement_trading_rule="T+0_INTRADAY_REG_T_SSR_RULE201",
        allows_same_day_sell=True,
        daily_price_limit_main_pct=None,
        daily_price_limit_growth_pct=None,
        min_buy_lot_shares=1,
        active_session_minutes_regular=390,
        active_session_minutes_half_day=210,
        continuous_24x7=False,
        funding_interval_hours=None,
    ),
    MarketId.CN_A: MarketExchangeLawProfile(
        market_id=MarketId.CN_A,
        timezone_iana="Asia/Shanghai",
        settlement_trading_rule="T+1_LOCKED_FEN_LIMITS_100LOT",
        allows_same_day_sell=False,
        daily_price_limit_main_pct=0.10,
        daily_price_limit_growth_pct=0.20,
        min_buy_lot_shares=100,
        active_session_minutes_regular=CNAshareExchangeLaw.active_session_minutes(),
        active_session_minutes_half_day=None,
        continuous_24x7=False,
        funding_interval_hours=None,
    ),
    MarketId.CRYPTO_24X7: MarketExchangeLawProfile(
        market_id=MarketId.CRYPTO_24X7,
        timezone_iana="UTC",
        settlement_trading_rule="T+0_24X7_ISOLATED_LINEAR_8H_FUNDING",
        allows_same_day_sell=True,
        daily_price_limit_main_pct=None,
        daily_price_limit_growth_pct=None,
        min_buy_lot_shares=0,
        active_session_minutes_regular=1440,
        active_session_minutes_half_day=None,
        continuous_24x7=True,
        funding_interval_hours=8,
    ),
}


# ---------------------------------------------------------------------------
# Defense-in-Depth Validation, FM-8 Partitioning & Snapshot-Scoped Ranking
# ---------------------------------------------------------------------------


def enforce_mode_a_timestamps(
    data_mode: DataMode | Enum | str | int,
    *,
    decision_ts_ns: np.ndarray,
    public_avail_ts_ns: np.ndarray | None = None,
    label_avail_ts_ns: np.ndarray | None = None,
    earliest_ts_ns: int | None = None,
    allow_pre_1926: bool = False,
    forbid_zero_sentinel: bool = False,
) -> None:
    """Fail-closed timestamp validator enforcing ``[earliest, 2^62)`` & Mode A ``< 2024-01-01Z``.

    Reserves ONLY ``INT64_MIN`` and ``PADDING_TS_NS`` as forbidden missing sentinels by default so
    legitimate ``1970-01-01T00:00:00Z`` (``0 ns``) timestamps in real Mode A macro Parquets pass
    cleanly. Setting ``allow_pre_1926=True`` permits historical PIT macro vintages strictly
    ``>= 1850-01-01T00:00:00Z`` (``EARLIEST_PRE_1926_TS_NS``) while preserving the Mode A seal.
    """
    if not isinstance(allow_pre_1926, bool):
        raise TypeError(f"allow_pre_1926 must be strict bool, got {type(allow_pre_1926).__name__}")
    if not isinstance(forbid_zero_sentinel, bool):
        raise TypeError(
            f"forbid_zero_sentinel must be strict bool, got {type(forbid_zero_sentinel).__name__}"
        )
    min_allowed = EARLIEST_PRE_1926_TS_NS if allow_pre_1926 else EARLIEST_VALID_TS_NS
    if earliest_ts_ns is None:
        min_dec_ts = min_allowed
    else:
        if isinstance(earliest_ts_ns, (bool, Enum)) or not isinstance(
            earliest_ts_ns, (int, np.integer)
        ):
            raise TypeError(
                f"earliest_ts_ns must be exact int or None, got {type(earliest_ts_ns).__name__}"
            )
        min_dec_ts = int(earliest_ts_ns)
        if min_dec_ts < min_allowed:
            raise ValueError(
                f"earliest_ts_ns={min_dec_ts} precedes minimum allowed UTC bound ({min_allowed})"
            )
    min_pub_lbl_ts = min_allowed

    mode = coerce_data_mode(data_mode)
    dec = as_checked_int64_1d(decision_ts_ns, "decision_ts_ns")
    n = dec.shape[0]
    if n == 0:
        return

    if bool(np.any((dec == INT64_MIN) | (dec == PADDING_TS_NS))):
        raise ValueError(
            "decision_ts_ns contains forbidden sentinel timestamp (INT64_MIN or PADDING_TS_NS)"
        )
    if bool(np.any(dec < min_dec_ts)) or bool(np.any(dec >= MAX_VALID_TS_NS)):
        raise ValueError(
            f"decision_ts_ns outside valid signed UTC range [{min_dec_ts}, {MAX_VALID_TS_NS})"
        )
    if forbid_zero_sentinel and bool(np.any(dec == 0)):
        raise ValueError("decision_ts_ns contains forbidden zero timestamp sentinel (0 ns)")
    if mode == DataMode.MODE_A_PRE2024 and bool(np.any(dec >= SEAL_CUTOFF_TS_NS)):
        max_ts = int(np.max(dec))
        raise SealViolationError(
            f"MODE_A_PRE2024 SEAL VIOLATION: decision_ts_ns={max_ts} >= "
            f"SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS}, 2024-01-01T00:00:00Z)"
        )

    if public_avail_ts_ns is not None:
        pub = as_checked_int64_1d(public_avail_ts_ns, "public_avail_ts_ns", expected_len=n)
        if bool(np.any((pub == INT64_MIN) | (pub == PADDING_TS_NS))):
            raise ValueError(
                "public_avail_ts_ns contains forbidden sentinel timestamp "
                "(INT64_MIN or PADDING_TS_NS)"
            )
        if bool(np.any(pub < min_pub_lbl_ts)) or bool(np.any(pub >= MAX_VALID_TS_NS)):
            raise ValueError(
                f"public_avail_ts_ns outside valid UTC range [{min_pub_lbl_ts}, {MAX_VALID_TS_NS})"
            )
        if forbid_zero_sentinel and bool(np.any(pub == 0)):
            raise ValueError("public_avail_ts_ns contains forbidden zero timestamp sentinel (0 ns)")
        if bool(np.any(pub > dec)):
            bad = int(np.flatnonzero(pub > dec)[0])
            raise ValueError(
                f"CAUSAL LOOKAHEAD VIOLATION at row {bad}: "
                f"public_avail_ts_ns ({int(pub[bad])}) > decision_ts_ns ({int(dec[bad])})"
            )
        if mode == DataMode.MODE_A_PRE2024 and bool(np.any(pub >= SEAL_CUTOFF_TS_NS)):
            max_pub = int(np.max(pub))
            raise SealViolationError(
                f"MODE_A_PRE2024 SEAL VIOLATION: public_avail_ts_ns={max_pub} >= "
                f"SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS})"
            )

    if label_avail_ts_ns is not None:
        lbl = as_checked_int64_nd(
            label_avail_ts_ns,
            "label_avail_ts_ns",
            allowed_ndims=(1, 2),
            expected_len0=n,
        )
        if bool(np.any((lbl == INT64_MIN) | (lbl == PADDING_TS_NS))):
            raise ValueError(
                "label_avail_ts_ns contains forbidden sentinel timestamp "
                "(INT64_MIN or PADDING_TS_NS)"
            )
        if bool(np.any(lbl < min_pub_lbl_ts)) or bool(np.any(lbl >= MAX_VALID_TS_NS)):
            raise ValueError(
                f"label_avail_ts_ns outside valid UTC range [{min_pub_lbl_ts}, {MAX_VALID_TS_NS})"
            )
        if forbid_zero_sentinel and bool(np.any(lbl == 0)):
            raise ValueError("label_avail_ts_ns contains forbidden zero timestamp sentinel (0 ns)")
        dec_cmp = dec[:, None] if lbl.ndim == 2 else dec
        if bool(np.any(lbl < dec_cmp)):
            raise ValueError(
                "LABEL MATURITY VIOLATION: label_avail_ts_ns < decision_ts_ns detected"
            )
        if mode == DataMode.MODE_A_PRE2024 and bool(np.any(lbl >= SEAL_CUTOFF_TS_NS)):
            max_lbl = int(np.max(lbl))
            raise SealViolationError(
                f"MODE_A_PRE2024 SEAL VIOLATION: label_avail_ts_ns={max_lbl} >= "
                f"SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS}, 2024-01-01T00:00:00Z)"
            )


def _as_checked_bool_mask_1d(mask: Any, name: str, expected_len: int) -> np.ndarray:
    """Validate a 1D bool/integer mask array, rejecting float/NaN coercion (P2-4)."""
    arr = np.asarray(mask)
    if arr.ndim != 1 or arr.shape[0] != expected_len:
        raise ValueError(f"{name} shape {arr.shape} != ({expected_len},)")
    if arr.dtype != np.bool_ and arr.dtype.kind not in ("i", "u"):
        raise TypeError(
            f"{name} must have bool or integer dtype (float/NaN rejected), got {arr.dtype}"
        )
    return arr.astype(np.bool_, copy=False)


def compute_fm8_partition_codes(
    market_ids: np.ndarray,
    instrument_types: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    allowed_instruments: tuple[InstrumentType, ...] | None = None,
) -> np.ndarray:
    """Validate legal ``(market_id, instrument_type)`` pairs and compute exact FM-8 codes."""
    mkt = as_checked_int64_1d(market_ids, "market_ids", expected_enum_cls=MarketId)
    inst = as_checked_int64_1d(
        instrument_types,
        "instrument_types",
        expected_len=mkt.shape[0],
        expected_enum_cls=InstrumentType,
    )
    n = mkt.shape[0]
    if valid_mask is None:
        vm = np.ones(n, dtype=np.bool_)
    else:
        vm = _as_checked_bool_mask_1d(valid_mask, "valid_mask", n)

    allowed_set = set(allowed_instruments) if allowed_instruments is not None else None
    codes = np.full(n, -1, dtype=np.int64)
    active_idx = np.flatnonzero(vm)
    if active_idx.size == 0:
        return codes

    unique_pairs = {(int(mkt[i]), int(inst[i])) for i in active_idx.tolist()}
    for m_code, i_code in sorted(unique_pairs):
        m_enum = coerce_market_id(m_code)
        i_enum = coerce_instrument_type(i_code)
        if (m_enum, i_enum) not in LEGAL_FM8_MARKET_INSTRUMENT_PAIRS:
            raise ValueError(
                f"FM-8 ILLEGAL (market_id, instrument_type) pair: ({m_enum.name}, {i_enum.name})"
            )
        if allowed_set is not None and i_enum not in allowed_set:
            raise ValueError(
                f"InstrumentType {i_enum.name} is forbidden in this unified dataset specification"
            )

    codes[active_idx] = mkt[active_idx] * 16 + inst[active_idx]
    return codes


def build_fm8_cross_sectional_partitions(
    market_ids: np.ndarray,
    instrument_types: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
) -> dict[tuple[MarketId, InstrumentType], np.ndarray]:
    """Return disjoint index arrays partitioned strictly by ``(MarketId, InstrumentType)``."""
    codes = compute_fm8_partition_codes(market_ids, instrument_types, valid_mask=valid_mask)
    partitions: dict[tuple[MarketId, InstrumentType], np.ndarray] = {}
    unique_codes = sorted(c for c in np.unique(codes).tolist() if c >= 0)
    for code in unique_codes:
        mkt = MarketId(code // 16)
        inst = InstrumentType(code % 16)
        partitions[(mkt, inst)] = np.flatnonzero(codes == code)
    return partitions


def build_institutional_law_conditioning(
    market_ids: np.ndarray,
    *,
    active_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Build immutable per-row institutional-law conditioning vector ``e_law`` ``[N, 6]``."""
    mkt = as_checked_int64_1d(market_ids, "market_ids", expected_enum_cls=MarketId)
    n = mkt.shape[0]
    am = (
        np.ones(n, dtype=np.bool_)
        if active_mask is None
        else _as_checked_bool_mask_1d(active_mask, "active_mask", n)
    )

    out = np.zeros((n, INSTITUTIONAL_LAW_DIM), dtype=np.float64)
    for m_enum, prof in MARKET_EXCHANGE_LAW_PROFILES.items():
        sel = am & (mkt == int(m_enum))
        if not bool(np.any(sel)):
            continue
        lim_pct = (
            0.0 if prof.daily_price_limit_main_pct is None else prof.daily_price_limit_main_pct
        )
        vec = np.array(
            [
                1.0 if prof.allows_same_day_sell else 0.0,
                1.0 if prof.daily_price_limit_main_pct is not None else 0.0,
                float(lim_pct),
                1.0 if prof.continuous_24x7 else 0.0,
                float(prof.active_session_minutes_regular) / 1440.0,
                math.log1p(float(prof.min_buy_lot_shares)),
            ],
            dtype=np.float64,
        )
        out[sel] = vec
    return out


def compute_cross_market_gradient_cosine(
    grad_market_a: np.ndarray,
    grad_market_b: np.ndarray,
) -> float:
    """Compute overflow-safe FP64 cosine similarity ``cos(g_A, g_B)`` to audit negative transfer."""
    ga = np.asarray(grad_market_a, dtype=np.float64).reshape(-1)
    gb = np.asarray(grad_market_b, dtype=np.float64).reshape(-1)
    if ga.shape != gb.shape or ga.size == 0:
        raise ValueError(
            f"Gradient vectors must be non-empty with equal size, got {ga.shape} vs {gb.shape}"
        )
    if bool(np.any(~np.isfinite(ga))) or bool(np.any(~np.isfinite(gb))):
        raise ValueError("NON-FINITE gradient passed to compute_cross_market_gradient_cosine")

    sa = float(np.max(np.abs(ga)))
    sb = float(np.max(np.abs(gb)))
    if sa == 0.0 or sb == 0.0:
        return 0.0
    ua = ga / sa
    ub = gb / sb
    dot = float(neumaier_sum_fp64(ua * ub))
    na = math.sqrt(max(float(neumaier_sum_fp64(ua * ua)), 0.0))
    nb = math.sqrt(max(float(neumaier_sum_fp64(ub * ub)), 0.0))
    denom = na * nb
    if denom <= 0.0:
        return 0.0
    return float(min(max(dot / denom, -1.0), 1.0))


def compute_fm8_cross_sectional_ranks(
    values: np.ndarray,
    market_ids: np.ndarray,
    instrument_types: np.ndarray,
    *,
    session_ids: np.ndarray | None = None,
    decision_ts_ns: np.ndarray | None = None,
    single_snapshot_verified: bool = False,
    valid_mask: np.ndarray | None = None,
    asset_uids: np.ndarray | None = None,
    tie_method: Literal["average", "asset_uid"] = "average",
) -> np.ndarray:
    """Compute strictly snapshot- AND FM-8-isolated cross-sectional ranks in ``[-1, +1]``.

    Enforces temporal snapshot separation (P1-B1-3, Pass 2A): groups strictly by
    ``(snapshot_key, market_id, instrument_type)`` where ``snapshot_key`` is the exact
    ``decision_ts_ns`` clock (optionally refined by ``session_ids``). A session ID alone is
    REJECTED because it pools distinct intraday snapshots (e.g. ``09:30`` and ``15:59`` of the
    same session). The ``single_snapshot_verified=True`` shortcut requires ``asset_uids`` and is
    validated against them (duplicate asset inside one snapshot partition fails closed).

    With ``tie_method="average"`` (default), tied values receive equal average midranks,
    guaranteeing exact ``0.000e+00`` permutation equivariance, exact zero-sum group conservation
    and ``0.000e+00`` cross-market AND cross-snapshot bleed!
    """
    vals = np.asarray(values, dtype=np.float64)
    if vals.ndim != 1:
        raise ValueError(f"values must be 1D, got shape {vals.shape}")
    n = vals.shape[0]
    vm = (
        np.ones(n, dtype=np.bool_)
        if valid_mask is None
        else _as_checked_bool_mask_1d(valid_mask, "valid_mask", n)
    )
    if bool(np.any(~np.isfinite(vals[vm]))):
        raise ValueError("NON-FINITE active values passed to compute_fm8_cross_sectional_ranks")
    if tie_method not in ("average", "asset_uid"):
        raise ValueError(f"tie_method must be 'average' or 'asset_uid', got {tie_method!r}")

    uids: np.ndarray | None = None
    if asset_uids is not None:
        uids = as_checked_int64_1d(asset_uids, "asset_uids", expected_len=n)
    elif tie_method == "asset_uid":
        raise ValueError("tie_method='asset_uid' requires explicit asset_uids")

    if single_snapshot_verified:
        if uids is None or decision_ts_ns is None:
            raise ValueError(
                "single_snapshot_verified=True requires BOTH asset_uids AND decision_ts_ns "
                "to validate the single-snapshot claim"
            )
        d_arr = as_checked_int64_1d(decision_ts_ns, "decision_ts_ns", expected_len=n)
        s_arr_opt = (
            None
            if session_ids is None
            else as_checked_int64_1d(session_ids, "session_ids", expected_len=n)
        )
        fm8_codes = compute_fm8_partition_codes(market_ids, instrument_types, valid_mask=vm)
        part_ts: dict[int, int] = {}
        part_sess: dict[int, int] = {}
        for i in np.flatnonzero(vm).tolist():
            code = int(fm8_codes[i])
            t_i = int(d_arr[i])
            if code in part_ts and part_ts[code] != t_i:
                raise ValueError(
                    "MULTI-SNAPSHOT VIOLATION: single_snapshot_verified=True received multiple "
                    f"decision_ts_ns ({part_ts[code]} vs {t_i}) inside FM-8 partition {code}"
                )
            part_ts[code] = t_i
            if s_arr_opt is not None:
                s_i = int(s_arr_opt[i])
                if code in part_sess and part_sess[code] != s_i:
                    raise ValueError(
                        "MULTI-SNAPSHOT VIOLATION: single_snapshot_verified=True received "
                        f"multiple session_ids ({part_sess[code]} vs {s_i}) inside FM-8 "
                        f"partition {code}"
                    )
                part_sess[code] = s_i
        snap_keys = [(int(v),) for v in d_arr.tolist()]
    elif decision_ts_ns is not None:
        d_arr = as_checked_int64_1d(decision_ts_ns, "decision_ts_ns", expected_len=n)
        if session_ids is not None:
            s_arr = as_checked_int64_1d(session_ids, "session_ids", expected_len=n)
            snap_keys = list(zip(s_arr.tolist(), d_arr.tolist(), strict=True))
        else:
            snap_keys = [(int(v),) for v in d_arr.tolist()]
        fm8_codes = compute_fm8_partition_codes(market_ids, instrument_types, valid_mask=vm)
    else:
        raise ValueError(
            "compute_fm8_cross_sectional_ranks requires the decision_ts_ns snapshot clock "
            "(session_ids alone pools distinct intraday snapshots); single_snapshot_verified=True "
            "additionally validates unique asset_uids and a single decision_ts_ns per partition"
        )

    groups: dict[tuple[tuple[int, ...], int], list[int]] = {}
    for i in np.flatnonzero(vm).tolist():
        g_key = (snap_keys[i], int(fm8_codes[i]))
        groups.setdefault(g_key, []).append(i)

    out = np.zeros(n, dtype=np.float64)
    for idxs in groups.values():
        k = len(idxs)
        if uids is not None:
            # A single asset can never carry two values inside ONE snapshot partition!
            uid_vals = [int(uids[i]) for i in idxs]
            if len(set(uid_vals)) != len(uid_vals):
                raise ValueError(
                    "MULTI-SNAPSHOT VIOLATION: duplicate asset_uids detected inside one "
                    "(snapshot, market_id, instrument_type) rank group"
                )
        if k <= 1:
            out[idxs[0]] = 0.0
            continue
        denom = float(k - 1)
        if tie_method == "asset_uid":
            if uids is None:
                raise RuntimeError("uids unexpectedly None for tie_method='asset_uid'")
            order = sorted(idxs, key=lambda i: (float(vals[i]), int(uids[i])))
            for rank_pos, row_idx in enumerate(order):
                out[row_idx] = 2.0 * (float(rank_pos) / denom) - 1.0
        else:
            order = sorted(idxs, key=lambda i: float(vals[i]))
            pos = 0
            while pos < k:
                end = pos + 1
                v0 = float(vals[order[pos]])
                while end < k and float(vals[order[end]]) == v0:
                    end += 1
                avg_rank = 0.5 * float(pos + end - 1)
                score = 2.0 * (avg_rank / denom) - 1.0
                for j in range(pos, end):
                    out[order[j]] = score
                pos = end
    return out


def compute_unified_era_presence(
    *,
    dataset_id: UnifiedDatasetId | str,
    decision_ts_ns: np.ndarray,
    market_ids: np.ndarray,
    instrument_types: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute structural tri-state ``presence_i8`` & ``absent_reason_i16`` across 6 streams.

    Returns ``(presence_i8 [N, 6], absent_reason_i16 [N, 6])``.
    """
    ds_id = parse_unified_dataset_id(dataset_id)
    spec = UNIFIED_DATASET_SPECS[ds_id]
    dec = as_checked_int64_1d(decision_ts_ns, "decision_ts_ns")
    n = dec.shape[0]
    mkt = as_checked_int64_1d(market_ids, "market_ids", expected_len=n, expected_enum_cls=MarketId)
    inst = as_checked_int64_1d(
        instrument_types, "instrument_types", expected_len=n, expected_enum_cls=InstrumentType
    )
    vm = (
        np.ones(n, dtype=np.bool_)
        if valid_mask is None
        else _as_checked_bool_mask_1d(valid_mask, "valid_mask", n)
    )

    m_streams = len(UNIFIED_MODALITY_STREAMS)
    presence = np.full((n, m_streams), int(EraTag.FRESH), dtype=np.int8)
    reason = np.full((n, m_streams), int(LabelAbsentReason.OK), dtype=np.int16)

    is_us = mkt == int(MarketId.US_EQ)
    is_cn = mkt == int(MarketId.CN_A)
    is_crypto = mkt == int(MarketId.CRYPTO_24X7)
    is_kf = inst == int(InstrumentType.CRSP_PORTFOLIO_1926)

    market_absent = (
        (~vm)
        | (is_us & (dec < spec.market_start_ts_ns[MarketId.US_EQ]))
        | (is_cn & (dec < spec.market_start_ts_ns[MarketId.CN_A]))
        | (is_crypto & (dec < spec.market_start_ts_ns[MarketId.CRYPTO_24X7]))
    )

    presence[market_absent, :] = np.int8(ERA_ABSENT)
    reason[market_absent, :] = np.int16(LabelAbsentReason.ERA_ABSENT)

    intraday_absent = (
        market_absent
        | is_kf
        | (dec < INTRADAY_1M_START_TS_NS)
        | (is_us & (dec < spec.intraday_1m_start_ts_ns[MarketId.US_EQ]))
        | (is_cn & (dec < spec.intraday_1m_start_ts_ns[MarketId.CN_A]))
        | (is_crypto & (dec < spec.intraday_1m_start_ts_ns[MarketId.CRYPTO_24X7]))
    )
    presence[intraday_absent, STREAM_INTRADAY_1M] = np.int8(ERA_ABSENT)
    reason[intraday_absent, STREAM_INTRADAY_1M] = np.int16(LabelAbsentReason.ERA_ABSENT)

    fund_absent = market_absent | is_kf | is_crypto | (dec < MODERN_2000_START_TS_NS)
    presence[fund_absent, STREAM_FUNDAMENTALS_PIT] = np.int8(ERA_ABSENT)
    reason[fund_absent, STREAM_FUNDAMENTALS_PIT] = np.int16(LabelAbsentReason.ERA_ABSENT)

    news_absent = market_absent | is_kf | (dec < MODERN_2000_START_TS_NS)
    presence[news_absent, STREAM_NEWS_EVENTS] = np.int8(ERA_ABSENT)
    reason[news_absent, STREAM_NEWS_EVENTS] = np.int16(LabelAbsentReason.ERA_ABSENT)

    cross_mkt_absent = market_absent | (dec < CN_EXCHANGE_START_TS_NS)
    presence[cross_mkt_absent, STREAM_CROSS_MARKET_UTC] = np.int8(ERA_ABSENT)
    reason[cross_mkt_absent, STREAM_CROSS_MARKET_UTC] = np.int16(LabelAbsentReason.ERA_ABSENT)

    return presence, reason


DAILY_ONLY_FEATURE_SCHEMA: str = "daily_only"


def _resolve_feature_stream_map(
    n_features: int,
    feature_stream_map: Sequence[int | str] | str | None,
) -> tuple[int, ...]:
    """Resolve an EXPLICIT per-column modality schema (P0-B1-4, Pass 2A).

    An omitted schema is rejected fail-closed (never silently labeled all-daily). A daily-only
    panel must be declared explicitly with ``feature_stream_map="daily_only"``.
    """
    if feature_stream_map is None:
        raise ValueError(
            "feature_stream_map is REQUIRED (explicit per-column modality schema); pass a "
            f"sequence of stream names/indices or {DAILY_ONLY_FEATURE_SCHEMA!r} for an explicit "
            "daily-only panel"
        )
    if isinstance(feature_stream_map, str):
        if feature_stream_map.strip().lower() != DAILY_ONLY_FEATURE_SCHEMA:
            raise ValueError(
                f"Unsupported feature_stream_map string {feature_stream_map!r}; expected "
                f"{DAILY_ONLY_FEATURE_SCHEMA!r} or an explicit per-column sequence"
            )
        return (STREAM_PRICES_DAILY,) * n_features
    if len(feature_stream_map) != n_features:
        raise ValueError(
            f"feature_stream_map length ({len(feature_stream_map)}) != n_features ({n_features})"
        )
    out: list[int] = []
    for item in feature_stream_map:
        if isinstance(item, bool):
            raise TypeError("feature_stream_map entries cannot be bool")
        if isinstance(item, str):
            key = item.strip().lower()
            if key not in _STREAM_NAME_TO_IDX:
                raise ValueError(
                    f"Unknown modality stream {item!r}; valid={UNIFIED_MODALITY_STREAMS}"
                )
            out.append(_STREAM_NAME_TO_IDX[key])
        elif isinstance(item, (int, np.integer)):
            idx = int(item)
            if not (0 <= idx < len(UNIFIED_MODALITY_STREAMS)):
                raise ValueError(
                    f"Modality stream index {idx} out of [0, {len(UNIFIED_MODALITY_STREAMS) - 1}]"
                )
            out.append(idx)
        else:
            raise TypeError(f"Unsupported stream map entry type {type(item).__name__}")
    return tuple(out)


def apply_consistent_robust_stats_to_prescaled_scaler(
    scaler: PurgedScalerV15,
    x_scaled: np.ndarray,
    pres_cell: np.ndarray,
    row_keep: np.ndarray,
    prescale: np.ndarray,
    *,
    min_active_samples: int,
    scale_min: float,
) -> None:
    """Re-evaluate Tier A robust-scale thresholds in consistent RAW units on prescaled channels.

    P1-B1-4 (Pass 2A): divides Tier A's absolute thresholds (``1e-12``, ``scale_min``, unit
    degenerate scale ``1.0``) by each channel's exact power-of-two ``prescale[c]`` so a single
    extreme outlier triggering dyadic prescaling can never flip ``iqr_mad`` to ``std``!
    """
    n_feat = x_scaled.shape[1]
    prescaled_channels = [c for c in range(n_feat) if float(prescale[c]) != 1.0]
    if not prescaled_channels:
        return
    if scaler.center_ is None or scaler.scale_ is None:
        raise RuntimeError("scaler must be fitted with center_ and scale_")
    centers = scaler.center_.copy()
    scales = scaler.scale_.copy()
    statuses = list(scaler.channel_status_ or [""] * n_feat)
    for c in prescaled_channels:
        pc = float(prescale[c])
        tol = 1e-12 / pc
        unit = 1.0 / pc
        act_c = row_keep & (pres_cell[:, c] >= 0) & np.isfinite(x_scaled[:, c])
        vals_scaled = x_scaled[act_c, c]
        cnt = int(vals_scaled.size)
        if cnt < min_active_samples:
            med_c, sc_c, rule_c = 0.0, unit, "fallback_too_few"
        else:
            med = float(np.median(vals_scaled))
            q25, q75 = np.quantile(vals_scaled, [0.25, 0.75])
            iqr_s = float(q75 - q25) / IQR_TO_SIGMA
            mad_s = float(np.median(np.abs(vals_scaled - med))) * MAD_TO_SIGMA
            v_shift = vals_scaled - float(vals_scaled[0])
            dm = float(neumaier_sum_fp64(v_shift)) / float(cnt)
            diff_v = v_shift - dm
            sd_v = math.sqrt(max(float(neumaier_sum_fp64(diff_v * diff_v)) / float(cnt), 0.0))
            if iqr_s <= tol and mad_s <= tol and sd_v <= tol:
                med_c, sc_c, rule_c = med, unit, "ZERO_SCALE_DEGENERATE"
            elif iqr_s > tol:
                med_c, sc_c, rule_c = med, max(max(iqr_s, mad_s), scale_min / pc), "iqr_mad"
            elif mad_s > tol:
                med_c, sc_c, rule_c = med, max(mad_s, scale_min / pc), "mad"
            else:
                med_c, sc_c, rule_c = med, max(sd_v, scale_min / pc), "std"
        centers[c] = med_c
        scales[c] = sc_c
        statuses[c] = rule_c
    scaler.center_ = centers
    scaler.scale_ = scales
    scaler.channel_status_ = statuses


# ---------------------------------------------------------------------------
# Hard Internal FM-8 Partitioned Scaler Bank (Boundary-Safe & Overflow-Proof)
# ---------------------------------------------------------------------------


def _is_valid_non_sentinel_ts_scalar(ts: int, *, allow_pre_1926: bool = False) -> bool:
    """Return True iff ``ts`` is a valid canonical non-sentinel UTC ns timestamp.

    Reserves ONLY ``INT64_MIN`` and ``PADDING_TS_NS`` as missing sentinels so legitimate
    ``1970-01-01T00:00:00Z`` (``0 ns``) timestamps are accepted cleanly.
    """
    iv = int(ts)
    lo = EARLIEST_PRE_1926_TS_NS if allow_pre_1926 else EARLIEST_VALID_TS_NS
    return (iv != INT64_MIN) and (iv != PADDING_TS_NS) and (lo <= iv < MAX_VALID_TS_NS)


def _is_valid_non_sentinel_ts_array(vals: np.ndarray, *, allow_pre_1926: bool = False) -> bool:
    """Return True iff ``vals`` is non-empty and ALL entries are valid non-sentinel UTC ns."""
    if vals.size == 0:
        return False
    return bool(np.all(_valid_non_sentinel_ts_mask(vals, allow_pre_1926=allow_pre_1926)))


def _valid_non_sentinel_ts_mask(vals: np.ndarray, *, allow_pre_1926: bool = False) -> np.ndarray:
    """Boolean mask of valid canonical non-sentinel UTC ns entries."""
    if vals.dtype != np.dtype(np.int64):
        raise TypeError(f"vals must have dtype int64, got {vals.dtype}")
    lo = EARLIEST_PRE_1926_TS_NS if allow_pre_1926 else EARLIEST_VALID_TS_NS
    return (vals != INT64_MIN) & (vals != PADDING_TS_NS) & (vals >= lo) & (vals < MAX_VALID_TS_NS)


def _downgrade_scaler_cert_ineligible(scaler: PurgedScalerV15, reason_tag: str) -> None:
    """Atomically downgrade BOTH top-level scaler flag and nested cert_receipt_ (P0-B1-New-2)."""
    scaler.eligible_for_v15_cert = False
    if scaler.cert_receipt_ is not None:
        reasons = scaler.cert_receipt_.ineligible_reasons
        if reason_tag not in reasons:
            reasons = (*reasons, reason_tag)
        scaler.cert_receipt_ = replace(
            scaler.cert_receipt_,
            eligible_for_v15_cert=False,
            ineligible_reasons=reasons,
        )


def _group_session_minmax(
    sess_p: np.ndarray, values_p: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute sorted ``(uniq_sessions, min_per_session, max_per_session)`` in ONE O(N log N) pass.

    P2-B1-New5: avoids O(S * N) per-session full-partition rescans on large multi-decade panels.
    """
    order = np.argsort(sess_p, kind="mergesort")
    s_sorted = sess_p[order]
    v_sorted = values_p[order]
    starts = np.flatnonzero(np.concatenate(([True], s_sorted[1:] != s_sorted[:-1])))
    uniq_s = s_sorted[starts]
    min_v = np.minimum.reduceat(v_sorted, starts)
    max_v = np.maximum.reduceat(v_sorted, starts)
    return uniq_s, min_v, max_v


def _resolve_partition_fold_calendar_map(
    fold_calendar: Mapping[Any, Any] | None,
    key: tuple[MarketId, InstrumentType],
) -> dict[int, int] | None:
    """Resolve per-partition ``session_id -> exact decision_ts_ns`` fold calendar mapping."""
    if fold_calendar is None:
        return None
    if not isinstance(fold_calendar, Mapping):
        raise TypeError(
            f"fold_calendar must be Mapping or None, got {type(fold_calendar).__name__}"
        )
    if key in fold_calendar and isinstance(fold_calendar[key], Mapping):
        raw_cal = fold_calendar[key]
    elif key[0] in fold_calendar and isinstance(fold_calendar[key[0]], Mapping):
        raw_cal = fold_calendar[key[0]]
    elif int(key[0]) in fold_calendar and isinstance(fold_calendar[int(key[0])], Mapping):
        raw_cal = fold_calendar[int(key[0])]
    else:
        if any(
            isinstance(k, (tuple, MarketId)) or isinstance(v, Mapping)
            for k, v in fold_calendar.items()
        ):
            return None
        raw_cal = fold_calendar
    out: dict[int, int] = {}
    for s_k, ts_v in raw_cal.items():
        if isinstance(s_k, (bool, Enum)) or not isinstance(s_k, (int, np.integer)):
            raise TypeError(
                f"fold_calendar session key must be exact int, got {type(s_k).__name__}"
            )
        if isinstance(ts_v, (bool, Enum)) or not isinstance(ts_v, (int, np.integer)):
            raise TypeError(f"fold_calendar timestamp must be exact int, got {type(ts_v).__name__}")
        out[int(s_k)] = int(ts_v)
    return out


@dataclass(frozen=True, slots=True)
class _PartitionFoldBoundary:
    """Authenticated fold-boundary and exchange-session binding result for one FM-8 partition."""

    eff_val_ts: int | None
    eff_train_cut: int | None
    boundary_authenticated: bool
    exchange_sessions_verified: bool
    exchange_session_reason: str | None
    sess_to_ex_ord: dict[int, int]


def validate_partition_fold_boundaries(
    *,
    key: tuple[MarketId, InstrumentType],
    sess_p: np.ndarray,
    dec_p: np.ndarray | None,
    origin_p: np.ndarray | None,
    v_sess: int,
    total_gap: int,
    caller_v: int | None,
    caller_cut: int | None,
    has_pub: bool,
    part_cal: Mapping[int, int] | None,
    require_cert_clocks: bool,
    crypto_midnight_event: Literal["open", "close"] = "open",
) -> _PartitionFoldBoundary:
    """Shared O(N log N) fold-boundary & exchange-session authenticator for tape and bank.

    Closes P0-B1-6, P0-B1-New, P0-1, P0-5, and P2-B1-New5:
    - Uses EXACT ``val_start_session`` observed decision OR an independently bound partition
      ``fold_calendar`` overlapping observed sessions (honoring the calendar even when later
      sessions such as ``val_start_session + 1`` exist!).
    - Requires BOTH independent ordinal evidence (constant corroborated positive stride) AND a
      unique scheduled target time across all schedule hypotheses consistent with observed
      sessions (withholding certification on sparse/ambiguous schedules such as Black Friday
      13:00 ET -> regular Monday).
    - Binds every ``session_id`` to a distinct, strictly ordered exchange session of the
      partition's calendar (XNYS/XSHG/UTC-day) using ``origin_session_ts_ns`` when decisions
      arrive late, and verifies the certified gap directly on those exchange sessions.
    """
    mkt_enum, _inst_enum = key
    if dec_p is None:
        if part_cal is not None:
            raise ValueError(
                f"UNBOUND FOLD CALENDAR for {key}: cannot authenticate fold_calendar without "
                "observed decision_ts_ns"
            )
        if require_cert_clocks:
            raise ValueError(
                f"UNAUTHENTICATED EXTERNAL VALIDATION BOUNDARY for {key}: "
                "require_cert_clocks=True requires explicit decision_ts_ns and observed exact "
                "val_start_session or an independently bound fold_calendar"
            )
        ex_ok = False
        sess_to_ex: dict[int, int] = {}
        ex_reason: str | None = "MISSING_SESSION_CLOCK"
        if origin_p is not None:
            ex_ok, sess_to_ex, ex_reason = validate_partition_exchange_sessions(
                mkt_enum,
                sess_p,
                origin_p,
                require_strict=False,
                crypto_midnight_event=crypto_midnight_event,
            )
        return _PartitionFoldBoundary(
            eff_val_ts=caller_v,
            eff_train_cut=caller_cut,
            boundary_authenticated=False,
            exchange_sessions_verified=ex_ok,
            exchange_session_reason=ex_reason,
            sess_to_ex_ord=sess_to_ex,
        )

    uniq_s, obs_min_arr, _obs_max_arr = _group_session_minmax(sess_p, dec_p)
    obs_session_min: dict[int, int] = dict(zip(uniq_s.tolist(), obs_min_arr.tolist(), strict=True))

    sess_clock_p = origin_p if origin_p is not None else dec_p
    ex_ok, sess_to_ex, ex_reason = validate_partition_exchange_sessions(
        mkt_enum,
        sess_p,
        sess_clock_p,
        require_strict=require_cert_clocks,
        crypto_midnight_event=crypto_midnight_event,
    )

    # Authenticate fold_calendar in ONE O(|calendar| + |uniq_s|) pass (P2-B1-New5).
    if part_cal is not None:
        if not part_cal:
            raise ValueError(f"UNBOUND FOLD CALENDAR for {key}: fold_calendar cannot be empty")
        cal_keys = sorted(part_cal.keys())
        cal_ts_arr = np.asarray([part_cal[k] for k in cal_keys], dtype=np.int64)
        if bool(np.any((cal_ts_arr == INT64_MIN) | (cal_ts_arr == PADDING_TS_NS))):
            raise ValueError(
                f"FOLD CALENDAR CLOCK VIOLATION for {key}: "
                "forbidden sentinel timestamp (INT64_MIN or PADDING_TS_NS) rejected"
            )
        if bool(np.any(cal_ts_arr < EARLIEST_VALID_TS_NS)) or bool(
            np.any(cal_ts_arr >= MAX_VALID_TS_NS)
        ):
            raise ValueError(
                f"FOLD CALENDAR CLOCK VIOLATION for {key}: timestamp outside canonical UTC range"
            )
        if cal_ts_arr.size > 1 and not bool(np.all(np.diff(cal_ts_arr) > 0)):
            raise ValueError(
                f"FOLD CALENDAR ORDER VIOLATION for {key}: timestamps must strictly increase "
                "with session_id"
            )
        overlap_sessions = [s for s in cal_keys if s in obs_session_min]
        if not overlap_sessions:
            raise ValueError(
                f"UNBOUND FOLD CALENDAR for {key}: fold_calendar has zero overlap with observed "
                "sessions (bare unbound calendar cannot authenticate an external fold boundary)"
            )
        for obs_s in overlap_sessions:
            if part_cal[obs_s] != obs_session_min[obs_s]:
                raise ValueError(
                    f"FOLD CALENDAR MISMATCH for {key} session {obs_s}: "
                    f"calendar={part_cal[obs_s]} != observed min {obs_session_min[obs_s]}"
                )
        cal_ex = resolve_exchange_session_ordinals(
            mkt_enum, cal_ts_arr, crypto_midnight_event=crypto_midnight_event
        )
        if cal_ex.size > 1 and not bool(np.all(np.diff(cal_ex) > 0)):
            raise ValueError(
                f"FOLD CALENDAR EXCHANGE-SESSION VIOLATION for {key}: distinct calendar sessions "
                "must map to distinct strictly increasing exchange sessions"
            )

    exact_obs_v = obs_session_min.get(v_sess)
    cal_v = None if part_cal is None else part_cal.get(v_sess)

    pre_sessions = uniq_s[uniq_s < v_sess]
    later_sessions = uniq_s[uniq_s > v_sess]
    s_prev: int | None = int(pre_sessions[-1]) if pre_sessions.size > 0 else None
    s_next: int | None = int(later_sessions[0]) if later_sessions.size > 0 else None

    val_ex_ord: int | None = None
    if exact_obs_v is not None:
        bound_v = exact_obs_v
        authenticated = True
        if ex_ok:
            val_ex_ord = sess_to_ex[v_sess]
    elif cal_v is not None:
        # Honor independently bound fold_calendar for exact v_sess EVEN when later sessions exist!
        cal_v_ex = int(
            resolve_exchange_session_ordinals(
                mkt_enum,
                np.array([cal_v], dtype=np.int64),
                crypto_midnight_event=crypto_midnight_event,
            )[0]
        )
        if s_next is not None and cal_v >= obs_session_min[s_next]:
            raise ValueError(
                f"FOLD CALENDAR ORDER VIOLATION for {key}: calendar val_start_session={v_sess} "
                f"ts={cal_v} >= later observed session {s_next} ts={obs_session_min[s_next]}"
            )
        if ex_ok:
            if s_prev is not None and sess_to_ex[s_prev] >= cal_v_ex:
                raise ValueError(
                    f"FOLD CALENDAR EXCHANGE-SESSION VIOLATION for {key}: session {v_sess} "
                    f"ordinal {cal_v_ex} <= pre-validation session {s_prev} ordinal "
                    f"{sess_to_ex[s_prev]}"
                )
            if s_next is not None and cal_v_ex >= sess_to_ex[s_next]:
                raise ValueError(
                    f"FOLD CALENDAR EXCHANGE-SESSION VIOLATION for {key}: session {v_sess} "
                    f"ordinal {cal_v_ex} >= later session {s_next} ordinal {sess_to_ex[s_next]}"
                )
            # P0-1 (Pass 6A & 7A): require globally affine positive integer stride across ALL
            # observed sessions (not just unit-step pairs!) so non-affine sparse panels cannot
            # forge an external validation boundary!
            ordinal_corroborated = False
            if uniq_s.size >= 3:
                s_list = uniq_s.tolist()
                s_base = int(s_list[0])
                ex_base = sess_to_ex[s_base]
                ds0 = int(s_list[1]) - s_base
                dex0 = sess_to_ex[int(s_list[1])] - ex_base
                if ds0 > 0 and dex0 > 0 and dex0 % ds0 == 0:
                    step_k = dex0 // ds0
                    globally_affine = all(
                        (sess_to_ex[int(s_i)] - ex_base) == step_k * (int(s_i) - s_base)
                        for s_i in s_list[2:]
                    )
                    if globally_affine:
                        exp_v = ex_base + step_k * (v_sess - s_base)
                        if cal_v_ex != exp_v:
                            raise ValueError(
                                f"FOLD CALENDAR EXCHANGE-SESSION SPACING VIOLATION for {key}: "
                                f"session {v_sess} maps to exchange ordinal {cal_v_ex}, expected "
                                f"{exp_v} (global affine stride={step_k} from session {s_base})"
                            )
                        ordinal_corroborated = True
            val_ex_ord = cal_v_ex

            # P0-1 (Pass 6A): evaluate ALL schedule laws consistent with observations (open,
            # close, fixed open offset, fixed close offset) and require a UNIQUE target UTC time!
            # Withhold certification when either ordinal OR target phase is ambiguous (e.g. Black
            # Friday 13:00 ET corroborating both "close" and "3.5h after open" on a Monday!).
            cal_open, cal_close = _exchange_session_open_close_ns(
                mkt_enum, cal_v_ex, crypto_midnight_event=crypto_midnight_event
            )
            all_open = True
            all_close = True
            open_offsets: set[int] = set()
            close_offsets: set[int] = set()
            for obs_s in uniq_s.tolist():
                o_ts, c_ts = _exchange_session_open_close_ns(
                    mkt_enum, sess_to_ex[int(obs_s)], crypto_midnight_event=crypto_midnight_event
                )
                obs_t = obs_session_min[int(obs_s)]
                if obs_t != o_ts:
                    all_open = False
                if obs_t != c_ts:
                    all_close = False
                open_offsets.add(obs_t - o_ts)
                close_offsets.add(c_ts - obs_t)

            def _in_xshg_lunch(ts_val: int) -> bool:
                if mkt_enum != MarketId.CN_A:
                    return False
                b_st, b_en = _get_xshg_lunch_break_bounds_ns()
                return bool(int(b_st[cal_v_ex]) < ts_val < int(b_en[cal_v_ex]))

            candidates: set[int] = set()
            if all_open:
                candidates.add(cal_open)
            if all_close:
                candidates.add(cal_close)
            if len(open_offsets) == 1:
                off_o = next(iter(open_offsets))
                cand_o = cal_open + off_o
                if cal_open <= cand_o <= cal_close and not _in_xshg_lunch(cand_o):
                    candidates.add(cand_o)
            if len(close_offsets) == 1:
                off_c = next(iter(close_offsets))
                cand_c = cal_close - off_c
                if cal_open <= cand_c <= cal_close and not _in_xshg_lunch(cand_c):
                    candidates.add(cand_c)

            if not ordinal_corroborated or len(candidates) != 1:
                # Ambiguous ordinal or multiple distinct consistent target times -> withhold cert!
                bound_v = cal_v
                authenticated = False
            else:
                unique_expected = next(iter(candidates))
                if cal_v != unique_expected:
                    raise ValueError(
                        f"FOLD CALENDAR PHASE MISMATCH for {key}: observed sessions uniquely "
                        f"determine target timestamp {unique_expected} for session {v_sess}, "
                        f"but calendar supplied {cal_v}"
                    )
                bound_v = cal_v
                authenticated = True
        else:
            bound_v = cal_v
            authenticated = False
        if not authenticated and require_cert_clocks:
            raise ValueError(
                f"UNAUTHENTICATED EXTERNAL VALIDATION BOUNDARY for {key}: "
                f"fold_calendar session {v_sess} lacks unique corroborated ordinal/phase evidence"
            )
    else:
        # Exact val_start_session absent AND not supplied by a bound fold_calendar (even if later
        # sessions > val_start_session are present!). Cannot certify!
        authenticated = False
        if require_cert_clocks:
            raise ValueError(
                f"UNAUTHENTICATED EXTERNAL VALIDATION BOUNDARY for {key}: "
                f"require_cert_clocks=True requires observed exact val_start_session={v_sess} "
                "or an independently bound fold_calendar containing it"
            )
        pre_mask = sess_p < v_sess
        if not bool(np.any(pre_mask)):
            raise ValueError(
                f"Insufficient pre-validation sessions (0) prior to val_start_session={v_sess}"
            )
        last_pre = int(np.max(dec_p[pre_mask]))
        first_later = obs_session_min[s_next] if s_next is not None else None
        if caller_v is None:
            bound_v = last_pre + 1
        else:
            if caller_v <= last_pre:
                raise ValueError(
                    f"VALIDATION CLOCK MISMATCH for {key}: external val_start_ts_ns="
                    f"{caller_v} <= latest pre-validation decision_ts_ns={last_pre}"
                )
            if first_later is not None and caller_v >= first_later:
                raise ValueError(
                    f"VALIDATION CLOCK MISMATCH for {key}: external val_start_ts_ns="
                    f"{caller_v} >= later observed session {s_next} decision_ts_ns={first_later}"
                )
            bound_v = caller_v

    if authenticated:
        if caller_v is not None and caller_v > bound_v:
            raise ValueError(
                f"VALIDATION CLOCK MISMATCH for {key}: claimed val_start_ts_ns={caller_v} "
                f"> authenticated validation clock {bound_v} for session {v_sess}"
            )
        eff_v = bound_v if caller_v is None else caller_v
    else:
        eff_v = bound_v

    if not _is_valid_non_sentinel_ts_scalar(eff_v):
        if require_cert_clocks:
            raise ValueError(
                f"INCOMPLETE BOUNDARY CLOCK for {key}: validation boundary timestamp {eff_v} "
                "is a forbidden sentinel"
            )
        authenticated = False

    pre_rows = sess_p < v_sess
    order_clock_p = origin_p if origin_p is not None else dec_p
    if bool(np.any(pre_rows)) and int(np.max(order_clock_p[pre_rows])) >= eff_v:
        raise ValueError(
            f"SESSION/CLOCK ORDER VIOLATION for {key}: a pre-validation row has "
            f"clock={int(np.max(order_clock_p[pre_rows]))} >= validation clock {eff_v}"
        )
    if caller_cut is not None and caller_cut >= eff_v:
        raise ValueError(
            f"TRAIN CUTOFF VIOLATION for {key}: train_cutoff_ts_ns={caller_cut} >= "
            f"validation clock {eff_v}"
        )
    eff_cut = (
        (eff_v - 1)
        if (caller_cut is None and has_pub and _is_valid_non_sentinel_ts_scalar(eff_v))
        else caller_cut
    )

    # Verify actual exchange-session gap between max retained session and val_start_session!
    if ex_ok and val_ex_ord is not None and pre_sessions.size > total_gap:
        max_ret_sess = int(pre_sessions[pre_sessions.size - total_gap - 1])
        ex_gap = int(val_ex_ord) - int(sess_to_ex[max_ret_sess]) - 1
        if ex_gap < total_gap:
            ex_ok = False
            ex_reason = f"EXCHANGE_SESSION_GAP_BELOW_REQUIRED ({ex_gap} < {total_gap})"
            if require_cert_clocks:
                raise ValueError(f"EXCHANGE SESSION BINDING VIOLATION for {key}: {ex_reason}")

    return _PartitionFoldBoundary(
        eff_val_ts=eff_v,
        eff_train_cut=eff_cut,
        boundary_authenticated=authenticated,
        exchange_sessions_verified=ex_ok,
        exchange_session_reason=ex_reason,
        sess_to_ex_ord=sess_to_ex,
    )


class FM8PartitionedScalerBank:
    """Fits & applies independent ``PurgedScalerV15`` transforms per ``(market, instrument)``.

    Guarantees:
    - Literal ``0.000e+00`` cross-market and cross-instrument contamination.
    - Fail-closed rejection of active ``NaN``/``±Inf`` at the bank boundary (never silently
      converting active ``NaN`` to ``0.0``!).
    - Exact dyadic power-of-2 prescaling for extreme magnitudes (``|x| > 1e140``, incl.
      ``float64.max``) so median/IQR/variance inside Tier A never overflows to ``Inf``/``NaN``
      while leaving normal inputs (``prescale == 1.0``) bit-identical to standalone Tier A!
    """

    def __init__(
        self,
        *,
        max_horizon_sessions: int = 5,
        purge_gap_sessions: int = 5,
        embargo_sessions: int = 5,
        require_cert_clocks: bool = False,
        scale_min: float = 0.05,
        clip_limit: float = 8.0,
        min_active_samples: int = 32,
    ) -> None:
        self.max_horizon_sessions = int(max_horizon_sessions)
        self.purge_gap_sessions = int(purge_gap_sessions)
        self.embargo_sessions = int(embargo_sessions)
        self.require_cert_clocks = bool(require_cert_clocks)
        self.scale_min = float(scale_min)
        self.clip_limit = float(clip_limit)
        self.min_active_samples = int(min_active_samples)
        self._scalers: dict[tuple[MarketId, InstrumentType], PurgedScalerV15] = {}
        self._prescales: dict[tuple[MarketId, InstrumentType], np.ndarray] = {}
        self._as_of: dict[tuple[MarketId, InstrumentType], int] = {}
        self._n_features: int = 0

    @property
    def is_fitted(self) -> bool:
        return len(self._scalers) > 0

    @property
    def n_features(self) -> int:
        return self._n_features

    def partition_keys(self) -> tuple[tuple[MarketId, InstrumentType], ...]:
        return tuple(sorted(self._scalers.keys(), key=lambda k: (int(k[0]), int(k[1]))))

    def get_scaler(
        self, market_id: MarketId | int, instrument_type: InstrumentType | int
    ) -> PurgedScalerV15:
        key = (coerce_market_id(market_id), coerce_instrument_type(instrument_type))
        if key not in self._scalers:
            raise KeyError(f"No fitted PurgedScalerV15 for FM-8 partition {key}")
        return self._scalers[key]

    def certification_receipts(
        self,
    ) -> dict[tuple[MarketId, InstrumentType], ScalerCertificationReceipt]:
        out: dict[tuple[MarketId, InstrumentType], ScalerCertificationReceipt] = {}
        for key, sc in self._scalers.items():
            if sc.cert_receipt_ is not None:
                out[key] = sc.cert_receipt_
        return out

    @staticmethod
    def _resolve_partition_int(
        spec: int | Mapping[Any, int | None] | None,
        key: tuple[MarketId, InstrumentType],
        name: str,
    ) -> int | None:
        if spec is None:
            return None
        if isinstance(spec, Mapping):
            if key in spec:
                val = spec[key]
            elif key[0] in spec:
                val = spec[key[0]]
            elif int(key[0]) in spec:
                val = spec[int(key[0])]
            else:
                raise KeyError(f"Missing {name} entry for FM-8 partition {key}")
            if val is None:
                return None
            if isinstance(val, (bool, Enum)) or not isinstance(val, (int, np.integer)):
                raise TypeError(f"{name} entry must be exact int or None, got {type(val).__name__}")
            return int(val)
        if isinstance(spec, (bool, Enum)) or not isinstance(spec, (int, np.integer)):
            raise TypeError(f"{name} must be exact int or Mapping, got {type(spec).__name__}")
        return int(spec)

    @staticmethod
    def _resolve_presence_matrix(
        presence_i8: np.ndarray | None, n_rows: int, n_feat: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(active_row [N], cell_presence_i8 [N, F])`` in ``{-1, 0, +1}``."""
        if presence_i8 is None:
            cell_p = np.ones((n_rows, n_feat), dtype=np.int8)
            return np.ones(n_rows, dtype=np.bool_), cell_p
        pres_i8 = as_checked_tristate_i8(presence_i8, "presence_i8")
        if pres_i8.ndim == 1:
            if pres_i8.shape != (n_rows,):
                raise ValueError(f"presence_i8 length {pres_i8.shape[0]} != {n_rows}")
            cell_p = np.broadcast_to(pres_i8[:, None], (n_rows, n_feat)).copy()
            return (pres_i8 >= 0), cell_p
        if pres_i8.ndim == 2 and pres_i8.shape == (n_rows, n_feat):
            return np.any(pres_i8 >= 0, axis=1), pres_i8.copy()
        raise ValueError(
            f"presence_i8 shape {pres_i8.shape} incompatible with [N={n_rows}] or "
            f"[N={n_rows}, F={n_feat}]"
        )

    @staticmethod
    def _compute_dyadic_prescale(x_part: np.ndarray, active_cells: np.ndarray) -> np.ndarray:
        """Compute exact power-of-2 channel prescales preventing float64 overflow in median/var."""
        n_feat = x_part.shape[1]
        prescale = np.ones(n_feat, dtype=np.float64)
        for c in range(n_feat):
            act_c = active_cells[:, c]
            if not bool(np.any(act_c)):
                continue
            max_abs = float(np.max(np.abs(x_part[act_c, c])))
            if max_abs > _DYADIC_PRESCALE_TRIGGER:
                # Exact dyadic 2^k scaling -> zero mantissa rounding error; brings max to ~2^100.
                exp_shift = int(math.floor(math.log2(max_abs))) - 100
                prescale[c] = math.ldexp(1.0, max(exp_shift, 0))
        return prescale

    def as_of_min_decision_ts_ns(
        self, market_id: MarketId | int, instrument_type: InstrumentType | int
    ) -> int | None:
        """Earliest permissible inference ``decision_ts_ns`` for a fitted partition scaler."""
        key = (coerce_market_id(market_id), coerce_instrument_type(instrument_type))
        if key not in self._scalers:
            raise KeyError(f"No fitted PurgedScalerV15 for FM-8 partition {key}")
        return self._as_of.get(key)

    def fit(
        self,
        features: np.ndarray,
        session_ids: np.ndarray,
        market_ids: np.ndarray,
        instrument_types: np.ndarray,
        *,
        val_start_session: int | Mapping[Any, int],
        presence_i8: np.ndarray | None = None,
        decision_ts_ns: np.ndarray | None = None,
        origin_session_ts_ns: np.ndarray | None = None,
        matured_at_ts_ns: np.ndarray | None = None,
        val_start_ts_ns: int | Mapping[Any, int | None] | None = None,
        public_avail_ts_ns: np.ndarray | None = None,
        train_cutoff_ts_ns: int | Mapping[Any, int | None] | None = None,
        as_of_min_decision_ts_ns: int | Mapping[Any, int | None] | None = None,
        fold_calendar: Mapping[Any, Any] | None = None,
        row_eligibility_mask: np.ndarray | None = None,
        incomplete_clock_mask: np.ndarray | None = None,
        crypto_midnight_event: Literal["open", "close"] = "open",
        allow_pre_1926: bool = False,
    ) -> FM8PartitionedScalerBank:
        """Fit an isolated ``PurgedScalerV15`` independently for every active FM-8 partition.

        Closes P0-B1-6, New P0-B1-2, P0-B1-New, and P1-B1-Add2 across BOTH tape and standalone
        bank entry points:
        - Authenticates fold boundaries via ``validate_partition_fold_boundaries`` (exact
          ``val_start_session`` observation OR independently bound ``fold_calendar`` overlapping
          observed sessions, honored even when later rows exist).
        - Binds session IDs used for certification to distinct, strictly ordered exchange sessions
          (XNYS/XSHG/UTC-day) using ``origin_session_ts_ns`` when decisions arrive late.
        - Admits ONLY valid non-sentinel retained clocks (``!= INT64_MIN``, ``!= PADDING_TS_NS``,
          canonical UTC bounds; ``0 ns = 1970-01-01T00:00:00Z`` valid) as causal
          ``as_of_min_decision_ts_ns`` floor evidence.
        """
        if not isinstance(allow_pre_1926, bool):
            raise TypeError(
                f"allow_pre_1926 must be strict bool, got {type(allow_pre_1926).__name__}"
            )
        arr = np.asarray(features, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"Expected non-empty 2D features [N, F], got {arr.shape}")
        n_rows, n_feat = arr.shape
        sess = as_checked_int64_1d(session_ids, "session_ids", expected_len=n_rows)
        mkt = as_checked_int64_1d(
            market_ids, "market_ids", expected_len=n_rows, expected_enum_cls=MarketId
        )
        inst = as_checked_int64_1d(
            instrument_types,
            "instrument_types",
            expected_len=n_rows,
            expected_enum_cls=InstrumentType,
        )
        active_row, cell_pres = self._resolve_presence_matrix(presence_i8, n_rows, n_feat)
        active_cells = cell_pres >= 0
        if row_eligibility_mask is None:
            elig_row = active_row
        else:
            rm = _as_checked_bool_mask_1d(row_eligibility_mask, "row_eligibility_mask", n_rows)
            elig_row = rm | active_row
        incomp_arr: np.ndarray | None = None
        if incomplete_clock_mask is not None:
            incomp_arr = _as_checked_bool_mask_1d(
                incomplete_clock_mask, "incomplete_clock_mask", n_rows
            )

        # P1-B1-4: Reject ±Inf anywhere AND reject NaN on active cells BEFORE calling Tier A!
        if bool(np.any(np.isinf(arr))):
            raise ValueError("NON-FINITE ±Inf feature rejected at FM8PartitionedScalerBank.fit()")
        if bool(np.any(active_cells)) and bool(np.any(~np.isfinite(arr[active_cells]))):
            raise ValueError("NON-FINITE active feature rejected at FM8PartitionedScalerBank.fit()")

        partitions = build_fm8_cross_sectional_partitions(mkt, inst, valid_mask=elig_row)
        if not partitions:
            raise ValueError("Zero active rows available to fit FM8PartitionedScalerBank")

        dec_arr = (
            as_checked_int64_1d(
                decision_ts_ns,
                "decision_ts_ns",
                expected_len=n_rows,
                min_val=EARLIEST_VALID_TS_NS,
                max_val=MAX_VALID_TS_NS - 1,
            )
            if decision_ts_ns is not None
            else None
        )
        orig_arr = (
            as_checked_int64_1d(
                origin_session_ts_ns,
                "origin_session_ts_ns",
                expected_len=n_rows,
                min_val=EARLIEST_VALID_TS_NS,
                max_val=MAX_VALID_TS_NS - 1,
            )
            if origin_session_ts_ns is not None
            else None
        )
        if orig_arr is not None and dec_arr is not None:
            if bool(np.any(orig_arr[elig_row] > dec_arr[elig_row])):
                raise ValueError(
                    "ORIGIN SESSION CLOCK VIOLATION: origin_session_ts_ns > decision_ts_ns"
                )
        mat_arr = (
            as_checked_int64_1d(
                matured_at_ts_ns,
                "matured_at_ts_ns",
                expected_len=n_rows,
                min_val=EARLIEST_VALID_TS_NS,
                max_val=MAX_VALID_TS_NS - 1,
            )
            if matured_at_ts_ns is not None
            else None
        )
        pub_min_val = EARLIEST_PRE_1926_TS_NS if allow_pre_1926 else EARLIEST_VALID_TS_NS
        pub_arr = (
            as_checked_int64_1d(
                public_avail_ts_ns,
                "public_avail_ts_ns",
                expected_len=n_rows,
                min_val=pub_min_val,
                max_val=MAX_VALID_TS_NS - 1,
            )
            if public_avail_ts_ns is not None
            else None
        )

        # P0-B1-New-4 (Pass 5A): shared per-row causal clock ordering across tape AND bank!
        if pub_arr is not None and dec_arr is not None:
            if bool(np.any(pub_arr[elig_row] > dec_arr[elig_row])):
                raise ValueError(
                    "CAUSAL LOOKAHEAD VIOLATION in FM8PartitionedScalerBank.fit(): "
                    "public_avail_ts_ns > decision_ts_ns"
                )
        if mat_arr is not None and dec_arr is not None:
            if bool(np.any(mat_arr[elig_row] < dec_arr[elig_row])):
                raise ValueError(
                    "LABEL MATURITY VIOLATION in FM8PartitionedScalerBank.fit(): "
                    "matured_at_ts_ns < decision_ts_ns"
                )
        if pub_arr is not None and mat_arr is not None:
            both_valid = (
                elig_row
                & _valid_non_sentinel_ts_mask(pub_arr, allow_pre_1926=allow_pre_1926)
                & _valid_non_sentinel_ts_mask(mat_arr)
            )
            if bool(np.any(both_valid)) and bool(np.any(mat_arr[both_valid] < pub_arr[both_valid])):
                raise ValueError(
                    "CAUSAL CLOCK VIOLATION in FM8PartitionedScalerBank.fit(): "
                    "matured_at_ts_ns < public_avail_ts_ns"
                )

        new_scalers: dict[tuple[MarketId, InstrumentType], PurgedScalerV15] = {}
        new_prescales: dict[tuple[MarketId, InstrumentType], np.ndarray] = {}
        new_as_of: dict[tuple[MarketId, InstrumentType], int] = {}
        total_gap = self.purge_gap_sessions + self.embargo_sessions
        for key, idxs in partitions.items():
            mkt_enum, _inst_enum = key
            v_sess = self._resolve_partition_int(val_start_session, key, "val_start_session")
            if v_sess is None:
                raise RuntimeError(f"val_start_session resolved to None for partition {key!r}")
            caller_v = self._resolve_partition_int(val_start_ts_ns, key, "val_start_ts_ns")
            caller_cut = self._resolve_partition_int(train_cutoff_ts_ns, key, "train_cutoff_ts_ns")
            a_ts = self._resolve_partition_int(
                as_of_min_decision_ts_ns, key, "as_of_min_decision_ts_ns"
            )
            part_cal = _resolve_partition_fold_calendar_map(fold_calendar, key)

            x_p = arr[idxs]
            pres_p = cell_pres[idxs]
            sess_p = sess[idxs]
            dec_p = None if dec_arr is None else dec_arr[idxs]
            orig_p = None if orig_arr is None else orig_arr[idxs]

            boundary = validate_partition_fold_boundaries(
                key=key,
                sess_p=sess_p,
                dec_p=dec_p,
                origin_p=orig_p,
                v_sess=v_sess,
                total_gap=total_gap,
                caller_v=caller_v,
                caller_cut=caller_cut,
                has_pub=pub_arr is not None,
                part_cal=part_cal,
                require_cert_clocks=self.require_cert_clocks,
                crypto_midnight_event=crypto_midnight_event,
            )
            eff_v = boundary.eff_val_ts
            t_ts = boundary.eff_train_cut
            cert_v_ts = eff_v if (mat_arr is not None and boundary.boundary_authenticated) else None
            ext_mat_cut = (
                eff_v if (mat_arr is not None and not boundary.boundary_authenticated) else None
            )

            # For unauthenticated external folds (cert_v_ts=None, ext_mat_cut set), mask immature
            # rows out of the uncertified scaler while preserving PurgedScalerV15's ineligible
            # receipt (both maturity_clock_verified=False and eligible_for_v15_cert=False!).
            eff_pres_p = pres_p
            if mat_arr is not None and cert_v_ts is None and ext_mat_cut is not None:
                eff_pres_p = np.where((mat_arr[idxs] < ext_mat_cut)[:, None], pres_p, np.int8(-1))
            if dec_p is not None and eff_v is not None:
                eff_pres_p = np.where((dec_p < eff_v)[:, None], eff_pres_p, np.int8(-1))

            # Compute dyadic prescale STRICTLY on retained pre-purge/pre-embargo training rows!
            pre_val_sessions = np.sort(np.unique(sess_p[sess_p < v_sess]))
            if pre_val_sessions.size > total_gap:
                retained_sessions = pre_val_sessions[: pre_val_sessions.size - total_gap]
                retained_mask = np.isin(sess_p, retained_sessions)
                if mat_arr is not None and cert_v_ts is not None:
                    retained_mask = retained_mask & (mat_arr[idxs] < cert_v_ts)
                if pub_arr is not None and t_ts is not None:
                    retained_mask = retained_mask & (pub_arr[idxs] <= t_ts)
                if bool(np.any(retained_mask)):
                    prescale = self._compute_dyadic_prescale(
                        x_p[retained_mask], eff_pres_p[retained_mask] >= 0
                    )
                else:
                    prescale = np.ones(n_feat, dtype=np.float64)
            else:
                prescale = np.ones(n_feat, dtype=np.float64)
            x_p_scaled = np.where(eff_pres_p >= 0, x_p / prescale[None, :], 0.0)

            scaler = PurgedScalerV15(
                market_id=int(mkt_enum),
                max_horizon_sessions=self.max_horizon_sessions,
                purge_gap_sessions=self.purge_gap_sessions,
                embargo_sessions=self.embargo_sessions,
                require_cert_clocks=self.require_cert_clocks,
                strict_single_market=True,
                scale_min=self.scale_min,
                clip_limit=self.clip_limit,
                min_active_samples=self.min_active_samples,
            )
            scaler.fit(
                x_p_scaled,
                sess_p,
                val_start_session=v_sess,
                market_ids=mkt[idxs],
                presence_i8=eff_pres_p,
                matured_at_ts_ns=None if cert_v_ts is None else mat_arr[idxs],
                val_start_ts_ns=cert_v_ts,
                public_available_ts_ns=None if (pub_arr is None or t_ts is None) else pub_arr[idxs],
                train_cutoff_ts_ns=t_ts,
                allow_pre_1926=allow_pre_1926,
            )
            if (
                scaler.center_ is None
                or scaler.scale_ is None
                or scaler.retained_train_sessions_ is None
            ):
                raise RuntimeError("scaler fitted attributes unexpectedly None")

            # P0-B1-New-2 (Pass 5A): atomically downgrade BOTH top-level scaler flag AND receipt!
            if not boundary.exchange_sessions_verified:
                reason_tag = boundary.exchange_session_reason or "EXCHANGE_SESSION_BINDING_FAILED"
                _downgrade_scaler_cert_ineligible(scaler, reason_tag)

            # P1-B1-4: re-evaluate robust thresholds in RAW units on every prescaled channel.
            row_keep = np.isin(sess_p, scaler.retained_train_sessions_)
            if mat_arr is not None and cert_v_ts is not None:
                row_keep = row_keep & (mat_arr[idxs] < cert_v_ts)
            if pub_arr is not None and t_ts is not None:
                row_keep = row_keep & (pub_arr[idxs] <= t_ts)
            apply_consistent_robust_stats_to_prescaled_scaler(
                scaler,
                x_p_scaled,
                eff_pres_p,
                row_keep,
                prescale,
                min_active_samples=self.min_active_samples,
                scale_min=self.scale_min,
            )

            # Verify fitted stats are strictly finite & positive before publishing!
            if (
                not bool(np.all(np.isfinite(scaler.center_)))
                or not bool(np.all(np.isfinite(scaler.scale_)))
                or bool(np.any(scaler.scale_ <= 0.0))
            ):
                raise ValueError(
                    f"FM8PartitionedScalerBank produced non-finite or non-positive stats for {key}"
                )

            # New P0-B1-2, P0-2, P0-4, & P0-B1-New-3 (Pass 6A):
            # 1) Include EVERY valid retained timestamp in info_maxima AND mark incomplete if ANY
            #    contributing retained row carries a sentinel in ANY supplied clock OR any
            #    supervised horizon slot (incomplete_clock_mask)!
            # 2) Reject incomplete clocks strictly; else clear eligibility & floor.
            # 3) Enforce required embargo gap floor; fail strict / clear floor+cert if calendar
            #    coverage is exhausted (never silently discarding the embargo requirement!).
            eff_retained = row_keep & np.any(eff_pres_p >= 0, axis=1)
            clock_rows = eff_retained if bool(np.any(eff_retained)) else row_keep
            info_maxima: list[int] = []
            has_incomplete_clock = (
                eff_v is not None and not _is_valid_non_sentinel_ts_scalar(eff_v)
            ) or (t_ts is not None and not _is_valid_non_sentinel_ts_scalar(t_ts))
            has_incomplete_maturity = False
            if bool(np.any(clock_rows)):
                if incomp_arr is not None and bool(np.any(incomp_arr[idxs][clock_rows])):
                    has_incomplete_clock = True
                    has_incomplete_maturity = True
                for clk_name, clk_slice in (
                    ("dec", None if dec_p is None else dec_p[clock_rows]),
                    ("orig", None if orig_p is None else orig_p[clock_rows]),
                    ("pub", None if pub_arr is None else pub_arr[idxs][clock_rows]),
                    ("mat", None if mat_arr is None else mat_arr[idxs][clock_rows]),
                ):
                    if clk_slice is None:
                        continue
                    vm_clk = _valid_non_sentinel_ts_mask(
                        clk_slice,
                        allow_pre_1926=(allow_pre_1926 and clk_name == "pub"),
                    )
                    if bool(np.any(vm_clk)):
                        info_maxima.append(int(np.max(clk_slice[vm_clk])))
                    if not bool(np.all(vm_clk)):
                        has_incomplete_clock = True
                        if clk_name == "mat":
                            has_incomplete_maturity = True

            if has_incomplete_clock:
                if self.require_cert_clocks:
                    raise ValueError(
                        f"INCOMPLETE CONTRIBUTING CLOCKS for {key}: require_cert_clocks=True "
                        "rejects sentinel/missing timestamps on any contributing retained row"
                    )
                _downgrade_scaler_cert_ineligible(scaler, "INCOMPLETE_CONTRIBUTING_CLOCKS")
                if has_incomplete_maturity and scaler.cert_receipt_ is not None:
                    scaler.cert_receipt_ = replace(
                        scaler.cert_receipt_, maturity_clock_verified=False
                    )
                if a_ts is not None:
                    raise ValueError(
                        f"CAUSAL AS-OF UNPROVEN for {key}: cannot attach "
                        f"as_of_min_decision_ts_ns={a_ts} with missing or sentinel retained "
                        "row clock evidence"
                    )
                eff_as_of: int | None = None
            elif not info_maxima:
                if a_ts is not None:
                    raise ValueError(
                        f"CAUSAL AS-OF UNPROVEN for {key}: cannot attach "
                        f"as_of_min_decision_ts_ns={a_ts} without valid retained row clock evidence"
                    )
                eff_as_of = None
            else:
                max_info = max(info_maxima)
                min_proven = max_info + 1
                if eff_v is not None and _is_valid_non_sentinel_ts_scalar(eff_v):
                    min_proven = max(min_proven, int(eff_v))
                if t_ts is not None and _is_valid_non_sentinel_ts_scalar(t_ts):
                    min_proven = max(min_proven, int(t_ts) + 1)
                # P0-4 & P0-B1-New-3: first verified session satisfying purge + embargo gap!
                gap_floor_failed = False
                sess_clk_ret = (
                    orig_p[clock_rows]
                    if orig_p is not None
                    else (dec_p[clock_rows] if dec_p is not None else None)
                )
                if sess_clk_ret is not None and sess_clk_ret.size > 0:
                    try:
                        ret_ex = resolve_exchange_session_ordinals(
                            mkt_enum, sess_clk_ret, crypto_midnight_event=crypto_midnight_event
                        )
                        min_infer_ex = int(np.max(ret_ex)) + total_gap + 1
                        min_gap_open_ts = _exchange_session_open_close_ns(
                            mkt_enum, min_infer_ex, crypto_midnight_event=crypto_midnight_event
                        )[0]
                        min_proven = max(min_proven, int(min_gap_open_ts))
                    except ValueError as exc:
                        if self.require_cert_clocks:
                            raise ValueError(
                                f"EXCHANGE CALENDAR COVERAGE EXHAUSTED for {key}: cannot verify "
                                f"required {total_gap}-session embargo opening ({exc})"
                            ) from exc
                        _downgrade_scaler_cert_ineligible(
                            scaler, "UNVERIFIED_EMBARGO_INFERENCE_FLOOR"
                        )
                        gap_floor_failed = True
                if gap_floor_failed:
                    if a_ts is not None:
                        raise ValueError(
                            f"CAUSAL AS-OF UNPROVEN for {key}: required {total_gap}-session "
                            "embargo opening lies outside verified calendar coverage"
                        )
                    eff_as_of = None
                elif a_ts is not None:
                    if not _is_valid_non_sentinel_ts_scalar(int(a_ts)):
                        raise ValueError(
                            f"CAUSAL AS-OF VIOLATION for {key}: invalid sentinel "
                            f"as_of_min_decision_ts_ns={int(a_ts)}"
                        )
                    if int(a_ts) < min_proven:
                        raise ValueError(
                            f"CAUSAL AS-OF VIOLATION for {key}: supplied "
                            f"as_of_min_decision_ts_ns={int(a_ts)} < minimum proven floor "
                            f"{min_proven} (latest retained information clock={max_info})"
                        )
                    eff_as_of = int(a_ts)
                else:
                    eff_as_of = int(min_proven)

            new_scalers[key] = scaler
            new_prescales[key] = prescale
            if eff_as_of is not None:
                new_as_of[key] = int(eff_as_of)

        self._scalers = new_scalers
        self._prescales = new_prescales
        self._as_of = new_as_of
        self._n_features = n_feat
        return self

    def transform(
        self,
        features: np.ndarray,
        market_ids: np.ndarray,
        instrument_types: np.ndarray,
        *,
        presence_i8: np.ndarray | None = None,
        decision_ts_ns: np.ndarray | None = None,
        allow_training_row_transform: bool = False,
        row_eligibility_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Transform each row exclusively with its own ``(market_id, instrument_type)`` scaler.

        New P0-B1-2 & P1-B1-Add2 (Pass 4A):
        - ``allow_training_row_transform`` MUST be a strict ``bool`` (never truthy string).
        - Query ``decision_ts_ns`` must lie inside canonical signed UTC bounds and never equal
          the ``0`` or ``INT64_MIN`` sentinel.
        - Partition lookup and causal ``as_of`` floor enforcement run on emitted row eligibility
          (``row_eligibility_mask | active_row``), while cell-level statistics/zeroing continue to
          use the exact 2D ``presence_i8`` mask.
        """
        if not isinstance(allow_training_row_transform, bool):
            raise TypeError(
                "allow_training_row_transform must be strict bool, got "
                f"{type(allow_training_row_transform).__name__}"
            )
        if not self.is_fitted:
            raise RuntimeError("FM8PartitionedScalerBank must be fitted before transform()")
        arr = np.asarray(features, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self._n_features:
            raise ValueError(f"Expected [N, {self._n_features}], got {arr.shape}")
        n_rows = arr.shape[0]
        mkt = as_checked_int64_1d(
            market_ids, "market_ids", expected_len=n_rows, expected_enum_cls=MarketId
        )
        inst = as_checked_int64_1d(
            instrument_types,
            "instrument_types",
            expected_len=n_rows,
            expected_enum_cls=InstrumentType,
        )
        dec = (
            None
            if decision_ts_ns is None
            else as_checked_int64_1d(
                decision_ts_ns,
                "decision_ts_ns",
                expected_len=n_rows,
                min_val=EARLIEST_VALID_TS_NS,
                max_val=MAX_VALID_TS_NS - 1,
            )
        )
        if dec is not None and bool(np.any((dec == INT64_MIN) | (dec == PADDING_TS_NS))):
            raise ValueError(
                "decision_ts_ns contains forbidden sentinel timestamp (INT64_MIN or PADDING_TS_NS)"
            )
        active_row, cell_pres = self._resolve_presence_matrix(presence_i8, n_rows, self._n_features)
        active_cells = cell_pres >= 0
        if row_eligibility_mask is None:
            elig_row = active_row
        else:
            rm = _as_checked_bool_mask_1d(row_eligibility_mask, "row_eligibility_mask", n_rows)
            elig_row = rm | active_row

        # P1-B1-4: Fail closed on active NaN/Inf at the bank boundary!
        if bool(np.any(np.isinf(arr))):
            raise ValueError(
                "NON-FINITE ±Inf feature rejected at FM8PartitionedScalerBank.transform()"
            )
        if bool(np.any(active_cells)) and bool(np.any(~np.isfinite(arr[active_cells]))):
            raise ValueError(
                "NON-FINITE active feature rejected at FM8PartitionedScalerBank.transform()"
            )

        partitions = build_fm8_cross_sectional_partitions(mkt, inst, valid_mask=elig_row)
        out = np.zeros_like(arr, dtype=np.float64)
        for key, idxs in partitions.items():
            if key not in self._scalers:
                raise KeyError(
                    f"FM-8 UNSEEN PARTITION: cannot transform {key} without a partition-local "
                    "fitted PurgedScalerV15"
                )
            if not allow_training_row_transform:
                as_of = self._as_of.get(key)
                if as_of is None:
                    raise ValueError(
                        f"CAUSAL AS-OF UNKNOWN for {key}: scaler was fitted without a proven "
                        "as_of_min_decision_ts_ns floor; pass allow_training_row_transform=True "
                        "only for explicit in-sample training transforms"
                    )
                if dec is None:
                    raise ValueError(
                        f"CAUSAL AS-OF REQUIRED for {key}: inference requires decision_ts_ns >= "
                        f"as_of_min_decision_ts_ns={as_of}; pass allow_training_row_transform=True "
                        "only for explicit in-sample training transforms"
                    )
                too_early = dec[idxs] < as_of
                if bool(np.any(too_early)):
                    raise ValueError(
                        f"CAUSAL AS-OF VIOLATION for {key}: decision_ts_ns="
                        f"{int(np.min(dec[idxs][too_early]))} < scaler "
                        f"as_of_min_decision_ts_ns={as_of} (scaler statistics are from a "
                        "later fold; pass allow_training_row_transform=True only for "
                        "in-sample training rows)"
                    )
            pres_p = cell_pres[idxs]
            prescale = self._prescales[key]
            x_p = np.where(pres_p >= 0, arr[idxs] / prescale[None, :], 0.0)
            z_p = self._scalers[key].transform(x_p, presence_i8=pres_p)
            if not bool(np.all(np.isfinite(z_p))):
                raise ValueError(f"Non-finite output from FM8PartitionedScalerBank for {key}")
            out[idxs] = z_p
        return out


# ---------------------------------------------------------------------------
# Exact XNYS / XSHG Exchange Schedule & Strict UTC Cross-Market Context Bridge
# ---------------------------------------------------------------------------

_XNYS_FIRST_DATE = dt.date(1926, 1, 4)
_XNYS_LAST_DATE = dt.date(2027, 12, 31)
_XSHG_FIRST_DATE = dt.date(1990, 12, 19)
_XSHG_LAST_DATE = dt.date(2026, 12, 31)
_TZ_NY = ZoneInfo("America/New_York")
_UTC_EPOCH_DT = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
_XNYS_HIST_1500_CUTOFF = dt.date(1952, 9, 29)  # < 1952-09-29: 10:00-15:00 ET
_XNYS_HIST_1530_CUTOFF = dt.date(1974, 10, 1)  # 1952-09-29..1974-09-30: 10:00-15:30 ET
_XNYS_HIST_0930_OPEN_START = dt.date(1985, 9, 30)  # 1974-10-01..1985-09-29: 10:00-16:00 ET


def _ny_local_to_utc_ns(d: dt.date, hour: int, minute: int) -> int:
    """Convert an exact America/New_York local wall time to signed UTC nanoseconds."""
    dt_utc = dt.datetime(d.year, d.month, d.day, hour, minute, tzinfo=_TZ_NY).astimezone(dt.UTC)
    delta = dt_utc - _UTC_EPOCH_DT
    return (delta.days * 86_400 + delta.seconds) * 1_000_000_000


def _xnys_historical_regular_bounds_ns(d: dt.date, open_ns: int, close_ns: int) -> tuple[int, int]:
    """Tighten pre-1985 XNYS schedule bounds to exact historical NYSE regular hours (P0-3).

    - ``< 1952-09-29``: ``10:00 ET - 15:00 ET``
    - ``1952-09-29 .. 1974-09-30``: ``10:00 ET - 15:30 ET``
    - ``1974-10-01 .. 1985-09-29``: ``10:00 ET - 16:00 ET``
    - ``>= 1985-09-30``: ``exchange_calendars`` exact ``09:30 ET - 16:00 ET`` (incl. early closes)

    Uses ``max`` on open and ``min`` on close so any special late open or special early close
    recorded by ``exchange_calendars`` is strictly preserved.
    """
    if d >= _XNYS_HIST_0930_OPEN_START:
        return open_ns, close_ns
    eff_open = max(open_ns, _ny_local_to_utc_ns(d, 10, 0))
    if d < _XNYS_HIST_1500_CUTOFF:
        eff_close = min(close_ns, _ny_local_to_utc_ns(d, 15, 0))
    elif d < _XNYS_HIST_1530_CUTOFF:
        eff_close = min(close_ns, _ny_local_to_utc_ns(d, 15, 30))
    else:
        eff_close = min(close_ns, _ny_local_to_utc_ns(d, 16, 0))
    return eff_open, eff_close


@functools.lru_cache(maxsize=2)
def _get_xnys_calendar() -> Any:
    # exchange_calendars XNYS first session is 1926-01-04 (includes historical special closures
    # such as JFK mourning 1963-11-25, MLK 1968-04-09, lunar landing 1969-07-21).
    return xcals.get_calendar("XNYS", start="1926-01-04", end="2027-12-31")


@functools.lru_cache(maxsize=1)
def _get_xnys_pre1970_regular_holidays() -> frozenset[dt.date]:
    """Exact pre-1970 XNYS regular holidays from exchange_calendars' own XNYS rule set.

    Works around pandas' CustomBusinessDay clipping AbstractHolidayCalendar.holidays() at
    1970-01-01 inside exchange_calendars (recovering all 470 pre-1970 regular NYSE holidays
    such as Thanksgiving 1969-11-27 and Christmas 1969-12-25 directly from XNYS rules!).
    """
    cal = _get_xnys_calendar()
    return frozenset(
        ts.date() for ts in cal.regular_holidays.holidays(start="1926-01-04", end="1969-12-31")
    )


@functools.lru_cache(maxsize=2)
def _get_xshg_calendar() -> Any:
    return xcals.get_calendar("XSHG", start="1990-12-19", end="2026-12-31")


@functools.lru_cache(maxsize=2)
def _get_xshg_lunch_break_bounds_ns() -> tuple[np.ndarray, np.ndarray]:
    """Return sorted ``(break_starts_ns, break_ends_ns)`` for all verified XSHG sessions (P0-3)."""
    sched = _get_xshg_calendar().schedule
    b_starts = (
        sched["break_start"]
        .dt.tz_convert("UTC")
        .dt.tz_localize(None)
        .to_numpy()
        .astype("datetime64[ns]")
        .astype(np.int64)
    )
    b_ends = (
        sched["break_end"]
        .dt.tz_convert("UTC")
        .dt.tz_localize(None)
        .to_numpy()
        .astype("datetime64[ns]")
        .astype(np.int64)
    )
    return b_starts, b_ends


@functools.lru_cache(maxsize=4)
def _get_exchange_session_bounds_ns(mkt: MarketId) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted contiguous ``(opens_ns, closes_ns)`` for all verified open sessions."""
    if mkt == MarketId.US_EQ:
        cal = _get_xnys_calendar()
        pre70_hols = _get_xnys_pre1970_regular_holidays()
        sched = cal.schedule
        dates = sched.index.date
        keep = np.fromiter(
            ((d.year >= 1970) or (d not in pre70_hols) for d in dates),
            dtype=np.bool_,
            count=len(dates),
        )
        opens = (
            sched["open"]
            .dt.tz_convert("UTC")
            .dt.tz_localize(None)
            .to_numpy()[keep]
            .astype("datetime64[ns]")
            .astype(np.int64)
        )
        closes = (
            sched["close"]
            .dt.tz_convert("UTC")
            .dt.tz_localize(None)
            .to_numpy()[keep]
            .astype("datetime64[ns]")
            .astype(np.int64)
        )
        kept_dates = dates[keep]
        for idx, d in enumerate(kept_dates):
            if d >= _XNYS_HIST_0930_OPEN_START:
                break
            o_ns, c_ns = _xnys_historical_regular_bounds_ns(d, int(opens[idx]), int(closes[idx]))
            opens[idx] = o_ns
            closes[idx] = c_ns
        return opens, closes
    if mkt == MarketId.CN_A:
        sched = _get_xshg_calendar().schedule
        opens = (
            sched["open"]
            .dt.tz_convert("UTC")
            .dt.tz_localize(None)
            .to_numpy()
            .astype("datetime64[ns]")
            .astype(np.int64)
        )
        closes = (
            sched["close"]
            .dt.tz_convert("UTC")
            .dt.tz_localize(None)
            .to_numpy()
            .astype("datetime64[ns]")
            .astype(np.int64)
        )
        return opens, closes
    raise ValueError(f"_get_exchange_session_bounds_ns only applies to XNYS/XSHG, got {mkt}")


def _exchange_session_open_close_ns(
    market_id: MarketId | int,
    ex_ord: int,
    *,
    crypto_midnight_event: Literal["open", "close"] = "open",
) -> tuple[int, int]:
    """Return verified ``(open_ts_ns, close_ts_ns)`` for exchange session ordinal ``ex_ord``."""
    mkt = coerce_market_id(market_id)
    if crypto_midnight_event not in ("open", "close"):
        raise ValueError(
            f"crypto_midnight_event must be 'open' or 'close', got {crypto_midnight_event!r}"
        )
    idx = int(ex_ord)
    if mkt == MarketId.CRYPTO_24X7:
        if crypto_midnight_event == "open":
            # Ordinal d covers UTC civil day [d * NS_PER_DAY, (d + 1) * NS_PER_DAY - 1],
            # matching session_open_ts_ns(CRYPTO_24X7, d) == d * NS_PER_DAY (P0-5).
            open_ns = idx * NS_PER_DAY
            close_ns = (idx + 1) * NS_PER_DAY - 1
        else:
            # Explicit close convention: (d * NS_PER_DAY, (d + 1) * NS_PER_DAY],
            # matching session_close_ts_ns(CRYPTO_24X7, d) == (d + 1) * NS_PER_DAY.
            open_ns = idx * NS_PER_DAY + 1
            close_ns = (idx + 1) * NS_PER_DAY
        if open_ns < CRYPTO_START_TS_NS or close_ns >= MAX_VALID_TS_NS:
            raise ValueError(f"EXCHANGE SESSION COVERAGE VIOLATION for CRYPTO_24X7 ordinal {idx}")
        return open_ns, close_ns
    opens, closes = _get_exchange_session_bounds_ns(mkt)
    if idx < 0 or idx >= int(opens.size):
        raise ValueError(
            f"EXCHANGE SESSION COVERAGE VIOLATION for {mkt.name}: ordinal {idx} outside "
            f"[0, {int(opens.size) - 1}]"
        )
    return int(opens[idx]), int(closes[idx])


def resolve_exchange_session_ordinals(
    market_id: MarketId | int,
    ts_ns: np.ndarray,
    *,
    crypto_midnight_event: Literal["open", "close"] = "open",
) -> np.ndarray:
    """Map UTC ns timestamps to exact verified exchange-session ordinals (P0-B1-New, P0-3, P0-5).

    - ``US_EQ`` / ``CN_A``: requires EVERY timestamp to fall strictly inside a verified open
      exchange session's ``[opens[k], closes[k]]`` bounds (including exact historical NYSE
      regular hours ``10:00-15:00 ET`` pre-1952-09-29, ``10:00-15:30 ET`` 1952-1974, and
      ``10:00-16:00 ET`` 1974-1985; rejecting weekends, holidays, and off-hours fail-closed!).
    - ``CRYPTO_24X7``: continuous 24/7 UTC day ordinal ``ts_ns // NS_PER_DAY`` when
      ``crypto_midnight_event="open"`` (default, matching ``00:00Z`` open timestamps), or
      ``(ts_ns - 1) // NS_PER_DAY`` when ``crypto_midnight_event="close"`` (matching ``00:00Z``
      end-of-day close timestamps).
    """
    mkt = coerce_market_id(market_id)
    if crypto_midnight_event not in ("open", "close"):
        raise ValueError(
            f"crypto_midnight_event must be 'open' or 'close', got {crypto_midnight_event!r}"
        )
    ts = as_checked_int64_1d(ts_ns, "ts_ns")
    if ts.size == 0:
        return np.empty(0, dtype=np.int64)
    inception = MARKET_INCEPTION_TS_NS[mkt]
    if bool(np.any(ts < inception)) or bool(np.any(ts >= MAX_VALID_TS_NS)):
        raise ValueError(
            f"EXCHANGE SESSION COVERAGE VIOLATION for {mkt.name}: timestamps outside "
            f"[{inception}, {MAX_VALID_TS_NS})"
        )
    if mkt == MarketId.CRYPTO_24X7:
        if crypto_midnight_event == "close":
            if bool(np.any(ts <= inception)):
                raise ValueError(
                    f"EXCHANGE SESSION COVERAGE VIOLATION for {mkt.name}: close timestamp "
                    f"<= inception {inception} maps before first verified UTC day"
                )
            return ((ts - 1) // NS_PER_DAY).astype(np.int64, copy=False)
        return (ts // NS_PER_DAY).astype(np.int64, copy=False)
    opens, closes = _get_exchange_session_bounds_ns(mkt)
    if bool(np.any(ts > int(closes[-1]))):
        raise ValueError(
            f"EXCHANGE SESSION COVERAGE VIOLATION for {mkt.name}: timestamp "
            f"{int(np.max(ts))} exceeds verified calendar coverage {int(closes[-1])}"
        )
    idx = np.searchsorted(closes, ts, side="left").astype(np.int64, copy=False)
    # P0-B1-New-1 & P0-3: verify BOTH opening/closing bounds AND XSHG lunch closure!
    outside = ts < opens[idx]
    if bool(np.any(outside)):
        bad_i = int(np.flatnonzero(outside)[0])
        raise ValueError(
            f"EXCHANGE SESSION MEMBERSHIP VIOLATION for {mkt.name}: origin timestamp "
            f"{int(ts[bad_i])} falls outside verified open session [{int(opens[idx[bad_i]])}, "
            f"{int(closes[idx[bad_i]])}] (weekend/holiday/off-hours origin rejected fail-closed)"
        )
    if mkt == MarketId.CN_A:
        b_starts, b_ends = _get_xshg_lunch_break_bounds_ns()
        in_lunch = (ts > b_starts[idx]) & (ts < b_ends[idx])
        if bool(np.any(in_lunch)):
            bad_i = int(np.flatnonzero(in_lunch)[0])
            raise ValueError(
                f"EXCHANGE SESSION MEMBERSHIP VIOLATION for {mkt.name}: origin timestamp "
                f"{int(ts[bad_i])} falls inside closed XSHG lunch break "
                f"({int(b_starts[idx[bad_i]])}, {int(b_ends[idx[bad_i]])})"
            )
    return idx


def validate_partition_exchange_sessions(
    market_id: MarketId | int,
    session_ids: np.ndarray,
    session_clock_ts_ns: np.ndarray,
    *,
    require_strict: bool,
    crypto_midnight_event: Literal["open", "close"] = "open",
) -> tuple[bool, dict[int, int], str | None]:
    """Bind partition ``session_ids`` to distinct, strictly ordered exchange sessions (P0-B1-New).

    Checks in ONE vectorized O(N log N) pass that:
    1. All timestamps fall within verified exchange calendar coverage.
    2. Every distinct ``session_id`` maps to ONE single exchange session (cannot span two days).
    3. Consecutive sorted ``session_ids`` map to STRICTLY INCREASING exchange sessions (rejects
       60 intraday minutes on the same exchange day labeled ``session_id=0..59``!).

    Raises ``ValueError`` when ``require_strict=True``; otherwise returns
    ``(ok, session_to_ex_ord, reason)``.
    """
    mkt = coerce_market_id(market_id)
    try:
        ex_ords = resolve_exchange_session_ordinals(
            mkt, session_clock_ts_ns, crypto_midnight_event=crypto_midnight_event
        )
    except ValueError as exc:
        if require_strict:
            raise ValueError(f"EXCHANGE SESSION BINDING VIOLATION for {mkt.name}: {exc}") from exc
        return False, {}, f"EXCHANGE_SESSION_COVERAGE_ERROR:{exc}"

    uniq_s, min_ex, max_ex = _group_session_minmax(session_ids, ex_ords)
    multi_mask = min_ex != max_ex
    if bool(np.any(multi_mask)):
        bad_s = int(uniq_s[np.flatnonzero(multi_mask)[0]])
        msg = (
            f"session_id={bad_s} spans multiple {mkt.name} exchange sessions "
            f"({int(min_ex[np.flatnonzero(multi_mask)[0]])}.."
            f"{int(max_ex[np.flatnonzero(multi_mask)[0]])})"
        )
        if require_strict:
            raise ValueError(f"EXCHANGE SESSION BINDING VIOLATION for {mkt.name}: {msg}")
        return False, {}, "SESSION_SPANS_MULTIPLE_EXCHANGE_SESSIONS"

    if uniq_s.size > 1:
        non_inc = max_ex[:-1] >= min_ex[1:]
        if bool(np.any(non_inc)):
            idx0 = int(np.flatnonzero(non_inc)[0])
            msg = (
                f"distinct session_ids {int(uniq_s[idx0])} and {int(uniq_s[idx0 + 1])} "
                f"do not map to strictly increasing {mkt.name} exchange sessions "
                f"(ordinals {int(max_ex[idx0])} vs {int(min_ex[idx0 + 1])})"
            )
            if require_strict:
                raise ValueError(f"EXCHANGE SESSION BINDING VIOLATION for {mkt.name}: {msg}")
            return False, {}, "NON_DISTINCT_OR_UNORDERED_EXCHANGE_SESSIONS"

    return True, dict(zip(uniq_s.tolist(), min_ex.tolist(), strict=True)), None


def canonical_session_landmark_ts_ns(
    market_id: MarketId | int,
    session_date: dt.date | int,
    *,
    event: Literal["open", "close"] = "close",
) -> int:
    """Return exact exchange-schedule UTC ns timestamp for a verified market session open/close.

    P0-B1-7 & P0-3 (Pass 6A): sessions are taken EXCLUSIVELY from installed ``exchange_calendars``
    verified schedules — ``XNYS`` (``1926-01-04 .. 2027-12-31``, incl. pre-1970 regular NYSE
    holidays, historical special closures such as JFK mourning ``1963-11-25``, AND exact
    historical NYSE regular trading hours ``10:00-15:00 ET`` pre-1952-09-29, ``10:00-15:30 ET``
    ``1952-09-29..1974-09-30``, ``10:00-16:00 ET`` ``1974-10-01..1985-09-29``, and
    ``09:30-16:00 ET`` thereafter) and ``XSHG`` (``1990-12-19 .. 2026-12-31``). Dates outside
    verified coverage, weekends, and exchange closures are rejected FAIL-CLOSED (NO heuristic
    weekday arithmetic ever invents a session). Black Friday ``1992-11-27`` closes at
    ``14:00 ET = 19:00:00Z``.
    """
    mkt = coerce_market_id(market_id)
    if event not in ("open", "close"):
        raise ValueError(f"event must be 'open' or 'close', got {event!r}")
    if isinstance(session_date, dt.date) and not isinstance(session_date, dt.datetime):
        d = session_date
        day_int = (d - dt.date(1970, 1, 1)).days
    elif isinstance(session_date, (bool, Enum)) or not isinstance(session_date, (int, np.integer)):
        raise TypeError("session_date must be datetime.date or exact epoch day int")
    else:
        day_int = int(session_date)
        d = dt.date(1970, 1, 1) + dt.timedelta(days=day_int)

    if mkt == MarketId.CRYPTO_24X7:
        ts_val = (
            session_open_ts_ns(mkt, day_int)
            if event == "open"
            else session_close_ts_ns(mkt, day_int)
        )
        if ts_val < CRYPTO_START_TS_NS or ts_val >= MAX_VALID_TS_NS:
            raise ValueError(
                f"CRYPTO_24X7 {d.isoformat()} ({event}) outside verified UTC coverage "
                f"[{CRYPTO_START_TS_NS}, {MAX_VALID_TS_NS}) (fail-closed)"
            )
        if event == "close" and ts_val <= CRYPTO_START_TS_NS:
            raise ValueError(
                f"CRYPTO_24X7 {d.isoformat()} (close) precedes first verified UTC day (fail-closed)"
            )
        return ts_val

    if mkt == MarketId.US_EQ:
        if not (_XNYS_FIRST_DATE <= d <= _XNYS_LAST_DATE):
            raise ValueError(
                f"US_EQ {d.isoformat()} outside verified XNYS calendar coverage "
                f"[{_XNYS_FIRST_DATE.isoformat()}, {_XNYS_LAST_DATE.isoformat()}] (fail-closed)"
            )
        cal = _get_xnys_calendar()
        label = "XNYS"
    else:  # MarketId.CN_A
        if not (_XSHG_FIRST_DATE <= d <= _XSHG_LAST_DATE):
            raise ValueError(
                f"CN_A {d.isoformat()} outside verified XSHG calendar coverage "
                f"[{_XSHG_FIRST_DATE.isoformat()}, {_XSHG_LAST_DATE.isoformat()}] (fail-closed)"
            )
        cal = _get_xshg_calendar()
        label = "XSHG"
    ts_d = pd.Timestamp(d)
    if mkt == MarketId.US_EQ and d.year < 1970 and d in _get_xnys_pre1970_regular_holidays():
        raise ValueError(f"{mkt.name} {d.isoformat()} is NOT an open {label} trading session")
    if not cal.is_session(ts_d):
        raise ValueError(f"{mkt.name} {d.isoformat()} is NOT an open {label} trading session")
    o_ns = int(cal.session_open(ts_d).as_unit("ns").value)
    c_ns = int(cal.session_close(ts_d).as_unit("ns").value)
    if mkt == MarketId.US_EQ and d < _XNYS_HIST_0930_OPEN_START:
        o_ns, c_ns = _xnys_historical_regular_bounds_ns(d, o_ns, c_ns)
    return o_ns if event == "open" else c_ns


@dataclass(frozen=True, slots=True)
class CrossMarketLandmark:
    """Strictly causal single-market summary landmark stamped at exact UTC availability."""

    source_market_id: MarketId
    landmark_kind: str
    source_avail_ts_ns: int
    mean_return: float
    realized_vol: float
    breadth: float
    tail_stress: float
    dispersion: float
    n_active_assets: int

    def __post_init__(self) -> None:
        mkt = coerce_market_id(self.source_market_id)
        object.__setattr__(self, "source_market_id", mkt)
        kind = str(self.landmark_kind).strip().upper()
        if not kind:
            raise ValueError("landmark_kind must be non-empty")
        object.__setattr__(self, "landmark_kind", kind)
        ts = _check_canonical_utc_scalar(self.source_avail_ts_ns, "source_avail_ts_ns")
        inception = MARKET_INCEPTION_TS_NS[mkt]
        if ts < inception:
            raise ValueError(
                f"Landmark source_avail_ts_ns ({ts}) precedes {mkt.name} inception ({inception})"
            )
        mr = assert_finite_fp64(self.mean_return, "mean_return")
        rv = assert_finite_fp64(self.realized_vol, "realized_vol")
        br = assert_finite_fp64(self.breadth, "breadth")
        ts_val = assert_finite_fp64(self.tail_stress, "tail_stress")
        disp = assert_finite_fp64(self.dispersion, "dispersion")
        if rv < 0.0:
            raise ValueError(f"realized_vol must be >= 0, got {rv}")
        if not (0.0 <= br <= 1.0):
            raise ValueError(f"breadth must be in [0, 1], got {br}")
        if not (0.0 <= ts_val <= 1.0):
            # P2-B1-4 (Pass 2A): tail_stress is a fraction of constituents in the tail.
            raise ValueError(f"tail_stress must be in [0, 1], got {ts_val}")
        if disp < 0.0:
            raise ValueError(f"dispersion must be >= 0, got {disp}")
        if (
            isinstance(self.n_active_assets, (bool, Enum))
            or not isinstance(self.n_active_assets, (int, np.integer))
            or int(self.n_active_assets) <= 0
        ):
            raise ValueError(f"n_active_assets must be positive int, got {self.n_active_assets!r}")
        object.__setattr__(self, "source_avail_ts_ns", ts)
        object.__setattr__(self, "mean_return", mr)
        object.__setattr__(self, "realized_vol", rv)
        object.__setattr__(self, "breadth", br)
        object.__setattr__(self, "tail_stress", ts_val)
        object.__setattr__(self, "dispersion", disp)
        object.__setattr__(self, "n_active_assets", int(self.n_active_assets))


@dataclass(frozen=True, slots=True)
class CrossMarketContextSnapshot:
    """Strictly causal cross-market UTC context vector for a single query timestamp."""

    target_market_id: MarketId
    query_decision_ts_ns: int
    features: np.ndarray  # shape [24] = 3 markets x 8 channels (own-market slot = 0.0)
    presence_i8: np.ndarray  # shape [3] aligned to (US_EQ, CN_A, CRYPTO_24X7)
    absent_reason_i16: np.ndarray  # shape [3] LabelAbsentReason codes
    latest_avail_ts_ns: Mapping[MarketId, int | None]


class CrossMarketUTCContextBridge:
    """Strict UTC Cross-Market Causal Context Bridge gated by ``source_avail_ts_ns <= query``.

    Transmits finite FP64 single-market macro/crisis/breadth landmarks across ``US_EQ``, ``CN_A``,
    and ``CRYPTO_24X7`` without pooling per-asset scalers (``0.000e+00`` FM-8 scaler drift) and
    without same-day cross-timezone lookahead (``0.000e+00`` drift when mutating future landmarks).
    """

    def __init__(
        self,
        *,
        data_mode: DataMode | Enum | str | int = DataMode.MODE_A_PRE2024,
        equity_staleness_hours: float = 96.0,
        crypto_staleness_hours: float = 24.0,
        ewma_half_life_hours: float = 48.0,
    ) -> None:
        self.data_mode = coerce_data_mode(data_mode)
        if equity_staleness_hours <= 0.0 or not math.isfinite(equity_staleness_hours):
            raise ValueError("equity_staleness_hours must be positive finite")
        if crypto_staleness_hours <= 0.0 or not math.isfinite(crypto_staleness_hours):
            raise ValueError("crypto_staleness_hours must be positive finite")
        if ewma_half_life_hours <= 0.0 or not math.isfinite(ewma_half_life_hours):
            raise ValueError("ewma_half_life_hours must be positive finite")
        self.equity_staleness_ns: int = int(round(equity_staleness_hours * NS_PER_HOUR))
        self.crypto_staleness_ns: int = int(round(crypto_staleness_hours * NS_PER_HOUR))
        self.ewma_half_life_sec: float = float(ewma_half_life_hours) * 3600.0

        self._landmarks: dict[MarketId, list[CrossMarketLandmark]] = {
            m: [] for m in CONTEXT_MARKET_SLOT_ORDER
        }
        self._avail_ts: dict[MarketId, list[int]] = {m: [] for m in CONTEXT_MARKET_SLOT_ORDER}

    @staticmethod
    def build_landmark_from_panel(
        *,
        source_market_id: MarketId | int,
        landmark_kind: str,
        source_avail_ts_ns: int,
        returns: np.ndarray,
        market_ids: np.ndarray | None = None,
        public_avail_ts_ns: np.ndarray | None = None,
        valid_mask: np.ndarray | None = None,
        tail_threshold: float = -0.02,
        data_mode: DataMode | Enum | str | int = DataMode.MODE_A_PRE2024,
    ) -> CrossMarketLandmark:
        """Build a strictly single-market FP64 landmark using Neumaier & two-pass variance."""
        mkt = coerce_market_id(source_market_id)
        mode = coerce_data_mode(data_mode)
        ts_avail = _check_canonical_utc_scalar(
            source_avail_ts_ns, "source_avail_ts_ns", data_mode=mode
        )

        tail_thresh = assert_finite_fp64(tail_threshold, "tail_threshold")
        rets = np.asarray(returns, dtype=np.float64)
        if rets.ndim != 1 or rets.size == 0:
            raise ValueError(f"returns must be non-empty 1D array, got shape {rets.shape}")
        n = rets.shape[0]
        vm = (
            np.ones(n, dtype=np.bool_)
            if valid_mask is None
            else _as_checked_bool_mask_1d(valid_mask, "valid_mask", n)
        )

        if market_ids is not None:
            mkts = as_checked_int64_1d(
                market_ids, "market_ids", expected_len=n, expected_enum_cls=MarketId
            )
            if bool(np.any(mkts[vm] != int(mkt))):
                raise ValueError(
                    f"FM-8 LANDMARK VIOLATION: build_landmark_from_panel({mkt.name}) received "
                    "foreign market rows"
                )
        if public_avail_ts_ns is not None:
            # P1-B1-10: Full canonical signed UTC range, sentinel, Mode A, and causal gate!
            pub = as_checked_int64_1d(public_avail_ts_ns, "public_avail_ts_ns", expected_len=n)
            pub_act = pub[vm]
            if pub_act.size > 0:
                if (
                    bool(np.any(pub_act == INT64_MIN))
                    or bool(np.any(pub_act < EARLIEST_VALID_TS_NS))
                    or bool(np.any(pub_act >= MAX_VALID_TS_NS))
                ):
                    raise ValueError(
                        "LANDMARK CLOCK VIOLATION: active public_avail_ts_ns outside canonical "
                        f"UTC range [{EARLIEST_VALID_TS_NS}, {MAX_VALID_TS_NS})"
                    )
                if bool(np.any(pub_act > ts_avail)):
                    raise ValueError(
                        "CAUSAL LANDMARK VIOLATION: asset public_avail_ts_ns > source_avail_ts_ns"
                    )
                if mode == DataMode.MODE_A_PRE2024 and bool(np.any(pub_act >= SEAL_CUTOFF_TS_NS)):
                    raise SealViolationError("MODE_A_PRE2024 SEAL VIOLATION in landmark panel")

        active = rets[vm]
        if active.size == 0:
            raise ValueError("Cannot build CrossMarketLandmark from zero active assets")
        if bool(np.any(~np.isfinite(active))):
            raise ValueError("NON-FINITE active returns in build_landmark_from_panel")

        # P1-B1-New3 & P2-B1-New3: accumulate exact rational signed numerator BEFORE single
        # division for mean_return (eliminating [3q, -q, -2q] -> +1.2474e291 drift!) while keeping
        # scaled norms for dispersion & RMS (eliminating 1e-200 underflow & 1e200 overflow)!
        cnt = int(active.size)
        scale = float(np.max(np.abs(active)))
        if scale == 0.0:
            mean_ret = 0.0
            dispersion = 0.0
            rms_vol = 0.0
        else:
            num_mean = sum((Fraction(float(v)) for v in active.tolist()), Fraction(0))
            mean_ret = float(num_mean / cnt)
            u = active / scale
            # P2-2: compute normalized mean directly from exact numerator & scale before rounding!
            mean_u = float(num_mean / (Fraction(scale) * cnt))
            centered_u = u - mean_u
            var_u = max(float(neumaier_sum_fp64(centered_u * centered_u)) / float(cnt), 0.0)
            dispersion = math.sqrt(var_u) * scale
            rms_vol = math.sqrt(max(float(neumaier_sum_fp64(u * u)) / float(cnt), 0.0)) * scale
        breadth = float(np.sum(active > 0.0)) / float(cnt)
        tail_stress = float(np.sum(active <= tail_thresh)) / float(cnt)

        return CrossMarketLandmark(
            source_market_id=mkt,
            landmark_kind=landmark_kind,
            source_avail_ts_ns=ts_avail,
            mean_return=mean_ret,
            realized_vol=rms_vol,
            breadth=breadth,
            tail_stress=tail_stress,
            dispersion=dispersion,
            n_active_assets=cnt,
        )

    def add_landmark(self, landmark: CrossMarketLandmark) -> None:
        """Insert a validated landmark maintaining strict chronological order."""
        _check_canonical_utc_scalar(
            landmark.source_avail_ts_ns,
            "source_avail_ts_ns",
            data_mode=self.data_mode,
        )
        mkt = landmark.source_market_id
        ts_list = self._avail_ts[mkt]
        lm_list = self._landmarks[mkt]

        pos = bisect.bisect_left(ts_list, landmark.source_avail_ts_ns)
        scan = pos
        while scan < len(ts_list) and ts_list[scan] == landmark.source_avail_ts_ns:
            existing = lm_list[scan]
            if existing.landmark_kind == landmark.landmark_kind:
                if existing == landmark:
                    return
                raise ValueError(
                    f"Conflicting duplicate landmark for ({mkt.name}, "
                    f"ts={landmark.source_avail_ts_ns}, kind={landmark.landmark_kind})"
                )
            scan += 1

        ins = pos
        while (
            ins < len(ts_list)
            and ts_list[ins] == landmark.source_avail_ts_ns
            and lm_list[ins].landmark_kind < landmark.landmark_kind
        ):
            ins += 1
        ts_list.insert(ins, landmark.source_avail_ts_ns)
        lm_list.insert(ins, landmark)

    def add_landmarks(
        self, landmarks: list[CrossMarketLandmark] | tuple[CrossMarketLandmark, ...]
    ) -> None:
        for lm in landmarks:
            self.add_landmark(lm)

    def _staleness_limit_ns(self, mkt: MarketId) -> int:
        return self.crypto_staleness_ns if mkt == MarketId.CRYPTO_24X7 else self.equity_staleness_ns

    def query_context(
        self,
        target_market_id: MarketId | int,
        query_decision_ts_ns: int,
    ) -> CrossMarketContextSnapshot:
        """Query strictly causal foreign-market UTC landmarks with ``avail <= decision``."""
        target_mkt = coerce_market_id(target_market_id)
        q_ts = _check_canonical_utc_scalar(
            query_decision_ts_ns,
            "query_decision_ts_ns",
            data_mode=self.data_mode,
        )

        feats = np.zeros(CONTEXT_FEATURE_DIM, dtype=np.float64)
        pres = np.full(len(CONTEXT_MARKET_SLOT_ORDER), int(EraTag.ERA_ABSENT), dtype=np.int8)
        reasons = np.full(
            len(CONTEXT_MARKET_SLOT_ORDER),
            int(LabelAbsentReason.ERA_ABSENT),
            dtype=np.int16,
        )
        latest_ts_map: dict[MarketId, int | None] = {}
        ln2 = math.log(2.0)

        for slot_idx, src_mkt in enumerate(CONTEXT_MARKET_SLOT_ORDER):
            if src_mkt == target_mkt:
                pres[slot_idx] = np.int8(EraTag.STALE_PIT)
                reasons[slot_idx] = np.int16(LabelAbsentReason.OK)
                latest_ts_map[src_mkt] = None
                continue

            if q_ts < MARKET_INCEPTION_TS_NS[src_mkt]:
                pres[slot_idx] = np.int8(EraTag.ERA_ABSENT)
                reasons[slot_idx] = np.int16(LabelAbsentReason.ERA_ABSENT)
                latest_ts_map[src_mkt] = None
                continue

            ts_list = self._avail_ts[src_mkt]
            n_causal = bisect.bisect_right(ts_list, q_ts)
            if n_causal == 0:
                pres[slot_idx] = np.int8(EraTag.STALE_PIT)
                reasons[slot_idx] = np.int16(LabelAbsentReason.DATA_MISSING)
                latest_ts_map[src_mkt] = None
                continue

            lm_list = self._landmarks[src_mkt]
            latest = lm_list[n_causal - 1]
            age_ns = q_ts - latest.source_avail_ts_ns
            if age_ns < 0:
                raise RuntimeError(f"Causality invariant violated: age_ns={age_ns} < 0")
            latest_ts_map[src_mkt] = latest.source_avail_ts_ns

            cutoff_age_ns = int(round(40.0 * self.ewma_half_life_sec * 1e9))
            min_ts_ns = q_ts - cutoff_age_ns
            start_idx = bisect.bisect_left(ts_list, min_ts_ns, 0, n_causal)

            weights: list[float] = []
            rets_obs: list[float] = []
            stress_obs: list[float] = []
            for j in range(start_idx, n_causal):
                lm = lm_list[j]
                dt_ns = q_ts - lm.source_avail_ts_ns
                dt_sec = float(dt_ns) * 1e-9
                w = math.exp(-ln2 * dt_sec / self.ewma_half_life_sec)
                weights.append(w)
                rets_obs.append(lm.mean_return)
                stress_obs.append(lm.tail_stress)

            # P1-B1-New2 & P1-B1-Add4: accumulate exact rational weighted numerators BEFORE a
            # single final division by den_w — eliminating BOTH same-sign overflow ([1e308, 1e308]
            # -> exact 1e308) AND signed cancellation drift ([4q, -q, -3q] -> literal 0.0)!
            num_r = Fraction(0)
            num_s = Fraction(0)
            den_w = Fraction(0)
            for w_f, r_f, s_f in zip(weights, rets_obs, stress_obs, strict=True):
                if w_f > 0.0 and math.isfinite(w_f):
                    wf = Fraction(w_f)
                    den_w += wf
                    num_r += wf * Fraction(r_f)
                    num_s += wf * Fraction(s_f)
            if den_w > 0:
                ewma_ret = float(num_r / den_w)
                ewma_stress = min(max(float(num_s / den_w), 0.0), 1.0)
            else:
                ewma_ret = latest.mean_return
                ewma_stress = latest.tail_stress
            age_hours = float(age_ns) / float(NS_PER_HOUR)

            base = slot_idx * CONTEXT_CHANNELS_PER_MARKET
            feats[base + 0] = latest.mean_return
            feats[base + 1] = latest.realized_vol
            feats[base + 2] = latest.breadth
            feats[base + 3] = latest.tail_stress
            feats[base + 4] = latest.dispersion
            feats[base + 5] = ewma_ret
            feats[base + 6] = ewma_stress
            feats[base + 7] = math.log1p(age_hours)

            if age_ns > self._staleness_limit_ns(src_mkt):
                pres[slot_idx] = np.int8(EraTag.STALE_PIT)
                reasons[slot_idx] = np.int16(LabelAbsentReason.OK)
            else:
                pres[slot_idx] = np.int8(EraTag.FRESH)
                reasons[slot_idx] = np.int16(LabelAbsentReason.OK)

        if not bool(np.all(np.isfinite(feats))):
            raise ValueError("NON-FINITE generated cross-market UTC context channel")

        return CrossMarketContextSnapshot(
            target_market_id=target_mkt,
            query_decision_ts_ns=q_ts,
            features=feats,
            presence_i8=pres,
            absent_reason_i16=reasons,
            latest_avail_ts_ns=latest_ts_map,
        )

    def query_batch(
        self,
        target_market_ids: np.ndarray,
        query_decision_ts_ns: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized batch query returning ``(features [N,24], presence [N,3], reason [N,3])``."""
        mkts = as_checked_int64_1d(
            target_market_ids, "target_market_ids", expected_enum_cls=MarketId
        )
        q_ts = as_checked_int64_1d(
            query_decision_ts_ns, "query_decision_ts_ns", expected_len=mkts.shape[0]
        )
        n = mkts.shape[0]
        feats = np.zeros((n, CONTEXT_FEATURE_DIM), dtype=np.float64)
        pres = np.full((n, len(CONTEXT_MARKET_SLOT_ORDER)), int(EraTag.ERA_ABSENT), dtype=np.int8)
        reasons = np.full(
            (n, len(CONTEXT_MARKET_SLOT_ORDER)),
            int(LabelAbsentReason.ERA_ABSENT),
            dtype=np.int16,
        )
        cache: dict[tuple[int, int], CrossMarketContextSnapshot] = {}
        for i in range(n):
            key = (int(mkts[i]), int(q_ts[i]))
            snap = cache.get(key)
            if snap is None:
                snap = self.query_context(key[0], key[1])
                cache[key] = snap
            feats[i] = snap.features
            pres[i] = snap.presence_i8
            reasons[i] = snap.absent_reason_i16
        return feats, pres, reasons


# ---------------------------------------------------------------------------
# Opt-in B9 High-Density Public Sources Bridge (Lazy Import — Zero Circular Dep)
# ---------------------------------------------------------------------------


def _import_high_density_runtime() -> tuple[Any, Any, Any, tuple[str, ...], frozenset[str]]:
    """Lazy-import B9 high-density alignment primitives only when opt-in enrichment is enabled."""
    from mars_titan.v15.tier_b.high_density_public_sources import (
        HIGH_DENSITY_FEATURE_NAMES,
        NON_STRICT_PIT_FEATURE_SET,
        HighDensityAlignedResult,
        HighDensitySourceBundle,
        align_high_density_sources_to_unified_tape,
    )

    return (
        HighDensitySourceBundle,
        HighDensityAlignedResult,
        align_high_density_sources_to_unified_tape,
        HIGH_DENSITY_FEATURE_NAMES,
        NON_STRICT_PIT_FEATURE_SET,
    )


def _validate_high_density_bundle(
    bundle: Any,
    expected_mode: DataMode,
) -> HighDensitySourceBundle:
    """Validate opt-in ``HighDensitySourceBundle`` type and strict Mode A/B seal agreement."""
    bundle_cls, _, _, _, _ = _import_high_density_runtime()
    if not isinstance(bundle, bundle_cls):
        raise TypeError(
            "high_density_bundle must be a HighDensitySourceBundle instance, got "
            f"{type(bundle).__name__}"
        )
    bundle_mode = coerce_data_mode(bundle.data_mode)
    if bundle_mode != expected_mode:
        raise SealViolationError(
            f"DATA_MODE SEAL MISMATCH: high_density_bundle.data_mode ({bundle_mode.name}) != "
            f"tape data_mode ({expected_mode.name})"
        )
    return bundle


def _normalize_asset_uid_to_symbol(
    mapping: Mapping[int, str] | None,
) -> dict[int, str] | None:
    """Validate and snapshot ``asset_uid_to_symbol`` mapping fail-closed."""
    if mapping is None:
        return None
    if not isinstance(mapping, Mapping):
        raise TypeError(
            f"asset_uid_to_symbol must be a Mapping[int, str] or None, got {type(mapping).__name__}"
        )
    normalized: dict[int, str] = {}
    for raw_k, raw_v in mapping.items():
        if isinstance(raw_k, bool) or not isinstance(raw_k, (int, np.integer)):
            raise TypeError(
                f"asset_uid_to_symbol keys must be non-bool integers, got {type(raw_k).__name__}"
            )
        uid_int = int(raw_k)
        if uid_int < 0 or uid_int > (1 << 62) - 1:
            raise ValueError(
                f"asset_uid_to_symbol key {uid_int} out of canonical 62-bit active UID range"
            )
        if not isinstance(raw_v, str):
            raise TypeError(
                "asset_uid_to_symbol values must be str, got "
                f"{type(raw_v).__name__} for UID {uid_int}"
            )
        normalized[uid_int] = raw_v
    return normalized


def _validate_row_symbols(
    symbols: Sequence[str] | None,
    expected_len: int,
) -> list[str] | None:
    """Validate optional per-row symbol labels fail-closed."""
    if symbols is None:
        return None
    if isinstance(symbols, (str, bytes)) or not isinstance(symbols, Sequence):
        raise TypeError(f"symbols must be a Sequence[str] or None, got {type(symbols).__name__}")
    out: list[str] = []
    for idx, item in enumerate(symbols):
        if not isinstance(item, str):
            raise TypeError(f"symbols[{idx}] must be str, got {type(item).__name__}")
        out.append(item)
    if len(out) != expected_len:
        raise ValueError(f"symbols length ({len(out)}) != n_rows ({expected_len})")
    return out


def _align_high_density_to_rows(
    bundle: HighDensitySourceBundle,
    *,
    dataset_id: UnifiedDatasetId,
    data_mode: DataMode,
    decision_ts_ns: np.ndarray,
    market_id: np.ndarray,
    instrument_type: np.ndarray,
    asset_uid: np.ndarray,
    active_mask: np.ndarray,
    require_strict_pit: bool,
    asset_uid_to_symbol: Mapping[int, str] | None,
    symbols: Sequence[str] | None,
) -> HighDensityAlignedResult:
    """Invoke B9 strictly causal alignment over active rows while preserving padding safety."""
    (
        _,
        aligned_cls,
        align_fn,
        hd_feature_names,
        non_strict_pit_set,
    ) = _import_high_density_runtime()

    n_rows = int(decision_ts_ns.shape[0])
    if n_rows > 0 and bool(np.all(active_mask)):
        return align_fn(
            bundle,
            dataset_id=dataset_id,
            data_mode=data_mode,
            decision_ts_ns=decision_ts_ns,
            market_id=market_id,
            instrument_type=instrument_type,
            asset_uid=asset_uid,
            symbols=symbols,
            asset_uid_to_symbol=asset_uid_to_symbol,
            require_strict_pit=require_strict_pit,
        )

    n_feat = len(hd_feature_names)
    raw_fp64 = np.zeros((n_rows, n_feat), dtype=np.float64)
    scaled_fp32 = np.zeros((n_rows, n_feat), dtype=np.float32)
    pres_i8 = np.full((n_rows, n_feat), np.int8(ERA_ABSENT), dtype=np.int8)
    reason_i16 = np.full((n_rows, n_feat), np.int16(LabelAbsentReason.ERA_ABSENT), dtype=np.int16)
    src_av_ns = np.full((n_rows, n_feat), INT64_MIN, dtype=np.int64)
    fm8_codes = np.full(n_rows, -1, dtype=np.int64)

    if bool(np.any(active_mask)):
        active_idx = np.flatnonzero(active_mask)
        sub_symbols = [symbols[i] for i in active_idx.tolist()] if symbols is not None else None
        sub_res = align_fn(
            bundle,
            dataset_id=dataset_id,
            data_mode=data_mode,
            decision_ts_ns=decision_ts_ns[active_idx],
            market_id=market_id[active_idx],
            instrument_type=instrument_type[active_idx],
            asset_uid=asset_uid[active_idx],
            symbols=sub_symbols,
            asset_uid_to_symbol=asset_uid_to_symbol,
            require_strict_pit=require_strict_pit,
        )
        raw_fp64[active_idx] = sub_res.raw_features_fp64
        scaled_fp32[active_idx] = sub_res.scaled_features_fp32
        pres_i8[active_idx] = sub_res.presence_i8
        reason_i16[active_idx] = sub_res.absent_reason_i16
        src_av_ns[active_idx] = sub_res.source_avail_ts_ns
        fm8_codes[active_idx] = sub_res.fm8_partition_id

    out_h = hashlib.sha256()
    out_h.update(bundle.bundle_sha256.encode("utf-8"))
    out_h.update(scaled_fp32.tobytes())
    out_h.update(pres_i8.tobytes())
    out_h.update(src_av_ns.tobytes())

    manifest: dict[str, Any] = {
        "dataset_id": dataset_id.value,
        "data_mode": data_mode.name,
        "require_strict_pit": require_strict_pit,
        "symbols_provided": (symbols is not None) or (asset_uid_to_symbol is not None),
        "non_strict_pit_features": sorted(non_strict_pit_set),
        "bundle_sha256": bundle.bundle_sha256,
        "output_sha256": out_h.hexdigest(),
        "n_rows": n_rows,
        "n_features": n_feat,
        "fm8_partitions": sorted(int(c) for c in np.unique(fm8_codes).tolist() if int(c) >= 0),
        "fresh_fraction": float(np.mean(pres_i8 == EraTag.FRESH)) if pres_i8.size else 0.0,
        "stale_fraction": float(np.mean(pres_i8 == EraTag.STALE_PIT)) if pres_i8.size else 0.0,
        "era_absent_fraction": (
            float(np.mean(pres_i8 == EraTag.ERA_ABSENT)) if pres_i8.size else 0.0
        ),
        "source_hashes": dict(bundle.source_hashes),
    }
    return aligned_cls(
        dataset_id=dataset_id,
        data_mode=data_mode,
        feature_names=hd_feature_names,
        raw_features_fp64=raw_fp64,
        scaled_features_fp32=scaled_fp32,
        presence_i8=pres_i8,
        absent_reason_i16=reason_i16,
        source_avail_ts_ns=src_av_ns,
        fm8_partition_id=fm8_codes,
        provenance_manifest=manifest,
    )


# ---------------------------------------------------------------------------
# Unified 2-Dataset Batch Contract & Orchestrator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UnifiedMarketBatch:
    """Validated multi-market batch produced by ``Unified2DatasetTape``."""

    dataset_id: UnifiedDatasetId
    data_mode: DataMode
    raw_features: np.ndarray  # [N, F] FP64 (absent cells cleanly zeroed)
    scaled_features: np.ndarray | None  # [N, F] FP64 FM-8 isolated scaled features
    cross_market_context: np.ndarray  # [N, 24] FP64 strictly causal UTC foreign context
    cross_market_presence_i8: np.ndarray  # [N, 3] int8 (-1/0/+1)
    institutional_law_features: np.ndarray  # [N, 6] FP64 e_law conditioning vector
    asset_uid: np.ndarray  # [N] int64
    market_id: np.ndarray  # [N] int64
    instrument_type: np.ndarray  # [N] int64
    session_id: np.ndarray  # [N] int64
    decision_ts_ns: np.ndarray  # [N] int64
    public_avail_ts_ns: np.ndarray | None  # [N] int64 (None if omitted — never fabricated!)
    label_avail_ts_ns: np.ndarray | None  # [N] or [N, H] int64
    fm8_partition_id: np.ndarray  # [N] int64 (-1 if ERA_ABSENT/padding)
    presence_i8: np.ndarray  # [N, 6] int8 aligned to UNIFIED_MODALITY_STREAMS
    feature_presence_i8: np.ndarray  # [N, F] int8 per-feature modality presence (-1/0/+1)
    absent_reason_i16: np.ndarray  # [N, 6] int16 LabelAbsentReason codes
    active_mask: np.ndarray  # [N] bool (asset_uid >= 0 & (daily >= 0 | any(feature_presence >= 0)))
    metadata: dict[str, Any] = field(default_factory=dict)
    high_density_aligned: HighDensityAlignedResult | None = None

    @property
    def market_presence_i8(self) -> np.ndarray:
        """Per-row daily market presence flag (`-1=ERA_ABSENT, 0=STALE_PIT, +1=FRESH`)."""
        return self.presence_i8[:, STREAM_PRICES_DAILY]

    @property
    def intraday_1m_presence_i8(self) -> np.ndarray:
        """Per-row intraday 1m presence (`-1=ERA_ABSENT` pre-1992 US / pre-2006 CN / pre-2017)."""
        return self.presence_i8[:, STREAM_INTRADAY_1M]

    @property
    def high_density_features_fp32(self) -> np.ndarray | None:
        """Opt-in B9 pure IEEE FP32 aligned feature tensor (`None` when enrichment is disabled)."""
        if self.high_density_aligned is None:
            return None
        return self.high_density_aligned.scaled_features_fp32

    @property
    def high_density_presence_i8(self) -> np.ndarray | None:
        """Opt-in B9 tri-state presence flags (`None` when enrichment is disabled)."""
        if self.high_density_aligned is None:
            return None
        return self.high_density_aligned.presence_i8


class Unified2DatasetTape:
    """Canonical 2-Dataset Multi-Market Tape (`dataset_1926_unified` & `dataset_2000_unified`).

    Unifies US, CN, and Crypto streams inside one clean typed panel while structurally enforcing:
    1. Fail-closed ``MODE_A_PRE2024`` (`< 2024-01-01T00:00:00Z`) seal across ALL markets & labels.
    2. Feature-level ``[ERA_ABSENT]=-1`` honesty (rejecting nonzero absent features & preserving
       caller ``STALE_PIT``/``ERA_ABSENT`` declarations).
    3. Hard internal ``FM-8`` per-``(market_id, instrument_type)`` ``PurgedScalerV15`` isolation
       (``0.000e+00`` cross-market scale/mean bleed) + per-market exchange laws.
    4. Strictly causal ``CrossMarketUTCContextBridge`` (`source_avail <= query_decision_ts_ns`).
    5. Opt-in B9 high-density orthogonal public sources enrichment (`high_density_bundle=None`
       default produces literal ``0.000e+00`` bit-identical output).
    """

    def __init__(
        self,
        dataset_id: UnifiedDatasetId | str,
        *,
        data_mode: DataMode | Enum | str | int = DataMode.MODE_A_PRE2024,
        max_horizon_sessions: int = 5,
        purge_gap_sessions: int = 5,
        embargo_sessions: int = 5,
        require_cert_clocks: bool = False,
        scale_min: float = 0.05,
        clip_limit: float = 8.0,
        min_active_samples: int = 32,
        feature_stream_map: Sequence[int | str] | str | None = None,
        reject_nonzero_era_absent: bool = True,
        context_bridge: CrossMarketUTCContextBridge | None = None,
        high_density_bundle: HighDensitySourceBundle | None = None,
        require_strict_pit: bool = False,
        asset_uid_to_symbol: Mapping[int, str] | None = None,
    ) -> None:
        if not isinstance(require_strict_pit, bool):
            raise TypeError(
                f"require_strict_pit must be strict bool, got {type(require_strict_pit).__name__}"
            )
        self.dataset_id = parse_unified_dataset_id(dataset_id)
        self.spec = UNIFIED_DATASET_SPECS[self.dataset_id]
        self.data_mode = coerce_data_mode(data_mode)
        self.default_feature_stream_map: tuple[int | str, ...] | str | None
        if feature_stream_map is None or isinstance(feature_stream_map, str):
            self.default_feature_stream_map = feature_stream_map
        else:
            self.default_feature_stream_map = tuple(feature_stream_map)
        # P0-B1-4 (Pass 2A): the resolved column schema is BOUND at fit time and enforced on
        # every subsequent scaled ingest (fit/ingest schema mismatch fails closed).
        self.fitted_feature_stream_map: tuple[int, ...] | None = None
        self.reject_nonzero_era_absent = bool(reject_nonzero_era_absent)
        self.require_strict_pit: bool = require_strict_pit
        self.asset_uid_to_symbol: dict[int, str] | None = _normalize_asset_uid_to_symbol(
            asset_uid_to_symbol
        )
        self.high_density_bundle: HighDensitySourceBundle | None = (
            None
            if high_density_bundle is None
            else _validate_high_density_bundle(high_density_bundle, self.data_mode)
        )
        self.scaler_bank = FM8PartitionedScalerBank(
            max_horizon_sessions=max_horizon_sessions,
            purge_gap_sessions=purge_gap_sessions,
            embargo_sessions=embargo_sessions,
            require_cert_clocks=require_cert_clocks,
            scale_min=scale_min,
            clip_limit=clip_limit,
            min_active_samples=min_active_samples,
        )
        if context_bridge is not None:
            if context_bridge.data_mode != self.data_mode:
                raise ValueError(
                    f"context_bridge data_mode ({context_bridge.data_mode.name}) != "
                    f"tape data_mode ({self.data_mode.name})"
                )
            self.context_bridge = context_bridge
        else:
            self.context_bridge = CrossMarketUTCContextBridge(data_mode=self.data_mode)

    def exchange_law_profile(self, market_id: MarketId | int) -> MarketExchangeLawProfile:
        return MARKET_EXCHANGE_LAW_PROFILES[coerce_market_id(market_id)]

    def validate_cn_order(
        self,
        *,
        ledger: CNTPlusOneLotLedger,
        desired_delta_micro: int,
        prev_close_px_i64: int,
        causal_open_px_i64: int,
        session_date: dt.date,
        board: Literal["main", "chinext", "star", "st", "ipo_unlimited"] = "main",
        halted: bool = False,
    ) -> CNOrderValidationResult:
        """Delegate CN order checks directly to Tier A ``CNAshareExchangeLaw`` (`T+1`, `±10%`)."""
        return CNAshareExchangeLaw.validate_order(
            ledger=ledger,
            desired_delta_micro=desired_delta_micro,
            prev_close_px_i64=prev_close_px_i64,
            causal_open_px_i64=causal_open_px_i64,
            board=board,
            session_date=session_date,
            halted=halted,
        )

    def validate_us_session_and_ssr(
        self,
        *,
        session_date: dt.date,
        prev_close_px_i64: int,
        intraday_low_px_i64: int,
    ) -> tuple[int, bool]:
        """Return ``(session_minutes, ssr_triggered)`` via Tier A ``USEquityExchangeLaw``."""
        mins = USEquityExchangeLaw.session_minutes(session_date)
        ssr = USEquityExchangeLaw.check_ssr_trigger(prev_close_px_i64, intraday_low_px_i64)
        return mins, ssr

    def validate_crypto_session_and_funding(self, ts_ns: int) -> tuple[bool, bool]:
        """Return ``(is_open_24x7, is_8h_funding_ts)`` via Tier A ``CryptoExchangeLaw``."""
        ts = _check_canonical_utc_scalar(ts_ns, "ts_ns", data_mode=self.data_mode)
        return CryptoExchangeLaw.is_session_open(ts), CryptoExchangeLaw.is_funding_timestamp(ts)

    @staticmethod
    def _reconcile_maturity_clocks(
        *,
        n_rows: int,
        label_avail_ts_ns: np.ndarray | None,
        matured_at_ts_ns: np.ndarray | None,
        supervised_horizon_indices: Sequence[int] | None = None,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Reconcile ``label_avail_ts_ns`` ([N] or [N,H]) & ``matured_at_ts_ns`` ([N]) fail-closed.

        Closes P0-B1-6 & P0-2: preserves per-row clock completeness across multi-horizon reduction
        so a sentinel ``0`` in ``[0, 1]`` is NEVER erased by ``max``!
        Returns ``(full_label_clock, scalar_maturity_clock_1d, incomplete_maturity_mask)``.
        """
        lbl: np.ndarray | None = None
        mat_1d: np.ndarray | None = None
        incomp_lbl: np.ndarray | None = None
        if label_avail_ts_ns is not None:
            lbl = as_checked_int64_nd(
                label_avail_ts_ns,
                "label_avail_ts_ns",
                allowed_ndims=(1, 2),
                expected_len0=n_rows,
            )
            if lbl.ndim == 1:
                derived_1d = lbl
                incomp_lbl = ~_valid_non_sentinel_ts_mask(lbl)
            else:
                if supervised_horizon_indices is not None:
                    h_idx = [int(h) for h in supervised_horizon_indices]
                    if not h_idx or any(h < 0 or h >= lbl.shape[1] for h in h_idx):
                        raise ValueError(
                            f"supervised_horizon_indices {h_idx} invalid for H={lbl.shape[1]}"
                        )
                    lbl_sub = lbl[:, h_idx]
                else:
                    lbl_sub = lbl
                derived_1d = np.max(lbl_sub, axis=1)
                incomp_lbl = np.any(~_valid_non_sentinel_ts_mask(lbl_sub), axis=1)
        else:
            derived_1d = None

        incomp_mat: np.ndarray | None = None
        if matured_at_ts_ns is not None:
            mat_1d = as_checked_int64_1d(matured_at_ts_ns, "matured_at_ts_ns", expected_len=n_rows)
            incomp_mat = ~_valid_non_sentinel_ts_mask(mat_1d)

        if derived_1d is not None and mat_1d is not None:
            if not np.array_equal(derived_1d, mat_1d):
                raise ValueError(
                    "CONFLICTING MATURITY CLOCKS: simultaneous label_avail_ts_ns and "
                    "matured_at_ts_ns disagree (cannot validate one clock while certifying another)"
                )
            if incomp_lbl is None or incomp_mat is None:
                raise RuntimeError("incomp_lbl / incomp_mat unexpectedly None")
            return lbl, mat_1d, (incomp_lbl | incomp_mat)
        if derived_1d is not None:
            return lbl, derived_1d, incomp_lbl
        return mat_1d, mat_1d, incomp_mat

    def _validate_and_stamp_inputs(
        self,
        *,
        features: np.ndarray,
        asset_uid: np.ndarray,
        market_id: np.ndarray,
        instrument_type: np.ndarray,
        session_id: np.ndarray,
        decision_ts_ns: np.ndarray,
        public_avail_ts_ns: np.ndarray | None,
        label_avail_ts_ns: np.ndarray | None,
        matured_at_ts_ns: np.ndarray | None,
        supervised_horizon_indices: Sequence[int] | None,
        declared_presence_i8: np.ndarray | None,
        feature_stream_map: Sequence[int | str] | str | None,
        sanitize_era_absent: bool,
        prefer_fitted_schema: bool = False,
        allow_pre_1926: bool = False,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray | None,
        tuple[int, ...],
    ]:
        arr = np.asarray(features, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"features must be non-empty 2D [N, F], got {arr.shape}")
        n, n_feat = arr.shape

        uid = as_checked_int64_1d(asset_uid, "asset_uid", expected_len=n)
        mkt = as_checked_int64_1d(
            market_id, "market_id", expected_len=n, expected_enum_cls=MarketId
        )
        inst = as_checked_int64_1d(
            instrument_type, "instrument_type", expected_len=n, expected_enum_cls=InstrumentType
        )
        sess = as_checked_int64_1d(session_id, "session_id", expected_len=n)
        dec = as_checked_int64_1d(decision_ts_ns, "decision_ts_ns", expected_len=n)
        pub: np.ndarray | None = (
            None
            if public_avail_ts_ns is None
            else as_checked_int64_1d(public_avail_ts_ns, "public_avail_ts_ns", expected_len=n)
        )
        lbl_full, mat_1d, incomp_mat = self._reconcile_maturity_clocks(
            n_rows=n,
            label_avail_ts_ns=label_avail_ts_ns,
            matured_at_ts_ns=matured_at_ts_ns,
            supervised_horizon_indices=supervised_horizon_indices,
        )

        # Layer 1: Mode A seal (< 2024-01-01Z), dataset earliest bound, causal clocks.
        enforce_mode_a_timestamps(
            self.data_mode,
            decision_ts_ns=dec,
            public_avail_ts_ns=pub,
            label_avail_ts_ns=lbl_full,
            earliest_ts_ns=self.spec.earliest_ts_ns,
            allow_pre_1926=allow_pre_1926,
        )

        # Validate asset_uid range [0, 2^62-1] or PADDING_ASSET_UID (-1).
        not_pad = uid != PADDING_ASSET_UID
        if bool(np.any(not_pad)):
            u_act = uid[not_pad]
            if int(np.min(u_act)) < 0 or int(np.max(u_act)) > MAX_VALID_ASSET_UID:
                raise ValueError(
                    f"ASSET_UID RANGE VIOLATION: active uid must lie in [0, {MAX_VALID_ASSET_UID}]"
                )

        # Validate legal (market_id, instrument_type) pairs against dataset spec.
        fm8_codes_raw = compute_fm8_partition_codes(
            mkt,
            inst,
            valid_mask=not_pad,
            allowed_instruments=self.spec.allowed_instruments,
        )

        # Layer 2: Structural era honesty + preservation of genuine caller declarations (P0-B1-4)!
        struct_presence, reason = compute_unified_era_presence(
            dataset_id=self.dataset_id,
            decision_ts_ns=dec,
            market_ids=mkt,
            instrument_types=inst,
            valid_mask=not_pad,
        )
        presence = struct_presence.copy()

        if declared_presence_i8 is not None:
            # P0-B1-4 (Pass 2A): validate tri-state range BEFORE any int8 narrowing!
            decl = as_checked_tristate_i8(declared_presence_i8, "declared_presence_i8")
            if decl.ndim == 1 and decl.shape == (n,):
                # Reject ANY non-absent declaration (FRESH or STALE_PIT) on pre-inception market!
                bad = (struct_presence[:, STREAM_PRICES_DAILY] == ERA_ABSENT) & (decl != ERA_ABSENT)
                if bool(np.any(bad)):
                    idx0 = int(np.flatnonzero(bad)[0])
                    raise ValueError(
                        f"ERA_ABSENT HONESTY VIOLATION at row {idx0}: caller declared "
                        f"{int(decl[idx0])} for market_id={int(mkt[idx0])} at ts={int(dec[idx0])} "
                        "before inception"
                    )
                # Preserve genuine in-era STALE_PIT (0) or ERA_ABSENT (-1) declarations!
                decl_2d = np.broadcast_to(decl[:, None], presence.shape)
                in_era_absent = (struct_presence != ERA_ABSENT) & (decl_2d == ERA_ABSENT)
                presence = np.minimum(struct_presence, decl_2d)
                reason = np.where(in_era_absent, np.int16(LabelAbsentReason.DATA_MISSING), reason)
            elif decl.ndim == 2 and decl.shape == presence.shape:
                bad = (struct_presence == ERA_ABSENT) & (decl != ERA_ABSENT)
                if bool(np.any(bad)):
                    r0, s0 = np.argwhere(bad)[0].tolist()
                    raise ValueError(
                        f"ERA_ABSENT HONESTY VIOLATION at row {r0}, stream {s0} "
                        f"({UNIFIED_MODALITY_STREAMS[s0]}): cannot declare {int(decl[r0, s0])} "
                        "on structurally ERA_ABSENT cell"
                    )
                in_era_absent = (struct_presence != ERA_ABSENT) & (decl == ERA_ABSENT)
                presence = np.minimum(struct_presence, decl)
                reason = np.where(in_era_absent, np.int16(LabelAbsentReason.DATA_MISSING), reason)
            else:
                raise ValueError(
                    f"declared_presence_i8 shape {decl.shape} incompatible with "
                    f"[N] or {presence.shape}"
                )

        # Feature-to-modality stream binding: derive exact [N, F] feature_presence_i8!
        # P2-B1-Add2: on ingest, an omitted feature_stream_map resolves from the bound fitted
        # schema FIRST (constructor default only applies before fitting); explicit conflicts raise!
        if feature_stream_map is not None:
            raw_schema: Sequence[int | str] | str | None = feature_stream_map
        elif prefer_fitted_schema and self.fitted_feature_stream_map is not None:
            raw_schema = self.fitted_feature_stream_map
        elif self.default_feature_stream_map is not None:
            raw_schema = self.default_feature_stream_map
        else:
            raw_schema = self.fitted_feature_stream_map
        eff_map = _resolve_feature_stream_map(n_feat, raw_schema)
        feature_presence = np.column_stack([presence[:, s_idx] for s_idx in eff_map]).astype(
            np.int8, copy=False
        )
        active_cells = feature_presence >= 0
        absent_cells = ~active_cells
        # P1-B1-Add2: consistent row eligibility across fit, transform, and emitted identity!
        # Any non-padding row with an eligible feature cell OR daily presence retains its FM-8 ID.
        has_active_feature = np.any(active_cells, axis=1)
        active_mask = not_pad & ((presence[:, STREAM_PRICES_DAILY] >= 0) | has_active_feature)
        fm8_codes = np.where(active_mask, fm8_codes_raw, -1)

        # Reject ±Inf anywhere; reject NaN on active cells; reject nonzero finite in ERA_ABSENT!
        if bool(np.any(np.isinf(arr))):
            raise ValueError("NON-FINITE ±Inf feature value rejected by Unified2DatasetTape")
        if bool(np.any(active_cells)) and bool(np.any(~np.isfinite(arr[active_cells]))):
            raise ValueError("NON-FINITE NaN feature value on active cell rejected")
        if not isinstance(sanitize_era_absent, bool):
            raise TypeError(
                f"sanitize_era_absent must be strict bool, got {type(sanitize_era_absent).__name__}"
            )
        if (
            self.reject_nonzero_era_absent
            and not sanitize_era_absent
            and bool(np.any(absent_cells))
        ):
            abs_vals = arr[absent_cells]
            nonzero_finite = np.isfinite(abs_vals) & (abs_vals != 0.0)
            if bool(np.any(nonzero_finite)):
                bad_pos = np.argwhere(absent_cells & np.isfinite(arr) & (arr != 0.0))[0].tolist()
                raise ValueError(
                    f"NONZERO FEATURE IN ERA_ABSENT MODALITY CELL at row={bad_pos[0]}, "
                    f"col={bad_pos[1]} (stream={UNIFIED_MODALITY_STREAMS[eff_map[bad_pos[1]]]}): "
                    "pass 0.0/NaN for absent cells or explicit sanitize_era_absent=True"
                )
        clean_raw = np.where(active_cells, arr, 0.0)

        return (
            clean_raw,
            uid,
            mkt,
            inst,
            sess,
            dec,
            pub,
            lbl_full,
            mat_1d,
            fm8_codes,
            presence,
            feature_presence,
            reason,
            active_mask,
            incomp_mat,
            eff_map,
        )

    def fit_scalers(
        self,
        *,
        features: np.ndarray,
        asset_uid: np.ndarray,
        market_id: np.ndarray,
        instrument_type: np.ndarray,
        session_id: np.ndarray,
        decision_ts_ns: np.ndarray,
        val_start_session: int | Mapping[Any, int],
        origin_session_ts_ns: np.ndarray | None = None,
        public_avail_ts_ns: np.ndarray | None = None,
        label_avail_ts_ns: np.ndarray | None = None,
        matured_at_ts_ns: np.ndarray | None = None,
        supervised_horizon_indices: Sequence[int] | None = None,
        val_start_ts_ns: int | Mapping[Any, int] | None = None,
        train_cutoff_ts_ns: int | Mapping[Any, int] | None = None,
        fold_calendar: Mapping[Any, Any] | None = None,
        declared_presence_i8: np.ndarray | None = None,
        feature_stream_map: Sequence[int | str] | str | None = None,
        sanitize_era_absent: bool = False,
        crypto_midnight_event: Literal["open", "close"] = "open",
        allow_pre_1926: bool = False,
    ) -> Unified2DatasetTape:
        """Validate unified panel & fit independent FM-8 ``PurgedScalerV15`` per partition.

        Delegates fold-boundary authentication, exchange-session binding, and causal floor proof
        to ``FM8PartitionedScalerBank.fit`` / ``validate_partition_fold_boundaries`` so tape and
        standalone bank share 100% identical guarantees (P0-B1-6, New P0-B1-2, P0-B1-New,
        P1-B1-Add2).
        """
        if self.scaler_bank.require_cert_clocks and public_avail_ts_ns is None:
            raise ValueError(
                "require_cert_clocks=True requires genuine explicit public_avail_ts_ns "
                "(omitted publication clocks cannot be certified)"
            )
        (
            clean_raw,
            _uid,
            mkt,
            inst,
            sess,
            dec,
            pub,
            _lbl_full,
            mat_1d,
            _fm8,
            _presence,
            feature_presence,
            _reason,
            active_mask,
            incomp_mat,
            eff_map,
        ) = self._validate_and_stamp_inputs(
            features=features,
            asset_uid=asset_uid,
            market_id=market_id,
            instrument_type=instrument_type,
            session_id=session_id,
            decision_ts_ns=decision_ts_ns,
            public_avail_ts_ns=public_avail_ts_ns,
            label_avail_ts_ns=label_avail_ts_ns,
            matured_at_ts_ns=matured_at_ts_ns,
            supervised_horizon_indices=supervised_horizon_indices,
            declared_presence_i8=declared_presence_i8,
            feature_stream_map=feature_stream_map,
            sanitize_era_absent=sanitize_era_absent,
            prefer_fitted_schema=False,
            allow_pre_1926=allow_pre_1926,
        )
        orig_arr: np.ndarray | None = None
        if origin_session_ts_ns is not None:
            orig_arr = as_checked_int64_1d(
                origin_session_ts_ns,
                "origin_session_ts_ns",
                expected_len=dec.shape[0],
                min_val=self.spec.earliest_ts_ns,
                max_val=MAX_VALID_TS_NS - 1,
            )
            enforce_mode_a_timestamps(
                self.data_mode,
                decision_ts_ns=orig_arr,
                earliest_ts_ns=self.spec.earliest_ts_ns,
            )
            if bool(np.any(orig_arr[active_mask] > dec[active_mask])):
                raise ValueError(
                    "ORIGIN SESSION CLOCK VIOLATION: origin_session_ts_ns > decision_ts_ns"
                )

        # Pass ONLY genuine validated clocks & emitted row eligibility (P1-B1-Add2, P0-2)!
        self.scaler_bank.fit(
            clean_raw,
            sess,
            mkt,
            inst,
            val_start_session=val_start_session,
            presence_i8=feature_presence,
            decision_ts_ns=dec,
            origin_session_ts_ns=orig_arr,
            matured_at_ts_ns=mat_1d,
            val_start_ts_ns=val_start_ts_ns,
            public_avail_ts_ns=pub,
            train_cutoff_ts_ns=train_cutoff_ts_ns,
            fold_calendar=fold_calendar,
            row_eligibility_mask=active_mask,
            incomplete_clock_mask=incomp_mat,
            crypto_midnight_event=crypto_midnight_event,
            allow_pre_1926=allow_pre_1926,
        )
        self.fitted_feature_stream_map = eff_map
        return self

    def ingest_batch(
        self,
        *,
        features: np.ndarray,
        asset_uid: np.ndarray,
        market_id: np.ndarray,
        instrument_type: np.ndarray,
        session_id: np.ndarray,
        decision_ts_ns: np.ndarray,
        public_avail_ts_ns: np.ndarray | None = None,
        label_avail_ts_ns: np.ndarray | None = None,
        matured_at_ts_ns: np.ndarray | None = None,
        supervised_horizon_indices: Sequence[int] | None = None,
        declared_presence_i8: np.ndarray | None = None,
        feature_stream_map: Sequence[int | str] | str | None = None,
        sanitize_era_absent: bool = False,
        apply_scaling: bool = True,
        allow_training_row_transform: bool = False,
        high_density_bundle: HighDensitySourceBundle | None = None,
        require_strict_pit: bool | None = None,
        asset_uid_to_symbol: Mapping[int, str] | None = None,
        symbols: Sequence[str] | None = None,
        allow_pre_1926: bool = False,
    ) -> UnifiedMarketBatch:
        """Validate, stamp ``[ERA_ABSENT]=-1``, FM-8 scale, and attach causal UTC context.

        With ``apply_scaling=True`` every emitted active row must satisfy its partition scaler's
        ``as_of_min_decision_ts_ns`` (New P0-B1-2 & P1-B1-Add2) unless strict boolean
        ``allow_training_row_transform=True`` explicitly declares an in-sample transform, and the
        resolved column schema must equal the schema bound at ``fit_scalers`` (P0-B1-4).

        Opt-in B9 high-density orthogonal public sources enrichment is disabled by default
        (``high_density_bundle=None`` => literal ``0.000e+00`` bit-identical output). When enabled
        via constructor or per-call ``high_density_bundle``, enforces strict Mode A/B agreement
        (``SealViolationError``), strict boolean ``require_strict_pit``, padding safety, and pure
        IEEE FP32/FP64 outputs.
        """
        if not isinstance(allow_training_row_transform, bool):
            raise TypeError(
                "allow_training_row_transform must be strict bool, got "
                f"{type(allow_training_row_transform).__name__}"
            )
        if not isinstance(apply_scaling, bool):
            raise TypeError(
                f"apply_scaling must be strict bool, got {type(apply_scaling).__name__}"
            )
        if require_strict_pit is not None and not isinstance(require_strict_pit, bool):
            raise TypeError(
                "require_strict_pit must be strict bool or None, got "
                f"{type(require_strict_pit).__name__}"
            )
        eff_uid_map = (
            self.asset_uid_to_symbol
            if asset_uid_to_symbol is None
            else _normalize_asset_uid_to_symbol(asset_uid_to_symbol)
        )
        eff_bundle_raw = (
            self.high_density_bundle if high_density_bundle is None else high_density_bundle
        )
        eff_bundle = (
            None
            if eff_bundle_raw is None
            else _validate_high_density_bundle(eff_bundle_raw, self.data_mode)
        )
        eff_strict_pit = (
            self.require_strict_pit if require_strict_pit is None else require_strict_pit
        )
        (
            clean_raw,
            uid,
            mkt,
            inst,
            sess,
            dec,
            pub,
            lbl_full,
            _mat_1d,
            fm8_codes,
            presence,
            feature_presence,
            reason,
            active_mask,
            _incomp_mat,
            eff_map,
        ) = self._validate_and_stamp_inputs(
            features=features,
            asset_uid=asset_uid,
            market_id=market_id,
            instrument_type=instrument_type,
            session_id=session_id,
            decision_ts_ns=decision_ts_ns,
            public_avail_ts_ns=public_avail_ts_ns,
            label_avail_ts_ns=label_avail_ts_ns,
            matured_at_ts_ns=matured_at_ts_ns,
            supervised_horizon_indices=supervised_horizon_indices,
            declared_presence_i8=declared_presence_i8,
            feature_stream_map=feature_stream_map,
            sanitize_era_absent=sanitize_era_absent,
            prefer_fitted_schema=True,
            allow_pre_1926=allow_pre_1926,
        )

        if self.fitted_feature_stream_map is not None and eff_map != self.fitted_feature_stream_map:
            raise ValueError(
                "FEATURE SCHEMA MISMATCH: ingest feature_stream_map "
                f"{eff_map} != schema bound at fit_scalers {self.fitted_feature_stream_map}"
            )
        scaled: np.ndarray | None = None
        if apply_scaling:
            if not self.scaler_bank.is_fitted or self.fitted_feature_stream_map is None:
                raise RuntimeError(
                    "Unified2DatasetTape.fit_scalers() must be called before "
                    "ingest_batch(apply_scaling=True)"
                )
            scaled = self.scaler_bank.transform(
                clean_raw,
                mkt,
                inst,
                presence_i8=feature_presence,
                decision_ts_ns=dec,
                allow_training_row_transform=allow_training_row_transform,
                row_eligibility_mask=active_mask,
            )

        # P0-B1-4 & P2-2 (Pass 7A): query UTC bridge strictly on active utc_ok rows so zero-padded
        # SoA padding rows (asset_uid=-1, market_id=0) receive exact 0.0 / ERA_ABSENT without crash.
        utc_pres = presence[:, STREAM_CROSS_MARKET_UTC]
        utc_ok = active_mask & (utc_pres >= 0)
        n_rows = clean_raw.shape[0]
        ctx_feats = np.zeros((n_rows, CONTEXT_FEATURE_DIM), dtype=np.float64)
        ctx_pres = np.full(
            (n_rows, len(CONTEXT_MARKET_SLOT_ORDER)), np.int8(ERA_ABSENT), dtype=np.int8
        )
        if bool(np.any(utc_ok)):
            ok_feats, ok_pres, _ok_reasons = self.context_bridge.query_batch(
                mkt[utc_ok], dec[utc_ok]
            )
            ctx_feats[utc_ok] = ok_feats
            ctx_pres[utc_ok] = np.minimum(ok_pres, utc_pres[utc_ok, None]).astype(
                np.int8, copy=False
            )
        e_law = build_institutional_law_conditioning(mkt, active_mask=active_mask)
        validated_symbols = _validate_row_symbols(symbols, n_rows)

        batch_meta: dict[str, Any] = {
            "dataset_id": self.dataset_id.value,
            "data_mode": self.data_mode.name,
            "n_rows": int(clean_raw.shape[0]),
            "n_active_rows": int(np.sum(active_mask)),
            "fm8_partitions": sorted(int(c) for c in np.unique(fm8_codes).tolist() if int(c) >= 0),
        }
        hd_aligned: HighDensityAlignedResult | None = None
        if eff_bundle is not None:
            hd_aligned = _align_high_density_to_rows(
                eff_bundle,
                dataset_id=self.dataset_id,
                data_mode=self.data_mode,
                decision_ts_ns=dec,
                market_id=mkt,
                instrument_type=inst,
                asset_uid=uid,
                active_mask=active_mask,
                require_strict_pit=eff_strict_pit,
                asset_uid_to_symbol=eff_uid_map,
                symbols=validated_symbols,
            )
            batch_meta["high_density_bundle_sha256"] = hd_aligned.provenance_manifest[
                "bundle_sha256"
            ]
            batch_meta["high_density_n_features"] = len(hd_aligned.feature_names)
            batch_meta["high_density_require_strict_pit"] = eff_strict_pit

        return UnifiedMarketBatch(
            dataset_id=self.dataset_id,
            data_mode=self.data_mode,
            raw_features=clean_raw,
            scaled_features=scaled,
            cross_market_context=ctx_feats,
            cross_market_presence_i8=ctx_pres,
            institutional_law_features=e_law,
            asset_uid=uid,
            market_id=mkt,
            instrument_type=inst,
            session_id=sess,
            decision_ts_ns=dec,
            public_avail_ts_ns=pub,
            label_avail_ts_ns=lbl_full,
            fm8_partition_id=fm8_codes,
            presence_i8=presence,
            feature_presence_i8=feature_presence,
            absent_reason_i16=reason,
            active_mask=active_mask,
            metadata=batch_meta,
            high_density_aligned=hd_aligned,
        )
