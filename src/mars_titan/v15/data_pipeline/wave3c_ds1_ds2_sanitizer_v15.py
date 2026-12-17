"""Wave 3C Unified DS1 (1926-1999) & DS2 (2000-2020) Causal Sanitizer & Tier-(a) 300% Rescue.

Implements ``DS1_DS2_Sanitizer_V15`` unifying:
  - Pilar A.2 (`ds1_ds2_numeric_hygiene_and_signal_rescue.md`, #781): 6-stage strictly causal
    (<= t) numeric OHLCV/volume/split/bad-tick/flat-bar/stale-close sanitizer + DS1 8-layer
    schema/scale/inverted-vol collision cure.
  - Pilar A.1 (`ds1_ds2_rescue_and_cleaning_300pct_plan.md`, #795): Tier-(a) 100% INV-85-R2-passing
    entity/exchange/board/price-limit/subchannel rescues across US, CN, CRYPTO, and DS1 (US/CN),
    ready to feed Pilar B's 64B-aligned SHA-256 `.v15b` mmap cache.

Hard Invariants Enforced (Fail-Closed, Zero Bare Asserts, Zero Top-Level Torch):
  1. Pre-materialization temporal seals: ZERO Mode B (>= 19723), ZERO EVAL (> 18627 in discovery),
     ZERO 2006-2009 Confirmation Reserve (13149..14609), ZERO `scaler_train.json`, ZERO
     quarantined survivor-biased per-asset US/CN intraday or US QuantMind CSR or 20-symbol crypto
     per-symbol funding.
  2. Strict <= t causality: 0-ULP prefix cut-test invariance on every emitted feature tensor.
  3. 0-ULP reversibility when `enabled=False` (literal no-op after seal validation).
  4. Strict IEEE-754 FP64 internal accumulation -> FP32 emitted features (0 TF32/BF16/FP16/FP8).
  5. 100% INV-85-R2 symmetry: split-invariant sanitized `dollar_vol_raw` cures all 52,878 DELISTED
     `vol_adj` inflation cells; bans provenance `quality_flags_u16` bits {0, 5, 7, 8, 14, 15} and
     raw `AMEX` tokens; preserves 100% of genuine bankruptcy/delisting outcomes (`bit 12`).
  6. O(N) streaming memory <= 25 MiB at N = 15,300 assets.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from array import array
from collections import deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Immutable Seal Constants & Canonical Registries
# ---------------------------------------------------------------------------

SANITIZER_VERSION: str = "DS1_DS2_Sanitizer_V15.3"
INT64_MIN: int = -(1 << 63)
INT64_MAX: int = (1 << 63) - 1
CN_STATUTORY_DERIVED_SOURCE_NAME: str = "cninfo_statutory_4ch_inv85_verified"
TRAIN_END_EPOCH_DAY: int = 17149  # 2016-12-30 (Mode-A train cutoff)

MODE_B_EPOCH_DAY: int = 19723  # 2024-01-01 (strictly forbidden)
DEV_END_EPOCH_DAY: int = 18627  # 2020-12-31 (discovery ceiling; >18627 is EVAL)
RESERVE_START_EPOCH_DAY: int = 13149  # 2006-01-01 (2006-2009 Confirmation Reserve start)
RESERVE_END_EPOCH_DAY: int = 14609  # 2009-12-31 (2006-2009 Confirmation Reserve end)
DS1_END_EPOCH_DAY: int = 10956  # 1999-12-31 (pre-2000 Century boundary)

CN_DS1_10PCT_LIMIT_EPOCH_DAY: int = 9846  # 1996-12-16 (SSE/SZSE +/-10% limit introduced)
CN_QUANTMIND_STATUTORY_START_EPOCH_DAY: int = 14610  # 2010-01-04 (CN statutory CSR start)
CN_CHINEXT_20PCT_EPOCH_DAY: int = 18498  # 2020-08-24 (ChiNext +/-10% -> +/-20% reform)
US_FINRA_REGSHO_START_EPOCH_DAY: int = 17744  # 2018-08-01 (local FINRA RegSHO start)

# FM-8 Partition IDs for DS1 hard separation (never pool portfolios with single stocks)
FM8_DS1_US_SINGLE_STOCK: int = 101
FM8_DS1_US_CRSP_PORTFOLIO_68: int = 102
FM8_DS1_CN_SINGLE_STOCK: int = 201

# Verified 68 Ken French CRSP portfolio legacy_asset_ids in US_1926_CENTURY
DS1_US_CRSP_PORTFOLIO_IDS: frozenset[int] = frozenset(range(15400, 15468))

# DS1 empty/zero-width or bit-identical SHA-duplicate `.npy` keys to skip (zero I/O waste)
DS1_SKIP_EMPTY_AND_DUP_KEYS: frozenset[str] = frozenset(
    {
        "adv_usd",
        "charts",
        "dollar_vol_raw",
        "fundamentals",
        "high_snr_context",  # 52/52 bit-identical to exposures
        "is_crypto",
        "is_investable_liq",
        "is_microcap_spike_flag",
        "macro",  # zero-width in per-row storage (broadcast separately)
        "modality_age",
        "modality_mask",
        "news",
        "physics_v4",  # 52/52 bit-identical to prices
        "price_raw",
        "rmt_loadings",
        "vol_raw",
    }
)

# Quality-flag bits (`quality_flags_u16`)
QF_BIT_PARTIAL_NAN_REPAIRED: int = 0
QF_BIT_ZERO_LOW_REPAIRED: int = 1
QF_BIT_ZERO_OPEN_REPAIRED: int = 2
QF_BIT_HL_SWAPPED: int = 3
QF_BIT_DECIMAL_SHIFT_QUARANTINED: int = 4
QF_BIT_CORRUPT_OPEN_CLAMP: int = 5
QF_BIT_CORRUPT_CLOSE_CLAMP: int = 6
QF_BIT_ENVELOPE_LOW_EXTEND: int = 7
QF_BIT_ENVELOPE_HIGH_EXTEND: int = 8
QF_BIT_BAD_TICK_LOW_VOL: int = 9
QF_BIT_UNADJUSTED_SPLIT_CANDIDATE: int = 10
QF_BIT_GENUINE_SHOCK: int = 11
QF_BIT_BANKRUPTCY_DELIST_PRESERVED: int = 12
QF_BIT_PENNY_TAIL: int = 13
QF_BIT_BOTH_OC_OUTSIDE_RANGE: int = 14
QF_BIT_UNPHYSICAL_QUOTE_QUARANTINED: int = 15

# 100% DELISTED-only provenance bits (0 BASE vs 132,835 DELISTED!) — HARD INV-85-R2 BAN as features
BANNED_QF_PROVENANCE_BITS: tuple[int, ...] = (0, 5, 7, 8, 14, 15)
BANNED_QF_PROVENANCE_MASK: int = sum(1 << b for b in BANNED_QF_PROVENANCE_BITS)  # 0xC1A1 = 49569

# Provably non-executable quote/split bits for target scrubbing (NEVER includes bit 12 bankruptcy!)
NONEXEC_CORRUPT_TARGET_QF_MASK: int = (
    (1 << QF_BIT_DECIMAL_SHIFT_QUARANTINED)
    | (1 << QF_BIT_UNADJUSTED_SPLIT_CANDIDATE)
    | (1 << QF_BIT_UNPHYSICAL_QUOTE_QUARANTINED)
)

# Canonical corporate split ratios (forward & reverse)
CANONICAL_SPLIT_FACTORS: tuple[float, ...] = (
    2.0,
    3.0,
    4.0,
    5.0,
    6.0,
    8.0,
    10.0,
    12.0,
    15.0,
    20.0,
    25.0,
    30.0,
    40.0,
    50.0,
    100.0,
)
ALL_SPLIT_RATIOS: tuple[float, ...] = CANONICAL_SPLIT_FACTORS + tuple(
    1.0 / q for q in CANONICAL_SPLIT_FACTORS
)

# Tier-(a) CN Statutory-Only QuantMind channels (100% INV-85-R2 PASS: cov_ratio 0.893-0.985)
CN_STATUTORY_QM_CHANNELS: tuple[str, ...] = (
    "raw_qm_filing_8k_disclosure_intensity",
    "raw_qm_earnings_surprise_intensity",
    "raw_qm_mna_distress_intensity",
    "raw_qm_regulatory_policy_shock_intensity",
)
# Biased broker/media/signed CN QuantMind channels — HARD ZERO-MASKED
CN_BANNED_QM_CHANNELS: frozenset[str] = frozenset(
    {
        "raw_qm_earnings_surprise_signed",
        "z_qm_earnings_surprise_signed",
        "raw_qm_sentiment_dispersion",
        "z_qm_sentiment_dispersion",
        "raw_qm_net_materiality_sentiment",
        "z_qm_net_materiality_sentiment",
        "raw_qm_mna_distress_signed",
        "z_qm_mna_distress_signed",
        "raw_qm_decay_sentiment_1d",
        "z_qm_decay_sentiment_1d",
        "raw_qm_decay_sentiment_5d",
        "z_qm_decay_sentiment_5d",
        "raw_qm_decay_sentiment_21d",
        "z_qm_decay_sentiment_21d",
        "raw_qm_decay_attention_5d",  # must be causally re-synthesized from 4 statutory channels
        "raw_qm_decay_attention_21d",
    }
)

# Forbidden post-event mutable Eastmoney columns (must never appear in sanitized PIT inputs)
FORBIDDEN_EASTMONEY_POST_EVENT_COLS: frozenset[str] = frozenset(
    {
        "REPURPROGRESS",
        "FINISHDATE",
        "RCHANGE1DCP",
        "RCHANGE20DC",
        "NEWPRICE",
        "ZSZ",
        "REPURNUM",
        "REPURAMOUNT",
    }
)

# US 3-Bucket deterministic exchange codes (eliminating raw AMEX 0.0000 survivorship oracle)
US_EXCH_UNKNOWN_OR_OTC: int = 0
US_EXCH_NYSE_AMEX_LISTED: int = 1
US_EXCH_NASDAQ_LISTED: int = 2

# CN 6-digit deterministic board codes
CN_BOARD_SSE_MAIN_10PCT: int = 1
CN_BOARD_SSE_STAR_20PCT: int = 2
CN_BOARD_SZSE_MAIN_10PCT: int = 3
CN_BOARD_SZSE_CHINEXT_20PCT: int = 4
CN_BOARD_BSE_30PCT: int = 5

# Crypto instrument codes
CRYPTO_TYPE_SPOT: int = 1
CRYPTO_TYPE_PERP: int = 2

# Hard-quarantined path/source patterns evaluated on delimiter-normalized lowercase tokens
# UNCONDITIONALLY BEFORE any market exemption!
_UNCONDITIONAL_BANNED_NORM_REGEX = re.compile(
    r"(?:^|_)(?:"
    r"scaler_train|"
    r"mode_?b(?:20\d\d)?|"
    r"sector_taxonomy|"
    r"rescued|"
    r"quantmind|"
    r"funding_per_symbol|"
    r"binance_um_funding_per_symbol|"
    r"20sym"
    r")(?:_|$)"
)
_INTRADAY_V2_NORM_REGEX = re.compile(r"(?:^|_)intraday_(?:10tf|traj)_v2(?:_|$)")
_CRYPTO_RAW_BLOCK_EXEMPT_REGEX = re.compile(
    r"(?:^|/)blocks/crypto/intraday_(?:10tf|traj)_v2(?:/|$)"
)


# ---------------------------------------------------------------------------
# Explicit Fail-Closed Exceptions
# ---------------------------------------------------------------------------


class SanitizerSealBreachError(ValueError):
    """Raised before materialization on any Mode-B, EVAL, Reserve, or source-seal breach."""


class SanitizerInvarianceError(ValueError):
    """Raised on INV-85-R2 symmetry, causality, or schema contract violations."""


# ---------------------------------------------------------------------------
# Seal & Source Validators (Executed Pre-Materialization!)
# ---------------------------------------------------------------------------


def iso_date_to_epoch_day(iso_str: str) -> int:
    """Convert YYYY-MM-DD string to integer days since 1970-01-01."""
    d = date.fromisoformat(str(iso_str).strip()[:10])
    return int((d - date(1970, 1, 1)).days)


def _epoch_day_to_iso(d_i: int) -> str:
    """Convert epoch day integer to canonical YYYY-MM-DD ISO string."""
    return (date(1970, 1, 1) + timedelta(days=int(d_i))).isoformat()


def _one_year_ago_epoch_day(d_i: int) -> int:
    """Exact calendar anniversary 1 year prior (365d non-leap, 366d across Feb 29)."""
    cur = date(1970, 1, 1) + timedelta(days=int(d_i))
    try:
        prev_yr = cur.replace(year=cur.year - 1)
    except ValueError:
        prev_yr = date(cur.year - 1, 2, 28)
    return int((prev_yr - date(1970, 1, 1)).days)


def validate_epoch_day_seal(
    day_int: int,
    *,
    max_allowed_epoch_day: int = DEV_END_EPOCH_DAY,
    enforce_discovery_seal: bool = True,
    forbid_reserve: bool = True,
    context: str = "session",
) -> int:
    """Fail-closed temporal seal check executed BEFORE touching any data tensor.

    Unconditionally enforces Mode-B (< 19723), Discovery EVAL (<= 18627), and
    2006-2009 Confirmation Reserve (!in [13149, 14609]) seals regardless of kwargs.
    """
    _ = (enforce_discovery_seal, forbid_reserve)  # retained for signature compatibility only
    if isinstance(day_int, np.ma.MaskedArray) or day_int is np.ma.masked:
        raise SanitizerSealBreachError(f"MASKED_EPOCH_DAY_FORBIDDEN({context}): {day_int!r}")
    if isinstance(max_allowed_epoch_day, np.ma.MaskedArray) or (
        max_allowed_epoch_day is np.ma.masked
    ):
        raise SanitizerSealBreachError(
            f"MASKED_MAX_EPOCH_DAY_FORBIDDEN({context}): {max_allowed_epoch_day!r}"
        )
    if isinstance(day_int, (bool, np.bool_)) or not isinstance(day_int, (int, np.integer)):
        raise SanitizerSealBreachError(f"INVALID_EPOCH_DAY({context}): {day_int!r}")
    if isinstance(max_allowed_epoch_day, (bool, np.bool_)) or not isinstance(
        max_allowed_epoch_day, (int, np.integer)
    ):
        raise SanitizerSealBreachError(
            f"INVALID_MAX_EPOCH_DAY({context}): {max_allowed_epoch_day!r}"
        )
    d_i = int(day_int)
    max_d = int(max_allowed_epoch_day)
    if d_i <= INT64_MIN or d_i > INT64_MAX:
        raise SanitizerSealBreachError(f"INT64_RANGE_EPOCH_DAY({context}): {d_i!r}")
    if max_d <= INT64_MIN or max_d > INT64_MAX:
        raise SanitizerSealBreachError(f"INT64_RANGE_MAX_EPOCH_DAY({context}): {max_d!r}")

    if max_d >= MODE_B_EPOCH_DAY:
        raise SanitizerSealBreachError(
            f"MODE_B_SEAL_BREACH({context}): max_allowed_epoch_day={max_d} >= {MODE_B_EPOCH_DAY}"
        )
    if max_d > DEV_END_EPOCH_DAY:
        raise SanitizerSealBreachError(
            f"DISCOVERY_SEAL_BREACH({context}): max_allowed_epoch_day={max_d} > {DEV_END_EPOCH_DAY}"
        )
    if d_i >= MODE_B_EPOCH_DAY:
        raise SanitizerSealBreachError(
            f"MODE_B_SEAL_BREACH({context}): day_int={d_i} >= {MODE_B_EPOCH_DAY}"
        )
    effective_cap = min(max_d, DEV_END_EPOCH_DAY)
    if d_i > effective_cap:
        tag = "DISCOVERY_SEAL_BREACH" if d_i > DEV_END_EPOCH_DAY else "MAX_DAY_SEAL_BREACH"
        raise SanitizerSealBreachError(f"{tag}({context}): day_int={d_i} > {effective_cap}")
    if RESERVE_START_EPOCH_DAY <= d_i <= RESERVE_END_EPOCH_DAY:
        raise SanitizerSealBreachError(
            f"RESERVE_SEAL_BREACH({context}): day_int={d_i} in "
            f"[{RESERVE_START_EPOCH_DAY}, {RESERVE_END_EPOCH_DAY}]"
        )
    return d_i


def _validate_float_1d(arr_like: Any, expected_len: int, label: str) -> np.ndarray:
    """Strictly require 1D array of exact length `expected_len` (no MaskedArray or `(1, N)`)."""
    if isinstance(arr_like, np.ma.MaskedArray):
        raise ValueError(f"MASKED_ARRAY_FORBIDDEN({label}): np.ma.MaskedArray not allowed")
    raw = np.asarray(arr_like)
    if raw.ndim != 1 or raw.shape[0] != expected_len:
        raise ValueError(f"{label} must be 1D of length {expected_len}, got shape={raw.shape}")
    if raw.dtype == np.bool_ or raw.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"{label} must be numeric float/int, got dtype={raw.dtype}")
    return raw.astype(np.float64, copy=True)


def _validate_int_1d(
    arr_like: Any,
    expected_len: int,
    label: str,
    *,
    forbid_nat: bool = False,
) -> np.ndarray:
    """Strictly validate 1D integer array (rejects MaskedArray, bool, float/NaN, overflow, NaT)."""
    if isinstance(arr_like, np.ma.MaskedArray):
        raise ValueError(f"MASKED_ARRAY_FORBIDDEN({label}): np.ma.MaskedArray not allowed")
    if isinstance(arr_like, Sequence) and not isinstance(arr_like, (str, bytes, np.ndarray)):
        for x in arr_like:
            if isinstance(x, (bool, np.bool_)) or x is np.ma.masked:
                raise ValueError(f"INVALID_INT_ARRAY({label}): forbidden element {x!r}")
    raw = np.asarray(arr_like)
    if raw.ndim != 1 or raw.shape[0] != expected_len:
        raise ValueError(f"{label} must be 1D of length {expected_len}, got shape={raw.shape}")
    if raw.dtype.kind not in ("i", "u"):
        raise ValueError(f"INVALID_INT_ARRAY({label}): expected integer dtype, got {raw.dtype}")
    if raw.dtype.kind == "u" and np.any(raw > np.uint64(INT64_MAX)):
        raise ValueError(f"INVALID_INT_ARRAY({label}): unsigned integer exceeds int64 max")
    out = raw.astype(np.int64, copy=True)
    if forbid_nat and np.any(out == np.int64(INT64_MIN)):
        raise ValueError(f"INVALID_NAT_TIMESTAMP({label}): INT64_MIN (NaT) forbidden")
    return out


def _validate_u16_1d(arr_like: Any, expected_len: int, label: str) -> np.ndarray:
    """Strictly validate 1D uint16 flags in [0, 65535] (rejects MaskedArray, bool, negative)."""
    if isinstance(arr_like, np.ma.MaskedArray):
        raise ValueError(f"MASKED_ARRAY_FORBIDDEN({label}): np.ma.MaskedArray not allowed")
    if isinstance(arr_like, Sequence) and not isinstance(arr_like, (str, bytes, np.ndarray)):
        for x in arr_like:
            if isinstance(x, (bool, np.bool_)) or x is np.ma.masked:
                raise ValueError(f"INVALID_UINT16_ARRAY({label}): forbidden element {x!r}")
    raw = np.asarray(arr_like)
    if raw.ndim != 1 or raw.shape[0] != expected_len:
        raise ValueError(f"{label} must be 1D of length {expected_len}, got shape={raw.shape}")
    if raw.dtype.kind not in ("i", "u"):
        raise ValueError(f"{label} must be integer dtype, got dtype={raw.dtype}")
    if raw.dtype.kind == "i" and np.any(raw < 0):
        raise ValueError(f"INVALID_UINT16_RANGE({label}): negative quality flag forbidden")
    if np.any(raw > 65535):
        raise ValueError(f"INVALID_UINT16_RANGE({label}): quality flag exceeds 65535")
    return raw.astype(np.uint16, copy=False)


def _validate_int_scalar_ts_ns(val: Any, label: str) -> int:
    """Strictly validate scalar integer nanosecond timestamp (rejects MaskedArray, bool, NaT)."""
    if isinstance(val, np.ma.MaskedArray) or val is np.ma.masked:
        raise ValueError(f"MASKED_TIMESTAMP_FORBIDDEN({label}): {val!r}")
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"INVALID_TIMESTAMP_NS({label}): expected integer, got {val!r}")
    iv = int(val)
    if iv <= INT64_MIN or iv > INT64_MAX:
        raise ValueError(f"INVALID_TIMESTAMP_NS({label}): NaT or out of int64 range: {val!r}")
    return iv


def _validate_bool_mask_1d(arr_like: Any, expected_len: int, label: str) -> np.ndarray:
    """Strictly convert 1D bool or exact {0, 1} mask; reject MaskedArray/NaN/Inf/non-binary."""
    if isinstance(arr_like, np.ma.MaskedArray):
        raise ValueError(f"MASKED_ARRAY_FORBIDDEN({label}): np.ma.MaskedArray not allowed")
    raw = np.asarray(arr_like)
    if raw.ndim != 1 or raw.shape[0] != expected_len:
        raise ValueError(f"{label} must be 1D of length {expected_len}, got shape={raw.shape}")
    if raw.dtype == np.bool_:
        return raw.copy()
    if raw.dtype.kind in ("i", "u"):
        if np.any((raw != 0) & (raw != 1)):
            raise ValueError(
                f"INVALID_BOOL_MASK({label}): integer mask contains values outside {{0, 1}}"
            )
        return raw.astype(bool)
    if raw.dtype.kind == "f":
        if not np.all(np.isfinite(raw)):
            raise ValueError(f"INVALID_BOOL_MASK({label}): float mask contains NaN/Inf")
        if np.any((raw != 0.0) & (raw != 1.0)):
            raise ValueError(
                f"INVALID_BOOL_MASK({label}): float mask contains values outside {{0, 1}}"
            )
        return raw.astype(bool)
    raise ValueError(f"INVALID_BOOL_MASK({label}): unsupported dtype={raw.dtype}")


def _validate_bool_mask_2d(
    arr_like: Any, expected_shape: tuple[int, int], label: str
) -> np.ndarray:
    """Strictly convert 2D bool or exact {0, 1} mask; reject MaskedArray/NaN/Inf/non-binary."""
    if isinstance(arr_like, np.ma.MaskedArray):
        raise ValueError(f"MASKED_ARRAY_FORBIDDEN({label}): np.ma.MaskedArray not allowed")
    raw = np.asarray(arr_like)
    if raw.ndim != 2 or raw.shape != expected_shape:
        raise ValueError(f"{label} must be 2D of shape {expected_shape}, got {raw.shape}")
    if raw.dtype == np.bool_:
        return raw.copy()
    if raw.dtype.kind in ("i", "u"):
        if np.any((raw != 0) & (raw != 1)):
            raise ValueError(
                f"INVALID_BOOL_MASK({label}): integer mask contains values outside {{0, 1}}"
            )
        return raw.astype(bool)
    if raw.dtype.kind == "f":
        if not np.all(np.isfinite(raw)):
            raise ValueError(f"INVALID_BOOL_MASK({label}): float mask contains NaN/Inf")
        if np.any((raw != 0.0) & (raw != 1.0)):
            raise ValueError(
                f"INVALID_BOOL_MASK({label}): float mask contains values outside {{0, 1}}"
            )
        return raw.astype(bool)
    raise ValueError(f"INVALID_BOOL_MASK({label}): unsupported dtype={raw.dtype}")


def validate_epoch_days_array_seal(
    day_ints: Sequence[int] | np.ndarray,
    *,
    max_allowed_epoch_day: int = DEV_END_EPOCH_DAY,
    enforce_discovery_seal: bool = True,
    forbid_reserve: bool = True,
    require_strictly_increasing: bool = False,
    context: str = "batch",
) -> np.ndarray:
    """Validate an integer array of epoch days BEFORE materializing any feature arrays."""
    if isinstance(day_ints, np.ma.MaskedArray):
        raise SanitizerSealBreachError(
            f"MASKED_EPOCH_DAYS_FORBIDDEN({context}): np.ma.MaskedArray not allowed"
        )
    if isinstance(day_ints, Sequence) and not isinstance(day_ints, (str, bytes, np.ndarray)):
        for x in day_ints:
            if isinstance(x, (bool, np.bool_)) or x is np.ma.masked:
                raise SanitizerSealBreachError(
                    f"NON_INTEGER_EPOCH_DAYS({context}): forbidden element {x!r}"
                )
    raw = np.asarray(day_ints)
    if raw.size == 0:
        raise SanitizerSealBreachError(f"EMPTY_DAYS({context}): day_ints must be non-empty")
    if raw.ndim != 1:
        raise SanitizerSealBreachError(
            f"INVALID_DAYS_SHAPE({context}): expected 1D day_ints, got shape={raw.shape}"
        )
    if raw.dtype.kind not in ("i", "u"):
        raise SanitizerSealBreachError(
            f"NON_INTEGER_EPOCH_DAYS({context}): expected integer dtype, got {raw.dtype}"
        )
    if raw.dtype.kind == "u" and np.any(raw > np.uint64(INT64_MAX)):
        raise SanitizerSealBreachError(
            f"INT64_OVERFLOW_EPOCH_DAYS({context}): unsigned value exceeds int64 max"
        )
    days = raw.astype(np.int64, copy=False)
    prev: int | None = None
    for d in days.tolist():
        di = validate_epoch_day_seal(
            int(d),
            max_allowed_epoch_day=max_allowed_epoch_day,
            enforce_discovery_seal=enforce_discovery_seal,
            forbid_reserve=forbid_reserve,
            context=context,
        )
        if require_strictly_increasing and prev is not None and di <= prev:
            raise SanitizerSealBreachError(
                f"NON_MONOTONIC_DAYS({context}): day_int={di} <= prev={prev}"
            )
        prev = di
    return days


def validate_source_path_allowlist(path_or_name: str | Path, *, market: str = "US") -> str:
    """Fail-closed source validator blocking scaler_train, Mode-B, traversal, and Tier-(c) tables.

    Empty paths, `..` traversal, and delimiter-normalized unconditional bans (`scaler_train`,
    `mode_b`, `sector_taxonomy`, `rescued`, raw `quantmind`, `funding_per_symbol`, `20sym`) are
    ALWAYS evaluated BEFORE any market-specific exemption.
    """
    s = str(path_or_name).replace("\\", "/")
    mkt = str(market).upper().strip()
    if not s.strip():
        raise SanitizerSealBreachError(f"EMPTY_SOURCE_PATH({mkt}): {s!r}")
    if ".." in [seg for seg in s.split("/") if seg]:
        raise SanitizerSealBreachError(f"PATH_TRAVERSAL_FORBIDDEN({mkt}): {s!r}")
    s_low = s.lower()
    s_norm = re.sub(r"[^a-z0-9]+", "_", s_low).strip("_")
    if _UNCONDITIONAL_BANNED_NORM_REGEX.search(s_norm):
        raise SanitizerSealBreachError(f"BANNED_TIER_C_OR_MODE_B_SOURCE({mkt}): {s!r}")
    if _INTRADAY_V2_NORM_REGEX.search(s_norm):
        if mkt == "CRYPTO" and _CRYPTO_RAW_BLOCK_EXEMPT_REGEX.search(s_low):
            # CRYPTO 431/431 raw .npy blocks are Tier-(a) PASS (bans & traversal already checked!)
            return s
        raise SanitizerSealBreachError(f"BANNED_INTRADAY_V2_SOURCE({mkt}): {s!r}")
    return s


# ---------------------------------------------------------------------------
# Pure-FP64 Exact Math Utilities (Zero SciPy / Zero Torch Dependencies)
# ---------------------------------------------------------------------------


def _ndtri_acklam_fp64(p: np.ndarray) -> np.ndarray:
    """Acklam's rational approximation to standard normal quantile Phi^{-1}(p) in strict FP64.

    Relative error < 1.15e-9 across (0, 1). Deterministic across all platforms.
    """
    p64 = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    out = np.empty_like(p64, dtype=np.float64)

    lo = p64 < p_low
    if np.any(lo):
        q = np.sqrt(-2.0 * np.log(p64[lo]))
        num = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        den = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        out[lo] = num / den

    mid = (~lo) & (p64 <= p_high)
    if np.any(mid):
        q = p64[mid] - 0.5
        r = q * q
        num = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        den = ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        out[mid] = num / den

    hi = p64 > p_high
    if np.any(hi):
        q = np.sqrt(-2.0 * np.log(1.0 - p64[hi]))
        num = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        den = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        out[hi] = -(num / den)

    return out


def blom_normal_scores_1d(
    values: np.ndarray,
    valid_mask: np.ndarray | None = None,
    *,
    clip_val: float = 4.0,
) -> np.ndarray:
    """Exact tie-averaged cross-sectional Blom normal scores in FP64 -> FP32.

    For `n_valid` valid entries, computes tie-averaged 1-based ranks `r_i` and maps
    `u_i = (r_i - 3/8) / (n_valid + 1/4)` through `Phi^{-1}(u_i)` clipped to `[-clip_val, clip]`.
    Invalid entries receive exact `0.0`.
    """
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    n = int(v.shape[0])
    out = np.zeros((n,), dtype=np.float64)
    if n == 0:
        return out.astype(np.float32)
    mask = (
        np.isfinite(v)
        if valid_mask is None
        else (np.asarray(valid_mask, dtype=bool) & np.isfinite(v))
    )
    idx = np.flatnonzero(mask)
    m = int(idx.size)
    if m < 2:
        return out.astype(np.float32)

    sub = v[idx]
    order = np.argsort(sub, kind="mergesort")
    sorted_v = sub[order]
    # Exact tie-averaged 1-based ranks (O(M))
    ranks = np.empty((m,), dtype=np.float64)
    i = 0
    while i < m:
        j = i + 1
        while j < m and sorted_v[j] == sorted_v[i]:
            j += 1
        avg_rank = 0.5 * (float(i + 1) + float(j))
        ranks[order[i:j]] = avg_rank
        i = j

    u = (ranks - 0.375) / (float(m) + 0.25)
    scores = np.clip(_ndtri_acklam_fp64(u), -float(clip_val), float(clip_val))
    out[idx] = scores
    return out.astype(np.float32)


def _splitmix64_hash_array(asset_ids: np.ndarray, epoch: int) -> np.ndarray:
    """Deterministic uint64 SplitMix64 mixer for unbiased DS1 subsampling (zero RNG state)."""
    x = np.asarray(asset_ids, dtype=np.uint64) ^ np.uint64(
        (int(epoch) + 1) * 0x9E3779B97F4A7C15 & 0xFFFFFFFFFFFFFFFF
    )
    x = (x + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    x = ((x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    x = ((x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    return x ^ (x >> np.uint64(31))


def strip_banned_qf_provenance_bits(qf_u16: np.ndarray) -> tuple[np.ndarray, int]:
    """Strip 100%-DELISTED provenance bits {0, 5, 7, 8, 14, 15} from `quality_flags_u16`."""
    if isinstance(qf_u16, np.ma.MaskedArray):
        raise ValueError("MASKED_ARRAY_FORBIDDEN(qf_u16): np.ma.MaskedArray not allowed")
    raw = np.asarray(qf_u16)
    if raw.dtype.kind not in ("i", "u"):
        raise ValueError(f"qf_u16 must be integer dtype, got dtype={raw.dtype}")
    if raw.dtype.kind == "i" and np.any(raw < 0):
        raise ValueError("INVALID_UINT16_RANGE(qf_u16): negative quality flag forbidden")
    if np.any(raw > 65535):
        raise ValueError("INVALID_UINT16_RANGE(qf_u16): quality flag exceeds 65535")
    arr = raw.astype(np.uint16, copy=False)
    had_banned = (arr & np.uint16(BANNED_QF_PROVENANCE_MASK)) != 0
    n_stripped = int(np.count_nonzero(had_banned))
    cleaned = (arr & np.uint16(~BANNED_QF_PROVENANCE_MASK & 0xFFFF)).astype(np.uint16)
    return cleaned, n_stripped


def _oriented_mw_auc_fp64(a_vals: np.ndarray, b_vals: np.ndarray) -> float:
    """Exact tie-safe oriented Mann-Whitney U AUC in [0.5, 1.0] in strict FP64."""
    combined = np.concatenate([a_vals, b_vals])
    order = np.argsort(combined, kind="mergesort")
    s_vals = combined[order]
    m = int(combined.size)
    ranks = np.empty((m,), dtype=np.float64)
    i = 0
    while i < m:
        j = i + 1
        while j < m and s_vals[j] == s_vals[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (float(i + 1) + float(j))
        i = j
    n1 = float(a_vals.size)
    n0 = float(b_vals.size)
    u1 = float(np.sum(ranks[: a_vals.size])) - 0.5 * n1 * (n1 + 1.0)
    raw_auc = u1 / (n1 * n0)
    return float(max(raw_auc, 1.0 - raw_auc))


def compute_cmh_symmetry_audit(
    obs_mask_tn: np.ndarray,
    cohort_is_base_n: np.ndarray,
    active_mask_tn: np.ndarray | None = None,
) -> dict[str, float | bool]:
    """Compute session-stratified CMH coverage ratio, gap, and asset-rate AUC (INV-85-R2).

    Matches Bryzgalova et al. (2025) / canonical INV-85-A (session-wise ABS-before-sum
    `cmh_gap <= 0.05` AND session-wise `cov_ratio >= 0.80`) and INV-85-B (`AUC <= 0.75`).
    Fails closed when cohorts are unidentifiable.
    """
    obs_raw = np.asarray(obs_mask_tn)
    if obs_raw.ndim != 2:
        raise SanitizerInvarianceError(f"Expected 2D [T, N] obs_mask, got shape={obs_raw.shape}")
    obs = _validate_bool_mask_2d(obs_mask_tn, obs_raw.shape, "obs_mask_tn")
    _t_len, n_assets = obs.shape
    is_base = _validate_bool_mask_1d(cohort_is_base_n, n_assets, "cohort_is_base_n")
    act = (
        np.ones_like(obs, dtype=bool)
        if active_mask_tn is None
        else _validate_bool_mask_2d(active_mask_tn, obs.shape, "active_mask_tn")
    )

    obs_act = obs & act
    n_b_t = np.sum(act[:, is_base], axis=1, dtype=np.float64)
    n_d_t = np.sum(act[:, ~is_base], axis=1, dtype=np.float64)
    valid_t = (n_b_t > 0.0) & (n_d_t > 0.0)
    if not np.any(valid_t):
        return {
            "cmh_p_base": 0.0,
            "cmh_p_other": 0.0,
            "cmh_gap": 1.0,
            "cmh_cov_ratio": 0.0,
            "asset_rate_auc": 1.0,
            "pass_inv85_r2": False,
        }

    p_b_t = np.sum(obs_act[valid_t][:, is_base], axis=1, dtype=np.float64) / n_b_t[valid_t]
    p_d_t = np.sum(obs_act[valid_t][:, ~is_base], axis=1, dtype=np.float64) / n_d_t[valid_t]
    w_t = (n_b_t[valid_t] * n_d_t[valid_t]) / (n_b_t[valid_t] + n_d_t[valid_t])
    w_sum = float(np.sum(w_t))
    cmh_p_b = float(np.sum(w_t * p_b_t) / w_sum)
    cmh_p_d = float(np.sum(w_t * p_d_t) / w_sum)
    # Canonical INV-85a: session-wise ABS-before-sum gap & session-wise coverage ratio!
    cmh_gap = float(w_t @ np.abs(p_b_t - p_d_t) / w_sum)
    hi = np.maximum(p_b_t, p_d_t)
    ratio = np.where(hi >= 1e-6, np.minimum(p_b_t, p_d_t) / np.maximum(hi, 1e-9), 1.0)
    cov_ratio = float(w_t @ ratio / w_sum)

    # Exact Mann-Whitney U AUC on per-asset observation rate across active assets
    act_cnt = np.sum(act, axis=0, dtype=np.float64)
    obs_cnt = np.sum(obs_act, axis=0, dtype=np.float64)
    ever_act = act_cnt > 0.0
    rates = np.zeros((n_assets,), dtype=np.float64)
    rates[ever_act] = obs_cnt[ever_act] / act_cnt[ever_act]
    b_rates = rates[ever_act & is_base]
    d_rates = rates[ever_act & (~is_base)]
    if b_rates.size == 0 or d_rates.size == 0:
        return {
            "cmh_p_base": cmh_p_b,
            "cmh_p_other": cmh_p_d,
            "cmh_gap": 1.0,
            "cmh_cov_ratio": 0.0,
            "asset_rate_auc": 1.0,
            "pass_inv85_r2": False,
        }
    auc = _oriented_mw_auc_fp64(b_rates, d_rates)

    pass_a = (cov_ratio >= 0.80) and (cmh_gap <= 0.05)
    pass_b = auc <= 0.75
    return {
        "cmh_p_base": cmh_p_b,
        "cmh_p_other": cmh_p_d,
        "cmh_gap": cmh_gap,
        "cmh_cov_ratio": cov_ratio,
        "asset_rate_auc": auc,
        "pass_inv85_r2": bool(pass_a and pass_b),
    }


def compute_conditional_magnitude_audit(
    values_tn: np.ndarray,
    obs_mask_tn: np.ndarray,
    cohort_is_base_n: np.ndarray,
    active_mask_tn: np.ndarray | None = None,
) -> dict[str, float | bool]:
    """Conditional magnitude |X| audit closing INV-85e ternary & alternating blindspots.

    Computes BOTH pooled per-asset mean `|X|` oriented AUC AND per-session CMH-weighted oriented
    `AUC(|X|)` between BASE and DELISTED/ADDED cohorts, failing closed on unidentifiable cohorts.
    """
    vals = np.asarray(values_tn, dtype=np.float64)
    if vals.ndim != 2:
        raise SanitizerInvarianceError(f"Expected 2D [T, N] values_tn, got {vals.shape}")
    obs = _validate_bool_mask_2d(obs_mask_tn, vals.shape, "obs_mask_tn")
    t_len, n_assets = vals.shape
    is_base = _validate_bool_mask_1d(cohort_is_base_n, n_assets, "cohort_is_base_n")
    act = (
        np.ones_like(obs, dtype=bool)
        if active_mask_tn is None
        else _validate_bool_mask_2d(active_mask_tn, vals.shape, "active_mask_tn")
    )
    use = obs & act & np.isfinite(vals)
    cnt = np.sum(use, axis=0, dtype=np.float64)
    mag_sum = np.sum(np.where(use, np.abs(vals), 0.0), axis=0, dtype=np.float64)
    ever = cnt > 0.0
    mean_mag = np.zeros((n_assets,), dtype=np.float64)
    mean_mag[ever] = mag_sum[ever] / cnt[ever]
    b_mag = mean_mag[ever & is_base]
    d_mag = mean_mag[ever & (~is_base)]
    if b_mag.size == 0 or d_mag.size == 0:
        return {
            "cond_mag_auc": 1.0,
            "pooled_cond_mag_auc": 1.0,
            "session_cond_mag_auc": 1.0,
            "pass_cond_mag_audit": False,
        }

    pooled_auc = _oriented_mw_auc_fp64(b_mag, d_mag)

    # Per-session CMH-weighted oriented AUC(|X|) catches alternating-sign/magnitude leaks!
    sess_aucs: list[float] = []
    sess_ws: list[float] = []
    for t in range(t_len):
        b_t = np.abs(vals[t, use[t] & is_base])
        d_t = np.abs(vals[t, use[t] & (~is_base)])
        if b_t.size > 0 and d_t.size > 0:
            sess_aucs.append(_oriented_mw_auc_fp64(b_t, d_t))
            sess_ws.append((float(b_t.size) * float(d_t.size)) / float(b_t.size + d_t.size))
    if not sess_ws:
        return {
            "cond_mag_auc": 1.0,
            "pooled_cond_mag_auc": pooled_auc,
            "session_cond_mag_auc": 1.0,
            "pass_cond_mag_audit": False,
        }
    w_arr = np.asarray(sess_ws, dtype=np.float64)
    session_auc = float(np.sum(w_arr * np.asarray(sess_aucs, dtype=np.float64)) / np.sum(w_arr))
    auc = float(max(pooled_auc, session_auc))
    return {
        "cond_mag_auc": auc,
        "pooled_cond_mag_auc": pooled_auc,
        "session_cond_mag_auc": session_auc,
        "pass_cond_mag_audit": bool(auc <= 0.75),
    }


# ---------------------------------------------------------------------------
# Structured JSONL Telemetry & Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SanitizerConfig:
    """Configuration for `DS1_DS2_Sanitizer_V15` (strictly fail-closed defaults)."""

    enabled: bool = True
    max_allowed_epoch_day: int = DEV_END_EPOCH_DAY
    enforce_discovery_seal: bool = True
    forbid_reserve: bool = True
    adv_window: int = 21
    stale_window: int = 21
    gap_reset_days: int = 30
    enable_heuristic_ohlcv_split_rebase: bool = False
    split_ratio_tol: float = 0.03
    split_max_intraday_log_body: float = 0.12
    split_min_price: float = 0.25
    split_min_dv_usd: float = 10_000.0
    split_min_dv_adv_frac: float = 0.10
    bad_tick_log_ret_thresh: float = math.log(4.0)
    bad_tick_max_vol_raw: float = 100.0
    bad_tick_min_dv_usd: float = 1_000.0
    bad_tick_min_dv_adv_frac: float = 0.002
    decimal_shift_prev_px_min: float = 1.0
    decimal_shift_curr_px_max: float = 0.015
    decimal_shift_curr_open_max: float = 0.02
    flat_bar_rel_tol: float = 1e-12
    stale_zero_ret_eps: float = 1e-7


@dataclass
class SanitizerAuditTelemetry:
    """Obsessive diagnostic counters emitted as deterministic RFC-8259 JSONL."""

    sessions_processed: int = 0
    ds1_sessions_processed: int = 0
    n_gap_resets: int = 0
    n_schema_resets: int = 0
    n_wave2_vol_repairs: int = 0
    n_wave2_vol_quarantined: int = 0
    n_brk_backfills: int = 0
    n_untraded_vol_zeroed: int = 0
    n_seam_2000_quarantined: int = 0
    n_stale_close_targets_quarantined: int = 0
    n_nonexec_corrupt_targets_quarantined: int = 0
    n_bankruptcy_targets_preserved: int = 0
    n_bankruptcy_bars_protected: int = 0
    n_dv_vs_cv_gt5x_cured: int = 0
    n_banned_qf_bits_stripped: int = 0
    n_split_discontinuities_flagged: int = 0
    n_split_rebases: int = 0
    n_bad_ticks_guarded: int = 0
    n_decimal_shifts_guarded: int = 0
    n_flat_bars_handled: int = 0
    n_ds1_single_stock_rows: int = 0
    n_ds1_crsp_portfolio_rows: int = 0
    n_ds1_aid_zero_rescued: int = 0
    n_ds1_saturday_sessions: int = 0
    n_finra_matched_cells: int = 0
    n_cn_statutory_events: int = 0
    n_cn_banned_qm_cols_zeroed: int = 0
    max_dv_delta_usd: float = 0.0
    max_ret_delta_log: float = 0.0
    session_logs: list[dict[str, Any]] = field(default_factory=list)

    def record_session(self, entry: dict[str, Any], *, keep_log: bool = True) -> None:
        if keep_log:
            self.session_logs.append(entry)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "sanitizer_version": SANITIZER_VERSION,
            "sessions_processed": int(self.sessions_processed),
            "ds1_sessions_processed": int(self.ds1_sessions_processed),
            "n_gap_resets": int(self.n_gap_resets),
            "n_schema_resets": int(self.n_schema_resets),
            "n_wave2_vol_repairs": int(self.n_wave2_vol_repairs),
            "n_wave2_vol_quarantined": int(self.n_wave2_vol_quarantined),
            "n_brk_backfills": int(self.n_brk_backfills),
            "n_untraded_vol_zeroed": int(self.n_untraded_vol_zeroed),
            "n_seam_2000_quarantined": int(self.n_seam_2000_quarantined),
            "n_stale_close_targets_quarantined": int(self.n_stale_close_targets_quarantined),
            "n_nonexec_corrupt_targets_quarantined": int(
                self.n_nonexec_corrupt_targets_quarantined
            ),
            "n_bankruptcy_targets_preserved": int(self.n_bankruptcy_targets_preserved),
            "n_bankruptcy_bars_protected": int(self.n_bankruptcy_bars_protected),
            "n_dv_vs_cv_gt5x_cured": int(self.n_dv_vs_cv_gt5x_cured),
            "n_banned_qf_bits_stripped": int(self.n_banned_qf_bits_stripped),
            "n_split_discontinuities_flagged": int(self.n_split_discontinuities_flagged),
            "n_split_rebases": int(self.n_split_rebases),
            "n_bad_ticks_guarded": int(self.n_bad_ticks_guarded),
            "n_decimal_shifts_guarded": int(self.n_decimal_shifts_guarded),
            "n_flat_bars_handled": int(self.n_flat_bars_handled),
            "n_ds1_single_stock_rows": int(self.n_ds1_single_stock_rows),
            "n_ds1_crsp_portfolio_rows": int(self.n_ds1_crsp_portfolio_rows),
            "n_ds1_aid_zero_rescued": int(self.n_ds1_aid_zero_rescued),
            "n_ds1_saturday_sessions": int(self.n_ds1_saturday_sessions),
            "n_finra_matched_cells": int(self.n_finra_matched_cells),
            "n_cn_statutory_events": int(self.n_cn_statutory_events),
            "n_cn_banned_qm_cols_zeroed": int(self.n_cn_banned_qm_cols_zeroed),
            "max_dv_delta_usd": float(self.max_dv_delta_usd),
            "max_ret_delta_log": float(self.max_ret_delta_log),
        }

    def export_jsonl(self, path: Path | str) -> str:
        """Write deterministic strict-RFC-8259 JSONL (`allow_nan=False`) and return SHA-256."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256()
        with out_path.open("w", encoding="utf-8", newline="\n") as fh:
            for row in self.session_logs:
                line = json.dumps(row, sort_keys=True, allow_nan=False) + "\n"
                fh.write(line)
                h.update(line.encode("utf-8"))
            tail = (
                json.dumps({"summary": self.summary_dict()}, sort_keys=True, allow_nan=False) + "\n"
            )
            fh.write(tail)
            h.update(tail.encode("utf-8"))
        return h.hexdigest()


# ---------------------------------------------------------------------------
# Stage 1: Verified Mode-A Overlay Container & Read-Only Disk Loader
# ---------------------------------------------------------------------------


class _CompactDayColKeySet:
    """Compact 8-bytes/entry `(day_int, col_idx)` set using packed int64 keys (`~1.2 MiB` @ 150k).

    Provides drop-in `set[tuple[int, int]]` semantics (`add`, `update`, `in`, `len`, `iter`, `bool`)
    while avoiding Python tuple/int object bloat (`25.2 MiB -> 1.14 MiB` for 150,000 keys!).
    """

    __slots__ = ("_sorted", "_pending")

    def __init__(self, items: Iterable[tuple[int, int]] = ()) -> None:
        self._sorted: np.ndarray = np.zeros((0,), dtype=np.int64)
        self._pending: array = array("q")
        for pair in items:
            self.add(pair)
        if self._pending:
            self._compact()

    @staticmethod
    def _pack(day_int: int, col_idx: int) -> int:
        d = int(day_int)
        c = int(col_idx)
        if not (-(1 << 31) <= d < (1 << 31)) or not (0 <= c < (1 << 32)):
            raise ValueError(f"Key ({d}, {c}) out of compact (int32, uint32) bounds")
        return (d << 32) | (c & 0xFFFFFFFF)

    def _compact(self) -> None:
        if not self._pending:
            return
        pend = np.frombuffer(self._pending, dtype=np.int64)
        if self._sorted.size == 0:
            self._sorted = np.unique(pend)
        else:
            self._sorted = np.unique(np.concatenate([self._sorted, pend]))
        self._pending = array("q")

    def add(self, key: tuple[int, int]) -> None:
        d, c = key
        self._pending.append(self._pack(d, c))
        if len(self._pending) >= 65_536:
            self._compact()

    def bulk_add_arrays(self, days: np.ndarray, cols: np.ndarray) -> None:
        d64 = np.asarray(days, dtype=np.int64).reshape(-1)
        c64 = np.asarray(cols, dtype=np.int64).reshape(-1)
        if d64.size == 0:
            return
        if d64.size != c64.size:
            raise ValueError(f"bulk_add_arrays length mismatch: {d64.size} vs {c64.size}")
        if np.any((d64 < -(1 << 31)) | (d64 >= (1 << 31)) | (c64 < 0) | (c64 >= (1 << 32))):
            raise ValueError("bulk_add_arrays key out of compact (int32, uint32) bounds")
        packed = (d64 << np.int64(32)) | (c64 & np.int64(0xFFFFFFFF))
        if self._pending:
            self._compact()
        if self._sorted.size == 0:
            self._sorted = np.unique(packed)
        else:
            self._sorted = np.unique(np.concatenate([self._sorted, packed]))

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, tuple) or len(key) != 2:
            return False
        if self._pending:
            self._compact()
        if self._sorted.size == 0:
            return False
        try:
            pk = np.int64(self._pack(int(key[0]), int(key[1])))
        except (TypeError, ValueError):
            return False
        idx = int(np.searchsorted(self._sorted, pk))
        return idx < self._sorted.size and bool(self._sorted[idx] == pk)

    def contains_day_cols(self, day_int: int, cols: np.ndarray) -> np.ndarray:
        """Vectorized O(n log M) membership check for one session's `cols`."""
        n = int(cols.shape[0])
        if self._pending:
            self._compact()
        if self._sorted.size == 0 or n == 0:
            return np.zeros((n,), dtype=bool)
        d_i = int(day_int)
        if not (-(1 << 31) <= d_i < (1 << 31)):
            return np.zeros((n,), dtype=bool)
        c64 = cols.astype(np.int64, copy=False)
        valid_c = (c64 >= 0) & (c64 < (1 << 32))
        out = np.zeros((n,), dtype=bool)
        if not np.any(valid_c):
            return out
        packed = (np.int64(d_i) << np.int64(32)) | (c64[valid_c] & np.int64(0xFFFFFFFF))
        pos = np.searchsorted(self._sorted, packed)
        in_b = pos < self._sorted.size
        hits = np.zeros((packed.size,), dtype=bool)
        if np.any(in_b):
            hits[in_b] = self._sorted[pos[in_b]] == packed[in_b]
        out[valid_c] = hits
        return out

    def __len__(self) -> int:
        if self._pending:
            self._compact()
        return int(self._sorted.size)

    def __bool__(self) -> bool:
        return bool(self._sorted.size > 0 or len(self._pending) > 0)

    def __iter__(self) -> Iterator[tuple[int, int]]:
        if self._pending:
            self._compact()
        for pk in self._sorted.tolist():
            yield (pk >> 32, pk & 0xFFFFFFFF)

    def nbytes(self) -> int:
        if self._pending:
            self._compact()
        return int(self._sorted.nbytes)


@dataclass
class DS2ModeAOverlayStore:
    """In-memory sparse lookup tables for the 5 verified Mode-A US repair/quarantine overlays.

    All keys are indexed by `(day_int, col_idx)` strictly filtered to `<= max_allowed_epoch_day`
    and excluding Reserve `13149..14609`. Compact int64 key sets keep 150k+ quarantine keys
    under ~1.2 MiB (well within the 25 MiB total streaming + overlay state budget).
    """

    # (day_int, col_idx) -> (vol_raw_after, vol_adj_after, dv_raw_after, flag_code)
    vol_repairs: dict[tuple[int, int], tuple[float, float, float, str]] = field(
        default_factory=dict
    )
    # (day_int, col_idx) -> (open_adj, high_adj, low_adj, close_adj, vol_raw, vol_adj, dv_raw)
    brk_backfills: dict[tuple[int, int], tuple[float, float, float, float, float, float, float]] = (
        field(default_factory=dict)
    )
    # (day_int, col_idx) -> True (explicit untraded vol_adj == 0 repair)
    untraded_vol_repairs: _CompactDayColKeySet = field(default_factory=_CompactDayColKeySet)
    # (day_int, col_idx) -> True (explicit 2000-01-03 seam quarantine, e.g. CRRS col 6337)
    seam_2000_quarantines: _CompactDayColKeySet = field(default_factory=_CompactDayColKeySet)
    # (day_int, col_idx) -> True (stale-close next-session absent target mask)
    stale_close_quarantines: _CompactDayColKeySet = field(default_factory=_CompactDayColKeySet)
    overlay_sha256s: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.untraded_vol_repairs, _CompactDayColKeySet):
            self.untraded_vol_repairs = _CompactDayColKeySet(self.untraded_vol_repairs)
        if not isinstance(self.seam_2000_quarantines, _CompactDayColKeySet):
            self.seam_2000_quarantines = _CompactDayColKeySet(self.seam_2000_quarantines)
        if not isinstance(self.stale_close_quarantines, _CompactDayColKeySet):
            self.stale_close_quarantines = _CompactDayColKeySet(self.stale_close_quarantines)

    def state_nbytes(self) -> int:
        """Exact/conservative byte footprint of all retained overlay lookup tables."""
        key_bytes = (
            self.untraded_vol_repairs.nbytes()
            + self.seam_2000_quarantines.nbytes()
            + self.stale_close_quarantines.nbytes()
        )
        dict_bytes = len(self.vol_repairs) * 240 + len(self.brk_backfills) * 288
        return int(key_bytes + dict_bytes)

    def combined_provenance_sha256(self) -> str:
        payload = json.dumps(
            {
                "version": SANITIZER_VERSION,
                "overlay_sha256s": self.overlay_sha256s,
                "counts": {
                    "vol_repairs": len(self.vol_repairs),
                    "brk_backfills": len(self.brk_backfills),
                    "untraded_vol_repairs": len(self.untraded_vol_repairs),
                    "seam_2000_quarantines": len(self.seam_2000_quarantines),
                    "stale_close_quarantines": len(self.stale_close_quarantines),
                },
            },
            sort_keys=True,
            allow_nan=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(1 << 20)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _parse_parquet_stat_epoch_day(val: Any, *, is_iso_date: bool) -> int:
    if isinstance(val, date):
        return int((val - date(1970, 1, 1)).days)
    if is_iso_date:
        if isinstance(val, bytes):
            val = val.decode("utf-8")
        return iso_date_to_epoch_day(str(val))
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise SanitizerSealBreachError(f"INVALID_PARQUET_DAY_STAT: {val!r}")
    return int(val)


def _authorize_overlay_parquet(
    pq_mod: Any,
    path: Path,
    *,
    name: str,
    date_col: str,
    is_iso_date: bool,
    eff_cap: int,
    allow_mixed_horizon_partition_filter: bool,
) -> bool:
    """Inspect Parquet footer metadata BEFORE hashing or reading ANY payload column.

    Returns True iff ALL row groups are strictly within authorized temporal scope
    (`<= eff_cap`, `< MODE_B_EPOCH_DAY`, and disjoint from Reserve `[13149, 14609]`).
    Unconditionally rejects Mode-B (`>= 19723`). Rejects mixed/unpartitioned files fail-closed
    when `allow_mixed_horizon_partition_filter=False`.
    """
    try:
        pf = pq_mod.ParquetFile(path)
        meta = pf.metadata
        n_rg = int(pf.num_row_groups)
    except Exception as exc:
        raise SanitizerSealBreachError(
            f"UNVERIFIABLE_OVERLAY_PARQUET_METADATA({name}): {exc}"
        ) from exc

    is_pure_authorized = True
    for r in range(n_rg):
        rg = meta.row_group(r)
        found_col = False
        for c_i in range(rg.num_columns):
            col_meta = rg.column(c_i)
            if col_meta.path_in_schema == date_col:
                found_col = True
                stats = col_meta.statistics
                if stats is None or not getattr(stats, "has_min_max", False):
                    # Fail closed UNCONDITIONALLY when footer stats are missing (could hide Mode-B!)
                    raise SanitizerSealBreachError(
                        f"MISSING_OVERLAY_TEMPORAL_STATS({name}): row_group={r}"
                    )
                rg_min = _parse_parquet_stat_epoch_day(stats.min, is_iso_date=is_iso_date)
                rg_max = _parse_parquet_stat_epoch_day(stats.max, is_iso_date=is_iso_date)
                if rg_max >= MODE_B_EPOCH_DAY:
                    raise SanitizerSealBreachError(
                        f"MODE_B_OVERLAY_PARTITION_FORBIDDEN({name}): max_day={rg_max}"
                    )
                overlaps_reserve = (
                    rg_min <= RESERVE_END_EPOCH_DAY and rg_max >= RESERVE_START_EPOCH_DAY
                )
                if rg_max > eff_cap or overlaps_reserve:
                    if not allow_mixed_horizon_partition_filter:
                        raise SanitizerSealBreachError(
                            f"UNAUTHORIZED_OVERLAY_PARTITION({name}): rg_days=[{rg_min}, {rg_max}] "
                            f"violates cap<={eff_cap} and !Reserve[{RESERVE_START_EPOCH_DAY}, "
                            f"{RESERVE_END_EPOCH_DAY}]"
                        )
                    is_pure_authorized = False
                break
        if not found_col:
            raise SanitizerSealBreachError(
                f"MISSING_OVERLAY_DATE_COLUMN({name}): {date_col!r} not in parquet schema"
            )
    return is_pure_authorized


def _filter_arrow_table_by_iso_date(pa_mod: Any, pc_mod: Any, tbl: Any, eff_cap: int) -> Any:
    """Filter Arrow table strictly in C++ BEFORE any Python `.to_pylist()` conversion."""
    iso10 = pc_mod.utf8_slice_codeunits(
        pc_mod.utf8_trim_whitespace(pc_mod.cast(tbl["session_date"], pa_mod.string())), 0, 10
    )
    mode_b_iso = _epoch_day_to_iso(MODE_B_EPOCH_DAY)
    has_mode_b = pc_mod.any(pc_mod.greater_equal(iso10, pa_mod.scalar(mode_b_iso))).as_py()
    if bool(has_mode_b):
        raise SanitizerSealBreachError("MODE_B_OVERLAY_ROW_FORBIDDEN")
    cap_iso = _epoch_day_to_iso(eff_cap)
    res_lo_iso = _epoch_day_to_iso(RESERVE_START_EPOCH_DAY)
    res_hi_iso = _epoch_day_to_iso(RESERVE_END_EPOCH_DAY)
    keep = pc_mod.and_(
        pc_mod.less_equal(iso10, pa_mod.scalar(cap_iso)),
        pc_mod.or_(
            pc_mod.less(iso10, pa_mod.scalar(res_lo_iso)),
            pc_mod.greater(iso10, pa_mod.scalar(res_hi_iso)),
        ),
    )
    return tbl.filter(keep)


def _float_canonical_token(val: float) -> str:
    """Exact collision-free IEEE-754 float serialization for provenance digests."""
    fv = float(val)
    if math.isnan(fv):
        return "nan"
    if math.isinf(fv):
        return "inf" if fv > 0.0 else "-inf"
    return fv.hex()


def _hash_filtered_records(name: str, payload: object) -> str:
    body = json.dumps(
        {"overlay": name, "authorized_records": payload}, sort_keys=True, allow_nan=False
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def load_us_modea_overlays(
    sealed_root: str | Path,
    *,
    max_allowed_epoch_day: int = DEV_END_EPOCH_DAY,
    enforce_discovery_seal: bool = True,
    forbid_reserve: bool = True,
    crrs_seam_col_idx: int = 6337,
    allow_mixed_horizon_partition_filter: bool = False,
) -> DS2ModeAOverlayStore:
    """Load the 5 pre-verified Mode-A US repair/quarantine overlays strictly read-only.

    Enforces pre-read Parquet footer authorization before hashing or reading payload columns
    and filters strictly in Arrow C++ BEFORE any `.to_pylist()` conversion. Unconditionally
    blocks Mode-B (`>= 19723`), EVAL (`> 18627`), and Reserve (`13149..14609`) regardless of
    `enforce_discovery_seal`/`forbid_reserve`. Legacy monolithic Mode-A disk files spanning
    Reserve/EVAL require explicit `allow_mixed_horizon_partition_filter=True` (never hashing
    raw unauthorized bytes and pushing down Arrow DNF predicates before Python conversion).
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq  # local import so core module works without pyarrow

    _ = (enforce_discovery_seal, forbid_reserve)  # unconditionally enforced fail-closed
    if isinstance(max_allowed_epoch_day, (bool, np.bool_)) or not isinstance(
        max_allowed_epoch_day, (int, np.integer)
    ):
        raise SanitizerSealBreachError(f"INVALID_MAX_EPOCH_DAY: {max_allowed_epoch_day!r}")
    max_d = int(max_allowed_epoch_day)
    if max_d <= INT64_MIN or max_d > INT64_MAX:
        raise SanitizerSealBreachError(f"INT64_RANGE_MAX_EPOCH_DAY: {max_d!r}")
    if max_d >= MODE_B_EPOCH_DAY:
        raise SanitizerSealBreachError(f"MODE_B_SEAL_BREACH: max_allowed_epoch_day={max_d}")
    if max_d > DEV_END_EPOCH_DAY:
        raise SanitizerSealBreachError(f"DISCOVERY_SEAL_BREACH: max_allowed_epoch_day={max_d}")
    eff_cap = min(max_d, DEV_END_EPOCH_DAY)

    # Exclusive `< eff_cap + 1` & inclusive `>= RESERVE_END + 1` preserve `2020-12-31T00:00:00`
    # (day 18627) while blocking `2009-12-31T23:59:59` and `2021-01-01`!
    cap_next_iso = _epoch_day_to_iso(eff_cap + 1)
    res_lo_iso = _epoch_day_to_iso(RESERVE_START_EPOCH_DAY)
    res_after_iso = _epoch_day_to_iso(RESERVE_END_EPOCH_DAY + 1)
    iso_dnf_filters = [
        [("session_date", "<", res_lo_iso), ("session_date", "<", cap_next_iso)],
        [("session_date", ">=", res_after_iso), ("session_date", "<", cap_next_iso)],
    ]

    root = Path(sealed_root)
    store = DS2ModeAOverlayStore()

    # 1. FEP / BRK-A / BRK-B volume repairs
    p_vol = root / "wave2_overlays/repairs/us_panel_fep_brka_vol_repairs_modeA.parquet"
    validate_source_path_allowlist(p_vol, market="US")
    if p_vol.exists():
        pure = _authorize_overlay_parquet(
            pq,
            p_vol,
            name="us_panel_fep_brka_vol_repairs_modeA",
            date_col="session_date",
            is_iso_date=True,
            eff_cap=eff_cap,
            allow_mixed_horizon_partition_filter=allow_mixed_horizon_partition_filter,
        )
        if pure:
            store.overlay_sha256s["us_panel_fep_brka_vol_repairs_modeA"] = _sha256_file(p_vol)
        tbl = pq.read_table(
            p_vol,
            columns=[
                "session_date",
                "col_idx",
                "vol_raw_after",
                "vol_adj_after",
                "dollar_vol_raw_after",
                "flag_code",
            ],
            filters=iso_dnf_filters,
        )
        tbl = _filter_arrow_table_by_iso_date(pa, pc, tbl, eff_cap)
        if tbl.num_rows > 0:
            for s_date, col_i, vr, va, dv, fc in zip(
                tbl["session_date"].to_pylist(),
                tbl["col_idx"].to_pylist(),
                tbl["vol_raw_after"].to_pylist(),
                tbl["vol_adj_after"].to_pylist(),
                tbl["dollar_vol_raw_after"].to_pylist(),
                tbl["flag_code"].to_pylist(),
                strict=True,
            ):
                d_i = iso_date_to_epoch_day(s_date)
                store.vol_repairs[(d_i, int(col_i))] = (
                    float("nan") if vr is None else float(vr),
                    float("nan") if va is None else float(va),
                    float("nan") if dv is None else float(dv),
                    str(fc or ""),
                )
        if not pure:
            store.overlay_sha256s["us_panel_fep_brka_vol_repairs_modeA"] = _hash_filtered_records(
                "us_panel_fep_brka_vol_repairs_modeA",
                sorted(
                    (
                        k[0],
                        k[1],
                        _float_canonical_token(v[0]),
                        _float_canonical_token(v[1]),
                        _float_canonical_token(v[2]),
                        v[3],
                    )
                    for k, v in store.vol_repairs.items()
                ),
            )

    # 2. BRK-A / BRK-B post-2018-03-27 backfill
    p_brk = root / "wave2_overlays/repairs/us_panel_brk_post2018_backfill_modeA.parquet"
    validate_source_path_allowlist(p_brk, market="US")
    if p_brk.exists():
        pure = _authorize_overlay_parquet(
            pq,
            p_brk,
            name="us_panel_brk_post2018_backfill_modeA",
            date_col="session_date",
            is_iso_date=True,
            eff_cap=eff_cap,
            allow_mixed_horizon_partition_filter=allow_mixed_horizon_partition_filter,
        )
        if pure:
            store.overlay_sha256s["us_panel_brk_post2018_backfill_modeA"] = _sha256_file(p_brk)
        tbl = pq.read_table(
            p_brk,
            columns=[
                "session_date",
                "col_idx",
                "open_adj",
                "high_adj",
                "low_adj",
                "close_adj",
                "vol_raw",
                "vol_adj",
                "dollar_vol_raw",
            ],
            filters=iso_dnf_filters,
        )
        tbl = _filter_arrow_table_by_iso_date(pa, pc, tbl, eff_cap)
        if tbl.num_rows > 0:
            for s_date, col_i, o, h, lo, c, vr, va, dv in zip(
                tbl["session_date"].to_pylist(),
                tbl["col_idx"].to_pylist(),
                tbl["open_adj"].to_pylist(),
                tbl["high_adj"].to_pylist(),
                tbl["low_adj"].to_pylist(),
                tbl["close_adj"].to_pylist(),
                tbl["vol_raw"].to_pylist(),
                tbl["vol_adj"].to_pylist(),
                tbl["dollar_vol_raw"].to_pylist(),
                strict=True,
            ):
                d_i = iso_date_to_epoch_day(s_date)
                store.brk_backfills[(d_i, int(col_i))] = (
                    float(o),
                    float(h),
                    float(lo),
                    float(c),
                    float(vr),
                    float(va),
                    float(dv),
                )
        if not pure:
            store.overlay_sha256s["us_panel_brk_post2018_backfill_modeA"] = _hash_filtered_records(
                "us_panel_brk_post2018_backfill_modeA",
                sorted(
                    (
                        k[0],
                        k[1],
                        _float_canonical_token(v[0]),
                        _float_canonical_token(v[1]),
                        _float_canonical_token(v[2]),
                        _float_canonical_token(v[3]),
                        _float_canonical_token(v[4]),
                        _float_canonical_token(v[5]),
                        _float_canonical_token(v[6]),
                    )
                    for k, v in store.brk_backfills.items()
                ),
            )

    # 3. Untraded vol_adj > 0 repairs (DMAR etc.)
    p_unt = root / "wave2_overlays/repairs/us_panel_untraded_vol_adj_repairs_modeA.parquet"
    validate_source_path_allowlist(p_unt, market="US")
    if p_unt.exists():
        pure = _authorize_overlay_parquet(
            pq,
            p_unt,
            name="us_panel_untraded_vol_adj_repairs_modeA",
            date_col="session_date",
            is_iso_date=True,
            eff_cap=eff_cap,
            allow_mixed_horizon_partition_filter=allow_mixed_horizon_partition_filter,
        )
        if pure:
            store.overlay_sha256s["us_panel_untraded_vol_adj_repairs_modeA"] = _sha256_file(p_unt)
        tbl = pq.read_table(p_unt, columns=["session_date", "col_idx"], filters=iso_dnf_filters)
        tbl = _filter_arrow_table_by_iso_date(pa, pc, tbl, eff_cap)
        if tbl.num_rows > 0:
            for s_date, col_i in zip(
                tbl["session_date"].to_pylist(), tbl["col_idx"].to_pylist(), strict=True
            ):
                store.untraded_vol_repairs.add((iso_date_to_epoch_day(s_date), int(col_i)))
        if not pure:
            store.overlay_sha256s["us_panel_untraded_vol_adj_repairs_modeA"] = (
                _hash_filtered_records(
                    "us_panel_untraded_vol_adj_repairs_modeA", list(store.untraded_vol_repairs)
                )
            )

    # 4. 2000-01-03 FM-8 seam audit (CRRS col 6337 49.53x seam jump)
    p_seam = root / "wave2_overlays/repairs/us_fm8_seam_repaired_2000_modeA.parquet"
    validate_source_path_allowlist(p_seam, market="US")
    if p_seam.exists():
        pure = _authorize_overlay_parquet(
            pq,
            p_seam,
            name="us_fm8_seam_repaired_2000_modeA",
            date_col="session_date",
            is_iso_date=True,
            eff_cap=eff_cap,
            allow_mixed_horizon_partition_filter=allow_mixed_horizon_partition_filter,
        )
        if pure:
            store.overlay_sha256s["us_fm8_seam_repaired_2000_modeA"] = _sha256_file(p_seam)
        tbl = pq.read_table(
            p_seam, columns=["session_date", "n_reconciled_tickers"], filters=iso_dnf_filters
        )
        tbl = _filter_arrow_table_by_iso_date(pa, pc, tbl, eff_cap)
        if tbl.num_rows > 0:
            for s_date, n_rec in zip(
                tbl["session_date"].to_pylist(),
                tbl["n_reconciled_tickers"].to_pylist(),
                strict=True,
            ):
                if int(n_rec or 0) > 0:
                    store.seam_2000_quarantines.add(
                        (iso_date_to_epoch_day(s_date), int(crrs_seam_col_idx))
                    )
        if not pure:
            store.overlay_sha256s["us_fm8_seam_repaired_2000_modeA"] = _hash_filtered_records(
                "us_fm8_seam_repaired_2000_modeA", list(store.seam_2000_quarantines)
            )

    # 5. Stale-close quarantine mask (US only; zero `.to_pylist()`, compact int64 storage!)
    p_sc = root / "v15_clean_data_layer/full_dataset_overlays/stale_close_quarantine_mask.parquet"
    validate_source_path_allowlist(p_sc, market="US")
    if p_sc.exists():
        pure = _authorize_overlay_parquet(
            pq,
            p_sc,
            name="stale_close_quarantine_mask",
            date_col="decision_day_int",
            is_iso_date=False,
            eff_cap=eff_cap,
            allow_mixed_horizon_partition_filter=allow_mixed_horizon_partition_filter,
        )
        if pure:
            store.overlay_sha256s["stale_close_quarantine_mask"] = _sha256_file(p_sc)
        sc_filters = [
            [
                ("market", "==", "US"),
                ("quarantine_target_valid", "==", True),
                ("decision_day_int", "<", RESERVE_START_EPOCH_DAY),
                ("decision_day_int", "<=", eff_cap),
            ],
            [
                ("market", "==", "US"),
                ("quarantine_target_valid", "==", True),
                ("decision_day_int", ">", RESERVE_END_EPOCH_DAY),
                ("decision_day_int", "<=", eff_cap),
            ],
        ]
        tbl = pq.read_table(
            p_sc,
            columns=["market", "legacy_asset_id", "decision_day_int", "quarantine_target_valid"],
            filters=sc_filters,
        )
        d_col = pc.cast(tbl["decision_day_int"], pa.int64())
        if bool(pc.any(pc.greater_equal(d_col, pa.scalar(MODE_B_EPOCH_DAY))).as_py()):
            raise SanitizerSealBreachError("MODE_B_OVERLAY_ROW_FORBIDDEN")
        keep_sc = pc.and_(
            pc.and_(
                pc.equal(pc.utf8_upper(pc.cast(tbl["market"], pa.string())), pa.scalar("US")),
                pc.equal(pc.cast(tbl["quarantine_target_valid"], pa.bool_()), pa.scalar(True)),
            ),
            pc.and_(
                pc.less_equal(d_col, pa.scalar(eff_cap)),
                pc.or_(
                    pc.less(d_col, pa.scalar(RESERVE_START_EPOCH_DAY)),
                    pc.greater(d_col, pa.scalar(RESERVE_END_EPOCH_DAY)),
                ),
            ),
        )
        tbl = tbl.filter(keep_sc)
        if tbl.num_rows > 0:
            d_np = tbl["decision_day_int"].to_numpy(zero_copy_only=False)
            c_np = tbl["legacy_asset_id"].to_numpy(zero_copy_only=False)
            store.stale_close_quarantines.bulk_add_arrays(d_np, c_np)
        if not pure:
            h_sc = hashlib.sha256(store.stale_close_quarantines._sorted.tobytes()).hexdigest()
            store.overlay_sha256s["stale_close_quarantine_mask"] = h_sc

    return store


# ---------------------------------------------------------------------------
# DS2 Streaming Causal Sanitizer (Stages 0-4, O(N), <= 25 MiB @ N=15,300)
# ---------------------------------------------------------------------------


def _fast_ring_median_fp64(ring: np.ndarray, valid_ring: np.ndarray) -> np.ndarray:
    """Exact causal median along axis 0 of `[W, N]` ring buffer with zero All-NaN warnings.

    Uses `+inf` padding for invalid slots so a single `np.sort(..., axis=0)` yields exact
    even/odd medians in O(N * W log W) (~1.5 ms at W=21, N=15,300) and < 3 MiB temporary buffer.
    """
    _w_len, n_assets = ring.shape
    cnt = np.sum(valid_ring, axis=0, dtype=np.int32)
    padded = np.where(valid_ring, ring, np.inf)
    sorted_vals = np.sort(padded, axis=0)
    out = np.zeros((n_assets,), dtype=np.float64)
    has_any = cnt > 0
    if np.any(has_any):
        cols = np.flatnonzero(has_any)
        c_sub = cnt[cols]
        lo_idx = (c_sub - 1) >> 1
        hi_idx = c_sub >> 1
        out[cols] = 0.5 * (sorted_vals[lo_idx, cols] + sorted_vals[hi_idx, cols])
    return out


class DS2StreamingSanitizerV15:
    """Strictly causal (<= t), O(N), <= 25 MiB streaming sanitizer for DS2 panels (US/CN/CRYPTO).

    Guarantees:
      - Pre-materialization temporal seal (no Reserve/EVAL/Mode-B read).
      - Literal 0-ULP reversibility when `cfg.enabled=False`.
      - Literal 0-ULP prefix cut-test invariance on every emitted feature array.
      - Zero quality_flags_u16 provenance leakage (`INV-85-R2`).
      - 100% bankruptcy preservation (`bit 12`).
    """

    def __init__(
        self,
        n_assets: int,
        config: SanitizerConfig | None = None,
        overlays: DS2ModeAOverlayStore | None = None,
        *,
        keep_session_logs: bool = True,
    ) -> None:
        if int(n_assets) <= 0:
            raise ValueError(f"n_assets must be > 0, got {n_assets}")
        self.n_assets = int(n_assets)
        self.cfg = config if config is not None else SanitizerConfig()
        self.overlays = overlays if overlays is not None else DS2ModeAOverlayStore()
        self.keep_session_logs = bool(keep_session_logs)
        self.telemetry = SanitizerAuditTelemetry()

        # Compact O(N) state (~3.4 MiB total at N=15,300, strictly <= 25 MiB!)
        w_adv = int(self.cfg.adv_window)
        w_st = int(self.cfg.stale_window)
        self._dv_ring = np.zeros((w_adv, self.n_assets), dtype=np.float64)
        self._dv_valid_ring = np.zeros((w_adv, self.n_assets), dtype=bool)
        self._dv_ptr = np.zeros((self.n_assets,), dtype=np.int32)
        self._prev_adv_med = np.zeros((self.n_assets,), dtype=np.float64)

        self._stale_ring = np.zeros((w_st, self.n_assets), dtype=np.uint8)
        self._stale_valid_ring = np.zeros((w_st, self.n_assets), dtype=bool)
        self._stale_ptr = np.zeros((self.n_assets,), dtype=np.int32)
        self._consec_eq_close = np.zeros((self.n_assets,), dtype=np.int32)

        self._prev_raw_c = np.full((self.n_assets,), np.nan, dtype=np.float64)
        self._prev_clean_c = np.full((self.n_assets,), np.nan, dtype=np.float64)
        self._prev_active_day = np.full((self.n_assets,), -(10**9), dtype=np.int64)
        self._split_mult = np.ones((self.n_assets,), dtype=np.float64)
        self._bad_tick_hold_age = np.zeros((self.n_assets,), dtype=np.int8)
        self._last_day_int: int | None = None
        self._last_source_schema_tag: str | None = None
        self._bound_col_indices: np.ndarray | None = None

    def state_nbytes(self) -> int:
        """Return exact byte footprint of persistent streaming state + retained overlays."""
        arrays = (
            self._dv_ring,
            self._dv_valid_ring,
            self._dv_ptr,
            self._prev_adv_med,
            self._stale_ring,
            self._stale_valid_ring,
            self._stale_ptr,
            self._consec_eq_close,
            self._prev_raw_c,
            self._prev_clean_c,
            self._prev_active_day,
            self._split_mult,
            self._bad_tick_hold_age,
        )
        bound_bytes = 0 if self._bound_col_indices is None else int(self._bound_col_indices.nbytes)
        return int(sum(a.nbytes for a in arrays) + bound_bytes + self.overlays.state_nbytes())

    def reset_all(self) -> None:
        """Reset all per-asset causal rolling state (triggered on >30d gaps or schema seams)."""
        self._dv_ring.fill(0.0)
        self._dv_valid_ring.fill(False)
        self._dv_ptr.fill(0)
        self._prev_adv_med.fill(0.0)
        self._stale_ring.fill(0)
        self._stale_valid_ring.fill(False)
        self._stale_ptr.fill(0)
        self._consec_eq_close.fill(0)
        self._prev_raw_c.fill(np.nan)
        self._prev_clean_c.fill(np.nan)
        self._prev_active_day.fill(-(10**9))
        self._split_mult.fill(1.0)
        self._bad_tick_hold_age.fill(0)
        self._bound_col_indices = None

    def _reset_assets(self, mask: np.ndarray) -> None:
        if not np.any(mask):
            return
        self._dv_ring[:, mask] = 0.0
        self._dv_valid_ring[:, mask] = False
        self._dv_ptr[mask] = 0
        self._prev_adv_med[mask] = 0.0
        self._stale_ring[:, mask] = 0
        self._stale_valid_ring[:, mask] = False
        self._stale_ptr[mask] = 0
        self._consec_eq_close[mask] = 0
        self._prev_raw_c[mask] = np.nan
        self._prev_clean_c[mask] = np.nan
        self._split_mult[mask] = 1.0
        self._bad_tick_hold_age[mask] = 0

    def step_session(
        self,
        *,
        day_int: int,
        open_adj: Any,
        high_adj: Any,
        low_adj: Any,
        close_adj: Any,
        vol_raw: Any,
        vol_adj: Any,
        dollar_vol_raw: Any,
        active_mask: Any,
        traded_mask: Any | None = None,
        quality_flags_u16: Any | None = None,
        col_indices: np.ndarray | None = None,
        source_schema_tag: str = "DS2_US",
        confirmed_split_factors: Mapping[int, float] | np.ndarray | None = None,
    ) -> dict[str, np.ndarray | int | bool]:
        """Sanitize one DS2 session strictly causally (`<= day_int`).

        Validates temporal seals BEFORE calling `np.asarray(...)` on any input array, and validates
        all array shapes/masks BEFORE mutating `_last_day_int` or any rolling state (atomic).
        When `cfg.enabled=False`, returns inputs bit-for-bit untouched (`0-ULP` OFF).
        """
        # Stage 0: Pre-materialization temporal seal
        d_i = validate_epoch_day_seal(
            day_int,
            max_allowed_epoch_day=self.cfg.max_allowed_epoch_day,
            enforce_discovery_seal=self.cfg.enforce_discovery_seal,
            forbid_reserve=self.cfg.forbid_reserve,
            context="DS2StreamingSanitizerV15.step_session",
        )
        if self._last_day_int is not None and d_i <= self._last_day_int:
            raise SanitizerSealBreachError(
                f"NON_MONOTONIC_SESSION: day_int={d_i} <= prev={self._last_day_int}"
            )

        # Reversible 0-ULP OFF short-circuit (after seal check!)
        if not self.cfg.enabled:
            self._last_day_int = d_i
            self._last_source_schema_tag = str(source_schema_tag)
            return {
                "day_int": d_i,
                "enabled": False,
                "open_clean": open_adj,
                "high_clean": high_adj,
                "low_clean": low_adj,
                "close_clean": close_adj,
                "vol_raw_clean": vol_raw,
                "vol_adj_clean": vol_adj,
                "dv_clean": dollar_vol_raw,
                "active_clean": active_mask,
                "traded_clean": active_mask if traded_mask is None else traded_mask,
                "quality_flags_clean": quality_flags_u16,
            }

        # Atomic materialization & strict 1D (N,) validation BEFORE mutating any state!
        n = self.n_assets
        o = _validate_float_1d(open_adj, n, "open_adj")
        h = _validate_float_1d(high_adj, n, "high_adj")
        lo = _validate_float_1d(low_adj, n, "low_adj")
        c = _validate_float_1d(close_adj, n, "close_adj")
        vr = _validate_float_1d(vol_raw, n, "vol_raw")
        va = _validate_float_1d(vol_adj, n, "vol_adj")
        dv = _validate_float_1d(dollar_vol_raw, n, "dollar_vol_raw")

        act = _validate_bool_mask_1d(active_mask, n, "active_mask")
        trd = (
            act.copy()
            if traded_mask is None
            else _validate_bool_mask_1d(traded_mask, n, "traded_mask")
        )

        cols = (
            np.arange(n, dtype=np.int64)
            if col_indices is None
            else _validate_int_1d(col_indices, n, "col_indices")
        )
        if np.unique(cols).size != n:
            raise SanitizerInvarianceError("DUPLICATE_DS2_COL_INDICES within session")

        schema_tag_str = str(source_schema_tag)
        schema_reset = (
            self._last_source_schema_tag is not None
            and schema_tag_str != self._last_source_schema_tag
        )
        gap_reset = self._last_day_int is not None and (d_i - self._last_day_int) > int(
            self.cfg.gap_reset_days
        )
        if (
            not (schema_reset or gap_reset)
            and self._bound_col_indices is not None
            and not np.array_equal(cols, self._bound_col_indices)
        ):
            raise SanitizerInvarianceError(
                "COL_INDICES_ORDER_CHANGED_WITHOUT_RESET: permuting col_indices across "
                "continuous sessions would mix per-asset causal rolling histories"
            )

        if quality_flags_u16 is not None:
            qf_in = _validate_u16_1d(quality_flags_u16, n, "quality_flags_u16")
            qf_clean, n_qf_stripped = strip_banned_qf_provenance_bits(qf_in)
        else:
            qf_clean = np.zeros((n,), dtype=np.uint16)
            n_qf_stripped = 0

        # Parse optional confirmed PIT corporate-action split multipliers (before state mutation!)
        confirmed_q = np.ones((n,), dtype=np.float64)
        if confirmed_split_factors is not None:
            if isinstance(confirmed_split_factors, Mapping):
                norm_splits: dict[int, float] = {}
                for k_raw, v_raw in confirmed_split_factors.items():
                    if isinstance(k_raw, (bool, np.bool_)) or not isinstance(
                        k_raw, (int, np.integer)
                    ):
                        raise ValueError(f"confirmed_split_factors key must be int, got {k_raw!r}")
                    qf_v = float(v_raw)
                    if not math.isfinite(qf_v) or qf_v <= 0.0:
                        raise ValueError(f"Invalid confirmed split factor {v_raw!r}")
                    norm_splits[int(k_raw)] = qf_v
                for pos, col_id in enumerate(cols.tolist()):
                    q_val = norm_splits.get(int(col_id))
                    if q_val is not None:
                        confirmed_q[pos] = q_val
            else:
                q_arr = _validate_float_1d(confirmed_split_factors, n, "confirmed_split_factors")
                if not np.all(np.isfinite(q_arr) & (q_arr > 0.0)):
                    raise ValueError("confirmed_split_factors must be finite and strictly > 0")
                confirmed_q = q_arr

        # All validations passed — now commit state transitions atomically!
        if schema_reset or gap_reset:
            self.reset_all()
            if gap_reset:
                self.telemetry.n_gap_resets += 1
            if schema_reset:
                self.telemetry.n_schema_resets += 1
        self._last_day_int = d_i
        self._last_source_schema_tag = schema_tag_str
        self._bound_col_indices = cols.copy()
        self.telemetry.n_banned_qf_bits_stripped += n_qf_stripped

        # Per-session telemetry counters
        s_vol_rep = 0
        s_vol_quar = 0
        s_brk_bf = 0
        s_unt_zero = 0
        s_seam_quar = 0
        s_split = 0
        s_bad_tick = 0
        s_dec_shift = 0

        vol_quarantined = np.zeros((n,), dtype=bool)
        seam_quarantined = np.zeros((n,), dtype=bool)

        # Stage 1: Verified Mode-A overlay application
        has_overlays = bool(
            self.overlays.vol_repairs
            or self.overlays.brk_backfills
            or self.overlays.untraded_vol_repairs
            or self.overlays.seam_2000_quarantines
        )
        if has_overlays:
            for pos, col_id in enumerate(cols.tolist()):
                key = (d_i, int(col_id))
                bf = self.overlays.brk_backfills.get(key)
                if bf is not None:
                    bo, bh, blo, bc, bvr, bva, bdv = bf
                    o[pos] = bo
                    h[pos] = bh
                    lo[pos] = blo
                    c[pos] = bc
                    vr[pos] = bvr
                    va[pos] = bva
                    dv[pos] = bdv
                    act[pos] = True
                    trd[pos] = True
                    s_brk_bf += 1

                vrep = self.overlays.vol_repairs.get(key)
                if vrep is not None:
                    rv_after, va_after, dv_after, flag_code = vrep
                    dv_before = dv[pos] if math.isfinite(dv[pos]) else 0.0
                    if not math.isfinite(dv_after) or "QUARANTINED" in flag_code.upper():
                        vol_quarantined[pos] = True
                        vr[pos] = 0.0
                        va[pos] = 0.0
                        dv[pos] = 0.0
                        s_vol_quar += 1
                        self.telemetry.max_dv_delta_usd = max(
                            self.telemetry.max_dv_delta_usd, abs(dv_before)
                        )
                    else:
                        vr[pos] = rv_after if math.isfinite(rv_after) else 0.0
                        va[pos] = va_after if math.isfinite(va_after) else 0.0
                        dv[pos] = dv_after
                        s_vol_rep += 1
                        self.telemetry.max_dv_delta_usd = max(
                            self.telemetry.max_dv_delta_usd, abs(dv_before - dv_after)
                        )

                if key in self.overlays.untraded_vol_repairs and (
                    va[pos] != 0.0 or vr[pos] != 0.0 or dv[pos] != 0.0
                ):
                    vr[pos] = 0.0
                    va[pos] = 0.0
                    dv[pos] = 0.0
                    s_unt_zero += 1

                if key in self.overlays.seam_2000_quarantines:
                    seam_quarantined[pos] = True
                    s_seam_quar += 1

        # Universal inactive-row volume zeroing (cures DMAR & inactive vol_adj > 0 symmetrically)
        inact_nonzero = (~act) & (
            (np.isfinite(va) & (va != 0.0))
            | (np.isfinite(vr) & (vr != 0.0))
            | (np.isfinite(dv) & (dv != 0.0))
        )
        n_extra_unt = int(np.count_nonzero(inact_nonzero))
        if n_extra_unt > 0:
            vr[inact_nonzero] = 0.0
            va[inact_nonzero] = 0.0
            dv[inact_nonzero] = 0.0
            s_unt_zero += n_extra_unt

        # Enforce OHLC finite positive sanity on active bars
        ohlc_ok = (
            act
            & np.isfinite(o)
            & np.isfinite(h)
            & np.isfinite(lo)
            & np.isfinite(c)
            & (o > 0.0)
            & (h > 0.0)
            & (lo > 0.0)
            & (c > 0.0)
        )
        # Symmetric envelope repair if any synthetic test passes h < l or o/c outside [l, h]
        if np.any(ohlc_ok):
            h_fix = np.maximum(np.maximum(h, lo), np.maximum(o, c))
            l_fix = np.minimum(np.minimum(h, lo), np.minimum(o, c))
            h = np.where(ohlc_ok, h_fix, h)
            lo = np.where(ohlc_ok, l_fix, lo)

        # Stage 2: Split-invariant dollar volume & spike-proof causal median ADV
        # Count cured vol_adj split-asymmetry cells (`|dv / (c * va)| > 5x` or `< 0.2x`)
        # B5: Masked multiply avoids `Inf * 0` RuntimeWarning on inactive corrupted assets!
        cv = np.zeros((n,), dtype=np.float64)
        cv_mask = ohlc_ok & np.isfinite(va) & (va > 0.0)
        np.multiply(c, va, out=cv, where=cv_mask)
        dv_ok = ohlc_ok & (~vol_quarantined) & np.isfinite(dv) & (dv > 0.0)
        both_big = dv_ok & (dv > 100.0) & np.isfinite(cv) & (cv > 100.0)
        dv_cv_div = np.zeros((n,), dtype=bool)
        if np.any(both_big):
            ratio_dv_cv = dv[both_big] / cv[both_big]
            dv_cv_div[both_big] = (ratio_dv_cv > 5.0) | (ratio_dv_cv < 0.2)
        n_dv_cv_cured = int(np.count_nonzero(dv_cv_div))
        self.telemetry.n_dv_vs_cv_gt5x_cured += n_dv_cv_cured

        dv_clean = np.where(dv_ok, dv, 0.0)

        # Reset per-asset rolling state if asset was inactive for > gap_reset_days
        asset_gap_reset = ohlc_ok & (
            (self._prev_active_day > -(10**8))
            & ((d_i - self._prev_active_day) > int(self.cfg.gap_reset_days))
        )
        if np.any(asset_gap_reset):
            self._reset_assets(asset_gap_reset)

        # Stage 3: Strictly causal bad-tick guard & confirmed-PIT / diagnostic split guard (<= t!)
        feature_valid = ohlc_ok & (~vol_quarantined) & (~seam_quarantined)
        feature_price_trusted = feature_valid.copy()
        bad_tick_mask = np.zeros((n,), dtype=bool)
        split_discontinuity_flag = np.zeros((n,), dtype=bool)
        split_rebased_mask = np.zeros((n,), dtype=bool)
        ret_1d_clean = np.zeros((n,), dtype=np.float64)
        s_split_disc = 0

        # Protect 100% of genuine bankruptcy/delisting bars (`bit 12`) from Stage 3a/3b!
        is_bankruptcy = (qf_clean & np.uint16(1 << QF_BIT_BANKRUPTCY_DELIST_PRESERVED)) != 0
        n_bkr_bars = int(np.count_nonzero(ohlc_ok & is_bankruptcy))
        self.telemetry.n_bankruptcy_bars_protected += n_bkr_bars

        # B4: Apply explicit PIT-confirmed corporate-action splits INCLUDING across halts!
        has_prior_clean = np.isfinite(self._prev_clean_c) & (self._prev_clean_c > 0.0)
        has_confirmed_split = (
            (ohlc_ok | has_prior_clean) & (~is_bankruptcy) & (np.abs(confirmed_q - 1.0) > 1e-12)
        )
        for idx in np.flatnonzero(has_confirmed_split).tolist():
            q_f = float(confirmed_q[idx])
            self._split_mult[idx] /= q_f
            if (not ohlc_ok[idx]) and math.isfinite(float(self._prev_raw_c[idx])):
                # Align lagged raw close across halt so resumption never false-fires Stage 3b!
                self._prev_raw_c[idx] *= q_f
            split_rebased_mask[idx] = True
            s_split += 1

        has_prev = ohlc_ok & np.isfinite(self._prev_raw_c) & (self._prev_raw_c > 0.0)
        cand_idx = np.flatnonzero(has_prev)
        w_adv = int(self.cfg.adv_window)

        for idx in cand_idx.tolist():
            if seam_quarantined[idx] or is_bankruptcy[idx] or split_rebased_mask[idx]:
                continue
            prev_rc = float(self._prev_raw_c[idx])
            prev_adv = float(self._prev_adv_med[idx])
            curr_o = float(o[idx])
            curr_c = float(c[idx])
            curr_vr = float(vr[idx]) if math.isfinite(vr[idx]) else 0.0
            curr_dv = float(dv_clean[idx])
            raw_lr = math.log(curr_c / prev_rc)

            # 3a. Causal 1-day decimal-shift / low-volume bad-tick guard (never suppresses twice!)
            if self._bad_tick_hold_age[idx] == 0:
                dv_floor = max(
                    self.cfg.bad_tick_min_dv_usd,
                    self.cfg.bad_tick_min_dv_adv_frac * prev_adv,
                )
                # Carbon GUARD-SAN-01: require curr_dv < dv_floor so high-turnover Ch-11 collapses
                # are NEVER masked while 10^-3 decimal shifts (CLAR $8, INVA $5,950) remain caught!
                is_dec_shift = (
                    (prev_rc >= self.cfg.decimal_shift_prev_px_min)
                    and (curr_c < self.cfg.decimal_shift_curr_px_max)
                    and (curr_o < self.cfg.decimal_shift_curr_open_max)
                    and (curr_dv < dv_floor)
                )
                is_low_vol_bt = (abs(raw_lr) > self.cfg.bad_tick_log_ret_thresh) and (
                    (curr_vr <= self.cfg.bad_tick_max_vol_raw) or (curr_dv < dv_floor)
                )
                if is_dec_shift or is_low_vol_bt:
                    bad_tick_mask[idx] = True
                    feature_valid[idx] = False
                    feature_price_trusted[idx] = False
                    self._bad_tick_hold_age[idx] = 1
                    s_bad_tick += 1
                    if is_dec_shift:
                        s_dec_shift += 1
                    self.telemetry.max_ret_delta_log = max(
                        self.telemetry.max_ret_delta_log, abs(raw_lr)
                    )
                    # Hold prev_raw_c & prev_clean_c unchanged for 1 session (0 future peek!)
                    continue

            # 3b. Diagnostic unadjusted-split discontinuity detector (auto-rebase OFF by default!)
            if (
                prev_rc >= self.cfg.split_min_price
                and curr_o >= self.cfg.split_min_price
                and curr_c >= self.cfg.split_min_price
            ):
                rho = curr_o / prev_rc
                # Quick screen before ratio loop (fast O(1) reject for 99.99% of normal days)
                if rho >= 1.85 or rho <= 0.55:
                    intraday_body = abs(math.log(curr_c / curr_o))
                    dv_cont_floor = max(
                        self.cfg.split_min_dv_usd,
                        self.cfg.split_min_dv_adv_frac * prev_adv,
                    )
                    if intraday_body <= self.cfg.split_max_intraday_log_body and (
                        curr_dv >= dv_cont_floor or prev_adv <= 0.0
                    ):
                        best_q = 0.0
                        best_err = 1e9
                        for q_cand in ALL_SPLIT_RATIOS:
                            err = abs(rho / q_cand - 1.0)
                            if err < best_err:
                                best_err = err
                                best_q = q_cand
                        if best_err <= self.cfg.split_ratio_tol and best_q > 0.0:
                            split_discontinuity_flag[idx] = True
                            s_split_disc += 1
                            if self.cfg.enable_heuristic_ohlcv_split_rebase:
                                self._split_mult[idx] /= best_q
                                split_rebased_mask[idx] = True
                                s_split += 1
                                adj_lr = math.log(curr_c / (best_q * prev_rc))
                                self.telemetry.max_ret_delta_log = max(
                                    self.telemetry.max_ret_delta_log, abs(raw_lr - adj_lr)
                                )
                            else:
                                # Astra Turn-03: flag untrusted price without heuristic auto-rebase
                                feature_price_trusted[idx] = False

        # Apply cumulative split multiplier & HOLD prev_clean_c on bad_tick_mask (Carbon #818/N02!)
        o_clean = np.full((n,), np.nan, dtype=np.float64)
        h_clean = np.full((n,), np.nan, dtype=np.float64)
        l_clean = np.full((n,), np.nan, dtype=np.float64)
        c_clean = np.full((n,), np.nan, dtype=np.float64)
        np.multiply(o, self._split_mult, out=o_clean, where=ohlc_ok)
        np.multiply(h, self._split_mult, out=h_clean, where=ohlc_ok)
        np.multiply(lo, self._split_mult, out=l_clean, where=ohlc_ok)
        np.multiply(c, self._split_mult, out=c_clean, where=ohlc_ok)

        hold_bad = bad_tick_mask & np.isfinite(self._prev_clean_c) & (self._prev_clean_c > 0.0)
        if np.any(hold_bad):
            o_clean[hold_bad] = self._prev_clean_c[hold_bad]
            h_clean[hold_bad] = self._prev_clean_c[hold_bad]
            l_clean[hold_bad] = self._prev_clean_c[hold_bad]
            c_clean[hold_bad] = self._prev_clean_c[hold_bad]
        if np.any(bad_tick_mask):
            dv_clean[bad_tick_mask] = 0.0

        # Compute clean 1d log-return against prev_clean_c (with 1d bad-tick hold!)
        ret_valid = (
            ohlc_ok
            & (~bad_tick_mask)
            & (~seam_quarantined)
            & np.isfinite(self._prev_clean_c)
            & (self._prev_clean_c > 0.0)
        )
        if np.any(ret_valid):
            ret_1d_clean[ret_valid] = np.log(c_clean[ret_valid] / self._prev_clean_c[ret_valid])

        # Advance price & ADV ring buffers strictly for non-bad-tick, non-quarantined active bars
        adv_push = ohlc_ok & (~bad_tick_mask) & (~seam_quarantined) & dv_ok
        push_idx = np.flatnonzero(adv_push)
        if push_idx.size > 0:
            ptrs = self._dv_ptr[push_idx]
            self._dv_ring[ptrs, push_idx] = dv_clean[push_idx]
            self._dv_valid_ring[ptrs, push_idx] = True
            self._dv_ptr[push_idx] = (ptrs + 1) % w_adv

        adv_med_21d = _fast_ring_median_fp64(self._dv_ring, self._dv_valid_ring)
        self._prev_adv_med = adv_med_21d

        # Update prev_raw_c / prev_clean_c & clear bad_tick_hold_age for accepted bars
        accept_px = ohlc_ok & (~bad_tick_mask) & (~seam_quarantined)
        if np.any(accept_px):
            self._prev_raw_c[accept_px] = c[accept_px]
            self._prev_clean_c[accept_px] = c_clean[accept_px]
            self._prev_active_day[accept_px] = d_i
            self._bad_tick_hold_age[accept_px] = 0

        # Stage 4: Flat 4-way bar (O==H==L==C) & stale-close run geometry hygiene
        # Astra Turn-03: neutral CLV=0 on flat bars, ZERO C2C floor in PK/GK (no gap double-count!)
        is_flat_bar = ohlc_ok & (h_clean <= l_clean * (1.0 + self.cfg.flat_bar_rel_tol))
        n_flat = int(np.count_nonzero(is_flat_bar))

        clv_clean = np.zeros((n,), dtype=np.float64)
        intraday_range_valid = ohlc_ok & (~is_flat_bar) & (~bad_tick_mask)
        if np.any(intraday_range_valid):
            rng = h_clean[intraday_range_valid] - l_clean[intraday_range_valid]
            clv_clean[intraday_range_valid] = np.clip(
                (
                    2.0 * c_clean[intraday_range_valid]
                    - h_clean[intraday_range_valid]
                    - l_clean[intraday_range_valid]
                )
                / rng,
                -1.0,
                1.0,
            )

        parkinson_var = np.zeros((n,), dtype=np.float64)
        gk_var = np.zeros((n,), dtype=np.float64)
        if np.any(intraday_range_valid):
            hl_log = np.log(h_clean[intraday_range_valid] / l_clean[intraday_range_valid])
            co_log = np.log(c_clean[intraday_range_valid] / o_clean[intraday_range_valid])
            parkinson_var[intraday_range_valid] = (hl_log * hl_log) / (4.0 * math.log(2.0))
            gk_var[intraday_range_valid] = np.maximum(
                0.5 * hl_log * hl_log - (2.0 * math.log(2.0) - 1.0) * co_log * co_log,
                0.0,
            )

        # Stale zero-return 21d rolling frequency & consecutive equal-close run counter
        is_zero_ret = ret_valid & (np.abs(ret_1d_clean) < self.cfg.stale_zero_ret_eps)
        self._consec_eq_close = np.where(
            is_zero_ret, self._consec_eq_close + 1, np.where(ohlc_ok, 0, self._consec_eq_close)
        )
        w_st = int(self.cfg.stale_window)
        st_idx = np.flatnonzero(ret_valid)
        if st_idx.size > 0:
            s_ptrs = self._stale_ptr[st_idx]
            self._stale_ring[s_ptrs, st_idx] = is_zero_ret[st_idx].astype(np.uint8)
            self._stale_valid_ring[s_ptrs, st_idx] = True
            self._stale_ptr[st_idx] = (s_ptrs + 1) % w_st
        st_cnt = np.sum(self._stale_valid_ring, axis=0, dtype=np.float64)
        st_sum = np.sum(
            np.where(self._stale_valid_ring, self._stale_ring, 0), axis=0, dtype=np.float64
        )
        stale_zero_ret_freq_21d = np.where(st_cnt > 0.0, st_sum / np.maximum(st_cnt, 1.0), 0.0)

        # Split-invariant volume surprise & log dollar volume (zeroed on bad_tick_mask!)
        dv_feat_ok = dv_ok & (~bad_tick_mask)
        log_dv_clean = np.zeros((n,), dtype=np.float64)
        np.log1p(dv_clean, out=log_dv_clean, where=dv_feat_ok)
        vol_surprise_clean = np.zeros((n,), dtype=np.float64)
        vs_mask = dv_feat_ok & (adv_med_21d > 0.0)
        if np.any(vs_mask):
            vol_surprise_clean[vs_mask] = np.log(
                (dv_clean[vs_mask] + 1.0) / (adv_med_21d[vs_mask] + 1.0)
            )

        # Accumulate telemetry
        self.telemetry.sessions_processed += 1
        self.telemetry.n_wave2_vol_repairs += s_vol_rep
        self.telemetry.n_wave2_vol_quarantined += s_vol_quar
        self.telemetry.n_brk_backfills += s_brk_bf
        self.telemetry.n_untraded_vol_zeroed += s_unt_zero
        self.telemetry.n_seam_2000_quarantined += s_seam_quar
        self.telemetry.n_split_discontinuities_flagged += s_split_disc
        self.telemetry.n_split_rebases += s_split
        self.telemetry.n_bad_ticks_guarded += s_bad_tick
        self.telemetry.n_decimal_shifts_guarded += s_dec_shift
        self.telemetry.n_flat_bars_handled += n_flat

        self.telemetry.record_session(
            {
                "day_int": d_i,
                "source_schema_tag": schema_tag_str,
                "gap_reset": gap_reset,
                "schema_reset": schema_reset,
                "n_active": int(np.count_nonzero(ohlc_ok)),
                "n_feature_valid": int(np.count_nonzero(feature_valid)),
                "n_feature_price_trusted": int(np.count_nonzero(feature_price_trusted)),
                "n_vol_repairs": s_vol_rep,
                "n_vol_quarantined": s_vol_quar,
                "n_brk_backfills": s_brk_bf,
                "n_untraded_vol_zeroed": s_unt_zero,
                "n_seam_quarantined": s_seam_quar,
                "n_dv_vs_cv_gt5x_cured": n_dv_cv_cured,
                "n_qf_stripped": n_qf_stripped,
                "n_bankruptcy_protected": n_bkr_bars,
                "n_split_discontinuities_flagged": s_split_disc,
                "n_split_rebases": s_split,
                "n_bad_ticks_guarded": s_bad_tick,
                "n_decimal_shifts_guarded": s_dec_shift,
                "n_flat_bars": n_flat,
            },
            keep_log=self.keep_session_logs,
        )

        return {
            "day_int": d_i,
            "enabled": True,
            "source_schema_tag": schema_tag_str,
            "schema_reset": schema_reset,
            "open_clean": o_clean.astype(np.float32),
            "high_clean": h_clean.astype(np.float32),
            "low_clean": l_clean.astype(np.float32),
            "close_clean": c_clean.astype(np.float32),
            "open_clean_fp64": o_clean,
            "high_clean_fp64": h_clean,
            "low_clean_fp64": l_clean,
            "close_clean_fp64": c_clean,
            "vol_raw_clean": vr.astype(np.float32),
            "vol_adj_clean": va.astype(np.float32),
            "dv_clean": dv_clean.astype(np.float32),
            "dv_clean_fp64": dv_clean,
            "adv_med_21d": adv_med_21d.astype(np.float32),
            "log_dv_clean": log_dv_clean.astype(np.float32),
            "vol_surprise_clean": vol_surprise_clean.astype(np.float32),
            "ret_1d_clean": ret_1d_clean.astype(np.float32),
            "clv_clean": clv_clean.astype(np.float32),
            "parkinson_var_clean": parkinson_var.astype(np.float32),
            "gk_var_clean": gk_var.astype(np.float32),
            "intraday_range_valid": intraday_range_valid,
            "is_flat_bar": is_flat_bar,
            "stale_zero_ret_freq_21d": stale_zero_ret_freq_21d.astype(np.float32),
            "consec_eq_close_run": self._consec_eq_close.copy(),
            "active_clean": ohlc_ok,
            "traded_clean": trd & ohlc_ok,
            "feature_valid_asof": feature_valid,
            "feature_price_trusted": feature_price_trusted,
            "bad_tick_masked": bad_tick_mask,
            "split_discontinuity_flag": split_discontinuity_flag,
            "split_rebased_mask": split_rebased_mask,
            "quality_flags_clean": qf_clean,
        }

    def sanitize_target_validity(
        self,
        *,
        day_int: int,
        target_valid_mask: Any,
        traded_t: Any,
        traded_next: Any | None = None,
        quality_flags_t: Any | None = None,
        quality_flags_next: Any | None = None,
        is_terminal_delist_t: Any | None = None,
        bad_tick_masked_t: Any | None = None,
        col_indices: np.ndarray | None = None,
        is_training_split: bool = True,
    ) -> np.ndarray:
        """Scrub stale-close & provably corrupt non-exec targets while preserving 100% bankruptcies.

        Strictly separates label hygiene from feature streaming so `step_session` remains 0-ULP
        prefix-cut invariant. Never masks `bit 12` (`BANKRUPTCY_DELIST_PRESERVED`) or explicit
        `is_terminal_delist_t` settlement rows!
        """
        d_i = validate_epoch_day_seal(
            day_int,
            max_allowed_epoch_day=self.cfg.max_allowed_epoch_day,
            enforce_discovery_seal=self.cfg.enforce_discovery_seal,
            forbid_reserve=self.cfg.forbid_reserve,
            context="DS2StreamingSanitizerV15.sanitize_target_validity",
        )
        tv_raw = np.asarray(target_valid_mask)
        if tv_raw.ndim != 1:
            raise ValueError(f"target_valid_mask must be 1D, got shape={tv_raw.shape}")
        tv = _validate_bool_mask_1d(tv_raw, int(tv_raw.shape[0]), "target_valid_mask")
        if not self.cfg.enabled:
            return tv

        n = tv.shape[0]

        def _req_1d_bool(arr_like: Any, label: str) -> np.ndarray:
            return _validate_bool_mask_1d(arr_like, n, label)

        def _req_1d_u16(arr_like: Any, label: str) -> np.ndarray:
            return _validate_u16_1d(arr_like, n, label)

        # B5: Validate ALL masks & indices BEFORE mutating any telemetry counter!
        trd_t = _req_1d_bool(traded_t, "traded_t")
        trd_nx = None if traded_next is None else _req_1d_bool(traded_next, "traded_next")
        td_t = (
            None
            if is_terminal_delist_t is None
            else _req_1d_bool(is_terminal_delist_t, "is_terminal_delist_t")
        )
        qf_t = None if quality_flags_t is None else _req_1d_u16(quality_flags_t, "quality_flags_t")
        qf_nx = (
            None
            if quality_flags_next is None
            else _req_1d_u16(quality_flags_next, "quality_flags_next")
        )
        bt_t = (
            None
            if bad_tick_masked_t is None
            else _req_1d_bool(bad_tick_masked_t, "bad_tick_masked_t")
        )
        cols = (
            np.arange(n, dtype=np.int64)
            if col_indices is None
            else _validate_int_1d(col_indices, n, "col_indices")
        )

        # Identify protected bankruptcy / terminal-delisting rows (100% preserved!)
        protected = np.zeros((n,), dtype=bool)
        if td_t is not None:
            protected |= td_t
        if qf_t is not None:
            protected |= (qf_t & np.uint16(1 << QF_BIT_BANKRUPTCY_DELIST_PRESERVED)) != 0
        if qf_nx is not None:
            protected |= (qf_nx & np.uint16(1 << QF_BIT_BANKRUPTCY_DELIST_PRESERVED)) != 0

        # 1. Stale-close quarantine: overlay mask + universal `traded[t] & (~traded[t+1])`
        stale_drop = np.zeros((n,), dtype=bool)
        if self.overlays.stale_close_quarantines:
            stale_drop |= self.overlays.stale_close_quarantines.contains_day_cols(d_i, cols)
        if trd_nx is not None:
            stale_drop |= trd_t & (~trd_nx)
        stale_drop &= ~protected

        # 2. Training-only corrupt quote/split scrubbing (NEVER outcome-delete eval targets!)
        corrupt_drop = np.zeros((n,), dtype=bool)
        if is_training_split:
            mask_u16 = np.uint16(NONEXEC_CORRUPT_TARGET_QF_MASK)
            if qf_t is not None:
                corrupt_drop |= (qf_t & mask_u16) != 0
            if qf_nx is not None:
                corrupt_drop |= (qf_nx & mask_u16) != 0
            if bt_t is not None:
                corrupt_drop |= bt_t
        corrupt_drop &= ~protected

        # Commit telemetry counters atomically after all validations & computations pass
        n_bkr = int(np.count_nonzero(tv & protected))
        n_stale = int(np.count_nonzero(tv & stale_drop))
        tv &= ~stale_drop
        n_corrupt = int(np.count_nonzero(tv & corrupt_drop))
        tv &= ~corrupt_drop
        self.telemetry.n_bankruptcy_targets_preserved += n_bkr
        self.telemetry.n_stale_close_targets_quarantined += n_stale
        self.telemetry.n_nonexec_corrupt_targets_quarantined += n_corrupt

        return tv


# ---------------------------------------------------------------------------
# Stage 5: DS1 (1926-1999) 8-Layer Collision Cure & fm8_partition_id Split
# ---------------------------------------------------------------------------


def select_ds1_era_stratified_indices(
    day_ints: Sequence[int] | np.ndarray,
    max_sessions: int,
) -> np.ndarray:
    """Select up to `max_sessions` DS1 indices uniformly across all 4 historical eras.

    Replaces tail-only `[-n:]` slicing (which discarded 1926-1991 whenever `max_sessions <= 2021`).
    Eras:
      - E0: 1926-1952 (`day_int <= -6210`, 1952-12-31)
      - E1: 1953-1961 (`-6209 <= day_int <= -2923`, 1961-12-31)
      - E2: 1962-1991 (`-2922 <= day_int <= 8034`, 1991-12-31)
      - E3: 1992-1999 (`8035 <= day_int <= 10956`, 1999-12-31)
    """
    days = validate_epoch_days_array_seal(
        day_ints,
        max_allowed_epoch_day=DS1_END_EPOCH_DAY,
        enforce_discovery_seal=True,
        forbid_reserve=True,
        context="select_ds1_era_stratified_indices",
    )
    n_tot = int(days.size)
    cap = int(max_sessions)
    if cap <= 0 or cap >= n_tot:
        return np.arange(n_tot, dtype=np.int64)

    era_bounds = (
        (-(10**9), -6210),  # 1926-1952
        (-6209, -2923),  # 1953-1961
        (-2922, 8034),  # 1962-1991
        (8035, DS1_END_EPOCH_DAY),  # 1992-1999
    )
    buckets = [np.flatnonzero((days >= lo) & (days <= hi)) for lo, hi in era_bounds]
    non_empty = [b for b in buckets if b.size > 0]
    if not non_empty:
        return np.arange(min(cap, n_tot), dtype=np.int64)

    # Water-filling equal-quota allocation across non-empty eras
    alloc = [0] * len(non_empty)
    remaining = cap
    active_e = list(range(len(non_empty)))
    while remaining > 0 and active_e:
        share = max(1, remaining // len(active_e))
        next_active: list[int] = []
        for ei in active_e:
            avail = int(non_empty[ei].size) - alloc[ei]
            take = min(avail, share, remaining)
            alloc[ei] += take
            remaining -= take
            if alloc[ei] < int(non_empty[ei].size):
                next_active.append(ei)
            if remaining == 0:
                break
        active_e = next_active

    chosen: list[np.ndarray] = []
    for b, k in zip(non_empty, alloc, strict=True):
        if k <= 0:
            continue
        if k >= b.size:
            chosen.append(b)
        else:
            pos = np.linspace(0, b.size - 1, num=k, dtype=np.int64)
            chosen.append(b[pos])
    return np.sort(np.concatenate(chosen)).astype(np.int64)


def compute_ds1_era_weights(day_ints: Sequence[int] | np.ndarray) -> np.ndarray:
    """Compute balanced 3-regime SSL curriculum weights (`0.20 / 0.40 / 0.40` per #795 DS1-6)."""
    days = validate_epoch_days_array_seal(
        day_ints,
        max_allowed_epoch_day=DS1_END_EPOCH_DAY,
        enforce_discovery_seal=True,
        forbid_reserve=True,
        context="compute_ds1_era_weights",
    )
    # 1926-1961 (CRSP macro cycles): 0.20 | 1962-1991: 0.40 | 1992-1999: 0.40
    m0 = days <= -2923
    m1 = (days > -2923) & (days <= 8034)
    m2 = days > 8034
    targets = ((m0, 0.20), (m1, 0.40), (m2, 0.40))
    present_mass = sum(w for m, w in targets if np.any(m))
    weights = np.zeros((days.size,), dtype=np.float64)
    for m, w in targets:
        cnt = int(np.count_nonzero(m))
        if cnt > 0:
            weights[m] = (w / present_mass) / float(cnt)
    return weights.astype(np.float32)


def deterministic_ds1_subsample(
    asset_ids: np.ndarray,
    max_assets: int,
    *,
    epoch: int = 0,
) -> np.ndarray:
    """Deterministic epoch-rotating subset indices replacing broken `argsort(-1e7)` prefix bias."""
    aids = np.asarray(asset_ids, dtype=np.int64).reshape(-1)
    n = int(aids.size)
    if max_assets <= 0 or n <= int(max_assets):
        return np.arange(n, dtype=np.int64)
    keys = _splitmix64_hash_array(aids, epoch=int(epoch))
    order = np.argsort(keys, kind="mergesort")[: int(max_assets)]
    return np.sort(order).astype(np.int64)


def load_ds1_crsp_portfolio_ids_from_master_map(sealed_root: str | Path) -> frozenset[int]:
    """Read reconciled 68 CRSP_PORTFOLIO_1926 legacy_asset_ids from asset_uid_master_map."""
    import pyarrow.parquet as pq

    p_map = (
        Path(sealed_root)
        / "v15_clean_data_layer/full_dataset_overlays/asset_uid_master_map.parquet"
    )
    validate_source_path_allowlist(p_map, market="US")
    tbl = pq.read_table(p_map, columns=["universe", "instrument_type_name", "legacy_asset_id"])
    out = {
        int(aid)
        for u, it, aid in zip(
            tbl["universe"].to_pylist(),
            tbl["instrument_type_name"].to_pylist(),
            tbl["legacy_asset_id"].to_pylist(),
            strict=True,
        )
        if str(u) == "US_1926_CENTURY" and str(it) == "CRSP_PORTFOLIO_1926"
    }
    if len(out) != len(DS1_US_CRSP_PORTFOLIO_IDS) or frozenset(out) != DS1_US_CRSP_PORTFOLIO_IDS:
        raise SanitizerInvarianceError(
            f"INCOMPLETE_OR_DRIFTED_CRSP_PORTFOLIO_REGISTRY: expected 68 reconciled IDs "
            f"15400..15467, got len={len(out)}"
        )
    return frozenset(out)


class DS1StreamingSanitizerV15:
    """Cures all 8 DS1 (1926-1999) schema/scale/inverted-vol/partition defects strictly causally."""

    def __init__(
        self,
        *,
        market: str = "US",
        enabled: bool = True,
        crsp_asset_ids: frozenset[int] | Sequence[int] | None = None,
        crsp_portfolio_uids: frozenset[int] | Sequence[int] | None = None,
        keep_session_logs: bool = True,
    ) -> None:
        self.market = str(market).upper().strip()
        if self.market not in ("US", "CN"):
            raise ValueError(f"Unsupported DS1 market: {market!r}")
        self.enabled = bool(enabled)
        reg = (
            crsp_portfolio_uids
            if crsp_portfolio_uids is not None
            else (crsp_asset_ids if crsp_asset_ids is not None else DS1_US_CRSP_PORTFOLIO_IDS)
        )
        self.crsp_asset_ids = frozenset(int(x) for x in reg)
        self.keep_session_logs = bool(keep_session_logs)
        self.telemetry = SanitizerAuditTelemetry()
        self._recent_days: deque[int] = deque()
        self._last_day_int: int | None = None
        # Strictly lagged t-1 CRSP portfolio returns (`aid -> ret_t_minus_1`)
        self._crsp_id_list = sorted(self.crsp_asset_ids)
        self._crsp_id_to_slot = {aid: i for i, aid in enumerate(self._crsp_id_list)}
        self._prev_crsp_ret = np.zeros((len(self._crsp_id_list),), dtype=np.float32)
        self._prev_crsp_valid = np.zeros((len(self._crsp_id_list),), dtype=bool)

    def sanitize_session(
        self,
        *,
        day_int: int,
        asset_ids: Any,
        prices_7: Any,
        target_returns: Any | None = None,
        target_valid_mask: Any | None = None,
        max_single_stock_assets: int = 0,
        epoch: int = 0,
    ) -> dict[str, Any]:
        """Sanitize one DS1 (1926-1999) session with hard FM-8 partition split & Blom alignment."""
        d_i = validate_epoch_day_seal(
            day_int,
            max_allowed_epoch_day=DS1_END_EPOCH_DAY,
            enforce_discovery_seal=True,
            forbid_reserve=True,
            context="DS1StreamingSanitizerV15.sanitize_session",
        )
        if self._last_day_int is not None and d_i <= self._last_day_int:
            raise SanitizerSealBreachError(
                f"NON_MONOTONIC_DS1_DAY: day_int={d_i} <= prev={self._last_day_int}"
            )
        if not self.enabled:
            self._last_day_int = d_i
            return {
                "day_int": d_i,
                "enabled": False,
                "asset_ids": asset_ids,
                "prices": prices_7,
                "target_returns": target_returns,
                "target_valid_mask": target_valid_mask,
            }

        # Atomic input validation BEFORE mutating _last_day_int / _recent_days / _prev_crsp_*!
        if isinstance(asset_ids, np.ma.MaskedArray):
            raise ValueError("MASKED_ARRAY_FORBIDDEN(asset_ids): np.ma.MaskedArray not allowed")
        if isinstance(prices_7, np.ma.MaskedArray):
            raise ValueError("MASKED_ARRAY_FORBIDDEN(prices_7): np.ma.MaskedArray not allowed")
        if isinstance(target_returns, np.ma.MaskedArray):
            raise ValueError(
                "MASKED_ARRAY_FORBIDDEN(target_returns): np.ma.MaskedArray not allowed"
            )
        if isinstance(asset_ids, Sequence) and not isinstance(asset_ids, (str, bytes, np.ndarray)):
            for x in asset_ids:
                if isinstance(x, (bool, np.bool_)):
                    raise ValueError(f"INVALID_DS1_ASSET_IDS: bool element {x!r} forbidden")
        aids_raw = np.asarray(asset_ids)
        if aids_raw.ndim != 1 or aids_raw.dtype.kind not in ("i", "u"):
            raise ValueError(
                f"Expected 1D integer asset_ids, got shape={aids_raw.shape} dtype={aids_raw.dtype}"
            )
        if aids_raw.dtype.kind == "u" and np.any(aids_raw > np.uint64(INT64_MAX)):
            raise ValueError("INVALID_DS1_ASSET_IDS: unsigned value exceeds int64 max")
        aids = aids_raw.astype(np.int64, copy=False)
        if np.unique(aids).size != aids.size:
            raise SanitizerInvarianceError("DUPLICATE_DS1_ASSET_IDS within session")
        n_all = int(aids.shape[0])

        px = np.asarray(prices_7, dtype=np.float64)
        if px.ndim != 2 or px.shape[0] != n_all or px.shape[1] < 7:
            raise ValueError(
                f"Expected prices_7 [N, >=7] matching asset_ids ({n_all}), got {px.shape}"
            )

        y_arr: np.ndarray | None = None
        if target_returns is not None:
            y_arr = np.asarray(target_returns, dtype=np.float32)
            if y_arr.ndim not in (1, 2) or y_arr.shape[0] != n_all:
                raise ValueError(f"target_returns leading dim {y_arr.shape} != n_assets={n_all}")
        tv_arr = (
            np.ones((n_all,), dtype=bool)
            if target_valid_mask is None
            else _validate_bool_mask_1d(target_valid_mask, n_all, "target_valid_mask")
        )

        # SAN-N04: Reset lagged CRSP basis & trailing calendar deque on >30d structural gaps!
        ds1_gap_reset = self._last_day_int is not None and (d_i - self._last_day_int) > 30
        if ds1_gap_reset:
            self._prev_crsp_ret.fill(0.0)
            self._prev_crsp_valid.fill(False)
            self._recent_days.clear()
            self.telemetry.n_gap_resets += 1

        # B7: Causal Saturday-aware dt & exact 365/366-day anniversary trailing session density
        dt_days = (
            1
            if (self._last_day_int is None or ds1_gap_reset)
            else max(1, min(30, d_i - self._last_day_int))
        )
        self._last_day_int = d_i
        self._recent_days.append(d_i)
        year_cutoff = _one_year_ago_epoch_day(d_i)
        year_len_days = float(d_i - year_cutoff)  # exact 365.0 or 366.0!
        while self._recent_days and self._recent_days[0] <= year_cutoff:
            self._recent_days.popleft()
        span_days = max(1, d_i - self._recent_days[0] + 1)
        if span_days >= 180:
            n_yr_causal = float(
                np.clip(len(self._recent_days) * (year_len_days / float(span_days)), 200.0, 320.0)
            )
        else:
            # Causal pre-1953 NYSE 6-day prior vs post-1952 5-day prior during initial 180d warmup
            n_yr_causal = 297.0 if d_i <= -6210 else 252.0
        vol_cal_scale = math.sqrt(n_yr_causal / 252.0)

        # Weekday check (`1970-01-01` was Thursday = 3 -> Saturday = 5)
        is_saturday = ((d_i + 3) % 7) == 5
        if is_saturday:
            self.telemetry.n_ds1_saturday_sessions += 1

        # Rescue asset_id == 0 (cures run_phase2:1426 `aids > 0` off-by-one drop!)
        if np.any(aids == 0):
            self.telemetry.n_ds1_aid_zero_rescued += int(np.count_nonzero(aids == 0))

        # Hard FM-8 partition split: CRSP_PORTFOLIO_1926 vs SINGLE_STOCK_US / SINGLE_STOCK_CN
        if self.market == "US":
            is_crsp = np.isin(aids, self._crsp_id_list)
            is_stock = ~is_crsp
            stock_fm8 = FM8_DS1_US_SINGLE_STOCK
        else:
            is_crsp = np.zeros((n_all,), dtype=bool)
            is_stock = np.ones((n_all,), dtype=bool)
            stock_fm8 = FM8_DS1_CN_SINGLE_STOCK

        # Lagged t-1 CRSP macro-sector basis strictly BEFORE updating with session t!
        lagged_crsp_basis = self._prev_crsp_ret.copy()
        lagged_crsp_valid = self._prev_crsp_valid.copy()

        def _build_partition(mask_part: np.ndarray, fm8_id: int, cap_n: int) -> dict[str, Any]:
            idx = np.flatnonzero(mask_part)
            if idx.size == 0:
                return {
                    "n_assets": 0,
                    "fm8_partition_id": fm8_id,
                    "asset_ids": np.zeros((0,), dtype=np.int64),
                    "prices_16": np.zeros((0, 16), dtype=np.float32),
                    "era_feature_mask_16": np.zeros((16,), dtype=np.float32),
                    "ds1_blom_7": np.zeros((0, 7), dtype=np.float32),
                    "ds1_ext_4": np.zeros((0, 4), dtype=np.float32),
                    "vol_rank_proxy_mono": np.zeros((0,), dtype=np.float32),
                    "realized_vol_mono": np.zeros((0,), dtype=np.float32),
                    "feature_valid_asof": np.zeros((0,), dtype=bool),
                    "ssl_next_range_valid_mask": np.zeros((0,), dtype=bool),
                    "target_returns": np.zeros((0,), dtype=np.float32),
                    "target_valid_mask": np.zeros((0,), dtype=bool),
                }
            if cap_n > 0 and idx.size > cap_n:
                sub = deterministic_ds1_subsample(aids[idx], cap_n, epoch=epoch)
                idx = idx[sub]

            a_p = aids[idx]
            x_raw = px[idx, :7]
            m_p = int(a_p.size)

            # SAN-N04: NEVER coerce NaN -> 0.0 before Blom; mark non-finite rows invalid!
            fva = (a_p >= 0) & np.all(np.isfinite(x_raw), axis=1)
            b0 = blom_normal_scores_1d(x_raw[:, 0], fva)  # ret_1d
            b1 = blom_normal_scores_1d(x_raw[:, 1], fva)  # mom_5d
            b2 = blom_normal_scores_1d(x_raw[:, 2], fva)  # mom_21d (NOT DS2 m20!)
            b3 = blom_normal_scores_1d(x_raw[:, 3], fva)  # mom_63d
            b4 = blom_normal_scores_1d(x_raw[:, 4], fva)  # mom_252d
            b5 = blom_normal_scores_1d(x_raw[:, 5], fva)  # vol_21d
            b6 = blom_normal_scores_1d(x_raw[:, 6], fva)  # vol_63d
            ds1_blom_7 = np.stack([b0, b1, b2, b3, b4, b5, b6], axis=-1).astype(np.float32)

            # Astra B-07: Map ONLY exact matching DS2 CS-z slots [7, 8, 10] (NEVER m21 -> m20!)
            prices_16 = np.zeros((m_p, 16), dtype=np.float32)
            prices_16[:, 7] = b0
            prices_16[:, 8] = b1
            prices_16[:, 10] = b5

            era_mask_16 = np.zeros((16,), dtype=np.float32)
            era_mask_16[[7, 8, 10]] = 1.0

            # Extended canonical DS1 momentum/vol block (`m21, m63, m252, v21 - v63`)
            ds1_ext_4 = np.stack([b2, b3, b4, b5 - b6], axis=-1).astype(np.float32)

            # Strictly monotonic vol rank proxy (NOT physical vol; cures dataset_v13 |z| bug!)
            v5_safe = np.where(fva, x_raw[:, 5], 0.0)
            rv_rank_proxy = np.where(
                fva,
                np.clip(
                    0.015 * np.exp(np.clip(0.35 * v5_safe, -2.0, 2.5)) * vol_cal_scale,
                    0.002,
                    0.25,
                ),
                0.0,
            ).astype(np.float32)

            # Explicitly disable fabricated ssl_next_high/low/dv on DS1!
            ssl_range_valid = np.zeros((m_p,), dtype=bool)
            # B7: Missing or non-finite targets MUST be invalidated (never valid zeros/NaN/Inf)!
            if y_arr is None:
                y_p = np.zeros((m_p,), dtype=np.float32)
                tv_p = np.zeros((m_p,), dtype=bool)
            else:
                y_p = y_arr[idx]
                y_fin = np.isfinite(y_p) if y_p.ndim == 1 else np.all(np.isfinite(y_p), axis=1)
                tv_p = tv_arr[idx] & y_fin

            return {
                "n_assets": m_p,
                "fm8_partition_id": fm8_id,
                "asset_ids": a_p,
                "prices_16": prices_16,
                "era_feature_mask_16": era_mask_16,
                "ds1_blom_7": ds1_blom_7,
                "ds1_ext_4": ds1_ext_4,
                "vol_rank_proxy_mono": rv_rank_proxy,
                "realized_vol_mono": rv_rank_proxy,
                "feature_valid_asof": fva,
                "ssl_next_range_valid_mask": ssl_range_valid,
                "target_returns": y_p,
                "target_valid_mask": tv_p,
            }

        stock_part = _build_partition(is_stock, stock_fm8, max_single_stock_assets)
        crsp_part = _build_partition(is_crsp, FM8_DS1_US_CRSP_PORTFOLIO_68, 0)

        # Update lagged CRSP-68 portfolio returns AFTER emitting t-1 lagged basis (strictly causal!)
        self._prev_crsp_valid.fill(False)
        self._prev_crsp_ret.fill(0.0)
        if crsp_part["n_assets"] > 0:
            crsp_idx = np.flatnonzero(is_crsp)
            for raw_pos in crsp_idx.tolist():
                slot = self._crsp_id_to_slot.get(int(aids[raw_pos]))
                if slot is not None:
                    val = float(px[raw_pos, 0])
                    if math.isfinite(val):
                        self._prev_crsp_ret[slot] = np.float32(val)
                        self._prev_crsp_valid[slot] = True

        self.telemetry.ds1_sessions_processed += 1
        self.telemetry.n_ds1_single_stock_rows += int(stock_part["n_assets"])
        self.telemetry.n_ds1_crsp_portfolio_rows += int(crsp_part["n_assets"])
        self.telemetry.record_session(
            {
                "ds1_day_int": d_i,
                "market": self.market,
                "dt_days": dt_days,
                "is_saturday": is_saturday,
                "n_yr_causal": round(n_yr_causal, 3),
                "n_single_stock": int(stock_part["n_assets"]),
                "n_crsp_portfolio": int(crsp_part["n_assets"]),
            },
            keep_log=self.keep_session_logs,
        )

        out: dict[str, Any] = {
            "day_int": d_i,
            "enabled": True,
            "market": self.market,
            "dt_days": dt_days,
            "is_saturday": is_saturday,
            "n_yr_causal": n_yr_causal,
            "vol_cal_scale": vol_cal_scale,
            "single_stock": stock_part,
            "crsp_portfolio": crsp_part,
            "crsp_lagged_factor_basis": lagged_crsp_basis,
            "crsp_lagged_factor_valid": lagged_crsp_valid,
            "target_is_beta_hedged": True,
            "allow_market_mode_fit": False,  # Rule DS1-4: never fit DS2 MarketModeRidgeSubHead!
        }
        if self.market == "CN":
            out["cn_has_10pct_limit_t"] = float(d_i >= CN_DS1_10PCT_LIMIT_EPOCH_DAY)
        return out


# ---------------------------------------------------------------------------
# Tier-(a) Clean Symmetric Entity, Taxonomy & Multi-Modality Rescues (#795)
# ---------------------------------------------------------------------------


def map_us_exchange_3bucket(exchange_codes: Sequence[str | None]) -> np.ndarray:
    """Deterministic US 3-bucket exchange repair eliminating the raw `AMEX=0` survivorship oracle.

    Maps:
      - `NYSE | AMEX | NYSE_MKT | NYSE_ARCA | NYSE_AMERICAN` -> `US_EXCH_NYSE_AMEX_LISTED (1)`
      - `NASDAQ | NASDAQ_GS | NASDAQ_GM | NASDAQ_CM`         -> `US_EXCH_NASDAQ_LISTED (2)`
      - `UNKNOWN | OTC | "" | None | other`                  -> `US_EXCH_UNKNOWN_OR_OTC (0)`
    """
    if isinstance(exchange_codes, (str, bytes)):
        raise TypeError("exchange_codes must be a sequence of strings, not a scalar str/bytes")
    out = np.zeros((len(exchange_codes),), dtype=np.int8)
    for i, raw in enumerate(exchange_codes):
        tok = "" if raw is None else str(raw).upper().strip()
        if tok in ("NYSE", "AMEX", "NYSE_MKT", "NYSE_ARCA", "NYSE_AMERICAN", "NYSE_AMEX_LISTED"):
            out[i] = US_EXCH_NYSE_AMEX_LISTED
        elif tok in ("NASDAQ", "NASDAQ_GS", "NASDAQ_GM", "NASDAQ_CM", "NASDAQ_LISTED"):
            out[i] = US_EXCH_NASDAQ_LISTED
        else:
            out[i] = US_EXCH_UNKNOWN_OR_OTC
    return out


class USFinraRegSHOCausalState:
    """Strictly causal (<= t) Tier-(a) FINRA RegSHO daily short-flow sanitizer (cov=0.9774).

    Enforces Astra Turn-03 mandatory `modality_receipt` train-gradient support check: local
    unbackfilled FINRA starts on `2018-08-01` (`day 17744 > TRAIN_END_EPOCH_DAY 17149`), so
    `require_train_gradient_support=True` fails closed until Tier-(b) `>= 2010` backfill lands!
    """

    def __init__(
        self,
        n_assets: int,
        *,
        ewma_span: int = 21,
        era_start_epoch_day: int = US_FINRA_REGSHO_START_EPOCH_DAY,
        train_end_epoch_day: int = TRAIN_END_EPOCH_DAY,
        require_train_gradient_support: bool = False,
    ) -> None:
        if int(n_assets) <= 0:
            raise ValueError(f"n_assets must be > 0, got {n_assets}")
        if isinstance(era_start_epoch_day, (bool, np.bool_)) or not isinstance(
            era_start_epoch_day, (int, np.integer)
        ):
            raise SanitizerSealBreachError(f"INVALID_ERA_START_EPOCH_DAY: {era_start_epoch_day!r}")
        if isinstance(train_end_epoch_day, (bool, np.bool_)) or not isinstance(
            train_end_epoch_day, (int, np.integer)
        ):
            raise SanitizerSealBreachError(f"INVALID_TRAIN_END_EPOCH_DAY: {train_end_epoch_day!r}")
        if int(train_end_epoch_day) > TRAIN_END_EPOCH_DAY:
            raise SanitizerSealBreachError(
                f"FINRA_TRAIN_END_EXCEEDS_TRAIN_CAP: "
                f"{int(train_end_epoch_day)} > {TRAIN_END_EPOCH_DAY}"
            )
        self.n_assets = int(n_assets)
        self.alpha = 2.0 / (float(ewma_span) + 1.0)
        self.era_start_epoch_day = int(era_start_epoch_day)
        self.train_end_epoch_day = int(train_end_epoch_day)
        self.require_train_gradient_support = bool(require_train_gradient_support)
        # B10: Support ALWAYS starts False until real PIT-verified train obs are ingested!
        self._n_train_pit_sessions: int = 0
        self._n_train_pit_obs: int = 0
        self._has_train_gradient_support: bool = False
        if self.require_train_gradient_support and (
            self.era_start_epoch_day > self.train_end_epoch_day
        ):
            raise SanitizerInvarianceError(
                f"MODALITY_ZERO_TRAIN_GRADIENT_SUPPORT(FINRA_REGSHO): "
                f"era_start={self.era_start_epoch_day} > train_end={self.train_end_epoch_day} "
                "(requires Tier-(b) >= 2010 backfill before SFT admission)"
            )
        self._ewma_sr = np.zeros((self.n_assets,), dtype=np.float64)
        self._has_hist = np.zeros((self.n_assets,), dtype=bool)
        self._last_day_int: int | None = None

    def modality_receipt(self) -> dict[str, Any]:
        """Return mandatory train-gradient support receipt (Astra Turn-03/04 B10)."""
        return {
            "modality_id": "us_finra_regsho_short_flow",
            "era_start_epoch_day": self.era_start_epoch_day,
            "train_end_epoch_day": self.train_end_epoch_day,
            "n_train_pit_sessions": self._n_train_pit_sessions,
            "n_train_pit_obs": self._n_train_pit_obs,
            "has_train_gradient_support": self._has_train_gradient_support,
            "admitted_for_sft": self._has_train_gradient_support,
            "tier": "tier_a_diagnostic_dev_only"
            if not self._has_train_gradient_support
            else "tier_b_backfilled_train_supported",
        }

    def step_session(
        self,
        *,
        day_int: int,
        decision_ts_ns: int,
        short_vol: Any,
        short_exempt_vol: Any,
        total_vol: Any,
        avail_ts_ns: Any,
        obs_mask: Any,
        max_allowed_epoch_day: int = DEV_END_EPOCH_DAY,
        enforce_discovery_seal: bool = True,
        forbid_reserve: bool = True,
    ) -> dict[str, Any]:
        """Emit strictly PIT FINRA RegSHO short_ratio, exempt_ratio, and abnormal_short_ratio."""
        d_i = validate_epoch_day_seal(
            day_int,
            max_allowed_epoch_day=max_allowed_epoch_day,
            enforce_discovery_seal=enforce_discovery_seal,
            forbid_reserve=forbid_reserve,
            context="USFinraRegSHOCausalState.step_session",
        )
        if self._last_day_int is not None and d_i <= self._last_day_int:
            raise SanitizerSealBreachError(
                f"NON_MONOTONIC_FINRA_DAY: {d_i} <= {self._last_day_int}"
            )
        # B5/B6/B10: Validate timestamps, shapes, dtypes, NaT & train support BEFORE state mutation!
        dec_ts = _validate_int_scalar_ts_ns(decision_ts_ns, "decision_ts_ns")
        if (
            self.require_train_gradient_support
            and d_i > self.train_end_epoch_day
            and not self._has_train_gradient_support
        ):
            raise SanitizerInvarianceError(
                f"MODALITY_ZERO_TRAIN_GRADIENT_SUPPORT(FINRA_REGSHO): "
                f"post-train day_int={d_i} > train_end={self.train_end_epoch_day} "
                "reached with zero PIT-observed train support"
            )

        n = self.n_assets
        sv = _validate_float_1d(short_vol, n, "short_vol")
        sev = _validate_float_1d(short_exempt_vol, n, "short_exempt_vol")
        tv = _validate_float_1d(total_vol, n, "total_vol")
        ats = _validate_int_1d(avail_ts_ns, n, "avail_ts_ns", forbid_nat=True)
        om = _validate_bool_mask_1d(obs_mask, n, "obs_mask")

        if self._last_day_int is not None and (d_i - self._last_day_int) > 30:
            self._ewma_sr.fill(0.0)
            self._has_hist.fill(False)
        self._last_day_int = d_i

        era_has_finra = float(d_i >= self.era_start_epoch_day)
        # Strict PIT gate: avail_ts_ns <= decision_ts_ns
        pit_valid = (
            om
            & (ats <= dec_ts)
            & np.isfinite(sv)
            & np.isfinite(sev)
            & np.isfinite(tv)
            & (tv > 0.0)
            & (sv >= 0.0)
            & (sev >= 0.0)
        )
        if era_has_finra == 0.0:
            pit_valid = np.zeros((n,), dtype=bool)

        short_ratio = np.zeros((n,), dtype=np.float64)
        short_exempt_ratio = np.zeros((n,), dtype=np.float64)
        abn_short_ratio = np.zeros((n,), dtype=np.float64)

        n_matched = int(np.count_nonzero(pit_valid))
        if n_matched > 0:
            sr_v = np.clip(sv[pit_valid] / tv[pit_valid], 0.0, 1.0)
            ser_v = np.clip(sev[pit_valid] / tv[pit_valid], 0.0, 1.0)
            short_ratio[pit_valid] = sr_v
            short_exempt_ratio[pit_valid] = ser_v
            # Abnormal short ratio strictly vs prior <= t-1 EWMA!
            prior_mean = np.where(self._has_hist[pit_valid], self._ewma_sr[pit_valid], sr_v)
            abn_short_ratio[pit_valid] = sr_v - prior_mean
            # Update causal EWMA
            self._ewma_sr[pit_valid] = np.where(
                self._has_hist[pit_valid],
                (1.0 - self.alpha) * self._ewma_sr[pit_valid] + self.alpha * sr_v,
                sr_v,
            )
            self._has_hist[pit_valid] = True
            if d_i <= self.train_end_epoch_day:
                self._n_train_pit_sessions += 1
                self._n_train_pit_obs += n_matched
                self._has_train_gradient_support = True

        return {
            "day_int": d_i,
            "era_has_finra_regsho": era_has_finra,
            "modality_receipt": self.modality_receipt(),
            "pit_valid_mask": pit_valid,
            "short_ratio": short_ratio.astype(np.float32),
            "short_exempt_ratio": short_exempt_ratio.astype(np.float32),
            "abn_short_ratio": abn_short_ratio.astype(np.float32),
            "n_matched": n_matched,
        }


def classify_cn_board_and_limit(
    tickers: Sequence[str],
    *,
    day_int: int,
    max_allowed_epoch_day: int = DEV_END_EPOCH_DAY,
    enforce_discovery_seal: bool = True,
    forbid_reserve: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic 5,318/5,318 CN 6-digit board & dynamic +/-10%/+/-20% daily price-limit map.

    Explicitly handles `302132.SZ` (ChiNext), `689009.SS` (STAR CDR), the `2020-08-24`
    (`epoch_day 18498`) ChiNext +/-10% -> +/-20% reform switch, and the `1996-12-16`
    (`epoch_day 9846`) DS1-CN uncapped -> +/-10% switch.
    """
    d_i = validate_epoch_day_seal(
        day_int,
        max_allowed_epoch_day=max_allowed_epoch_day,
        enforce_discovery_seal=enforce_discovery_seal,
        forbid_reserve=forbid_reserve,
        context="classify_cn_board_and_limit",
    )
    if isinstance(tickers, (str, bytes)):
        raise TypeError("tickers must be a sequence of CN code strings, not a scalar str/bytes")
    n = len(tickers)
    board_ids = np.zeros((n,), dtype=np.int8)
    limit_pct = np.zeros((n,), dtype=np.float32)

    chinext_lim = 0.20 if d_i >= CN_CHINEXT_20PCT_EPOCH_DAY else 0.10
    main_lim = 0.10 if d_i >= CN_DS1_10PCT_LIMIT_EPOCH_DAY else 0.0  # 0.0 = uncapped pre-1996-12-16

    for i, tk in enumerate(tickers):
        stem = str(tk).strip().split(".")[0]
        if not stem or not stem.isdigit() or not (1 <= len(stem) <= 6):
            raise SanitizerInvarianceError(f"UNRECOGNIZED_CN_6DIGIT_CODE: {tk!r} (stem={stem!r})")
        digits = stem.zfill(6)
        p3 = digits[:3]
        p2 = digits[:2]
        if p3 in ("600", "601", "603", "605"):
            board_ids[i] = CN_BOARD_SSE_MAIN_10PCT
            limit_pct[i] = np.float32(main_lim)
        elif p3 in ("688", "689"):
            board_ids[i] = CN_BOARD_SSE_STAR_20PCT
            limit_pct[i] = np.float32(0.20)
        elif p3 in ("000", "001", "002", "003"):
            board_ids[i] = CN_BOARD_SZSE_MAIN_10PCT
            limit_pct[i] = np.float32(main_lim)
        elif p3 in ("300", "301", "302"):
            board_ids[i] = CN_BOARD_SZSE_CHINEXT_20PCT
            limit_pct[i] = np.float32(chinext_lim if d_i >= CN_DS1_10PCT_LIMIT_EPOCH_DAY else 0.0)
        elif p2 in ("43", "83", "87", "92"):
            board_ids[i] = CN_BOARD_BSE_30PCT
            limit_pct[i] = np.float32(0.30)
        else:
            raise SanitizerInvarianceError(
                f"UNRECOGNIZED_CN_6DIGIT_CODE: {tk!r} (digits={digits!r})"
            )

    return board_ids, limit_pct


class CNStatutoryQuantMindState:
    """Tier-(a) CN Statutory-Only CNINFO CSR Sanitizer (`cninfo_statutory_4ch_inv85_verified`).

    Hard-allows ONLY the 4 pure unsigned statutory channels (`cov_ratio 0.893-0.985, AUC 0.513`)
    on `epoch_day >= 14610`, hard-zeroes all 10 broker/media/signed biased channels, and causally
    re-synthesizes 5d/21d half-life carries strictly in FP64 -> FP32.
    """

    def __init__(self, n_assets: int, *, hl_short: float = 5.0, hl_long: float = 21.0) -> None:
        self.n_assets = int(n_assets)
        self.derived_source_id: str = CN_STATUTORY_DERIVED_SOURCE_NAME
        self.decay_5d = math.pow(0.5, 1.0 / float(hl_short))
        self.decay_21d = math.pow(0.5, 1.0 / float(hl_long))
        self._carry_5d = np.zeros((self.n_assets, 4), dtype=np.float64)
        self._carry_21d = np.zeros((self.n_assets, 4), dtype=np.float64)
        self._last_day_int: int | None = None

    def step_session(
        self,
        *,
        day_int: int,
        channel_arrays: Mapping[str, Any],
        max_allowed_epoch_day: int = DEV_END_EPOCH_DAY,
        enforce_discovery_seal: bool = True,
        forbid_reserve: bool = True,
    ) -> dict[str, Any]:
        """Filter to 4 statutory CN channels and causally recompute 5d/21d attention carries."""
        d_i = validate_epoch_day_seal(
            day_int,
            max_allowed_epoch_day=max_allowed_epoch_day,
            enforce_discovery_seal=enforce_discovery_seal,
            forbid_reserve=forbid_reserve,
            context="CNStatutoryQuantMindState.step_session",
        )
        if self._last_day_int is not None and d_i <= self._last_day_int:
            raise SanitizerSealBreachError(
                f"NON_MONOTONIC_CN_QM_DAY: {d_i} <= {self._last_day_int}"
            )

        # SAN-N06 & B6: Validate ALL 1D (N,) channel shapes BEFORE mutating state or carries!
        n = self.n_assets
        n_banned_zeroed = sum(1 for k in channel_arrays if k in CN_BANNED_QM_CHANNELS)
        era_valid = d_i >= CN_QUANTMIND_STATUTORY_START_EPOCH_DAY
        raw_4 = np.zeros((n, 4), dtype=np.float64)
        for c_i, col_name in enumerate(CN_STATUTORY_QM_CHANNELS):
            if col_name in channel_arrays:
                arr = _validate_float_1d(channel_arrays[col_name], n, col_name)
                if era_valid:
                    raw_4[:, c_i] = np.maximum(
                        np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), 0.0
                    )

        if self._last_day_int is not None and (d_i - self._last_day_int) > 30:
            self._carry_5d.fill(0.0)
            self._carry_21d.fill(0.0)
        self._last_day_int = d_i

        # Strictly causal recursive half-life carries from the 4 pure statutory channels ONLY
        self._carry_5d = self.decay_5d * self._carry_5d + raw_4
        self._carry_21d = self.decay_21d * self._carry_21d + raw_4

        total_event_rate_log1p = np.log1p(np.sum(raw_4, axis=1))
        return {
            "day_int": d_i,
            "derived_source_id": self.derived_source_id,
            "era_has_cn_statutory_qm": float(era_valid),
            "statutory_raw_4": raw_4.astype(np.float32),
            "statutory_carry_5d_4": self._carry_5d.astype(np.float32),
            "statutory_carry_21d_4": self._carry_21d.astype(np.float32),
            "statutory_event_rate_log1p": total_event_rate_log1p.astype(np.float32),
            "n_statutory_events": int(np.count_nonzero(np.sum(raw_4, axis=1) > 0.0)),
            "n_banned_channels_zeroed": int(n_banned_zeroed),
        }


def sanitize_cn_pit_fundamentals_and_eastmoney(
    *,
    day_int: int,
    decision_ts_ns: int,
    pit_5_baostock: Mapping[str, Any],
    active_mask: Any,
    eastmoney_columns: Sequence[str] = (),
    eastmoney_avail_ts_ns: Any | None = None,
    free_float_shares_pit: Any | None = None,
    close_raw: Any | None = None,
    vol_raw: Any | None = None,
    max_allowed_epoch_day: int = DEV_END_EPOCH_DAY,
    enforce_discovery_seal: bool = True,
    forbid_reserve: bool = True,
) -> dict[str, np.ndarray | int]:
    """Tier-(a) CN 5/5 BaoStock PIT + 3/3 Sanitized Eastmoney PIT Gate (0 post-event leak)."""
    d_i = validate_epoch_day_seal(
        day_int,
        max_allowed_epoch_day=max_allowed_epoch_day,
        enforce_discovery_seal=enforce_discovery_seal,
        forbid_reserve=forbid_reserve,
        context="sanitize_cn_pit_fundamentals_and_eastmoney",
    )
    dec_ts = _validate_int_scalar_ts_ns(decision_ts_ns, "decision_ts_ns")
    if isinstance(eastmoney_columns, (str, bytes)):
        raise TypeError("eastmoney_columns must be a sequence of column names, not a scalar str")
    leaked_cols = [
        c for c in eastmoney_columns if str(c).upper() in FORBIDDEN_EASTMONEY_POST_EVENT_COLS
    ]
    if leaked_cols:
        raise SanitizerSealBreachError(f"EASTMONEY_POST_EVENT_COL_LEAK: {leaked_cols}")

    act_raw = np.asarray(active_mask)
    if act_raw.ndim != 1:
        raise ValueError(f"active_mask must be 1D, got shape={act_raw.shape}")
    n = int(act_raw.shape[0])
    act = _validate_bool_mask_1d(act_raw, n, "active_mask")
    canonical_5 = ("bp", "ep", "cfp", "roe", "sp")
    fund_blom = np.zeros((n, 5), dtype=np.float32)
    fund_present = np.zeros((n, 5), dtype=bool)
    for k, name in enumerate(canonical_5):
        if name in pit_5_baostock:
            arr = _validate_float_1d(pit_5_baostock[name], n, f"CN PIT {name}")
            ok = act & np.isfinite(arr)
            fund_present[:, k] = ok
            fund_blom[:, k] = blom_normal_scores_1d(arr, ok)

    float_mcap_log = np.zeros((n,), dtype=np.float32)
    float_turnover = np.zeros((n,), dtype=np.float32)
    em_pit_valid = np.zeros((n,), dtype=bool)
    if (
        free_float_shares_pit is not None
        and eastmoney_avail_ts_ns is not None
        and close_raw is not None
        and vol_raw is not None
    ):
        ffs = _validate_float_1d(free_float_shares_pit, n, "free_float_shares_pit")
        ats = _validate_int_1d(eastmoney_avail_ts_ns, n, "eastmoney_avail_ts_ns", forbid_nat=True)
        cr = _validate_float_1d(close_raw, n, "close_raw")
        vr = _validate_float_1d(vol_raw, n, "vol_raw")
        em_pit_valid = (
            act
            & (ats <= dec_ts)
            & np.isfinite(ffs)
            & (ffs > 0.0)
            & np.isfinite(cr)
            & (cr > 0.0)
            & np.isfinite(vr)
            & (vr >= 0.0)
        )
        if np.any(em_pit_valid):
            float_mcap_log[em_pit_valid] = np.log1p(cr[em_pit_valid] * ffs[em_pit_valid]).astype(
                np.float32
            )
            float_turnover[em_pit_valid] = np.clip(
                vr[em_pit_valid] / ffs[em_pit_valid], 0.0, 2.0
            ).astype(np.float32)

    return {
        "day_int": d_i,
        "pit_5_blom": fund_blom,
        "pit_5_present": fund_present,
        "em_pit_valid": em_pit_valid,
        "float_mcap_log": float_mcap_log,
        "float_turnover": float_turnover,
    }


def classify_crypto_spot_vs_perp(symbols: Sequence[str]) -> np.ndarray:
    """Deterministic CRYPTO SPOT (1) vs PERP (2) classifier across all 431 assets."""
    if isinstance(symbols, (str, bytes)):
        raise TypeError("symbols must be a sequence of strings, not a scalar str/bytes")
    out = np.full((len(symbols),), CRYPTO_TYPE_SPOT, dtype=np.int8)
    for i, sym in enumerate(symbols):
        s = str(sym).upper().strip()
        if "PERP" in s or s.endswith(("_UM", "-PERP")):
            out[i] = CRYPTO_TYPE_PERP
    return out


def sanitize_crypto_tier_a_session(
    *,
    day_int: int,
    decision_ts_ns: int,
    raw_block_features: Any,
    raw_block_mask: Any,
    source_paths: Sequence[str | Path] = (),
    funding_agg_avail_ts_ns: int | None = None,
    funding_agg_values: Mapping[str, float] | None = None,
    max_allowed_epoch_day: int = DEV_END_EPOCH_DAY,
    enforce_discovery_seal: bool = True,
    forbid_reserve: bool = True,
) -> dict[str, Any]:
    """Tier-(a) CRYPTO 431/431 raw-block Blom normalizer & funding-aggregate gate (RESCUE-GATE-07).

    Strictly bans `scaler_train.json` and survivor-only `binance_um_funding_per_symbol` before
    touching arrays, and normalizes raw block features causally via cross-sectional Blom scores.
    """
    d_i = validate_epoch_day_seal(
        day_int,
        max_allowed_epoch_day=max_allowed_epoch_day,
        enforce_discovery_seal=enforce_discovery_seal,
        forbid_reserve=forbid_reserve,
        context="sanitize_crypto_tier_a_session",
    )
    dec_ts = _validate_int_scalar_ts_ns(decision_ts_ns, "decision_ts_ns")
    fund_ts = (
        None
        if funding_agg_avail_ts_ns is None
        else _validate_int_scalar_ts_ns(funding_agg_avail_ts_ns, "funding_agg_avail_ts_ns")
    )
    if isinstance(source_paths, (str, Path, bytes)):
        raise TypeError("source_paths must be a sequence of paths, not a scalar str/Path")
    for sp in source_paths:
        validate_source_path_allowlist(sp, market="CRYPTO")

    feats = np.asarray(raw_block_features, dtype=np.float64)
    if feats.ndim != 2:
        raise ValueError(f"CRYPTO raw_block_features must be 2D, got shape={feats.shape}")
    mask = _validate_bool_mask_2d(raw_block_mask, feats.shape, "raw_block_mask")
    n_a, n_f = feats.shape
    blom_feats = np.zeros((n_a, n_f), dtype=np.float32)
    for j in range(n_f):
        blom_feats[:, j] = blom_normal_scores_1d(feats[:, j], mask[:, j])

    # Market-aggregate funding rate strictly gated on avail_ts_ns <= decision_ts_ns
    funding_valid = fund_ts is not None and funding_agg_values is not None and fund_ts <= dec_ts
    funding_keys = (
        "mean_funding_rate",
        "median_funding_rate",
        "std_funding_rate",
        "pct_positive_funding",
        "annualized_carry_mean",
    )
    funding_vec = np.zeros((len(funding_keys),), dtype=np.float32)
    if funding_valid and funding_agg_values is not None:
        for k, fk in enumerate(funding_keys):
            v = float(funding_agg_values.get(fk, 0.0))
            funding_vec[k] = np.float32(v if math.isfinite(v) else 0.0)

    return {
        "day_int": d_i,
        "blom_features": blom_feats,
        "valid_mask": mask,
        "funding_agg_valid": bool(funding_valid),
        "funding_agg_vec": funding_vec,
    }


def sanitize_market_intraday_checkpoint(
    *,
    session_epoch_day: int,
    checkpoint_avail_ts_ns: int,
    decision_ts_ns: int,
    checkpoint_values: Mapping[str, float],
    is_stale_checkpoint: bool = False,
    max_allowed_epoch_day: int = DEV_END_EPOCH_DAY,
    enforce_discovery_seal: bool = True,
    forbid_reserve: bool = True,
) -> dict[str, Any]:
    """Strict-PIT gate for `market_intraday_checkpoints_fp64` (US 6,299 / CN 2,674 sessions)."""
    d_i = validate_epoch_day_seal(
        session_epoch_day,
        max_allowed_epoch_day=max_allowed_epoch_day,
        enforce_discovery_seal=enforce_discovery_seal,
        forbid_reserve=forbid_reserve,
        context="sanitize_market_intraday_checkpoint",
    )
    ck_ts = _validate_int_scalar_ts_ns(checkpoint_avail_ts_ns, "checkpoint_avail_ts_ns")
    dec_ts = _validate_int_scalar_ts_ns(decision_ts_ns, "decision_ts_ns")
    pit_ok = (ck_ts <= dec_ts) and (not bool(is_stale_checkpoint))
    keys = (
        "prefix_vol_ratio_lagged_20d",
        "prefix_mean_rv_1m",
        "prefix_ofi_1m",
        "prefix_dollar_vol",
    )
    vec = np.zeros((len(keys),), dtype=np.float32)
    if pit_ok:
        for k, name in enumerate(keys):
            v = float(checkpoint_values.get(name, 0.0))
            if not math.isfinite(v):
                v = 0.0
            if name == "prefix_dollar_vol":
                v = math.log1p(max(v, 0.0))
            vec[k] = np.float32(v)
    return {
        "session_epoch_day": d_i,
        "pit_valid": bool(pit_ok),
        "checkpoint_vec": vec,
    }
