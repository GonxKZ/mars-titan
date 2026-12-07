"""V15 Tier B Mejora D (Part 1): Causal Narrative Surprise-vs-Priced-In Decomposition & Fusion.

Clean-room FP64 + PyTorch implementation of Wall 3 (Part 1):
1. ``SurpriseResidualDecomposer``:
   - Enforces dual event clocks (``pub_ts_ns <= arrival_ts_ns <= decision_ts_ns``) and the strict
     ``DataMode.MODE_A_PRE2024`` (``< 2024-01-01T00:00:00Z``) academic research seal.
   - Enforces ``FM-8`` market partitioning on trailing issuer/speaker narrative history and
     pre-event market observations.
   - Decomposes every news / earnings / FOMC / SEC 8-K / CNINFO / macro event into two strictly
     causal, non-overlapping components:
       * ``expected_prior``: strictly pre-event baseline computed EXCLUSIVELY from observations
         with ``ts < pub_ts_ns`` (trailing issuer/speaker embedding EWMA, pre-event ``t-5d..t-1d``
         price & sector run-up, pre-event implied vol/skew, and lagged macro consensus) — ZERO
         event peek!
       * ``narrative_surprise``: two-pass DGKS-orthogonalized FP64 innovation residual
         ``event_emb - proj(event_emb onto expected_prior)`` + standardized surprise magnitude
         ``(actual - expected_prior) / scale`` + explicit ``priced_in_exhaustion`` score
         separating *"good news after +20% run-up + repeated tone -> sell-the-news"* from
         *"genuine unpriced narrative shock"*.
2. ``CausalNarrativeMicrostructureFuser``:
   - PyTorch gated multi-head cross-attention module fusing ``narrative_surprise`` with strictly
     post-arrival ``1m / 5m / 15m`` microstructure confirmation (``OFI``, ``JV``,
     ``spread_expansion``) gated strictly by
     ``bar_avail_ts_ns >= arrival_ts_ns`` AND ``bar_avail_ts_ns <= decision_ts_ns``.
   - Numerically stable FP64 RMSNorm, FP64 softcap, and FP64 online-safe softmax with explicit
     all-masked zero-NaN guards.
   - ``enabled=False => 0.000e+00`` bit-exact identity, isolated init RNG via
     ``torch.random.fork_rng``, and Single-Zero ``w_out = 0`` residual initialization (zero
     FM-5 double-zero gradient deadlock).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from mars_titan.ops.blackwell_async_concurrency import (
    assert_strict_ieee_fp32_runtime_policy,
    attach_strict_ieee_fp32_backward_guard,
)
from mars_titan.v15.contracts.asset_uid import ASSET_UID_MASK_62
from mars_titan.v15.contracts.types import (
    EARLIEST_VALID_TS_NS,
    PADDING_ASSET_UID,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    EraTag,
    InstrumentType,
    MarketId,
    SealViolationError,
    TimestampPrecision,
    assert_finite_fp64,
    assert_utc_ns_int64,
)
from mars_titan.v15.data_pipeline.quantmind_causal_v15 import (
    ACCREDITED_MACRO_SOURCES,
    CausalNewsEventV15,
    EventScope,
    check_gate_qm4_causality,
    classify_event_scope,
    compute_event_asset_uid,
)
from mars_titan.v15.kernels.exact_numerics import (
    softcap_fp64_torch,
)

__all__ = [
    "NS_PER_DAY",
    "NS_PER_MINUTE",
    "OPTIONS_ERA_START_TS_NS",
    "VALID_MICRO_HORIZON_MINUTES",
    "CausalClockViolationError",
    "CausalNarrativeMicrostructureFuser",
    "ExpectedPriorBaseline",
    "MicrostructureConfirmationSummary",
    "NarrativeEventRecord",
    "NarrativeMicrostructureFuserConfig",
    "NarrativeMicrostructureFusionDiagnostics",
    "PostArrivalMicroBar",
    "PreEventMarketObservation",
    "QuarantinedEventError",
    "SurpriseDecomposerConfig",
    "SurpriseDecompositionResult",
    "SurpriseResidualDecomposer",
    "UnrepresentableOrthogonalizationError",
    "compute_bns_jump_variation_fp64",
    "compute_integrated_ofi_fp64",
    "from_quantmind_event",
    "pack_post_arrival_micro_bars",
    "resolve_data_mode",
    "smooth_orthogonal_surprise_torch",
    "summarize_microstructure_confirmation",
]

NS_PER_SECOND: int = 1_000_000_000
NS_PER_MINUTE: int = 60 * NS_PER_SECOND
NS_PER_DAY: int = 86_400 * NS_PER_SECOND
# 1996-01-01T00:00:00Z: canonical equity options data inception boundary (pre-1996 => ERA_ABSENT)
OPTIONS_ERA_START_TS_NS: int = 820_454_400_000_000_000
VALID_MICRO_HORIZON_MINUTES: tuple[int, int, int] = (1, 5, 15)
_HORIZON_MIN_TO_IDX: dict[int, int] = {1: 0, 5: 1, 15: 2}
_LN2: float = math.log(2.0)
_SIGNED_INT_TORCH_DTYPES: tuple[torch.dtype, ...] = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)
_LEGAL_MARKET_INSTRUMENT_PAIRS: frozenset[tuple[int, int]] = frozenset(
    {
        (int(MarketId.US_EQ), int(InstrumentType.SINGLE_STOCK_US)),
        (int(MarketId.US_EQ), int(InstrumentType.CRSP_PORTFOLIO_1926)),
        (int(MarketId.US_EQ), int(InstrumentType.INDEX_ETF_HEDGE)),
        (int(MarketId.US_EQ), int(InstrumentType.INDEX_FUTURE_HEDGE)),
        (int(MarketId.CN_A), int(InstrumentType.SINGLE_STOCK_CN)),
        (int(MarketId.CN_A), int(InstrumentType.INDEX_ETF_HEDGE)),
        (int(MarketId.CN_A), int(InstrumentType.INDEX_FUTURE_HEDGE)),
        (int(MarketId.CRYPTO_24X7), int(InstrumentType.CRYPTO_SPOT)),
        (int(MarketId.CRYPTO_24X7), int(InstrumentType.CRYPTO_PERP)),
    }
)

_DATA_MODE_NAME_MAP: dict[str, DataMode] = {
    "mode_a_pre2024": DataMode.MODE_A_PRE2024,
    "mode_a": DataMode.MODE_A_PRE2024,
    "research_historical": DataMode.MODE_A_PRE2024,
    "0": DataMode.MODE_A_PRE2024,
    "mode_b_live_t0": DataMode.MODE_B_LIVE_T0,
    "mode_b": DataMode.MODE_B_LIVE_T0,
    "live_production": DataMode.MODE_B_LIVE_T0,
    "1": DataMode.MODE_B_LIVE_T0,
}

_MARKET_NAME_MAP: dict[str, MarketId] = {
    "us": MarketId.US_EQ,
    "us_eq": MarketId.US_EQ,
    "cn": MarketId.CN_A,
    "cn_a": MarketId.CN_A,
    "crypto": MarketId.CRYPTO_24X7,
    "crypto_24x7": MarketId.CRYPTO_24X7,
}


class CausalClockViolationError(ValueError):
    """Raised when an event or observation violates dual-clock causality."""


class QuarantinedEventError(ValueError):
    """Raised when a QUARANTINED_AMBIGUOUS event is passed as an active target."""


class UnrepresentableOrthogonalizationError(ArithmeticError):
    """Raised when IEEE FP64 cannot represent the DGKS residual within ``1e-14`` orthogonality."""


def _default_instrument_for_market(mkt: MarketId) -> InstrumentType:
    if mkt == MarketId.CN_A:
        return InstrumentType.SINGLE_STOCK_CN
    if mkt == MarketId.CRYPTO_24X7:
        return InstrumentType.CRYPTO_SPOT
    return InstrumentType.SINGLE_STOCK_US


def _resolve_instrument_type_for_market(
    mkt: MarketId, value: InstrumentType | Enum | int | str | None
) -> InstrumentType:
    if value is None:
        return _default_instrument_for_market(mkt)
    if isinstance(value, InstrumentType):
        inst = value
    elif isinstance(value, bool):
        raise TypeError("instrument_type cannot be bool")
    elif isinstance(value, Enum):
        # Always resolve foreign Enum / IntEnum subclasses by canonical NAME before plain int!
        raw = str(value.name).strip().upper()
        inst = _parse_instrument_alias_for_market(mkt, raw, value)
    elif isinstance(value, int):
        inst = InstrumentType(int(value))
    else:
        raw = str(value).strip().upper()
        inst = _parse_instrument_alias_for_market(mkt, raw, value)
    if (int(mkt), int(inst)) not in _LEGAL_MARKET_INSTRUMENT_PAIRS:
        raise ValueError(
            f"Illegal FM-8 pairing: (market_id={mkt.name}, instrument_type={inst.name})"
        )
    return inst


def _parse_instrument_alias_for_market(mkt: MarketId, raw: str, orig_value: Any) -> InstrumentType:
    if raw in ("SINGLE_STOCK_US", "STOCK_US"):
        return InstrumentType.SINGLE_STOCK_US
    if raw == "SINGLE_STOCK_CN":
        return InstrumentType.SINGLE_STOCK_CN
    if raw == "EQUITY_CS":
        if mkt == MarketId.US_EQ:
            return InstrumentType.SINGLE_STOCK_US
        if mkt == MarketId.CN_A:
            return InstrumentType.SINGLE_STOCK_CN
        raise ValueError(
            f"Illegal FM-8 pairing: equity alias {orig_value!r} invalid for market={mkt.name}"
        )
    if raw == "CRSP_PORTFOLIO_1926":
        return InstrumentType.CRSP_PORTFOLIO_1926
    if raw in ("CRYPTO_SPOT", "SPOT"):
        return InstrumentType.CRYPTO_SPOT
    if raw in ("CRYPTO_PERP", "PERP", "UM_PERP"):
        return InstrumentType.CRYPTO_PERP
    if raw in ("ETF", "INDEX_ETF_HEDGE"):
        return InstrumentType.INDEX_ETF_HEDGE
    if raw == "US_ETF":
        if mkt != MarketId.US_EQ:
            raise ValueError(f"Illegal FM-8 pairing: {orig_value!r} invalid for market={mkt.name}")
        return InstrumentType.INDEX_ETF_HEDGE
    if raw == "CN_ETF":
        if mkt != MarketId.CN_A:
            raise ValueError(f"Illegal FM-8 pairing: {orig_value!r} invalid for market={mkt.name}")
        return InstrumentType.INDEX_ETF_HEDGE
    if raw in ("FUTURE", "INDEX_FUTURE_HEDGE"):
        return InstrumentType.INDEX_FUTURE_HEDGE
    raise ValueError(f"Unsupported instrument_type={orig_value!r} for market={mkt.name}")


def _safe_int_repr_nsf(val: int) -> str:
    if val.bit_length() > 128:
        sign = "-" if val < 0 else "+"
        return f"<int sign={sign} bit_length={val.bit_length()}>"
    return str(val)


def resolve_data_mode(value: DataMode | Enum | str | int) -> DataMode:
    """Normalize any V15 ``DataMode`` enum, integer, or alias fail-closed."""
    if isinstance(value, DataMode):
        return value
    if isinstance(value, (bool, np.bool_, np.timedelta64, np.datetime64)):
        raise TypeError(f"data_mode cannot be {type(value).__name__}")
    if isinstance(value, Enum):
        norm = str(value.name).strip().lower()
        if norm in _DATA_MODE_NAME_MAP:
            return _DATA_MODE_NAME_MAP[norm]
        raise ValueError(f"Unsupported DataMode enum {value!r}")
    if type(value) is int:
        if value.bit_length() > 64:
            raise ValueError(f"Unsupported integer data_mode={_safe_int_repr_nsf(value)}")
        try:
            return DataMode(value)
        except ValueError as exc:
            raise ValueError(f"Unsupported integer data_mode={_safe_int_repr_nsf(value)}") from exc
    if isinstance(value, np.signedinteger) and value.dtype.kind == "i":
        iv = int(value)
        try:
            return DataMode(iv)
        except ValueError as exc:
            raise ValueError(f"Unsupported integer data_mode={iv}") from exc
    if type(value) is not str:
        raise TypeError(f"Unsupported data_mode type {type(value).__name__}")
    norm = value.strip().lower()
    if norm not in _DATA_MODE_NAME_MAP:
        raise ValueError(
            f"Unsupported data_mode={value!r}; expected MODE_A_PRE2024 or MODE_B_LIVE_T0"
        )
    return _DATA_MODE_NAME_MAP[norm]


def _resolve_canonical_int_enum(value: Any, enum_cls: type[Enum], field_name: str) -> Any:
    """Resolve canonical Enum / foreign Enum (by NAME first) / plain int (rejecting bool)."""
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, bool):
        raise TypeError(f"{field_name} cannot be bool")
    if isinstance(value, Enum):
        raw = str(value.name).strip().upper()
        try:
            return enum_cls[raw]
        except KeyError as exc:
            raise ValueError(f"Unsupported {field_name} enum {value!r}") from exc
    if isinstance(value, int):
        try:
            return enum_cls(int(value))
        except ValueError as exc:
            raise ValueError(f"Unsupported integer {field_name}={value!r}") from exc
    raise TypeError(f"{field_name} must be {enum_cls.__name__} or int, got {type(value).__name__}")


def _resolve_market_id(value: MarketId | Enum | int | str) -> MarketId:
    if isinstance(value, MarketId):
        return value
    if isinstance(value, bool):
        raise TypeError("market_id cannot be bool")
    if isinstance(value, Enum):
        raw = str(value.name).strip().lower()
        if raw in _MARKET_NAME_MAP:
            return _MARKET_NAME_MAP[raw]
        raise ValueError(f"Invalid market_id enum {value!r}; expected US/CN/CRYPTO")
    if isinstance(value, int):
        try:
            return MarketId(int(value))
        except ValueError as exc:
            raise ValueError(f"Invalid market_id={value!r}") from exc
    raw = str(value).strip().lower()
    if raw not in _MARKET_NAME_MAP:
        raise ValueError(f"Invalid market_id={value!r}; expected US/CN/CRYPTO or 1/2/3")
    return _MARKET_NAME_MAP[raw]


def _validate_asset_uid(uid: Any, *, allow_zero_macro: bool = False) -> int:
    if isinstance(uid, bool) or not isinstance(uid, int):
        raise TypeError(f"asset_uid must be int, got {type(uid).__name__}")
    if uid == PADDING_ASSET_UID:
        raise ValueError("PADDING_ASSET_UID (-1) is forbidden for active narrative/market records")
    if not (0 <= uid <= ASSET_UID_MASK_62):
        raise ValueError(f"asset_uid={uid} out of canonical 62-bit range [0, {ASSET_UID_MASK_62}]")
    if not allow_zero_macro and uid < 0:
        raise ValueError(f"asset_uid must be non-negative, got {uid}")
    return int(uid)


def _validate_raw_numeric_seq_nsf(obj: Any, name: str, seen: set[int] | None = None) -> None:
    if seen is None:
        seen = set()
    oid = id(obj)
    if oid in seen:
        raise ValueError(f"{name} contains a cyclic container reference")
    seen.add(oid)
    try:
        for item in obj:
            if type(item) in (list, tuple):
                _validate_raw_numeric_seq_nsf(item, name, seen)
            elif isinstance(item, (bool, np.bool_, np.timedelta64, np.datetime64, Enum)):
                raise TypeError(f"{name} contains forbidden scalar type {type(item).__name__}")
            elif isinstance(item, np.floating):
                if item.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
                    raise TypeError(
                        f"STRICT_FP32_POLICY_VIOLATION (#1934): {name} rejects dtype {item.dtype}"
                    )
            elif type(item) is float:
                continue
            elif type(item) is int:
                if item.bit_length() > 1024:
                    raise ValueError(
                        f"{name} integer overflows IEEE FP64 ({_safe_int_repr_nsf(item)})"
                    )
            elif isinstance(item, np.signedinteger) and item.dtype.kind == "i":
                continue
            else:
                raise TypeError(f"{name} contains unsupported element type {type(item).__name__}")
    finally:
        seen.remove(oid)


def _freeze_ndarray_immutable(arr: np.ndarray) -> np.ndarray:
    """Return a contiguous read-only view backed by immutable ``bytes`` (cannot re-enable write)."""
    if isinstance(arr, np.ma.MaskedArray):
        raise TypeError("numpy.ma.MaskedArray is forbidden (silent unmasking prevented)")
    if isinstance(arr, np.ndarray):
        if type(arr) is not np.ndarray:
            raise TypeError(
                f"Expected exact numpy.ndarray (subclasses rejected), got {type(arr).__name__}"
            )
        if arr.dtype.kind == "f" and arr.dtype not in (
            np.dtype(np.float32),
            np.dtype(np.float64),
        ):
            raise TypeError(
                f"STRICT_FP32_POLICY_VIOLATION (#1934): forbidden float dtype {arr.dtype}"
            )
        if arr.dtype.kind in ("m", "M"):
            raise TypeError(f"Forbidden temporal/timedelta dtype {arr.dtype}")
        contig = np.ascontiguousarray(arr)
    elif type(arr) in (list, tuple):
        _validate_raw_numeric_seq_nsf(arr, "arr")
        contig = np.ascontiguousarray(arr)
    else:
        raise TypeError(f"Expected exact numpy.ndarray, list, or tuple; got {type(arr).__name__}")
    view = np.frombuffer(contig.tobytes(), dtype=contig.dtype).reshape(contig.shape)
    view.setflags(write=False)
    return view


def _as_finite_fp64_vec(vec: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    if isinstance(vec, np.ma.MaskedArray):
        raise TypeError(f"{name} must not be a numpy.ma.MaskedArray")
    if isinstance(vec, np.ndarray):
        if type(vec) is not np.ndarray:
            raise TypeError(
                f"{name} must be exact numpy.ndarray (subclasses rejected), "
                f"got {type(vec).__name__}"
            )
        if vec.dtype.kind in ("m", "M", "b", "c", "O", "U", "S", "V"):
            raise TypeError(f"{name} has forbidden dtype {vec.dtype}")
        if vec.dtype.kind == "f" and vec.dtype not in (
            np.dtype(np.float32),
            np.dtype(np.float64),
        ):
            raise TypeError(
                f"STRICT_FP32_POLICY_VIOLATION (#1934): {name} rejects float dtype {vec.dtype}"
            )
        if vec.dtype.kind == "u":
            raise TypeError(f"{name} rejects unsigned integer dtype {vec.dtype}")
        arr = np.asarray(vec, dtype=np.float64)
    elif type(vec) in (list, tuple):
        _validate_raw_numeric_seq_nsf(vec, name)
        arr = np.asarray(vec, dtype=np.float64)
    else:
        raise TypeError(
            f"{name} must be exact numpy.ndarray, list, or tuple; got {type(vec).__name__}"
        )
    if arr.ndim != 1 or arr.shape[0] < 1:
        raise ValueError(f"{name} must be a non-empty 1-D vector, got shape {arr.shape}")
    if not bool(np.isfinite(arr).all()):
        raise ValueError(f"{name} contains non-finite (NaN/Inf) entries")
    return _freeze_ndarray_immutable(arr)


_ScaledFrac = tuple[Fraction, int]


def _sfrac_norm(mant: Fraction, exp2: int) -> _ScaledFrac:
    """Normalize ``mant * 2**exp2`` so ``mant == 0`` (with ``exp2 == 0``) or ``1 <= |mant| < 2``."""
    if mant == 0:
        return (Fraction(0), 0)
    num = abs(mant.numerator)
    den = mant.denominator
    shift = num.bit_length() - den.bit_length()
    if shift > 0:
        if num < (den << shift):
            shift -= 1
    elif shift < 0:
        if (num << (-shift)) < den:
            shift -= 1
    elif num < den:
        shift -= 1
    if shift > 0:
        mant = mant / (1 << shift)
    elif shift < 0:
        mant = mant * (1 << (-shift))
    return (mant, exp2 + shift)


def _sfrac_from_float(val: float) -> _ScaledFrac:
    """Convert any finite IEEE binary64 float into normalized ``_ScaledFrac``."""
    if val == 0.0:
        return (Fraction(0), 0)
    m, e = math.frexp(val)
    return (Fraction(m * 2.0), e - 1)


def _sfrac_from_fraction(val: Fraction) -> _ScaledFrac:
    """Convert any exact ``Fraction`` into normalized ``_ScaledFrac``."""
    return _sfrac_norm(val, 0)


def _sfrac_mul(a: _ScaledFrac, b: _ScaledFrac) -> _ScaledFrac:
    if a[0] == 0 or b[0] == 0:
        return (Fraction(0), 0)
    return _sfrac_norm(a[0] * b[0], a[1] + b[1])


def _sfrac_div(a: _ScaledFrac, b: _ScaledFrac) -> _ScaledFrac:
    if b[0] == 0:
        raise ZeroDivisionError("_sfrac_div denominator is zero")
    if a[0] == 0:
        return (Fraction(0), 0)
    return _sfrac_norm(a[0] / b[0], a[1] - b[1])


def _sfrac_decay_pow2(mag: float, age_ns: int, half_life_ns: Fraction) -> _ScaledFrac:
    """Exact-exponent ``mag * 2^(-age_ns / half_life_ns)`` without intermediate underflow."""
    if mag == 0.0:
        return (Fraction(0), 0)
    mag_sf = _sfrac_from_float(mag)
    if age_ns <= 0:
        return mag_sf
    h = Fraction(age_ns) / half_life_ns
    q_int = h.numerator // h.denominator
    f_rem = h - q_int
    if f_rem == 0:
        return (mag_sf[0], mag_sf[1] - q_int)
    decay_sf = _sfrac_from_float(math.pow(2.0, -float(f_rem)))
    return _sfrac_mul((mag_sf[0], mag_sf[1] - q_int), decay_sf)


class _SparseBandStream:
    """Exact lazy descending-exponent band accumulator over ``_ScaledFrac`` terms.

    Never drops, rounds, or injects synthetic sticky offsets into intermediate values.
    At every step, either ``is_exact`` is True (all terms consumed into ``(acc_m, acc_e)``)
    or the unconsumed tail ``R`` satisfies ``|R| < 2 ** tail_exp_bound()`` strictly.
    """

    __slots__ = ("_acc_e", "_acc_m", "_idx", "_terms")

    def __init__(self, terms: Sequence[_ScaledFrac]) -> None:
        nz = [_sfrac_norm(m, e) for m, e in terms if m != 0]
        nz.sort(key=lambda t: t[1], reverse=True)
        self._terms: list[_ScaledFrac] = nz
        self._idx: int = 0
        self._acc_m: Fraction = Fraction(0)
        self._acc_e: int = 0

    @property
    def is_exact(self) -> bool:
        return self._idx >= len(self._terms)

    @property
    def acc_m(self) -> Fraction:
        return self._acc_m

    @property
    def acc_e(self) -> int:
        return self._acc_e

    def remaining(self) -> list[_ScaledFrac]:
        return self._terms[self._idx :]

    def tail_exp_bound(self) -> int:
        """Return ``B`` such that ``|sum(remaining)| < 2 ** B`` strictly."""
        rem = len(self._terms) - self._idx
        return self._terms[self._idx][1] + 1 + rem.bit_length()

    def pull_band(self, width: int = 256) -> None:
        """Consume the next contiguous band of terms in exact arithmetic."""
        if self.is_exact:
            return
        n = len(self._terms)
        top_e = self._terms[self._idx][1]
        j = self._idx
        while j < n and top_e - self._terms[j][1] <= width:
            j += 1
        band_base = self._terms[j - 1][1]
        band_sum = sum(
            (
                self._terms[k][0] * (1 << (self._terms[k][1] - band_base))
                for k in range(self._idx, j)
            ),
            Fraction(0),
        )
        bm, be = _sfrac_norm(band_sum, band_base)
        self._idx = j
        if bm == 0:
            return
        if self._acc_m == 0:
            self._acc_m, self._acc_e = bm, be
            return
        lo_e = min(self._acc_e, be)
        comb = self._acc_m * (1 << (self._acc_e - lo_e)) + bm * (1 << (be - lo_e))
        self._acc_m, self._acc_e = _sfrac_norm(comb, lo_e)

    def advance_to_precision(self, min_rel_bits: int = 200) -> None:
        """Advance bands until exact or ``acc_m != 0`` and ``acc_e - tail_exp_bound >= bits``."""
        while not self.is_exact:
            if self._acc_m != 0 and (self._acc_e - self.tail_exp_bound()) >= min_rel_bits:
                return
            self.pull_band()


def _sfrac_terms_sign(terms: Sequence[_ScaledFrac]) -> int:
    """Return exact sign ``-1``, ``0``, or ``+1`` of ``sum(terms)`` (OOM-safe)."""
    stream = _SparseBandStream(terms)
    stream.advance_to_precision(min_rel_bits=1)
    if stream.acc_m == 0:
        return 0
    return 1 if stream.acc_m > 0 else -1


def _adjacent_fp64_midpoint(r_lo: float, r_hi: float) -> _ScaledFrac:
    """Exact midpoint ``_ScaledFrac`` between two adjacent binary64 values ``r_lo < r_hi``."""
    min_sub = math.ldexp(1.0, -1074)
    if r_lo == 0.0 and r_hi == min_sub:
        return (Fraction(1), -1075)
    if r_lo == -min_sub and r_hi == 0.0:
        return (Fraction(-1), -1075)
    if math.isinf(r_hi):
        return (Fraction((1 << 54) - 1, 1 << 53), 1023)
    if math.isinf(r_lo):
        return (Fraction(-((1 << 54) - 1), 1 << 53), 1023)
    return _sfrac_from_fraction((Fraction(r_lo) + Fraction(r_hi)) / 2)


def _exact_fraction_to_fp64(frac: Fraction, label: str, *, allow_inf: bool = False) -> float:
    """Convert exact ``Fraction`` to IEEE-754 binary64 (round-to-nearest-even) fail-closed."""
    try:
        val = float(frac)
    except OverflowError as exc:
        if allow_inf:
            return math.inf if frac > 0 else -math.inf
        raise OverflowError(f"{label} overflows finite IEEE FP64 range") from exc
    if not math.isfinite(val):
        if allow_inf:
            return math.inf if frac > 0 else -math.inf
        raise OverflowError(f"{label} overflows finite IEEE FP64 range")
    return val


def _sfrac_to_fp64(sf: _ScaledFrac, label: str, *, allow_inf: bool = False) -> float:
    """Convert normalized ``_ScaledFrac`` to correctly-rounded IEEE binary64 fail-closed."""
    mant, exp2 = _sfrac_norm(sf[0], sf[1])
    if mant == 0:
        return 0.0
    if exp2 > 1023:
        if allow_inf:
            return math.inf if mant > 0 else -math.inf
        raise OverflowError(f"{label} overflows finite IEEE FP64 range")
    if exp2 < -1075:
        return 0.0
    exact_f = mant * (1 << exp2) if exp2 >= 0 else mant / (1 << (-exp2))
    val = _exact_fraction_to_fp64(exact_f, label, allow_inf=allow_inf)
    return 0.0 if val == 0.0 else val


def _sfrac_ratio_to_fp64(
    num_terms: Sequence[_ScaledFrac],
    den_terms: Sequence[_ScaledFrac],
    label: str,
    *,
    allow_inf: bool = False,
) -> float:
    """Exact correctly-rounded IEEE binary64 of ``sum(num_terms) / sum(den_terms)``."""
    den_s = _SparseBandStream(den_terms)
    den_s.advance_to_precision(min_rel_bits=200)
    if den_s.acc_m == 0:
        raise ZeroDivisionError(f"{label} denominator is zero")

    num_s = _SparseBandStream(num_terms)
    num_s.advance_to_precision(min_rel_bits=200)
    if num_s.acc_m == 0:
        return 0.0

    den_sign = 1 if den_s.acc_m > 0 else -1
    if num_s.is_exact and den_s.is_exact:
        return _sfrac_to_fp64(
            _sfrac_div((num_s.acc_m, num_s.acc_e), (den_s.acc_m, den_s.acc_e)),
            label,
            allow_inf=allow_inf,
        )

    eps_200 = Fraction(1, 1 << 200)
    n_lo_m = num_s.acc_m if num_s.is_exact else (num_s.acc_m - eps_200)
    n_hi_m = num_s.acc_m if num_s.is_exact else (num_s.acc_m + eps_200)
    d_lo_m = den_s.acc_m if den_s.is_exact else (den_s.acc_m - eps_200)
    d_hi_m = den_s.acc_m if den_s.is_exact else (den_s.acc_m + eps_200)
    corners = [
        _sfrac_div((nm, num_s.acc_e), (dm, den_s.acc_e))
        for nm in (n_lo_m, n_hi_m)
        for dm in (d_lo_m, d_hi_m)
    ]
    r_vals = [_sfrac_to_fp64(c, label, allow_inf=True) for c in corners]
    r_lo = min(r_vals)
    r_hi = max(r_vals)
    if r_lo == r_hi:
        if not math.isfinite(r_lo):
            if allow_inf:
                return r_lo
            raise OverflowError(f"{label} overflows finite IEEE FP64 range")
        return 0.0 if r_lo == 0.0 else r_lo

    mid_sf = _adjacent_fp64_midpoint(r_lo, r_hi)
    neg_mid = (-mid_sf[0], mid_sf[1])
    diff_terms: list[_ScaledFrac] = list(num_terms)
    diff_terms.extend(_sfrac_mul(neg_mid, d) for d in den_terms)
    cmp = _sfrac_terms_sign(diff_terms) * den_sign
    if cmp > 0:
        chosen = r_hi
    elif cmp < 0:
        chosen = r_lo
    else:
        return _sfrac_to_fp64(mid_sf, label, allow_inf=allow_inf)
    if not math.isfinite(chosen):
        if allow_inf:
            return chosen
        raise OverflowError(f"{label} overflows finite IEEE FP64 range")
    return 0.0 if chosen == 0.0 else chosen


def _sfrac_terms_to_fp64(
    terms: Sequence[_ScaledFrac], label: str, *, allow_inf: bool = False
) -> float:
    """Exact correctly-rounded IEEE binary64 of ``sum(terms)`` without lossy intermediates."""
    return _sfrac_ratio_to_fp64(terms, ((Fraction(1), 0),), label, allow_inf=allow_inf)


def _exact_sqrt_sfrac_to_fp64(sf: _ScaledFrac, label: str, *, allow_inf: bool = False) -> float:
    """Exact correctly-rounded IEEE binary64 ``sqrt(mant * 2**exp2)`` via squared midpoints.

    Zero double-rounding across the entire IEEE binary64 domain, including exact tie-to-even
    handling at the subnormal boundary ``2^-2150`` and the ``DBL_MAX`` overflow boundary.
    """
    mant, exp2 = _sfrac_norm(sf[0], sf[1])
    if mant < 0:
        raise ValueError(f"{label} radicand must be >= 0")
    if mant == 0:
        return 0.0
    # Rewrite mant * 2^exp2 as mant_norm * 4^k with 1 <= mant_norm < 4:
    if exp2 & 1:
        mant_norm = mant * 2
        k = (exp2 - 1) // 2
    else:
        mant_norm = mant
        k = exp2 // 2

    if k < -1075:
        return 0.0
    if k > 1023:
        if allow_inf:
            return math.inf
        raise OverflowError(f"{label} overflows finite IEEE FP64 range")

    if k < -1022:
        # Subnormal range (including rounding up to 2^-1022 and exact tie at 2^-1075 -> 0.0):
        sh = 2 * (1074 + k)
        if sh >= 0:
            a = mant_norm.numerator << sh
            b = mant_norm.denominator
        else:
            a = mant_norm.numerator
            b = mant_norm.denominator << (-sh)
        nf = math.isqrt(a // b)
        lhs = 4 * a
        rhs = b * ((2 * nf + 1) ** 2)
        if lhs > rhs:
            n = nf + 1
        elif lhs < rhs:
            n = nf
        else:
            n = nf + 1 if (nf & 1) else nf
        return math.ldexp(float(n), -1074)

    # Normal range (-1022 <= k <= 1023): scaled significand lies in [2^52, 2^53)
    a = mant_norm.numerator << 104
    b = mant_norm.denominator
    nf = math.isqrt(a // b)
    lhs = 4 * a
    rhs = b * ((2 * nf + 1) ** 2)
    if lhs > rhs:
        n = nf + 1
    elif lhs < rhs:
        n = nf
    else:
        n = nf + 1 if (nf & 1) else nf
    if k == 1023 and n == (1 << 53):
        if allow_inf:
            return math.inf
        raise OverflowError(f"{label} overflows finite IEEE FP64 range")
    return math.ldexp(float(n), k - 52)


def _exact_sqrt_fraction_to_fp64(frac: Fraction, label: str) -> float:
    """Compute exact correctly-rounded binary64 ``sqrt(frac)`` for non-negative ``Fraction``."""
    return _exact_sqrt_sfrac_to_fp64((frac, 0), label)


def _exact_sfrac_div_sqrt_to_fp64(num_sf: _ScaledFrac, rad_sq: Fraction, label: str) -> float:
    """Exact correctly-rounded ``(num_m * 2**num_e) / sqrt(rad_sq)`` (no double-rounding)."""
    if rad_sq <= 0:
        raise ValueError(f"{label} denominator norm^2 must be > 0")
    num_m, num_e = _sfrac_norm(num_sf[0], num_sf[1])
    if num_m == 0:
        return 0.0
    mag = _exact_sqrt_sfrac_to_fp64(((num_m * num_m) / rad_sq, 2 * num_e), label)
    return 0.0 if mag == 0.0 else (-mag if num_m < 0 else mag)


def _exact_sfrac_terms_div_sqrt_to_fp64(
    num_terms: Sequence[_ScaledFrac], rad_sq: Fraction, label: str
) -> float:
    """Exact correctly-rounded ``sum(num_terms) / sqrt(rad_sq)`` (zero lossy intermediate sum)."""
    if rad_sq <= 0:
        raise ValueError(f"{label} denominator norm^2 must be > 0")
    num_s = _SparseBandStream(num_terms)
    num_s.advance_to_precision(min_rel_bits=200)
    if num_s.acc_m == 0:
        return 0.0
    num_sign = 1 if num_s.acc_m > 0 else -1
    if num_s.is_exact:
        return _exact_sfrac_div_sqrt_to_fp64((num_s.acc_m, num_s.acc_e), rad_sq, label)

    eps_200 = Fraction(1, 1 << 200)
    abs_m = abs(num_s.acc_m)
    r_lo = _exact_sqrt_sfrac_to_fp64(
        (((abs_m - eps_200) ** 2) / rad_sq, 2 * num_s.acc_e), label, allow_inf=True
    )
    r_hi = _exact_sqrt_sfrac_to_fp64(
        (((abs_m + eps_200) ** 2) / rad_sq, 2 * num_s.acc_e), label, allow_inf=True
    )
    if r_lo == r_hi:
        if not math.isfinite(r_lo):
            raise OverflowError(f"{label} overflows finite IEEE FP64 range")
        return 0.0 if r_lo == 0.0 else (-r_lo if num_sign < 0 else r_lo)

    mid_sf = _adjacent_fp64_midpoint(r_lo, r_hi)
    m_sq_rad = _sfrac_norm((mid_sf[0] * mid_sf[0]) * rad_sq, 2 * mid_sf[1])
    while True:
        if num_s.is_exact:
            return _exact_sfrac_div_sqrt_to_fp64((num_s.acc_m, num_s.acc_e), rad_sq, label)
        acc_sq = _sfrac_norm(num_s.acc_m * num_s.acc_m, 2 * num_s.acc_e)
        lo_e = min(acc_sq[1], m_sq_rad[1])
        delta_f = acc_sq[0] * (1 << (acc_sq[1] - lo_e)) - m_sq_rad[0] * (1 << (m_sq_rad[1] - lo_e))
        if delta_f == 0:
            cmp = num_sign * _sfrac_terms_sign(num_s.remaining())
            break
        delta_m, delta_e = _sfrac_norm(delta_f, lo_e)
        if delta_e >= num_s.acc_e + 3 + num_s.tail_exp_bound():
            cmp = 1 if delta_m > 0 else -1
            break
        num_s.pull_band()

    if cmp > 0:
        chosen = r_hi
    elif cmp < 0:
        chosen = r_lo
    else:
        chosen = _sfrac_to_fp64(mid_sf, label)
    if not math.isfinite(chosen):
        raise OverflowError(f"{label} overflows finite IEEE FP64 range")
    return 0.0 if chosen == 0.0 else (-chosen if num_sign < 0 else chosen)


def _exact_fraction_div_sqrt_to_fp64(num: Fraction, rad_sq: Fraction, label: str) -> float:
    """Compute exact correctly-rounded ``num / sqrt(rad_sq)`` without double-rounding."""
    return _exact_sfrac_div_sqrt_to_fp64((num, 0), rad_sq, label)


def _dgks_orthogonal_decomposition_fp64(
    event_emb: np.ndarray,
    prior_emb: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Exact rational FP64 orthogonal projection of ``event_emb`` onto ``prior_emb``.

    Evaluates the projection and residual in exact ``Fraction`` arithmetic before final IEEE-754
    binary64 rounding, preserving mixed-exponent coordinates (e.g. ``[2^700, 2^-500]`` and
    ``[2^700, 0]`` vs ``[2^700, 2^-500]``) without scale erasure or overflow.

    Returns:
        ``(projected_emb, orthogonal_residual, novelty_ratio, cosine_alignment)``
        satisfying ``projected_emb + orthogonal_residual == event_emb`` (up to FP64 rounding)
        and the **event-normalized** orthogonality postcondition on the returned arrays:
        ``|<orthogonal_residual, prior_emb>| <= 1e-14 * ||event_emb||_2 * ||prior_emb||_2``
        (note that unit-residual cosine ``|<r / ||r||_2, p / ||p||_2>|`` is intentionally NOT
        bounded when ``e`` is parallel to ``p`` and ``||r||_2`` vanishes to zero/rounding noise).
    """
    e = np.asarray(event_emb, dtype=np.float64)
    p = np.asarray(prior_emb, dtype=np.float64)
    e_fracs = [Fraction(float(v)) for v in e.tolist()]
    p_fracs = [Fraction(float(v)) for v in p.tolist()]
    e_sq = sum(ev * ev for ev in e_fracs)
    if e_sq == 0:
        zeros = np.zeros_like(e, dtype=np.float64)
        return zeros, zeros.copy(), 0.0, 0.0
    p_sq = sum(pv * pv for pv in p_fracs)
    if p_sq == 0:
        return np.zeros_like(e, dtype=np.float64), e.copy(), 1.0, 0.0

    ep = sum(ev * pv for ev, pv in zip(e_fracs, p_fracs, strict=True))
    proj_fracs = [(ep * pv) / p_sq for pv in p_fracs]
    res_fracs = [ev - prv for ev, prv in zip(e_fracs, proj_fracs, strict=True)]

    projected = np.asarray(
        [_exact_fraction_to_fp64(prv, "DGKS projected") for prv in proj_fracs], dtype=np.float64
    )
    residual = np.asarray(
        [_exact_fraction_to_fp64(rv, "DGKS residual") for rv in res_fracs], dtype=np.float64
    )

    # Verify event-normalized orthogonality AND representation accuracy on the ACTUAL RETURNED
    # binary64 arrays in exact Fraction arithmetic (catches subnormal collapse like 2^-1074!).
    r_ret = [Fraction(float(v)) for v in residual.tolist()]
    p_ret = [Fraction(float(v)) for v in projected.tolist()]
    ret_dot = sum(rv * pv for rv, pv in zip(r_ret, p_fracs, strict=True))
    orth_tol_sq = Fraction(1, 10**28)  # (1e-14)^2 exact
    repr_tol_sq = Fraction(1, 10**24)  # (1e-12)^2 exact
    r_err_sq = sum((rv - r0) * (rv - r0) for rv, r0 in zip(r_ret, res_fracs, strict=True))
    p_err_sq = sum((pv - p0) * (pv - p0) for pv, p0 in zip(p_ret, proj_fracs, strict=True))
    if (
        (ret_dot * ret_dot) > orth_tol_sq * e_sq * p_sq
        or r_err_sq > repr_tol_sq * e_sq
        or p_err_sq > repr_tol_sq * e_sq
    ):
        raise UnrepresentableOrthogonalizationError(
            "Returned IEEE FP64 DGKS residual/projection cannot satisfy relative orthogonality "
            "(<= 1e-14) and representation accuracy (<= 1e-12); input magnitude is below FP64 "
            "precision floor."
        )

    r_sq = sum(rv * rv for rv in res_fracs)
    novelty_ratio = min(1.0, _exact_sqrt_fraction_to_fp64(r_sq / e_sq, "DGKS novelty_ratio"))
    cos_mag = min(
        1.0,
        _exact_sqrt_fraction_to_fp64((ep * ep) / (e_sq * p_sq), "DGKS cosine_alignment"),
    )
    cosine = 0.0 if ep == 0 else float(math.copysign(cos_mag, 1.0 if ep > 0 else -1.0))
    return projected, residual, novelty_ratio, cosine


class _ExactRadialEpsRMSNormFP64Fn(torch.autograd.Function):
    """Overflow-safe FP64 RMSNorm with exact radial-``eps`` VJP (fixes CX-W2-12).

    Decomposes ``dL/dx = (u - (u·x / ||x||^2) x) / r + (eps * (u·x) / (||x||^2 * r^3)) x``
    when ``eps < mean(x^2)`` so ``1/r - x^2/r^3`` NEVER suffers catastrophic cancellation
    (e.g. ``x=[1e10], w=[1e30], eps=1.0`` yields exact ``grad = 1.0``, NOT ``0.0``!).
    """

    @staticmethod
    def forward(ctx: Any, x: Tensor, weight: Tensor, eps_f: float) -> Tensor:
        x64 = x.to(dtype=torch.float64)
        w64 = weight.to(device=x.device, dtype=torch.float64)
        scale = x64.abs().amax(dim=-1, keepdim=True)
        has_x = scale > 0.0
        safe_s = torch.where(has_x, scale, torch.ones_like(scale))
        x_s = torch.where(has_x, x64 / safe_s, torch.zeros_like(x64))
        ms_s = (x_s * x_s).mean(dim=-1, keepdim=True)
        # Dyadic-safe r = sqrt(mean(x^2) + eps) avoiding eps/scale^2 underflow distortion
        rms_x = safe_s * torch.sqrt(ms_s)
        eps_sqrt = math.sqrt(eps_f) if eps_f > 0.0 else 0.0
        r = torch.hypot(rms_x, torch.full_like(rms_x, eps_sqrt))
        has_r = r > 0.0
        safe_r = torch.where(has_r, r, torch.ones_like(r))
        normed = torch.where(has_x & has_r, (x_s * (safe_s / safe_r)), torch.zeros_like(x64))
        ctx.save_for_backward(x64, w64, r, x_s, safe_s)
        ctx.eps_f = float(eps_f)
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        ctx.w_device = weight.device
        return normed * w64

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, Tensor | None, None]:
        x64, w64, r, x_s, safe_s = ctx.saved_tensors
        eps_f: float = ctx.eps_f
        g64 = grad_out.to(device=x64.device, dtype=torch.float64)
        d_int = int(x64.shape[-1])
        has_r = r > 0.0
        safe_r = torch.where(has_r, r, torch.ones_like(r))
        has_x = (x_s.abs().amax(dim=-1, keepdim=True)) > 0.0

        grad_x: Tensor | None = None
        grad_w: Tensor | None = None
        if ctx.needs_input_grad[0]:
            # Scale u = g * w by max(|u|) to prevent overflow when w = 1e30, x = 1e10!
            u_raw = g64 * w64
            u_sc = u_raw.abs().amax(dim=-1, keepdim=True)
            has_u = u_sc > 0.0
            safe_u = torch.where(has_u, u_sc, torch.ones_like(u_sc))
            u = torch.where(has_u, u_raw / safe_u, torch.zeros_like(u_raw))

            nsq_s = (x_s * x_s).sum(dim=-1, keepdim=True)
            safe_nsq = torch.where(has_x, nsq_s, torch.ones_like(nsq_s))
            dot_s = (u * x_s).sum(dim=-1, keepdim=True)
            # Orthogonal component: (u - (u·x_s / ||x_s||^2) x_s) * (safe_u / safe_r)
            proj_s = torch.where(has_x, (dot_s / safe_nsq) * x_s, torch.zeros_like(x_s))
            perp = (u - proj_s) * (safe_u / safe_r)
            if d_int == 1:
                perp = torch.where(has_x, torch.zeros_like(perp), u * (safe_u / safe_r))

            if eps_f > 0.0:
                # Radial component via log/ldexp-safe ratio:
                # (eps * (u_raw · x)) / (||x||^2 * r^3) * x
                # = ((dot_s / safe_nsq) * x_s) * (eps * (safe_u / safe_r) / (safe_r * safe_r))
                q1 = safe_u / safe_r
                q2 = eps_f / safe_r
                rad_scale = (q1 / safe_r) * q2
                rad = torch.where(
                    has_x, (dot_s / safe_nsq) * x_s * rad_scale, torch.zeros_like(x_s)
                )
                gx_split = perp + rad
                # When eps >= mean(x^2), direct u/r - (u·x)x/(D r^3) avoids perp+rad cancellation
                mean_sq = (safe_s * safe_s) * (nsq_s / float(d_int))
                eps_dom = (~has_x) | (eps_f >= mean_sq)
                direct = u * (safe_u / safe_r)
                sub_t = (
                    ((dot_s / float(d_int)) * x_s) * ((safe_s / safe_r) ** 2) * (safe_u / safe_r)
                )
                gx_dom = direct - sub_t
                gx64 = torch.where(eps_dom, gx_dom, gx_split)
            else:
                gx64 = perp
            gx64 = torch.where(has_r & has_u, gx64, torch.zeros_like(x64))
            grad_x = gx64.to(dtype=ctx.x_dtype)

        if ctx.needs_input_grad[1]:
            normed = torch.where(has_x & has_r, x_s * (safe_s / safe_r), torch.zeros_like(x64))
            gw_row = g64 * normed
            if gw_row.ndim > 1:
                gw64 = gw_row.sum(dim=tuple(range(gw_row.ndim - 1)))
            else:
                gw64 = gw_row
            grad_w = gw64.to(device=ctx.w_device, dtype=ctx.w_dtype)

        return grad_x, grad_w, None


def _fp64_safe_rmsnorm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    """Overflow-safe FP64 RMSNorm along the last dimension with exact radial-``eps`` VJP."""
    if x.numel() == 0:
        return (x.to(dtype=torch.float64) * 0.0) + (
            weight.to(device=x.device, dtype=torch.float64).sum() * 0.0
        )
    out = _ExactRadialEpsRMSNormFP64Fn.apply(x, weight, float(eps))
    if not isinstance(out, Tensor):
        raise TypeError(
            f"Expected Tensor from _ExactRadialEpsRMSNormFP64Fn, got {type(out).__name__}"
        )
    return out


def _safe_masked_softmax_fp64_torch(logits_64: Tensor, valid_mask: Tensor, dim: int = -1) -> Tensor:
    """Autograd-safe FP64 masked softmax with zero ``-inf`` in backward and all-masked -> 0.0."""
    if logits_64.shape[dim] == 0:
        return torch.zeros_like(logits_64)
    with torch.no_grad():
        masked_for_max = torch.where(
            valid_mask, logits_64.detach(), torch.full_like(logits_64, float("-inf"))
        )
        max_val = torch.amax(masked_for_max, dim=dim, keepdim=True)
        safe_max = torch.where(torch.isfinite(max_val), max_val, torch.zeros_like(max_val))
    shifted = torch.where(valid_mask, logits_64 - safe_max, torch.zeros_like(logits_64))
    exps = torch.where(valid_mask, torch.exp(shifted), torch.zeros_like(shifted))
    denom = torch.sum(exps, dim=dim, keepdim=True)
    has_valid = denom > 0.0
    safe_denom = torch.where(has_valid, denom, torch.ones_like(denom))
    return torch.where(valid_mask & has_valid, exps / safe_denom, torch.zeros_like(exps))


def _exact_orth_denom_fraction(p_fracs: list[Fraction], eps_sq: Fraction) -> Fraction:
    """Exact ``||p||^2 + eps^2`` retaining ``eps^2`` unconditionally."""
    return sum((pv * pv for pv in p_fracs), Fraction(0)) + eps_sq


def _exact_orth_residual_rows_fp64(e64: Tensor, p64: Tensor, eps_f: float) -> Tensor:
    """Evaluate ``e - ((e · p) / (||p||^2 + eps^2)) * p`` in exact ``Fraction`` per row."""
    orig_shape = e64.shape
    if e64.numel() == 0:
        return torch.empty(orig_shape, dtype=torch.float64, device=e64.device)
    dim = orig_shape[-1]
    e_rows = e64.detach().reshape(-1, dim).cpu().tolist()
    p_rows = p64.detach().reshape(-1, dim).cpu().tolist()
    eps_sq = Fraction(eps_f) ** 2
    out_rows: list[list[float]] = []
    for er, pr in zip(e_rows, p_rows, strict=True):
        ef = [Fraction(float(v)) for v in er]
        pf = [Fraction(float(v)) for v in pr]
        denom = _exact_orth_denom_fraction(pf, eps_sq)
        dot = sum((ev * pv for ev, pv in zip(ef, pf, strict=True)), Fraction(0))
        row_out = [
            _exact_fraction_to_fp64(ev - (dot * pv) / denom, "orthogonal residual", allow_inf=True)
            for ev, pv in zip(ef, pf, strict=True)
        ]
        out_rows.append(row_out)
    return torch.tensor(out_rows, dtype=torch.float64, device=e64.device).reshape(orig_shape)


def _exact_orth_grad_p_rows_fp64(e64: Tensor, p64: Tensor, g64: Tensor, eps_f: float) -> Tensor:
    """Exact 1st-order VJP ``dL/dp = -beta * r(e, p) - alpha * r(g, p)`` via ``Fraction``."""
    orig_shape = p64.shape
    if p64.numel() == 0:
        return torch.empty(orig_shape, dtype=torch.float64, device=p64.device)
    dim = orig_shape[-1]
    e_rows = e64.detach().reshape(-1, dim).cpu().tolist()
    p_rows = p64.detach().reshape(-1, dim).cpu().tolist()
    g_rows = g64.detach().reshape(-1, dim).cpu().tolist()
    eps_sq = Fraction(eps_f) ** 2
    out_rows: list[list[float]] = []
    for er, pr, gr in zip(e_rows, p_rows, g_rows, strict=True):
        ef = [Fraction(float(v)) for v in er]
        pf = [Fraction(float(v)) for v in pr]
        gf = [Fraction(float(v)) for v in gr]
        denom = _exact_orth_denom_fraction(pf, eps_sq)
        ep = sum((ev * pv for ev, pv in zip(ef, pf, strict=True)), Fraction(0))
        gp = sum((gv * pv for gv, pv in zip(gf, pf, strict=True)), Fraction(0))
        alpha = ep / denom
        beta = gp / denom
        row_out = [
            _exact_fraction_to_fp64(
                -(beta * (ev - alpha * pv) + alpha * (gv - beta * pv)),
                "orthogonal grad_p",
                allow_inf=True,
            )
            for ev, pv, gv in zip(ef, pf, gf, strict=True)
        ]
        out_rows.append(row_out)
    return torch.tensor(out_rows, dtype=torch.float64, device=p64.device).reshape(orig_shape)


def _exact_orth_grad_p_vjp_rows_fp64(
    e64: Tensor,
    p64: Tensor,
    g64: Tensor,
    u64: Tensor,
    eps_f: float,
    *,
    need_e: bool,
    need_p: bool,
    need_g: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    """Exact 2nd-order VJP of ``F(e, p, g) = dL/dp`` in exact ``Fraction`` arithmetic.

    With ``L2 = u · F(e, p, g) = -(b(u·e) + a(u·g)) / D + 2 a b c / D^2`` where
    ``a = e·p``, ``b = g·p``, ``c = u·p``, ``D = ||p||^2 + eps^2``:
      - ``dL2/de = -(b/D) u + ((2bc - D(u·g)) / D^2) p``
      - ``dL2/dg = -(a/D) u + ((2ac - D(u·e)) / D^2) p``
      - ``dL2/dp = ((2bc - D(u·g))/D^2) e + ((2ac - D(u·e))/D^2) g + (2ab/D^2) u``
                   ``+ ((2D(b(u·e) + a(u·g)) - 8abc) / D^3) p``
    """
    orig_shape = p64.shape
    if p64.numel() == 0:
        empty = torch.empty(orig_shape, dtype=torch.float64, device=p64.device)
        return (
            empty.clone() if need_e else None,
            empty.clone() if need_p else None,
            empty.clone() if need_g else None,
        )
    dim = orig_shape[-1]
    e_rows = e64.detach().reshape(-1, dim).cpu().tolist()
    p_rows = p64.detach().reshape(-1, dim).cpu().tolist()
    g_rows = g64.detach().reshape(-1, dim).cpu().tolist()
    u_rows = u64.detach().reshape(-1, dim).cpu().tolist()
    eps_sq = Fraction(eps_f) ** 2
    out_e: list[list[float]] = []
    out_p: list[list[float]] = []
    out_g: list[list[float]] = []
    for er, pr, gr, ur in zip(e_rows, p_rows, g_rows, u_rows, strict=True):
        ef = [Fraction(float(v)) for v in er]
        pf = [Fraction(float(v)) for v in pr]
        gf = [Fraction(float(v)) for v in gr]
        uf = [Fraction(float(v)) for v in ur]
        d_val = _exact_orth_denom_fraction(pf, eps_sq)
        d2 = d_val * d_val
        d3 = d2 * d_val
        a = sum((ev * pv for ev, pv in zip(ef, pf, strict=True)), Fraction(0))
        b = sum((gv * pv for gv, pv in zip(gf, pf, strict=True)), Fraction(0))
        c = sum((uv * pv for uv, pv in zip(uf, pf, strict=True)), Fraction(0))
        ue = sum((uv * ev for uv, ev in zip(uf, ef, strict=True)), Fraction(0))
        ug = sum((uv * gv for uv, gv in zip(uf, gf, strict=True)), Fraction(0))
        c_e_coef = (2 * b * c - d_val * ug) / d2
        c_g_coef = (2 * a * c - d_val * ue) / d2
        if need_e:
            neg_b_d = -b / d_val
            out_e.append(
                [
                    _exact_fraction_to_fp64(
                        neg_b_d * uv + c_e_coef * pv,
                        "orthogonal grad2_e",
                        allow_inf=True,
                    )
                    for uv, pv in zip(uf, pf, strict=True)
                ]
            )
        if need_g:
            neg_a_d = -a / d_val
            out_g.append(
                [
                    _exact_fraction_to_fp64(
                        neg_a_d * uv + c_g_coef * pv,
                        "orthogonal grad2_g",
                        allow_inf=True,
                    )
                    for uv, pv in zip(uf, pf, strict=True)
                ]
            )
        if need_p:
            c_u_coef = (2 * a * b) / d2
            c_p_coef = (2 * d_val * (b * ue + a * ug) - 8 * a * b * c) / d3
            out_p.append(
                [
                    _exact_fraction_to_fp64(
                        c_e_coef * ev + c_g_coef * gv + c_u_coef * uv + c_p_coef * pv,
                        "orthogonal grad2_p",
                        allow_inf=True,
                    )
                    for ev, pv, gv, uv in zip(ef, pf, gf, uf, strict=True)
                ]
            )
    return (
        torch.tensor(out_e, dtype=torch.float64, device=e64.device).reshape(orig_shape)
        if need_e
        else None,
        torch.tensor(out_p, dtype=torch.float64, device=p64.device).reshape(orig_shape)
        if need_p
        else None,
        torch.tensor(out_g, dtype=torch.float64, device=g64.device).reshape(orig_shape)
        if need_g
        else None,
    )


def _assert_finite_grad_out(grad_out: Tensor, op_name: str) -> Tensor:
    """Fail closed with ``ValueError`` when an upstream cotangent contains NaN or +-Inf."""
    g64 = grad_out.to(dtype=torch.float64)
    if not bool(torch.isfinite(g64).all().item()):
        raise ValueError(f"{op_name} backward requires finite grad_out, got non-finite entries")
    return g64


class _SmoothOrthogonalGradPFn(torch.autograd.Function):
    """Exact ``Fraction`` 1st-order VJP ``dL/dp`` with exact ``Fraction`` 2nd-order backward."""

    @staticmethod
    def forward(ctx: Any, e64: Tensor, p64: Tensor, g64: Tensor, eps_f: float) -> Tensor:
        gp64 = _exact_orth_grad_p_rows_fp64(e64, p64, g64, eps_f)
        ctx.save_for_backward(e64, p64, g64)
        ctx.eps_f = eps_f
        return gp64

    @staticmethod
    def backward(
        ctx: Any, grad_out: Tensor
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None, None]:
        e64, p64, g64 = ctx.saved_tensors
        u64 = _assert_finite_grad_out(grad_out, "_SmoothOrthogonalGradPFn")
        ge, gp, gg = _exact_orth_grad_p_vjp_rows_fp64(
            e64,
            p64,
            g64,
            u64,
            float(ctx.eps_f),
            need_e=bool(ctx.needs_input_grad[0]),
            need_p=bool(ctx.needs_input_grad[1]),
            need_g=bool(ctx.needs_input_grad[2]),
        )
        return ge, gp, gg, None


class _SmoothOrthogonalSurpriseFn(torch.autograd.Function):
    """Exact ``Fraction`` FP64 ``r = e - ((e · p) / (||p||^2 + eps^2)) * p`` (1st/2nd VJP)."""

    @staticmethod
    def forward(ctx: Any, e64: Tensor, p64: Tensor, eps_f: float) -> Tensor:
        r64 = _exact_orth_residual_rows_fp64(e64, p64, eps_f)
        ctx.save_for_backward(e64, p64)
        ctx.eps_f = eps_f
        return r64

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, Tensor | None, None]:
        e64, p64 = ctx.saved_tensors
        eps_f = float(ctx.eps_f)
        g64 = _assert_finite_grad_out(grad_out, "smooth_orthogonal_surprise_torch")
        # Unified exact Fraction VJP: bit-identical for create_graph=False AND create_graph=True!
        grad_e: Tensor | None = None
        if ctx.needs_input_grad[0]:
            ge = _SmoothOrthogonalSurpriseFn.apply(g64, p64, eps_f)
            if not isinstance(ge, Tensor):
                raise TypeError(
                    f"Expected Tensor from _SmoothOrthogonalSurpriseFn, got {type(ge).__name__}"
                )
            grad_e = ge
        grad_p: Tensor | None = None
        if ctx.needs_input_grad[1]:
            gp = _SmoothOrthogonalGradPFn.apply(e64, p64, g64, eps_f)
            if not isinstance(gp, Tensor):
                raise TypeError(
                    f"Expected Tensor from _SmoothOrthogonalGradPFn, got {type(gp).__name__}"
                )
            grad_p = gp
        return grad_e, grad_p, None


class _ScaledAttnGradQFn(torch.autograd.Function):
    """Exact ``Fraction`` differentiable VJP ``grad_q[n,h,d] = s * sum_k g[n,h,k] * k[n,h,k,d]``."""

    @staticmethod
    def forward(ctx: Any, g64: Tensor, k_64: Tensor, inv_sqrt_d: float) -> Tensor:
        n_b, n_h, k_slots, d_h = k_64.shape
        ctx.save_for_backward(g64, k_64)
        ctx.inv_sqrt_d = inv_sqrt_d
        if n_b == 0 or k_slots == 0:
            return torch.zeros((n_b, n_h, d_h), dtype=torch.float64, device=k_64.device)
        inv_f = Fraction(float(inv_sqrt_d))
        g_list = g64.detach().cpu().tolist()
        k_list = k_64.detach().cpu().tolist()
        gq_arr = np.empty((n_b, n_h, d_h), dtype=np.float64)
        for n in range(n_b):
            for h in range(n_h):
                gf = [Fraction(float(v)) for v in g_list[n][h]]
                for d in range(d_h):
                    acc = sum(
                        (gf[k] * Fraction(float(k_list[n][h][k][d])) for k in range(k_slots)),
                        Fraction(0),
                    )
                    gq_arr[n, h, d] = _exact_fraction_to_fp64(
                        acc * inv_f, "attention grad_q", allow_inf=True
                    )
        return torch.from_numpy(gq_arr).to(device=k_64.device, dtype=torch.float64)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, Tensor | None, None]:
        g64, k_64 = ctx.saved_tensors
        inv_sqrt_d = float(ctx.inv_sqrt_d)
        u64 = _assert_finite_grad_out(grad_out, "_ScaledAttnGradQFn")
        grad_g: Tensor | None = None
        grad_k: Tensor | None = None
        if ctx.needs_input_grad[0]:
            zero_eb = torch.zeros(k_64.shape[:-1], dtype=torch.float64, device=k_64.device)
            gg = _ScaledAttentionLogitsFn.apply(u64, k_64, zero_eb, inv_sqrt_d)
            if not isinstance(gg, Tensor):
                raise TypeError(
                    f"Expected Tensor from _ScaledAttentionLogitsFn, got {type(gg).__name__}"
                )
            grad_g = gg
        if ctx.needs_input_grad[1]:
            gk = _ScaledAttnGradKFn.apply(g64, u64, inv_sqrt_d)
            if not isinstance(gk, Tensor):
                raise TypeError(f"Expected Tensor from _ScaledAttnGradKFn, got {type(gk).__name__}")
            grad_k = gk
        return grad_g, grad_k, None


class _ScaledAttnGradKFn(torch.autograd.Function):
    """Exact ``Fraction`` differentiable VJP ``grad_k[n,h,k,d] = s * g[n,h,k] * q[n,h,d]``."""

    @staticmethod
    def forward(ctx: Any, g64: Tensor, q_64: Tensor, inv_sqrt_d: float) -> Tensor:
        n_b, n_h, k_slots = g64.shape
        d_h = q_64.shape[-1]
        ctx.save_for_backward(g64, q_64)
        ctx.inv_sqrt_d = inv_sqrt_d
        if n_b == 0 or k_slots == 0:
            return torch.zeros((n_b, n_h, k_slots, d_h), dtype=torch.float64, device=q_64.device)
        inv_f = Fraction(float(inv_sqrt_d))
        g_list = g64.detach().cpu().tolist()
        q_list = q_64.detach().cpu().tolist()
        gk_arr = np.empty((n_b, n_h, k_slots, d_h), dtype=np.float64)
        for n in range(n_b):
            for h in range(n_h):
                qf = [Fraction(float(v)) for v in q_list[n][h]]
                for k in range(k_slots):
                    gv = Fraction(float(g_list[n][h][k])) * inv_f
                    for d in range(d_h):
                        gk_arr[n, h, k, d] = _exact_fraction_to_fp64(
                            gv * qf[d], "attention grad_k", allow_inf=True
                        )
        return torch.from_numpy(gk_arr).to(device=q_64.device, dtype=torch.float64)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, Tensor | None, None]:
        g64, q_64 = ctx.saved_tensors
        inv_sqrt_d = float(ctx.inv_sqrt_d)
        v64 = _assert_finite_grad_out(grad_out, "_ScaledAttnGradKFn")
        grad_g: Tensor | None = None
        grad_q: Tensor | None = None
        if ctx.needs_input_grad[0]:
            zero_eb = torch.zeros(v64.shape[:-1], dtype=torch.float64, device=q_64.device)
            gg = _ScaledAttentionLogitsFn.apply(q_64, v64, zero_eb, inv_sqrt_d)
            if not isinstance(gg, Tensor):
                raise TypeError(
                    f"Expected Tensor from _ScaledAttentionLogitsFn, got {type(gg).__name__}"
                )
            grad_g = gg
        if ctx.needs_input_grad[1]:
            gq = _ScaledAttnGradQFn.apply(g64, v64, inv_sqrt_d)
            if not isinstance(gq, Tensor):
                raise TypeError(f"Expected Tensor from _ScaledAttnGradQFn, got {type(gq).__name__}")
            grad_q = gq
        return grad_g, grad_q, None


class _ScaledAttentionLogitsFn(torch.autograd.Function):
    """Exact ``Fraction`` FP64 ``(q · k) * inv_sqrt_d + eb`` with C^inf differentiable VJP."""

    @staticmethod
    def forward(ctx: Any, q_64: Tensor, k_64: Tensor, eb_64: Tensor, inv_sqrt_d: float) -> Tensor:
        n_b, n_h, k_slots, d_h = k_64.shape
        if n_b == 0 or k_slots == 0:
            out = torch.zeros((n_b, n_h, k_slots), dtype=torch.float64, device=q_64.device)
            ctx.save_for_backward(q_64, k_64)
            ctx.inv_sqrt_d = inv_sqrt_d
            return out

        q_list = q_64.detach().cpu().tolist()
        k_list = k_64.detach().cpu().tolist()
        eb_list = eb_64.detach().cpu().tolist()
        inv_f = Fraction(float(inv_sqrt_d))
        out_arr = np.empty((n_b, n_h, k_slots), dtype=np.float64)
        for n in range(n_b):
            for h in range(n_h):
                qf = [Fraction(float(v)) for v in q_list[n][h]]
                for k in range(k_slots):
                    kr = k_list[n][h][k]
                    dot_f = sum(
                        (qf[d] * Fraction(float(kr[d])) for d in range(d_h)),
                        Fraction(0),
                    )
                    val_f = dot_f * inv_f + Fraction(float(eb_list[n][h][k]))
                    out_arr[n, h, k] = _exact_fraction_to_fp64(
                        val_f, "attention logit", allow_inf=True
                    )
        out = torch.from_numpy(out_arr).to(device=q_64.device, dtype=torch.float64)
        ctx.save_for_backward(q_64, k_64)
        ctx.inv_sqrt_d = inv_sqrt_d
        return out

    @staticmethod
    def backward(
        ctx: Any, grad_out: Tensor
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None, None]:
        q_64, k_64 = ctx.saved_tensors
        inv_sqrt_d = float(ctx.inv_sqrt_d)
        g64 = _assert_finite_grad_out(grad_out, "_ScaledAttentionLogitsFn")
        grad_q: Tensor | None = None
        grad_k: Tensor | None = None
        grad_eb: Tensor | None = g64 if ctx.needs_input_grad[2] else None
        if ctx.needs_input_grad[0]:
            gq = _ScaledAttnGradQFn.apply(g64, k_64, inv_sqrt_d)
            if not isinstance(gq, Tensor):
                raise TypeError(f"Expected Tensor from _ScaledAttnGradQFn, got {type(gq).__name__}")
            grad_q = gq
        if ctx.needs_input_grad[1]:
            gk = _ScaledAttnGradKFn.apply(g64, q_64, inv_sqrt_d)
            if not isinstance(gk, Tensor):
                raise TypeError(f"Expected Tensor from _ScaledAttnGradKFn, got {type(gk).__name__}")
            grad_k = gk
        return grad_q, grad_k, grad_eb, None


def _scaled_attention_logits_fp64_torch(
    q_64: Tensor,
    k_64: Tensor,
    inv_sqrt_d: float,
    eb_64: Tensor | None = None,
) -> Tensor:
    """Compute exact cancellation-preserving attention logits in FP64."""
    eb = (
        torch.zeros(k_64.shape[:-1], dtype=torch.float64, device=q_64.device)
        if eb_64 is None
        else eb_64
    )
    out = _ScaledAttentionLogitsFn.apply(q_64, k_64, eb, float(inv_sqrt_d))
    if not isinstance(out, Tensor):
        raise TypeError(f"Expected Tensor from _ScaledAttentionLogitsFn, got {type(out).__name__}")
    return out


def smooth_orthogonal_surprise_torch(
    event_emb: Tensor,
    prior_emb: Tensor,
    *,
    eps: float = 1e-8,
) -> Tensor:
    """Smooth differentiable orthogonal residual ``e - ((e · p)/(||p||^2 + eps^2)) p`` in FP64.

    Evaluates projection and subtraction in exact ``Fraction`` arithmetic with exact 1st- and
    2nd-order VJPs (supporting extreme-scale backward and ``torch.autograd.gradgradcheck``).
    """
    _assert_ieee_float_tensor(event_emb, "event_emb")
    _assert_ieee_float_tensor(prior_emb, "prior_emb")
    if event_emb.shape != prior_emb.shape or event_emb.ndim < 1:
        raise ValueError(
            f"event_emb shape {tuple(event_emb.shape)} != prior_emb shape {tuple(prior_emb.shape)}"
        )
    if event_emb.shape[-1] < 1:
        raise ValueError(
            "smooth_orthogonal_surprise_torch requires positive feature dimension, "
            f"got shape {tuple(event_emb.shape)}"
        )
    eps_f = assert_finite_fp64(eps, "eps")
    if eps_f <= 0.0:
        raise ValueError(f"eps must be > 0.0, got {eps_f}")
    if not (
        bool(torch.isfinite(event_emb).all().item())
        and bool(torch.isfinite(prior_emb).all().item())
    ):
        raise ValueError("smooth_orthogonal_surprise_torch inputs must be finite")
    e64 = event_emb.to(dtype=torch.float64)
    p64 = prior_emb.to(dtype=torch.float64)
    r64 = _SmoothOrthogonalSurpriseFn.apply(e64, p64, eps_f)
    if not isinstance(r64, Tensor):
        raise TypeError(
            f"Expected Tensor from _SmoothOrthogonalSurpriseFn, got {type(r64).__name__}"
        )
    out = r64.to(dtype=event_emb.dtype)
    if not bool(torch.isfinite(out).all().item()):
        raise OverflowError(
            f"smooth_orthogonal_surprise_torch output overflowed finite {event_emb.dtype} range"
        )
    return out


def compute_integrated_ofi_fp64(
    ofi_levels: Sequence[float] | np.ndarray,
    *,
    pc1_weights: Sequence[float] | np.ndarray | None = None,
) -> float:
    """Multi-level Integrated OFI ``(w_1^T ofi) / ||w_1||_1`` (Cont-Cucuringu-Zhang 2023).

    Accumulates exact signed weighted numerator and L1 denominator separately via ``Fraction``
    and rounds once to IEEE FP64 so tiny-weight / huge-OFI products never underflow prematurely.
    """
    arr = _as_finite_fp64_vec(ofi_levels, "ofi_levels")
    if arr.shape[0] == 1 and pc1_weights is None:
        return float(arr[0])
    if pc1_weights is None:
        w = 1.0 / np.arange(1, arr.shape[0] + 1, dtype=np.float64)
    else:
        w = _as_finite_fp64_vec(pc1_weights, "pc1_weights")
        if w.shape != arr.shape:
            raise ValueError(f"pc1_weights shape {w.shape} != ofi_levels shape {arr.shape}")
    w_fracs = [Fraction(float(wi)) for wi in w.tolist()]
    l1 = sum(abs(wf) for wf in w_fracs)
    if l1 <= 0:
        raise ValueError("pc1_weights must have positive L1 norm")
    num = sum(wf * Fraction(float(ai)) for wf, ai in zip(w_fracs, arr.tolist(), strict=True))
    return _exact_fraction_to_fp64(num / l1, "compute_integrated_ofi_fp64")


def _arctan_inv_int_interval(q: int, prec_bits: int) -> tuple[int, int]:
    """Rigorous integer interval ``[lo, hi]`` enclosing ``(1 << prec_bits) * arctan(1/q)``."""
    scale = 1 << prec_bits
    q2 = q * q
    lo_p = scale // q
    s_lo = 0
    s_hi = 0
    k = 0
    while lo_p > 0:
        denom = 2 * k + 1
        lo_t = lo_p // denom
        hi_t = lo_t + 1
        if k & 1:
            s_lo -= hi_t
            s_hi -= lo_t
        else:
            s_lo += lo_t
            s_hi += hi_t
        lo_p //= q2
        k += 1
    return s_lo - 1, s_hi + 1


def _half_pi_interval(prec_bits: int) -> tuple[Fraction, Fraction]:
    """Rigorous rational enclosure ``[lo, hi]`` containing true ``pi / 2`` via Machin's formula."""
    lo5, hi5 = _arctan_inv_int_interval(5, prec_bits)
    lo239, hi239 = _arctan_inv_int_interval(239, prec_bits)
    scale = 1 << prec_bits
    return Fraction(8 * lo5 - 2 * hi239, scale), Fraction(8 * hi5 - 2 * lo239, scale)


_HALF_PI_LO_260, _HALF_PI_HI_260 = _half_pi_interval(260)


def compute_bns_jump_variation_fp64(
    bar_returns: Sequence[float] | np.ndarray,
) -> tuple[float, float, float]:
    """Barndorff-Nielsen & Shephard (2004/2006) FP64 ``(RV, BV, JV = max(RV - BV, 0))``.

    Accumulates squared and adjacent absolute products in exact ``Fraction`` arithmetic and uses
    a certified rational interval for ``pi / 2`` (dynamically refined whenever an interval
    straddles the ``RV == BV`` boundary or a binary64 rounding midpoint) so neither subnormal
    returns nor binary64 ``pi`` rounding error can create a false jump or misrounded BV/JV.
    """
    arr = _as_finite_fp64_vec(bar_returns, "bar_returns")
    a_fracs = [Fraction(float(v)) for v in arr.tolist()]
    rv_f = sum((af * af for af in a_fracs), Fraction(0))
    rv = _exact_fraction_to_fp64(rv_f, "compute_bns_jump_variation_fp64 RV")
    if len(a_fracs) < 2:
        return rv, rv, 0.0
    adj_f = sum(
        (abs(a_fracs[i]) * abs(a_fracs[i - 1]) for i in range(1, len(a_fracs))),
        Fraction(0),
    )
    if adj_f == 0:
        return rv, 0.0, rv

    prec_bits = 260
    pi_lo, pi_hi = _HALF_PI_LO_260, _HALF_PI_HI_260
    while True:
        bv_lo_f = pi_lo * adj_f
        bv_hi_f = pi_hi * adj_f
        bv_lo = _exact_fraction_to_fp64(
            bv_lo_f, "compute_bns_jump_variation_fp64 BV", allow_inf=True
        )
        bv_hi = _exact_fraction_to_fp64(
            bv_hi_f, "compute_bns_jump_variation_fp64 BV", allow_inf=True
        )
        if not math.isfinite(bv_lo) and not math.isfinite(bv_hi):
            raise OverflowError("compute_bns_jump_variation_fp64 BV overflows finite IEEE FP64")
        bv_settled = math.isfinite(bv_lo) and math.isfinite(bv_hi) and bv_lo == bv_hi
        if bv_settled:
            if rv_f <= bv_lo_f:
                return rv, bv_lo, 0.0
            if rv_f > bv_hi_f:
                jv_lo = _exact_fraction_to_fp64(rv_f - bv_hi_f, "BNS JV")
                jv_hi = _exact_fraction_to_fp64(rv_f - bv_lo_f, "BNS JV")
                if jv_lo == jv_hi:
                    return rv, bv_lo, jv_lo
        prec_bits *= 2
        pi_lo, pi_hi = _half_pi_interval(prec_bits)


def _assert_ieee_float_tensor(tensor: Tensor, name: str) -> Tensor:
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"{name} violates strict IEEE FP32/FP64 policy: got dtype={tensor.dtype}")
    return tensor


def _assert_int64_ts_tensor(
    tensor: Tensor,
    name: str,
    *,
    data_mode: DataMode,
    active_mask: Tensor | None = None,
) -> Tensor:
    """Validate signed-integer timestamp tensor BEFORE casting to int64 (rejects uint64 wrap)."""
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.dtype not in _SIGNED_INT_TORCH_DTYPES:
        raise TypeError(
            f"{name} must have signed integer dtype (int8/16/32/64) to prevent unsigned wrap, "
            f"got dtype={tensor.dtype}"
        )
    ts = tensor.to(dtype=torch.int64)
    if ts.numel() == 0:
        return ts
    if active_mask is None:
        sel = ts.reshape(-1)
    else:
        am = active_mask.to(device=ts.device, dtype=torch.bool)
        if ts.shape != am.shape:
            raise ValueError(
                f"{name} shape {tuple(ts.shape)} must match active_mask shape {tuple(am.shape)}"
            )
        if not bool(am.any().item()):
            return ts
        sel = ts[am]
    min_ts = int(sel.min().item())
    if min_ts < EARLIEST_VALID_TS_NS:
        raise ValueError(
            f"{name} contains timestamp {min_ts} < EARLIEST_VALID_TS_NS ({EARLIEST_VALID_TS_NS})"
        )
    if data_mode == DataMode.MODE_A_PRE2024:
        max_ts = int(sel.max().item())
        if max_ts >= SEAL_CUTOFF_TS_NS:
            raise SealViolationError(
                f"MODE_A_PRE2024 SEAL VIOLATION in {name}: {max_ts} >= {SEAL_CUTOFF_TS_NS}"
            )
    return ts


# ---------------------------------------------------------------------------
# Strict PIT Data Contracts (Layer 1 Validation)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NarrativeEventRecord:
    """Strictly validated dual-clock narrative/filing/macro event record."""

    event_id: str
    asset_uid: int
    market_id: MarketId
    event_type: str
    pub_ts_ns: int
    arrival_ts_ns: int
    event_embedding: np.ndarray
    actual_signal: float
    speaker_or_issuer_key: str = ""
    speaker_role: str = ""
    precision: TimestampPrecision = TimestampPrecision.SECOND
    scope: EventScope = EventScope.ASSET
    source: str = "us_sec_8k"
    instrument_type: InstrumentType | None = None

    def __post_init__(self) -> None:
        eid = str(self.event_id).strip()
        if not eid:
            raise ValueError("event_id must be non-empty")
        uid = _validate_asset_uid(self.asset_uid, allow_zero_macro=True)
        mkt = _resolve_market_id(self.market_id)
        inst = _resolve_instrument_type_for_market(mkt, self.instrument_type)
        etype = str(self.event_type).strip().lower()
        if not etype:
            raise ValueError("event_type must be non-empty")
        pub = assert_utc_ns_int64(self.pub_ts_ns, "pub_ts_ns")
        arr = assert_utc_ns_int64(self.arrival_ts_ns, "arrival_ts_ns")
        if arr < pub:
            raise CausalClockViolationError(
                f"Dual-clock violation for event {eid!r}: arrival_ts_ns ({arr}) < pub_ts_ns ({pub})"
            )
        emb = _as_finite_fp64_vec(self.event_embedding, "event_embedding")
        sig = assert_finite_fp64(self.actual_signal, "actual_signal")
        role = str(self.speaker_role).strip().lower()
        prec = _resolve_canonical_int_enum(self.precision, TimestampPrecision, "precision")
        sc = _resolve_canonical_int_enum(self.scope, EventScope, "scope")
        src = str(self.source).strip().lower()
        if not src:
            raise ValueError("source must be non-empty")
        if sc == EventScope.MACRO_ROOT and src not in ACCREDITED_MACRO_SOURCES:
            sc = EventScope.QUARANTINED_AMBIGUOUS
        spk = str(self.speaker_or_issuer_key).strip()
        if not spk:
            if sc == EventScope.MACRO_ROOT:
                base_k = f"MACRO:M{int(mkt)}:{src}"
            elif sc == EventScope.QUARANTINED_AMBIGUOUS:
                base_k = f"QUARANTINED:M{int(mkt)}:{src}"
            else:
                base_k = f"M{int(mkt)}:I{int(inst)}:U{uid}"
            spk = f"{base_k}:{role}" if role else base_k

        object.__setattr__(self, "event_id", eid)
        object.__setattr__(self, "asset_uid", uid)
        object.__setattr__(self, "market_id", mkt)
        object.__setattr__(self, "instrument_type", inst)
        object.__setattr__(self, "event_type", etype)
        object.__setattr__(self, "pub_ts_ns", pub)
        object.__setattr__(self, "arrival_ts_ns", arr)
        object.__setattr__(self, "event_embedding", emb)
        object.__setattr__(self, "actual_signal", sig)
        object.__setattr__(self, "speaker_or_issuer_key", spk)
        object.__setattr__(self, "speaker_role", role)
        object.__setattr__(self, "precision", prec)
        object.__setattr__(self, "scope", sc)
        object.__setattr__(self, "source", src)

    @property
    def effective_visible_ts_ns(self) -> int:
        return max(self.pub_ts_ns, self.arrival_ts_ns)


def from_quantmind_event(
    event: CausalNewsEventV15,
    *,
    event_embedding: Sequence[float] | np.ndarray,
    actual_signal: float,
    event_type: str = "news",
    speaker_or_issuer_key: str = "",
    listing_date_iso: str = "UNKNOWN",
) -> NarrativeEventRecord:
    """Bridge a locked Tier A ``CausalNewsEventV15`` into ``NarrativeEventRecord``.

    Reuses Tier A ``compute_event_asset_uid`` and ``classify_event_scope`` directly,
    preserving exact ``instrument_type`` (e.g. ``CRYPTO_SPOT`` vs ``CRYPTO_PERP``) and
    quarantine tags without collapsing distinct scopes or instruments.
    """
    mkt = _resolve_market_id(event.market)
    inst = _resolve_instrument_type_for_market(mkt, event.instrument_type)
    scope = classify_event_scope(event)
    if event.asset_uid is not None:
        uid = _validate_asset_uid(event.asset_uid, allow_zero_macro=True)
    elif event.ticker is not None and str(event.ticker).strip():
        # Always pass canonical (mkt.name, inst.name) so aliases like 'PERP'/'UM_PERP' never
        # fall through to spot UIDs in Tier A compute_event_asset_uid!
        uid = compute_event_asset_uid(
            mkt.name,
            inst.name,
            event.ticker,
            listing_date_iso=listing_date_iso,
        )
    else:
        uid = 0
    # Validate raw clock representations BEFORE any int() conversion (rejects float 100.9 / bool!)
    pub = assert_utc_ns_int64(event.pub_ts_ns, "event.pub_ts_ns")
    arr = (
        pub
        if event.arrival_ts_ns is None
        else assert_utc_ns_int64(event.arrival_ts_ns, "event.arrival_ts_ns")
    )
    prec = _resolve_canonical_int_enum(event.precision, TimestampPrecision, "event.precision")
    return NarrativeEventRecord(
        event_id=event.event_id,
        asset_uid=uid,
        market_id=mkt,
        instrument_type=inst,
        event_type=event_type,
        pub_ts_ns=pub,
        arrival_ts_ns=arr,
        event_embedding=np.asarray(event_embedding, dtype=np.float64),
        actual_signal=assert_finite_fp64(actual_signal, "actual_signal"),
        speaker_or_issuer_key=speaker_or_issuer_key,
        precision=prec,
        scope=scope,
        source=event.source,
    )


@dataclass(frozen=True, slots=True)
class PreEventMarketObservation:
    """Strictly PIT pre-event price/sector run-up, 20d momentum, vol/skew, and consensus.

    Enforces the canonical ``1996-01-01T00:00:00Z`` equity options inception boundary
    automatically at ingestion (pre-1996 options default to ``EraTag.ERA_ABSENT`` and reject
    fabricated ``EraTag.FRESH`` tags) and distinguishes missing ``realized_vol_20d=None``
    from an observed ``0.0``.
    """

    asset_uid: int
    market_id: MarketId
    obs_ts_ns: int
    avail_ts_ns: int
    price_runup_5d_1d: float
    sector_runup_5d_1d: float = 0.0
    implied_vol: float | None = None
    vol_skew: float = 0.0
    macro_consensus: float = 0.0
    realized_vol_20d: float | None = None
    momentum_20d: float = 0.0
    options_presence: EraTag | None = None
    instrument_type: InstrumentType | None = None

    def __post_init__(self) -> None:
        uid = _validate_asset_uid(self.asset_uid, allow_zero_macro=True)
        mkt = _resolve_market_id(self.market_id)
        inst = _resolve_instrument_type_for_market(mkt, self.instrument_type)
        obs = assert_utc_ns_int64(self.obs_ts_ns, "obs_ts_ns")
        avail = assert_utc_ns_int64(self.avail_ts_ns, "avail_ts_ns")
        if avail < obs:
            raise CausalClockViolationError(
                f"PreEventMarketObservation violation: avail_ts_ns ({avail}) < obs_ts_ns ({obs})"
            )
        p_run = assert_finite_fp64(self.price_runup_5d_1d, "price_runup_5d_1d")
        s_run = assert_finite_fp64(self.sector_runup_5d_1d, "sector_runup_5d_1d")

        pre_1996 = obs < OPTIONS_ERA_START_TS_NS or avail < OPTIONS_ERA_START_TS_NS
        resolved_opt_pres = (
            None
            if self.options_presence is None
            else _resolve_canonical_int_enum(self.options_presence, EraTag, "options_presence")
        )
        if pre_1996:
            if resolved_opt_pres == EraTag.FRESH:
                raise ValueError(
                    "Pre-1996 observation cannot declare options_presence=EraTag.FRESH "
                    f"(options era starts at OPTIONS_ERA_START_TS_NS={OPTIONS_ERA_START_TS_NS})"
                )
            opt_pres = EraTag.ERA_ABSENT
            iv: float | None = None
            skew = 0.0
        else:
            if resolved_opt_pres is None:
                opt_pres = EraTag.FRESH if self.implied_vol is not None else EraTag.ERA_ABSENT
            else:
                opt_pres = resolved_opt_pres
            if opt_pres != EraTag.FRESH or self.implied_vol is None:
                iv = None
                skew = 0.0
            else:
                iv_v = assert_finite_fp64(self.implied_vol, "implied_vol")
                if iv_v < 0.0:
                    raise ValueError(f"implied_vol must be >= 0.0, got {iv_v}")
                iv = iv_v
                skew = assert_finite_fp64(self.vol_skew, "vol_skew")

        cons = assert_finite_fp64(self.macro_consensus, "macro_consensus")
        if self.realized_vol_20d is None:
            rv: float | None = None
        else:
            rv_v = assert_finite_fp64(self.realized_vol_20d, "realized_vol_20d")
            if rv_v < 0.0:
                raise ValueError(f"realized_vol_20d must be >= 0.0, got {rv_v}")
            rv = rv_v
        mom20 = assert_finite_fp64(self.momentum_20d, "momentum_20d")

        object.__setattr__(self, "asset_uid", uid)
        object.__setattr__(self, "market_id", mkt)
        object.__setattr__(self, "instrument_type", inst)
        object.__setattr__(self, "obs_ts_ns", obs)
        object.__setattr__(self, "avail_ts_ns", avail)
        object.__setattr__(self, "price_runup_5d_1d", p_run)
        object.__setattr__(self, "sector_runup_5d_1d", s_run)
        object.__setattr__(self, "implied_vol", iv)
        object.__setattr__(self, "vol_skew", skew)
        object.__setattr__(self, "macro_consensus", cons)
        object.__setattr__(self, "realized_vol_20d", rv)
        object.__setattr__(self, "momentum_20d", mom20)
        object.__setattr__(self, "options_presence", opt_pres)


@dataclass(frozen=True, slots=True)
class PostArrivalMicroBar:
    """Strictly timestamped post-arrival ``1m / 5m / 15m`` microstructure confirmation bar."""

    asset_uid: int
    market_id: MarketId
    bar_avail_ts_ns: int
    horizon_minutes: int
    ofi: float
    jv: float
    spread_expansion: float
    signed_volume_imbalance: float = 0.0
    bar_return: float = 0.0

    def __post_init__(self) -> None:
        uid = _validate_asset_uid(self.asset_uid, allow_zero_macro=False)
        mkt = _resolve_market_id(self.market_id)
        avail = assert_utc_ns_int64(self.bar_avail_ts_ns, "bar_avail_ts_ns")
        if isinstance(self.horizon_minutes, bool) or not isinstance(self.horizon_minutes, int):
            raise TypeError("horizon_minutes must be exact int in (1, 5, 15)")
        if self.horizon_minutes not in VALID_MICRO_HORIZON_MINUTES:
            raise ValueError(
                f"horizon_minutes={self.horizon_minutes} not in {VALID_MICRO_HORIZON_MINUTES}"
            )
        ofi = assert_finite_fp64(self.ofi, "ofi")
        jv = assert_finite_fp64(self.jv, "jv")
        if jv < 0.0:
            raise ValueError(f"jv (jump variation) must be >= 0.0, got {jv}")
        sp_exp = assert_finite_fp64(self.spread_expansion, "spread_expansion")
        svi = assert_finite_fp64(self.signed_volume_imbalance, "signed_volume_imbalance")
        ret = assert_finite_fp64(self.bar_return, "bar_return")

        object.__setattr__(self, "asset_uid", uid)
        object.__setattr__(self, "market_id", mkt)
        object.__setattr__(self, "bar_avail_ts_ns", avail)
        object.__setattr__(self, "ofi", ofi)
        object.__setattr__(self, "jv", jv)
        object.__setattr__(self, "spread_expansion", sp_exp)
        object.__setattr__(self, "signed_volume_imbalance", svi)
        object.__setattr__(self, "bar_return", ret)

    def to_feature_tuple(self) -> tuple[float, float, float, float, float]:
        return (
            self.ofi,
            self.jv,
            self.spread_expansion,
            self.signed_volume_imbalance,
            self.bar_return,
        )


# ---------------------------------------------------------------------------
# FP64 Surprise-vs-Priced-In Decomposer
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SurpriseDecomposerConfig:
    """Configuration for ``SurpriseResidualDecomposer``."""

    data_mode: DataMode = DataMode.MODE_A_PRE2024
    half_life_days: float = 14.0
    prior_shrinkage: float = 0.50
    hist_tone_weight: float = 0.65
    runup_prior_weight: float = 0.55
    sector_runup_weight: float = 0.15
    momentum_20d_weight: float = 0.15
    skew_prior_weight: float = 0.15
    vol_floor_annual: float = 0.15
    vol_5d_floor: float = 0.015
    surprise_scale_floor: float = 0.50
    exhaustion_runup_coef: float = 0.35
    exhaustion_repeat_coef: float = 0.85
    exhaustion_vol_coef: float = 0.25
    sell_the_news_penalty: float = 0.45
    sell_the_news_runup_z_thresh: float = 1.50

    def __post_init__(self) -> None:
        mode = resolve_data_mode(self.data_mode)
        object.__setattr__(self, "data_mode", mode)
        for name in (
            "half_life_days",
            "prior_shrinkage",
            "vol_floor_annual",
            "vol_5d_floor",
            "surprise_scale_floor",
        ):
            val = assert_finite_fp64(getattr(self, name), name)
            if val <= 0.0:
                raise ValueError(f"{name} must be > 0.0, got {val}")
        for name in (
            "hist_tone_weight",
            "runup_prior_weight",
            "sector_runup_weight",
            "momentum_20d_weight",
            "skew_prior_weight",
            "exhaustion_runup_coef",
            "exhaustion_repeat_coef",
            "exhaustion_vol_coef",
            "sell_the_news_penalty",
            "sell_the_news_runup_z_thresh",
        ):
            val = assert_finite_fp64(getattr(self, name), name)
            if val < 0.0:
                raise ValueError(f"{name} must be >= 0.0, got {val}")


@dataclass(frozen=True)
class ExpectedPriorBaseline:
    """Strictly pre-event baseline computed EXCLUSIVELY from ``ts < pub_ts_ns``."""

    expected_embedding: np.ndarray  # FP64 [D]
    expected_signal: float
    prior_strength: float  # in [0.0, 1.0]
    trailing_tone_ewma: float
    trailing_signal_std: float
    macro_consensus: float
    price_runup_5d_1d: float
    sector_runup_5d_1d: float
    runup_zscore: float
    implied_vol: float | None
    realized_vol_20d: float | None
    vol_skew: float
    momentum_20d: float
    options_presence: EraTag
    n_prior_events_used: int
    has_pre_event_market_obs: bool


@dataclass(frozen=True)
class SurpriseDecompositionResult:
    """Complete orthogonal surprise-vs-priced-in decomposition of one causal event."""

    event_id: str
    asset_uid: int
    market_id: MarketId
    instrument_type: InstrumentType
    scope: EventScope
    pub_ts_ns: int
    arrival_ts_ns: int
    decision_ts_ns: int
    expected_prior: ExpectedPriorBaseline
    projected_embedding: np.ndarray  # FP64 [D] = proj(event_emb onto expected_prior)
    narrative_surprise_embedding: np.ndarray  # FP64 [D] = event_emb - proj (strictly orthogonal)
    embedding_novelty_ratio: float  # ||e_perp|| / ||e|| in [0, 1]
    cosine_alignment_with_prior: float  # cos(e, mu_e) in [-1, 1]
    actual_signal: float
    raw_surprise: float  # actual_signal - expected_prior.expected_signal
    surprise_scale: float  # > 0, strictly pre-event Welford scale with floor
    standardized_surprise: float  # raw_surprise / surprise_scale
    priced_in_exhaustion: float  # in [0.0, 1.0] (tanh saturates at 1.0 in IEEE FP64)
    effective_surprise: float  # exhaustion-adjusted surprise (negative on sell-the-news!)

    def scalar_feature_vector(self) -> np.ndarray:
        """Return canonical 4-element FP64 surprise vector for neural fusion."""
        return np.asarray(
            [
                self.standardized_surprise,
                self.priced_in_exhaustion,
                self.effective_surprise,
                self.embedding_novelty_ratio,
            ],
            dtype=np.float64,
        )


class SurpriseResidualDecomposer:
    """Strictly causal FP64 Narrative Surprise-vs-Priced-In Decomposer.

    Enforces:
    1. Mode A hard seal (``< 2024-01-01T00:00:00Z``) on ALL timestamps when
       ``data_mode == DataMode.MODE_A_PRE2024``.
    2. Dual event clocks: ``pub_ts_ns <= arrival_ts_ns <= decision_ts_ns`` (and strict
       ``< decision_ts_ns`` for ``DATE_ONLY_SHIFTED_T_PLUS_1``).
    3. Zero event peek in ``expected_prior``: uses ONLY prior events with
       ``h.arrival_ts_ns < event.pub_ts_ns`` AND ``h.pub_ts_ns < event.pub_ts_ns`` (same
       ``market_id`` and ``speaker_or_issuer_key``) and pre-event market observations with
       ``obs.avail_ts_ns < event.pub_ts_ns`` (same ``market_id`` and ``asset_uid``).
    4. Exact FP64 two-pass DGKS orthogonalization of ``event_emb`` against ``expected_prior``,
       Welford online prior dispersion, and directional ``priced_in_exhaustion`` scoring.
    """

    def __init__(self, config: SurpriseDecomposerConfig | None = None) -> None:
        self.config = config if config is not None else SurpriseDecomposerConfig()

    def _validate_target_event(
        self,
        event: NarrativeEventRecord,
        decision_ts_ns: int,
        *,
        data_mode: DataMode,
    ) -> int:
        if event.scope == EventScope.QUARANTINED_AMBIGUOUS:
            raise QuarantinedEventError(
                f"Quarantined event {event.event_id!r} (source={event.source!r}) "
                "cannot be decomposed as an active signal"
            )
        dec = assert_utc_ns_int64(decision_ts_ns, "decision_ts_ns", data_mode=data_mode)
        pub = assert_utc_ns_int64(event.pub_ts_ns, "pub_ts_ns", data_mode=data_mode)
        arr = assert_utc_ns_int64(event.arrival_ts_ns, "arrival_ts_ns", data_mode=data_mode)
        if arr < pub:
            raise CausalClockViolationError(
                f"Event {event.event_id!r} violates arrival_ts_ns ({arr}) >= pub_ts_ns ({pub})"
            )
        # Delegate additional check to locked Tier A Gate_QM_4 validator
        seal = SEAL_CUTOFF_TS_NS if data_mode == DataMode.MODE_A_PRE2024 else None
        qm_probe = CausalNewsEventV15(
            source=event.source,
            event_id=event.event_id,
            headline=event.event_type,
            pub_ts_ns=pub,
            arrival_ts_ns=arr,
            market=event.market_id.name,
            precision=event.precision,
            asset_uid=event.asset_uid,
        )
        ok, reason = check_gate_qm4_causality(qm_probe, dec, seal_ts_ns=seal)
        if not ok:
            if "modeA_seal" in reason:
                raise SealViolationError(f"Mode A seal violation ({reason}) for {event.event_id!r}")
            raise CausalClockViolationError(
                f"Gate_QM_4 causality violation ({reason}) for event {event.event_id!r}: "
                f"pub={pub}, arrival={arr}, decision={dec}"
            )
        return dec

    def _validate_mode_a_records(
        self,
        history_events: Sequence[NarrativeEventRecord],
        pre_event_market_obs: Sequence[PreEventMarketObservation],
        *,
        data_mode: DataMode,
    ) -> None:
        if data_mode != DataMode.MODE_A_PRE2024:
            return
        for h in history_events:
            assert_utc_ns_int64(h.pub_ts_ns, "history.pub_ts_ns", data_mode=data_mode)
            assert_utc_ns_int64(h.arrival_ts_ns, "history.arrival_ts_ns", data_mode=data_mode)
        for obs in pre_event_market_obs:
            assert_utc_ns_int64(obs.obs_ts_ns, "obs.obs_ts_ns", data_mode=data_mode)
            assert_utc_ns_int64(obs.avail_ts_ns, "obs.avail_ts_ns", data_mode=data_mode)

    def _compute_expected_prior(
        self,
        event: NarrativeEventRecord,
        history_events: Sequence[NarrativeEventRecord],
        pre_event_market_obs: Sequence[PreEventMarketObservation],
    ) -> ExpectedPriorBaseline:
        cfg = self.config
        dim = int(event.event_embedding.shape[0])
        pub_ts = event.pub_ts_ns

        # 1. Strictly pre-event trailing issuer/speaker narrative history:
        #    - Unconditionally excludes QUARANTINED_AMBIGUOUS events
        #    - Keyed strictly by (scope, market_id, instrument_type, asset_uid, speaker_key)
        #    - Enforces BOTH pub_ts_ns < event.pub_ts_ns AND arrival_ts_ns < event.pub_ts_ns!
        eligible_hist: list[NarrativeEventRecord] = []
        for h in history_events:
            if h.arrival_ts_ns < h.pub_ts_ns:
                raise CausalClockViolationError(
                    f"History event {h.event_id!r} violates arrival < pub"
                )
            if h.scope == EventScope.QUARANTINED_AMBIGUOUS:
                continue
            if h.event_id == event.event_id:
                continue
            if h.scope != event.scope:
                continue
            if h.market_id != event.market_id or h.instrument_type != event.instrument_type:
                continue
            if event.scope == EventScope.ASSET and h.asset_uid != event.asset_uid:
                continue
            if h.speaker_or_issuer_key != event.speaker_or_issuer_key:
                continue
            if h.pub_ts_ns >= pub_ts or h.arrival_ts_ns >= pub_ts:
                continue
            if int(h.event_embedding.shape[0]) != dim:
                raise ValueError(
                    f"History event {h.event_id!r} embedding dim {h.event_embedding.shape[0]} "
                    f"!= target event dim {dim}"
                )
            eligible_hist.append(h)

        # Canonical deterministic order for exact bit-reproducibility
        eligible_hist.sort(key=lambda r: (r.arrival_ts_ns, r.pub_ts_ns, r.event_id))

        half_life_ns_f = Fraction(cfg.half_life_days) * NS_PER_DAY
        w_sfs: list[_ScaledFrac] = []
        sig_vec = np.empty((0,), dtype=np.float64)

        if eligible_hist:
            n_h = len(eligible_hist)
            emb_mat = np.empty((n_h, dim), dtype=np.float64)
            sig_vec = np.empty(n_h, dtype=np.float64)
            for idx, h in enumerate(eligible_hist):
                w_sfs.append(_sfrac_decay_pow2(1.0, pub_ts - h.arrival_ts_ns, half_life_ns_f))
                emb_mat[idx] = h.event_embedding
                sig_vec[idx] = h.actual_signal

            shrink_sf = _sfrac_from_float(cfg.prior_shrinkage)
            prior_strength = _sfrac_ratio_to_fp64(w_sfs, [*w_sfs, shrink_sf], "prior_strength")

            expected_emb = np.asarray(
                [
                    _sfrac_ratio_to_fp64(
                        [
                            _sfrac_mul(w_sfs[i], _sfrac_from_float(float(emb_mat[i, d])))
                            for i in range(n_h)
                        ],
                        w_sfs,
                        "expected_embedding",
                    )
                    for d in range(dim)
                ],
                dtype=np.float64,
            )
            trailing_tone = _sfrac_ratio_to_fp64(
                [_sfrac_mul(w_sfs[i], _sfrac_from_float(float(sig_vec[i]))) for i in range(n_h)],
                w_sfs,
                "trailing_tone_ewma",
            )
            # Exact centered sample std via Fraction anchor diffs + exact squared-midpoint sqrt!
            if n_h >= 2:
                s_min = float(np.min(sig_vec))
                s_max = float(np.max(sig_vec))
                if s_min == s_max:
                    trailing_std = 0.0
                else:
                    s0 = Fraction(float(sig_vec[0]))
                    diffs_f = [Fraction(float(v)) - s0 for v in sig_vec.tolist()]
                    s1_f = sum(diffs_f, Fraction(0))
                    s2_f = sum((d * d for d in diffs_f), Fraction(0))
                    n_tss = n_h * s2_f - s1_f * s1_f
                    trailing_std = (
                        0.0
                        if n_tss <= 0
                        else _exact_sqrt_fraction_to_fp64(
                            n_tss / (n_h * (n_h - 1)), "trailing_signal_std"
                        )
                    )
            else:
                trailing_std = 0.0
        else:
            prior_strength = 0.0
            expected_emb = np.zeros((dim,), dtype=np.float64)
            trailing_tone = 0.0
            trailing_std = 0.0

        expected_emb = _freeze_ndarray_immutable(expected_emb)

        # 2. Strictly pre-event market/consensus observation (avail_ts_ns < pub_ts_ns, FM-8!)
        eligible_obs = [
            obs
            for obs in pre_event_market_obs
            if (
                obs.market_id == event.market_id
                and obs.instrument_type == event.instrument_type
                and obs.asset_uid == event.asset_uid
                and obs.avail_ts_ns < pub_ts
            )
        ]
        if eligible_obs:
            # Fail closed on conflicting same-(avail_ts_ns, obs_ts_ns) observations (identical
            # duplicates are deduplicated idempotently), giving a strict order-invariant latest!
            by_clock: dict[tuple[int, int], PreEventMarketObservation] = {}
            for obs in eligible_obs:
                ckey = (obs.avail_ts_ns, obs.obs_ts_ns)
                prev = by_clock.get(ckey)
                if prev is not None and prev != obs:
                    raise ValueError(
                        "Conflicting PreEventMarketObservation records at identical clock "
                        f"(avail_ts_ns={obs.avail_ts_ns}, obs_ts_ns={obs.obs_ts_ns}) for "
                        f"asset_uid={obs.asset_uid}"
                    )
                by_clock[ckey] = obs
            latest = by_clock[max(by_clock)]
            has_obs = True
            p_run = latest.price_runup_5d_1d
            s_run = latest.sector_runup_5d_1d
            iv = latest.implied_vol
            rv = latest.realized_vol_20d
            skew = latest.vol_skew
            cons = latest.macro_consensus
            mom20 = latest.momentum_20d
            opt_pres = latest.options_presence
            if opt_pres is None:
                raise RuntimeError("latest.options_presence unexpectedly None")
        else:
            has_obs = False
            p_run = 0.0
            s_run = 0.0
            iv = None
            rv = None
            skew = 0.0
            cons = 0.0
            mom20 = 0.0
            opt_pres = EraTag.ERA_ABSENT

        # Honest options & realized-vol hurdle: ignore IV/skew whenever pre-1996 or != FRESH;
        # distinguish missing realized_vol_20d (None) from observed 0.0 using configured floor.
        options_usable = (
            iv is not None and opt_pres == EraTag.FRESH and pub_ts >= OPTIONS_ERA_START_TS_NS
        )
        eff_skew = skew if options_usable else 0.0
        vol_candidates = [cfg.vol_floor_annual]
        if rv is not None:
            vol_candidates.append(rv)
        if options_usable and iv is not None:
            vol_candidates.append(iv)
        vol_ann = max(vol_candidates)
        sigma_5d = max(math.sqrt(5.0 / 252.0) * vol_ann, cfg.vol_5d_floor)
        vol_20d = math.sqrt(20.0 / 252.0) * vol_ann
        # Compare vol_20d < 2 * vol_5d_floor in exact (exp, mantissa) space (no under/overflow!)
        m_v20, e_v20 = math.frexp(vol_20d)
        m_f5, e_f5 = math.frexp(cfg.vol_5d_floor)
        use_floor_20d = (vol_20d == 0.0) or ((e_v20, m_v20) < (e_f5 + 1, m_f5))

        def _safe_public_ratio(num: float, den: float, label: str) -> float:
            if num == 0.0:
                return 0.0
            val = num / den
            if not math.isfinite(val):
                raise OverflowError(f"{label} overflows finite IEEE FP64 range: {num} / {den}")
            return float(val)

        def _asinh_ratio_sfrac(num: float, den: float, *, half_scale: bool = False) -> _ScaledFrac:
            if num == 0.0:
                return (Fraction(0), 0)
            q_sf = _sfrac_div(_sfrac_from_float(num), _sfrac_from_float(den))
            if half_scale:
                q_sf = (q_sf[0], q_sf[1] - 1)
            q_m, q_e = q_sf
            if q_e < -60:
                # |q| < 2^-59 => |asinh(q) - q| / |q| < 2^-120: preserve exact rational ratio!
                return q_sf
            if q_e > 1000:
                # |q| >= 2^1000 => asinh(q) == copysign(ln(2) + ln(|q_m|) + q_e * ln(2), num)
                return _sfrac_from_float(
                    math.copysign(math.log(2.0) + math.log(abs(float(q_m))) + q_e * _LN2, num)
                )
            q_f = _sfrac_to_fp64(q_sf, "asinh_ratio")
            return _sfrac_from_float(math.asinh(q_f))

        runup_z = _safe_public_ratio(p_run, sigma_5d, "runup_zscore")

        # Strictly pre-event expected scalar baseline (ZERO event peek, skip zero-coef products!):
        # Expand (1 - wf)*cons + wf*trailing_tone + mkt_terms over the exact common denominator
        # (W + shrinkage) with zero lossy intermediate reduction, preserving both cancellation
        # across arbitrary half-life gaps and tiny subnormal ratios before weight scaling!
        def _market_term_sfrac(coef: float, feat_sf: _ScaledFrac) -> _ScaledFrac:
            if coef == 0.0 or feat_sf[0] == 0:
                return (Fraction(0), 0)
            return _sfrac_mul(_sfrac_from_float(coef), feat_sf)

        run_feat_sf = (
            (Fraction(0), 0)
            if cfg.runup_prior_weight == 0.0
            else _asinh_ratio_sfrac(p_run, sigma_5d)
        )
        sec_feat_sf = (
            (Fraction(0), 0)
            if cfg.sector_runup_weight == 0.0
            else _asinh_ratio_sfrac(s_run, sigma_5d)
        )
        mom_feat_sf = (
            (Fraction(0), 0)
            if cfg.momentum_20d_weight == 0.0
            else (
                _asinh_ratio_sfrac(mom20, cfg.vol_5d_floor, half_scale=True)
                if use_floor_20d
                else _asinh_ratio_sfrac(mom20, vol_20d)
            )
        )
        skew_feat_sf = (
            (Fraction(0), 0)
            if (cfg.skew_prior_weight == 0.0 or eff_skew == 0.0)
            else _sfrac_from_float(math.tanh(eff_skew))
        )
        mkt_terms = [
            t
            for t in (
                _market_term_sfrac(cfg.runup_prior_weight, run_feat_sf),
                _market_term_sfrac(cfg.sector_runup_weight, sec_feat_sf),
                _market_term_sfrac(cfg.momentum_20d_weight, mom_feat_sf),
                _market_term_sfrac(cfg.skew_prior_weight, skew_feat_sf),
            )
            if t[0] != 0
        ]
        if eligible_hist:
            shrink_sf = _sfrac_from_float(cfg.prior_shrinkage)
            cons_f = Fraction(cons)
            hw_f = Fraction(cfg.hist_tone_weight)
            one_minus_hw_cons_f = (Fraction(1) - hw_f) * cons_f
            sig_num_terms: list[_ScaledFrac] = []
            if cons != 0.0:
                sig_num_terms.append(_sfrac_mul(shrink_sf, _sfrac_from_fraction(cons_f)))
            for mt in mkt_terms:
                sig_num_terms.append(_sfrac_mul(shrink_sf, mt))
            for i in range(len(w_sfs)):
                w_i = w_sfs[i]
                h_comb_f = one_minus_hw_cons_f + hw_f * Fraction(float(sig_vec[i]))
                if h_comb_f != 0:
                    sig_num_terms.append(_sfrac_mul(w_i, _sfrac_from_fraction(h_comb_f)))
                for mt in mkt_terms:
                    sig_num_terms.append(_sfrac_mul(w_i, mt))
            expected_signal = _sfrac_ratio_to_fp64(
                sig_num_terms, [*w_sfs, shrink_sf], "expected_signal"
            )
        else:
            expected_signal = _sfrac_terms_to_fp64(
                [_sfrac_from_float(cons), *mkt_terms], "expected_signal"
            )

        return ExpectedPriorBaseline(
            expected_embedding=expected_emb,
            expected_signal=float(expected_signal),
            prior_strength=float(prior_strength),
            trailing_tone_ewma=float(trailing_tone),
            trailing_signal_std=float(trailing_std),
            macro_consensus=float(cons),
            price_runup_5d_1d=float(p_run),
            sector_runup_5d_1d=float(s_run),
            runup_zscore=float(runup_z),
            implied_vol=float(iv) if (options_usable and iv is not None) else None,
            realized_vol_20d=None if rv is None else float(rv),
            vol_skew=float(eff_skew),
            momentum_20d=float(mom20),
            options_presence=(
                opt_pres if (has_obs and pub_ts >= OPTIONS_ERA_START_TS_NS) else EraTag.ERA_ABSENT
            ),
            n_prior_events_used=len(eligible_hist),
            has_pre_event_market_obs=has_obs,
        )

    def decompose_event(
        self,
        event: NarrativeEventRecord,
        *,
        decision_ts_ns: int,
        history_events: Sequence[NarrativeEventRecord] = (),
        pre_event_market_obs: Sequence[PreEventMarketObservation] = (),
        data_mode: DataMode | Enum | str | None = None,
    ) -> SurpriseDecompositionResult:
        """Decompose a single validated causal event into ``expected_prior`` and surprise."""
        mode = self.config.data_mode if data_mode is None else resolve_data_mode(data_mode)
        dec = self._validate_target_event(event, decision_ts_ns, data_mode=mode)
        self._validate_mode_a_records(history_events, pre_event_market_obs, data_mode=mode)

        prior = self._compute_expected_prior(event, history_events, pre_event_market_obs)
        proj, residual, novelty, cosine = _dgks_orthogonal_decomposition_fp64(
            event.event_embedding, prior.expected_embedding
        )
        proj = _freeze_ndarray_immutable(proj)
        residual = _freeze_ndarray_immutable(residual)

        cfg = self.config
        raw_surprise = float(event.actual_signal - prior.expected_signal)
        if not math.isfinite(raw_surprise):
            raise OverflowError(
                f"raw_surprise overflows finite IEEE FP64 range: "
                f"{event.actual_signal} - {prior.expected_signal}"
            )
        surprise_scale = float(max(prior.trailing_signal_std, cfg.surprise_scale_floor))
        std_surprise = 0.0 if raw_surprise == 0.0 else float(raw_surprise / surprise_scale)
        if not math.isfinite(std_surprise):
            raise OverflowError(
                f"standardized_surprise overflows finite IEEE FP64 range: "
                f"{raw_surprise} / {surprise_scale}"
            )

        # Priced-in exhaustion score in [0.0, 1.0] (IEEE FP64 tanh saturates at 1.0 for x >= 19.1):
        # Preserve exponents in _ScaledFrac through intermediate products so tiny*tiny*huge never
        # underflows prematurely and zero-coefficient terms never evaluate 0.0 * inf = NaN!
        dir_sign = math.tanh(event.actual_signal)
        if (dir_sign > 0.0 and prior.runup_zscore > 0.0) or (
            dir_sign < 0.0 and prior.runup_zscore < 0.0
        ):
            p_runup_sf = _sfrac_mul(
                _sfrac_from_float(abs(dir_sign)),
                _sfrac_from_float(abs(prior.runup_zscore)),
            )
        else:
            p_runup_sf = (Fraction(0), 0)
        p_repeat_sf = (
            (Fraction(0), 0)
            if (prior.prior_strength == 0.0 or cosine <= 0.0)
            else _sfrac_mul(_sfrac_from_float(prior.prior_strength), _sfrac_from_float(cosine))
        )
        if prior.implied_vol is None or prior.options_presence != EraTag.FRESH:
            iv_prem_sf: _ScaledFrac = (Fraction(0), 0)
            skew_pos_sf: _ScaledFrac = (Fraction(0), 0)
        else:
            if prior.realized_vol_20d is None:
                iv_prem_sf = (Fraction(0), 0)
            else:
                rv_floor = max(prior.realized_vol_20d, cfg.vol_floor_annual)
                diff_vol_f = Fraction(prior.implied_vol) - Fraction(prior.realized_vol_20d)
                if diff_vol_f <= 0:
                    iv_prem_sf = (Fraction(0), 0)
                elif diff_vol_f >= 2 * Fraction(rv_floor):
                    iv_prem_sf = (Fraction(1), 1)
                else:
                    iv_prem_sf = _sfrac_div(
                        _sfrac_from_fraction(diff_vol_f), _sfrac_from_float(rv_floor)
                    )
            if (dir_sign > 0.0 and prior.vol_skew > 0.0) or (
                dir_sign < 0.0 and prior.vol_skew < 0.0
            ):
                skew_pos_sf = _sfrac_mul(
                    _sfrac_from_float(abs(dir_sign)),
                    _sfrac_from_float(abs(math.tanh(prior.vol_skew))),
                )
            else:
                skew_pos_sf = (Fraction(0), 0)
        exh_terms: list[_ScaledFrac] = []
        if cfg.exhaustion_runup_coef != 0.0 and p_runup_sf[0] != 0:
            exh_terms.append(_sfrac_mul(_sfrac_from_float(cfg.exhaustion_runup_coef), p_runup_sf))
        if cfg.exhaustion_repeat_coef != 0.0 and p_repeat_sf[0] != 0:
            exh_terms.append(_sfrac_mul(_sfrac_from_float(cfg.exhaustion_repeat_coef), p_repeat_sf))
        if cfg.exhaustion_vol_coef != 0.0:
            vol_coef_sf = _sfrac_from_float(cfg.exhaustion_vol_coef)
            if skew_pos_sf[0] != 0:
                exh_terms.append(_sfrac_mul(vol_coef_sf, skew_pos_sf))
            if iv_prem_sf[0] != 0:
                exh_terms.append(_sfrac_mul(vol_coef_sf, (iv_prem_sf[0], iv_prem_sf[1] - 2)))
        exh_arg = _sfrac_terms_to_fp64(exh_terms, "exh_arg", allow_inf=True) if exh_terms else 0.0
        if not math.isfinite(exh_arg):
            exhaustion = 1.0 if exh_arg > 0.0 else 0.0
        else:
            exhaustion = math.tanh(exh_arg)

        # Effective surprise: damps already-priced-in positive shocks and amplifies
        # sell-the-news exhaustion when pre-event run-up exceeds threshold.
        # Keep std_surprise and -std_surprise * exhaustion un-rounded in _ScaledFrac so
        # cancellation against stn_term never loses -std_surprise * exhaustion when exh < 2^-53!
        if std_surprise > 0.0:
            if exhaustion >= 1.0:
                eff_terms: list[_ScaledFrac] = []
            elif exhaustion == 0.0:
                eff_terms = [_sfrac_from_float(std_surprise)]
            else:
                eff_terms = [
                    _sfrac_from_float(std_surprise),
                    _sfrac_mul(_sfrac_from_float(-std_surprise), _sfrac_from_float(exhaustion)),
                ]
        else:
            eff_terms = [] if std_surprise == 0.0 else [_sfrac_from_float(std_surprise)]
        thresh_sf = _sfrac_from_float(cfg.sell_the_news_runup_z_thresh)
        excess_terms = [p_runup_sf, (-thresh_sf[0], thresh_sf[1])]
        if (
            cfg.sell_the_news_penalty != 0.0
            and exhaustion != 0.0
            and dir_sign != 0.0
            and p_runup_sf[0] != 0
            and _sfrac_terms_sign(excess_terms) > 0
        ):
            stn_coef_sf = _sfrac_mul(
                _sfrac_mul(
                    _sfrac_from_float(cfg.sell_the_news_penalty),
                    _sfrac_from_float(dir_sign),
                ),
                _sfrac_from_float(exhaustion),
            )
            neg_stn_coef = (-stn_coef_sf[0], stn_coef_sf[1])
            eff_terms.append(_sfrac_mul(neg_stn_coef, p_runup_sf))
            if thresh_sf[0] != 0:
                eff_terms.append(_sfrac_mul(stn_coef_sf, thresh_sf))
        effective = _sfrac_terms_to_fp64(
            eff_terms,
            "SurpriseDecompositionResult.effective_surprise",
        )
        for s_name, s_val in (
            ("raw_surprise", raw_surprise),
            ("surprise_scale", surprise_scale),
            ("standardized_surprise", std_surprise),
            ("priced_in_exhaustion", exhaustion),
            ("effective_surprise", effective),
            ("embedding_novelty_ratio", novelty),
            ("cosine_alignment_with_prior", cosine),
        ):
            if not math.isfinite(s_val):
                raise OverflowError(
                    f"SurpriseDecompositionResult.{s_name} is non-finite ({s_val!r})"
                )

        if event.instrument_type is None:
            raise ValueError("event.instrument_type must not be None")
        return SurpriseDecompositionResult(
            event_id=event.event_id,
            asset_uid=event.asset_uid,
            market_id=event.market_id,
            instrument_type=event.instrument_type,
            scope=event.scope,
            pub_ts_ns=event.pub_ts_ns,
            arrival_ts_ns=event.arrival_ts_ns,
            decision_ts_ns=dec,
            expected_prior=prior,
            projected_embedding=proj,
            narrative_surprise_embedding=residual,
            embedding_novelty_ratio=novelty,
            cosine_alignment_with_prior=cosine,
            actual_signal=event.actual_signal,
            raw_surprise=raw_surprise,
            surprise_scale=surprise_scale,
            standardized_surprise=std_surprise,
            priced_in_exhaustion=float(exhaustion),
            effective_surprise=effective,
        )

    def decompose_stream(
        self,
        events: Sequence[NarrativeEventRecord],
        *,
        decision_ts_ns: int,
        pre_event_market_obs: Sequence[PreEventMarketObservation] = (),
        data_mode: DataMode | Enum | str | None = None,
        reject_post_decision: bool = False,
        reject_quarantined: bool = False,
    ) -> list[SurpriseDecompositionResult]:
        """Decompose a multi-event stream causally up to ``decision_ts_ns``.

        Quarantined events (``EventScope.QUARANTINED_AMBIGUOUS``) are routed out (or rejected
        when ``reject_quarantined=True``) and NEVER admitted into any event's prior history.
        """
        mode = self.config.data_mode if data_mode is None else resolve_data_mode(data_mode)
        dec = assert_utc_ns_int64(decision_ts_ns, "decision_ts_ns", data_mode=mode)
        self._validate_mode_a_records(events, pre_event_market_obs, data_mode=mode)

        admitted: list[NarrativeEventRecord] = []
        for ev in events:
            if ev.arrival_ts_ns < ev.pub_ts_ns:
                raise CausalClockViolationError(
                    f"Event {ev.event_id!r} violates arrival_ts_ns < pub_ts_ns"
                )
            if ev.scope == EventScope.QUARANTINED_AMBIGUOUS:
                if reject_quarantined:
                    raise QuarantinedEventError(
                        f"Quarantined event {ev.event_id!r} rejected in stream"
                    )
                continue
            is_future = (
                ev.pub_ts_ns > dec
                or ev.arrival_ts_ns > dec
                or (
                    ev.precision == TimestampPrecision.DATE_ONLY_SHIFTED_T_PLUS_1
                    and ev.effective_visible_ts_ns >= dec
                )
            )
            if is_future:
                if reject_post_decision:
                    raise CausalClockViolationError(
                        f"Post-decision event {ev.event_id!r} rejected at decision_ts_ns={dec}"
                    )
                continue
            admitted.append(ev)

        admitted.sort(key=lambda r: (r.arrival_ts_ns, r.pub_ts_ns, r.event_id))
        results: list[SurpriseDecompositionResult] = []
        for idx, ev in enumerate(admitted):
            prior_slice = admitted[:idx]
            results.append(
                self.decompose_event(
                    ev,
                    decision_ts_ns=dec,
                    history_events=prior_slice,
                    pre_event_market_obs=pre_event_market_obs,
                    data_mode=mode,
                )
            )
        return results


# ---------------------------------------------------------------------------
# Post-Arrival 1m/5m/15m Microstructure Confirmation Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MicrostructureConfirmationSummary:
    """Strictly causal FP64 summary of post-arrival ``1m/5m/15m`` microstructure bars."""

    n_bars_used: int
    n_bars_1m: int
    n_bars_5m: int
    n_bars_15m: int
    mean_ofi: float
    total_jv: float
    max_spread_expansion: float
    confirmation_score: float


def _dedup_and_order_causal_micro_bars(
    bars: Sequence[PostArrivalMicroBar],
    *,
    uid: int,
    mkt: MarketId,
    arr: int,
    dec: int,
) -> list[PostArrivalMicroBar]:
    """Filter strictly causal bars, reject conflicting equal-key bars, deduplicate identically."""
    by_key: dict[tuple[int, int, int, int], PostArrivalMicroBar] = {}
    for b in bars:
        if b.asset_uid == uid and b.market_id == mkt and arr <= b.bar_avail_ts_ns <= dec:
            bkey = (b.asset_uid, int(b.market_id), b.bar_avail_ts_ns, b.horizon_minutes)
            prev = by_key.get(bkey)
            if prev is not None and prev != b:
                raise ValueError(
                    "Conflicting PostArrivalMicroBar records at identical key "
                    f"(asset_uid={uid}, market_id={mkt.name}, "
                    f"bar_avail_ts_ns={b.bar_avail_ts_ns}, horizon_minutes={b.horizon_minutes})"
                )
            by_key[bkey] = b
    return [by_key[k] for k in sorted(by_key, key=lambda t: (t[2], t[3]))]


def summarize_microstructure_confirmation(
    bars: Sequence[PostArrivalMicroBar],
    *,
    asset_uid: int,
    market_id: MarketId,
    arrival_ts_ns: int,
    decision_ts_ns: int,
    data_mode: DataMode | Enum | str = DataMode.MODE_A_PRE2024,
) -> MicrostructureConfirmationSummary:
    """Summarize strictly causal post-arrival ``1m/5m/15m`` bars in ``[arrival, decision]``."""
    mode = resolve_data_mode(data_mode)
    uid = _validate_asset_uid(asset_uid)
    mkt = _resolve_market_id(market_id)
    arr = assert_utc_ns_int64(arrival_ts_ns, "arrival_ts_ns", data_mode=mode)
    dec = assert_utc_ns_int64(decision_ts_ns, "decision_ts_ns", data_mode=mode)
    if arr > dec:
        raise CausalClockViolationError(
            f"arrival_ts_ns ({arr}) > decision_ts_ns ({dec}) in microstructure summary"
        )
    if mode == DataMode.MODE_A_PRE2024:
        for b in bars:
            assert_utc_ns_int64(b.bar_avail_ts_ns, "bar_avail_ts_ns", data_mode=mode)

    active = _dedup_and_order_causal_micro_bars(bars, uid=uid, mkt=mkt, arr=arr, dec=dec)
    if not active:
        return MicrostructureConfirmationSummary(
            n_bars_used=0,
            n_bars_1m=0,
            n_bars_5m=0,
            n_bars_15m=0,
            mean_ofi=0.0,
            total_jv=0.0,
            max_spread_expansion=0.0,
            confirmation_score=0.0,
        )

    sp_arr = np.asarray([b.spread_expansion for b in active], dtype=np.float64)
    mean_ofi = _exact_fraction_to_fp64(
        sum(Fraction(b.ofi) for b in active) / len(active),
        "MicrostructureConfirmationSummary.mean_ofi",
    )
    total_jv = _exact_fraction_to_fp64(
        sum(Fraction(b.jv) for b in active),
        "MicrostructureConfirmationSummary.total_jv",
    )
    max_sp = float(np.max(sp_arr))
    if not (math.isfinite(mean_ofi) and math.isfinite(total_jv) and math.isfinite(max_sp)):
        raise OverflowError("MicrostructureConfirmationSummary aggregate overflowed IEEE FP64")
    # Signed confirmation magnitude weighted by jump & liquidity expansion
    conf = (
        0.0
        if mean_ofi == 0.0
        else float(mean_ofi * (1.0 + math.log1p(total_jv) + 0.5 * max(0.0, max_sp)))
    )
    if not math.isfinite(conf):
        raise OverflowError(
            f"MicrostructureConfirmationSummary.confirmation_score overflowed: {conf!r}"
        )
    return MicrostructureConfirmationSummary(
        n_bars_used=len(active),
        n_bars_1m=sum(1 for b in active if b.horizon_minutes == 1),
        n_bars_5m=sum(1 for b in active if b.horizon_minutes == 5),
        n_bars_15m=sum(1 for b in active if b.horizon_minutes == 15),
        mean_ofi=mean_ofi,
        total_jv=total_jv,
        max_spread_expansion=max_sp,
        confirmation_score=conf,
    )


def pack_post_arrival_micro_bars(
    bars: Sequence[PostArrivalMicroBar],
    *,
    asset_uid: int,
    market_id: MarketId,
    arrival_ts_ns: int,
    decision_ts_ns: int,
    max_bars: int = 16,
    data_mode: DataMode | Enum | str = DataMode.MODE_A_PRE2024,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Pack ``PostArrivalMicroBar`` records into canonical padded PyTorch tensors.

    Returns ``(micro_features [1, M, 5], bar_avail_ts_ns [1, M], bar_horizon_idx [1, M],
    bar_mask [1, M])`` sorted deterministically by ``(bar_avail_ts_ns ASC, horizon_minutes ASC)``.
    """
    if isinstance(max_bars, bool) or not isinstance(max_bars, int) or max_bars < 1:
        raise ValueError(f"max_bars must be int >= 1, got {max_bars!r}")
    mode = resolve_data_mode(data_mode)
    uid = _validate_asset_uid(asset_uid)
    mkt = _resolve_market_id(market_id)
    arr = assert_utc_ns_int64(arrival_ts_ns, "arrival_ts_ns", data_mode=mode)
    dec = assert_utc_ns_int64(decision_ts_ns, "decision_ts_ns", data_mode=mode)
    if arr > dec:
        raise CausalClockViolationError(f"arrival_ts_ns ({arr}) > decision_ts_ns ({dec})")
    if mode == DataMode.MODE_A_PRE2024:
        for b in bars:
            assert_utc_ns_int64(b.bar_avail_ts_ns, "bar_avail_ts_ns", data_mode=mode)

    eligible = _dedup_and_order_causal_micro_bars(bars, uid=uid, mkt=mkt, arr=arr, dec=dec)
    chosen = eligible[-max_bars:]

    feats = torch.zeros((1, max_bars, 5), dtype=torch.float32)
    ts_out = torch.full((1, max_bars), arr, dtype=torch.int64)
    h_idx = torch.zeros((1, max_bars), dtype=torch.int64)
    mask = torch.zeros((1, max_bars), dtype=torch.bool)
    for idx, b in enumerate(chosen):
        row = torch.tensor(b.to_feature_tuple(), dtype=torch.float32)
        if not bool(torch.isfinite(row).all().item()):
            raise OverflowError(
                "PostArrivalMicroBar feature overflows finite float32 range during packing "
                f"(asset_uid={uid}, bar_avail_ts_ns={b.bar_avail_ts_ns}, "
                f"horizon_minutes={b.horizon_minutes})"
            )
        feats[0, idx] = row
        ts_out[0, idx] = int(b.bar_avail_ts_ns)
        h_idx[0, idx] = _HORIZON_MIN_TO_IDX[b.horizon_minutes]
        mask[0, idx] = True
    return feats, ts_out, h_idx, mask


# ---------------------------------------------------------------------------
# PyTorch Gated Cross-Attention Fusion Module
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NarrativeMicrostructureFuserConfig:
    """Configuration for ``CausalNarrativeMicrostructureFuser``."""

    d_model: int = 64
    surprise_dim: int = 16
    scalar_dim: int = 4
    micro_dim: int = 5
    n_heads: int = 4
    softcap: float = 30.0
    data_mode: DataMode = DataMode.MODE_A_PRE2024
    enabled: bool = True
    init_seed: int | None = 15031

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise TypeError(
                f"NarrativeMicrostructureFuserConfig.enabled must be strict bool, "
                f"got {type(self.enabled).__name__}"
            )
        mode = resolve_data_mode(self.data_mode)
        object.__setattr__(self, "data_mode", mode)
        for name in ("d_model", "surprise_dim", "scalar_dim", "micro_dim", "n_heads"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{name} must be positive int, got {val!r}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.micro_dim < 3:
            raise ValueError(
                f"micro_dim must be >= 3 (OFI, JV, spread_expansion), got {self.micro_dim}"
            )
        cap = assert_finite_fp64(self.softcap, "softcap")
        if cap <= 0.0:
            raise ValueError(f"softcap must be > 0.0, got {cap}")
        if self.init_seed is not None and (
            isinstance(self.init_seed, bool) or not isinstance(self.init_seed, int)
        ):
            raise TypeError("init_seed must be int or None")


@dataclass(frozen=True)
class NarrativeMicrostructureFusionDiagnostics:
    """Diagnostic audit trace from ``CausalNarrativeMicrostructureFuser`` (caller bar order)."""

    enabled: bool
    causal_bar_mask: Tensor | None  # (..., M) bool, caller input bar order
    attention_weights_fp64: Tensor | None  # (..., H, M) float64, aligned with causal_bar_mask!
    micro_gate_mean: float
    n_active_bars_total: int
    bar_canon_order: Tensor | None = None  # (..., M) int64 canonical sort permutation


class CausalNarrativeMicrostructureFuser(nn.Module):
    """PyTorch Gated Cross-Attention Fuser for Narrative Surprise + Post-Arrival Microstructure.

    Strict guarantees:
    - ``enabled=False``: immediate zero-cost bypass returning ``hidden`` unmodified
      (literal ``0.000e+00`` diff, zero RNG consumption, zero buffer mutation).
    - Isolated initialization RNG via ``torch.random.fork_rng`` so construction never alters
      the caller's global CPU or accelerator RNG state.
    - Single-Zero ``w_out = 0`` initialization: ``0.000e+00`` initial residual perturbation,
      live non-zero ``dL/dW_out`` at step 0, and active gradients across all internal layers
      from step 1 onward (zero FM-5 double-zero deadlock).
    - Strict dual event clock (``pub_ts_ns <= arrival_ts_ns <= decision_ts_ns``), strict
      post-arrival microstructure window (``arrival_ts_ns <= bar_avail_ts_ns <= decision_ts_ns``),
      and hard ``MODE_A_PRE2024`` (``< 2024-01-01T00:00:00Z``) seal.
    - FP64-accumulated softcap + online-safe softmax + zero-masking BEFORE linear projection
      guaranteeing exact ``0.000e+00`` future-bar mutation invariance.
    """

    def __init__(self, config: NarrativeMicrostructureFuserConfig) -> None:
        super().__init__()
        self.config = config
        self.d_model = int(config.d_model)
        self.surprise_dim = int(config.surprise_dim)
        self.scalar_dim = int(config.scalar_dim)
        self.micro_dim = int(config.micro_dim)
        self.n_heads = int(config.n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.softcap = float(config.softcap)
        self.data_mode = config.data_mode
        self.enabled = bool(config.enabled)

        fork_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=fork_devices):
            if config.init_seed is not None:
                torch.default_generator.manual_seed(int(config.init_seed))
            self._build_layers()
            self._reset_parameters()

    def _build_layers(self) -> None:
        d = self.d_model
        self.h_norm_weight = nn.Parameter(torch.ones(d, dtype=torch.float32))
        self.narr_norm_weight = nn.Parameter(torch.ones(d, dtype=torch.float32))
        self.fuse_norm_weight = nn.Parameter(torch.ones(d, dtype=torch.float32))

        self.narr_proj = nn.Linear(
            d + self.surprise_dim + self.scalar_dim, d, bias=True, dtype=torch.float32
        )
        # Microstructure bar encoder: [micro_dim + 1 (causal log1p latency minutes)] -> d
        self.micro_proj = nn.Linear(self.micro_dim + 1, d, bias=True, dtype=torch.float32)
        self.horizon_embed = nn.Embedding(3, d, dtype=torch.float32)

        self.w_q = nn.Linear(d, d, bias=False, dtype=torch.float32)
        self.w_k = nn.Linear(d, d, bias=False, dtype=torch.float32)
        self.w_v = nn.Linear(d, d, bias=False, dtype=torch.float32)

        self.micro_gate = nn.Linear(2 * d, d, bias=True, dtype=torch.float32)
        self.out_gate = nn.Linear(2 * d, d, bias=True, dtype=torch.float32)

        # Single-Zero residual output projection (exact 0.0 init; all other layers non-zero!)
        self.w_out = nn.Linear(d, d, bias=False, dtype=torch.float32)

    def _reset_parameters(self) -> None:
        with torch.no_grad():
            for lin in (
                self.narr_proj,
                self.micro_proj,
                self.w_q,
                self.w_k,
                self.w_v,
                self.micro_gate,
                self.out_gate,
            ):
                nn.init.xavier_uniform_(lin.weight)
                if lin.bias is not None:
                    nn.init.zeros_(lin.bias)
            nn.init.normal_(self.horizon_embed.weight, mean=0.0, std=0.02)
            # Single-Zero W_out = 0
            nn.init.zeros_(self.w_out.weight)

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def reset_single_zero(self) -> None:
        """Reset ONLY the final residual projection ``w_out`` to exact ``0.0``."""
        with torch.no_grad():
            nn.init.zeros_(self.w_out.weight)

    def forward(
        self,
        hidden: Tensor,
        surprise_emb: Tensor,
        surprise_scalars: Tensor,
        micro_bars: Tensor,
        bar_avail_ts_ns: Tensor,
        *,
        pub_ts_ns: Tensor,
        arrival_ts_ns: Tensor,
        decision_ts_ns: Tensor,
        bar_horizon_idx: Tensor | None = None,
        event_valid: Tensor | None = None,
        bar_mask: Tensor | None = None,
        enabled: bool | None = None,
        data_mode: DataMode | Enum | str | None = None,
        return_diagnostics: bool = False,
    ) -> Tensor | tuple[Tensor, NarrativeMicrostructureFusionDiagnostics]:
        """Fuse narrative surprise with strictly causal post-arrival ``1m/5m/15m`` bars."""
        if enabled is not None and type(enabled) is not bool:
            raise TypeError(f"enabled must be strict bool or None, got {type(enabled).__name__}")
        if type(return_diagnostics) is not bool:
            raise TypeError(
                f"return_diagnostics must be strict bool, got {type(return_diagnostics).__name__}"
            )
        assert_strict_ieee_fp32_runtime_policy(device=hidden.device)
        is_enabled = self.enabled if enabled is None else enabled
        if not is_enabled:
            if return_diagnostics:
                return hidden, NarrativeMicrostructureFusionDiagnostics(
                    enabled=False,
                    causal_bar_mask=None,
                    attention_weights_fp64=None,
                    micro_gate_mean=0.0,
                    n_active_bars_total=0,
                )
            return hidden

        mode = self.data_mode if data_mode is None else resolve_data_mode(data_mode)
        _assert_ieee_float_tensor(hidden, "hidden")
        _assert_ieee_float_tensor(surprise_emb, "surprise_emb")
        _assert_ieee_float_tensor(surprise_scalars, "surprise_scalars")
        _assert_ieee_float_tensor(micro_bars, "micro_bars")

        if hidden.ndim < 2 or hidden.shape[-1] != self.d_model:
            raise ValueError(
                f"hidden must have shape (..., {self.d_model}) with ndim >= 2, "
                f"got {tuple(hidden.shape)}"
            )
        lead_shape = hidden.shape[:-1]
        if surprise_emb.shape != (*lead_shape, self.surprise_dim):
            raise ValueError(
                f"surprise_emb shape {tuple(surprise_emb.shape)} != "
                f"{(*lead_shape, self.surprise_dim)}"
            )
        if surprise_scalars.shape != (*lead_shape, self.scalar_dim):
            raise ValueError(
                f"surprise_scalars shape {tuple(surprise_scalars.shape)} != "
                f"{(*lead_shape, self.scalar_dim)}"
            )
        if micro_bars.ndim != len(lead_shape) + 2 or micro_bars.shape[:-2] != lead_shape:
            raise ValueError(
                f"micro_bars shape {tuple(micro_bars.shape)} incompatible with lead {lead_shape}"
            )
        if micro_bars.shape[-1] != self.micro_dim:
            raise ValueError(
                f"micro_bars last dim {micro_bars.shape[-1]} != micro_dim ({self.micro_dim})"
            )
        m_bars = int(micro_bars.shape[-2])
        if bar_avail_ts_ns.shape != (*lead_shape, m_bars):
            raise ValueError(
                f"bar_avail_ts_ns shape {tuple(bar_avail_ts_ns.shape)} != {(*lead_shape, m_bars)}"
            )

        dev = hidden.device
        orig_dtype = hidden.dtype
        n_flat = int(math.prod(lead_shape))

        ev_v = (
            torch.ones(lead_shape, dtype=torch.bool, device=dev)
            if event_valid is None
            else event_valid.to(device=dev, dtype=torch.bool)
        )
        if ev_v.shape != lead_shape:
            raise ValueError(f"event_valid shape {tuple(ev_v.shape)} != {lead_shape}")

        # Validate timestamps & Mode A seal fail-closed
        pub_t = _assert_int64_ts_tensor(
            pub_ts_ns.to(device=dev), "pub_ts_ns", data_mode=mode, active_mask=ev_v
        )
        arr_t = _assert_int64_ts_tensor(
            arrival_ts_ns.to(device=dev), "arrival_ts_ns", data_mode=mode, active_mask=ev_v
        )
        dec_t = _assert_int64_ts_tensor(
            decision_ts_ns.to(device=dev), "decision_ts_ns", data_mode=mode, active_mask=ev_v
        )
        if pub_t.shape != lead_shape or arr_t.shape != lead_shape or dec_t.shape != lead_shape:
            raise ValueError(
                f"Event timestamps must match lead_shape={lead_shape}, got "
                f"pub={tuple(pub_t.shape)}, arr={tuple(arr_t.shape)}, dec={tuple(dec_t.shape)}"
            )

        bar_mask_in = (
            torch.ones((*lead_shape, m_bars), dtype=torch.bool, device=dev)
            if bar_mask is None
            else bar_mask.to(device=dev, dtype=torch.bool)
        )
        if bar_mask_in.shape != (*lead_shape, m_bars):
            raise ValueError(
                f"bar_mask shape {tuple(bar_mask_in.shape)} != {(*lead_shape, m_bars)}"
            )
        bar_ts_t = _assert_int64_ts_tensor(
            bar_avail_ts_ns.to(device=dev),
            "bar_avail_ts_ns",
            data_mode=mode,
            active_mask=bar_mask_in,
        )

        # Dual event clock check on all active events: pub <= arrival <= decision
        if bool(ev_v.any().item()):
            if bool(((arr_t < pub_t) & ev_v).any().item()):
                raise CausalClockViolationError(
                    "Dual-clock violation: arrival_ts_ns < pub_ts_ns on active event"
                )
            if bool(((pub_t > dec_t) & ev_v).any().item()):
                raise CausalClockViolationError(
                    "Dual-clock violation: pub_ts_ns > decision_ts_ns on active event"
                )
            if bool(((arr_t > dec_t) & ev_v).any().item()):
                raise CausalClockViolationError(
                    "Dual-clock violation: arrival_ts_ns > decision_ts_ns on active event"
                )

        # Finiteness validation on active inputs
        if not bool(torch.isfinite(hidden).all().item()):
            raise ValueError("hidden contains non-finite (NaN/Inf) entries")
        if bool(ev_v.any().item()):
            if not bool(torch.isfinite(surprise_emb[ev_v]).all().item()):
                raise ValueError("surprise_emb contains non-finite entries on active events")
            if not bool(torch.isfinite(surprise_scalars[ev_v]).all().item()):
                raise ValueError("surprise_scalars contains non-finite entries on active events")

        # Strict post-arrival causal window: arrival_ts_ns <= bar_avail_ts_ns <= decision_ts_ns
        causal_bar_valid = (
            bar_mask_in
            & ev_v.unsqueeze(-1)
            & (bar_ts_t >= arr_t.unsqueeze(-1))
            & (bar_ts_t <= dec_t.unsqueeze(-1))
        )
        if bool(causal_bar_valid.any().item()):
            if not bool(torch.isfinite(micro_bars[causal_bar_valid]).all().item()):
                raise ValueError("micro_bars contains non-finite entries on active causal bars")

        # Flatten leading dimensions to (N_flat, ...) and match parameter dtype (FP32 or FP64
        # when module.double() is active for torch.autograd.gradcheck!), validating
        # representability AT param_dtype (catches e.g. FP64 1e300 overflowing FP32 -> Inf!).
        param_dtype = self.w_out.weight.dtype
        h_f = hidden.reshape(n_flat, self.d_model)
        s_emb_f = surprise_emb.reshape(n_flat, self.surprise_dim).to(dtype=param_dtype)
        s_sca_f = surprise_scalars.reshape(n_flat, self.scalar_dim).to(dtype=param_dtype)
        m_bars_f = micro_bars.reshape(n_flat, m_bars, self.micro_dim).to(dtype=param_dtype)
        b_ts_f = bar_ts_t.reshape(n_flat, m_bars)
        a_ts_f = arr_t.reshape(n_flat)
        ev_f = ev_v.reshape(n_flat)
        cbv_f = causal_bar_valid.reshape(n_flat, m_bars)

        if bool(ev_f.any().item()):
            if not bool(torch.isfinite(s_emb_f[ev_f]).all().item()):
                raise ValueError(
                    f"surprise_emb overflows finite range of projection dtype {param_dtype}"
                )
            if not bool(torch.isfinite(s_sca_f[ev_f]).all().item()):
                raise ValueError(
                    f"surprise_scalars overflows finite range of projection dtype {param_dtype}"
                )
        if bool(cbv_f.any().item()):
            if not bool(torch.isfinite(m_bars_f[cbv_f]).all().item()):
                raise ValueError(
                    f"micro_bars overflows finite range of projection dtype {param_dtype}"
                )

        # Zero inactive events & non-causal bars BEFORE any linear projection (0.000e+00 leak!)
        s_emb_clean = torch.where(ev_f.unsqueeze(-1), s_emb_f, torch.zeros_like(s_emb_f))
        s_sca_clean = torch.where(ev_f.unsqueeze(-1), s_sca_f, torch.zeros_like(s_sca_f))
        m_bars_clean = torch.where(cbv_f.unsqueeze(-1), m_bars_f, torch.zeros_like(m_bars_f))

        # Overflow-free causal post-arrival latency feature log1p(min((bar - arr) / 60s, 1440)):
        # Uses upper-side subtraction (b - max_dt_ns) so full signed int64 spans (1926 -> INT64_MAX)
        # saturate cleanly at 1440.0 minutes without int64 wraparound!
        max_dt_ns = 1440 * NS_PER_MINUTE
        b_safe = torch.where(cbv_f, b_ts_f, torch.zeros_like(b_ts_f))
        a_exp = a_ts_f.unsqueeze(-1).expand_as(b_ts_f)
        a_safe = torch.where(cbv_f, a_exp, torch.zeros_like(b_ts_f))
        at_or_above_cap = cbv_f & (a_safe <= (b_safe - max_dt_ns))
        a_for_sub = torch.where(cbv_f & (~at_or_above_cap), a_safe, b_safe)
        dt_ns = torch.where(
            at_or_above_cap,
            torch.full_like(b_ts_f, max_dt_ns),
            torch.where(cbv_f, b_safe - a_for_sub, torch.zeros_like(b_ts_f)),
        )
        dt_min = dt_ns.to(dtype=torch.float64) / float(NS_PER_MINUTE)
        dt_feat = torch.log1p(torch.clamp(dt_min, min=0.0, max=1440.0)).to(dtype=param_dtype)
        dt_feat = torch.where(cbv_f, dt_feat, torch.zeros_like(dt_feat)).unsqueeze(-1)

        if bar_horizon_idx is not None:
            if not isinstance(bar_horizon_idx, Tensor):
                raise TypeError(
                    f"bar_horizon_idx must be a torch.Tensor, got {type(bar_horizon_idx).__name__}"
                )
            if bar_horizon_idx.dtype not in _SIGNED_INT_TORCH_DTYPES:
                raise TypeError(
                    f"bar_horizon_idx must have signed integer dtype, got {bar_horizon_idx.dtype}"
                )
            if bar_horizon_idx.shape != (*lead_shape, m_bars):
                raise ValueError(
                    f"bar_horizon_idx shape {tuple(bar_horizon_idx.shape)} != "
                    f"{(*lead_shape, m_bars)}"
                )
            h_idx_f = bar_horizon_idx.to(device=dev, dtype=torch.int64).reshape(n_flat, m_bars)
            if bool(cbv_f.any().item()):
                act_h = h_idx_f[cbv_f]
                if int(act_h.min().item()) < 0 or int(act_h.max().item()) > 2:
                    raise ValueError("bar_horizon_idx values must lie in {0 (1m), 1 (5m), 2 (15m)}")
            safe_h_idx = torch.where(cbv_f, h_idx_f, torch.zeros_like(h_idx_f))
        else:
            safe_h_idx = torch.zeros((n_flat, m_bars), dtype=torch.int64, device=dev)

        # Canonical bar ordering per row:
        # (inactive_flag ASC, bar_avail_ts_ns ASC, horizon_idx ASC, micro_features ASC)
        # without any timestamp sentinel, guaranteeing 0.000e+00 bar-permutation invariance across
        # the full signed int64 timestamp range up to INT64_MAX = (1 << 63) - 1 AND under tied
        # (bar_avail_ts_ns, horizon_idx) keys!
        bar_canon = (
            torch.arange(m_bars, dtype=torch.int64, device=dev).unsqueeze(0).expand(n_flat, m_bars)
        )
        m_det = m_bars_clean.detach()
        for feat_d in range(self.micro_dim - 1, -1, -1):
            col_d = torch.gather(m_det[:, :, feat_d], -1, bar_canon)
            bar_canon = torch.gather(bar_canon, -1, torch.argsort(col_d, dim=-1, stable=True))
        ord_h = torch.argsort(torch.gather(safe_h_idx, -1, bar_canon), dim=-1, stable=True)
        bar_canon = torch.gather(bar_canon, -1, ord_h)
        sort_ts = torch.where(cbv_f, b_ts_f, torch.zeros_like(b_ts_f))
        ord_t = torch.argsort(torch.gather(sort_ts, -1, bar_canon), dim=-1, stable=True)
        bar_canon = torch.gather(bar_canon, -1, ord_t)
        inactive_flag = (~cbv_f).to(dtype=torch.int64)
        ord_v = torch.argsort(torch.gather(inactive_flag, -1, bar_canon), dim=-1, stable=True)
        bar_canon = torch.gather(bar_canon, -1, ord_v)

        cbv_c = torch.gather(cbv_f, -1, bar_canon)
        h_idx_c = torch.gather(safe_h_idx, -1, bar_canon)
        m_in_raw = torch.cat([m_bars_clean, dt_feat], dim=-1)  # (N_flat, M, micro_dim+1)
        m_in_c = torch.gather(
            m_in_raw, 1, bar_canon.unsqueeze(-1).expand(-1, -1, self.micro_dim + 1)
        )

        # Overflow-safe FP64 RMSNorm on hidden state
        h_norm = _fp64_safe_rmsnorm(h_f, self.h_norm_weight).to(dtype=param_dtype)
        if not bool(torch.isfinite(h_norm).all().item()):
            raise ValueError(
                f"Normalized hidden state overflowed finite range of projection dtype {param_dtype}"
            )

        # Narrative surprise token — reject active projection overflow BEFORE RMSNorm (NEW-P1-B3-1!)
        narr_in = torch.cat([h_norm, s_emb_clean, s_sca_clean], dim=-1)
        narr_proj_raw = self.narr_proj(narr_in)
        if bool(ev_f.any().item()) and not bool(torch.isfinite(narr_proj_raw[ev_f]).all().item()):
            raise ValueError(
                f"Narrative projection overflowed finite range of projection dtype {param_dtype}"
            )
        narr_proj_clean = torch.where(
            ev_f.unsqueeze(-1), narr_proj_raw, torch.zeros_like(narr_proj_raw)
        )
        q_narr = _fp64_safe_rmsnorm(narr_proj_clean, self.narr_norm_weight).to(dtype=param_dtype)
        if not bool(torch.isfinite(q_narr).all().item()):
            raise ValueError(
                f"Normalized narrative token overflowed finite range of projection dtype "
                f"{param_dtype}"
            )

        # Post-arrival microstructure tokens (strictly zeroed where not causally valid)
        micro_tok_raw = self.micro_proj(m_in_c) + self.horizon_embed(h_idx_c)
        if bool(cbv_c.any().item()) and not bool(torch.isfinite(micro_tok_raw[cbv_c]).all().item()):
            raise ValueError(
                f"Microstructure projection overflowed finite range of projection dtype "
                f"{param_dtype}"
            )
        micro_tok = torch.where(cbv_c.unsqueeze(-1), micro_tok_raw, torch.zeros_like(micro_tok_raw))

        # Multi-head cross-attention: Q from narrative surprise, K/V from causal post-arrival bars
        q_h = self.w_q(q_narr).view(n_flat, self.n_heads, self.head_dim)
        k_h = (
            self.w_k(micro_tok).view(n_flat, m_bars, self.n_heads, self.head_dim).transpose(1, 2)
        )  # (N_flat, H, M, D_h)
        v_h = (
            self.w_v(micro_tok).view(n_flat, m_bars, self.n_heads, self.head_dim).transpose(1, 2)
        )  # (N_flat, H, M, D_h)
        if (
            not bool(torch.isfinite(q_h).all().item())
            or not bool(torch.isfinite(k_h).all().item())
            or not bool(torch.isfinite(v_h).all().item())
        ):
            raise ValueError(
                f"Attention Q/K/V projection overflowed finite range of projection dtype "
                f"{param_dtype}"
            )

        # Component-product exponent-scaled FP64 dot-product + softcap + autograd-safe softmax
        inv_sqrt_d = 1.0 / math.sqrt(float(self.head_dim))
        q_64 = q_h.to(torch.float64)
        k_64 = k_h.to(torch.float64)
        logits_raw = _scaled_attention_logits_fp64_torch(q_64, k_64, inv_sqrt_d)
        mask_h = cbv_c.unsqueeze(1).expand(n_flat, self.n_heads, m_bars)
        if bool(mask_h.any().item()) and not bool(torch.isfinite(logits_raw[mask_h]).all().item()):
            raise ValueError("Fuser attention logits overflowed finite IEEE FP64 range")
        logits_64 = softcap_fp64_torch(
            torch.where(mask_h, logits_raw, torch.zeros_like(logits_raw)), cap=self.softcap
        )
        attn_64 = _safe_masked_softmax_fp64_torch(logits_64, mask_h, dim=-1)  # all-masked => 0.0!
        ctx_64 = torch.einsum("nhm,nhmd->nhd", attn_64, v_h.to(torch.float64))
        ctx_64_flat = ctx_64.reshape(n_flat, self.d_model)
        if not bool(torch.isfinite(ctx_64_flat).all().item()):
            raise ValueError("Microstructure attention context overflowed FP64 range")

        # Non-zero gates at init (sigmoid(0) = 0.5) so w_out is the ONLY Single-Zero!
        # Perform micro_gate, gated multiply, and addition strictly in FP64 BEFORE RMSNorm so
        # FP32 2e38 + g * 2e38 never overflows prior to normalization (P1-B3-Add1!).
        has_micro_64 = cbv_c.any(dim=-1, keepdim=True).to(dtype=torch.float64)
        mg_in_64 = torch.cat([q_narr.to(torch.float64), ctx_64_flat], dim=-1)
        mg_logits_64 = nn.functional.linear(
            mg_in_64,
            self.micro_gate.weight.to(torch.float64),
            None if self.micro_gate.bias is None else self.micro_gate.bias.to(torch.float64),
        )
        if bool(torch.isnan(mg_logits_64).any().item()):
            raise ValueError("Microstructure gate logits became NaN in IEEE FP64")
        g_micro_64 = torch.sigmoid(mg_logits_64) * has_micro_64
        fused_pre_64 = q_narr.to(torch.float64) + g_micro_64 * ctx_64_flat
        if not bool(torch.isfinite(fused_pre_64).all().item()):
            raise ValueError("Pre-norm fused narrative/microstructure sum overflowed FP64 range")
        fused = _fp64_safe_rmsnorm(fused_pre_64, self.fuse_norm_weight).to(dtype=param_dtype)
        if not bool(torch.isfinite(fused).all().item()):
            raise ValueError(
                f"Normalized fused state overflowed finite range of dtype {param_dtype}"
            )
        g_out = torch.sigmoid(self.out_gate(torch.cat([h_norm, fused], dim=-1)))
        gated_feat = (g_out * fused) * ev_f.unsqueeze(-1).to(dtype=param_dtype)

        # Single-Zero additive residual projection (exact 0.000e+00 at init!)
        delta = self.w_out(gated_feat).to(dtype=orig_dtype)
        if not bool(torch.isfinite(delta).all().item()):
            raise ValueError(
                f"Output residual projection overflowed finite range of dtype {orig_dtype}"
            )
        out_flat = h_f + delta
        if not bool(torch.isfinite(out_flat).all().item()):
            raise ValueError(
                f"Final fused residual sum overflowed finite range of dtype {orig_dtype}"
            )
        out = attach_strict_ieee_fp32_backward_guard(out_flat.reshape(*lead_shape, self.d_model))

        if return_diagnostics:
            gate_mean = float(g_micro_64.detach().mean().item()) if g_micro_64.numel() > 0 else 0.0
            n_active_bars = int(cbv_f.sum().item())
            # Unpermute attention_weights_fp64 back to caller input bar order so causal_bar_mask
            # and attention_weights_fp64 are 100% aligned column-for-column!
            if m_bars > 0:
                inv_bar_canon = torch.argsort(bar_canon, dim=-1)
                attn_orig = torch.gather(
                    attn_64.detach(),
                    -1,
                    inv_bar_canon.unsqueeze(1).expand(n_flat, self.n_heads, m_bars),
                )
            else:
                attn_orig = attn_64.detach()
            return out, NarrativeMicrostructureFusionDiagnostics(
                enabled=True,
                causal_bar_mask=causal_bar_valid,
                attention_weights_fp64=attn_orig.reshape(*lead_shape, self.n_heads, m_bars),
                micro_gate_mean=gate_mean,
                n_active_bars_total=n_active_bars,
                bar_canon_order=bar_canon.detach().reshape(*lead_shape, m_bars),
            )
        return out
