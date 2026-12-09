"""V15 Wave-2 (Unit W2-F): Beyond-SOTA Leak-Free Causal Denoising Innovation Stack.

Pure IEEE ``FP32``/``FP64`` (``#1934`` compliant: zero ``BF16``/``FP16``/``FP8``/``FP4``/``TF32``
and zero ``complex*`` arithmetic), strictly backward-causal (literal ``0.000e+00`` future-mutation
drift), hard ``FM-8`` isolated across all 9 canonical legal partitions
``{17, 18, 22, 23, 35, 38, 39, 52, 53}`` (``0.000e+00`` cross-market bleed), tri-state ``EraTag``
``{-1=ERA_ABSENT, 0=STALE_PIT (ACTIVE), +1=FRESH}``, zero import-time PyTorch backend mutation,
zero bare ``assert``, and zero ``hasattr`` calls on PyTorch ``ContextProp`` descriptors.

Designed as genuinely orthogonal, zero-duplication innovations composable with existing Tier A/B
purifiers (``zero_noise_purifier.py``, ``all_sources_signal_purifier.py``,
``candle_image_denoised_signals.py``) across both ``DS1 (1926->HOY)`` and ``DS2 (2000->HOY)``
and strictly scoped to the 5 canonical model families ``("F1", "F2", "F3", "F4", "F5")``:

1. ``causal_rmt_rie_cross_sectional_denoise_fp64``:
   Rolling per-``FM-8`` Marchenko-Pastur (1967) + pure real-valued Bun-Bouchaud-Potters (2017,
   arXiv:1610.08104) leave-one-out Stieltjes RIE / Ledoit-Wolf (2004) oracle eigen-denoiser
   emitting clean common-factor projection, orthogonalized idiosyncratic residual, bulk
   noise-energy fraction, and Roy-Vetterli (2007) effective rank.
2. ``causal_modwt_bayes_shrink_fp64``:
   Strictly left-sided causal a-trous / MODWT multi-resolution wavelet filter bank
   (``haar``, ``d4``, ``db4``, ``sym4``/``LA(8)`` — Percival & Walden 2000; Renaud, Starck &
   Murtagh 2003) with causal BayesShrink (Chang, Yu & Vetterli 2000) / SureShrink (Donoho &
   Johnstone 1995), exact zero-lookahead perfect reconstruction, dyadic scale invariance, and
   explicit tail-preservation jump-shock channel.
3. ``causal_huber_kalman_state_space_fp64``:
   2-state damped local-linear-trend ``(level, drift)`` Kalman filter with adaptive Student-t
   (Roth, Ozkan & Gustafsson 2013), Huber (Masreliez & Martin 1977), or Yaad-hybrid observation
   variance inflation, exact Joseph-form SPD covariance update, dyadic online rescaling, pure
   predict-only missing/``ERA_ABSENT`` handling, and ``STALE_PIT`` freshness-inflated ``R_t``.
4. ``causal_inverse_noise_weights_fp64`` / ``causal_inverse_noise_weights_fp32``:
   Heteroscedastic microstructure precision loss weighter fusing Garman-Klass (1980),
   Parkinson (1980), Roll (1984), and strictly backward Corwin-Schultz (2012) range/bounce
   estimators with per-``FM-8`` relative ADV illiquidity penalty and ``EraTag`` freshness decay,
   box-projected onto ``[w_min, w_max]`` with exact per-partition sum conservation.
5. ``causal_james_stein_shrinkage_fp64``:
   Strictly causal, maturity-clock-gated (``matured_at_ts_ns <= decision_cutoff_ts_ns``)
   per-``FM-8`` positive-part James-Stein (1961), heteroscedastic Empirical-Bayes SURE
   (Xie, Kou & Brown 2012, JASA), and Tweedie (Robbins 1956; Efron 2011) shrinkage purifier.
6. ``purged_fdr_signal_gate_fp64``:
   Strictly Mode-A (``< 2024-01-01T00:00:00Z``) purged/embargoed signal-vs-noise gate pairing
   stationary bootstrap (Politis & Romano 1994) or block-circular shift nulls with knockoff-style
   contrast statistics (Barber & Candes 2015, arXiv:1404.5609) and Benjamini-Hochberg (1995) /
   Benjamini-Yekutieli (2001) FDR control plus dyadic scale-safe correlation across
   ``[1e-20, 1e160]``.
7. ``causal_cross_modal_consensus_denoise_fp64``:
   ``EraTag``-aware per-``FM-8`` cross-modal inverse-variance and Huber-coherence consensus
   denoiser across simultaneous modality streams, emitting ``(consensus_signal,
   cross_modal_disagreement, effective_modal_count, reliability_score)``.
8. ``V15CausalDenoisingConfig`` / ``V15CausalDenoisingPipeline``:
   Unified opt-in ``nn.Module`` (pure IEEE ``FP32`` I/O, upward ``FP64`` accumulation, ``#1934``
   forward + backward autograd guard, ``enabled=False => 0.000e+00`` exact identity) plus pure
   NumPy ``FP64`` entrypoint with canonical SHA-256 audit digest.
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers
from collections.abc import Mapping, Sequence, Sized
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import torch
from scipy import optimize, stats
from torch import Tensor, nn

from mars_titan.v15.contracts.types import (
    EARLIEST_PRE_1926_TS_NS,
    EARLIEST_VALID_TS_NS,
    INT64_MAX,
    INT64_MIN,
    PADDING_TS_NS,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    EraTag,
    InstrumentType,
    MarketId,
    SealViolationError,
)
from mars_titan.v15.kernels.exact_numerics import neumaier_sum_fp64

__all__ = [
    "AVAIL_ERA_ABSENT",
    "AVAIL_FRESH",
    "AVAIL_STALE_PIT",
    "CANONICAL_FIVE_FAMILIES",
    "LEGAL_FM8_MARKET_INSTRUMENT_PAIRS",
    "LEGAL_FM8_PARTITION_IDS",
    "MAD_TO_SIGMA",
    "SCHEMA_VERSION",
    "WAVELET_SCALING_FILTERS_FP64",
    "CausalCrossModalConsensusResult",
    "CausalHuberKalmanResult",
    "CausalInverseNoiseWeightsResult",
    "CausalJamesSteinResult",
    "CausalMODWTResult",
    "CausalRMTCrossSectionalResult",
    "PITMaturityViolationError",
    "PurgedFDRSignalGateResult",
    "V15CausalDenoisingConfig",
    "V15CausalDenoisingNumpyOutput",
    "V15CausalDenoisingOutput",
    "V15CausalDenoisingPipeline",
    "assert_canonical_family_id",
    "assert_strict_ieee_fp32_runtime",
    "causal_cross_modal_consensus_denoise_fp64",
    "causal_huber_kalman_state_space_fp64",
    "causal_inverse_noise_weights_fp32",
    "causal_inverse_noise_weights_fp64",
    "causal_james_stein_shrinkage_fp64",
    "causal_modwt_bayes_shrink_fp64",
    "causal_rmt_rie_cross_sectional_denoise_fp64",
    "dyadic_safe_corr_1d_fp64",
    "enforce_strict_ieee_fp32",
    "get_modwt_filter_bank_fp64",
    "purged_fdr_signal_gate_fp64",
]

# ---------------------------------------------------------------------------
# Canonical Constants (zero side effects at import time)
# ---------------------------------------------------------------------------

SCHEMA_VERSION: str = "v15.wave2.causal_denoising_innovations.2"
CANONICAL_FIVE_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")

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
LEGAL_FM8_PARTITION_IDS: frozenset[int] = frozenset(
    int(m) * 16 + int(i) for m, i in LEGAL_FM8_MARKET_INSTRUMENT_PAIRS
)

AVAIL_ERA_ABSENT: int = int(EraTag.ERA_ABSENT)  # -1
AVAIL_STALE_PIT: int = int(EraTag.STALE_PIT)  # 0
AVAIL_FRESH: int = int(EraTag.FRESH)  # +1

MAD_TO_SIGMA: float = 1.482602218505602
_MEANAD_TO_SIGMA: float = math.sqrt(math.pi / 2.0)
_SQRT2: float = math.sqrt(2.0)
_SQRT3: float = math.sqrt(3.0)
_LN2: float = math.log(2.0)
_GK_COEFF: float = 2.0 * _LN2 - 1.0
_PARKINSON_INV_DENOM: float = 1.0 / (4.0 * _LN2)
_CS_DENOM: float = 3.0 - 2.0 * _SQRT2  # Corwin-Schultz (2012) exact constant
_MAX_VALID_TS_NS_EXCLUSIVE: int = 1 << 62
_EXP_CLAMP: float = 500.0
_FP32_SAFE_MAX: float = 3.4028234e38
_FP64_SAFE_MAX: float = float(np.finfo(np.float64).max)

# Exact orthonormal DWT scaling filter taps h (sum(h) = sqrt(2), sum(h^2) = 1,
# orthogonality & vanishing moments verified to <= 1e-14 in IEEE FP64).
WAVELET_SCALING_FILTERS_FP64: Mapping[str, tuple[float, ...]] = MappingProxyType(
    {
        "haar": (1.0 / _SQRT2, 1.0 / _SQRT2),
        # Daubechies 4-tap D(4) / db2 (2 vanishing moments, closed form)
        "d4": (
            (1.0 + _SQRT3) / (4.0 * _SQRT2),
            (3.0 + _SQRT3) / (4.0 * _SQRT2),
            (3.0 - _SQRT3) / (4.0 * _SQRT2),
            (1.0 - _SQRT3) / (4.0 * _SQRT2),
        ),
        # Daubechies 8-tap D(8) / db4 (4 vanishing moments, Daubechies 1992)
        "db4": (
            0.23037781330889717,
            0.71484657055291745,
            0.6308807679298597,
            -0.027983769416861367,
            -0.18703481171909447,
            0.030841381835560636,
            0.032883011666885252,
            -0.010597401785069085,
        ),
        # Symlet-4 / Percival-Walden LA(8) (8-tap least asymmetric, 4 vanishing moments)
        "sym4": (
            -0.075765714789502281,
            -0.029635527646002434,
            0.4976186676327754,
            0.80373875180513221,
            0.29785779560530584,
            -0.09921954357663354,
            -0.012603967262031265,
            0.032223100604051459,
        ),
    }
)

_SIGNED_INT_TORCH_DTYPES: tuple[torch.dtype, ...] = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)


class PITMaturityViolationError(ValueError):
    """Raised when ``matured_at_ts_ns > decision_cutoff_ts_ns`` violates causal maturity."""


# ---------------------------------------------------------------------------
# Strict Safe Repr & Validation Helpers (no hasattr, no bare assert, no complex*)
# ---------------------------------------------------------------------------


def _is_complex_scalar(val: Any) -> bool:
    return isinstance(val, numbers.Complex) and not isinstance(val, numbers.Real)


def _safe_int_repr(val: int) -> str:
    """Format an integer safely without triggering ``int_max_str_digits`` on huge ints."""
    if val.bit_length() > 128:
        sign = "-" if val < 0 else "+"
        return f"<int sign={sign} bit_length={val.bit_length()}>"
    return str(val)


_MAX_PY_NESTING_DEPTH: int = 64


def _safe_val_repr(val: Any) -> str:
    """Format arbitrary error-message payloads safely against huge-int or cycle DoS."""
    if val is None or isinstance(val, (bool, np.bool_)):
        return repr(val)
    if isinstance(val, Enum):
        return f"{type(val).__name__}.{val.name}"
    if isinstance(val, int):
        return _safe_int_repr(val)
    if isinstance(val, (float, np.generic)):
        return repr(val)
    if isinstance(val, str):
        return repr(val[:64] + "..." if len(val) > 64 else val)
    if isinstance(val, (bytes, bytearray)):
        return f"<{type(val).__name__} len={len(val)}>"
    if isinstance(val, np.ndarray):
        return f"<ndarray shape={val.shape} dtype={val.dtype}>"
    if isinstance(val, Tensor):
        return f"<Tensor shape={tuple(val.shape)} dtype={val.dtype}>"
    if isinstance(val, Sized):
        try:
            return f"<{type(val).__name__} len={len(val)}>"
        except Exception:
            return f"<{type(val).__name__}>"
    return f"<{type(val).__name__}>"


def _require_strict_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(
            f"{name} must be strict bool, got {type(value).__name__} ({_safe_val_repr(value)})"
        )
    return value


def _require_strict_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if type(value) is int:
        iv = value
    elif (
        isinstance(value, np.signedinteger)
        and not isinstance(value, (np.timedelta64, np.datetime64, np.bool_))
        and value.dtype.kind == "i"
    ):
        iv = int(value)
    else:
        raise TypeError(
            f"{name} must be strict signed int, got {type(value).__name__} "
            f"({_safe_val_repr(value)})"
        )
    if iv.bit_length() > 2048:
        raise ValueError(
            f"INTEGER_MAGNITUDE_EXCEEDED: {name} exceeds 2048-bit limit ({_safe_int_repr(iv)})"
        )
    if min_value is not None and iv < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {_safe_int_repr(iv)}")
    if max_value is not None and iv > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {_safe_int_repr(iv)}")
    return iv


def _require_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strictly_positive: bool = False,
    strictly_less_than: float | None = None,
) -> float:
    if isinstance(value, (bool, np.bool_, Enum, np.timedelta64, np.datetime64)):
        raise TypeError(
            f"{name} must be finite IEEE FP32/FP64 float, got {type(value).__name__} "
            f"({_safe_val_repr(value)})"
        )
    if _is_complex_scalar(value):
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): {name} rejects complex scalar "
            f"{type(value).__name__}"
        )
    if type(value) is float:
        fv = value
    elif type(value) is int:
        if value.bit_length() > 1024:
            raise ValueError(f"{name} overflows IEEE FP64 ({_safe_int_repr(value)})")
        try:
            fv = float(value)
        except OverflowError as exc:
            raise ValueError(f"{name} overflows IEEE FP64 ({_safe_int_repr(value)})") from exc
    elif isinstance(value, np.signedinteger) and value.dtype.kind == "i":
        fv = float(value)
    elif isinstance(value, np.floating):
        if value.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise TypeError(
                f"STRICT_FP32_POLICY_VIOLATION (#1934): {name} rejects forbidden float dtype "
                f"{value.dtype}"
            )
        fv = float(value)
    else:
        raise TypeError(
            f"{name} must be finite IEEE FP32/FP64 float, got {type(value).__name__} "
            f"({_safe_val_repr(value)})"
        )
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {fv!r}")
    if strictly_positive and fv <= 0.0:
        raise ValueError(f"{name} must be > 0, got {fv}")
    if min_value is not None and fv < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {fv}")
    if max_value is not None and fv > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {fv}")
    if strictly_less_than is not None and fv >= strictly_less_than:
        raise ValueError(f"{name} must be < {strictly_less_than}, got {fv}")
    return fv


def _require_str_choice(value: Any, name: str, allowed: tuple[str, ...]) -> str:
    if type(value) is not str:
        raise TypeError(f"{name} must be exact str, got {type(value).__name__}")
    if value not in allowed:
        raise ValueError(f"Unsupported {name}={value!r}; expected one of {allowed}")
    return value


def assert_canonical_family_id(family_id: Any) -> str:
    """Validate strictly that ``type(family_id) is str`` and exact member of ``F1``-``F5``."""
    if type(family_id) is not str:
        raise TypeError(
            f"family_id must be exact str in {CANONICAL_FIVE_FAMILIES}, "
            f"got {type(family_id).__name__}"
        )
    if family_id not in CANONICAL_FIVE_FAMILIES:
        raise ValueError(
            f"STRICT_5_FAMILY_BOUNDARY: {family_id!r} is NOT a canonical family ID; "
            f"ONLY {CANONICAL_FIVE_FAMILIES} are permitted."
        )
    return family_id


def _coerce_data_mode(mode: DataMode | str | int) -> DataMode:
    if type(mode) is DataMode:
        return mode
    if isinstance(mode, (bool, np.bool_, Enum, np.timedelta64, np.datetime64)):
        raise TypeError(
            f"data_mode must be mars_titan.v15.contracts.types.DataMode, got {type(mode).__name__}"
        )
    if type(mode) is int or (isinstance(mode, np.signedinteger) and mode.dtype.kind == "i"):
        iv = _require_strict_int(mode, "data_mode")
        if iv == int(DataMode.MODE_A_PRE2024):
            return DataMode.MODE_A_PRE2024
        if iv == int(DataMode.MODE_B_LIVE_T0):
            return DataMode.MODE_B_LIVE_T0
        raise ValueError(f"Invalid integer data_mode={_safe_int_repr(iv)}; expected 0 or 1")
    if type(mode) is str:
        norm = mode.strip().upper()
        if norm in ("MODE_A", "MODE_A_PRE2024", "RESEARCH_HISTORICAL"):
            return DataMode.MODE_A_PRE2024
        if norm in ("MODE_B", "MODE_B_LIVE_T0", "LIVE_PRODUCTION"):
            return DataMode.MODE_B_LIVE_T0
        raise ValueError(f"Unsupported data_mode string {mode!r}")
    raise TypeError(f"Unsupported data_mode type {type(mode).__name__}")


def _validate_py_float_tree(
    obj: Any,
    name: str,
    _seen: set[int] | None = None,
    _depth: int = 0,
) -> None:
    """Recursively reject cycles, deep nesting, bool, reduced/complex floats, and huge ints."""
    if type(obj) in (list, tuple):
        if _depth >= _MAX_PY_NESTING_DEPTH:
            raise ValueError(f"{name} nesting depth exceeds safe limit ({_MAX_PY_NESTING_DEPTH})")
        seen = set() if _seen is None else _seen
        oid = id(obj)
        if oid in seen:
            raise ValueError(f"{name} contains a cyclic self-referential sequence")
        seen.add(oid)
        try:
            for item in obj:
                _validate_py_float_tree(item, name, seen, _depth + 1)
        finally:
            seen.discard(oid)
        return
    if isinstance(obj, (bool, np.bool_, Enum, np.timedelta64, np.datetime64)):
        raise TypeError(f"{name} contains forbidden element type {type(obj).__name__}")
    if _is_complex_scalar(obj):
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): {name} contains complex element "
            f"{type(obj).__name__}"
        )
    if type(obj) is float:
        return
    if type(obj) is int:
        if obj.bit_length() > 1024:
            raise ValueError(f"{name} element overflows IEEE FP64 ({_safe_int_repr(obj)})")
        try:
            float(obj)
        except OverflowError as exc:
            raise ValueError(f"{name} element overflows IEEE FP64 ({_safe_int_repr(obj)})") from exc
        return
    if isinstance(obj, np.floating):
        if obj.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise TypeError(
                f"STRICT_FP32_POLICY_VIOLATION (#1934): {name} rejects dtype={obj.dtype}"
            )
        return
    if isinstance(obj, np.signedinteger) and obj.dtype.kind == "i":
        return
    raise TypeError(
        f"{name} contains unsupported element type {type(obj).__name__} ({_safe_val_repr(obj)})"
    )


def _as_strict_fp64_array(
    raw: Any,
    name: str,
    *,
    allowed_ndims: tuple[int, ...] = (1, 2),
) -> np.ndarray:
    """Convert to exact IEEE ``float64`` ndarray, failing closed on all forbidden types."""
    if isinstance(raw, np.ma.MaskedArray):
        raise TypeError(f"{name} cannot be a numpy.ma.MaskedArray (silent mask stripping)")
    if isinstance(raw, Tensor):
        if raw.dtype not in (torch.float32, torch.float64):
            raise TypeError(
                f"STRICT_FP32_POLICY_VIOLATION (#1934): {name} Tensor must be float32 or float64, "
                f"got {raw.dtype}"
            )
        arr = raw.detach().cpu().numpy().astype(np.float64, copy=True)
    elif isinstance(raw, np.ndarray):
        if type(raw) is not np.ndarray:
            raise TypeError(
                f"{name} must be exact numpy.ndarray (subclasses rejected), "
                f"got {type(raw).__name__}"
            )
        if raw.dtype == np.object_:
            flat = raw.ravel().tolist()
            _validate_py_float_tree(flat, name, {id(raw)})
            arr = np.asarray([float(v) for v in flat], dtype=np.float64).reshape(raw.shape)
        elif raw.dtype in (np.dtype(np.float32), np.dtype(np.float64)):
            arr = raw.astype(np.float64, copy=True)
        else:
            raise TypeError(
                f"STRICT_FP32_POLICY_VIOLATION (#1934): {name} must have float32 or float64 "
                f"dtype (rejecting float16/longdouble/complex/bool/int/datetime), got {raw.dtype}"
            )
    elif type(raw) in (list, tuple):
        _validate_py_float_tree(raw, name)
        try:
            arr = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} cannot convert to rectangular float64 array") from exc
    else:
        raise TypeError(
            f"{name} must be numpy.ndarray, torch.Tensor, list, or tuple; got {type(raw).__name__}"
        )
    if arr.ndim not in allowed_ndims:
        raise ValueError(f"{name} must have ndim in {allowed_ndims}, got shape {arr.shape}")
    return arr


def _validate_py_int_tree(
    obj: Any,
    name: str,
    *,
    allowed_enums: tuple[type[Enum], ...] = (),
    _seen: set[int] | None = None,
    _depth: int = 0,
) -> None:
    """Recursively reject cycles, deep nesting, bool, float, unsigned, foreign Enum, overflow."""
    if type(obj) in (list, tuple):
        if _depth >= _MAX_PY_NESTING_DEPTH:
            raise ValueError(f"{name} nesting depth exceeds safe limit ({_MAX_PY_NESTING_DEPTH})")
        seen = set() if _seen is None else _seen
        oid = id(obj)
        if oid in seen:
            raise ValueError(f"{name} contains a cyclic self-referential sequence")
        seen.add(oid)
        try:
            for item in obj:
                _validate_py_int_tree(
                    item, name, allowed_enums=allowed_enums, _seen=seen, _depth=_depth + 1
                )
        finally:
            seen.discard(oid)
        return
    if isinstance(obj, (bool, np.bool_, np.timedelta64, np.datetime64)):
        raise TypeError(f"{name} contains forbidden element type {type(obj).__name__}")
    if isinstance(obj, Enum):
        if allowed_enums and type(obj) in allowed_enums:
            iv = int(obj.value)
            if iv < INT64_MIN or iv > INT64_MAX:
                raise OverflowError(f"{name} enum value overflows signed int64")
            return
        raise TypeError(f"{name} contains foreign Enum {type(obj).__name__}.{obj.name}")
    if isinstance(obj, np.unsignedinteger):
        raise TypeError(
            f"{name} must have signed integer dtype (rejecting unsigned {type(obj).__name__})"
        )
    if type(obj) is int or (isinstance(obj, np.signedinteger) and obj.dtype.kind == "i"):
        iv = int(obj)
        if iv.bit_length() > 64 or iv < INT64_MIN or iv > INT64_MAX:
            raise OverflowError(f"{name} element {_safe_int_repr(iv)} exceeds signed int64 bounds")
        return
    raise TypeError(
        f"{name} must contain signed integers, got {type(obj).__name__} ({_safe_val_repr(obj)})"
    )


def _as_strict_int64_array(
    raw: Any,
    name: str,
    *,
    expected_shape: tuple[int, ...] | None = None,
    allowed_enums: tuple[type[Enum], ...] = (),
) -> np.ndarray:
    """Convert to signed ``int64`` ndarray rejecting bool/unsigned/float/datetime/MaskedArray."""
    if isinstance(raw, np.ma.MaskedArray):
        raise TypeError(f"{name} cannot be a numpy.ma.MaskedArray")
    if isinstance(raw, Tensor):
        if raw.dtype not in _SIGNED_INT_TORCH_DTYPES:
            raise TypeError(f"{name} Tensor must have signed integer dtype, got {raw.dtype}")
        arr = raw.detach().cpu().numpy().astype(np.int64, copy=True)
    elif isinstance(raw, np.ndarray):
        if type(raw) is not np.ndarray:
            raise TypeError(
                f"{name} must be exact numpy.ndarray (subclasses rejected), "
                f"got {type(raw).__name__}"
            )
        if raw.dtype == np.object_:
            flat = raw.ravel().tolist()
            _validate_py_int_tree(flat, name, allowed_enums=allowed_enums, _seen={id(raw)})
            arr = np.asarray([int(x) for x in flat], dtype=np.int64).reshape(raw.shape)
        elif raw.dtype.kind == "u":
            raise TypeError(
                f"{name} must have signed integer dtype (rejecting unsigned {raw.dtype})"
            )
        elif raw.dtype.kind == "i" and raw.dtype.itemsize in (1, 2, 4, 8):
            arr = raw.astype(np.int64, copy=True)
        else:
            raise TypeError(f"{name} must have signed integer dtype, got {raw.dtype}")
    elif type(raw) in (list, tuple):
        _validate_py_int_tree(raw, name, allowed_enums=allowed_enums)
        try:
            arr = np.asarray(raw, dtype=np.int64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} cannot convert to rectangular int64 array") from exc
    else:
        raise TypeError(
            f"{name} must be numpy.ndarray, torch.Tensor, list, or tuple; got {type(raw).__name__}"
        )
    if expected_shape is not None and arr.shape != expected_shape:
        raise ValueError(f"{name} shape {arr.shape} != expected {expected_shape}")
    return arr


def _validate_fm8_partitions_1d(raw: Any, n_assets: int) -> np.ndarray:
    """Validate 1D ``FM-8`` partition IDs against the 9 legal canonical codes plus ``-1`` PAD."""
    arr = _as_strict_int64_array(raw, "fm8_partition_ids", expected_shape=(n_assets,))
    if arr.size > 0:
        uniq = set(arr.tolist())
        illegal = uniq - LEGAL_FM8_PARTITION_IDS - {-1}
        if illegal:
            raise ValueError(
                f"ILLEGAL_FM8_PARTITION_ID: {sorted(illegal)} not in legal set "
                f"{sorted(LEGAL_FM8_PARTITION_IDS)} (or -1 PAD)"
            )
    return arr


def _validate_era_tags(
    raw: Any | None, shape: tuple[int, ...], name: str = "era_tags"
) -> np.ndarray:
    """Validate optional tri-state ``EraTag`` array strictly in ``{-1, 0, +1}`` as ``int8``."""
    if raw is None:
        return np.ones(shape, dtype=np.int8)
    arr = _as_strict_int64_array(raw, name, expected_shape=shape, allowed_enums=(EraTag,))
    if arr.size > 0:
        ok = (arr == AVAIL_ERA_ABSENT) | (arr == AVAIL_STALE_PIT) | (arr == AVAIL_FRESH)
        if not bool(np.all(ok)):
            bad = sorted(set(arr[~ok].tolist()))[:8]
            raise ValueError(f"{name} contains illegal EraTag codes {bad}; allowed {{-1, 0, 1}}")
    return arr.astype(np.int8, copy=False)


def _validate_staleness_ages(
    raw: Any | None,
    shape: tuple[int, ...],
    name: str = "staleness_age",
) -> np.ndarray:
    """Validate optional non-negative finite staleness age array."""
    if raw is None:
        return np.zeros(shape, dtype=np.float64)
    arr = _as_strict_fp64_array(raw, name, allowed_ndims=(len(shape),))
    if arr.shape != shape:
        raise ValueError(f"{name} shape {arr.shape} != expected {shape}")
    if arr.size > 0:
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"{name} must contain only finite values")
        if bool(np.any(arr < 0.0)):
            raise ValueError(f"{name} must be non-negative (>= 0.0)")
    return arr


def _validate_timestamps_ns(
    raw: Any,
    *,
    name: str = "timestamps_ns",
    data_mode: DataMode = DataMode.MODE_A_PRE2024,
    expected_shape: tuple[int, ...] | None = None,
    allow_pre_1926: bool = False,
    require_monotonic: bool = True,
) -> np.ndarray:
    """Validate signed int64 UTC nanosecond timestamps (preserving ``0 ns`` & pre-1970!)."""
    allow_pre = _require_strict_bool(allow_pre_1926, "allow_pre_1926")
    req_mono = _require_strict_bool(require_monotonic, "require_monotonic")
    mode = _coerce_data_mode(data_mode)
    arr = _as_strict_int64_array(raw, name, expected_shape=expected_shape)
    if arr.size == 0:
        return arr
    if bool(np.any((arr == INT64_MIN) | (arr == PADDING_TS_NS))):
        raise ValueError(
            f"{name} contains forbidden sentinel INT64_MIN or PADDING_TS_NS (INT64_MIN+1)"
        )
    min_ts = int(np.min(arr))
    max_ts = int(np.max(arr))
    floor_ts = EARLIEST_PRE_1926_TS_NS if allow_pre else EARLIEST_VALID_TS_NS
    if min_ts < floor_ts:
        raise ValueError(f"{name} min={min_ts} precedes floor {floor_ts}")
    if max_ts >= _MAX_VALID_TS_NS_EXCLUSIVE:
        raise ValueError(f"{name} max={max_ts} exceeds exclusive upper bound 2**62")
    if mode == DataMode.MODE_A_PRE2024 and max_ts >= SEAL_CUTOFF_TS_NS:
        raise SealViolationError(
            f"MODE_A_PRE2024 seal violation in {name}: max_ts={max_ts} >= "
            f"SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS}, 2024-01-01T00:00:00Z)"
        )
    if req_mono and arr.ndim >= 1 and arr.shape[0] >= 2:
        # Compare adjacent int64 without signed subtraction overflow
        if bool(np.any(arr[1:] < arr[:-1])):
            raise ValueError(f"{name} must be chronologically non-decreasing along axis 0")
    return arr


def _validate_scalar_ts_ns(
    raw: Any,
    *,
    name: str,
    data_mode: DataMode,
    allow_pre_1926: bool = False,
) -> int:
    iv = _require_strict_int(raw, name, min_value=INT64_MIN, max_value=INT64_MAX)
    if iv == INT64_MIN or iv == PADDING_TS_NS:
        raise ValueError(f"{name} cannot be INT64_MIN or PADDING_TS_NS sentinel")
    floor_ts = EARLIEST_PRE_1926_TS_NS if allow_pre_1926 else EARLIEST_VALID_TS_NS
    if iv < floor_ts:
        raise ValueError(f"{name}={iv} precedes floor {floor_ts}")
    if iv >= _MAX_VALID_TS_NS_EXCLUSIVE:
        raise ValueError(f"{name}={iv} exceeds exclusive upper bound 2**62")
    if data_mode == DataMode.MODE_A_PRE2024 and iv >= SEAL_CUTOFF_TS_NS:
        raise SealViolationError(
            f"MODE_A_PRE2024 seal violation in {name}: {iv} >= {SEAL_CUTOFF_TS_NS}"
        )
    return iv


# ---------------------------------------------------------------------------
# Strict #1934 Pure IEEE FP32 Runtime Enforcement (zero hasattr on ContextProp)
# ---------------------------------------------------------------------------


def _iter_fp32_precision_nodes(*, include_cudnn: bool) -> list[tuple[str, Any]]:
    be = torch.backends
    cuda_be = getattr(be, "cuda", None)
    cudnn_be = getattr(be, "cudnn", None)
    mkldnn_be = getattr(be, "mkldnn", None)
    nodes: list[tuple[str, Any]] = [
        ("torch.backends", be),
        ("torch.backends.cuda.matmul", getattr(cuda_be, "matmul", None)),
        ("torch.backends.mkldnn", mkldnn_be),
        ("torch.backends.mkldnn.matmul", getattr(mkldnn_be, "matmul", None)),
        ("torch.backends.mkldnn.conv", getattr(mkldnn_be, "conv", None)),
        ("torch.backends.mkldnn.rnn", getattr(mkldnn_be, "rnn", None)),
    ]
    if include_cudnn:
        nodes.extend(
            [
                ("torch.backends.cudnn", cudnn_be),
                ("torch.backends.cudnn.conv", getattr(cudnn_be, "conv", None)),
                ("torch.backends.cudnn.rnn", getattr(cudnn_be, "rnn", None)),
            ]
        )
    return [(label, obj) for label, obj in nodes if obj is not None]


def _set_attr_no_get(obj: Any, attr: str, value: Any) -> None:
    try:
        setattr(obj, attr, value)
    except AttributeError:
        pass


def _read_backend_flag(obj: Any, attr: str, label: str) -> tuple[bool, Any]:
    try:
        return True, getattr(obj, attr)
    except AttributeError:
        return False, None
    except RuntimeError as exc:
        raise RuntimeError(f"V15 #1934 precision violation reading {label}.{attr}: {exc}") from exc


def enforce_strict_ieee_fp32() -> None:
    """Explicitly configure PyTorch for strict IEEE-754 ``FP32`` (#1934).

    Never invoked at module import time; callers opt in explicitly. Never calls ``hasattr()``
    on PyTorch 2.14 ``ContextProp`` descriptors.
    """
    if torch.get_default_dtype() not in (torch.float32, torch.float64):
        torch.set_default_dtype(torch.float32)

    for _label, obj in _iter_fp32_precision_nodes(include_cudnn=True):
        _set_attr_no_get(obj, "fp32_precision", "none")

    torch.set_float32_matmul_precision("highest")
    cuda_be = getattr(torch.backends, "cuda", None)
    matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    if matmul_be is not None:
        _set_attr_no_get(matmul_be, "allow_tf32", False)

    cudnn_be = getattr(torch.backends, "cudnn", None)
    if cudnn_be is not None:
        _set_attr_no_get(cudnn_be, "allow_tf32", False)

    mkldnn_be = getattr(torch.backends, "mkldnn", None)
    if mkldnn_be is not None:
        for sub in (
            mkldnn_be,
            getattr(mkldnn_be, "matmul", None),
            getattr(mkldnn_be, "conv", None),
            getattr(mkldnn_be, "rnn", None),
        ):
            if sub is not None:
                _set_attr_no_get(sub, "fp32_precision", "ieee")
        try:
            cur_m = mkldnn_be.allow_tf32
        except (AttributeError, RuntimeError):
            cur_m = None
        if cur_m is True:
            _set_attr_no_get(mkldnn_be, "allow_tf32", False)


def assert_strict_ieee_fp32_runtime(
    device: torch.device | None = None,
    *,
    check_cudnn_tf32: bool = True,
) -> None:
    """Fail closed on active autocast, TF32, MKL-DNN bf16, or reduced default dtype (#1934)."""
    if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
        raise RuntimeError(
            "V15 #1934 precision violation: active mixed-precision autocast context is forbidden; "
            "pure IEEE FP32 is mandatory."
        )
    if device is not None and device.type not in ("cpu", "cuda"):
        if torch.is_autocast_enabled(device.type):
            raise RuntimeError(
                f"V15 #1934 precision violation: active autocast on device {device.type!r}."
            )
    if torch.get_default_dtype() not in (torch.float32, torch.float64):
        raise RuntimeError(
            "V15 #1934 precision violation: default dtype must be IEEE FP32/FP64, "
            f"got {torch.get_default_dtype()}."
        )
    must_cudnn = _require_strict_bool(check_cudnn_tf32, "check_cudnn_tf32")
    knob_vals: dict[str, str] = {}
    for label, obj in _iter_fp32_precision_nodes(include_cudnn=must_cudnn):
        present, prec = _read_backend_flag(obj, "fp32_precision", label)
        if present and prec is not None:
            norm_prec = str(prec).lower()
            if norm_prec not in ("ieee", "none"):
                raise RuntimeError(
                    f"V15 #1934 precision violation: {label}.fp32_precision={prec!r} is forbidden; "
                    "must be 'ieee' or 'none'."
                )
            knob_vals[label] = norm_prec

    cuda_mm_ieee = knob_vals.get("torch.backends.cuda.matmul") == "ieee"
    if not cuda_mm_ieee:
        try:
            mm_prec = torch.get_float32_matmul_precision()
        except RuntimeError as exc:
            raise RuntimeError(
                f"V15 #1934 precision violation reading float32_matmul_precision: {exc}"
            ) from exc
        if mm_prec != "highest":
            raise RuntimeError(
                "V15 #1934 precision violation: float32_matmul_precision must be 'highest', "
                f"got {mm_prec!r}."
            )
        cuda_be = getattr(torch.backends, "cuda", None)
        matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
        if matmul_be is not None:
            present, mm_tf32 = _read_backend_flag(matmul_be, "allow_tf32", "cuda.matmul")
            if present and bool(mm_tf32):
                raise RuntimeError(
                    "V15 #1934 precision violation: torch.backends.cuda.matmul.allow_tf32=True "
                    "is forbidden."
                )

    mkldnn_ieee = (
        knob_vals.get("torch.backends.mkldnn.matmul") == "ieee"
        and knob_vals.get("torch.backends.mkldnn.conv") == "ieee"
        and knob_vals.get("torch.backends.mkldnn.rnn") == "ieee"
        and knob_vals.get("torch.backends.mkldnn", "none") in ("ieee", "none")
    )
    if not mkldnn_ieee:
        mkldnn_be = getattr(torch.backends, "mkldnn", None)
        if mkldnn_be is not None:
            present, mk_tf32 = _read_backend_flag(mkldnn_be, "allow_tf32", "mkldnn")
            if present and mk_tf32 is True:
                raise RuntimeError(
                    "V15 #1934 precision violation: torch.backends.mkldnn.allow_tf32=True "
                    "is forbidden."
                )

    if must_cudnn:
        cudnn_ieee = (
            knob_vals.get("torch.backends.cudnn.conv") == "ieee"
            and knob_vals.get("torch.backends.cudnn.rnn") == "ieee"
            and knob_vals.get("torch.backends.cudnn", "none") in ("ieee", "none")
        )
        if not cudnn_ieee:
            cudnn_be = getattr(torch.backends, "cudnn", None)
            if cudnn_be is not None:
                present, cd_tf32 = _read_backend_flag(cudnn_be, "allow_tf32", "cudnn")
                if present and bool(cd_tf32):
                    raise RuntimeError(
                        "V15 #1934 precision violation: torch.backends.cudnn.allow_tf32=True "
                        "is forbidden."
                    )


def _assert_ieee_tensor(t: Any, name: str) -> Tensor:
    if not isinstance(t, Tensor):
        raise TypeError(f"{name} must be torch.Tensor, got {type(t).__name__}")
    if t.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): {name} rejects dtype={t.dtype}; "
            "pure IEEE float32/float64 required."
        )
    return t


def _assert_module_params_strict_fp32(module: nn.Module) -> None:
    for p_name, param in module.named_parameters():
        if param.dtype != torch.float32:
            raise TypeError(
                f"STRICT_FP32_POLICY_VIOLATION (#1934): parameter {p_name!r} "
                f"has dtype={param.dtype}"
            )
    for b_name, buf in module.named_buffers():
        if buf.is_floating_point() and buf.dtype not in (torch.float32, torch.float64):
            raise TypeError(
                f"STRICT_FP32_POLICY_VIOLATION (#1934): buffer {b_name!r} has dtype={buf.dtype}"
            )


class _StrictIEEEFP32AutogradGuard(torch.autograd.Function):
    """Fail closed during ``.backward()`` if autocast, TF32, or reduced dtypes appear (#1934)."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, module_ref: nn.Module | None) -> Tensor:
        ctx.module_ref = module_ref
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor, None]:
        grad_t = _assert_ieee_tensor(grad_output, "grad_output")
        assert_strict_ieee_fp32_runtime(grad_t.device)
        mod_ref: nn.Module | None = ctx.module_ref
        if mod_ref is not None:
            _assert_module_params_strict_fp32(mod_ref)
        return grad_t, None


def _guard_backward_fp32(t: Tensor, module_ref: nn.Module | None = None) -> Tensor:
    if torch.is_grad_enabled() and t.requires_grad:
        guarded: Tensor = _StrictIEEEFP32AutogradGuard.apply(t, module_ref)
        return guarded
    return t


# ---------------------------------------------------------------------------
# Pure Real Dyadic & Compensated FP64 Math Primitives
# ---------------------------------------------------------------------------


def _safe_ldexp(val: float, exp: int) -> float:
    """Exact overflow/subnormal-safe ``val * 2**exp`` saturating to signed ``inf`` / ``0.0``."""
    if val == 0.0 or not math.isfinite(val):
        return val
    mant, e_v = math.frexp(val)
    total_e = e_v + exp
    if total_e > 1024:
        return math.copysign(float("inf"), val)
    if total_e < -1074:
        return math.copysign(0.0, val)
    return math.ldexp(mant, total_e)


def _safe_ldexp_arr(arr: np.ndarray, exp: int) -> np.ndarray:
    """Warning-free vectorized ``arr * 2**exp`` saturating smoothly beyond binary64 bounds."""
    if arr.size == 0 or exp == 0:
        return arr.copy()
    fin = np.isfinite(arr) & (arr != 0.0)
    out = arr.copy()
    if not bool(np.any(fin)):
        return out
    vals = arr[fin]
    mant, e_v = np.frexp(vals)
    tot = e_v.astype(np.int64) + int(exp)
    ov = tot > 1024
    un = tot < -1074
    mid = (~ov) & (~un)
    res = np.empty_like(vals)
    if bool(np.any(mid)):
        res[mid] = np.ldexp(mant[mid], tot[mid].astype(np.int32))
    if bool(np.any(ov)):
        res[ov] = np.copysign(float("inf"), vals[ov])
    if bool(np.any(un)):
        res[un] = np.copysign(0.0, vals[un])
    out[fin] = res
    return out


def _safe_diff_scaled_fp64(a: float, b: float, exp: int) -> float:
    """Compute ``(a - b) * 2**(-exp)`` without overflow (near ``1e308``) or subnormal errors."""
    if a == b:
        return 0.0
    mag = max(abs(a), abs(b))
    if mag <= 1e300:
        return _safe_ldexp(a - b, -exp)
    e_hi = _dyadic_exp_from_max_abs(mag)
    d_hi = math.ldexp(a, -e_hi) - math.ldexp(b, -e_hi)
    return _safe_ldexp(d_hi, e_hi - exp)


def _anchor_add_ldexp_fp64(anchor: float, offset_s: float, exp: int) -> float:
    """Compute ``anchor + offset_s * 2**exp`` without intermediate overflow near ``±1e308``."""
    if offset_s == 0.0:
        return anchor
    if not math.isfinite(offset_s):
        return offset_s
    _, e_o = math.frexp(offset_s)
    e_a = _dyadic_exp_from_max_abs(abs(anchor)) if anchor != 0.0 else -1075
    if (e_o + exp) >= 1020 or e_a >= 1020:
        s = max(e_o + exp, e_a) - 1000
        a_s = _safe_ldexp(anchor, -s)
        o_s = _safe_ldexp(offset_s, exp - s)
        return _safe_ldexp(a_s + o_s, s)
    return anchor + _safe_ldexp(offset_s, exp)


def _anchor_add_ldexp_arr_fp64(anchor: float, offset_s: np.ndarray, exp: int) -> np.ndarray:
    """Vectorized ``anchor + offset_s * 2**exp`` safe against near-``1e308`` opposite-sign sum."""
    if offset_s.size == 0:
        return offset_s.copy()
    max_o = (
        float(np.max(np.abs(offset_s[np.isfinite(offset_s)])))
        if bool(np.any(np.isfinite(offset_s)))
        else 0.0
    )
    e_o = _dyadic_exp_from_max_abs(max_o) if max_o > 0.0 else -1075
    e_a = _dyadic_exp_from_max_abs(abs(anchor)) if anchor != 0.0 else -1075
    if (e_o + exp) >= 1020 or e_a >= 1020:
        s = max(e_o + exp, e_a) - 1000
        a_s = _safe_ldexp(anchor, -s)
        o_s = _safe_ldexp_arr(offset_s, exp - s)
        return _safe_ldexp_arr(a_s + o_s, s)
    return anchor + _safe_ldexp_arr(offset_s, exp)


def _safe_log_ratio_arr_fp64(
    num: np.ndarray,
    den: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Exact overflow/underflow-proof ``log(num / den)`` across ``[5e-324, 1.797e308]``."""
    out = np.zeros(num.shape, dtype=np.float64)
    if not bool(np.any(mask)):
        return out
    mn, en = np.frexp(num[mask])
    md, ed = np.frexp(den[mask])
    # mn, md in [0.5, 1.0) => mn / md in (0.5, 2.0): strictly bounded, zero warning!
    out[mask] = np.log(mn / md) + (en.astype(np.float64) - ed.astype(np.float64)) * _LN2
    return out


def _safe_exp_neg_age_arr_fp64(ages: np.ndarray, tau_s: float, mask: np.ndarray) -> np.ndarray:
    """Warning-free ``exp(-min(ages / tau_s, _EXP_CLAMP))`` even at ``ages=1e308, tau=1e-10``."""
    out = np.zeros(ages.shape, dtype=np.float64)
    if not bool(np.any(mask)):
        return out
    a_m = ages[mask]
    cap = _EXP_CLAMP * tau_s
    below = a_m < cap
    ratios = np.full(a_m.shape, _EXP_CLAMP, dtype=np.float64)
    if bool(np.any(below)):
        ratios[below] = a_m[below] / tau_s
    out[mask] = np.exp(-ratios)
    return out


def _safe_median_1d_fp64(vals: np.ndarray) -> float:
    """Overflow-safe 1D median (handles even-length ``[1.5e308, 1.5e308]`` without ``inf``)."""
    max_v = float(np.max(np.abs(vals)))
    if max_v > 1e300:
        e0 = _dyadic_exp_from_max_abs(max_v)
        return _safe_ldexp(float(np.median(np.ldexp(vals, -e0))), e0)
    return float(np.median(vals))


def _dyadic_exp_from_max_abs(max_abs: float) -> int:
    """Return exact binary exponent ``e`` such that ``0.5 <= max_abs * 2**(-e) < 1.0``."""
    if not math.isfinite(max_abs) or max_abs <= 0.0:
        return 0
    _, exp = math.frexp(max_abs)
    return int(exp)


def _dyadic_anchor_center_1d_fp64(vals: np.ndarray) -> tuple[np.ndarray, float, int, float]:
    """Cancellation- and overflow-free 1D centering in pure FP64.

    Returns ``(centered_scaled, anchor, exp, mean_scaled)`` such that
    ``vals ≈ anchor + ldexp(mean_scaled + centered_scaled, exp)`` with
    ``max(|vals - anchor|) * 2**(-exp) in [0.5, 1.0)`` (or ``0.0`` when constant).
    """
    n = int(vals.size)
    if n == 0:
        return np.empty(0, dtype=np.float64), 0.0, 0, 0.0
    anchor = float(vals[0])
    # Guard against vals[i] - anchor overflowing float64 when opposite signs are near 1e308
    max_raw = float(np.max(np.abs(vals)))
    if max_raw > 1e300:
        e0 = _dyadic_exp_from_max_abs(max_raw)
        vs = np.ldexp(vals, -e0)
        anc_s = float(vs[0])
        diff_s = vs - anc_s
        max_d = float(np.max(np.abs(diff_s)))
        if max_d == 0.0:
            return np.zeros(n, dtype=np.float64), anchor, e0, 0.0
        ed = _dyadic_exp_from_max_abs(max_d)
        scaled = np.ldexp(diff_s, -ed)
        exp = e0 + ed
    else:
        shifted = vals - anchor
        max_d = float(np.max(np.abs(shifted)))
        if max_d == 0.0:
            return np.zeros(n, dtype=np.float64), anchor, 0, 0.0
        exp = _dyadic_exp_from_max_abs(max_d)
        scaled = np.ldexp(shifted, -exp)

    mu = float(neumaier_sum_fp64(scaled)) / float(n)
    c = scaled - mu
    corr = float(neumaier_sum_fp64(c)) / float(n)
    c = c - corr
    mu = mu + corr
    return c, anchor, exp, mu


def _pava_nonincreasing_fp64(values: np.ndarray) -> np.ndarray:
    """Exact Pool-Adjacent-Violators isotonic regression enforcing non-increasing order."""
    n = int(values.size)
    if n <= 1:
        return values.copy()
    block_sum: list[float] = []
    block_cnt: list[int] = []
    for val in -values:
        block_sum.append(float(val))
        block_cnt.append(1)
        while len(block_sum) >= 2 and (
            block_sum[-2] / float(block_cnt[-2]) > block_sum[-1] / float(block_cnt[-1])
        ):
            s_last = block_sum.pop()
            c_last = block_cnt.pop()
            block_sum[-1] += s_last
            block_cnt[-1] += c_last
    out = np.empty(n, dtype=np.float64)
    pos = 0
    for s_val, c_val in zip(block_sum, block_cnt, strict=True):
        out[pos : pos + c_val] = -(s_val / float(c_val))
        pos += c_val
    return out


def _project_simplex_floor_fp64(eigvals: np.ndarray, floor: float) -> np.ndarray:
    """Exact Euclidean projection onto ``{d_i >= floor, sum(d_i) == sum(eigvals)}``."""
    k = int(eigvals.size)
    if k == 0:
        return eigvals.copy()
    tr = float(neumaier_sum_fp64(eigvals))
    if tr <= float(k) * floor:
        return np.full(k, floor, dtype=np.float64)
    order = np.argsort(eigvals)[::-1]
    u = eigvals[order] - floor
    target = tr - float(k) * floor
    cssv = np.cumsum(u, dtype=np.float64)
    idx = np.arange(1, k + 1, dtype=np.float64)
    cond = (u - (cssv - target) / idx) > 0.0
    if not bool(np.any(cond)):
        return np.full(k, tr / float(k), dtype=np.float64)
    rho = int(np.flatnonzero(cond)[-1])
    tau = (float(cssv[rho]) - target) / float(rho + 1)
    out = np.empty(k, dtype=np.float64)
    out[order] = np.maximum(u - tau, 0.0) + floor
    return out


def _project_box_sum_fp64(
    scores: np.ndarray,
    *,
    w_min: float,
    w_max: float,
    target_sum: float,
) -> np.ndarray:
    """Exact multiplicative/additive bounded projection ``w in [w_min, w_max], sum(w)=target``."""
    m = int(scores.size)
    if m == 0:
        return np.empty(0, dtype=np.float64)
    lo_sum = float(m) * w_min
    hi_sum = float(m) * w_max
    if target_sum < lo_sum - 1e-12 or target_sum > hi_sum + 1e-12:
        raise ValueError(
            f"Infeasible weight bounds: m={m}, [w_min, w_max]=[{w_min}, {w_max}] cannot "
            f"achieve target_sum={target_sum}"
        )
    if m == 1:
        return np.array([float(np.clip(target_sum, w_min, w_max))], dtype=np.float64)
    if abs(w_max - w_min) <= 1e-15:
        return np.full(m, target_sum / float(m), dtype=np.float64)
    # Tighten bounds via sum conservation: no entry can exceed target - (m - 1) * w_min!
    w_hi_eff = min(w_max, target_sum - float(m - 1) * w_min)
    w_lo_eff = max(w_min, target_sum - float(m - 1) * w_hi_eff)
    if w_hi_eff - w_lo_eff <= 1e-15 * max(1.0, abs(target_sum)):
        return np.full(m, target_sum / float(m), dtype=np.float64)
    # Initial proportional scaling preserving relative precision ratios
    s_clean = np.maximum(scores, 0.0)
    s_tot = float(neumaier_sum_fp64(s_clean))
    if s_tot <= 0.0 or not math.isfinite(s_tot):
        base = np.full(m, target_sum / float(m), dtype=np.float64)
    else:
        base = s_clean * (target_sum / s_tot)
    # Exact O(m log m) piecewise-linear KKT breakpoint solve for sum(clip(base+lam, lo, hi)) == T
    bps = np.sort(np.concatenate([w_lo_eff - base, w_hi_eff - base]))
    lo_i = 0
    hi_i = int(bps.size) - 1
    while hi_i - lo_i > 1:
        mid_i = (lo_i + hi_i) // 2
        f_mid = float(neumaier_sum_fp64(np.clip(base + float(bps[mid_i]), w_lo_eff, w_hi_eff)))
        if f_mid < target_sum:
            lo_i = mid_i
        else:
            hi_i = mid_i
    lam_lo = float(bps[lo_i])
    lam_hi = float(bps[hi_i])
    f_lo = float(neumaier_sum_fp64(np.clip(base + lam_lo, w_lo_eff, w_hi_eff)))
    f_hi = float(neumaier_sum_fp64(np.clip(base + lam_hi, w_lo_eff, w_hi_eff)))
    if f_hi > f_lo:
        lam_star = lam_lo + (target_sum - f_lo) * ((lam_hi - lam_lo) / (f_hi - f_lo))
    else:
        lam_star = 0.5 * (lam_lo + lam_hi)
    w = np.clip(base + lam_star, w_lo_eff, w_hi_eff)
    # Final 1-step residual distribution on strictly interior entries for <= 1e-14 sum exactness
    residual = target_sum - float(neumaier_sum_fp64(w))
    if abs(residual) > 0.0:
        interior = (w > w_lo_eff) & (w < w_hi_eff)
        if bool(np.any(interior)):
            n_int = int(np.sum(interior))
            w[interior] = np.clip(w[interior] + residual / float(n_int), w_lo_eff, w_hi_eff)
    return w


def _effective_rank_roy_vetterli_fp64(eigvals: np.ndarray) -> float:
    """Roy & Vetterli (2007) entropy effective rank ``exp(-sum p_k ln p_k)`` in pure FP64."""
    pos = eigvals[eigvals > 0.0]
    if pos.size == 0:
        return 0.0
    tot = float(neumaier_sum_fp64(pos))
    if tot <= 0.0 or not math.isfinite(tot):
        return 0.0
    p = pos / tot
    p = p[p > 0.0]
    ent = -float(neumaier_sum_fp64(p * np.log(p)))
    return float(math.exp(max(0.0, ent)))


def _freshness_factor_fp64(era_tag: int, age: float, tau: float) -> float:
    if era_tag == AVAIL_ERA_ABSENT:
        return 0.0
    if era_tag == AVAIL_FRESH:
        return 1.0
    # STALE_PIT (0) is ACTIVE with smooth exponential freshness decay (overflow-safe ratio)
    ratio = _EXP_CLAMP if age >= _EXP_CLAMP * tau else (age / tau)
    return float(math.exp(-ratio))


def _robust_mad_sigma_1d_fp64(vals: np.ndarray) -> float:
    """Scale-invariant robust sigma via ``1.4826 * MAD`` with MeanAD fallback on ties."""
    n = int(vals.size)
    if n == 0:
        return 0.0
    if n == 1:
        return 0.0
    med = float(np.median(vals))
    abs_dev = np.abs(vals - med)
    mad = float(np.median(abs_dev))
    if mad > 0.0:
        return MAD_TO_SIGMA * mad
    mean_ad = float(neumaier_sum_fp64(abs_dev)) / float(n)
    return _MEANAD_TO_SIGMA * mean_ad


def _safe_fp64_to_fp32(arr: np.ndarray) -> np.ndarray:
    """Cast IEEE FP64 ndarray to IEEE FP32 without silent overflow to Inf on finite inputs."""
    clipped = np.where(
        np.isfinite(arr),
        np.clip(arr, -_FP32_SAFE_MAX, _FP32_SAFE_MAX),
        arr,
    )
    return clipped.astype(np.float32)


def _canonical_sha256_digest(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


# ---------------------------------------------------------------------------
# Dyadic Scale-Safe Correlation (|x| in [1e-20, 1e160], zero overflow/underflow)
# ---------------------------------------------------------------------------


def dyadic_safe_corr_1d_fp64(
    x: Any,
    y: Any,
    *,
    method: Literal["pearson", "spearman"] = "pearson",
) -> float:
    """Dyadic ``frexp``/``ldexp`` + anchor-shifted correlation safe on ``[1e-20, 1e160]``."""
    _require_str_choice(method, "method", ("pearson", "spearman"))
    ax = _as_strict_fp64_array(x, "x", allowed_ndims=(1,))
    ay = _as_strict_fp64_array(y, "y", allowed_ndims=(1,))
    if ax.shape != ay.shape:
        raise ValueError(f"x shape {ax.shape} != y shape {ay.shape}")
    ok = np.isfinite(ax) & np.isfinite(ay)
    n = int(np.sum(ok))
    if n < 3:
        return float("nan")
    xv = ax[ok]
    yv = ay[ok]
    if method == "spearman":
        if bool(np.all(xv == xv[0])) or bool(np.all(yv == yv[0])):
            return float("nan")
        xv = stats.rankdata(xv, method="average").astype(np.float64, copy=False)
        yv = stats.rankdata(yv, method="average").astype(np.float64, copy=False)
    cx, _, _, _ = _dyadic_anchor_center_1d_fp64(xv)
    cy, _, _, _ = _dyadic_anchor_center_1d_fp64(yv)
    sx = float(neumaier_sum_fp64(cx * cx))
    sy = float(neumaier_sum_fp64(cy * cy))
    if sx <= 0.0 or sy <= 0.0 or not (math.isfinite(sx) and math.isfinite(sy)):
        return float("nan")
    num = float(neumaier_sum_fp64(cx * cy))
    # Avoid sqrt(sx * sy) overflow/underflow via separate sqrts
    denom = math.sqrt(sx) * math.sqrt(sy)
    if denom <= 0.0 or not math.isfinite(denom):
        return float("nan")
    return float(np.clip(num / denom, -1.0, 1.0))


# ---------------------------------------------------------------------------
# Innovation 1: Real-Valued Marchenko-Pastur + BBP RIE Causal Eigen-Denoiser
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CausalRMTCrossSectionalResult:
    """Outputs of ``causal_rmt_rie_cross_sectional_denoise_fp64``."""

    denoised_signal: np.ndarray
    common_factor_projection: np.ndarray
    idiosyncratic_residual: np.ndarray
    bulk_noise_energy_fraction: np.ndarray
    effective_rank: np.ndarray
    raw_effective_rank: np.ndarray
    n_signal_spikes: np.ndarray
    lambda_plus: np.ndarray
    sigma_sq_bulk: np.ndarray
    valid_mask: np.ndarray
    last_corr_denoised_by_partition: Mapping[int, np.ndarray]
    method: str
    enabled: bool


def _iterative_mp_bulk_variance_fp64(
    eigvals_desc: np.ndarray,
    q_ratio: float,
    *,
    max_iter: int = 24,
) -> tuple[float, float, np.ndarray]:
    """Trace-consistent fixed-point Marchenko-Pastur bulk noise variance estimator.

    Separates spikes ``lambda_k > lambda_+ = sigma^2 * (1 + sqrt(q))^2`` from finite-sample
    Wishart noise bulk using exact correlation trace normalization ``sum(lambda) == m``.
    """
    m = int(eigvals_desc.size)
    if m == 0 or q_ratio <= 0.0:
        return 1.0, 1.0, np.zeros(m, dtype=np.bool_)
    edge_mult = (1.0 + math.sqrt(q_ratio)) ** 2
    total_tr = max(float(neumaier_sum_fp64(eigvals_desc)), 1e-15)
    sigma_sq = total_tr / float(m)
    sig_mask = np.zeros(m, dtype=np.bool_)
    for _ in range(max_iter):
        lam_plus = sigma_sq * edge_mult
        new_mask = eigvals_desc > lam_plus
        n_sig = int(np.sum(new_mask))
        if n_sig >= m:
            # All eigenvalues spiked: preserve minuscule positive bulk floor
            sigma_sq_new = 1e-6 * (total_tr / float(m))
        elif n_sig == 0:
            sigma_sq_new = total_tr / float(m)
        else:
            bulk_sum = float(neumaier_sum_fp64(eigvals_desc[~new_mask]))
            sigma_sq_new = max(bulk_sum / float(m - n_sig), 1e-6 * (total_tr / float(m)))
        sigma_sq_new = min(sigma_sq_new, total_tr / float(m))
        if bool(np.array_equal(new_mask, sig_mask)) and abs(sigma_sq_new - sigma_sq) <= 1e-12:
            sigma_sq = sigma_sq_new
            sig_mask = new_mask
            break
        sigma_sq = sigma_sq_new
        sig_mask = new_mask
    lam_plus = sigma_sq * edge_mult
    return sigma_sq, lam_plus, sig_mask


def _real_bbp_rie_eigenvalues_fp64(
    eigvals_desc: np.ndarray,
    q_ratio: float,
    sigma_sq: float,
    *,
    eig_floor: float = 1e-10,
) -> np.ndarray:
    """Pure REAL-VALUED Bun-Bouchaud-Potters (2017) leave-one-out Stieltjes RIE (zero complex*).

    For ``z_k = lambda_k - i * eta``, the exact real/imaginary parts of ``1 / (z_k - lambda_j)``
    are ``(lambda_k - lambda_j) / d_kj`` and ``eta / d_kj`` with
    ``d_kj = (lambda_k - lambda_j)^2 + eta^2``.
    """
    m = int(eigvals_desc.size)
    if m <= 1:
        return np.maximum(eigvals_desc.copy(), eig_floor)
    eta = max(sigma_sq / math.sqrt(float(m)), 1e-6)
    eta_sq = eta * eta
    # Vectorized leave-one-out difference matrix (m, m) in pure real IEEE FP64
    diff = eigvals_desc[:, None] - eigvals_desc[None, :]
    denom_mat = diff * diff + eta_sq
    inv_denom = 1.0 / denom_mat
    np.fill_diagonal(inv_denom, 0.0)
    inv_m = 1.0 / float(m)
    xi = np.empty(m, dtype=np.float64)
    for k in range(m):
        lk = float(eigvals_desc[k])
        if lk <= 1e-14:
            xi[k] = max(eig_floor, sigma_sq * 0.25)
            continue
        g_r = float(neumaier_sum_fp64(diff[k] * inv_denom[k])) * inv_m
        g_i = float(neumaier_sum_fp64(inv_denom[k])) * (eta * inv_m)
        # z_k * g(z_k) = (lk - i*eta)*(g_r + i*g_i) = (lk*g_r + eta*g_i) + i*(lk*g_i - eta*g_r)
        re_part = 1.0 - q_ratio + q_ratio * (lk * g_r + eta * g_i)
        im_part = q_ratio * (lk * g_i - eta * g_r)
        mod_sq = re_part * re_part + im_part * im_part
        if not math.isfinite(mod_sq) or mod_sq <= 1e-18:
            xi[k] = lk
        else:
            xi[k] = lk / mod_sq
    xi_mono = _pava_nonincreasing_fp64(xi)
    raw_tr = float(neumaier_sum_fp64(eigvals_desc))
    xi_sum = float(neumaier_sum_fp64(xi_mono))
    if xi_sum > 1e-18 and math.isfinite(xi_sum):
        xi_mono = xi_mono * (raw_tr / xi_sum)
    return _project_simplex_floor_fp64(xi_mono, eig_floor)


def _ledoit_wolf_corr_shrinkage_fp64(z_mat: np.ndarray, corr: np.ndarray) -> float:
    """Analytical Ledoit-Wolf (2004) optimal shrinkage intensity toward ``I_m`` on correlations."""
    t_w, m = z_mat.shape
    if t_w <= 2 or m <= 1:
        return 1.0
    # Sample target mu_I * I_m with mu_I = 1.0 (correlation matrix has unit diagonal)
    diff_target = corr - np.eye(m, dtype=np.float64)
    gamma_hat = float(neumaier_sum_fp64((diff_target * diff_target).ravel()))
    if gamma_hat <= 1e-18:
        return 1.0
    # Frobenius variance of outer products z_t z_t^T around corr
    # sum_t ||z_t z_t^T - corr||_F^2 = sum_t (||z_t||^2)^2 - 2 sum_t z_t^T corr z_t + T ||corr||_F^2
    row_sq = np.sum(z_mat * z_mat, axis=1, dtype=np.float64)
    term1 = float(neumaier_sum_fp64(row_sq * row_sq))
    zc = z_mat @ corr
    term2 = float(neumaier_sum_fp64(np.sum(z_mat * zc, axis=1, dtype=np.float64)))
    term3 = float(t_w) * float(neumaier_sum_fp64((corr * corr).ravel()))
    pi_hat = max(0.0, (term1 - 2.0 * term2 + term3) / float(t_w * t_w))
    delta = pi_hat / gamma_hat
    return float(np.clip(delta, 0.0, 1.0))


@dataclass(frozen=True, slots=True)
class _RMTBasis:
    """Strictly trailing pure-real RMT spectral basis for one ``FM-8`` partition window."""

    act_idx: np.ndarray
    anchors: np.ndarray
    means_s: np.ndarray
    col_exps: np.ndarray
    stds_s: np.ndarray
    sigma_sq: float
    lam_plus: float
    n_sig: int
    bulk_energy_frac: float
    clean_eff_rank: float
    raw_eff_rank: float
    corr_full: np.ndarray
    w_proj: np.ndarray | None


def _fit_rmt_basis_fp64(
    win: np.ndarray,
    *,
    method: str,
    eig_floor: float,
) -> _RMTBasis:
    """Fit pure-real causal RMT spectral basis on a strictly trailing partition window ``(Tw, M)``.

    Uses per-column anchor subtraction + dyadic ``frexp``/``ldexp`` scaling for zero overflow/
    underflow across ``[1e-12, 1e150]`` and exact positive homogeneity.
    """
    t_w, m_cols = win.shape
    anchors = np.empty(m_cols, dtype=np.float64)
    means_s = np.empty(m_cols, dtype=np.float64)
    col_exps = np.empty(m_cols, dtype=np.int64)
    stds_s = np.empty(m_cols, dtype=np.float64)
    z_cols = np.zeros((t_w, m_cols), dtype=np.float64)
    active = np.zeros(m_cols, dtype=np.bool_)
    df_eff = float(max(t_w - 1, 1))
    for j in range(m_cols):
        c_col, anc, c_exp, mu_s = _dyadic_anchor_center_1d_fp64(win[:, j])
        anchors[j] = anc
        means_s[j] = mu_s
        col_exps[j] = c_exp
        var_s = float(neumaier_sum_fp64(c_col * c_col)) / df_eff
        if var_s > 0.0 and math.isfinite(var_s):
            sd = math.sqrt(var_s)
            stds_s[j] = sd
            z_cols[:, j] = c_col / sd
            active[j] = True
        else:
            stds_s[j] = 0.0

    act_idx = np.flatnonzero(active)
    m_act = int(act_idx.size)
    if m_act < 2:
        return _RMTBasis(
            act_idx=act_idx,
            anchors=anchors,
            means_s=means_s,
            col_exps=col_exps,
            stds_s=stds_s,
            sigma_sq=1.0,
            lam_plus=1.0,
            n_sig=0,
            bulk_energy_frac=1.0,
            clean_eff_rank=float(m_act),
            raw_eff_rank=float(m_act),
            corr_full=np.eye(m_cols, dtype=np.float64),
            w_proj=None,
        )

    z_act = z_cols[:, act_idx]
    corr = (z_act.T @ z_act) / df_eff
    corr = np.clip(0.5 * (corr + corr.T), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)

    eigvals_asc, eigvecs_asc = np.linalg.eigh(corr)
    eigvals_desc = np.maximum(eigvals_asc[::-1], 0.0)
    eigvecs_desc = eigvecs_asc[:, ::-1]

    q_ratio = float(m_act) / df_eff
    sigma_sq, lam_plus, sig_mask = _iterative_mp_bulk_variance_fp64(eigvals_desc, q_ratio)
    n_sig = int(np.sum(sig_mask))
    raw_tr = max(float(neumaier_sum_fp64(eigvals_desc)), 1e-15)
    bulk_energy_frac = (
        float(neumaier_sum_fp64(eigvals_desc[~sig_mask])) / raw_tr if n_sig < m_act else 0.0
    )
    bulk_energy_frac = float(np.clip(bulk_energy_frac, 0.0, 1.0))

    if method == "bbp_rie":
        lam_clean = _real_bbp_rie_eigenvalues_fp64(
            eigvals_desc, q_ratio, sigma_sq, eig_floor=eig_floor
        )
    elif method == "hybrid_rie":
        lam_rie = _real_bbp_rie_eigenvalues_fp64(
            eigvals_desc, q_ratio, sigma_sq, eig_floor=eig_floor
        )
        lam_clean = lam_rie.copy()
        if n_sig < m_act:
            bulk_avg = float(neumaier_sum_fp64(eigvals_desc[~sig_mask])) / float(m_act - n_sig)
            lam_clean[~sig_mask] = bulk_avg
        lam_clean = _pava_nonincreasing_fp64(lam_clean)
        lam_clean = _project_simplex_floor_fp64(lam_clean, eig_floor)
    else:  # lw_oracle_clipped
        delta = _ledoit_wolf_corr_shrinkage_fp64(z_act, corr)
        lam_lw = (1.0 - delta) * eigvals_desc + delta * 1.0
        lam_clean = lam_lw.copy()
        if n_sig < m_act:
            bulk_avg = float(neumaier_sum_fp64(lam_lw[~sig_mask])) / float(m_act - n_sig)
            lam_clean[~sig_mask] = bulk_avg
        lam_clean = _pava_nonincreasing_fp64(lam_clean)
        lam_clean = _project_simplex_floor_fp64(lam_clean, eig_floor)

    raw_eff_rank = _effective_rank_roy_vetterli_fp64(eigvals_desc)
    clean_eff_rank = _effective_rank_roy_vetterli_fp64(lam_clean)

    # Reconstruct symmetric PSD cleaned correlation matrix
    c_clean = (eigvecs_desc * lam_clean[None, :]) @ eigvecs_desc.T
    c_clean = 0.5 * (c_clean + c_clean.T)
    diag_c = np.sqrt(np.maximum(np.diag(c_clean), eig_floor))
    c_clean = np.clip(c_clean / np.outer(diag_c, diag_c), -1.0, 1.0)
    np.fill_diagonal(c_clean, 1.0)
    corr_full = np.eye(m_cols, dtype=np.float64)
    corr_full[np.ix_(act_idx, act_idx)] = c_clean

    # Pack Wiener/BBP spike-projection operator W_spike = V_S diag(gamma_k) V_S^T
    # where gamma_k = max(0, 1 - sigma_sq / lambda_k) (exact BBP/Wiener factor gain)
    # Return packed via last slot by returning proj matrix embedded? Clean helper below:
    w_proj = np.zeros((m_act, m_act), dtype=np.float64)
    if n_sig > 0:
        v_s = eigvecs_desc[:, sig_mask]
        lam_s = eigvals_desc[sig_mask]
        gains = np.clip(1.0 - sigma_sq / np.maximum(lam_s, 1e-15), 0.0, 1.0)
        if method in ("bbp_rie", "hybrid_rie"):
            rie_ratio = np.clip(lam_clean[sig_mask] / np.maximum(lam_s, 1e-15), 0.0, 1.0)
            gains = gains * rie_ratio
        w_proj = (v_s * gains[None, :]) @ v_s.T
        w_proj = 0.5 * (w_proj + w_proj.T)

    return _RMTBasis(
        act_idx=act_idx,
        anchors=anchors,
        means_s=means_s,
        col_exps=col_exps,
        stds_s=stds_s,
        sigma_sq=sigma_sq,
        lam_plus=lam_plus,
        n_sig=n_sig,
        bulk_energy_frac=bulk_energy_frac,
        clean_eff_rank=clean_eff_rank,
        raw_eff_rank=raw_eff_rank,
        corr_full=corr_full,
        w_proj=w_proj,
    )


def causal_rmt_rie_cross_sectional_denoise_fp64(
    returns: Any,
    fm8_partition_ids: Any,
    *,
    era_tags: Any | None = None,
    timestamps_ns: Any | None = None,
    data_mode: DataMode | str | int = DataMode.MODE_A_PRE2024,
    allow_pre_1926: bool = False,
    window: int = 60,
    min_periods: int = 12,
    method: Literal["bbp_rie", "hybrid_rie", "lw_oracle_clipped"] = "bbp_rie",
    exclude_current_from_cov: bool = False,
    bulk_residual_shrink: float = 0.0,
    recompute_stride: int = 1,
    eig_floor: float = 1e-10,
    enabled: bool = True,
) -> CausalRMTCrossSectionalResult:
    """Strictly backward-causal per-``FM-8`` Marchenko-Pastur + pure-real BBP RIE eigen-denoiser.

    Parameters
    ----------
    returns:
        2D array ``(T, N)`` of returns or cross-sectional features in IEEE FP32/FP64.
    fm8_partition_ids:
        1D signed integer array ``(N,)`` strictly inside ``{17, 18, 22, 23, 35, 38, 39, 52, 53}``.
    era_tags:
        Optional tri-state ``EraTag`` array ``(T, N)`` in ``{-1, 0, +1}``. ``0 (STALE_PIT)`` is
        kept ACTIVE; ``-1 (ERA_ABSENT)`` is masked out.
    bulk_residual_shrink:
        Fraction ``in [0, 1]`` of idiosyncratic bulk residual retained in ``denoised_signal``:
        ``denoised_signal = common_factor_projection + bulk_residual_shrink * idio_residual``.
        Default ``0.0`` isolates pure systemic signal; callers always receive both
        ``common_factor_projection`` and ``idiosyncratic_residual`` separately.
    """
    is_enabled = _require_strict_bool(enabled, "enabled")
    excl_cur = _require_strict_bool(exclude_current_from_cov, "exclude_current_from_cov")
    pre_1926 = _require_strict_bool(allow_pre_1926, "allow_pre_1926")
    _require_str_choice(method, "method", ("bbp_rie", "hybrid_rie", "lw_oracle_clipped"))
    win_len = _require_strict_int(window, "window", min_value=4)
    min_per = _require_strict_int(min_periods, "min_periods", min_value=3, max_value=win_len)
    stride = _require_strict_int(recompute_stride, "recompute_stride", min_value=1)
    res_shrink = _require_finite_float(
        bulk_residual_shrink, "bulk_residual_shrink", min_value=0.0, max_value=1.0
    )
    e_floor = _require_finite_float(eig_floor, "eig_floor", strictly_positive=True, max_value=0.1)
    mode = _coerce_data_mode(data_mode)

    arr = _as_strict_fp64_array(returns, "returns", allowed_ndims=(2,))
    t_len, n_assets = arr.shape
    part_ids = _validate_fm8_partitions_1d(fm8_partition_ids, n_assets)
    tags = _validate_era_tags(era_tags, (t_len, n_assets), "era_tags")
    if bool(np.any(part_ids == -1)):
        tags = tags.copy()
        tags[:, part_ids == -1] = AVAIL_ERA_ABSENT
    if timestamps_ns is not None:
        _validate_timestamps_ns(
            timestamps_ns,
            name="timestamps_ns",
            data_mode=mode,
            expected_shape=(t_len,),
            allow_pre_1926=pre_1926,
        )

    valid_mask = (tags != AVAIL_ERA_ABSENT) & np.isfinite(arr)
    if not is_enabled:
        return CausalRMTCrossSectionalResult(
            denoised_signal=arr.copy(),
            common_factor_projection=np.zeros_like(arr),
            idiosyncratic_residual=arr.copy(),
            bulk_noise_energy_fraction=np.ones_like(arr),
            effective_rank=np.zeros_like(arr),
            raw_effective_rank=np.zeros_like(arr),
            n_signal_spikes=np.zeros((t_len, n_assets), dtype=np.int32),
            lambda_plus=np.zeros_like(arr),
            sigma_sq_bulk=np.zeros_like(arr),
            valid_mask=valid_mask,
            last_corr_denoised_by_partition=MappingProxyType({}),
            method=method,
            enabled=False,
        )

    common_out = np.zeros((t_len, n_assets), dtype=np.float64)
    idio_out = np.where(valid_mask, arr, 0.0)
    denoised_out = np.where(valid_mask, arr, 0.0)
    bulk_frac_out = np.ones((t_len, n_assets), dtype=np.float64)
    eff_rank_out = np.zeros((t_len, n_assets), dtype=np.float64)
    raw_rank_out = np.zeros((t_len, n_assets), dtype=np.float64)
    n_spikes_out = np.zeros((t_len, n_assets), dtype=np.int32)
    lam_plus_out = np.zeros((t_len, n_assets), dtype=np.float64)
    sigma_sq_out = np.zeros((t_len, n_assets), dtype=np.float64)
    last_corr: dict[int, np.ndarray] = {}

    unique_parts = [p for p in sorted(set(part_ids.tolist())) if p != -1]
    for pid in unique_parts:
        cols = np.flatnonzero(part_ids == pid)
        m_p = int(cols.size)
        if m_p == 0 or t_len == 0:
            continue
        sub_x = arr[:, cols]
        sub_valid = valid_mask[:, cols]
        last_corr[pid] = np.eye(m_p, dtype=np.float64)
        cached_basis: tuple[np.ndarray, _RMTBasis] | None = None
        last_fit_t = -stride

        for t in range(t_len):
            row_ok = sub_valid[t]
            if not bool(np.any(row_ok)):
                continue
            stop = t if excl_cur else (t + 1)
            start = max(0, stop - win_len)
            if stop - start < min_per or m_p < 2:
                eff_rank_out[t, cols] = float(np.sum(row_ok))
                raw_rank_out[t, cols] = float(np.sum(row_ok))
                continue

            need_fit = cached_basis is None or (t - last_fit_t) >= stride
            if need_fit:
                # Extract strictly trailing slice [start:stop] — future rows never enter memory!
                win_raw = sub_x[start:stop]
                win_val = sub_valid[start:stop]
                # Keep columns active at t and having complete coverage in complete rows
                cand_cols = np.flatnonzero(np.sum(win_val, axis=0) >= min_per)
                if cand_cols.size >= 2:
                    complete_rows = np.all(win_val[:, cand_cols], axis=1)
                    if int(np.sum(complete_rows)) >= min_per:
                        w_clean = win_raw[complete_rows][:, cand_cols]
                        basis = _fit_rmt_basis_fp64(w_clean, method=method, eig_floor=e_floor)
                        cached_basis = (cand_cols, basis)
                        last_fit_t = t
                        # Embed into full partition correlation matrix
                        corr_p = np.eye(m_p, dtype=np.float64)
                        corr_p[np.ix_(cand_cols, cand_cols)] = basis.corr_full
                        last_corr[pid] = corr_p
                    else:
                        cached_basis = None
                else:
                    cached_basis = None

            if cached_basis is None:
                eff_rank_out[t, cols] = float(np.sum(row_ok))
                raw_rank_out[t, cols] = float(np.sum(row_ok))
                continue

            cand_cols, basis = cached_basis
            act_idx = basis.act_idx
            anchors = basis.anchors
            means_s = basis.means_s
            col_exps = basis.col_exps
            stds_s = basis.stds_s
            w_proj = basis.w_proj

            bulk_frac_out[t, cols] = basis.bulk_energy_frac
            eff_rank_out[t, cols] = basis.clean_eff_rank
            raw_rank_out[t, cols] = basis.raw_eff_rank
            n_spikes_out[t, cols] = basis.n_sig
            lam_plus_out[t, cols] = basis.lam_plus
            sigma_sq_out[t, cols] = basis.sigma_sq

            if act_idx.size < 2 or w_proj is None:
                continue

            # Standardize current row x[t] using strictly trailing anchors, exponents & stds
            p_act = cand_cols[act_idx]
            cur_ok = row_ok[p_act]
            if int(np.sum(cur_ok)) < 2:
                continue

            # Common dyadic guard e_z prevents overflow when x[t] jumps across >150 decades
            # relative to a lagged/excluded trailing window (e.g. 1e-200 -> 1e150).
            max_z_exp = -2000
            for idx_k, j_local in enumerate(act_idx):
                if not cur_ok[idx_k]:
                    continue
                val_t = float(sub_x[t, cand_cols[j_local]])
                anc = float(anchors[j_local])
                if val_t == anc:
                    continue
                c_exp = int(col_exps[j_local])
                sd = float(stds_s[j_local])
                e_mag = _dyadic_exp_from_max_abs(max(abs(val_t), abs(anc)))
                e_sd = _dyadic_exp_from_max_abs(sd)
                est_e = e_mag - c_exp - e_sd
                if est_e > max_z_exp:
                    max_z_exp = est_e
            e_z = (max_z_exp - 400) if max_z_exp > 450 else 0

            z_t = np.zeros(act_idx.size, dtype=np.float64)
            for idx_k, j_local in enumerate(act_idx):
                if not cur_ok[idx_k]:
                    continue
                val_t = float(sub_x[t, cand_cols[j_local]])
                c_exp = int(col_exps[j_local])
                anc = float(anchors[j_local])
                mu_s = float(means_s[j_local])
                sd = float(stds_s[j_local])
                diff_scaled = _safe_diff_scaled_fp64(val_t, anc, c_exp + e_z) - _safe_ldexp(
                    mu_s, -e_z
                )
                z_t[idx_k] = diff_scaled / sd

            z_common = w_proj @ z_t
            for idx_k, j_local in enumerate(act_idx):
                if not cur_ok[idx_k]:
                    continue
                g_col = int(cols[cand_cols[j_local]])
                c_exp = int(col_exps[j_local])
                anc = float(anchors[j_local])
                mu_s = float(means_s[j_local])
                sd = float(stds_s[j_local])
                raw_val = float(arr[t, g_col])
                zc_k = float(z_common[idx_k])
                if e_z == 0:
                    c_val = _anchor_add_ldexp_fp64(anc, mu_s + sd * zc_k, c_exp)
                else:
                    base_mu = _anchor_add_ldexp_fp64(anc, mu_s, c_exp)
                    c_val = _anchor_add_ldexp_fp64(base_mu, sd * zc_k, c_exp + e_z)
                if not math.isfinite(c_val):
                    c_val = math.copysign(_FP64_SAFE_MAX, c_val)
                r_val = _safe_diff_scaled_fp64(raw_val, c_val, 0)
                if not math.isfinite(r_val):
                    r_val = math.copysign(_FP64_SAFE_MAX, r_val)
                if res_shrink == 0.0:
                    d_val = c_val
                elif res_shrink == 1.0:
                    d_val = raw_val
                elif max(abs(c_val), abs(raw_val)) > 1e300:
                    d_val = _safe_ldexp(
                        (1.0 - res_shrink) * (0.5 * c_val) + res_shrink * (0.5 * raw_val), 1
                    )
                else:
                    d_val = c_val + res_shrink * r_val
                common_out[t, g_col] = c_val
                idio_out[t, g_col] = r_val
                denoised_out[t, g_col] = d_val

    return CausalRMTCrossSectionalResult(
        denoised_signal=denoised_out,
        common_factor_projection=common_out,
        idiosyncratic_residual=idio_out,
        bulk_noise_energy_fraction=bulk_frac_out,
        effective_rank=eff_rank_out,
        raw_effective_rank=raw_rank_out,
        n_signal_spikes=n_spikes_out,
        lambda_plus=lam_plus_out,
        sigma_sq_bulk=sigma_sq_out,
        valid_mask=valid_mask,
        last_corr_denoised_by_partition=MappingProxyType(last_corr),
        method=method,
        enabled=True,
    )


# ---------------------------------------------------------------------------
# Innovation 2: Strictly Backward-Causal Multi-Resolution A-Trous / MODWT
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CausalMODWTResult:
    """Outputs of ``causal_modwt_bayes_shrink_fp64``."""

    denoised_signal: np.ndarray
    smooth_denoised_signal: np.ndarray
    detail_levels: np.ndarray
    thresholded_details: np.ndarray
    approx_coarse: np.ndarray
    residual_noise: np.ndarray
    jump_shock_zscore: np.ndarray
    jump_shock_mask: np.ndarray
    noise_std_levels: np.ndarray
    thresholds_levels: np.ndarray
    valid_mask: np.ndarray
    wavelet: str
    threshold_rule: str
    n_levels: int
    enabled: bool


def get_modwt_filter_bank_fp64(wavelet: str) -> tuple[np.ndarray, np.ndarray]:
    """Return exact MODWT scaling ``g_tilde`` (sum=1) and wavelet ``h_tilde`` (sum=0) filters."""
    key = _require_str_choice(wavelet, "wavelet", tuple(WAVELET_SCALING_FILTERS_FP64.keys()))
    h_dwt = np.asarray(WAVELET_SCALING_FILTERS_FP64[key], dtype=np.float64)
    length = int(h_dwt.size)
    g_tilde = h_dwt / _SQRT2
    # Exact sum renormalization eliminates <= 2e-16 rounding drift for exact DC preservation
    g_tilde = g_tilde / float(neumaier_sum_fp64(g_tilde))
    # Quadrature mirror wavelet filter h_k = (-1)^k * g_{L-1-k}
    signs = np.array([1.0 if (k % 2 == 0) else -1.0 for k in range(length)], dtype=np.float64)
    h_tilde = (signs * h_dwt[::-1]) / _SQRT2
    return g_tilde, h_tilde


def _atrous_effective_detail_norms_fp64(g_tilde: np.ndarray, n_levels: int) -> np.ndarray:
    """Exact L2 norms ``||psi_j||_2`` of cascaded causal a-trous kernels ``w_j = c_{j-1}-c_j``.

    For i.i.d. white noise with std ``sigma``, ``std(w_j[t]) == sigma * ||psi_j||_2`` exactly!
    """
    norms = np.empty(n_levels, dtype=np.float64)
    phi_prev = np.array([1.0], dtype=np.float64)
    tap_len = int(g_tilde.size)
    for j in range(1, n_levels + 1):
        step = 1 << (j - 1)
        g_up = np.zeros((tap_len - 1) * step + 1, dtype=np.float64)
        g_up[::step] = g_tilde
        phi_cur = np.convolve(phi_prev, g_up)
        psi_j = -phi_cur.copy()
        psi_j[: phi_prev.size] += phi_prev
        norms[j - 1] = math.sqrt(float(neumaier_sum_fp64(psi_j * psi_j)))
        phi_prev = phi_cur
    return norms


def _sureshrink_threshold_1d_fp64(abs_u: np.ndarray, *, hybrid: bool) -> float:
    """Donoho & Johnstone (1995) SureShrink threshold on unit-noise-variance ``|u|``."""
    n = int(abs_u.size)
    if n < 2:
        return 0.0
    univ = math.sqrt(2.0 * math.log(float(n)))
    if hybrid:
        # Donoho & Johnstone (1995) Eq. (21): (1/n) * sum(u_i^2 - 1) vs (log2 n)^(3/2) / sqrt(n)
        energy_excess = float(neumaier_sum_fp64(abs_u * abs_u - 1.0)) / float(n)
        sparsity_crit = (math.log2(float(n)) ** 1.5) / math.sqrt(float(n))
        if energy_excess <= sparsity_crit:
            return univ
    s = np.sort(abs_u)
    s2 = s * s
    # SURE(t_k) = (n - 2*(k+1) + sum_{i<=k} s_i^2 + (n - k - 1) * s_k^2) / n
    csum = np.cumsum(s2, dtype=np.float64)
    k_idx = np.arange(n, dtype=np.float64)
    rem = float(n) - k_idx - 1.0
    risk = float(n) - 2.0 * (k_idx + 1.0) + csum + rem * s2
    best_k = int(np.argmin(risk))
    return float(min(s[best_k], univ))


def _causal_modwt_1d_fp64(
    x: np.ndarray,
    valid: np.ndarray,
    g_tilde: np.ndarray,
    detail_norms: np.ndarray,
    *,
    n_levels: int,
    mad_window: int,
    threshold_rule: str,
    preserve_jumps: bool,
    jump_z_threshold: float,
    rel_floor: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Strictly left-sided causal a-trous wavelet denoising for a single 1D series."""
    t_len = int(x.size)
    details = np.zeros((n_levels, t_len), dtype=np.float64)
    thresh_details = np.zeros((n_levels, t_len), dtype=np.float64)
    noise_stds = np.zeros((n_levels, t_len), dtype=np.float64)
    thresholds = np.zeros((n_levels, t_len), dtype=np.float64)
    approx = np.zeros(t_len, dtype=np.float64)
    smooth_out = np.zeros(t_len, dtype=np.float64)
    denoised_out = np.zeros(t_len, dtype=np.float64)
    resid_out = np.zeros(t_len, dtype=np.float64)
    jump_z = np.zeros(t_len, dtype=np.float64)
    jump_mask = np.zeros(t_len, dtype=np.bool_)

    if t_len == 0 or not bool(np.any(valid)):
        return (
            denoised_out,
            smooth_out,
            details,
            thresh_details,
            approx,
            resid_out,
            jump_z,
            jump_mask,
            noise_stds,
            thresholds,
        )

    # Causal carry-forward fill strictly from left (first valid starts series; pre-start = 0)
    first_v = int(np.flatnonzero(valid)[0])
    c_prev = np.zeros(t_len, dtype=np.float64)
    last_val = float(x[first_v])
    for t in range(first_v, t_len):
        if valid[t]:
            last_val = float(x[t])
        c_prev[t] = last_val

    # Anchor-shifted strictly left-sided a-trous cascade (zero right-side tap!)
    # Subtract c_prev[t] inside each tap so DC passes with literal 0.0 cancellation error.
    # Row-local 1/8 scaling activates ONLY on rows whose own causal taps exceed 1e300,
    # keeping bit-for-bit identical 0.000e+00 prefix causality on all normal rows.
    tap_len = int(g_tilde.size)
    idx_base = np.arange(t_len, dtype=np.int64)
    for j in range(1, n_levels + 1):
        step = 1 << (j - 1)
        big_row = np.abs(c_prev) > 1e300
        for tap_i in range(1, tap_len):
            lag = tap_i * step
            src_idx = np.maximum(first_v, idx_base - lag)
            big_row |= np.abs(c_prev[src_idx]) > 1e300
        delta_acc = np.zeros(t_len, dtype=np.float64)
        if not bool(np.any(big_row)):
            for tap_i in range(1, tap_len):
                lag = tap_i * step
                src_idx = np.maximum(first_v, idx_base - lag)
                delta_acc += g_tilde[tap_i] * (c_prev[src_idx] - c_prev)
            c_cur = c_prev + delta_acc
            w_j = c_prev - c_cur
        else:
            scale_dn = np.where(big_row, 0.125, 1.0)
            c_sc = c_prev * scale_dn
            for tap_i in range(1, tap_len):
                lag = tap_i * step
                src_idx = np.maximum(first_v, idx_base - lag)
                delta_acc += g_tilde[tap_i] * (c_prev[src_idx] * scale_dn - c_sc)
            c_cur_s = c_sc + delta_acc
            w_j_s = c_sc - c_cur_s
            c_cur = np.where(
                big_row,
                np.clip(_safe_ldexp_arr(c_cur_s, 3), -_FP64_SAFE_MAX, _FP64_SAFE_MAX),
                c_cur_s,
            )
            w_j = np.where(
                big_row,
                np.clip(_safe_ldexp_arr(w_j_s, 3), -_FP64_SAFE_MAX, _FP64_SAFE_MAX),
                w_j_s,
            )
        if first_v > 0:
            c_cur[:first_v] = 0.0
            w_j[:first_v] = 0.0
        details[j - 1] = w_j
        c_prev = c_cur
    approx[:] = c_prev

    # Running strictly causal magnitude scale (only depends on 0..t -> 0.000e+00 future drift!)
    abs_active = np.where(valid, np.abs(x), 0.0)
    causal_scale = np.maximum.accumulate(abs_active)

    # Strictly causal fine-scale MAD white-noise sigma_t and scale-adaptive soft thresholding
    w1 = details[0]
    norm1 = max(float(detail_norms[0]), 1e-15)
    for t in range(first_v, t_len):
        if not valid[t]:
            continue
        w_start = max(first_v, t - mad_window + 1)
        # Dyadic-scale trailing window of w1 strictly on [w_start : t + 1]
        seg1 = w1[w_start : t + 1]
        m1 = float(np.max(np.abs(seg1)))
        e1 = _dyadic_exp_from_max_abs(m1)
        if m1 > 0.0:
            sig1_s = _robust_mad_sigma_1d_fp64(_safe_ldexp_arr(seg1, -e1))
            white_sigma_t = min(_safe_ldexp(sig1_s / norm1, e1), _FP64_SAFE_MAX)
        else:
            white_sigma_t = 0.0

        c_floor = rel_floor * float(causal_scale[t])
        max_abs_z = 0.0
        signed_z = 0.0
        c_j_t = float(approx[t])
        x_t = float(x[t])
        row_big = (
            abs(c_j_t) > 1e300 or abs(x_t) > 1e300 or float(np.max(np.abs(details[:, t]))) > 1e300
        )
        smooth_sum = 0.0
        jump_sum = 0.0

        for j in range(n_levels):
            wj_t = float(details[j, t])
            seg_j = details[j, w_start : t + 1]
            # Scale-matched noise std combining white-noise propagation & level-local causal MAD
            mj = float(np.max(np.abs(seg_j)))
            ej = _dyadic_exp_from_max_abs(mj)
            sig_local = (
                min(
                    _safe_ldexp(_robust_mad_sigma_1d_fp64(_safe_ldexp_arr(seg_j, -ej)), ej),
                    _FP64_SAFE_MAX,
                )
                if mj > 0.0
                else 0.0
            )
            dn_j = float(detail_norms[j])
            sig_prop = (
                _FP64_SAFE_MAX
                if dn_j > 1.0 and white_sigma_t > _FP64_SAFE_MAX / dn_j
                else white_sigma_t * dn_j
            )
            # Fine levels track propagated white noise; coarse levels cap at level MAD
            sig_j = (
                sig_prop
                if j == 0
                else min(max(sig_prop, 0.5 * sig_local), max(sig_local, sig_prop))
            )
            sig_j_safe = max(sig_j, c_floor)
            noise_stds[j, t] = sig_j

            # Centered jump-shock z-score strictly using trailing [w_start : t] excluding bar t
            # so constant detail offsets on linear ramps yield z == 0.0 instead of false alarms.
            abs_z_j = 0.0
            if seg_j.size >= 4:
                prev_seg = seg_j[:-1]
                med_prev = _safe_median_1d_fp64(prev_seg)
                mp = float(np.max(np.abs(prev_seg)))
                ep = _dyadic_exp_from_max_abs(mp)
                sig_prev = (
                    min(
                        _safe_ldexp(_robust_mad_sigma_1d_fp64(_safe_ldexp_arr(prev_seg, -ep)), ep),
                        _FP64_SAFE_MAX,
                    )
                    if mp > 0.0
                    else 0.0
                )
                z_denom = max(sig_prev, sig_j_safe)
                if z_denom > 0.0:
                    dev_j = _safe_diff_scaled_fp64(wj_t, med_prev, 0)
                    if math.isfinite(dev_j):
                        zj = dev_j / z_denom
                    else:
                        ed_j = _dyadic_exp_from_max_abs(max(abs(wj_t), abs(med_prev)))
                        dev_s = _safe_diff_scaled_fp64(wj_t, med_prev, ed_j)
                        den_s = _safe_ldexp(z_denom, -ed_j)
                        zj = dev_s / den_s if den_s > 0.0 else math.copysign(1e12, dev_s)
                    if not math.isfinite(zj):
                        zj = math.copysign(_FP64_SAFE_MAX, zj)
                    abs_z_j = abs(zj)
                    if abs_z_j > max_abs_z:
                        max_abs_z = abs_z_j
                        signed_z = zj
            else:
                z_denom = sig_j_safe

            w_eff = int(seg_j.size)
            if sig_j_safe <= 0.0 or w_eff < 3:
                tau_j = 0.0
            else:
                # Compute threshold in dyadic-normalized coordinates (exact positive homogeneity!)
                es = _dyadic_exp_from_max_abs(max(mj, sig_j_safe))
                seg_n = _safe_ldexp_arr(seg_j, -es)
                sig_n = _safe_ldexp(sig_j_safe, -es)
                univ_n = sig_n * math.sqrt(2.0 * math.log(float(w_eff)))
                if threshold_rule == "bayes_shrink":
                    var_y = float(neumaier_sum_fp64(seg_n * seg_n)) / float(w_eff)
                    var_n = sig_n * sig_n
                    var_x = max(var_y - var_n, 0.0)
                    if var_x <= 1e-24 * max(var_n, 1e-300):
                        tau_n = univ_n
                    else:
                        tau_n = min(var_n / math.sqrt(var_x), univ_n)
                elif sig_n <= 0.0:
                    tau_n = univ_n
                else:
                    # Masked pre-capped divide eliminates binary64 overflow on subnormal sig_n
                    abs_seg_n = np.abs(seg_n)
                    cap_lim = 1e140 * sig_n
                    safe_div = abs_seg_n < cap_lim
                    abs_u = np.full(abs_seg_n.shape, 1e140, dtype=np.float64)
                    if bool(np.any(safe_div)):
                        abs_u[safe_div] = abs_seg_n[safe_div] / sig_n
                    tau_u = _sureshrink_threshold_1d_fp64(
                        abs_u, hybrid=(threshold_rule == "hybrid_sure")
                    )
                    tau_n = tau_u * sig_n
                tau_j = min(_safe_ldexp(tau_n, es), _FP64_SAFE_MAX)

            thresholds[j, t] = tau_j
            abs_w = abs(wj_t)
            w_soft = math.copysign(max(abs_w - tau_j, 0.0), wj_t)
            if preserve_jumps and z_denom > 0.0 and abs_z_j > jump_z_threshold:
                # Smooth firm-threshold ramp between jump_z and 2*jump_z preserves genuine crashes!
                blend = min(1.0, (abs_z_j - jump_z_threshold) / max(jump_z_threshold, 1e-12))
                w_keep = w_soft + blend * (wj_t - w_soft)
            else:
                w_keep = w_soft
            thresh_details[j, t] = w_keep
            if row_big:
                smooth_sum += _safe_ldexp(w_soft, -5)
                jump_sum += _safe_ldexp(w_keep, -5)
            else:
                smooth_sum += w_soft
                jump_sum += w_keep

        jump_z[t] = signed_z
        jump_mask[t] = max_abs_z >= jump_z_threshold
        if row_big:
            c_sc_t = _safe_ldexp(c_j_t, -5)
            s_val = _safe_ldexp(c_sc_t + smooth_sum, 5)
            d_val = _safe_ldexp(c_sc_t + jump_sum, 5)
            if not math.isfinite(s_val):
                s_val = math.copysign(_FP64_SAFE_MAX, s_val)
            if not math.isfinite(d_val):
                d_val = math.copysign(_FP64_SAFE_MAX, d_val)
            r_val = _safe_diff_scaled_fp64(x_t, d_val, 0)
            if not math.isfinite(r_val):
                r_val = math.copysign(_FP64_SAFE_MAX, r_val)
            smooth_out[t] = s_val
            denoised_out[t] = d_val
            resid_out[t] = r_val
        else:
            smooth_out[t] = c_j_t + smooth_sum
            d_val = c_j_t + jump_sum
            denoised_out[t] = d_val
            resid_out[t] = x_t - d_val

    return (
        denoised_out,
        smooth_out,
        details,
        thresh_details,
        approx,
        resid_out,
        jump_z,
        jump_mask,
        noise_stds,
        thresholds,
    )


def causal_modwt_bayes_shrink_fp64(
    signal: Any,
    *,
    era_tags: Any | None = None,
    fm8_partition_ids: Any | None = None,
    timestamps_ns: Any | None = None,
    data_mode: DataMode | str | int = DataMode.MODE_A_PRE2024,
    allow_pre_1926: bool = False,
    wavelet: Literal["haar", "d4", "db4", "sym4"] = "sym4",
    n_levels: int = 4,
    mad_window: int = 32,
    threshold_rule: Literal["bayes_shrink", "sure_shrink", "hybrid_sure"] = "bayes_shrink",
    preserve_jumps: bool = True,
    jump_z_threshold: float = 4.0,
    rel_floor: float = 1e-12,
    enabled: bool = True,
) -> CausalMODWTResult:
    """Strictly backward-causal left-sided a-trous / MODWT multi-resolution wavelet denoiser.

    Guarantees:
    - **Zero right-side taps** (literal ``0.000e+00`` future-mutation drift).
    - **Exact causal reconstruction** ``approx_coarse + sum_j detail_levels[j] == signal``.
    - **Exact tail preservation**: exposes ``jump_shock_zscore`` & ``jump_shock_mask`` and
      optionally blends genuine crash shocks above ``jump_z_threshold * sigma_{j,t}``.
    - **Dyadic positive homogeneity** across ``[1e-12, 1e150]`` via relative floor and
      per-window ``frexp``/``ldexp`` scaling.
    """
    is_enabled = _require_strict_bool(enabled, "enabled")
    pres_jumps = _require_strict_bool(preserve_jumps, "preserve_jumps")
    pre_1926 = _require_strict_bool(allow_pre_1926, "allow_pre_1926")
    _require_str_choice(wavelet, "wavelet", ("haar", "d4", "db4", "sym4"))
    _require_str_choice(
        threshold_rule, "threshold_rule", ("bayes_shrink", "sure_shrink", "hybrid_sure")
    )
    j_levels = _require_strict_int(n_levels, "n_levels", min_value=1, max_value=12)
    m_win = _require_strict_int(mad_window, "mad_window", min_value=4)
    jz = _require_finite_float(jump_z_threshold, "jump_z_threshold", strictly_positive=True)
    r_floor = _require_finite_float(rel_floor, "rel_floor", min_value=0.0, max_value=1e-2)
    mode = _coerce_data_mode(data_mode)

    arr = _as_strict_fp64_array(signal, "signal", allowed_ndims=(1, 2))
    was_1d = arr.ndim == 1
    x2 = arr[:, None] if was_1d else arr
    t_len, n_cols = x2.shape
    part_ids_m = (
        _validate_fm8_partitions_1d(fm8_partition_ids, n_cols)
        if fm8_partition_ids is not None
        else None
    )
    tags = _validate_era_tags(era_tags, arr.shape, "era_tags")
    tags2 = tags[:, None] if was_1d else tags
    if part_ids_m is not None and bool(np.any(part_ids_m == -1)):
        tags2 = tags2.copy()
        tags2[:, part_ids_m == -1] = AVAIL_ERA_ABSENT
    if timestamps_ns is not None:
        _validate_timestamps_ns(
            timestamps_ns,
            name="timestamps_ns",
            data_mode=mode,
            expected_shape=(t_len,),
            allow_pre_1926=pre_1926,
        )

    valid2 = (tags2 != AVAIL_ERA_ABSENT) & np.isfinite(x2)
    if not is_enabled:
        z_lvl = np.zeros((j_levels, *arr.shape), dtype=np.float64)
        return CausalMODWTResult(
            denoised_signal=arr.copy(),
            smooth_denoised_signal=arr.copy(),
            detail_levels=z_lvl,
            thresholded_details=z_lvl.copy(),
            approx_coarse=arr.copy(),
            residual_noise=np.zeros_like(arr),
            jump_shock_zscore=np.zeros_like(arr),
            jump_shock_mask=np.zeros(arr.shape, dtype=np.bool_),
            noise_std_levels=z_lvl.copy(),
            thresholds_levels=z_lvl.copy(),
            valid_mask=valid2[:, 0] if was_1d else valid2,
            wavelet=wavelet,
            threshold_rule=threshold_rule,
            n_levels=j_levels,
            enabled=False,
        )

    g_tilde, _ = get_modwt_filter_bank_fp64(wavelet)
    detail_norms = _atrous_effective_detail_norms_fp64(g_tilde, j_levels)

    den_out = np.zeros((t_len, n_cols), dtype=np.float64)
    smo_out = np.zeros((t_len, n_cols), dtype=np.float64)
    det_out = np.zeros((j_levels, t_len, n_cols), dtype=np.float64)
    tdet_out = np.zeros((j_levels, t_len, n_cols), dtype=np.float64)
    app_out = np.zeros((t_len, n_cols), dtype=np.float64)
    res_out = np.zeros((t_len, n_cols), dtype=np.float64)
    jz_out = np.zeros((t_len, n_cols), dtype=np.float64)
    jm_out = np.zeros((t_len, n_cols), dtype=np.bool_)
    ns_out = np.zeros((j_levels, t_len, n_cols), dtype=np.float64)
    th_out = np.zeros((j_levels, t_len, n_cols), dtype=np.float64)

    for col in range(n_cols):
        (
            den_out[:, col],
            smo_out[:, col],
            det_out[:, :, col],
            tdet_out[:, :, col],
            app_out[:, col],
            res_out[:, col],
            jz_out[:, col],
            jm_out[:, col],
            ns_out[:, :, col],
            th_out[:, :, col],
        ) = _causal_modwt_1d_fp64(
            x2[:, col],
            valid2[:, col],
            g_tilde,
            detail_norms,
            n_levels=j_levels,
            mad_window=m_win,
            threshold_rule=threshold_rule,
            preserve_jumps=pres_jumps,
            jump_z_threshold=jz,
            rel_floor=r_floor,
        )

    if was_1d:
        return CausalMODWTResult(
            denoised_signal=den_out[:, 0],
            smooth_denoised_signal=smo_out[:, 0],
            detail_levels=det_out[:, :, 0],
            thresholded_details=tdet_out[:, :, 0],
            approx_coarse=app_out[:, 0],
            residual_noise=res_out[:, 0],
            jump_shock_zscore=jz_out[:, 0],
            jump_shock_mask=jm_out[:, 0],
            noise_std_levels=ns_out[:, :, 0],
            thresholds_levels=th_out[:, :, 0],
            valid_mask=valid2[:, 0],
            wavelet=wavelet,
            threshold_rule=threshold_rule,
            n_levels=j_levels,
            enabled=True,
        )
    return CausalMODWTResult(
        denoised_signal=den_out,
        smooth_denoised_signal=smo_out,
        detail_levels=det_out,
        thresholded_details=tdet_out,
        approx_coarse=app_out,
        residual_noise=res_out,
        jump_shock_zscore=jz_out,
        jump_shock_mask=jm_out,
        noise_std_levels=ns_out,
        thresholds_levels=th_out,
        valid_mask=valid2,
        wavelet=wavelet,
        threshold_rule=threshold_rule,
        n_levels=j_levels,
        enabled=True,
    )


# ---------------------------------------------------------------------------
# Innovation 3: Heavy-Tail Student-t / Huber Robust Kalman State-Space Filter
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CausalHuberKalmanResult:
    """Outputs of ``causal_huber_kalman_state_space_fp64``."""

    filtered_level: np.ndarray
    filtered_drift: np.ndarray
    standardized_innovation: np.ndarray
    pred_std: np.ndarray
    robust_weight: np.ndarray
    shock_flag: np.ndarray
    residual_noise: np.ndarray
    state_cov_trace: np.ndarray
    min_cov_eigenvalue: np.ndarray
    valid_mask: np.ndarray
    robust_mode: str
    enabled: bool


def _robust_kalman_weight(z_abs: float, *, mode: str, df_nu: float, huber_delta: float) -> float:
    if z_abs > 1e150:
        return 0.0
    if mode == "student_t":
        # Roth, Ozkan & Gustafsson (2013) exact Student-t variational/EM precision weight
        return (df_nu + 1.0) / (df_nu + z_abs * z_abs)
    if mode == "huber":
        # Huber (1964) / Masreliez-Martin (1977) M-estimator IRLS weight
        return 1.0 if z_abs <= huber_delta else (huber_delta / z_abs)
    # yaad_hybrid: flat unbiased Gaussian core + C^0-continuous quadratic Student-t tail gate
    # (evaluates to exact 1.0 at |z| == huber_delta and decreases smoothly for |z| > huber_delta)
    if z_abs <= huber_delta:
        return 1.0
    excess = z_abs - huber_delta
    return df_nu / (df_nu + excess * excess)


def _kalman_1d_fp64(
    y: np.ndarray,
    tags: np.ndarray,
    ages: np.ndarray,
    *,
    process_to_obs_ratio: float,
    level_jitter_ratio: float,
    drift_damping: float,
    robust_mode: str,
    df_nu: float,
    huber_delta: float,
    min_robust_weight: float,
    shock_z_threshold: float,
    scale_ewma_alpha: float,
    stale_tau: float,
    scale_window: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """2-state damped local-linear-trend Joseph-form robust Kalman filter with dyadic scaling."""
    t_len = int(y.size)
    level_out = np.zeros(t_len, dtype=np.float64)
    drift_out = np.zeros(t_len, dtype=np.float64)
    z_out = np.zeros(t_len, dtype=np.float64)
    pstd_out = np.zeros(t_len, dtype=np.float64)
    w_out = np.zeros(t_len, dtype=np.float64)
    shock_out = np.zeros(t_len, dtype=np.bool_)
    resid_out = np.zeros(t_len, dtype=np.float64)
    tr_out = np.zeros(t_len, dtype=np.float64)
    mineig_out = np.zeros(t_len, dtype=np.float64)

    valid = (tags != AVAIL_ERA_ABSENT) & np.isfinite(y)
    if t_len == 0 or not bool(np.any(valid)):
        return (
            level_out,
            drift_out,
            z_out,
            pstd_out,
            w_out,
            shock_out,
            resid_out,
            tr_out,
            mineig_out,
        )

    initialized = False
    exp_s = 0
    anchor = 0.0
    ell = 0.0
    vel = 0.0
    p00 = 1.0
    p01 = 0.0
    p11 = 0.1
    r_var = 1.0
    has_scale = False
    last_valid_y = 0.0
    diff_hist: list[float] = []
    phi = drift_damping
    q_ratio = process_to_obs_ratio
    q_lvl = level_jitter_ratio

    for t in range(t_len):
        is_obs = bool(valid[t])
        if not initialized:
            if not is_obs:
                continue
            y_t = float(y[t])
            anchor = y_t
            last_valid_y = y_t
            exp_s = _dyadic_exp_from_max_abs(abs(y_t))
            ell = 0.0
            vel = 0.0
            r_var = 1.0
            p00 = 1.0
            p01 = 0.0
            p11 = 0.25
            initialized = True
            level_out[t] = y_t
            drift_out[t] = 0.0
            z_out[t] = 0.0
            pstd_out[t] = 0.0
            w_out[t] = _freshness_factor_fp64(int(tags[t]), float(ages[t]), stale_tau)
            shock_out[t] = False
            resid_out[t] = 0.0
            tr_out[t] = _safe_ldexp(p00 + p11, 2 * exp_s)
            mineig_out[t] = _safe_ldexp(p11, 2 * exp_s)
            continue

        # Dynamically rescale exponent strictly causally if current observation magnitude grows
        if is_obs:
            y_t = float(y[t])
            cur_mag = max(abs(y_t), abs(anchor))
            y_diff_raw = _safe_diff_scaled_fp64(y_t, anchor, exp_s) if cur_mag > 0.0 else 0.0
            if not math.isfinite(y_diff_raw) or abs(y_diff_raw) > 1e12:
                new_exp = _dyadic_exp_from_max_abs(cur_mag)
                delta_e = new_exp - exp_s
                if delta_e != 0:
                    ell = _safe_ldexp(ell, -delta_e)
                    vel = _safe_ldexp(vel, -delta_e)
                    p00 = min(max(_safe_ldexp(p00, -2 * delta_e), 1e-30), 1e100)
                    p11 = min(max(_safe_ldexp(p11, -2 * delta_e), 1e-30), 1e100)
                    p_lim = 0.999 * math.sqrt(p00 * p11)
                    p01 = max(min(_safe_ldexp(p01, -2 * delta_e), p_lim), -p_lim)
                    r_var = min(max(_safe_ldexp(r_var, -2 * delta_e), 1e-30), 1e100)
                    diff_hist = [_safe_ldexp(d, -delta_e) for d in diff_hist]
                    exp_s = new_exp

            # On first non-zero causal difference, lock scale to actual step magnitude
            step_s = _safe_diff_scaled_fp64(y_t, last_valid_y, exp_s)
            last_valid_y = y_t
            if abs(step_s) > 0.0:
                if not has_scale:
                    # Rescale dyadic frame so |step_s| ~ O(1) across subnormals..1e308!
                    e_step = _dyadic_exp_from_max_abs(abs(step_s))
                    if e_step != 0:
                        ell = _safe_ldexp(ell, -e_step)
                        vel = _safe_ldexp(vel, -e_step)
                        exp_s += e_step
                        step_s = _safe_ldexp(step_s, -e_step)
                    r_var = max(0.5 * step_s * step_s, 1e-30)
                    p00 = r_var
                    p01 = 0.0
                    p11 = max(0.1 * r_var, 1e-30)
                    has_scale = True
                diff_hist.append(step_s)
                if len(diff_hist) > scale_window:
                    diff_hist.pop(0)
                if len(diff_hist) >= 4:
                    mad_sig = _robust_mad_sigma_1d_fp64(np.asarray(diff_hist, dtype=np.float64))
                    if mad_sig > 0.0:
                        # For white obs noise sigma: std(y_t - y_{t-1}) = sqrt(2) * sigma
                        target_r = min(0.5 * mad_sig * mad_sig, 1e100)
                        r_var = max(
                            (1.0 - scale_ewma_alpha) * r_var + scale_ewma_alpha * target_r,
                            1e-30,
                        )

        # Process noise covariance Q (continuous white-noise acceleration + level jitter)
        q_scale = q_ratio * r_var
        q00 = q_scale * (1.0 / 3.0 + q_lvl)
        q01 = q_scale * 0.5
        q11 = q_scale

        # Predict step: F = [[1, 1], [0, phi]]
        ell_pred = ell + vel
        vel_pred = phi * vel
        fp00 = p00 + p01
        fp01 = p01 + p11
        p00_p = fp00 + fp01 + q00
        p01_p = phi * fp01 + q01
        p11_p = phi * phi * p11 + q11
        p00_p = max(p00_p, max(1e-30 * r_var, 1e-300))
        p11_p = max(p11_p, max(1e-30 * r_var, 1e-300))

        if not is_obs:
            # Explicit NaN / ERA_ABSENT=-1 -> PURE predict-only step (expanding covariance!)
            ell = ell_pred
            vel = vel_pred
            p00, p01, p11 = p00_p, p01_p, p11_p
            s_nom = max(p00_p + r_var, 0.0)
            lvl_p = _anchor_add_ldexp_fp64(anchor, ell, exp_s)
            level_out[t] = lvl_p if math.isfinite(lvl_p) else math.copysign(_FP64_SAFE_MAX, lvl_p)
            drf_p = _safe_ldexp(vel, exp_s)
            drift_out[t] = drf_p if math.isfinite(drf_p) else math.copysign(_FP64_SAFE_MAX, drf_p)
            z_out[t] = 0.0
            pstd_out[t] = (
                min(_safe_ldexp(math.sqrt(s_nom), exp_s), _FP64_SAFE_MAX) if has_scale else 0.0
            )
            w_out[t] = 0.0
            shock_out[t] = False
            resid_out[t] = 0.0
            tr_val = p00 + p11
            disc = math.sqrt(max((p00 - p11) * (p00 - p11) + 4.0 * p01 * p01, 0.0))
            tr_out[t] = _safe_ldexp(tr_val, 2 * exp_s)
            mineig_out[t] = _safe_ldexp(0.5 * (tr_val - disc), 2 * exp_s)
            continue

        y_s = _safe_diff_scaled_fp64(y_t, anchor, exp_s)
        innov = y_s - ell_pred
        if not has_scale:
            # Constant prefix so far (y_t == anchor)
            level_out[t] = y_t
            drift_out[t] = 0.0
            z_out[t] = 0.0
            pstd_out[t] = 0.0
            w_out[t] = _freshness_factor_fp64(int(tags[t]), float(ages[t]), stale_tau)
            shock_out[t] = False
            resid_out[t] = 0.0
            tr_out[t] = 0.0
            mineig_out[t] = 0.0
            continue

        # STALE_PIT (0) inflates observation variance smoothly by exp(+age / stale_tau)
        tag_t = int(tags[t])
        if tag_t == AVAIL_STALE_PIT:
            age_t = float(ages[t])
            stale_mult = math.exp(40.0 if age_t >= 40.0 * stale_tau else (age_t / stale_tau))
        else:
            stale_mult = 1.0
        r_eff = r_var * stale_mult

        s_nom = max(p00_p + r_eff, 1e-300)
        p_std_s = math.sqrt(s_nom)
        z_t = innov / p_std_s
        z_abs = abs(z_t)
        w_rob = _robust_kalman_weight(z_abs, mode=robust_mode, df_nu=df_nu, huber_delta=huber_delta)
        w_clamped = max(min(w_rob, 1.0), min_robust_weight)
        r_star = r_eff / w_clamped

        s_star = max(p00_p + r_star, 1e-300)
        k0 = p00_p / s_star
        k1 = p01_p / s_star

        ell = ell_pred + k0 * innov
        vel = vel_pred + k1 * innov

        # Exact Joseph-form SPD covariance update: P = (I - K H) P_p (I - K H)^T + K R* K^T
        # With H = [1, 0]: A = [[1 - k0, 0], [-k1, 1]]
        a00 = 1.0 - k0
        a10 = -k1
        ap00 = a00 * p00_p
        ap01 = a00 * p01_p
        ap10 = a10 * p00_p + p01_p
        ap11 = a10 * p01_p + p11_p
        p00_n = ap00 * a00 + k0 * r_star * k0
        p01_n = ap00 * a10 + ap01 + k0 * r_star * k1
        p10_n = ap10 * a00 + k1 * r_star * k0
        p11_n = ap10 * a10 + ap11 + k1 * r_star * k1
        p00 = max(p00_n, 0.0)
        p01 = 0.5 * (p01_n + p10_n)
        p11 = max(p11_n, 0.0)

        lvl_real = _anchor_add_ldexp_fp64(anchor, ell, exp_s)
        if not math.isfinite(lvl_real):
            lvl_real = math.copysign(_FP64_SAFE_MAX, lvl_real)
        level_out[t] = lvl_real
        drf_real = _safe_ldexp(vel, exp_s)
        drift_out[t] = (
            drf_real if math.isfinite(drf_real) else math.copysign(_FP64_SAFE_MAX, drf_real)
        )
        z_out[t] = z_t
        pstd_out[t] = min(_safe_ldexp(p_std_s, exp_s), _FP64_SAFE_MAX)
        w_out[t] = w_clamped / stale_mult
        shock_out[t] = z_abs >= shock_z_threshold
        res_real = _safe_diff_scaled_fp64(y_t, lvl_real, 0)
        resid_out[t] = (
            res_real if math.isfinite(res_real) else math.copysign(_FP64_SAFE_MAX, res_real)
        )
        tr_val = p00 + p11
        disc = math.sqrt(max((p00 - p11) * (p00 - p11) + 4.0 * p01 * p01, 0.0))
        tr_out[t] = _safe_ldexp(tr_val, 2 * exp_s)
        mineig_out[t] = _safe_ldexp(0.5 * (tr_val - disc), 2 * exp_s)

    return level_out, drift_out, z_out, pstd_out, w_out, shock_out, resid_out, tr_out, mineig_out


def causal_huber_kalman_state_space_fp64(
    observations: Any,
    *,
    era_tags: Any | None = None,
    staleness_age: Any | None = None,
    fm8_partition_ids: Any | None = None,
    timestamps_ns: Any | None = None,
    data_mode: DataMode | str | int = DataMode.MODE_A_PRE2024,
    allow_pre_1926: bool = False,
    process_to_obs_ratio: float = 0.02,
    level_jitter_ratio: float = 0.25,
    drift_damping: float = 0.92,
    robust_mode: Literal["student_t", "huber", "yaad_hybrid"] = "student_t",
    df_nu: float = 4.0,
    huber_delta: float = 2.0,
    min_robust_weight: float = 1e-4,
    shock_z_threshold: float = 4.0,
    scale_ewma_alpha: float = 0.08,
    stale_tau: float = 5.0,
    scale_window: int = 32,
    enabled: bool = True,
) -> CausalHuberKalmanResult:
    """2-state damped local-linear-trend heavy-tail Student-t / Huber causal Kalman filter.

    Uses exact Joseph-form covariance updates (guaranteed SPD), strictly causal dyadic online
    rescaling (scale equivariance across ``[1e-12, 1e150]``), predict-only handling for ``NaN``
    and ``EraTag == -1``, and freshness-inflated observation variance for ``EraTag == 0``.
    """
    is_enabled = _require_strict_bool(enabled, "enabled")
    pre_1926 = _require_strict_bool(allow_pre_1926, "allow_pre_1926")
    _require_str_choice(robust_mode, "robust_mode", ("student_t", "huber", "yaad_hybrid"))
    q_ratio = _require_finite_float(
        process_to_obs_ratio, "process_to_obs_ratio", strictly_positive=True
    )
    q_lvl = _require_finite_float(level_jitter_ratio, "level_jitter_ratio", min_value=0.0)
    phi = _require_finite_float(
        drift_damping, "drift_damping", strictly_positive=True, max_value=1.0
    )
    nu = _require_finite_float(df_nu, "df_nu", strictly_positive=True)
    delta = _require_finite_float(huber_delta, "huber_delta", strictly_positive=True)
    w_min_r = _require_finite_float(
        min_robust_weight, "min_robust_weight", strictly_positive=True, max_value=1.0
    )
    shock_z = _require_finite_float(shock_z_threshold, "shock_z_threshold", strictly_positive=True)
    alpha_s = _require_finite_float(
        scale_ewma_alpha, "scale_ewma_alpha", strictly_positive=True, max_value=1.0
    )
    tau_s = _require_finite_float(stale_tau, "stale_tau", strictly_positive=True)
    s_win = _require_strict_int(scale_window, "scale_window", min_value=4)
    mode = _coerce_data_mode(data_mode)

    arr = _as_strict_fp64_array(observations, "observations", allowed_ndims=(1, 2))
    was_1d = arr.ndim == 1
    y2 = arr[:, None] if was_1d else arr
    t_len, n_cols = y2.shape
    part_ids_k = (
        _validate_fm8_partitions_1d(fm8_partition_ids, n_cols)
        if fm8_partition_ids is not None
        else None
    )
    tags = _validate_era_tags(era_tags, arr.shape, "era_tags")
    ages = _validate_staleness_ages(staleness_age, arr.shape, "staleness_age")
    tags2 = tags[:, None] if was_1d else tags
    if part_ids_k is not None and bool(np.any(part_ids_k == -1)):
        tags2 = tags2.copy()
        tags2[:, part_ids_k == -1] = AVAIL_ERA_ABSENT
    ages2 = ages[:, None] if was_1d else ages
    if timestamps_ns is not None:
        _validate_timestamps_ns(
            timestamps_ns,
            name="timestamps_ns",
            data_mode=mode,
            expected_shape=(t_len,),
            allow_pre_1926=pre_1926,
        )

    valid2 = (tags2 != AVAIL_ERA_ABSENT) & np.isfinite(y2)
    if not is_enabled:
        return CausalHuberKalmanResult(
            filtered_level=arr.copy(),
            filtered_drift=np.zeros_like(arr),
            standardized_innovation=np.zeros_like(arr),
            pred_std=np.zeros_like(arr),
            robust_weight=np.where(valid2[:, 0] if was_1d else valid2, 1.0, 0.0),
            shock_flag=np.zeros(arr.shape, dtype=np.bool_),
            residual_noise=np.zeros_like(arr),
            state_cov_trace=np.zeros_like(arr),
            min_cov_eigenvalue=np.zeros_like(arr),
            valid_mask=valid2[:, 0] if was_1d else valid2,
            robust_mode=robust_mode,
            enabled=False,
        )

    lvl = np.zeros((t_len, n_cols), dtype=np.float64)
    drf = np.zeros((t_len, n_cols), dtype=np.float64)
    z_in = np.zeros((t_len, n_cols), dtype=np.float64)
    pstd = np.zeros((t_len, n_cols), dtype=np.float64)
    w_r = np.zeros((t_len, n_cols), dtype=np.float64)
    shk = np.zeros((t_len, n_cols), dtype=np.bool_)
    res = np.zeros((t_len, n_cols), dtype=np.float64)
    trc = np.zeros((t_len, n_cols), dtype=np.float64)
    meig = np.zeros((t_len, n_cols), dtype=np.float64)

    for col in range(n_cols):
        (
            lvl[:, col],
            drf[:, col],
            z_in[:, col],
            pstd[:, col],
            w_r[:, col],
            shk[:, col],
            res[:, col],
            trc[:, col],
            meig[:, col],
        ) = _kalman_1d_fp64(
            y2[:, col],
            tags2[:, col],
            ages2[:, col],
            process_to_obs_ratio=q_ratio,
            level_jitter_ratio=q_lvl,
            drift_damping=phi,
            robust_mode=robust_mode,
            df_nu=nu,
            huber_delta=delta,
            min_robust_weight=w_min_r,
            shock_z_threshold=shock_z,
            scale_ewma_alpha=alpha_s,
            stale_tau=tau_s,
            scale_window=s_win,
        )

    if was_1d:
        return CausalHuberKalmanResult(
            filtered_level=lvl[:, 0],
            filtered_drift=drf[:, 0],
            standardized_innovation=z_in[:, 0],
            pred_std=pstd[:, 0],
            robust_weight=w_r[:, 0],
            shock_flag=shk[:, 0],
            residual_noise=res[:, 0],
            state_cov_trace=trc[:, 0],
            min_cov_eigenvalue=meig[:, 0],
            valid_mask=valid2[:, 0],
            robust_mode=robust_mode,
            enabled=True,
        )
    return CausalHuberKalmanResult(
        filtered_level=lvl,
        filtered_drift=drf,
        standardized_innovation=z_in,
        pred_std=pstd,
        robust_weight=w_r,
        shock_flag=shk,
        residual_noise=res,
        state_cov_trace=trc,
        min_cov_eigenvalue=meig,
        valid_mask=valid2,
        robust_mode=robust_mode,
        enabled=True,
    )


# ---------------------------------------------------------------------------
# Innovation 4: Heteroscedastic Microstructure Noise-Precision Loss Weighter
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CausalInverseNoiseWeightsResult:
    """Outputs of ``causal_inverse_noise_weights_fp64`` / ``_fp32``."""

    weights: np.ndarray
    composite_noise_var: np.ndarray
    gk_var: np.ndarray
    parkinson_var: np.ndarray
    roll_bounce_var: np.ndarray
    corwin_schultz_var: np.ndarray
    illiquidity_penalty: np.ndarray
    freshness_factor: np.ndarray
    valid_mask: np.ndarray
    normalize_mode: str
    enabled: bool


def _validate_ohlc_and_adv(
    *,
    shape: tuple[int, int],
    tags: np.ndarray,
    open_px: Any | None,
    high_px: Any | None,
    low_px: Any | None,
    adv_usd: Any | None,
    close_px: Any | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Validate optional 2D OHLC/ADV arrays (strict dtype, shape, pairing, envelope, positivity)."""

    def _opt_2d(raw: Any | None, nm: str) -> np.ndarray | None:
        if raw is None:
            return None
        out = _as_strict_fp64_array(raw, nm, allowed_ndims=(2,))
        if out.shape != shape:
            raise ValueError(f"{nm} shape {out.shape} != expected {shape}")
        return out

    o_arr = _opt_2d(open_px, "open_px")
    h_arr = _opt_2d(high_px, "high_px")
    l_arr = _opt_2d(low_px, "low_px")
    c_arr = _opt_2d(close_px, "close_px")
    adv_arr = _opt_2d(adv_usd, "adv_usd")
    if (h_arr is None) != (l_arr is None):
        raise ValueError("high_px and low_px must both be supplied or both be None")
    active = tags != AVAIL_ERA_ABSENT
    if h_arr is not None and l_arr is not None:
        fin_hl = active & np.isfinite(h_arr) & np.isfinite(l_arr)
        if bool(np.any(fin_hl & (h_arr < l_arr))):
            raise ValueError("OHLC inversion detected: high_px < low_px on active bars")
        if o_arr is not None:
            fin_ohl = fin_hl & np.isfinite(o_arr)
            if bool(np.any(fin_ohl & ((o_arr < l_arr) | (o_arr > h_arr)))):
                raise ValueError(
                    "OHLC inversion detected: open_px outside [low_px, high_px] on active bars"
                )
        if c_arr is not None:
            fin_chl = fin_hl & np.isfinite(c_arr)
            if bool(np.any(fin_chl & ((c_arr < l_arr) | (c_arr > h_arr)))):
                raise ValueError(
                    "OHLC inversion detected: close_px outside [low_px, high_px] on active bars"
                )
    for px_arr, px_nm in (
        (c_arr, "close_px"),
        (o_arr, "open_px"),
        (h_arr, "high_px"),
        (l_arr, "low_px"),
    ):
        if px_arr is not None and bool(np.any(active & np.isfinite(px_arr) & (px_arr <= 0.0))):
            raise ValueError(
                f"OHLC price violation: {px_nm} must be strictly positive (> 0.0) on active bars"
            )
    if adv_arr is not None:
        if bool(np.any(active & np.isfinite(adv_arr) & (adv_arr < 0.0))):
            raise ValueError("adv_usd must be non-negative (>= 0.0)")
    return o_arr, h_arr, l_arr, adv_arr


def _rolling_causal_mean_2d_fp64(vals: np.ndarray, mask: np.ndarray, window: int) -> np.ndarray:
    """Strictly causal trailing mean over masked entries in pure FP64."""
    t_len, n_cols = vals.shape
    out = np.zeros((t_len, n_cols), dtype=np.float64)
    for j in range(n_cols):
        for t in range(t_len):
            s = max(0, t - window + 1)
            m_seg = mask[s : t + 1, j]
            cnt = int(np.sum(m_seg))
            if cnt > 0:
                out[t, j] = float(neumaier_sum_fp64(vals[s : t + 1, j][m_seg])) / float(cnt)
    return out


def causal_inverse_noise_weights_fp64(
    close: Any,
    fm8_partition_ids: Any,
    *,
    open_px: Any | None = None,
    high_px: Any | None = None,
    low_px: Any | None = None,
    adv_usd: Any | None = None,
    era_tags: Any | None = None,
    staleness_age: Any | None = None,
    timestamps_ns: Any | None = None,
    data_mode: DataMode | str | int = DataMode.MODE_A_PRE2024,
    allow_pre_1926: bool = False,
    window: int = 20,
    w_min: float = 0.2,
    w_max: float = 3.0,
    normalize_mode: Literal["mean_one", "sum_to_one"] = "mean_one",
    coeff_gk: float = 0.35,
    coeff_parkinson: float = 0.15,
    coeff_roll: float = 0.25,
    coeff_cs: float = 0.25,
    illiq_lambda: float = 0.5,
    illiq_power: float = 0.5,
    stale_tau: float = 5.0,
    rel_var_floor: float = 0.05,
    adjust_overnight_cs: bool = True,
    enabled: bool = True,
) -> CausalInverseNoiseWeightsResult:
    """Per-``FM-8`` bounded inverse-noise precision weights for loss weighting across ``F1..F5``.

    Fuses strictly causal Garman-Klass (1980), Parkinson (1980), Roll (1984) bid-ask bounce,
    and backward 2-day Corwin-Schultz (2012) high-low spread variance estimators with per-``FM-8``
    ADV illiquidity penalty and tri-state ``EraTag`` freshness decay (``+1 -> 1.0``,
    ``0 -> exp(-age/tau)``, ``-1 -> 0.0``). Falls back gracefully to trailing log-return variance
    on close-only historical eras (e.g. 1926-1962 DS1).
    """
    is_enabled = _require_strict_bool(enabled, "enabled")
    adj_cs = _require_strict_bool(adjust_overnight_cs, "adjust_overnight_cs")
    pre_1926 = _require_strict_bool(allow_pre_1926, "allow_pre_1926")
    _require_str_choice(normalize_mode, "normalize_mode", ("mean_one", "sum_to_one"))
    win_len = _require_strict_int(window, "window", min_value=2)
    w_lo = _require_finite_float(w_min, "w_min", min_value=0.0)
    w_hi = _require_finite_float(w_max, "w_max", min_value=w_lo, strictly_positive=True)
    c_gk = _require_finite_float(coeff_gk, "coeff_gk", min_value=0.0)
    c_pk = _require_finite_float(coeff_parkinson, "coeff_parkinson", min_value=0.0)
    c_rl = _require_finite_float(coeff_roll, "coeff_roll", min_value=0.0)
    c_cs = _require_finite_float(coeff_cs, "coeff_cs", min_value=0.0)
    if c_gk + c_pk + c_rl + c_cs <= 0.0:
        raise ValueError("Sum of noise estimator coefficients must be > 0")
    lam_liq = _require_finite_float(illiq_lambda, "illiq_lambda", min_value=0.0)
    pow_liq = _require_finite_float(illiq_power, "illiq_power", min_value=0.0, max_value=2.0)
    tau_s = _require_finite_float(stale_tau, "stale_tau", strictly_positive=True)
    r_floor = _require_finite_float(rel_var_floor, "rel_var_floor", strictly_positive=True)
    mode = _coerce_data_mode(data_mode)

    c_arr = _as_strict_fp64_array(close, "close", allowed_ndims=(2,))
    t_len, n_assets = c_arr.shape
    part_ids = _validate_fm8_partitions_1d(fm8_partition_ids, n_assets)
    tags = _validate_era_tags(era_tags, (t_len, n_assets), "era_tags")
    if bool(np.any(part_ids == -1)):
        tags = tags.copy()
        tags[:, part_ids == -1] = AVAIL_ERA_ABSENT
    ages = _validate_staleness_ages(staleness_age, (t_len, n_assets), "staleness_age")
    if timestamps_ns is not None:
        _validate_timestamps_ns(
            timestamps_ns,
            name="timestamps_ns",
            data_mode=mode,
            expected_shape=(t_len,),
            allow_pre_1926=pre_1926,
        )

    o_arr, h_arr, l_arr, adv_arr = _validate_ohlc_and_adv(
        shape=(t_len, n_assets),
        tags=tags,
        open_px=open_px,
        high_px=high_px,
        low_px=low_px,
        adv_usd=adv_usd,
        close_px=c_arr,
    )

    valid_close = (tags != AVAIL_ERA_ABSENT) & np.isfinite(c_arr) & (c_arr > 0.0)
    fresh = np.where(tags == AVAIL_FRESH, 1.0, 0.0)
    stale_mask = tags == AVAIL_STALE_PIT
    if bool(np.any(stale_mask)):
        fresh = np.where(stale_mask, _safe_exp_neg_age_arr_fp64(ages, tau_s, stale_mask), fresh)
    fresh = np.where(valid_close, fresh, 0.0)

    zeros = np.zeros((t_len, n_assets), dtype=np.float64)
    ones = np.ones((t_len, n_assets), dtype=np.float64)
    if not is_enabled:
        w_id = np.where(valid_close, 1.0, 0.0)
        if normalize_mode == "sum_to_one":
            for pid in sorted(set(part_ids.tolist())):
                if pid == -1:
                    continue
                cols = np.flatnonzero(part_ids == pid)
                for t in range(t_len):
                    act = valid_close[t, cols]
                    cnt = int(np.sum(act))
                    if cnt > 0:
                        w_id[t, cols[act]] = 1.0 / float(cnt)
        return CausalInverseNoiseWeightsResult(
            weights=w_id,
            composite_noise_var=zeros.copy(),
            gk_var=zeros.copy(),
            parkinson_var=zeros.copy(),
            roll_bounce_var=zeros.copy(),
            corwin_schultz_var=zeros.copy(),
            illiquidity_penalty=ones.copy(),
            freshness_factor=fresh,
            valid_mask=valid_close,
            normalize_mode=normalize_mode,
            enabled=False,
        )

    # Exact overflow/underflow-proof log price ratios across [5e-324, 1.797e308] via frexp
    has_hl = h_arr is not None and l_arr is not None
    if has_hl:
        valid_hl = (
            valid_close
            & np.isfinite(h_arr)
            & np.isfinite(l_arr)
            & (h_arr > 0.0)
            & (l_arr > 0.0)
            & (h_arr >= l_arr)
        )
        hl_diff = np.maximum(_safe_log_ratio_arr_fp64(h_arr, l_arr, valid_hl), 0.0)
    else:
        valid_hl = np.zeros((t_len, n_assets), dtype=np.bool_)
        hl_diff = zeros.copy()

    # 1. Parkinson (1980) variance
    pk_bar = np.where(valid_hl, _PARKINSON_INV_DENOM * (hl_diff * hl_diff), 0.0)
    pk_var = _rolling_causal_mean_2d_fp64(pk_bar, valid_hl, win_len)

    # 2. Garman-Klass (1980) variance
    if o_arr is not None and has_hl:
        valid_ohlc = valid_hl & np.isfinite(o_arr) & (o_arr > 0.0)
        co_diff = _safe_log_ratio_arr_fp64(c_arr, o_arr, valid_ohlc)
        gk_bar = np.where(
            valid_ohlc,
            np.maximum(0.5 * hl_diff * hl_diff - _GK_COEFF * co_diff * co_diff, 0.0),
            0.0,
        )
        gk_var = _rolling_causal_mean_2d_fp64(gk_bar, valid_ohlc, win_len)
    else:
        valid_ohlc = np.zeros((t_len, n_assets), dtype=np.bool_)
        gk_var = pk_var.copy()

    # 3. Corwin-Schultz (2012) strictly backward 2-day (t-1, t) spread variance
    # Pure log-ratio coordinates relative to l1 (zero h/l or gap multiplication overflow!)
    cs_bar = np.zeros((t_len, n_assets), dtype=np.float64)
    valid_cs = np.zeros((t_len, n_assets), dtype=np.bool_)
    if has_hl and t_len >= 2:
        pair_ok = valid_hl[1:] & valid_hl[:-1]
        d1 = np.maximum(_safe_log_ratio_arr_fp64(h_arr[:-1], l_arr[:-1], pair_ok), 0.0)
        d2 = np.maximum(_safe_log_ratio_arr_fp64(h_arr[1:], l_arr[1:], pair_ok), 0.0)
        beta = d1 * d1 + d2 * d2
        if adj_cs:
            gap_up = pair_ok & (c_arr[:-1] < l_arr[1:])
            gap_dn = pair_ok & (c_arr[:-1] > h_arr[1:])
            log_g = _safe_log_ratio_arr_fp64(
                c_arr[:-1], l_arr[1:], gap_up
            ) + _safe_log_ratio_arr_fp64(c_arr[:-1], h_arr[1:], gap_dn)
        else:
            log_g = np.zeros(pair_ok.shape, dtype=np.float64)
        lh2 = _safe_log_ratio_arr_fp64(h_arr[1:], l_arr[:-1], pair_ok) + log_g
        ll2 = _safe_log_ratio_arr_fp64(l_arr[1:], l_arr[:-1], pair_ok) + log_g
        d_2d = np.where(pair_ok, np.maximum(np.maximum(d1, lh2) - np.minimum(0.0, ll2), 0.0), 0.0)
        gamma = d_2d * d_2d
        alpha_cs = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / _CS_DENOM - np.sqrt(gamma / _CS_DENOM)
        alpha_pos = np.clip(np.where(pair_ok, alpha_cs, 0.0), 0.0, 20.0)
        e_a = np.exp(alpha_pos)
        spread_cs = np.where(pair_ok, 2.0 * (e_a - 1.0) / (1.0 + e_a), 0.0)
        # Half-spread squared = implied bid-ask bounce variance
        cs_bar[1:] = 0.25 * spread_cs * spread_cs
        valid_cs[1:] = pair_ok
    cs_var = _rolling_causal_mean_2d_fp64(cs_bar, valid_cs, win_len)

    # 4. Roll (1984) bid-ask bounce implied variance: max(0, -Cov(r_tau, r_{tau-1}))
    log_ret = np.zeros((t_len, n_assets), dtype=np.float64)
    valid_ret = np.zeros((t_len, n_assets), dtype=np.bool_)
    if t_len >= 2:
        rok = valid_close[1:] & valid_close[:-1]
        log_ret[1:] = _safe_log_ratio_arr_fp64(c_arr[1:], c_arr[:-1], rok)
        valid_ret[1:] = rok

    roll_var = np.zeros((t_len, n_assets), dtype=np.float64)
    cc_var = np.zeros((t_len, n_assets), dtype=np.float64)
    for j in range(n_assets):
        for t in range(1, t_len):
            s = max(1, t - win_len + 1)
            r_seg = log_ret[s : t + 1, j]
            m_seg = valid_ret[s : t + 1, j]
            rf = r_seg[m_seg]
            if rf.size >= 2:
                cr, _, er, _ = _dyadic_anchor_center_1d_fp64(rf)
                cc_var[t, j] = min(
                    _safe_ldexp(float(neumaier_sum_fp64(cr * cr)) / float(rf.size - 1), 2 * er),
                    _FP64_SAFE_MAX,
                )
            # Adjacent valid pairs for lag-1 autocovariance
            if t - s >= 2:
                p_ok = m_seg[1:] & m_seg[:-1]
                np_ok = int(np.sum(p_ok))
                if np_ok >= 3:
                    r0 = r_seg[:-1][p_ok]
                    r1 = r_seg[1:][p_ok]
                    c0, _, e0, _ = _dyadic_anchor_center_1d_fp64(r0)
                    c1v, _, e1, _ = _dyadic_anchor_center_1d_fp64(r1)
                    cov1 = _safe_ldexp(
                        float(neumaier_sum_fp64(c0 * c1v)) / float(np_ok - 1), e0 + e1
                    )
                    if cov1 < 0.0:
                        roll_var[t, j] = min(-cov1, _FP64_SAFE_MAX)

    # Combine available estimators with automatic weight renormalization on close-only eras
    comp_base = np.zeros((t_len, n_assets), dtype=np.float64)
    for t in range(t_len):
        for j in range(n_assets):
            if not valid_close[t, j]:
                continue
            has_range = bool(valid_hl[t, j]) or (pk_var[t, j] > 0.0)
            has_gk = bool(valid_ohlc[t, j]) or (o_arr is not None and gk_var[t, j] > 0.0)
            if has_range:
                w_sum = c_pk + c_rl + c_cs + (c_gk if has_gk else 0.0)
                num = (
                    (c_gk * gk_var[t, j] if has_gk else 0.0)
                    + c_pk * pk_var[t, j]
                    + c_rl * roll_var[t, j]
                    + c_cs * cs_var[t, j]
                )
                v_est = num / w_sum if w_sum > 0.0 else cc_var[t, j]
                if v_est <= 0.0:
                    v_est = cc_var[t, j]
            else:
                # Close-only era (e.g. DS1 1926-1962): blend close-to-close var + Roll bounce
                v_est = cc_var[t, j] + roll_var[t, j]
            comp_base[t, j] = max(v_est, 0.0)

    # Strictly per-FM-8 ADV illiquidity penalty & bounded precision weight normalization
    illiq_pen = np.ones((t_len, n_assets), dtype=np.float64)
    comp_var = comp_base.copy()
    weights = np.zeros((t_len, n_assets), dtype=np.float64)

    for pid in sorted(set(part_ids.tolist())):
        if pid == -1:
            continue
        cols = np.flatnonzero(part_ids == pid)
        for t in range(t_len):
            act_local = np.flatnonzero(valid_close[t, cols])
            m_act = int(act_local.size)
            if m_act == 0:
                continue
            act_cols = cols[act_local]
            if adv_arr is not None and lam_liq > 0.0:
                adv_row = adv_arr[t, act_cols]
                adv_ok = np.isfinite(adv_row) & (adv_row > 0.0)
                if bool(np.any(adv_ok)):
                    adv_med = _safe_median_1d_fp64(adv_row[adv_ok])
                    adv_thresh = adv_med * 1e-6
                    max_pen_cap = 1e150
                    max_rp = 1e6**pow_liq
                    max_pen = (
                        max_pen_cap
                        if lam_liq >= (max_pen_cap - 1.0) / max_rp
                        else (1.0 + lam_liq * max_rp)
                    )
                    pen = np.ones(m_act, dtype=np.float64)
                    for k_i in range(m_act):
                        if adv_ok[k_i]:
                            a_k = float(adv_row[k_i])
                            ratio = 1e6 if a_k <= adv_thresh else min(adv_med / a_k, 1e6)
                            rp = ratio**pow_liq
                            if rp > 0.0 and lam_liq >= (max_pen_cap - 1.0) / rp:
                                pen[k_i] = max_pen_cap
                            else:
                                pen[k_i] = 1.0 + lam_liq * rp
                        else:
                            # Zero-volume / missing ADV gets the max capped penalty (monotone!)
                            pen[k_i] = max_pen
                    illiq_pen[t, act_cols] = pen
                    cb_row = comp_base[t, act_cols]
                    for k_i in range(m_act):
                        cb_k = float(cb_row[k_i])
                        p_k = float(pen[k_i])
                        if cb_k <= 0.0:
                            comp_var[t, act_cols[k_i]] = 0.0
                        elif cb_k >= _FP64_SAFE_MAX / p_k:
                            comp_var[t, act_cols[k_i]] = _FP64_SAFE_MAX
                        else:
                            comp_var[t, act_cols[k_i]] = cb_k * p_k

            v_row = comp_var[t, act_cols]
            f_row = fresh[t, act_cols]
            pos_v = v_row[v_row > 0.0]
            if pos_v.size > 0:
                med_v = _safe_median_1d_fp64(pos_v)
                eps_v = (
                    _FP64_SAFE_MAX
                    if (med_v > 0.0 and r_floor >= _FP64_SAFE_MAX / med_v)
                    else (r_floor * med_v)
                )
                # Dyadic ratio + 1e-300 floor prevents divide-by-zero / overflow warnings even on
                # extreme rel_var_floor=5e-324..1e-305 while preserving exact relative weighting!
                ev = _dyadic_exp_from_max_abs(max(float(np.max(v_row)), eps_v))
                denom_v = np.maximum(_safe_ldexp_arr(v_row, -ev) + _safe_ldexp(eps_v, -ev), 1e-300)
                raw_prec = f_row / denom_v
                max_rp = float(np.max(raw_prec))
                if max_rp > 1e200:
                    raw_prec = _safe_ldexp_arr(raw_prec, -_dyadic_exp_from_max_abs(max_rp))
            else:
                raw_prec = f_row.copy()

            target_sum = float(m_act) if normalize_mode == "mean_one" else 1.0
            weights[t, act_cols] = _project_box_sum_fp64(
                raw_prec, w_min=w_lo, w_max=w_hi, target_sum=target_sum
            )

    return CausalInverseNoiseWeightsResult(
        weights=weights,
        composite_noise_var=comp_var,
        gk_var=gk_var,
        parkinson_var=pk_var,
        roll_bounce_var=roll_var,
        corwin_schultz_var=cs_var,
        illiquidity_penalty=illiq_pen,
        freshness_factor=fresh,
        valid_mask=valid_close,
        normalize_mode=normalize_mode,
        enabled=True,
    )


def causal_inverse_noise_weights_fp32(
    close: Any,
    fm8_partition_ids: Any,
    **kwargs: Any,
) -> CausalInverseNoiseWeightsResult:
    """Pure IEEE ``FP32`` view of ``causal_inverse_noise_weights_fp64`` (upward FP64, #1934)."""
    res = causal_inverse_noise_weights_fp64(close, fm8_partition_ids, **kwargs)
    return CausalInverseNoiseWeightsResult(
        weights=_safe_fp64_to_fp32(res.weights),
        composite_noise_var=_safe_fp64_to_fp32(res.composite_noise_var),
        gk_var=_safe_fp64_to_fp32(res.gk_var),
        parkinson_var=_safe_fp64_to_fp32(res.parkinson_var),
        roll_bounce_var=_safe_fp64_to_fp32(res.roll_bounce_var),
        corwin_schultz_var=_safe_fp64_to_fp32(res.corwin_schultz_var),
        illiquidity_penalty=_safe_fp64_to_fp32(res.illiquidity_penalty),
        freshness_factor=_safe_fp64_to_fp32(res.freshness_factor),
        valid_mask=res.valid_mask,
        normalize_mode=res.normalize_mode,
        enabled=res.enabled,
    )


# ---------------------------------------------------------------------------
# Innovation 5: Empirical-Bayes James-Stein / Heteroscedastic SURE Shrinkage
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CausalJamesSteinResult:
    """Outputs of ``causal_james_stein_shrinkage_fp64``."""

    shrunk_values: np.ndarray
    shrinkage_factors: np.ndarray
    prior_mean: np.ndarray
    prior_variance: np.ndarray
    sure_risk_estimate: np.ndarray
    raw_risk_estimate: np.ndarray
    estimated_risk_ratio: np.ndarray
    valid_mask: np.ndarray
    method: str
    enabled: bool


def _shrink_cross_section_fp64(
    y: np.ndarray,
    v: np.ndarray,
    *,
    method: str,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
    """Dyadic scale-equivariant Empirical-Bayes shrinkage on one ``(m,)`` partition slice."""
    m = int(y.size)
    if m == 0:
        return y.copy(), np.empty(0, dtype=np.float64), 0.0, 0.0, 0.0, 0.0
    if m == 1:
        v0 = max(float(v[0]), 0.0)
        return y.copy(), np.ones(1, dtype=np.float64), float(y[0]), 0.0, v0, v0

    # Common dyadic scale across y - anchor and sqrt(v) without ever overflowing y**2 or v
    anchor = float(y[0])
    max_y_raw = float(np.max(np.abs(y)))
    if max_y_raw > 1e300:
        ey0 = _dyadic_exp_from_max_abs(max_y_raw)
        diff_tmp = np.ldexp(y, -ey0) - math.ldexp(anchor, -ey0)
        md_tmp = float(np.max(np.abs(diff_tmp)))
        max_dy_exp = (ey0 + _dyadic_exp_from_max_abs(md_tmp)) if md_tmp > 0.0 else -1022
    else:
        max_dy = float(np.max(np.abs(y - anchor)))
        max_dy_exp = _dyadic_exp_from_max_abs(max_dy) if max_dy > 0.0 else -1022

    max_v = float(np.max(np.maximum(v, 0.0)))
    max_sv_exp = (_dyadic_exp_from_max_abs(max_v) // 2) if max_v > 0.0 else -1022
    scale_exp = max(max_dy_exp, max_sv_exp)
    if max_v <= 0.0:
        if bool(np.all(y == anchor)):
            return y.copy(), np.ones(m, dtype=np.float64), anchor, 0.0, 0.0, 0.0
        _, anc_c, exp_c, mu_sc = _dyadic_anchor_center_1d_fp64(y)
        mu_raw = _anchor_add_ldexp_fp64(anc_c, mu_sc, exp_c)
        return y.copy(), np.ones(m, dtype=np.float64), mu_raw, 0.0, 0.0, 0.0

    if max_y_raw > 1e300:
        ey0 = _dyadic_exp_from_max_abs(max_y_raw)
        diff_tmp = np.ldexp(y, -ey0) - math.ldexp(anchor, -ey0)
        ys = _safe_ldexp_arr(diff_tmp, ey0 - scale_exp)
    else:
        ys = _safe_ldexp_arr(y - anchor, -scale_exp)
    vs = np.maximum(_safe_ldexp_arr(v, -2 * scale_exp), 0.0)
    pos_vs = vs[vs > 0.0]
    v_med = float(np.median(pos_vs)) if pos_vs.size > 0 else 1e-30
    v_floor = max(1e-18 * v_med, 1e-300)
    vs_safe = np.maximum(vs, v_floor)
    raw_risk_s = float(neumaier_sum_fp64(vs)) / float(m)

    if method == "james_stein_pos":
        inv_v = 1.0 / vs_safe
        inv_v_sum = float(neumaier_sum_fp64(inv_v))
        mu_s = float(neumaier_sum_fp64(inv_v * ys)) / inv_v_sum
        diff = ys - mu_s
        if m <= 3:
            b_vec = np.ones(m, dtype=np.float64)
            theta_s = ys.copy()
            prior_var_s = max(
                float(neumaier_sum_fp64(diff * diff)) / float(m - 1) - raw_risk_s, 0.0
            )
            sure_s = raw_risk_s
        else:
            chi2 = float(neumaier_sum_fp64((diff * diff) / vs_safe))
            b_scalar = max(0.0, 1.0 - float(m - 3) / chi2) if chi2 > 0.0 else 0.0
            b_vec = np.full(m, b_scalar, dtype=np.float64)
            theta_s = mu_s + b_scalar * diff
            dth = b_scalar + (1.0 - b_scalar) * (inv_v / inv_v_sum)
            # Exact Stein (1981) divergence including (y_i - mu) * db/dy_i when b > 0:
            # v_i * (y_i - mu) * db/dy_i = (v_i / vs_safe_i) * 2*(m-3)*(y_i - mu)^2 / chi2^2
            if b_scalar > 0.0 and chi2 > 0.0:
                d_over_chi2 = diff / chi2
                db_div = (vs / vs_safe) * (2.0 * float(m - 3) * (d_over_chi2 * d_over_chi2))
            else:
                db_div = 0.0
            sure_s = max(
                0.0,
                float(neumaier_sum_fp64((theta_s - ys) ** 2 - vs + 2.0 * (vs * dth + db_div)))
                / float(m),
            )
            prior_var_s = (
                v_med * (b_scalar / max(1.0 - b_scalar, 1e-12)) if b_scalar < 1.0 else 1e6 * v_med
            )
    elif method == "sure_eb":
        # Xie, Kou & Brown (2012, JASA): exact SURE minimization over u = A / (A + v_med) in [0, 1]
        def _eval_sure(u: float) -> tuple[float, float, float, np.ndarray, np.ndarray]:
            if u <= 0.0:
                a_val = 0.0
                w = 1.0 / vs_safe
                b = np.zeros(m, dtype=np.float64)
            elif u >= 1.0 - 1e-12:
                a_val = 1e12 * v_med
                w = 1.0 / (a_val + vs_safe)
                b = np.ones(m, dtype=np.float64)
            else:
                a_val = v_med * (u / (1.0 - u))
                w = 1.0 / (a_val + vs_safe)
                b = a_val * w
            w_sum = float(neumaier_sum_fp64(w))
            mu_u = float(neumaier_sum_fp64(w * ys)) / w_sum
            th_u = mu_u + b * (ys - mu_u)
            dth_dy = b + (1.0 - b) * (w / w_sum)
            sr = float(neumaier_sum_fp64((th_u - ys) ** 2 - vs + 2.0 * vs * dth_dy)) / float(m)
            return sr, a_val, mu_u, b, th_u

        grid = np.linspace(0.0, 1.0, 41, dtype=np.float64)
        grid_vals = [_eval_sure(float(g))[0] for g in grid]
        best_idx = int(np.argmin(grid_vals))
        lo_u = float(grid[max(0, best_idx - 1)])
        hi_u = float(grid[min(grid.size - 1, best_idx + 1)])
        opt = optimize.minimize_scalar(
            lambda uu: _eval_sure(float(uu))[0],
            bounds=(lo_u, hi_u),
            method="bounded",
            options={"xatol": 1e-9, "maxiter": 60},
        )
        candidates = [0.0, 1.0, float(grid[best_idx])]
        if opt.success and math.isfinite(float(opt.x)):
            candidates.append(float(np.clip(opt.x, 0.0, 1.0)))
        best_u = min(candidates, key=lambda uu: _eval_sure(uu)[0])
        sure_raw, prior_var_s, mu_s, b_vec, theta_s = _eval_sure(best_u)
        sure_s = max(0.0, sure_raw)
    else:  # tweedie_eb (Robbins 1956 / Efron 2011 smooth Gaussian KDE empirical score)
        inv_v = 1.0 / vs_safe
        inv_v_sum = float(neumaier_sum_fp64(inv_v))
        mu_s = float(neumaier_sum_fp64(inv_v * ys)) / inv_v_sum
        diff_mu = ys - mu_s
        sd_y = math.sqrt(
            max(float(neumaier_sum_fp64(diff_mu * diff_mu)) / float(max(m - 1, 1)), 0.0)
        )
        bw = max(1.06 * sd_y * (float(m) ** (-0.2)), math.sqrt(v_med))
        bw2 = max(bw * bw, 1e-300)
        dmat = ys[:, None] - ys[None, :]
        # Log-sum-exp stabilized Gaussian kernel weights
        log_k = -0.5 * (dmat * dmat) / bw2
        log_k -= np.max(log_k, axis=1, keepdims=True)
        k_w = np.exp(log_k)
        k_sum = np.sum(k_w, axis=1)
        # Tweedie Gaussian KDE empirical score: f'(y)/f(y) = (bary(y) - y) / bw^2
        # Clamp vs / bw^2 to [0, 1] so shift never overshoots past the kernel barycenter.
        bary = np.sum(k_w * ys[None, :], axis=1) / np.maximum(k_sum, 1e-300)
        ratio_v = np.clip(vs / bw2, 0.0, 1.0)
        theta_s = ys + ratio_v * (bary - ys)
        b_vec = np.where(
            np.abs(ys - bary) > 1e-18 * max(sd_y, math.sqrt(v_med)),
            1.0 - ratio_v,
            1.0,
        )
        prior_var_s = max(sd_y * sd_y - raw_risk_s, 0.0)
        # Exact diagonal Jacobian of KDE barycenter shrinkage for SURE estimate
        p_mat = k_w / np.maximum(k_sum[:, None], 1e-300)
        var_loc = np.sum(p_mat * ((ys[None, :] - bary[:, None]) ** 2), axis=1)
        dbary_dy = np.diag(p_mat) + var_loc / bw2
        dth_dy = 1.0 - ratio_v + ratio_v * dbary_dy
        sure_s = max(
            0.0,
            float(neumaier_sum_fp64((theta_s - ys) ** 2 - vs + 2.0 * vs * dth_dy)) / float(m),
        )

    theta_out = np.clip(
        _anchor_add_ldexp_arr_fp64(anchor, theta_s, scale_exp),
        -_FP64_SAFE_MAX,
        _FP64_SAFE_MAX,
    )
    mu_raw_out = _anchor_add_ldexp_fp64(anchor, mu_s, scale_exp)
    mu_out = mu_raw_out if math.isfinite(mu_raw_out) else math.copysign(_FP64_SAFE_MAX, mu_raw_out)
    prior_var_out = _safe_ldexp(prior_var_s, 2 * scale_exp)
    sure_out = _safe_ldexp(sure_s, 2 * scale_exp)
    raw_out = _safe_ldexp(raw_risk_s, 2 * scale_exp)
    return theta_out, b_vec, mu_out, prior_var_out, sure_out, raw_out


def causal_james_stein_shrinkage_fp64(
    values: Any,
    noise_variances: Any,
    fm8_partition_ids: Any,
    *,
    era_tags: Any | None = None,
    matured_at_ts_ns: Any | None = None,
    decision_cutoff_ts_ns: int | None = None,
    data_mode: DataMode | str | int = DataMode.MODE_A_PRE2024,
    allow_pre_1926: bool = False,
    strict_maturity: bool = True,
    method: Literal["sure_eb", "james_stein_pos", "tweedie_eb"] = "sure_eb",
    enabled: bool = True,
) -> CausalJamesSteinResult:
    """Strictly causal per-``FM-8`` Empirical-Bayes James-Stein / heteroscedastic SURE shrinkage.

    Enforces maturity gating ``matured_at_ts_ns <= decision_cutoff_ts_ns`` whenever timestamps
    are provided: if ``strict_maturity=True``, raises ``PITMaturityViolationError`` on any
    unmatured observation; if ``strict_maturity=False``, excludes unmatured observations from
    prior estimation and leaves them unshrunk/masked out.
    """
    is_enabled = _require_strict_bool(enabled, "enabled")
    is_strict_mat = _require_strict_bool(strict_maturity, "strict_maturity")
    pre_1926 = _require_strict_bool(allow_pre_1926, "allow_pre_1926")
    _require_str_choice(method, "method", ("sure_eb", "james_stein_pos", "tweedie_eb"))
    mode = _coerce_data_mode(data_mode)

    arr = _as_strict_fp64_array(values, "values", allowed_ndims=(1, 2))
    var_arr = _as_strict_fp64_array(noise_variances, "noise_variances", allowed_ndims=(arr.ndim,))
    if var_arr.shape != arr.shape:
        raise ValueError(f"noise_variances shape {var_arr.shape} != values shape {arr.shape}")
    was_1d = arr.ndim == 1
    y2 = arr[None, :] if was_1d else arr
    v2 = var_arr[None, :] if was_1d else var_arr
    t_len, n_assets = y2.shape

    part_ids = _validate_fm8_partitions_1d(fm8_partition_ids, n_assets)
    tags = _validate_era_tags(era_tags, arr.shape, "era_tags")
    tags2 = tags[None, :] if was_1d else tags
    if bool(np.any(part_ids == -1)):
        tags2 = tags2.copy()
        tags2[:, part_ids == -1] = AVAIL_ERA_ABSENT

    valid_var = np.isfinite(v2) & (v2 >= 0.0)
    if bool(np.any((tags2 != AVAIL_ERA_ABSENT) & np.isfinite(v2) & (v2 < 0.0))):
        raise ValueError("noise_variances must be non-negative (>= 0.0)")

    matured_mask = np.ones((t_len, n_assets), dtype=np.bool_)
    if (matured_at_ts_ns is None) != (decision_cutoff_ts_ns is None):
        raise ValueError(
            "matured_at_ts_ns and decision_cutoff_ts_ns must both be supplied or both be None"
        )
    if matured_at_ts_ns is not None and decision_cutoff_ts_ns is not None:
        cutoff = _validate_scalar_ts_ns(
            decision_cutoff_ts_ns,
            name="decision_cutoff_ts_ns",
            data_mode=mode,
            allow_pre_1926=pre_1926,
        )
        mat_arr = _validate_timestamps_ns(
            matured_at_ts_ns,
            name="matured_at_ts_ns",
            data_mode=mode,
            expected_shape=arr.shape,
            allow_pre_1926=pre_1926,
            require_monotonic=False,
        )
        mat2 = mat_arr[None, :] if was_1d else mat_arr
        matured_mask = mat2 <= cutoff
        if is_strict_mat:
            unmat_active = (~matured_mask) & (tags2 != AVAIL_ERA_ABSENT)
            if bool(np.any(unmat_active)):
                n_bad = int(np.sum(unmat_active))
                max_bad = int(np.max(mat2[unmat_active]))
                raise PITMaturityViolationError(
                    f"PIT maturity violation: {n_bad} active observations have "
                    f"matured_at_ts_ns={max_bad} > decision_cutoff_ts_ns={cutoff}"
                )

    valid2 = (tags2 != AVAIL_ERA_ABSENT) & np.isfinite(y2) & valid_var & matured_mask
    if not is_enabled:
        return CausalJamesSteinResult(
            shrunk_values=arr.copy(),
            shrinkage_factors=np.where(valid2[0] if was_1d else valid2, 1.0, 0.0),
            prior_mean=np.zeros_like(arr),
            prior_variance=np.zeros_like(arr),
            sure_risk_estimate=np.zeros_like(arr),
            raw_risk_estimate=np.where(valid2[0] if was_1d else valid2, var_arr, 0.0),
            estimated_risk_ratio=np.ones_like(arr),
            valid_mask=valid2[0] if was_1d else valid2,
            method=method,
            enabled=False,
        )

    shrunk = np.where(valid2, y2, 0.0)
    bfac = np.zeros((t_len, n_assets), dtype=np.float64)
    pmean = np.zeros((t_len, n_assets), dtype=np.float64)
    pvar = np.zeros((t_len, n_assets), dtype=np.float64)
    srisk = np.zeros((t_len, n_assets), dtype=np.float64)
    rrisk = np.zeros((t_len, n_assets), dtype=np.float64)
    ratio = np.ones((t_len, n_assets), dtype=np.float64)

    for pid in sorted(set(part_ids.tolist())):
        if pid == -1:
            continue
        cols = np.flatnonzero(part_ids == pid)
        for t in range(t_len):
            act = np.flatnonzero(valid2[t, cols])
            if act.size == 0:
                continue
            acols = cols[act]
            th, bv, mu_p, pv_p, sr_p, rr_p = _shrink_cross_section_fp64(
                y2[t, acols], v2[t, acols], method=method
            )
            shrunk[t, acols] = th
            bfac[t, acols] = bv
            pmean[t, acols] = mu_p
            pvar[t, acols] = pv_p
            srisk[t, acols] = sr_p
            rrisk[t, acols] = rr_p
            if math.isfinite(rr_p) and rr_p > 0.0 and math.isfinite(sr_p):
                ratio[t, acols] = sr_p / rr_p
            elif rr_p == 0.0:
                ratio[t, acols] = 1.0
            else:
                ratio[t, acols] = float("nan")

    if was_1d:
        return CausalJamesSteinResult(
            shrunk_values=shrunk[0],
            shrinkage_factors=bfac[0],
            prior_mean=pmean[0],
            prior_variance=pvar[0],
            sure_risk_estimate=srisk[0],
            raw_risk_estimate=rrisk[0],
            estimated_risk_ratio=ratio[0],
            valid_mask=valid2[0],
            method=method,
            enabled=True,
        )
    return CausalJamesSteinResult(
        shrunk_values=shrunk,
        shrinkage_factors=bfac,
        prior_mean=pmean,
        prior_variance=pvar,
        sure_risk_estimate=srisk,
        raw_risk_estimate=rrisk,
        estimated_risk_ratio=ratio,
        valid_mask=valid2,
        method=method,
        enabled=True,
    )


# ---------------------------------------------------------------------------
# Innovation 6: Mode-A Purged/Embargoed Knockoff-Style / BH-BY FDR Signal Gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PurgedFDRSignalGateResult:
    """Outputs of ``purged_fdr_signal_gate_fp64``."""

    selected_mask: np.ndarray
    observed_corr: np.ndarray
    null_mean_abs_corr: np.ndarray
    null_std_abs_corr: np.ndarray
    snr_zscore: np.ndarray
    knockoff_w_stat: np.ndarray
    p_values: np.ndarray
    q_values: np.ndarray
    by_harmonic_factor: float
    n_effective_samples: int
    n_purged_samples: int
    n_selected: int
    fdr_alpha: float
    fdr_method: str
    null_method: str
    corr_method: str


def _stationary_bootstrap_indices(
    n: int,
    mean_block_len: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Politis & Romano (1994) stationary bootstrap index vector of length ``n``."""
    p_restart = 1.0 / max(mean_block_len, 1.0)
    idx = np.empty(n, dtype=np.int64)
    idx[0] = int(rng.integers(0, n))
    restarts = rng.random(n - 1) < p_restart
    new_starts = rng.integers(0, n, size=n - 1)
    for k in range(1, n):
        if restarts[k - 1]:
            idx[k] = int(new_starts[k - 1])
        else:
            prev = int(idx[k - 1]) + 1
            idx[k] = 0 if prev >= n else prev
    return idx


def _adjust_fdr_qvalues_fp64(p_values: np.ndarray, *, method: str) -> tuple[np.ndarray, float]:
    """Benjamini-Hochberg (1995) or Benjamini-Yekutieli (2001) step-up adjusted q-values."""
    m = int(p_values.size)
    if m == 0:
        return np.empty(0, dtype=np.float64), 1.0
    harmonic = (
        float(neumaier_sum_fp64(1.0 / np.arange(1, m + 1, dtype=np.float64)))
        if method == "by"
        else 1.0
    )
    finite_mask = np.isfinite(p_values)
    q_out = np.ones(m, dtype=np.float64)
    if not bool(np.any(finite_mask)):
        return q_out, harmonic
    p_clean = np.where(finite_mask, np.clip(p_values, 0.0, 1.0), 1.0)
    order = np.argsort(p_clean, kind="mergesort")
    p_sorted = p_clean[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    scaled = p_sorted * (float(m) * harmonic / ranks)
    # Enforce step-up monotonicity backward from rank m to 1
    q_sorted = np.minimum.accumulate(scaled[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    q_out[order] = q_sorted
    return q_out, harmonic


def purged_fdr_signal_gate_fp64(
    features: Any,
    target: Any,
    timestamps_ns: Any,
    *,
    data_mode: DataMode | str | int = DataMode.MODE_A_PRE2024,
    allow_pre_1926: bool = False,
    matured_at_ts_ns: Any | None = None,
    decision_cutoff_ts_ns: int | None = None,
    purge_tail: int = 0,
    embargo_tail: int = 0,
    era_tags: Any | None = None,
    fdr_alpha: float = 0.05,
    fdr_method: Literal["by", "bh"] = "by",
    null_method: Literal["stationary_bootstrap", "block_circular"] = "stationary_bootstrap",
    corr_method: Literal["pearson", "spearman"] = "pearson",
    n_null_draws: int = 200,
    mean_block_len: float = 10.0,
    min_circular_shift: int = 5,
    seed: int = 20260101,
) -> PurgedFDRSignalGateResult:
    """Strictly Mode-A (``< 2024-01-01Z``) purged/embargoed FDR signal-vs-noise gate.

    Unconditionally rejects ``MODE_B_LIVE_T0`` and any timestamp ``>= SEAL_CUTOFF_TS_NS`` to
    prevent feature selection from ever touching the sealed 2024+ holdout.
    """
    mode = _coerce_data_mode(data_mode)
    if mode != DataMode.MODE_A_PRE2024:
        raise SealViolationError(
            "purged_fdr_signal_gate_fp64 is STRICTLY Mode-A only (MODE_A_PRE2024, < 2024-01-01Z)"
        )
    pre_1926 = _require_strict_bool(allow_pre_1926, "allow_pre_1926")
    _require_str_choice(fdr_method, "fdr_method", ("by", "bh"))
    _require_str_choice(null_method, "null_method", ("stationary_bootstrap", "block_circular"))
    _require_str_choice(corr_method, "corr_method", ("pearson", "spearman"))
    alpha = _require_finite_float(
        fdr_alpha, "fdr_alpha", strictly_positive=True, strictly_less_than=1.0
    )
    b_draws = _require_strict_int(n_null_draws, "n_null_draws", min_value=20, max_value=10_000)
    blk_len = _require_finite_float(mean_block_len, "mean_block_len", min_value=1.0)
    min_shift = _require_strict_int(min_circular_shift, "min_circular_shift", min_value=1)
    p_tail = _require_strict_int(purge_tail, "purge_tail", min_value=0)
    e_tail = _require_strict_int(embargo_tail, "embargo_tail", min_value=0)
    seed_i = _require_strict_int(seed, "seed", min_value=0)

    x_arr = _as_strict_fp64_array(features, "features", allowed_ndims=(2,))
    y_arr = _as_strict_fp64_array(target, "target", allowed_ndims=(1,))
    t_len, n_feat = x_arr.shape
    if y_arr.shape[0] != t_len:
        raise ValueError(f"target length {y_arr.shape[0]} != features T={t_len}")
    _validate_timestamps_ns(
        timestamps_ns,
        name="timestamps_ns",
        data_mode=DataMode.MODE_A_PRE2024,
        expected_shape=(t_len,),
        allow_pre_1926=pre_1926,
    )
    tags = _validate_era_tags(era_tags, (t_len, n_feat), "era_tags")

    # Apply purge + embargo tail exclusion + optional maturity clock gate
    keep_row = np.isfinite(y_arr)
    drop_tail = p_tail + e_tail
    if drop_tail > 0:
        if drop_tail >= t_len:
            keep_row[:] = False
        else:
            keep_row[t_len - drop_tail :] = False

    if (matured_at_ts_ns is None) != (decision_cutoff_ts_ns is None):
        raise ValueError(
            "matured_at_ts_ns and decision_cutoff_ts_ns must both be supplied or both be None"
        )
    if matured_at_ts_ns is not None and decision_cutoff_ts_ns is not None:
        cutoff = _validate_scalar_ts_ns(
            decision_cutoff_ts_ns,
            name="decision_cutoff_ts_ns",
            data_mode=DataMode.MODE_A_PRE2024,
            allow_pre_1926=pre_1926,
        )
        mat = _validate_timestamps_ns(
            matured_at_ts_ns,
            name="matured_at_ts_ns",
            data_mode=DataMode.MODE_A_PRE2024,
            expected_shape=(t_len,),
            allow_pre_1926=pre_1926,
            require_monotonic=False,
        )
        keep_row &= mat <= cutoff

    n_eff = int(np.sum(keep_row))
    n_purged = t_len - n_eff
    if n_eff < 6:
        raise ValueError(f"Insufficient Mode-A post-purge samples: {n_eff} < 6")
    if n_feat == 0:
        empty_f = np.empty(0, dtype=np.float64)
        return PurgedFDRSignalGateResult(
            selected_mask=np.empty(0, dtype=np.bool_),
            observed_corr=empty_f,
            null_mean_abs_corr=empty_f.copy(),
            null_std_abs_corr=empty_f.copy(),
            snr_zscore=empty_f.copy(),
            knockoff_w_stat=empty_f.copy(),
            p_values=empty_f.copy(),
            q_values=empty_f.copy(),
            by_harmonic_factor=1.0,
            n_effective_samples=n_eff,
            n_purged_samples=n_purged,
            n_selected=0,
            fdr_alpha=alpha,
            fdr_method=fdr_method,
            null_method=null_method,
            corr_method=corr_method,
        )

    x_sub = x_arr[keep_row]
    t_sub = tags[keep_row]
    y_sub = y_arr[keep_row]

    # Pre-normalize target and features via dyadic anchor-centering for ultra-fast vectorized null!
    obs_corr = np.full(n_feat, float("nan"), dtype=np.float64)
    null_mean = np.zeros(n_feat, dtype=np.float64)
    null_std = np.zeros(n_feat, dtype=np.float64)
    snr_z = np.zeros(n_feat, dtype=np.float64)
    knockoff_w = np.zeros(n_feat, dtype=np.float64)
    p_vals = np.ones(n_feat, dtype=np.float64)

    rng = np.random.Generator(np.random.PCG64(seed_i))
    # Pre-generate shared null target resamples (preserves cross-feature dependence!)
    y_null_idx = np.empty((b_draws, n_eff), dtype=np.int64)
    if null_method == "block_circular":
        eff_shift = min(min_shift, max(1, (n_eff - 1) // 2))
        lo_s = eff_shift
        hi_s = n_eff - eff_shift
        if hi_s < lo_s:
            shifts = rng.integers(1, n_eff, size=b_draws)
        else:
            shifts = rng.integers(lo_s, hi_s + 1, size=b_draws)
        base_idx = np.arange(n_eff, dtype=np.int64)
        for b in range(b_draws):
            y_null_idx[b] = (base_idx + int(shifts[b])) % n_eff
    else:
        for b in range(b_draws):
            y_null_idx[b] = _stationary_bootstrap_indices(n_eff, blk_len, rng)

    for j in range(n_feat):
        col_ok = (t_sub[:, j] != AVAIL_ERA_ABSENT) & np.isfinite(x_sub[:, j])
        n_j = int(np.sum(col_ok))
        if n_j < 6:
            continue
        xj = x_sub[col_ok, j]
        yj = y_sub[col_ok]
        r_obs = dyadic_safe_corr_1d_fp64(xj, yj, method=corr_method)
        if not math.isfinite(r_obs):
            continue
        obs_corr[j] = r_obs
        abs_obs = abs(r_obs)

        # Standardize xj and compute vectorized dyadic-safe null correlations across all B draws.
        # For Spearman on columns with missing rows, re-rank each resampled subset independently
        # so null rank ties match the exact observed subset cardinality n_j.
        if corr_method == "spearman":
            xj_u = stats.rankdata(xj, method="average").astype(np.float64, copy=False)
        else:
            xj_u = xj
        cx, _, _, _ = _dyadic_anchor_center_1d_fp64(xj_u)
        nx = math.sqrt(float(neumaier_sum_fp64(cx * cx)))
        if nx <= 0.0:
            continue
        ux = cx / nx

        if corr_method == "spearman" and n_j < n_eff:
            yd = stats.rankdata(y_sub[y_null_idx[:, col_ok]], axis=1, method="average").astype(
                np.float64, copy=False
            )
        else:
            y_base = (
                stats.rankdata(y_sub, method="average").astype(np.float64, copy=False)
                if corr_method == "spearman"
                else y_sub
            )
            cy_all, _, _, _ = _dyadic_anchor_center_1d_fp64(y_base)
            yd = cy_all[y_null_idx[:, col_ok]]
        yd = yd - np.mean(yd, axis=1, keepdims=True)
        yn = np.sqrt(np.sum(yd * yd, axis=1))
        dots = yd @ ux
        abs_null = np.where(
            yn > 0.0, np.clip(np.abs(dots / np.where(yn > 0.0, yn, 1.0)), 0.0, 1.0), 0.0
        )

        mu_n = float(neumaier_sum_fp64(abs_null)) / float(b_draws)
        dn = abs_null - mu_n
        sd_n = math.sqrt(max(float(neumaier_sum_fp64(dn * dn)) / float(b_draws - 1), 0.0))
        null_mean[j] = mu_n
        null_std[j] = sd_n
        snr_z[j] = (abs_obs - mu_n) / max(sd_n, 1e-12)
        knockoff_w[j] = abs_obs - float(abs_null[0])
        exceed = int(np.sum(abs_null >= abs_obs - 1e-15))
        # Phipson & Smyth (2010) exact plus-one Monte Carlo p-value (never 0.0!)
        p_vals[j] = float(exceed + 1) / float(b_draws + 1)

    q_vals, harmonic = _adjust_fdr_qvalues_fp64(p_vals, method=fdr_method)
    selected = np.isfinite(obs_corr) & (q_vals <= alpha)
    return PurgedFDRSignalGateResult(
        selected_mask=selected,
        observed_corr=obs_corr,
        null_mean_abs_corr=null_mean,
        null_std_abs_corr=null_std,
        snr_zscore=snr_z,
        knockoff_w_stat=knockoff_w,
        p_values=p_vals,
        q_values=q_vals,
        by_harmonic_factor=harmonic,
        n_effective_samples=n_eff,
        n_purged_samples=n_purged,
        n_selected=int(np.sum(selected)),
        fdr_alpha=alpha,
        fdr_method=fdr_method,
        null_method=null_method,
        corr_method=corr_method,
    )


# ---------------------------------------------------------------------------
# Innovation 7 (#2670): EraTag-Aware Cross-Modal Inverse-Variance Consensus
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CausalCrossModalConsensusResult:
    """Outputs of ``causal_cross_modal_consensus_denoise_fp64``."""

    consensus_signal: np.ndarray
    cross_modal_disagreement: np.ndarray
    effective_modal_count: np.ndarray
    reliability_score: np.ndarray
    modal_weights: np.ndarray
    estimated_modal_var: np.ndarray
    active_mask: np.ndarray
    enabled: bool


def _coherence_anchor_median_fp64(values: np.ndarray) -> float:
    """Unweighted cross-modal median (50% breakdown point; immune to 1 low-var glitched stream)."""
    return float(np.median(values))


def causal_cross_modal_consensus_denoise_fp64(
    streams: Any,
    fm8_partition_ids: Any,
    *,
    era_tags: Any | None = None,
    staleness_age: Any | None = None,
    noise_variances: Any | None = None,
    timestamps_ns: Any | None = None,
    data_mode: DataMode | str | int = DataMode.MODE_A_PRE2024,
    allow_pre_1926: bool = False,
    window: int = 20,
    stale_tau: float = 5.0,
    coherence_gate: bool = True,
    coherence_huber_k: float = 2.5,
    rel_var_floor: float = 0.05,
    passthrough_modal_idx: int = 0,
    enabled: bool = True,
) -> CausalCrossModalConsensusResult:
    """Strictly causal per-``FM-8`` ``EraTag``-aware cross-modal inverse-variance consensus.

    Parameters
    ----------
    streams:
        3D array ``(T, N, M)`` of ``M`` simultaneous modality signal streams (e.g. OHLCV,
        1m intraday, macro, VIX, FINRA, factors, filings) aligned in common signal units.
    fm8_partition_ids:
        1D signed integer array ``(N,)`` strictly inside the 9 legal ``FM-8`` codes.
    era_tags:
        Optional tri-state ``EraTag`` array ``(T, N, M)`` in ``{-1, 0, +1}``:
        ``+1 (FRESH) -> 1.0``, ``0 (STALE_PIT) -> exp(-age/tau)`` (ACTIVE),
        ``-1 (ERA_ABSENT) -> 0.0`` (hard-masked out).
    """
    is_enabled = _require_strict_bool(enabled, "enabled")
    use_coh = _require_strict_bool(coherence_gate, "coherence_gate")
    pre_1926 = _require_strict_bool(allow_pre_1926, "allow_pre_1926")
    win_len = _require_strict_int(window, "window", min_value=3)
    tau_s = _require_finite_float(stale_tau, "stale_tau", strictly_positive=True)
    # 3 * coh_k >= 0.75 > 1 / 1.4826 = 0.6745 mathematically guarantees >=1 (>=2 even k) central
    # streams retain coh_mult > 0 for every finite cross-modal vector (never uniform fallback).
    coh_k = _require_finite_float(coherence_huber_k, "coherence_huber_k", min_value=0.25)
    r_floor = _require_finite_float(rel_var_floor, "rel_var_floor", strictly_positive=True)
    mode = _coerce_data_mode(data_mode)

    arr = _as_strict_fp64_array(streams, "streams", allowed_ndims=(3,))
    t_len, n_assets, n_mod = arr.shape
    if n_mod < 1:
        raise ValueError(f"streams must have M >= 1 modalities, got shape {arr.shape}")
    pt_idx = _require_strict_int(
        passthrough_modal_idx, "passthrough_modal_idx", min_value=0, max_value=n_mod - 1
    )
    part_ids = _validate_fm8_partitions_1d(fm8_partition_ids, n_assets)
    tags = _validate_era_tags(era_tags, (t_len, n_assets, n_mod), "era_tags")
    if bool(np.any(part_ids == -1)):
        tags = tags.copy()
        tags[:, part_ids == -1, :] = AVAIL_ERA_ABSENT
    ages = _validate_staleness_ages(staleness_age, (t_len, n_assets, n_mod), "staleness_age")
    if timestamps_ns is not None:
        _validate_timestamps_ns(
            timestamps_ns,
            name="timestamps_ns",
            data_mode=mode,
            expected_shape=(t_len,),
            allow_pre_1926=pre_1926,
        )

    ext_var: np.ndarray | None = None
    if noise_variances is not None:
        ext_var = _as_strict_fp64_array(noise_variances, "noise_variances", allowed_ndims=(3,))
        if ext_var.shape != (t_len, n_assets, n_mod):
            raise ValueError(f"noise_variances shape {ext_var.shape} != streams shape {arr.shape}")
        if bool(np.any((tags != AVAIL_ERA_ABSENT) & np.isfinite(ext_var) & (ext_var < 0.0))):
            raise ValueError("noise_variances must be non-negative (>= 0.0)")

    valid_m = (tags != AVAIL_ERA_ABSENT) & np.isfinite(arr)
    if ext_var is not None:
        valid_m &= np.isfinite(ext_var) & (ext_var >= 0.0)
    active_any = np.any(valid_m, axis=2)

    if not is_enabled:
        w_id = np.zeros((t_len, n_assets, n_mod), dtype=np.float64)
        w_id[:, :, pt_idx] = np.where(valid_m[:, :, pt_idx], 1.0, 0.0)
        return CausalCrossModalConsensusResult(
            consensus_signal=arr[:, :, pt_idx].copy(),
            cross_modal_disagreement=np.zeros((t_len, n_assets), dtype=np.float64),
            effective_modal_count=np.where(valid_m[:, :, pt_idx], 1.0, 0.0),
            reliability_score=np.where(valid_m[:, :, pt_idx], 1.0, 0.0),
            modal_weights=w_id,
            estimated_modal_var=np.zeros_like(arr),
            active_mask=valid_m[:, :, pt_idx],
            enabled=False,
        )

    # Compute freshness in [0, 1] for all (t, i, m) (overflow-safe for age=1e308, tau=1e-10)
    fresh = np.where(tags == AVAIL_FRESH, 1.0, 0.0)
    stale_m = tags == AVAIL_STALE_PIT
    if bool(np.any(stale_m)):
        fresh = np.where(stale_m, _safe_exp_neg_age_arr_fp64(ages, tau_s, stale_m), fresh)
    fresh = np.where(valid_m, fresh, 0.0)

    # Causal per-(asset, modality) innovation variance via dyadic-scaled first-difference MAD
    est_std = np.zeros((t_len, n_assets, n_mod), dtype=np.float64)
    if ext_var is not None:
        est_std = np.where(valid_m, np.sqrt(np.maximum(ext_var, 0.0)), 0.0)
    else:
        for i in range(n_assets):
            for m_i in range(n_mod):
                col = arr[:, i, m_i]
                vm = valid_m[:, i, m_i]
                for t in range(t_len):
                    if not vm[t]:
                        continue
                    s = max(0, t - win_len + 1)
                    seg = col[s : t + 1][vm[s : t + 1]]
                    if seg.size >= 3:
                        max_seg = float(np.max(np.abs(seg)))
                        es = _dyadic_exp_from_max_abs(max_seg)
                        seg_s = _safe_ldexp_arr(seg, -es)
                        diffs = np.diff(seg_s)
                        sig_d = _robust_mad_sigma_1d_fp64(diffs)
                        est_std[t, i, m_i] = min(_safe_ldexp(sig_d / _SQRT2, es), _FP64_SAFE_MAX)
                    elif seg.size == 2:
                        max_seg = float(np.max(np.abs(seg)))
                        es = _dyadic_exp_from_max_abs(max_seg)
                        d0 = abs(_safe_diff_scaled_fp64(float(seg[1]), float(seg[0]), es))
                        est_std[t, i, m_i] = min(_safe_ldexp(d0 / _SQRT2, es), _FP64_SAFE_MAX)

    consensus = np.zeros((t_len, n_assets), dtype=np.float64)
    disagree = np.zeros((t_len, n_assets), dtype=np.float64)
    eff_cnt = np.zeros((t_len, n_assets), dtype=np.float64)
    reliab = np.zeros((t_len, n_assets), dtype=np.float64)
    weights = np.zeros((t_len, n_assets, n_mod), dtype=np.float64)

    # Strictly isolated per-FM-8 partition and per-asset 50%-breakdown consensus fusion
    for pid in sorted(set(part_ids.tolist())):
        if pid == -1:
            continue
        cols = np.flatnonzero(part_ids == pid)
        for t in range(t_len):
            for g_i in cols:
                act_m = np.flatnonzero(valid_m[t, g_i, :])
                k_act = int(act_m.size)
                if k_act == 0:
                    continue
                vals = arr[t, g_i, act_m]
                f_vec = fresh[t, g_i, act_m]
                s_vec = est_std[t, g_i, act_m]
                if k_act == 1:
                    m0 = int(act_m[0])
                    consensus[t, g_i] = float(vals[0])
                    disagree[t, g_i] = 0.0
                    eff_cnt[t, g_i] = 1.0
                    weights[t, g_i, m0] = 1.0
                    reliab[t, g_i] = float(f_vec[0]) / float(n_mod)
                    continue

                # Anchor at the 50%-breakdown unweighted median (NEVER vals[0]!) so a single
                # extreme outlier stream (e.g. 1e16 vs [0.9..1.1]) causes zero cancellation!
                max_v_raw = float(np.max(np.abs(vals)))
                all_equal = bool(np.all(vals == float(vals[0])))
                if max_v_raw > 1e300:
                    e0 = _dyadic_exp_from_max_abs(max_v_raw)
                    vals_e0 = np.ldexp(vals, -e0)
                    anchor_e0 = float(np.median(vals_e0))
                    anchor = _safe_ldexp(anchor_e0, e0)
                else:
                    e0 = 0
                    anchor_e0 = 0.0
                    vals_e0 = vals
                    anchor = float(np.median(vals))
                max_s = float(np.max(s_vec))
                if max_s <= 0.0 and all_equal:
                    # All active modalities are identical constant values
                    w_raw = f_vec.copy()
                    w_sum = float(neumaier_sum_fp64(w_raw))
                    w_norm = (
                        w_raw / w_sum
                        if w_sum > 0.0
                        else np.full(k_act, 1.0 / float(k_act), dtype=np.float64)
                    )
                    consensus[t, g_i] = anchor
                    disagree[t, g_i] = 0.0
                    weights[t, g_i, act_m] = w_norm
                    m_eff = 1.0 / max(float(neumaier_sum_fp64(w_norm * w_norm)), 1e-15)
                    eff_cnt[t, g_i] = float(min(m_eff, float(k_act)))
                    avg_f = float(neumaier_sum_fp64(w_norm * f_vec))
                    reliab[t, g_i] = float(
                        np.clip((eff_cnt[t, g_i] / float(n_mod)) * avg_f, 0.0, 1.0)
                    )
                    continue

                if max_v_raw > 1e300:
                    vs_tmp = vals_e0 - anchor_e0
                    md_s = float(np.max(np.abs(vs_tmp)))
                    ed = (e0 + _dyadic_exp_from_max_abs(md_s)) if md_s > 0.0 else -1022
                    es_loc = _dyadic_exp_from_max_abs(max_s) if max_s > 0.0 else -1022
                    e_frame = max(ed, es_loc)
                    vs = _safe_ldexp_arr(vs_tmp, e0 - e_frame)
                else:
                    diff_v = vals - anchor
                    md = float(np.max(np.abs(diff_v)))
                    ed = _dyadic_exp_from_max_abs(md) if md > 0.0 else -1022
                    es_loc = _dyadic_exp_from_max_abs(max_s) if max_s > 0.0 else -1022
                    e_frame = max(ed, es_loc)
                    vs = _safe_ldexp_arr(diff_v, -e_frame)
                ss = _safe_ldexp_arr(s_vec, -e_frame)
                c_med = _coherence_anchor_median_fp64(vs)
                dev = np.abs(vs - c_med)
                # Pure 50%-breakdown MAD & full-stream median std (INCLUDING zeros, NEVER
                # dropping ss==0.0 and NEVER importing a foreign high-vol peer's floor!).
                pure_mad_vs = MAD_TO_SIGMA * float(np.median(dev))
                med_all_ss = float(np.median(ss))
                loc_ref = med_all_ss if med_all_ss > 0.0 else pure_mad_vs
                if loc_ref <= 0.0:
                    loc_ref = 1e-12
                # Local dyadic variance normalization eliminates ss^2 / loc_ref^2 underflow
                max_sd_loc = max(float(np.max(ss)), loc_ref)
                ev_loc = _dyadic_exp_from_max_abs(max_sd_loc) if max_sd_loc > 0.0 else 0
                ss_n = _safe_ldexp_arr(ss, -ev_loc)
                lr_n = _safe_ldexp(loc_ref, -ev_loc)
                lr2 = lr_n * lr_n
                r_cap = 0.5 * _FP64_SAFE_MAX
                r_term = r_cap if (lr2 > 0.0 and r_floor >= r_cap / lr2) else (r_floor * lr2)
                var_eff_n = ss_n * ss_n + r_term
                w_raw = f_vec / np.maximum(var_eff_n, 1e-300)
                max_wr = float(np.max(w_raw))
                if max_wr > 1e200:
                    w_raw = _safe_ldexp_arr(w_raw, -_dyadic_exp_from_max_abs(max_wr))
                w_sum_pre = float(neumaier_sum_fp64(w_raw))
                w_pre_norm = (
                    w_raw / w_sum_pre
                    if w_sum_pre > 0.0 and math.isfinite(w_sum_pre)
                    else np.full(k_act, 1.0 / float(k_act), dtype=np.float64)
                )

                coh_mult: np.ndarray | None = None
                if use_coh and k_act >= 3:
                    # 50%-breakdown median + pure-MAD + median-of-all-stds Tukey biweight gate:
                    #   |z| <= k     -> 1.0
                    #   k < |z| < 3k -> (1 - ((|z| - k) / (2k))^2)^2  (C^1 smooth)
                    #   |z| >= 3k    -> 0.0 EXACT (immune to <50% hijackers at ANY variance/T!)
                    scale_c = max(med_all_ss, pure_mad_vs)
                    if scale_c <= 0.0:
                        scale_c = 1e-320
                    esc = _dyadic_exp_from_max_abs(scale_c)
                    dev_sc = _safe_ldexp_arr(dev, -esc)
                    scl_sc = _safe_ldexp(scale_c, -esc)
                    # Pre-capped masked divide eliminates binary64 overflow when dev & scale_c
                    # span ~1024 binary exponents (e.g. unit outlier vs subnormal MAD); exact
                    # because Tukey biweight coh_mult == 0.0 identically for all z_c >= 3 * coh_k.
                    cap_z = (
                        _FP64_SAFE_MAX if coh_k >= _FP64_SAFE_MAX / 6.0 else max(6.0 * coh_k, 1e12)
                    )
                    if scl_sc > 0.0:
                        z_c = np.full(dev.shape, cap_z, dtype=np.float64)
                        cap_lim = cap_z * scl_sc
                        safe_z = dev_sc < cap_lim
                        if bool(np.any(safe_z)):
                            z_c[safe_z] = dev_sc[safe_z] / scl_sc
                    else:
                        z_c = np.where(dev > 0.0, cap_z, 0.0)
                    u_safe = np.minimum(0.5 * (np.maximum(z_c - coh_k, 0.0) / coh_k), 1.0)
                    coh_mult = (1.0 - u_safe * u_safe) ** 2
                    w_raw = w_raw * coh_mult

                w_sum = float(neumaier_sum_fp64(w_raw))
                if w_sum <= 0.0 or not math.isfinite(w_sum):
                    if coh_mult is not None and bool(np.any(coh_mult > 0.0)):
                        c_sum = float(neumaier_sum_fp64(coh_mult))
                        w_norm = coh_mult / c_sum
                    elif use_coh and k_act >= 3:
                        # Median-bracket fallback (never uniform over extreme outliers!)
                        min_dev = float(np.min(dev))
                        max_dev = float(np.max(dev))
                        near_med = dev <= min_dev + 1e-15 * max(max_dev, 1.0)
                        w_norm = near_med.astype(np.float64) / float(np.sum(near_med))
                    else:
                        w_norm = np.full(k_act, 1.0 / float(k_act), dtype=np.float64)
                else:
                    w_norm = w_raw / w_sum

                mu_s = float(neumaier_sum_fp64(w_norm * vs))
                dv = vs - mu_s
                # Measure disagreement under pre-coherence weights (and freshness-weighted RMS
                # whenever the coherence gate rejected an active outlier!) so gated-out extreme
                # spikes always surface in disagreement & reliability without biasing mu!
                dis_s = math.sqrt(max(float(neumaier_sum_fp64(w_pre_norm * dv * dv)), 0.0))
                if coh_mult is not None and bool(np.any(coh_mult < 1.0)):
                    f_sum = float(neumaier_sum_fp64(f_vec))
                    f_norm = (
                        f_vec / f_sum
                        if f_sum > 0.0 and math.isfinite(f_sum)
                        else np.full(k_act, 1.0 / float(k_act), dtype=np.float64)
                    )
                    dis_f = math.sqrt(max(float(neumaier_sum_fp64(f_norm * dv * dv)), 0.0))
                    dis_s = max(dis_s, dis_f)
                cons_val = _anchor_add_ldexp_fp64(anchor, mu_s, e_frame)
                consensus[t, g_i] = (
                    cons_val if math.isfinite(cons_val) else math.copysign(_FP64_SAFE_MAX, cons_val)
                )
                disagree[t, g_i] = min(_safe_ldexp(dis_s, e_frame), _FP64_SAFE_MAX)
                weights[t, g_i, act_m] = w_norm
                # Kish (1965) effective sample size across modalities
                m_eff = 1.0 / max(float(neumaier_sum_fp64(w_norm * w_norm)), 1e-15)
                eff_cnt[t, g_i] = float(min(m_eff, float(k_act)))
                avg_f = float(neumaier_sum_fp64(w_norm * f_vec))
                elr = _dyadic_exp_from_max_abs(max(loc_ref, 1e-320))
                d_sc = _safe_ldexp(dis_s, -elr)
                lr_sc = _safe_ldexp(max(loc_ref, 1e-320), -elr)
                d_norm = (
                    (1e151 if d_sc >= 1e151 * lr_sc else (d_sc / lr_sc))
                    if lr_sc > 0.0
                    else (1e151 if dis_s > 0.0 else 0.0)
                )
                coh_score = (
                    0.0
                    if (not math.isfinite(d_norm) or d_norm > 1e150)
                    else (1.0 / (1.0 + d_norm * d_norm))
                )
                reliab[t, g_i] = float(
                    np.clip((eff_cnt[t, g_i] / float(n_mod)) * avg_f * coh_score, 0.0, 1.0)
                )

    est_std_safe = np.where(est_std <= 1e150, est_std, 0.0)
    est_var_out = np.where(
        est_std <= 1e150,
        est_std_safe * est_std_safe,
        np.full_like(est_std, float("inf")),
    )
    if ext_var is not None:
        est_var_out = np.where(valid_m, ext_var, 0.0)

    return CausalCrossModalConsensusResult(
        consensus_signal=consensus,
        cross_modal_disagreement=disagree,
        effective_modal_count=eff_cnt,
        reliability_score=reliab,
        modal_weights=weights,
        estimated_modal_var=est_var_out,
        active_mask=active_any,
        enabled=True,
    )


# ---------------------------------------------------------------------------
# Unified Opt-In End-to-End Facade (F1..F5, DS1 + DS2, Pure IEEE FP32/FP64)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class V15CausalDenoisingConfig:
    """Strictly validated immutable configuration for ``V15CausalDenoisingPipeline``."""

    enabled: bool = True
    family_id: str = "F1"
    data_mode: DataMode = DataMode.MODE_A_PRE2024
    allow_pre_1926: bool = False
    bridge_mode: Literal["purify", "single_zero_residual"] = "purify"

    use_cross_modal_consensus: bool = False
    use_modwt: bool = True
    use_kalman: bool = True
    use_rmt: bool = False
    use_james_stein: bool = False
    use_precision_weights: bool = False

    # Stage blend weight (MODWT + Kalman) when both active
    kalman_blend: float = 0.5

    # Wavelet parameters
    wavelet: Literal["haar", "d4", "db4", "sym4"] = "sym4"
    modwt_levels: int = 4
    modwt_mad_window: int = 32
    modwt_threshold_rule: Literal["bayes_shrink", "sure_shrink", "hybrid_sure"] = "bayes_shrink"
    modwt_preserve_jumps: bool = True
    modwt_jump_z: float = 4.0

    # Kalman parameters
    kalman_process_to_obs_ratio: float = 0.02
    kalman_drift_damping: float = 0.92
    kalman_robust_mode: Literal["student_t", "huber", "yaad_hybrid"] = "student_t"
    kalman_df_nu: float = 4.0
    kalman_huber_delta: float = 2.0
    kalman_shock_z: float = 4.0
    stale_tau: float = 5.0

    # RMT parameters
    rmt_window: int = 60
    rmt_min_periods: int = 12
    rmt_method: Literal["bbp_rie", "hybrid_rie", "lw_oracle_clipped"] = "bbp_rie"
    rmt_bulk_residual_shrink: float = 0.25

    # James-Stein parameters
    js_method: Literal["sure_eb", "james_stein_pos", "tweedie_eb"] = "sure_eb"

    # Precision weight parameters
    weight_window: int = 20
    weight_min: float = 0.2
    weight_max: float = 3.0

    # Cross-modal parameters
    consensus_window: int = 20
    consensus_coherence_gate: bool = True

    def __post_init__(self) -> None:
        _require_strict_bool(self.enabled, "enabled")
        assert_canonical_family_id(self.family_id)
        mode = _coerce_data_mode(self.data_mode)
        object.__setattr__(self, "data_mode", mode)
        _require_strict_bool(self.allow_pre_1926, "allow_pre_1926")
        _require_str_choice(self.bridge_mode, "bridge_mode", ("purify", "single_zero_residual"))
        for bname in (
            "use_cross_modal_consensus",
            "use_modwt",
            "use_kalman",
            "use_rmt",
            "use_james_stein",
            "use_precision_weights",
            "modwt_preserve_jumps",
            "consensus_coherence_gate",
        ):
            _require_strict_bool(getattr(self, bname), bname)
        _require_finite_float(self.kalman_blend, "kalman_blend", min_value=0.0, max_value=1.0)
        _require_str_choice(self.wavelet, "wavelet", ("haar", "d4", "db4", "sym4"))
        _require_strict_int(self.modwt_levels, "modwt_levels", min_value=1, max_value=12)
        _require_strict_int(self.modwt_mad_window, "modwt_mad_window", min_value=4)
        _require_str_choice(
            self.modwt_threshold_rule,
            "modwt_threshold_rule",
            ("bayes_shrink", "sure_shrink", "hybrid_sure"),
        )
        _require_finite_float(self.modwt_jump_z, "modwt_jump_z", strictly_positive=True)
        _require_finite_float(
            self.kalman_process_to_obs_ratio,
            "kalman_process_to_obs_ratio",
            strictly_positive=True,
        )
        _require_finite_float(
            self.kalman_drift_damping,
            "kalman_drift_damping",
            strictly_positive=True,
            max_value=1.0,
        )
        _require_str_choice(
            self.kalman_robust_mode,
            "kalman_robust_mode",
            ("student_t", "huber", "yaad_hybrid"),
        )
        _require_finite_float(self.kalman_df_nu, "kalman_df_nu", strictly_positive=True)
        _require_finite_float(self.kalman_huber_delta, "kalman_huber_delta", strictly_positive=True)
        _require_finite_float(self.kalman_shock_z, "kalman_shock_z", strictly_positive=True)
        _require_finite_float(self.stale_tau, "stale_tau", strictly_positive=True)
        rw = _require_strict_int(self.rmt_window, "rmt_window", min_value=4)
        _require_strict_int(self.rmt_min_periods, "rmt_min_periods", min_value=3, max_value=rw)
        _require_str_choice(
            self.rmt_method, "rmt_method", ("bbp_rie", "hybrid_rie", "lw_oracle_clipped")
        )
        _require_finite_float(
            self.rmt_bulk_residual_shrink,
            "rmt_bulk_residual_shrink",
            min_value=0.0,
            max_value=1.0,
        )
        _require_str_choice(
            self.js_method, "js_method", ("sure_eb", "james_stein_pos", "tweedie_eb")
        )
        _require_strict_int(self.weight_window, "weight_window", min_value=2)
        wl = _require_finite_float(self.weight_min, "weight_min", min_value=0.0)
        _require_finite_float(self.weight_max, "weight_max", min_value=wl, strictly_positive=True)
        _require_strict_int(self.consensus_window, "consensus_window", min_value=3)


@dataclass(frozen=True)
class V15CausalDenoisingNumpyOutput:
    """Pure IEEE ``FP64`` output bundle + canonical SHA-256 audit digest."""

    denoised_fp64: np.ndarray
    residual_noise_fp64: np.ndarray
    jump_shock_zscore_fp64: np.ndarray
    shock_mask: np.ndarray
    loss_weights_fp64: np.ndarray
    modwt_result: CausalMODWTResult | None
    kalman_result: CausalHuberKalmanResult | None
    rmt_result: CausalRMTCrossSectionalResult | None
    james_stein_result: CausalJamesSteinResult | None
    weights_result: CausalInverseNoiseWeightsResult | None
    consensus_result: CausalCrossModalConsensusResult | None
    audit_sha256: str
    schema_version: str
    enabled: bool


@dataclass(frozen=True)
class V15CausalDenoisingOutput:
    """Pure IEEE ``FP32`` neural output bundle ready for ``F1..F5`` forward & loss graphs."""

    denoised_fp32: Tensor
    residual_noise_fp32: Tensor
    jump_shock_zscore_fp32: Tensor
    shock_mask: Tensor
    loss_weights_fp32: Tensor
    audit_sha256: str
    family_id: str
    enabled: bool


def _std_to_var_saturated_fp64(std_arr: np.ndarray) -> np.ndarray:
    """Convert non-negative std to variance, saturating ``std > 1e150`` to ``1e300``."""
    fin = np.isfinite(std_arr)
    small = fin & (std_arr <= 1e150)
    s_safe = np.where(small, np.maximum(std_arr, 0.0), 0.0)
    return np.where(small, s_safe * s_safe, np.where(fin | (std_arr > 0.0), 1e300, 0.0))


def _impute_zero_var_per_partition_fp64(
    nv: np.ndarray,
    active_mask: np.ndarray,
    part_ids: np.ndarray,
) -> np.ndarray:
    """Replace ``nv == 0`` (e.g. IPO / Kalman init bar) with per-``FM-8`` median positive var.

    Leaves slices where *all* active assets have ``nv == 0`` unchanged so constant/burn-in slices
    pass through with exact positive homogeneity across ``[1e-12, 1e150]``.
    """
    out = nv.copy()
    t_len = out.shape[0]
    for pid in sorted(set(part_ids.tolist())):
        if pid == -1:
            continue
        cols = np.flatnonzero(part_ids == pid)
        for t in range(t_len):
            act = cols[active_mask[t, cols]]
            if act.size < 2:
                continue
            row = out[t, act]
            zero_m = row <= 0.0
            if not bool(np.any(zero_m)):
                continue
            pos = row[np.isfinite(row) & (row > 0.0)]
            if pos.size > 0:
                out[t, act[zero_m]] = _safe_median_1d_fp64(pos)
    return out


class V15CausalDenoisingPipeline(nn.Module):
    """Unified opt-in ``F1..F5`` causal denoising pipeline (pure IEEE ``FP32`` / upward ``FP64``).

    - ``config.enabled=False`` guarantees exact bit-for-bit ``0.000e+00`` identity pass-through.
    - ``bridge_mode="single_zero_residual"`` initializes its residual gate to exact ``0.0``
      (Single-Zero drop-in safety inside ``F1..F5``); ``bridge_mode="purify"`` returns direct
      FP32 denoised signals with differentiable straight-through gradients.
    - Enforces ``#1934`` in ``__init__()``, ``forward()``, and ``.backward()``.
    """

    def __init__(self, config: V15CausalDenoisingConfig | None = None) -> None:
        super().__init__()
        cfg = V15CausalDenoisingConfig() if config is None else config
        if not isinstance(cfg, V15CausalDenoisingConfig):
            raise TypeError(f"config must be V15CausalDenoisingConfig, got {type(cfg).__name__}")
        self.config: V15CausalDenoisingConfig = cfg
        # Single-Zero learnable residual gate (pure IEEE FP32, exact 0.0 at init)
        self.residual_gate = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        _assert_module_params_strict_fp32(self)

    def _validate_optional_inputs(
        self,
        *,
        t_len: int,
        n_assets: int,
        tags: np.ndarray,
        timestamps_ns: Any | None,
        streams: Any | None,
        streams_era_tags: Any | None,
        streams_staleness_age: Any | None,
        open_px: Any | None,
        high_px: Any | None,
        low_px: Any | None,
        close_px: Any | None,
        adv_usd: Any | None,
        matured_at_ts_ns: Any | None,
        decision_cutoff_ts_ns: int | None,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Fail-closed validation of ALL optional kwargs even when disabled or stage is off."""
        cfg = self.config
        if timestamps_ns is not None:
            _validate_timestamps_ns(
                timestamps_ns,
                name="timestamps_ns",
                data_mode=cfg.data_mode,
                expected_shape=(t_len,),
                allow_pre_1926=cfg.allow_pre_1926,
            )

        s_arr: np.ndarray | None = None
        s_tags: np.ndarray | None = None
        s_ages: np.ndarray | None = None
        if streams is not None:
            s_arr = _as_strict_fp64_array(streams, "streams", allowed_ndims=(3,))
            if s_arr.shape[:2] != (t_len, n_assets):
                raise ValueError(
                    f"streams leading shape {s_arr.shape[:2]} != signal shape {(t_len, n_assets)}"
                )
            if s_arr.shape[2] < 1:
                raise ValueError(f"streams must have M >= 1 modalities, got shape {s_arr.shape}")
            s_tags = _validate_era_tags(streams_era_tags, s_arr.shape, "streams_era_tags")
            s_ages = _validate_staleness_ages(
                streams_staleness_age, s_arr.shape, "streams_staleness_age"
            )
        else:
            if streams_era_tags is not None:
                raw_st = _as_strict_int64_array(
                    streams_era_tags, "streams_era_tags", allowed_enums=(EraTag,)
                )
                if raw_st.ndim != 3 or raw_st.shape[:2] != (t_len, n_assets) or raw_st.shape[2] < 1:
                    raise ValueError(
                        f"streams_era_tags shape {raw_st.shape} incompatible with "
                        f"signal shape {(t_len, n_assets)}"
                    )
                _validate_era_tags(raw_st, raw_st.shape, "streams_era_tags")
            if streams_staleness_age is not None:
                raw_sa = _as_strict_fp64_array(
                    streams_staleness_age, "streams_staleness_age", allowed_ndims=(3,)
                )
                if raw_sa.shape[:2] != (t_len, n_assets) or raw_sa.shape[2] < 1:
                    raise ValueError(
                        f"streams_staleness_age shape {raw_sa.shape} incompatible with "
                        f"signal shape {(t_len, n_assets)}"
                    )
                _validate_staleness_ages(raw_sa, raw_sa.shape, "streams_staleness_age")

        c_px: np.ndarray | None = None
        if close_px is not None:
            c_px = _as_strict_fp64_array(close_px, "close_px", allowed_ndims=(2,))
            if c_px.shape != (t_len, n_assets):
                raise ValueError(f"close_px shape {c_px.shape} != signal shape {(t_len, n_assets)}")

        # Effective active tags union: whenever cross-modal consensus is configured with streams,
        # validate OHLC/ADV & PIT maturity against BOTH primary-active AND consensus-rescued bars
        # unconditionally (even if use_james_stein, use_precision_weights, or enabled is False).
        val_tags = tags
        if s_arr is not None and s_tags is not None and cfg.use_cross_modal_consensus:
            eff_any_active = (tags != AVAIL_ERA_ABSENT) | np.any(s_tags != AVAIL_ERA_ABSENT, axis=2)
            val_tags = np.where(eff_any_active, AVAIL_FRESH, AVAIL_ERA_ABSENT).astype(np.int8)

        _validate_ohlc_and_adv(
            shape=(t_len, n_assets),
            tags=val_tags,
            open_px=open_px,
            high_px=high_px,
            low_px=low_px,
            adv_usd=adv_usd,
            close_px=c_px,
        )

        if (matured_at_ts_ns is None) != (decision_cutoff_ts_ns is None):
            raise ValueError(
                "matured_at_ts_ns and decision_cutoff_ts_ns must both be supplied or both be None"
            )
        if matured_at_ts_ns is not None and decision_cutoff_ts_ns is not None:
            cutoff = _validate_scalar_ts_ns(
                decision_cutoff_ts_ns,
                name="decision_cutoff_ts_ns",
                data_mode=cfg.data_mode,
                allow_pre_1926=cfg.allow_pre_1926,
            )
            mat_arr = _validate_timestamps_ns(
                matured_at_ts_ns,
                name="matured_at_ts_ns",
                data_mode=cfg.data_mode,
                expected_shape=(t_len, n_assets),
                allow_pre_1926=cfg.allow_pre_1926,
                require_monotonic=False,
            )
            unmat_active = (mat_arr > cutoff) & (val_tags != AVAIL_ERA_ABSENT)
            if bool(np.any(unmat_active)):
                n_bad = int(np.sum(unmat_active))
                max_bad = int(np.max(mat_arr[unmat_active]))
                raise PITMaturityViolationError(
                    f"PIT maturity violation: {n_bad} active observations have "
                    f"matured_at_ts_ns={max_bad} > decision_cutoff_ts_ns={cutoff}"
                )
        return s_arr, s_tags, s_ages, c_px

    def denoise_numpy_fp64(
        self,
        signal: Any,
        fm8_partition_ids: Any,
        *,
        era_tags: Any | None = None,
        staleness_age: Any | None = None,
        timestamps_ns: Any | None = None,
        streams: Any | None = None,
        streams_era_tags: Any | None = None,
        streams_staleness_age: Any | None = None,
        open_px: Any | None = None,
        high_px: Any | None = None,
        low_px: Any | None = None,
        close_px: Any | None = None,
        adv_usd: Any | None = None,
        matured_at_ts_ns: Any | None = None,
        decision_cutoff_ts_ns: int | None = None,
    ) -> V15CausalDenoisingNumpyOutput:
        """Execute enabled causal denoising stages strictly in upward IEEE ``FP64``."""
        cfg = self.config
        arr = _as_strict_fp64_array(signal, "signal", allowed_ndims=(2,))
        t_len, n_assets = arr.shape
        part_ids = _validate_fm8_partitions_1d(fm8_partition_ids, n_assets)
        tags = _validate_era_tags(era_tags, (t_len, n_assets), "era_tags")
        pad_cols = part_ids == -1
        has_pad_cols = bool(np.any(pad_cols))
        if has_pad_cols:
            tags = tags.copy()
            tags[:, pad_cols] = AVAIL_ERA_ABSENT
        ages = _validate_staleness_ages(staleness_age, (t_len, n_assets), "staleness_age")
        s_arr, s_tags, s_ages, c_px = self._validate_optional_inputs(
            t_len=t_len,
            n_assets=n_assets,
            tags=tags,
            timestamps_ns=timestamps_ns,
            streams=streams,
            streams_era_tags=streams_era_tags,
            streams_staleness_age=streams_staleness_age,
            open_px=open_px,
            high_px=high_px,
            low_px=low_px,
            close_px=close_px,
            adv_usd=adv_usd,
            matured_at_ts_ns=matured_at_ts_ns,
            decision_cutoff_ts_ns=decision_cutoff_ts_ns,
        )
        if has_pad_cols and s_tags is not None:
            s_tags = s_tags.copy()
            s_tags[:, pad_cols, :] = AVAIL_ERA_ABSENT

        raw_valid = (tags != AVAIL_ERA_ABSENT) & np.isfinite(arr)
        if not cfg.enabled:
            digest = _canonical_sha256_digest(
                {
                    "schema": SCHEMA_VERSION,
                    "enabled": False,
                    "family_id": cfg.family_id,
                    "shape": [t_len, n_assets],
                }
            )
            den_disabled = arr.copy()
            if has_pad_cols:
                den_disabled[:, pad_cols] = 0.0
            return V15CausalDenoisingNumpyOutput(
                denoised_fp64=den_disabled,
                residual_noise_fp64=np.zeros_like(arr),
                jump_shock_zscore_fp64=np.zeros_like(arr),
                shock_mask=np.zeros((t_len, n_assets), dtype=np.bool_),
                loss_weights_fp64=np.where(raw_valid, 1.0, 0.0),
                modwt_result=None,
                kalman_result=None,
                rmt_result=None,
                james_stein_result=None,
                weights_result=None,
                consensus_result=None,
                audit_sha256=digest,
                schema_version=SCHEMA_VERSION,
                enabled=False,
            )

        cur = arr.copy()
        cur_tags = tags
        cur_ages = ages
        cons_res: CausalCrossModalConsensusResult | None = None
        if cfg.use_cross_modal_consensus and s_arr is not None:
            cons_res = causal_cross_modal_consensus_denoise_fp64(
                s_arr,
                part_ids,
                era_tags=s_tags,
                staleness_age=s_ages,
                data_mode=cfg.data_mode,
                allow_pre_1926=cfg.allow_pre_1926,
                window=cfg.consensus_window,
                stale_tau=cfg.stale_tau,
                coherence_gate=cfg.consensus_coherence_gate,
                enabled=True,
            )
            cur = cons_res.consensus_signal.copy()
            # Preserve tri-state EraTag fidelity: ONLY count FRESH streams with positive consensus
            # weight (never let a gated-out FRESH outlier upgrade 100%-STALE_PIT to AVAIL_FRESH!).
            has_fresh = np.any((cons_res.modal_weights > 0.0) & (s_tags == AVAIL_FRESH), axis=2)
            cur_tags = np.where(
                has_fresh,
                AVAIL_FRESH,
                np.where(cons_res.active_mask, AVAIL_STALE_PIT, AVAIL_ERA_ABSENT),
            ).astype(np.int8)
            safe_s_ages = np.where(cons_res.modal_weights > 0.0, s_ages, 0.0)
            w_age = np.minimum(
                np.sum(cons_res.modal_weights * safe_s_ages, axis=2),
                _FP64_SAFE_MAX,
            )
            cur_ages = np.where(cur_tags == AVAIL_STALE_PIT, w_age, 0.0)
            if has_pad_cols:
                cur_tags[:, pad_cols] = AVAIL_ERA_ABSENT
                cur_ages[:, pad_cols] = 0.0

        # Normalize non-finite observations (NaN/±Inf with era_tags=None or STALE_PIT) into
        # AVAIL_ERA_ABSENT (-1) so MODWT+Kalman blending, RMT, James-Stein, and precision weights
        # never ingest phantom 0.5*level_prev spikes or bleed into peers in the same FM-8 partition.
        cur_tags = np.where(np.isfinite(cur), cur_tags, AVAIL_ERA_ABSENT).astype(np.int8)
        cur_ages = np.where(cur_tags == AVAIL_STALE_PIT, cur_ages, 0.0)

        modwt_res: CausalMODWTResult | None = None
        if cfg.use_modwt:
            modwt_res = causal_modwt_bayes_shrink_fp64(
                cur,
                era_tags=cur_tags,
                fm8_partition_ids=part_ids,
                data_mode=cfg.data_mode,
                allow_pre_1926=cfg.allow_pre_1926,
                wavelet=cfg.wavelet,
                n_levels=cfg.modwt_levels,
                mad_window=cfg.modwt_mad_window,
                threshold_rule=cfg.modwt_threshold_rule,
                preserve_jumps=cfg.modwt_preserve_jumps,
                jump_z_threshold=cfg.modwt_jump_z,
                enabled=True,
            )

        kal_res: CausalHuberKalmanResult | None = None
        if cfg.use_kalman:
            kal_res = causal_huber_kalman_state_space_fp64(
                cur,
                era_tags=cur_tags,
                staleness_age=cur_ages,
                fm8_partition_ids=part_ids,
                data_mode=cfg.data_mode,
                allow_pre_1926=cfg.allow_pre_1926,
                process_to_obs_ratio=cfg.kalman_process_to_obs_ratio,
                drift_damping=cfg.kalman_drift_damping,
                robust_mode=cfg.kalman_robust_mode,
                df_nu=cfg.kalman_df_nu,
                huber_delta=cfg.kalman_huber_delta,
                shock_z_threshold=cfg.kalman_shock_z,
                stale_tau=cfg.stale_tau,
                enabled=True,
            )

        if modwt_res is not None and kal_res is not None:
            kb = cfg.kalman_blend
            m_sig = modwt_res.denoised_signal
            k_sig = kal_res.filtered_level
            big_b = (np.abs(m_sig) > 1e300) | (np.abs(k_sig) > 1e300)
            if bool(np.any(big_b)):
                sc_b = np.where(big_b, 0.5, 1.0)
                blended_s = (1.0 - kb) * (m_sig * sc_b) + kb * (k_sig * sc_b)
                cur = np.where(
                    big_b,
                    np.clip(_safe_ldexp_arr(blended_s, 1), -_FP64_SAFE_MAX, _FP64_SAFE_MAX),
                    blended_s,
                )
            else:
                cur = (1.0 - kb) * m_sig + kb * k_sig
        elif modwt_res is not None:
            cur = modwt_res.denoised_signal.copy()
        elif kal_res is not None:
            cur = kal_res.filtered_level.copy()

        # Keep ERA_ABSENT / missing bars strictly zeroed before cross-sectional stages (RMT & JS)
        # while preserving Kalman's predict-only latent trajectory inside kalman_result.
        cur = np.where(cur_tags != AVAIL_ERA_ABSENT, cur, 0.0)

        rmt_res: CausalRMTCrossSectionalResult | None = None
        if cfg.use_rmt:
            rmt_res = causal_rmt_rie_cross_sectional_denoise_fp64(
                cur,
                part_ids,
                era_tags=cur_tags,
                data_mode=cfg.data_mode,
                allow_pre_1926=cfg.allow_pre_1926,
                window=cfg.rmt_window,
                min_periods=cfg.rmt_min_periods,
                method=cfg.rmt_method,
                bulk_residual_shrink=cfg.rmt_bulk_residual_shrink,
                enabled=True,
            )
            cur = rmt_res.denoised_signal.copy()

        w_res: CausalInverseNoiseWeightsResult | None = None
        eff_pre_js = (cur_tags != AVAIL_ERA_ABSENT) & np.isfinite(cur)
        loss_w = np.where(eff_pre_js, 1.0, 0.0)
        if cfg.use_precision_weights and c_px is not None:
            w_tags = np.where(eff_pre_js, cur_tags, AVAIL_ERA_ABSENT).astype(np.int8)
            w_ages = np.where(w_tags == AVAIL_STALE_PIT, cur_ages, 0.0)
            w_res = causal_inverse_noise_weights_fp64(
                c_px,
                part_ids,
                open_px=open_px,
                high_px=high_px,
                low_px=low_px,
                adv_usd=adv_usd,
                era_tags=w_tags,
                staleness_age=w_ages,
                data_mode=cfg.data_mode,
                allow_pre_1926=cfg.allow_pre_1926,
                window=cfg.weight_window,
                w_min=cfg.weight_min,
                w_max=cfg.weight_max,
                stale_tau=cfg.stale_tau,
                enabled=True,
            )
            loss_w = w_res.weights.copy()

        js_res: CausalJamesSteinResult | None = None
        if cfg.use_james_stein:
            if kal_res is not None:
                nv = _std_to_var_saturated_fp64(kal_res.pred_std)
            elif w_res is not None:
                nv = w_res.composite_noise_var.copy()
            elif modwt_res is not None:
                nv = _std_to_var_saturated_fp64(modwt_res.noise_std_levels[0])
            else:
                nv = np.ones((t_len, n_assets), dtype=np.float64)
            nv = _impute_zero_var_per_partition_fp64(nv, eff_pre_js, part_ids)
            js_res = causal_james_stein_shrinkage_fp64(
                cur,
                nv,
                part_ids,
                era_tags=cur_tags,
                matured_at_ts_ns=matured_at_ts_ns,
                decision_cutoff_ts_ns=decision_cutoff_ts_ns,
                data_mode=cfg.data_mode,
                allow_pre_1926=cfg.allow_pre_1926,
                method=cfg.js_method,
                enabled=True,
            )
            cur = js_res.shrunk_values.copy()

        # Combine jump-shock telemetry cleanly
        jump_z = np.zeros((t_len, n_assets), dtype=np.float64)
        shock_m = np.zeros((t_len, n_assets), dtype=np.bool_)
        if modwt_res is not None:
            jump_z = modwt_res.jump_shock_zscore.copy()
            shock_m |= modwt_res.jump_shock_mask
        if kal_res is not None:
            kz = kal_res.standardized_innovation
            jump_z = np.where(np.abs(kz) > np.abs(jump_z), kz, jump_z)
            shock_m |= kal_res.shock_flag

        # Preserve consensus-rescued bars where primary signal was NaN / ERA_ABSENT!
        eff_valid = (cur_tags != AVAIL_ERA_ABSENT) & np.isfinite(cur)
        cur_fin = np.where(eff_valid, cur, 0.0)
        resid = np.zeros_like(arr)
        if bool(np.any(raw_valid)):
            a_safe = np.where(raw_valid, arr, 0.0)
            c_safe = np.where(raw_valid & eff_valid, cur, 0.0)
            big_r = raw_valid & ((np.abs(a_safe) > 1e300) | (np.abs(c_safe) > 1e300))
            if bool(np.any(big_r)):
                sc_r = np.where(big_r, 0.5, 1.0)
                diff_r = a_safe * sc_r - c_safe * sc_r
                resid = np.where(
                    raw_valid,
                    np.where(
                        big_r,
                        np.clip(_safe_ldexp_arr(diff_r, 1), -_FP64_SAFE_MAX, _FP64_SAFE_MAX),
                        diff_r,
                    ),
                    0.0,
                )
            else:
                resid = np.where(raw_valid, a_safe - c_safe, 0.0)
        digest = _canonical_sha256_digest(
            {
                "schema": SCHEMA_VERSION,
                "enabled": True,
                "family_id": cfg.family_id,
                "data_mode": int(cfg.data_mode),
                "shape": [t_len, n_assets],
                "partitions": sorted(set(part_ids.tolist())),
                "stages": {
                    "consensus": cons_res is not None,
                    "modwt": modwt_res is not None,
                    "kalman": kal_res is not None,
                    "rmt": rmt_res is not None,
                    "james_stein": js_res is not None,
                    "precision_weights": w_res is not None,
                },
                "n_valid": int(np.sum(eff_valid)),
                "n_shocks": int(np.sum(shock_m)),
                "data_sha256": hashlib.sha256(
                    np.ascontiguousarray(cur_fin, dtype="<f8").tobytes()
                ).hexdigest(),
            }
        )
        return V15CausalDenoisingNumpyOutput(
            denoised_fp64=cur_fin,
            residual_noise_fp64=resid,
            jump_shock_zscore_fp64=jump_z,
            shock_mask=shock_m,
            loss_weights_fp64=loss_w,
            modwt_result=modwt_res,
            kalman_result=kal_res,
            rmt_result=rmt_res,
            james_stein_result=js_res,
            weights_result=w_res,
            consensus_result=cons_res,
            audit_sha256=digest,
            schema_version=SCHEMA_VERSION,
            enabled=True,
        )

    def forward(
        self,
        signal: Tensor,
        fm8_partition_ids: Tensor | np.ndarray | Sequence[int],
        *,
        era_tags: Tensor | np.ndarray | None = None,
        staleness_age: Tensor | np.ndarray | None = None,
        timestamps_ns: Tensor | np.ndarray | None = None,
        streams: Tensor | np.ndarray | None = None,
        streams_era_tags: Tensor | np.ndarray | None = None,
        streams_staleness_age: Tensor | np.ndarray | None = None,
        open_px: Tensor | np.ndarray | None = None,
        high_px: Tensor | np.ndarray | None = None,
        low_px: Tensor | np.ndarray | None = None,
        close_px: Tensor | np.ndarray | None = None,
        adv_usd: Tensor | np.ndarray | None = None,
        matured_at_ts_ns: Tensor | np.ndarray | None = None,
        decision_cutoff_ts_ns: int | None = None,
    ) -> V15CausalDenoisingOutput:
        """Pure IEEE ``FP32`` PyTorch forward with upward ``FP64`` math & ``#1934`` bwd guard."""
        sig_t = _assert_ieee_tensor(signal, "signal")
        if sig_t.dtype != torch.float32:
            raise TypeError(
                f"STRICT_FP32_POLICY_VIOLATION (#1934): neural forward requires torch.float32 "
                f"I/O, got {sig_t.dtype} (use denoise_numpy_fp64 for FP64 pipelines)"
            )
        if sig_t.ndim != 2:
            raise ValueError(f"signal must have shape (T, N), got {tuple(sig_t.shape)}")
        assert_strict_ieee_fp32_runtime(sig_t.device)
        _assert_module_params_strict_fp32(self)

        dev = sig_t.device
        t_len, n_assets = sig_t.shape
        part_ids_f = _validate_fm8_partitions_1d(fm8_partition_ids, n_assets)
        tags_np = _validate_era_tags(era_tags, (t_len, n_assets), "era_tags")
        if bool(np.any(part_ids_f == -1)):
            tags_np = tags_np.copy()
            tags_np[:, part_ids_f == -1] = AVAIL_ERA_ABSENT
        if not self.config.enabled:
            _validate_staleness_ages(staleness_age, (t_len, n_assets), "staleness_age")
            self._validate_optional_inputs(
                t_len=t_len,
                n_assets=n_assets,
                tags=tags_np,
                timestamps_ns=timestamps_ns,
                streams=streams,
                streams_era_tags=streams_era_tags,
                streams_staleness_age=streams_staleness_age,
                open_px=open_px,
                high_px=high_px,
                low_px=low_px,
                close_px=close_px,
                adv_usd=adv_usd,
                matured_at_ts_ns=matured_at_ts_ns,
                decision_cutoff_ts_ns=decision_cutoff_ts_ns,
            )
            valid_t = torch.from_numpy(tags_np != AVAIL_ERA_ABSENT).to(device=dev) & torch.isfinite(
                sig_t
            )
            out_id = _guard_backward_fp32(sig_t, self)
            digest = _canonical_sha256_digest(
                {
                    "schema": SCHEMA_VERSION,
                    "enabled": False,
                    "family_id": self.config.family_id,
                    "shape": [t_len, n_assets],
                }
            )
            return V15CausalDenoisingOutput(
                denoised_fp32=out_id,
                residual_noise_fp32=torch.zeros_like(sig_t),
                jump_shock_zscore_fp32=torch.zeros_like(sig_t),
                shock_mask=torch.zeros((t_len, n_assets), dtype=torch.bool, device=dev),
                loss_weights_fp32=torch.where(
                    valid_t,
                    torch.ones_like(sig_t),
                    torch.zeros_like(sig_t),
                ),
                audit_sha256=digest,
                family_id=self.config.family_id,
                enabled=False,
            )

        np_out = self.denoise_numpy_fp64(
            sig_t,
            fm8_partition_ids,
            era_tags=tags_np,
            staleness_age=staleness_age,
            timestamps_ns=timestamps_ns,
            streams=streams,
            streams_era_tags=streams_era_tags,
            streams_staleness_age=streams_staleness_age,
            open_px=open_px,
            high_px=high_px,
            low_px=low_px,
            close_px=close_px,
            adv_usd=adv_usd,
            matured_at_ts_ns=matured_at_ts_ns,
            decision_cutoff_ts_ns=decision_cutoff_ts_ns,
        )
        den_t = torch.from_numpy(_safe_fp64_to_fp32(np_out.denoised_fp64)).to(device=dev)
        res_t = torch.from_numpy(_safe_fp64_to_fp32(np_out.residual_noise_fp64)).to(device=dev)
        jz_t = torch.from_numpy(_safe_fp64_to_fp32(np_out.jump_shock_zscore_fp64)).to(device=dev)
        sm_t = torch.from_numpy(np_out.shock_mask.copy()).to(device=dev)
        lw_t = torch.from_numpy(_safe_fp64_to_fp32(np_out.loss_weights_fp64)).to(device=dev)

        # Mask NaN/Inf, primary ERA_ABSENT (-1), AND all-absent consensus bars so neither forward
        # values nor backward grads leak from absent/sentinel observations in either bridge mode.
        primary_active_np = tags_np != AVAIL_ERA_ABSENT
        if np_out.consensus_result is not None:
            primary_active_np = primary_active_np & np_out.consensus_result.active_mask
        raw_active_t = torch.from_numpy(primary_active_np).to(device=dev) & torch.isfinite(sig_t)
        sig_safe = torch.where(raw_active_t, sig_t, torch.zeros_like(sig_t))
        if self.config.bridge_mode == "single_zero_residual":
            # Upward IEEE FP64 delta + clamp prevents FP32 overflow (0.0 * ±inf = NaN at ±3e38)
            gate_f64 = torch.tanh(self.residual_gate.to(device=dev, dtype=torch.float64))
            delta_f64 = (den_t.to(torch.float64) - sig_safe.detach().to(torch.float64)).clamp(
                -_FP32_SAFE_MAX, _FP32_SAFE_MAX
            )
            y_out = (
                (sig_safe.to(torch.float64) + gate_f64 * delta_f64)
                .clamp(-_FP32_SAFE_MAX, _FP32_SAFE_MAX)
                .to(torch.float32)
            )
        else:
            # Straight-through exact denoised FP32 forward with zero (sig + (den - sig)) loss
            # and zero gradient leak on ERA_ABSENT / NaN positions.
            y_out = den_t + (sig_safe - sig_safe.detach()) + 0.0 * self.residual_gate.to(device=dev)

        y_out = _guard_backward_fp32(y_out, self)
        return V15CausalDenoisingOutput(
            denoised_fp32=y_out,
            residual_noise_fp32=res_t,
            jump_shock_zscore_fp32=jz_t,
            shock_mask=sm_t,
            loss_weights_fp32=lw_t,
            audit_sha256=np_out.audit_sha256,
            family_id=self.config.family_id,
            enabled=True,
        )
