"""V15 Tier B (Commit 3): Unified All-Sources Causal Signal Purifier (`CE-DENOISE-2/3/5`).

Clean-room, vectorized, strictly causal (``0.000e+00`` future-mutation drift), hard ``FM-8``
isolated (``0.000e+00`` cross-market bleed), scale-invariant (``<= 1e-13`` FP64 / ``<= 1e-6``
FP32), pure IEEE ``FP32`` neural I/O with upward IEEE ``FP64`` internal compensated math
(``#1934``, zero ``BF16``/``FP16``/``FP8``/``TF32``/``autocast``) signal-purification layer
covering all 6 MARS-TITAN V15 modality classes:

- ``ohlcv_daily`` (daily OHLCV bars, ``1926->HOY`` & ``2000->HOY``)
- ``intraday_1m`` (1-minute tape & rescued intraday sessions)
- ``macro_fred`` (FRED / ALFRED PIT macro, Shiller, World Bank, CBOE)
- ``high_density_b9`` (B9 orthogonal packs: Net Liquidity, CFTC COT, Ken French, Binance, FINRA)
- ``fda_overlay`` (D3 full-dataset audit overlays & corporate-action/delisting masks)
- ``news_text_emb`` (B3 / QuantMind news, SEC 8-K, CNINFO & text embeddings)

Directly closes three audited defects from
``docs/research/v15_carbon_denoising_candles_anti_hallucination.md`` without modifying any
frozen Tier A file (``zero_noise_purifier.py`` remains untouched):

1. **``CE-DENOISE-3`` (``CausalPerAssetFFD``):**
   - Never backfills FFD burn-in ``[0 : width - 1]`` (or post-gap warm-up rows) with raw price
     levels (eliminating the ``145.9 sigma`` raw-level-to-FFD cliff seam). Burn-in rows receive
     neutral ``0.0`` masked payload, ``valid_mask = False``, and
     ``availability = EraTag.ERA_ABSENT (-1)``.
   - Fits ``ffd_orders_[asset]`` independently per asset strictly inside its ``FM-8`` bucket
     and strictly on Mode A (``< 2024-01-01T00:00:00Z``) purged causal prefix — unconditionally
     rejecting Mode B fitting and full-sample silent auto-fit lookahead.
   - Vectorized exact ``FP64`` weight recurrence ``w_k = -w_{k-1} * (d - k + 1) / k``, anchor-
     subtracted row-independent fast causal path (``0.000e+00`` parity vs direct sum,
     ``0.000e+00`` future drift), per-row ``conv1d_causal`` (zero whole-segment prescale), and
     ``fft_overlap_save`` (strictly delegates to ``direct_exact`` when ``strict_causal=True``
     default because finite-precision FFT butterflies algebraically leak ``O(eps * |x_{>t}|)``;
     raw block ``rfft`` overlap-save is unlocked only with explicit ``strict_causal=False`` for
     offline speed comparison).
2. **``CE-DENOISE-5`` (``VolumeProtectedCausalHampel``):**
   - Strictly trailing causal window ``[t - W : t - 1]`` (``exclude_current=True`` default)
     using **only ``FRESH (+1)`` finite observations** (excluding ``STALE_PIT (0)`` carried-
     forward bars) for rolling median and ``1.482602218505602 * MAD``.
   - Degenerate ``MAD == 0`` protection: falls back to scale-invariant causal
     ``sqrt(pi/2) * MeanAD`` when the trailing window has partial variation (e.g. fractional
     tick grids), and skips clamping under ``flat_window_policy="skip"`` (default) when the
     trailing window is 100% constant (e.g. pegged FX/policy rates).
   - Dual-gate volume + event protection with overflow/underflow-proof volume ratio across
     ``[5e-324, 1.79e308]``: isolated low-volume bad ticks are repaired, while genuine
     high-volume jumps and flagged events are ``100%`` preserved.
3. **``CE-DENOISE-2`` (``CausalOHLCVSanitizer``):**
   - Scale-invariant relative true-range floor ``max(8 * causal_med_TR, eps_rel * |price|)``,
     eliminating the ``500x`` flat-bar micro-dust blowup with exact multiplicative scale
     invariance (``<= 1e-13`` FP64, ``<= 1e-6`` FP32).
   - Non-destructive OHLC envelope repair + uint32 bitmask diagnostic flags, NaN/negative-
     volume isolation (never polluting trailing volume medians), warm-up Doji protection,
     strictly causal post-bad-tick return reconciliation, stale-close consecutive run counter,
     and strictly causal log-dollar-volume-protected unadjusted-split-cliff sentinel.
4. **``AllSourcesSignalPurifier`` & ``CausalSignalPurifierBridgeFP32``:**
   - Exact 1-ns overflow-safe integer PIT ``obs_ts_ns <= as_of_ts_ns <= decision_ts_ns``
     enforcement, Mode A fail-closed seal (``< 2024-01-01T00:00:00Z``), pre-1970 negative
     signed-``int64`` UTC nanosecond support, causal exponential staleness decay weights,
     ``FM-8``-isolated causal SNR & log-space scale-invariant noise-reduction ratio, immutable
     ``MappingProxyType`` configs & canonical SHA-256 ``PurificationAuditDigest``
     (``allow_nan=False``), ``enabled=False => 0.000e+00`` identity pass-through, and
     differentiable pure-IEEE-``FP32`` Single-Zero (``W_out = 0``) opt-in bridge scoped
     strictly to ``CANONICAL_FIVE_FAMILIES`` (``"F1".."F5"``), defaulting to canonical
     ``HorizonId.H_O2O`` while supporting all closed ``HorizonId`` wire slots, with full
     PyTorch 2.14 ``#1934`` runtime guards in ``__init__()``, ``forward()``, and ``.backward()``.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum, IntEnum, IntFlag, StrEnum
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from mars_titan.v15.contracts.types import (
    EARLIEST_VALID_TS_NS,
    INT64_MAX,
    INT64_MIN,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    EraTag,
    HorizonId,
    SealViolationError,
)
from mars_titan.v15.data_pipeline.zero_noise_purifier import (
    adf_test_fp64,
    kpss_test_fp64,
)
from mars_titan.v15.kernels.exact_numerics import neumaier_sum_fp64
from mars_titan.v15.tier_b.regime_killswitch_ttt import (
    LEGAL_FM8_MARKET_INSTRUMENT_PAIRS,
    LEGAL_FM8_PARTITION_IDS,
    encode_fm8_partition_id,
)

# Local mirror of the immutable canonical 5-family boundary (avoids import-time
# torch.backends side effects from intra_family_deep_coupling; zero mutation on import).
CANONICAL_FIVE_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")


def assert_canonical_family_id(family_id: Any) -> str:
    """Validate strictly that ``type(family_id) is str`` and exact member of ``F1``–``F5``."""
    if type(family_id) is not str:
        raise TypeError(
            f"family_id must be exact str in {CANONICAL_FIVE_FAMILIES}, "
            f"got {type(family_id).__name__}"
        )
    if family_id not in CANONICAL_FIVE_FAMILIES:
        raise ValueError(
            f"STRICT_5_FAMILY_BOUNDARY: {family_id!r} is NOT a canonical family ID. "
            f"ONLY exact {CANONICAL_FIVE_FAMILIES} are permitted (NO 6th family, NO whitespace/"
            "case aliasing, NO separate V12.x/3MEM/OMNI silos — all variations live inside F1..F5)."
        )
    return family_id


# P0-5: Do NOT mutate torch.backends.cudnn.allow_tf32 at module import time; callers invoke
# enforce_strict_ieee_fp32() explicitly at runtime entrypoints.


__all__ = [
    "ALL_MODALITY_CLASSES",
    "AVAIL_ERA_ABSENT",
    "AVAIL_FRESH",
    "AVAIL_STALE_PIT",
    "CANONICAL_FIVE_FAMILIES",
    "CANONICAL_HORIZON_O2O",
    "CANONICAL_SPLIT_RATIOS",
    "DEFAULT_MODALITY_POLICIES",
    "EXTENDED_FM8_BUCKET_IDS",
    "FLAG_BAD_TICK",
    "FLAG_EARNINGS_PRESERVED",
    "FLAG_NEG_VOLUME",
    "FLAG_NONE",
    "FLAG_NONPOS_PRICE",
    "FLAG_NON_FINITE",
    "FLAG_OHLC_INVERTED",
    "FLAG_PHANTOM_WICK",
    "FLAG_SPLIT_CLIFF",
    "FLAG_STALE_FLAT",
    "LEGAL_FM8_MARKET_INSTRUMENT_PAIRS",
    "LEGAL_FM8_PARTITION_IDS",
    "MAD_TO_SIGMA",
    "MEANAD_TO_SIGMA",
    "NS_PER_DAY",
    "NS_PER_HOUR",
    "NS_PER_MINUTE",
    "NS_PER_SECOND",
    "PURIFIER_SCHEMA_VERSION",
    "AllSourcesPurifierConfig",
    "AllSourcesPurifierOutput",
    "AllSourcesSignalPurifier",
    "CausalFFDConfig",
    "CausalFFDResult",
    "CausalHampelConfig",
    "CausalHampelOutput",
    "CausalOHLCVConfig",
    "CausalOHLCVResult",
    "CausalOHLCVSanitizer",
    "CausalPerAssetFFD",
    "CausalSignalPurifierBridgeFP32",
    "MacroAssetBucket",
    "ModalityClass",
    "ModalityPITPolicy",
    "OHLCVDiagnosticFlag",
    "PITViolationError",
    "PurificationAuditDigest",
    "VolumeProtectedCausalHampel",
    "assert_canonical_family_id",
    "assert_strict_ieee_fp32_runtime",
    "causal_ffd_1d_fp64",
    "causal_ffd_direct_sum_oracle_fp64",
    "compute_causal_snr_db_fp64",
    "compute_ffd_weights_exact_fp64",
    "compute_staleness_decay_weights_fp64",
    "dyadic_prescale_fp64",
    "dyadic_unscale_fp64",
    "encode_fm8_partition_id",
    "enforce_strict_ieee_fp32",
    "safe_cast_fp64_to_fp32",
    "validate_fm8_buckets",
    "validate_pit_timestamps_ns",
]

# ---------------------------------------------------------------------------
# Canonical Constants & Closed Enums
# ---------------------------------------------------------------------------

PURIFIER_SCHEMA_VERSION: str = "v15.all_sources_signal_purifier.1"
CANONICAL_HORIZON_O2O: HorizonId = HorizonId.H_O2O  # wire code 5

AVAIL_ERA_ABSENT: int = int(EraTag.ERA_ABSENT)  # -1
AVAIL_STALE_PIT: int = int(EraTag.STALE_PIT)  # 0
AVAIL_FRESH: int = int(EraTag.FRESH)  # +1

MAD_TO_SIGMA: float = 1.482602218505602
MEANAD_TO_SIGMA: float = math.sqrt(math.pi / 2.0)  # 1.2533141373155001
_LN2: float = math.log(2.0)
_FP32_SAFE_MAX: float = 3.4028234e38  # Strictly below float32.max rounding-to-inf threshold
_FP64_MAX: float = float(np.finfo(np.float64).max)
_DYADIC_HI: float = 1e120
_DYADIC_LO: float = 1e-120
_DYADIC_STEP: int = 512
_SIGN_BIT_U64: np.uint64 = np.uint64(1 << 63)
_UINT64_MAX_PY: int = (1 << 64) - 1
_CANON_NAN_F32: np.float32 = np.frombuffer(b"\x00\x00\xc0\x7f", dtype="<f4")[0]
_REDUCED_DTYPE_NAMES: frozenset[str] = frozenset(
    {
        "float16",
        "half",
        "bfloat16",
        "float8_e4m3fn",
        "float8_e4m3fnuz",
        "float8_e5m2",
        "float8_e5m2fnuz",
        "float8_e8m0fnu",
        "float4_e2m1fn_x2",
    }
)

NS_PER_SECOND: int = 1_000_000_000
NS_PER_MINUTE: int = 60 * NS_PER_SECOND
NS_PER_HOUR: int = 3_600 * NS_PER_SECOND
NS_PER_DAY: int = 86_400 * NS_PER_SECOND

# Common forward & reverse corporate split ratios (price_t / price_{t-1})
CANONICAL_SPLIT_RATIOS: tuple[float, ...] = (
    1.0 / 100.0,
    1.0 / 50.0,
    1.0 / 25.0,
    1.0 / 20.0,
    1.0 / 15.0,
    1.0 / 12.0,
    1.0 / 10.0,
    1.0 / 8.0,
    1.0 / 7.0,
    1.0 / 6.0,
    1.0 / 5.0,
    1.0 / 4.0,
    1.0 / 3.0,
    0.4,
    0.5,
    2.0 / 3.0,
    1.5,
    2.0,
    2.5,
    3.0,
    4.0,
    5.0,
    6.0,
    7.0,
    8.0,
    10.0,
    12.0,
    15.0,
    20.0,
    25.0,
    50.0,
    100.0,
)


class PITViolationError(ValueError):
    """Raised when a point-in-time clock check fails (e.g. ``as_of_ts_ns > decision_ts_ns``)."""


class ModalityClass(StrEnum):
    """Closed enumeration of all 6 V15 data-source modality classes."""

    OHLCV_DAILY = "ohlcv_daily"
    INTRADAY_1M = "intraday_1m"
    MACRO_FRED = "macro_fred"
    HIGH_DENSITY_B9 = "high_density_b9"
    FDA_OVERLAY = "fda_overlay"
    NEWS_TEXT_EMB = "news_text_emb"


ALL_MODALITY_CLASSES: tuple[ModalityClass, ...] = tuple(ModalityClass)


class MacroAssetBucket(IntEnum):
    """Extended non-overlapping cross-asset FM-8 bucket codes (``>= 256``, never colliding
    with canonical ``market_id * 16 + instrument_type`` codes ``<= 53``).
    """

    EU_EQ = 257
    APAC_EX_CN = 258
    FX = 259
    RATES = 260
    COMMODITIES = 261
    VOL = 262


EXTENDED_FM8_BUCKET_IDS: frozenset[int] = LEGAL_FM8_PARTITION_IDS | frozenset(
    int(b) for b in MacroAssetBucket
)


class OHLCVDiagnosticFlag(IntFlag):
    """Non-destructive ``uint32`` per-bar diagnostic bitmask."""

    FLAG_NONE = 0
    FLAG_BAD_TICK = 1 << 0
    FLAG_PHANTOM_WICK = 1 << 1
    FLAG_OHLC_INVERTED = 1 << 2
    FLAG_STALE_FLAT = 1 << 3
    FLAG_SPLIT_CLIFF = 1 << 4
    FLAG_NON_FINITE = 1 << 5
    FLAG_EARNINGS_PRESERVED = 1 << 6
    FLAG_NONPOS_PRICE = 1 << 7
    FLAG_NEG_VOLUME = 1 << 8


FLAG_NONE: int = int(OHLCVDiagnosticFlag.FLAG_NONE)
FLAG_BAD_TICK: int = int(OHLCVDiagnosticFlag.FLAG_BAD_TICK)
FLAG_PHANTOM_WICK: int = int(OHLCVDiagnosticFlag.FLAG_PHANTOM_WICK)
FLAG_OHLC_INVERTED: int = int(OHLCVDiagnosticFlag.FLAG_OHLC_INVERTED)
FLAG_STALE_FLAT: int = int(OHLCVDiagnosticFlag.FLAG_STALE_FLAT)
FLAG_SPLIT_CLIFF: int = int(OHLCVDiagnosticFlag.FLAG_SPLIT_CLIFF)
FLAG_NON_FINITE: int = int(OHLCVDiagnosticFlag.FLAG_NON_FINITE)
FLAG_EARNINGS_PRESERVED: int = int(OHLCVDiagnosticFlag.FLAG_EARNINGS_PRESERVED)
FLAG_NONPOS_PRICE: int = int(OHLCVDiagnosticFlag.FLAG_NONPOS_PRICE)
FLAG_NEG_VOLUME: int = int(OHLCVDiagnosticFlag.FLAG_NEG_VOLUME)


# ---------------------------------------------------------------------------
# Strict #1934 Pure IEEE FP32 Runtime Enforcement (PyTorch 2.14 Hierarchy)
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
    """Assign an attribute without invoking its descriptor ``__get__`` (avoids ``hasattr``)."""
    try:
        setattr(obj, attr, value)
    except AttributeError:
        pass


def enforce_strict_ieee_fp32() -> None:
    """Configure PyTorch 2.14+ cleanly for strict IEEE-754 FP32 across all backends (#1934).

    Never calls ``hasattr()`` on PyTorch 2.14 ``ContextProp`` descriptors (which triggers
    ``__get__`` and raises mixed-API ``RuntimeError`` when conv/RNN flags diverge). Resets
    all ``fp32_precision`` nodes to ``"none"`` first, sets ``float32_matmul_precision`` to
    ``"highest"``, disables legacy ``cuda.matmul.allow_tf32`` and ``cudnn.allow_tf32``, pins
    ``mkldnn{,.matmul,.conv,.rnn}.fp32_precision = "ieee"``, and only writes
    ``mkldnn.allow_tf32 = False`` when truthy (avoids Intel-GPU ``UserWarning`` under
    ``-W error``).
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


def _read_backend_flag(obj: Any, attr: str, label: str) -> tuple[bool, Any]:
    """Read a PyTorch backend flag without ``hasattr()``, wrapping mixed-API errors."""
    try:
        return True, getattr(obj, attr)
    except AttributeError:
        return False, None
    except RuntimeError as exc:
        raise RuntimeError(f"V15 #1934 precision violation reading {label}.{attr}: {exc}") from exc


def assert_strict_ieee_fp32_runtime(
    device: torch.device | None = None,
    *,
    check_cudnn_tf32: bool = True,
) -> None:
    """Fail closed on autocast, TF32, MKL-DNN bf16, or reduced default dtype (#1934).

    Inspects the full PyTorch 2.14 ``fp32_precision`` hierarchy **before** querying legacy
    ``get_float32_matmul_precision()`` / ``allow_tf32`` flags, without calling ``hasattr()``,
    and wraps any mixed-API ``RuntimeError`` with ``"V15 #1934 precision violation"``.
    """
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

    must_check_cudnn = _require_strict_bool(check_cudnn_tf32, "check_cudnn_tf32")

    # 1. New PyTorch 2.14 fp32_precision hierarchy FIRST (no hasattr!)
    for label, obj in _iter_fp32_precision_nodes(include_cudnn=must_check_cudnn):
        present, prec = _read_backend_flag(obj, "fp32_precision", label)
        if not present:
            continue
        if prec is not None and str(prec).lower() not in ("ieee", "none"):
            raise RuntimeError(
                f"V15 #1934 precision violation: {label}.fp32_precision={prec!r} is forbidden; "
                "must be 'ieee' or 'none'."
            )

    # 2. Legacy global matmul & allow_tf32 flags (wrapping mixed-API RuntimeErrors)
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
                "is forbidden; pure IEEE FP32 is mandatory."
            )

    mkldnn_be = getattr(torch.backends, "mkldnn", None)
    if mkldnn_be is not None:
        present, mk_tf32 = _read_backend_flag(mkldnn_be, "allow_tf32", "mkldnn")
        if present and mk_tf32 is True:
            raise RuntimeError(
                "V15 #1934 precision violation: torch.backends.mkldnn.allow_tf32=True "
                "is forbidden; pure IEEE FP32 is mandatory."
            )

    if must_check_cudnn:
        cudnn_be = getattr(torch.backends, "cudnn", None)
        if cudnn_be is not None:
            present, cd_tf32 = _read_backend_flag(cudnn_be, "allow_tf32", "cudnn")
            if present and bool(cd_tf32):
                raise RuntimeError(
                    "V15 #1934 precision violation: torch.backends.cudnn.allow_tf32=True "
                    "is forbidden; pure IEEE FP32 is mandatory."
                )


# ---------------------------------------------------------------------------
# Low-Level Exact Numerical & Validation Helpers
# ---------------------------------------------------------------------------


def _require_strict_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be strict bool, got {type(value).__name__} ({value!r})")
    return value


def _safe_int_repr_asp(val: int) -> str:
    if val.bit_length() > 128:
        sign = "-" if val < 0 else "+"
        return f"<int sign={sign} bit_length={val.bit_length()}>"
    return str(val)


def _safe_val_repr_asp(val: Any) -> str:
    if isinstance(val, int) and not isinstance(val, bool):
        return _safe_int_repr_asp(val)
    return repr(val)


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
            f"({_safe_val_repr_asp(value)})"
        )
    if iv.bit_length() > 2048:
        raise ValueError(
            f"INTEGER_MAGNITUDE_EXCEEDED: {name} exceeds 2048-bit limit ({_safe_int_repr_asp(iv)})"
        )
    if min_value is not None and iv < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {_safe_int_repr_asp(iv)}")
    if max_value is not None and iv > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {_safe_int_repr_asp(iv)}")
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
    if isinstance(value, (bool, np.bool_, Enum, complex, np.complexfloating)):
        raise TypeError(
            f"{name} must be finite IEEE float (not {type(value).__name__}), got {value!r}"
        )
    if isinstance(value, np.float16) or (
        hasattr(value, "dtype") and str(value.dtype).lower() in _REDUCED_DTYPE_NAMES
    ):
        raise TypeError(
            f"{name} violates V15 #1934 pure IEEE FP32/FP64 policy: got {type(value).__name__}"
        )
    if not isinstance(value, (int, float, np.floating)):
        raise TypeError(
            f"{name} must be finite IEEE float/int, got {type(value).__name__} ({value!r})"
        )
    if isinstance(value, np.floating) and value.dtype not in (np.float32, np.float64):
        raise TypeError(
            f"{name} violates V15 #1934 pure IEEE FP32/FP64 policy: got dtype={value.dtype}"
        )
    if type(value) is int and value.bit_length() > 1024:
        raise ValueError(f"{name} overflows IEEE FP64 ({_safe_int_repr_asp(value)})")
    try:
        fv = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows IEEE FP64 ({_safe_val_repr_asp(value)})") from exc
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


def _coerce_data_mode(mode: DataMode | str | int) -> DataMode:
    if type(mode) is DataMode:
        return mode
    if isinstance(mode, (bool, np.bool_, Enum)):
        raise TypeError(
            f"data_mode must be mars_titan.v15.contracts.types.DataMode, got {type(mode).__name__}"
        )
    if isinstance(mode, (np.timedelta64, np.datetime64)):
        raise TypeError(f"Unsupported data_mode type {type(mode).__name__}")
    if type(mode) is int or (isinstance(mode, np.signedinteger) and mode.dtype.kind == "i"):
        iv = int(mode)
        if iv == int(DataMode.MODE_A_PRE2024):
            return DataMode.MODE_A_PRE2024
        if iv == int(DataMode.MODE_B_LIVE_T0):
            return DataMode.MODE_B_LIVE_T0
        raise ValueError(f"Invalid data_mode int {_safe_int_repr_asp(iv)}; expected 0 or 1")
    if type(mode) is str:
        norm = mode.strip().upper()
        if norm in ("MODE_A", "MODE_A_PRE2024", "RESEARCH_HISTORICAL"):
            return DataMode.MODE_A_PRE2024
        if norm in ("MODE_B", "MODE_B_LIVE_T0", "LIVE_PRODUCTION"):
            return DataMode.MODE_B_LIVE_T0
        raise ValueError(f"Unsupported data_mode string {mode!r}")
    raise TypeError(f"Unsupported data_mode type {type(mode).__name__}")


def _coerce_modality(modality: ModalityClass | str) -> ModalityClass:
    if type(modality) is ModalityClass:
        return modality
    if type(modality) is str:
        try:
            return ModalityClass(modality.strip().lower())
        except ValueError as exc:
            raise ValueError(
                f"Unknown modality {modality!r}; expected one of "
                f"{[m.value for m in ALL_MODALITY_CLASSES]}"
            ) from exc
    raise TypeError(f"modality must be ModalityClass or str, got {type(modality).__name__}")


def _validate_py_int_tree(
    obj: Any,
    name: str,
    allowed_enum_types: tuple[type[Enum], ...] = (),
    _seen: set[int] | None = None,
) -> None:
    """Recursively reject bool, float, unsigned int, cycles & foreign Enum inside sequences."""
    if isinstance(obj, (list, tuple)):
        seen = set() if _seen is None else _seen
        oid = id(obj)
        if oid in seen:
            raise ValueError(f"{name} contains a cyclic Python sequence")
        seen.add(oid)
        try:
            for item in obj:
                _validate_py_int_tree(item, name, allowed_enum_types, seen)
        finally:
            seen.discard(oid)
        return
    if isinstance(obj, (bool, np.bool_)):
        raise TypeError(f"{name} contains forbidden bool element {obj!r}")
    if isinstance(obj, Enum):
        if allowed_enum_types and type(obj) in allowed_enum_types:
            iv = int(obj.value)
            if iv < INT64_MIN or iv > INT64_MAX:
                raise ValueError(f"{name} element {iv} overflows signed int64")
            return
        raise TypeError(f"{name} contains forbidden Enum element {type(obj).__name__}.{obj.name}")
    if isinstance(obj, np.unsignedinteger):
        iv = int(obj)
        if iv > INT64_MAX:
            raise ValueError(f"{name} unsigned integer {iv} overflows signed int64")
        raise TypeError(f"{name} must be exact signed integer, got unsigned {type(obj).__name__}")
    if isinstance(obj, (int, np.signedinteger)):
        iv = int(obj)
        if iv < INT64_MIN or iv > INT64_MAX:
            raise ValueError(f"{name} element {iv} overflows signed int64")
        return
    if isinstance(obj, np.ndarray) and obj.dtype == np.object_:
        seen = set() if _seen is None else _seen
        oid = id(obj)
        if oid in seen:
            raise ValueError(f"{name} contains a cyclic object array")
        seen.add(oid)
        try:
            _validate_py_int_tree(obj.ravel().tolist(), name, allowed_enum_types, seen)
        finally:
            seen.discard(oid)
        return
    if isinstance(obj, (np.ndarray, Tensor)):
        _as_checked_int64_array(obj, name, allowed_enum_types=allowed_enum_types)
        return
    raise TypeError(f"{name} contains non-signed-integer element {obj!r} ({type(obj).__name__})")


def _as_checked_int64_array(
    raw: Any,
    name: str,
    *,
    expected_ndim: int | None = None,
    allowed_enum_types: tuple[type[Enum], ...] = (),
) -> np.ndarray:
    """Strictly convert to signed ``int64`` rejecting bool, float, unsigned, and foreign enums."""
    if isinstance(raw, Tensor):
        if raw.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
            raise TypeError(f"{name} torch.Tensor must be signed integer dtype, got {raw.dtype}")
        arr = raw.detach().cpu().numpy().astype(np.int64, copy=True)
    elif isinstance(raw, np.ma.MaskedArray):
        raise TypeError(f"{name} must not be a numpy.ma.MaskedArray")
    elif isinstance(raw, np.ndarray):
        if type(raw) is not np.ndarray:
            raise TypeError(
                f"{name} must be exact numpy.ndarray (subclasses rejected), "
                f"got {type(raw).__name__}"
            )
        if raw.dtype == np.bool_ or raw.dtype.kind in ("f", "m", "M"):
            raise TypeError(f"{name} must be exact signed integer array, got dtype={raw.dtype}")
        if raw.dtype.kind == "u":
            if raw.size > 0 and int(np.max(raw)) > INT64_MAX:
                raise ValueError(f"{name} unsigned integer overflows signed int64")
            raise TypeError(
                f"{name} must be exact signed integer array, got unsigned dtype={raw.dtype}"
            )
        if raw.dtype.kind == "i":
            arr = raw.astype(np.int64, copy=True)
        elif raw.dtype == np.object_:
            flat = raw.ravel().tolist()
            _validate_py_int_tree(flat, name, allowed_enum_types, {id(raw)})
            arr = np.asarray([int(x) for x in flat], dtype=np.int64).reshape(raw.shape)
        else:
            raise TypeError(f"{name} must be exact signed integer array, got dtype={raw.dtype}")
    elif isinstance(raw, (list, tuple)):
        _validate_py_int_tree(raw, name, allowed_enum_types)
        try:
            arr = np.asarray(raw, dtype=np.int64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} cannot convert to rectangular signed int64 array") from exc
    else:
        _validate_py_int_tree(raw, name, allowed_enum_types)
        arr = np.asarray(int(raw), dtype=np.int64)

    if expected_ndim is not None and arr.ndim != expected_ndim:
        raise ValueError(f"{name} must have ndim={expected_ndim}, got shape {arr.shape}")
    return arr


def _as_checked_tristate_i8(raw: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    """Validate tri-state availability array strictly in ``{-1, 0, +1}`` as ``int8``."""
    arr = _as_checked_int64_array(raw, name, allowed_enum_types=(EraTag,))
    if arr.shape != shape:
        raise ValueError(f"{name} shape {arr.shape} != expected {shape}")
    if arr.size > 0:
        valid = (arr == AVAIL_ERA_ABSENT) | (arr == AVAIL_STALE_PIT) | (arr == AVAIL_FRESH)
        if not bool(np.all(valid)):
            bad = np.unique(arr[~valid]).tolist()[:8]
            raise ValueError(f"{name} contains illegal tri-state codes {bad}; allowed {{-1, 0, 1}}")
    return arr.astype(np.int8, copy=False)


def _validate_py_bool_tree(obj: Any, name: str, _seen: set[int] | None = None) -> None:
    if isinstance(obj, (list, tuple)):
        seen = set() if _seen is None else _seen
        oid = id(obj)
        if oid in seen:
            raise ValueError(f"{name} contains a cyclic Python sequence")
        seen.add(oid)
        try:
            for item in obj:
                _validate_py_bool_tree(item, name, seen)
        finally:
            seen.discard(oid)
        return
    if type(obj) not in (bool, np.bool_):
        raise TypeError(
            f"{name} must contain strict bool elements (never int8 tri-state -1); "
            f"got {type(obj).__name__} ({obj!r})"
        )


def _as_checked_bool_mask(raw: Any, expected_shape: tuple[int, ...], name: str) -> np.ndarray:
    """Validate strict boolean mask (never silently coercing ``ERA_ABSENT = -1`` to ``True``!)."""
    if isinstance(raw, Tensor):
        if raw.dtype != torch.bool:
            raise TypeError(f"{name} torch.Tensor must be torch.bool, got {raw.dtype}")
        arr = raw.detach().cpu().numpy().astype(np.bool_, copy=True)
    elif isinstance(raw, np.ndarray):
        if raw.dtype != np.bool_:
            raise TypeError(
                f"{name} must be strict bool array (no implicit coercion of int -1); "
                f"got dtype={raw.dtype}"
            )
        arr = raw.copy()
    elif isinstance(raw, (list, tuple)):
        _validate_py_bool_tree(raw, name)
        arr = np.asarray(raw, dtype=np.bool_)
    elif type(raw) in (bool, np.bool_):
        arr = np.asarray(bool(raw), dtype=np.bool_)
    else:
        raise TypeError(f"{name} must be strict bool mask, got {type(raw).__name__}")
    if arr.shape != expected_shape:
        raise ValueError(f"{name} shape {arr.shape} != expected {expected_shape}")
    return arr


def _validate_py_float_tree(obj: Any, name: str, _seen: set[int] | None = None) -> None:
    """Recursively enforce pure IEEE FP32/FP64 elements & reject cycles in sequences (#1934)."""
    if isinstance(obj, (list, tuple)):
        seen = set() if _seen is None else _seen
        oid = id(obj)
        if oid in seen:
            raise ValueError(f"{name} contains a cyclic Python sequence")
        seen.add(oid)
        try:
            for item in obj:
                _validate_py_float_tree(item, name, seen)
        finally:
            seen.discard(oid)
        return
    if isinstance(obj, (bool, np.bool_, Enum, complex, np.complexfloating)):
        raise TypeError(
            f"{name} violates V15 #1934 pure IEEE FP32/FP64 policy: got {type(obj).__name__}"
        )
    if isinstance(obj, (int, np.integer)):
        raise TypeError(
            f"{name} continuous payload rejects integer element {type(obj).__name__}; "
            "pass pure IEEE float32/float64"
        )
    if isinstance(obj, np.float16) or (
        hasattr(obj, "dtype") and str(obj.dtype).lower() in _REDUCED_DTYPE_NAMES
    ):
        raise TypeError(
            f"{name} violates V15 #1934 pure IEEE FP32/FP64 policy: got {type(obj).__name__}"
        )
    if type(obj) is float:
        return
    if isinstance(obj, np.floating) and obj.dtype in (np.float32, np.float64):
        return
    if isinstance(obj, np.ndarray) and obj.dtype == np.object_:
        seen = set() if _seen is None else _seen
        oid = id(obj)
        if oid in seen:
            raise ValueError(f"{name} contains a cyclic object array")
        seen.add(oid)
        try:
            _validate_py_float_tree(obj.ravel().tolist(), name, seen)
        finally:
            seen.discard(oid)
        return
    if isinstance(obj, (np.ndarray, Tensor)):
        _as_fp64_reject_reduced(obj, name)
        return
    raise TypeError(
        f"{name} violates V15 #1934 pure IEEE FP32/FP64 policy: got {type(obj).__name__}"
    )


def _as_fp64_reject_reduced(raw: Any, name: str) -> np.ndarray:
    """Convert continuous input to ``float64``, rejecting reduced/complex/bool/int (#1934)."""
    if isinstance(raw, Tensor):
        if raw.dtype not in (torch.float32, torch.float64):
            raise TypeError(
                f"{name} violates V15 #1934 pure IEEE FP32/FP64 policy: got torch dtype={raw.dtype}"
            )
        return raw.detach().cpu().numpy().astype(np.float64, copy=True)
    if isinstance(raw, np.ma.MaskedArray):
        raise TypeError(f"{name} must not be a numpy.ma.MaskedArray (silent unmasking prevented)")
    if isinstance(raw, np.ndarray):
        if type(raw) is not np.ndarray:
            raise TypeError(
                f"{name} must be exact numpy.ndarray (subclasses rejected), "
                f"got {type(raw).__name__}"
            )
        if raw.dtype in (np.float32, np.float64):
            return raw.astype(np.float64, copy=True)
        if raw.dtype == np.object_:
            flat = raw.ravel().tolist()
            _validate_py_float_tree(flat, name)
            return np.asarray([float(x) for x in flat], dtype=np.float64).reshape(raw.shape)
        raise TypeError(
            f"{name} violates V15 #1934 pure IEEE FP32/FP64 policy: "
            f"expected float32/float64, got numpy dtype={raw.dtype}"
        )
    if isinstance(raw, (list, tuple)):
        _validate_py_float_tree(raw, name)
        try:
            return np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} cannot convert to rectangular float64 array") from exc
    _validate_py_float_tree(raw, name)
    return np.asarray(float(raw), dtype=np.float64)


def _exact_nonneg_diff_u64(hi: np.ndarray, lo: np.ndarray) -> np.ndarray:
    """Exact overflow-free unsigned 64-bit diff ``hi - lo`` for signed ``int64`` ``hi >= lo``."""
    hi_u = np.ascontiguousarray(hi, dtype=np.int64).view(np.uint64) ^ _SIGN_BIT_U64
    lo_u = np.ascontiguousarray(lo, dtype=np.int64).view(np.uint64) ^ _SIGN_BIT_U64
    return (hi_u - lo_u).astype(np.uint64, copy=False)


def _apply_dyadic_shift(arr: np.ndarray, shift_exp: int) -> np.ndarray:
    """Multiply ``arr`` by exact ``2**shift_exp`` in safe steps (handles subnormals & ``1e308``)."""
    if shift_exp == 0:
        return arr.copy()
    out = arr.astype(np.float64, copy=True)
    rem = int(shift_exp)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        while rem != 0:
            step = max(-_DYADIC_STEP, min(_DYADIC_STEP, rem))
            out *= math.ldexp(1.0, step)
            rem -= step
    return out


def dyadic_prescale_fp64(
    arr: Any,
    valid_mask: Any | None = None,
) -> tuple[np.ndarray, int]:
    """Scale ``arr`` by exact power of 2 when magnitudes risk FP64 overflow/underflow.

    Returns ``(scaled, exp_shift)`` such that ``scaled == arr * 2**exp_shift`` with
    0-ULP mantissa rounding error across ``[5e-324, 1.79e308]``.
    """
    a = _as_fp64_reject_reduced(arr, "arr")
    if valid_mask is None:
        mask = np.isfinite(a)
    else:
        vm = _as_checked_bool_mask(valid_mask, a.shape, "valid_mask")
        mask = np.isfinite(a) & vm
    if not bool(np.any(mask)):
        return a.copy(), 0
    max_abs = float(np.max(np.abs(a[mask])))
    if max_abs == 0.0 or not math.isfinite(max_abs):
        return a.copy(), 0
    if _DYADIC_LO <= max_abs <= _DYADIC_HI:
        return a.copy(), 0
    _, exp = math.frexp(max_abs)
    shift = -int(exp)
    return _apply_dyadic_shift(a, shift), shift


def dyadic_unscale_fp64(arr: Any, exp_shift: int) -> np.ndarray:
    """Invert ``dyadic_prescale_fp64`` by multiplying by ``2**(-exp_shift)`` safely."""
    a = _as_fp64_reject_reduced(arr, "arr")
    sh = _require_strict_int(exp_shift, "exp_shift")
    return _apply_dyadic_shift(a, -sh)


def _dyadic_prescale_internal_1d(vals: np.ndarray) -> tuple[np.ndarray, int]:
    """Fast internal dyadic prescale for already-validated finite 1D ``float64`` slice."""
    if vals.size == 0:
        return vals, 0
    max_abs = float(np.max(np.abs(vals)))
    if max_abs == 0.0 or not math.isfinite(max_abs) or (_DYADIC_LO <= max_abs <= _DYADIC_HI):
        return vals, 0
    _, exp = math.frexp(max_abs)
    shift = -int(exp)
    return _apply_dyadic_shift(vals, shift), shift


def _safe_ratio_1d_fp64(num: np.ndarray, den: np.ndarray, active: np.ndarray) -> np.ndarray:
    """Overflow/underflow-proof positive ratio ``num / den`` across ``[5e-324, 1.79e308]``."""
    out = np.full(num.shape, np.nan, dtype=np.float64)
    if not bool(np.any(active)):
        return out
    idx = np.flatnonzero(active)
    nv = num[idx]
    dv = den[idx]
    in_norm = (dv >= 1e-150) & (dv <= 1e150) & (nv <= 1e150)
    res = np.empty_like(nv, dtype=np.float64)
    if bool(np.any(in_norm)):
        with np.errstate(divide="ignore", over="ignore", under="ignore", invalid="ignore"):
            res[in_norm] = nv[in_norm] / dv[in_norm]
    if bool(np.any(~in_norm)):
        ext_n = nv[~in_norm]
        ext_d = dv[~in_norm]
        ext_r = np.zeros_like(ext_n, dtype=np.float64)
        pos_n = ext_n > 0.0
        if bool(np.any(pos_n)):
            with np.errstate(divide="ignore", over="ignore", under="ignore", invalid="ignore"):
                ext_r[pos_n] = np.exp(
                    np.clip(np.log(ext_n[pos_n]) - np.log(ext_d[pos_n]), -700.0, 700.0)
                )
        res[~in_norm] = ext_r
    out[idx] = res
    return out


def safe_cast_fp64_to_fp32(arr_fp64: Any) -> np.ndarray:
    """Cast finite ``float64`` array to pure IEEE ``float32`` without manufacturing ``±Inf``."""
    a = _as_fp64_reject_reduced(arr_fp64, "arr_fp64")
    fin = np.isfinite(a)
    clipped = np.where(fin, np.clip(a, -_FP32_SAFE_MAX, _FP32_SAFE_MAX), a)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        out = clipped.astype(np.float32)
    return np.where(out == 0.0, np.float32(0.0), out).astype(np.float32, copy=False)


def validate_fm8_buckets(
    fm8_bucket_ids: Sequence[int] | np.ndarray,
    expected_len: int,
    *,
    allow_macro_buckets: bool = True,
    name: str = "fm8_bucket_ids",
) -> np.ndarray:
    """Validate 1D ``FM-8`` partition bucket codes against closed V15 code tables."""
    allowed_enums = (MacroAssetBucket,) if allow_macro_buckets else ()
    arr = _as_checked_int64_array(
        fm8_bucket_ids, name, expected_ndim=1, allowed_enum_types=allowed_enums
    )
    if arr.shape[0] != expected_len:
        raise ValueError(f"{name} length {arr.shape[0]} != expected {expected_len}")
    allowed = EXTENDED_FM8_BUCKET_IDS if allow_macro_buckets else LEGAL_FM8_PARTITION_IDS
    if arr.size > 0:
        uniq = {int(v) for v in np.unique(arr).tolist()}
        illegal = sorted(uniq - allowed)
        if illegal:
            raise ValueError(
                f"ILLEGAL_FM8_PARTITION_ID in {name}: {illegal} not in {sorted(allowed)}"
            )
    return arr


_MIN_PRE_1926_TS_NS: int = -3_786_825_600_000_000_000  # 1850-01-01T00:00:00Z
_MAX_VALID_TS_NS: int = 1 << 62  # INV-T1 strict upper clock bound (< 2**62, ~2116-02-20Z)


def _first_py_leaf_is_bool(obj: Any, name: str, _seen: set[int] | None = None) -> bool:
    """Return True if the first leaf inside a nested Python sequence is a strict bool."""
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, (list, tuple)):
        seen = set() if _seen is None else _seen
        oid = id(obj)
        if oid in seen:
            raise ValueError(f"{name} contains a cyclic Python sequence")
        seen.add(oid)
        try:
            for item in obj:
                if isinstance(item, (list, tuple)):
                    if len(item) == 0:
                        continue
                    return _first_py_leaf_is_bool(item, name, seen)
                return isinstance(item, (bool, np.bool_))
        finally:
            seen.discard(oid)
    return False


def _resolve_active_timestamp_mask(
    mask_raw: Any,
    expected_shape: tuple[int, ...],
    name: str,
) -> np.ndarray:
    """Strictly validate ``availability_mask`` / ``era_tag`` (bool OR signed tri-state)."""
    is_bool_like = (
        (isinstance(mask_raw, Tensor) and mask_raw.dtype == torch.bool)
        or (isinstance(mask_raw, np.ndarray) and mask_raw.dtype == np.bool_)
        or isinstance(mask_raw, (bool, np.bool_))
        or (isinstance(mask_raw, (list, tuple)) and _first_py_leaf_is_bool(mask_raw, name))
    )
    if is_bool_like:
        return _as_checked_bool_mask(mask_raw, expected_shape, name)
    tri = _as_checked_tristate_i8(mask_raw, expected_shape, name)
    return tri != AVAIL_ERA_ABSENT


def validate_pit_timestamps_ns(
    timestamps_ns: Any,
    *,
    name: str = "timestamps_ns",
    data_mode: DataMode | str | int = DataMode.MODE_A_PRE2024,
    require_monotonic: bool = True,
    allow_pre_1926: bool = False,
    expected_shape: tuple[int, ...] | None = None,
    availability_mask: Any | None = None,
    era_tag: Any | None = None,
) -> np.ndarray:
    """Validate signed ``int64`` UTC nanosecond timestamps (including pre-1970 negative & 0 ns).

    Enforces ``INV-T1`` strict upper clock bound ``ts < 2**62`` in both Mode A and Mode B
    (``CX-ASP-2``), ``EARLIEST_VALID_TS_NS`` (``1926-01-01Z``) or ``1850-01-01Z`` when
    ``allow_pre_1926=True``, and optional ``availability_mask`` / ``era_tag`` skipping of
    ``ERA_ABSENT (-1)`` / ``False`` cells (e.g. legitimate pre-inception ``INT64_MIN`` ``NaT``
    clocks in ``cross_market_fx_stress_bridge.parquet``, ``CARBON-XSEAM-P0-5``). Unmasked and
    active (``FRESH=+1`` / ``STALE_PIT=0`` / ``True``) ``INT64_MIN`` remain strictly fail-closed.
    """
    dm = _coerce_data_mode(data_mode)
    req_mono = _require_strict_bool(require_monotonic, "require_monotonic")
    pre_1926 = _require_strict_bool(allow_pre_1926, "allow_pre_1926")
    if availability_mask is not None and era_tag is not None:
        raise ValueError("Pass at most one of availability_mask or era_tag, not both")
    ts = _as_checked_int64_array(timestamps_ns, name)
    if expected_shape is not None and ts.shape != expected_shape:
        raise ValueError(f"{name} shape {ts.shape} != expected {expected_shape}")

    active: np.ndarray | None = None
    if availability_mask is not None:
        active = _resolve_active_timestamp_mask(availability_mask, ts.shape, "availability_mask")
    elif era_tag is not None:
        active = _resolve_active_timestamp_mask(era_tag, ts.shape, "era_tag")

    if ts.size == 0:
        return ts
    active_ts = ts if active is None else ts[active]
    if active_ts.size == 0:
        return ts

    if bool(np.any(active_ts == INT64_MIN)):
        raise ValueError(f"{name} contains forbidden INT64_MIN / NaT sentinel")
    min_ts = int(np.min(active_ts))
    if not pre_1926:
        if min_ts < EARLIEST_VALID_TS_NS:
            raise ValueError(
                f"{name} contains timestamp {min_ts} < EARLIEST_VALID_TS_NS "
                f"({EARLIEST_VALID_TS_NS}, 1926-01-01T00:00:00Z)"
            )
    elif min_ts < _MIN_PRE_1926_TS_NS:
        raise ValueError(
            f"{name} contains timestamp {min_ts} < MIN_PRE_1926_TS_NS "
            f"({_MIN_PRE_1926_TS_NS}, 1850-01-01T00:00:00Z)"
        )
    max_ts = int(np.max(active_ts))
    if dm == DataMode.MODE_A_PRE2024 and max_ts >= SEAL_CUTOFF_TS_NS:
        n_bad = int(np.sum(active_ts >= SEAL_CUTOFF_TS_NS))
        raise SealViolationError(
            f"{name} has {n_bad} Mode B timestamp(s) >= SEAL_CUTOFF_TS_NS "
            f"({SEAL_CUTOFF_TS_NS}, 2024-01-01T00:00:00Z); max={max_ts}"
        )
    if max_ts >= _MAX_VALID_TS_NS:
        raise ValueError(
            f"{name} contains timestamp {max_ts} >= 2**62 ({_MAX_VALID_TS_NS}, INV-T1 upper bound)"
        )
    if req_mono and ts.ndim >= 1 and ts.shape[0] >= 2:
        if active is None:
            if bool(np.any(ts[1:] < ts[:-1])):
                raise ValueError(f"{name} is not chronologically non-decreasing along axis 0")
        elif ts.ndim == 1:
            if active_ts.shape[0] >= 2 and bool(np.any(active_ts[1:] < active_ts[:-1])):
                raise ValueError(f"{name} is not chronologically non-decreasing along axis 0")
        else:
            flat_ts = ts.reshape(ts.shape[0], -1)
            flat_act = active.reshape(active.shape[0], -1)
            for col in range(flat_ts.shape[1]):
                col_ts = flat_ts[flat_act[:, col], col]
                if col_ts.shape[0] >= 2 and bool(np.any(col_ts[1:] < col_ts[:-1])):
                    raise ValueError(f"{name} is not chronologically non-decreasing along axis 0")
    return ts


def _rolling_causal_median_mad_1d_fp64(
    track: np.ndarray,
    *,
    window: int,
    min_obs: int,
    exclude_current: bool = True,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal rolling ``(median, sigma_mad, sigma_meanad, med_abs, count)``.

    Row ``t`` reads EXCLUSIVELY from ``[max(0, stop - window) : stop]`` where
    ``stop = t`` (if ``exclude_current``) else ``t + 1``. Per-row dyadic prescaling
    prevents ``1e308`` overflow while guaranteeing literal ``0.000e+00`` future drift.
    """
    t_len = int(track.shape[0])
    med = np.full(t_len, np.nan, dtype=np.float64)
    sigma_mad = np.full(t_len, np.nan, dtype=np.float64)
    sigma_meanad = np.full(t_len, np.nan, dtype=np.float64)
    med_abs = np.full(t_len, np.nan, dtype=np.float64)
    counts = np.zeros(t_len, dtype=np.int32)
    if t_len == 0:
        return med, sigma_mad, sigma_meanad, med_abs, counts

    fin = np.isfinite(track) if valid_mask is None else (np.isfinite(track) & valid_mask)
    w = int(window)
    req = int(min_obs)

    def _eval_row(t_idx: int) -> None:
        stop = t_idx if exclude_current else (t_idx + 1)
        lo = max(0, stop - w)
        if stop - lo < req:
            return
        sl_fin = fin[lo:stop]
        cnt = int(np.sum(sl_fin))
        counts[t_idx] = cnt
        if cnt < req:
            return
        vals = track[lo:stop][sl_fin]
        vs, sh = _dyadic_prescale_internal_1d(vals)
        m_s = float(np.median(vs))
        abs_dev = np.abs(vs - m_s)
        d_s = float(np.median(abs_dev)) * MAD_TO_SIGMA
        if d_s == 0.0:
            nz_dev = abs_dev[abs_dev > 0.0]
            md_s = float(np.mean(nz_dev)) * MEANAD_TO_SIGMA if nz_dev.size > 0 else 0.0
        else:
            md_s = d_s
        a_s = float(np.median(np.abs(vs)))
        if sh != 0:
            un = _apply_dyadic_shift(np.asarray([m_s, d_s, md_s, a_s], dtype=np.float64), -sh)
            med[t_idx], sigma_mad[t_idx], sigma_meanad[t_idx], med_abs[t_idx] = (
                float(un[0]),
                float(un[1]),
                float(un[2]),
                float(un[3]),
            )
        else:
            med[t_idx] = m_s
            sigma_mad[t_idx] = d_s
            sigma_meanad[t_idx] = md_s
            med_abs[t_idx] = a_s

    fast_start = w if exclude_current else (w - 1)
    for t_idx in range(min(fast_start, t_len)):
        _eval_row(t_idx)

    if t_len <= fast_start:
        return med, sigma_mad, sigma_meanad, med_abs, counts

    win_end = t_len - 1 if exclude_current else t_len
    views = np.lib.stride_tricks.sliding_window_view(track[:win_end], window_shape=w)
    fin_views = np.lib.stride_tricks.sliding_window_view(fin[:win_end], window_shape=w)
    n_win = int(views.shape[0])
    chunk_rows = max(64, min(4096, 524_288 // max(1, w)))

    for r0 in range(0, n_win, chunk_rows):
        r1 = min(n_win, r0 + chunk_rows)
        seg = views[r0:r1]
        fseg = fin_views[r0:r1]
        all_ok = np.all(fseg, axis=1)
        if bool(np.any(all_ok)):
            seg_ok = seg[all_ok]
            row_max = np.max(np.abs(seg_ok), axis=1)
            safe_mag = (row_max == 0.0) | ((row_max >= _DYADIC_LO) & (row_max <= _DYADIC_HI))
            t_indices_ok = fast_start + r0 + np.flatnonzero(all_ok)
            if bool(np.any(safe_mag)):
                sub_ok = seg_ok if bool(np.all(safe_mag)) else seg_ok[safe_mag]
                sub_t = t_indices_ok if bool(np.all(safe_mag)) else t_indices_ok[safe_mag]
                m_vec = np.median(sub_ok, axis=1)
                abs_dev = np.abs(sub_ok - m_vec[:, None])
                d_vec = np.median(abs_dev, axis=1) * MAD_TO_SIGMA
                # Conditional non-zero MeanAD fallback ONLY when MAD == 0 (preserves
                # policy-rate steps & discrete tick grids without diluting by zero ties!).
                md_vec = d_vec.copy()
                z_mad = d_vec == 0.0
                if bool(np.any(z_mad)):
                    ad_z = abs_dev[z_mad]
                    nz_cnt = np.sum(ad_z > 0.0, axis=1)
                    nz_sum = np.sum(ad_z, axis=1)
                    md_vec[z_mad] = np.where(
                        nz_cnt > 0,
                        (nz_sum / np.maximum(nz_cnt, 1)) * MEANAD_TO_SIGMA,
                        0.0,
                    )
                a_vec = np.median(np.abs(sub_ok), axis=1)
                med[sub_t] = m_vec
                sigma_mad[sub_t] = d_vec
                sigma_meanad[sub_t] = md_vec
                med_abs[sub_t] = a_vec
                counts[sub_t] = w
            if not bool(np.all(safe_mag)):
                for ti in t_indices_ok[~safe_mag].tolist():
                    _eval_row(ti)
        if not bool(np.all(all_ok)):
            for bp in np.flatnonzero(~all_ok).tolist():
                _eval_row(fast_start + r0 + bp)

    return med, sigma_mad, sigma_meanad, med_abs, counts


def _rolling_causal_median_1d_fp64(
    track: np.ndarray,
    *,
    window: int,
    min_obs: int,
    exclude_current: bool = True,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Overflow-safe strictly causal rolling median on 1D ``float64`` (``0.000e+00`` drift)."""
    t_len = int(track.shape[0])
    med = np.full(t_len, np.nan, dtype=np.float64)
    if t_len == 0:
        return med
    fin = np.isfinite(track) if valid_mask is None else (np.isfinite(track) & valid_mask)
    w = int(window)
    req = int(min_obs)

    def _eval_row(t_idx: int) -> None:
        stop = t_idx if exclude_current else (t_idx + 1)
        lo = max(0, stop - w)
        if stop - lo < req:
            return
        vals = track[lo:stop][fin[lo:stop]]
        if vals.size < req:
            return
        vs, sh = _dyadic_prescale_internal_1d(vals)
        m_s = float(np.median(vs))
        if sh != 0:
            med[t_idx] = float(_apply_dyadic_shift(np.asarray([m_s], dtype=np.float64), -sh)[0])
        else:
            med[t_idx] = m_s

    fast_start = w if exclude_current else (w - 1)
    for t_idx in range(min(fast_start, t_len)):
        _eval_row(t_idx)

    if t_len <= fast_start:
        return med

    win_end = t_len - 1 if exclude_current else t_len
    views = np.lib.stride_tricks.sliding_window_view(track[:win_end], window_shape=w)
    fin_views = np.lib.stride_tricks.sliding_window_view(fin[:win_end], window_shape=w)
    n_win = int(views.shape[0])
    chunk_rows = max(64, min(4096, 524_288 // max(1, w)))

    for r0 in range(0, n_win, chunk_rows):
        r1 = min(n_win, r0 + chunk_rows)
        seg = views[r0:r1]
        fseg = fin_views[r0:r1]
        all_ok = np.all(fseg, axis=1)
        if bool(np.any(all_ok)):
            seg_ok = seg[all_ok]
            row_max = np.max(np.abs(seg_ok), axis=1)
            safe_mag = (row_max == 0.0) | ((row_max >= _DYADIC_LO) & (row_max <= _DYADIC_HI))
            t_ok = fast_start + r0 + np.flatnonzero(all_ok)
            if bool(np.any(safe_mag)):
                sub_ok = seg_ok if bool(np.all(safe_mag)) else seg_ok[safe_mag]
                sub_t = t_ok if bool(np.all(safe_mag)) else t_ok[safe_mag]
                med[sub_t] = np.median(sub_ok, axis=1)
            if not bool(np.all(safe_mag)):
                for ti in t_ok[~safe_mag].tolist():
                    _eval_row(ti)
        if not bool(np.all(all_ok)):
            for bp in np.flatnonzero(~all_ok).tolist():
                _eval_row(fast_start + r0 + bp)
    return med


# ---------------------------------------------------------------------------
# 1. Zero-Cliff Per-Asset / Per-FM-8 Fractional Differencing (CE-DENOISE-3)
# ---------------------------------------------------------------------------


def compute_ffd_weights_exact_fp64(
    d: float,
    *,
    thresh: float = 1e-4,
    max_width: int = 128,
) -> np.ndarray:
    """Vectorized exact ``FP64`` FFD weight recurrence ``w_k = -w_{k-1} * (d - k + 1) / k``."""
    d_f = _require_finite_float(d, "d", min_value=0.0, max_value=2.0)
    th = _require_finite_float(thresh, "thresh", strictly_positive=True, strictly_less_than=1.0)
    cap = _require_strict_int(max_width, "max_width", min_value=1, max_value=100_000)

    if d_f == 0.0 or cap == 1:
        return np.asarray([1.0], dtype=np.float64)
    if d_f == 1.0:
        return np.asarray([1.0, -1.0], dtype=np.float64) if cap >= 2 else np.asarray([1.0])
    if d_f == 2.0:
        base = np.asarray([1.0, -2.0, 1.0], dtype=np.float64)
        return base[:cap].copy()

    k = np.arange(1, cap, dtype=np.float64)
    ratios = -((d_f - k + 1.0) / k)
    tail = np.cumprod(ratios, dtype=np.float64)
    below = np.flatnonzero(np.abs(tail) < th)
    keep = int(below[0]) if below.size > 0 else tail.size
    out = np.empty(keep + 1, dtype=np.float64)
    out[0] = 1.0
    if keep > 0:
        out[1:] = tail[:keep]
    return out


def causal_ffd_direct_sum_oracle_fp64(
    series_1d: Any,
    weights: Any,
    *,
    valid_mask: Any | None = None,
    use_math_fsum: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference scalar direct-sum FFD oracle with exact anchor subtraction & gap reset.

    Burn-in, post-gap, and any ``float64``-overflowing rows receive neutral ``0.0`` payload
    and ``out_valid = False`` (never raw price levels, never ``±Inf``!).
    """
    _require_strict_bool(use_math_fsum, "use_math_fsum")
    x = _as_fp64_reject_reduced(series_1d, "series_1d")
    if x.ndim != 1:
        raise ValueError(f"Expected 1D array, got shape {x.shape}")
    w = _as_fp64_reject_reduced(weights, "weights")
    if w.ndim != 1 or w.size < 1:
        raise ValueError("weights must be non-empty 1D float64 array")
    if not bool(np.all(np.isfinite(w))):
        raise ValueError("weights must contain only finite IEEE FP64 values")

    t_len = int(x.size)
    width = int(w.size)
    out = np.zeros(t_len, dtype=np.float64)
    out_valid = np.zeros(t_len, dtype=bool)
    if valid_mask is None:
        fin = np.isfinite(x)
    else:
        vm = _as_checked_bool_mask(valid_mask, x.shape, "valid_mask")
        fin = np.isfinite(x) & vm
    if t_len == 0:
        return out, out_valid

    if width == 1:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            vals = w[0] * x[fin]
        ok_v = np.isfinite(vals)
        fin_idx = np.flatnonzero(fin)[ok_v]
        out[fin_idx] = np.where(vals[ok_v] == 0.0, 0.0, vals[ok_v])
        out_valid[fin_idx] = True
        return out, out_valid

    w_sum = math.fsum(w.tolist()) if use_math_fsum else float(neumaier_sum_fp64(w))
    w_tail_rev = np.array(w[:0:-1], dtype=np.float64, copy=True)
    run = 0
    for t in range(t_len):
        if not bool(fin[t]):
            run = 0
            continue
        run += 1
        if run < width:
            continue
        seg = x[t - width + 1 : t + 1]
        seg_s, sh = _dyadic_prescale_internal_1d(seg)
        anchor = float(seg_s[-1])
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            diffs = seg_s[:-1] - anchor
            if use_math_fsum:
                terms = [w_sum * anchor] + [
                    float(diffs[i]) * float(w_tail_rev[i]) for i in range(width - 1)
                ]
                val_s = math.fsum(terms) if all(math.isfinite(v) for v in terms) else float("nan")
            else:
                val_s = w_sum * anchor + float(np.sum(diffs * w_tail_rev, dtype=np.float64))
            if sh != 0 and math.isfinite(val_s):
                val_s = float(_apply_dyadic_shift(np.asarray([val_s], dtype=np.float64), -sh)[0])
        if math.isfinite(val_s):
            out[t] = 0.0 if val_s == 0.0 else val_s
            out_valid[t] = True
    return out, out_valid


def causal_ffd_1d_fp64(
    series_1d: Any,
    weights: Any,
    *,
    valid_mask: Any | None = None,
    backend: Literal["direct_exact", "conv1d_causal", "fft_overlap_save"] = "direct_exact",
    strict_causal: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized strictly causal FFD along a 1D track with gap reset and zero burn-in cliff.

    Backends:
    - ``"direct_exact"`` (canonical default): row-independent chunked anchor-subtracted
      ``sliding_window_view`` reduction in IEEE ``FP64``. Literal ``0.000e+00`` future-mutation
      invariance AND literal ``0.000e+00`` parity vs ``causal_ffd_direct_sum_oracle_fp64``.
    - ``"conv1d_causal"``: strictly causal per-row ``torch.nn.functional.conv1d`` in IEEE
      ``FP64`` guarded by ``assert_strict_ieee_fp32_runtime()`` with per-row dyadic prescaling
      (ZERO whole-segment prescaling -> literal ``0.000e+00`` future drift!).
    - ``"fft_overlap_save"``: when ``strict_causal=True`` (default), delegates to
      ``direct_exact`` because finite-precision IEEE ``FP64`` FFT butterflies over forward
      blocks algebraically leak ``O(eps * max_{s>t} |x_s|)``. Pass ``strict_causal=False``
      explicitly for offline block overlap-save ``np.fft.rfft`` benchmarking on bounded series.
    """
    _require_strict_bool(strict_causal, "strict_causal")
    x = _as_fp64_reject_reduced(series_1d, "series_1d")
    if x.ndim != 1:
        raise ValueError(f"Expected 1D array, got shape {x.shape}")
    w = _as_fp64_reject_reduced(weights, "weights")
    if w.ndim != 1 or w.size < 1:
        raise ValueError("weights must be non-empty 1D float64 array")
    if not bool(np.all(np.isfinite(w))):
        raise ValueError("weights must contain only finite IEEE FP64 values")
    if type(backend) is not str or backend not in (
        "direct_exact",
        "conv1d_causal",
        "fft_overlap_save",
    ):
        raise ValueError(f"Unsupported FFD backend {backend!r}")

    if backend == "conv1d_causal":
        assert_strict_ieee_fp32_runtime()

    t_len = int(x.size)
    width = int(w.size)
    out = np.zeros(t_len, dtype=np.float64)
    out_valid = np.zeros(t_len, dtype=bool)
    if valid_mask is None:
        fin = np.isfinite(x)
    else:
        vm = _as_checked_bool_mask(valid_mask, x.shape, "valid_mask")
        fin = np.isfinite(x) & vm
    if t_len == 0 or not bool(np.any(fin)):
        return out, out_valid

    if width == 1:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            vals = w[0] * x[fin]
        ok_v = np.isfinite(vals)
        fin_idx = np.flatnonzero(fin)[ok_v]
        out[fin_idx] = np.where(vals[ok_v] == 0.0, 0.0, vals[ok_v])
        out_valid[fin_idx] = True
        return out, out_valid

    if t_len < width:
        return out, out_valid

    eff_backend = "direct_exact" if (backend == "fft_overlap_save" and strict_causal) else backend
    w_sum = float(neumaier_sum_fp64(w))
    w_tail_rev = np.array(w[:0:-1], dtype=np.float64, copy=True)
    m_tail = width - 1

    if eff_backend in ("direct_exact", "conv1d_causal"):
        views = np.lib.stride_tricks.sliding_window_view(x, window_shape=width)
        fviews = np.lib.stride_tricks.sliding_window_view(fin, window_shape=width)
        n_win = int(views.shape[0])
        chunk_rows = max(64, min(2048, 524_288 // max(1, width)))
        t_ker = (
            torch.from_numpy(w_tail_rev).reshape(1, 1, m_tail)
            if eff_backend == "conv1d_causal"
            else None
        )
        for r0 in range(0, n_win, chunk_rows):
            r1 = min(n_win, r0 + chunk_rows)
            ok = np.all(fviews[r0:r1], axis=1)
            if not bool(np.any(ok)):
                continue
            seg_ok = views[r0:r1][ok]
            t_ok = m_tail + r0 + np.flatnonzero(ok)
            row_max = np.max(np.abs(seg_ok), axis=1)
            safe_mag = (row_max == 0.0) | ((row_max >= _DYADIC_LO) & (row_max <= _DYADIC_HI))
            if bool(np.any(safe_mag)):
                sub = seg_ok if bool(np.all(safe_mag)) else seg_ok[safe_mag]
                sub_t = t_ok if bool(np.all(safe_mag)) else t_ok[safe_mag]
                anchor = sub[:, -1]
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    diffs = sub[:, :-1] - anchor[:, None]
                    if eff_backend == "conv1d_causal" and t_ker is not None:
                        t_in = torch.from_numpy(np.ascontiguousarray(diffs)).unsqueeze(1)
                        with torch.no_grad():
                            tail_sum = F.conv1d(t_in, t_ker, padding=0).reshape(-1).numpy()
                        val = w_sum * anchor + tail_sum
                    else:
                        val = w_sum * anchor + np.sum(
                            diffs * w_tail_rev[None, :], axis=1, dtype=np.float64
                        )
                v_fin = np.isfinite(val)
                if bool(np.any(v_fin)):
                    vt = sub_t[v_fin]
                    vv = val[v_fin]
                    out[vt] = np.where(vv == 0.0, 0.0, vv)
                    out_valid[vt] = True
            if not bool(np.all(safe_mag)):
                for idx_local in np.flatnonzero(~safe_mag).tolist():
                    ti = int(t_ok[idx_local])
                    s_row, sh = _dyadic_prescale_internal_1d(seg_ok[idx_local])
                    anc = float(s_row[-1])
                    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                        diffs_1 = s_row[:-1] - anc
                        if eff_backend == "conv1d_causal" and t_ker is not None:
                            t_in1 = torch.from_numpy(np.ascontiguousarray(diffs_1)).reshape(
                                1, 1, m_tail
                            )
                            with torch.no_grad():
                                ts1 = float(F.conv1d(t_in1, t_ker, padding=0).item())
                            val_s = w_sum * anc + ts1
                        else:
                            val_s = w_sum * anc + float(
                                np.sum(diffs_1 * w_tail_rev, dtype=np.float64)
                            )
                        val_u = (
                            float(
                                _apply_dyadic_shift(np.asarray([val_s], dtype=np.float64), -sh)[0]
                            )
                            if math.isfinite(val_s)
                            else float("nan")
                        )
                    if math.isfinite(val_u):
                        out[ti] = 0.0 if val_u == 0.0 else val_u
                        out_valid[ti] = True
        return out, out_valid

    # Explicit offline non-strict-causal overlap-save block FFT (strict_causal=False only!)
    padded_fin = np.concatenate(([False], fin, [False]))
    starts = np.flatnonzero(~padded_fin[:-1] & padded_fin[1:])
    ends = np.flatnonzero(padded_fin[:-1] & ~padded_fin[1:])
    step = max(256, 4 * width)
    n_fft = 1 << (step + width - 2).bit_length()
    w_fft = np.fft.rfft(w, n=n_fft)

    for s0, s1 in zip(starts.tolist(), ends.tolist(), strict=True):
        seg_len = s1 - s0
        if seg_len < width:
            continue
        seg = x[s0:s1]
        pos = m_tail
        while pos < seg_len:
            b_end = min(seg_len, pos + step)
            blk = seg[pos - m_tail : b_end]
            blk_s, sh = _dyadic_prescale_internal_1d(blk)
            anc = float(blk_s[0])
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                centered = blk_s - anc
                c_fft = np.fft.rfft(centered, n=n_fft)
                conv = np.fft.irfft(c_fft * w_fft, n=n_fft)[m_tail : blk.size]
                val_s = conv + w_sum * anc
                if sh != 0:
                    val_s = _apply_dyadic_shift(val_s, -sh)
            v_fin = np.isfinite(val_s)
            if bool(np.any(v_fin)):
                dst = out[s0 + pos : s0 + b_end]
                dvm = out_valid[s0 + pos : s0 + b_end]
                vv = val_s[v_fin]
                dst[v_fin] = np.where(vv == 0.0, 0.0, vv)
                dvm[v_fin] = True
            pos = b_end
    return out, out_valid


@dataclass(frozen=True, slots=True)
class CausalFFDConfig:
    """Configuration for zero-cliff per-asset / per-FM-8 fractional differencing."""

    thresh: float = 1e-4
    max_width: int = 128
    d_grid: tuple[float, ...] = tuple(round(0.05 * i, 4) for i in range(21))
    alpha_level: float = 0.05
    require_kpss_confirmation: bool = False
    min_valid_obs: int = 48
    default_fallback_d: float = 0.0
    allow_bucket_fallback: bool = False
    allow_macro_buckets: bool = True
    backend: Literal["direct_exact", "conv1d_causal", "fft_overlap_save"] = "direct_exact"
    strict_causal: bool = True
    enabled: bool = True

    def __post_init__(self) -> None:
        _require_finite_float(self.thresh, "thresh", strictly_positive=True, strictly_less_than=1.0)
        _require_strict_int(self.max_width, "max_width", min_value=1, max_value=100_000)
        if not isinstance(self.d_grid, tuple) or len(self.d_grid) == 0:
            raise ValueError("d_grid must be a non-empty tuple of floats in [0.0, 2.0]")
        for dv in self.d_grid:
            _require_finite_float(dv, "d_grid element", min_value=0.0, max_value=2.0)
        if self.alpha_level not in (0.01, 0.05, 0.10):
            raise ValueError(f"alpha_level must be 0.01, 0.05, or 0.10, got {self.alpha_level!r}")
        _require_strict_bool(self.require_kpss_confirmation, "require_kpss_confirmation")
        _require_strict_int(self.min_valid_obs, "min_valid_obs", min_value=16)
        _require_finite_float(
            self.default_fallback_d, "default_fallback_d", min_value=0.0, max_value=2.0
        )
        _require_strict_bool(self.allow_bucket_fallback, "allow_bucket_fallback")
        _require_strict_bool(self.allow_macro_buckets, "allow_macro_buckets")
        if type(self.backend) is not str or self.backend not in (
            "direct_exact",
            "conv1d_causal",
            "fft_overlap_save",
        ):
            raise ValueError(f"Unsupported backend {self.backend!r}")
        _require_strict_bool(self.strict_causal, "strict_causal")
        _require_strict_bool(self.enabled, "enabled")


@dataclass(frozen=True, slots=True)
class CausalFFDResult:
    """Immutable output of ``CausalPerAssetFFD.transform`` (zero raw-level burn-in cliff!)."""

    values_fp64: np.ndarray
    values_fp32: np.ndarray
    valid_mask: np.ndarray  # bool mask, False on burn-in & gaps
    availability: np.ndarray  # int8 tri-state: FRESH=+1, STALE_PIT=0, ERA_ABSENT=-1
    burnin_widths: Mapping[int | str, int]
    ffd_orders_used: Mapping[int | str, float]
    burnin_masked_count: int


class CausalPerAssetFFD:
    """Zero-cliff per-asset, per-``FM-8`` strictly causal FFD (closes ``CE-DENOISE-3``).

    - Fits ``ffd_orders_[asset]`` independently for every asset strictly inside its
      ``FM-8`` bucket and strictly on Mode A (``< 2024-01-01T00:00:00Z``) purged causal prefix.
    - Unconditionally rejects ``MODE_B_LIVE_T0`` fitting (``SealViolationError``).
    - Burn-in rows ``[0 : width - 1]`` and post-gap warm-up rows receive neutral ``0.0``
      payload, ``valid_mask = False``, and ``availability = ERA_ABSENT (-1)`` (never raw price!).
    """

    def __init__(self, config: CausalFFDConfig | None = None) -> None:
        self.config: CausalFFDConfig = config if config is not None else CausalFFDConfig()
        self.is_fitted: bool = False
        self.ffd_orders_: dict[int | str, float] = {}
        self.ffd_weights_: dict[int | str, np.ndarray] = {}
        self.asset_fm8_buckets_: dict[int | str, int] = {}
        self.bucket_q75_orders_: dict[int, float] = {}
        self.train_cutoff_ts_ns_: int | None = None

    def _fit_single_track_d(self, track_1d: np.ndarray, valid_1d: np.ndarray) -> float:
        cfg = self.config
        fin = np.isfinite(track_1d) & valid_1d
        vals = track_1d[fin]
        if int(vals.size) < cfg.min_valid_obs:
            return float(cfg.default_fallback_d)
        scaled, _ = dyadic_prescale_fp64(track_1d, fin)
        s_fin = scaled[fin]
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            span = float(np.max(s_fin) - np.min(s_fin))
        if not math.isfinite(span) or span <= 0.0:
            return 0.0

        grid = sorted({float(d) for d in cfg.d_grid})
        last_valid_d: float | None = None
        for d_val in grid:
            w = compute_ffd_weights_exact_fp64(d_val, thresh=cfg.thresh, max_width=cfg.max_width)
            ffd, f_ok = causal_ffd_1d_fp64(scaled, w, valid_mask=fin, backend="direct_exact")
            n_ok = int(np.sum(f_ok))
            if n_ok < cfg.min_valid_obs:
                continue
            sample = ffd[f_ok]
            sample_s, _ = dyadic_prescale_fp64(sample)
            if float(np.max(sample_s) - np.min(sample_s)) <= 0.0:
                return d_val
            last_valid_d = d_val
            adf_res = adf_test_fp64(sample_s, regression="c")
            cv = (
                adf_res.critical_1pct
                if cfg.alpha_level == 0.01
                else (adf_res.critical_5pct if cfg.alpha_level == 0.05 else adf_res.critical_10pct)
            )
            adf_ok = bool(math.isfinite(adf_res.t_stat) and adf_res.t_stat < cv)
            if not adf_ok:
                continue
            if cfg.require_kpss_confirmation:
                kpss_res = kpss_test_fp64(sample_s, regression="c")
                k_cv = (
                    kpss_res.critical_1pct
                    if cfg.alpha_level == 0.01
                    else (
                        kpss_res.critical_5pct
                        if cfg.alpha_level == 0.05
                        else kpss_res.critical_10pct
                    )
                )
                if not bool(math.isfinite(kpss_res.stat) and kpss_res.stat < k_cv):
                    continue
            return d_val
        return float(last_valid_d) if last_valid_d is not None else float(cfg.default_fallback_d)

    def fit(
        self,
        series: np.ndarray | Tensor,
        timestamps_ns: Sequence[int] | np.ndarray,
        fm8_bucket_ids: Sequence[int] | np.ndarray,
        *,
        asset_ids: Sequence[int | str] | None = None,
        availability: np.ndarray | None = None,
        train_end_ts_ns: int | None = None,
        purge_bars: int = 0,
        embargo_bars: int = 0,
        data_mode: DataMode | str | int = DataMode.MODE_A_PRE2024,
        allow_pre_1926: bool = False,
    ) -> CausalPerAssetFFD:
        """Fit independent ``ffd_orders_[asset]`` strictly on Mode A purged causal prefix.

        Fail-closed: unconditionally refuses ``MODE_B_LIVE_T0`` fitting (``SealViolationError``).
        """
        dm = _coerce_data_mode(data_mode)
        if dm != DataMode.MODE_A_PRE2024:
            raise SealViolationError(
                "CausalPerAssetFFD.fit() is strictly forbidden on Mode B (>= 2024-01-01Z); "
                "fit strictly inside MODE_A_PRE2024 and apply transform() to Mode B."
            )
        _require_strict_bool(allow_pre_1926, "allow_pre_1926")
        arr = _as_fp64_reject_reduced(series, "series")
        if arr.ndim == 1:
            x2d = arr[:, None]
        elif arr.ndim == 2:
            x2d = arr
        else:
            raise ValueError(f"series must be 1D [T] or 2D [T, N], got shape {arr.shape}")
        t_len, n_assets = x2d.shape

        ts = validate_pit_timestamps_ns(
            timestamps_ns,
            name="timestamps_ns",
            data_mode=DataMode.MODE_A_PRE2024,
            require_monotonic=True,
            allow_pre_1926=allow_pre_1926,
            expected_shape=(t_len,),
        )
        buckets = validate_fm8_buckets(
            fm8_bucket_ids,
            n_assets,
            allow_macro_buckets=self.config.allow_macro_buckets,
        )
        p_bars = _require_strict_int(purge_bars, "purge_bars", min_value=0)
        e_bars = _require_strict_int(embargo_bars, "embargo_bars", min_value=0)

        keys = _validate_unique_asset_ids(asset_ids, n_assets)

        if availability is not None:
            av_raw = _as_checked_tristate_i8(availability, arr.shape, "availability")
            av2d = av_raw[:, None] if arr.ndim == 1 else av_raw
        else:
            av2d = np.where(np.isfinite(x2d), AVAIL_FRESH, AVAIL_ERA_ABSENT).astype(np.int8)

        cutoff = SEAL_CUTOFF_TS_NS
        if train_end_ts_ns is not None:
            te = _require_strict_int(train_end_ts_ns, "train_end_ts_ns")
            if te == INT64_MIN:
                raise ValueError("train_end_ts_ns cannot be INT64_MIN sentinel")
            if te > SEAL_CUTOFF_TS_NS:
                raise SealViolationError(
                    f"train_end_ts_ns={te} exceeds Mode A SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS})"
                )
            if not allow_pre_1926 and te < EARLIEST_VALID_TS_NS:
                raise ValueError(
                    f"train_end_ts_ns={te} precedes EARLIEST_VALID_TS_NS ({EARLIEST_VALID_TS_NS})"
                )
            cutoff = min(cutoff, te)

        prefix_end = int(np.searchsorted(ts, cutoff, side="left"))
        eff_end = max(0, prefix_end - p_bars - e_bars)

        orders: dict[int | str, float] = {}
        weights: dict[int | str, np.ndarray] = {}
        a_buckets: dict[int | str, int] = {}
        by_bucket: dict[int, list[float]] = {}

        for j in range(n_assets):
            b_id = int(buckets[j])
            key = keys[j]
            track = np.array(x2d[:eff_end, j], dtype=np.float64, copy=True)
            v_mask = av2d[:eff_end, j] != AVAIL_ERA_ABSENT
            d_star = self._fit_single_track_d(track, v_mask)
            orders[key] = d_star
            weights[key] = compute_ffd_weights_exact_fp64(
                d_star, thresh=self.config.thresh, max_width=self.config.max_width
            )
            a_buckets[key] = b_id
            by_bucket.setdefault(b_id, []).append(d_star)

        self.ffd_orders_ = orders
        self.ffd_weights_ = weights
        self.asset_fm8_buckets_ = a_buckets
        self.bucket_q75_orders_ = {
            bid: float(np.quantile(np.asarray(ds, dtype=np.float64), 0.75))
            for bid, ds in by_bucket.items()
        }
        self.train_cutoff_ts_ns_ = int(cutoff)
        self.is_fitted = True
        return self

    def transform(
        self,
        series: np.ndarray | Tensor,
        fm8_bucket_ids: Sequence[int] | np.ndarray,
        *,
        asset_ids: Sequence[int | str] | None = None,
        timestamps_ns: Sequence[int] | np.ndarray | None = None,
        availability: np.ndarray | None = None,
        data_mode: DataMode | str | int = DataMode.MODE_A_PRE2024,
        allow_pre_1926: bool = False,
    ) -> CausalFFDResult:
        """Apply fitted per-asset causal FFD with zero raw-level burn-in backfill."""
        cfg = self.config
        _require_strict_bool(allow_pre_1926, "allow_pre_1926")
        arr = _as_fp64_reject_reduced(series, "series")
        squeeze = arr.ndim == 1
        if arr.ndim == 1:
            x2d = arr[:, None]
        elif arr.ndim == 2:
            x2d = arr
        else:
            raise ValueError(f"series must be 1D [T] or 2D [T, N], got shape {arr.shape}")
        t_len, n_assets = x2d.shape

        dm = _coerce_data_mode(data_mode)
        if timestamps_ns is not None:
            validate_pit_timestamps_ns(
                timestamps_ns,
                name="timestamps_ns",
                data_mode=dm,
                require_monotonic=True,
                allow_pre_1926=allow_pre_1926,
                expected_shape=(t_len,),
            )
        buckets = validate_fm8_buckets(
            fm8_bucket_ids,
            n_assets,
            allow_macro_buckets=cfg.allow_macro_buckets,
        )
        keys = _validate_unique_asset_ids(asset_ids, n_assets)

        if availability is not None:
            av_raw = _as_checked_tristate_i8(availability, arr.shape, "availability")
            av2d = av_raw[:, None] if squeeze else av_raw
        else:
            av2d = np.where(np.isfinite(x2d), AVAIL_FRESH, AVAIL_ERA_ABSENT).astype(np.int8)

        if not cfg.enabled:
            out_fp64 = arr.copy()
            vm = np.isfinite(arr) & ((av2d[:, 0] if squeeze else av2d) != AVAIL_ERA_ABSENT)
            return CausalFFDResult(
                values_fp64=out_fp64,
                values_fp32=safe_cast_fp64_to_fp32(out_fp64),
                valid_mask=vm,
                availability=(av2d[:, 0] if squeeze else av2d).copy(),
                burnin_widths=MappingProxyType({k: 1 for k in keys}),
                ffd_orders_used=MappingProxyType({k: 0.0 for k in keys}),
                burnin_masked_count=0,
            )

        if not self.is_fitted:
            raise RuntimeError("CausalPerAssetFFD.transform called before fit()")

        out2d = np.zeros((t_len, n_assets), dtype=np.float64)
        valid2d = np.zeros((t_len, n_assets), dtype=bool)
        out_av2d = np.full((t_len, n_assets), AVAIL_ERA_ABSENT, dtype=np.int8)
        widths: dict[int | str, int] = {}
        orders_used: dict[int | str, float] = {}
        burnin_masked = 0

        for j in range(n_assets):
            key = keys[j]
            b_id = int(buckets[j])
            if key in self.ffd_orders_:
                fitted_bucket = self.asset_fm8_buckets_[key]
                if fitted_bucket != b_id:
                    raise ValueError(
                        f"FM-8 bucket mismatch for asset {key!r}: fitted={fitted_bucket}, "
                        f"got={b_id}"
                    )
                d_star = self.ffd_orders_[key]
                w = self.ffd_weights_[key]
            elif cfg.allow_bucket_fallback and b_id in self.bucket_q75_orders_:
                d_star = self.bucket_q75_orders_[b_id]
                w = compute_ffd_weights_exact_fp64(
                    d_star, thresh=cfg.thresh, max_width=cfg.max_width
                )
            else:
                raise KeyError(
                    f"Unfitted asset {key!r} in FM-8 bucket {b_id} "
                    "(set allow_bucket_fallback=True to use same-bucket Q75)"
                )

            in_valid = (av2d[:, j] != AVAIL_ERA_ABSENT) & np.isfinite(x2d[:, j])
            col_out, col_ok = causal_ffd_1d_fp64(
                x2d[:, j],
                w,
                valid_mask=in_valid,
                backend=cfg.backend,
                strict_causal=cfg.strict_causal,
            )
            out2d[:, j] = col_out
            valid2d[:, j] = col_ok
            out_av2d[:, j] = np.where(col_ok, av2d[:, j], np.int8(AVAIL_ERA_ABSENT))
            burnin_masked += int(np.sum(in_valid & (~col_ok)))
            widths[key] = int(w.size)
            orders_used[key] = float(d_star)

        res_fp64 = out2d[:, 0] if squeeze else out2d
        res_valid = valid2d[:, 0] if squeeze else valid2d
        res_av = out_av2d[:, 0] if squeeze else out_av2d
        return CausalFFDResult(
            values_fp64=res_fp64,
            values_fp32=safe_cast_fp64_to_fp32(res_fp64),
            valid_mask=res_valid,
            availability=res_av,
            burnin_widths=MappingProxyType(widths),
            ffd_orders_used=MappingProxyType(orders_used),
            burnin_masked_count=burnin_masked,
        )


def purify_scale_only_causal_revin_fp32(
    x: Tensor,
    *,
    window: int = 20,
    scale_mode: Literal["welford", "mad", "rms"] = "welford",
    valid_mask: Tensor | None = None,
    era_tag: Tensor | None = None,
    fm8_partition_id: Tensor | None = None,
    time_dim: int = 1,
    eps_floor: float = 1e-6,
    return_scale: bool = True,
) -> Tensor | tuple[Tensor, Tensor]:
    """Wire certified ``FE-2`` ``scale_only_causal_revin_fp32`` (ZERO ``+mu_w`` mean re-add)."""
    from mars_titan.v15.kernels.triton_v15_fe_and_targets import scale_only_causal_revin_fp32

    is_capturing = x.is_cuda and torch.cuda.is_current_stream_capturing()
    return scale_only_causal_revin_fp32(
        x,
        window=window,
        scale_mode=scale_mode,
        valid_mask=valid_mask,
        era_tag=era_tag,
        fm8_partition_id=fm8_partition_id,
        time_dim=time_dim,
        eps_floor=eps_floor,
        return_scale=return_scale,
        check_finite=not is_capturing,
    )


def _validate_unique_asset_ids(
    asset_ids: Sequence[int | str] | None, n_assets: int
) -> list[int | str]:
    if asset_ids is None:
        return list(range(n_assets))
    if isinstance(asset_ids, (str, bytes)):
        raise TypeError("asset_ids must be a sequence of unique int/str identifiers, not str/bytes")
    if len(asset_ids) != n_assets:
        raise ValueError(f"asset_ids length {len(asset_ids)} != n_assets {n_assets}")
    keys: list[int | str] = []
    for item in asset_ids:
        if isinstance(item, (bool, np.bool_, Enum)):
            raise TypeError(f"asset_ids rejects bool/Enum element {item!r}")
        if type(item) is str:
            keys.append(item)
        elif isinstance(item, (int, np.signedinteger)):
            keys.append(int(item))
        else:
            raise TypeError(f"asset_ids elements must be int or str, got {type(item).__name__}")
    if len(set(keys)) != n_assets:
        raise ValueError("asset_ids must contain unique asset identifiers")
    return keys


# ---------------------------------------------------------------------------
# 2. Volume- & Volatility-Protected Causal Hampel Filter (CE-DENOISE-5)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CausalHampelConfig:
    """Configuration for dual-gate volume/event-protected causal Hampel filter."""

    window: int = 21
    min_obs: int = 5
    n_sigma: float = 5.0
    macro_n_sigma: float = 8.0
    vol_protect_thresh: float = 3.0
    eps_rel: float = 1e-6
    eps_abs: float = 0.0
    exclude_current: bool = True
    repair_mode: Literal["median", "soft_clip", "hard_clip"] = "median"
    soft_slack: float = 1.0
    flat_window_policy: Literal["skip", "floor"] = "skip"
    protect_reopen_from_zero_vol: bool = True
    allow_macro_buckets: bool = True
    enabled: bool = True

    def __post_init__(self) -> None:
        _require_strict_int(self.window, "window", min_value=3)
        _require_strict_int(self.min_obs, "min_obs", min_value=2, max_value=self.window)
        _require_finite_float(self.n_sigma, "n_sigma", strictly_positive=True)
        _require_finite_float(self.macro_n_sigma, "macro_n_sigma", strictly_positive=True)
        _require_finite_float(self.vol_protect_thresh, "vol_protect_thresh", strictly_positive=True)
        _require_finite_float(self.eps_rel, "eps_rel", min_value=0.0)
        _require_finite_float(self.eps_abs, "eps_abs", min_value=0.0)
        _require_strict_bool(self.exclude_current, "exclude_current")
        if type(self.repair_mode) is not str or self.repair_mode not in (
            "median",
            "soft_clip",
            "hard_clip",
        ):
            raise ValueError(f"Unsupported repair_mode {self.repair_mode!r}")
        _require_finite_float(self.soft_slack, "soft_slack", strictly_positive=True)
        if type(self.flat_window_policy) is not str or self.flat_window_policy not in (
            "skip",
            "floor",
        ):
            raise ValueError(f"Unsupported flat_window_policy {self.flat_window_policy!r}")
        _require_strict_bool(self.protect_reopen_from_zero_vol, "protect_reopen_from_zero_vol")
        _require_strict_bool(self.allow_macro_buckets, "allow_macro_buckets")
        _require_strict_bool(self.enabled, "enabled")


@dataclass(frozen=True, slots=True)
class CausalHampelOutput:
    """Output of ``VolumeProtectedCausalHampel.filter``."""

    filtered_fp64: np.ndarray
    filtered_fp32: np.ndarray
    rolling_median_fp64: np.ndarray
    rolling_scale_fp64: np.ndarray
    robust_z_fp64: np.ndarray
    vol_ratio_fp64: np.ndarray | None
    repaired_mask: np.ndarray  # bool: True where isolated bad tick was clamped/replaced
    protected_jump_mask: np.ndarray  # bool: True where extreme move was preserved by volume/event
    volume_availability: int  # FRESH (+1) when volume supplied else ERA_ABSENT (-1)
    repaired_count: int
    protected_count: int


def _safe_robust_z_1d_fp64(
    x: np.ndarray, m: np.ndarray, scale: np.ndarray, active: np.ndarray
) -> np.ndarray:
    """Compute ``(x - m) / scale`` with zero ``1e308`` overflow warnings."""
    z = np.full(x.shape, np.nan, dtype=np.float64)
    pos_sc = active & (scale > 0.0)
    if bool(np.any(pos_sc)):
        idx = np.flatnonzero(pos_sc)
        xi = x[idx]
        mi = m[idx]
        si = scale[idx]
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            di = xi - mi
            ov = ~np.isfinite(di)
            zi = np.empty_like(xi, dtype=np.float64)
            if bool(np.any(~ov)):
                zi[~ov] = di[~ov] / si[~ov]
            if bool(np.any(ov)):
                # Exact 1-bit dyadic downshift avoids (+1e308) - (-1e308) overflow!
                zi[ov] = (xi[ov] * 0.5 - mi[ov] * 0.5) / (si[ov] * 0.5)
        z[idx] = zi
    zero_sc = active & (scale == 0.0)
    if bool(np.any(zero_sc)):
        z[zero_sc] = np.where(x[zero_sc] == m[zero_sc], 0.0, np.nan)
    return z


class VolumeProtectedCausalHampel:
    """Strictly causal dual-gate Hampel filter (closes ``CE-DENOISE-5``).

    - Trailing causal window ``[t - W : t - 1]`` includes **only ``FRESH (+1)``** finite rows
      (excluding ``STALE_PIT (0)`` and ``ERA_ABSENT (-1)``).
    - When ``MAD == 0`` on discrete tick grids (partial ties), uses scale-invariant causal
      ``sqrt(pi/2) * MeanAD``; when the trailing window is 100% constant (``MeanAD == 0``),
      skips clamping by default (``flat_window_policy="skip"``).
    - Overflow/underflow-proof volume ratio across ``[5e-324, 1.79e308]``.
    """

    def __init__(self, config: CausalHampelConfig | None = None) -> None:
        self.config: CausalHampelConfig = config if config is not None else CausalHampelConfig()

    def filter(
        self,
        series: np.ndarray | Tensor,
        *,
        volume: np.ndarray | Tensor | None = None,
        event_mask: np.ndarray | None = None,
        availability: np.ndarray | None = None,
        timestamps_ns: Sequence[int] | np.ndarray | None = None,
        fm8_bucket_ids: Sequence[int] | np.ndarray | None = None,
        asset_ids: np.ndarray | None = None,
        data_mode: DataMode | str | int = DataMode.MODE_A_PRE2024,
        allow_pre_1926: bool = False,
    ) -> CausalHampelOutput:
        """Apply strictly causal volume/event-protected Hampel filtering."""
        cfg = self.config
        _require_strict_bool(allow_pre_1926, "allow_pre_1926")
        arr = _as_fp64_reject_reduced(series, "series")
        if arr.ndim not in (1, 2):
            raise ValueError(f"series must be 1D [T] or 2D [T, N], got shape {arr.shape}")
        squeeze = arr.ndim == 1
        x2d = arr[:, None] if squeeze else arr
        t_len, n_cols = x2d.shape

        dm = _coerce_data_mode(data_mode)
        if timestamps_ns is not None:
            validate_pit_timestamps_ns(
                timestamps_ns,
                name="timestamps_ns",
                data_mode=dm,
                require_monotonic=True,
                allow_pre_1926=allow_pre_1926,
                expected_shape=(t_len,),
            )
        if fm8_bucket_ids is not None:
            validate_fm8_buckets(
                fm8_bucket_ids,
                n_cols,
                allow_macro_buckets=cfg.allow_macro_buckets,
            )

        v2d: np.ndarray | None = None
        if volume is not None:
            v_arr = _as_fp64_reject_reduced(volume, "volume")
            if v_arr.shape != arr.shape:
                raise ValueError(f"volume shape {v_arr.shape} != series shape {arr.shape}")
            v2d = v_arr[:, None] if squeeze else v_arr

        if event_mask is not None:
            ev_arr = _as_checked_bool_mask(event_mask, arr.shape, "event_mask")
            ev2d = ev_arr[:, None] if squeeze else ev_arr
        else:
            ev2d = np.zeros((t_len, n_cols), dtype=bool)

        if availability is not None:
            av_raw = _as_checked_tristate_i8(availability, arr.shape, "availability")
            av2d = av_raw[:, None] if squeeze else av_raw
            # Strictly FRESH (+1) rows enter causal rolling baseline (excludes STALE_PIT = 0!)
            fresh2d = (av2d == AVAIL_FRESH) & np.isfinite(x2d)
        else:
            fresh2d = np.isfinite(x2d)

        # Validate asset_ids BEFORE early enabled=False return!
        aids_2d: np.ndarray | None = None
        if asset_ids is not None:
            a_arr = _as_checked_int64_array(asset_ids, "asset_ids")
            if a_arr.shape != arr.shape:
                raise ValueError(f"asset_ids shape {a_arr.shape} != series shape {arr.shape}")
            aids_2d = a_arr[:, None] if squeeze else a_arr

        if not cfg.enabled:
            zeros_b = np.zeros_like(arr, dtype=bool)
            nans = np.full_like(arr, np.nan, dtype=np.float64)
            return CausalHampelOutput(
                filtered_fp64=arr.copy(),
                filtered_fp32=safe_cast_fp64_to_fp32(arr),
                rolling_median_fp64=nans,
                rolling_scale_fp64=nans.copy(),
                robust_z_fp64=nans.copy(),
                vol_ratio_fp64=None if v2d is None else nans.copy(),
                repaired_mask=zeros_b,
                protected_jump_mask=zeros_b.copy(),
                volume_availability=AVAIL_FRESH if v2d is not None else AVAIL_ERA_ABSENT,
                repaired_count=0,
                protected_count=0,
            )

        filtered = x2d.copy()
        roll_med = np.full((t_len, n_cols), np.nan, dtype=np.float64)
        roll_scale = np.full((t_len, n_cols), np.nan, dtype=np.float64)
        robust_z = np.full((t_len, n_cols), np.nan, dtype=np.float64)
        vol_ratio = None if v2d is None else np.full((t_len, n_cols), np.nan, dtype=np.float64)
        repaired = np.zeros((t_len, n_cols), dtype=bool)
        protected = np.zeros((t_len, n_cols), dtype=bool)

        thresh_sigma = cfg.n_sigma if v2d is not None else cfg.macro_n_sigma

        for j in range(n_cols):
            if aids_2d is None:
                bounds = [0, t_len]
            else:
                col_a = aids_2d[:, j]
                cp = (np.flatnonzero(col_a[1:] != col_a[:-1]) + 1).tolist()
                bounds = [0, *cp, t_len]

            for bi in range(len(bounds) - 1):
                s0, s1 = bounds[bi], bounds[bi + 1]
                if s1 <= s0:
                    continue
                seg_x = x2d[s0:s1, j]
                seg_fresh = fresh2d[s0:s1, j]
                m, sig_mad, sig_meanad, m_abs, _ = _rolling_causal_median_mad_1d_fp64(
                    seg_x,
                    window=cfg.window,
                    min_obs=cfg.min_obs,
                    exclude_current=cfg.exclude_current,
                    valid_mask=seg_fresh,
                )
                # Degenerate MAD == 0 handling:
                # 1. Partial ties (MAD == 0, MeanAD > 0): scale-invariant MeanAD fallback.
                # 2. Completely flat window (MAD == 0 & MeanAD == 0): skip unless floor mode.
                sig_emp = np.where(sig_mad > 0.0, sig_mad, sig_meanad)
                is_const_win = np.isfinite(m) & (sig_emp == 0.0)
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    ref_mag = np.maximum(np.abs(m), m_abs)
                    floor_scale = np.maximum(cfg.eps_rel * ref_mag, cfg.eps_abs)
                scale = np.where(
                    is_const_win & (cfg.flat_window_policy == "skip"),
                    np.where(cfg.eps_abs > 0.0, cfg.eps_abs, 0.0),
                    np.maximum(sig_emp, floor_scale),
                )
                can_eval = np.isfinite(m) & np.isfinite(scale) & seg_fresh
                if cfg.flat_window_policy == "skip":
                    can_eval = can_eval & ((~is_const_win) | (cfg.eps_abs > 0.0))

                z = _safe_robust_z_1d_fp64(seg_x, m, scale, can_eval)
                roll_med[s0:s1, j] = m
                roll_scale[s0:s1, j] = scale
                robust_z[s0:s1, j] = z

                is_extreme = can_eval & np.isfinite(z) & (np.abs(z) > thresh_sigma)
                is_extreme |= can_eval & np.isinf(z)
                seg_ev = ev2d[s0:s1, j]

                if v2d is not None and vol_ratio is not None:
                    seg_v = v2d[s0:s1, j]
                    v_ok = np.isfinite(seg_v) & (seg_v >= 0.0) & seg_fresh
                    med_v = _rolling_causal_median_1d_fp64(
                        seg_v,
                        window=cfg.window,
                        min_obs=cfg.min_obs,
                        exclude_current=True,
                        valid_mask=v_ok,
                    )
                    has_v = v_ok & np.isfinite(med_v)
                    pos_mv = has_v & (med_v > 0.0)
                    vr = _safe_ratio_1d_fp64(seg_v, med_v, pos_mv)
                    zero_mv = has_v & (~pos_mv)
                    if bool(np.any(zero_mv)):
                        reopen_val = np.inf if cfg.protect_reopen_from_zero_vol else 0.0
                        vr[zero_mv] = np.where(seg_v[zero_mv] > 0.0, reopen_val, 0.0)
                    vol_ratio[s0:s1, j] = vr
                    vol_prot = (np.isfinite(vr) & (vr >= cfg.vol_protect_thresh)) | np.isposinf(vr)
                    is_prot = is_extreme & (vol_prot | seg_ev)
                else:
                    is_prot = is_extreme & seg_ev

                is_rep = is_extreme & (~is_prot)
                protected[s0:s1, j] = is_prot
                repaired[s0:s1, j] = is_rep

                if bool(np.any(is_rep)):
                    rep_idx = np.flatnonzero(is_rep)
                    m_r = m[rep_idx]
                    sc_r = scale[rep_idx]
                    z_r = z[rep_idx]
                    sgn = np.where(z_r >= 0.0, 1.0, -1.0)
                    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                        if cfg.repair_mode == "median":
                            rep_val = m_r
                        elif cfg.repair_mode == "hard_clip":
                            rep_val = m_r + sgn * thresh_sigma * sc_r
                        else:
                            excess = np.abs(z_r) - thresh_sigma
                            capped = np.where(
                                np.isfinite(excess),
                                thresh_sigma + cfg.soft_slack * np.tanh(excess / cfg.soft_slack),
                                thresh_sigma + cfg.soft_slack,
                            )
                            rep_val = m_r + sgn * capped * sc_r
                        rep_val = np.where(
                            np.isfinite(rep_val),
                            rep_val,
                            np.where(sgn > 0.0, _FP64_MAX, -_FP64_MAX),
                        )
                    filtered[s0 + rep_idx, j] = rep_val

        out_f64 = filtered[:, 0] if squeeze else filtered
        return CausalHampelOutput(
            filtered_fp64=out_f64,
            filtered_fp32=safe_cast_fp64_to_fp32(out_f64),
            rolling_median_fp64=roll_med[:, 0] if squeeze else roll_med,
            rolling_scale_fp64=roll_scale[:, 0] if squeeze else roll_scale,
            robust_z_fp64=robust_z[:, 0] if squeeze else robust_z,
            vol_ratio_fp64=(
                None if vol_ratio is None else (vol_ratio[:, 0] if squeeze else vol_ratio)
            ),
            repaired_mask=repaired[:, 0] if squeeze else repaired,
            protected_jump_mask=protected[:, 0] if squeeze else protected,
            volume_availability=AVAIL_FRESH if v2d is not None else AVAIL_ERA_ABSENT,
            repaired_count=int(np.sum(repaired)),
            protected_count=int(np.sum(protected)),
        )


# ---------------------------------------------------------------------------
# 3. Scale-Invariant OHLCV Sanity, Flat-Bar Dust & Phantom-Wick Purifier (CE-DENOISE-2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CausalOHLCVConfig:
    """Configuration for scale-invariant ``CausalOHLCVSanitizer`` (closes ``CE-DENOISE-2``)."""

    window: int = 21
    min_obs: int = 5
    tr_floor_mult: float = 8.0
    eps_rel: float = 1e-3
    wick_body_ratio: float = 10.0
    wick_tr_mult: float = 6.0
    hampel_n_sigma: float = 5.0
    hampel_min_ret_scale: float = 2e-3  # 20 bps dimensionless return floor (1000x price invariant!)
    vol_protect_thresh: float = 3.0
    hampel_repair_mode: Literal["median", "soft_clip", "hard_clip"] = "median"
    stale_flat_thresh: int = 3
    zero_vol_is_stale: bool = True
    split_ret_thresh: float = 0.30  # Reachable for all ratios incl. 2/3 (3:2 split, |r|=0.333)
    split_ratio_tol: float = 0.05
    split_intraday_body_max: float = 0.15
    split_dvol_protect_thresh: float = 5.0
    extreme_cliff_log_thresh: float = math.log(2.0)
    allow_macro_buckets: bool = True
    enabled: bool = True

    def __post_init__(self) -> None:
        _require_strict_int(self.window, "window", min_value=3)
        _require_strict_int(self.min_obs, "min_obs", min_value=2, max_value=self.window)
        _require_finite_float(self.tr_floor_mult, "tr_floor_mult", strictly_positive=True)
        _require_finite_float(self.eps_rel, "eps_rel", strictly_positive=True)
        _require_finite_float(self.wick_body_ratio, "wick_body_ratio", strictly_positive=True)
        _require_finite_float(self.wick_tr_mult, "wick_tr_mult", strictly_positive=True)
        _require_finite_float(self.hampel_n_sigma, "hampel_n_sigma", strictly_positive=True)
        _require_finite_float(self.hampel_min_ret_scale, "hampel_min_ret_scale", min_value=0.0)
        _require_finite_float(self.vol_protect_thresh, "vol_protect_thresh", strictly_positive=True)
        if type(self.hampel_repair_mode) is not str or self.hampel_repair_mode not in (
            "median",
            "soft_clip",
            "hard_clip",
        ):
            raise ValueError(f"Unsupported hampel_repair_mode {self.hampel_repair_mode!r}")
        _require_strict_int(self.stale_flat_thresh, "stale_flat_thresh", min_value=1)
        _require_strict_bool(self.zero_vol_is_stale, "zero_vol_is_stale")
        _require_finite_float(self.split_ret_thresh, "split_ret_thresh", strictly_positive=True)
        _require_finite_float(
            self.split_ratio_tol, "split_ratio_tol", strictly_positive=True, max_value=0.25
        )
        _require_finite_float(
            self.split_intraday_body_max, "split_intraday_body_max", strictly_positive=True
        )
        _require_finite_float(
            self.split_dvol_protect_thresh, "split_dvol_protect_thresh", strictly_positive=True
        )
        _require_finite_float(
            self.extreme_cliff_log_thresh, "extreme_cliff_log_thresh", strictly_positive=True
        )
        _require_strict_bool(self.allow_macro_buckets, "allow_macro_buckets")
        _require_strict_bool(self.enabled, "enabled")


@dataclass(frozen=True, slots=True)
class CausalOHLCVResult:
    """Non-destructive, immutable-metadata output of ``CausalOHLCVSanitizer.sanitize``."""

    open_fp64: np.ndarray
    high_fp64: np.ndarray
    low_fp64: np.ndarray
    close_fp64: np.ndarray
    volume_fp64: np.ndarray | None
    ohlc_fp32: np.ndarray  # shape [..., 4] pure IEEE float32 (O, H, L, C)
    geometry_fp64: np.ndarray  # shape [..., 6]: body, uw, lw, range, gap, close_pos (scale-inv!)
    geometry_fp32: np.ndarray  # shape [..., 6] pure IEEE float32
    log_returns_raw_fp64: np.ndarray
    log_returns_clean_fp64: np.ndarray
    tr_floor_fp64: np.ndarray
    flags_u32: np.ndarray  # uint32 bitmask (OHLCVDiagnosticFlag)
    stale_run_len: np.ndarray  # int32 consecutive flat-close count
    availability: np.ndarray  # int8 tri-state: FRESH=+1, STALE_PIT=0, ERA_ABSENT=-1
    flag_counts: Mapping[str, int]


_SPLIT_RATIO_ARR = np.asarray(CANONICAL_SPLIT_RATIOS, dtype=np.float64)


def _matches_canonical_split_ratio(ratio_vec: np.ndarray, tol: float) -> np.ndarray:
    rel = np.abs(ratio_vec[:, None] - _SPLIT_RATIO_ARR[None, :]) / _SPLIT_RATIO_ARR[None, :]
    return np.any(rel <= tol, axis=1)


def _consecutive_true_run_1d(mask: np.ndarray) -> np.ndarray:
    """Vectorized consecutive-True run counter along 1D boolean array (strictly causal!)."""
    n = int(mask.size)
    if n == 0:
        return np.zeros(0, dtype=np.int32)
    m_i = mask.astype(np.int32)
    cs = np.cumsum(m_i, dtype=np.int32)
    base = np.maximum.accumulate(np.where(mask, 0, cs))
    return (cs - base).astype(np.int32, copy=False)


def _safe_log_ratio_scalar(c_cur: float, c_prev: float) -> float:
    if 1e-150 <= c_cur <= 1e150 and 1e-150 <= c_prev <= 1e150:
        return math.log(c_cur / c_prev)
    return math.log(c_cur) - math.log(c_prev)


class CausalOHLCVSanitizer:
    """Scale-invariant OHLCV sanitizer, flat-bar dust eliminator & split sentinel.

    Closes ``CE-DENOISE-2`` via relative TR floor ``max(8 * causal_med_TR, eps_rel * |price|)``.
    """

    def __init__(self, config: CausalOHLCVConfig | None = None) -> None:
        self.config: CausalOHLCVConfig = config if config is not None else CausalOHLCVConfig()
        self._hampel = VolumeProtectedCausalHampel(
            CausalHampelConfig(
                window=self.config.window,
                min_obs=self.config.min_obs,
                n_sigma=self.config.hampel_n_sigma,
                macro_n_sigma=max(self.config.hampel_n_sigma, 8.0),
                vol_protect_thresh=self.config.vol_protect_thresh,
                eps_rel=1e-4,
                eps_abs=self.config.hampel_min_ret_scale,
                exclude_current=True,
                repair_mode=self.config.hampel_repair_mode,
                flat_window_policy="skip",
                allow_macro_buckets=self.config.allow_macro_buckets,
                enabled=self.config.enabled,
            )
        )

    def sanitize(
        self,
        open_: np.ndarray | Tensor,
        high: np.ndarray | Tensor,
        low: np.ndarray | Tensor,
        close: np.ndarray | Tensor,
        *,
        volume: np.ndarray | Tensor | None = None,
        event_mask: np.ndarray | None = None,
        input_availability: np.ndarray | None = None,
        timestamps_ns: Sequence[int] | np.ndarray | None = None,
        fm8_bucket_ids: Sequence[int] | np.ndarray | None = None,
        data_mode: DataMode | str | int = DataMode.MODE_A_PRE2024,
        allow_pre_1926: bool = False,
    ) -> CausalOHLCVResult:
        """Sanitize OHLCV arrays non-destructively with exact causal scale invariance."""
        cfg = self.config
        _require_strict_bool(allow_pre_1926, "allow_pre_1926")
        o_in = _as_fp64_reject_reduced(open_, "open_")
        h_in = _as_fp64_reject_reduced(high, "high")
        l_in = _as_fp64_reject_reduced(low, "low")
        c_in = _as_fp64_reject_reduced(close, "close")
        if o_in.ndim not in (1, 2):
            raise ValueError(f"OHLC arrays must be 1D [T] or 2D [T, N], got shape {o_in.shape}")
        if not (h_in.shape == o_in.shape == l_in.shape == c_in.shape):
            raise ValueError(
                f"OHLC shape mismatch: O={o_in.shape}, H={h_in.shape}, "
                f"L={l_in.shape}, C={c_in.shape}"
            )
        squeeze = o_in.ndim == 1
        o2 = o_in[:, None] if squeeze else o_in.copy()
        h2 = h_in[:, None] if squeeze else h_in.copy()
        l2 = l_in[:, None] if squeeze else l_in.copy()
        c2 = c_in[:, None] if squeeze else c_in.copy()
        t_len, n_assets = c2.shape

        dm = _coerce_data_mode(data_mode)
        if timestamps_ns is not None:
            validate_pit_timestamps_ns(
                timestamps_ns,
                name="timestamps_ns",
                data_mode=dm,
                require_monotonic=True,
                allow_pre_1926=allow_pre_1926,
                expected_shape=(t_len,),
            )
        if fm8_bucket_ids is not None:
            validate_fm8_buckets(
                fm8_bucket_ids,
                n_assets,
                allow_macro_buckets=cfg.allow_macro_buckets,
            )

        v2: np.ndarray | None = None
        if volume is not None:
            v_in = _as_fp64_reject_reduced(volume, "volume")
            if v_in.shape != o_in.shape:
                raise ValueError(f"volume shape {v_in.shape} != OHLC shape {o_in.shape}")
            v2 = v_in[:, None] if squeeze else v_in.copy()

        if event_mask is not None:
            ev_arr = _as_checked_bool_mask(event_mask, o_in.shape, "event_mask")
            ev2 = ev_arr[:, None] if squeeze else ev_arr
        else:
            ev2 = np.zeros((t_len, n_assets), dtype=bool)

        if input_availability is not None:
            av_raw = _as_checked_tristate_i8(input_availability, o_in.shape, "input_availability")
            av_in2 = av_raw[:, None] if squeeze else av_raw
        else:
            av_in2 = np.full((t_len, n_assets), AVAIL_FRESH, dtype=np.int8)

        if not cfg.enabled or t_len == 0:
            ohlc_stack = np.stack([o_in, h_in, l_in, c_in], axis=-1)
            zeros_g = np.zeros((*o_in.shape, 6), dtype=np.float64)
            zeros_r = np.zeros_like(o_in, dtype=np.float64)
            flags_z = np.zeros_like(o_in, dtype=np.uint32)
            stale_z = np.zeros_like(o_in, dtype=np.int32)
            return CausalOHLCVResult(
                open_fp64=o_in.copy(),
                high_fp64=h_in.copy(),
                low_fp64=l_in.copy(),
                close_fp64=c_in.copy(),
                volume_fp64=None if v2 is None else (v2[:, 0] if squeeze else v2).copy(),
                ohlc_fp32=safe_cast_fp64_to_fp32(ohlc_stack),
                geometry_fp64=zeros_g,
                geometry_fp32=safe_cast_fp64_to_fp32(zeros_g),
                log_returns_raw_fp64=zeros_r,
                log_returns_clean_fp64=zeros_r.copy(),
                tr_floor_fp64=zeros_r.copy(),
                flags_u32=flags_z,
                stale_run_len=stale_z,
                availability=(av_in2[:, 0] if squeeze else av_in2).copy(),
                flag_counts=_summarize_flag_counts(flags_z),
            )

        flags = np.zeros((t_len, n_assets), dtype=np.uint32)
        out_av = av_in2.copy()

        # 3a. Non-finite / non-positive OHLC & negative/non-finite volume checks
        non_fin = ~(np.isfinite(o2) & np.isfinite(h2) & np.isfinite(l2) & np.isfinite(c2))
        flags[non_fin] |= np.uint32(FLAG_NON_FINITE)
        out_av[non_fin] = np.int8(AVAIL_ERA_ABSENT)

        fin_all = ~non_fin
        non_pos = fin_all & ((o2 <= 0.0) | (h2 <= 0.0) | (l2 <= 0.0) | (c2 <= 0.0))
        flags[non_pos] |= np.uint32(FLAG_NONPOS_PRICE)
        out_av[non_pos] = np.int8(AVAIL_ERA_ABSENT)

        valid_bar = fin_all & (~non_pos) & (av_in2 != AVAIL_ERA_ABSENT)

        # Clean volume non-destructively while tracking genuine observed volume separately
        # (so NaN/negative volumes NEVER pollute trailing volume medians to 0.0!)
        v_rep: np.ndarray | None = None
        v_valid_mat: np.ndarray | None = None
        if v2 is not None:
            v_rep = v2.copy()
            v_nf = ~np.isfinite(v_rep)
            v_neg = np.isfinite(v_rep) & (v_rep < 0.0)
            v_valid_mat = valid_bar & (~v_nf) & (~v_neg)
            flags[v_neg] |= np.uint32(FLAG_NEG_VOLUME)
            flags[v_nf & valid_bar] |= np.uint32(FLAG_NON_FINITE)
            v_rep[v_neg | v_nf] = 0.0

        o_rep = np.where(valid_bar, o2, 0.0)
        h_rep = np.where(valid_bar, h2, 0.0)
        l_rep = np.where(valid_bar, l2, 0.0)
        c_rep = np.where(valid_bar, c2, 0.0)

        # 3b. OHLC envelope ordering repair (low <= min(O,C) <= max(O,C) <= high)
        min_oc = np.minimum(o_rep, c_rep)
        max_oc = np.maximum(o_rep, c_rep)
        inverted = valid_bar & ((l_rep > min_oc) | (h_rep < max_oc) | (h_rep < l_rep))
        flags[inverted] |= np.uint32(FLAG_OHLC_INVERTED)
        if bool(np.any(inverted)):
            new_hi = np.maximum(np.maximum(o_rep, c_rep), np.maximum(h_rep, l_rep))
            new_lo = np.minimum(np.minimum(o_rep, c_rep), np.minimum(h_rep, l_rep))
            h_rep = np.where(inverted, new_hi, h_rep)
            l_rep = np.where(inverted, new_lo, l_rep)

        tr_floor = np.zeros((t_len, n_assets), dtype=np.float64)
        log_ret_raw = np.zeros((t_len, n_assets), dtype=np.float64)
        log_ret_clean = np.zeros((t_len, n_assets), dtype=np.float64)
        stale_run = np.zeros((t_len, n_assets), dtype=np.int32)
        geom = np.zeros((t_len, n_assets, 6), dtype=np.float64)
        thresh_sig = cfg.hampel_n_sigma if v2 is not None else max(cfg.hampel_n_sigma, 8.0)

        for j in range(n_assets):
            vb = valid_bar[:, j]
            oc = o_rep[:, j]
            hc = h_rep[:, j]
            lc = l_rep[:, j]
            cc_raw = c_rep[:, j].copy()
            cc = c_rep[:, j]
            evc = ev2[:, j]
            vc = None if v_rep is None else v_rep[:, j]
            vv_mask = None if v_valid_mat is None else v_valid_mat[:, j]

            # Stale consecutive flat-close run counter (strictly causal)
            flat_pair = np.zeros(t_len, dtype=bool)
            if t_len >= 2:
                flat_pair[1:] = vb[1:] & vb[:-1] & (cc[1:] == cc[:-1])
            s_run = _consecutive_true_run_1d(flat_pair)
            stale_run[:, j] = s_run
            is_stale = vb & (s_run >= cfg.stale_flat_thresh)
            if vc is not None and vv_mask is not None and cfg.zero_vol_is_stale:
                is_stale |= vv_mask & (vc == 0.0)
            flags[is_stale, j] |= np.uint32(FLAG_STALE_FLAT)
            out_av[:, j] = np.where(
                ~vb,
                np.int8(AVAIL_ERA_ABSENT),
                np.where(
                    is_stale | (av_in2[:, j] == AVAIL_STALE_PIT),
                    AVAIL_STALE_PIT,
                    AVAIL_FRESH,
                ),
            ).astype(np.int8)

            # Raw True Range (exact 1-homogeneous in price; reset across gaps)
            tr = np.full(t_len, np.nan, dtype=np.float64)
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                tr[vb] = hc[vb] - lc[vb]
                if t_len >= 2:
                    pair_ok = vb[1:] & vb[:-1]
                    p_idx = np.flatnonzero(pair_ok) + 1
                    tr[p_idx] = np.maximum(
                        hc[p_idx] - lc[p_idx],
                        np.maximum(
                            np.abs(hc[p_idx] - cc[p_idx - 1]),
                            np.abs(lc[p_idx] - cc[p_idx - 1]),
                        ),
                    )

            med_tr = _rolling_causal_median_1d_fp64(
                tr,
                window=cfg.window,
                min_obs=cfg.min_obs,
                exclude_current=True,
                valid_mask=vb,
            )
            has_med_tr = np.isfinite(med_tr)
            med_tr_safe = np.where(has_med_tr, med_tr, 0.0)
            # CE-DENOISE-2 exact scale-invariant relative TR floor:
            # max(8 * causal_med_TR, eps_rel * |price|), overflow-clamped at _FP64_MAX
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                t_mult = np.minimum(cfg.tr_floor_mult * med_tr_safe, _FP64_MAX)
                p_mult = np.minimum(cfg.eps_rel * np.abs(cc), _FP64_MAX)
                floor_j = np.where(vb, np.maximum(t_mult, p_mult), 0.0)
            tr_floor[:, j] = floor_j

            # Causal lagged volume & overflow-proof log-dollar-volume ratios (ONLY valid volumes!)
            vr_j: np.ndarray | None = None
            dvr_j: np.ndarray | None = None
            vc_for_hampel: np.ndarray | None = None
            if vc is not None and vv_mask is not None:
                vc_for_hampel = np.where(vv_mask, vc, np.nan)
                med_v = _rolling_causal_median_1d_fp64(
                    vc,
                    window=cfg.window,
                    min_obs=cfg.min_obs,
                    exclude_current=True,
                    valid_mask=vv_mask,
                )
                has_mv = vv_mask & np.isfinite(med_v)
                pos_mv = has_mv & (med_v > 0.0)
                vr_j = _safe_ratio_1d_fp64(vc, med_v, pos_mv)
                zero_mv = has_mv & (~pos_mv)
                if bool(np.any(zero_mv)):
                    vr_j[zero_mv] = np.where(vc[zero_mv] > 0.0, np.inf, 0.0)

                dv_pos = vv_mask & (cc > 0.0) & (vc > 0.0)
                log_dv = np.full(t_len, np.nan, dtype=np.float64)
                if bool(np.any(dv_pos)):
                    log_dv[dv_pos] = np.log(cc[dv_pos]) + np.log(vc[dv_pos])
                med_ldv = _rolling_causal_median_1d_fp64(
                    log_dv,
                    window=cfg.window,
                    min_obs=cfg.min_obs,
                    exclude_current=True,
                    valid_mask=dv_pos,
                )
                dvr_j = np.full(t_len, np.nan, dtype=np.float64)
                has_dv = dv_pos & np.isfinite(med_ldv)
                if bool(np.any(has_dv)):
                    dvr_j[has_dv] = np.exp(np.clip(log_dv[has_dv] - med_ldv[has_dv], -50.0, 50.0))

            high_vol_prot = evc.copy()
            if vr_j is not None:
                high_vol_prot |= (np.isfinite(vr_j) & (vr_j >= cfg.vol_protect_thresh)) | (
                    np.isposinf(vr_j)
                )
            high_dvol_shock = evc.copy()
            if dvr_j is not None:
                high_dvol_shock |= np.isfinite(dvr_j) & (dvr_j >= cfg.split_dvol_protect_thresh)

            # 3d. Strictly causal log close-to-close returns & unadjusted-split-cliff sentinel
            lr = np.full(t_len, np.nan, dtype=np.float64)
            is_split = np.zeros(t_len, dtype=bool)
            if t_len >= 2:
                pair_ok = vb[1:] & vb[:-1]
                p_idx = np.flatnonzero(pair_ok) + 1
                if p_idx.size > 0:
                    c_cur = cc[p_idx]
                    c_prev = cc[p_idx - 1]
                    in_norm = (
                        (c_cur >= 1e-150)
                        & (c_cur <= 1e150)
                        & (c_prev >= 1e-150)
                        & (c_prev <= 1e150)
                    )
                    lr_vals = np.empty_like(c_cur, dtype=np.float64)
                    if bool(np.any(in_norm)):
                        lr_vals[in_norm] = np.log(c_cur[in_norm] / c_prev[in_norm])
                    if bool(np.any(~in_norm)):
                        lr_vals[~in_norm] = np.log(c_cur[~in_norm]) - np.log(c_prev[~in_norm])
                    lr[p_idx] = lr_vals
                    log_ret_raw[p_idx, j] = lr_vals

                    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                        ratio_vals = np.exp(np.clip(lr_vals, -20.0, 20.0))
                    big_jump = np.abs(ratio_vals - 1.0) > cfg.split_ret_thresh
                    if bool(np.any(big_jump)):
                        bj_loc = np.flatnonzero(big_jump)
                        bj_t = p_idx[bj_loc]
                        r_bj = ratio_vals[bj_loc]
                        lr_bj = np.abs(lr_vals[bj_loc])
                        with np.errstate(
                            divide="ignore", over="ignore", under="ignore", invalid="ignore"
                        ):
                            intra_body = np.where(
                                cc[bj_t] > 0.0,
                                np.abs(cc[bj_t] - oc[bj_t]) / cc[bj_t],
                                1.0,
                            )
                        ratio_hit = _matches_canonical_split_ratio(r_bj, cfg.split_ratio_tol)
                        split_hit = (
                            ratio_hit
                            & (intra_body <= cfg.split_intraday_body_max)
                            & (~high_dvol_shock[bj_t])
                        ) | ((lr_bj > cfg.extreme_cliff_log_thresh) & (~high_vol_prot[bj_t]))
                        is_split[bj_t[split_hit]] = True
                        flags[bj_t[split_hit], j] |= np.uint32(FLAG_SPLIT_CLIFF)

            # Volume-protected causal Hampel on log returns (excluding STALE_PIT from window!)
            h_res = self._hampel.filter(
                lr,
                volume=vc_for_hampel,
                event_mask=evc | is_split,
                availability=out_av[:, j],
            )
            bad_tick = (h_res.repaired_mask & vb & (~is_split)).copy()
            prot_ret = (h_res.protected_jump_mask & vb & (~is_split)).copy()
            lr_clean_j = np.where(np.isfinite(h_res.filtered_fp64), h_res.filtered_fp64, 0.0)

            # Strictly causal bad-tick close repair + immediate-successor reconciliation
            # so log_returns_clean_fp64[ti] always matches log(close_fp64[ti] / close_fp64[ti-1])
            # and a normal bar after a repaired bad tick is NEVER falsely flagged!
            if bool(np.any(bad_tick)):
                repaired_prev = False
                for ti in range(1, t_len):
                    if not (vb[ti] and vb[ti - 1]):
                        repaired_prev = False
                        continue
                    if is_split[ti]:
                        if repaired_prev:
                            # Re-evaluate split criterion against repaired cc[ti - 1]
                            # so a flat reversion after a repaired big-body bad tick
                            # (e.g. 100 -> 150 -> 100, raw ratio 2/3) clears spurious
                            # FLAG_SPLIT_CLIFF strictly causally (never mutates ti - 1!).
                            r_adj_sp = _safe_log_ratio_scalar(float(cc_raw[ti]), float(cc[ti - 1]))
                            ratio_adj = math.exp(float(np.clip(r_adj_sp, -20.0, 20.0)))
                            with np.errstate(
                                divide="ignore", over="ignore", under="ignore", invalid="ignore"
                            ):
                                body_ti = (
                                    abs(float(cc_raw[ti]) - float(oc[ti])) / float(cc_raw[ti])
                                    if cc_raw[ti] > 0.0
                                    else 1.0
                                )
                            still_split = (abs(ratio_adj - 1.0) > cfg.split_ret_thresh) and (
                                (
                                    bool(
                                        _matches_canonical_split_ratio(
                                            np.asarray([ratio_adj], dtype=np.float64),
                                            cfg.split_ratio_tol,
                                        )[0]
                                    )
                                    and body_ti <= cfg.split_intraday_body_max
                                    and not bool(high_dvol_shock[ti])
                                )
                                or (
                                    abs(r_adj_sp) > cfg.extreme_cliff_log_thresh
                                    and not bool(high_vol_prot[ti])
                                )
                            )
                            if still_split:
                                lr_clean_j[ti] = r_adj_sp
                                repaired_prev = False
                                continue
                            is_split[ti] = False
                            flags[ti, j] &= ~np.uint32(FLAG_SPLIT_CLIFF)
                        else:
                            repaired_prev = False
                            continue
                    if repaired_prev:
                        r_adj = _safe_log_ratio_scalar(float(cc_raw[ti]), float(cc[ti - 1]))
                        m_t = float(h_res.rolling_median_fp64[ti])
                        sc_t = float(h_res.rolling_scale_fp64[ti])
                        is_ext = (
                            math.isfinite(m_t)
                            and math.isfinite(sc_t)
                            and sc_t > 0.0
                            and (abs(r_adj - m_t) / sc_t > thresh_sig)
                        )
                        if not is_ext:
                            # Case A: isolated bad tick reverted to normal — clear any
                            # spurious reversal flag on bar ti and reconcile log-return.
                            bad_tick[ti] = False
                            prot_ret[ti] = False
                            lr_clean_j[ti] = r_adj
                            repaired_prev = False
                            continue
                        if bool(high_vol_prot[ti]):
                            # High-volume continuation / shock confirmed at bar ti.
                            bad_tick[ti] = False
                            prot_ret[ti] = True
                            lr_clean_j[ti] = r_adj
                            repaired_prev = False
                            continue
                        if not bool(bad_tick[ti]):
                            # Case B: bar ti agrees with cc_raw[ti-1] (NOT itself a spike),
                            # causally confirming a persistent level shift rather than an
                            # isolated bad tick; accept cc_raw[ti] with exact catch-up
                            # return to prevent multi-day clamping cascades without ever
                            # mutating earlier bar ti-1!
                            bad_tick[ti] = False
                            prot_ret[ti] = False
                            lr_clean_j[ti] = r_adj
                            repaired_prev = False
                            continue
                        # Case C: bar ti itself jumped extreme even vs cc_raw[ti-1] on low vol.
                        prot_ret[ti] = False
                        z_adj = (r_adj - m_t) / sc_t
                        sgn = 1.0 if z_adj >= 0.0 else -1.0
                        if cfg.hampel_repair_mode == "median":
                            lr_clean_j[ti] = m_t
                        elif cfg.hampel_repair_mode == "hard_clip":
                            lr_clean_j[ti] = m_t + sgn * thresh_sig * sc_t
                        else:
                            ex = abs(z_adj) - thresh_sig
                            lr_clean_j[ti] = m_t + sgn * (thresh_sig + math.tanh(ex)) * sc_t
                    if bad_tick[ti]:
                        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                            new_c = float(cc[ti - 1]) * math.exp(
                                float(np.clip(lr_clean_j[ti], -20.0, 20.0))
                            )
                        if math.isfinite(new_c) and new_c > 0.0:
                            cc[ti] = new_c
                            hc[ti] = max(hc[ti], oc[ti], new_c)
                            lc[ti] = min(lc[ti], oc[ti], new_c)
                            lr_clean_j[ti] = _safe_log_ratio_scalar(
                                float(cc[ti]), float(cc[ti - 1])
                            )
                            repaired_prev = True
                        else:
                            # FP64 overflow/underflow prevents moving close further; keep
                            # cc[ti] intact and sync lr_clean_j[ti] to exact log-ratio.
                            lr_clean_j[ti] = _safe_log_ratio_scalar(
                                float(cc[ti]), float(cc[ti - 1])
                            )
                            repaired_prev = False
                    else:
                        repaired_prev = False

            flags[bad_tick, j] |= np.uint32(FLAG_BAD_TICK)
            flags[prot_ret, j] |= np.uint32(FLAG_EARNINGS_PRESERVED)
            log_ret_clean[:, j] = lr_clean_j

            # 3e. Strictly causal phantom-wick detector & volume-protected repair
            # Gated on has_med_tr so warm-up Doji bars (t < min_obs) are NEVER falsely scrubbed!
            min_oc_j = np.minimum(oc, cc)
            max_oc_j = np.maximum(oc, cc)
            body_j = np.abs(cc - oc)
            uw_j = np.maximum(0.0, hc - max_oc_j)
            lw_j = np.maximum(0.0, min_oc_j - lc)
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                ref_tr = np.maximum(med_tr_safe, np.minimum(cfg.eps_rel * np.abs(cc), _FP64_MAX))
                wick_cap = np.minimum(cfg.wick_tr_mult * ref_tr, _FP64_MAX)
                body_cap = np.minimum(cfg.wick_body_ratio * body_j, _FP64_MAX)
            wick_eligible = vb & has_med_tr
            uw_anom = wick_eligible & (uw_j > body_cap) & (uw_j > wick_cap)
            lw_anom = wick_eligible & (lw_j > body_cap) & (lw_j > wick_cap)
            any_wick_anom = uw_anom | lw_anom
            wick_prot = any_wick_anom & high_vol_prot
            wick_scrub_u = uw_anom & (~high_vol_prot)
            wick_scrub_l = lw_anom & (~high_vol_prot)

            flags[wick_prot, j] |= np.uint32(FLAG_EARNINGS_PRESERVED)
            flags[wick_scrub_u | wick_scrub_l, j] |= np.uint32(FLAG_PHANTOM_WICK)
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                hc_new = np.minimum(max_oc_j + wick_cap, _FP64_MAX)
                # Anchor lower-wick floor to min_oc_j (NEVER cc!) so low <= min(O,C) holds ALWAYS!
                lc_floor = 1e-12 * np.abs(min_oc_j)
                lc_new = np.minimum(min_oc_j, np.maximum(min_oc_j - wick_cap, lc_floor))
            hc = np.where(wick_scrub_u, hc_new, hc)
            lc = np.where(wick_scrub_l, lc_new, lc)

            h_rep[:, j] = hc
            l_rep[:, j] = lc
            c_rep[:, j] = cc

            # 3f. Scale-invariant dimensionless 6-channel candle geometry (exact 0-homogeneous!)
            with np.errstate(divide="ignore", over="ignore", under="ignore", invalid="ignore"):
                span = np.where(vb, np.maximum(hc - lc, floor_j), 1.0)
                min_oc_f = np.minimum(oc, cc)
                max_oc_f = np.maximum(oc, cc)
                prev_c = np.empty_like(cc)
                prev_c[0] = oc[0]
                if t_len >= 2:
                    prev_c[1:] = np.where(vb[:-1], c_rep[:-1, j], oc[1:])
                ok_sp = vb & (span > 0.0) & np.isfinite(span)
                g_body = np.where(ok_sp, (cc - oc) / span, 0.0)
                g_uw = np.where(ok_sp, (hc - max_oc_f) / span, 0.0)
                g_lw = np.where(ok_sp, (min_oc_f - lc) / span, 0.0)
                g_rng = np.where(ok_sp, (hc - lc) / span, 0.0)
                g_gap = np.where(ok_sp, (oc - prev_c) / span, 0.0)
                g_cpos = np.where(ok_sp, (cc - lc) / span, 0.0)
            geom[:, j, 0] = np.clip(np.where(np.isfinite(g_body), g_body, 0.0), -1.0, 1.0)
            geom[:, j, 1] = np.clip(np.where(np.isfinite(g_uw), g_uw, 0.0), 0.0, 1.0)
            geom[:, j, 2] = np.clip(np.where(np.isfinite(g_lw), g_lw, 0.0), 0.0, 1.0)
            geom[:, j, 3] = np.clip(np.where(np.isfinite(g_rng), g_rng, 0.0), 0.0, 1.0)
            geom[:, j, 4] = np.tanh(np.where(np.isfinite(g_gap), g_gap, 0.0))
            geom[:, j, 5] = np.clip(np.where(np.isfinite(g_cpos), g_cpos, 0.0), 0.0, 1.0)

        o_out = o_rep[:, 0] if squeeze else o_rep
        h_out = h_rep[:, 0] if squeeze else h_rep
        l_out = l_rep[:, 0] if squeeze else l_rep
        c_out = c_rep[:, 0] if squeeze else c_rep
        v_out = None if v_rep is None else (v_rep[:, 0] if squeeze else v_rep)
        g_out = geom[:, 0, :] if squeeze else geom
        fl_out = flags[:, 0] if squeeze else flags
        ohlc_stack = np.stack([o_out, h_out, l_out, c_out], axis=-1)

        return CausalOHLCVResult(
            open_fp64=o_out,
            high_fp64=h_out,
            low_fp64=l_out,
            close_fp64=c_out,
            volume_fp64=v_out,
            ohlc_fp32=safe_cast_fp64_to_fp32(ohlc_stack),
            geometry_fp64=g_out,
            geometry_fp32=safe_cast_fp64_to_fp32(g_out),
            log_returns_raw_fp64=log_ret_raw[:, 0] if squeeze else log_ret_raw,
            log_returns_clean_fp64=log_ret_clean[:, 0] if squeeze else log_ret_clean,
            tr_floor_fp64=tr_floor[:, 0] if squeeze else tr_floor,
            flags_u32=fl_out,
            stale_run_len=stale_run[:, 0] if squeeze else stale_run,
            availability=out_av[:, 0] if squeeze else out_av,
            flag_counts=_summarize_flag_counts(fl_out),
        )


def _summarize_flag_counts(flags_u32: np.ndarray) -> Mapping[str, int]:
    return MappingProxyType(
        {
            "FLAG_BAD_TICK": int(np.sum((flags_u32 & FLAG_BAD_TICK) != 0)),
            "FLAG_PHANTOM_WICK": int(np.sum((flags_u32 & FLAG_PHANTOM_WICK) != 0)),
            "FLAG_OHLC_INVERTED": int(np.sum((flags_u32 & FLAG_OHLC_INVERTED) != 0)),
            "FLAG_STALE_FLAT": int(np.sum((flags_u32 & FLAG_STALE_FLAT) != 0)),
            "FLAG_SPLIT_CLIFF": int(np.sum((flags_u32 & FLAG_SPLIT_CLIFF) != 0)),
            "FLAG_NON_FINITE": int(np.sum((flags_u32 & FLAG_NON_FINITE) != 0)),
            "FLAG_EARNINGS_PRESERVED": int(np.sum((flags_u32 & FLAG_EARNINGS_PRESERVED) != 0)),
            "FLAG_NONPOS_PRICE": int(np.sum((flags_u32 & FLAG_NONPOS_PRICE) != 0)),
            "FLAG_NEG_VOLUME": int(np.sum((flags_u32 & FLAG_NEG_VOLUME) != 0)),
        }
    )


# ---------------------------------------------------------------------------
# 4. Unified All-Sources Causal Signal Purifier & Immutable Audit Digest
# ---------------------------------------------------------------------------


def compute_staleness_decay_weights_fp64(
    as_of_ts_ns: Any,
    decision_ts_ns: Any,
    *,
    availability: Any,
    halflife_ns: int,
    stale_pit_cutoff_ns: int,
    max_staleness_ns: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal exponential staleness decay ``exp(-ln(2) * age / halflife)``.

    Uses exact 1-ns overflow-free ``uint64``-offset integer subtraction across the full signed
    ``int64`` range (including pre-1970 negative timestamps and ``ts == 0``), eliminating any
    53-bit ``float64`` 256 ns rounding truncation. Rejects unsigned inputs, ``INT64_MIN``,
    illegal tri-state codes outside ``{-1, 0, +1}``, and ``as_of_ts_ns > decision_ts_ns`` on
    active entries.
    """
    hl = _require_strict_int(halflife_ns, "halflife_ns", min_value=1)
    sp = _require_strict_int(stale_pit_cutoff_ns, "stale_pit_cutoff_ns", min_value=0)
    mx = (
        None
        if max_staleness_ns is None
        else _require_strict_int(max_staleness_ns, "max_staleness_ns", min_value=sp)
    )
    a_ts = _as_checked_int64_array(as_of_ts_ns, "as_of_ts_ns")
    d_ts = _as_checked_int64_array(decision_ts_ns, "decision_ts_ns")
    if a_ts.shape != d_ts.shape:
        raise ValueError(f"as_of_ts_ns shape {a_ts.shape} != decision_ts_ns shape {d_ts.shape}")
    av = _as_checked_tristate_i8(availability, a_ts.shape, "availability").copy()

    weights = np.zeros(a_ts.shape, dtype=np.float64)
    active = av != AVAIL_ERA_ABSENT
    if not bool(np.any(active)):
        return weights, av

    a_act = a_ts[active]
    d_act = d_ts[active]
    if bool(np.any(a_act == INT64_MIN)) or bool(np.any(d_act == INT64_MIN)):
        raise ValueError("as_of_ts_ns / decision_ts_ns contains forbidden INT64_MIN sentinel")
    if bool(np.any(a_act >= _MAX_VALID_TS_NS)) or bool(np.any(d_act >= _MAX_VALID_TS_NS)):
        raise ValueError(
            f"as_of_ts_ns / decision_ts_ns contains timestamp >= 2**62 ({_MAX_VALID_TS_NS})"
        )
    if bool(np.any(d_act < a_act)):
        raise PITViolationError(
            f"{int(np.sum(d_act < a_act))} active entry/entries have as_of_ts_ns > decision_ts_ns"
        )

    age_u64 = _exact_nonneg_diff_u64(d_act, a_act)
    age_f64 = age_u64.astype(np.float64)
    expon = -_LN2 * (age_f64 / float(hl))
    w_act = np.exp(np.maximum(expon, -700.0))

    # Exact 1-ns integer comparisons (ZERO float64 truncation!)
    av_act = av[active].copy()
    if sp <= _UINT64_MAX_PY:
        stale_hit = age_u64 > np.uint64(sp)
        av_act[stale_hit] = np.int8(AVAIL_STALE_PIT)
    if mx is not None and mx <= _UINT64_MAX_PY:
        exp_hit = age_u64 > np.uint64(mx)
        av_act[exp_hit] = np.int8(AVAIL_ERA_ABSENT)
        w_act[exp_hit] = 0.0

    weights[active] = w_act
    av[active] = av_act
    weights[av == AVAIL_ERA_ABSENT] = 0.0
    return weights, av


def _causal_snr_and_logvar_fp64(
    series: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    smooth_window: int = 5,
    min_obs: int = 10,
) -> tuple[float, float, float | None]:
    """Return ``(snr_db, scaled_var, exact_log_var_or_none)`` with shared dyadic accounting."""
    x = series.ravel()
    fin = np.isfinite(x) if valid_mask is None else (np.isfinite(x) & valid_mask.ravel())
    xv = x[fin]
    w = max(2, int(smooth_window))
    if xv.size < max(int(min_obs), w + 3):
        return 0.0, 0.0, None
    xs, sh = _dyadic_prescale_internal_1d(xv)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        total_var = float(np.var(xs, ddof=1))
    if not math.isfinite(total_var) or total_var <= 0.0:
        return 0.0, 0.0, None
    log_var = math.log(total_var) - 2.0 * float(sh) * _LN2
    kernel = np.full(w, 1.0 / float(w), dtype=np.float64)
    ma = np.convolve(xs, kernel, mode="valid")
    resid = xs[w - 1 :] - ma
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        v_sig = float(np.var(ma, ddof=1))
        v_noise = float(np.var(resid, ddof=1))
    if v_noise <= 1e-300:
        return 40.0, total_var, log_var
    if v_sig <= 1e-300:
        return -40.0, total_var, log_var
    snr_db = float(np.clip(10.0 * math.log10(v_sig / v_noise), -40.0, 40.0))
    return snr_db, total_var, log_var


def _logsumexp_list(vals: list[float]) -> float | None:
    if not vals:
        return None
    m = max(vals)
    s = math.fsum(math.exp(max(v - m, -745.0)) for v in vals)
    return m + math.log(s) if s > 0.0 else None


def _compute_scale_invariant_nrr(raw_logvars: list[float], pur_logvars: list[float]) -> float:
    l_raw = _logsumexp_list(raw_logvars)
    if l_raw is None:
        return 0.0
    l_pur = _logsumexp_list(pur_logvars)
    if l_pur is None:
        return 1.0
    diff = l_pur - l_raw
    if diff <= -700.0:
        return 1.0
    if diff >= 700.0:
        return -1.0
    val = 1.0 - math.exp(diff)
    return float(np.clip(val, -1.0, 1.0))


def compute_causal_snr_db_fp64(
    series: Any,
    *,
    valid_mask: Any | None = None,
    smooth_window: int = 5,
    min_obs: int = 10,
) -> tuple[float, float]:
    """Compute causal low-frequency SNR (dB) and dyadic-scaled variance."""
    arr = _as_fp64_reject_reduced(series, "series")
    vm = None if valid_mask is None else _as_checked_bool_mask(valid_mask, arr.shape, "valid_mask")
    sw = _require_strict_int(smooth_window, "smooth_window", min_value=2)
    mo = _require_strict_int(min_obs, "min_obs", min_value=3)
    snr_db, scaled_var, _ = _causal_snr_and_logvar_fp64(
        arr, valid_mask=vm, smooth_window=sw, min_obs=mo
    )
    return snr_db, scaled_var


@dataclass(frozen=True, slots=True)
class ModalityPITPolicy:
    """Validated point-in-time clock & staleness decay policy for one modality class."""

    min_publication_lag_ns: int
    staleness_halflife_ns: int
    stale_pit_cutoff_ns: int
    max_staleness_ns: int | None
    apply_hampel: bool = True
    hampel_n_sigma: float = 5.0
    macro_n_sigma: float = 8.0

    def __post_init__(self) -> None:
        _require_strict_int(self.min_publication_lag_ns, "min_publication_lag_ns", min_value=0)
        _require_strict_int(self.staleness_halflife_ns, "staleness_halflife_ns", min_value=1)
        sp = _require_strict_int(self.stale_pit_cutoff_ns, "stale_pit_cutoff_ns", min_value=0)
        if self.max_staleness_ns is not None:
            _require_strict_int(self.max_staleness_ns, "max_staleness_ns", min_value=sp)
        _require_strict_bool(self.apply_hampel, "apply_hampel")
        _require_finite_float(self.hampel_n_sigma, "hampel_n_sigma", strictly_positive=True)
        _require_finite_float(self.macro_n_sigma, "macro_n_sigma", strictly_positive=True)


DEFAULT_MODALITY_POLICIES: Mapping[ModalityClass, ModalityPITPolicy] = MappingProxyType(
    {
        ModalityClass.OHLCV_DAILY: ModalityPITPolicy(
            min_publication_lag_ns=0,
            staleness_halflife_ns=5 * NS_PER_DAY,
            stale_pit_cutoff_ns=5 * NS_PER_DAY,
            max_staleness_ns=30 * NS_PER_DAY,
            apply_hampel=True,
            hampel_n_sigma=5.0,
            macro_n_sigma=7.0,
        ),
        ModalityClass.INTRADAY_1M: ModalityPITPolicy(
            min_publication_lag_ns=NS_PER_MINUTE,
            staleness_halflife_ns=30 * NS_PER_MINUTE,
            stale_pit_cutoff_ns=60 * NS_PER_MINUTE,
            max_staleness_ns=24 * NS_PER_HOUR,
            apply_hampel=True,
            hampel_n_sigma=5.0,
            macro_n_sigma=7.0,
        ),
        ModalityClass.MACRO_FRED: ModalityPITPolicy(
            min_publication_lag_ns=0,
            staleness_halflife_ns=30 * NS_PER_DAY,
            stale_pit_cutoff_ns=45 * NS_PER_DAY,
            max_staleness_ns=180 * NS_PER_DAY,
            apply_hampel=True,
            hampel_n_sigma=8.0,
            macro_n_sigma=8.0,
        ),
        ModalityClass.HIGH_DENSITY_B9: ModalityPITPolicy(
            min_publication_lag_ns=0,
            staleness_halflife_ns=7 * NS_PER_DAY,
            stale_pit_cutoff_ns=14 * NS_PER_DAY,
            max_staleness_ns=60 * NS_PER_DAY,
            apply_hampel=True,
            hampel_n_sigma=6.0,
            macro_n_sigma=8.0,
        ),
        ModalityClass.FDA_OVERLAY: ModalityPITPolicy(
            min_publication_lag_ns=0,
            staleness_halflife_ns=20 * NS_PER_DAY,
            stale_pit_cutoff_ns=60 * NS_PER_DAY,
            max_staleness_ns=None,
            apply_hampel=False,
            hampel_n_sigma=8.0,
            macro_n_sigma=8.0,
        ),
        ModalityClass.NEWS_TEXT_EMB: ModalityPITPolicy(
            min_publication_lag_ns=0,
            staleness_halflife_ns=24 * NS_PER_HOUR,
            stale_pit_cutoff_ns=3 * NS_PER_DAY,
            max_staleness_ns=21 * NS_PER_DAY,
            apply_hampel=True,
            hampel_n_sigma=6.0,
            macro_n_sigma=6.0,
        ),
    }
)


def _canon_round(value: float, ndigits: int = 6) -> float:
    """Round finite float strictly normalizing ``-0.0 -> +0.0`` and rejecting ``NaN``/``Inf``."""
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError(f"Digest float must be finite, got {value!r}")
    r = round(fv, ndigits)
    return 0.0 if r == 0.0 else r


@dataclass(frozen=True, slots=True)
class PurificationAuditDigest:
    """Immutable, cryptographically hashed audit digest for one purification pass."""

    schema_version: str
    source_name: str
    modality: str
    data_mode: str
    horizon_id: str
    family_id: str | None
    enabled: bool
    shape: tuple[int, ...]
    fresh_count: int
    stale_pit_count: int
    era_absent_count: int
    pit_masked_count: int
    repaired_count: int
    protected_jump_count: int
    burnin_masked_count: int
    flag_counts: Mapping[str, int]
    raw_snr_db_by_bucket: Mapping[str, float]
    purified_snr_db_by_bucket: Mapping[str, float]
    snr_gain_db_by_bucket: Mapping[str, float]
    noise_reduction_ratio: float
    mean_purity_score: float
    ffd_orders: Mapping[str, float]
    output_payload_sha256: str
    digest_sha256: str

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source_name": self.source_name,
            "modality": self.modality,
            "data_mode": self.data_mode,
            "horizon_id": self.horizon_id,
            "family_id": self.family_id,
            "enabled": self.enabled,
            "shape": list(self.shape),
            "fresh_count": self.fresh_count,
            "stale_pit_count": self.stale_pit_count,
            "era_absent_count": self.era_absent_count,
            "pit_masked_count": self.pit_masked_count,
            "repaired_count": self.repaired_count,
            "protected_jump_count": self.protected_jump_count,
            "burnin_masked_count": self.burnin_masked_count,
            "flag_counts": dict(sorted(self.flag_counts.items())),
            "raw_snr_db_by_bucket": dict(sorted(self.raw_snr_db_by_bucket.items())),
            "purified_snr_db_by_bucket": dict(sorted(self.purified_snr_db_by_bucket.items())),
            "snr_gain_db_by_bucket": dict(sorted(self.snr_gain_db_by_bucket.items())),
            "noise_reduction_ratio": _canon_round(self.noise_reduction_ratio),
            "mean_purity_score": _canon_round(self.mean_purity_score),
            "ffd_orders": dict(sorted(self.ffd_orders.items())),
            "output_payload_sha256": self.output_payload_sha256,
        }


def _build_digest(
    *,
    source_name: str,
    modality: ModalityClass,
    data_mode: DataMode,
    horizon_id: HorizonId,
    family_id: str | None,
    enabled: bool,
    shape: tuple[int, ...],
    availability: np.ndarray,
    pit_masked_count: int,
    repaired_count: int,
    protected_jump_count: int,
    burnin_masked_count: int,
    flag_counts: Mapping[str, int],
    raw_snr_db_by_bucket: Mapping[str, float],
    purified_snr_db_by_bucket: Mapping[str, float],
    noise_reduction_ratio: float,
    mean_purity_score: float,
    ffd_orders: Mapping[str, float],
    payload_fp32: np.ndarray,
) -> PurificationAuditDigest:
    norm_payload = np.ascontiguousarray(payload_fp32, dtype="<f4")
    # Canonicalize BOTH -0.0 -> +0.0 AND arbitrary NaN bit patterns -> 0x7FC00000 quiet NaN!
    norm_payload = np.where(norm_payload == 0.0, np.float32(0.0), norm_payload).astype(
        "<f4", copy=False
    )
    norm_payload = np.where(np.isnan(norm_payload), _CANON_NAN_F32, norm_payload).astype(
        "<f4", copy=False
    )
    payload_sha = hashlib.sha256(norm_payload.tobytes()).hexdigest()

    raw_b = {str(k): _canon_round(v) for k, v in sorted(raw_snr_db_by_bucket.items())}
    pur_b = {str(k): _canon_round(v) for k, v in sorted(purified_snr_db_by_bucket.items())}
    gain_b = {
        k: _canon_round(purified_snr_db_by_bucket[k] - raw_snr_db_by_bucket[k])
        for k in sorted(raw_snr_db_by_bucket)
    }
    fc_d = {str(k): int(v) for k, v in sorted(flag_counts.items())}
    ffd_d = {str(k): _canon_round(v) for k, v in sorted(ffd_orders.items())}
    nrr_r = _canon_round(noise_reduction_ratio)
    mps_r = _canon_round(mean_purity_score)

    body = {
        "schema_version": PURIFIER_SCHEMA_VERSION,
        "source_name": source_name,
        "modality": modality.value,
        "data_mode": data_mode.name,
        "horizon_id": horizon_id.name,
        "family_id": family_id,
        "enabled": enabled,
        "shape": list(shape),
        "fresh_count": int(np.sum(availability == AVAIL_FRESH)),
        "stale_pit_count": int(np.sum(availability == AVAIL_STALE_PIT)),
        "era_absent_count": int(np.sum(availability == AVAIL_ERA_ABSENT)),
        "pit_masked_count": int(pit_masked_count),
        "repaired_count": int(repaired_count),
        "protected_jump_count": int(protected_jump_count),
        "burnin_masked_count": int(burnin_masked_count),
        "flag_counts": fc_d,
        "raw_snr_db_by_bucket": raw_b,
        "purified_snr_db_by_bucket": pur_b,
        "snr_gain_db_by_bucket": gain_b,
        "noise_reduction_ratio": nrr_r,
        "mean_purity_score": mps_r,
        "ffd_orders": ffd_d,
        "output_payload_sha256": payload_sha,
    }
    canonical_json = json.dumps(
        body, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    digest_sha = hashlib.sha256(canonical_json).hexdigest()
    return PurificationAuditDigest(
        schema_version=PURIFIER_SCHEMA_VERSION,
        source_name=source_name,
        modality=modality.value,
        data_mode=data_mode.name,
        horizon_id=horizon_id.name,
        family_id=family_id,
        enabled=enabled,
        shape=shape,
        fresh_count=body["fresh_count"],
        stale_pit_count=body["stale_pit_count"],
        era_absent_count=body["era_absent_count"],
        pit_masked_count=body["pit_masked_count"],
        repaired_count=body["repaired_count"],
        protected_jump_count=body["protected_jump_count"],
        burnin_masked_count=body["burnin_masked_count"],
        flag_counts=MappingProxyType(fc_d),
        raw_snr_db_by_bucket=MappingProxyType(raw_b),
        purified_snr_db_by_bucket=MappingProxyType(pur_b),
        snr_gain_db_by_bucket=MappingProxyType(gain_b),
        noise_reduction_ratio=nrr_r,
        mean_purity_score=mps_r,
        ffd_orders=MappingProxyType(ffd_d),
        output_payload_sha256=payload_sha,
        digest_sha256=digest_sha,
    )


@dataclass(frozen=True, slots=True)
class AllSourcesPurifierConfig:
    """Immutable unified configuration for ``AllSourcesSignalPurifier``."""

    hampel_window: int = 21
    hampel_min_obs: int = 5
    vol_protect_thresh: float = 3.0
    hampel_repair_mode: Literal["median", "soft_clip", "hard_clip"] = "median"
    apply_ffd: bool = False
    ffd_config: CausalFFDConfig = field(default_factory=CausalFFDConfig)
    ohlcv_config: CausalOHLCVConfig = field(default_factory=CausalOHLCVConfig)
    on_pit_violation: Literal["raise", "mask_absent"] = "raise"
    allow_macro_buckets: bool = True
    allow_pre_1926: bool = False
    horizon_id: HorizonId = HorizonId.H_O2O
    family_id: str | None = None
    policies: Mapping[ModalityClass, ModalityPITPolicy] = DEFAULT_MODALITY_POLICIES
    enabled: bool = True

    def __post_init__(self) -> None:
        _require_strict_int(self.hampel_window, "hampel_window", min_value=3)
        _require_strict_int(
            self.hampel_min_obs, "hampel_min_obs", min_value=2, max_value=self.hampel_window
        )
        _require_finite_float(self.vol_protect_thresh, "vol_protect_thresh", strictly_positive=True)
        if type(self.hampel_repair_mode) is not str or self.hampel_repair_mode not in (
            "median",
            "soft_clip",
            "hard_clip",
        ):
            raise ValueError(f"Unsupported hampel_repair_mode {self.hampel_repair_mode!r}")
        _require_strict_bool(self.apply_ffd, "apply_ffd")
        if not isinstance(self.ffd_config, CausalFFDConfig):
            raise TypeError("ffd_config must be CausalFFDConfig")
        if not isinstance(self.ohlcv_config, CausalOHLCVConfig):
            raise TypeError("ohlcv_config must be CausalOHLCVConfig")
        if type(self.on_pit_violation) is not str or self.on_pit_violation not in (
            "raise",
            "mask_absent",
        ):
            raise ValueError(f"Unsupported on_pit_violation {self.on_pit_violation!r}")
        _require_strict_bool(self.allow_macro_buckets, "allow_macro_buckets")
        _require_strict_bool(self.allow_pre_1926, "allow_pre_1926")
        if type(self.horizon_id) is not HorizonId:
            raise TypeError(f"horizon_id must be HorizonId, got {type(self.horizon_id).__name__}")
        if self.family_id is not None:
            assert_canonical_family_id(self.family_id)
        if not isinstance(self.policies, Mapping):
            raise TypeError(f"policies must be a Mapping, got {type(self.policies).__name__}")
        snap: dict[ModalityClass, ModalityPITPolicy] = {}
        for k, v in self.policies.items():
            if type(k) is not ModalityClass:
                raise TypeError(f"policies key must be ModalityClass, got {type(k).__name__}")
            if not isinstance(v, ModalityPITPolicy):
                raise TypeError(
                    f"policies[{k!r}] must be ModalityPITPolicy, got {type(v).__name__}"
                )
            snap[k] = v
        object.__setattr__(self, "policies", MappingProxyType(snap))
        _require_strict_bool(self.enabled, "enabled")


@dataclass(frozen=True, slots=True)
class AllSourcesPurifierOutput:
    """Unified output across all 6 V15 data-source modality classes."""

    modality: ModalityClass
    values_fp64: np.ndarray
    values_fp32: np.ndarray
    availability: np.ndarray  # int8 tri-state: FRESH=+1, STALE_PIT=0, ERA_ABSENT=-1
    staleness_weight_fp64: np.ndarray
    staleness_weight_fp32: np.ndarray
    purity_score_fp32: np.ndarray  # in [0.0, 1.0], exact 0.0 on ERA_ABSENT
    repaired_mask: np.ndarray
    protected_jump_mask: np.ndarray
    ohlcv_result: CausalOHLCVResult | None
    ffd_result: CausalFFDResult | None
    digest: PurificationAuditDigest


class AllSourcesSignalPurifier:
    """Unified all-sources strictly causal purifier across all 6 V15 modality classes.

    Enforces:
    - Mode A (``< 2024-01-01T00:00:00Z``) fail-closed seal on observation, ``as_of``, and
      decision clocks.
    - Exact 1-ns overflow-safe point-in-time ordering ``obs_ts_ns <= as_of_ts_ns <= decision_ts_ns``
      plus ``as_of_ts_ns - obs_ts_ns >= min_publication_lag_ns``.
    - No silent full-sample FFD auto-fit lookahead and zero Mode B FFD fitting.
    - Hard ``FM-8`` cross-market isolation (``0.000e+00`` cross-bucket bleed).
    - ``0.000e+00`` future-mutation drift and ``enabled=False => 0.000e+00`` identity.
    """

    def __init__(self, config: AllSourcesPurifierConfig | None = None) -> None:
        self.config: AllSourcesPurifierConfig = (
            config if config is not None else AllSourcesPurifierConfig()
        )
        self.ohlcv_sanitizer = CausalOHLCVSanitizer(self.config.ohlcv_config)
        self.ffd = CausalPerAssetFFD(self.config.ffd_config)

    def _validate_pit_clocks(
        self,
        *,
        t_len: int,
        obs_ts_ns: Sequence[int] | np.ndarray,
        as_of_ts_ns: Sequence[int] | np.ndarray | None,
        decision_ts_ns: Sequence[int] | np.ndarray | None,
        policy: ModalityPITPolicy,
        data_mode: DataMode,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cfg = self.config
        obs = validate_pit_timestamps_ns(
            obs_ts_ns,
            name="obs_ts_ns",
            data_mode=data_mode,
            require_monotonic=True,
            allow_pre_1926=cfg.allow_pre_1926,
            expected_shape=(t_len,),
        )
        as_of = (
            obs.copy()
            if as_of_ts_ns is None
            else validate_pit_timestamps_ns(
                as_of_ts_ns,
                name="as_of_ts_ns",
                data_mode=data_mode,
                require_monotonic=False,
                allow_pre_1926=cfg.allow_pre_1926,
                expected_shape=(t_len,),
            )
        )
        dec = (
            as_of.copy()
            if decision_ts_ns is None
            else validate_pit_timestamps_ns(
                decision_ts_ns,
                name="decision_ts_ns",
                data_mode=data_mode,
                require_monotonic=True,
                allow_pre_1926=cfg.allow_pre_1926,
                expected_shape=(t_len,),
            )
        )
        if t_len == 0:
            return obs, as_of, dec, np.zeros(0, dtype=bool)
        if bool(np.any(as_of < obs)):
            bad = int(np.sum(as_of < obs))
            raise PITViolationError(
                f"{bad} row(s) violate obs_ts_ns <= as_of_ts_ns (publication precedes observation)"
            )
        if policy.min_publication_lag_ns > 0:
            lag_u64 = _exact_nonneg_diff_u64(as_of, obs)
            bad_lag = (
                np.ones(t_len, dtype=bool)
                if policy.min_publication_lag_ns > _UINT64_MAX_PY
                else (lag_u64 < np.uint64(policy.min_publication_lag_ns))
            )
            if bool(np.any(bad_lag)) and cfg.on_pit_violation == "raise":
                raise PITViolationError(
                    f"{int(np.sum(bad_lag))} row(s) violate min_publication_lag_ns="
                    f"{policy.min_publication_lag_ns}"
                )
        else:
            bad_lag = np.zeros(t_len, dtype=bool)

        future_pub = as_of > dec
        pit_bad = future_pub | bad_lag
        if bool(np.any(future_pub)) and cfg.on_pit_violation == "raise":
            raise PITViolationError(
                f"PIT lookahead blocked: {int(np.sum(future_pub))} row(s) have "
                "as_of_ts_ns > decision_ts_ns"
            )
        return obs, as_of, dec, pit_bad

    def _fit_ffd_strictly_causal(
        self,
        work: np.ndarray,
        obs: np.ndarray,
        buckets: np.ndarray,
        *,
        asset_ids: Sequence[int | str] | None,
        availability: np.ndarray,
        data_mode: DataMode,
        fit_ffd_prefix_end_ts_ns: int | None,
    ) -> None:
        if data_mode != DataMode.MODE_A_PRE2024:
            raise SealViolationError(
                "Cannot auto-fit CausalPerAssetFFD in MODE_B_LIVE_T0; "
                "pre-fit self.ffd.fit(...) strictly inside MODE_A_PRE2024."
            )
        if fit_ffd_prefix_end_ts_ns is None:
            raise RuntimeError(
                "CausalPerAssetFFD is not fitted: pre-fit self.ffd.fit(...) on a strictly "
                "causal Mode A prefix or pass explicit fit_ffd_prefix_end_ts_ns "
                "(< SEAL_CUTOFF_TS_NS) to prevent full-sample lookahead."
            )
        pe = _require_strict_int(fit_ffd_prefix_end_ts_ns, "fit_ffd_prefix_end_ts_ns")
        if pe == INT64_MIN:
            raise ValueError("fit_ffd_prefix_end_ts_ns cannot be INT64_MIN")
        if pe > SEAL_CUTOFF_TS_NS:
            raise SealViolationError(
                f"fit_ffd_prefix_end_ts_ns={pe} exceeds Mode A SEAL_CUTOFF_TS_NS "
                f"({SEAL_CUTOFF_TS_NS})"
            )
        p_idx = int(np.searchsorted(obs, pe, side="left"))
        self.ffd.fit(
            work[:p_idx],
            obs[:p_idx],
            buckets,
            asset_ids=asset_ids,
            availability=availability[:p_idx],
            train_end_ts_ns=pe,
            data_mode=DataMode.MODE_A_PRE2024,
            allow_pre_1926=self.config.allow_pre_1926,
        )

    def purify_series(
        self,
        values: np.ndarray | Tensor,
        *,
        modality: ModalityClass | str,
        obs_ts_ns: Sequence[int] | np.ndarray,
        fm8_bucket_ids: Sequence[int] | np.ndarray,
        as_of_ts_ns: Sequence[int] | np.ndarray | None = None,
        decision_ts_ns: Sequence[int] | np.ndarray | None = None,
        volume: np.ndarray | Tensor | None = None,
        event_mask: np.ndarray | None = None,
        availability: np.ndarray | None = None,
        asset_ids: Sequence[int | str] | None = None,
        source_name: str = "unnamed_source",
        data_mode: DataMode | str | int = DataMode.MODE_A_PRE2024,
        fit_ffd_prefix_end_ts_ns: int | None = None,
        apply_ffd: bool | None = None,
    ) -> AllSourcesPurifierOutput:
        """Purify 1D ``[T]`` or 2D ``[T, N]`` modality series strictly causally inside ``FM-8``."""
        cfg = self.config
        mod = _coerce_modality(modality)
        dm = _coerce_data_mode(data_mode)
        policy = cfg.policies.get(mod, DEFAULT_MODALITY_POLICIES[mod])

        arr = _as_fp64_reject_reduced(values, "values")
        if arr.ndim not in (1, 2):
            raise ValueError(f"values must be 1D [T] or 2D [T, N], got shape {arr.shape}")
        squeeze = arr.ndim == 1
        x2d = arr[:, None] if squeeze else arr.copy()
        t_len, n_cols = x2d.shape

        obs, as_of, dec, pit_bad = self._validate_pit_clocks(
            t_len=t_len,
            obs_ts_ns=obs_ts_ns,
            as_of_ts_ns=as_of_ts_ns,
            decision_ts_ns=decision_ts_ns,
            policy=policy,
            data_mode=dm,
        )
        buckets = validate_fm8_buckets(
            fm8_bucket_ids,
            n_cols,
            allow_macro_buckets=cfg.allow_macro_buckets,
        )
        _validate_unique_asset_ids(asset_ids, n_cols)

        # Validate volume & event_mask BEFORE enabled=False & BEFORE apply_hampel branch!
        v_arg: np.ndarray | None = None
        if volume is not None:
            v_tmp = _as_fp64_reject_reduced(volume, "volume")
            if v_tmp.shape != arr.shape:
                raise ValueError(f"volume shape {v_tmp.shape} != values shape {arr.shape}")
            v_arg = v_tmp[:, None] if squeeze else v_tmp

        ev_arg: np.ndarray | None = None
        if event_mask is not None:
            ev_tmp = _as_checked_bool_mask(event_mask, arr.shape, "event_mask")
            ev_arg = ev_tmp[:, None] if squeeze else ev_tmp

        if availability is not None:
            av_raw = _as_checked_tristate_i8(availability, arr.shape, "availability")
            av2d = (av_raw[:, None] if squeeze else av_raw).copy()
        else:
            av2d = np.where(np.isfinite(x2d), AVAIL_FRESH, AVAIL_ERA_ABSENT).astype(np.int8)

        if not cfg.enabled:
            out_fp64 = arr.copy()
            out_fp32 = safe_cast_fp64_to_fp32(out_fp64)
            av_out = (av2d[:, 0] if squeeze else av2d).copy()
            ones_w = np.where(av_out != AVAIL_ERA_ABSENT, 1.0, 0.0)
            zeros_b = np.zeros_like(arr, dtype=bool)
            digest = _build_digest(
                source_name=source_name,
                modality=mod,
                data_mode=dm,
                horizon_id=cfg.horizon_id,
                family_id=cfg.family_id,
                enabled=False,
                shape=arr.shape,
                availability=av_out,
                pit_masked_count=0,
                repaired_count=0,
                protected_jump_count=0,
                burnin_masked_count=0,
                flag_counts=_summarize_flag_counts(np.zeros(0, dtype=np.uint32)),
                raw_snr_db_by_bucket={},
                purified_snr_db_by_bucket={},
                noise_reduction_ratio=0.0,
                mean_purity_score=float(np.mean(ones_w)) if ones_w.size else 0.0,
                ffd_orders={},
                payload_fp32=out_fp32,
            )
            return AllSourcesPurifierOutput(
                modality=mod,
                values_fp64=out_fp64,
                values_fp32=out_fp32,
                availability=av_out,
                staleness_weight_fp64=ones_w,
                staleness_weight_fp32=safe_cast_fp64_to_fp32(ones_w),
                purity_score_fp32=safe_cast_fp64_to_fp32(ones_w),
                repaired_mask=zeros_b,
                protected_jump_mask=zeros_b.copy(),
                ohlcv_result=None,
                ffd_result=None,
                digest=digest,
            )

        non_fin = ~np.isfinite(x2d)
        av2d[non_fin] = np.int8(AVAIL_ERA_ABSENT)
        pit_masked = 0
        if bool(np.any(pit_bad)):
            pit_masked = int(np.sum(pit_bad)) * n_cols
            av2d[pit_bad, :] = np.int8(AVAIL_ERA_ABSENT)
        work = np.where(av2d != AVAIL_ERA_ABSENT, x2d, np.nan)

        raw_snr_b: dict[str, float] = {}
        raw_logvars: list[float] = []
        for b_id in sorted({int(v) for v in np.unique(buckets).tolist()}):
            cols = np.flatnonzero(buckets == b_id)
            snrs_c = []
            for ci in cols.tolist():
                s_db, _, lv = _causal_snr_and_logvar_fp64(
                    work[:, ci], valid_mask=av2d[:, ci] != AVAIL_ERA_ABSENT
                )
                snrs_c.append(s_db)
                if lv is not None:
                    raw_logvars.append(lv)
            raw_snr_b[str(b_id)] = float(np.mean(snrs_c)) if snrs_c else 0.0

        rep2d = np.zeros((t_len, n_cols), dtype=bool)
        prot2d = np.zeros((t_len, n_cols), dtype=bool)
        if policy.apply_hampel:
            hampel = VolumeProtectedCausalHampel(
                CausalHampelConfig(
                    window=cfg.hampel_window,
                    min_obs=cfg.hampel_min_obs,
                    n_sigma=policy.hampel_n_sigma,
                    macro_n_sigma=policy.macro_n_sigma,
                    vol_protect_thresh=cfg.vol_protect_thresh,
                    repair_mode=cfg.hampel_repair_mode,
                    flat_window_policy="skip",
                    allow_macro_buckets=cfg.allow_macro_buckets,
                    enabled=True,
                )
            )
            h_out = hampel.filter(work, volume=v_arg, event_mask=ev_arg, availability=av2d)
            work = h_out.filtered_fp64
            rep2d = h_out.repaired_mask
            prot2d = h_out.protected_jump_mask

        # Apply staleness decay / expiration BEFORE optional FFD so expired rows are masked
        as_of_2d = np.broadcast_to(as_of[:, None], (t_len, n_cols))
        dec_2d = np.broadcast_to(dec[:, None], (t_len, n_cols))
        stale_w, av2d = compute_staleness_decay_weights_fp64(
            as_of_2d,
            dec_2d,
            availability=av2d,
            halflife_ns=policy.staleness_halflife_ns,
            stale_pit_cutoff_ns=policy.stale_pit_cutoff_ns,
            max_staleness_ns=policy.max_staleness_ns,
        )

        use_ffd = (
            cfg.apply_ffd if apply_ffd is None else _require_strict_bool(apply_ffd, "apply_ffd")
        )
        ffd_res: CausalFFDResult | None = None
        burnin_cnt = 0
        ffd_orders_str: dict[str, float] = {}
        if use_ffd:
            if not self.ffd.is_fitted:
                self._fit_ffd_strictly_causal(
                    work,
                    obs,
                    buckets,
                    asset_ids=asset_ids,
                    availability=av2d,
                    data_mode=dm,
                    fit_ffd_prefix_end_ts_ns=fit_ffd_prefix_end_ts_ns,
                )
            ffd_res = self.ffd.transform(
                work,
                buckets,
                asset_ids=asset_ids,
                availability=av2d,
                data_mode=dm,
                allow_pre_1926=cfg.allow_pre_1926,
            )
            work = ffd_res.values_fp64
            av2d = ffd_res.availability.copy()
            stale_w = np.where(av2d == AVAIL_ERA_ABSENT, 0.0, stale_w)
            burnin_cnt = ffd_res.burnin_masked_count
            ffd_orders_str = {str(k): float(v) for k, v in ffd_res.ffd_orders_used.items()}

        work = np.where((av2d != AVAIL_ERA_ABSENT) & np.isfinite(work), work, 0.0)

        pur_snr_b: dict[str, float] = {}
        pur_logvars: list[float] = []
        for b_id in sorted({int(v) for v in np.unique(buckets).tolist()}):
            cols = np.flatnonzero(buckets == b_id)
            snrs_c = []
            for ci in cols.tolist():
                s_db, _, lv = _causal_snr_and_logvar_fp64(
                    work[:, ci], valid_mask=av2d[:, ci] != AVAIL_ERA_ABSENT
                )
                snrs_c.append(s_db)
                if lv is not None:
                    pur_logvars.append(lv)
            pur_snr_b[str(b_id)] = float(np.mean(snrs_c)) if snrs_c else 0.0

        purity_f64 = np.where(
            av2d == AVAIL_ERA_ABSENT,
            0.0,
            stale_w * np.where(rep2d, 0.5, 1.0),
        )
        purity_f64 = np.clip(purity_f64, 0.0, 1.0)
        noise_red = _compute_scale_invariant_nrr(raw_logvars, pur_logvars)

        out_f64 = work[:, 0] if squeeze else work
        out_f32 = safe_cast_fp64_to_fp32(out_f64)
        out_av = av2d[:, 0] if squeeze else av2d
        out_sw = stale_w[:, 0] if squeeze else stale_w
        out_pu = safe_cast_fp64_to_fp32(purity_f64[:, 0] if squeeze else purity_f64)
        out_rep = rep2d[:, 0] if squeeze else rep2d
        out_prot = prot2d[:, 0] if squeeze else prot2d

        fc = dict(_summarize_flag_counts(np.zeros(0, dtype=np.uint32)))
        fc["FLAG_BAD_TICK"] = int(np.sum(rep2d))
        fc["FLAG_EARNINGS_PRESERVED"] = int(np.sum(prot2d))
        fc["FLAG_NON_FINITE"] = int(np.sum(non_fin))

        digest = _build_digest(
            source_name=source_name,
            modality=mod,
            data_mode=dm,
            horizon_id=cfg.horizon_id,
            family_id=cfg.family_id,
            enabled=True,
            shape=arr.shape,
            availability=out_av,
            pit_masked_count=pit_masked,
            repaired_count=int(np.sum(rep2d)),
            protected_jump_count=int(np.sum(prot2d)),
            burnin_masked_count=burnin_cnt,
            flag_counts=fc,
            raw_snr_db_by_bucket=raw_snr_b,
            purified_snr_db_by_bucket=pur_snr_b,
            noise_reduction_ratio=noise_red,
            mean_purity_score=float(np.mean(out_pu)) if out_pu.size else 0.0,
            ffd_orders=ffd_orders_str,
            payload_fp32=out_f32,
        )
        return AllSourcesPurifierOutput(
            modality=mod,
            values_fp64=out_f64,
            values_fp32=out_f32,
            availability=out_av,
            staleness_weight_fp64=out_sw,
            staleness_weight_fp32=safe_cast_fp64_to_fp32(out_sw),
            purity_score_fp32=out_pu,
            repaired_mask=out_rep,
            protected_jump_mask=out_prot,
            ohlcv_result=None,
            ffd_result=ffd_res,
            digest=digest,
        )

    def purify_ohlcv(
        self,
        open_: np.ndarray | Tensor,
        high: np.ndarray | Tensor,
        low: np.ndarray | Tensor,
        close: np.ndarray | Tensor,
        *,
        obs_ts_ns: Sequence[int] | np.ndarray,
        fm8_bucket_ids: Sequence[int] | np.ndarray,
        modality: ModalityClass | str = ModalityClass.OHLCV_DAILY,
        as_of_ts_ns: Sequence[int] | np.ndarray | None = None,
        decision_ts_ns: Sequence[int] | np.ndarray | None = None,
        volume: np.ndarray | Tensor | None = None,
        event_mask: np.ndarray | None = None,
        availability: np.ndarray | None = None,
        asset_ids: Sequence[int | str] | None = None,
        source_name: str = "ohlcv_source",
        data_mode: DataMode | str | int = DataMode.MODE_A_PRE2024,
        apply_ffd: bool | None = None,
        fit_ffd_prefix_end_ts_ns: int | None = None,
    ) -> AllSourcesPurifierOutput:
        """Full OHLCV causal purification (sanitizer + PIT expiry zeroing + optional FFD)."""
        cfg = self.config
        mod = _coerce_modality(modality)
        if mod not in (ModalityClass.OHLCV_DAILY, ModalityClass.INTRADAY_1M):
            raise ValueError(
                f"purify_ohlcv requires ohlcv_daily or intraday_1m modality, got {mod.value!r}"
            )
        dm = _coerce_data_mode(data_mode)
        policy = cfg.policies.get(mod, DEFAULT_MODALITY_POLICIES[mod])

        o_arr = _as_fp64_reject_reduced(open_, "open_")
        h_arr = _as_fp64_reject_reduced(high, "high")
        l_arr = _as_fp64_reject_reduced(low, "low")
        c_arr = _as_fp64_reject_reduced(close, "close")
        if c_arr.ndim not in (1, 2):
            raise ValueError(f"OHLC arrays must be 1D [T] or 2D [T, N], got shape {c_arr.shape}")
        if not (o_arr.shape == h_arr.shape == l_arr.shape == c_arr.shape):
            raise ValueError(
                f"OHLC shape mismatch: O={o_arr.shape}, H={h_arr.shape}, "
                f"L={l_arr.shape}, C={c_arr.shape}"
            )
        squeeze = c_arr.ndim == 1
        t_len = int(c_arr.shape[0])
        n_assets = 1 if squeeze else int(c_arr.shape[1])

        obs, as_of, dec, pit_bad = self._validate_pit_clocks(
            t_len=t_len,
            obs_ts_ns=obs_ts_ns,
            as_of_ts_ns=as_of_ts_ns,
            decision_ts_ns=decision_ts_ns,
            policy=policy,
            data_mode=dm,
        )
        buckets = validate_fm8_buckets(
            fm8_bucket_ids,
            n_assets,
            allow_macro_buckets=cfg.allow_macro_buckets,
        )
        _validate_unique_asset_ids(asset_ids, n_assets)

        v_chk: np.ndarray | None = None
        if volume is not None:
            v_chk = _as_fp64_reject_reduced(volume, "volume")
            if v_chk.shape != c_arr.shape:
                raise ValueError(f"volume shape {v_chk.shape} != OHLC shape {c_arr.shape}")

        ev_chk: np.ndarray | None = None
        if event_mask is not None:
            ev_chk = _as_checked_bool_mask(event_mask, c_arr.shape, "event_mask")

        av_in = (
            _as_checked_tristate_i8(availability, c_arr.shape, "availability").copy()
            if availability is not None
            else (
                np.where(np.isfinite(c_arr), AVAIL_FRESH, AVAIL_ERA_ABSENT).astype(np.int8)
                if not cfg.enabled
                else np.full(c_arr.shape, AVAIL_FRESH, dtype=np.int8)
            )
        )

        if not cfg.enabled:
            stack = np.stack([o_arr, h_arr, l_arr, c_arr], axis=-1)
            ones_w = np.where(av_in != AVAIL_ERA_ABSENT, 1.0, 0.0)
            zeros_b = np.zeros_like(c_arr, dtype=bool)
            out_f32 = safe_cast_fp64_to_fp32(stack)
            digest = _build_digest(
                source_name=source_name,
                modality=mod,
                data_mode=dm,
                horizon_id=cfg.horizon_id,
                family_id=cfg.family_id,
                enabled=False,
                shape=stack.shape,
                availability=av_in,
                pit_masked_count=0,
                repaired_count=0,
                protected_jump_count=0,
                burnin_masked_count=0,
                flag_counts=_summarize_flag_counts(np.zeros(0, dtype=np.uint32)),
                raw_snr_db_by_bucket={},
                purified_snr_db_by_bucket={},
                noise_reduction_ratio=0.0,
                mean_purity_score=float(np.mean(ones_w)) if ones_w.size else 0.0,
                ffd_orders={},
                payload_fp32=out_f32,
            )
            return AllSourcesPurifierOutput(
                modality=mod,
                values_fp64=stack,
                values_fp32=out_f32,
                availability=av_in,
                staleness_weight_fp64=ones_w,
                staleness_weight_fp32=safe_cast_fp64_to_fp32(ones_w),
                purity_score_fp32=safe_cast_fp64_to_fp32(ones_w),
                repaired_mask=zeros_b,
                protected_jump_mask=zeros_b.copy(),
                ohlcv_result=None,
                ffd_result=None,
                digest=digest,
            )

        pit_masked = 0
        if bool(np.any(pit_bad)):
            pit_masked = int(np.sum(pit_bad)) * n_assets
            if squeeze:
                av_in[pit_bad] = np.int8(AVAIL_ERA_ABSENT)
            else:
                av_in[pit_bad, :] = np.int8(AVAIL_ERA_ABSENT)

        san = self.ohlcv_sanitizer.sanitize(
            o_arr,
            h_arr,
            l_arr,
            c_arr,
            volume=v_chk,
            event_mask=ev_chk,
            input_availability=av_in,
            timestamps_ns=obs,
            fm8_bucket_ids=buckets,
            data_mode=dm,
            allow_pre_1926=cfg.allow_pre_1926,
        )

        # Apply causal staleness decay & expiration BEFORE optional FFD and payload assembly!
        av2d = san.availability[:, None] if squeeze else san.availability.copy()
        as_of_2d = np.broadcast_to(as_of[:, None], (t_len, n_assets))
        dec_2d = np.broadcast_to(dec[:, None], (t_len, n_assets))
        sw2d, av2d = compute_staleness_decay_weights_fp64(
            as_of_2d,
            dec_2d,
            availability=av2d,
            halflife_ns=policy.staleness_halflife_ns,
            stale_pit_cutoff_ns=policy.stale_pit_cutoff_ns,
            max_staleness_ns=policy.max_staleness_ns,
        )
        out_av = av2d[:, 0] if squeeze else av2d
        out_sw = sw2d[:, 0] if squeeze else sw2d

        use_ffd = (
            cfg.apply_ffd if apply_ffd is None else _require_strict_bool(apply_ffd, "apply_ffd")
        )
        ffd_res: CausalFFDResult | None = None
        burnin_cnt = 0
        ffd_orders_str: dict[str, float] = {}
        if use_ffd:
            c_ok = (out_av != AVAIL_ERA_ABSENT) & (san.close_fp64 > 0.0)
            log_c = np.where(c_ok, np.log(np.where(c_ok, san.close_fp64, 1.0)), np.nan)
            av_ffd = np.where(
                (san.flags_u32 & FLAG_SPLIT_CLIFF) != 0,
                np.int8(AVAIL_ERA_ABSENT),
                out_av,
            ).astype(np.int8)
            if not self.ffd.is_fitted:
                self._fit_ffd_strictly_causal(
                    log_c,
                    obs,
                    buckets,
                    asset_ids=asset_ids,
                    availability=av_ffd,
                    data_mode=dm,
                    fit_ffd_prefix_end_ts_ns=fit_ffd_prefix_end_ts_ns,
                )
            ffd_res = self.ffd.transform(
                log_c,
                buckets,
                asset_ids=asset_ids,
                availability=av_ffd,
                data_mode=dm,
                allow_pre_1926=cfg.allow_pre_1926,
            )
            burnin_cnt = ffd_res.burnin_masked_count
            ffd_orders_str = {str(k): float(v) for k, v in ffd_res.ffd_orders_used.items()}

        # Per-bucket causal SNR & scale-invariant log-variance NRR
        lr_raw2 = san.log_returns_raw_fp64[:, None] if squeeze else san.log_returns_raw_fp64
        lr_cln2 = san.log_returns_clean_fp64[:, None] if squeeze else san.log_returns_clean_fp64
        raw_snr_b: dict[str, float] = {}
        pur_snr_b: dict[str, float] = {}
        raw_lvs: list[float] = []
        pur_lvs: list[float] = []
        for b_id in sorted({int(v) for v in np.unique(buckets).tolist()}):
            cols = np.flatnonzero(buckets == b_id)
            rs, ps = [], []
            for ci in cols.tolist():
                vm = av2d[:, ci] != AVAIL_ERA_ABSENT
                r_db, _, r_lv = _causal_snr_and_logvar_fp64(lr_raw2[:, ci], valid_mask=vm)
                p_db, _, p_lv = _causal_snr_and_logvar_fp64(lr_cln2[:, ci], valid_mask=vm)
                rs.append(r_db)
                ps.append(p_db)
                if r_lv is not None:
                    raw_lvs.append(r_lv)
                if p_lv is not None:
                    pur_lvs.append(p_lv)
            raw_snr_b[str(b_id)] = float(np.mean(rs)) if rs else 0.0
            pur_snr_b[str(b_id)] = float(np.mean(ps)) if ps else 0.0

        rep_mask = (san.flags_u32 & (FLAG_BAD_TICK | FLAG_PHANTOM_WICK | FLAG_OHLC_INVERTED)) != 0
        prot_mask = (san.flags_u32 & FLAG_EARNINGS_PRESERVED) != 0
        split_mask = (san.flags_u32 & FLAG_SPLIT_CLIFF) != 0
        stale_mask = (san.flags_u32 & FLAG_STALE_FLAT) != 0

        penalty = np.where(
            split_mask,
            0.25,
            np.where(rep_mask, 0.5, np.where(stale_mask, 0.5, 1.0)),
        )
        purity_f64 = np.where(out_av == AVAIL_ERA_ABSENT, 0.0, out_sw * penalty)
        purity_f32 = safe_cast_fp64_to_fp32(np.clip(purity_f64, 0.0, 1.0))

        # Zero expired / ERA_ABSENT (-1) OHLC payloads consistently across output & ohlcv_result!
        active_bar = out_av != AVAIL_ERA_ABSENT
        active_oh = active_bar[..., None]
        ohlc_raw_stack = np.stack(
            [san.open_fp64, san.high_fp64, san.low_fp64, san.close_fp64], axis=-1
        )
        ohlc_f64 = np.where(active_oh & np.isfinite(ohlc_raw_stack), ohlc_raw_stack, 0.0)
        ohlc_f32 = safe_cast_fp64_to_fp32(ohlc_f64)
        san_out = san
        if not np.array_equal(out_av, san.availability):
            geom_f64 = np.where(active_oh & np.isfinite(san.geometry_fp64), san.geometry_fp64, 0.0)
            vol_out = (
                None
                if san.volume_fp64 is None
                else np.where(active_bar & np.isfinite(san.volume_fp64), san.volume_fp64, 0.0)
            )
            san_out = CausalOHLCVResult(
                open_fp64=ohlc_f64[..., 0].copy(),
                high_fp64=ohlc_f64[..., 1].copy(),
                low_fp64=ohlc_f64[..., 2].copy(),
                close_fp64=ohlc_f64[..., 3].copy(),
                volume_fp64=vol_out,
                ohlc_fp32=ohlc_f32,
                geometry_fp64=geom_f64,
                geometry_fp32=safe_cast_fp64_to_fp32(geom_f64),
                log_returns_raw_fp64=san.log_returns_raw_fp64,
                log_returns_clean_fp64=np.where(active_bar, san.log_returns_clean_fp64, 0.0),
                tr_floor_fp64=san.tr_floor_fp64,
                flags_u32=san.flags_u32,
                stale_run_len=san.stale_run_len,
                availability=out_av,
                flag_counts=san.flag_counts,
            )
        noise_red = _compute_scale_invariant_nrr(raw_lvs, pur_lvs)

        digest = _build_digest(
            source_name=source_name,
            modality=mod,
            data_mode=dm,
            horizon_id=cfg.horizon_id,
            family_id=cfg.family_id,
            enabled=True,
            shape=ohlc_f64.shape,
            availability=out_av,
            pit_masked_count=pit_masked,
            repaired_count=int(np.sum(rep_mask)),
            protected_jump_count=int(np.sum(prot_mask)),
            burnin_masked_count=burnin_cnt,
            flag_counts=san_out.flag_counts,
            raw_snr_db_by_bucket=raw_snr_b,
            purified_snr_db_by_bucket=pur_snr_b,
            noise_reduction_ratio=noise_red,
            mean_purity_score=float(np.mean(purity_f32)) if purity_f32.size else 0.0,
            ffd_orders=ffd_orders_str,
            payload_fp32=ohlc_f32,
        )
        return AllSourcesPurifierOutput(
            modality=mod,
            values_fp64=ohlc_f64,
            values_fp32=ohlc_f32,
            availability=out_av,
            staleness_weight_fp64=out_sw,
            staleness_weight_fp32=safe_cast_fp64_to_fp32(out_sw),
            purity_score_fp32=purity_f32,
            repaired_mask=rep_mask,
            protected_jump_mask=prot_mask,
            ohlcv_result=san_out,
            ffd_result=ffd_res,
            digest=digest,
        )


# ---------------------------------------------------------------------------
# 5. Pure IEEE FP32 Differentiable Bridge for F1..F5 (#1934 Fwd + Bwd Guard)
# ---------------------------------------------------------------------------


def _assert_module_params_fp32(module: nn.Module) -> None:
    for p_name, param in module.named_parameters():
        if param.is_complex() or param.dtype != torch.float32:
            raise TypeError(
                f"Parameter {p_name!r} violates V15 #1934 pure IEEE FP32 policy: got {param.dtype}"
            )
    for b_name, buf in module.named_buffers():
        if buf.is_complex():
            raise TypeError(
                f"Buffer {b_name!r} violates V15 #1934 pure IEEE FP32/FP64 policy: "
                f"complex dtype {buf.dtype} is forbidden"
            )
        if buf.is_floating_point() and buf.dtype not in (torch.float32, torch.float64):
            raise TypeError(
                f"Buffer {b_name!r} violates V15 #1934 pure IEEE FP32/FP64 policy: got {buf.dtype}"
            )


class _StrictFP32BackwardGuard(torch.autograd.Function):
    """Fail-closed #1934 precision guard executing inside ``.backward()``."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, module_ref: nn.Module | None) -> Tensor:
        if not isinstance(x, Tensor):
            raise TypeError(
                "Output violates V15 #1934 pure IEEE FP32 policy: "
                f"expected torch.Tensor, got {type(x).__name__}"
            )
        assert_strict_ieee_fp32_runtime(x.device)
        if x.is_complex() or x.dtype != torch.float32:
            raise TypeError(f"Output violates V15 #1934 pure IEEE FP32 policy: got {x.dtype}")
        ctx.module_ref = module_ref
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor, None]:
        if not isinstance(grad_output, Tensor):
            raise TypeError(
                "grad_output violates V15 #1934 pure IEEE FP32 policy: "
                f"expected torch.Tensor, got {type(grad_output).__name__}"
            )
        assert_strict_ieee_fp32_runtime(grad_output.device)
        if grad_output.is_complex() or grad_output.dtype != torch.float32:
            raise TypeError(
                f"grad_output violates V15 #1934 pure IEEE FP32 policy: got {grad_output.dtype}"
            )
        mod = getattr(ctx, "module_ref", None)
        if mod is not None:
            _assert_module_params_fp32(mod)
        return grad_output, None


class CausalSignalPurifierBridgeFP32(nn.Module):
    """Opt-in pure IEEE ``FP32`` Single-Zero (``W_out = 0``) residual bridge into ``F1..F5``.

    - Zero cross-sample ``BatchNorm`` and strict ``torch.where`` forward + backward lane
      masking -> literal ``0.000e+00`` ``FM-8`` cross-market bleed (including when
      ``grad_output[absent] = NaN`` or active ``purity_score == 0`` with ``signal = NaN``!).
    - ``enabled=False => 0.000e+00`` exact identity pass-through (with full shape, dtype,
      tri-state, and ``#1934`` backward guards still enforced).
    - Enforces full PyTorch 2.14 ``#1934`` pure IEEE ``FP32`` runtime checks in ``__init__()``,
      ``forward()``, and ``.backward()``.
    """

    def __init__(
        self,
        *,
        in_dim: int,
        hidden_dim: int,
        family_id: str,
        horizon_id: HorizonId = HorizonId.H_O2O,
        enabled: bool = True,
        rms_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        assert_strict_ieee_fp32_runtime()
        self.family_id: str = assert_canonical_family_id(family_id)
        if type(horizon_id) is not HorizonId:
            raise TypeError(f"horizon_id must be HorizonId, got {type(horizon_id).__name__}")
        self.horizon_id: HorizonId = horizon_id
        self.in_dim: int = _require_strict_int(in_dim, "in_dim", min_value=1)
        self.hidden_dim: int = _require_strict_int(hidden_dim, "hidden_dim", min_value=1)
        self.enabled: bool = _require_strict_bool(enabled, "enabled")
        self.rms_eps: float = _require_finite_float(rms_eps, "rms_eps", strictly_positive=True)

        self.in_proj = nn.Linear(self.in_dim, self.hidden_dim, bias=True, dtype=torch.float32)
        self.out_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=True, dtype=torch.float32)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        hidden: Tensor,
        purified_signal: Tensor,
        purity_score: Tensor,
        availability: Tensor,
    ) -> Tensor:
        """Fuse purified signal into canonical ``F1..F5`` hidden state in pure IEEE ``FP32``."""
        dev = hidden.device if isinstance(hidden, Tensor) else None
        assert_strict_ieee_fp32_runtime(dev)
        _assert_module_params_fp32(self)
        for t_name, t_val in (
            ("hidden", hidden),
            ("purified_signal", purified_signal),
            ("purity_score", purity_score),
        ):
            if not isinstance(t_val, Tensor) or t_val.is_complex() or t_val.dtype != torch.float32:
                got = getattr(t_val, "dtype", type(t_val).__name__)
                raise TypeError(
                    f"{t_name} violates V15 #1934 pure IEEE FP32 policy: expected torch.float32, "
                    f"got {got}"
                )
        if not isinstance(availability, Tensor) or availability.dtype not in (
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        ):
            raise TypeError("availability must be signed integer torch.Tensor in {-1, 0, +1}")

        # Explicit exact shape checks (no silent batch broadcasting or raw RuntimeError!)
        if hidden.ndim < 2 or hidden.shape[-1] != self.hidden_dim:
            raise ValueError(
                f"hidden must have shape (..., {self.hidden_dim}) with ndim >= 2, "
                f"got {tuple(hidden.shape)}"
            )
        prefix = hidden.shape[:-1]
        if purified_signal.shape != (*prefix, self.in_dim):
            raise ValueError(
                f"purified_signal shape {tuple(purified_signal.shape)} != "
                f"expected {(*prefix, self.in_dim)}"
            )
        if purity_score.shape not in (prefix, (*prefix, 1)):
            raise ValueError(
                f"purity_score shape {tuple(purity_score.shape)} != "
                f"expected {prefix} or {(*prefix, 1)}"
            )
        if availability.shape not in (prefix, (*prefix, 1)):
            raise ValueError(
                f"availability shape {tuple(availability.shape)} != "
                f"expected {prefix} or {(*prefix, 1)}"
            )
        if purity_score.shape != availability.shape:
            raise ValueError(
                f"purity_score shape {tuple(purity_score.shape)} must match "
                f"availability shape {tuple(availability.shape)}"
            )

        # Tri-state check BEFORE enabled=False (NEVER bool(availability): -1 is truthy!)
        if availability.numel() > 0:
            legal = (
                (availability == AVAIL_ERA_ABSENT)
                | (availability == AVAIL_STALE_PIT)
                | (availability == AVAIL_FRESH)
            )
            if not bool(torch.all(legal)):
                raise ValueError("availability contains illegal tri-state codes outside {-1, 0, 1}")

        if not self.enabled:
            out_id = hidden.clone()
            if torch.is_grad_enabled() and out_id.requires_grad:
                guarded: Tensor = _StrictFP32BackwardGuard.apply(out_id, self)
                return guarded
            return out_id

        av_col = availability.reshape(*prefix, 1)
        pur_col = purity_score.reshape(*prefix, 1)
        active_bool = av_col != AVAIL_ERA_ABSENT
        pur_fin = torch.isfinite(pur_col)
        pur_safe = torch.where(pur_fin, pur_col, torch.zeros_like(pur_col))
        gate_clamped = torch.where(
            active_bool & pur_fin,
            torch.clamp(pur_safe, min=0.0, max=1.0),
            torch.zeros_like(pur_safe),
        )
        # Mask ERA_ABSENT (-1) AND active zero/NaN/Inf-purity lanes via torch.where!
        eff_active = active_bool & pur_fin & (gate_clamped > 0.0)
        gate = torch.where(eff_active, gate_clamped, torch.zeros_like(gate_clamped))

        clean_sig = torch.where(
            eff_active.expand_as(purified_signal),
            purified_signal,
            torch.zeros_like(purified_signal),
        )
        sig64 = clean_sig.to(dtype=torch.float64)
        rms64 = torch.sqrt(torch.mean(sig64 * sig64, dim=-1, keepdim=True) + self.rms_eps)
        normed = (sig64 / rms64).to(dtype=torch.float32)

        feat = torch.tanh(self.in_proj(normed))
        raw_delta = self.out_proj(feat) * gate
        # Strict torch.where prevents 0.0 * NaN = NaN backward gradient bleed when
        # grad_output[absent] carries NaN across shared FM-8 projection parameters!
        delta = torch.where(
            eff_active.expand_as(raw_delta),
            raw_delta,
            torch.zeros_like(raw_delta),
        )
        out = hidden + delta
        if torch.is_grad_enabled() and out.requires_grad:
            guarded_out: Tensor = _StrictFP32BackwardGuard.apply(out, self)
            return guarded_out
        return out
