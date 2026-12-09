"""V15 Tier B/3 Add-On: Causal Multi-Stage Denoising & Anti-Aliased Candlestick Image CNN Bridge.

Implements an ultra-fast, pure-vectorized, strictly causal (``0.000e+00`` future-mutation drift),
FM-8-isolated (``0.000e+00`` cross-market bleed), price-scale-invariant, pure IEEE ``FP32`` /
upward ``FP64`` (#1934) candlestick vision & signal-purification engine strictly scoped as an
opt-in bridge inside the **5 canonical families** ``("F1", "F2", "F3", "F4", "F5")`` ONLY (never
a 6th family; ``enabled=False => 0.000e+00``; Single-Zero ``W_out = 0``):

1. **``CausalDenoisingCascade`` (Ultra-Fast Vectorized 3-Stage Causal Signal Purifier):**
   - Operates in upward IEEE ``FP64`` on dimensionless log-price ratios (exact 1-homogeneous price
     equivariance -> exact scale invariance) and returns pure ``FP32`` denoised OHLCV plus
     strictly causal diagnostics:
     - **Stage A:** Causal Hampel/MAD Microstructure Wick, Body & Spike Sanitizer using strictly
       trailing windows ``[t - W_h .. t - 1]`` with volume-confirmed regime-jump preservation
       (low-volume phantom ticks & bad wicks are soft-clamped while high-volume structural breaks
       are preserved; honest ``ERA_ABSENT = -1`` close-only eras never fabricate wicks or volume).
     - **Stage B:** Strictly Causal Left-Aligned Undecimated Haar/Dyadic Wavelet Soft-Thresholding
       (exact ``a_j[t] + d_j[t] == a_{j-1}[t]`` perfect-reconstruction causal pyramid, zero future
       spillover, with causal ``VisuShrink`` / ``BayesShrink`` thresholds estimated strictly on
       ``[t - W_w + 1 .. t]``).
     - **Stage C:** Causal One-Sided Exponentially-Weighted Savitzky-Golay Polynomial Extractor
       (exact backward WLS polynomial regression over ``[t - L + 1 .. t]`` emitting zero-trend-lag
       denoised levels, causal instantaneous slope, and causal instantaneous curvature, fused
       adaptively with Stage B on structural jumps).
   - Emits exact strictly causal ``snr_db_fp32``, ``raw_snr_db_fp32``,
     ``noise_suppression_ratio_fp32`` (``in [0, 1]``), and ``hallucination_risk_gate_fp32``
     (``in [0, 1]``; smoothly damps noisy/stale bars and equals exact ``0.0`` on ``ERA_ABSENT``).

2. **``CausalCandlestickImageRenderer`` (Zero-Aliasing Pure-PyTorch OHLCV -> 6-Channel Image):**
   - Inspired by Jiang, Kelly & Xiu (*Journal of Finance*, 2023, "(Re-)Imag(in)ing Price Trends"),
     upgraded with analytical sub-pixel vertical coverage integrals (eliminating binary pixel
     aliasing), pre-render causal denoising, and explicit noise/validity channels — rendered in
     pure vectorized PyTorch ``FP32`` (zero matplotlib, zero PIL, zero disk I/O):
     - Channel 0: Denoised signed candle body (``+1`` bullish / ``-1`` bearish anti-aliased
       sub-pixel coverage on strictly causal ``[min_low, max_high]`` log-price grid).
     - Channel 1: Denoised upper/lower wicks (sub-pixel shadow coverage; exact ``0.0`` when
       ``ohlc_presence_i8 == ERA_ABSENT`` on 1926-1962 close-only historical eras).
     - Channel 2: Causal log-volume histogram (normalized strictly by causal window max volume
       ``[t - W + 1 .. t]``; exact ``0.0`` when ``volume_presence_i8 == ERA_ABSENT``).
     - Channel 3: Causal denoised trend spline on the exact same vertical log-price axis.
     - Channel 4: Causal realized-volatility / SNR confidence envelope (local width encodes
       causal volatility; intensity encodes ``hallucination_risk_gate_fp32`` so pure noise fades).
     - Channel 5: Explicit structural validity mask plane (``1.0 = FRESH``, ``0.5 = STALE_PIT``,
       ``0.0 = ERA_ABSENT``).

3. **``DenoisedCandleVisualSignalBridge`` (Opt-In Pure-``FP32`` Single-Zero ``F1``-``F5`` Bridge):**
   - Supports all three falsifiable Rung 1 / Rung 2 rival ablation arms (``RAW_OHLCV_GEOMETRY``,
     ``DENOISED_GEOMETRY``, ``DENOISED_CANDLE_CNN``).
   - Compact Jiang-Kelly-Xiu-style depthwise-separable pure-``FP32`` 2D CNN (``GroupNorm`` ONLY,
     zero ``BatchNorm`` -> literal ``0.000e+00`` FM-8 cross-market bleed!) with FiLM causal
     scale/regime conditioning (``ln_span``, ``ln_causal_med_tr``, #2245 Guard #2) and adaptive
     vertical/horizontal pooling supporting ``W_bars in {5, 20, 60}`` (or any ``W_bars >= 2``) +
     14-dim scale-invariant Denoised Geometric Candle Feature Vector (body ratio, wick asymmetry,
     Garman-Klass & Yang-Zhang causal volatility, Marubozu/Doji Shannon entropy, volume-price
     divergence, causal slope/curvature, SNR, NSR, ``ln_span``, ``ln_causal_med_tr``) +
     ``AntiHallucinationConfidenceGate`` with terminal Single-Zero ``w_out.weight = 0.0``,
     ``w_out.bias = 0.0`` and strict #1934 forward + backward autograd precision guards.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum, StrEnum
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
    SealViolationError,
)
from mars_titan.v15.tier_b.intra_family_deep_coupling import (
    CANONICAL_FIVE_FAMILIES,
    assert_canonical_family_id,
)
from mars_titan.v15.tier_b.regime_killswitch_ttt import (
    LEGAL_FM8_MARKET_INSTRUMENT_PAIRS,
    LEGAL_FM8_PARTITION_IDS,
    encode_fm8_partition_id,
)

__all__ = [
    "CANDLE_IMAGE_CHANNELS",
    "CANONICAL_FIVE_FAMILIES",
    "CANONICAL_WINDOW_BARS",
    "DENOISED_GEOMETRY_FEATURE_NAMES",
    "FLAT_BAR_LOG_SPAN_FLOOR",
    "LEGAL_FM8_MARKET_INSTRUMENT_PAIRS",
    "LEGAL_FM8_PARTITION_IDS",
    "MAD_TO_SIGMA",
    "NUM_CANDLE_IMAGE_CHANNELS",
    "NUM_GEOMETRY_FEATURES",
    "PRESENCE_ERA_ABSENT",
    "PRESENCE_FRESH",
    "PRESENCE_STALE_PIT",
    "V15_CANDLE_DENOISE_SCHEMA_VERSION",
    "AntiHallucinationConfidenceGate",
    "CandleImageRendererConfig",
    "CandleSignalBridgeOutput",
    "CandleVisualBridgeConfig",
    "CausalCandlestickImageRenderer",
    "CausalDenoisingCascade",
    "CausalDenoisingConfig",
    "CausalDenoisingOutput",
    "DenoisedCandleVisualSignalBridge",
    "SignalArmMode",
    "assert_canonical_family_id",
    "assert_strict_ieee_fp32_runtime",
    "compute_causal_savitzky_golay_kernels_fp64",
    "encode_fm8_partition_id",
    "enforce_strict_ieee_fp32",
    "extract_denoised_candle_geometry_fp32",
]

V15_CANDLE_DENOISE_SCHEMA_VERSION: str = "v15.tier_b.candle_image_denoised_signals.1"

MAD_TO_SIGMA: float = 1.482602218505602
_SQRT2: float = math.sqrt(2.0)
_GK_COEFF: float = 2.0 * math.log(2.0) - 1.0
_LOG_3: float = math.log(3.0)
_MAX_VALID_TS_NS_EXCLUSIVE: int = 1 << 62

# #2245 Guard #1 (CE-DENOISE-2): strict 1 bp flat-bar log-price floor
FLAT_BAR_LOG_SPAN_FLOOR: float = 1e-4
_FLAT_BAR_TR_SPAN_MULT: float = 8.0
_FLAT_BAR_TR_RATIO_MULT: float = 0.25
# Sub-spread 2 bp variance floor for SNR anti-hallucination gate
_SNR_TICK_VAR_FLOOR: float = (2.0 * FLAT_BAR_LOG_SPAN_FLOOR) ** 2
# Smooth sqrt stabilizer (f(x) = sqrt(x^2 + eps^2) - eps => f(0)=0, |f'(x)| <= 1)
_VOL_SQRT_EPS: float = 1e-5
_VOL_SQRT_EPS_SQ: float = _VOL_SQRT_EPS * _VOL_SQRT_EPS
# Canonical daily log-scale centers for O(1) FiLM / regime conditioning (#2245 Guard #2)
_LN_SPAN_CENTER: float = math.log(0.02)
_LN_TR_CENTER: float = math.log(0.005)
_LN_SCALE_NORM: float = 2.5
_LN_FLOOR: float = math.log(FLAT_BAR_LOG_SPAN_FLOOR)
_LN_CEIL: float = 4.0
_MIN_SG_EXP_DECAY: float = 0.1
_MAX_WAVELET_LEVELS: int = 16

PRESENCE_ERA_ABSENT: int = int(EraTag.ERA_ABSENT)  # -1
PRESENCE_STALE_PIT: int = int(EraTag.STALE_PIT)  # 0
PRESENCE_FRESH: int = int(EraTag.FRESH)  # +1

CANONICAL_WINDOW_BARS: tuple[int, ...] = (5, 20, 60)

CANDLE_IMAGE_CHANNELS: tuple[str, ...] = (
    "denoised_candle_body",
    "denoised_wicks",
    "causal_log_volume",
    "causal_denoised_trend",
    "causal_vol_snr_band",
    "validity_era_mask",
)
NUM_CANDLE_IMAGE_CHANNELS: int = len(CANDLE_IMAGE_CHANNELS)

DENOISED_GEOMETRY_FEATURE_NAMES: tuple[str, ...] = (
    "last_body_ratio",
    "mean_body_ratio",
    "last_wick_asymmetry",
    "mean_wick_asymmetry",
    "garman_klass_vol",
    "yang_zhang_vol",
    "marubozu_doji_entropy",
    "volume_price_divergence",
    "causal_trend_slope_norm",
    "causal_trend_curvature_norm",
    "window_snr_norm",
    "window_noise_suppression_ratio",
    "ln_span",
    "ln_causal_med_tr",
)
NUM_GEOMETRY_FEATURES: int = len(DENOISED_GEOMETRY_FEATURE_NAMES)

_SIGNED_INT_TORCH_DTYPES: tuple[torch.dtype, ...] = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)
_SNR_DB_MIN: float = -40.0
_SNR_DB_MAX: float = 40.0


# ---------------------------------------------------------------------------
# Closed Enums & Strict #1934 Precision / Input Validators
# ---------------------------------------------------------------------------


class SignalArmMode(StrEnum):
    """Falsifiable Rung 1 / Rung 2 rival ablation arms for candle signal extraction."""

    RAW_OHLCV_GEOMETRY = "raw_ohlcv_geometry"
    DENOISED_GEOMETRY = "denoised_geometry"
    DENOISED_CANDLE_CNN = "denoised_candle_cnn"


def _iter_torch_fp32_precision_nodes() -> tuple[tuple[str, Any], ...]:
    """Return all 9 PyTorch 2.14+ ``fp32_precision`` backend nodes without calling ``hasattr``."""
    be = getattr(torch, "backends", None)
    cuda_be = getattr(be, "cuda", None) if be is not None else None
    matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    cudnn_be = getattr(be, "cudnn", None) if be is not None else None
    mkldnn_be = getattr(be, "mkldnn", None) if be is not None else None
    return (
        ("backends", be),
        ("cuda.matmul", matmul_be),
        ("cudnn", cudnn_be),
        ("cudnn.conv", getattr(cudnn_be, "conv", None) if cudnn_be is not None else None),
        ("cudnn.rnn", getattr(cudnn_be, "rnn", None) if cudnn_be is not None else None),
        ("mkldnn", mkldnn_be),
        ("mkldnn.matmul", getattr(mkldnn_be, "matmul", None) if mkldnn_be is not None else None),
        ("mkldnn.conv", getattr(mkldnn_be, "conv", None) if mkldnn_be is not None else None),
        ("mkldnn.rnn", getattr(mkldnn_be, "rnn", None) if mkldnn_be is not None else None),
    )


def enforce_strict_ieee_fp32() -> None:
    """Explicitly configure PyTorch runtime for strict IEEE-754 FP32 (#1934)."""
    if torch.get_default_dtype() not in (torch.float32, torch.float64):
        torch.set_default_dtype(torch.float32)
    for _label, node in _iter_torch_fp32_precision_nodes():
        if node is None:
            continue
        try:
            node.fp32_precision = "ieee"
        except (AttributeError, RuntimeError):
            pass
    try:
        torch.set_float32_matmul_precision("highest")
    except RuntimeError:
        pass
    cuda_be = getattr(torch.backends, "cuda", None)
    matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    if matmul_be is not None:
        try:
            matmul_be.allow_tf32 = False
        except (AttributeError, RuntimeError):
            pass
    cudnn_be = getattr(torch.backends, "cudnn", None)
    if cudnn_be is not None:
        try:
            cudnn_be.allow_tf32 = False
        except (AttributeError, RuntimeError):
            pass


def assert_strict_ieee_fp32_runtime(
    device: torch.device | None = None,
    *,
    check_cudnn_tf32: bool | None = None,
) -> None:
    """Fail closed on active autocast, TF32 (all 9 knobs), or sub-FP32 default dtype (#1934)."""
    if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
        raise RuntimeError(
            "V15 #1934 precision violation [STRICT_FP32_POLICY_VIOLATION]: active mixed-precision "
            "autocast context is forbidden; pure IEEE FP32 is mandatory."
        )
    if device is not None and device.type not in ("cpu", "cuda"):
        if torch.is_autocast_enabled(device.type):
            raise RuntimeError(
                "V15 #1934 precision violation [STRICT_FP32_POLICY_VIOLATION]: active autocast on "
                f"device {device.type!r}."
            )

    if torch.get_default_dtype() not in (torch.float32, torch.float64):
        raise RuntimeError(
            "V15 #1934 precision violation [STRICT_FP32_POLICY_VIOLATION]: default dtype must be "
            f"IEEE FP32/FP64, got {torch.get_default_dtype()}."
        )

    skip_cudnn = check_cudnn_tf32 is False
    fp32_nodes = _iter_torch_fp32_precision_nodes()
    knob_vals: dict[str, str] = {}
    for nlabel, node in fp32_nodes:
        if node is None or (skip_cudnn and nlabel.startswith("cudnn")):
            continue
        try:
            prec = getattr(node, "fp32_precision", None)
        except RuntimeError as exc:
            raise RuntimeError(
                "V15 #1934 precision violation [STRICT_FP32_POLICY_VIOLATION]: "
                f"{nlabel}.fp32_precision mixed-API error: {exc}"
            ) from exc
        if prec is not None:
            prec_l = str(prec).lower()
            knob_vals[nlabel] = prec_l
            if prec_l not in ("ieee", "none"):
                raise RuntimeError(
                    "V15 #1934 precision violation [STRICT_FP32_POLICY_VIOLATION]: "
                    f"{nlabel}.fp32_precision={prec!r} is forbidden."
                )

    node_map = dict(fp32_nodes)
    matmul_be = node_map.get("cuda.matmul")
    cudnn_be = node_map.get("cudnn")
    mkldnn_be = node_map.get("mkldnn")
    try:
        if torch.get_float32_matmul_precision() != "highest":
            raise RuntimeError(
                "V15 #1934 precision violation [STRICT_FP32_POLICY_VIOLATION]: "
                "float32_matmul_precision must be 'highest', "
                f"got {torch.get_float32_matmul_precision()!r}."
            )
        if matmul_be is not None and bool(getattr(matmul_be, "allow_tf32", False)):
            raise RuntimeError(
                "V15 #1934 precision violation [STRICT_FP32_POLICY_VIOLATION]: "
                "torch.backends.cuda.matmul.allow_tf32=True is forbidden; "
                "pure IEEE FP32 is mandatory."
            )
        cudnn_new_ieee = (
            knob_vals.get("cudnn.conv") == "ieee" and knob_vals.get("cudnn.rnn") == "ieee"
        )
        if not skip_cudnn and cudnn_be is not None and not cudnn_new_ieee:
            if bool(getattr(cudnn_be, "allow_tf32", False)):
                raise RuntimeError(
                    "V15 #1934 precision violation [STRICT_FP32_POLICY_VIOLATION]: "
                    "torch.backends.cudnn.allow_tf32=True is forbidden; "
                    "pure IEEE FP32 is mandatory."
                )
        if mkldnn_be is not None and bool(getattr(mkldnn_be, "allow_tf32", False)):
            raise RuntimeError(
                "V15 #1934 precision violation [STRICT_FP32_POLICY_VIOLATION]: "
                "torch.backends.mkldnn.allow_tf32=True is forbidden; pure IEEE FP32 is mandatory."
            )
    except RuntimeError as exc:
        if "STRICT_FP32_POLICY_VIOLATION" in str(exc):
            raise
        raise RuntimeError(
            "V15 #1934 precision violation [STRICT_FP32_POLICY_VIOLATION]: "
            f"legacy/new precision API mismatch: {exc}"
        ) from exc


def _require_strict_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be strict bool, got {type(value).__name__} ({value!r})")
    return value


def _safe_int_repr_cids(val: int) -> str:
    if val.bit_length() > 128:
        sign = "-" if val < 0 else "+"
        return f"<int sign={sign} bit_length={val.bit_length()}>"
    return str(val)


def _safe_val_repr_cids(val: Any) -> str:
    if isinstance(val, int) and not isinstance(val, bool):
        return _safe_int_repr_cids(val)
    return repr(val)


def _require_strict_int(value: Any, name: str, *, min_value: int | None = None) -> int:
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
            f"{name} must be strict int, got {type(value).__name__} ({_safe_val_repr_cids(value)})"
        )
    if iv.bit_length() > 2048:
        raise ValueError(
            f"INTEGER_MAGNITUDE_EXCEEDED: {name} exceeds 2048-bit limit ({_safe_int_repr_cids(iv)})"
        )
    if min_value is not None and iv < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {_safe_int_repr_cids(iv)}")
    return iv


def _require_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    strictly_positive: bool = False,
    max_value: float | None = None,
) -> float:
    if type(value) is float:
        fv = value
    elif type(value) is int:
        if value.bit_length() > 1024:
            raise ValueError(f"{name} overflows IEEE FP64 ({_safe_int_repr_cids(value)})")
        try:
            fv = float(value)
        except OverflowError as exc:
            raise ValueError(f"{name} overflows IEEE FP64 ({_safe_int_repr_cids(value)})") from exc
    elif (
        isinstance(value, np.signedinteger)
        and not isinstance(value, (np.timedelta64, np.datetime64, np.bool_))
        and value.dtype.kind == "i"
    ):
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
            f"{name} must be finite float, got {type(value).__name__} "
            f"({_safe_val_repr_cids(value)})"
        )
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {fv!r}")
    if strictly_positive and fv <= 0.0:
        raise ValueError(f"{name} must be > 0, got {fv}")
    if min_value is not None and fv < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {fv}")
    if max_value is not None and fv > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {fv}")
    return fv


def _coerce_data_mode(value: DataMode | Enum | str | int) -> DataMode:
    if type(value) is DataMode:
        return value
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"data_mode must not be bool, got {value!r}")
    if isinstance(value, (np.timedelta64, np.datetime64)):
        raise TypeError(f"Unsupported data_mode type {type(value).__name__}")
    if isinstance(value, Enum):
        raise TypeError(
            f"Foreign Enum {type(value).__name__}.{value.name} rejected for data_mode; "
            "pass mars_titan.v15.contracts.types.DataMode"
        )
    if type(value) is int or (isinstance(value, np.signedinteger) and value.dtype.kind == "i"):
        iv = int(value)
        if iv == int(DataMode.MODE_A_PRE2024):
            return DataMode.MODE_A_PRE2024
        if iv == int(DataMode.MODE_B_LIVE_T0):
            return DataMode.MODE_B_LIVE_T0
        raise ValueError(f"Invalid integer data_mode={_safe_int_repr_cids(iv)}; expected 0 or 1")
    if type(value) is str:
        norm = value.strip().upper()
        if norm in ("MODE_A_PRE2024", "MODE_A", "RESEARCH_HISTORICAL"):
            return DataMode.MODE_A_PRE2024
        if norm in ("MODE_B_LIVE_T0", "MODE_B", "LIVE_PRODUCTION"):
            return DataMode.MODE_B_LIVE_T0
        raise ValueError(f"Unsupported data_mode string {value!r}")
    raise TypeError(f"Unsupported data_mode type {type(value).__name__}")


def _assert_ieee_fp32_or_fp64_tensor(x: Any, name: str) -> Tensor:
    """Validate strictly IEEE ``torch.float32`` or ``torch.float64`` tensor (#1934)."""
    if not isinstance(x, Tensor):
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION: {name} must be a torch.Tensor, got {type(x).__name__}"
        )
    if x.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION: {name} violates V15 #1934 strict IEEE FP32/FP64 policy "
            f"(reduced precision/complex is forbidden): got dtype={x.dtype}"
        )
    return x


def _coerce_ieee_float_tensor(
    data: Tensor | np.ndarray,
    name: str,
    *,
    device: torch.device | None = None,
) -> Tensor:
    """Validate and convert ``Tensor | np.ndarray`` to strict IEEE FP32/FP64 tensor (#1934)."""
    if isinstance(data, Tensor):
        t = _assert_ieee_fp32_or_fp64_tensor(data, name)
        return t if device is None else t.to(device=device)
    if isinstance(data, np.ma.MaskedArray):
        raise TypeError(f"{name} must not be a numpy.ma.MaskedArray")
    if isinstance(data, np.ndarray):
        if type(data) is not np.ndarray:
            raise TypeError(
                f"{name} must be exact numpy.ndarray (subclasses rejected), "
                f"got {type(data).__name__}"
            )
        if data.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise TypeError(
                f"{name} violates V15 #1934 strict IEEE FP32/FP64 policy: got dtype={data.dtype}"
            )
        t = torch.from_numpy(np.ascontiguousarray(data))
        return t if device is None else t.to(device=device)
    raise TypeError(f"{name} must be torch.Tensor or np.ndarray, got {type(data).__name__}")


def _coerce_signed_int_tensor(
    data: Tensor | np.ndarray,
    name: str,
    *,
    expected_shape: tuple[int, ...],
    device: torch.device,
) -> Tensor:
    """Validate signed integer mask/ID tensor fail-closed (rejects bool/float/unsigned)."""
    if isinstance(data, Tensor):
        if data.dtype not in _SIGNED_INT_TORCH_DTYPES:
            raise TypeError(f"{name} must have signed integer dtype, got {data.dtype}")
        t = data.to(device=device)
    elif isinstance(data, np.ndarray):
        if data.dtype.kind != "i" or data.dtype.itemsize not in (1, 2, 4, 8):
            raise TypeError(f"{name} must have signed integer dtype, got {data.dtype}")
        t = torch.from_numpy(np.ascontiguousarray(data)).to(device=device)
    else:
        raise TypeError(f"{name} must be torch.Tensor or np.ndarray, got {type(data).__name__}")
    if tuple(t.shape) != expected_shape:
        raise ValueError(f"{name} shape {tuple(t.shape)} != expected {expected_shape}")
    return t


def _validate_era_tag_tensor(
    data: Tensor | np.ndarray | None,
    name: str,
    *,
    expected_shape: tuple[int, ...],
    device: torch.device,
) -> Tensor | None:
    """Validate canonical tri-state ``EraTag`` tensor with values strictly in ``{-1, 0, +1}``."""
    if data is None:
        return None
    t = _coerce_signed_int_tensor(data, name, expected_shape=expected_shape, device=device)
    if t.numel() > 0:
        valid_vals = (t == PRESENCE_ERA_ABSENT) | (t == PRESENCE_STALE_PIT) | (t == PRESENCE_FRESH)
        if not bool(valid_vals.all().item()):
            bad = sorted(set(t[~valid_vals].detach().to(device="cpu").reshape(-1).tolist()))
            raise ValueError(
                f"{name} contains illegal EraTag values {bad}; expected strictly in {{-1, 0, 1}}"
            )
    return t.to(dtype=torch.int8)


def _validate_fm8_partition_ids(
    fm8_partition_ids: Tensor | np.ndarray | None,
    *,
    expected_shape: tuple[int, ...],
    device: torch.device,
) -> Tensor | None:
    """Validate FM-8 partition IDs against canonical closed ``LEGAL_FM8_PARTITION_IDS``."""
    if fm8_partition_ids is None:
        return None
    t = _coerce_signed_int_tensor(
        fm8_partition_ids,
        "fm8_partition_ids",
        expected_shape=expected_shape,
        device=device,
    )
    if t.numel() > 0:
        uniq = set(t.detach().to(device="cpu").reshape(-1).tolist())
        illegal = uniq - set(LEGAL_FM8_PARTITION_IDS)
        if illegal:
            raise ValueError(
                f"ILLEGAL_FM8_PARTITION_ID in candle_image_denoised_signals: {sorted(illegal)}"
            )
    return t


def _validate_timestamps_ns(
    timestamps_ns: Tensor | np.ndarray | None,
    *,
    time_len: int,
    prefix_shape: tuple[int, ...],
    data_mode: DataMode | str | int = DataMode.MODE_A_PRE2024,
) -> None:
    """Validate optional UTC nanosecond timestamps (chronology + Mode A pre-2024 seal)."""
    if timestamps_ns is None:
        return
    mode = _coerce_data_mode(data_mode)
    if isinstance(timestamps_ns, Tensor):
        if timestamps_ns.dtype not in _SIGNED_INT_TORCH_DTYPES:
            raise TypeError(
                f"timestamps_ns must have signed integer dtype, got {timestamps_ns.dtype}"
            )
        arr = timestamps_ns.detach().to(device="cpu").numpy().astype(np.int64, copy=False)
    elif isinstance(timestamps_ns, np.ndarray):
        if timestamps_ns.dtype.kind != "i" or timestamps_ns.dtype.itemsize not in (1, 2, 4, 8):
            raise TypeError(
                f"timestamps_ns must have signed integer dtype, got {timestamps_ns.dtype}"
            )
        arr = timestamps_ns.astype(np.int64, copy=False)
    else:
        raise TypeError(
            f"timestamps_ns must be torch.Tensor or np.ndarray, got {type(timestamps_ns).__name__}"
        )

    valid_shapes = {(time_len,), (*prefix_shape, time_len)}
    if arr.shape not in valid_shapes:
        raise ValueError(
            f"timestamps_ns shape {arr.shape} not in allowed shapes {sorted(valid_shapes)}"
        )
    if arr.size == 0:
        return
    if bool(np.any(arr == INT64_MIN)):
        raise ValueError("Sentinel INT64_MIN / NaT detected in timestamps_ns")
    min_ts = int(np.min(arr))
    max_ts = int(np.max(arr))
    if min_ts < EARLIEST_VALID_TS_NS:
        raise ValueError(
            f"timestamps_ns min={min_ts} precedes EARLIEST_VALID_TS_NS ({EARLIEST_VALID_TS_NS})"
        )
    if max_ts >= _MAX_VALID_TS_NS_EXCLUSIVE or max_ts > INT64_MAX:
        raise ValueError(f"timestamps_ns max={max_ts} exceeds exclusive upper bound 2**62")
    if mode == DataMode.MODE_A_PRE2024 and max_ts >= SEAL_CUTOFF_TS_NS:
        raise SealViolationError(
            f"MODE_A_PRE2024 seal violation: timestamps_ns max={max_ts} >= "
            f"SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS}, 2024-01-01T00:00:00Z)"
        )
    if time_len >= 2 and bool(np.any(np.diff(arr, axis=-1) < 0)):
        raise ValueError("timestamps_ns must be chronologically non-decreasing along time axis")


def _assert_module_params_strict_fp32(module: nn.Module) -> None:
    """Fail closed if any parameter is non-FP32 or floating buffer violates #1934."""
    for p_name, param in module.named_parameters():
        if param.dtype != torch.float32:
            raise TypeError(
                f"Parameter {p_name!r} violates V15 #1934 strict IEEE FP32 policy: "
                f"expected torch.float32, got {param.dtype}"
            )
    for b_name, buf in module.named_buffers():
        if buf.is_floating_point() and buf.dtype not in (torch.float32, torch.float64):
            raise TypeError(
                f"Buffer {b_name!r} violates V15 #1934 strict IEEE FP32 policy: "
                f"expected torch.float32/torch.float64, got {buf.dtype}"
            )


class _StrictIEEEFP32AutogradGuard(torch.autograd.Function):
    """Enforce V15 #1934 precision invariants during ``backward()`` (autocast/TF32/dtype/params)."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, module_ref: nn.Module | None) -> Tensor:
        ctx.module_ref = module_ref
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor, None]:
        grad_t = _assert_ieee_fp32_or_fp64_tensor(grad_output, "grad_output")
        assert_strict_ieee_fp32_runtime(grad_t.device)
        mod_ref: nn.Module | None = ctx.module_ref
        if mod_ref is not None:
            _assert_module_params_strict_fp32(mod_ref)
        return grad_t, None


def _guard_backward_fp32(tensor: Tensor, module_ref: nn.Module | None = None) -> Tensor:
    """Attach ``_StrictIEEEFP32AutogradGuard`` when autograd tracks ``tensor``."""
    if torch.is_grad_enabled() and tensor.requires_grad:
        guarded: Tensor = _StrictIEEEFP32AutogradGuard.apply(tensor, module_ref)
        return guarded
    return tensor


def _validate_denoised_output_ieee_fp32_or_fp64(
    denoised_out: CausalDenoisingOutput,
) -> None:
    """Fail closed if any floating field of ``CausalDenoisingOutput`` violates #1934."""
    if not isinstance(denoised_out, CausalDenoisingOutput):
        raise TypeError(
            f"denoised_out must be CausalDenoisingOutput, got {type(denoised_out).__name__}"
        )
    for fname in (
        "denoised_ohlcv_fp32",
        "denoised_log_ohlc_fp32",
        "denoised_log_close_fp32",
        "trend_level_log_fp32",
        "causal_slope_fp32",
        "causal_curvature_fp32",
        "causal_realized_vol_fp32",
        "raw_snr_db_fp32",
        "snr_db_fp32",
        "noise_suppression_ratio_fp32",
        "hallucination_risk_gate_fp32",
        "volume_confirmed_jump_fp32",
    ):
        _assert_ieee_fp32_or_fp64_tensor(getattr(denoised_out, fname), f"denoised_out.{fname}")
    for mname in ("presence_i8", "ohlc_presence_i8", "volume_presence_i8"):
        m_val = getattr(denoised_out, mname)
        if not isinstance(m_val, Tensor) or m_val.dtype not in _SIGNED_INT_TORCH_DTYPES:
            raise TypeError(f"denoised_out.{mname} must be a signed integer Tensor")


def _compute_causal_window_tr_and_span_fp64(
    lp_h: Tensor,
    lp_l: Tensor,
    lp_c: Tensor,
    active_bar: Tensor,
    active_ohlc: Tensor,
    has_any_valid: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute strictly causal window bounds, median True Range, and #2245 floored ``span_core``.

    All inputs have shape ``(M, W)`` in dimensionless log-price coordinates (exact ``0.000e+00``
    multiplicative price-scale invariance!). Returns ``(y_min, y_max, raw_span, causal_med_tr,
    span_core, lp_c_prev_ff, prev_valid_exists)``.
    """
    m_batch, w_bars = lp_c.shape
    device = lp_c.device
    zeros = torch.zeros((m_batch, w_bars), dtype=torch.float64, device=device)

    lp_c_ff, has_prev_lp = CausalDenoisingCascade._causal_forward_fill_fp64(lp_c, active_bar)
    lp_c_prev_ff = torch.cat((lp_c_ff[:, :1], lp_c_ff[:, :-1]), dim=-1)
    prev_valid_exists = torch.cat(
        (torch.zeros((m_batch, 1), dtype=torch.bool, device=device), has_prev_lp[:, :-1]),
        dim=-1,
    )

    hl_range = torch.where(active_ohlc, (lp_h - lp_l).clamp(min=0.0), zeros)
    cc_move = torch.where(active_bar & prev_valid_exists, (lp_c - lp_c_prev_ff).abs(), zeros)
    hc_gap = torch.where(active_ohlc & prev_valid_exists, (lp_h - lp_c_prev_ff).abs(), zeros)
    lc_gap = torch.where(active_ohlc & prev_valid_exists, (lp_l - lp_c_prev_ff).abs(), zeros)
    tr_vals = torch.maximum(torch.maximum(hl_range, cc_move), torch.maximum(hc_gap, lc_gap))
    tr_valid = active_ohlc | (active_bar & prev_valid_exists)
    causal_med_tr, _ = _masked_median_last_dim_fp64(tr_vals.detach(), tr_valid)
    causal_med_tr = torch.where(
        has_any_valid, causal_med_tr.clamp(min=0.0), torch.zeros_like(causal_med_tr)
    )

    pos_inf = torch.full((m_batch, w_bars), float("inf"), dtype=torch.float64, device=device)
    neg_inf = torch.full((m_batch, w_bars), float("-inf"), dtype=torch.float64, device=device)
    y_min = torch.where(active_bar, lp_l, pos_inf).amin(dim=-1, keepdim=True)
    y_max = torch.where(active_bar, lp_h, neg_inf).amax(dim=-1, keepdim=True)
    y_min = torch.where(has_any_valid.unsqueeze(-1), y_min, torch.zeros_like(y_min))
    y_max = torch.where(has_any_valid.unsqueeze(-1), y_max, torch.zeros_like(y_max))
    raw_span = (y_max - y_min).clamp(min=0.0)

    floor_t = torch.full_like(raw_span, FLAT_BAR_LOG_SPAN_FLOOR)
    tr_span = (_FLAT_BAR_TR_SPAN_MULT * causal_med_tr).unsqueeze(-1)
    span_core = torch.maximum(raw_span, torch.maximum(tr_span, floor_t))
    return y_min, y_max, raw_span, causal_med_tr, span_core, lp_c_prev_ff, prev_valid_exists


_VELTKAMP_SPLIT_FP64: float = 134217729.0  # 2**27 + 1 (exact Dekker binary64 split)
_EFDD_NEG_EXP_SENTINEL: int = -1_000_000_000
_EFDD_SHIFT_CUTOFF: int = -256
_EFDD_BAND_WIDTH: int = 36
_EFDD_STOP_GAP: int = 160

_EFDD = tuple[Tensor, Tensor, Tensor, Tensor]


def _dd_two_sum(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Error-free Knuth TwoSum ``(s, e)`` with ``s + e == a + b`` exactly in binary64."""
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def _dd_two_prod_norm(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Exact Dekker 106-bit product ``a * b = hi + lo`` for bounded normal FP64 mantissas."""
    p = a * b
    ca = _VELTKAMP_SPLIT_FP64 * a
    a_hi = ca - (ca - a)
    a_lo = a - a_hi
    cb = _VELTKAMP_SPLIT_FP64 * b
    b_hi = cb - (cb - b)
    b_lo = b - b_hi
    err = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    return p, err


def _dd_add_norm(ah: Tensor, al: Tensor, bh: Tensor, bl: Tensor) -> tuple[Tensor, Tensor]:
    """Accurate 106-bit double-double sum ``(ah, al) + (bh, bl)`` (Hida-Li-Bailey)."""
    sh, sl = _dd_two_sum(ah, bh)
    th, tl = _dd_two_sum(al, bl)
    sh, sl = _dd_two_sum(sh, sl + th)
    return _dd_two_sum(sh, sl + tl)


def _efdd_from_fp64(t: Tensor) -> _EFDD:
    """Convert finite FP64 tensor to normalized un-clamped 106-bit ``(hi, lo, exp_i64, nz)``."""
    m, e = torch.frexp(t)
    nz = m != 0.0
    z = torch.zeros_like(m)
    e64 = torch.where(nz, e.to(dtype=torch.int64), torch.zeros_like(e, dtype=torch.int64))
    return torch.where(nz, m, z), z, e64, nz


def _efdd_from_scalar(val: float, like_f: Tensor) -> _EFDD:
    """Convert finite positive/negative Python float scalar to 1-element broadcastable ``EFDD``."""
    m, e = math.frexp(val)
    nz_b = m != 0.0
    hi = torch.full((), m if nz_b else 0.0, device=like_f.device, dtype=torch.float64)
    lo = torch.zeros((), device=like_f.device, dtype=torch.float64)
    exp = torch.full((), int(e) if nz_b else 0, device=like_f.device, dtype=torch.int64)
    nz = torch.full((), nz_b, device=like_f.device, dtype=torch.bool)
    return hi, lo, exp, nz


def _efdd_renorm(s_hi: Tensor, s_lo: Tensor, exp: Tensor, nz: Tensor) -> _EFDD:
    """Normalize ``(s_hi + s_lo) * 2**exp`` so ``|hi| in [0.5, 1.0)`` when nonzero."""
    h, lo_s = _dd_two_sum(s_hi, s_lo)
    m_h, e_h = torch.frexp(h)
    is_nz = nz & (m_h != 0.0)
    shift = torch.where(is_nz, -e_h, torch.zeros_like(e_h))
    m_l = torch.where(is_nz, torch.ldexp(lo_s, shift), torch.zeros_like(lo_s))
    z = torch.zeros_like(m_h)
    e_out = torch.where(is_nz, exp + e_h.to(dtype=torch.int64), torch.zeros_like(exp))
    return torch.where(is_nz, m_h, z), m_l, e_out, is_nz


def _efdd_neg(a: _EFDD) -> _EFDD:
    ah, al, ea, nza = a
    return -ah, -al, ea, nza


def _efdd_where(cond: Tensor, a: _EFDD, b: _EFDD) -> _EFDD:
    ah, al, ea, nza = a
    bh, bl, eb, nzb = b
    return (
        torch.where(cond, ah, bh),
        torch.where(cond, al, bl),
        torch.where(cond, ea, eb),
        torch.where(cond, nza, nzb),
    )


def _efdd_add(a: _EFDD, b: _EFDD) -> _EFDD:
    """Un-clamped 106-bit exponent-factored double-double addition ``a + b``."""
    ah, al, ea, nza = a
    bh, bl, eb, nzb = b
    ea_b, eb_b = torch.broadcast_tensors(ea, eb)
    nza_b, nzb_b = torch.broadcast_tensors(nza, nzb)
    ah_b, bh_b = torch.broadcast_tensors(ah, bh)
    al_b, bl_b = torch.broadcast_tensors(al, bl)
    neg_sent = torch.full_like(ea_b, _EFDD_NEG_EXP_SENTINEL)
    e_top = torch.maximum(torch.where(nza_b, ea_b, neg_sent), torch.where(nzb_b, eb_b, neg_sent))
    any_nz = nza_b | nzb_b
    e_top_s = torch.where(any_nz, e_top, torch.zeros_like(e_top))
    da = ea_b - e_top_s
    db = eb_b - e_top_s
    keep_a = nza_b & (da >= _EFDD_SHIFT_CUTOFF)
    keep_b = nzb_b & (db >= _EFDD_SHIFT_CUTOFF)
    sh_a = da.clamp(min=_EFDD_SHIFT_CUTOFF, max=0).to(dtype=torch.int32)
    sh_b = db.clamp(min=_EFDD_SHIFT_CUTOFF, max=0).to(dtype=torch.int32)
    z = torch.zeros_like(ah_b)
    ah_s = torch.where(keep_a, torch.ldexp(ah_b, sh_a), z)
    al_s = torch.where(keep_a, torch.ldexp(al_b, sh_a), z)
    bh_s = torch.where(keep_b, torch.ldexp(bh_b, sh_b), z)
    bl_s = torch.where(keep_b, torch.ldexp(bl_b, sh_b), z)
    sh, sl = _dd_add_norm(ah_s, al_s, bh_s, bl_s)
    return _efdd_renorm(sh, sl, e_top_s, any_nz)


def _efdd_sub(a: _EFDD, b: _EFDD) -> _EFDD:
    """Un-clamped 106-bit exponent-factored double-double subtraction ``a - b``."""
    return _efdd_add(a, _efdd_neg(b))


def _efdd_mul(a: _EFDD, b: _EFDD) -> _EFDD:
    """Un-clamped 106-bit exponent-factored double-double multiplication ``a * b``."""
    ah, al, ea, nza = a
    bh, bl, eb, nzb = b
    ph, pl = _dd_two_prod_norm(ah, bh)
    pl = pl + (ah * bl + al * bh)
    return _efdd_renorm(ph, pl, ea + eb, nza & nzb)


def _efdd_div(a: _EFDD, b: _EFDD) -> _EFDD:
    """Un-clamped 106-bit exponent-factored double-double division ``a / b`` (zero if ``~nzb``)."""
    ah, al, ea, nza = a
    bh, bl, eb, nzb = b
    safe_bh = torch.where(nzb, bh, torch.ones_like(bh))
    safe_bl = torch.where(nzb, bl, torch.zeros_like(bl))
    q1 = ah / safe_bh
    ph, pl = _dd_two_prod_norm(q1, safe_bh)
    pl = pl + q1 * safe_bl
    ph, pl = _dd_two_sum(ph, pl)
    rh, rl = _dd_add_norm(ah, al, -ph, -pl)
    q2 = (rh + rl) / safe_bh
    return _efdd_renorm(q1, q2, ea - eb, nza & nzb)


def _efdd_sqrt(a: _EFDD) -> _EFDD:
    """Un-clamped 106-bit exponent-factored double-double square root for non-negative ``a``."""
    ah, al, ea, nza = a
    is_odd = (ea & 1) != 0
    ah_e = torch.where(is_odd, ah * 2.0, ah)
    al_e = torch.where(is_odd, al * 2.0, al)
    ea_even = torch.where(is_odd, ea - 1, ea)
    safe_h = torch.where(nza, ah_e, torch.ones_like(ah_e))
    safe_l = torch.where(nza, al_e, torch.zeros_like(al_e))
    s = torch.sqrt(safe_h)
    ph, pl = _dd_two_prod_norm(s, s)
    rh, rl = _dd_add_norm(safe_h, safe_l, -ph, -pl)
    ds = (rh + rl) / (2.0 * s)
    return _efdd_renorm(s, ds, ea_even // 2, nza)


def _efdd_pairwise_sum_last_dim(vh: Tensor, vl: Tensor, ve: Tensor, vnz: Tensor) -> _EFDD:
    """Log-depth vectorized 106-bit ``EFDD`` pairwise tree sum along ``dim=-1`` (keepdim=True)."""
    ch, cl, ce, cnz = vh, vl, ve, vnz
    while int(ch.shape[-1]) > 1:
        m = int(ch.shape[-1])
        half = m // 2
        left = (
            ch.narrow(-1, 0, half),
            cl.narrow(-1, 0, half),
            ce.narrow(-1, 0, half),
            cnz.narrow(-1, 0, half),
        )
        right = (
            ch.narrow(-1, half, half),
            cl.narrow(-1, half, half),
            ce.narrow(-1, half, half),
            cnz.narrow(-1, half, half),
        )
        sh, sl, se, snz = _efdd_add(left, right)
        if m % 2 == 1:
            sh = torch.cat([sh, ch.narrow(-1, m - 1, 1)], dim=-1)
            sl = torch.cat([sl, cl.narrow(-1, m - 1, 1)], dim=-1)
            se = torch.cat([se, ce.narrow(-1, m - 1, 1)], dim=-1)
            snz = torch.cat([snz, cnz.narrow(-1, m - 1, 1)], dim=-1)
        ch, cl, ce, cnz = sh, sl, se, snz
    return ch, cl, ce, cnz


def _efdd_sum_last_dim_keepdim(a: _EFDD, *, nonnegative: bool = False) -> _EFDD:
    """Zero-sync exponent-banded 106-bit ``EFDD`` pairwise tree reduction along ``dim=-1``.

    Processes descending 36-bit exponent bands completely branchlessly via ``torch.where``
    (zero host syncs on CPU and CUDA, ``CUDAGraph``-safe) so massive opposing terms (e.g.
    ``[1e17, 1, -1e17]``, ``[1e300, 1e-300, -1e300]``, or ``D=64`` ``[1, 1e-20, ..., -1]``)
    cancel cleanly before lower-magnitude terms enter, leaving ``>= 70`` accurate bits
    (``<= 0.5`` FP64 ULP).
    """
    vh, vl, ve, vnz = a
    out_shape = (*vh.shape[:-1], 1)
    acc_h = torch.zeros(out_shape, device=vh.device, dtype=torch.float64)
    acc_l = torch.zeros(out_shape, device=vh.device, dtype=torch.float64)
    acc_e = torch.zeros(out_shape, device=vh.device, dtype=torch.int64)
    acc_nz = torch.zeros(out_shape, device=vh.device, dtype=torch.bool)
    if int(vh.shape[-1]) == 0 or vh.numel() == 0:
        return acc_h, acc_l, acc_e, acc_nz
    if int(vh.shape[-1]) == 1:
        return vh, vl, ve, vnz

    # Unconditionally split 106-bit `vl` limbs into independent normalized 53-bit terms along
    # dim=-1 (0 host syncs!) so every term in a 36-bit band spans <= 36 + 53 = 89 < 106 bits.
    has_lo = vnz & (vl != 0.0)
    z_in = torch.zeros_like(vh)
    ml, el = torch.frexp(torch.where(has_lo, vl, z_in))
    lnz = has_lo & (ml != 0.0)
    le = torch.where(lnz, ve + el.to(dtype=torch.int64), torch.zeros_like(ve))
    vh = torch.cat([vh, torch.where(lnz, ml, z_in)], dim=-1)
    ve = torch.cat([ve, le], dim=-1)
    vnz = torch.cat([vnz, lnz], dim=-1)

    rem_nz = vnz
    neg_sent = torch.full_like(ve, _EFDD_NEG_EXP_SENTINEL)
    z_f = torch.zeros_like(vh)
    z_e = torch.zeros_like(ve)
    # Non-negative sums (e.g. sum(x^2)) cannot cancel: 6 bands cover 6*37 = 222 > 160 + 53 bits.
    # Signed sums run up to 16 descending bands (exact for up to 10 full-cancellation clusters
    # plus 6 precision tail bands) followed by a residual fold, with 0 host syncs throughout.
    n_terms = int(vh.shape[-1])
    max_passes = min(n_terms, 6 if nonnegative else 16)
    for _ in range(max_passes):
        has_rem = rem_nz.any(dim=-1, keepdim=True)
        e_top = torch.where(rem_nz, ve, neg_sent).amax(dim=-1, keepdim=True)
        row_active = has_rem & ((~acc_nz) | (e_top >= acc_e - _EFDD_STOP_GAP))
        in_band = row_active & rem_nz & (ve >= e_top - _EFDD_BAND_WIDTH)
        bh, bl, be, bnz = _efdd_pairwise_sum_last_dim(
            torch.where(in_band, vh, z_f),
            z_f,
            torch.where(in_band, ve, z_e),
            in_band,
        )
        next_acc = _efdd_add((acc_h, acc_l, acc_e, acc_nz), (bh, bl, be, bnz))
        acc_h, acc_l, acc_e, acc_nz = _efdd_where(
            row_active, next_acc, (acc_h, acc_l, acc_e, acc_nz)
        )
        rem_nz = rem_nz & (~in_band)

    if (not nonnegative) and (n_terms > max_passes):
        has_rem = rem_nz.any(dim=-1, keepdim=True)
        e_top = torch.where(rem_nz, ve, neg_sent).amax(dim=-1, keepdim=True)
        row_active = has_rem & ((~acc_nz) | (e_top >= acc_e - _EFDD_STOP_GAP))
        rem_band = row_active & rem_nz
        bh, bl, be, bnz = _efdd_pairwise_sum_last_dim(
            torch.where(rem_band, vh, z_f),
            z_f,
            torch.where(rem_band, ve, z_e),
            rem_band,
        )
        next_acc = _efdd_add((acc_h, acc_l, acc_e, acc_nz), (bh, bl, be, bnz))
        acc_h, acc_l, acc_e, acc_nz = _efdd_where(
            row_active, next_acc, (acc_h, acc_l, acc_e, acc_nz)
        )
    return acc_h, acc_l, acc_e, acc_nz


def _efdd_to_fp64(a: _EFDD) -> Tensor:
    """Single final rounding + ``ldexp`` conversion from un-clamped ``EFDD`` to IEEE FP64."""
    ah, al, ea, nza = a
    val = ah + al
    exp_clamped = ea.clamp(min=-2000, max=2000).to(dtype=torch.int32)
    return torch.where(nza, torch.ldexp(val, exp_clamped), torch.zeros_like(ah))


def _validate_rmsnorm_args(x: Any, weight: Any, eps: Any) -> float:
    """Fail-closed validation of ``(x, weight, eps)`` and ``#1934`` pure IEEE FP32 runtime."""
    x_t = _assert_ieee_fp32_or_fp64_tensor(x, "x")
    w_t = _assert_ieee_fp32_or_fp64_tensor(weight, "weight")
    assert_strict_ieee_fp32_runtime(x_t.device)
    if w_t.device != x_t.device:
        assert_strict_ieee_fp32_runtime(w_t.device)
    if isinstance(eps, (bool, np.bool_)) or not isinstance(
        eps, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"eps must be a finite real float >= 0, got {type(eps).__name__}")
    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f < 0.0:
        raise ValueError(f"eps must be finite >= 0.0, got {eps!r}")
    if x_t.ndim < 1:
        raise ValueError(f"_fp64_safe_rmsnorm requires x.ndim >= 1, got shape {tuple(x_t.shape)}")
    if w_t.ndim != 1 or int(w_t.shape[0]) != int(x_t.shape[-1]):
        raise ValueError(f"weight shape {tuple(w_t.shape)} must equal ({int(x_t.shape[-1])},)")
    return eps_f


class _FP64SafeRMSNormFn(torch.autograd.Function):
    """Cancellation-free un-clamped 106-bit ``EFDD`` RMSNorm autograd function (``CX-CIDS-1``)."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, weight: Tensor, eps: float) -> Tensor:
        eps_f = _validate_rmsnorm_args(x, weight, eps)
        if (
            x.is_cuda
            and weight.is_cuda
            and x.device == weight.device
            and x.dtype == torch.float32
            and weight.dtype == torch.float32
            and x.numel() > 0
            and int(x.shape[-1]) > 0
        ):
            from mars_titan.v15.kernels.triton_v15_wave3_kernels import (
                _HAS_TRITON,
                _triton_fp64_safe_rmsnorm_fwd_raw,
            )

            if _HAS_TRITON:
                out, x_c, w_c, r_hi, r_lo, nsq_hi, nsq_lo, row_flags = (
                    _triton_fp64_safe_rmsnorm_fwd_raw(x, weight, eps_f, out_dtype=torch.float64)
                )
                ctx.use_triton = True
                ctx.save_for_backward(x_c, w_c, r_hi, r_lo, nsq_hi, nsq_lo, row_flags)
                ctx.eps = eps_f
                ctx.x_shape = tuple(x.shape)
                ctx.x_dtype = x.dtype
                ctx.w_dtype = weight.dtype
                ctx.w_device = weight.device
                return out

        ctx.use_triton = False
        x64 = x.to(dtype=torch.float64)
        w64 = weight.to(device=x.device, dtype=torch.float64)

        row_x_nan = torch.isnan(x64).any(dim=-1, keepdim=True)
        row_x_inf = torch.isinf(x64).any(dim=-1, keepdim=True) & (~row_x_nan)
        row_x_nonfin = row_x_nan | row_x_inf
        w_nonfin = ~torch.isfinite(w64)

        x_fin = torch.where(row_x_nonfin, torch.zeros_like(x64), x64)
        w_fin = torch.where(w_nonfin, torch.zeros_like(w64), w64)

        x_ef = _efdd_from_fp64(x_fin)
        w_ef = _efdd_from_fp64(w_fin)
        nsq_ef = _efdd_sum_last_dim_keepdim(_efdd_mul(x_ef, x_ef), nonnegative=True)
        d_ef = _efdd_from_scalar(float(int(x64.shape[-1])), x64)
        mean_sq_ef = _efdd_div(nsq_ef, d_ef)
        if eps_f > 0.0:
            eps_ef = _efdd_from_scalar(eps_f, x64)
            rms_sq_ef = _efdd_add(mean_sq_ef, eps_ef)
        else:
            rms_sq_ef = mean_sq_ef
        r_ef = _efdd_sqrt(rms_sq_ef)
        has_denom = r_ef[3]

        z_out = torch.zeros_like(x64)
        out = torch.where(
            has_denom,
            _efdd_to_fp64(_efdd_div(_efdd_mul(x_ef, w_ef), r_ef)),
            z_out,
        )
        # Pure branchless IEEE-754 non-finite propagation (0 host syncs, 0-ULP parity!)
        norm_fin = torch.where(has_denom, _efdd_to_fp64(_efdd_div(x_ef, r_ef)), z_out)
        out = torch.where((~row_x_nonfin) & w_nonfin, norm_fin * w64, out)
        nan_like = torch.full_like(x64, float("nan"))
        inf_norm = torch.where(
            torch.isinf(x64),
            nan_like,
            torch.copysign(z_out, x64),
        )
        out = torch.where(row_x_inf, inf_norm * w64, out)
        out = torch.where(row_x_nan, nan_like, out)

        ctx.save_for_backward(
            x64,
            w64,
            x_fin,
            w_fin,
            row_x_nan,
            row_x_inf,
            nsq_ef[0],
            nsq_ef[1],
            nsq_ef[2],
            nsq_ef[3],
            rms_sq_ef[0],
            rms_sq_ef[1],
            rms_sq_ef[2],
            rms_sq_ef[3],
            r_ef[0],
            r_ef[1],
            r_ef[2],
            r_ef[3],
        )
        ctx.eps = eps_f
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        ctx.w_device = weight.device
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, Tensor | None, None]:
        grad_t = _assert_ieee_fp32_or_fp64_tensor(grad_out, "grad_out")
        assert_strict_ieee_fp32_runtime(grad_t.device)
        if getattr(ctx, "use_triton", False):
            from mars_titan.v15.kernels.triton_v15_wave3_kernels import (
                _triton_fp64_safe_rmsnorm_bwd_raw,
            )

            x_c, w_c, r_hi, r_lo, nsq_hi, nsq_lo, row_flags = ctx.saved_tensors
            if tuple(grad_t.shape) != tuple(ctx.x_shape):
                raise ValueError(
                    f"grad_out shape {tuple(grad_t.shape)} must match x shape {tuple(ctx.x_shape)}"
                )
            grad_x, grad_w = _triton_fp64_safe_rmsnorm_bwd_raw(
                x_c,
                w_c,
                grad_t,
                r_hi,
                r_lo,
                nsq_hi,
                nsq_lo,
                row_flags,
                float(ctx.eps),
                ctx.x_shape,
                need_dx=bool(ctx.needs_input_grad[0]),
                need_dw=bool(ctx.needs_input_grad[1]),
                x_dtype=ctx.x_dtype,
                w_dtype=ctx.w_dtype,
                w_device=ctx.w_device,
            )
            return grad_x, grad_w, None
        (
            x64,
            w64,
            x_fin,
            w_fin,
            row_x_nan,
            row_x_inf,
            nsq_h,
            nsq_l,
            nsq_e,
            nsq_nz,
            rsq_h,
            rsq_l,
            rsq_e,
            rsq_nz,
            r_h,
            r_l,
            r_e,
            r_nz,
        ) = ctx.saved_tensors
        g64 = grad_t.to(device=x64.device, dtype=torch.float64)
        if g64.shape != x64.shape:
            raise ValueError(
                f"grad_out shape {tuple(g64.shape)} must match x shape {tuple(x64.shape)}"
            )
        eps_f = float(ctx.eps)
        d_int = int(x64.shape[-1])
        if d_int == 0 or x64.numel() == 0:
            gx_empty = (
                torch.zeros(x64.shape, device=x64.device, dtype=ctx.x_dtype)
                if ctx.needs_input_grad[0]
                else None
            )
            gw_empty = (
                torch.zeros(w64.shape, device=ctx.w_device, dtype=ctx.w_dtype)
                if ctx.needs_input_grad[1]
                else None
            )
            return gx_empty, gw_empty, None
        nsq_ef: _EFDD = (nsq_h, nsq_l, nsq_e, nsq_nz)
        rms_sq_ef: _EFDD = (rsq_h, rsq_l, rsq_e, rsq_nz)
        r_ef: _EFDD = (r_h, r_l, r_e, r_nz)
        has_x = nsq_nz
        has_denom = r_nz
        row_x_nonfin = row_x_nan | row_x_inf

        g_nonfin = ~torch.isfinite(g64)
        g_fin = torch.where(g_nonfin, torch.zeros_like(g64), g64)
        x_ef = _efdd_from_fp64(x_fin)
        g_ef = _efdd_from_fp64(g_fin)

        grad_x: Tensor | None = None
        grad_w: Tensor | None = None

        if ctx.needs_input_grad[0]:
            w_ef = _efdd_from_fp64(w_fin)
            u_ef = _efdd_mul(g_ef, w_ef)
            direct_ef = _efdd_div(u_ef, r_ef)
            z_f = torch.zeros_like(x64)
            z_e = torch.zeros_like(x_ef[2])
            z_b = torch.zeros_like(x_ef[3])
            zero_ef: _EFDD = (z_f, z_f, z_e, z_b)

            if d_int == 1:
                if eps_f > 0.0:
                    eps_ef = _efdd_from_scalar(eps_f, x64)
                    r3_ef = _efdd_mul(r_ef, rms_sq_ef)
                    rad_1d = _efdd_div(_efdd_mul(eps_ef, u_ef), r3_ef)
                    gx_ef = _efdd_where(has_x, rad_1d, direct_ef)
                else:
                    gx_ef = zero_ef
            else:
                # 1) Multi-band 106-bit exact dot(u, x) and Direct EFDD projection:
                #    u_perp_dir[j] = (u_j * ||x||^2 - x_j * dot(u, x)) / ||x||^2
                dot_ef = _efdd_sum_last_dim_keepdim(_efdd_mul(u_ef, x_ef))
                t1_ef = _efdd_mul(u_ef, nsq_ef)
                t2_ef = _efdd_mul(x_ef, dot_ef)
                num_dir_ef = _efdd_sub(t1_ef, t2_ef)
                u_perp_dir_ef = _efdd_div(num_dir_ef, nsq_ef)

                # 2) Un-clamped 106-bit Lagrange EFDD anchored at k = argmax |x|:
                #    d_j = u_j * x_k - u_k * x_j   (eliminates ||x||^2 tail loss on u || x)
                #    u_perp_lag[k] = (-sum_{j!=k} x_j * d_j) / ||x||^2
                #    u_perp_lag[j] = d_j / x_k + (x_j / x_k) * u_perp_lag[k]
                dom_idx = x_fin.abs().argmax(dim=-1, keepdim=True)
                is_dom = torch.zeros_like(x64, dtype=torch.bool).scatter_(-1, dom_idx, True)
                xk_ef: _EFDD = (
                    torch.gather(x_ef[0], -1, dom_idx).expand_as(x64),
                    torch.gather(x_ef[1], -1, dom_idx).expand_as(x64),
                    torch.gather(x_ef[2], -1, dom_idx).expand_as(x64),
                    torch.gather(x_ef[3], -1, dom_idx).expand_as(x64),
                )
                uk_ef: _EFDD = (
                    torch.gather(u_ef[0], -1, dom_idx).expand_as(x64),
                    torch.gather(u_ef[1], -1, dom_idx).expand_as(x64),
                    torch.gather(u_ef[2], -1, dom_idx).expand_as(x64),
                    torch.gather(u_ef[3], -1, dom_idx).expand_as(x64),
                )
                dj_raw = _efdd_sub(_efdd_mul(u_ef, xk_ef), _efdd_mul(uk_ef, x_ef))
                dj_ef = _efdd_where(is_dom, zero_ef, dj_raw)
                xd_ef = _efdd_neg(_efdd_mul(x_ef, dj_ef))
                xd_sum_ef = _efdd_sum_last_dim_keepdim(xd_ef)
                upk_ef = _efdd_div(xd_sum_ef, nsq_ef)

                dj_over_xk = _efdd_div(dj_ef, xk_ef)
                xj_over_xk = _efdd_div(x_ef, xk_ef)
                scaled_pk = _efdd_mul(xj_over_xk, upk_ef)
                u_perp_lag_nd = _efdd_add(dj_over_xk, scaled_pk)
                upk_b: _EFDD = (
                    upk_ef[0].expand_as(x64),
                    upk_ef[1].expand_as(x64),
                    upk_ef[2].expand_as(x64),
                    upk_ef[3].expand_as(x64),
                )
                u_perp_lag_ef = _efdd_where(is_dom, upk_b, u_perp_lag_nd)

                # Choose whichever exact identity has smaller cancellation term scale:
                # - Direct wins when dot(u, x) cancels (e.g. g=[1e17, 1, -1e17], [1e8, -1e8, 1e-10])
                # - Lagrange wins when u aligns with x across huge scales (e.g. x=[1e10, 1e-20])
                neg_s = torch.full_like(x_ef[2], _EFDD_NEG_EXP_SENTINEL)
                e_t1 = torch.where(t1_ef[3], t1_ef[2], neg_s)
                e_t2 = torch.where(t2_ef[3], t2_ef[2], neg_s)
                e_dir_num_max = torch.maximum(e_t1, e_t2)
                e_dir_res = torch.where(num_dir_ef[3], num_dir_ef[2], neg_s)
                both_dir_nz = t1_ef[3] & t2_ef[3]
                loss_dir_gt_40 = both_dir_nz & ((~num_dir_ef[3]) | (e_dir_num_max - e_dir_res > 40))

                e_scale_dir = torch.maximum(
                    torch.where(u_ef[3], u_ef[2], neg_s),
                    torch.where(
                        x_ef[3] & dot_ef[3] & nsq_ef[3],
                        x_ef[2] + dot_ef[2] - nsq_ef[2],
                        neg_s,
                    ),
                )
                e_scale_lag_nd = torch.maximum(
                    torch.where(dj_over_xk[3], dj_over_xk[2], neg_s),
                    torch.where(scaled_pk[3], scaled_pk[2], neg_s),
                )
                e_scale_lag = torch.where(
                    is_dom, torch.where(upk_b[3], upk_b[2], neg_s), e_scale_lag_nd
                )
                use_lag = has_x & (loss_dir_gt_40 & (is_dom | (e_scale_lag < e_scale_dir)))
                u_perp_ef = _efdd_where(use_lag, u_perp_lag_ef, u_perp_dir_ef)
                perp_ef = _efdd_div(u_perp_ef, r_ef)
                perp_ef = _efdd_where(has_x & (x_fin != 0.0), perp_ef, direct_ef)

                if eps_f > 0.0:
                    eps_ef = _efdd_from_scalar(eps_f, x64)
                    r3_ef = _efdd_mul(r_ef, rms_sq_ef)
                    rad_coeff = _efdd_div(_efdd_mul(eps_ef, dot_ef), _efdd_mul(r3_ef, nsq_ef))
                    rad_ef = _efdd_where(has_x, _efdd_mul(rad_coeff, x_ef), zero_ef)
                    # Combine perp + radial inside un-clamped EFDD BEFORE single final ldexp!
                    gx_split_ef = _efdd_add(perp_ef, rad_ef)
                    # When eps >= mean(x^2), use un-split Jacobian u_j/r - dot(u,x)*x_j/(D*r^3)
                    # so tiny-x / huge-eps rows (e.g. x=[1e-20,1e-20], eps=1) avoid perp+rad
                    # cancellation across arbitrarily wide exponent spans!
                    d_ef = _efdd_from_scalar(float(d_int), x64)
                    mean_sq_ef = _efdd_div(nsq_ef, d_ef)
                    eps_dominates = (~mean_sq_ef[3]) | (eps_ef[2] >= mean_sq_ef[2])
                    sub_term_ef = _efdd_div(_efdd_mul(dot_ef, x_ef), _efdd_mul(d_ef, r3_ef))
                    gx_epsdom_ef = _efdd_sub(direct_ef, sub_term_ef)
                    gx_ef = _efdd_where(eps_dominates, gx_epsdom_ef, gx_split_ef)
                else:
                    gx_ef = perp_ef

            gx64 = torch.where(has_denom, _efdd_to_fp64(gx_ef), torch.zeros_like(x64))

            # IEEE-754 non-finite propagation (never silently zero NaN / ±Inf rows!)
            w_is_nan = torch.isnan(w64)
            w_is_inf = torch.isinf(w64)
            g_is_nan = torch.isnan(g64)
            g_is_inf = torch.isinf(g64)
            gw_nan = g_is_nan | w_is_nan | (g_is_inf & (w64 == 0.0)) | (w_is_inf & (g64 == 0.0))
            gw_inf = (
                (g_is_inf & torch.isfinite(w64) & (w64 != 0.0))
                | (w_is_inf & torch.isfinite(g64) & (g64 != 0.0))
                | (g_is_inf & w_is_inf)
            )
            row_gw_nan = gw_nan.any(dim=-1, keepdim=True)
            row_gw_inf = gw_inf.any(dim=-1, keepdim=True)
            nan_like_x = torch.full_like(x64, float("nan"))
            inf_signed = torch.copysign(torch.full_like(x64, float("inf")), g64) * (
                torch.copysign(torch.ones_like(w64), w64)
            )
            zero_x_inf_mask = (~row_x_nonfin) & (~row_gw_nan) & (~has_x) & has_denom & gw_inf
            gx64 = torch.where(zero_x_inf_mask, inf_signed, gx64)
            if d_int == 1 and eps_f > 0.0:
                d1_inf_mask = (~row_x_nonfin) & (~row_gw_nan) & has_x & gw_inf
                gx64 = torch.where(d1_inf_mask, inf_signed, gx64)
            else:
                coupled_inf = (~row_x_nonfin) & (~row_gw_nan) & row_gw_inf & (has_x | ~has_denom)
                gx64 = torch.where(coupled_inf, nan_like_x, gx64)
            row_force_nan = row_x_nonfin | row_gw_nan
            gx64 = torch.where(row_force_nan, nan_like_x, gx64)
            grad_x = gx64.to(dtype=ctx.x_dtype)

        if ctx.needs_input_grad[1]:
            z_wf = torch.zeros_like(x64)
            z_we = torch.zeros_like(x_ef[2])
            z_wb = torch.zeros_like(x_ef[3])
            zero_w_ef: _EFDD = (z_wf, z_wf, z_we, z_wb)
            fin_entry = (~row_x_nonfin) & (~g_nonfin)
            gw_row_ef = _efdd_where(
                has_denom & fin_entry,
                _efdd_div(_efdd_mul(g_ef, x_ef), r_ef),
                zero_w_ef,
            )
            if x64.ndim > 1:
                gw_flat_t: _EFDD = (
                    gw_row_ef[0].reshape(-1, d_int).transpose(0, 1).contiguous(),
                    gw_row_ef[1].reshape(-1, d_int).transpose(0, 1).contiguous(),
                    gw_row_ef[2].reshape(-1, d_int).transpose(0, 1).contiguous(),
                    gw_row_ef[3].reshape(-1, d_int).transpose(0, 1).contiguous(),
                )
                gw_red_ef = _efdd_sum_last_dim_keepdim(gw_flat_t)
                gw64 = _efdd_to_fp64(gw_red_ef).squeeze(-1)
            else:
                gw64 = _efdd_to_fp64(gw_row_ef)

            # Pure branchless IEEE-754 non-finite weight-gradient accumulation (0 host syncs!)
            nan_like_w = torch.full_like(x64, float("nan"))
            norm_fin = torch.where(has_denom, _efdd_to_fp64(_efdd_div(x_ef, r_ef)), z_wf)
            nonfin_contrib = torch.where((~row_x_nonfin) & g_nonfin, g64 * norm_fin, z_wf)
            inf_norm = torch.where(torch.isinf(x64), nan_like_w, torch.copysign(z_wf, x64))
            nonfin_contrib = torch.where(row_x_inf, g64 * inf_norm, nonfin_contrib)
            nonfin_contrib = torch.where(row_x_nan, nan_like_w, nonfin_contrib)
            has_nf_entry = g_nonfin | row_x_inf | row_x_nan
            if nonfin_contrib.ndim > 1:
                red_dims = tuple(range(nonfin_contrib.ndim - 1))
                nonfin_contrib = nonfin_contrib.sum(dim=red_dims)
                has_nf_col = has_nf_entry.any(dim=red_dims)
            else:
                has_nf_col = has_nf_entry
            gw64 = torch.where(has_nf_col, gw64 + nonfin_contrib, gw64)
            grad_w = gw64.to(device=ctx.w_device, dtype=ctx.w_dtype)

        return grad_x, grad_w, None


def _fp64_safe_rmsnorm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    """Overflow/underflow-safe, cancellation-free RMSNorm via upward 106-bit ``EFDD`` autograd."""
    eps_f = _validate_rmsnorm_args(x, weight, eps)
    if x.numel() == 0:
        out_empty = (x.to(dtype=torch.float64) * 0.0) + (
            weight.to(device=x.device, dtype=torch.float64).sum() * 0.0
        )
        if out_empty.requires_grad and torch.is_grad_enabled():

            def _guard_empty_grad(grad: Tensor) -> Tensor:
                g_t = _assert_ieee_fp32_or_fp64_tensor(grad, "grad_out")
                assert_strict_ieee_fp32_runtime(g_t.device)
                return g_t

            out_empty.register_hook(_guard_empty_grad)
        return out_empty
    out = _FP64SafeRMSNormFn.apply(x, weight, eps_f)
    if not isinstance(out, Tensor):
        raise TypeError(f"Expected Tensor from _FP64SafeRMSNormFn, got {type(out).__name__}")
    return out


# ---------------------------------------------------------------------------
# Pure-Vectorized Upward FP64 Primitives (Zero Warnings, Exact Causality)
# ---------------------------------------------------------------------------


def _masked_median_last_dim_fp64(values: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
    """Compute exact statistical median along last dim ignoring invalid slots (zero warnings).

    Returns ``(median_fp64, valid_count_i64)``. Positions with ``valid_count == 0`` return ``0.0``.
    Executes strictly inside ``torch.no_grad()`` so no discrete ``torch.sort`` enters autograd.
    """
    with torch.no_grad():
        count = valid.sum(dim=-1)
        inf_fill = torch.full_like(values, float("inf"))
        filled = torch.where(valid, values, inf_fill)
        sorted_vals, _ = torch.sort(filled, dim=-1)
        safe_count = count.clamp(min=1)
        idx_lo = ((safe_count - 1) // 2).unsqueeze(-1)
        idx_hi = (safe_count // 2).unsqueeze(-1)
        v_lo = torch.gather(sorted_vals, -1, idx_lo).squeeze(-1)
        v_hi = torch.gather(sorted_vals, -1, idx_hi).squeeze(-1)
        med = torch.where(count >= 1, 0.5 * (v_lo + v_hi), torch.zeros_like(v_lo))
        return med, count


def _masked_mad_sigma_last_dim_fp64(
    values: Tensor,
    valid: Tensor,
    *,
    scale_floor: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute exact causal ``(median, robust_sigma, valid_count)`` along last dim in FP64.

    Uses ``1.482602218505602 * MAD``; if ``MAD == 0`` on flat/quantized segments, falls back to
    causal mean absolute deviation (``sqrt(pi/2) * mean(|x - med|)``) floored at ``scale_floor``.
    """
    with torch.no_grad():
        med, count = _masked_median_last_dim_fp64(values, valid)
        abs_dev = (values - med.unsqueeze(-1)).abs()
        mad, _ = _masked_median_last_dim_fp64(abs_dev, valid)
        sigma = mad * MAD_TO_SIGMA
        # Fallback when median absolute deviation vanishes due to repeated ticks
        mean_abs_dev = torch.where(valid, abs_dev, torch.zeros_like(abs_dev)).sum(dim=-1) / (
            count.clamp(min=1).to(dtype=torch.float64)
        )
        sigma_fallback = mean_abs_dev * math.sqrt(0.5 * math.pi)
        sigma = torch.where(sigma > scale_floor, sigma, torch.maximum(sigma, sigma_fallback))
        sigma = sigma.clamp(min=scale_floor)
        return med, sigma, count


def _causal_trailing_windows(
    x: Tensor,
    valid: Tensor,
    *,
    window: int,
    exclude_current: bool,
) -> tuple[Tensor, Tensor]:
    """Build strictly causal rolling windows ``(M, T, window)`` using zero future observations.

    - ``exclude_current=True``: slot ``t`` sees strictly ``[t - window .. t - 1]``.
    - ``exclude_current=False``: slot ``t`` sees strictly ``[t - window + 1 .. t]``.
    """
    m_batch, t_len = x.shape
    zeros_pad_val = torch.zeros((m_batch, window), dtype=x.dtype, device=x.device)
    false_pad_mask = torch.zeros((m_batch, window), dtype=torch.bool, device=x.device)

    if exclude_current:
        x_pad = torch.cat((zeros_pad_val, x), dim=-1)[:, : t_len + window - 1]
        v_pad = torch.cat((false_pad_mask, valid), dim=-1)[:, : t_len + window - 1]
    else:
        x_pad = torch.cat((zeros_pad_val[:, : window - 1], x), dim=-1)
        v_pad = torch.cat((false_pad_mask[:, : window - 1], valid), dim=-1)

    return x_pad.unfold(-1, window, 1), v_pad.unfold(-1, window, 1)


def compute_causal_savitzky_golay_kernels_fp64(
    window: int,
    *,
    poly_order: int = 2,
    exp_decay: float = 0.92,
) -> np.ndarray:
    """Compute exact one-sided causal Savitzky-Golay FIR filter bank ``(p+1, L)`` in FP64.

    Evaluates the backward exponentially-weighted polynomial regression
    ``q(tau) = c_0 + c_1 * tau + 0.5 * c_2 * tau^2`` at the right endpoint ``tau = 0`` (current
    bar ``t``) over strictly past/present lags ``tau in {-(L-1), ..., -1, 0}``.
    Satisfies exact polynomial reproduction ``H @ V == I_{p+1}`` (zero phase lag on constants,
    linear ramps, and parabolas when ``p == 2``).
    """
    w_len = _require_strict_int(window, "window", min_value=1)
    p_ord = _require_strict_int(poly_order, "poly_order", min_value=0)
    if p_ord > 2:
        raise ValueError(f"poly_order must be in {{0, 1, 2}}, got {p_ord}")
    if p_ord >= w_len:
        raise ValueError(f"poly_order ({p_ord}) must be < window ({w_len})")
    gamma = _require_finite_float(
        exp_decay, "exp_decay", min_value=_MIN_SG_EXP_DECAY, max_value=1.0
    )

    tau = np.arange(-(w_len - 1), 1, dtype=np.float64)
    cols = [np.ones(w_len, dtype=np.float64)]
    if p_ord >= 1:
        cols.append(tau)
    if p_ord >= 2:
        cols.append(0.5 * (tau * tau))
    v_mat = np.column_stack(cols)
    weights = np.power(gamma, np.arange(w_len - 1, -1, -1, dtype=np.float64))
    sqrt_w = np.sqrt(weights)
    vw = v_mat * sqrt_w[:, None]
    # Reduced QR solve on W^{1/2} V avoids condition squaring of normal equations!
    q_mat, r_mat = np.linalg.qr(vw, mode="reduced")
    diag_r = np.abs(np.diag(r_mat))
    if not bool(np.all(np.isfinite(diag_r))) or float(np.min(diag_r)) <= 1e-12 * max(
        float(np.max(diag_r)), 1.0
    ):
        raise ValueError(
            f"Ill-conditioned Savitzky-Golay basis for window={w_len}, poly_order={p_ord}, "
            f"exp_decay={gamma}"
        )
    h_mat = np.linalg.solve(r_mat, q_mat.T * sqrt_w[None, :])
    if not bool(np.all(np.isfinite(h_mat))):
        raise ValueError(
            f"Non-finite Savitzky-Golay kernel for window={w_len}, poly_order={p_ord}, "
            f"exp_decay={gamma}"
        )
    poly_err = float(np.max(np.abs(h_mat @ v_mat - np.eye(p_ord + 1, dtype=np.float64))))
    if not math.isfinite(poly_err) or poly_err > 1e-8:
        raise ValueError(
            f"Savitzky-Golay polynomial reproduction residual {poly_err:.3e} > 1e-8 "
            f"(window={w_len}, poly_order={p_ord}, exp_decay={gamma})"
        )
    return np.ascontiguousarray(h_mat, dtype=np.float64)


_SG_CONV_KERNEL_CACHE: dict[tuple[str, int, int, float], tuple[Tensor, Tensor, Tensor]] = {}
_SG_CONV_CACHE_MAXSIZE: int = 256


def _get_cached_sg_conv_kernels_fp64(
    device: torch.device,
    window: int,
    poly_order: int,
    exp_decay: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return cached ``(fir_w [3,1,W], moment_w [5,1,W], rhs_w [3,1,W])`` in FP64 on ``device``."""
    key = (str(device), int(window), int(poly_order), float(exp_decay))
    cached = _SG_CONV_KERNEL_CACHE.get(key)
    if cached is not None and not any(t.is_inference() for t in cached):
        return cached
    p_eff = min(int(poly_order), int(window) - 1)
    h_np = compute_causal_savitzky_golay_kernels_fp64(window, poly_order=p_eff, exp_decay=exp_decay)
    h_pad = np.zeros((3, window), dtype=np.float64)
    h_pad[: h_np.shape[0], :] = h_np

    l_scale = float(max(window - 1, 1))
    tau = np.arange(-(window - 1), 1, dtype=np.float64)
    u = tau / l_scale
    if exp_decay >= 1.0:
        w_vec = np.ones(window, dtype=np.float64)
    else:
        lag = np.arange(window - 1, -1, -1, dtype=np.float64)
        w_vec = np.exp(math.log(exp_decay) * lag)
    u2 = u * u
    m_np = np.stack((w_vec, w_vec * u, w_vec * u2, w_vec * u2 * u, w_vec * u2 * u2), axis=0)
    r_np = np.stack((w_vec, w_vec * u, w_vec * u2), axis=0)
    with torch.inference_mode(False), torch.no_grad():
        fir_w = torch.from_numpy(h_pad).to(device=device, dtype=torch.float64).unsqueeze(1)
        moment_w = torch.from_numpy(np.ascontiguousarray(m_np)).to(
            device=device, dtype=torch.float64
        )
        rhs_w = torch.from_numpy(np.ascontiguousarray(r_np)).to(device=device, dtype=torch.float64)
        val = (fir_w, moment_w.unsqueeze(1), rhs_w.unsqueeze(1))
    if len(_SG_CONV_KERNEL_CACHE) >= _SG_CONV_CACHE_MAXSIZE:
        _SG_CONV_KERNEL_CACHE.pop(next(iter(_SG_CONV_KERNEL_CACHE)))
    _SG_CONV_KERNEL_CACHE[key] = val
    return val


def _apply_causal_sg_bank_fp64(
    y: Tensor,
    valid: Tensor,
    *,
    window: int,
    poly_order: int,
    exp_decay: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Apply exact causal one-sided Savitzky-Golay filter bank to ``(M, T)`` in FP64.

    Zero-sync vectorized ``F.conv1d`` FIR bank + analytical scaled-Vandermonde ``3x3``/``2x2``/
    ``1x1`` Cramer masked WLS solver (with exact shifted-QR fallback only for extreme exponential
    weight underflow or near-singular masked patterns). Preserves strict causality, ``0.000e+00``
    cross-row FM-8 isolation, and double-``where`` finite autograd on every masked/absent bar.

    Returns ``(level, slope, curvature)`` each of shape ``(M, T)`` in ``torch.float64``.
    """
    m_batch, t_len = y.shape
    device = y.device
    if m_batch == 0 or t_len == 0:
        z = torch.zeros((m_batch, t_len), dtype=torch.float64, device=device)
        return z, z.clone(), z.clone()

    y_clean = torch.where(valid, y, torch.zeros_like(y))
    w_eff_len = int(window)
    p_eff = min(int(poly_order), 2)
    extreme_decay = exp_decay < 1.0 and ((w_eff_len - 1) * (-math.log(exp_decay)) >= 300.0)

    if not extreme_decay:
        fir_w, moment_w, rhs_w = _get_cached_sg_conv_kernels_fp64(
            device, w_eff_len, p_eff, float(exp_decay)
        )
        pad_l = w_eff_len - 1
        y_pad = F.pad(y_clean.unsqueeze(1), (pad_l, 0), value=0.0)

        # Steady-state exact precomputed QR FIR weights (t >= W - 1) via single fused F.conv1d
        with torch.no_grad():
            v_f64 = valid.to(dtype=torch.float64)
            v_pad = F.pad(v_f64.unsqueeze(1), (pad_l, 0), value=0.0)
            cnt_all = F.conv1d(
                v_pad,
                torch.ones((1, 1, w_eff_len), dtype=torch.float64, device=device),
            ).squeeze(1)
            full_win = cnt_all >= float(w_eff_len) - 0.5
            # Check if every steady-state bar is full-valid without sync on capturing CUDA stream
            is_capturing = device.type == "cuda" and torch.cuda.is_current_stream_capturing()

        # Check all-valid fast path on steady-state + analytical Cramer for prefix/incomplete bars
        if not is_capturing and bool(valid.all().item()):
            # Exact FIR steady-state + exact QR prefix kernels for 0-ULP drift even at large offsets
            level = torch.zeros((m_batch, t_len), dtype=torch.float64, device=device)
            slope = torch.zeros((m_batch, t_len), dtype=torch.float64, device=device)
            curv = torch.zeros((m_batch, t_len), dtype=torch.float64, device=device)
            prefix_end = min(t_len, w_eff_len - 1)
            for t_idx in range(prefix_end):
                l_cur = t_idx + 1
                h_k, _, _ = _get_cached_sg_conv_kernels_fp64(
                    device, l_cur, min(p_eff, l_cur - 1), float(exp_decay)
                )
                h2 = h_k.squeeze(1)  # (3, l_cur)
                y_seg = y_clean[:, :l_cur]
                out_p = torch.matmul(y_seg, h2.t())  # (M, 3)
                level[:, t_idx] = out_p[:, 0]
                slope[:, t_idx] = out_p[:, 1]
                curv[:, t_idx] = out_p[:, 2]
            if t_len >= w_eff_len:
                fir_out = F.conv1d(y_clean.unsqueeze(1), fir_w)  # (M, 3, t_steady)
                level[:, w_eff_len - 1 :] = fir_out[:, 0, :]
                slope[:, w_eff_len - 1 :] = fir_out[:, 1, :]
                curv[:, w_eff_len - 1 :] = fir_out[:, 2, :]
            return level, slope, curv

        # General masked / prefix / capturing path: 2 fused F.conv1d calls + zero-sync 3x3 Cramer!
        with torch.no_grad():
            mom = F.conv1d(v_pad, moment_w)  # (M, 5, T)
            m0, m1, m2, m3, m4 = mom[:, 0], mom[:, 1], mom[:, 2], mom[:, 3], mom[:, 4]
            ones = torch.ones_like(m0)
            zeros = torch.zeros_like(m0)
            l_scale = float(max(w_eff_len - 1, 1))
            inv_l = 1.0 / l_scale
            inv_l2 = 2.0 / (l_scale * l_scale)

            # Symmetric 3x3 cofactors (scale-invariant conditioning ratio det3 / (m0*m2*m4))
            c00 = m2 * m4 - m3 * m3
            c01 = m2 * m3 - m1 * m4
            c02 = m1 * m3 - m2 * m2
            c11 = m0 * m4 - m2 * m2
            c12 = m1 * m2 - m0 * m3
            c22 = m0 * m2 - m1 * m1
            det3 = m0 * c00 + m1 * c01 + m2 * c02
            scale3 = (m0 * m2 * m4).clamp(min=1e-300)
            ok3 = (
                (cnt_all >= 2.5)
                & (p_eff >= 2)
                & (m0 > 1e-250)
                & (m2 > 0.0)
                & (m4 > 0.0)
                & (det3.abs() > 1e-10 * scale3)
                & torch.isfinite(det3)
            )
            inv_d3 = torch.where(ok3, ones / torch.where(ok3, det3, ones), zeros)

            # Symmetric 2x2 cofactors (deg = 1 linear fallback)
            det2 = c22
            scale2 = (m0 * m2).clamp(min=1e-300)
            ok2 = (
                (~ok3)
                & (cnt_all >= 1.5)
                & (p_eff >= 1)
                & (m0 > 1e-250)
                & (m2 > 0.0)
                & (det2.abs() > 1e-10 * scale2)
                & torch.isfinite(det2)
            )
            inv_d2 = torch.where(ok2, ones / torch.where(ok2, det2, ones), zeros)

            # Deg = 0 weighted constant fallback
            ok1 = (~ok3) & (~ok2) & (cnt_all >= 0.5) & (m0 > 1e-300)
            inv_m0 = torch.where(ok1, ones / torch.where(ok1, m0, ones), zeros)

            # Exact linear combiner weights over (b0, b1, b2) -> (level, slope, curv)
            w_l0 = torch.where(ok3, c00 * inv_d3, torch.where(ok2, m2 * inv_d2, inv_m0))
            w_l1 = torch.where(ok3, c01 * inv_d3, torch.where(ok2, -m1 * inv_d2, zeros))
            w_l2 = torch.where(ok3, c02 * inv_d3, zeros)

            w_s0 = torch.where(
                ok3, (c01 * inv_d3) * inv_l, torch.where(ok2, (-m1 * inv_d2) * inv_l, zeros)
            )
            w_s1 = torch.where(
                ok3, (c11 * inv_d3) * inv_l, torch.where(ok2, (m0 * inv_d2) * inv_l, zeros)
            )
            w_s2 = torch.where(ok3, (c12 * inv_d3) * inv_l, zeros)

            w_c0 = torch.where(ok3, (c02 * inv_d3) * inv_l2, zeros)
            w_c1 = torch.where(ok3, (c12 * inv_d3) * inv_l2, zeros)
            w_c2 = torch.where(ok3, (c22 * inv_d3) * inv_l2, zeros)

        rhs = F.conv1d(y_pad, rhs_w)  # (M, 3, T) — linear in y_clean!
        b0, b1, b2 = rhs[:, 0], rhs[:, 1], rhs[:, 2]
        level = w_l0 * b0 + w_l1 * b1 + w_l2 * b2
        slope = w_s0 * b0 + w_s1 * b1 + w_s2 * b2
        curv = w_c0 * b0 + w_c1 * b1 + w_c2 * b2

        # Blend exact precomputed QR prefix & steady-state FIR weights on every full-valid
        # causal window so every row executes the EXACT same arithmetic path regardless of
        # whether sibling rows in the batch carry NaN/gaps (0.000e+00 cross-row FM-8 grads!).
        prefix_end = min(t_len, w_eff_len - 1)
        if prefix_end > 0:
            pref_l: list[Tensor] = []
            pref_s: list[Tensor] = []
            pref_c: list[Tensor] = []
            for t_idx in range(prefix_end):
                l_cur = t_idx + 1
                h_k, _, _ = _get_cached_sg_conv_kernels_fp64(
                    device, l_cur, min(p_eff, l_cur - 1), float(exp_decay)
                )
                h2 = h_k.squeeze(1)  # (3, l_cur)
                out_p = torch.matmul(y_clean[:, :l_cur], h2.t())  # (M, 3)
                p_ok = cnt_all[:, t_idx] >= float(l_cur) - 0.5
                pref_l.append(torch.where(p_ok, out_p[:, 0], level[:, t_idx]))
                pref_s.append(torch.where(p_ok, out_p[:, 1], slope[:, t_idx]))
                pref_c.append(torch.where(p_ok, out_p[:, 2], curv[:, t_idx]))
            lv_pre = torch.stack(pref_l, dim=-1)
            sl_pre = torch.stack(pref_s, dim=-1)
            cv_pre = torch.stack(pref_c, dim=-1)
        else:
            lv_pre = sl_pre = cv_pre = None

        if t_len >= w_eff_len:
            fir_out = F.conv1d(y_clean.unsqueeze(1), fir_w)  # (M, 3, t_steady)
            fw_s = full_win[:, w_eff_len - 1 :]
            lv_s = torch.where(fw_s, fir_out[:, 0, :], level[:, w_eff_len - 1 :])
            sl_s = torch.where(fw_s, fir_out[:, 1, :], slope[:, w_eff_len - 1 :])
            cv_s = torch.where(fw_s, fir_out[:, 2, :], curv[:, w_eff_len - 1 :])
            if lv_pre is not None and sl_pre is not None and cv_pre is not None:
                level = torch.cat((lv_pre, lv_s), dim=-1)
                slope = torch.cat((sl_pre, sl_s), dim=-1)
                curv = torch.cat((cv_pre, cv_s), dim=-1)
            else:
                level, slope, curv = lv_s, sl_s, cv_s
        elif lv_pre is not None and sl_pre is not None and cv_pre is not None:
            level, slope, curv = lv_pre, sl_pre, cv_pre

        # Rare ill-conditioned / near-underflow masked window fallback to exact shifted-QR
        if not is_capturing:
            need_qr = (
                valid
                & (~full_win)
                & (
                    ((cnt_all >= 2.5) & (p_eff >= 2) & (~ok3))
                    | ((cnt_all >= 1.5) & (p_eff >= 1) & (~ok3) & (~ok2))
                    | (m0 <= 1e-250)
                )
            )
            if bool(need_qr.any().item()):
                y_u = y_pad.squeeze(1).unfold(-1, w_eff_len, 1)  # (M, T, W)
                v_u = v_pad.squeeze(1).unfold(-1, w_eff_len, 1) > 0.5
                lv_q, sl_q, cv_q = _masked_sg_wls_batch_fp64(
                    y_u[need_qr], v_u[need_qr], poly_order=p_eff, exp_decay=exp_decay
                )
                level = level.clone()
                slope = slope.clone()
                curv = curv.clone()
                level[need_qr] = lv_q
                slope[need_qr] = sl_q
                curv[need_qr] = cv_q

        z0 = torch.zeros_like(level)
        return (
            torch.where(valid, level, z0),
            torch.where(valid, slope, z0),
            torch.where(valid, curv, z0),
        )

    # Extreme exponential decay ((W-1)*(-log(exp_decay)) >= 300): exact shifted-QR path
    level = torch.zeros((m_batch, t_len), dtype=torch.float64, device=device)
    slope = torch.zeros((m_batch, t_len), dtype=torch.float64, device=device)
    curv = torch.zeros((m_batch, t_len), dtype=torch.float64, device=device)
    pad_l = w_eff_len - 1
    y_pad_e = F.pad(y_clean, (pad_l, 0), value=0.0).unfold(-1, w_eff_len, 1)
    v_pad_e = F.pad(valid, (pad_l, 0), value=False).unfold(-1, w_eff_len, 1)
    if bool(valid.any().item()):
        lv_e, sl_e, cv_e = _masked_sg_wls_batch_fp64(
            y_pad_e[valid], v_pad_e[valid], poly_order=p_eff, exp_decay=exp_decay
        )
        level[valid] = lv_e
        slope[valid] = sl_e
        curv[valid] = cv_e
    return level, slope, curv


def _masked_sg_wls_batch_fp64(
    y_win: Tensor,
    v_win: Tensor,
    *,
    poly_order: int,
    exp_decay: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Rank-safe masked causal WLS polynomial fit at ``tau = 0`` for ``ERA_ABSENT`` gaps.

    Computes linear filter weights ``H`` inside ``torch.no_grad()`` via column-scaled reduced QR
    on ``W^{1/2} V`` (avoiding normal-equation condition squaring) with automatic rank-safe
    fallback ``deg 2 -> deg 1 -> deg 0`` when ancient weights underflow, then applies row-wise
    ``(H * y_safe).sum(dim=-1)`` for exact finite autograd and ``0.000e+00`` cross-row isolation.
    """
    n_rows, w_len = y_win.shape
    device = y_win.device
    if n_rows == 0:
        z = torch.zeros(0, dtype=torch.float64, device=device)
        return z, z.clone(), z.clone()

    y_safe = torch.where(v_win, y_win, torch.zeros_like(y_win))
    with torch.no_grad():
        h_mat = torch.zeros((n_rows, 3, w_len), dtype=torch.float64, device=device)
        if exp_decay >= 1.0:
            sqrt_w = v_win.to(dtype=torch.float64)
        else:
            idx = torch.arange(w_len, dtype=torch.int64, device=device).unsqueeze(0)
            # Shift exponent relative to each row's newest valid bar so max(w_eff) == 1.0.
            valid_idx = torch.where(v_win, idx, torch.zeros_like(idx))
            idx_max = valid_idx.amax(dim=-1, keepdim=True)
            lag_rel = (idx_max - idx).clamp(min=0).to(dtype=torch.float64)
            log_decay = math.log(exp_decay)
            max_lag = 700.0 / (-log_decay)
            in_range = v_win & (lag_rel < max_lag)
            sqrt_w = torch.where(
                in_range,
                torch.exp(0.5 * log_decay * lag_rel.clamp(max=max_lag)),
                torch.zeros((n_rows, w_len), dtype=torch.float64, device=device),
            )
        w_eff = sqrt_w * sqrt_w
        counts = v_win.sum(dim=-1)
        remaining = counts >= 1

        tau = torch.arange(-(w_len - 1), 1, dtype=torch.float64, device=device)
        v_full = torch.stack((torch.ones_like(tau), tau, 0.5 * tau * tau), dim=-1)  # (W, 3)

        max_deg = min(int(poly_order), 2, w_len - 1)
        for deg in range(max_deg, 0, -1):
            k_cols = deg + 1
            cand = remaining & (counts >= k_cols)
            if not bool(cand.any().item()):
                continue
            cand_idx = torch.nonzero(cand, as_tuple=False).squeeze(-1)
            sw_c = sqrt_w[cand_idx]
            v_sub = v_full[:, :k_cols]
            a_mat = sw_c.unsqueeze(-1) * v_sub.unsqueeze(0)  # (N_c, W, k)
            col_norm = a_mat.norm(dim=1)  # (N_c, k)
            nz_cols = torch.isfinite(col_norm).all(dim=-1) & (col_norm.amin(dim=-1) > 0.0)
            if not bool(nz_cols.any().item()):
                continue
            nz_idx = cand_idx[nz_cols]
            cs = col_norm[nz_cols]
            a_scaled = a_mat[nz_cols] / cs.unsqueeze(1)
            q_mat, r_mat = torch.linalg.qr(a_scaled, mode="reduced")
            r_diag = torch.diagonal(r_mat, dim1=-2, dim2=-1).abs()
            well_cond = torch.isfinite(r_diag).all(dim=-1) & (
                r_diag.amin(dim=-1) > 1e-10 * r_diag.amax(dim=-1).clamp(min=1e-300)
            )
            if not bool(well_cond.any().item()):
                continue
            ok_idx = nz_idx[well_cond]
            r_inv_qt = torch.linalg.solve_triangular(
                r_mat[well_cond], q_mat[well_cond].transpose(-1, -2), upper=True
            )
            h_ok = (r_inv_qt / cs[well_cond].unsqueeze(-1)) * sqrt_w[ok_idx].unsqueeze(1)
            eye_k = torch.eye(k_cols, dtype=torch.float64, device=device).unsqueeze(0)
            repro_err = (torch.matmul(h_ok, v_sub.unsqueeze(0)) - eye_k).abs().amax(dim=(-2, -1))
            good = torch.isfinite(h_ok).all(dim=(-2, -1)) & (repro_err <= 1e-6)
            if bool(good.any().item()):
                fin_idx = ok_idx[good]
                h_mat[fin_idx, :k_cols, :] = h_ok[good]
                remaining[fin_idx] = False

        # Fallback (deg = 0): exact weighted constant level (sum(w_eff) >= 1.0 by shift).
        if bool(remaining.any().item()):
            rem_idx = torch.nonzero(remaining, as_tuple=False).squeeze(-1)
            w_rem = w_eff[rem_idx]
            h_mat[rem_idx, 0, :] = w_rem / w_rem.sum(dim=-1, keepdim=True).clamp(min=1.0)

    sol = (h_mat * y_safe.unsqueeze(1)).sum(dim=-1)
    return sol[:, 0], sol[:, 1], sol[:, 2]


# ---------------------------------------------------------------------------
# Component 1: CausalDenoisingCascade
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CausalDenoisingConfig:
    """Configuration for the strictly causal 3-stage ``CausalDenoisingCascade``."""

    hampel_window: int = 11
    hampel_local_window: int = 5
    hampel_k_sigma: float = 4.2
    hampel_wick_k_sigma: float = 3.5
    hampel_soft_slack: float = 0.5
    hampel_min_obs: int = 4
    volume_confirm_ratio: float = 2.0
    volume_full_confirm_ratio: float = 4.0
    wavelet_levels: int = 3
    wavelet_threshold_window: int = 21
    wavelet_threshold_mode: Literal["bayesshrink", "visushrink"] = "bayesshrink"
    sg_window: int = 11
    sg_poly_order: int = 2
    sg_exp_decay: float = 0.92
    jump_switch_z: float = 2.2
    snr_window: int = 21
    snr_midpoint_db: float = 0.0
    snr_temp_db: float = 4.0
    artifact_gate_penalty: float = 0.35
    stale_gate_multiplier: float = 0.5
    scale_floor: float = 1e-6
    ohlc_ordering_rtol: float = 1e-5

    def __post_init__(self) -> None:
        hw = _require_strict_int(self.hampel_window, "hampel_window", min_value=2)
        _require_strict_int(self.hampel_local_window, "hampel_local_window", min_value=2)
        _require_finite_float(self.hampel_k_sigma, "hampel_k_sigma", strictly_positive=True)
        _require_finite_float(
            self.hampel_wick_k_sigma, "hampel_wick_k_sigma", strictly_positive=True
        )
        _require_finite_float(self.hampel_soft_slack, "hampel_soft_slack", strictly_positive=True)
        hmo = _require_strict_int(self.hampel_min_obs, "hampel_min_obs", min_value=2)
        if hmo > hw:
            raise ValueError(f"hampel_min_obs ({hmo}) must be <= hampel_window ({hw})")
        vc = _require_finite_float(self.volume_confirm_ratio, "volume_confirm_ratio", min_value=1.0)
        vfc = _require_finite_float(
            self.volume_full_confirm_ratio, "volume_full_confirm_ratio", strictly_positive=True
        )
        if vfc <= vc:
            raise ValueError(
                f"volume_full_confirm_ratio ({vfc}) must be > volume_confirm_ratio ({vc})"
            )
        w_lvl = _require_strict_int(self.wavelet_levels, "wavelet_levels", min_value=1)
        if w_lvl > _MAX_WAVELET_LEVELS:
            raise ValueError(f"wavelet_levels ({w_lvl}) must be <= {_MAX_WAVELET_LEVELS}")
        _require_strict_int(self.wavelet_threshold_window, "wavelet_threshold_window", min_value=2)
        if self.wavelet_threshold_mode not in ("bayesshrink", "visushrink"):
            raise ValueError(
                f"Unsupported wavelet_threshold_mode={self.wavelet_threshold_mode!r}; "
                "expected 'bayesshrink' or 'visushrink'"
            )
        sg_w = _require_strict_int(self.sg_window, "sg_window", min_value=3)
        sg_p = _require_strict_int(self.sg_poly_order, "sg_poly_order", min_value=1)
        if sg_p > 2 or sg_p >= sg_w:
            raise ValueError(f"sg_poly_order ({sg_p}) must be in {{1, 2}} and < sg_window ({sg_w})")
        _require_finite_float(
            self.sg_exp_decay, "sg_exp_decay", min_value=_MIN_SG_EXP_DECAY, max_value=1.0
        )
        _require_finite_float(self.jump_switch_z, "jump_switch_z", strictly_positive=True)
        _require_strict_int(self.snr_window, "snr_window", min_value=2)
        _require_finite_float(self.snr_midpoint_db, "snr_midpoint_db")
        _require_finite_float(self.snr_temp_db, "snr_temp_db", strictly_positive=True)
        _require_finite_float(self.artifact_gate_penalty, "artifact_gate_penalty", min_value=0.0)
        _require_finite_float(
            self.stale_gate_multiplier, "stale_gate_multiplier", min_value=0.0, max_value=1.0
        )
        _require_finite_float(self.scale_floor, "scale_floor", strictly_positive=True)
        _require_finite_float(self.ohlc_ordering_rtol, "ohlc_ordering_rtol", min_value=0.0)


@dataclass(frozen=True, slots=True)
class CausalDenoisingOutput:
    """Pure IEEE ``FP32`` output bundle from ``CausalDenoisingCascade``."""

    denoised_ohlcv_fp32: Tensor
    denoised_log_ohlc_fp32: Tensor
    denoised_log_close_fp32: Tensor
    trend_level_log_fp32: Tensor
    causal_slope_fp32: Tensor
    causal_curvature_fp32: Tensor
    causal_realized_vol_fp32: Tensor
    raw_snr_db_fp32: Tensor
    snr_db_fp32: Tensor
    noise_suppression_ratio_fp32: Tensor
    hallucination_risk_gate_fp32: Tensor
    spike_clamped_mask: Tensor
    wick_clamped_mask: Tensor
    volume_confirmed_jump_fp32: Tensor
    presence_i8: Tensor
    ohlc_presence_i8: Tensor
    volume_presence_i8: Tensor


def _resolve_and_validate_ohlcv_inputs(
    ohlcv: Tensor | np.ndarray,
    *,
    presence_i8: Tensor | np.ndarray | None,
    ohlc_presence_i8: Tensor | np.ndarray | None,
    volume_presence_i8: Tensor | np.ndarray | None,
    fm8_partition_ids: Tensor | np.ndarray | None,
    timestamps_ns: Tensor | np.ndarray | None,
    data_mode: DataMode | str | int,
    ohlc_ordering_rtol: float,
    min_time_len: int = 1,
) -> tuple[Tensor, Tensor, Tensor, Tensor, tuple[int, ...]]:
    """Validate OHLCV & masks fail-closed; return ``(x64, pres, ohlc_pres, vol_pres, prefix)``."""
    raw = _coerce_ieee_float_tensor(ohlcv, "ohlcv")
    if raw.ndim < 2 or int(raw.shape[-1]) != 5:
        raise ValueError(f"ohlcv must have shape (..., T, 5), got {tuple(raw.shape)}")
    t_len = int(raw.shape[-2])
    if t_len < min_time_len:
        raise ValueError(f"ohlcv time length T={t_len} must be >= {min_time_len}")
    prefix_shape = tuple(int(s) for s in raw.shape[:-2])
    mask_shape = (*prefix_shape, t_len)
    device = raw.device

    _validate_fm8_partition_ids(fm8_partition_ids, expected_shape=prefix_shape, device=device)
    _validate_timestamps_ns(
        timestamps_ns,
        time_len=t_len,
        prefix_shape=prefix_shape,
        data_mode=data_mode,
    )

    x64 = raw.to(dtype=torch.float64)
    p_in = _validate_era_tag_tensor(
        presence_i8, "presence_i8", expected_shape=mask_shape, device=device
    )
    o_in = _validate_era_tag_tensor(
        ohlc_presence_i8, "ohlc_presence_i8", expected_shape=mask_shape, device=device
    )
    v_in = _validate_era_tag_tensor(
        volume_presence_i8, "volume_presence_i8", expected_shape=mask_shape, device=device
    )

    c_col = x64[..., 3]
    o_col = x64[..., 0]
    h_col = x64[..., 1]
    l_col = x64[..., 2]
    v_col = x64[..., 4]

    # Resolve bar-level presence: if omitted, NaN close -> ERA_ABSENT, finite close -> FRESH
    if p_in is None:
        c_nan = torch.isnan(c_col.detach())
        pres = torch.where(
            c_nan,
            torch.full(mask_shape, PRESENCE_ERA_ABSENT, dtype=torch.int8, device=device),
            torch.full(mask_shape, PRESENCE_FRESH, dtype=torch.int8, device=device),
        )
    else:
        pres = p_in

    active_bar = pres != PRESENCE_ERA_ABSENT

    # Fail closed on Inf or non-positive Close on any active bar
    if bool(active_bar.any().item()):
        c_act = c_col.detach()[active_bar]
        if not bool(torch.isfinite(c_act).all().item()):
            raise ValueError("NON-FINITE close price in ACTIVE bar (only ERA_ABSENT may be NaN)")
        if bool((c_act <= 0.0).any().item()):
            raise ValueError("Non-positive close price (<= 0) in ACTIVE bar")

    # Resolve OHLC presence (supports honest 1926-1962 close-only eras!)
    if o_in is None:
        ohl_all_nan = (
            torch.isnan(o_col.detach()) & torch.isnan(h_col.detach()) & torch.isnan(l_col.detach())
        )
        ohlc_pres = torch.where(
            active_bar & ~ohl_all_nan,
            pres,
            torch.full(mask_shape, PRESENCE_ERA_ABSENT, dtype=torch.int8, device=device),
        )
    else:
        # Cannot have OHLC present when bar itself is ERA_ABSENT
        ohlc_pres = torch.where(
            active_bar,
            o_in,
            torch.full(mask_shape, PRESENCE_ERA_ABSENT, dtype=torch.int8, device=device),
        )

    active_ohlc = active_bar & (ohlc_pres != PRESENCE_ERA_ABSENT)
    if bool(active_ohlc.any().item()):
        o_a = o_col.detach()[active_ohlc]
        h_a = h_col.detach()[active_ohlc]
        l_a = l_col.detach()[active_ohlc]
        c_a = c_col.detach()[active_ohlc]
        if not (
            bool(torch.isfinite(o_a).all().item())
            and bool(torch.isfinite(h_a).all().item())
            and bool(torch.isfinite(l_a).all().item())
        ):
            raise ValueError("NON-FINITE O/H/L price in ACTIVE OHLC bar")
        if bool(((o_a <= 0.0) | (h_a <= 0.0) | (l_a <= 0.0)).any().item()):
            raise ValueError("Non-positive O/H/L price (<= 0) in ACTIVE OHLC bar")
        if bool((h_a < l_a).any().item()):
            raise ValueError("OHLC invariant violation: High < Low in ACTIVE OHLC bar")
        top_body = torch.maximum(o_a, c_a)
        bot_body = torch.minimum(o_a, c_a)
        excess_hi = (top_body - h_a).clamp(min=0.0) / top_body
        excess_lo = (l_a - bot_body).clamp(min=0.0) / bot_body
        if bool(((excess_hi > ohlc_ordering_rtol) | (excess_lo > ohlc_ordering_rtol)).any().item()):
            raise ValueError(
                "OHLC ordering invariant violation: High < max(O, C) or Low > min(O, C) "
                f"beyond ohlc_ordering_rtol={ohlc_ordering_rtol}"
            )

    # Resolve volume presence (supports honest ERA_ABSENT volume!)
    if v_in is None:
        v_nan = torch.isnan(v_col.detach())
        vol_pres = torch.where(
            active_bar & ~v_nan,
            pres,
            torch.full(mask_shape, PRESENCE_ERA_ABSENT, dtype=torch.int8, device=device),
        )
    else:
        vol_pres = torch.where(
            active_bar,
            v_in,
            torch.full(mask_shape, PRESENCE_ERA_ABSENT, dtype=torch.int8, device=device),
        )

    active_vol = active_bar & (vol_pres != PRESENCE_ERA_ABSENT)
    if bool(active_vol.any().item()):
        v_a = v_col.detach()[active_vol]
        if not bool(torch.isfinite(v_a).all().item()):
            raise ValueError("NON-FINITE volume in ACTIVE volume bar")
        if bool((v_a < 0.0).any().item()):
            raise ValueError("Negative volume (< 0) in ACTIVE volume bar")

    return x64, pres, ohlc_pres, vol_pres, prefix_shape


class CausalDenoisingCascade:
    """Ultra-fast vectorized strictly causal 3-stage OHLCV denoising cascade (upward FP64 -> FP32).

    Guarantees:
    - Literal ``0.000e+00`` future-mutation drift (mutating ``t+1..T-1`` cannot alter ``<= t``).
    - Exact 1-homogeneous multiplicative price equivariance (scaling OHLC by ``c > 0`` scales
      denoised OHLC by ``c`` and keeps all diagnostics/ratios identical to ``<= 1e-6``).
    - Literal ``0.000e+00`` FM-8 cross-asset isolation (every asset track is processed strictly
      independently with zero cross-asset pooling).
    - Honest ``ERA_ABSENT (-1)`` handling for 1926-1962 close-only eras (zero synthetic wicks or
      hallucinated volume; mutating absent fields produces literal ``0.000e+00`` drift).
    """

    def __init__(self, config: CausalDenoisingConfig | None = None) -> None:
        self.config: CausalDenoisingConfig = CausalDenoisingConfig() if config is None else config

    def denoise(
        self,
        ohlcv: Tensor | np.ndarray,
        *,
        presence_i8: Tensor | np.ndarray | None = None,
        ohlc_presence_i8: Tensor | np.ndarray | None = None,
        volume_presence_i8: Tensor | np.ndarray | None = None,
        fm8_partition_ids: Tensor | np.ndarray | None = None,
        timestamps_ns: Tensor | np.ndarray | None = None,
        data_mode: DataMode | str | int = DataMode.MODE_A_PRE2024,
    ) -> CausalDenoisingOutput:
        """Execute Stage A (Hampel/MAD) -> Stage B (Causal Haar) -> Stage C (Causal SG)."""
        device_hint = ohlcv.device if isinstance(ohlcv, Tensor) else None
        assert_strict_ieee_fp32_runtime(device_hint)

        cfg = self.config
        x64, pres, ohlc_pres, vol_pres, prefix_shape = _resolve_and_validate_ohlcv_inputs(
            ohlcv,
            presence_i8=presence_i8,
            ohlc_presence_i8=ohlc_presence_i8,
            volume_presence_i8=volume_presence_i8,
            fm8_partition_ids=fm8_partition_ids,
            timestamps_ns=timestamps_ns,
            data_mode=data_mode,
            ohlc_ordering_rtol=cfg.ohlc_ordering_rtol,
            min_time_len=1,
        )
        t_len = int(x64.shape[-2])
        device = x64.device
        m_batch = math.prod(prefix_shape) if prefix_shape else 1

        # Flatten leading dimensions to (M, T, 5) so every asset is strictly isolated!
        x_m = x64.reshape(m_batch, t_len, 5)
        pres_m = pres.reshape(m_batch, t_len)
        ohlc_p_m = ohlc_pres.reshape(m_batch, t_len)
        vol_p_m = vol_pres.reshape(m_batch, t_len)

        active_bar = pres_m != PRESENCE_ERA_ABSENT
        active_ohlc = active_bar & (ohlc_p_m != PRESENCE_ERA_ABSENT)
        active_vol = active_bar & (vol_p_m != PRESENCE_ERA_ABSENT)

        if m_batch == 0:
            return self._empty_output(prefix_shape, t_len, device, pres, ohlc_pres, vol_pres)

        # Sanitize absent slots to safe finite constants BEFORE any log/division ops!
        ones = torch.ones((m_batch, t_len), dtype=torch.float64, device=device)
        zeros = torch.zeros((m_batch, t_len), dtype=torch.float64, device=device)

        c_raw = torch.where(active_bar, x_m[:, :, 3], ones)
        o_raw = torch.where(active_ohlc, x_m[:, :, 0], c_raw)
        h_raw_in = torch.where(active_ohlc, x_m[:, :, 1], c_raw)
        l_raw_in = torch.where(active_ohlc, x_m[:, :, 2], c_raw)
        h_raw = torch.maximum(h_raw_in, torch.maximum(o_raw, c_raw))
        l_raw = torch.minimum(l_raw_in, torch.minimum(o_raw, c_raw))
        v_raw = torch.where(active_vol, x_m[:, :, 4], zeros)

        # ------------------------------------------------------------------
        # Build strictly causal, 100% scale-invariant log-price state y_raw[t]
        # via cumulative log-ratios across consecutive valid bars (ZERO future peek!)
        # ------------------------------------------------------------------
        # Forward-fill last valid close strictly causally so gaps use last observed price
        c_ffill, has_prev_valid = self._causal_forward_fill_fp64(c_raw, active_bar)
        # Adjacent ratio C_t / C_{prev_valid(t)} cancels any scale factor c > 0 BEFORE log!
        c_prev = torch.cat((c_ffill[:, :1], c_ffill[:, :-1]), dim=-1)
        prev_valid_exists = torch.cat(
            (torch.zeros((m_batch, 1), dtype=torch.bool, device=device), has_prev_valid[:, :-1]),
            dim=-1,
        )
        valid_ret_mask = active_bar & prev_valid_exists
        log_ret_raw = torch.where(
            valid_ret_mask,
            torch.log(c_raw / c_prev.clamp(min=1e-300)),
            zeros,
        )
        # Prefix-anchored causal log-level y_raw[t] = sum_{s <= t} log_ret_raw[s]
        y_raw = torch.cumsum(log_ret_raw, dim=-1)

        # Dimensionless, 100% scale-invariant OHLC log-ratios (exact 0.0 when OHLC absent!)
        top_body = torch.maximum(o_raw, c_raw)
        bot_body = torch.minimum(o_raw, c_raw)
        uw_raw = torch.where(active_ohlc, torch.log(h_raw / top_body).clamp(min=0.0), zeros)
        lw_raw = torch.where(active_ohlc, torch.log(bot_body / l_raw).clamp(min=0.0), zeros)
        body_raw = torch.where(active_ohlc, torch.log(c_raw / o_raw), zeros)

        # ------------------------------------------------------------------
        # Stage A: Causal Hampel/MAD Wick, Body & Spike Sanitizer
        #          (Preserves Volume-Confirmed High-Volume Regime Breaks!)
        # ------------------------------------------------------------------
        v_conf = self._compute_causal_volume_confirmation_fp64(v_raw, active_vol)

        # A1. Dual-condition causal Hampel/MAD spike sanitizer (return jump & local-level outlier):
        # Eliminates false positives on smooth waves and post-jump bars while crushing isolated
        # low-volume bad ticks with zero post-spike level drift and full volume-jump preservation!
        w_h = cfg.hampel_window
        w_loc = min(cfg.hampel_local_window, w_h)
        r_win, rv_win = _causal_trailing_windows(
            log_ret_raw, valid_ret_mask, window=w_h, exclude_current=True
        )
        med_r, sig_r, cnt_r = _masked_mad_sigma_last_dim_fp64(
            r_win, rv_win, scale_floor=cfg.scale_floor
        )
        y_loc_win, ylv_win = _causal_trailing_windows(
            y_raw, active_bar, window=w_loc, exclude_current=True
        )
        y_pred, cnt_y = _masked_median_last_dim_fp64(y_loc_win, ylv_win)

        min_loc = min(cfg.hampel_min_obs, max(2, w_loc - 1))
        has_hampel_ref = active_bar & (cnt_r >= cfg.hampel_min_obs) & (cnt_y >= min_loc)
        dev_r = log_ret_raw - med_r
        dev_y = y_raw - y_pred
        z_r = dev_r / sig_r
        z_y = dev_y / sig_r
        abs_z_y = z_y.abs()
        is_close_spike = (
            has_hampel_ref & (z_r.abs() > cfg.hampel_k_sigma) & (abs_z_y > cfg.hampel_k_sigma)
        )
        excess_y = (abs_z_y - cfg.hampel_k_sigma).clamp(min=0.0)
        # Redescending robust sanitization: crushes unconfirmed phantom bad ticks back toward the
        # causal local median while preserving 100% of volume-confirmed regime breaks!
        clamped_z_y = 0.5 + cfg.hampel_soft_slack * torch.tanh(excess_y / 2.0)
        y_hampel_clamped = y_pred + torch.sign(z_y) * clamped_z_y * sig_r
        # Preserve genuine volume-confirmed jumps smoothly via v_conf in [0, 1]!
        y_stage_a = torch.where(
            is_close_spike,
            (1.0 - v_conf) * y_hampel_clamped + v_conf * y_raw,
            y_raw,
        )
        spike_clamped_mask = is_close_spike & (v_conf < 0.99)
        spike_severity = torch.where(
            spike_clamped_mask,
            (1.0 - v_conf) * excess_y / max(cfg.hampel_k_sigma, 1.0),
            zeros,
        )

        # A2. Upper & Lower Wick causal Hampel/MAD sanitizer (strictly zero when OHLC absent!)
        uw_win, ohlcv_win = _causal_trailing_windows(
            uw_raw, active_ohlc, window=w_h, exclude_current=True
        )
        lw_win, _ = _causal_trailing_windows(lw_raw, active_ohlc, window=w_h, exclude_current=True)
        med_uw, sig_uw, cnt_ohlc = _masked_mad_sigma_last_dim_fp64(
            uw_win, ohlcv_win, scale_floor=cfg.scale_floor
        )
        med_lw, sig_lw, _ = _masked_mad_sigma_last_dim_fp64(
            lw_win, ohlcv_win, scale_floor=cfg.scale_floor
        )
        # Anchor wick scale with causal return volatility so quiet streaks never over-clip
        wick_scale_u = torch.maximum(sig_uw, 0.5 * sig_r).clamp(min=cfg.scale_floor)
        wick_scale_l = torch.maximum(sig_lw, 0.5 * sig_r).clamp(min=cfg.scale_floor)
        has_wick_ref = active_ohlc & (cnt_ohlc >= cfg.hampel_min_obs)

        uw_excess = ((uw_raw - med_uw) / wick_scale_u - cfg.hampel_wick_k_sigma).clamp(min=0.0)
        uw_clamped_flag = has_wick_ref & (uw_excess > 0.0)
        uw_cap = med_uw + (1.0 + cfg.hampel_soft_slack * torch.tanh(uw_excess / 2.0)) * wick_scale_u
        uw_clean = torch.where(
            uw_clamped_flag,
            (1.0 - v_conf) * uw_cap + v_conf * uw_raw,
            uw_raw,
        )
        uw_clean = torch.where(active_ohlc, uw_clean.clamp(min=0.0), zeros)

        lw_excess = ((lw_raw - med_lw) / wick_scale_l - cfg.hampel_wick_k_sigma).clamp(min=0.0)
        lw_clamped_flag = has_wick_ref & (lw_excess > 0.0)
        lw_cap = med_lw + (1.0 + cfg.hampel_soft_slack * torch.tanh(lw_excess / 2.0)) * wick_scale_l
        lw_clean = torch.where(
            lw_clamped_flag,
            (1.0 - v_conf) * lw_cap + v_conf * lw_raw,
            lw_raw,
        )
        lw_clean = torch.where(active_ohlc, lw_clean.clamp(min=0.0), zeros)
        wick_clamped_mask = (uw_clamped_flag | lw_clamped_flag) & (v_conf < 0.99)
        wick_severity = torch.where(
            wick_clamped_mask,
            (1.0 - v_conf)
            * torch.maximum(uw_excess, lw_excess)
            / max(cfg.hampel_wick_k_sigma, 1.0),
            zeros,
        )

        # A3. Body causal Hampel/MAD sanitizer (guards phantom open ticks; keeps volume breaks!)
        body_win, _ = _causal_trailing_windows(
            body_raw, active_ohlc, window=w_h, exclude_current=True
        )
        med_b, sig_b, _ = _masked_mad_sigma_last_dim_fp64(
            body_win, ohlcv_win, scale_floor=cfg.scale_floor
        )
        body_scale = torch.maximum(sig_b, sig_r).clamp(min=cfg.scale_floor)
        z_body = (body_raw - med_b) / body_scale
        abs_z_b = z_body.abs()
        body_clamped_flag = has_wick_ref & (abs_z_b > cfg.hampel_k_sigma)
        ex_b = (abs_z_b - cfg.hampel_k_sigma).clamp(min=0.0)
        body_cap = (
            med_b
            + torch.sign(z_body)
            * (
                cfg.hampel_k_sigma
                + cfg.hampel_soft_slack * torch.tanh(ex_b / cfg.hampel_soft_slack)
            )
            * body_scale
        )
        body_clean = torch.where(
            body_clamped_flag,
            (1.0 - v_conf) * body_cap + v_conf * body_raw,
            body_raw,
        )
        body_clean = torch.where(active_ohlc, body_clean, zeros)

        # ------------------------------------------------------------------
        # Stage B: Strictly Causal Left-Aligned Undecimated Haar Wavelet Soft-Thresholding
        # ------------------------------------------------------------------
        # Forward-fill y_stage_a across ERA_ABSENT bars strictly causally for continuous dyadic taps
        y_a_ffill, _ = self._causal_forward_fill_fp64(y_stage_a, active_bar)
        y_stage_b, sigma_noise_a = self._causal_haar_soft_threshold_fp64(
            y_a_ffill, valid_ret_mask, v_conf
        )
        y_stage_b = torch.where(active_bar, y_stage_b, zeros)

        # ------------------------------------------------------------------
        # Stage C: Causal One-Sided Savitzky-Golay Level, Slope & Curvature
        # ------------------------------------------------------------------
        # Zero-trend-lag causal linear SG baseline on y_stage_a fused adaptively with Stage B Haar:
        # smooth trends/cycles retain zero linear lag & ~3x MSE cut; step jumps switch cleanly to
        # Stage B Haar (zero polynomial overshoot, preserving high-volume structural breaks!).
        y_sg1_a, _, _ = _apply_causal_sg_bank_fp64(
            y_stage_a,
            active_bar,
            window=cfg.sg_window,
            poly_order=1,
            exp_decay=cfg.sg_exp_decay,
        )
        with torch.no_grad():
            vc_win, _ = _causal_trailing_windows(
                v_conf, active_bar, window=cfg.sg_window, exclude_current=False
            )
            recent_v_conf = vc_win.amax(dim=-1)
            jump_z = (y_stage_b - y_sg1_a).abs() / sigma_noise_a.clamp(min=cfg.scale_floor)
            excess_j = (jump_z - cfg.jump_switch_z).clamp(min=0.0)
            w_jump = torch.maximum(recent_v_conf, 1.0 - torch.exp(-0.5 * excess_j * excess_j))
            # Never treat a low-volume Stage A clamped phantom spike as a genuine structural jump!
            w_jump = torch.where(spike_clamped_mask, v_conf, w_jump)
        y_denoised = (1.0 - w_jump) * y_sg1_a + w_jump * y_stage_b
        y_denoised = torch.where(active_bar, y_denoised, zeros)

        # Exact Stage C degree-p (quadratic) causal SG on denoised trajectory for trend/slope/curv
        trend_level_log, causal_slope, causal_curvature = _apply_causal_sg_bank_fp64(
            y_denoised,
            active_bar,
            window=cfg.sg_window,
            poly_order=cfg.sg_poly_order,
            exp_decay=cfg.sg_exp_decay,
        )

        # ------------------------------------------------------------------
        # Reconstruct 1-Homogeneous Scale-Equivariant Denoised OHLCV & Exact Log-OHLC
        # ------------------------------------------------------------------
        y_c_den = y_denoised
        y_o_den = torch.where(active_ohlc, y_c_den - body_clean, y_c_den)
        y_top_den = torch.maximum(y_o_den, y_c_den)
        y_bot_den = torch.minimum(y_o_den, y_c_den)
        y_h_den = torch.where(active_ohlc, y_top_den + uw_clean, y_c_den)
        y_l_den = torch.where(active_ohlc, y_bot_den - lw_clean, y_c_den)
        denoised_log_ohlc_m = torch.stack((y_o_den, y_h_den, y_l_den, y_c_den), dim=-1)

        delta_y = torch.where(active_bar, y_denoised - y_raw, zeros)
        c_den = torch.where(active_bar, c_raw * torch.exp(delta_y.clamp(-20.0, 20.0)), zeros)
        o_den = torch.where(
            active_ohlc,
            c_den * torch.exp((-body_clean).clamp(-20.0, 20.0)),
            torch.where(active_bar, c_den, zeros),
        )
        den_top = torch.maximum(o_den, c_den)
        den_bot = torch.minimum(o_den, c_den)
        h_den = torch.where(
            active_ohlc,
            den_top * torch.exp(uw_clean.clamp(0.0, 20.0)),
            torch.where(active_bar, c_den, zeros),
        )
        l_den = torch.where(
            active_ohlc,
            den_bot * torch.exp((-lw_clean).clamp(-20.0, 0.0)),
            torch.where(active_bar, c_den, zeros),
        )
        v_den = torch.where(active_vol, v_raw, zeros)

        denoised_ohlcv_m = torch.stack((o_den, h_den, l_den, c_den, v_den), dim=-1)

        # ------------------------------------------------------------------
        # Causal SNR, Noise Suppression Ratio & Anti-Hallucination Risk Gate
        # ------------------------------------------------------------------
        with torch.no_grad():
            # Finest causal Haar detail on RAW vs DENOISED log-close measures exact high-freq noise!
            y_raw_ffill, _ = self._causal_forward_fill_fp64(y_raw, active_bar)
            y_den_ffill, _ = self._causal_forward_fill_fp64(y_denoised, active_bar)
            d1_raw = 0.5 * (
                y_raw_ffill - torch.cat((y_raw_ffill[:, :1], y_raw_ffill[:, :-1]), dim=-1)
            )
            d1_den = 0.5 * (
                y_den_ffill - torch.cat((y_den_ffill[:, :1], y_den_ffill[:, :-1]), dim=-1)
            )

            w_snr = cfg.snr_window
            d1_raw_w, d1_v_w = _causal_trailing_windows(
                d1_raw.abs(), valid_ret_mask, window=w_snr, exclude_current=False
            )
            d1_den_w, _ = _causal_trailing_windows(
                d1_den.abs(), valid_ret_mask, window=w_snr, exclude_current=False
            )
            med_d1_raw, cnt_d1 = _masked_median_last_dim_fp64(d1_raw_w, d1_v_w)
            med_d1_den, _ = _masked_median_last_dim_fp64(d1_den_w, d1_v_w)

            # Also include RMS of removed bad-tick/spike energy in raw noise power
            removed_sq = (
                (y_raw - y_denoised).square()
                + (uw_raw - uw_clean).square()
                + (lw_raw - lw_clean).square()
            )
            rem_w, bar_v_w = _causal_trailing_windows(
                removed_sq, active_bar, window=w_snr, exclude_current=False
            )
            cnt_bar = bar_v_w.sum(dim=-1)
            mean_rem_sq = torch.where(bar_v_w, rem_w, torch.zeros_like(rem_w)).sum(dim=-1) / (
                cnt_bar.clamp(min=1).to(dtype=torch.float64)
            )

            sig_raw_hf = _SQRT2 * MAD_TO_SIGMA * med_d1_raw
            sig_den_hf = _SQRT2 * MAD_TO_SIGMA * med_d1_den
            # Raw noise variance combines fine-scale HF noise and removed spike artifacts
            var_noise_raw = torch.maximum(sig_raw_hf.square(), mean_rem_sq)
            var_noise_den = sig_den_hf.square()

            # Causal trend signal power = Stage C denoised trend variance over [t - w_snr + 1 .. t]
            tr_w, _ = _causal_trailing_windows(
                trend_level_log, active_bar, window=w_snr, exclude_current=False
            )
            tr_mean = torch.where(bar_v_w, tr_w, torch.zeros_like(tr_w)).sum(dim=-1) / (
                cnt_bar.clamp(min=1).to(dtype=torch.float64)
            )
            tr_diff = torch.where(bar_v_w, tr_w - tr_mean.unsqueeze(-1), torch.zeros_like(tr_w))
            var_sig = tr_diff.square().sum(dim=-1) / (cnt_bar.clamp(min=1).to(dtype=torch.float64))

            # Causal realized return volatility (for Channel 4 visual confidence band & geometry)
            ret_den = torch.where(
                valid_ret_mask,
                y_den_ffill - torch.cat((y_den_ffill[:, :1], y_den_ffill[:, :-1]), dim=-1),
                zeros,
            )
            rd_w, rdv_w = _causal_trailing_windows(
                ret_den, valid_ret_mask, window=w_snr, exclude_current=False
            )
            cnt_rd = rdv_w.sum(dim=-1)
            rd_mean = torch.where(rdv_w, rd_w, torch.zeros_like(rd_w)).sum(dim=-1) / (
                cnt_rd.clamp(min=1).to(dtype=torch.float64)
            )
            rd_var = torch.where(
                rdv_w, rd_w - rd_mean.unsqueeze(-1), torch.zeros_like(rd_w)
            ).square().sum(dim=-1) / cnt_rd.clamp(min=1).to(dtype=torch.float64)
            realized_vol = torch.where(
                active_bar,
                torch.sqrt(torch.maximum(rd_var, var_noise_raw)).clamp(min=0.0),
                zeros,
            )

            # #2245 Guard #1 (CE-DENOISE-2): consistent sub-spread tick noise variance floor so
            # sub-bp micro-drift + rounding dust cannot falsely inflate SNR / risk gate!
            eps_p = _SNR_TICK_VAR_FLOOR
            # Raw SNR (signal trend power vs input noise power) drives anti-hallucination gate
            raw_snr_ratio = torch.where(
                (var_sig <= 1e-12) & (var_noise_raw <= 1e-12),
                torch.full_like(var_sig, 1e-4),
                (var_sig + eps_p * 1e-4) / (var_noise_raw + eps_p),
            )
            raw_snr_db = (10.0 * torch.log10(raw_snr_ratio.clamp(min=1e-4, max=1e4))).clamp(
                _SNR_DB_MIN, _SNR_DB_MAX
            )
            raw_snr_db = torch.where(
                active_bar, raw_snr_db, torch.full_like(raw_snr_db, _SNR_DB_MIN)
            )

            # Post-denoising SNR (signal trend power vs residual noise power)
            post_snr_ratio = torch.where(
                (var_sig <= 1e-12) & (var_noise_den <= 1e-12),
                torch.full_like(var_sig, 1e-4),
                (var_sig + eps_p * 1e-4) / (var_noise_den + eps_p),
            )
            post_snr_db = (10.0 * torch.log10(post_snr_ratio.clamp(min=1e-4, max=1e4))).clamp(
                _SNR_DB_MIN, _SNR_DB_MAX
            )
            post_snr_db = torch.where(
                active_bar, post_snr_db, torch.full_like(post_snr_db, _SNR_DB_MIN)
            )

            # Noise Suppression Ratio in [0, 1]: fraction of raw HF/artifact noise power suppressed
            has_noise = active_bar & (var_noise_raw > 1e-12)
            nsr = torch.where(
                has_noise,
                (1.0 - var_noise_den / var_noise_raw.clamp(min=1e-18)).clamp(0.0, 1.0),
                zeros,
            )

            # Anti-hallucination confidence gate in [0, 1]:
            # - Exact 0.0 on ERA_ABSENT (-1)
            # - Damped on STALE_PIT (0) by stale_gate_multiplier (default 0.5)
            # - Smoothly damps toward 0.0 when raw noise overwhelms trend signal (low raw_snr_db)
            # - Smoothly damps when bar required heavy unconfirmed spike/wick clamping
            # - Scales by causal window validity fraction so sparse warmup cannot over-fire
            validity_factor = torch.where(
                pres_m == PRESENCE_FRESH,
                ones,
                torch.where(
                    pres_m == PRESENCE_STALE_PIT,
                    torch.full_like(ones, cfg.stale_gate_multiplier),
                    zeros,
                ),
            )
            win_denom = torch.arange(1, t_len + 1, dtype=torch.float64, device=device).clamp(
                max=float(w_snr)
            )
            coverage_factor = (cnt_bar.to(dtype=torch.float64) / win_denom.unsqueeze(0)).clamp(
                0.0, 1.0
            )
            # Smooth flatline/zero-signal suppression: if var_sig ~ 0, gate damps near 0
            snr_gate = torch.sigmoid((raw_snr_db - cfg.snr_midpoint_db) / cfg.snr_temp_db)
            # Require at least 2 valid observations to form a non-degenerate trend/SNR estimate
            min_hist_factor = torch.where(cnt_d1 >= 1, ones, torch.full_like(ones, 0.25))
            artifact_sev = spike_severity + 0.5 * wick_severity
            artifact_factor = torch.exp(-cfg.artifact_gate_penalty * artifact_sev)
            hallucination_gate = (
                validity_factor * coverage_factor * min_hist_factor * snr_gate * artifact_factor
            ).clamp(0.0, 1.0)
            hallucination_gate = torch.where(active_bar, hallucination_gate, zeros)

        out_shape = (*prefix_shape, t_len)
        return CausalDenoisingOutput(
            denoised_ohlcv_fp32=_guard_backward_fp32(
                denoised_ohlcv_m.to(dtype=torch.float32).reshape(*prefix_shape, t_len, 5)
            ),
            denoised_log_ohlc_fp32=_guard_backward_fp32(
                denoised_log_ohlc_m.to(dtype=torch.float32).reshape(*prefix_shape, t_len, 4)
            ),
            denoised_log_close_fp32=_guard_backward_fp32(
                y_denoised.to(dtype=torch.float32).reshape(out_shape)
            ),
            trend_level_log_fp32=_guard_backward_fp32(
                trend_level_log.to(dtype=torch.float32).reshape(out_shape)
            ),
            causal_slope_fp32=_guard_backward_fp32(
                causal_slope.to(dtype=torch.float32).reshape(out_shape)
            ),
            causal_curvature_fp32=_guard_backward_fp32(
                causal_curvature.to(dtype=torch.float32).reshape(out_shape)
            ),
            causal_realized_vol_fp32=_guard_backward_fp32(
                realized_vol.to(dtype=torch.float32).reshape(out_shape)
            ),
            raw_snr_db_fp32=_guard_backward_fp32(
                raw_snr_db.to(dtype=torch.float32).reshape(out_shape)
            ),
            snr_db_fp32=_guard_backward_fp32(
                post_snr_db.to(dtype=torch.float32).reshape(out_shape)
            ),
            noise_suppression_ratio_fp32=_guard_backward_fp32(
                nsr.to(dtype=torch.float32).reshape(out_shape)
            ),
            hallucination_risk_gate_fp32=_guard_backward_fp32(
                hallucination_gate.to(dtype=torch.float32).reshape(out_shape)
            ),
            spike_clamped_mask=spike_clamped_mask.reshape(out_shape),
            wick_clamped_mask=wick_clamped_mask.reshape(out_shape),
            volume_confirmed_jump_fp32=_guard_backward_fp32(
                v_conf.to(dtype=torch.float32).reshape(out_shape)
            ),
            presence_i8=pres,
            ohlc_presence_i8=ohlc_pres,
            volume_presence_i8=vol_pres,
        )

    def _empty_output(
        self,
        prefix_shape: tuple[int, ...],
        t_len: int,
        device: torch.device,
        pres: Tensor,
        ohlc_pres: Tensor,
        vol_pres: Tensor,
    ) -> CausalDenoisingOutput:
        out_shape = (*prefix_shape, t_len)
        z32 = torch.zeros(out_shape, dtype=torch.float32, device=device)
        z_bool = torch.zeros(out_shape, dtype=torch.bool, device=device)
        return CausalDenoisingOutput(
            denoised_ohlcv_fp32=torch.zeros(
                (*prefix_shape, t_len, 5), dtype=torch.float32, device=device
            ),
            denoised_log_ohlc_fp32=torch.zeros(
                (*prefix_shape, t_len, 4), dtype=torch.float32, device=device
            ),
            denoised_log_close_fp32=z32.clone(),
            trend_level_log_fp32=z32.clone(),
            causal_slope_fp32=z32.clone(),
            causal_curvature_fp32=z32.clone(),
            causal_realized_vol_fp32=z32.clone(),
            raw_snr_db_fp32=z32.clone(),
            snr_db_fp32=z32.clone(),
            noise_suppression_ratio_fp32=z32.clone(),
            hallucination_risk_gate_fp32=z32.clone(),
            spike_clamped_mask=z_bool.clone(),
            wick_clamped_mask=z_bool.clone(),
            volume_confirmed_jump_fp32=z32.clone(),
            presence_i8=pres,
            ohlc_presence_i8=ohlc_pres,
            volume_presence_i8=vol_pres,
        )

    @staticmethod
    def _causal_forward_fill_fp64(values: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
        """Strictly causal forward-fill along dim=-1 (zero future peek!)."""
        m_batch, t_len = values.shape
        device = values.device
        idx = (
            torch.arange(t_len, dtype=torch.int64, device=device)
            .unsqueeze(0)
            .expand(m_batch, t_len)
        )
        masked_idx = torch.where(valid, idx, torch.full_like(idx, -1))
        last_valid_idx = torch.cummax(masked_idx, dim=-1).values
        has_valid = last_valid_idx >= 0
        gather_idx = last_valid_idx.clamp(min=0)
        filled = torch.gather(values, -1, gather_idx)
        filled = torch.where(has_valid, filled, torch.zeros_like(filled))
        return filled, has_valid

    def _compute_causal_volume_confirmation_fp64(
        self,
        v_raw: Tensor,
        active_vol: Tensor,
    ) -> Tensor:
        """Compute strictly causal volume-confirmation score in ``[0, 1]`` (0 if volume absent)."""
        cfg = self.config
        with torch.no_grad():
            v_pos = active_vol & (v_raw > 0.0)
            v_win, vv_win = _causal_trailing_windows(
                v_raw, v_pos, window=cfg.hampel_window, exclude_current=True
            )
            med_v, cnt_v = _masked_median_last_dim_fp64(v_win, vv_win)
            has_ref = v_pos & (cnt_v >= cfg.hampel_min_obs) & (med_v > 0.0)
            ratio = torch.where(has_ref, v_raw / med_v.clamp(min=1e-300), torch.zeros_like(v_raw))
            log_lo = math.log(cfg.volume_confirm_ratio)
            log_hi = math.log(cfg.volume_full_confirm_ratio)
            log_ratio = torch.log(ratio.clamp(min=1e-12))
            v_conf = ((log_ratio - log_lo) / (log_hi - log_lo)).clamp(0.0, 1.0)
            return torch.where(has_ref, v_conf, torch.zeros_like(v_conf))

    def _causal_haar_soft_threshold_fp64(
        self,
        y: Tensor,
        active_bar: Tensor,
        v_conf: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Strictly causal left-aligned undecimated Haar wavelet soft-thresholding in FP64.

        Filter recursion for level ``j = 1..J`` with dyadic lag ``s_j = 2^(j-1)``:
        - ``a_j[t] = 0.5 * (a_{j-1}[t] + a_{j-1}[max(0, t - s_j)])``
        - ``d_j[t] = 0.5 * (a_{j-1}[t] - a_{j-1}[max(0, t - s_j)])``
        Guarantees exact perfect reconstruction ``a_J[t] + sum_{j=1}^J d_j[t] == y[t]`` when
        thresholds are zero, with ZERO future taps ever accessed!
        """
        cfg = self.config
        m_batch, t_len = y.shape
        a_cur = y
        details: list[Tensor] = []

        # Track first-valid position per row so edge padding never uses future values
        for j in range(1, cfg.wavelet_levels + 1):
            step = 1 << (j - 1)
            if step >= t_len:
                a_shift = a_cur[:, :1].expand(m_batch, t_len)
            else:
                a_shift = torch.cat((a_cur[:, :1].expand(m_batch, step), a_cur[:, :-step]), dim=-1)
            a_next = 0.5 * (a_cur + a_shift)
            d_j = 0.5 * (a_cur - a_shift)
            details.append(d_j)
            a_cur = a_next

        # Estimate noise std strictly causally from finest detail d_1 on [t - W_w + 1 .. t]
        w_w = cfg.wavelet_threshold_window
        d1 = details[0]
        # active_bar here is valid_ret_mask (excludes t_first where d1 == 0 trivially)
        d1_valid = active_bar
        with torch.no_grad():
            d1_win, d1v_win = _causal_trailing_windows(
                d1.abs(), d1_valid, window=w_w, exclude_current=False
            )
            med_abs_d1, _ = _masked_median_last_dim_fp64(d1_win, d1v_win)
            sigma_d1 = MAD_TO_SIGMA * med_abs_d1  # equals sigma_eps / sqrt(2) for white noise
            sigma_eps = _SQRT2 * sigma_d1

        d_shrunk_sum = torch.zeros_like(y)
        for j_idx, d_j in enumerate(details, start=1):
            with torch.no_grad():
                sig_j = sigma_d1 / math.sqrt(float(1 << (j_idx - 1)))
                dj_win, djv_win = _causal_trailing_windows(
                    d_j, d1_valid, window=w_w, exclude_current=False
                )
                cnt_j = djv_win.sum(dim=-1).clamp(min=2).to(dtype=torch.float64)
                visu_thr = sig_j * torch.sqrt(2.0 * torch.log(cnt_j))
                if cfg.wavelet_threshold_mode == "visushrink":
                    thr = visu_thr
                else:
                    # Causal BayesShrink (Chang-Yu-Vetterli 2000) strictly over [t - W_w + 1 .. t]
                    sq_j = torch.where(djv_win, dj_win.square(), torch.zeros_like(dj_win))
                    var_y = sq_j.sum(dim=-1) / djv_win.sum(dim=-1).clamp(min=1).to(
                        dtype=torch.float64
                    )
                    var_n = sig_j.square()
                    var_x = (var_y - var_n).clamp(min=0.0)
                    has_sig = var_x > (1e-12 * var_n.clamp(min=1e-18))
                    bayes_raw = var_n / torch.sqrt(
                        torch.where(has_sig, var_x, torch.ones_like(var_x))
                    )
                    thr = torch.where(has_sig, torch.minimum(bayes_raw, visu_thr), visu_thr)
                if v_conf is not None:
                    # Preserve volume-confirmed regime breaks via exact Haar reconstruction!
                    thr = thr * (1.0 - v_conf)
            d_shrunk = torch.sign(d_j) * (d_j.abs() - thr).clamp(min=0.0)
            d_shrunk_sum = d_shrunk_sum + d_shrunk

        return a_cur + d_shrunk_sum, sigma_eps


# ---------------------------------------------------------------------------
# Component 2: CausalCandlestickImageRenderer (Zero-Aliasing Pure-PyTorch)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CandleImageRendererConfig:
    """Configuration for ``CausalCandlestickImageRenderer``."""

    image_height: int = 32
    y_pad_fraction: float = 0.05
    trend_line_sigma_pixels: float = 0.65
    close_only_marker_half_pixels: float = 0.55
    denoise_before_render: bool = True
    denoising_config: CausalDenoisingConfig = CausalDenoisingConfig()

    def __post_init__(self) -> None:
        _require_strict_int(self.image_height, "image_height", min_value=8)
        _require_finite_float(self.y_pad_fraction, "y_pad_fraction", min_value=0.0, max_value=0.5)
        _require_finite_float(
            self.trend_line_sigma_pixels, "trend_line_sigma_pixels", strictly_positive=True
        )
        _require_finite_float(
            self.close_only_marker_half_pixels,
            "close_only_marker_half_pixels",
            strictly_positive=True,
        )
        _require_strict_bool(self.denoise_before_render, "denoise_before_render")
        if not isinstance(self.denoising_config, CausalDenoisingConfig):
            raise TypeError(
                "denoising_config must be CausalDenoisingConfig, "
                f"got {type(self.denoising_config).__name__}"
            )


class CausalCandlestickImageRenderer:
    """Ultra-fast pure-PyTorch anti-aliased 6-channel candlestick image renderer.

    Produces ``(*prefix, 6, H, W_bars)`` pure ``torch.float32`` tensors (NO matplotlib, NO PIL,
    NO disk I/O) using upward ``FP64`` exact sub-pixel vertical coverage integrals.

    Channels (``C = 6``):
    - ``0``: Denoised signed candle body (``[-1, +1]`` anti-aliased vertical coverage)
    - ``1``: Denoised upper/lower wicks (``[0, +1]``; exact ``0.0`` when ``ohlc_presence == -1``)
    - ``2``: Causal log-volume histogram (``[0, +1]``; exact ``0.0`` when ``volume_presence == -1``)
    - ``3``: Causal denoised trend spline on the exact same vertical log-price grid
    - ``4``: Causal realized-volatility / SNR confidence band
    - ``5``: Explicit validity / ``ERA_ABSENT`` structural mask (``1.0 / 0.5 / 0.0``)
    """

    def __init__(self, config: CandleImageRendererConfig | None = None) -> None:
        self.config: CandleImageRendererConfig = (
            CandleImageRendererConfig() if config is None else config
        )
        self.cascade: CausalDenoisingCascade = CausalDenoisingCascade(self.config.denoising_config)

    def render_from_denoised_window(
        self,
        denoised_out: CausalDenoisingOutput,
    ) -> Tensor:
        """Render ``(*prefix, 6, H, W_bars)`` pure ``FP32`` image from pre-denoised window."""
        _validate_denoised_output_ieee_fp32_or_fp64(denoised_out)
        ohlcv_fp32 = denoised_out.denoised_ohlcv_fp32
        assert_strict_ieee_fp32_runtime(ohlcv_fp32.device)
        if ohlcv_fp32.ndim < 2 or int(ohlcv_fp32.shape[-1]) != 5:
            raise ValueError(
                f"denoised_ohlcv_fp32 must have shape (..., W, 5), got {tuple(ohlcv_fp32.shape)}"
            )
        w_bars = int(ohlcv_fp32.shape[-2])
        if w_bars < 2:
            raise ValueError(f"Candlestick window requires W_bars >= 2, got {w_bars}")

        prefix_shape = tuple(int(s) for s in ohlcv_fp32.shape[:-2])
        h_px = int(self.config.image_height)
        device = ohlcv_fp32.device
        m_batch = math.prod(prefix_shape) if prefix_shape else 1
        if m_batch == 0:
            return torch.zeros(
                (*prefix_shape, NUM_CANDLE_IMAGE_CHANNELS, h_px, w_bars),
                dtype=torch.float32,
                device=device,
            )

        x64 = ohlcv_fp32.to(dtype=torch.float64).reshape(m_batch, w_bars, 5)
        log_ohlc64 = denoised_out.denoised_log_ohlc_fp32.to(dtype=torch.float64).reshape(
            m_batch, w_bars, 4
        )
        pres = denoised_out.presence_i8.reshape(m_batch, w_bars)
        ohlc_pres = denoised_out.ohlc_presence_i8.reshape(m_batch, w_bars)
        vol_pres = denoised_out.volume_presence_i8.reshape(m_batch, w_bars)
        den_log_c = denoised_out.denoised_log_close_fp32.to(dtype=torch.float64).reshape(
            m_batch, w_bars
        )
        trend_log = denoised_out.trend_level_log_fp32.to(dtype=torch.float64).reshape(
            m_batch, w_bars
        )
        rvol = denoised_out.causal_realized_vol_fp32.to(dtype=torch.float64).reshape(
            m_batch, w_bars
        )
        gate = denoised_out.hallucination_risk_gate_fp32.to(dtype=torch.float64).reshape(
            m_batch, w_bars
        )

        active_bar = pres != PRESENCE_ERA_ABSENT
        active_ohlc = active_bar & (ohlc_pres != PRESENCE_ERA_ABSENT)
        active_vol = active_bar & (vol_pres != PRESENCE_ERA_ABSENT)

        ones = torch.ones((m_batch, w_bars), dtype=torch.float64, device=device)
        zeros = torch.zeros((m_batch, w_bars), dtype=torch.float64, device=device)

        v_p = torch.where(active_vol, x64[:, :, 4].clamp(min=0.0), zeros)

        # Anchor inside causal window [0 .. W-1] directly in scale-invariant log-price coordinates!
        # Using denoised_log_ohlc avoids FP32 price rounding amplification and eliminates 4 log()s!
        idx_w = (
            torch.arange(w_bars, dtype=torch.int64, device=device)
            .unsqueeze(0)
            .expand(m_batch, w_bars)
        )
        last_idx = torch.where(active_bar, idx_w, torch.full_like(idx_w, -1)).amax(dim=-1)
        has_any_valid = last_idx >= 0
        y_den_last = torch.gather(den_log_c, -1, last_idx.clamp(min=0).unsqueeze(-1))

        lp_c = torch.where(active_bar, log_ohlc64[:, :, 3] - y_den_last, zeros)
        lp_o = torch.where(active_ohlc, log_ohlc64[:, :, 0] - y_den_last, lp_c)
        lp_h = torch.where(
            active_ohlc,
            torch.maximum(log_ohlc64[:, :, 1] - y_den_last, torch.maximum(lp_o, lp_c)),
            lp_c,
        )
        lp_l = torch.where(
            active_ohlc,
            torch.minimum(log_ohlc64[:, :, 2] - y_den_last, torch.minimum(lp_o, lp_c)),
            lp_c,
        )
        lp_trend = torch.where(active_bar, trend_log - y_den_last, zeros)

        # Strictly causal window Y-axis bounds with #2245 Guard #1 (CE-DENOISE-2) flat-bar floor:
        # span_core = max(raw_span, 8 * causal_med_TR, 1e-4) centered on [y_min, y_max] so legal
        # 5e-7 rounding dust occupies < 0.003 px instead of exploding to ~29/32 px!
        (
            y_min,
            y_max,
            _raw_span,
            _causal_med_tr,
            span_core,
            lp_c_prev_ff,
            prev_valid_exists,
        ) = _compute_causal_window_tr_and_span_fp64(
            lp_h, lp_l, lp_c, active_bar, active_ohlc, has_any_valid
        )
        pad_f = self.config.y_pad_fraction
        span = span_core * (1.0 + 2.0 * pad_f)
        y_mid = 0.5 * (y_min + y_max)
        y_lo = y_mid - 0.5 * span

        def _to_u(lp: Tensor) -> Tensor:
            return ((lp - y_lo) / span).clamp(0.0, 1.0)

        u_o = _to_u(lp_o)
        u_h = _to_u(lp_h)
        u_l = _to_u(lp_l)
        u_c = _to_u(lp_c)
        u_trend = _to_u(lp_trend)

        # Pixel vertical grid: row 0 = TOP (u=1.0, high price), row H-1 = BOTTOM (u=0.0, low price)
        delta_px = 1.0 / float(h_px)
        rows = torch.arange(h_px, dtype=torch.float64, device=device).view(1, h_px, 1)
        p_hi = 1.0 - rows * delta_px  # (1, H, 1)
        p_lo = 1.0 - (rows + 1.0) * delta_px  # (1, H, 1)
        p_center = 0.5 * (p_lo + p_hi)  # (1, H, 1)

        def _interval_cov(lo_u: Tensor, hi_u: Tensor) -> Tensor:
            # Analytical vertical overlap fraction in [0, 1], shape (M, H, W)
            lo_e = lo_u.unsqueeze(1)
            hi_e = hi_u.unsqueeze(1)
            ov = (torch.minimum(hi_e, p_hi) - torch.maximum(lo_e, p_lo)).clamp(min=0.0)
            return (ov / delta_px).clamp(0.0, 1.0)

        active_bar_3d = active_bar.unsqueeze(1).to(dtype=torch.float64)
        active_ohlc_3d = active_ohlc.unsqueeze(1).to(dtype=torch.float64)
        active_vol_3d = active_vol.unsqueeze(1).to(dtype=torch.float64)

        # ------------------------------------------------------------------
        # Channel 0: Denoised Signed Candle Body ([-1, +1])
        # ------------------------------------------------------------------
        b_lo = torch.minimum(u_o, u_c)
        b_hi = torch.maximum(u_o, u_c)
        body_cov = _interval_cov(b_lo, b_hi)
        body_sign_ohlc = torch.sign(lp_c - lp_o).unsqueeze(1)

        # Close-only 1926 era: crisp anti-aliased signed close-to-close marker (no fake wicks!).
        # Compare strictly against causal forward-filled previous valid close with a sub-floor
        # deadband so rounding dust (<= 0.5 bps) stays neutral (+0.5) and gaps never invert sign!
        close_delta = lp_c - lp_c_prev_ff
        close_dir = torch.where(
            active_bar & prev_valid_exists & (close_delta.abs() > 0.5 * FLAT_BAR_LOG_SPAN_FLOOR),
            torch.sign(close_delta),
            zeros,
        )
        # On first valid bar or flat close-only bar, emit exact neutral positive close marker (+0.5)
        close_only_half = self.config.close_only_marker_half_pixels * delta_px
        close_marker_cov = _interval_cov(
            (u_c - close_only_half).clamp(min=0.0), (u_c + close_only_half).clamp(max=1.0)
        )
        close_only_sign = torch.where(close_dir != 0.0, close_dir, torch.full_like(close_dir, 0.5))
        ch0_ohlc = body_sign_ohlc * body_cov
        ch0_close_only = close_only_sign.unsqueeze(1) * close_marker_cov
        ch0 = torch.where(active_ohlc.unsqueeze(1), ch0_ohlc, ch0_close_only) * active_bar_3d

        # ------------------------------------------------------------------
        # Channel 1: Denoised Upper/Lower Wicks ([0, +1]; EXACT 0.0 on close-only!)
        # ------------------------------------------------------------------
        upper_wick_cov = _interval_cov(b_hi, u_h)
        lower_wick_cov = _interval_cov(u_l, b_lo)
        ch1 = (upper_wick_cov + lower_wick_cov).clamp(0.0, 1.0) * active_ohlc_3d

        # ------------------------------------------------------------------
        # Channel 2: Causal Log-Volume Histogram ([0, +1]; EXACT 0.0 when volume absent!)
        # ------------------------------------------------------------------
        log_v = torch.where(active_vol, torch.log1p(v_p), zeros)
        max_log_v = log_v.amax(dim=-1, keepdim=True)
        v_norm = torch.where(
            active_vol & (max_log_v > 1e-12),
            (log_v / max_log_v.clamp(min=1e-12)).clamp(0.0, 1.0),
            zeros,
        )
        ch2 = _interval_cov(zeros, v_norm) * active_vol_3d

        # ------------------------------------------------------------------
        # Channel 3: Causal Denoised Trend Curve (Anti-Aliased Spline on Same Y-Axis!)
        # ------------------------------------------------------------------
        sigma_line = self.config.trend_line_sigma_pixels * delta_px
        dist_tr = p_center - u_trend.unsqueeze(1)
        ch3 = torch.exp(-0.5 * (dist_tr / sigma_line).square()) * active_bar_3d

        # ------------------------------------------------------------------
        # Channel 4: Causal Realized-Volatility / SNR Confidence Band ([0, +1])
        # ------------------------------------------------------------------
        # Band half-width = local causal realized volatility mapped to exact Y-axis units.
        # Because span >= FLAT_BAR_LOG_SPAN_FLOOR * (1 + 2*pad_f), clamping rvol/span is
        # globally continuous across flat bars and sub-floor rounding dust (zero step jump!).
        sigma_band = (rvol / span).clamp(min=0.75 * delta_px, max=0.5)
        ch4 = (
            gate.unsqueeze(1)
            * torch.exp(-0.5 * (dist_tr / sigma_band.unsqueeze(1)).square())
            * active_bar_3d
        )

        # ------------------------------------------------------------------
        # Channel 5: Explicit Validity / ERA_ABSENT Structural Mask Plane
        #            (1.0 = FRESH, 0.5 = STALE_PIT, 0.0 = ERA_ABSENT)
        # ------------------------------------------------------------------
        mask_val = torch.where(
            pres == PRESENCE_FRESH,
            ones,
            torch.where(pres == PRESENCE_STALE_PIT, torch.full_like(ones, 0.5), zeros),
        )
        ch5 = mask_val.unsqueeze(1).expand(m_batch, h_px, w_bars)

        img = torch.stack((ch0, ch1, ch2, ch3, ch4, ch5), dim=1)  # (M, 6, H, W)
        return _guard_backward_fp32(
            img.to(dtype=torch.float32).reshape(
                *prefix_shape, NUM_CANDLE_IMAGE_CHANNELS, h_px, w_bars
            )
        )

    def render_window(
        self,
        ohlcv_window: Tensor | np.ndarray,
        *,
        presence_i8: Tensor | np.ndarray | None = None,
        ohlc_presence_i8: Tensor | np.ndarray | None = None,
        volume_presence_i8: Tensor | np.ndarray | None = None,
        fm8_partition_ids: Tensor | np.ndarray | None = None,
        timestamps_ns: Tensor | np.ndarray | None = None,
        data_mode: DataMode | str | int = DataMode.MODE_A_PRE2024,
    ) -> tuple[Tensor, CausalDenoisingOutput]:
        """Denoise (if enabled) and render a batch of causal OHLCV windows ``(..., W, 5)``."""
        device_hint = ohlcv_window.device if isinstance(ohlcv_window, Tensor) else None
        assert_strict_ieee_fp32_runtime(device_hint)

        raw = _coerce_ieee_float_tensor(ohlcv_window, "ohlcv_window")
        if raw.ndim < 2 or int(raw.shape[-1]) != 5:
            raise ValueError(f"ohlcv_window must have shape (..., W, 5), got {tuple(raw.shape)}")
        if int(raw.shape[-2]) < 2:
            raise ValueError(f"ohlcv_window requires W_bars >= 2, got {int(raw.shape[-2])}")

        if self.config.denoise_before_render:
            den_out = self.cascade.denoise(
                raw,
                presence_i8=presence_i8,
                ohlc_presence_i8=ohlc_presence_i8,
                volume_presence_i8=volume_presence_i8,
                fm8_partition_ids=fm8_partition_ids,
                timestamps_ns=timestamps_ns,
                data_mode=data_mode,
            )
        else:
            den_out = _build_passthrough_denoising_output(
                raw,
                presence_i8=presence_i8,
                ohlc_presence_i8=ohlc_presence_i8,
                volume_presence_i8=volume_presence_i8,
                fm8_partition_ids=fm8_partition_ids,
                timestamps_ns=timestamps_ns,
                data_mode=data_mode,
                ohlc_ordering_rtol=self.config.denoising_config.ohlc_ordering_rtol,
            )

        images = self.render_from_denoised_window(den_out)
        return images, den_out

    def render_rolling_sequence(
        self,
        ohlcv_seq: Tensor | np.ndarray,
        *,
        window_bars: int = 20,
        end_indices: Sequence[int] | None = None,
        presence_i8: Tensor | np.ndarray | None = None,
        ohlc_presence_i8: Tensor | np.ndarray | None = None,
        volume_presence_i8: Tensor | np.ndarray | None = None,
        fm8_partition_ids: Tensor | np.ndarray | None = None,
        timestamps_ns: Tensor | np.ndarray | None = None,
        data_mode: DataMode | str | int = DataMode.MODE_A_PRE2024,
    ) -> tuple[Tensor, CausalDenoisingOutput]:
        """Render strictly causal rolling candlestick images across a full sequence ``(..., T, 5)``.

        For every decision index ``t``, image ``t`` depends STRICTLY on bars ``[t - W + 1 .. t]``
        (left-padded with ``ERA_ABSENT = -1`` when ``t < W - 1``). Mutating ``t' > t`` produces
        literal ``0.000e+00`` drift on every rendered image ``<= t``!

        Returns ``(images_fp32, full_denoised_out)`` where ``images_fp32`` has shape
        ``(*prefix, T_out, 6, H, window_bars)``.
        """
        w_bars = _require_strict_int(window_bars, "window_bars", min_value=2)
        device_hint = ohlcv_seq.device if isinstance(ohlcv_seq, Tensor) else None
        assert_strict_ieee_fp32_runtime(device_hint)

        if self.config.denoise_before_render:
            den_full = self.cascade.denoise(
                ohlcv_seq,
                presence_i8=presence_i8,
                ohlc_presence_i8=ohlc_presence_i8,
                volume_presence_i8=volume_presence_i8,
                fm8_partition_ids=fm8_partition_ids,
                timestamps_ns=timestamps_ns,
                data_mode=data_mode,
            )
        else:
            den_full = _build_passthrough_denoising_output(
                ohlcv_seq,
                presence_i8=presence_i8,
                ohlc_presence_i8=ohlc_presence_i8,
                volume_presence_i8=volume_presence_i8,
                fm8_partition_ids=fm8_partition_ids,
                timestamps_ns=timestamps_ns,
                data_mode=data_mode,
                ohlc_ordering_rtol=self.config.denoising_config.ohlc_ordering_rtol,
            )

        t_len = int(den_full.denoised_ohlcv_fp32.shape[-2])
        if end_indices is None:
            sel_idx = list(range(t_len))
        else:
            sel_idx = [_require_strict_int(i, "end_indices[k]", min_value=0) for i in end_indices]
            if not sel_idx:
                raise ValueError("end_indices must be non-empty")
            for idx_v in sel_idx:
                if idx_v >= t_len:
                    raise ValueError(f"end_index={idx_v} out of range [0, {t_len - 1}]")

        win_bundle = _slice_causal_rolling_windows_from_denoised(
            den_full, window_bars=w_bars, end_indices=sel_idx
        )
        imgs = self.render_from_denoised_window(win_bundle)
        return imgs, den_full


def _build_passthrough_denoising_output(
    ohlcv: Tensor | np.ndarray,
    *,
    presence_i8: Tensor | np.ndarray | None,
    ohlc_presence_i8: Tensor | np.ndarray | None,
    volume_presence_i8: Tensor | np.ndarray | None,
    fm8_partition_ids: Tensor | np.ndarray | None,
    timestamps_ns: Tensor | np.ndarray | None,
    data_mode: DataMode | str | int,
    ohlc_ordering_rtol: float,
) -> CausalDenoisingOutput:
    """Validated raw OHLCV bundle for the ``RAW_OHLCV_GEOMETRY`` rival arm / un-denoised render."""
    x64, pres, ohlc_pres, vol_pres, prefix_shape = _resolve_and_validate_ohlcv_inputs(
        ohlcv,
        presence_i8=presence_i8,
        ohlc_presence_i8=ohlc_presence_i8,
        volume_presence_i8=volume_presence_i8,
        fm8_partition_ids=fm8_partition_ids,
        timestamps_ns=timestamps_ns,
        data_mode=data_mode,
        ohlc_ordering_rtol=ohlc_ordering_rtol,
        min_time_len=1,
    )
    t_len = int(x64.shape[-2])
    device = x64.device
    active_bar = pres != PRESENCE_ERA_ABSENT
    active_ohlc = active_bar & (ohlc_pres != PRESENCE_ERA_ABSENT)
    active_vol = active_bar & (vol_pres != PRESENCE_ERA_ABSENT)
    zeros = torch.zeros_like(x64[..., 3])
    ones = torch.ones_like(x64[..., 3])
    c_raw = torch.where(active_bar, x64[..., 3], zeros)
    o_raw = torch.where(active_ohlc, x64[..., 0], c_raw)
    h_raw = torch.where(active_ohlc, x64[..., 1], c_raw)
    l_raw = torch.where(active_ohlc, x64[..., 2], c_raw)
    v_raw = torch.where(active_vol, x64[..., 4], zeros)
    clean_ohlcv = torch.stack((o_raw, h_raw, l_raw, c_raw, v_raw), dim=-1)

    m_batch = math.prod(prefix_shape) if prefix_shape else 1
    c_m = torch.where(
        active_bar.reshape(m_batch, t_len),
        c_raw.reshape(m_batch, t_len),
        ones.reshape(m_batch, t_len),
    )
    c_ff, has_v = CausalDenoisingCascade._causal_forward_fill_fp64(
        c_m, active_bar.reshape(m_batch, t_len)
    )
    c_prev = torch.cat((c_ff[:, :1], c_ff[:, :-1]), dim=-1)
    prev_v = torch.cat(
        (torch.zeros((m_batch, 1), dtype=torch.bool, device=device), has_v[:, :-1]), dim=-1
    )
    valid_r = active_bar.reshape(m_batch, t_len) & prev_v
    log_r = torch.where(valid_r, torch.log(c_m / c_prev.clamp(min=1e-300)), torch.zeros_like(c_m))
    y_raw = torch.cumsum(log_r, dim=-1).reshape(*prefix_shape, t_len)
    c_safe = torch.where(active_bar, c_raw, ones)
    o_safe = torch.where(active_ohlc, o_raw, c_safe)
    h_safe = torch.where(active_ohlc, torch.maximum(h_raw, torch.maximum(o_safe, c_safe)), c_safe)
    l_safe = torch.where(active_ohlc, torch.minimum(l_raw, torch.minimum(o_safe, c_safe)), c_safe)
    y_o_raw = torch.where(active_ohlc, y_raw + torch.log(o_safe / c_safe), y_raw)
    y_h_raw = torch.where(active_ohlc, y_raw + torch.log(h_safe / c_safe), y_raw)
    y_l_raw = torch.where(active_ohlc, y_raw + torch.log(l_safe / c_safe), y_raw)
    raw_log_ohlc = torch.stack((y_o_raw, y_h_raw, y_l_raw, y_raw), dim=-1)

    gate = torch.where(
        pres == PRESENCE_FRESH,
        torch.ones((*prefix_shape, t_len), dtype=torch.float32, device=device),
        torch.where(
            pres == PRESENCE_STALE_PIT,
            torch.full((*prefix_shape, t_len), 0.5, dtype=torch.float32, device=device),
            torch.zeros((*prefix_shape, t_len), dtype=torch.float32, device=device),
        ),
    )
    z32 = torch.zeros((*prefix_shape, t_len), dtype=torch.float32, device=device)
    z_bool = torch.zeros((*prefix_shape, t_len), dtype=torch.bool, device=device)
    return CausalDenoisingOutput(
        denoised_ohlcv_fp32=_guard_backward_fp32(clean_ohlcv.to(dtype=torch.float32)),
        denoised_log_ohlc_fp32=_guard_backward_fp32(raw_log_ohlc.to(dtype=torch.float32)),
        denoised_log_close_fp32=_guard_backward_fp32(y_raw.to(dtype=torch.float32)),
        trend_level_log_fp32=_guard_backward_fp32(y_raw.to(dtype=torch.float32)),
        causal_slope_fp32=_guard_backward_fp32(z32.clone()),
        causal_curvature_fp32=_guard_backward_fp32(z32.clone()),
        causal_realized_vol_fp32=_guard_backward_fp32(
            log_r.abs().to(dtype=torch.float32).reshape(*prefix_shape, t_len)
        ),
        raw_snr_db_fp32=_guard_backward_fp32(z32.clone()),
        snr_db_fp32=_guard_backward_fp32(z32.clone()),
        noise_suppression_ratio_fp32=_guard_backward_fp32(z32.clone()),
        hallucination_risk_gate_fp32=_guard_backward_fp32(gate),
        spike_clamped_mask=z_bool.clone(),
        wick_clamped_mask=z_bool.clone(),
        volume_confirmed_jump_fp32=_guard_backward_fp32(z32.clone()),
        presence_i8=pres,
        ohlc_presence_i8=ohlc_pres,
        volume_presence_i8=vol_pres,
    )


def _slice_causal_rolling_windows_from_denoised(
    den: CausalDenoisingOutput,
    *,
    window_bars: int,
    end_indices: Sequence[int],
) -> CausalDenoisingOutput:
    """Slice left-padded causal windows ``[t - W + 1 .. t]`` strictly without future leakage."""
    ohlcv = den.denoised_ohlcv_fp32
    prefix_shape = tuple(int(s) for s in ohlcv.shape[:-2])
    t_len = int(ohlcv.shape[-2])
    device = ohlcv.device
    pad_l = window_bars - 1

    def _pad_and_gather(t: Tensor, pad_val: float | int | bool) -> Tensor:
        if t.ndim == len(prefix_shape) + 2:
            # (..., T, 5)
            pad_t = torch.full(
                (*prefix_shape, pad_l, t.shape[-1]), pad_val, dtype=t.dtype, device=device
            )
            padded = torch.cat((pad_t, t), dim=-2)
            # Build windows for each end_index: window ends at idx + pad_l -> slice [idx : idx + W]
            unfolded = padded.unfold(-2, window_bars, 1)  # (..., T, 5, W)
            sel = torch.tensor(end_indices, dtype=torch.int64, device=device)
            gathered = unfolded.index_select(-3, sel)  # (..., T_sel, 5, W)
            return gathered.movedim(-1, -2).contiguous()  # (..., T_sel, W, 5)
        pad_t = torch.full((*prefix_shape, pad_l), pad_val, dtype=t.dtype, device=device)
        padded = torch.cat((pad_t, t), dim=-1)
        unfolded = padded.unfold(-1, window_bars, 1)  # (..., T, W)
        sel = torch.tensor(end_indices, dtype=torch.int64, device=device)
        return unfolded.index_select(-2, sel).contiguous()

    # Validate bounds explicitly
    if t_len < 1:
        raise ValueError("Cannot slice rolling windows from empty sequence")

    return CausalDenoisingOutput(
        denoised_ohlcv_fp32=_pad_and_gather(den.denoised_ohlcv_fp32, 0.0),
        denoised_log_ohlc_fp32=_pad_and_gather(den.denoised_log_ohlc_fp32, 0.0),
        denoised_log_close_fp32=_pad_and_gather(den.denoised_log_close_fp32, 0.0),
        trend_level_log_fp32=_pad_and_gather(den.trend_level_log_fp32, 0.0),
        causal_slope_fp32=_pad_and_gather(den.causal_slope_fp32, 0.0),
        causal_curvature_fp32=_pad_and_gather(den.causal_curvature_fp32, 0.0),
        causal_realized_vol_fp32=_pad_and_gather(den.causal_realized_vol_fp32, 0.0),
        raw_snr_db_fp32=_pad_and_gather(den.raw_snr_db_fp32, _SNR_DB_MIN),
        snr_db_fp32=_pad_and_gather(den.snr_db_fp32, _SNR_DB_MIN),
        noise_suppression_ratio_fp32=_pad_and_gather(den.noise_suppression_ratio_fp32, 0.0),
        hallucination_risk_gate_fp32=_pad_and_gather(den.hallucination_risk_gate_fp32, 0.0),
        spike_clamped_mask=_pad_and_gather(den.spike_clamped_mask, False),
        wick_clamped_mask=_pad_and_gather(den.wick_clamped_mask, False),
        volume_confirmed_jump_fp32=_pad_and_gather(den.volume_confirmed_jump_fp32, 0.0),
        presence_i8=_pad_and_gather(den.presence_i8, PRESENCE_ERA_ABSENT),
        ohlc_presence_i8=_pad_and_gather(den.ohlc_presence_i8, PRESENCE_ERA_ABSENT),
        volume_presence_i8=_pad_and_gather(den.volume_presence_i8, PRESENCE_ERA_ABSENT),
    )


# ---------------------------------------------------------------------------
# Denoised Geometric Candle Feature Extractor (14 Scale-Invariant Features)
# ---------------------------------------------------------------------------


def extract_denoised_candle_geometry_fp32(
    denoised_out: CausalDenoisingOutput,
) -> Tensor:
    """Extract 14 strictly causal, scale-invariant geometric & regime features in pure ``FP32``.

    Feature ordering matches ``DENOISED_GEOMETRY_FEATURE_NAMES``:
    ``(last_body_ratio, mean_body_ratio, last_wick_asymmetry, mean_wick_asymmetry,
    garman_klass_vol, yang_zhang_vol, marubozu_doji_entropy, volume_price_divergence,
    causal_trend_slope_norm, causal_trend_curvature_norm, window_snr_norm,
    window_noise_suppression_ratio, ln_span, ln_causal_med_tr)``.

    Guarantees:
    - Exact multiplicative price-scale invariance (``<= 1e-6``; ``0.000e+00`` on FP64 inputs).
    - #2245 Guard #1 flat-bar floor on body/wick ratios & smooth sqrt stabilizer (zero explosion
      on ``5e-7`` rounding dust).
    - #2245 Guard #2 explicit causal scale/regime features ``ln_span`` & ``ln_causal_med_tr``.
    - Honest ``0.0`` on OHLC-dependent / volume-dependent features under ``ERA_ABSENT = -1``.
    - Zero NaN/Inf even on constant flatlines or 100% absent windows.
    """
    _validate_denoised_output_ieee_fp32_or_fp64(denoised_out)
    ohlcv = denoised_out.denoised_ohlcv_fp32
    assert_strict_ieee_fp32_runtime(ohlcv.device)
    if ohlcv.ndim < 2 or int(ohlcv.shape[-1]) != 5:
        raise ValueError(
            f"denoised_ohlcv_fp32 must have shape (..., W, 5), got {tuple(ohlcv.shape)}"
        )
    prefix_shape = tuple(int(s) for s in ohlcv.shape[:-2])
    w_bars = int(ohlcv.shape[-2])
    if w_bars < 1:
        raise ValueError(
            f"extract_denoised_candle_geometry_fp32 requires W_bars >= 1, got {w_bars}"
        )
    device = ohlcv.device
    m_batch = math.prod(prefix_shape) if prefix_shape else 1
    if m_batch == 0:
        return torch.zeros(
            (*prefix_shape, NUM_GEOMETRY_FEATURES), dtype=torch.float32, device=device
        )

    x64 = ohlcv.to(dtype=torch.float64).reshape(m_batch, w_bars, 5)
    log_ohlc64 = denoised_out.denoised_log_ohlc_fp32.to(dtype=torch.float64).reshape(
        m_batch, w_bars, 4
    )
    pres = denoised_out.presence_i8.reshape(m_batch, w_bars)
    ohlc_p = denoised_out.ohlc_presence_i8.reshape(m_batch, w_bars)
    vol_p = denoised_out.volume_presence_i8.reshape(m_batch, w_bars)
    slope = denoised_out.causal_slope_fp32.to(dtype=torch.float64).reshape(m_batch, w_bars)
    curv = denoised_out.causal_curvature_fp32.to(dtype=torch.float64).reshape(m_batch, w_bars)
    rvol = denoised_out.causal_realized_vol_fp32.to(dtype=torch.float64).reshape(m_batch, w_bars)
    snr_db = denoised_out.snr_db_fp32.to(dtype=torch.float64).reshape(m_batch, w_bars)
    nsr = denoised_out.noise_suppression_ratio_fp32.to(dtype=torch.float64).reshape(m_batch, w_bars)

    active_bar = pres != PRESENCE_ERA_ABSENT
    active_ohlc = active_bar & (ohlc_p != PRESENCE_ERA_ABSENT)
    active_vol = active_bar & (vol_p != PRESENCE_ERA_ABSENT)

    zeros = torch.zeros((m_batch, w_bars), dtype=torch.float64, device=device)
    z_row = torch.zeros(m_batch, dtype=torch.float64, device=device)

    y_c = torch.where(active_bar, log_ohlc64[:, :, 3], zeros)
    y_o = torch.where(active_ohlc, log_ohlc64[:, :, 0], y_c)
    y_top = torch.maximum(y_o, y_c)
    y_bot = torch.minimum(y_o, y_c)
    y_h = torch.where(active_ohlc, torch.maximum(log_ohlc64[:, :, 1], y_top), y_c)
    y_l = torch.where(active_ohlc, torch.minimum(log_ohlc64[:, :, 2], y_bot), y_c)
    v_p = torch.where(active_vol, x64[:, :, 4].clamp(min=0.0), zeros)

    # Strictly causal window median TR & #2245 floored span_core (zero price-scale dependence!)
    idx_w = (
        torch.arange(w_bars, dtype=torch.int64, device=device).unsqueeze(0).expand(m_batch, w_bars)
    )
    last_bar_idx = torch.where(active_bar, idx_w, torch.full_like(idx_w, -1)).amax(dim=-1)
    has_bar = last_bar_idx >= 0
    (
        _y_min,
        _y_max,
        _raw_span,
        causal_med_tr,
        span_core,
        yc_prev,
        prev_c_ok,
    ) = _compute_causal_window_tr_and_span_fp64(y_h, y_l, y_c, active_bar, active_ohlc, has_bar)
    ratio_floor = torch.maximum(
        (_FLAT_BAR_TR_RATIO_MULT * causal_med_tr).unsqueeze(-1),
        torch.full((m_batch, 1), FLAT_BAR_LOG_SPAN_FLOOR, dtype=torch.float64, device=device),
    )

    # Dimensionless scale-invariant log-ratios (zero price-rounding amplification!)
    log_co = torch.where(active_ohlc, y_c - y_o, zeros)
    log_hl = torch.where(active_ohlc, (y_h - y_l).clamp(min=0.0), zeros)
    uw = torch.where(active_ohlc, (y_h - y_top).clamp(min=0.0), zeros)
    lw = torch.where(active_ohlc, (y_bot - y_l).clamp(min=0.0), zeros)

    # 1 & 2. Body ratio with #2245 Guard #1 flat-bar denominator floor (dust -> ~0.0, never ±1.0!)
    body_denom = torch.maximum(log_hl, ratio_floor)
    body_ratio = torch.where(active_ohlc, (log_co / body_denom).clamp(-1.0, 1.0), zeros)
    ohlc_cnt = active_ohlc.sum(dim=-1)
    last_ohlc_idx = torch.where(active_ohlc, idx_w, torch.full_like(idx_w, -1)).amax(dim=-1)
    has_ohlc = last_ohlc_idx >= 0
    last_body_ratio = torch.where(
        has_ohlc,
        torch.gather(body_ratio, -1, last_ohlc_idx.clamp(min=0).unsqueeze(-1)).squeeze(-1),
        z_row,
    )
    mean_body_ratio = torch.where(
        ohlc_cnt >= 1,
        torch.where(active_ohlc, body_ratio, zeros).sum(dim=-1)
        / ohlc_cnt.clamp(min=1).to(dtype=torch.float64),
        z_row,
    )

    # 3 & 4. Wick asymmetry with #2245 Guard #1 flat-bar denominator floor (dust -> ~0.0!)
    wick_sum = uw + lw
    wick_denom = torch.maximum(wick_sum, ratio_floor)
    wick_asym = torch.where(active_ohlc, ((uw - lw) / wick_denom).clamp(-1.0, 1.0), zeros)
    last_wick_asym = torch.where(
        has_ohlc,
        torch.gather(wick_asym, -1, last_ohlc_idx.clamp(min=0).unsqueeze(-1)).squeeze(-1),
        z_row,
    )
    mean_wick_asym = torch.where(
        ohlc_cnt >= 1,
        torch.where(active_ohlc, wick_asym, zeros).sum(dim=-1)
        / ohlc_cnt.clamp(min=1).to(dtype=torch.float64),
        z_row,
    )

    # 5. Garman-Klass (1980) causal volatility (smooth sqrt avoids 0/0 grad explosion on flat bars!)
    gk_term = 0.5 * log_hl.square() - _GK_COEFF * log_co.square()
    gk_var = torch.where(
        ohlc_cnt >= 1,
        (
            torch.where(active_ohlc, gk_term, zeros).sum(dim=-1)
            / ohlc_cnt.clamp(min=1).to(dtype=torch.float64)
        ).clamp(min=0.0),
        z_row,
    )
    garman_klass_vol = torch.where(
        gk_var > 0.0,
        (torch.sqrt(gk_var + _VOL_SQRT_EPS_SQ) - _VOL_SQRT_EPS).clamp(min=0.0),
        z_row,
    )

    # 6. Yang-Zhang (2000) causal volatility (graceful close-to-close fallback on 1926 close-only!)
    valid_cc = active_bar & prev_c_ok
    log_cc = torch.where(valid_cc, y_c - yc_prev, zeros)

    valid_oc_gap = active_ohlc & prev_c_ok
    log_overnight = torch.where(valid_oc_gap, y_o - yc_prev, zeros)
    log_hc = torch.where(active_ohlc, y_h - y_c, zeros)
    log_ho = torch.where(active_ohlc, y_h - y_o, zeros)
    log_lc = torch.where(active_ohlc, y_l - y_c, zeros)
    log_lo = torch.where(active_ohlc, y_l - y_o, zeros)
    rs_term = (log_hc * log_ho + log_lc * log_lo).clamp(min=0.0)

    gap_cnt = valid_oc_gap.sum(dim=-1)
    cc_cnt = valid_cc.sum(dim=-1)

    def _sample_var(vals: Tensor, mask: Tensor, cnt: Tensor) -> Tensor:
        mean_v = torch.where(mask, vals, zeros).sum(dim=-1) / cnt.clamp(min=1).to(
            dtype=torch.float64
        )
        diff_v = torch.where(mask, vals - mean_v.unsqueeze(-1), zeros)
        return diff_v.square().sum(dim=-1) / (cnt - 1).clamp(min=1).to(dtype=torch.float64)

    var_o = _sample_var(log_overnight, valid_oc_gap, gap_cnt)
    var_c = _sample_var(log_co, active_ohlc, ohlc_cnt)
    var_rs = torch.where(active_ohlc, rs_term, zeros).sum(dim=-1) / ohlc_cnt.clamp(min=1).to(
        dtype=torch.float64
    )
    m_f = ohlc_cnt.clamp(min=2).to(dtype=torch.float64)
    k_yz = 0.34 / (1.34 + (m_f + 1.0) / (m_f - 1.0))
    yz_var_ohlc = (var_o + k_yz * var_c + (1.0 - k_yz) * var_rs).clamp(min=0.0)
    cc_var = torch.where(cc_cnt >= 2, _sample_var(log_cc, valid_cc, cc_cnt).clamp(min=0.0), z_row)
    use_yz_ohlc = (ohlc_cnt >= 2) & (gap_cnt >= 2)
    yz_var_sel = torch.where(use_yz_ohlc, yz_var_ohlc, cc_var)
    yang_zhang_vol = torch.where(
        yz_var_sel > 0.0,
        (torch.sqrt(yz_var_sel + _VOL_SQRT_EPS_SQ) - _VOL_SQRT_EPS).clamp(min=0.0),
        z_row,
    )

    # 7. Marubozu / Balanced / Doji normalized Shannon entropy in [0, 1]
    abs_br = body_ratio.abs()
    is_maru = active_ohlc & (abs_br >= 0.70)
    is_doji = active_ohlc & (abs_br <= 0.20)
    is_bal = active_ohlc & ~is_maru & ~is_doji
    denom_o = ohlc_cnt.clamp(min=1).to(dtype=torch.float64)
    p1 = is_maru.sum(dim=-1).to(dtype=torch.float64) / denom_o
    p2 = is_bal.sum(dim=-1).to(dtype=torch.float64) / denom_o
    p3 = is_doji.sum(dim=-1).to(dtype=torch.float64) / denom_o

    def _xlogx(p: Tensor) -> Tensor:
        return torch.where(p > 0.0, -p * torch.log(p.clamp(min=1e-300)), z_row)

    entropy = torch.where(
        ohlc_cnt >= 1,
        ((_xlogx(p1) + _xlogx(p2) + _xlogx(p3)) / _LOG_3).clamp(0.0, 1.0),
        z_row,
    )

    # 8. Volume-Price Divergence: causal Pearson correlation between log_cc and log1p(V)
    vp_mask = valid_cc & active_vol
    vp_cnt = vp_mask.sum(dim=-1)
    log_v = torch.where(vp_mask, torch.log1p(v_p), zeros)
    vp_denom = vp_cnt.clamp(min=1).to(dtype=torch.float64)
    r_mean = torch.where(vp_mask, log_cc, zeros).sum(dim=-1) / vp_denom
    v_mean = log_v.sum(dim=-1) / vp_denom
    dr = torch.where(vp_mask, log_cc - r_mean.unsqueeze(-1), zeros)
    dv = torch.where(vp_mask, log_v - v_mean.unsqueeze(-1), zeros)
    cov_rv = (dr * dv).sum(dim=-1)
    ss_r = dr.square().sum(dim=-1)
    ss_v = dv.square().sum(dim=-1)
    prod_rv = (ss_r * ss_v).clamp(min=0.0)
    norm_rv = torch.sqrt(prod_rv + 1e-16)
    vp_div = torch.where(
        (vp_cnt >= 3) & (ss_r > _SNR_TICK_VAR_FLOOR * 0.25) & (ss_v > 1e-12),
        (cov_rv / norm_rv).clamp(-1.0, 1.0),
        z_row,
    )

    # 9-12. Causal slope, curvature, SNR & NSR at the decision bar (last valid bar in window)
    lb_safe = last_bar_idx.clamp(min=0).unsqueeze(-1)
    last_slope = torch.where(has_bar, torch.gather(slope, -1, lb_safe).squeeze(-1), z_row)
    last_curv = torch.where(has_bar, torch.gather(curv, -1, lb_safe).squeeze(-1), z_row)
    last_rvol = torch.where(has_bar, torch.gather(rvol, -1, lb_safe).squeeze(-1), z_row)
    last_snr = torch.where(has_bar, torch.gather(snr_db, -1, lb_safe).squeeze(-1), z_row)
    last_nsr = torch.where(has_bar, torch.gather(nsr, -1, lb_safe).squeeze(-1), z_row)

    vol_scale = torch.maximum(last_rvol, yang_zhang_vol).clamp(min=FLAT_BAR_LOG_SPAN_FLOOR)
    slope_norm = torch.where(has_bar, torch.tanh(last_slope / (3.0 * vol_scale)), z_row)
    curv_norm = torch.where(has_bar, torch.tanh(last_curv / (3.0 * vol_scale)), z_row)
    snr_norm = torch.where(has_bar, torch.tanh(last_snr / 15.0), z_row)
    nsr_clean = torch.where(has_bar, last_nsr.clamp(0.0, 1.0), z_row)

    # 13-14. #2245 Guard #2: Causal log-scale/volatility-regime features (scale invariant).
    ln_span = torch.where(
        has_bar,
        torch.log(span_core.squeeze(-1).clamp(min=FLAT_BAR_LOG_SPAN_FLOOR)).clamp(
            _LN_FLOOR, _LN_CEIL
        ),
        z_row,
    )
    ln_causal_med_tr = torch.where(
        has_bar,
        torch.log(causal_med_tr.clamp(min=FLAT_BAR_LOG_SPAN_FLOOR)).clamp(_LN_FLOOR, _LN_CEIL),
        z_row,
    )

    feats = torch.stack(
        (
            last_body_ratio,
            mean_body_ratio,
            last_wick_asym,
            mean_wick_asym,
            garman_klass_vol.clamp(0.0, 5.0),
            yang_zhang_vol.clamp(0.0, 5.0),
            entropy,
            vp_div,
            slope_norm,
            curv_norm,
            snr_norm,
            nsr_clean,
            ln_span,
            ln_causal_med_tr,
        ),
        dim=-1,
    )
    return _guard_backward_fp32(
        feats.to(dtype=torch.float32).reshape(*prefix_shape, NUM_GEOMETRY_FEATURES)
    )


# ---------------------------------------------------------------------------
# Component 3: AntiHallucinationConfidenceGate & DenoisedCandleVisualSignalBridge
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CandleVisualBridgeConfig:
    """Configuration for ``DenoisedCandleVisualSignalBridge`` (strictly ``F1``-``F5`` ONLY)."""

    family_id: str = "F1"
    hidden_dim: int = 64
    cnn_base_channels: int = 16
    visual_embed_dim: int = 32
    geom_embed_dim: int = 24
    scale_embed_dim: int = 16
    bottleneck_dim: int = 32
    arm_mode: SignalArmMode | str = SignalArmMode.DENOISED_CANDLE_CNN
    renderer_config: CandleImageRendererConfig = CandleImageRendererConfig()
    enabled: bool = True
    isolate_init_rng: bool = True
    init_seed: int = 15031
    eps: float = 1e-6

    def __post_init__(self) -> None:
        assert_canonical_family_id(self.family_id)
        _require_strict_int(self.hidden_dim, "hidden_dim", min_value=1)
        bc = _require_strict_int(self.cnn_base_channels, "cnn_base_channels", min_value=4)
        if bc % 4 != 0:
            raise ValueError(f"cnn_base_channels must be divisible by 4 for GroupNorm, got {bc}")
        _require_strict_int(self.visual_embed_dim, "visual_embed_dim", min_value=4)
        _require_strict_int(self.geom_embed_dim, "geom_embed_dim", min_value=4)
        _require_strict_int(self.scale_embed_dim, "scale_embed_dim", min_value=2)
        _require_strict_int(self.bottleneck_dim, "bottleneck_dim", min_value=4)
        if isinstance(self.arm_mode, SignalArmMode):
            pass_mode = self.arm_mode
        elif type(self.arm_mode) is str:
            try:
                pass_mode = SignalArmMode(self.arm_mode.strip().lower())
            except ValueError as exc:
                raise ValueError(
                    f"Unsupported arm_mode={self.arm_mode!r}; expected one of "
                    f"{[m.value for m in SignalArmMode]}"
                ) from exc
        else:
            raise TypeError(
                f"arm_mode must be SignalArmMode or str, got {type(self.arm_mode).__name__}"
            )
        object.__setattr__(self, "arm_mode", pass_mode)
        if not isinstance(self.renderer_config, CandleImageRendererConfig):
            raise TypeError(
                "renderer_config must be CandleImageRendererConfig, "
                f"got {type(self.renderer_config).__name__}"
            )
        _require_strict_bool(self.enabled, "enabled")
        _require_strict_bool(self.isolate_init_rng, "isolate_init_rng")
        _require_strict_int(self.init_seed, "init_seed", min_value=0)
        _require_finite_float(self.eps, "eps", strictly_positive=True)


@dataclass(frozen=True, slots=True)
class CandleSignalBridgeOutput:
    """Output bundle emitted by ``DenoisedCandleVisualSignalBridge``."""

    hidden_out: Tensor
    delta: Tensor
    effective_gate: Tensor
    hallucination_risk_gate: Tensor
    snr_db: Tensor
    noise_suppression_ratio: Tensor
    candle_images: Tensor | None
    geometric_features: Tensor | None
    denoised_ohlcv: Tensor | None
    arm_mode: SignalArmMode
    family_id: str
    enabled: bool
    scale_regime: Tensor | None = None


class AntiHallucinationConfidenceGate(nn.Module):
    """Pure-``FP32`` anti-hallucination confidence gate with Single-Zero terminal ``w_out = 0``.

    Scales residual projection ``w_out(h_fused)`` by:
    ``g_eff = hallucination_risk_gate_fp32 * sigmoid(gate_proj([h_fused, snr, nsr, gate, reg]))``
    where ONLY ``w_out.weight = 0.0`` and ``w_out.bias = 0.0`` (Single-Zero, NEVER Double-Zero
    FM-5!), enforcing strict IEEE ``FP32`` (#1934) in both ``forward()`` and ``backward()``:
    - Step-0 forward delta is literal ``0.000e+00``.
    - Step-0 ``dL / d(w_out.weight)`` and ``dL / d(w_out.bias)`` are LIVE and NON-ZERO on valid
      high-SNR tokens.
    - ``ERA_ABSENT`` tokens (``hallucination_risk_gate_fp32 == 0.0``) produce literal ``0.000e+00``
      delta even AFTER ``w_out`` is trained non-zero!
    """

    def __init__(self, bottleneck_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.bottleneck_dim = _require_strict_int(bottleneck_dim, "bottleneck_dim", min_value=1)
        self.hidden_dim = _require_strict_int(hidden_dim, "hidden_dim", min_value=1)
        # Non-zero learned confidence gate initialized strictly > 0 (~0.73 via bias = +1.0)
        # Inputs: [h_fused, snr_norm, nsr, gate, z_ln_span, z_ln_med_tr]
        self.gate_proj = nn.Linear(self.bottleneck_dim + 5, 1, bias=True, dtype=torch.float32)
        # Single-Zero terminal residual projection (weight = 0.0, bias = 0.0)
        self.w_out = nn.Linear(self.bottleneck_dim, self.hidden_dim, bias=True, dtype=torch.float32)
        self._init_weights()

    def _init_weights(self) -> None:
        with torch.no_grad():
            nn.init.xavier_uniform_(self.gate_proj.weight, gain=0.5)
            nn.init.constant_(self.gate_proj.bias, 1.0)
            nn.init.zeros_(self.w_out.weight)
            nn.init.zeros_(self.w_out.bias)

    def reset_single_zero(self) -> None:
        """Reset ONLY terminal ``w_out.weight`` and ``w_out.bias`` to exact ``0.0``."""
        with torch.no_grad():
            nn.init.zeros_(self.w_out.weight)
            nn.init.zeros_(self.w_out.bias)

    def forward(
        self,
        h_fused: Tensor,
        hallucination_risk_gate: Tensor,
        snr_db: Tensor,
        noise_suppression_ratio: Tensor,
        *,
        scale_regime: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return ``(delta, effective_gate)`` in pure IEEE ``FP32`` with #1934 fwd+bwd guards."""
        _assert_ieee_fp32_or_fp64_tensor(h_fused, "h_fused")
        _assert_ieee_fp32_or_fp64_tensor(hallucination_risk_gate, "hallucination_risk_gate")
        _assert_ieee_fp32_or_fp64_tensor(snr_db, "snr_db")
        _assert_ieee_fp32_or_fp64_tensor(noise_suppression_ratio, "noise_suppression_ratio")
        assert_strict_ieee_fp32_runtime(h_fused.device)
        _assert_module_params_strict_fp32(self)

        h32 = h_fused.to(dtype=torch.float32)
        gate_col = hallucination_risk_gate.to(dtype=torch.float32).unsqueeze(-1).clamp(0.0, 1.0)
        snr_col = torch.tanh(snr_db.to(dtype=torch.float32).unsqueeze(-1) / 15.0)
        nsr_col = noise_suppression_ratio.to(dtype=torch.float32).unsqueeze(-1).clamp(0.0, 1.0)
        if scale_regime is None:
            reg32 = torch.zeros((*h32.shape[:-1], 2), dtype=torch.float32, device=h32.device)
        else:
            _assert_ieee_fp32_or_fp64_tensor(scale_regime, "scale_regime")
            if tuple(int(s) for s in scale_regime.shape) != (
                *tuple(int(s) for s in h32.shape[:-1]),
                2,
            ):
                raise ValueError(
                    f"scale_regime shape {tuple(scale_regime.shape)} != "
                    f"{(*tuple(int(s) for s in h32.shape[:-1]), 2)}"
                )
            reg32 = scale_regime.to(dtype=torch.float32)

        gate_inp = torch.cat((h32, snr_col, nsr_col, gate_col, reg32), dim=-1)
        learned_conf = torch.sigmoid(self.gate_proj(gate_inp))
        eff_gate = gate_col * learned_conf
        raw_delta = self.w_out(h32)
        delta = eff_gate * raw_delta
        return _guard_backward_fp32(delta, self), _guard_backward_fp32(eff_gate, self)


class _JKXDepthwiseSeparableCandleCNN(nn.Module):
    """Compact Jiang-Kelly-Xiu-style pure-``FP32`` depthwise-separable 2D CNN with FiLM.

    Strictly per-sample ``GroupNorm`` + per-sample FiLM scale/regime modulation (``#2245``
    Guard #2) guarantees literal ``0.000e+00`` FM-8 cross-market bleed in both forward and
    backward passes while preserving full awareness of absolute volatility regime (e.g.,
    ``5 bps`` vs ``500 bps``). Adaptive vertical/horizontal pooling handles any ``H >= 8``
    and any ``W_bars >= 2`` (including ``W in {5, 20, 60}``).
    """

    def __init__(self, base_channels: int, visual_embed_dim: int) -> None:
        super().__init__()
        c1 = int(base_channels)
        c2 = int(base_channels * 2)
        groups1 = min(4, c1)
        groups2 = min(8, c2)

        # Block 1: Tall J-K-X vertical receptive field (5, 3) preserving horizontal bar resolution
        self.dw1 = nn.Conv2d(
            NUM_CANDLE_IMAGE_CHANNELS,
            NUM_CANDLE_IMAGE_CHANNELS,
            kernel_size=(5, 3),
            padding=(2, 1),
            groups=NUM_CANDLE_IMAGE_CHANNELS,
            bias=False,
            dtype=torch.float32,
        )
        self.pw1 = nn.Conv2d(
            NUM_CANDLE_IMAGE_CHANNELS, c1, kernel_size=1, bias=True, dtype=torch.float32
        )
        self.gn1 = nn.GroupNorm(groups1, c1, dtype=torch.float32)
        self.film1 = nn.Linear(2, 2 * c1, bias=True, dtype=torch.float32)

        # Block 2: Deeper vertical+horizontal pattern morphology
        self.dw2 = nn.Conv2d(
            c1, c1, kernel_size=(5, 3), padding=(2, 1), groups=c1, bias=False, dtype=torch.float32
        )
        self.pw2 = nn.Conv2d(c1, c2, kernel_size=1, bias=True, dtype=torch.float32)
        self.gn2 = nn.GroupNorm(groups2, c2, dtype=torch.float32)
        self.film2 = nn.Linear(2, 2 * c2, bias=True, dtype=torch.float32)

        # Block 3: Local 3x3 cross-bar context
        self.dw3 = nn.Conv2d(
            c2, c2, kernel_size=(3, 3), padding=(1, 1), groups=c2, bias=False, dtype=torch.float32
        )
        self.pw3 = nn.Conv2d(c2, c2, kernel_size=1, bias=True, dtype=torch.float32)
        self.gn3 = nn.GroupNorm(groups2, c2, dtype=torch.float32)
        self.film3 = nn.Linear(2, 2 * c2, bias=True, dtype=torch.float32)

        self.avg_pool = nn.AdaptiveAvgPool2d((2, 2))
        self.max_pool = nn.AdaptiveMaxPool2d((2, 2))
        self.proj = nn.Linear(c2 * 8, visual_embed_dim, bias=True, dtype=torch.float32)
        self._init_weights()

    def _init_weights(self) -> None:
        with torch.no_grad():
            for mod in (self.dw1, self.pw1, self.dw2, self.pw2, self.dw3, self.pw3):
                nn.init.kaiming_normal_(mod.weight, mode="fan_out", nonlinearity="relu")
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            # Zero bias -> exact identity (gamma=1, beta=0) at canonical daily regime z=(0, 0),
            # while non-zero Xavier weight differentiates 5 bps vs 500 bps out-of-the-box!
            for film in (self.film1, self.film2, self.film3):
                nn.init.xavier_uniform_(film.weight, gain=1.0)
                nn.init.zeros_(film.bias)
            nn.init.xavier_uniform_(self.proj.weight, gain=1.0)
            nn.init.zeros_(self.proj.bias)

    @staticmethod
    def _apply_film(feat: Tensor, film_layer: nn.Linear, scale_z: Tensor) -> Tensor:
        mod = 0.35 * torch.tanh(film_layer(scale_z))
        d_gamma, beta = mod.chunk(2, dim=-1)
        return feat * (1.0 + d_gamma.unsqueeze(-1).unsqueeze(-1)) + beta.unsqueeze(-1).unsqueeze(-1)

    def forward(self, images: Tensor, scale_z: Tensor | None = None) -> Tensor:
        """Encode ``(M, 6, H, W_bars)`` pure ``FP32`` candle images -> ``(M, visual_embed_dim)``."""
        sz = (
            torch.zeros((images.shape[0], 2), dtype=torch.float32, device=images.device)
            if scale_z is None
            else scale_z
        )
        h = F.silu(self._apply_film(self.gn1(self.pw1(self.dw1(images))), self.film1, sz))
        h = F.max_pool2d(h, kernel_size=(2, 1))
        h = F.silu(self._apply_film(self.gn2(self.pw2(self.dw2(h))), self.film2, sz))
        h = F.max_pool2d(h, kernel_size=(2, 1))
        h = F.silu(self._apply_film(self.gn3(self.pw3(self.dw3(h))), self.film3, sz))
        pooled = torch.cat((self.avg_pool(h), self.max_pool(h)), dim=1).flatten(1)
        return self.proj(pooled)


class DenoisedCandleVisualSignalBridge(nn.Module):
    """Opt-in pure-``FP32`` denoised candlestick vision + geometry bridge for ``F1``-``F5`` ONLY.

    Hard V15 Invariants:
    1. **Strictly 5 Canonical Families Only (``F1``-``F5``):** Never a 6th family.
    2. **Pure IEEE ``FP32`` Parameters (#1934):** All ``nn.Parameter`` strictly ``torch.float32``;
       zero ``BF16``/``FP16``/``FP8``/``TF32``/``autocast``; fail-closed runtime guards.
    3. **Bit-Exact Off-Switch (``enabled=False => 0.000e+00``):** Returns ``hidden`` unmodified
       with literal ``0.000e+00`` delta and zero RNG consumption.
    4. **Single-Zero ``W_out = 0`` (Never Double-Zero FM-5):** Step-0 forward delta is literal
       ``0.000e+00`` while ``dL/dW_out`` is live & non-zero at Step 0 and all upstream CNN/MLP
       gradients are live & finite at Step 1.
    5. **Strict Causality (``0.000e+00`` future drift) & FM-8 Isolation (``0.000e+00`` cross-market
       bleed, forward + backward) & Price-Scale Invariance (``<= 1e-6`` on images & features).**
    6. **Honest ``ERA_ABSENT (-1)``:** Close-only 1926 eras render zero synthetic wicks/volume;
       fully absent windows yield literal ``0.000e+00`` delta even with non-zero trained ``w_out``.
    """

    def __init__(self, config: CandleVisualBridgeConfig | None = None) -> None:
        super().__init__()
        self.config: CandleVisualBridgeConfig = (
            CandleVisualBridgeConfig() if config is None else config
        )
        self.family_id: str = assert_canonical_family_id(self.config.family_id)
        self.hidden_dim: int = int(self.config.hidden_dim)
        self.arm_mode: SignalArmMode = self.config.arm_mode
        self.enabled: bool = bool(self.config.enabled)

        self.renderer: CausalCandlestickImageRenderer = CausalCandlestickImageRenderer(
            self.config.renderer_config
        )
        self.cascade: CausalDenoisingCascade = self.renderer.cascade

        fork_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        if self.config.isolate_init_rng:
            with torch.random.fork_rng(devices=fork_devices):
                torch.default_generator.manual_seed(int(self.config.init_seed))
                self._build_layers()
        else:
            self._build_layers()

    def _build_layers(self) -> None:
        cfg = self.config
        self.visual_cnn: _JKXDepthwiseSeparableCandleCNN | None
        if self.arm_mode == SignalArmMode.DENOISED_CANDLE_CNN:
            self.visual_cnn = _JKXDepthwiseSeparableCandleCNN(
                cfg.cnn_base_channels, cfg.visual_embed_dim
            )
            fuse_in_dim = cfg.visual_embed_dim + cfg.geom_embed_dim + cfg.scale_embed_dim
        else:
            self.visual_cnn = None
            fuse_in_dim = cfg.geom_embed_dim + cfg.scale_embed_dim

        self.geom_norm_w = nn.Parameter(torch.ones(NUM_GEOMETRY_FEATURES, dtype=torch.float32))
        self.geom_proj = nn.Linear(
            NUM_GEOMETRY_FEATURES, cfg.geom_embed_dim, bias=True, dtype=torch.float32
        )
        # Dedicated causal log-scale/regime branch (#2245 Guard #2: ln_span, ln_causal_med_tr)
        self.scale_proj = nn.Linear(2, cfg.scale_embed_dim, bias=True, dtype=torch.float32)
        self.fuse_norm_w = nn.Parameter(torch.ones(fuse_in_dim, dtype=torch.float32))
        self.fc_fuse = nn.Linear(fuse_in_dim, cfg.bottleneck_dim, bias=True, dtype=torch.float32)
        self.out_norm_w = nn.Parameter(torch.ones(cfg.bottleneck_dim, dtype=torch.float32))
        self.confidence_gate = AntiHallucinationConfidenceGate(cfg.bottleneck_dim, cfg.hidden_dim)

        with torch.no_grad():
            nn.init.xavier_uniform_(self.geom_proj.weight, gain=1.0)
            nn.init.zeros_(self.geom_proj.bias)
            nn.init.xavier_uniform_(self.scale_proj.weight, gain=1.0)
            nn.init.zeros_(self.scale_proj.bias)
            nn.init.xavier_uniform_(self.fc_fuse.weight, gain=1.0)
            nn.init.zeros_(self.fc_fuse.bias)

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = _require_strict_bool(enabled, "enabled")

    def reset_single_zero(self) -> None:
        """Reset ONLY terminal ``w_out.weight`` and ``w_out.bias`` to exact ``0.0``."""
        self.confidence_gate.reset_single_zero()

    def _assert_all_params_strict_fp32(self) -> None:
        _assert_module_params_strict_fp32(self)

    def forward(
        self,
        hidden: Tensor,
        ohlcv_window: Tensor | np.ndarray,
        *,
        presence_i8: Tensor | np.ndarray | None = None,
        ohlc_presence_i8: Tensor | np.ndarray | None = None,
        volume_presence_i8: Tensor | np.ndarray | None = None,
        fm8_partition_ids: Tensor | np.ndarray | None = None,
        timestamps_ns: Tensor | np.ndarray | None = None,
        data_mode: DataMode | str | int = DataMode.MODE_A_PRE2024,
        enabled: bool | None = None,
    ) -> CandleSignalBridgeOutput:
        """Apply opt-in causal denoised candle visual+geometric conditioning to ``hidden``.

        Parameters
        ----------
        hidden : Tensor
            Backbone representation of shape ``(*prefix, hidden_dim)`` in IEEE ``FP32`` / ``FP64``.
        ohlcv_window : Tensor | np.ndarray
            Strictly causal OHLCV window of shape ``(*prefix, W_bars, 5)`` with ``W_bars >= 2``.
        """
        if enabled is not None:
            _require_strict_bool(enabled, "enabled")
        is_enabled = self.enabled if enabled is None else enabled

        _assert_ieee_fp32_or_fp64_tensor(hidden, "hidden")
        assert_strict_ieee_fp32_runtime(hidden.device)
        self._assert_all_params_strict_fp32()

        if hidden.ndim < 1:
            raise ValueError(
                f"hidden must have shape (*prefix, {self.hidden_dim}) with ndim >= 1, "
                f"got 0-D scalar tensor"
            )
        if int(hidden.shape[-1]) != self.hidden_dim:
            raise ValueError(
                f"hidden last dim {hidden.shape[-1]} != hidden_dim ({self.hidden_dim})"
            )
        prefix_shape = tuple(int(s) for s in hidden.shape[:-1])

        if not is_enabled:
            zeros_pref = torch.zeros(prefix_shape, dtype=torch.float32, device=hidden.device)
            return CandleSignalBridgeOutput(
                hidden_out=hidden,
                delta=torch.zeros_like(hidden),
                effective_gate=zeros_pref.unsqueeze(-1),
                hallucination_risk_gate=zeros_pref,
                snr_db=zeros_pref,
                noise_suppression_ratio=zeros_pref,
                candle_images=None,
                geometric_features=None,
                denoised_ohlcv=None,
                arm_mode=self.arm_mode,
                family_id=self.family_id,
                enabled=False,
            )

        if hidden.numel() > 0 and not bool(torch.isfinite(hidden.detach()).all().item()):
            raise ValueError("NON-FINITE hidden passed to DenoisedCandleVisualSignalBridge")

        ohlcv_t = _coerce_ieee_float_tensor(ohlcv_window, "ohlcv_window", device=hidden.device)
        if ohlcv_t.ndim < 2 or int(ohlcv_t.shape[-1]) != 5:
            raise ValueError(
                f"ohlcv_window must have shape (*prefix, W_bars, 5), got {tuple(ohlcv_t.shape)}"
            )
        if tuple(int(s) for s in ohlcv_t.shape[:-2]) != prefix_shape:
            raise ValueError(
                f"ohlcv_window prefix {tuple(ohlcv_t.shape[:-2])} != hidden prefix {prefix_shape}"
            )
        w_bars = int(ohlcv_t.shape[-2])
        if w_bars < 2:
            raise ValueError(f"ohlcv_window requires W_bars >= 2, got {w_bars}")

        if self.arm_mode == SignalArmMode.RAW_OHLCV_GEOMETRY:
            den_out = _build_passthrough_denoising_output(
                ohlcv_t,
                presence_i8=presence_i8,
                ohlc_presence_i8=ohlc_presence_i8,
                volume_presence_i8=volume_presence_i8,
                fm8_partition_ids=fm8_partition_ids,
                timestamps_ns=timestamps_ns,
                data_mode=data_mode,
                ohlc_ordering_rtol=self.config.renderer_config.denoising_config.ohlc_ordering_rtol,
            )
            images: Tensor | None = None
        elif self.arm_mode == SignalArmMode.DENOISED_GEOMETRY:
            den_out = self.cascade.denoise(
                ohlcv_t,
                presence_i8=presence_i8,
                ohlc_presence_i8=ohlc_presence_i8,
                volume_presence_i8=volume_presence_i8,
                fm8_partition_ids=fm8_partition_ids,
                timestamps_ns=timestamps_ns,
                data_mode=data_mode,
            )
            images = None
        else:
            images, den_out = self.renderer.render_window(
                ohlcv_t,
                presence_i8=presence_i8,
                ohlc_presence_i8=ohlc_presence_i8,
                volume_presence_i8=volume_presence_i8,
                fm8_partition_ids=fm8_partition_ids,
                timestamps_ns=timestamps_ns,
                data_mode=data_mode,
            )

        return self._project_from_extracted(hidden, den_out, images)

    def forward_sequence(
        self,
        hidden_seq: Tensor,
        ohlcv_seq: Tensor | np.ndarray,
        *,
        window_bars: int = 20,
        presence_i8: Tensor | np.ndarray | None = None,
        ohlc_presence_i8: Tensor | np.ndarray | None = None,
        volume_presence_i8: Tensor | np.ndarray | None = None,
        fm8_partition_ids: Tensor | np.ndarray | None = None,
        timestamps_ns: Tensor | np.ndarray | None = None,
        data_mode: DataMode | str | int = DataMode.MODE_A_PRE2024,
        enabled: bool | None = None,
    ) -> CandleSignalBridgeOutput:
        """Strictly causal sequence bridge on ``hidden_seq`` and ``ohlcv_seq`` ``(*prefix, T, 5)``.

        Runs causal denoising ONCE over ``0..T-1`` and slices strictly causal rolling windows
        ``[t - window_bars + 1 .. t]`` for every bar ``t``. Mutating any bar ``t' > t`` in
        ``ohlcv_seq`` or ``hidden_seq`` yields literal ``0.000e+00`` drift at all ``<= t``!
        """
        w_bars = _require_strict_int(window_bars, "window_bars", min_value=2)
        if enabled is not None:
            _require_strict_bool(enabled, "enabled")
        is_enabled = self.enabled if enabled is None else enabled

        _assert_ieee_fp32_or_fp64_tensor(hidden_seq, "hidden_seq")
        assert_strict_ieee_fp32_runtime(hidden_seq.device)
        self._assert_all_params_strict_fp32()

        if hidden_seq.ndim < 2 or int(hidden_seq.shape[-1]) != self.hidden_dim:
            raise ValueError(
                f"hidden_seq must have shape (*prefix, T, {self.hidden_dim}), "
                f"got {tuple(hidden_seq.shape)}"
            )
        seq_prefix = tuple(int(s) for s in hidden_seq.shape[:-1])
        asset_prefix = seq_prefix[:-1]
        t_len = seq_prefix[-1]

        if not is_enabled:
            zeros_pref = torch.zeros(seq_prefix, dtype=torch.float32, device=hidden_seq.device)
            return CandleSignalBridgeOutput(
                hidden_out=hidden_seq,
                delta=torch.zeros_like(hidden_seq),
                effective_gate=zeros_pref.unsqueeze(-1),
                hallucination_risk_gate=zeros_pref,
                snr_db=zeros_pref,
                noise_suppression_ratio=zeros_pref,
                candle_images=None,
                geometric_features=None,
                denoised_ohlcv=None,
                arm_mode=self.arm_mode,
                family_id=self.family_id,
                enabled=False,
            )

        if hidden_seq.numel() > 0 and not bool(torch.isfinite(hidden_seq.detach()).all().item()):
            raise ValueError("NON-FINITE hidden_seq passed to DenoisedCandleVisualSignalBridge")

        ohlcv_t = _coerce_ieee_float_tensor(ohlcv_seq, "ohlcv_seq", device=hidden_seq.device)
        if ohlcv_t.ndim < 2 or int(ohlcv_t.shape[-1]) != 5:
            raise ValueError(
                f"ohlcv_seq must have shape (*prefix, T, 5), got {tuple(ohlcv_t.shape)}"
            )
        if (
            tuple(int(s) for s in ohlcv_t.shape[:-2]) != asset_prefix
            or int(ohlcv_t.shape[-2]) != t_len
        ):
            raise ValueError(
                f"ohlcv_seq shape {tuple(ohlcv_t.shape)} incompatible with "
                f"hidden_seq {tuple(hidden_seq.shape)}"
            )

        if self.arm_mode == SignalArmMode.RAW_OHLCV_GEOMETRY:
            den_full = _build_passthrough_denoising_output(
                ohlcv_t,
                presence_i8=presence_i8,
                ohlc_presence_i8=ohlc_presence_i8,
                volume_presence_i8=volume_presence_i8,
                fm8_partition_ids=fm8_partition_ids,
                timestamps_ns=timestamps_ns,
                data_mode=data_mode,
                ohlc_ordering_rtol=self.config.renderer_config.denoising_config.ohlc_ordering_rtol,
            )
            win_bundle = _slice_causal_rolling_windows_from_denoised(
                den_full, window_bars=w_bars, end_indices=list(range(t_len))
            )
            images: Tensor | None = None
        elif self.arm_mode == SignalArmMode.DENOISED_GEOMETRY:
            den_full = self.cascade.denoise(
                ohlcv_t,
                presence_i8=presence_i8,
                ohlc_presence_i8=ohlc_presence_i8,
                volume_presence_i8=volume_presence_i8,
                fm8_partition_ids=fm8_partition_ids,
                timestamps_ns=timestamps_ns,
                data_mode=data_mode,
            )
            win_bundle = _slice_causal_rolling_windows_from_denoised(
                den_full, window_bars=w_bars, end_indices=list(range(t_len))
            )
            images = None
        else:
            if self.config.renderer_config.denoise_before_render:
                den_full = self.cascade.denoise(
                    ohlcv_t,
                    presence_i8=presence_i8,
                    ohlc_presence_i8=ohlc_presence_i8,
                    volume_presence_i8=volume_presence_i8,
                    fm8_partition_ids=fm8_partition_ids,
                    timestamps_ns=timestamps_ns,
                    data_mode=data_mode,
                )
            else:
                den_full = _build_passthrough_denoising_output(
                    ohlcv_t,
                    presence_i8=presence_i8,
                    ohlc_presence_i8=ohlc_presence_i8,
                    volume_presence_i8=volume_presence_i8,
                    fm8_partition_ids=fm8_partition_ids,
                    timestamps_ns=timestamps_ns,
                    data_mode=data_mode,
                    ohlc_ordering_rtol=self.config.renderer_config.denoising_config.ohlc_ordering_rtol,
                )
            win_bundle = _slice_causal_rolling_windows_from_denoised(
                den_full, window_bars=w_bars, end_indices=list(range(t_len))
            )
            images = self.renderer.render_from_denoised_window(win_bundle)

        return self._project_from_extracted(hidden_seq, win_bundle, images)

    def _project_from_extracted(
        self,
        hidden: Tensor,
        win_bundle: CausalDenoisingOutput,
        images: Tensor | None,
    ) -> CandleSignalBridgeOutput:
        """Fuse geometric & visual embeddings through ``AntiHallucinationConfidenceGate``."""
        prefix_shape = tuple(int(s) for s in hidden.shape[:-1])
        m_batch = math.prod(prefix_shape) if prefix_shape else 1
        device = hidden.device
        orig_dtype = hidden.dtype

        geom_fp32 = extract_denoised_candle_geometry_fp32(win_bundle)
        # Raw causal [ln_span, ln_causal_med_tr] from geometry tail (#2245 Guard #2)
        scale_regime_raw = geom_fp32[..., -2:]

        # Decision-bar (rightmost bar in causal window) anti-hallucination gate, SNR & NSR
        pres_last = win_bundle.presence_i8[..., -1]
        active_last = pres_last != PRESENCE_ERA_ABSENT
        gate_last = torch.where(
            active_last,
            win_bundle.hallucination_risk_gate_fp32[..., -1],
            torch.zeros(prefix_shape, dtype=torch.float32, device=device),
        )
        snr_last = torch.where(
            active_last,
            win_bundle.snr_db_fp32[..., -1],
            torch.full(prefix_shape, _SNR_DB_MIN, dtype=torch.float32, device=device),
        )
        nsr_last = torch.where(
            active_last,
            win_bundle.noise_suppression_ratio_fp32[..., -1],
            torch.zeros(prefix_shape, dtype=torch.float32, device=device),
        )

        if m_batch == 0:
            z_delta = torch.zeros_like(hidden)
            z_out = _guard_backward_fp32(hidden + z_delta, self)
            return CandleSignalBridgeOutput(
                hidden_out=z_out,
                delta=_guard_backward_fp32(z_delta, self),
                effective_gate=torch.zeros((*prefix_shape, 1), dtype=torch.float32, device=device),
                hallucination_risk_gate=gate_last,
                snr_db=snr_last,
                noise_suppression_ratio=nsr_last,
                candle_images=images,
                geometric_features=geom_fp32,
                denoised_ohlcv=win_bundle.denoised_ohlcv_fp32,
                arm_mode=self.arm_mode,
                family_id=self.family_id,
                enabled=True,
                scale_regime=scale_regime_raw,
            )

        geom_flat = geom_fp32.reshape(m_batch, NUM_GEOMETRY_FEATURES)
        # Standardize [ln_span, ln_causal_med_tr] around canonical daily regime (0.0 on absent!)
        has_any_win = (win_bundle.presence_i8.reshape(m_batch, -1) != PRESENCE_ERA_ABSENT).any(
            dim=-1, keepdim=True
        )
        raw_reg_flat = scale_regime_raw.reshape(m_batch, 2)
        z_ln_span = (raw_reg_flat[:, 0:1] - _LN_SPAN_CENTER) / _LN_SCALE_NORM
        z_ln_tr = (raw_reg_flat[:, 1:2] - _LN_TR_CENTER) / _LN_SCALE_NORM
        scale_z_flat = torch.where(
            has_any_win,
            torch.cat((z_ln_span, z_ln_tr), dim=-1),
            torch.zeros_like(raw_reg_flat),
        )
        # Keep geom_norm input O(1) without drowning body/wick signals in raw log magnitude
        geom_for_norm = torch.cat((geom_flat[:, :-2], scale_z_flat), dim=-1)
        g_norm = _fp64_safe_rmsnorm(geom_for_norm, self.geom_norm_w, eps=self.config.eps).to(
            dtype=torch.float32
        )
        g_emb = F.silu(self.geom_proj(g_norm))
        s_emb = torch.tanh(self.scale_proj(scale_z_flat))

        if self.visual_cnn is not None and images is not None:
            h_px = int(images.shape[-2])
            w_bars = int(images.shape[-1])
            v_emb = self.visual_cnn(
                images.reshape(m_batch, NUM_CANDLE_IMAGE_CHANNELS, h_px, w_bars),
                scale_z=scale_z_flat,
            )
            fused_in = torch.cat((v_emb, g_emb, s_emb), dim=-1)
        else:
            fused_in = torch.cat((g_emb, s_emb), dim=-1)

        fused_norm = _fp64_safe_rmsnorm(fused_in, self.fuse_norm_w, eps=self.config.eps).to(
            dtype=torch.float32
        )
        h_mid = F.silu(self.fc_fuse(fused_norm))
        h_out = _fp64_safe_rmsnorm(h_mid, self.out_norm_w, eps=self.config.eps).to(
            dtype=torch.float32
        )

        delta_flat, eff_gate_flat = self.confidence_gate(
            h_out,
            gate_last.reshape(m_batch),
            snr_last.reshape(m_batch),
            nsr_last.reshape(m_batch),
            scale_regime=scale_z_flat,
        )

        # Enforce exact 0.000e+00 delta on ERA_ABSENT decision bars
        active_flat = active_last.reshape(m_batch, 1)
        delta_flat = torch.where(active_flat, delta_flat, torch.zeros_like(delta_flat))
        eff_gate_flat = torch.where(active_flat, eff_gate_flat, torch.zeros_like(eff_gate_flat))

        delta = _guard_backward_fp32(
            delta_flat.reshape(*prefix_shape, self.hidden_dim).to(dtype=orig_dtype), self
        )
        eff_gate = _guard_backward_fp32(eff_gate_flat.reshape(*prefix_shape, 1), self)
        hidden_out = _guard_backward_fp32(hidden + delta, self)

        return CandleSignalBridgeOutput(
            hidden_out=hidden_out,
            delta=delta,
            effective_gate=eff_gate,
            hallucination_risk_gate=_guard_backward_fp32(gate_last, self),
            snr_db=_guard_backward_fp32(snr_last, self),
            noise_suppression_ratio=_guard_backward_fp32(nsr_last, self),
            candle_images=(_guard_backward_fp32(images, self) if images is not None else None),
            geometric_features=_guard_backward_fp32(geom_fp32, self),
            denoised_ohlcv=_guard_backward_fp32(win_bundle.denoised_ohlcv_fp32, self),
            arm_mode=self.arm_mode,
            family_id=self.family_id,
            enabled=True,
            scale_regime=_guard_backward_fp32(scale_regime_raw, self),
        )
