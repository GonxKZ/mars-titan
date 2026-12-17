"""Ultra-Fast Pure IEEE-754 FP32 / Upward FP64 Feature Engineering, QIS & 19Q Target Accelerator.

Implements V15 Commit 3C (`v15-fast-fe-targets`) combining Weapons #1 & #6 from the Carbon
Frontier Architecture Blueprint and `CE-DENOISE-6` from the Carbon Denoising Audit across both
dual Blackwell GPUs (`NVIDIA GB10 sm_121` & `RTX PRO 6000 sm_120`, Triton + vectorized CUDA)
and deterministic CPU fallbacks (`backend="auto" | "cuda" | "cpu"`):

1. ``fm8_isolated_rank_gauss_fp32``:
   Vectorized ``O(N log N)`` exact tie-averaged (mid-rank) cross-sectional Rank-Gauss strictly
   partitioned by ``(fm8_partition_id, decision_ts_ns)`` using full signed ``int64`` sorting
   (supporting pre-1970 negative timestamps and ``INT64_MIN``/``INT64_MAX`` without bit-packing
   collisions), upward ``FP64`` ``ndtri`` (Triton ``libdevice.normcdfinv`` on CUDA), strict
   ``ERA_ABSENT (-1)`` / ``valid_mask`` exclusion, literal ``0.000e+00`` cross-market bleed,
   and literal ``0.000e+00`` permutation equivariance under arbitrary ties.

2. ``scale_only_causal_revin_fp32`` & ``scale_only_revin_denorm_fp32``:
   Strictly causal rolling robust scale normalization (single-pass ``FP64`` Welford std,
   ``FP64`` rolling MAD, or ``FP64`` Welford RMS with overflow-free ``hypot(..., eps_floor)``)
   with **ZERO** mean subtraction and **ZERO** mean re-addition (``+mu_w`` structurally banned
   per Carbon Blueprint §2.2 live proof that ``+mu_w`` crashes short-horizon IC from ``+0.0829``
   to ``-0.0071``). Includes a register-resident fused Triton ``tl.float64`` Welford/RMS kernel
   eliminating ``O(W)`` HBM expansion.

3. ``devolatilized_ledoit_wolf_qis_fp64``:
   Closed-form non-iterative Ledoit-Wolf (2022) Quadratic-Inverse Shrinkage (QIS) with strict
   ``FM-8`` partition isolation, causal ``end_idx``/``window`` slicing, scale-safe max-abs
   pre-normalized per-asset volatility estimation (exact scale equivariance across
   ``1e-30 .. 1e30``), cross-sectional elliptical row-RMS devolatilization, fused Triton
   ``tl.float64`` Hilbert-transform shrinkage (handling both ``p <= n`` and singular ``p > n``
   panels with ZERO ``[p, p]`` HBM intermediates), exact ``O(p)`` PAVA isotonic regression,
   exact ``O(p log p)`` trace-preserving Euclidean simplex floor projection, and unit-diagonal
   correlation re-volatilization guaranteeing strictly SPD covariance on the active
   positive-variance submatrix (``min_eig > 0``; zero-variance active assets remain ``0.0``
   for honest PSD preservation, symmetry & trace exact to ``<= 1e-12``).

4. ``causal_factor_residualized_targets_fp64`` & ``reconstruct_total_19q_from_idio_fp64``:
   Weapon #6 causal ``B8`` factor-residualized target extraction ``e = r - B_t f`` in exact
   ``FP64`` (both explicit matured ``factor_returns`` subtraction and ``FM-8``-isolated batched
   ``FP64`` Ridge/WLS via diagonally equilibrated Cholesky when well-conditioned with
   overflow-safe column-equilibrated / augmented ``FP64`` SVD fallback, fail-closed on
   ``is_inference=True`` and immature labels ``matured_at_ts_ns > decision_cutoff_ts_ns``)
   paired with exact analytic 19-quantile total-return reconstruction via fused Triton
   ``tl.float64`` safeguarded Newton-bisection Gaussian-mixture CDF inversion (preserving exact
   ``picp_90 = 0.90`` calibration without double-counting variance and guaranteeing strict
   monotonicity across all 19 canonical quantiles).

Absolute V15 #1934 Precision Policy:
- Pure IEEE-754 ``torch.float32`` I/O (or upward ``torch.float64`` where explicitly ``*_fp64``).
- ZERO sub-FP32 reduced precision, ZERO TF32, ZERO active mixed-precision context.
- Every public function fails closed (``TypeError`` / ``RuntimeError``) on sub-FP32 dtypes,
  active mixed-precision context, or non-``"highest"`` / TF32 matmul mode.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor

from mars_titan.v15.contracts.types import ERA_ABSENT

# Mirrored directly from ``mars_titan.v15.families.unified_horizon_head`` (verified identical in
# tests) so importing this kernel module never triggers ``v15.families.__init__`` side effects
# (specifically import-time mutation of ``torch.backends.cudnn.allow_tf32``).
CANONICAL_QUANTILE_LEVELS: tuple[float, ...] = (
    0.01,
    0.025,
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
    0.975,
    0.99,
)
NUM_CANONICAL_QUANTILES: int = len(CANONICAL_QUANTILE_LEVELS)  # 19


def compute_canonical_quadrature_weights(
    taus: tuple[float, ...] = CANONICAL_QUANTILE_LEVELS,
) -> tuple[float, ...]:
    """Compute exact trapezoidal quadrature weights ``omega_j`` summing to ``1.0`` (§17.4 B)."""
    n_q = len(taus)
    if n_q < 2:
        raise ValueError("Quadrature requires at least 2 quantile levels")
    for idx in range(n_q - 1):
        if not (0.0 < taus[idx] < taus[idx + 1] < 1.0):
            raise ValueError(f"Quantile levels must be strictly increasing in (0, 1): {taus}")
    weights: list[float] = [0.5 * (taus[0] + taus[1])]
    for idx in range(1, n_q - 1):
        weights.append(0.5 * (taus[idx + 1] - taus[idx - 1]))
    weights.append(1.0 - 0.5 * (taus[-2] + taus[-1]))
    return tuple(weights)


try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only environments without Triton
    triton = None
    tl = None
    libdevice = None
    _HAS_TRITON = False

BackendMode = Literal["auto", "cuda", "cpu"]
ScaleMode = Literal["welford", "mad", "rms"]
NonFinitePolicy = Literal["raise", "quarantine"]
Reconstruct19QMethod = Literal["exact_convolution", "variance_scale"]

# Exact Gaussian consistency constant for MAD: 1 / Phi^{-1}(0.75)
MAD_NORMAL_SCALE_FP64: float = 1.4826022185056018
_INV_SQRT2_FP64: float = 0.7071067811865475
_INV_SQRT2PI_FP64: float = 0.3989422804014327

_CANONICAL_TAUS_TUPLE: tuple[float, ...] = CANONICAL_QUANTILE_LEVELS
_CANONICAL_OMEGA_TUPLE: tuple[float, ...] = compute_canonical_quadrature_weights(
    CANONICAL_QUANTILE_LEVELS
)
# Exact 19-point quadrature variance of N(0, 1) on CANONICAL_QUANTILE_LEVELS (~0.988060)
_STD_NORMAL_19Q_QUAD_VAR_FP64: float = float(
    sum(
        w * (float(torch.special.ndtri(torch.tensor(t, dtype=torch.float64)).item()) ** 2)
        for t, w in zip(_CANONICAL_TAUS_TUPLE, _CANONICAL_OMEGA_TUPLE, strict=True)
    )
)

_SIGNED_INT_DTYPES: tuple[torch.dtype, ...] = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)

# Per-device cache for constant 19-quantile quadrature tables (zero per-call H2D copies).
# Keyed by canonical ``(device_type, device_index)`` so ``cuda`` and ``cuda:0`` share an entry.
_19Q_CONST_CACHE: dict[tuple[str, int], tuple[Tensor, Tensor, Tensor]] = {}


def _canon_device_key(device: torch.device) -> tuple[str, int]:
    """Normalize ``torch.device('cuda')`` and ``torch.device('cuda:0')`` to the same key."""
    if device.type == "cuda":
        idx = torch.cuda.current_device() if device.index is None else int(device.index)
        return ("cuda", idx)
    return (device.type, -1 if device.index is None else int(device.index))


def _get_19q_constants(device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    key = _canon_device_key(device)
    cached = _19Q_CONST_CACHE.get(key)
    if cached is None:
        target_dev = torch.device(f"cuda:{key[1]}") if key[0] == "cuda" else device
        taus = torch.tensor(_CANONICAL_TAUS_TUPLE, dtype=torch.float64, device=target_dev)
        omega = torch.tensor(_CANONICAL_OMEGA_TUPLE, dtype=torch.float64, device=target_dev)
        z_grid = torch.special.ndtri(taus)
        cached = (taus, omega, z_grid)
        _19Q_CONST_CACHE[key] = cached
    return cached


def _f64_to_i64_bits(val: float) -> int:
    """Pack an IEEE-754 binary64 scalar into exact signed int64 bits for lossless Triton pass."""
    return int(struct.unpack("<q", struct.pack("<d", float(val)))[0])


# Exact binary64 bit patterns for Triton kernels (Triton 3.8 truncates bare float literals to f32).
if _HAS_TRITON:
    _FE_F64_BITS_NAN = tl.constexpr(_f64_to_i64_bits(float("nan")))
    _FE_F64_BITS_1E_15 = tl.constexpr(_f64_to_i64_bits(1e-15))
    _FE_F64_BITS_1M1E_15 = tl.constexpr(_f64_to_i64_bits(1.0 - 1e-15))
    _FE_F64_BITS_1E_14 = tl.constexpr(_f64_to_i64_bits(1e-14))
    _FE_F64_BITS_1E_13 = tl.constexpr(_f64_to_i64_bits(1e-13))
    _FE_F64_BITS_1E_12 = tl.constexpr(_f64_to_i64_bits(1e-12))
    _FE_F64_BITS_1E_30 = tl.constexpr(_f64_to_i64_bits(1e-30))
    _FE_F64_BITS_1E_290 = tl.constexpr(_f64_to_i64_bits(1e-290))
    _FE_F64_BITS_1E_300 = tl.constexpr(_f64_to_i64_bits(1e-300))
    _FE_F64_BITS_1E20 = tl.constexpr(_f64_to_i64_bits(1e20))
    _FE_F32_INV_SQRT2PI = tl.constexpr(
        float(struct.unpack("<f", struct.pack("<f", 1.0 / math.sqrt(2.0 * math.pi)))[0])
    )
    _FE_F32_EPS_E = tl.constexpr(float(struct.unpack("<f", struct.pack("<f", 2e-7))[0]))
    _FE_F32_EPS_U = tl.constexpr(float(struct.unpack("<f", struct.pack("<f", 1e-6))[0]))
    _FE_F32_EPS_P = tl.constexpr(float(struct.unpack("<f", struct.pack("<f", 1e-30))[0]))


__all__ = [
    "BackendMode",
    "FactorResidualTargetsResult",
    "MAD_NORMAL_SCALE_FP64",
    "NonFinitePolicy",
    "Reconstruct19QMethod",
    "ScaleMode",
    "assert_strict_ieee_fp32_runtime",
    "causal_factor_residualized_targets_fp64",
    "causal_factor_residualized_targets_fp64_reference",
    "devolatilized_ledoit_wolf_qis_fp64",
    "devolatilized_ledoit_wolf_qis_fp64_reference",
    "enforce_strict_ieee_fp32",
    "fm8_isolated_rank_gauss_fp32",
    "fm8_isolated_rank_gauss_fp64_reference",
    "reconstruct_total_19q_from_idio_fp64",
    "reconstruct_total_19q_from_idio_fp64_reference",
    "scale_only_causal_revin_fp32",
    "scale_only_causal_revin_fp64_reference",
    "scale_only_revin_denorm_fp32",
]


# ---------------------------------------------------------------------------
# Strict IEEE-754 FP32 / Upward FP64 Guards (#1934) & Validation Helpers
# ---------------------------------------------------------------------------


def _iter_fp32_precision_backends() -> tuple[tuple[str, Any], ...]:
    """Return PyTorch backend objects exposing the ``fp32_precision`` knob (PyTorch 2.x)."""
    be = torch.backends
    items: list[tuple[str, Any]] = [("backends", be)]
    mkldnn_be = getattr(be, "mkldnn", None)
    if mkldnn_be is not None:
        items.append(("mkldnn", mkldnn_be))
        for sub in ("matmul", "conv", "rnn"):
            sub_obj = getattr(mkldnn_be, sub, None)
            if sub_obj is not None:
                items.append((f"mkldnn.{sub}", sub_obj))
    cudnn_be = getattr(be, "cudnn", None)
    if cudnn_be is not None:
        items.append(("cudnn", cudnn_be))
        for sub in ("conv", "rnn"):
            sub_obj = getattr(cudnn_be, sub, None)
            if sub_obj is not None:
                items.append((f"cudnn.{sub}", sub_obj))
    cuda_be = getattr(be, "cuda", None)
    matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    if matmul_be is not None:
        items.append(("cuda.matmul", matmul_be))
    return tuple(items)


def enforce_strict_ieee_fp32() -> None:
    """Configure PyTorch runtime for strict IEEE-754 FP32 (V15 #1934)."""
    torch.set_default_dtype(torch.float32)
    # Reset new-API fp32_precision knobs FIRST via direct assignment (supports both ContextProp
    # descriptors and __setattr__ proxies like _FP32Precision without calling __get__!).
    for _name, obj in _iter_fp32_precision_backends():
        try:
            obj.fp32_precision = "ieee"
        except (AttributeError, RuntimeError):
            continue
    try:
        torch.set_float32_matmul_precision("highest")
    except RuntimeError as exc:
        raise RuntimeError(f"V15 #1934 precision enforcement failed: {exc}") from exc
    cuda_be = getattr(torch.backends, "cuda", None)
    matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    if matmul_be is not None:
        try:
            matmul_be.allow_tf32 = False
        except AttributeError:
            matmul_be = None
        except RuntimeError as exc:
            raise RuntimeError(f"V15 #1934 precision enforcement failed: {exc}") from exc
    cudnn_be = getattr(torch.backends, "cudnn", None)
    if cudnn_be is not None:
        try:
            cudnn_be.allow_tf32 = False
        except AttributeError:
            cudnn_be = None
        except RuntimeError as exc:
            raise RuntimeError(f"V15 #1934 precision enforcement failed: {exc}") from exc
    mkldnn_be = getattr(torch.backends, "mkldnn", None)
    if mkldnn_be is not None:
        # Only write mkldnn.allow_tf32 when truthy: non-XPU builds emit a UserWarning on write
        try:
            mk_tf32 = bool(mkldnn_be.allow_tf32)
        except AttributeError:
            mk_tf32 = False
        except RuntimeError:
            mk_tf32 = True
        if mk_tf32:
            mkldnn_be.allow_tf32 = False


def assert_strict_ieee_fp32_runtime(device: torch.device | str | None = None) -> None:
    """Fail closed under active mixed-precision context or non-IEEE FP32 mode (#1934)."""
    if device is not None:
        if type(device) is str:
            device = torch.device(device)
        elif not isinstance(device, torch.device):
            raise TypeError(
                f"device must be a torch.device, plain str, or None; got {type(device).__name__}"
            )
    if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
        raise RuntimeError(
            "V15 #1934 precision violation: active mixed-precision context is forbidden; "
            "pure IEEE FP32 / upward FP64 is mandatory."
        )
    if device is not None and device.type not in ("cpu", "cuda"):
        if torch.is_autocast_enabled(device.type):
            raise RuntimeError(
                f"V15 #1934 precision violation: active mixed-precision context on {device.type!r}."
            )

    # Check new-API fp32_precision knobs BEFORE legacy getters (prevents unwrapped mixed-API errors)
    for label, obj in _iter_fp32_precision_backends():
        try:
            fp32_prec = obj.fp32_precision
        except AttributeError:
            continue
        except RuntimeError as exc:
            raise RuntimeError(
                f"V15 #1934 precision violation reading {label}.fp32_precision: {exc}"
            ) from exc
        if fp32_prec is not None and str(fp32_prec).lower() not in ("ieee", "none"):
            raise RuntimeError(
                f"V15 #1934 precision violation: {label}.fp32_precision={fp32_prec!r} is forbidden."
            )

    try:
        matmul_prec = torch.get_float32_matmul_precision()
    except RuntimeError as exc:
        raise RuntimeError(
            f"V15 #1934 precision violation: inconsistent float32 matmul precision API ({exc})."
        ) from exc
    if matmul_prec != "highest":
        raise RuntimeError(
            "V15 #1934 precision violation: float32_matmul_precision must be 'highest', "
            f"got {matmul_prec!r}."
        )

    cuda_be = getattr(torch.backends, "cuda", None)
    matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    cudnn_be = getattr(torch.backends, "cudnn", None)
    mkldnn_be = getattr(torch.backends, "mkldnn", None)
    for label, obj in (
        ("torch.backends.cuda.matmul", matmul_be),
        ("torch.backends.cudnn", cudnn_be),
        ("torch.backends.mkldnn", mkldnn_be),
    ):
        if obj is None:
            continue
        try:
            enabled = bool(obj.allow_tf32)
        except AttributeError:
            continue
        except RuntimeError as exc:
            raise RuntimeError(
                f"V15 #1934 precision violation: inconsistent {label}.allow_tf32 state ({exc})."
            ) from exc
        if enabled:
            raise RuntimeError(
                f"V15 #1934 precision violation: {label}.allow_tf32 is enabled "
                "(forbidden); pure IEEE FP32 is mandatory."
            )

    if torch.get_default_dtype() not in (torch.float32, torch.float64):
        raise RuntimeError(
            "V15 #1934 precision violation: default dtype must be IEEE FP32/FP64, "
            f"got {torch.get_default_dtype()}."
        )


def _assert_strict_fp32_tensor(x: Any, name: str) -> Tensor:
    """Validate strictly ``torch.float32`` tensor (rejects sub-FP32/FP64/int/bool per #1934)."""
    if not isinstance(x, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(x).__name__}")
    if x.dtype != torch.float32:
        raise TypeError(
            f"{name} violates V15 #1934 strict IEEE FP32 policy: "
            f"expected torch.float32, got {x.dtype}"
        )
    return x


def _assert_ieee_fp32_or_fp64_tensor(x: Any, name: str) -> Tensor:
    """Validate IEEE ``torch.float32`` or upward ``torch.float64`` (rejects sub-FP32 per #1934)."""
    if not isinstance(x, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(x).__name__}")
    if x.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"{name} violates V15 #1934 strict IEEE FP32/FP64 policy: "
            f"expected torch.float32 or torch.float64, got {x.dtype}"
        )
    return x


def _assert_signed_int_tensor(x: Any, name: str) -> Tensor:
    if not isinstance(x, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(x).__name__}")
    if x.dtype not in _SIGNED_INT_DTYPES:
        raise TypeError(f"{name} must have signed integer dtype (int8/16/32/64), got {x.dtype}")
    return x


def _assert_bool_tensor(x: Any, name: str) -> Tensor:
    if not isinstance(x, Tensor) or x.dtype != torch.bool:
        got = x.dtype if isinstance(x, Tensor) else type(x).__name__
        raise TypeError(f"{name} must be a torch.bool Tensor, got {got}")
    return x


class _StrictFP32BackwardGuardFn(torch.autograd.Function):
    """Fail-closed backward runtime & strict IEEE FP32 grad_output guard (V15 #1934)."""

    @staticmethod
    def forward(ctx: Any, x: Tensor) -> Tensor:
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> Tensor:
        assert_strict_ieee_fp32_runtime(grad_out.device)
        _assert_strict_fp32_tensor(grad_out, "grad_output")
        return grad_out


class _StrictFP64BackwardGuardFn(torch.autograd.Function):
    """Fail-closed backward runtime & strict IEEE FP64 grad_output guard (V15 #1934)."""

    @staticmethod
    def forward(ctx: Any, x: Tensor) -> Tensor:
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> Tensor:
        assert_strict_ieee_fp32_runtime(grad_out.device)
        if grad_out.dtype != torch.float64:
            raise TypeError(
                "grad_output violates V15 #1934 strict IEEE FP64 policy: "
                f"expected torch.float64, got {grad_out.dtype}"
            )
        return grad_out


def _attach_strict_ieee_backward_guard(x: Tensor, *, strict_fp32: bool) -> Tensor:
    """Attach a zero-copy V15 #1934 backward guard when autograd tracks ``x``."""
    if not (torch.is_grad_enabled() and x.requires_grad):
        return x
    if strict_fp32:
        guarded = _StrictFP32BackwardGuardFn.apply(x)
    else:
        guarded = _StrictFP64BackwardGuardFn.apply(x)
    if not isinstance(guarded, Tensor):
        raise RuntimeError(
            f"Strict IEEE backward guard returned {type(guarded).__name__}, expected Tensor"
        )
    return guarded


def _safe_sqrt_fp64(x: Tensor) -> Tensor:
    """Autograd-safe ``sqrt(max(x, 0))`` with zero grad at ``x <= 0`` (propagates NaN)."""
    is_nan = torch.isnan(x)
    pos = x > 0.0
    res = torch.where(pos, torch.sqrt(torch.where(pos, x, 1.0)), 0.0)
    return torch.where(is_nan, x, res)


def _assert_same_device(tensors: list[tuple[str, Any]], ref_dev: torch.device) -> None:
    for name, ten in tensors:
        if ten is None:
            continue
        if not isinstance(ten, Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(ten).__name__}")
        if ten.device != ref_dev:
            raise ValueError(f"{name} must reside on device {ref_dev}, got {ten.device}")


def _assert_positive_finite_float(val: Any, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be a real float, got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if allow_zero:
        if fval < 0.0:
            raise ValueError(f"{name} must be >= 0, got {val!r}")
    else:
        if fval <= 0.0:
            raise ValueError(f"{name} must be > 0, got {val!r}")
    return fval


def _resolve_backend(backend: BackendMode, device: torch.device) -> Literal["cuda", "cpu"]:
    if backend not in ("auto", "cuda", "cpu"):
        raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'cuda', or 'cpu'")
    if backend == "cpu":
        return "cpu"
    if backend == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("backend='cuda' requested but CUDA is not available.")
        if device.type != "cuda":
            raise RuntimeError(f"backend='cuda' requires CUDA input tensors, got device={device}.")
        return "cuda"
    if device.type == "cuda" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _broadcast_mask_to_shape(
    mask: Tensor | None,
    target_shape: tuple[int, ...],
    name: str,
    *,
    is_era: bool = False,
) -> Tensor | None:
    """Validate and expand an optional bool mask or signed-int era_tag to ``target_shape``."""
    if mask is None:
        return None
    if is_era:
        t = _assert_signed_int_tensor(mask, name)
        b = t > ERA_ABSENT
    else:
        b = _assert_bool_tensor(mask, name)

    if tuple(b.shape) == target_shape:
        return b
    # Allow trailing-dimension broadcast (e.g., [N] -> [N, F], [T, N] -> [T, N, F])
    if b.ndim < len(target_shape) and tuple(b.shape) == target_shape[: b.ndim]:
        view_shape = tuple(b.shape) + (1,) * (len(target_shape) - b.ndim)
        return b.reshape(view_shape).expand(target_shape)
    raise ValueError(
        f"{name} shape {tuple(b.shape)} cannot broadcast to target shape {target_shape}"
    )


# ---------------------------------------------------------------------------
# Triton Kernels (NVIDIA Blackwell sm_120 / sm_121 — Pure FP64 Internal -> FP32/FP64 Out)
# ---------------------------------------------------------------------------

if _HAS_TRITON:
    _AS241_SQRT2 = tl.constexpr(0x3FF6A09E667F3BCD)
    _AS241_LN2_HI = tl.constexpr(0x3FE62E42FEFA3800)
    _AS241_LN2_LO = tl.constexpr(0x3D2EF35793C76730)
    _AS241_C_0425 = tl.constexpr(0x3FDB333333333333)
    _AS241_C_0180625 = tl.constexpr(0x3FC71EB851EB851F)
    _AS241_C_1P6 = tl.constexpr(0x3FF999999999999A)
    _AS241_A0 = tl.constexpr(0x400B18D91E9EEF75)
    _AS241_A1 = tl.constexpr(0x4060A4888B1A436E)
    _AS241_A2 = tl.constexpr(0x409ECE5D2213C0CC)
    _AS241_A3 = tl.constexpr(0x40CAD1D8CD4EE71D)
    _AS241_A4 = tl.constexpr(0x40E66C3E869B752A)
    _AS241_A5 = tl.constexpr(0x40F06C1C55B78F20)
    _AS241_A6 = tl.constexpr(0x40E052D26B2E45E4)
    _AS241_A7 = tl.constexpr(0x40A39A296F7D925E)
    _AS241_B1 = tl.constexpr(0x4045281B386E1AB5)
    _AS241_B2 = tl.constexpr(0x4085797EFDC8B3F7)
    _AS241_B3 = tl.constexpr(0x40B512322E75C89F)
    _AS241_B4 = tl.constexpr(0x40D4B772D5D65266)
    _AS241_B5 = tl.constexpr(0x40E3317CAA64F4BE)
    _AS241_B6 = tl.constexpr(0x40DC0E457CB1AE76)
    _AS241_B7 = tl.constexpr(0x40B46A7ECA984B69)
    _AS241_C0 = tl.constexpr(0x3FF6C665FDE9526A)
    _AS241_C1 = tl.constexpr(0x4012857748CAB19B)
    _AS241_C2 = tl.constexpr(0x401713F71462256A)
    _AS241_C3 = tl.constexpr(0x400D2ECB1A3D02C4)
    _AS241_C4 = tl.constexpr(0x3FF453CC085375B2)
    _AS241_C5 = tl.constexpr(0x3FCEF2ABB9B85C37)
    _AS241_C6 = tl.constexpr(0x3F9744EB6C45EC67)
    _AS241_C7 = tl.constexpr(0x3F49615AC0B7ACE9)
    _AS241_D1 = tl.constexpr(0x40006CEFBB46A449)
    _AS241_D2 = tl.constexpr(0x3FFAD278E6526633)
    _AS241_D3 = tl.constexpr(0x3FE61292F23385C9)
    _AS241_D4 = tl.constexpr(0x3FC2F5123394F040)
    _AS241_D5 = tl.constexpr(0x3F8F207A7EAB17BF)
    _AS241_D6 = tl.constexpr(0x3F41F18CBFDF2728)
    _AS241_D7 = tl.constexpr(0x3E120D3F686439E4)
    _AS241_E0 = tl.constexpr(0x401AA1B1C13EE526)
    _AS241_E1 = tl.constexpr(0x4015DAEA6E875003)
    _AS241_E2 = tl.constexpr(0x3FFC8EA6461FA445)
    _AS241_E3 = tl.constexpr(0x3FD2FAD9315255CF)
    _AS241_E4 = tl.constexpr(0x3F9B2B41193B4EE7)
    _AS241_E5 = tl.constexpr(0x3F545C1908425345)
    _AS241_E6 = tl.constexpr(0x3EFC6EC6CC59E02A)
    _AS241_E7 = tl.constexpr(0x3E8AFB74D693BF93)
    _AS241_F1 = tl.constexpr(0x3FE331D34FC7D77F)
    _AS241_F2 = tl.constexpr(0x3FC186EB183443FB)
    _AS241_F3 = tl.constexpr(0x3F8E76F93215462A)
    _AS241_F4 = tl.constexpr(0x3F49C8BC979DC5D7)
    _AS241_F5 = tl.constexpr(0x3EF35C2C496374BF)
    _AS241_F6 = tl.constexpr(0x3E831446F740B9E0)
    _AS241_F7 = tl.constexpr(0x3CE269BFF1F8C190)

    @triton.jit
    def _fe_f64_bits(bits: tl.constexpr):
        return tl.full([], bits, dtype=tl.int64).to(tl.float64, bitcast=True)

    _FE_F64_BITS_INF = tl.constexpr(0x7FF0000000000000)
    _FE_INV_SQRT2_BITS = tl.constexpr(0x3FE6A09E667F3BCC)
    _CODY_SQRPI = tl.constexpr(0x3FE20DD750429B6D)
    _CODY_THRESH_BIG = tl.constexpr(0x403A8B020C49BA5E)
    _CODY_A0 = tl.constexpr(0x400949FB3ED443E9)
    _CODY_A1 = tl.constexpr(0x405C774E4D365DA3)
    _CODY_A2 = tl.constexpr(0x407797C38897528B)
    _CODY_A3 = tl.constexpr(0x40A912C1535D121A)
    _CODY_A4 = tl.constexpr(0x3FC7C7905A31C322)
    _CODY_B0 = tl.constexpr(0x403799EE342FB2DE)
    _CODY_B1 = tl.constexpr(0x406E80C9D57E55B8)
    _CODY_B2 = tl.constexpr(0x40940A77529CADC8)
    _CODY_B3 = tl.constexpr(0x40A63879423B87AD)
    _CODY_C0 = tl.constexpr(0x3FE20DD508EB103E)
    _CODY_C1 = tl.constexpr(0x4021C42C35B8BC02)
    _CODY_C2 = tl.constexpr(0x405087A0D1C420D0)
    _CODY_C3 = tl.constexpr(0x4072AA2986ABA462)
    _CODY_C4 = tl.constexpr(0x408B8F9E262B9FA3)
    _CODY_C5 = tl.constexpr(0x409AC030C15DC8D7)
    _CODY_C6 = tl.constexpr(0x40A0062821236F6B)
    _CODY_C7 = tl.constexpr(0x4093395B7FD2FC8E)
    _CODY_C8 = tl.constexpr(0x3E571E703C5F5815)
    _CODY_D0 = tl.constexpr(0x402F7D66F486DED5)
    _CODY_D1 = tl.constexpr(0x405D6C69B0FFCDE7)
    _CODY_D2 = tl.constexpr(0x4080C972E588749E)
    _CODY_D3 = tl.constexpr(0x4099558EECA29D27)
    _CODY_D4 = tl.constexpr(0x40A9B599356D1202)
    _CODY_D5 = tl.constexpr(0x40B10A9E7CB10E86)
    _CODY_D6 = tl.constexpr(0x40AADEBC3FC90DBD)
    _CODY_D7 = tl.constexpr(0x4093395B7FD35F61)
    _CODY_P0 = tl.constexpr(0x3FD38A78B9F065F6)
    _CODY_P1 = tl.constexpr(0x3FD70FE40E2425B8)
    _CODY_P2 = tl.constexpr(0x3FC0199D980A842F)
    _CODY_P3 = tl.constexpr(0x3F9078448CD6C5B5)
    _CODY_P4 = tl.constexpr(0x3F4595FD0D71E33C)
    _CODY_P5 = tl.constexpr(0x3F90B4FB18B485C7)
    _CODY_Q0 = tl.constexpr(0x40048C54508800DB)
    _CODY_Q1 = tl.constexpr(0x3FFDF79D6855F0AD)
    _CODY_Q2 = tl.constexpr(0x3FE0E4993E122C39)
    _CODY_Q3 = tl.constexpr(0x3FAEFC42917D7DE7)
    _CODY_Q4 = tl.constexpr(0x3F632147A014BAD1)

    @triton.jit
    def _fe_sqrt_rn_f64(x):
        return tl.inline_asm_elementwise(
            "sqrt.rn.f64 $0, $1;", "=d,d", [x], dtype=tl.float64, is_pure=True, pack=1
        )

    @triton.jit
    def _fe_hypot_rn_f64(a, b):
        """Overflow- and underflow-safe pure-IEEE FP64 hypot(a, b) (0 PTX .ftz/.approx)."""
        aa = tl.abs(a)
        bb = tl.abs(b)
        hi = tl.maximum(aa, bb)
        lo = tl.minimum(aa, bb)
        inf64 = _fe_f64_bits(_FE_F64_BITS_INF)
        nan64 = _fe_f64_bits(_FE_F64_BITS_NAN)
        is_inf = (aa == inf64) | (bb == inf64)
        is_nan = (a != a) | (b != b)
        hi_safe = tl.where((hi > 0.0) & (~is_inf) & (~is_nan), hi, 1.0)
        lo_safe = tl.where((hi > 0.0) & (~is_inf) & (~is_nan), lo, 0.0)
        r = lo_safe / hi_safe
        out = tl.where(hi > 0.0, hi_safe * _fe_sqrt_rn_f64(1.0 + r * r), 0.0)
        return tl.where(is_inf, inf64, tl.where(is_nan, nan64, out))

    @triton.jit
    def _fe_erfc_rn_f64(x):
        """Pure-IEEE FP64 Cody (1969) rational erfc(x) (0 PTX .ftz, 0 .approx)."""
        nan64 = _fe_f64_bits(_FE_F64_BITS_NAN)
        is_nan = x != x
        y = tl.where(is_nan, 0.0, tl.abs(x))
        c_big = _fe_f64_bits(_CODY_THRESH_BIG)

        # Region 1: |x| <= 0.46875 (exact dyadic 15/32)
        x1 = tl.where(is_nan, 0.0, tl.minimum(tl.maximum(x, -0.46875), 0.46875))
        ysq1 = x1 * x1
        n1 = _fe_f64_bits(_CODY_A4) * ysq1
        d1 = ysq1
        n1 = (n1 + _fe_f64_bits(_CODY_A0)) * ysq1
        d1 = (d1 + _fe_f64_bits(_CODY_B0)) * ysq1
        n1 = (n1 + _fe_f64_bits(_CODY_A1)) * ysq1
        d1 = (d1 + _fe_f64_bits(_CODY_B1)) * ysq1
        n1 = (n1 + _fe_f64_bits(_CODY_A2)) * ysq1
        d1 = (d1 + _fe_f64_bits(_CODY_B2)) * ysq1
        erfc1 = 1.0 - x1 * ((n1 + _fe_f64_bits(_CODY_A3)) / (d1 + _fe_f64_bits(_CODY_B3)))

        # Region 2: 0.46875 < |x| <= 4.0
        y2 = tl.minimum(tl.maximum(y, 0.46875), 4.0)
        n2 = _fe_f64_bits(_CODY_C8) * y2
        d2 = y2
        n2 = (n2 + _fe_f64_bits(_CODY_C0)) * y2
        d2 = (d2 + _fe_f64_bits(_CODY_D0)) * y2
        n2 = (n2 + _fe_f64_bits(_CODY_C1)) * y2
        d2 = (d2 + _fe_f64_bits(_CODY_D1)) * y2
        n2 = (n2 + _fe_f64_bits(_CODY_C2)) * y2
        d2 = (d2 + _fe_f64_bits(_CODY_D2)) * y2
        n2 = (n2 + _fe_f64_bits(_CODY_C3)) * y2
        d2 = (d2 + _fe_f64_bits(_CODY_D3)) * y2
        n2 = (n2 + _fe_f64_bits(_CODY_C4)) * y2
        d2 = (d2 + _fe_f64_bits(_CODY_D4)) * y2
        n2 = (n2 + _fe_f64_bits(_CODY_C5)) * y2
        d2 = (d2 + _fe_f64_bits(_CODY_D5)) * y2
        n2 = (n2 + _fe_f64_bits(_CODY_C6)) * y2
        d2 = (d2 + _fe_f64_bits(_CODY_D6)) * y2
        r2 = (n2 + _fe_f64_bits(_CODY_C7)) / (d2 + _fe_f64_bits(_CODY_D7))
        ysq2 = tl.floor(y2 * 16.0) * 0.0625
        del2 = (y2 - ysq2) * (y2 + ysq2)
        erfc2_pos = libdevice.exp(-ysq2 * ysq2) * libdevice.exp(-del2) * r2

        # Region 3: 4.0 < |x| <= 26.543
        y3 = tl.minimum(tl.maximum(y, 4.0), c_big)
        u3 = 1.0 / (y3 * y3)
        n3 = _fe_f64_bits(_CODY_P5) * u3
        d3 = u3
        n3 = (n3 + _fe_f64_bits(_CODY_P0)) * u3
        d3 = (d3 + _fe_f64_bits(_CODY_Q0)) * u3
        n3 = (n3 + _fe_f64_bits(_CODY_P1)) * u3
        d3 = (d3 + _fe_f64_bits(_CODY_Q1)) * u3
        n3 = (n3 + _fe_f64_bits(_CODY_P2)) * u3
        d3 = (d3 + _fe_f64_bits(_CODY_Q2)) * u3
        n3 = (n3 + _fe_f64_bits(_CODY_P3)) * u3
        d3 = (d3 + _fe_f64_bits(_CODY_Q3)) * u3
        r3 = (
            _fe_f64_bits(_CODY_SQRPI)
            - u3 * ((n3 + _fe_f64_bits(_CODY_P4)) / (d3 + _fe_f64_bits(_CODY_Q4)))
        ) / y3
        ysq3 = tl.floor(y3 * 16.0) * 0.0625
        del3 = (y3 - ysq3) * (y3 + ysq3)
        erfc3_pos = libdevice.exp(-ysq3 * ysq3) * libdevice.exp(-del3) * r3

        erfc_pos = tl.where(y <= 4.0, erfc2_pos, tl.where(y <= c_big, erfc3_pos, 0.0))
        erfc_gt = tl.where(x < 0.0, 2.0 - erfc_pos, erfc_pos)
        return tl.where(is_nan, nan64, tl.where(y <= 0.46875, erfc1, erfc_gt))

    @triton.jit
    def _fe_normcdf_rn_f64(u):
        """Pure-IEEE FP64 standard normal CDF Phi(u) = 0.5 * erfc(-u / sqrt(2))."""
        return 0.5 * _fe_erfc_rn_f64(-u * _fe_f64_bits(_FE_INV_SQRT2_BITS))

    @triton.jit
    def _fe_log_rn_f64(x):
        """Pure-IEEE FP64 log(x) on positive normal inputs (0 PTX .ftz, 0 .approx)."""
        bits = x.to(tl.int64, bitcast=True)
        exp_raw = ((bits >> 52) & 0x7FF) - 1023
        mant = ((bits & 0x000FFFFFFFFFFFFF) | 0x3FF0000000000000).to(tl.float64, bitcast=True)
        hi = mant > _fe_f64_bits(_AS241_SQRT2)
        m = tl.where(hi, mant * 0.5, mant)
        e = tl.where(hi, exp_raw + 1, exp_raw).to(tl.float64)
        t = (m - 1.0) / (m + 1.0)
        s = t * t
        one = tl.full([], 1.0, dtype=tl.float64)
        p = one / tl.full([], 21.0, dtype=tl.float64)
        p = p * s + one / tl.full([], 19.0, dtype=tl.float64)
        p = p * s + one / tl.full([], 17.0, dtype=tl.float64)
        p = p * s + one / tl.full([], 15.0, dtype=tl.float64)
        p = p * s + one / tl.full([], 13.0, dtype=tl.float64)
        p = p * s + one / tl.full([], 11.0, dtype=tl.float64)
        p = p * s + one / tl.full([], 9.0, dtype=tl.float64)
        p = p * s + one / tl.full([], 7.0, dtype=tl.float64)
        p = p * s + one / tl.full([], 5.0, dtype=tl.float64)
        p = p * s + one / tl.full([], 3.0, dtype=tl.float64)
        p = p * s + one
        return (e * _fe_f64_bits(_AS241_LN2_HI)) + ((e * _fe_f64_bits(_AS241_LN2_LO)) + 2.0 * t * p)

    @triton.jit
    def _fe_normcdfinv_as241_f64(u):
        """Pure-IEEE FP64 Wichura AS241 normcdfinv (0 PTX .ftz, 0 .approx, <1e-15 rel)."""
        q = u - 0.5
        r_c = _fe_f64_bits(_AS241_C_0180625) - q * q
        nc = _fe_f64_bits(_AS241_A7)
        nc = nc * r_c + _fe_f64_bits(_AS241_A6)
        nc = nc * r_c + _fe_f64_bits(_AS241_A5)
        nc = nc * r_c + _fe_f64_bits(_AS241_A4)
        nc = nc * r_c + _fe_f64_bits(_AS241_A3)
        nc = nc * r_c + _fe_f64_bits(_AS241_A2)
        nc = nc * r_c + _fe_f64_bits(_AS241_A1)
        nc = nc * r_c + _fe_f64_bits(_AS241_A0)
        dc = _fe_f64_bits(_AS241_B7)
        dc = dc * r_c + _fe_f64_bits(_AS241_B6)
        dc = dc * r_c + _fe_f64_bits(_AS241_B5)
        dc = dc * r_c + _fe_f64_bits(_AS241_B4)
        dc = dc * r_c + _fe_f64_bits(_AS241_B3)
        dc = dc * r_c + _fe_f64_bits(_AS241_B2)
        dc = dc * r_c + _fe_f64_bits(_AS241_B1)
        dc = dc * r_c + 1.0
        z_c = q * (nc / dc)

        p_tail = tl.where(q < 0.0, u, 1.0 - u)
        r_t = _fe_sqrt_rn_f64(-_fe_log_rn_f64(p_tail))

        r1 = r_t - _fe_f64_bits(_AS241_C_1P6)
        n1 = _fe_f64_bits(_AS241_C7)
        n1 = n1 * r1 + _fe_f64_bits(_AS241_C6)
        n1 = n1 * r1 + _fe_f64_bits(_AS241_C5)
        n1 = n1 * r1 + _fe_f64_bits(_AS241_C4)
        n1 = n1 * r1 + _fe_f64_bits(_AS241_C3)
        n1 = n1 * r1 + _fe_f64_bits(_AS241_C2)
        n1 = n1 * r1 + _fe_f64_bits(_AS241_C1)
        n1 = n1 * r1 + _fe_f64_bits(_AS241_C0)
        d1 = _fe_f64_bits(_AS241_D7)
        d1 = d1 * r1 + _fe_f64_bits(_AS241_D6)
        d1 = d1 * r1 + _fe_f64_bits(_AS241_D5)
        d1 = d1 * r1 + _fe_f64_bits(_AS241_D4)
        d1 = d1 * r1 + _fe_f64_bits(_AS241_D3)
        d1 = d1 * r1 + _fe_f64_bits(_AS241_D2)
        d1 = d1 * r1 + _fe_f64_bits(_AS241_D1)
        d1 = d1 * r1 + 1.0

        r2 = r_t - 5.0
        n2 = _fe_f64_bits(_AS241_E7)
        n2 = n2 * r2 + _fe_f64_bits(_AS241_E6)
        n2 = n2 * r2 + _fe_f64_bits(_AS241_E5)
        n2 = n2 * r2 + _fe_f64_bits(_AS241_E4)
        n2 = n2 * r2 + _fe_f64_bits(_AS241_E3)
        n2 = n2 * r2 + _fe_f64_bits(_AS241_E2)
        n2 = n2 * r2 + _fe_f64_bits(_AS241_E1)
        n2 = n2 * r2 + _fe_f64_bits(_AS241_E0)
        d2 = _fe_f64_bits(_AS241_F7)
        d2 = d2 * r2 + _fe_f64_bits(_AS241_F6)
        d2 = d2 * r2 + _fe_f64_bits(_AS241_F5)
        d2 = d2 * r2 + _fe_f64_bits(_AS241_F4)
        d2 = d2 * r2 + _fe_f64_bits(_AS241_F3)
        d2 = d2 * r2 + _fe_f64_bits(_AS241_F2)
        d2 = d2 * r2 + _fe_f64_bits(_AS241_F1)
        d2 = d2 * r2 + 1.0

        z_t = tl.where(r_t <= 5.0, n1 / d1, n2 / d2)
        z_t = tl.where(q < 0.0, -z_t, z_t)
        return tl.where(tl.abs(q) <= _fe_f64_bits(_AS241_C_0425), z_c, z_t)

    @triton.jit
    def _midrank_ndtri_scatter_fp64_kernel(
        j_lo_ptr,
        j_hi_ptr,
        gstart_ptr,
        nvalid_ptr,
        svalid_ptr,
        perm_ptr,
        row_order_ptr,
        out_ptr,
        N,
        F,
        TOTAL,
        ALPHA_BITS: tl.int64,
        CLIP_BITS: tl.int64,
        HAS_CLIP: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        in_bounds = offs < TOTAL
        f_idx = offs // N
        j_idx = offs - f_idx * N

        valid_b = tl.load(svalid_ptr + offs, mask=in_bounds, other=0) != 0
        n_val = tl.load(nvalid_ptr + offs, mask=in_bounds, other=0).to(tl.int64)
        active = in_bounds & valid_b & (n_val > 1)

        j_lo = tl.load(j_lo_ptr + offs, mask=active, other=0).to(tl.int64)
        j_hi = tl.load(j_hi_ptr + offs, mask=active, other=0).to(tl.int64)
        g_start = tl.load(gstart_ptr + j_idx, mask=active, other=0).to(tl.int64)

        alpha_f64 = tl.full([], ALPHA_BITS, dtype=tl.int64).to(tl.float64, bitcast=True)
        r_twice = (j_lo + j_hi - 2 * g_start).to(tl.float64)
        num = 0.5 * r_twice + (1.0 - alpha_f64)
        den = n_val.to(tl.float64) + (1.0 - 2.0 * alpha_f64)
        u = num / tl.where(active, den, 1.0)
        c_1e_15 = tl.full([], _FE_F64_BITS_1E_15, dtype=tl.int64).to(tl.float64, bitcast=True)
        c_1m1e_15 = tl.full([], _FE_F64_BITS_1M1E_15, dtype=tl.int64).to(tl.float64, bitcast=True)
        u_safe = tl.where(active, tl.minimum(tl.maximum(u, c_1e_15), c_1m1e_15), 0.5)
        z64 = _fe_normcdfinv_as241_f64(u_safe)
        if HAS_CLIP:
            clip_f64 = tl.full([], CLIP_BITS, dtype=tl.int64).to(tl.float64, bitcast=True)
            z64 = tl.minimum(tl.maximum(z64, -clip_f64), clip_f64)
        z32 = tl.where(active, z64.to(tl.float32), 0.0) + 0.0

        p_idx = tl.load(perm_ptr + offs, mask=in_bounds, other=0).to(tl.int64)
        orig_row = tl.load(row_order_ptr + p_idx, mask=in_bounds, other=0).to(tl.int64)
        tl.store(out_ptr + orig_row * F + f_idx, z32, mask=in_bounds, eviction_policy="evict_first")

    @triton.jit
    def _causal_revin_welford_rms_fp64_kernel(
        x_ptr,
        v_ptr,
        out_norm_ptr,
        out_scale_ptr,
        M,
        T,
        WINDOW,
        DDOF_BITS: tl.int64,
        EPS_BITS: tl.int64,
        MODE_IS_RMS: tl.constexpr,
        EXCLUDE_CURRENT: tl.constexpr,
        FALLBACK_RMS: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ) -> None:
        """Exact FP64 causal RevIN kernel (fixed int64 indexing; kept for direct/small-W use)."""
        m_i64 = tl.zeros([], dtype=tl.int64) + M
        t_i64 = tl.zeros([], dtype=tl.int64) + T
        w_i64 = tl.zeros([], dtype=tl.int64) + WINDOW
        zero_i64 = tl.full([], 0, dtype=tl.int64)
        pid = tl.program_id(0).to(tl.int64)
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = offs_m < m_i64
        base_m = offs_m * t_i64
        eps_f64 = tl.full([], EPS_BITS, dtype=tl.int64).to(tl.float64, bitcast=True)
        ddof_f64 = tl.full([], DDOF_BITS, dtype=tl.int64).to(tl.float64, bitcast=True)

        for t in range(0, t_i64):
            w_end = t if EXCLUDE_CURRENT else (t + 1)
            w_start = tl.maximum(w_end - w_i64, zero_i64)

            cnt = tl.zeros([BLOCK_M], dtype=tl.float64)
            mean = tl.zeros([BLOCK_M], dtype=tl.float64)
            m2 = tl.zeros([BLOCK_M], dtype=tl.float64)

            for k in range(w_start, w_end):
                ptr_k = base_m + k
                xk = tl.load(x_ptr + ptr_k, mask=m_mask, other=0.0).to(tl.float64)
                vk = (tl.load(v_ptr + ptr_k, mask=m_mask, other=0) != 0) & m_mask
                cnt_new = cnt + tl.where(vk, 1.0, 0.0)
                delta = xk - mean
                mean_new = tl.where(vk, mean + delta / tl.maximum(cnt_new, 1.0), mean)
                delta2 = xk - mean_new
                m2_new = tl.where(vk, m2 + delta * delta2, m2)
                cnt = cnt_new
                mean = mean_new
                m2 = m2_new

            has_any = cnt > 0.0
            win_bad = has_any & (((mean - mean) != 0.0) | ((m2 - m2) != 0.0))
            nan64 = tl.full([], _FE_F64_BITS_NAN, dtype=tl.int64).to(tl.float64, bitcast=True)
            rms_w = tl.where(
                has_any,
                libdevice.sqrt(tl.maximum(mean * mean + m2 / tl.maximum(cnt, 1.0), 0.0)),
                0.0,
            )
            if MODE_IS_RMS:
                s_raw = rms_w
            else:
                has_var = cnt > ddof_f64
                denom = tl.maximum(cnt - ddof_f64, 1.0)
                std_w = tl.where(has_var, libdevice.sqrt(tl.maximum(m2 / denom, 0.0)), 0.0)
                if FALLBACK_RMS:
                    s_raw = tl.where(std_w > 0.0, std_w, rms_w)
                else:
                    s_raw = std_w

            scale_f64 = tl.where(win_bad, nan64, _fe_hypot_rn_f64(s_raw, eps_f64))

            ptr_t = base_m + t
            xt = tl.load(x_ptr + ptr_t, mask=m_mask, other=0.0).to(tl.float64)
            vt = (tl.load(v_ptr + ptr_t, mask=m_mask, other=0) != 0) & m_mask

            x_norm = tl.where(vt, (xt / scale_f64).to(tl.float32), 0.0) + 0.0
            s_out = tl.where(vt, scale_f64.to(tl.float32), eps_f64.to(tl.float32))
            tl.store(out_norm_ptr + ptr_t, x_norm, mask=m_mask, eviction_policy="evict_first")
            tl.store(out_scale_ptr + ptr_t, s_out, mask=m_mask, eviction_policy="evict_first")

    @triton.jit
    def _causal_revin_twostack_presuf_fp64_kernel(
        x_tm_ptr,
        v_tm_ptr,
        pre_cnt_ptr,
        pre_mean_ptr,
        pre_m2_ptr,
        suf_cnt_ptr,
        suf_mean_ptr,
        suf_m2_ptr,
        M,
        T,
        WINDOW,
        GRID_M,
        TOTAL_BLKS,
        NEED_SUFFIX: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ) -> None:
        """Van Herk-Gil-Werman O(T) coalesced [T, M] W-tiled prefix/suffix exact FP64 Welford.

        Uses a linearized 1D ``gridDim.x`` launch so ``n_tiles > 65,535`` (e.g. ``T >= 65,536``)
        never hits CUDA's ``gridDim.y <= 65,535`` hardware limit.
        """
        m_i64 = tl.zeros([], dtype=tl.int64) + M
        t_i64 = tl.zeros([], dtype=tl.int64) + T
        w_i64 = tl.zeros([], dtype=tl.int64) + WINDOW
        grid_m_i64 = tl.zeros([], dtype=tl.int64) + GRID_M
        total_i64 = tl.zeros([], dtype=tl.int64) + TOTAL_BLKS
        stride_i64 = tl.num_programs(0).to(tl.int64)
        pid_init = tl.program_id(0).to(tl.int64)
        lane_m = tl.arange(0, BLOCK_M).to(tl.int64)

        for pid in range(pid_init, total_i64, stride_i64):
            pid_m = pid % grid_m_i64
            pid_b = pid // grid_m_i64
            offs_m = pid_m * BLOCK_M + lane_m
            m_mask = offs_m < m_i64

            t_lo = pid_b * w_i64
            t_hi = tl.minimum(t_lo + w_i64, t_i64)
            t_len_blk = t_hi - t_lo

            # Forward prefix Welford over [t_lo, k] (100% coalesced across offs_m!)
            cnt = tl.zeros([BLOCK_M], dtype=tl.float64)
            mean = tl.zeros([BLOCK_M], dtype=tl.float64)
            m2 = tl.zeros([BLOCK_M], dtype=tl.float64)
            for s in range(0, t_len_blk):
                k = t_lo + s
                ptr_k = k * m_i64 + offs_m
                xk = tl.load(x_tm_ptr + ptr_k, mask=m_mask, other=0.0).to(tl.float64)
                vk = (tl.load(v_tm_ptr + ptr_k, mask=m_mask, other=0) != 0) & m_mask
                cnt_new = cnt + tl.where(vk, 1.0, 0.0)
                delta = xk - mean
                mean_new = tl.where(vk, mean + delta / tl.maximum(cnt_new, 1.0), mean)
                delta2 = xk - mean_new
                m2 = tl.where(vk, m2 + delta * delta2, m2)
                cnt = cnt_new
                mean = mean_new
                tl.store(pre_cnt_ptr + ptr_k, cnt, mask=m_mask)
                tl.store(pre_mean_ptr + ptr_k, mean, mask=m_mask)
                tl.store(pre_m2_ptr + ptr_k, m2, mask=m_mask)

            # Backward suffix Welford over [k, t_hi - 1] (only needed for tiles before the last!)
            if NEED_SUFFIX:
                if t_hi < t_i64:
                    cnt_s = tl.zeros([BLOCK_M], dtype=tl.float64)
                    mean_s = tl.zeros([BLOCK_M], dtype=tl.float64)
                    m2_s = tl.zeros([BLOCK_M], dtype=tl.float64)
                    for s in range(0, t_len_blk):
                        k = t_hi - 1 - s
                        ptr_k = k * m_i64 + offs_m
                        xk = tl.load(x_tm_ptr + ptr_k, mask=m_mask, other=0.0).to(tl.float64)
                        vk = (tl.load(v_tm_ptr + ptr_k, mask=m_mask, other=0) != 0) & m_mask
                        cnt_new = cnt_s + tl.where(vk, 1.0, 0.0)
                        delta = xk - mean_s
                        mean_new = tl.where(vk, mean_s + delta / tl.maximum(cnt_new, 1.0), mean_s)
                        delta2 = xk - mean_new
                        m2_s = tl.where(vk, m2_s + delta * delta2, m2_s)
                        cnt_s = cnt_new
                        mean_s = mean_new
                        tl.store(suf_cnt_ptr + ptr_k, cnt_s, mask=m_mask)
                        tl.store(suf_mean_ptr + ptr_k, mean_s, mask=m_mask)
                        tl.store(suf_m2_ptr + ptr_k, m2_s, mask=m_mask)

    @triton.jit
    def _causal_revin_twostack_merge_fp64_kernel(
        x_tm_ptr,
        v_tm_ptr,
        pre_cnt_ptr,
        pre_mean_ptr,
        pre_m2_ptr,
        suf_cnt_ptr,
        suf_mean_ptr,
        suf_m2_ptr,
        out_norm_tm_ptr,
        out_scale_tm_ptr,
        bwd_scale64_ptr,
        bwd_mean64_ptr,
        bwd_cnt64_ptr,
        bwd_branch_ptr,
        M,
        T,
        WINDOW,
        GRID_M,
        TOTAL_BLKS,
        DDOF_BITS: tl.int64,
        EPS_BITS: tl.int64,
        MODE_IS_RMS: tl.constexpr,
        EXCLUDE_CURRENT: tl.constexpr,
        FALLBACK_RMS: tl.constexpr,
        SAVE_BWD_STATS: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ) -> None:
        """1D-linearized (M, T) exact Chan-Welford suffix+prefix merge (0.000e+00 future peek!).

        Propagates ``NaN`` across windows containing any active ``NaN``/``±Inf`` entry (never
        collapsing corrupted windows to ``eps_floor``) and supports arbitrary ``T > 65,535``.
        """
        m_i64 = tl.zeros([], dtype=tl.int64) + M
        w_i64 = tl.zeros([], dtype=tl.int64) + WINDOW
        zero_i64 = tl.full([], 0, dtype=tl.int64)
        grid_m_i64 = tl.zeros([], dtype=tl.int64) + GRID_M
        total_i64 = tl.zeros([], dtype=tl.int64) + TOTAL_BLKS
        stride_i64 = tl.num_programs(0).to(tl.int64)
        pid_init = tl.program_id(0).to(tl.int64)
        lane_m = tl.arange(0, BLOCK_M).to(tl.int64)

        eps_f64 = tl.full([], EPS_BITS, dtype=tl.int64).to(tl.float64, bitcast=True)
        ddof_f64 = tl.full([], DDOF_BITS, dtype=tl.int64).to(tl.float64, bitcast=True)
        nan64 = tl.full([], _FE_F64_BITS_NAN, dtype=tl.int64).to(tl.float64, bitcast=True)

        for pid in range(pid_init, total_i64, stride_i64):
            pid_m = pid % grid_m_i64
            t = pid // grid_m_i64
            offs_m = pid_m * BLOCK_M + lane_m
            m_mask = offs_m < m_i64

            r_idx = (t - 1) if EXCLUDE_CURRENT else t
            if r_idx < 0:
                cnt = tl.zeros([BLOCK_M], dtype=tl.float64)
                mean = tl.zeros([BLOCK_M], dtype=tl.float64)
                m2 = tl.zeros([BLOCK_M], dtype=tl.float64)
            else:
                l_idx = tl.maximum(r_idx - w_i64 + 1, zero_i64)
                b_l = l_idx // w_i64
                b_r = r_idx // w_i64
                ptr_r = r_idx * m_i64 + offs_m
                cnt_b = tl.load(pre_cnt_ptr + ptr_r, mask=m_mask, other=0.0)
                mean_b = tl.load(pre_mean_ptr + ptr_r, mask=m_mask, other=0.0)
                m2_b = tl.load(pre_m2_ptr + ptr_r, mask=m_mask, other=0.0)
                if b_l == b_r:
                    # L == b_r * W (either warmup L==0 or exact tile alignment): prefix[R] is exact!
                    cnt, mean, m2 = cnt_b, mean_b, m2_b
                else:
                    # Strictly b_r == b_l + 1: suffix[L] covers [L, b_r*W - 1] strictly <= R - 1!
                    ptr_l = l_idx * m_i64 + offs_m
                    cnt_a = tl.load(suf_cnt_ptr + ptr_l, mask=m_mask, other=0.0)
                    mean_a = tl.load(suf_mean_ptr + ptr_l, mask=m_mask, other=0.0)
                    m2_a = tl.load(suf_m2_ptr + ptr_l, mask=m_mask, other=0.0)
                    cnt = cnt_a + cnt_b
                    has_a = cnt_a > 0.0
                    both = has_a & (cnt_b > 0.0)
                    inv_c = tl.where(both, 1.0 / tl.maximum(cnt, 1.0), 0.0)
                    delta = mean_b - mean_a
                    mean = tl.where(
                        both, mean_a + delta * (cnt_b * inv_c), tl.where(has_a, mean_a, mean_b)
                    )
                    m2 = tl.where(
                        both,
                        m2_a + m2_b + delta * delta * (cnt_a * cnt_b * inv_c),
                        tl.where(has_a, m2_a, m2_b),
                    )

            has_any = cnt > 0.0
            win_bad = has_any & (((mean - mean) != 0.0) | ((m2 - m2) != 0.0))
            rms_w = tl.where(
                has_any,
                libdevice.sqrt(tl.maximum(mean * mean + m2 / tl.maximum(cnt, 1.0), 0.0)),
                0.0,
            )
            if MODE_IS_RMS:
                s_raw = rms_w
                branch = tl.where((~win_bad) & has_any & (rms_w > 0.0), 2, 0).to(tl.int8)
            else:
                has_var = cnt > ddof_f64
                denom = tl.maximum(cnt - ddof_f64, 1.0)
                std_w = tl.where(has_var, libdevice.sqrt(tl.maximum(m2 / denom, 0.0)), 0.0)
                use_std = (~win_bad) & has_var & (std_w > 0.0)
                if FALLBACK_RMS:
                    s_raw = tl.where(std_w > 0.0, std_w, rms_w)
                    use_rms = (~win_bad) & (~use_std) & has_any & (rms_w > 0.0)
                    branch = tl.where(use_std, 1, tl.where(use_rms, 2, 0)).to(tl.int8)
                else:
                    s_raw = std_w
                    branch = tl.where(use_std, 1, 0).to(tl.int8)

            scale_f64 = tl.where(win_bad, nan64, _fe_hypot_rn_f64(s_raw, eps_f64))
            ptr_t = t * m_i64 + offs_m
            xt = tl.load(x_tm_ptr + ptr_t, mask=m_mask, other=0.0).to(tl.float64)
            vt = (tl.load(v_tm_ptr + ptr_t, mask=m_mask, other=0) != 0) & m_mask

            x_norm = tl.where(vt, (xt / scale_f64).to(tl.float32), 0.0) + 0.0
            s_out = tl.where(vt, scale_f64.to(tl.float32), eps_f64.to(tl.float32))
            tl.store(out_norm_tm_ptr + ptr_t, x_norm, mask=m_mask, eviction_policy="evict_first")
            tl.store(out_scale_tm_ptr + ptr_t, s_out, mask=m_mask, eviction_policy="evict_first")
            if SAVE_BWD_STATS:
                tl.store(
                    bwd_scale64_ptr + ptr_t,
                    tl.where(vt, scale_f64, eps_f64),
                    mask=m_mask,
                    eviction_policy="evict_first",
                )
                tl.store(
                    bwd_mean64_ptr + ptr_t,
                    mean,
                    mask=m_mask,
                    eviction_policy="evict_first",
                )
                tl.store(
                    bwd_cnt64_ptr + ptr_t,
                    cnt,
                    mask=m_mask,
                    eviction_policy="evict_first",
                )
                tl.store(
                    bwd_branch_ptr + ptr_t,
                    tl.where(vt, tl.where(win_bad, 3, branch).to(tl.int8), 0).to(tl.int8),
                    mask=m_mask,
                    eviction_policy="evict_first",
                )

    @triton.jit
    def _qis_hilbert_shrink_fp64_kernel(
        lam_pos_ptr,
        out_delta_ptr,
        N_POS,
        C_RATIO_BITS: tl.int64,
        H_BW_BITS: tl.int64,
        P_LE_N: tl.constexpr,
        BLOCK_I: tl.constexpr,
        BLOCK_J: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0)
        offs_i = pid * BLOCK_I + tl.arange(0, BLOCK_I)
        i_mask = offs_i < N_POS

        # Scale-free pairwise ratios via hoisted 1D reciprocals + shared 1/denom (4x fewer div.f64!)
        c_1e_290 = tl.full([], _FE_F64_BITS_1E_290, dtype=tl.int64).to(tl.float64, bitcast=True)
        c_1e_300 = tl.full([], _FE_F64_BITS_1E_300, dtype=tl.int64).to(tl.float64, bitcast=True)
        c_1e_30 = tl.full([], _FE_F64_BITS_1E_30, dtype=tl.int64).to(tl.float64, bitcast=True)
        lam_i = tl.load(lam_pos_ptr + offs_i, mask=i_mask, other=1.0).to(tl.float64)
        i_norm_ok = lam_i >= c_1e_290
        inv_lam_i = tl.where(i_norm_ok, 1.0 / tl.where(i_norm_ok, lam_i, 1.0), 0.0)
        c_f64 = tl.full([], C_RATIO_BITS, dtype=tl.int64).to(tl.float64, bitcast=True)
        h_f64 = tl.full([], H_BW_BITS, dtype=tl.int64).to(tl.float64, bitcast=True)
        n_pos_f64 = tl.full([], N_POS, dtype=tl.int64).to(tl.float64)

        theta_acc = tl.zeros([BLOCK_I], dtype=tl.float64)
        htheta_acc = tl.zeros([BLOCK_I], dtype=tl.float64)

        for j_start in range(0, N_POS, BLOCK_J):
            offs_j = j_start + tl.arange(0, BLOCK_J)
            j_mask = offs_j < N_POS
            lam_j = tl.load(lam_pos_ptr + offs_j, mask=j_mask, other=1.0).to(tl.float64)
            j_norm_ok = lam_j >= c_1e_290
            inv_lam_j = tl.where(j_norm_ok, 1.0 / tl.where(j_norm_ok, lam_j, 1.0), 0.0)

            i_le_j = lam_i[:, None] <= lam_j[None, :]
            both_norm = i_norm_ok[:, None] & j_norm_ok[None, :]
            if tl.sum((~both_norm).to(tl.int32)) == 0:
                alpha_i = tl.where(
                    i_le_j, 1.0, tl.minimum(lam_j[None, :] * inv_lam_i[:, None], 1.0)
                )
                alpha_j = tl.where(
                    i_le_j, tl.minimum(lam_i[:, None] * inv_lam_j[None, :], 1.0), 1.0
                )
            else:
                lam_min = tl.minimum(lam_i[:, None], lam_j[None, :])
                alpha_i = lam_min / lam_i[:, None]
                alpha_j = lam_min / lam_j[None, :]

            diff = alpha_j - alpha_i
            h_alpha = h_f64 * alpha_j
            denom = tl.maximum(diff * diff + h_alpha * h_alpha, c_1e_300)
            aj_inv_d = tl.where(j_mask[None, :], alpha_j * (1.0 / denom), 0.0)

            theta_acc += tl.sum(aj_inv_d * diff, axis=1)
            htheta_acc += tl.sum(aj_inv_d * h_alpha, axis=1)

        theta = theta_acc / n_pos_f64
        h_theta = htheta_acc / n_pos_f64

        if P_LE_N:
            real_part = (1.0 - c_f64) + c_f64 * theta
            imag_part = c_f64 * h_theta
            factor = real_part * real_part + imag_part * imag_part
        else:
            factor = theta * theta + h_theta * h_theta

        delta = lam_i / tl.maximum(factor, c_1e_30)
        tl.store(out_delta_ptr + offs_i, delta, mask=i_mask, eviction_policy="evict_first")

    @triton.jit
    def _reconstruct_19q_exact_conv_fp64_kernel(
        q_idio_ptr,
        f_std_ptr,
        valid_ptr,
        taus_ptr,
        omega_ptr,
        z_grid_ptr,
        out_xc_ptr,
        R,
        INV_SQRT2_BITS: tl.int64,
        INV_SQRT2PI_BITS: tl.int64,
        BLOCK_R: tl.constexpr,
    ) -> None:
        # 2D (cdiv(R, BLOCK_R), 19) grid, 1 thread/row: fast FP32 normcdf seed in dimensionless
        # u = (x - q_ref) / sigma_f + exact FP64 erfc Newton-bisection polish with |u| >= 8.5
        # CTA-level tail skip (0.5 * erfc(8.5 / sqrt(2)) = 9.48e-18 << 1e-15).
        pid_r = tl.program_id(0).to(tl.int64)
        j = tl.program_id(1)
        offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        r_mask = offs_r < (tl.zeros([], dtype=tl.int64) + R)

        valid_r = (tl.load(valid_ptr + offs_r, mask=r_mask, other=0) != 0) & r_mask
        f_std = tl.load(f_std_ptr + offs_r, mask=valid_r, other=0.0).to(tl.float64)
        base_q = q_idio_ptr + offs_r * 19
        q_ref = tl.load(base_q + 9, mask=valid_r, other=0.0).to(tl.float64)

        qc_min = tl.load(base_q + 0, mask=valid_r, other=0.0).to(tl.float64) - q_ref
        qc_max = tl.load(base_q + 18, mask=valid_r, other=0.0).to(tl.float64) - q_ref
        mu_c = tl.zeros([BLOCK_R], dtype=tl.float64)
        for k in range(0, 19):
            qk = tl.load(base_q + k, mask=valid_r, other=0.0).to(tl.float64) - q_ref
            qc_min = tl.minimum(qc_min, qk, propagate_nan=tl.PropagateNan.ALL)
            qc_max = tl.maximum(qc_max, qk, propagate_nan=tl.PropagateNan.ALL)
            ok_w = tl.load(omega_ptr + k).to(tl.float64)
            mu_c += ok_w * qk

        span = tl.maximum(qc_max - qc_min, 0.0, propagate_nan=tl.PropagateNan.ALL)

        c_1e_15 = tl.full([], _FE_F64_BITS_1E_15, dtype=tl.int64).to(tl.float64, bitcast=True)
        c_1e_14 = tl.full([], _FE_F64_BITS_1E_14, dtype=tl.int64).to(tl.float64, bitcast=True)
        c_1e_12 = tl.full([], _FE_F64_BITS_1E_12, dtype=tl.int64).to(tl.float64, bitcast=True)
        c_1e_300 = tl.full([], _FE_F64_BITS_1E_300, dtype=tl.int64).to(tl.float64, bitcast=True)
        c_1e20 = tl.full([], _FE_F64_BITS_1E20, dtype=tl.int64).to(tl.float64, bitcast=True)

        is_zero_f = f_std <= tl.maximum(0.0, c_1e_15 * span, propagate_nan=tl.PropagateNan.ALL)
        safe_std = tl.where(is_zero_f, 1.0, f_std)
        inv_std = 1.0 / safe_std

        inv_sqrt2 = tl.full([], INV_SQRT2_BITS, dtype=tl.int64).to(tl.float64, bitcast=True)
        inv_sqrt2pi = tl.full([], INV_SQRT2PI_BITS, dtype=tl.int64).to(tl.float64, bitcast=True)
        pdf_scale = inv_sqrt2pi * inv_std
        tau_j = tl.load(taus_ptr + j).to(tl.float64)
        z_j = tl.load(z_grid_ptr + j).to(tl.float64)
        qj_c = tl.load(base_q + j, mask=valid_r, other=0.0).to(tl.float64) - q_ref

        # Wide monotone FP64 outer bracket (never pinched by FP32 seed rounding).
        lo = qc_min - 8.0 * safe_std
        hi = qc_max + 8.0 * safe_std
        has_nan_row = (f_std != f_std) | (q_ref != q_ref) | (qc_min != qc_min) | (qc_max != qc_max)
        can_f32 = valid_r & (~is_zero_f) & (~has_nan_row) & ((span * inv_std) < c_1e20)

        # Stage 1: Fast FP32 normcdf + exp Newton-bisection seed (~64x throughput on sm_12x).
        tau_f32 = tau_j.to(tl.float32)
        lo32 = (lo * inv_std).to(tl.float32)
        hi32 = (hi * inv_std).to(tl.float32)
        u32_init = (mu_c * inv_std + z_j).to(tl.float32)
        u32 = tl.minimum(tl.maximum(u32_init, lo32), hi32)
        d32 = ~can_f32
        it32 = 0
        while (it32 < 24) & (tl.sum((~d32).to(tl.int32)) > 0):
            c32 = tl.zeros([BLOCK_R], dtype=tl.float32)
            p32 = tl.zeros([BLOCK_R], dtype=tl.float32)
            for k in range(0, 19):
                qk = tl.load(base_q + k, mask=valid_r, other=0.0).to(tl.float64) - q_ref
                vk = (qk * inv_std).to(tl.float32)
                du = tl.where(d32, 0.0, u32 - vk)
                om32 = tl.load(omega_ptr + k).to(tl.float32)
                du64 = du.to(tl.float64)
                c32 += om32 * _fe_normcdf_rn_f64(du64).to(tl.float32)
                p32 += om32 * libdevice.exp(-0.5 * du64 * du64).to(tl.float32)
            e32 = c32 - tau_f32
            d32 = (
                d32
                | (tl.abs(e32) <= _FE_F32_EPS_E)
                | ((hi32 - lo32) <= _FE_F32_EPS_U * tl.maximum(tl.abs(u32), 1.0))
            )
            lo32 = tl.where((~d32) & (e32 < 0.0), u32, lo32)
            hi32 = tl.where((~d32) & (e32 > 0.0), u32, hi32)
            ps32 = _FE_F32_INV_SQRT2PI * p32
            unew = u32 - e32 / tl.maximum(ps32, _FE_F32_EPS_P)
            use_n32 = (ps32 > _FE_F32_EPS_P) & (unew > lo32) & (unew < hi32)
            u32 = tl.where(d32, u32, tl.where(use_n32, unew, 0.5 * (lo32 + hi32)))
            it32 += 1

        x_seed = u32.to(tl.float64) * safe_std
        x_fb = mu_c + safe_std * z_j
        x = tl.where(can_f32 & (x_seed == x_seed), x_seed, x_fb)
        bracket = tl.maximum(hi - lo, 0.0, propagate_nan=tl.PropagateNan.ALL)
        x = tl.minimum(
            tl.maximum(x, lo + c_1e_12 * bracket, propagate_nan=tl.PropagateNan.ALL),
            hi - c_1e_12 * bracket,
            propagate_nan=tl.PropagateNan.ALL,
        )

        # Stage 2: Exact FP64 erfc Newton-bisection polish with CTA-wide |u| >= 8.5 tail skip
        one64 = tl.full([BLOCK_R], 1.0, dtype=tl.float64)
        zero64 = tl.zeros([BLOCK_R], dtype=tl.float64)
        done = (~valid_r) | is_zero_f | has_nan_row
        it = 0
        while (it < 56) & (tl.sum((~done).to(tl.int32)) > 0):
            cdf = tl.zeros([BLOCK_R], dtype=tl.float64)
            for k in range(0, 19):
                qk = tl.load(base_q + k, mask=valid_r, other=0.0).to(tl.float64) - q_ref
                uk = (x - qk) * inv_std
                ok_w = tl.load(omega_ptr + k).to(tl.float64)
                ib = (tl.abs(uk) < 8.5) & (~done)
                tail_v = tl.where(uk >= 8.5, one64, zero64)
                if tl.sum(ib.to(tl.int32)) > 0:
                    ct = tl.where(
                        ib,
                        0.5 * _fe_erfc_rn_f64(tl.where(ib, -uk * inv_sqrt2, 30.0)),
                        tail_v,
                    )
                else:
                    ct = tail_v
                cdf += ok_w * ct

            err = cdf - tau_j
            scale_x = tl.maximum(tl.abs(x), safe_std, propagate_nan=tl.PropagateNan.ALL)
            done = done | (tl.abs(err) <= c_1e_15) | ((hi - lo) <= c_1e_14 * scale_x)
            if tl.sum((~done).to(tl.int32)) > 0:
                if it < 2:
                    # err is O(1e-7) after FP32 seed => FP32 derivative gives O(1e-14) Newton step
                    pdf_s32 = tl.zeros([BLOCK_R], dtype=tl.float32)
                    for k in range(0, 19):
                        qk = tl.load(base_q + k, mask=valid_r, other=0.0).to(tl.float64) - q_ref
                        uk = (x - qk) * inv_std
                        ib = (tl.abs(uk) < 8.5) & (~done)
                        uk64 = tl.where(ib, uk, 30.0)
                        ok32 = tl.load(omega_ptr + k).to(tl.float32)
                        pdf_s32 += ok32 * tl.where(
                            ib, libdevice.exp(-0.5 * uk64 * uk64).to(tl.float32), 0.0
                        )
                    pdf = pdf_scale * pdf_s32.to(tl.float64)
                else:
                    pdf_s = tl.zeros([BLOCK_R], dtype=tl.float64)
                    for k in range(0, 19):
                        qk = tl.load(base_q + k, mask=valid_r, other=0.0).to(tl.float64) - q_ref
                        uk = (x - qk) * inv_std
                        ok_w = tl.load(omega_ptr + k).to(tl.float64)
                        ib = (tl.abs(uk) < 8.5) & (~done)
                        if tl.sum(ib.to(tl.int32)) > 0:
                            pdf_s += ok_w * tl.where(
                                ib,
                                libdevice.exp(tl.where(ib, -0.5 * uk * uk, -100.0)),
                                zero64,
                            )
                    pdf = pdf_scale * pdf_s

                lo = tl.where((~done) & (err < 0.0), x, lo)
                hi = tl.where((~done) & (err > 0.0), x, hi)
                mid = 0.5 * (lo + hi)
                x_new = x - err / tl.maximum(pdf, c_1e_300)
                use_newton = (pdf > c_1e_300) & (x_new > lo) & (x_new < hi)
                x = tl.where(done, x, tl.where(use_newton, x_new, mid))
            it += 1

        nan64 = tl.full([], _FE_F64_BITS_NAN, dtype=tl.int64).to(tl.float64, bitcast=True)
        x_res = tl.where(has_nan_row, nan64, tl.where(is_zero_f, qj_c, x))
        xc_out = tl.where(valid_r, x_res, 0.0)
        tl.store(out_xc_ptr + offs_r * 19 + j, xc_out, mask=r_mask, eviction_policy="evict_first")


# ---------------------------------------------------------------------------
# 1A. FM-8 × decision_ts_ns Isolated Tie-Averaged Rank-Gauss (Weapon #1)
# ---------------------------------------------------------------------------


def _prepare_rank_gauss_inputs(
    x: Tensor,
    fm8_partition_id: Tensor,
    decision_ts_ns: Tensor | None,
    valid_mask: Tensor | None,
    era_tag: Tensor | None,
    plotting_alpha: float,
    clip_val: float | None,
    nonfinite_policy: NonFinitePolicy,
) -> tuple[Tensor, Tensor, Tensor, Tensor, bool, tuple[int, ...]]:
    """Validate and canonicalize inputs into flat [N_total, F] panel form."""
    x = _assert_strict_fp32_tensor(x, "x")
    assert_strict_ieee_fp32_runtime(x.device)
    fm8 = _assert_signed_int_tensor(fm8_partition_id, "fm8_partition_id")

    if x.ndim not in (2, 3):
        raise ValueError(f"x must be 2D [N, F] or 3D [T, N, F], got shape {tuple(x.shape)}")
    alpha = _assert_positive_finite_float(plotting_alpha, "plotting_alpha", allow_zero=True)
    if alpha > 0.5:
        raise ValueError(
            "plotting_alpha must lie in the canonical [0.0, 0.5] family "
            f"(Van der Waerden .. Hazen), got {plotting_alpha!r}"
        )
    if clip_val is not None:
        _assert_positive_finite_float(clip_val, "clip_val", allow_zero=False)
    if nonfinite_policy not in ("raise", "quarantine"):
        raise ValueError(
            f"nonfinite_policy must be 'raise' or 'quarantine', got {nonfinite_policy!r}"
        )

    dev = x.device
    _assert_same_device(
        [
            ("fm8_partition_id", fm8),
            ("decision_ts_ns", decision_ts_ns),
            ("valid_mask", valid_mask),
            ("era_tag", era_tag),
        ],
        dev,
    )

    orig_shape = tuple(x.shape)
    is_3d = x.ndim == 3
    if is_3d:
        t_len, n_assets, n_feat = x.shape
        if fm8.ndim == 1 and fm8.shape == (n_assets,):
            fm8_2d = fm8.unsqueeze(0).expand(t_len, n_assets)
        elif fm8.ndim == 2 and fm8.shape == (t_len, n_assets):
            fm8_2d = fm8
        else:
            raise ValueError(
                f"For 3D x {orig_shape}, fm8_partition_id must be [N] or [T, N], "
                f"got {tuple(fm8.shape)}"
            )
        if decision_ts_ns is None:
            ts_2d = (
                torch.arange(t_len, dtype=torch.int64, device=dev)
                .unsqueeze(1)
                .expand(t_len, n_assets)
            )
        else:
            ts_t = _assert_signed_int_tensor(decision_ts_ns, "decision_ts_ns")
            if ts_t.ndim == 1 and ts_t.shape == (t_len,):
                ts_2d = ts_t.to(torch.int64).unsqueeze(1).expand(t_len, n_assets)
            elif ts_t.ndim == 2 and ts_t.shape == (t_len, n_assets):
                ts_2d = ts_t.to(torch.int64)
            else:
                raise ValueError(
                    f"For 3D x {orig_shape}, decision_ts_ns must be [T] or [T, N], "
                    f"got {tuple(ts_t.shape)}"
                )
        n_rows = t_len * n_assets
        x_flat = x.reshape(n_rows, n_feat)
        fm8_flat = fm8_2d.reshape(n_rows).to(torch.int64)
        ts_flat = ts_2d.reshape(n_rows)
    else:
        n_rows, n_feat = x.shape
        if fm8.ndim != 1 or fm8.shape != (n_rows,):
            raise ValueError(
                f"For 2D x {orig_shape}, fm8_partition_id must have shape ({n_rows},), "
                f"got {tuple(fm8.shape)}"
            )
        if decision_ts_ns is None:
            ts_flat = torch.zeros(n_rows, dtype=torch.int64, device=dev)
        else:
            ts_t = _assert_signed_int_tensor(decision_ts_ns, "decision_ts_ns")
            if ts_t.ndim != 1 or ts_t.shape != (n_rows,):
                raise ValueError(
                    f"For 2D x {orig_shape}, decision_ts_ns must have shape ({n_rows},), "
                    f"got {tuple(ts_t.shape)}"
                )
            ts_flat = ts_t.to(torch.int64)
        x_flat = x
        fm8_flat = fm8.to(torch.int64)

    eff_valid = (fm8_flat > ERA_ABSENT).unsqueeze(1).expand(n_rows, n_feat)
    if valid_mask is not None:
        vm_full = _broadcast_mask_to_shape(valid_mask, orig_shape, "valid_mask", is_era=False)
        if vm_full is None:
            raise RuntimeError("Internal error: _broadcast_mask_to_shape returned None")
        eff_valid = eff_valid & vm_full.reshape(n_rows, n_feat)
    if era_tag is not None:
        era_full = _broadcast_mask_to_shape(era_tag, orig_shape, "era_tag", is_era=True)
        if era_full is None:
            raise RuntimeError("Internal error: _broadcast_mask_to_shape returned None")
        eff_valid = eff_valid & era_full.reshape(n_rows, n_feat)

    is_fin = torch.isfinite(x_flat)
    if nonfinite_policy == "raise":
        bad_active = eff_valid & (~is_fin)
        if bad_active.numel() > 0 and bool(bad_active.any().item()):
            raise ValueError(
                "Non-finite (NaN/Inf) value encountered in active cell of "
                "fm8_isolated_rank_gauss_fp32 (nonfinite_policy='raise')"
            )
    else:
        eff_valid = eff_valid & is_fin

    return x_flat, fm8_flat, ts_flat, eff_valid, is_3d, orig_shape


def _rank_gauss_vectorized_core(
    x_flat: Tensor,
    fm8_flat: Tensor,
    ts_flat: Tensor,
    eff_valid: Tensor,
    *,
    plotting_alpha: float,
    clip_val: float | None,
    use_triton_scatter: bool,
) -> Tensor:
    """O(F * N log N) exact segmented tie-averaged Rank-Gauss with zero cross-group bleed."""
    n_rows, n_feat = x_flat.shape
    dev = x_flat.device
    if n_rows == 0 or n_feat == 0:
        return torch.zeros((n_rows, n_feat), dtype=torch.float32, device=dev)

    # Exact lexicographic grouping by (fm8_partition_id, decision_ts_ns) via two stable int64 sorts:
    # collision-free over full signed int64 including pre-1970 negative timestamps & INT64_MIN/MAX!
    p1 = torch.argsort(ts_flat, stable=True)
    p2 = torch.argsort(fm8_flat.index_select(0, p1), stable=True)
    row_order = p1.index_select(0, p2)  # [N]

    fm8_s = fm8_flat.index_select(0, row_order)
    ts_s = ts_flat.index_select(0, row_order)

    is_new = torch.ones(n_rows, dtype=torch.bool, device=dev)
    if n_rows > 1:
        is_new[1:] = (fm8_s[1:] != fm8_s[:-1]) | (ts_s[1:] != ts_s[:-1])
    gid_s = torch.cumsum(is_new.to(torch.int64), dim=0) - 1  # [N], contiguous 0..G-1

    idx_n = torch.arange(n_rows, dtype=torch.int64, device=dev)
    group_start_pos = torch.cummax(torch.where(is_new, idx_n, 0), dim=0).values  # [N]
    is_group_end = torch.ones(n_rows, dtype=torch.bool, device=dev)
    if n_rows > 1:
        is_group_end[:-1] = is_new[1:]
    end_marker = torch.where(is_group_end, idx_n, n_rows)
    group_last_pos = (
        n_rows - 1 - torch.cummax((n_rows - 1 - end_marker).flip(0), dim=0).values.flip(0)
    )  # [N]

    # Transpose to [F, N] for vectorized per-feature segmented sorting
    x_s = x_flat.index_select(0, row_order).transpose(0, 1).contiguous()
    v_s = eff_valid.index_select(0, row_order).transpose(0, 1).contiguous()

    # Invalid entries get +inf > all finite float64 (including float32 FLT_MAX = 3.4e38)
    x_key = torch.where(v_s, x_s.to(torch.float64), float("inf"))

    # Lexicographic sort of each feature row by (gid_s, x_key) via two stable sorts
    val_order = torch.argsort(x_key, dim=-1, stable=True)
    gid_after_val = gid_s.unsqueeze(0).expand(n_feat, n_rows).gather(1, val_order)
    seg_order = torch.argsort(gid_after_val, dim=-1, stable=True)
    perm = val_order.gather(1, seg_order)  # [F, N]

    sorted_x = x_key.gather(1, perm)
    sorted_v = v_s.gather(1, perm)

    # Exact valid count per (f, g) via prefix sum — zero scatter_add, zero atomics
    cum_v = torch.cumsum(sorted_v.to(torch.int64), dim=-1)  # [F, N]
    at_end = cum_v.index_select(1, group_last_pos)
    prev_idx = (group_start_pos - 1).clamp(min=0)
    before_start = torch.where(
        (group_start_pos > 0).unsqueeze(0),
        cum_v.index_select(1, prev_idx),
        0,
    )
    n_valid = at_end - before_start  # [F, N]

    # Exact tie-run start (j_lo) and end (j_hi) strictly within each group & validity run
    is_run_start = torch.ones((n_feat, n_rows), dtype=torch.bool, device=dev)
    if n_rows > 1:
        same_prev = (
            (gid_s[1:] == gid_s[:-1]).unsqueeze(0)
            & (sorted_v[:, 1:] == sorted_v[:, :-1])
            & (sorted_x[:, 1:] == sorted_x[:, :-1])
        )
        is_run_start[:, 1:] = ~same_prev

    is_run_end = torch.ones((n_feat, n_rows), dtype=torch.bool, device=dev)
    if n_rows > 1:
        is_run_end[:, :-1] = is_run_start[:, 1:]

    idx_fn = idx_n.unsqueeze(0).expand(n_feat, n_rows)
    j_lo = torch.cummax(torch.where(is_run_start, idx_fn, 0), dim=-1).values
    rev_hi = torch.where(is_run_end, n_rows - 1 - idx_fn, 0)
    j_hi = (n_rows - 1) - torch.cummax(rev_hi.flip(-1), dim=-1).values.flip(-1)

    if use_triton_scatter and _HAS_TRITON and dev.type == "cuda":
        out = torch.empty((n_rows, n_feat), dtype=torch.float32, device=dev)
        total = n_feat * n_rows
        block = 256
        grid = ((total + block - 1) // block,)
        _midrank_ndtri_scatter_fp64_kernel[grid](
            j_lo.contiguous(),
            j_hi.contiguous(),
            group_start_pos.contiguous(),
            n_valid.contiguous(),
            sorted_v.to(torch.uint8).contiguous(),
            perm.contiguous(),
            row_order.contiguous(),
            out,
            n_rows,
            n_feat,
            total,
            _f64_to_i64_bits(plotting_alpha),
            _f64_to_i64_bits(clip_val) if clip_val is not None else 0,
            HAS_CLIP=clip_val is not None,
            BLOCK=block,
            num_warps=4,
            num_stages=2,
            enable_reflect_ftz=False,
        )
        return out

    active = sorted_v & (n_valid > 1)
    r_twice = (j_lo + j_hi - 2 * group_start_pos.unsqueeze(0)).to(torch.float64)
    num = 0.5 * r_twice + (1.0 - plotting_alpha)
    den = n_valid.to(torch.float64) + (1.0 - 2.0 * plotting_alpha)
    u = num / torch.where(active, den, 1.0)
    u_safe = torch.where(active, u.clamp(min=1e-15, max=1.0 - 1e-15), 0.5)
    z64 = torch.special.ndtri(u_safe)
    if clip_val is not None:
        z64 = z64.clamp(min=-float(clip_val), max=float(clip_val))
    z32 = torch.where(active, z64.to(torch.float32), 0.0) + 0.0

    out_s = torch.empty((n_feat, n_rows), dtype=torch.float32, device=dev)
    out_s.scatter_(1, perm, z32)
    out = torch.empty((n_rows, n_feat), dtype=torch.float32, device=dev)
    out.index_copy_(0, row_order, out_s.transpose(0, 1))
    return out


def fm8_isolated_rank_gauss_fp32(
    x: Tensor,
    fm8_partition_id: Tensor,
    decision_ts_ns: Tensor | None = None,
    *,
    valid_mask: Tensor | None = None,
    era_tag: Tensor | None = None,
    plotting_alpha: float = 0.5,
    clip_val: float | None = None,
    nonfinite_policy: NonFinitePolicy = "raise",
    backend: BackendMode = "auto",
) -> Tensor:
    """Strictly ``(FM-8, decision_ts_ns)``-isolated exact tie-averaged Rank-Gauss in pure FP32.

    Computes ``Phi^{-1}((r_0 + 1 - alpha) / (n_valid + 1 - 2*alpha))`` in exact upward ``FP64``
    where ``r_0`` is the 0-indexed tie-averaged mid-rank strictly inside each
    ``(fm8_partition_id, decision_ts_ns)`` partition (default ``plotting_alpha=0.5`` matches
    Hazen / Carbon Blueprint §2.2 ``(r_1 - 0.5) / n_valid``; ``plotting_alpha=0.0`` selects
    Van der Waerden ``(r_0 + 1) / (n_valid + 1)``), returning strict IEEE ``torch.float32``.
    Executes under ``torch.no_grad()`` identically on CPU and CUDA (non-differentiable rank op).
    """
    x_flat, fm8_flat, ts_flat, eff_valid, is_3d, orig_shape = _prepare_rank_gauss_inputs(
        x,
        fm8_partition_id,
        decision_ts_ns,
        valid_mask,
        era_tag,
        plotting_alpha,
        clip_val,
        nonfinite_policy,
    )
    dev = x.device
    eff_backend = _resolve_backend(backend, dev)
    with torch.no_grad():
        if eff_backend == "cpu" and dev.type != "cpu":
            out_flat = _rank_gauss_vectorized_core(
                x_flat.cpu(),
                fm8_flat.cpu(),
                ts_flat.cpu(),
                eff_valid.cpu(),
                plotting_alpha=float(plotting_alpha),
                clip_val=clip_val,
                use_triton_scatter=False,
            ).to(dev)
        else:
            out_flat = _rank_gauss_vectorized_core(
                x_flat,
                fm8_flat,
                ts_flat,
                eff_valid,
                plotting_alpha=float(plotting_alpha),
                clip_val=clip_val,
                use_triton_scatter=(eff_backend == "cuda"),
            )
    return out_flat.reshape(orig_shape) if is_3d else out_flat


def fm8_isolated_rank_gauss_fp64_reference(
    x: Tensor,
    fm8_partition_id: Tensor,
    decision_ts_ns: Tensor | None = None,
    *,
    valid_mask: Tensor | None = None,
    era_tag: Tensor | None = None,
    plotting_alpha: float = 0.5,
    clip_val: float | None = None,
    nonfinite_policy: NonFinitePolicy = "raise",
) -> Tensor:
    """Independent per-group FP64 reference oracle for ``fm8_isolated_rank_gauss_fp32``."""
    x_flat, fm8_flat, ts_flat, eff_valid, is_3d, orig_shape = _prepare_rank_gauss_inputs(
        x,
        fm8_partition_id,
        decision_ts_ns,
        valid_mask,
        era_tag,
        plotting_alpha,
        clip_val,
        nonfinite_policy,
    )
    x_np = x_flat.detach().cpu().to(torch.float64).numpy()
    fm8_np = fm8_flat.detach().cpu().numpy()
    ts_np = ts_flat.detach().cpu().numpy()
    v_np = eff_valid.detach().cpu().numpy()
    n_rows, n_feat = x_np.shape
    out_np = np.zeros((n_rows, n_feat), dtype=np.float64)

    groups: dict[tuple[int, int], list[int]] = {}
    for i in range(n_rows):
        p = int(fm8_np[i])
        if p <= ERA_ABSENT:
            continue
        key = (p, int(ts_np[i]))
        groups.setdefault(key, []).append(i)

    alpha = float(plotting_alpha)
    for idxs in groups.values():
        idx_arr = np.asarray(idxs, dtype=np.int64)
        for f in range(n_feat):
            act = idx_arr[v_np[idx_arr, f]]
            n_val = int(act.size)
            if n_val <= 1:
                continue
            vals = x_np[act, f]
            order = np.argsort(vals, kind="mergesort")
            svals = vals[order]
            pos = 0
            while pos < n_val:
                end = pos + 1
                while end < n_val and svals[end] == svals[pos]:
                    end += 1
                r0 = 0.5 * float(pos + (end - 1))
                u = (r0 + (1.0 - alpha)) / (float(n_val) + (1.0 - 2.0 * alpha))
                u_c = min(max(u, 1e-15), 1.0 - 1e-15)
                z = float(torch.special.ndtri(torch.tensor(u_c, dtype=torch.float64)).item())
                if clip_val is not None:
                    z = min(max(z, -float(clip_val)), float(clip_val))
                out_np[act[order[pos:end]], f] = z
                pos = end

    res = torch.from_numpy(out_np).to(dtype=torch.float64)
    return res.reshape(orig_shape) if is_3d else res


# ---------------------------------------------------------------------------
# 1B. Scale-Only Causal RevIN (Weapon #1 — ZERO Mean Re-Addition!)
# ---------------------------------------------------------------------------


def _prepare_revin_inputs(
    x: Tensor,
    *,
    window: int,
    scale_mode: ScaleMode,
    valid_mask: Tensor | None,
    era_tag: Tensor | None,
    fm8_partition_id: Tensor | None,
    time_dim: int | None,
    eps_floor: float,
    ddof: int,
    exclude_current: bool,
    fallback_rms_on_degenerate: bool,
    check_finite: bool,
) -> tuple[Tensor, Tensor, tuple[int, ...], int]:
    """Validate inputs and transpose into canonical [M, T] contiguous tracks."""
    x = _assert_strict_fp32_tensor(x, "x")
    assert_strict_ieee_fp32_runtime(x.device)

    if x.ndim not in (2, 3):
        raise ValueError(f"x must be 2D [T, F] or 3D [B, T, F]/[T, N, F], got {tuple(x.shape)}")
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError(f"window must be positive int >= 1, got {window!r}")
    if scale_mode not in ("welford", "mad", "rms"):
        raise ValueError(f"scale_mode must be 'welford', 'mad', or 'rms', got {scale_mode!r}")
    if isinstance(ddof, bool) or not isinstance(ddof, int) or ddof not in (0, 1):
        raise ValueError(f"ddof must be 0 or 1, got {ddof!r}")
    if not isinstance(exclude_current, bool) or not isinstance(fallback_rms_on_degenerate, bool):
        raise TypeError("exclude_current and fallback_rms_on_degenerate must be strict bool")
    if not isinstance(check_finite, bool):
        raise TypeError("check_finite must be strict bool")
    eps_val = _assert_positive_finite_float(eps_floor, "eps_floor", allow_zero=False)
    finfo32 = torch.finfo(torch.float32)
    if eps_val < float(finfo32.tiny) or eps_val > float(finfo32.max):
        raise ValueError(
            "eps_floor must lie within normal positive IEEE FP32 range "
            f"[{finfo32.tiny:.3e}, {finfo32.max:.3e}], got {eps_floor!r}"
        )

    if time_dim is None:
        t_dim = 0 if x.ndim == 2 else 1
    else:
        if isinstance(time_dim, bool) or not isinstance(time_dim, int):
            raise TypeError(f"time_dim must be int or None, got {type(time_dim).__name__}")
        t_dim = time_dim if time_dim >= 0 else x.ndim + time_dim
        if t_dim < 0 or t_dim >= x.ndim:
            raise ValueError(f"time_dim={time_dim} out of range for {x.ndim}D tensor")

    dev = x.device
    _assert_same_device(
        [
            ("valid_mask", valid_mask),
            ("era_tag", era_tag),
            ("fm8_partition_id", fm8_partition_id),
        ],
        dev,
    )

    orig_shape = tuple(x.shape)
    eff_valid = torch.ones(orig_shape, dtype=torch.bool, device=dev)
    if valid_mask is not None:
        vm = _broadcast_mask_to_shape(valid_mask, orig_shape, "valid_mask", is_era=False)
        if vm is None:
            raise RuntimeError("Internal error: _broadcast_mask_to_shape returned None")
        eff_valid = eff_valid & vm
    if era_tag is not None:
        em = _broadcast_mask_to_shape(era_tag, orig_shape, "era_tag", is_era=True)
        if em is None:
            raise RuntimeError("Internal error: _broadcast_mask_to_shape returned None")
        eff_valid = eff_valid & em
    if fm8_partition_id is not None:
        fm8 = _assert_signed_int_tensor(fm8_partition_id, "fm8_partition_id")
        fm8_ok = fm8 > ERA_ABSENT
        if fm8_ok.shape == orig_shape:
            eff_valid = eff_valid & fm8_ok
        elif x.ndim == 3 and fm8_ok.ndim == 1:
            # Broadcast [B] or [N] along the non-time, non-feature entity axis
            entity_dim = 1 if t_dim == 0 else 0
            if fm8_ok.shape[0] != orig_shape[entity_dim]:
                raise ValueError(
                    f"fm8_partition_id shape {tuple(fm8_ok.shape)} does not match "
                    f"entity axis size {orig_shape[entity_dim]}"
                )
            v_shape = [1, 1, 1]
            v_shape[entity_dim] = orig_shape[entity_dim]
            eff_valid = eff_valid & fm8_ok.reshape(v_shape).expand(orig_shape)
        elif x.ndim == 3 and fm8_ok.ndim == 2 and fm8_ok.shape == orig_shape[:2]:
            eff_valid = eff_valid & fm8_ok.unsqueeze(2).expand(orig_shape)
        elif x.ndim == 2 and fm8_ok.ndim == 1 and fm8_ok.shape[0] == orig_shape[0]:
            eff_valid = eff_valid & fm8_ok.unsqueeze(1).expand(orig_shape)
        else:
            raise ValueError(
                f"fm8_partition_id shape {tuple(fm8.shape)} incompatible with x {orig_shape}"
            )

    if check_finite:
        bad = eff_valid & (~torch.isfinite(x))
        if bad.numel() > 0 and bool(bad.any().item()):
            raise ValueError("Non-finite (NaN/Inf) value in active cell of scale_only_causal_revin")

    # Move time_dim to last axis -> [..., T] -> flatten leading dims to [M, T]
    x_mt = x.movedim(t_dim, -1).contiguous()
    v_mt = eff_valid.movedim(t_dim, -1).contiguous()
    lead_shape = tuple(x_mt.shape[:-1])
    t_len = int(x_mt.shape[-1])
    m_tracks = 1
    for s in lead_shape:
        m_tracks *= int(s)
    return x_mt.reshape(m_tracks, t_len), v_mt.reshape(m_tracks, t_len), lead_shape, t_dim


class _ZeroSafeNonFiniteRevInGateFn(torch.autograd.Function):
    """Gate non-finite RevIN outputs without ``0.0 * NaN`` bleed on zero-cotangent steps."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x_mt: Tensor,
        norm_clean: Tensor,
        scale_clean: Tensor,
        v_mt: Tensor,
        x_is_bad: Tensor,
        win_bad: Tensor,
        scale_has_dep: Tensor,
        eps_floor: float,
        eff_win: int,
        exclude_current: bool,
    ) -> tuple[Tensor, Tensor]:
        with torch.no_grad():
            scale_f64 = torch.where(win_bad, float("nan"), scale_clean)
            x_orig64 = torch.where(v_mt, x_mt.to(torch.float64), 0.0)
            norm_f64 = torch.where(win_bad | x_is_bad, x_orig64 / scale_f64, norm_clean)
            x_norm = torch.where(v_mt, norm_f64.to(torch.float32), 0.0) + 0.0
            scale_out = torch.where(v_mt, scale_f64.to(torch.float32), float(eps_floor))
        ctx.save_for_backward(x_mt, scale_clean, v_mt, x_is_bad, win_bad, scale_has_dep)
        ctx.eff_win = int(eff_win)
        ctx.exclude_current = bool(exclude_current)
        return x_norm, scale_out

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_norm_mt: Tensor | None,
        grad_scale_mt: Tensor | None,
    ) -> tuple[Tensor | None, ...]:
        x_mt, scale_clean, v_mt, x_is_bad, win_bad, scale_has_dep = ctx.saved_tensors
        assert_strict_ieee_fp32_runtime(x_mt.device)
        zero64 = torch.zeros_like(scale_clean)
        gn = (
            torch.where(v_mt, grad_norm_mt.to(torch.float64), 0.0)
            if grad_norm_mt is not None
            else zero64
        )
        gs = (
            torch.where(v_mt, grad_scale_mt.to(torch.float64), 0.0)
            if grad_scale_mt is not None
            else zero64
        )
        has_gn = v_mt & (gn != 0.0)
        has_gs = v_mt & (gs != 0.0)
        has_g = has_gn | has_gs

        gn_clean = torch.where(has_gn & (~win_bad) & (~x_is_bad), gn, 0.0)
        bad_x_only = has_gn & x_is_bad & (~win_bad)
        x_orig64 = torch.where(bad_x_only, x_mt.to(torch.float64), 0.0)
        inv_sc = torch.where(bad_x_only, 1.0 / scale_clean, 0.0)
        gs_bad_x = torch.where(bad_x_only & scale_has_dep, -gn * (x_orig64 * inv_sc * inv_sc), 0.0)
        gs_clean = torch.where(has_gs & (~win_bad), gs, 0.0) + gs_bad_x

        grad_x_extra: Tensor | None = None
        if ctx.needs_input_grad[0]:
            direct_bad_x = has_gn & win_bad
            bad_scale_t = has_g & win_bad
            if x_mt.shape[1] > 0:
                poison_win_k = (
                    _twostack_reverse_window_sum_fp64(
                        bad_scale_t.t().to(torch.float64),
                        window=ctx.eff_win,
                        exclude_current=ctx.exclude_current,
                    ).t()
                    > 0.0
                )
            else:
                poison_win_k = torch.zeros_like(v_mt)
            poison_k = v_mt & (direct_bad_x | poison_win_k)
            direct_val = torch.where(bad_x_only, gn * inv_sc, 0.0)
            grad_x_extra = torch.where(poison_k, float("nan"), direct_val).to(x_mt.dtype)

        return (
            grad_x_extra,
            gn_clean if ctx.needs_input_grad[1] else None,
            gs_clean if ctx.needs_input_grad[2] else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _causal_revin_torch_fp64_chunk(
    x_mt: Tensor,
    v_mt: Tensor,
    *,
    window: int,
    scale_mode: ScaleMode,
    eps_floor: float,
    ddof: int,
    exclude_current: bool,
    fallback_rms_on_degenerate: bool,
) -> tuple[Tensor, Tensor]:
    """Single-chunk exact FP64 causal rolling Welford/MAD/RMS scale-only normalization."""
    m_tracks, t_len = x_mt.shape
    dev = x_mt.device
    eff_win = min(int(window), t_len)
    x_is_fin = torch.isfinite(x_mt)
    x_fin_mask = v_mt & x_is_fin
    x_is_bad = v_mt & (~x_is_fin)
    x64_fin = torch.where(x_fin_mask, x_mt.to(torch.float64), 0.0)
    # Build strictly causal left-padded windows [M, T, eff_win]
    pad_left = eff_win if exclude_current else (eff_win - 1)
    x_pad = torch.zeros((m_tracks, t_len + pad_left), dtype=torch.float64, device=dev)
    v_pad = torch.zeros((m_tracks, t_len + pad_left), dtype=torch.bool, device=dev)
    b_pad = torch.zeros((m_tracks, t_len + pad_left), dtype=torch.bool, device=dev)
    if exclude_current:
        if t_len > 1:
            x_pad[:, pad_left + 1 :] = x64_fin[:, :-1]
            v_pad[:, pad_left + 1 :] = v_mt[:, :-1]
            b_pad[:, pad_left + 1 :] = x_is_bad[:, :-1]
        x_win = x_pad[:, 1:].unfold(1, eff_win, 1)  # [M, T, eff_win]
        v_win = v_pad[:, 1:].unfold(1, eff_win, 1)  # [M, T, eff_win]
        b_win = b_pad[:, 1:].unfold(1, eff_win, 1)  # [M, T, eff_win]
    else:
        x_pad[:, pad_left:] = x64_fin
        v_pad[:, pad_left:] = v_mt
        b_pad[:, pad_left:] = x_is_bad
        x_win = x_pad.unfold(1, eff_win, 1)  # [M, T, eff_win]
        v_win = v_pad.unfold(1, eff_win, 1)  # [M, T, eff_win]
        b_win = b_pad.unfold(1, eff_win, 1)  # [M, T, eff_win]

    cnt = v_win.sum(dim=-1).to(torch.float64)  # [M, T]
    has_any = cnt > 0.0
    win_bad = b_win.any(dim=-1)

    if scale_mode == "rms":
        sum_sq = torch.where(v_win, x_win * x_win, 0.0).sum(dim=-1)
        s_raw = torch.where(has_any, _safe_sqrt_fp64(sum_sq / cnt.clamp(min=1.0)), 0.0)
    else:
        mean = torch.where(v_win, x_win, 0.0).sum(dim=-1) / cnt.clamp(min=1.0)
        diff = torch.where(v_win, x_win - mean.unsqueeze(-1), 0.0)
        m2 = (diff * diff).sum(dim=-1)
        rms_w = torch.where(
            has_any,
            _safe_sqrt_fp64(mean * mean + m2 / cnt.clamp(min=1.0)),
            0.0,
        )
        if scale_mode == "welford":
            has_var = cnt > float(ddof)
            denom = (cnt - float(ddof)).clamp(min=1.0)
            std_w = torch.where(has_var, _safe_sqrt_fp64(m2 / denom), 0.0)
            s_raw = torch.where(std_w > 0.0, std_w, rms_w) if fallback_rms_on_degenerate else std_w
        else:
            cnt_i = v_win.sum(dim=-1).to(torch.int64)  # [M, T]
            x_sort = torch.where(v_win, x_win, float("inf")).sort(dim=-1).values
            lo_idx = ((cnt_i - 1).clamp(min=0) // 2).unsqueeze(-1)
            hi_idx = (cnt_i // 2).clamp(max=eff_win - 1).unsqueeze(-1)
            med_lo = x_sort.gather(-1, lo_idx).squeeze(-1)
            med_hi = x_sort.gather(-1, hi_idx).squeeze(-1)
            med = torch.where(cnt_i > 0, 0.5 * (med_lo + med_hi), 0.0)

            abs_dev = torch.where(v_win, (x_win - med.unsqueeze(-1)).abs(), float("inf"))
            dev_sort = abs_dev.sort(dim=-1).values
            d_lo = dev_sort.gather(-1, lo_idx).squeeze(-1)
            d_hi = dev_sort.gather(-1, hi_idx).squeeze(-1)
            mad_w = torch.where(cnt_i > 0, MAD_NORMAL_SCALE_FP64 * 0.5 * (d_lo + d_hi), 0.0)
            if fallback_rms_on_degenerate:
                has_var = cnt > float(ddof)
                denom = (cnt - float(ddof)).clamp(min=1.0)
                std_w = torch.where(has_var, _safe_sqrt_fp64(m2 / denom), 0.0)
                s_raw = torch.where(mad_w > 0.0, mad_w, torch.where(std_w > 0.0, std_w, rms_w))
            else:
                s_raw = mad_w

    eps_t = torch.full_like(s_raw, float(eps_floor))
    scale_clean = torch.hypot(s_raw, eps_t)
    norm_clean = x64_fin / scale_clean
    scale_has_dep = s_raw.detach() > 0.0
    x_norm, scale_out = _ZeroSafeNonFiniteRevInGateFn.apply(
        x_mt,
        norm_clean,
        scale_clean,
        v_mt,
        x_is_bad,
        win_bad,
        scale_has_dep,
        float(eps_floor),
        eff_win,
        bool(exclude_current),
    )
    return x_norm, scale_out


def _causal_revin_torch_fp64(
    x_mt: Tensor,
    v_mt: Tensor,
    *,
    window: int,
    scale_mode: ScaleMode,
    eps_floor: float,
    ddof: int,
    exclude_current: bool,
    fallback_rms_on_degenerate: bool,
) -> tuple[Tensor, Tensor]:
    """Memory-bounded exact FP64 causal rolling Welford/MAD/RMS scale-only normalization."""
    m_tracks, t_len = x_mt.shape
    dev = x_mt.device
    if m_tracks == 0 or t_len == 0:
        empty = torch.zeros((m_tracks, t_len), dtype=torch.float32, device=dev)
        return empty, empty.clone()

    eff_win = min(int(window), t_len)
    bytes_per_track = max(1, t_len * eff_win * (32 if scale_mode == "mad" else 16))
    m_chunk = max(1, min(m_tracks, (128 * 1024 * 1024) // bytes_per_track))
    if m_chunk >= m_tracks:
        return _causal_revin_torch_fp64_chunk(
            x_mt,
            v_mt,
            window=eff_win,
            scale_mode=scale_mode,
            eps_floor=eps_floor,
            ddof=ddof,
            exclude_current=exclude_current,
            fallback_rms_on_degenerate=fallback_rms_on_degenerate,
        )
    norm_parts: list[Tensor] = []
    scale_parts: list[Tensor] = []
    for m0 in range(0, m_tracks, m_chunk):
        m1 = min(m_tracks, m0 + m_chunk)
        np_i, sp_i = _causal_revin_torch_fp64_chunk(
            x_mt[m0:m1],
            v_mt[m0:m1],
            window=eff_win,
            scale_mode=scale_mode,
            eps_floor=eps_floor,
            ddof=ddof,
            exclude_current=exclude_current,
            fallback_rms_on_degenerate=fallback_rms_on_degenerate,
        )
        norm_parts.append(np_i)
        scale_parts.append(sp_i)
    return torch.cat(norm_parts, dim=0), torch.cat(scale_parts, dim=0)


def _run_revin_twostack_triton(
    x_tm_all: Tensor,
    v_tm_all: Tensor,
    *,
    window: int,
    scale_mode: ScaleMode,
    eps_floor: float,
    ddof: int,
    exclude_current: bool,
    fallback_rms_on_degenerate: bool,
    save_bwd_stats: bool,
) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    """Run O(M*T) coalesced [T, M] Van Herk-Gil-Werman Triton Two-Stack Welford/RMS."""
    t_len, m_tracks = x_tm_all.shape
    dev = x_tm_all.device
    win_i = min(int(window), t_len)
    block_m = 64
    max_grid_x = 1 << 30
    ddof_bits = _f64_to_i64_bits(float(ddof))
    eps_bits = _f64_to_i64_bits(float(eps_floor))
    out_norm_tm = torch.empty((t_len, m_tracks), dtype=torch.float32, device=dev)
    out_scale_tm = torch.empty((t_len, m_tracks), dtype=torch.float32, device=dev)
    bwd_scale64_all = (
        torch.empty((t_len, m_tracks), dtype=torch.float64, device=dev) if save_bwd_stats else None
    )
    bwd_mean64_all = (
        torch.empty((t_len, m_tracks), dtype=torch.float64, device=dev) if save_bwd_stats else None
    )
    bwd_cnt64_all = (
        torch.empty((t_len, m_tracks), dtype=torch.float64, device=dev) if save_bwd_stats else None
    )
    bwd_branch_all = (
        torch.empty((t_len, m_tracks), dtype=torch.int8, device=dev) if save_bwd_stats else None
    )
    need_suffix = win_i < t_len
    bytes_per_m = t_len * (48 if need_suffix else 24)
    m_chunk = max(block_m, min(m_tracks, (192 * 1024 * 1024) // max(1, bytes_per_m)))
    n_tiles = (t_len + win_i - 1) // win_i
    for m0 in range(0, m_tracks, m_chunk):
        m1 = min(m_tracks, m0 + m_chunk)
        mc = m1 - m0
        chunked = m_chunk < m_tracks
        xc = x_tm_all[:, m0:m1].contiguous() if chunked else x_tm_all
        vc = v_tm_all[:, m0:m1].contiguous() if chunked else v_tm_all
        pre_cnt = torch.empty((t_len, mc), dtype=torch.float64, device=dev)
        pre_mean = torch.empty((t_len, mc), dtype=torch.float64, device=dev)
        pre_m2 = torch.empty((t_len, mc), dtype=torch.float64, device=dev)
        if need_suffix:
            suf_cnt = torch.empty((t_len, mc), dtype=torch.float64, device=dev)
            suf_mean = torch.empty((t_len, mc), dtype=torch.float64, device=dev)
            suf_m2 = torch.empty((t_len, mc), dtype=torch.float64, device=dev)
        else:
            suf_cnt = pre_cnt
            suf_mean = pre_mean
            suf_m2 = pre_m2
        grid_m = (mc + block_m - 1) // block_m
        presuf_total = grid_m * n_tiles
        _causal_revin_twostack_presuf_fp64_kernel[(min(presuf_total, max_grid_x),)](
            xc,
            vc,
            pre_cnt,
            pre_mean,
            pre_m2,
            suf_cnt,
            suf_mean,
            suf_m2,
            mc,
            t_len,
            win_i,
            grid_m,
            presuf_total,
            NEED_SUFFIX=need_suffix,
            BLOCK_M=block_m,
            num_warps=4,
            num_stages=2,
            enable_reflect_ftz=False,
        )
        onc = torch.empty((t_len, mc), dtype=torch.float32, device=dev) if chunked else out_norm_tm
        osc = torch.empty((t_len, mc), dtype=torch.float32, device=dev) if chunked else out_scale_tm
        if save_bwd_stats:
            bs64 = (
                torch.empty((t_len, mc), dtype=torch.float64, device=dev)
                if chunked
                else bwd_scale64_all
            )
            bm64 = (
                torch.empty((t_len, mc), dtype=torch.float64, device=dev)
                if chunked
                else bwd_mean64_all
            )
            bc64 = (
                torch.empty((t_len, mc), dtype=torch.float64, device=dev)
                if chunked
                else bwd_cnt64_all
            )
            bbr = (
                torch.empty((t_len, mc), dtype=torch.int8, device=dev)
                if chunked
                else bwd_branch_all
            )
        else:
            bs64 = pre_cnt
            bm64 = pre_mean
            bc64 = pre_m2
            bbr = vc
        merge_total = grid_m * t_len
        _causal_revin_twostack_merge_fp64_kernel[(min(merge_total, max_grid_x),)](
            xc,
            vc,
            pre_cnt,
            pre_mean,
            pre_m2,
            suf_cnt,
            suf_mean,
            suf_m2,
            onc,
            osc,
            bs64,
            bm64,
            bc64,
            bbr,
            mc,
            t_len,
            win_i,
            grid_m,
            merge_total,
            ddof_bits,
            eps_bits,
            MODE_IS_RMS=(scale_mode == "rms"),
            EXCLUDE_CURRENT=exclude_current,
            FALLBACK_RMS=fallback_rms_on_degenerate,
            SAVE_BWD_STATS=save_bwd_stats,
            BLOCK_M=block_m,
            num_warps=4,
            num_stages=2,
            enable_reflect_ftz=False,
        )
        if chunked:
            out_norm_tm[:, m0:m1] = onc
            out_scale_tm[:, m0:m1] = osc
            if (
                save_bwd_stats
                and bwd_scale64_all is not None
                and bwd_mean64_all is not None
                and bwd_cnt64_all is not None
                and bwd_branch_all is not None
            ):
                bwd_scale64_all[:, m0:m1] = bs64
                bwd_mean64_all[:, m0:m1] = bm64
                bwd_cnt64_all[:, m0:m1] = bc64
                bwd_branch_all[:, m0:m1] = bbr
    return out_norm_tm, out_scale_tm, bwd_scale64_all, bwd_mean64_all, bwd_cnt64_all, bwd_branch_all


def _twostack_reverse_window_sum_fp64(
    arr_tm: Tensor, *, window: int, exclude_current: bool
) -> Tensor:
    """Exact subtraction-free O(M*T) Van Herk-Gil-Werman forward window sum along dim=0.

    For each index ``k in [0, T-1]``, computes ``sum_{t in T_k} arr_tm[t]`` where
    ``T_k = [k + 1, min(T - 1, k + W)]`` if ``exclude_current`` else ``[k, min(T - 1, k + W - 1)]``
    using only non-overlapping suffix + prefix additions (zero cross-tile cancellation and strict
    NaN isolation inside the affected window).
    """
    t_len, m_tracks = arr_tm.shape
    dev = arr_tm.device
    eff_w = min(int(window), t_len)
    n_tiles = (t_len + eff_w - 1) // eff_w
    pad_t = n_tiles * eff_w - t_len
    if pad_t > 0:
        padded = torch.cat(
            [arr_tm, torch.zeros((pad_t, m_tracks), dtype=torch.float64, device=dev)], dim=0
        )
    else:
        padded = arr_tm
    tiled = padded.reshape(n_tiles, eff_w, m_tracks)
    pre = tiled.cumsum(dim=1).reshape(n_tiles * eff_w, m_tracks)
    suf = tiled.flip(1).cumsum(dim=1).flip(1).reshape(n_tiles * eff_w, m_tracks)

    k_idx = torch.arange(t_len, dtype=torch.int64, device=dev)
    if exclude_current:
        l_idx = (k_idx + 1).clamp(max=t_len - 1)
        r_idx = (k_idx + eff_w).clamp(max=t_len - 1)
        has_win = k_idx < (t_len - 1)
    else:
        l_idx = k_idx
        r_idx = (k_idx + eff_w - 1).clamp(max=t_len - 1)
        has_win = None
    same_blk = (l_idx // eff_w) == (r_idx // eff_w)
    # When same_blk is True, either l_idx % eff_w == 0 (full tile) or r_idx == t_len - 1
    # (tail tile whose indices >= t_len are zero-padded), so suf[l_idx] is always exact!
    s_l = suf.index_select(0, l_idx)
    p_r = pre.index_select(0, r_idx)
    res = torch.where(same_blk.unsqueeze(-1), s_l, s_l + p_r)
    if has_win is not None:
        res = torch.where(has_win.unsqueeze(-1), res, 0.0)
    return res


class _CausalRevInTwoStackFn(torch.autograd.Function):
    """Exact O(M*T)-memory differentiable Triton Two-Stack Welford/RMS RevIN (V15 #1934)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x_mt: Tensor,
        v_mt: Tensor,
        window: int,
        scale_mode: ScaleMode,
        eps_floor: float,
        ddof: int,
        exclude_current: bool,
        fallback_rms_on_degenerate: bool,
    ) -> tuple[Tensor, Tensor]:
        x_tm = x_mt.detach().t().contiguous()
        v_tm = v_mt.to(torch.uint8).t().contiguous()
        on_tm, os_tm, bs64, bm64, bc64, bbr = _run_revin_twostack_triton(
            x_tm,
            v_tm,
            window=window,
            scale_mode=scale_mode,
            eps_floor=eps_floor,
            ddof=ddof,
            exclude_current=exclude_current,
            fallback_rms_on_degenerate=fallback_rms_on_degenerate,
            save_bwd_stats=True,
        )
        if bs64 is None or bm64 is None or bc64 is None or bbr is None:
            raise RuntimeError("Internal error: missing saved backward stats in RevIN Two-Stack")
        ctx.save_for_backward(x_tm, v_tm, bs64, bm64, bc64, bbr)
        ctx.window = int(window)
        ctx.ddof = float(ddof)
        ctx.exclude_current = bool(exclude_current)
        return on_tm.t(), os_tm.t()

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_norm_mt: Tensor | None,
        grad_scale_mt: Tensor | None,
    ) -> tuple[Tensor | None, None, None, None, None, None, None, None]:
        x_tm, v_tm, scale64_tm, mean64_tm, cnt64_tm, branch_tm = ctx.saved_tensors
        assert_strict_ieee_fp32_runtime(x_tm.device)
        t_len, m_tracks = x_tm.shape
        dev = x_tm.device
        if grad_norm_mt is None and grad_scale_mt is None:
            return None, None, None, None, None, None, None, None
        if grad_norm_mt is not None and grad_norm_mt.dtype != torch.float32:
            raise TypeError(
                f"V15 #1934 precision violation: grad_norm must be FP32, got {grad_norm_mt.dtype}"
            )
        if grad_scale_mt is not None and grad_scale_mt.dtype != torch.float32:
            raise TypeError(
                f"V15 #1934 precision violation: grad_scale must be FP32, got {grad_scale_mt.dtype}"
            )
        v_bool = v_tm != 0
        x64 = torch.where(v_bool, x_tm.to(torch.float64), 0.0)
        gy = (
            torch.where(v_bool, grad_norm_mt.t().to(torch.float64), 0.0)
            if grad_norm_mt is not None
            else torch.zeros((t_len, m_tracks), dtype=torch.float64, device=dev)
        )
        gs = (
            torch.where(v_bool, grad_scale_mt.t().to(torch.float64), 0.0)
            if grad_scale_mt is not None
            else torch.zeros((t_len, m_tracks), dtype=torch.float64, device=dev)
        )
        has_gy = v_bool & (gy != 0.0)
        has_gs = v_bool & (gs != 0.0)
        has_g = has_gy | has_gs
        inv_sc = torch.where(has_g, 1.0 / scale64_tm, 0.0)
        gx_direct = torch.where(has_gy, gy * inv_sc, 0.0)
        g_scale = torch.where(has_gs, gs, 0.0) - torch.where(
            has_gy, gy * (x64 * inv_sc * inv_sc), 0.0
        )
        # d(hypot(s, eps))/d(s^2) = 1 / (2 * scale) for s > 0; * (2/denom) -> 1 / (scale * denom)
        is_std = has_g & (branch_tm == 1)
        is_rms = has_g & (branch_tm == 2)
        is_bad = has_g & (branch_tm == 3)
        denom_std = (cnt64_tm - ctx.ddof).clamp(min=1.0)
        denom_rms = cnt64_tm.clamp(min=1.0)
        a_std = torch.where(is_std, g_scale * inv_sc / denom_std, 0.0)
        a_rms = torch.where(is_rms, g_scale * inv_sc / denom_rms, 0.0)
        a_tm = torch.where(is_bad, float("nan"), a_std + a_rms)
        b_tm = torch.where(is_bad, float("nan"), torch.where(is_std, a_std * mean64_tm, 0.0))

        sum_a = _twostack_reverse_window_sum_fp64(
            a_tm, window=ctx.window, exclude_current=ctx.exclude_current
        )
        sum_b = _twostack_reverse_window_sum_fp64(
            b_tm, window=ctx.window, exclude_current=ctx.exclude_current
        )
        x_sum_a = torch.where(sum_a != 0.0, x64 * sum_a, 0.0)
        gx64 = torch.where(v_bool, gx_direct + x_sum_a - sum_b, 0.0)
        gx32 = gx64.to(torch.float32).t().contiguous()
        return gx32, None, None, None, None, None, None, None


def scale_only_causal_revin_fp32(
    x: Tensor,
    *,
    window: int = 20,
    scale_mode: ScaleMode = "welford",
    valid_mask: Tensor | None = None,
    era_tag: Tensor | None = None,
    fm8_partition_id: Tensor | None = None,
    time_dim: int | None = None,
    eps_floor: float = 1e-6,
    ddof: int = 1,
    exclude_current: bool = False,
    fallback_rms_on_degenerate: bool = True,
    return_scale: bool = False,
    backend: BackendMode = "auto",
    check_finite: bool = True,
) -> Tensor | tuple[Tensor, Tensor]:
    """Scale-Only Causal RevIN in pure IEEE FP32 (internal FP64 Welford/MAD/RMS, ZERO ``+mu_w``).

    Divides each active value strictly by its causal rolling robust scale ``s_t`` without mean
    subtraction or mean re-addition (``+mu_w`` explicitly banned per #2242 live IC crash proof).
    Invalid / ``ERA_ABSENT (-1)`` entries stay literal ``0.0`` and never enter rolling windows.
    """
    x_mt, v_mt, lead_shape, t_dim = _prepare_revin_inputs(
        x,
        window=window,
        scale_mode=scale_mode,
        valid_mask=valid_mask,
        era_tag=era_tag,
        fm8_partition_id=fm8_partition_id,
        time_dim=time_dim,
        eps_floor=eps_floor,
        ddof=ddof,
        exclude_current=exclude_current,
        fallback_rms_on_degenerate=fallback_rms_on_degenerate,
        check_finite=check_finite,
    )
    dev = x.device
    eff_backend = _resolve_backend(backend, dev)
    m_tracks, t_len = x_mt.shape

    needs_grad = torch.is_grad_enabled() and x.requires_grad

    if m_tracks == 0 or t_len == 0:
        if needs_grad:
            out_norm = _attach_strict_ieee_backward_guard(x * 0.0, strict_fp32=True)
            out_scale = _attach_strict_ieee_backward_guard(
                x * 0.0 + float(eps_floor), strict_fp32=True
            )
        else:
            out_norm = torch.zeros_like(x, dtype=torch.float32)
            out_scale = torch.full_like(x, float(eps_floor), dtype=torch.float32)
        return (out_norm, out_scale) if return_scale else out_norm

    if eff_backend == "cuda" and _HAS_TRITON and scale_mode in ("welford", "rms"):
        if needs_grad:
            out_pair = _CausalRevInTwoStackFn.apply(
                x_mt,
                v_mt,
                int(window),
                scale_mode,
                float(eps_floor),
                int(ddof),
                bool(exclude_current),
                bool(fallback_rms_on_degenerate),
            )
            if not (
                isinstance(out_pair, tuple)
                and len(out_pair) == 2
                and isinstance(out_pair[0], Tensor)
                and isinstance(out_pair[1], Tensor)
            ):
                raise RuntimeError("Internal error: _CausalRevInTwoStackFn returned invalid tuple")
            out_norm_mt, out_scale_mt = out_pair
        else:
            with torch.no_grad():
                x_tm_all = x_mt.t().contiguous()
                v_tm_all = v_mt.to(torch.uint8).t().contiguous()
                out_norm_tm, out_scale_tm, _, _, _, _ = _run_revin_twostack_triton(
                    x_tm_all,
                    v_tm_all,
                    window=int(window),
                    scale_mode=scale_mode,
                    eps_floor=float(eps_floor),
                    ddof=int(ddof),
                    exclude_current=bool(exclude_current),
                    fallback_rms_on_degenerate=bool(fallback_rms_on_degenerate),
                    save_bwd_stats=False,
                )
                out_norm_mt = out_norm_tm.t()
                out_scale_mt = out_scale_tm.t()
    elif eff_backend == "cpu" and dev.type != "cpu":
        with torch.set_grad_enabled(needs_grad):
            out_norm_mt, out_scale_mt = _causal_revin_torch_fp64(
                x_mt.cpu(),
                v_mt.cpu(),
                window=window,
                scale_mode=scale_mode,
                eps_floor=float(eps_floor),
                ddof=ddof,
                exclude_current=exclude_current,
                fallback_rms_on_degenerate=fallback_rms_on_degenerate,
            )
            out_norm_mt = out_norm_mt.to(dev)
            out_scale_mt = out_scale_mt.to(dev)
    else:
        with torch.set_grad_enabled(needs_grad):
            out_norm_mt, out_scale_mt = _causal_revin_torch_fp64(
                x_mt,
                v_mt,
                window=window,
                scale_mode=scale_mode,
                eps_floor=float(eps_floor),
                ddof=ddof,
                exclude_current=exclude_current,
                fallback_rms_on_degenerate=fallback_rms_on_degenerate,
            )

    if check_finite:
        all_fin = torch.stack(
            [torch.isfinite(out_norm_mt).all(), torch.isfinite(out_scale_mt).all()]
        ).all()
        if not bool(all_fin.item()):
            raise ValueError(
                "scale_only_causal_revin_fp32 overflowed IEEE FP32 finite range "
                "(increase eps_floor or rescale inputs)"
            )

    out_norm = out_norm_mt.reshape(*lead_shape, t_len).movedim(-1, t_dim).contiguous()
    out_scale = out_scale_mt.reshape(*lead_shape, t_len).movedim(-1, t_dim).contiguous()
    out_norm = _attach_strict_ieee_backward_guard(out_norm, strict_fp32=True)
    out_scale = _attach_strict_ieee_backward_guard(out_scale, strict_fp32=True)
    return (out_norm, out_scale) if return_scale else out_norm


def scale_only_revin_denorm_fp32(
    y_norm: Tensor,
    scale: Tensor,
    *,
    valid_mask: Tensor | None = None,
    era_tag: Tensor | None = None,
    backend: BackendMode = "auto",
    check_finite: bool = True,
) -> Tensor:
    """Scale-only RevIN denormalization ``y = y_norm * scale`` (ZERO ``+mu_w`` re-addition!)."""
    y_norm = _assert_strict_fp32_tensor(y_norm, "y_norm")
    scale = _assert_strict_fp32_tensor(scale, "scale")
    assert_strict_ieee_fp32_runtime(y_norm.device)
    if not isinstance(check_finite, bool):
        raise TypeError("check_finite must be strict bool")
    dev = y_norm.device
    _assert_same_device([("scale", scale), ("valid_mask", valid_mask), ("era_tag", era_tag)], dev)
    if scale.shape != y_norm.shape:
        raise ValueError(
            f"scale shape {tuple(scale.shape)} must match y_norm shape {tuple(y_norm.shape)}"
        )
    eff_backend = _resolve_backend(backend, dev)

    eff_valid = torch.ones(y_norm.shape, dtype=torch.bool, device=dev)
    if valid_mask is not None:
        vm = _broadcast_mask_to_shape(valid_mask, tuple(y_norm.shape), "valid_mask", is_era=False)
        if vm is None:
            raise RuntimeError("Internal error: _broadcast_mask_to_shape returned None")
        eff_valid = eff_valid & vm
    if era_tag is not None:
        em = _broadcast_mask_to_shape(era_tag, tuple(y_norm.shape), "era_tag", is_era=True)
        if em is None:
            raise RuntimeError("Internal error: _broadcast_mask_to_shape returned None")
        eff_valid = eff_valid & em

    if check_finite:
        bad_y = eff_valid & (~torch.isfinite(y_norm))
        bad_s = eff_valid & ((~torch.isfinite(scale)) | (scale <= 0.0))
        if (bad_y.numel() > 0 and bool(bad_y.any().item())) or (
            bad_s.numel() > 0 and bool(bad_s.any().item())
        ):
            raise ValueError(
                "scale_only_revin_denorm_fp32 requires finite y_norm and finite positive scale"
            )

    if eff_backend == "cpu" and dev.type != "cpu":
        v_c = eff_valid.cpu()
        y64 = torch.where(v_c, y_norm.cpu().to(torch.float64), 0.0)
        s64 = torch.where(v_c, scale.cpu().to(torch.float64), 0.0)
        out = (torch.where(v_c, (y64 * s64).to(torch.float32), 0.0) + 0.0).to(dev)
    else:
        y64 = torch.where(eff_valid, y_norm.to(torch.float64), 0.0)
        s64 = torch.where(eff_valid, scale.to(torch.float64), 0.0)
        out = torch.where(eff_valid, (y64 * s64).to(torch.float32), 0.0) + 0.0
    if check_finite and out.numel() > 0 and not bool(torch.isfinite(out).all().item()):
        raise ValueError("scale_only_revin_denorm_fp32 overflowed IEEE FP32 finite range")
    return _attach_strict_ieee_backward_guard(out, strict_fp32=True)


def scale_only_causal_revin_fp64_reference(
    x: Tensor,
    *,
    window: int = 20,
    scale_mode: ScaleMode = "welford",
    valid_mask: Tensor | None = None,
    era_tag: Tensor | None = None,
    fm8_partition_id: Tensor | None = None,
    time_dim: int | None = None,
    eps_floor: float = 1e-6,
    ddof: int = 1,
    exclude_current: bool = False,
    fallback_rms_on_degenerate: bool = True,
    return_scale: bool = False,
    check_finite: bool = True,
) -> Tensor | tuple[Tensor, Tensor]:
    """Independent scalar-loop FP64 reference oracle for ``scale_only_causal_revin_fp32``."""
    x_mt, v_mt, lead_shape, t_dim = _prepare_revin_inputs(
        x,
        window=window,
        scale_mode=scale_mode,
        valid_mask=valid_mask,
        era_tag=era_tag,
        fm8_partition_id=fm8_partition_id,
        time_dim=time_dim,
        eps_floor=eps_floor,
        ddof=ddof,
        exclude_current=exclude_current,
        fallback_rms_on_degenerate=fallback_rms_on_degenerate,
        check_finite=check_finite,
    )
    x_np = x_mt.detach().cpu().to(torch.float64).numpy()
    v_np = v_mt.detach().cpu().numpy()
    m_tracks, t_len = x_np.shape
    out_norm = np.zeros((m_tracks, t_len), dtype=np.float64)
    out_scale = np.full((m_tracks, t_len), float(eps_floor), dtype=np.float64)

    for m in range(m_tracks):
        for t in range(t_len):
            if not v_np[m, t]:
                continue
            w_end = t if exclude_current else (t + 1)
            w_start = max(0, w_end - window)
            vals = [float(x_np[m, k]) for k in range(w_start, w_end) if v_np[m, k]]
            cnt = len(vals)
            if any(not math.isfinite(val) for val in vals):
                out_scale[m, t] = float("nan")
                out_norm[m, t] = float("nan")
                continue
            mean = 0.0
            m2 = 0.0
            for idx, val in enumerate(vals, start=1):
                delta = val - mean
                mean += delta / float(idx)
                m2 += delta * (val - mean)
            rms_w = math.sqrt(max(mean * mean + m2 / float(cnt), 0.0)) if cnt > 0 else 0.0
            std_w = math.sqrt(max(m2 / float(cnt - ddof), 0.0)) if cnt > ddof else 0.0
            if scale_mode == "rms":
                s_raw = rms_w
            elif scale_mode == "welford":
                s_raw = std_w if (std_w > 0.0 or not fallback_rms_on_degenerate) else rms_w
            else:
                if cnt > 0:
                    arr = np.asarray(vals, dtype=np.float64)
                    med = float(np.median(arr))
                    mad_w = MAD_NORMAL_SCALE_FP64 * float(np.median(np.abs(arr - med)))
                else:
                    mad_w = 0.0
                if mad_w > 0.0 or not fallback_rms_on_degenerate:
                    s_raw = mad_w
                else:
                    s_raw = std_w if std_w > 0.0 else rms_w
            sc = math.hypot(s_raw, float(eps_floor))
            out_scale[m, t] = sc
            out_norm[m, t] = float(x_np[m, t]) / sc

    if check_finite and out_norm.size > 0:
        flt_max = float(torch.finfo(torch.float32).max)
        if (
            not bool(np.all(np.isfinite(out_norm)))
            or not bool(np.all(np.isfinite(out_scale)))
            or bool(np.any(np.abs(out_norm) > flt_max))
            or bool(np.any(out_scale > flt_max))
        ):
            raise ValueError(
                "scale_only_causal_revin_fp64_reference exceeded IEEE FP32 finite range "
                "(increase eps_floor or rescale inputs)"
            )

    norm_t = torch.from_numpy(out_norm).reshape(*lead_shape, t_len).movedim(-1, t_dim).contiguous()
    scale_t = (
        torch.from_numpy(out_scale).reshape(*lead_shape, t_len).movedim(-1, t_dim).contiguous()
    )
    return (norm_t, scale_t) if return_scale else norm_t


# ---------------------------------------------------------------------------
# 2. Devolatilized Ledoit-Wolf (2022) QIS Covariance Estimator (CE-DENOISE-6)
# ---------------------------------------------------------------------------


def _pava_nondecreasing_fp64(vals: np.ndarray) -> np.ndarray:
    """Exact O(p) Pool-Adjacent-Violators non-decreasing isotonic regression in FP64."""
    arr = np.asarray(vals, dtype=np.float64)
    n = arr.size
    if n <= 1:
        return arr.copy()
    sums = np.empty(n, dtype=np.float64)
    cnts = np.empty(n, dtype=np.int64)
    top = 0
    for idx in range(n):
        sums[top] = float(arr[idx])
        cnts[top] = 1
        top += 1
        while top >= 2 and (sums[top - 2] * cnts[top - 1]) > (sums[top - 1] * cnts[top - 2]):
            sums[top - 2] += sums[top - 1]
            cnts[top - 2] += cnts[top - 1]
            top -= 1
    out = np.empty(n, dtype=np.float64)
    pos = 0
    for b in range(top):
        c = int(cnts[b])
        out[pos : pos + c] = sums[b] / float(c)
        pos += c
    return out


def _project_eigenvalues_simplex_floor_fp64(
    eigvals: np.ndarray,
    eig_floor: float,
    target_trace: float,
) -> np.ndarray:
    """Exact O(p log p) Euclidean projection onto ``{d_i >= eig_floor, sum d_i == tr}``."""
    lam = np.asarray(eigvals, dtype=np.float64)
    k = lam.size
    if k == 0:
        return np.empty(0, dtype=np.float64)
    if not math.isfinite(target_trace) or target_trace <= float(k) * eig_floor:
        return np.full(k, eig_floor, dtype=np.float64)
    order = np.argsort(lam)[::-1]
    u = lam[order] - eig_floor
    target = target_trace - float(k) * eig_floor
    cssv = np.cumsum(u)
    idx = np.arange(1, k + 1, dtype=np.float64)
    cond = u - (cssv - target) / idx > 0.0
    hit = np.flatnonzero(cond)
    if hit.size == 0:
        return np.full(k, target_trace / float(k), dtype=np.float64)
    rho = int(hit[-1])
    tau = (cssv[rho] - target) / float(rho + 1)
    proj_sorted = np.maximum(u - tau, 0.0) + eig_floor
    out = np.empty_like(lam)
    out[order] = proj_sorted
    return out


def _qis_shrink_eigenvalues_tensor_fp64(
    lam_sorted: Tensor,
    n_eff: int,
    *,
    eig_floor: float,
    use_triton: bool,
) -> Tensor:
    """Exact Ledoit-Wolf (2022) QIS spectral shrinkage on ascending eigenvalues ``lam_sorted``."""
    p = int(lam_sorted.numel())
    dev = lam_sorted.device
    if p == 0:
        return torch.empty(0, dtype=torch.float64, device=dev)
    lam = lam_sorted.clamp(min=0.0)
    tr_sample = float(lam.sum().item())
    if n_eff < 1 or not math.isfinite(tr_sample) or tr_sample <= float(p) * eig_floor:
        return torch.full((p,), eig_floor, dtype=torch.float64, device=dev)

    c_ratio = float(p) / float(n_eff)
    c_sq = c_ratio * c_ratio
    h = max((min(c_sq, 1.0 / max(c_sq, 1e-12)) ** 0.35) / (float(p) ** 0.35), 1e-4)

    n_pos = min(n_eff, p)
    lam_pos = lam[p - n_pos :].clamp(min=eig_floor)

    if use_triton and _HAS_TRITON and dev.type == "cuda":
        delta_pos = torch.empty(n_pos, dtype=torch.float64, device=dev)
        block_i = 16
        block_j = 64
        grid = ((n_pos + block_i - 1) // block_i,)
        _qis_hilbert_shrink_fp64_kernel[grid](
            lam_pos.contiguous(),
            delta_pos,
            n_pos,
            _f64_to_i64_bits(c_ratio),
            _f64_to_i64_bits(h),
            P_LE_N=(p <= n_eff),
            BLOCK_I=block_i,
            BLOCK_J=block_j,
            num_warps=4,
            num_stages=2,
            enable_reflect_ftz=False,
        )
    else:
        # Scale-free pairwise ratios alpha_i = min(l_i, l_j) / l_i, alpha_j = min(l_i, l_j) / l_j
        # eliminate 1/eig_floor^2 overflow & underflow for arbitrarily tiny eig_floor > 0.
        lam_i = lam_pos.unsqueeze(1)
        lam_j = lam_pos.unsqueeze(0)
        lam_min = torch.minimum(lam_i, lam_j)
        alpha_i = lam_min / lam_i
        alpha_j = lam_min / lam_j
        diff = alpha_j - alpha_i
        h_alpha = h * alpha_j
        denom = (diff * diff + h_alpha * h_alpha).clamp(min=1e-300)
        theta = (alpha_j * diff / denom).mean(dim=1)
        h_theta = (alpha_j * h_alpha / denom).mean(dim=1)
        if p <= n_eff:
            real_part = (1.0 - c_ratio) + c_ratio * theta
            imag_part = c_ratio * h_theta
            factor = real_part * real_part + imag_part * imag_part
        else:
            factor = theta * theta + h_theta * h_theta
        delta_pos = lam_pos / factor.clamp(min=1e-30)

    if p <= n_eff:
        delta_raw_np = delta_pos.detach().cpu().numpy()
    else:
        min_lp = float(lam_pos.min().item())
        mean_ratio = float((min_lp / lam_pos).mean().item())
        delta_null = min_lp / max((c_ratio - 1.0) * mean_ratio, 1e-30)
        delta_raw_np = np.concatenate(
            [
                np.full(p - n_pos, delta_null, dtype=np.float64),
                delta_pos.detach().cpu().numpy(),
            ]
        )

    delta_iso = _pava_nondecreasing_fp64(delta_raw_np)
    if not bool(np.all(np.isfinite(delta_iso))):
        delta_iso = lam.detach().cpu().numpy()
    delta_proj = _project_eigenvalues_simplex_floor_fp64(delta_iso, eig_floor, tr_sample)
    return torch.from_numpy(delta_proj).to(device=dev, dtype=torch.float64)


def _qis_single_partition_fp64(
    x_part: Tensor,
    v_part: Tensor,
    asset_vol_part: Tensor | None,
    *,
    row_devolatilize: bool,
    preserve_unit_corr_diag: bool,
    eig_floor: float,
    demean: bool,
    use_triton: bool,
) -> Tensor:
    """Scale-invariant devolatilized Ledoit-Wolf (2022) QIS on a single FM-8 partition [T, P]."""
    t_len, p = x_part.shape
    dev = x_part.device
    if p == 0:
        return torch.zeros((0, 0), dtype=torch.float64, device=dev)

    x64 = torch.where(v_part, x_part.to(torch.float64), 0.0)
    col_cnt = v_part.sum(dim=0)  # [P]
    active_cols = col_cnt > 0
    if not bool(active_cols.any().item()):
        return torch.zeros((p, p), dtype=torch.float64, device=dev)

    # Scale-safe per-asset mean & std via max-abs pre-normalization (exact across 1e-30 .. 1e30!)
    abs_x = torch.where(v_part, x64.abs(), 0.0)
    max_abs = abs_x.max(dim=0).values  # [P]
    nonzero_col = active_cols & (max_abs > 0.0)
    safe_scale = torch.where(nonzero_col, max_abs, 1.0)
    u = torch.where(v_part, x64 / safe_scale.unsqueeze(0), 0.0)  # strictly in [-1, 1]

    cnt_f = col_cnt.to(torch.float64)
    if demean:
        u_mean = u.sum(dim=0) / cnt_f.clamp(min=1.0)
        u_c = torch.where(v_part, u - u_mean.unsqueeze(0), 0.0)
        dof_col = (cnt_f - 1.0).clamp(min=1.0)
    else:
        u_c = u
        dof_col = cnt_f.clamp(min=1.0)

    var_u = (u_c * u_c).sum(dim=0) / dof_col
    std_u = torch.sqrt(var_u.clamp(min=0.0))
    sigma_est = safe_scale * std_u  # exact scale-safe per-asset std in FP64

    if asset_vol_part is not None:
        sigma_out = torch.where(active_cols, asset_vol_part.to(torch.float64), 0.0)
    else:
        sigma_out = torch.where(active_cols, sigma_est, 0.0)

    # Identify assets with non-degenerate empirical variance for correlation shrinkage
    row_has_obs = v_part.any(dim=1)
    n_active_rows = int(row_has_obs.sum().item())
    n_eff = (n_active_rows - 1) if demean else n_active_rows

    corr_cols = active_cols & (std_u > 0.0)
    n_corr = int(corr_cols.sum().item())

    # Assemble unit-diagonal correlation matrix over active cols (defaulting degenerate cols to I)
    if n_corr <= 1 or n_eff < 2:
        r_mat = torch.eye(p, dtype=torch.float64, device=dev)
        cov = (sigma_out.unsqueeze(1) * r_mat) * sigma_out.unsqueeze(0)
        cov = 0.5 * (cov + cov.T)
        act_mask2d = active_cols.unsqueeze(1) & active_cols.unsqueeze(0)
        return torch.where(act_mask2d, cov, 0.0) + 0.0

    corr_idx = torch.nonzero(corr_cols, as_tuple=False).squeeze(-1)
    row_idx = torch.nonzero(row_has_obs, as_tuple=False).squeeze(-1)

    # Standardized scale-invariant matrix Z = u_c / std_u (c cancels algebraically!)
    z_sub = u_c.index_select(0, row_idx).index_select(1, corr_idx) / std_u.index_select(
        0, corr_idx
    ).unsqueeze(0)
    v_sub = v_part.index_select(0, row_idx).index_select(1, corr_idx)
    z_sub = torch.where(v_sub, z_sub, 0.0)

    if row_devolatilize:
        # Cross-sectional row-RMS elliptical devolatilization (tames Student-t / GARCH shocks!)
        row_cnt = v_sub.sum(dim=1, keepdim=True).to(torch.float64).clamp(min=1.0)
        row_rms = torch.sqrt((z_sub * z_sub).sum(dim=1, keepdim=True) / row_cnt)
        z_devol = torch.where(row_rms > 0.0, z_sub / torch.where(row_rms > 0.0, row_rms, 1.0), 0.0)
        gram = (z_devol.T @ z_devol) / float(n_eff)
        diag_g = torch.diagonal(gram).clamp(min=0.0)
        d_sqrt = torch.sqrt(diag_g)
        ok_d = d_sqrt > 0.0
        inv_d = torch.where(ok_d, 1.0 / torch.where(ok_d, d_sqrt, 1.0), 0.0)
        corr = gram * (inv_d.unsqueeze(1) * inv_d.unsqueeze(0))
        corr.fill_diagonal_(1.0)
    else:
        gram = (z_sub.T @ z_sub) / float(n_eff)
        diag_g = torch.diagonal(gram).clamp(min=0.0)
        d_sqrt = torch.sqrt(diag_g)
        ok_d = d_sqrt > 0.0
        inv_d = torch.where(ok_d, 1.0 / torch.where(ok_d, d_sqrt, 1.0), 0.0)
        corr = gram * (inv_d.unsqueeze(1) * inv_d.unsqueeze(0))
        corr.fill_diagonal_(1.0)

    corr = 0.5 * (corr + corr.T)
    eigvals, eigvecs = torch.linalg.eigh(corr)
    delta_proj = _qis_shrink_eigenvalues_tensor_fp64(
        eigvals, n_eff, eig_floor=eig_floor, use_triton=use_triton
    )
    c_qis = (eigvecs * delta_proj.unsqueeze(0)) @ eigvecs.T
    c_qis = 0.5 * (c_qis + c_qis.T)

    if preserve_unit_corr_diag:
        # Congruence D^{-1/2} C_qis D^{-1/2}: preserves strict SPD (Sylvester's law) & exact trace!
        d_q = torch.sqrt(torch.diagonal(c_qis).clamp(min=eig_floor))
        r_qis = c_qis / (d_q.unsqueeze(1) * d_q.unsqueeze(0))
        r_qis = 0.5 * (r_qis + r_qis.T)
        r_qis.fill_diagonal_(1.0)
    else:
        r_qis = c_qis

    # Place back into full [P, P] partition matrix (degenerate zero-var cols stay diagonal)
    if n_corr == p:
        r_full = r_qis
    else:
        r_full = torch.eye(p, dtype=torch.float64, device=dev)
        r_full[corr_idx.unsqueeze(1), corr_idx.unsqueeze(0)] = r_qis

    cov = (sigma_out.unsqueeze(1) * r_full) * sigma_out.unsqueeze(0)
    cov = 0.5 * (cov + cov.T)
    act_mask2d = active_cols.unsqueeze(1) & active_cols.unsqueeze(0)
    return torch.where(act_mask2d, cov, 0.0) + 0.0


def _prepare_qis_inputs(
    returns: Tensor,
    *,
    fm8_partition_id: Tensor | None,
    asset_vol: Tensor | None,
    valid_mask: Tensor | None,
    era_tag: Tensor | None,
    end_idx: int | None,
    window: int | None,
    exclude_current: bool,
    row_devolatilize: bool,
    preserve_unit_corr_diag: bool,
    eig_floor: float,
    demean: bool,
    check_finite: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None, bool]:
    """Shared fail-closed validation and causal slicing for QIS primary and reference oracle."""
    returns = _assert_ieee_fp32_or_fp64_tensor(returns, "returns")
    if asset_vol is not None:
        asset_vol = _assert_ieee_fp32_or_fp64_tensor(asset_vol, "asset_vol")
    assert_strict_ieee_fp32_runtime(returns.device)

    if returns.ndim not in (2, 3):
        raise ValueError(
            f"returns must be 2D [T, N] or 3D [B, T, N], got shape {tuple(returns.shape)}"
        )
    ef = _assert_positive_finite_float(eig_floor, "eig_floor", allow_zero=False)
    if ef >= 1.0:
        raise ValueError(
            f"eig_floor must be strictly < 1.0 in correlation space, got {eig_floor!r}"
        )
    for b_name, b_val in [
        ("exclude_current", exclude_current),
        ("row_devolatilize", row_devolatilize),
        ("preserve_unit_corr_diag", preserve_unit_corr_diag),
        ("demean", demean),
        ("check_finite", check_finite),
    ]:
        if not isinstance(b_val, bool):
            raise TypeError(f"{b_name} must be strict bool")

    dev = returns.device
    _assert_same_device(
        [
            ("fm8_partition_id", fm8_partition_id),
            ("asset_vol", asset_vol),
            ("valid_mask", valid_mask),
            ("era_tag", era_tag),
        ],
        dev,
    )

    is_batched = returns.ndim == 3
    ret_3d = returns if is_batched else returns.unsqueeze(0)
    bsz, t_full, n_assets = ret_3d.shape

    # Strict causal slicing BEFORE any statistics or reductions -> 0.000e+00 future drift!
    if end_idx is None:
        stop_t = t_full - 1 if exclude_current else t_full
    else:
        if isinstance(end_idx, bool) or not isinstance(end_idx, int):
            raise TypeError(f"end_idx must be int or None, got {type(end_idx).__name__}")
        if end_idx < 0 or end_idx >= t_full:
            raise ValueError(f"end_idx={end_idx} out of bounds for T={t_full}")
        stop_t = end_idx if exclude_current else (end_idx + 1)

    if window is not None:
        if isinstance(window, bool) or not isinstance(window, int) or window < 1:
            raise ValueError(f"window must be positive int or None, got {window!r}")
        start_t = max(0, stop_t - window)
    else:
        start_t = 0
    stop_t = max(start_t, stop_t)

    ret_win = ret_3d[:, start_t:stop_t, :]  # [B, Tw, N]
    t_win = int(ret_win.shape[1])

    # Build effective [B, Tw, N] bool validity mask strictly on the causal slice
    eff_valid = torch.ones((bsz, t_win, n_assets), dtype=torch.bool, device=dev)
    if valid_mask is not None:
        vm = _assert_bool_tensor(valid_mask, "valid_mask")
        if is_batched:
            if vm.ndim == 3 and vm.shape == (bsz, t_full, n_assets):
                eff_valid = eff_valid & vm[:, start_t:stop_t, :]
            elif vm.ndim == 2 and vm.shape == (bsz, n_assets):
                eff_valid = eff_valid & vm.unsqueeze(1).expand(bsz, t_win, n_assets)
            elif vm.ndim == 1 and vm.shape == (n_assets,):
                eff_valid = eff_valid & vm.view(1, 1, n_assets).expand(bsz, t_win, n_assets)
            else:
                raise ValueError(f"valid_mask shape {tuple(vm.shape)} incompatible with [B, T, N]")
        else:
            if vm.ndim == 2 and vm.shape == (t_full, n_assets):
                eff_valid = eff_valid & vm[start_t:stop_t, :].unsqueeze(0)
            elif vm.ndim == 1 and vm.shape == (n_assets,):
                eff_valid = eff_valid & vm.view(1, 1, n_assets).expand(1, t_win, n_assets)
            else:
                raise ValueError(f"valid_mask shape {tuple(vm.shape)} incompatible with [T, N]")

    if era_tag is not None:
        et = _assert_signed_int_tensor(era_tag, "era_tag")
        et_ok = et > ERA_ABSENT
        if is_batched:
            if et_ok.ndim == 3 and et_ok.shape == (bsz, t_full, n_assets):
                eff_valid = eff_valid & et_ok[:, start_t:stop_t, :]
            elif et_ok.ndim == 2 and et_ok.shape == (bsz, n_assets):
                eff_valid = eff_valid & et_ok.unsqueeze(1).expand(bsz, t_win, n_assets)
            elif et_ok.ndim == 1 and et_ok.shape == (n_assets,):
                eff_valid = eff_valid & et_ok.view(1, 1, n_assets).expand(bsz, t_win, n_assets)
            else:
                raise ValueError(f"era_tag shape {tuple(et.shape)} incompatible with [B, T, N]")
        else:
            if et_ok.ndim == 2 and et_ok.shape == (t_full, n_assets):
                eff_valid = eff_valid & et_ok[start_t:stop_t, :].unsqueeze(0)
            elif et_ok.ndim == 1 and et_ok.shape == (n_assets,):
                eff_valid = eff_valid & et_ok.view(1, 1, n_assets).expand(1, t_win, n_assets)
            else:
                raise ValueError(f"era_tag shape {tuple(et.shape)} incompatible with [T, N]")

    if fm8_partition_id is not None:
        fm8 = _assert_signed_int_tensor(fm8_partition_id, "fm8_partition_id")
        if is_batched:
            if fm8.ndim == 1 and fm8.shape == (n_assets,):
                fm8_bn = fm8.to(torch.int64).unsqueeze(0).expand(bsz, n_assets)
            elif fm8.ndim == 2 and fm8.shape == (bsz, n_assets):
                fm8_bn = fm8.to(torch.int64)
            else:
                raise ValueError(
                    f"fm8_partition_id shape {tuple(fm8.shape)} incompatible with [B, T, N]"
                )
        else:
            if fm8.ndim != 1 or fm8.shape != (n_assets,):
                raise ValueError(
                    f"fm8_partition_id shape {tuple(fm8.shape)} must match ({n_assets},)"
                )
            fm8_bn = fm8.to(torch.int64).unsqueeze(0)
        eff_valid = eff_valid & (fm8_bn > ERA_ABSENT).unsqueeze(1)
    else:
        fm8_bn = torch.ones((bsz, n_assets), dtype=torch.int64, device=dev)

    av_bn: Tensor | None = None
    if asset_vol is not None:
        av = asset_vol
        if is_batched:
            if av.ndim == 1 and av.shape == (n_assets,):
                av_bn = av.unsqueeze(0).expand(bsz, n_assets)
            elif av.ndim == 2 and av.shape == (bsz, n_assets):
                av_bn = av
            else:
                raise ValueError(f"asset_vol shape {tuple(av.shape)} incompatible with [B, T, N]")
        else:
            if av.ndim != 1 or av.shape != (n_assets,):
                raise ValueError(f"asset_vol shape {tuple(av.shape)} must match ({n_assets},)")
            av_bn = av.unsqueeze(0)

    if check_finite:
        bad_r = eff_valid & (~torch.isfinite(ret_win))
        if bad_r.numel() > 0 and bool(bad_r.any().item()):
            raise ValueError("Non-finite (NaN/Inf) value in active causal slice of returns")
        if av_bn is not None:
            act_asset = eff_valid.any(dim=1)
            bad_v = act_asset & ((~torch.isfinite(av_bn)) | (av_bn < 0.0))
            if bad_v.numel() > 0 and bool(bad_v.any().item()):
                raise ValueError("asset_vol must be finite and >= 0 on all active assets")

    return ret_win, eff_valid, fm8_bn, av_bn, is_batched


def devolatilized_ledoit_wolf_qis_fp64(
    returns: Tensor,
    *,
    fm8_partition_id: Tensor | None = None,
    asset_vol: Tensor | None = None,
    valid_mask: Tensor | None = None,
    era_tag: Tensor | None = None,
    end_idx: int | None = None,
    window: int | None = None,
    exclude_current: bool = False,
    row_devolatilize: bool = True,
    preserve_unit_corr_diag: bool = True,
    eig_floor: float = 1e-6,
    demean: bool = True,
    backend: BackendMode = "auto",
    check_finite: bool = True,
) -> Tensor:
    """Closed-form FM-8-isolated devolatilized Ledoit-Wolf (2022) QIS covariance in exact FP64.

    Supports 2D ``[T, N]`` (returning ``[N, N]``) or 3D ``[B, T, N]`` (returning ``[B, N, N]``).
    Enforces strict causality (``end_idx`` / ``window`` / ``exclude_current``), strict ``FM-8``
    block-diagonal isolation (``0.000e+00`` cross-market bleed), exact scale equivariance across
    ``1e-30 .. 1e30``, strict SPD guarantee (``min_eig > 0``) on the active positive-variance
    submatrix for both ``p <= n`` and singular ``p > n`` panels (zero-variance active assets and
    ``ERA_ABSENT (-1)`` assets remain literal ``0.0`` rows/columns for honest PSD preservation).
    Executes under ``torch.no_grad()`` identically on CPU and CUDA (non-differentiable spectral
    shrinkage estimator with PAVA isotonic regression and simplex floor projection).
    """
    ret_win, eff_valid, fm8_bn, av_bn, is_batched = _prepare_qis_inputs(
        returns,
        fm8_partition_id=fm8_partition_id,
        asset_vol=asset_vol,
        valid_mask=valid_mask,
        era_tag=era_tag,
        end_idx=end_idx,
        window=window,
        exclude_current=exclude_current,
        row_devolatilize=row_devolatilize,
        preserve_unit_corr_diag=preserve_unit_corr_diag,
        eig_floor=eig_floor,
        demean=demean,
        check_finite=check_finite,
    )
    dev = ret_win.device
    eff_backend = _resolve_backend(backend, dev)
    bsz, _, n_assets = ret_win.shape

    with torch.no_grad():
        if n_assets == 0:
            out_empty = torch.zeros((bsz, 0, 0), dtype=torch.float64, device=dev)
            return out_empty if is_batched else out_empty.squeeze(0)

        run_on_cpu = eff_backend == "cpu" and dev.type != "cpu"
        work_dev = torch.device("cpu") if run_on_cpu else dev
        use_triton = eff_backend == "cuda"

        ret_w = ret_win.to(work_dev)
        val_w = eff_valid.to(work_dev)
        fm8_w = fm8_bn.to(work_dev)
        av_w = av_bn.to(work_dev) if av_bn is not None else None

        out_cov = torch.zeros((bsz, n_assets, n_assets), dtype=torch.float64, device=work_dev)
        for b in range(bsz):
            fm8_b = fm8_w[b]
            active_parts = torch.unique(fm8_b[fm8_b > ERA_ABSENT], sorted=True)
            for p_id in active_parts.tolist():
                cols = torch.nonzero(fm8_b == p_id, as_tuple=False).squeeze(-1)
                x_p = ret_w[b].index_select(1, cols)
                v_p = val_w[b].index_select(1, cols)
                av_p = av_w[b].index_select(0, cols) if av_w is not None else None
                cov_p = _qis_single_partition_fp64(
                    x_p,
                    v_p,
                    av_p,
                    row_devolatilize=row_devolatilize,
                    preserve_unit_corr_diag=preserve_unit_corr_diag,
                    eig_floor=float(eig_floor),
                    demean=demean,
                    use_triton=use_triton,
                )
                out_cov[b, cols.unsqueeze(1), cols.unsqueeze(0)] = cov_p

        out_cov = out_cov.to(dev)
    return out_cov if is_batched else out_cov.squeeze(0)


def devolatilized_ledoit_wolf_qis_fp64_reference(
    returns: Tensor,
    *,
    fm8_partition_id: Tensor | None = None,
    asset_vol: Tensor | None = None,
    valid_mask: Tensor | None = None,
    era_tag: Tensor | None = None,
    end_idx: int | None = None,
    window: int | None = None,
    exclude_current: bool = False,
    row_devolatilize: bool = True,
    preserve_unit_corr_diag: bool = True,
    eig_floor: float = 1e-6,
    demean: bool = True,
    check_finite: bool = True,
) -> Tensor:
    """Independent pure-NumPy FP64 reference oracle for ``devolatilized_ledoit_wolf_qis_fp64``."""
    ret_win, eff_valid, fm8_bn, av_bn, is_batched = _prepare_qis_inputs(
        returns,
        fm8_partition_id=fm8_partition_id,
        asset_vol=asset_vol,
        valid_mask=valid_mask,
        era_tag=era_tag,
        end_idx=end_idx,
        window=window,
        exclude_current=exclude_current,
        row_devolatilize=row_devolatilize,
        preserve_unit_corr_diag=preserve_unit_corr_diag,
        eig_floor=eig_floor,
        demean=demean,
        check_finite=check_finite,
    )
    r_win = ret_win.detach().cpu().to(torch.float64).numpy()
    v_win = eff_valid.detach().cpu().numpy()
    fm8_np = fm8_bn.detach().cpu().numpy()
    av_np = av_bn.detach().cpu().to(torch.float64).numpy() if av_bn is not None else None
    bsz, _, n_assets = r_win.shape
    ef = float(eig_floor)

    out = np.zeros((bsz, n_assets, n_assets), dtype=np.float64)
    for b in range(bsz):
        parts = sorted({int(p) for p in fm8_np[b] if int(p) > ERA_ABSENT})
        for p_id in parts:
            cols = np.flatnonzero(fm8_np[b] == p_id)
            xp = r_win[b][:, cols]
            vp = v_win[b][:, cols]
            p = cols.size
            act_c = vp.any(axis=0)
            if not np.any(act_c):
                continue
            sig_est = np.zeros(p, dtype=np.float64)
            u_c = np.zeros_like(xp)
            std_u = np.zeros(p, dtype=np.float64)
            for j in range(p):
                if not act_c[j]:
                    continue
                vals = xp[vp[:, j], j]
                m_abs = float(np.max(np.abs(vals)))
                if m_abs > 0.0:
                    u = vals / m_abs
                    mu = float(np.mean(u)) if demean else 0.0
                    uc = u - mu
                    dof = max(vals.size - (1 if demean else 0), 1)
                    sd_u = math.sqrt(float(np.sum(uc * uc)) / float(dof))
                    std_u[j] = sd_u
                    sig_est[j] = m_abs * sd_u
                    u_c[vp[:, j], j] = uc
            sig_out = av_np[b, cols] if av_np is not None else sig_est
            sig_out = np.where(act_c, sig_out, 0.0)
            row_ok = vp.any(axis=1)
            n_rows = int(np.sum(row_ok))
            n_eff = n_rows - 1 if demean else n_rows
            corr_c = np.flatnonzero(act_c & (std_u > 0.0))
            r_full = np.eye(p, dtype=np.float64)
            if corr_c.size >= 2 and n_eff >= 2:
                z_sub = np.where(
                    vp[row_ok][:, corr_c],
                    u_c[row_ok][:, corr_c] / std_u[None, corr_c],
                    0.0,
                )
                if row_devolatilize:
                    cnt_r = np.maximum(np.sum(vp[row_ok][:, corr_c], axis=1, keepdims=True), 1)
                    rms_r = np.sqrt(np.sum(z_sub * z_sub, axis=1, keepdims=True) / cnt_r)
                    z_use = np.where(rms_r > 0.0, z_sub / np.where(rms_r > 0.0, rms_r, 1.0), 0.0)
                else:
                    z_use = z_sub
                gram = (z_use.T @ z_use) / float(n_eff)
                d_s = np.sqrt(np.maximum(np.diag(gram), 0.0))
                inv_d = np.where(d_s > 0.0, 1.0 / np.where(d_s > 0.0, d_s, 1.0), 0.0)
                corr = gram * np.outer(inv_d, inv_d)
                np.fill_diagonal(corr, 1.0)
                corr = 0.5 * (corr + corr.T)
                ev, vec = np.linalg.eigh(corr)
                lam = np.maximum(ev, 0.0)
                pc = corr_c.size
                tr_s = float(np.sum(lam))
                if not math.isfinite(tr_s) or tr_s <= float(pc) * ef:
                    d_proj = np.full(pc, ef, dtype=np.float64)
                else:
                    c_rat = float(pc) / float(n_eff)
                    h = max((min(c_rat**2, 1.0 / max(c_rat**2, 1e-12)) ** 0.35) / (pc**0.35), 1e-4)
                    n_pos = min(n_eff, pc)
                    lam_p = np.maximum(lam[pc - n_pos :], ef)
                    delta_pos = np.empty(n_pos, dtype=np.float64)
                    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                        for ii in range(n_pos):
                            li = float(lam_p[ii])
                            th = 0.0
                            hth = 0.0
                            for jj in range(n_pos):
                                lj = float(lam_p[jj])
                                lmin = li if li <= lj else lj
                                ai = lmin / li
                                aj = lmin / lj
                                df = aj - ai
                                ha = h * aj
                                dn = max(df * df + ha * ha, 1e-300)
                                th += aj * df / dn
                                hth += aj * ha / dn
                            th /= float(n_pos)
                            hth /= float(n_pos)
                            if pc <= n_eff:
                                rp = (1.0 - c_rat) + c_rat * th
                                ip = c_rat * hth
                                fac = rp * rp + ip * ip
                            else:
                                fac = th * th + hth * hth
                            delta_pos[ii] = li / max(fac, 1e-30)
                        if pc <= n_eff:
                            d_raw = delta_pos
                        else:
                            min_lp = float(np.min(lam_p))
                            mean_rat = float(np.mean(min_lp / lam_p))
                            d_null = min_lp / max((c_rat - 1.0) * mean_rat, 1e-30)
                            d_raw = np.concatenate([np.full(pc - n_pos, d_null), delta_pos])
                    d_iso = _pava_nondecreasing_fp64(d_raw)
                    if not bool(np.all(np.isfinite(d_iso))):
                        d_iso = lam.copy()
                    d_proj = _project_eigenvalues_simplex_floor_fp64(d_iso, ef, tr_s)
                c_qis = (vec * d_proj[None, :]) @ vec.T
                c_qis = 0.5 * (c_qis + c_qis.T)
                if preserve_unit_corr_diag:
                    dq = np.sqrt(np.maximum(np.diag(c_qis), ef))
                    r_qis = c_qis / np.outer(dq, dq)
                    r_qis = 0.5 * (r_qis + r_qis.T)
                    np.fill_diagonal(r_qis, 1.0)
                else:
                    r_qis = c_qis
                r_full[np.ix_(corr_c, corr_c)] = r_qis
            cov_p = (sig_out[:, None] * r_full) * sig_out[None, :]
            cov_p = 0.5 * (cov_p + cov_p.T)
            cov_p = np.where(np.outer(act_c, act_c), cov_p, 0.0)
            out[b][np.ix_(cols, cols)] = cov_p

    res = torch.from_numpy(out)
    return res if is_batched else res.squeeze(0)


# ---------------------------------------------------------------------------
# 3A. Causal B8 Factor-Residualized Targets (Weapon #6 — 2.84x–4.5x Grad SNR)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FactorResidualTargetsResult:
    """Structured result for ``causal_factor_residualized_targets_fp64(..., return_details=True)``.

    ``snr_gain_ratio`` and ``factor_var_share`` use uncentered mean-squared target energy
    ``E[r^2] / E[e^2]`` (exact MSE gradient-variance ratio including common market shifts).
    """

    residual_targets: Tensor
    factor_component: Tensor
    factor_returns_hat: Tensor | None
    effective_valid_mask: Tensor
    factor_var_share: Tensor
    snr_gain_ratio: Tensor


def _svd_equilibrated_lstsq_fp64(a: Tensor, y: Tensor) -> Tensor:
    """Overflow-safe batched FP64 SVD minimum-norm least squares (identical on CPU & CUDA).

    Uses uniform scalar scaling when non-zero column max-abs ratio <= 1e4 (preserving the exact
    Euclidean minimum-norm solution ``A^+ y`` on collinear/Barra panels) and switches per batch
    slice to column-norm equilibration when column scales span > 1e4 (preventing truncation of
    small orthogonal columns such as ``[1e15 * u0, 1e-5 * u1]``). Never calls ``lstsq`` (whose
    CUDA ``gels`` driver silently corrupts rank-deficient inputs).
    """
    m_rows, k_fac = int(a.shape[-2]), int(a.shape[-1])
    n_rhs = int(y.shape[-1])
    lead = tuple(a.shape[:-2])
    if m_rows == 0 or k_fac == 0 or n_rhs == 0 or a.numel() == 0:
        return torch.zeros((*lead, k_fac, n_rhs), dtype=torch.float64, device=a.device)

    col_max = a.abs().amax(dim=-2)  # [..., K]
    nz = col_max > 0.0
    has_nz = nz.any(dim=-1)  # [...]
    s_hi = col_max.amax(dim=-1)
    s_lo = torch.where(nz, col_max, float("inf")).amin(dim=-1)
    use_col_eq = has_nz & (s_hi > 1e4 * s_lo)  # [...]

    uni_scale = torch.where(has_nz, s_hi, 1.0).unsqueeze(-1).expand_as(col_max)
    col_s1 = torch.where(nz, col_max, 1.0)
    scale_1 = torch.where(use_col_eq.unsqueeze(-1), col_s1, uni_scale)
    a_s1 = torch.where(nz.unsqueeze(-2), a / scale_1.unsqueeze(-2), 0.0)

    col_norm = torch.linalg.vector_norm(a_s1, dim=-2)  # in [0, sqrt(m_rows)]
    ok_norm = nz & (col_norm > 0.0)
    scale_2 = torch.where(use_col_eq.unsqueeze(-1) & ok_norm, col_norm, 1.0)
    a_eq = torch.where(ok_norm.unsqueeze(-2), a_s1 / scale_2.unsqueeze(-2), 0.0)

    u, s, vh = torch.linalg.svd(a_eq, full_matrices=False)
    eps_f64 = float(torch.finfo(torch.float64).eps)
    rcond = 4.0 * float(max(m_rows, k_fac)) * eps_f64
    s_max = s.amax(dim=-1, keepdim=True)
    keep = (s_max > 0.0) & (s > rcond * s_max)
    inv_s = torch.where(keep, 1.0 / torch.where(keep, s, 1.0), 0.0)

    uty = torch.matmul(u.transpose(-1, -2), y)  # [..., min(M, K), H]
    sol_eq = torch.matmul(vh.transpose(-1, -2), uty * inv_s.unsqueeze(-1))  # [..., K, H]
    # Two-step unscaling avoids intermediate overflow of scale_1 * scale_2 near DBL_MAX
    sol = (sol_eq / scale_2.unsqueeze(-1)) / scale_1.unsqueeze(-1)
    return torch.where(ok_norm.unsqueeze(-1), sol, 0.0)


def _ridge_solve_equilibrated_fp64(
    b_sys: Tensor,
    w_sys: Tensor,
    y_raw: Tensor,
    ridge_lambda: float,
    *,
    check_finite: bool = True,
) -> Tensor:
    """Solve batched ``(B^T W B + lam I) f = B^T W y`` without normal-equation squaring loss.

    Attempts fast diagonally equilibrated Cholesky when magnitudes are safely within ``FP64``
    square range and ``min(diag(L_eq)) > 1e-2`` (``kappa(G_eq) <= 1e4``); otherwise falls back
    to exact augmented FP64 SVD on ``[sqrt(W) B; sqrt(lam) I_K]``.
    """
    p_len, k_fac = int(b_sys.shape[-2]), int(b_sys.shape[-1])
    n_rhs = int(y_raw.shape[-1])
    lead = tuple(b_sys.shape[:-2])
    dev = b_sys.device
    if p_len == 0 or k_fac == 0 or n_rhs == 0 or b_sys.numel() == 0:
        return torch.zeros((*lead, k_fac, n_rhs), dtype=torch.float64, device=dev)

    sw = _safe_sqrt_fp64(w_sys)  # [..., P]
    a_sys = b_sys * sw.unsqueeze(-1)  # [..., P, K]
    y_sys = y_raw * sw.unsqueeze(-1)  # [..., P, H]
    if check_finite and (
        not bool(torch.isfinite(a_sys).all().item()) or not bool(torch.isfinite(y_sys).all().item())
    ):
        raise ValueError(
            "Weighted design B * sqrt(w) or target r * sqrt(w) overflowed IEEE FP64 finite range"
        )

    if ridge_lambda == 0.0:
        return _svd_equilibrated_lstsq_fp64(a_sys, y_sys)

    a_max = float(a_sys.abs().max().item())
    y_max = float(y_sys.abs().max().item())
    can_try_chol = (
        (a_max == 0.0 or (1e-100 < a_max < 1e100))
        and (y_max < 1e150)
        and (1e-100 < ridge_lambda < 1e100)
    )
    if can_try_chol:
        eye_k = torch.eye(k_fac, dtype=torch.float64, device=dev).view(
            *((1,) * len(lead)), k_fac, k_fac
        )
        gram_reg = torch.matmul(a_sys.transpose(-1, -2), a_sys) + float(ridge_lambda) * eye_k
        diag_g = torch.diagonal(gram_reg, dim1=-2, dim2=-1)
        if bool((diag_g > 0.0).all().item()):
            d_inv = 1.0 / torch.sqrt(diag_g)
            g_eq = gram_reg * (d_inv.unsqueeze(-1) * d_inv.unsqueeze(-2))
            g_eq = 0.5 * (g_eq + g_eq.transpose(-1, -2))
            chol, info = torch.linalg.cholesky_ex(g_eq)
            if bool((info == 0).all().item()):
                min_chol_diag = float(torch.diagonal(chol, dim1=-2, dim2=-1).min().item())
                if math.isfinite(min_chol_diag) and min_chol_diag > 1e-2:
                    rhs = torch.matmul(a_sys.transpose(-1, -2), y_sys)
                    rhs_eq = rhs * d_inv.unsqueeze(-1)
                    z_sol = torch.cholesky_solve(rhs_eq, chol)
                    sol = z_sol * d_inv.unsqueeze(-1)
                    if bool(torch.isfinite(sol).all().item()):
                        return sol

    # Exact augmented FP64 SVD fallback: avoids squaring kappa(A) in A^T A!
    sqrt_lam = math.sqrt(float(ridge_lambda))
    reg_eye = (
        torch.eye(k_fac, dtype=torch.float64, device=dev)
        .view(*((1,) * len(lead)), k_fac, k_fac)
        .expand(*lead, k_fac, k_fac)
        * sqrt_lam
    )
    m_aug = torch.cat([a_sys, reg_eye], dim=-2)  # [..., P + K, K]
    y_zeros = torch.zeros((*lead, k_fac, n_rhs), dtype=torch.float64, device=dev)
    y_aug = torch.cat([y_sys, y_zeros], dim=-2)  # [..., P + K, H]
    return _svd_equilibrated_lstsq_fp64(m_aug, y_aug)


def _numpy_svd_equilibrated_lstsq_fp64(a_np: np.ndarray, y_np: np.ndarray) -> np.ndarray:
    """Independent pure-NumPy overflow-safe FP64 SVD minimum-norm solver."""
    m_rows, k_fac = a_np.shape
    if m_rows == 0 or k_fac == 0:
        return np.zeros(k_fac, dtype=np.float64)
    col_max = np.max(np.abs(a_np), axis=0)
    nz = col_max > 0.0
    if not bool(np.any(nz)):
        return np.zeros(k_fac, dtype=np.float64)
    s_hi = float(np.max(col_max))
    s_lo = float(np.min(col_max[nz]))
    use_col_eq = s_hi > 1e4 * s_lo
    scale_1 = np.where(nz, col_max, 1.0) if use_col_eq else np.full(k_fac, s_hi, dtype=np.float64)
    a_s1 = np.where(nz[None, :], a_np / scale_1[None, :], 0.0)
    col_norm = np.linalg.norm(a_s1, axis=0)
    ok_norm = nz & (col_norm > 0.0)
    scale_2 = np.where(ok_norm, col_norm, 1.0) if use_col_eq else np.ones(k_fac, dtype=np.float64)
    a_eq = np.where(ok_norm[None, :], a_s1 / scale_2[None, :], 0.0)
    u, s, vt = np.linalg.svd(a_eq, full_matrices=False)
    rcond = 4.0 * float(max(m_rows, k_fac)) * float(np.finfo(np.float64).eps)
    s_max = float(np.max(s)) if s.size > 0 else 0.0
    keep = (s_max > 0.0) & (s > rcond * s_max)
    inv_s = np.where(keep, 1.0 / np.where(keep, s, 1.0), 0.0)
    sol_eq = vt.T @ ((u.T @ y_np) * inv_s)
    sol = (sol_eq / scale_2) / scale_1
    return np.where(ok_norm, sol, 0.0)


def _solve_ridge_wls_partition_fp64(
    r_sub: Tensor,
    b_sub: Tensor,
    v_sub: Tensor,
    w_sub: Tensor,
    ridge_lambda: float,
    *,
    check_finite: bool = True,
) -> tuple[Tensor, Tensor]:
    """Exact FP64 batched per-(T, H) Ridge/WLS factor extraction inside ONE FM-8 partition.

    Shapes:
      - ``r_sub``: ``[T, P, H]`` float64
      - ``b_sub``: ``[T, P, H, K]`` float64 (broadcast from ``[T, P, K]`` if shared across H)
      - ``v_sub``: ``[T, P, H]`` bool
      - ``w_sub``: ``[T, P, H]`` float64 non-negative weights
    Returns ``(factor_comp [T, P, H], f_hat [T, H, K])`` in exact FP64.
    """
    t_len, p_len, n_h = r_sub.shape
    k_fac = int(b_sub.shape[-1])
    dev = r_sub.device
    if p_len == 0 or k_fac == 0:
        return (
            torch.zeros_like(r_sub, dtype=torch.float64),
            torch.zeros((t_len, n_h, k_fac), dtype=torch.float64, device=dev),
        )

    eff_w = torch.where(v_sub, w_sub, 0.0)  # [T, P, H]
    r_m = torch.where(v_sub, r_sub, 0.0)

    # Fast BLAS shared-horizon path: when B, v, w are identical across horizons H,
    # factorize once per t and solve all H horizons together!
    shared_design = n_h == 1 or (
        bool((v_sub == v_sub[:, :, :1]).all().item())
        and bool((w_sub == w_sub[:, :, :1]).all().item())
        and (b_sub.stride(2) == 0 or bool((b_sub == b_sub[:, :, :1, :]).all().item()))
    )
    if shared_design:
        v0 = v_sub[:, :, 0]  # [T, P]
        w0 = eff_w[:, :, 0]  # [T, P]
        b0 = torch.where(v0.unsqueeze(-1), b_sub[:, :, 0, :], 0.0)  # [T, P, K]
        has_act_t = w0.sum(dim=1) > 0.0  # [T]
        f_tkh = _ridge_solve_equilibrated_fp64(
            b0, w0, r_m, float(ridge_lambda), check_finite=check_finite
        )  # [T, K, H]
        f_tkh = torch.where(has_act_t.view(t_len, 1, 1), f_tkh, 0.0)
        factor_comp = torch.bmm(b0, f_tkh)  # [T, P, H]
        factor_comp = torch.where(v_sub, factor_comp, 0.0) + 0.0
        return factor_comp, f_tkh.transpose(1, 2)

    b_m = torch.where(v_sub.unsqueeze(-1), b_sub, 0.0)  # [T, P, H, K]
    b_thpk = b_m.permute(0, 2, 1, 3)  # [T, H, P, K]
    w_thp = eff_w.permute(0, 2, 1)  # [T, H, P]
    r_thp1 = r_m.permute(0, 2, 1).unsqueeze(-1)  # [T, H, P, 1]

    has_active = w_thp.sum(dim=-1) > 0.0  # [T, H]
    f_hat = _ridge_solve_equilibrated_fp64(
        b_thpk, w_thp, r_thp1, float(ridge_lambda), check_finite=check_finite
    ).squeeze(-1)
    f_hat = torch.where(has_active.unsqueeze(-1), f_hat, 0.0)
    factor_comp = torch.matmul(b_thpk, f_hat.unsqueeze(-1)).squeeze(-1).permute(0, 2, 1)
    factor_comp = torch.where(v_sub, factor_comp, 0.0) + 0.0
    return factor_comp, f_hat


def _prepare_factor_targets_inputs(
    raw_returns: Tensor,
    factor_loadings: Tensor,
    *,
    factor_returns: Tensor | None,
    fm8_partition_id: Tensor | None,
    valid_mask: Tensor | None,
    era_tag: Tensor | None,
    sample_weights: Tensor | None,
    ridge_lambda: float,
    matured_at_ts_ns: Tensor | None,
    decision_cutoff_ts_ns: int | Tensor | None,
    is_inference: bool,
    check_finite: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None, float, bool]:
    """Shared fail-closed validation for factor-residualized targets primary & reference oracle."""
    if not isinstance(is_inference, bool):
        raise TypeError("is_inference must be strict bool")
    if not isinstance(check_finite, bool):
        raise TypeError("check_finite must be strict bool")
    if is_inference:
        raise RuntimeError(
            "V15 Weapon #6 Lookahead Guard: causal_factor_residualized_targets_fp64 uses realized "
            "future returns r_{t->t+h} / f_{t->t+h} and is strictly forbidden at inference!"
        )

    raw_returns = _assert_ieee_fp32_or_fp64_tensor(raw_returns, "raw_returns")
    factor_loadings = _assert_ieee_fp32_or_fp64_tensor(factor_loadings, "factor_loadings")
    if sample_weights is not None:
        sample_weights = _assert_ieee_fp32_or_fp64_tensor(sample_weights, "sample_weights")
    if factor_returns is not None:
        factor_returns = _assert_ieee_fp32_or_fp64_tensor(factor_returns, "factor_returns")
    assert_strict_ieee_fp32_runtime(raw_returns.device)
    ridge = _assert_positive_finite_float(ridge_lambda, "ridge_lambda", allow_zero=True)

    if raw_returns.ndim not in (2, 3):
        raise ValueError(
            f"raw_returns must be 2D [N, H] or 3D [T, N, H], got {tuple(raw_returns.shape)}"
        )
    dev = raw_returns.device
    _assert_same_device(
        [
            ("factor_loadings", factor_loadings),
            ("factor_returns", factor_returns),
            ("fm8_partition_id", fm8_partition_id),
            ("valid_mask", valid_mask),
            ("era_tag", era_tag),
            ("sample_weights", sample_weights),
            ("matured_at_ts_ns", matured_at_ts_ns),
            (
                "decision_cutoff_ts_ns",
                decision_cutoff_ts_ns if isinstance(decision_cutoff_ts_ns, Tensor) else None,
            ),
        ],
        dev,
    )

    is_3d = raw_returns.ndim == 3
    r_3d = raw_returns if is_3d else raw_returns.unsqueeze(0)  # [T, N, H]
    t_len, n_assets, n_h = r_3d.shape

    # Normalize factor_loadings to [T, N, H, K]
    if is_3d:
        if factor_loadings.ndim == 3 and factor_loadings.shape[:2] == (t_len, n_assets):
            k_fac = int(factor_loadings.shape[2])
            b_4d = factor_loadings.unsqueeze(2).expand(t_len, n_assets, n_h, k_fac)
        elif factor_loadings.ndim == 4 and factor_loadings.shape[:3] == (t_len, n_assets, n_h):
            k_fac = int(factor_loadings.shape[3])
            b_4d = factor_loadings
        else:
            raise ValueError(
                f"For 3D raw_returns {(t_len, n_assets, n_h)}, factor_loadings must be "
                f"[T, N, K] or [T, N, H, K], got {tuple(factor_loadings.shape)}"
            )
    else:
        if factor_loadings.ndim == 2 and factor_loadings.shape[0] == n_assets:
            k_fac = int(factor_loadings.shape[1])
            b_4d = factor_loadings.view(1, n_assets, 1, k_fac).expand(1, n_assets, n_h, k_fac)
        elif factor_loadings.ndim == 3 and factor_loadings.shape[:2] == (n_assets, n_h):
            k_fac = int(factor_loadings.shape[2])
            b_4d = factor_loadings.unsqueeze(0)
        else:
            raise ValueError(
                f"For 2D raw_returns {(n_assets, n_h)}, factor_loadings must be "
                f"[N, K] or [N, H, K], got {tuple(factor_loadings.shape)}"
            )

    # Effective validity mask [T, N, H]
    eff_valid = torch.ones((t_len, n_assets, n_h), dtype=torch.bool, device=dev)
    if valid_mask is not None:
        vm = _broadcast_mask_to_shape(
            valid_mask, tuple(raw_returns.shape), "valid_mask", is_era=False
        )
        if vm is None:
            raise RuntimeError("Internal error: _broadcast_mask_to_shape returned None")
        eff_valid = eff_valid & (vm if is_3d else vm.unsqueeze(0))
    if era_tag is not None:
        em = _broadcast_mask_to_shape(era_tag, tuple(raw_returns.shape), "era_tag", is_era=True)
        if em is None:
            raise RuntimeError("Internal error: _broadcast_mask_to_shape returned None")
        eff_valid = eff_valid & (em if is_3d else em.unsqueeze(0))

    if fm8_partition_id is not None:
        fm8 = _assert_signed_int_tensor(fm8_partition_id, "fm8_partition_id")
        if is_3d:
            if fm8.ndim == 1 and fm8.shape == (n_assets,):
                fm8_tn = fm8.to(torch.int64).unsqueeze(0).expand(t_len, n_assets)
            elif fm8.ndim == 2 and fm8.shape == (t_len, n_assets):
                fm8_tn = fm8.to(torch.int64)
            else:
                raise ValueError(
                    f"fm8_partition_id shape {tuple(fm8.shape)} incompatible with [T, N, H]"
                )
        else:
            if fm8.ndim != 1 or fm8.shape != (n_assets,):
                raise ValueError(
                    f"fm8_partition_id shape {tuple(fm8.shape)} must match ({n_assets},)"
                )
            fm8_tn = fm8.to(torch.int64).unsqueeze(0)
        eff_valid = eff_valid & (fm8_tn > ERA_ABSENT).unsqueeze(-1)
    else:
        fm8_tn = torch.ones((t_len, n_assets), dtype=torch.int64, device=dev)

    # Strict label maturity check (fail-closed on single-arg omission or any active immature label!)
    if matured_at_ts_ns is not None or decision_cutoff_ts_ns is not None:
        if matured_at_ts_ns is None or decision_cutoff_ts_ns is None:
            raise ValueError(
                "Both matured_at_ts_ns and decision_cutoff_ts_ns must be provided together"
            )
        mat_t = _assert_signed_int_tensor(matured_at_ts_ns, "matured_at_ts_ns").to(torch.int64)
        mat_3d = (
            mat_t
            if (is_3d and mat_t.ndim == 3)
            else (mat_t.unsqueeze(0) if (not is_3d and mat_t.ndim == 2) else None)
        )
        if mat_3d is None or mat_3d.shape != (t_len, n_assets, n_h):
            if is_3d and mat_t.ndim == 2 and mat_t.shape == (t_len, n_h):
                mat_3d = mat_t.unsqueeze(1).expand(t_len, n_assets, n_h)
            elif mat_t.ndim == 1 and mat_t.shape == (n_h,):
                mat_3d = mat_t.view(1, 1, n_h).expand(t_len, n_assets, n_h)
            else:
                raise ValueError(
                    f"matured_at_ts_ns shape {tuple(mat_t.shape)} incompatible with "
                    f"raw_returns {tuple(raw_returns.shape)}"
                )
        if isinstance(decision_cutoff_ts_ns, Tensor):
            cut_t = _assert_signed_int_tensor(decision_cutoff_ts_ns, "decision_cutoff_ts_ns").to(
                torch.int64
            )
            if cut_t.ndim == 0:
                cut_3d = cut_t.view(1, 1, 1).expand(t_len, n_assets, n_h)
            elif is_3d and cut_t.ndim == 1 and cut_t.shape == (t_len,):
                cut_3d = cut_t.view(t_len, 1, 1).expand(t_len, n_assets, n_h)
            elif cut_t.shape == raw_returns.shape:
                cut_3d = cut_t if is_3d else cut_t.unsqueeze(0)
            else:
                raise ValueError(
                    f"decision_cutoff_ts_ns shape {tuple(cut_t.shape)} incompatible with input"
                )
        else:
            if isinstance(decision_cutoff_ts_ns, bool) or not isinstance(
                decision_cutoff_ts_ns, int
            ):
                raise TypeError("decision_cutoff_ts_ns must be int or signed int Tensor")
            cut_3d = torch.full(
                (t_len, n_assets, n_h), int(decision_cutoff_ts_ns), dtype=torch.int64, device=dev
            )
        immature = eff_valid & (mat_3d > cut_3d)
        if immature.numel() > 0 and bool(immature.any().item()):
            raise ValueError(
                "V15 Lookahead Violation: immature label detected "
                "(matured_at_ts_ns > decision_cutoff_ts_ns) in active training cell!"
            )

    # Sample weights [T, N, H]
    if sample_weights is not None:
        sw_t = sample_weights
        if sw_t.shape == raw_returns.shape:
            w_3d = (sw_t if is_3d else sw_t.unsqueeze(0)).to(torch.float64)
        elif sw_t.ndim == (2 if is_3d else 1) and sw_t.shape == raw_returns.shape[:-1]:
            w_3d = (
                (sw_t if is_3d else sw_t.unsqueeze(0))
                .unsqueeze(-1)
                .expand(t_len, n_assets, n_h)
                .to(torch.float64)
            )
        else:
            raise ValueError(
                f"sample_weights shape {tuple(sw_t.shape)} incompatible with "
                f"raw_returns {tuple(raw_returns.shape)}"
            )
        if check_finite:
            bad_w = eff_valid & ((~torch.isfinite(w_3d)) | (w_3d < 0.0))
            if bad_w.numel() > 0 and bool(bad_w.any().item()):
                raise ValueError("sample_weights must be finite and >= 0 on active cells")
    else:
        w_3d = torch.ones((t_len, n_assets, n_h), dtype=torch.float64, device=dev)

    # Validate explicit factor_returns if supplied
    f_explicit_4d: Tensor | None = None
    if factor_returns is not None:
        fr = factor_returns
        if is_3d:
            if fr.ndim == 3 and fr.shape == (t_len, k_fac, n_h):
                f_explicit_4d = fr.unsqueeze(1).expand(t_len, n_assets, k_fac, n_h)
            elif fr.ndim == 4 and fr.shape == (t_len, n_assets, k_fac, n_h):
                f_explicit_4d = fr
            else:
                raise ValueError(
                    f"For 3D raw_returns, factor_returns must be [T, K, H] or [T, N, K, H], "
                    f"got {tuple(fr.shape)}"
                )
        else:
            if fr.ndim == 2 and fr.shape == (k_fac, n_h):
                f_explicit_4d = fr.view(1, 1, k_fac, n_h).expand(1, n_assets, k_fac, n_h)
            elif fr.ndim == 3 and fr.shape == (n_assets, k_fac, n_h):
                f_explicit_4d = fr.unsqueeze(0)
            else:
                raise ValueError(
                    f"For 2D raw_returns, factor_returns must be [K, H] or [N, K, H], "
                    f"got {tuple(fr.shape)}"
                )

    if check_finite:
        bad_r = eff_valid & (~torch.isfinite(r_3d))
        bad_b = eff_valid.unsqueeze(-1) & (~torch.isfinite(b_4d))
        if (bad_r.numel() > 0 and bool(bad_r.any().item())) or (
            bad_b.numel() > 0 and bool(bad_b.any().item())
        ):
            raise ValueError("Non-finite (NaN/Inf) value in active raw_returns or factor_loadings")
        if f_explicit_4d is not None:
            bad_f = eff_valid.unsqueeze(2) & (~torch.isfinite(f_explicit_4d))
            if bad_f.numel() > 0 and bool(bad_f.any().item()):
                raise ValueError("Non-finite (NaN/Inf) value in active factor_returns")

    return r_3d, b_4d, eff_valid, w_3d, fm8_tn, f_explicit_4d, ridge, is_3d


def causal_factor_residualized_targets_fp64(
    raw_returns: Tensor,
    factor_loadings: Tensor,
    *,
    factor_returns: Tensor | None = None,
    fm8_partition_id: Tensor | None = None,
    valid_mask: Tensor | None = None,
    era_tag: Tensor | None = None,
    sample_weights: Tensor | None = None,
    ridge_lambda: float = 1e-6,
    matured_at_ts_ns: Tensor | None = None,
    decision_cutoff_ts_ns: int | Tensor | None = None,
    is_inference: bool = False,
    return_details: bool = False,
    backend: BackendMode = "auto",
    check_finite: bool = True,
) -> Tensor | FactorResidualTargetsResult:
    """Compute exact ``FM-8``-isolated causal factor-residualized targets ``e = r - B_t f`` in FP64.

    Supports 2D ``raw_returns [N, H]`` or 3D ``[T, N, H]`` with strictly causal ``factor_loadings``
    ``B_t`` (``[N, K]``, ``[T, N, K]``, ``[N, H, K]``, or ``[T, N, H, K]``):
    - If ``factor_returns`` is provided (``[K, H]``, ``[T, K, H]``, ``[N, K, H]``, or
      ``[T, N, K, H]``): computes exact ``FP64`` ``e = r - B_t @ f`` with zero cross-market bleed.
    - If ``factor_returns is None``: solves strictly ``FM-8``-isolated per-``(t, h, partition)``
      ``FP64`` Ridge/WLS via equilibrated Cholesky when well-conditioned or exact augmented /
      column-equilibrated ``FP64`` SVD otherwise (identical on CPU & CUDA, including rank-deficient
      and mixed-scale designs).
    - Fails closed if ``is_inference=True`` (realized targets are forbidden at inference!) or if
      any active label is immature (``matured_at_ts_ns > decision_cutoff_ts_ns``).
    - Executes under ``torch.no_grad()`` identically on CPU and CUDA (offline training target op).
    """
    if not isinstance(return_details, bool):
        raise TypeError("return_details must be strict bool")
    r_3d, b_4d, eff_valid, w_3d, fm8_tn, f_explicit_4d, ridge, is_3d = (
        _prepare_factor_targets_inputs(
            raw_returns,
            factor_loadings,
            factor_returns=factor_returns,
            fm8_partition_id=fm8_partition_id,
            valid_mask=valid_mask,
            era_tag=era_tag,
            sample_weights=sample_weights,
            ridge_lambda=ridge_lambda,
            matured_at_ts_ns=matured_at_ts_ns,
            decision_cutoff_ts_ns=decision_cutoff_ts_ns,
            is_inference=is_inference,
            check_finite=check_finite,
        )
    )
    dev = r_3d.device
    eff_backend = _resolve_backend(backend, dev)
    t_len, n_assets, n_h = r_3d.shape

    with torch.no_grad():
        run_on_cpu = eff_backend == "cpu" and dev.type != "cpu"
        work_dev = torch.device("cpu") if run_on_cpu else dev

        r64 = torch.where(eff_valid, r_3d.detach().to(torch.float64), 0.0).to(work_dev)
        b64 = torch.where(eff_valid.unsqueeze(-1), b_4d.detach().to(torch.float64), 0.0).to(
            work_dev
        )
        v_w = eff_valid.to(work_dev)
        w_w = w_3d.detach().to(work_dev)
        fm8_w = fm8_tn.to(work_dev)

        factor_returns_hat: Tensor | None = None
        if t_len == 0 or n_assets == 0 or n_h == 0:
            factor_comp = torch.zeros((t_len, n_assets, n_h), dtype=torch.float64, device=work_dev)
        elif f_explicit_4d is not None:
            # .detach() is mandatory: Tensor.to() on same device/dtype is a no-op inside no_grad()
            f64 = f_explicit_4d.detach().to(device=work_dev, dtype=torch.float64)
            f64_m = torch.where(v_w.unsqueeze(2), f64, 0.0)
            factor_comp = torch.einsum("tnhk,tnkh->tnh", b64, f64_m)
            factor_comp = torch.where(v_w, factor_comp, 0.0) + 0.0
            factor_returns_hat = f64
        else:
            factor_comp = torch.zeros((t_len, n_assets, n_h), dtype=torch.float64, device=work_dev)
            # Check if FM-8 partition assignments are static across t (fast batched path!)
            is_static_fm8 = t_len <= 1 or bool((fm8_w == fm8_w[0:1]).all().item())
            if is_static_fm8:
                fm8_0 = fm8_w[0]
                parts = torch.unique(fm8_0[fm8_0 > ERA_ABSENT], sorted=True)
                f_hat_list: list[Tensor] = []
                for p_id in parts.tolist():
                    cols = torch.nonzero(fm8_0 == p_id, as_tuple=False).squeeze(-1)
                    fc_p, fhat_p = _solve_ridge_wls_partition_fp64(
                        r64.index_select(1, cols),
                        b64.index_select(1, cols),
                        v_w.index_select(1, cols),
                        w_w.index_select(1, cols),
                        ridge,
                        check_finite=check_finite,
                    )
                    factor_comp[:, cols, :] = fc_p
                    f_hat_list.append(fhat_p)
                if len(f_hat_list) == 1:
                    factor_returns_hat = f_hat_list[0].transpose(-1, -2)  # [T, K, H]
                elif len(f_hat_list) > 1:
                    factor_returns_hat = torch.stack(f_hat_list, dim=1).transpose(
                        -1, -2
                    )  # [T, P, K, H]
            else:
                for t in range(t_len):
                    fm8_t = fm8_w[t]
                    parts = torch.unique(fm8_t[fm8_t > ERA_ABSENT], sorted=True)
                    for p_id in parts.tolist():
                        cols = torch.nonzero(fm8_t == p_id, as_tuple=False).squeeze(-1)
                        fc_p, _ = _solve_ridge_wls_partition_fp64(
                            r64[t : t + 1].index_select(1, cols),
                            b64[t : t + 1].index_select(1, cols),
                            v_w[t : t + 1].index_select(1, cols),
                            w_w[t : t + 1].index_select(1, cols),
                            ridge,
                            check_finite=check_finite,
                        )
                        factor_comp[t : t + 1, cols, :] = fc_p

        residuals = torch.where(v_w, r64 - factor_comp, 0.0) + 0.0
        if check_finite and residuals.numel() > 0:
            if not bool(torch.isfinite(factor_comp).all().item()) or not bool(
                torch.isfinite(residuals).all().item()
            ):
                raise ValueError(
                    "causal_factor_residualized_targets_fp64 overflowed IEEE FP64 finite range"
                )
            if (
                f_explicit_4d is None
                and factor_returns_hat is not None
                and not bool(torch.isfinite(factor_returns_hat).all().item())
            ):
                raise ValueError(
                    "causal_factor_residualized_targets_fp64 produced non-finite factor_returns_hat"
                )
        residuals_out = residuals.to(dev)
        if not return_details:
            return residuals_out if is_3d else residuals_out.squeeze(0)

        # Scale-equivariant uncentered energy ratio E[r^2] / E[e^2] (exact across 1e-300..1e300!)
        cnt_th = v_w.sum(dim=1).to(torch.float64)  # [T, H]
        has_th = cnt_th > 0.0
        if n_assets > 0:
            m_th = torch.maximum(r64.abs(), residuals.abs()).amax(dim=1)  # [T, H]
        else:
            m_th = torch.zeros((t_len, n_h), dtype=torch.float64, device=work_dev)
        pos_m = has_th & (m_th > 0.0)
        safe_m = torch.where(pos_m, m_th, 1.0).unsqueeze(1)
        rs = r64 / safe_m
        es = residuals / safe_m
        ms_r = torch.where(v_w, rs * rs, 0.0).sum(dim=1) / cnt_th.clamp(min=1.0)
        ms_e = torch.where(v_w, es * es, 0.0).sum(dim=1) / cnt_th.clamp(min=1.0)
        safe_mse = torch.where(ms_e > 0.0, ms_e, 1.0)
        safe_msr = torch.where(ms_r > 0.0, ms_r, 1.0)
        snr_gain = torch.where(pos_m & (ms_e > 0.0), ms_r / safe_mse, 1.0)
        f_share = torch.where(
            pos_m & (ms_r > 0.0), (1.0 - ms_e / safe_msr).clamp(min=0.0, max=1.0), 0.0
        )

        fc_out = factor_comp.to(dev)
        vm_out = eff_valid
        fhat_out = factor_returns_hat.to(dev) if factor_returns_hat is not None else None
        if not is_3d:
            residuals_out = residuals_out.squeeze(0)
            fc_out = fc_out.squeeze(0)
            vm_out = vm_out.squeeze(0)
            f_share = f_share.squeeze(0)
            snr_gain = snr_gain.squeeze(0)
            if fhat_out is not None and fhat_out.shape[0] == 1:
                fhat_out = fhat_out.squeeze(0)

    return FactorResidualTargetsResult(
        residual_targets=residuals_out,
        factor_component=fc_out,
        factor_returns_hat=fhat_out,
        effective_valid_mask=vm_out,
        factor_var_share=f_share.to(dev),
        snr_gain_ratio=snr_gain.to(dev),
    )


def causal_factor_residualized_targets_fp64_reference(
    raw_returns: Tensor,
    factor_loadings: Tensor,
    *,
    factor_returns: Tensor | None = None,
    fm8_partition_id: Tensor | None = None,
    valid_mask: Tensor | None = None,
    era_tag: Tensor | None = None,
    sample_weights: Tensor | None = None,
    ridge_lambda: float = 1e-6,
    matured_at_ts_ns: Tensor | None = None,
    decision_cutoff_ts_ns: int | Tensor | None = None,
    is_inference: bool = False,
    check_finite: bool = True,
) -> Tensor:
    """Independent pure-NumPy per-(t, partition, h) FP64 oracle for factor-residualized targets."""
    r_3d, b_4d, eff_valid, w_3d, fm8_tn, f_explicit_4d, ridge, is_3d = (
        _prepare_factor_targets_inputs(
            raw_returns,
            factor_loadings,
            factor_returns=factor_returns,
            fm8_partition_id=fm8_partition_id,
            valid_mask=valid_mask,
            era_tag=era_tag,
            sample_weights=sample_weights,
            ridge_lambda=ridge_lambda,
            matured_at_ts_ns=matured_at_ts_ns,
            decision_cutoff_ts_ns=decision_cutoff_ts_ns,
            is_inference=is_inference,
            check_finite=check_finite,
        )
    )
    r_np = r_3d.detach().cpu().to(torch.float64).numpy()
    b_np = b_4d.detach().cpu().to(torch.float64).numpy()
    v_np = eff_valid.detach().cpu().numpy()
    w_np = w_3d.detach().cpu().to(torch.float64).numpy()
    fm8_np = fm8_tn.detach().cpu().numpy()
    t_len, n_assets, n_h = r_np.shape
    k_fac = b_np.shape[-1]

    out = np.zeros((t_len, n_assets, n_h), dtype=np.float64)
    if f_explicit_4d is not None:
        f_np = f_explicit_4d.detach().cpu().to(torch.float64).numpy()
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            for t in range(t_len):
                for i in range(n_assets):
                    for h in range(n_h):
                        if v_np[t, i, h]:
                            out[t, i, h] = r_np[t, i, h] - float(
                                np.dot(b_np[t, i, h], f_np[t, i, :, h])
                            )
    else:
        sqrt_lam = math.sqrt(ridge) if ridge > 0.0 else 0.0
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            for t in range(t_len):
                parts = sorted({int(p) for p in fm8_np[t] if int(p) > ERA_ABSENT})
                for p_id in parts:
                    cols = np.flatnonzero(fm8_np[t] == p_id)
                    for h in range(n_h):
                        act = cols[v_np[t, cols, h]]
                        if act.size == 0 or k_fac == 0:
                            continue
                        bm = b_np[t, act, h, :]
                        rm = r_np[t, act, h]
                        wm = w_np[t, act, h]
                        if float(np.sum(wm)) <= 0.0:
                            out[t, act, h] = rm
                            continue
                        sw = np.sqrt(np.maximum(wm, 0.0))
                        a_mat = bm * sw[:, None]
                        y_vec = rm * sw
                        if check_finite and (
                            not bool(np.all(np.isfinite(a_mat)))
                            or not bool(np.all(np.isfinite(y_vec)))
                        ):
                            raise ValueError(
                                "Weighted design B * sqrt(w) or target r * sqrt(w) overflowed "
                                "IEEE FP64 finite range"
                            )
                        if ridge > 0.0:
                            m_aug = np.vstack([a_mat, sqrt_lam * np.eye(k_fac, dtype=np.float64)])
                            y_aug = np.concatenate([y_vec, np.zeros(k_fac, dtype=np.float64)])
                            f_hat = _numpy_svd_equilibrated_lstsq_fp64(m_aug, y_aug)
                        else:
                            f_hat = _numpy_svd_equilibrated_lstsq_fp64(a_mat, y_vec)
                        out[t, act, h] = rm - bm @ f_hat

    if check_finite and out.size > 0 and not bool(np.all(np.isfinite(out))):
        raise ValueError(
            "causal_factor_residualized_targets_fp64_reference overflowed IEEE FP64 finite range"
        )

    res = torch.from_numpy(out)
    return res if is_3d else res.squeeze(0)


# ---------------------------------------------------------------------------
# 3B. Analytic Total-Return 19Q Quantile Reconstruction (Weapon #6 + B7 Calibration)
# ---------------------------------------------------------------------------


def _broadcast_factor_cov_and_mean(
    lead_shape: tuple[int, ...],
    b_loadings: Tensor,
    factor_cov: Tensor,
    factor_mean: Tensor | None,
    valid_r: Tensor,
    *,
    check_finite: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    """Broadcast ``factor_loadings [..., K]``, ``factor_cov [..., K, K]``, ``factor_mean [..., K]``.

    Returns flattened ``(b_rk [R, K], sigma_f [R], mu_f [R])`` in exact ``FP64`` after
    fail-closed symmetry and positive-semidefiniteness verification of ``factor_cov``.
    """
    k_fac = int(b_loadings.shape[-1])
    if factor_cov.ndim < 2 or tuple(factor_cov.shape[-2:]) != (k_fac, k_fac):
        raise ValueError(
            f"factor_cov trailing shape must be ({k_fac}, {k_fac}), got {tuple(factor_cov.shape)}"
        )

    # Broadcast factor_loadings to (*lead_shape, K)
    if tuple(b_loadings.shape[:-1]) == lead_shape:
        b_exp = b_loadings
    elif (
        len(lead_shape) >= 2
        and b_loadings.ndim == len(lead_shape)
        and tuple(b_loadings.shape[:-1]) == lead_shape[:-1]
    ):
        b_exp = b_loadings.unsqueeze(-2).expand(*lead_shape, k_fac)
    else:
        try:
            b_exp = b_loadings.expand(*lead_shape, k_fac)
        except RuntimeError as exc:
            raise ValueError(
                f"factor_loadings shape {tuple(b_loadings.shape)} cannot broadcast to "
                f"{(*lead_shape, k_fac)}"
            ) from exc

    # Validate symmetry & PSD per unbroadcast matrix using purely scale-relative tolerances!
    cov64 = factor_cov.to(torch.float64)
    if cov64.numel() > 0:
        with torch.no_grad():
            sym_diff = (cov64 - cov64.transpose(-1, -2)).abs().amax(dim=(-2, -1))
            cov_scale = cov64.abs().amax(dim=(-2, -1))
            bad_sym = (cov_scale > 0.0) & (sym_diff > 1e-6 * cov_scale)
            if bool(bad_sym.any().item()):
                worst = float(sym_diff[bad_sym].max().item())
                raise ValueError(
                    f"factor_cov must be symmetric; max |Sigma - Sigma^T| = {worst:.3e}"
                )
        cov64_sym = 0.5 * (cov64 + cov64.transpose(-1, -2))
        with torch.no_grad():
            eigs = torch.linalg.eigvalsh(cov64_sym)
            min_eig_t = eigs.amin(dim=-1)
            max_eig_t = eigs.amax(dim=-1)
            spec_rad_t = eigs.abs().amax(dim=-1)
            bad_psd = ((max_eig_t <= 0.0) & (min_eig_t < 0.0)) | (min_eig_t < -1e-8 * spec_rad_t)
            if bool(bad_psd.any().item()):
                worst_eig = float(min_eig_t[bad_psd].min().item())
                raise ValueError(
                    f"factor_cov must be positive semidefinite; min_eig = {worst_eig:.3e}"
                )
    else:
        cov64_sym = cov64

    # Broadcast factor_cov to (*lead_shape, K, K)
    cov_lead = tuple(cov64_sym.shape[:-2])
    if cov_lead == lead_shape:
        cov_exp = cov64_sym
    elif len(cov_lead) == 0:
        cov_exp = cov64_sym.view(*((1,) * len(lead_shape)), k_fac, k_fac).expand(
            *lead_shape, k_fac, k_fac
        )
    elif len(cov_lead) == 1 and len(lead_shape) >= 2 and cov_lead[0] == lead_shape[-1]:
        cov_exp = cov64_sym.view(*((1,) * (len(lead_shape) - 1)), lead_shape[-1], k_fac, k_fac)
        cov_exp = cov_exp.expand(*lead_shape, k_fac, k_fac)
    elif len(cov_lead) == 2 and len(lead_shape) == 3 and cov_lead == (lead_shape[0], lead_shape[2]):
        cov_exp = cov64_sym.unsqueeze(1).expand(*lead_shape, k_fac, k_fac)
    else:
        try:
            cov_exp = cov64_sym.expand(*lead_shape, k_fac, k_fac)
        except RuntimeError as exc:
            raise ValueError(
                f"factor_cov shape {tuple(factor_cov.shape)} cannot broadcast to "
                f"{(*lead_shape, k_fac, k_fac)}"
            ) from exc

    r_total = 1
    for s in lead_shape:
        r_total *= int(s)

    b64_raw = b_exp.to(torch.float64).reshape(r_total, k_fac)
    if check_finite:
        bad_b = valid_r.unsqueeze(-1) & (~torch.isfinite(b64_raw))
        if bad_b.numel() > 0 and bool(bad_b.any().item()):
            raise ValueError("Non-finite (NaN/Inf) value in active factor_loadings")
    # Zero out inactive/ERA_ABSENT rows BEFORE bmm so inactive NaN/Inf can never poison bmm!
    b64_rk = torch.where(valid_r.unsqueeze(-1), b64_raw, 0.0)
    cov_rkk = cov_exp.reshape(r_total, k_fac, k_fac)

    cb = torch.bmm(cov_rkk, b64_rk.unsqueeze(-1)).squeeze(-1)
    f_var = (b64_rk * cb).sum(dim=-1)
    act_f_var = torch.where(valid_r, f_var, 0.0)
    if check_finite and act_f_var.numel() > 0 and not bool(torch.isfinite(act_f_var).all().item()):
        raise ValueError("Quadratic form B_t Sigma_f B_t^T overflowed IEEE FP64 finite range")
    if act_f_var.numel() > 0:
        with torch.no_grad():
            cov_max_r = (
                cov_rkk.abs().amax(dim=(-2, -1)) if k_fac > 0 else torch.zeros_like(act_f_var)
            )
            b_norm_sq = (b64_rk * b64_rk).sum(dim=-1)
            qf_tol = 1e-8 * float(max(k_fac, 1)) * b_norm_sq * cov_max_r
            bad_qf = valid_r & (act_f_var < -qf_tol)
            if bool(bad_qf.any().item()):
                worst_qf = float(act_f_var[bad_qf].min().item())
                raise ValueError(f"Negative quadratic form B_t Sigma_f B_t^T = {worst_qf:.3e}")
    sigma_f = torch.where(valid_r, _safe_sqrt_fp64(act_f_var), 0.0)

    if factor_mean is None:
        mu_f = torch.zeros(r_total, dtype=torch.float64, device=b64_rk.device)
    else:
        fm = _assert_ieee_fp32_or_fp64_tensor(factor_mean, "factor_mean")
        if fm.ndim < 1 or int(fm.shape[-1]) != k_fac:
            raise ValueError(f"factor_mean last dim must be K={k_fac}, got {tuple(fm.shape)}")
        fm_lead = tuple(fm.shape[:-1])
        if fm_lead == lead_shape:
            fm_exp = fm
        elif len(fm_lead) == 0:
            fm_exp = fm.view(*((1,) * len(lead_shape)), k_fac).expand(*lead_shape, k_fac)
        elif len(fm_lead) == 1 and len(lead_shape) >= 2 and fm_lead[0] == lead_shape[-1]:
            fm_exp = fm.view(*((1,) * (len(lead_shape) - 1)), lead_shape[-1], k_fac).expand(
                *lead_shape, k_fac
            )
        elif (
            len(fm_lead) == 2 and len(lead_shape) == 3 and fm_lead == (lead_shape[0], lead_shape[2])
        ):
            fm_exp = fm.unsqueeze(1).expand(*lead_shape, k_fac)
        else:
            try:
                fm_exp = fm.expand(*lead_shape, k_fac)
            except RuntimeError as exc:
                raise ValueError(
                    f"factor_mean shape {tuple(fm.shape)} cannot broadcast to "
                    f"{(*lead_shape, k_fac)}"
                ) from exc
        fm64 = torch.where(
            valid_r.unsqueeze(-1), fm_exp.to(torch.float64).reshape(r_total, k_fac), 0.0
        )
        mu_f = torch.where(valid_r, (b64_rk * fm64).sum(dim=-1), 0.0)
        if check_finite and mu_f.numel() > 0 and not bool(torch.isfinite(mu_f).all().item()):
            raise ValueError("Factor mean shift B_t mu_f overflowed IEEE FP64 finite range")

    return b64_rk, sigma_f, mu_f


def _solve_19q_exact_conv_centered_torch_fp64(
    q_r19: Tensor,
    sigma_f: Tensor,
    valid_r: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Solve centered Gaussian-mixture CDF inversion ``x_c = x - q_ref - mu_f`` in exact FP64."""
    r_total = int(q_r19.shape[0])
    dev = q_r19.device
    taus, omega, z_grid = _get_19q_constants(dev)

    q_clean = torch.where(valid_r.unsqueeze(-1), q_r19, 0.0)
    q_ref = q_clean[:, 9]  # median atom: exact element so point mass has literal 0.0 span
    q_c = q_clean - q_ref.unsqueeze(-1)
    mu_c = (q_c * omega.unsqueeze(0)).sum(dim=-1)

    qc_min = q_c.amin(dim=-1)
    qc_max = q_c.amax(dim=-1)
    span = (qc_max - qc_min).clamp(min=0.0)
    is_zero_f = sigma_f <= (1e-15 * span).clamp(min=0.0)
    safe_std = torch.where(is_zero_f, 1.0, sigma_f)

    lo = (qc_min - 8.0 * safe_std).unsqueeze(-1).expand(r_total, NUM_CANONICAL_QUANTILES).clone()
    hi = (qc_max + 8.0 * safe_std).unsqueeze(-1).expand(r_total, NUM_CANONICAL_QUANTILES).clone()
    x = mu_c.unsqueeze(-1) + safe_std.unsqueeze(-1) * z_grid.unsqueeze(0)
    x = x.clamp(min=lo + 1e-12 * (hi - lo), max=hi - 1e-12 * (hi - lo))

    inv_std = (1.0 / safe_std).view(r_total, 1, 1)
    q_atoms = q_c.unsqueeze(1)  # [R, 1, 19]
    w_row = omega.view(1, 1, NUM_CANONICAL_QUANTILES)
    active_solve = valid_r & (~is_zero_f)
    safe_std_col = safe_std.unsqueeze(-1)

    for _ in range(56):
        u = (x.unsqueeze(-1) - q_atoms) * inv_std  # [R, 19, 19]
        cdf = (w_row * 0.5 * torch.erfc(-u * _INV_SQRT2_FP64)).sum(dim=-1)
        err = cdf - taus.unsqueeze(0)
        scale_x = torch.maximum(x.abs(), safe_std_col)
        done = (err.abs() <= 1e-15) | ((hi - lo) <= 1e-14 * scale_x)
        # Early exit BEFORE updating x so exact roots are never overwritten!
        if not bool((active_solve.unsqueeze(-1) & (~done)).any().item()):
            break
        pdf = (w_row * _INV_SQRT2PI_FP64 * torch.exp(-0.5 * u * u) * inv_std).sum(dim=-1)
        lo = torch.where((~done) & (err < 0.0), x, lo)
        hi = torch.where((~done) & (err > 0.0), x, hi)
        mid = 0.5 * (lo + hi)
        x_new = x - err / pdf.clamp(min=1e-300)
        use_newton = (pdf > 1e-300) & (x_new > lo) & (x_new < hi)
        x_step = torch.where(use_newton, x_new, mid)
        x = torch.where(done, x, x_step)

    x_c = torch.where(valid_r.unsqueeze(-1), torch.where(is_zero_f.unsqueeze(-1), q_c, x), 0.0)
    return x_c, q_ref, is_zero_f


class _ExactConv19QFn(torch.autograd.Function):
    """Differentiable centered 19Q Gaussian-mixture CDF inversion with exact IFT backward.

    Uses fused Triton ``tl.float64`` forward on CUDA (or vectorized Torch FP64 on CPU) and
    computes exact Implicit Function Theorem derivatives stabilized via ``log_omega - 0.5*u^2``
    softmax in upward ``FP64`` identically on CPU & CUDA, guarded by V15 #1934 backward checks.
    """

    @staticmethod
    def forward(
        ctx: Any,
        q_r19: Tensor,
        mu_f: Tensor,
        sigma_f: Tensor,
        valid_r: Tensor,
        use_triton_cuda: bool,
        run_on_cpu: bool,
    ) -> Tensor:
        r_total = int(q_r19.shape[0])
        dev = q_r19.device
        with torch.no_grad():
            q_clean = torch.where(valid_r.unsqueeze(-1), q_r19, 0.0)
            q_ref = q_clean[:, 9]
            q_c = q_clean - q_ref.unsqueeze(-1)
            span = (q_c.amax(dim=-1) - q_c.amin(dim=-1)).clamp(min=0.0)
            is_zero_f = sigma_f <= (1e-15 * span).clamp(min=0.0)

            if use_triton_cuda and _HAS_TRITON and dev.type == "cuda":
                taus, omega, z_grid = _get_19q_constants(dev)
                x_c = torch.empty(
                    (r_total, NUM_CANONICAL_QUANTILES), dtype=torch.float64, device=dev
                )
                block_r = 64
                grid = ((r_total + block_r - 1) // block_r, NUM_CANONICAL_QUANTILES)
                _reconstruct_19q_exact_conv_fp64_kernel[grid](
                    q_clean.contiguous(),
                    sigma_f.contiguous(),
                    valid_r.to(torch.uint8).contiguous(),
                    taus,
                    omega,
                    z_grid,
                    x_c,
                    r_total,
                    _f64_to_i64_bits(_INV_SQRT2_FP64),
                    _f64_to_i64_bits(_INV_SQRT2PI_FP64),
                    BLOCK_R=block_r,
                    num_warps=2,
                    num_stages=2,
                    enable_reflect_ftz=False,
                )
            elif run_on_cpu and dev.type != "cpu":
                x_c_cpu, _, _ = _solve_19q_exact_conv_centered_torch_fp64(
                    q_clean.cpu(), sigma_f.cpu(), valid_r.cpu()
                )
                x_c = x_c_cpu.to(dev)
            else:
                x_c, _, _ = _solve_19q_exact_conv_centered_torch_fp64(q_clean, sigma_f, valid_r)

            out = torch.where(
                valid_r.unsqueeze(-1),
                torch.where(is_zero_f.unsqueeze(-1), q_clean, q_ref.unsqueeze(-1) + x_c)
                + mu_f.unsqueeze(-1),
                0.0,
            )
            out = out + 0.0
        ctx.save_for_backward(q_c, x_c, sigma_f, valid_r, is_zero_f)
        return out

    @staticmethod
    def backward(
        ctx: Any, grad_out: Tensor
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None, None, None, None]:
        assert_strict_ieee_fp32_runtime(grad_out.device)
        if grad_out.dtype != torch.float64:
            raise TypeError(
                "grad_output violates V15 #1934 strict IEEE FP64 policy: "
                f"expected torch.float64, got {grad_out.dtype}"
            )
        q_c, x_c, sigma_f, valid_r, is_zero_f = ctx.saved_tensors
        g_clean = torch.where(valid_r.unsqueeze(-1), grad_out, 0.0)  # [R, 19]

        need_q, need_mu, need_sig = ctx.needs_input_grad[0:3]
        grad_mu = g_clean.sum(dim=-1) if need_mu else None

        if not (need_q or need_sig):
            return None, grad_mu, None, None, None, None

        _, omega, _ = _get_19q_constants(grad_out.device)
        log_w = torch.log(omega).view(1, 1, NUM_CANONICAL_QUANTILES)
        safe_std = torch.where(valid_r & (~is_zero_f), sigma_f, 1.0)
        # Centered difference (x_c - q_c) avoids cancellation even for |q_ref| >> sigma_f!
        u = (x_c.unsqueeze(-1) - q_c.unsqueeze(1)) / safe_std.view(-1, 1, 1)  # [R, 19, 19]
        p_jk = torch.softmax(log_w - 0.5 * u * u, dim=-1)  # [R, 19, 19]

        grad_q: Tensor | None = None
        if need_q:
            dq_conv = torch.bmm(g_clean.unsqueeze(1), p_jk).squeeze(1)  # [R, 19]
            grad_q = torch.where(
                valid_r.unsqueeze(-1),
                torch.where(is_zero_f.unsqueeze(-1), g_clean, dq_conv),
                0.0,
            )

        grad_sig: Tensor | None = None
        if need_sig:
            dx_dsig = (p_jk * u).sum(dim=-1)  # [R, 19]
            dsig = (g_clean * dx_dsig).sum(dim=-1)  # [R]
            grad_sig = torch.where(valid_r & (~is_zero_f), dsig, 0.0)

        return grad_q, grad_mu, grad_sig, None, None, None


def _reconstruct_19q_variance_scale_fp64(
    q_r19: Tensor,
    mu_f: Tensor,
    sigma_f: Tensor,
    valid_r: Tensor,
    *,
    eps_fp64: float,
) -> Tensor:
    """Recentered scale-equivariant FP64 variance-scaling 19Q reconstruction."""
    dev = q_r19.device
    _, omega, z_grid = _get_19q_constants(dev)

    q_clean = torch.where(valid_r.unsqueeze(-1), q_r19, 0.0)
    q_ref = q_clean[:, 9]
    q_c = q_clean - q_ref.unsqueeze(-1)
    mu_c = (q_c * omega.unsqueeze(0)).sum(dim=-1)  # [R]
    dq = q_c - mu_c.unsqueeze(-1)  # [R, 19]

    q_min = q_clean.amin(dim=-1)
    q_max = q_clean.amax(dim=-1)
    q_span = (q_max - q_min).clamp(min=0.0)
    q_mag = torch.maximum(q_min.abs(), q_max.abs())

    var_e = (omega.unsqueeze(0) * dq * dq).sum(dim=-1) / _STD_NORMAL_19Q_QUAD_VAR_FP64
    var_thresh = float(eps_fp64) * (sigma_f * sigma_f)
    # Require genuine non-zero quantile span above FP64 rounding so point-mass [c]*19 uses z_grid!
    has_idio_spread = (q_span > 1e-15 * q_mag) & (var_e > 0.0) & (var_e > var_thresh)
    scale_ratio = torch.sqrt(1.0 + (sigma_f * sigma_f) / torch.where(has_idio_spread, var_e, 1.0))
    center = q_ref + mu_c + mu_f
    q_scaled = center.unsqueeze(-1) + dq * scale_ratio.unsqueeze(-1)
    q_point = center.unsqueeze(-1) + sigma_f.unsqueeze(-1) * z_grid.unsqueeze(0)
    q_tot = torch.where(has_idio_spread.unsqueeze(-1), q_scaled, q_point)
    q_tot = torch.cummax(q_tot, dim=-1).values
    return torch.where(valid_r.unsqueeze(-1), q_tot, 0.0) + 0.0


def _prepare_reconstruct_19q_inputs(
    idio_quantiles_19: Tensor,
    factor_loadings: Tensor,
    factor_cov: Tensor,
    *,
    factor_mean: Tensor | None,
    valid_mask: Tensor | None,
    era_tag: Tensor | None,
    fm8_partition_id: Tensor | None,
    method: Reconstruct19QMethod,
    validate_monotonic_input: bool,
    eps_fp64: float,
    check_finite: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, tuple[int, ...]]:
    """Shared fail-closed validation for 19Q reconstruction primary and reference oracle."""
    idio_quantiles_19 = _assert_ieee_fp32_or_fp64_tensor(idio_quantiles_19, "idio_quantiles_19")
    factor_loadings = _assert_ieee_fp32_or_fp64_tensor(factor_loadings, "factor_loadings")
    factor_cov = _assert_ieee_fp32_or_fp64_tensor(factor_cov, "factor_cov")
    if factor_mean is not None:
        factor_mean = _assert_ieee_fp32_or_fp64_tensor(factor_mean, "factor_mean")
    assert_strict_ieee_fp32_runtime(idio_quantiles_19.device)

    if method not in ("exact_convolution", "variance_scale"):
        raise ValueError(f"method must be 'exact_convolution' or 'variance_scale', got {method!r}")
    if not isinstance(validate_monotonic_input, bool) or not isinstance(check_finite, bool):
        raise TypeError("validate_monotonic_input and check_finite must be strict bool")
    _assert_positive_finite_float(eps_fp64, "eps_fp64", allow_zero=False)

    if idio_quantiles_19.ndim < 1 or int(idio_quantiles_19.shape[-1]) != NUM_CANONICAL_QUANTILES:
        raise ValueError(
            f"idio_quantiles_19 must have last dim == {NUM_CANONICAL_QUANTILES}, "
            f"got {tuple(idio_quantiles_19.shape)}"
        )

    dev = idio_quantiles_19.device
    _assert_same_device(
        [
            ("factor_loadings", factor_loadings),
            ("factor_cov", factor_cov),
            ("factor_mean", factor_mean),
            ("valid_mask", valid_mask),
            ("era_tag", era_tag),
            ("fm8_partition_id", fm8_partition_id),
        ],
        dev,
    )

    lead_shape = tuple(idio_quantiles_19.shape[:-1])
    eff_valid = torch.ones(lead_shape, dtype=torch.bool, device=dev)
    if valid_mask is not None:
        vm = _broadcast_mask_to_shape(valid_mask, lead_shape, "valid_mask", is_era=False)
        if vm is None:
            raise RuntimeError("Internal error: _broadcast_mask_to_shape returned None")
        eff_valid = eff_valid & vm
    if era_tag is not None:
        em = _broadcast_mask_to_shape(era_tag, lead_shape, "era_tag", is_era=True)
        if em is None:
            raise RuntimeError("Internal error: _broadcast_mask_to_shape returned None")
        eff_valid = eff_valid & em
    if fm8_partition_id is not None:
        fm8_m = _broadcast_mask_to_shape(
            fm8_partition_id, lead_shape, "fm8_partition_id", is_era=True
        )
        if fm8_m is None:
            raise RuntimeError("Internal error: _broadcast_mask_to_shape returned None")
        eff_valid = eff_valid & fm8_m

    r_total = 1
    for s in lead_shape:
        r_total *= int(s)

    q_r19 = idio_quantiles_19.to(torch.float64).reshape(r_total, NUM_CANONICAL_QUANTILES)
    valid_r = eff_valid.reshape(r_total)

    if check_finite:
        bad_q = valid_r.unsqueeze(-1) & (~torch.isfinite(q_r19))
        if bad_q.numel() > 0 and bool(bad_q.any().item()):
            raise ValueError("Non-finite (NaN/Inf) value in active idio_quantiles_19")
        if factor_cov.numel() > 0 and not bool(torch.isfinite(factor_cov).all().item()):
            raise ValueError("Non-finite (NaN/Inf) value in factor_cov")
        if factor_mean is not None and factor_mean.numel() > 0:
            if not bool(torch.isfinite(factor_mean).all().item()):
                raise ValueError("Non-finite (NaN/Inf) value in factor_mean")

    if validate_monotonic_input and r_total > 0:
        with torch.no_grad():
            q_safe_chk = torch.where(valid_r.unsqueeze(-1), q_r19, 0.0)
            diffs = q_safe_chk[:, 1:] - q_safe_chk[:, :-1]
            row_scale = q_safe_chk.abs().max(dim=-1, keepdim=True).values
            tol = 1e-12 * row_scale
            crossing = valid_r.unsqueeze(-1) & (diffs < -tol)
            if bool(crossing.any().item()):
                raise ValueError(
                    "Non-monotonic crossing detected in active idio_quantiles_19 "
                    "(expected q[..., k+1] >= q[..., k])"
                )

    _, sigma_f, mu_f = _broadcast_factor_cov_and_mean(
        lead_shape,
        factor_loadings,
        factor_cov,
        factor_mean,
        valid_r,
        check_finite=check_finite,
    )
    return q_r19, mu_f, sigma_f, valid_r, lead_shape


def reconstruct_total_19q_from_idio_fp64(
    idio_quantiles_19: Tensor,
    factor_loadings: Tensor,
    factor_cov: Tensor,
    *,
    factor_mean: Tensor | None = None,
    valid_mask: Tensor | None = None,
    era_tag: Tensor | None = None,
    fm8_partition_id: Tensor | None = None,
    method: Reconstruct19QMethod = "exact_convolution",
    validate_monotonic_input: bool = True,
    eps_fp64: float = 1e-12,
    backend: BackendMode = "auto",
    check_finite: bool = True,
) -> Tensor:
    """Reconstruct calibrated total-return 19Q quantiles from idio 19Q + causal factor risk.

    Convolves each row's 19 idiosyncratic quantiles (``[..., 19]`` on ``CANONICAL_QUANTILE_LEVELS``)
    with causal factor predictive mean ``B_t @ mu_f`` and causal factor standard deviation
    ``sqrt(B_t Sigma_f B_t^T)`` in exact ``FP64`` without double-counting variance, preserving
    ``picp_90 == 0.90`` calibration and strict quantile monotonicity across all 19 quantiles.
    Differentiable identically on CPU and CUDA (exact Implicit Function Theorem backward for
    ``exact_convolution``), guarded by V15 #1934 backward runtime and dtype checks.
    """
    q_r19, mu_f, sigma_f, valid_r, lead_shape = _prepare_reconstruct_19q_inputs(
        idio_quantiles_19,
        factor_loadings,
        factor_cov,
        factor_mean=factor_mean,
        valid_mask=valid_mask,
        era_tag=era_tag,
        fm8_partition_id=fm8_partition_id,
        method=method,
        validate_monotonic_input=validate_monotonic_input,
        eps_fp64=eps_fp64,
        check_finite=check_finite,
    )
    dev = q_r19.device
    eff_backend = _resolve_backend(backend, dev)
    r_total = int(q_r19.shape[0])

    if r_total == 0:
        out_empty = (q_r19 * 0.0 + (mu_f * 0.0 + sigma_f * 0.0).unsqueeze(-1)).reshape(
            *lead_shape, NUM_CANONICAL_QUANTILES
        )
        return _attach_strict_ieee_backward_guard(out_empty, strict_fp32=False)

    run_on_cpu = eff_backend == "cpu" and dev.type != "cpu"
    if method == "exact_convolution":
        out_raw = _ExactConv19QFn.apply(
            q_r19,
            mu_f,
            sigma_f,
            valid_r,
            bool(eff_backend == "cuda" and _HAS_TRITON and dev.type == "cuda"),
            bool(run_on_cpu),
        )
        if not isinstance(out_raw, Tensor):
            raise RuntimeError(
                f"Internal error: _ExactConv19QFn returned {type(out_raw).__name__}, need Tensor"
            )
        out_r19 = torch.cummax(out_raw, dim=-1).values
        out_r19 = torch.where(valid_r.unsqueeze(-1), out_r19, 0.0) + 0.0
    elif run_on_cpu:
        out_r19 = _reconstruct_19q_variance_scale_fp64(
            q_r19.cpu(),
            mu_f.cpu(),
            sigma_f.cpu(),
            valid_r.cpu(),
            eps_fp64=float(eps_fp64),
        ).to(dev)
    else:
        out_r19 = _reconstruct_19q_variance_scale_fp64(
            q_r19,
            mu_f,
            sigma_f,
            valid_r,
            eps_fp64=float(eps_fp64),
        )

    if check_finite and out_r19.numel() > 0 and not bool(torch.isfinite(out_r19).all().item()):
        raise ValueError("reconstruct_total_19q_from_idio_fp64 overflowed IEEE FP64 finite range")
    out_full = out_r19.reshape(*lead_shape, NUM_CANONICAL_QUANTILES)
    return _attach_strict_ieee_backward_guard(out_full, strict_fp32=False)


def reconstruct_total_19q_from_idio_fp64_reference(
    idio_quantiles_19: Tensor,
    factor_loadings: Tensor,
    factor_cov: Tensor,
    *,
    factor_mean: Tensor | None = None,
    valid_mask: Tensor | None = None,
    era_tag: Tensor | None = None,
    fm8_partition_id: Tensor | None = None,
    method: Reconstruct19QMethod = "exact_convolution",
    validate_monotonic_input: bool = True,
    eps_fp64: float = 1e-12,
    check_finite: bool = True,
) -> Tensor:
    """Independent scalar FP64 bisection/analytic oracle for 19Q total-return reconstruction."""
    q_r19, mu_f, sigma_f, valid_r, lead_shape = _prepare_reconstruct_19q_inputs(
        idio_quantiles_19,
        factor_loadings,
        factor_cov,
        factor_mean=factor_mean,
        valid_mask=valid_mask,
        era_tag=era_tag,
        fm8_partition_id=fm8_partition_id,
        method=method,
        validate_monotonic_input=validate_monotonic_input,
        eps_fp64=eps_fp64,
        check_finite=check_finite,
    )
    r_total = int(q_r19.shape[0])
    q_np = q_r19.detach().cpu().numpy()
    sf_np = sigma_f.detach().cpu().numpy()
    mf_np = mu_f.detach().cpu().numpy()
    v_np = valid_r.detach().cpu().numpy()
    taus = _CANONICAL_TAUS_TUPLE
    omegas = _CANONICAL_OMEGA_TUPLE
    z_vals = [float(torch.special.ndtri(torch.tensor(t, dtype=torch.float64)).item()) for t in taus]

    out = np.zeros((r_total, NUM_CANONICAL_QUANTILES), dtype=np.float64)
    for r in range(r_total):
        if not v_np[r]:
            continue
        qr = q_np[r]
        sf = float(sf_np[r])
        mf = float(mf_np[r])
        q_ref = float(qr[9])
        qc = qr - q_ref
        mu_c = sum(omegas[k] * float(qc[k]) for k in range(NUM_CANONICAL_QUANTILES))
        q_min = float(np.min(qr))
        q_max = float(np.max(qr))
        span = max(q_max - q_min, 0.0)
        q_mag = max(abs(q_min), abs(q_max))
        if method == "variance_scale":
            var_e = (
                sum(
                    omegas[k] * ((float(qc[k]) - mu_c) ** 2) for k in range(NUM_CANONICAL_QUANTILES)
                )
                / _STD_NORMAL_19Q_QUAD_VAR_FP64
            )
            center = q_ref + mu_c + mf
            if span > 1e-15 * q_mag and var_e > 0.0 and var_e > float(eps_fp64) * (sf * sf):
                ratio = math.sqrt(1.0 + (sf * sf) / var_e)
                vals = [
                    center + (float(qc[k]) - mu_c) * ratio for k in range(NUM_CANONICAL_QUANTILES)
                ]
            else:
                vals = [center + sf * z_vals[k] for k in range(NUM_CANONICAL_QUANTILES)]
            out[r] = np.maximum.accumulate(np.asarray(vals, dtype=np.float64))
        else:
            if sf <= max(0.0, 1e-15 * span):
                out[r] = np.maximum.accumulate(qr + mf)
                continue
            qc_min = float(np.min(qc))
            qc_max = float(np.max(qc))
            for j, tau_j in enumerate(taus):
                lo = qc_min - 8.0 * sf
                hi = qc_max + 8.0 * sf
                for _ in range(80):
                    mid = 0.5 * (lo + hi)
                    cdf = sum(
                        omegas[k] * 0.5 * math.erfc(-(mid - float(qc[k])) / sf * _INV_SQRT2_FP64)
                        for k in range(NUM_CANONICAL_QUANTILES)
                    )
                    if cdf < tau_j:
                        lo = mid
                    else:
                        hi = mid
                out[r, j] = (q_ref + 0.5 * (lo + hi)) + mf
            out[r] = np.maximum.accumulate(out[r])

    if check_finite and out.size > 0 and not bool(np.all(np.isfinite(out))):
        raise ValueError(
            "reconstruct_total_19q_from_idio_fp64_reference overflowed IEEE FP64 finite range"
        )
    return torch.from_numpy(out).reshape(*lead_shape, NUM_CANONICAL_QUANTILES)
