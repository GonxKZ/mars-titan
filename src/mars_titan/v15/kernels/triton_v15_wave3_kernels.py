"""Bare-Metal Pure IEEE-754 ``FP32`` Triton Kernels for Wave-3 Architecture Primitives.

Implements fused forward + custom-autograd analytical backward GPU kernels targeting
**NVIDIA GB10 (`sm_121`)**, **RTX PRO 6000 Blackwell (`sm_120`)**, and **NVIDIA H100 (`sm_90`)**
with exact pure-IEEE ``FP32``/``FP64`` CPU fallbacks (`backend="auto" | "triton" | "cpu"`):

1. ``triton_hsr_norm_fp32`` (``HSRNorm``):
   Fused log-space Huber M-scale normalization (50%-breakdown outlier immunity up to ``FLT_MAX``,
   ``block_size in (1, 2)``, ``EraTag == -1`` zero-leak quarantine) + O(1)-memory IFT backward.
2. ``triton_conic_glu_fp32`` (``ConicGLU``):
   Fused globally-Lipschitz (``L = 1.099839... * tau``) scale-factored conic-gated FFN activation
   + overflow-free & cancellation-free analytical backward.
3. ``triton_bmdc_rope_fp32`` (``BMDCRoPE``):
   Fused 4-point Gauss-Hermite Bochner-Morlet dual-clock rotary embedding (pure real ``cos``/``sin``
   with zero ``complex*``, double-single Cody-Waite ``mod pi/2`` accurate to ``~1e-7`` over 100-year
   ``int64`` timelines, ``0.000e+00`` cross-asset bleed on 2D ``[N, D]`` panels) + backward.
4. ``triton_iso_mhc_mix_fp32`` (``ISOmHCResidual``):
   Fused consensus-preserving isometric Cayley ``S``-stream residual mixing (closed-form ``SO(3)``
   Rodrigues-Cayley fused register kernel for ``S == 4``, register FMA for small ``S < 16``, and
   tiled ``tl.dot(..., input_precision="ieee")`` for ``S >= 16``) + deterministic backward.
5. ``triton_cks_moe_gate_fp32`` & ``triton_cks_moe_route_weights_fp32`` (``CKSMoERouter``):
   Fused exact-``K``-sparse continuous threshold routing (``0.0000`` OOD leak, inline 128-bit
   canonical ``FM-8`` firewall with zero LUT H2D copies and ``0.000e+00`` cross-partition bleed)
   + deterministic analytical backward.

Absolute `#1934` Precision & Operational Invariants:
- Pure IEEE-754 ``torch.float32`` on GPU Triton (``tl.dot(..., input_precision="ieee")``, zero
  ``TF32``/``BF16``/``FP16``/``FP8``/``complex*``); upward ``FP64`` strictly for scalar stability
  and CPU/gradcheck fallbacks.
- Pure 9-knob PyTorch 2.14 ``fp32_precision='ieee'`` fail-closed runtime + backward guard with
  **ZERO** import-time knob mutations and **``cuda_init=False``** on virgin import.
- Zero CUDA host syncs (``set_sync_debug_mode("error")`` & ``ZeroSyncAndCuSolverDispatchGuard``
  clean), zero ``cuSOLVER`` calls, and full ``torch.cuda.CUDAGraph`` capture + zero-sync replay.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor
from torch.nn import functional as F

from mars_titan.ops.blackwell_async_concurrency import (
    assert_strict_ieee_fp32_runtime_policy,
    attach_strict_ieee_fp32_backward_guard,
)
from mars_titan.v15.tier_b.regime_killswitch_ttt import LEGAL_FM8_PARTITION_IDS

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

BackendMode = Literal["auto", "triton", "cpu"]
Wave3ArchName = Literal["sm_90", "sm_120", "sm_121"]

FM8_NUM_BUCKETS: int = 128
_NS_PER_DAY_I64: int = 86_400_000_000_000
_NS_PER_DAY_F64: float = 8.64e13
_BMDC_FIXED_EPOCH_DAYS_I64: int = 19_723  # 2024-01-01T00:00:00Z // 86_400_000_000_000
_SIGNED_INT_DTYPES: tuple[torch.dtype, ...] = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)

# 4-point Probabilists' Gauss-Hermite nodes and sqrt-weights (sum(w_k) == 1.0 exactly)
_GH4_NODE_OUTER: float = math.sqrt(3.0 + math.sqrt(6.0))
_GH4_NODE_INNER: float = math.sqrt(3.0 - math.sqrt(6.0))
_GH4_WEIGHT_OUTER: float = (3.0 - math.sqrt(6.0)) / 12.0
_GH4_WEIGHT_INNER: float = (3.0 + math.sqrt(6.0)) / 12.0
_GH4_NODES_TUPLE: tuple[float, float, float, float] = (
    -_GH4_NODE_OUTER,
    -_GH4_NODE_INNER,
    _GH4_NODE_INNER,
    _GH4_NODE_OUTER,
)
_GH4_SQRT_WEIGHTS_TUPLE: tuple[float, float, float, float] = (
    math.sqrt(_GH4_WEIGHT_OUTER),
    math.sqrt(_GH4_WEIGHT_INNER),
    math.sqrt(_GH4_WEIGHT_INNER),
    math.sqrt(_GH4_WEIGHT_OUTER),
)

# Exact 128-bit bitmask of canonical LEGAL_FM8_PARTITION_IDS (all 9 codes live in [17, 53])
_LEGAL_FM8_MASK_LO_INT: int = sum(1 << int(c) for c in LEGAL_FM8_PARTITION_IDS if 0 <= int(c) < 64)
_LEGAL_FM8_MASK_HI_INT: int = sum(
    1 << (int(c) - 64) for c in LEGAL_FM8_PARTITION_IDS if 64 <= int(c) < 128
)

# Per-device architecture string cache (populated lazily only when a CUDA tensor is processed)
_DEVICE_ARCH_CACHE: dict[int, Wave3ArchName] = {}
# CPU-only LUT caches (never allocated on CUDA; zero H2D copies)
_CPU_FM8_LUT_CACHE: tuple[Tensor, Tensor] | None = None
_CPU_ERA_LUT_CACHE: Tensor | None = None


@dataclass(frozen=True)
class Wave3ArchSpec:
    """Verified hardware specification for triple-target Wave-4 Triton compilation & tuning."""

    arch: Wave3ArchName
    name: str
    compute_capability: tuple[int, int]
    sm_count: int
    max_dynamic_smem_bytes: int
    bandwidth_gbs: float
    fp32_ieee_tflops: float
    l2_cache_mb: float


@dataclass(frozen=True)
class Wave3LaunchConfig:
    """Deterministic architecture-aware launch config (zero runtime autotune syncs)."""

    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int


WAVE3_ARCH_SPECS: dict[Wave3ArchName, Wave3ArchSpec] = {
    "sm_90": Wave3ArchSpec(
        arch="sm_90",
        name="NVIDIA H100",
        compute_capability=(9, 0),
        sm_count=132,
        max_dynamic_smem_bytes=227_328,
        bandwidth_gbs=3350.0,
        fp32_ieee_tflops=67.0,
        l2_cache_mb=50.0,
    ),
    "sm_120": Wave3ArchSpec(
        arch="sm_120",
        name="NVIDIA RTX PRO 6000 Blackwell",
        compute_capability=(12, 0),
        sm_count=188,
        max_dynamic_smem_bytes=98_304,
        bandwidth_gbs=1597.0,
        fp32_ieee_tflops=120.0,
        l2_cache_mb=128.0,
    ),
    "sm_121": Wave3ArchSpec(
        arch="sm_121",
        name="NVIDIA GB10",
        compute_capability=(12, 1),
        sm_count=48,
        max_dynamic_smem_bytes=98_304,
        bandwidth_gbs=273.0,
        fp32_ieee_tflops=31.0,
        l2_cache_mb=24.0,
    ),
}

__all__ = [
    "BackendMode",
    "FM8_NUM_BUCKETS",
    "LEGAL_FM8_PARTITION_IDS",
    "WAVE3_ARCH_SPECS",
    "Wave3ArchName",
    "Wave3ArchSpec",
    "Wave3LaunchConfig",
    "assert_wave3_kernel_strict_ieee_fp32",
    "select_wave3_arch_config",
    "triton_bmdc_rope_fp32",
    "triton_cks_moe_gate_fp32",
    "triton_cks_moe_route_weights_fp32",
    "triton_conic_glu_fp32",
    "triton_fp64_safe_rmsnorm_fp32",
    "triton_hsr_norm_fp32",
    "triton_iso_mhc_mix_fp32",
]


def _f64_to_i64_bits(val: float) -> int:
    """Pack an IEEE-754 binary64 scalar into exact signed int64 bits for lossless Triton pass."""
    return int(struct.unpack("<q", struct.pack("<d", float(val)))[0])


def _f32_exact(val: float) -> float:
    """Round a Python float to exact IEEE-754 binary32 for Triton constexpr definitions."""
    return float(struct.unpack("<f", struct.pack("<f", float(val)))[0])


def _next_pow2(n: int) -> int:
    v = 1
    while v < n:
        v <<= 1
    return v


# Exact 3-term binary32 Cody-Waite split of pi/2:
# hp1 has 8 significant bits -> k * hp1 is BIT-EXACT in binary32 for |k| <= 65,536!
_TWO_PI_F64: float = 2.0 * math.pi
_HALF_PI_F64: float = 0.5 * math.pi
_CW_HP_P1_VAL: float = math.ldexp(round(math.ldexp(_HALF_PI_F64, 7)), -7)  # 1.5703125
_CW_HP_REM1: float = _HALF_PI_F64 - _CW_HP_P1_VAL
_CW_HP_P2_VAL: float = math.ldexp(round(math.ldexp(_CW_HP_REM1, 20)), -20)
_CW_HP_P3_VAL: float = _f32_exact(_CW_HP_REM1 - _CW_HP_P2_VAL)
_INV_HALF_PI_F32_VAL: float = _f32_exact(2.0 / math.pi)

if _HAS_TRITON:
    # Exact binary64 bit patterns & exact binary32 constexprs (0 narrowed literals inside @jit!)
    _W3_F64_BITS_NAN: Any = tl.constexpr(_f64_to_i64_bits(float("nan")))
    _W3_F64_BITS_HALF_PI: Any = tl.constexpr(_f64_to_i64_bits(_HALF_PI_F64))
    _W3_F64_BITS_INV_HALF_PI: Any = tl.constexpr(_f64_to_i64_bits(2.0 / math.pi))
    _W3_F64_BITS_045: Any = tl.constexpr(_f64_to_i64_bits(0.45))
    _W3_F64_BITS_GH_N0: Any = tl.constexpr(_f64_to_i64_bits(_GH4_NODES_TUPLE[0]))
    _W3_F64_BITS_GH_N1: Any = tl.constexpr(_f64_to_i64_bits(_GH4_NODES_TUPLE[1]))
    _W3_F64_BITS_GH_N2: Any = tl.constexpr(_f64_to_i64_bits(_GH4_NODES_TUPLE[2]))
    _W3_F64_BITS_GH_N3: Any = tl.constexpr(_f64_to_i64_bits(_GH4_NODES_TUPLE[3]))
    _W3_F64_BITS_INV_SQRT2: Any = tl.constexpr(_f64_to_i64_bits(1.0 / math.sqrt(2.0)))
    _W3_F64_BITS_INV_SQRT6: Any = tl.constexpr(_f64_to_i64_bits(1.0 / math.sqrt(6.0)))
    _W3_F64_BITS_INV_SQRT12: Any = tl.constexpr(_f64_to_i64_bits(1.0 / math.sqrt(12.0)))
    _W3_F64_BITS_LOG_C1: Any = tl.constexpr(_f64_to_i64_bits(math.log(1.635988)))
    _W3_F64_BITS_LOG_C2: Any = tl.constexpr(_f64_to_i64_bits(math.log(1.280462)))
    _W3_F64_BITS_1E_30: Any = tl.constexpr(_f64_to_i64_bits(1e-30))
    _W3_F64_BITS_POW2_NEG1000: Any = tl.constexpr(_f64_to_i64_bits(math.ldexp(1.0, -1000)))
    _W3_F64_BITS_POW2_NEG24: Any = tl.constexpr(_f64_to_i64_bits(math.ldexp(1.0, -24)))
    _W3_F64_BITS_POW2_NEG18: Any = tl.constexpr(_f64_to_i64_bits(math.ldexp(1.0, -18)))
    _W3_F64_BITS_POW2_NEG15: Any = tl.constexpr(_f64_to_i64_bits(math.ldexp(1.0, -15)))
    _W3_F64_BITS_POW2_64: Any = tl.constexpr(_f64_to_i64_bits(math.ldexp(1.0, 64)))
    _W3_F64_BITS_POS_INF: Any = tl.constexpr(_f64_to_i64_bits(float("inf")))

    _W3_F32_GH_SW_OUTER: Any = tl.constexpr(_f32_exact(_GH4_SQRT_WEIGHTS_TUPLE[0]))
    _W3_F32_GH_SW_INNER: Any = tl.constexpr(_f32_exact(_GH4_SQRT_WEIGHTS_TUPLE[1]))
    _W3_F32_CW_HP1: Any = tl.constexpr(_f32_exact(_CW_HP_P1_VAL))
    _W3_F32_CW_HP2: Any = tl.constexpr(_f32_exact(_CW_HP_P2_VAL))
    _W3_F32_CW_HP3: Any = tl.constexpr(_f32_exact(_CW_HP_P3_VAL))
    _W3_F32_INV_HALF_PI: Any = tl.constexpr(_INV_HALF_PI_F32_VAL)
    _W3_F32_CW_LIMIT: Any = tl.constexpr(65536.0)  # 2^16, exact binary32
    _W3_F64_CW_MAX_P: Any = tl.constexpr(float.fromhex("0x1.0p50"))  # 2^50, exact binary32/64
    _W3_F32_SIN_C3: Any = tl.constexpr(_f32_exact(-1.0 / 6.0))
    _W3_F32_SIN_C5: Any = tl.constexpr(_f32_exact(1.0 / 120.0))
    _W3_F32_SIN_C7: Any = tl.constexpr(_f32_exact(-1.0 / 5040.0))
    _W3_F32_SIN_C9: Any = tl.constexpr(_f32_exact(1.0 / 362880.0))
    _W3_F32_COS_C4: Any = tl.constexpr(_f32_exact(1.0 / 24.0))
    _W3_F32_COS_C6: Any = tl.constexpr(_f32_exact(-1.0 / 720.0))
    _W3_F32_COS_C8: Any = tl.constexpr(_f32_exact(1.0 / 40320.0))
    _W3_F32_INV_SQRT2: Any = tl.constexpr(_f32_exact(1.0 / math.sqrt(2.0)))
    _W3_F32_INV_SQRT6: Any = tl.constexpr(_f32_exact(1.0 / math.sqrt(6.0)))
    _W3_F32_INV_SQRT12: Any = tl.constexpr(_f32_exact(1.0 / math.sqrt(12.0)))
    _W3_F32_MIN_SCALE: Any = tl.constexpr(float.fromhex("0x1.0p-120"))
    _W3_F32_MIN_DH: Any = tl.constexpr(-float.fromhex("0x1.0p-100"))
    _W3_F32_MIN_ASUM: Any = tl.constexpr(float.fromhex("0x1.0p-100"))
    _W3_F32_BITS_NAN: Any = tl.constexpr(0x7FC00000)
    _W3_F32_NEG_INF: Any = tl.constexpr(float("-inf"))
    _W3_F32_POS_INF: Any = tl.constexpr(float("inf"))
    _W3_F32_LOG_C1: Any = tl.constexpr(_f32_exact(math.log(1.635988)))
    _W3_F32_LOG_C2: Any = tl.constexpr(_f32_exact(math.log(1.280462)))
    _W3_LEGAL_FM8_MASK_LO: Any = tl.constexpr(_LEGAL_FM8_MASK_LO_INT)
    _W3_LEGAL_FM8_MASK_HI: Any = tl.constexpr(_LEGAL_FM8_MASK_HI_INT)


# ---------------------------------------------------------------------------
# Architecture Selection, Validation & `#1934` Strict IEEE FP32 Guards
# ---------------------------------------------------------------------------


def _detect_cuda_arch(device: torch.device) -> Wave3ArchName:
    """Resolve CUDA compute capability lazily (never touches CUDA at import time)."""
    idx = 0 if device.index is None else int(device.index)
    cached = _DEVICE_ARCH_CACHE.get(idx)
    if cached is not None:
        return cached
    props = torch.cuda.get_device_properties(idx)
    cc = (int(props.major), int(props.minor))
    if cc == (12, 0):
        arch: Wave3ArchName = "sm_120"
    elif cc == (12, 1):
        arch = "sm_121"
    elif cc[0] == 9:
        arch = "sm_90"
    elif cc[0] >= 12:
        arch = "sm_120"
    else:
        arch = "sm_90"
    _DEVICE_ARCH_CACHE[idx] = arch
    return arch


def select_wave3_arch_config(
    kernel_name: str,
    arch: Wave3ArchName,
    *,
    n_rows: int = 1024,
    dim: int = 512,
    n_streams: int = 4,
    n_experts: int = 6,
) -> Wave3LaunchConfig:
    """Select verified zero-spill, SMEM-safe launch configs for ``sm_90``/``sm_120``/``sm_121``."""
    if arch not in WAVE3_ARCH_SPECS:
        raise ValueError(f"Unsupported arch {arch!r}; expected one of {tuple(WAVE3_ARCH_SPECS)}")

    if kernel_name == "hsr_norm":
        block_b = min(2048, max(32, _next_pow2(dim)))
        if block_b >= 1024:
            warps = 8
        elif block_b >= 256:
            warps = 4
        else:
            warps = 2
        return Wave3LaunchConfig(
            block_m=1, block_n=block_b, block_k=1, num_warps=warps, num_stages=2
        )

    if kernel_name == "conic_glu":
        total = max(1, n_rows * dim)
        if arch == "sm_120":
            block_n = 1024 if total >= 65_536 else 512
            warps = 4
        elif arch == "sm_90":
            block_n = 1024 if total >= 65_536 else 512
            warps = 4
        else:  # sm_121 (48 SMs, 273 GB/s)
            block_n = 1024 if total >= 32_768 else 256
            warps = 4
        return Wave3LaunchConfig(
            block_m=1, block_n=block_n, block_k=1, num_warps=warps, num_stages=2
        )

    if kernel_name == "bmdc_rope":
        # Coalesced [BLOCK_P] x M_TILE register loop
        block_p = min(128, max(16, _next_pow2(dim)))
        m_tile = 8 if arch == "sm_121" else 16
        if n_rows < m_tile:
            m_tile = max(1, _next_pow2(n_rows))
        warps = 4 if block_p >= 32 else 2
        return Wave3LaunchConfig(
            block_m=m_tile, block_n=block_p, block_k=4, num_warps=warps, num_stages=2
        )

    if kernel_name == "iso_mhc":
        if n_streams >= 16:
            block_s = 16
            block_k = 16
            block_d = 64 if arch == "sm_121" else 128
            stages = 3 if arch == "sm_90" else 2
            warps = 4
            return Wave3LaunchConfig(
                block_m=block_s,
                block_n=block_d,
                block_k=block_k,
                num_warps=warps,
                num_stages=stages,
            )
        block_d = min(256, max(32, _next_pow2(dim)))
        warps = 4 if block_d >= 128 else 2
        return Wave3LaunchConfig(
            block_m=1, block_n=block_d, block_k=n_streams, num_warps=warps, num_stages=2
        )

    if kernel_name == "cks_moe":
        block_e = min(1024, max(16, _next_pow2(n_experts)))
        max_tile = 1024 if arch in ("sm_90", "sm_120") else 512
        block_m = max(1, min(64, max_tile // block_e))
        if arch == "sm_121" and n_rows <= 1024 and block_m > 16:
            block_m = 16
        warps = 4 if block_m * block_e >= 256 else 2
        return Wave3LaunchConfig(
            block_m=block_m, block_n=block_e, block_k=1, num_warps=warps, num_stages=2
        )

    if kernel_name == "fp64_safe_rmsnorm":
        # Tiled streaming 128-wide FP64 + 32x32 coalesced dw: STACK=0 B across sm_90/120/121!
        return Wave3LaunchConfig(block_m=32, block_n=128, block_k=32, num_warps=4, num_stages=2)

    raise ValueError(f"Unknown Wave-3 kernel_name {kernel_name!r}")


def _require_strict_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise TypeError(f"{name} must be a strict bool, got {type(val).__name__}")
    return val


def _require_pos_int(val: Any, name: str, *, min_value: int = 1) -> int:
    if type(val) is bool or not isinstance(val, int):
        raise TypeError(f"{name} must be a strict int, got {type(val).__name__}")
    if val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {val}")
    return val


def _require_pos_float(val: Any, name: str, *, allow_zero: bool = False) -> float:
    if type(val) is bool or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be a real float, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv) or (fv < 0.0 if allow_zero else fv <= 0.0):
        op = ">=" if allow_zero else ">"
        raise ValueError(f"{name} must be finite and {op} 0, got {val!r}")
    return fv


def _require_finite_float(val: Any, name: str) -> float:
    if type(val) is bool or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be a real float, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return fv


def _check_ieee_float_tensor(t: Any, label: str, *, fp32_only: bool = False) -> Tensor:
    if not isinstance(t, Tensor):
        raise TypeError(f"{label} must be a torch.Tensor, got {type(t).__name__}")
    if t.is_complex():
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): {label} uses forbidden complex dtype {t.dtype}"
        )
    if not t.is_floating_point():
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): {label} must be floating-point IEEE FP32/FP64, "
            f"got {t.dtype}"
        )
    if fp32_only:
        if t.dtype != torch.float32:
            raise TypeError(
                f"STRICT_FP32_POLICY_VIOLATION (#1934): {label} requires strict torch.float32 "
                f"on Triton backend, got {t.dtype}"
            )
    elif t.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): {label} uses forbidden reduced-precision "
            f"dtype {t.dtype}; expected torch.float32 or torch.float64"
        )
    return t


def assert_wave3_kernel_strict_ieee_fp32(
    *tensors: Tensor | None,
    fp32_only: bool = False,
    device: torch.device | None = None,
) -> None:
    """Enforce `#1934` 9-knob PyTorch 2.14 `'ieee'` runtime policy and strict IEEE float dtypes."""
    dev = device
    for idx, ten in enumerate(tensors):
        if ten is None:
            continue
        _check_ieee_float_tensor(ten, f"input[{idx}]", fp32_only=fp32_only)
        if dev is None:
            dev = ten.device
    assert_strict_ieee_fp32_runtime_policy(require_explicit_ieee=False, device=dev)


def _assert_same_device(tensors: list[tuple[str, Tensor | None]], ref_dev: torch.device) -> None:
    for name, ten in tensors:
        if ten is None:
            continue
        if ten.device != ref_dev:
            raise ValueError(f"{name} must reside on device {ref_dev}, got {ten.device}")


def _validate_out_err_flag(out_err_flag: Tensor | None, device: torch.device) -> Tensor | None:
    if out_err_flag is None:
        return None
    if (
        not isinstance(out_err_flag, Tensor)
        or out_err_flag.dtype != torch.int32
        or out_err_flag.numel() != 1
    ):
        raise TypeError("out_err_flag must be a 1-element torch.int32 Tensor")
    if out_err_flag.device != device:
        raise ValueError(f"out_err_flag must reside on device {device}, got {out_err_flag.device}")
    return out_err_flag


def _resolve_wave3_backend(
    backend: BackendMode,
    device: torch.device,
    dtype: torch.dtype,
) -> Literal["triton", "cpu"]:
    if backend not in ("auto", "triton", "cpu"):
        raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'triton', or 'cpu'")
    if backend == "cpu":
        return "cpu"
    if backend == "triton":
        if not _HAS_TRITON:
            raise RuntimeError("Triton backend requested but triton is not available.")
        if device.type != "cuda":
            raise RuntimeError(f"Triton backend requires CUDA tensors, got device={device}.")
        if dtype != torch.float32:
            raise TypeError(
                f"STRICT_FP32_POLICY_VIOLATION (#1934): backend='triton' requires torch.float32, "
                f"got {dtype}"
            )
        return "triton"
    # backend == "auto": never touch torch.cuda when inputs are on CPU (keeps cuda_init=False)
    if device.type == "cuda" and dtype == torch.float32 and _HAS_TRITON:
        return "triton"
    return "cpu"


def _strict_flag_check(err_flag: Tensor, bit: int, message: str) -> None:
    """Off-graph fail-closed check for a latched error bit in a 1-element int32 flag."""
    if err_flag.device.type == "meta":
        return
    tripped = (err_flag.reshape(1) & int(bit)) != 0
    if err_flag.device.type == "cpu":
        trap = torch.zeros((1,), dtype=torch.long, device=err_flag.device)
        try:
            _ = torch.index_select(trap, 0, tripped.to(dtype=torch.long))
        except (IndexError, RuntimeError) as exc:
            raise ValueError(message) from exc
        return
    if bool(tripped.any()):
        raise ValueError(message)


def _validate_era_tags_cpu_zero_sync(era_tags: Tensor, expected_shape: tuple[int, ...]) -> Tensor:
    """Validate tri-state EraTag in {-1, 0, +1} on CPU with 0 syncs and fail-closed ValueError."""
    global _CPU_ERA_LUT_CACHE
    if not isinstance(era_tags, Tensor):
        raise TypeError(
            f"era_tags must be a signed integer torch.Tensor, got {type(era_tags).__name__}"
        )
    if era_tags.dtype not in _SIGNED_INT_DTYPES:
        raise TypeError(
            f"era_tags must have signed integer dtype (int8/16/32/64), got {era_tags.dtype}"
        )
    if tuple(era_tags.shape) != tuple(expected_shape):
        raise ValueError(f"era_tags must have shape {expected_shape}, got {tuple(era_tags.shape)}")
    tags = era_tags.to(dtype=torch.long)
    if tags.numel() == 0:
        return tags
    if tags.device.type == "cpu":
        if _CPU_ERA_LUT_CACHE is None:
            _CPU_ERA_LUT_CACHE = torch.arange(3, dtype=torch.long, device=torch.device("cpu"))
        try:
            _ = torch.index_select(_CPU_ERA_LUT_CACHE, 0, tags.reshape(-1) + 1)
        except (IndexError, RuntimeError) as exc:
            raise ValueError(
                "ILLEGAL_ERA_TAG: era_tags must belong strictly to {-1, 0, +1}"
            ) from exc
    return tags


def _validate_fm8_cpu_zero_sync(
    fm8_partition_ids: Tensor,
    n_rows: int,
    device: torch.device,
    *,
    out_err_flag: Tensor | None = None,
    strict_check: bool = False,
) -> tuple[Tensor, Tensor]:
    """Validate 1D signed-int FM-8 partition codes with zero host syncs."""
    global _CPU_FM8_LUT_CACHE
    if not isinstance(fm8_partition_ids, Tensor):
        raise TypeError(
            "fm8_partition_ids must be a signed integer torch.Tensor, "
            f"got {type(fm8_partition_ids).__name__}"
        )
    if fm8_partition_ids.dtype not in _SIGNED_INT_DTYPES:
        raise TypeError(
            "fm8_partition_ids must have signed integer dtype (int8/int16/int32/int64), "
            f"got {fm8_partition_ids.dtype}"
        )
    if fm8_partition_ids.ndim != 1 or int(fm8_partition_ids.shape[0]) != int(n_rows):
        raise ValueError(
            f"fm8_partition_ids must be 1D with shape ({n_rows},), "
            f"got {tuple(fm8_partition_ids.shape)}"
        )
    if n_rows == 0:
        return (
            torch.zeros((0,), dtype=torch.bool, device=device),
            torch.zeros((0,), dtype=torch.long, device=device),
        )
    part = fm8_partition_ids.to(device=device, dtype=torch.long)
    if device.type == "cpu":
        if _CPU_FM8_LUT_CACHE is None:
            shifted = torch.full((FM8_NUM_BUCKETS + 1,), 999, dtype=torch.long)
            shifted[0] = 0
            for code in LEGAL_FM8_PARTITION_IDS:
                shifted[int(code) + 1] = int(code)
            probe = torch.zeros((FM8_NUM_BUCKETS,), dtype=torch.long)
            _CPU_FM8_LUT_CACHE = (shifted, probe)
        shifted_lut, probe_lut = _CPU_FM8_LUT_CACHE
        try:
            mapped = torch.index_select(shifted_lut, 0, part + 1)
            p_safe = torch.index_select(probe_lut, 0, mapped) + mapped
        except (IndexError, RuntimeError) as exc:
            raise ValueError(
                "ILLEGAL_FM8_PARTITION_ID: fm8_partition_ids contains code outside "
                f"{{-1}} | canonical legal FM-8 set {sorted(LEGAL_FM8_PARTITION_IDS)}"
            ) from exc
        return part >= 0, p_safe

    # Non-CPU fallback (e.g. backend="cpu" invoked on CUDA tensors): pure bitmask, 0 LUT H2D!
    is_pad = part == -1
    in_lo = (part >= 0) & (part < 64)
    in_hi = (part >= 64) & (part < 128)
    bit_lo = torch.where(in_lo, torch.bitwise_left_shift(1, torch.where(in_lo, part, 0)), 0)
    bit_hi = torch.where(in_hi, torch.bitwise_left_shift(1, torch.where(in_hi, part - 64, 0)), 0)
    is_legal = ((bit_lo & _LEGAL_FM8_MASK_LO_INT) != 0) | ((bit_hi & _LEGAL_FM8_MASK_HI_INT) != 0)
    is_illegal = ~(is_pad | is_legal)
    if out_err_flag is not None:
        tripped_i32 = is_illegal.any().to(dtype=torch.int32).reshape_as(out_err_flag)
        out_err_flag.bitwise_or_(tripped_i32)
    if strict_check and bool(is_illegal.any()):
        raise ValueError(
            "ILLEGAL_FM8_PARTITION_ID: fm8_partition_ids contains code outside "
            f"{{-1}} | canonical legal FM-8 set {sorted(LEGAL_FM8_PARTITION_IDS)}"
        )
    p_safe = torch.where(is_legal, part, torch.zeros_like(part))
    return is_legal, p_safe


def _build_helmert_complement_fp64(n_streams: int, device: torch.device) -> Tensor:
    """Build orthonormal Helmert complement ``U_perp in R^{S x (S-1)}`` (``0`` H2D copies)."""
    r_idx = torch.arange(n_streams, device=device, dtype=torch.float64).unsqueeze(1)
    k_idx = torch.arange(1, n_streams, device=device, dtype=torch.float64).unsqueeze(0)
    inv_norm = torch.rsqrt(k_idx * (k_idx + 1.0))
    zeros = torch.zeros((n_streams, n_streams - 1), device=device, dtype=torch.float64)
    return torch.where(
        r_idx < k_idx,
        inv_norm.expand(n_streams, n_streams - 1),
        torch.where(r_idx == k_idx, (-k_idx * inv_norm).expand(n_streams, n_streams - 1), zeros),
    )


class _CoupledSchulzInverseFn(torch.autograd.Function):
    """Scale-factored pure-GEMM SPD inverse with O(1)-tape IFT backward (0 cuSOLVER)."""

    @staticmethod
    def forward(ctx: Any, mat: Tensor, n_iters: int) -> Tensor:
        r_dim = int(mat.shape[-1])
        scale = mat.detach().abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-300)
        mat_u = mat / scale
        eye = torch.eye(r_dim, device=mat.device, dtype=torch.float64)
        tr = (
            mat_u.diagonal(dim1=-2, dim2=-1)
            .sum(dim=-1, keepdim=True)
            .unsqueeze(-1)
            .clamp_min(1e-30)
        )
        row_l1_max = (
            mat_u.abs().sum(dim=-1).amax(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-30)
        )
        frob_ub = torch.sqrt((mat_u * mat_u).sum(dim=(-2, -1), keepdim=True).clamp_min(1e-60))
        upper_eig = torch.minimum(torch.minimum(tr, row_l1_max), frob_ub).clamp_min(1e-30)
        x_k = (1.5 / upper_eig) * eye
        two_eye = 2.0 * eye
        n_eff = max(int(n_iters), 36)
        for _ in range(n_eff):
            x_k = x_k @ (two_eye - mat_u @ x_k)
        x_inv = x_k / scale
        ctx.save_for_backward(x_inv)
        return x_inv

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor, None]:
        assert_strict_ieee_fp32_runtime_policy(require_explicit_ieee=False, device=grad_out.device)
        (x_inv,) = ctx.saved_tensors
        x_t = x_inv.transpose(-1, -2)
        return -(x_t @ grad_out @ x_t), None


def _coupled_schulz_inverse_fp64(mat: Tensor, *, n_iters: int = 12) -> Tensor:
    """Invert SPD matrix ``[R, R]`` via scale-factored Newton-Schulz + IFT (0 cuSOLVER)."""
    r_dim = int(mat.shape[-1])
    if r_dim == 1:
        return 1.0 / mat.clamp_min(1e-12)
    out: Tensor = _CoupledSchulzInverseFn.apply(mat, int(n_iters))
    return out


def _cayley_orthogonal_schulz_fp64(skew_raw: Tensor, *, n_iters: int = 12) -> Tensor:
    """Exact orthogonal Cayley map ``(I - S)^2 (I + S^T S)^{-1}`` without ``cuSOLVER``."""
    d_dim = int(skew_raw.shape[-1])
    if d_dim == 1:
        return torch.ones_like(skew_raw, dtype=torch.float64)
    s64 = 0.5 * (
        skew_raw.to(dtype=torch.float64) - skew_raw.to(dtype=torch.float64).transpose(-1, -2)
    )
    eye = torch.eye(d_dim, device=skew_raw.device, dtype=torch.float64)
    sts = s64.transpose(-1, -2) @ s64
    inv_spd = _coupled_schulz_inverse_fp64(eye + sts, n_iters=n_iters)
    i_minus_s = eye - s64
    return (i_minus_s @ i_minus_s) @ inv_spd


def _build_iso_mhc_hres_fp64(
    n_streams: int,
    device: torch.device,
    *,
    skew_vec: Tensor | None,
    skew_mat: Tensor | None,
    rho_t: Tensor,
    schulz_iters: int,
) -> Tensor:
    """Build exact ``[S, S]`` ``H_res(A, rho)`` in ``FP64`` (zero ``cuSOLVER``)."""
    u_p = _build_helmert_complement_fp64(n_streams, device)
    if skew_vec is not None:
        a = skew_vec.to(dtype=torch.float64)
        z = torch.zeros((), device=device, dtype=torch.float64)
        row0 = torch.stack((z, -a[2], a[1]))
        row1 = torch.stack((a[2], z, -a[0]))
        row2 = torch.stack((-a[1], a[0], z))
        a_cross = torch.stack((row0, row1, row2), dim=0)
        eye3 = torch.eye(3, device=device, dtype=torch.float64)
        scale = 2.0 / (1.0 + (a * a).sum())
        q_rot = eye3 - scale * a_cross + scale * (a_cross @ a_cross)
    else:
        if skew_mat is None:
            raise ValueError("Either skew_vec, skew_mat, or h_res must be provided")
        q_rot = _cayley_orthogonal_schulz_fp64(skew_mat, n_iters=schulz_iters)
    consensus = torch.full(
        (n_streams, n_streams), 1.0 / float(n_streams), device=device, dtype=torch.float64
    )
    return consensus + rho_t.to(dtype=torch.float64) * (u_p @ q_rot @ u_p.transpose(0, 1))


# ===========================================================================
# TRITON KERNELS (Pure IEEE FP32 / Exact Scalar FP64 — sm_90, sm_120, sm_121)
# ===========================================================================

if _HAS_TRITON:

    @triton.jit
    def _w3_mul_rn_f32(a, b):
        return tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
        )

    @triton.jit
    def _w3_fma_rn_f32(a, b, c):
        return tl.inline_asm_elementwise(
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            [a, b, c],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _w3_exp_rn_f32(x):
        """Strict IEEE-754 FP32 exp(x): Cody-Waite (<=2.74 ULP exhaustive 2^32 max, 0 .ftz)."""
        x_f32 = x.to(tl.float32)
        xc = tl.where(x_f32 == x_f32, tl.minimum(tl.maximum(x_f32, -104.0), 89.0), x_f32)
        kf = libdevice.rint(libdevice.mul_rn(xc, 1.4426950216293335))
        f = libdevice.fma_rn(kf, -0.693145751953125, xc)
        f = libdevice.fma_rn(kf, -1.428606765330187e-06, f)
        p = libdevice.fma_rn(0.0013888889225199819, f, 0.008333333767950535)
        p = libdevice.fma_rn(p, f, 0.0416666679084301)
        p = libdevice.fma_rn(p, f, 0.1666666716337204)
        p = libdevice.fma_rn(p, f, 0.5)
        p = libdevice.fma_rn(p, f, 1.0)
        p = libdevice.fma_rn(p, f, 1.0)
        ki = tl.where(kf == kf, kf, 0.0).to(tl.int32)
        k1 = ki >> 1
        s1 = ((k1 + 127) << 23).to(tl.float32, bitcast=True)
        s2 = (((ki - k1) + 127) << 23).to(tl.float32, bitcast=True)
        return libdevice.mul_rn(libdevice.mul_rn(p, s1), s2)

    @triton.jit
    def _w3_log1p_unit_f64(u):
        """Strict IEEE-754 FP64 log1p(u) for u in [0, 1] (<=1.11e-16 err, 0 .ftz/.approx)."""
        ln2_64 = tl.full([], 0x3FE62E42FEFA39EF, dtype=tl.int64).to(tl.float64, bitcast=True)
        hi = u > 0.5
        w = tl.where(hi, 0.5 * (u - 1.0), u)
        t = w / (2.0 + w)
        s = t * t
        p = 1.0 / 23.0
        p = p * s + 1.0 / 21.0
        p = p * s + 1.0 / 19.0
        p = p * s + 1.0 / 17.0
        p = p * s + 1.0 / 15.0
        p = p * s + 1.0 / 13.0
        p = p * s + 1.0 / 11.0
        p = p * s + 1.0 / 9.0
        p = p * s + 1.0 / 7.0
        p = p * s + 1.0 / 5.0
        p = p * s + 1.0 / 3.0
        p = p * s + 1.0
        res = (2.0 * t) * p + tl.where(hi, ln2_64, 0.0)
        return tl.where(u == u, res, u)

    @triton.jit
    def _w3_tanh_rn_f32(x):
        """Strict IEEE-754 FP32 tanh(x) (0 PTX .ftz, 0 PTX .approx, preserves subnormals)."""
        x_f32 = x.to(tl.float32)
        ax = tl.abs(x_f32)
        e2 = _w3_exp_rn_f32(libdevice.mul_rn(-2.0, tl.minimum(ax, 10.0)))
        t = libdevice.div_rn(libdevice.add_rn(1.0, -e2), libdevice.add_rn(1.0, e2))
        t = tl.where(ax >= 9.010913848876953, 1.0, t)
        t_sm = libdevice.fma_rn(
            libdevice.mul_rn(ax, libdevice.mul_rn(ax, ax)), -0.3333333432674408, ax
        )
        t = tl.where(ax < 0.0009765625, t_sm, t)
        res = tl.where(x_f32 < 0.0, -t, t)
        return tl.where(x_f32 == x_f32, res, x_f32)

    @triton.jit
    def _w3_tanh_f64(x):
        """Strict IEEE-754 FP64 tanh(x) via libdevice.exp(f64) + div.rn.f64 (0 .ftz/.approx)."""
        ax = tl.abs(x)
        e2 = libdevice.exp(-2.0 * tl.minimum(ax, 20.0))
        t = (1.0 - e2) / (1.0 + e2)
        t = tl.where(ax >= 20.0, 1.0, t)
        ax2 = ax * ax
        t_sm = ax * (1.0 - ax2 * (1.0 / 3.0 - (2.0 / 15.0) * ax2))
        t = tl.where(ax < 0.0001220703125, t_sm, t)
        res = tl.where(x < 0.0, -t, t)
        return tl.where(x == x, res, x)

    @triton.jit
    def _w3_sigmoid_safe_f32(z):
        """Overflow-safe IEEE FP32 sigmoid returning exact 0.0 for large negative z."""
        pos = z >= 0.0
        ez_neg = _w3_exp_rn_f32(tl.where(pos, -z, 0.0))
        ez_pos = _w3_exp_rn_f32(tl.where(pos, 0.0, z))
        return tl.where(pos, 1.0 / (1.0 + ez_neg), ez_pos / (1.0 + ez_pos))

    @triton.jit
    def _w3_hypot_f32(a, b):
        """Overflow/underflow-free IEEE FP32 hypot with zero branch-tree register spill."""
        aa = tl.abs(a)
        bb = tl.abs(b)
        is_nan = (a != a) | (b != b)
        ma = tl.maximum(aa, bb)
        ma_s = tl.where(ma > 0.0, ma, 1.0)
        sa = aa / ma_s
        sb = bb / ma_s
        res = tl.where(
            ma == _W3_F32_POS_INF,
            _W3_F32_POS_INF,
            ma * libdevice.sqrt_rn(sa * sa + sb * sb),
        )
        return tl.where(is_nan, a + b, res)

    @triton.jit
    def _w3_cw_sincos_f32(tau_hi, tau_lo, om_hi, om_lo):
        """Zero-stack (STACK=0B!) pure-FMA Cody-Waite + 4-FMA sincos (<1e-7 err at 100yr!)."""
        prod_hi = _w3_mul_rn_f32(tau_hi, om_hi)
        prod_lo = _w3_fma_rn_f32(tau_hi, om_hi, -prod_hi)
        prod_lo = prod_lo + tau_hi * om_lo + tau_lo * om_hi
        in_fast = tl.abs(prod_hi) < _W3_F32_CW_LIMIT

        k_f = libdevice.rint(prod_hi * _W3_F32_INV_HALF_PI)
        r_f = _w3_fma_rn_f32(-k_f, _W3_F32_CW_HP1, prod_hi)
        r_f = r_f + prod_lo
        r_f = _w3_fma_rn_f32(-k_f, _W3_F32_CW_HP2, r_f)
        r_f = _w3_fma_rn_f32(-k_f, _W3_F32_CW_HP3, r_f)
        q_f = k_f.to(tl.int32) & 3

        # Fallback for |tau*om| >= 2^16: inline FP64 rint mod pi/2 (zero stack, guarded >= 2^50!)
        tau64 = tau_hi.to(tl.float64) + tau_lo.to(tl.float64)
        om64 = om_hi.to(tl.float64) + om_lo.to(tl.float64)
        hp64 = tl.full([], _W3_F64_BITS_HALF_PI, dtype=tl.int64).to(tl.float64, bitcast=True)
        inv_hp64 = tl.full([], _W3_F64_BITS_INV_HALF_PI, dtype=tl.int64).to(
            tl.float64, bitcast=True
        )
        p64 = tau64 * om64
        huge_p = tl.abs(p64) >= _W3_F64_CW_MAX_P
        p64_s = tl.where(huge_p, 0.0, p64)
        k64 = libdevice.rint(p64_s * inv_hp64)
        r_64 = (p64_s - k64 * hp64).to(tl.float32)
        q_64 = tl.where(huge_p, 0, (k64.to(tl.int64) & 3).to(tl.int32))

        r = tl.where(in_fast, r_f, r_64)
        q = tl.where(in_fast, q_f, q_64)

        # Degree-9/8 Horner polynomials on [-pi/4, pi/4]: <8.5e-8 error, 0 libdevice stack!
        r2 = r * r
        s_r = r + r * r2 * (
            _W3_F32_SIN_C3 + r2 * (_W3_F32_SIN_C5 + r2 * (_W3_F32_SIN_C7 + r2 * _W3_F32_SIN_C9))
        )
        c_r = 1.0 + r2 * (
            -0.5 + r2 * (_W3_F32_COS_C4 + r2 * (_W3_F32_COS_C6 + r2 * _W3_F32_COS_C8))
        )
        q0 = q == 0
        q1 = q == 1
        q2 = q == 2
        cos_v = tl.where(q0, c_r, tl.where(q1, -s_r, tl.where(q2, -c_r, s_r)))
        sin_v = tl.where(q0, s_r, tl.where(q1, c_r, tl.where(q2, -s_r, -c_r)))
        return cos_v, sin_v

    # -----------------------------------------------------------------------
    # 1. HSRNorm Fused Forward & Analytical IFT Backward Kernels
    # -----------------------------------------------------------------------

    @triton.jit
    def _hsr_norm_fwd_kernel(
        x_ptr,
        gamma_ptr,
        theta_ptr,
        era_ptr,
        out_ptr,
        t_star_ptr,
        err_flag_ptr,
        M,
        B,
        KAPPA_C_F32: tl.float32,
        SQRT_EPS_F32: tl.float32,
        STALE_W_F32: tl.float32,
        NEWTON_ITERS,
        BLOCK_SIZE_ARG: tl.constexpr,
        HAS_ERA: tl.constexpr,
        ERA_FULL_D: tl.constexpr,
        HAS_ERR_FLAG: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ) -> None:
        """Single-pass register-resident HSRNorm forward (50%-breakdown, overflow-free FP32)."""
        row = tl.program_id(0).to(tl.int64)
        if row >= M:
            return
        offs_b = tl.arange(0, BLOCK_B).to(tl.int64)
        b_mask = offs_b < B
        b_i64 = tl.zeros([], dtype=tl.int64) + B

        # 1. Load row x and EraTag mask/weights (zeroing EraTag == -1 / illegal BEFORE arithmetic!)
        if HAS_ERA:
            if BLOCK_SIZE_ARG == 2 and ERA_FULL_D:
                era_base = row * (2 * b_i64) + offs_b * 2
                t0 = tl.load(era_ptr + era_base, mask=b_mask, other=1).to(tl.int32)
                t1 = tl.load(era_ptr + era_base + 1, mask=b_mask, other=1).to(tl.int32)
                ill = b_mask & ((t0 < -1) | (t0 > 1) | (t1 < -1) | (t1 > 1))
                t0_s = tl.where((t0 < -1) | (t0 > 1), -1, t0)
                t1_s = tl.where((t1 < -1) | (t1 > 1), -1, t1)
                tag = tl.minimum(t0_s, t1_s)
            else:
                tag_raw = tl.load(era_ptr + row * b_i64 + offs_b, mask=b_mask, other=1).to(tl.int32)
                ill = b_mask & ((tag_raw < -1) | (tag_raw > 1))
                tag = tl.where(ill, -1, tag_raw)
            if HAS_ERR_FLAG:
                if tl.sum(ill.to(tl.int32), axis=0) > 0:
                    tl.atomic_or(err_flag_ptr, 2)
            w = tl.where(
                b_mask,
                tl.where(tag == 1, 1.0, tl.where(tag == 0, STALE_W_F32, 0.0)),
                0.0,
            )
            active = b_mask & (tag >= 0)
        else:
            w = tl.where(b_mask, 1.0, 0.0)
            active = b_mask

        if BLOCK_SIZE_ARG == 1:
            x0_raw = tl.load(x_ptr + row * b_i64 + offs_b, mask=active, other=0.0).to(tl.float32)
            x0 = tl.where(active, x0_raw, 0.0)
            a0 = tl.abs(x0)
            m_k = tl.maximum(a0, SQRT_EPS_F32)
            s0 = a0 / m_k
            se = SQRT_EPS_F32 / m_k
            ell_raw = 2.0 * libdevice.log(m_k) + libdevice.log(s0 * s0 + se * se)
            has_nan = tl.sum((active & (x0 != x0)).to(tl.int32), axis=0) > 0
        else:
            base2 = row * (2 * b_i64) + offs_b * 2
            x0_raw = tl.load(x_ptr + base2, mask=active, other=0.0).to(tl.float32)
            x1_raw = tl.load(x_ptr + base2 + 1, mask=active, other=0.0).to(tl.float32)
            x0 = tl.where(active, x0_raw, 0.0)
            x1 = tl.where(active, x1_raw, 0.0)
            a0 = tl.abs(x0)
            a1 = tl.abs(x1)
            m_k = tl.maximum(tl.maximum(a0, a1), SQRT_EPS_F32)
            s0 = a0 / m_k
            s1 = a1 / m_k
            se = SQRT_EPS_F32 / m_k
            ell_raw = 2.0 * libdevice.log(m_k) + libdevice.log(s0 * s0 + s1 * s1 + se * se)
            has_nan = tl.sum((active & ((x0 != x0) | (x1 != x1))).to(tl.int32), axis=0) > 0

        ell = tl.where(active, ell_raw, 0.0)

        # 2. Register-resident safeguarded Newton-bisection for 50%-breakdown logistic median t*
        w_sum = tl.sum(w, axis=0)
        has_obs = w_sum > 0.0
        lo = tl.min(tl.where(active, ell, _W3_F32_POS_INF), axis=0) - 1.0
        hi = tl.max(tl.where(active, ell, _W3_F32_NEG_INF), axis=0) + 1.0
        lo = tl.where(has_obs, lo, 0.0)
        hi = tl.where(has_obs, hi, 0.0)
        t_cur = 0.5 * (lo + hi)

        for _ in range(0, NEWTON_ITERS):
            z_cur = ell - t_cur
            # Cancellation-free split residual (W4-GPU2-P1-03): exact 0.0 w_diff on 50/50 splits!
            pos_z = active & (z_cur > 0.0)
            neg_z = active & (z_cur < 0.0)
            az = tl.abs(z_cur)
            e_neg = _w3_exp_rn_f32(-az)
            inv_1pe = 1.0 / (1.0 + e_neg)
            tail_s = e_neg * inv_1pe
            w_diff = tl.sum(tl.where(pos_z, w, 0.0) - tl.where(neg_z, w, 0.0), axis=0)
            h_tail = tl.sum(tl.where(neg_z, w * tail_s, 0.0) - tl.where(pos_z, w * tail_s, 0.0), 0)
            h_val = 0.5 * w_diff + h_tail
            lo = tl.where(h_val > 0.0, t_cur, lo)
            hi = tl.where(h_val < 0.0, t_cur, hi)
            eq_z = h_val == 0.0
            lo = tl.where(eq_z, t_cur, lo)
            hi = tl.where(eq_z, t_cur, hi)
            dp_cur = tail_s * inv_1pe
            dh = -tl.sum(w * dp_cur, axis=0)
            t_newt = t_cur - h_val / tl.minimum(dh, _W3_F32_MIN_DH)
            in_b = (t_newt >= lo) & (t_newt <= hi)
            t_cur = tl.where(has_obs, tl.where(in_b, t_newt, 0.5 * (lo + hi)), 0.0)

        # Log-space asymptotic root jump for saturated 50/50 bimodal splits (W4-GPU2-P1-03):
        # sum_{z<0} w*exp(ell - t) == sum_{z>0} w*exp(t - ell) => t* = 0.5*(LSE_neg - LSE_pos)
        z_fin = ell - t_cur
        pos_f = active & (w > 0.0) & (z_fin > 0.0)
        neg_f = active & (w > 0.0) & (z_fin < 0.0)
        w_diff_f = tl.sum(tl.where(pos_f, w, 0.0) - tl.where(neg_f, w, 0.0), axis=0)
        min_az_f = tl.min(tl.where(active & (w > 0.0), tl.abs(z_fin), _W3_F32_POS_INF), axis=0)
        use_asymp = has_obs & (w_diff_f == 0.0) & (min_az_f > 14.0)
        if use_asymp:
            log_w_pos = tl.where(
                pos_f, libdevice.log(tl.where(pos_f, w, 1.0)) - ell, _W3_F32_NEG_INF
            )
            log_w_neg = tl.where(
                neg_f, libdevice.log(tl.where(neg_f, w, 1.0)) + ell, _W3_F32_NEG_INF
            )
            m_pos = tl.max(log_w_pos, axis=0)
            m_neg = tl.max(log_w_neg, axis=0)
            s_pos = tl.maximum(
                tl.sum(
                    tl.where(
                        pos_f,
                        _w3_exp_rn_f32(tl.where(pos_f, log_w_pos - m_pos, -100.0)),
                        0.0,
                    ),
                    0,
                ),
                1.0,
            )
            s_neg = tl.maximum(
                tl.sum(
                    tl.where(
                        neg_f,
                        _w3_exp_rn_f32(tl.where(neg_f, log_w_neg - m_neg, -100.0)),
                        0.0,
                    ),
                    0,
                ),
                1.0,
            )
            t_cur = 0.5 * ((m_neg + libdevice.log(s_neg)) - (m_pos + libdevice.log(s_pos)))

        f32_nan = tl.full([], _W3_F32_BITS_NAN, dtype=tl.int32).to(tl.float32, bitcast=True)
        t_star = tl.where(has_nan, f32_nan, t_cur)
        tl.store(t_star_ptr + row, t_star, eviction_policy="evict_first")

        # 3. Half-scale overflow-free normalization ([-170, 170] covers full finite FP32!)
        log_c = _W3_F32_LOG_C1 if BLOCK_SIZE_ARG == 1 else _W3_F32_LOG_C2
        log_s_m = log_c + 0.5 * t_star
        log_s_clamped = tl.minimum(tl.maximum(log_s_m, -170.0), 170.0)
        half_exp = _w3_exp_rn_f32(0.5 * log_s_clamped)
        inv_half = 1.0 / half_exp
        sqrt_w = libdevice.sqrt_rn(w)

        if HAS_ERA:
            alpha_era = libdevice.sqrt_rn(B.to(tl.float32) / (w_sum + 1.0))
        else:
            alpha_era = 1.0

        th = tl.load(theta_ptr).to(tl.float32)
        g_rad = 1.0 + 0.5 * _w3_tanh_rn_f32(th) * _w3_tanh_rn_f32(0.5 * log_s_m)
        gam = tl.load(gamma_ptr + offs_b, mask=b_mask, other=0.0).to(tl.float32)
        scale_out = tl.where(has_obs, gam * alpha_era * g_rad, 0.0)

        if BLOCK_SIZE_ARG == 1:
            x_tilde0 = (sqrt_w * (x0 * inv_half)) * inv_half
            hyp = _w3_hypot_f32(KAPPA_C_F32, tl.abs(x_tilde0))
            u0 = tl.where(
                hyp == _W3_F32_POS_INF,
                tl.where(x0 >= 0.0, KAPPA_C_F32, -KAPPA_C_F32),
                (x_tilde0 / hyp) * KAPPA_C_F32,
            )
            y0 = tl.where(active, scale_out * u0, 0.0)
            y0 = tl.where(has_nan & active, f32_nan, y0)
            tl.store(out_ptr + row * b_i64 + offs_b, y0, mask=b_mask, eviction_policy="evict_first")
        else:
            x_tilde0 = (sqrt_w * (x0 * inv_half)) * inv_half
            x_tilde1 = (sqrt_w * (x1 * inv_half)) * inv_half
            r_blk = _w3_hypot_f32(x_tilde0, x_tilde1)
            hyp = _w3_hypot_f32(KAPPA_C_F32, r_blk)
            r_dir = tl.maximum(libdevice.sqrt_rn(s0 * s0 + s1 * s1), _W3_F32_MIN_SCALE)
            dir0 = tl.where(x0 >= 0.0, s0, -s0) / r_dir
            dir1 = tl.where(x1 >= 0.0, s1, -s1) / r_dir
            u0 = tl.where(
                hyp == _W3_F32_POS_INF, dir0 * KAPPA_C_F32, (x_tilde0 / hyp) * KAPPA_C_F32
            )
            u1 = tl.where(
                hyp == _W3_F32_POS_INF, dir1 * KAPPA_C_F32, (x_tilde1 / hyp) * KAPPA_C_F32
            )
            y0 = tl.where(active, scale_out * u0, 0.0)
            y1 = tl.where(active, scale_out * u1, 0.0)
            y0 = tl.where(has_nan & active, f32_nan, y0)
            y1 = tl.where(has_nan & active, f32_nan, y1)
            base2 = row * (2 * b_i64) + offs_b * 2
            tl.store(out_ptr + base2, y0, mask=b_mask, eviction_policy="evict_first")
            tl.store(out_ptr + base2 + 1, y1, mask=b_mask, eviction_policy="evict_first")

    @triton.jit
    def _hsr_norm_bwd_kernel(
        x_ptr,
        gamma_ptr,
        theta_ptr,
        era_ptr,
        t_star_ptr,
        dy_ptr,
        dx_ptr,
        dgamma_part_ptr,
        dtheta_part_ptr,
        M,
        B,
        KAPPA_C_F32: tl.float32,
        SQRT_EPS_F32: tl.float32,
        STALE_W_F32: tl.float32,
        BLOCK_SIZE_ARG: tl.constexpr,
        HAS_ERA: tl.constexpr,
        ERA_FULL_D: tl.constexpr,
        NEED_DGAMMA: tl.constexpr,
        NEED_DTHETA: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ) -> None:
        """Persistent zero-atomic analytical IFT backward for HSRNorm (STACK=0 B!)."""
        pid = tl.program_id(0).to(tl.int64)
        stride_g = tl.num_programs(0).to(tl.int64)
        offs_b = tl.arange(0, BLOCK_B).to(tl.int64)
        b_mask = offs_b < B
        b_i64 = tl.zeros([], dtype=tl.int64) + B
        m_i64 = tl.zeros([], dtype=tl.int64) + M

        gam = tl.load(gamma_ptr + offs_b, mask=b_mask, other=0.0).to(tl.float32)
        th = tl.load(theta_ptr).to(tl.float32)
        tanh_th = _w3_tanh_rn_f32(th)
        e_m2th = _w3_exp_rn_f32(-2.0 * tl.abs(th))
        inv_1p_th = 1.0 / (1.0 + e_m2th)
        sech2_th = 4.0 * e_m2th * inv_1p_th * inv_1p_th
        log_c = _W3_F32_LOG_C1 if BLOCK_SIZE_ARG == 1 else _W3_F32_LOG_C2

        dgam_acc = tl.zeros([BLOCK_B], dtype=tl.float64)
        dth_acc = tl.zeros([], dtype=tl.float64)

        for row in range(pid, m_i64, stride_g):
            if HAS_ERA:
                if BLOCK_SIZE_ARG == 2 and ERA_FULL_D:
                    era_base = row * (2 * b_i64) + offs_b * 2
                    t0 = tl.load(era_ptr + era_base, mask=b_mask, other=1).to(tl.int32)
                    t1 = tl.load(era_ptr + era_base + 1, mask=b_mask, other=1).to(tl.int32)
                    t0_s = tl.where((t0 < -1) | (t0 > 1), -1, t0)
                    t1_s = tl.where((t1 < -1) | (t1 > 1), -1, t1)
                    tag = tl.minimum(t0_s, t1_s)
                else:
                    tag_raw = tl.load(era_ptr + row * b_i64 + offs_b, mask=b_mask, other=1).to(
                        tl.int32
                    )
                    tag = tl.where((tag_raw < -1) | (tag_raw > 1), -1, tag_raw)
                w = tl.where(
                    b_mask,
                    tl.where(tag == 1, 1.0, tl.where(tag == 0, STALE_W_F32, 0.0)),
                    0.0,
                )
                active = b_mask & (tag >= 0)
            else:
                w = tl.where(b_mask, 1.0, 0.0)
                active = b_mask

            w_sum = tl.sum(w, axis=0)
            has_obs = w_sum > 0.0
            t_star = tl.load(t_star_ptr + row).to(tl.float32)
            log_s_m = log_c + 0.5 * t_star
            log_s_clamped = tl.minimum(tl.maximum(log_s_m, -170.0), 170.0)
            half_exp = _w3_exp_rn_f32(0.5 * log_s_clamped)
            inv_half = 1.0 / half_exp
            sqrt_w = libdevice.sqrt_rn(w)

            if HAS_ERA:
                alpha_era = libdevice.sqrt_rn(B.to(tl.float32) / (w_sum + 1.0))
            else:
                alpha_era = 1.0

            tanh_h = _w3_tanh_rn_f32(0.5 * log_s_m)
            e_m2h = _w3_exp_rn_f32(-tl.abs(log_s_m))
            inv_1p_h = 1.0 / (1.0 + e_m2h)
            sech2_h = 4.0 * e_m2h * inv_1p_h * inv_1p_h
            g_rad = 1.0 + 0.5 * tanh_th * tanh_h
            scale_u = tl.where(has_obs, gam * alpha_era * g_rad, 0.0)
            scale_g = tl.where(has_obs, alpha_era * g_rad, 0.0)

            if BLOCK_SIZE_ARG == 1:
                x0 = tl.where(
                    active,
                    tl.load(x_ptr + row * b_i64 + offs_b, mask=active, other=0.0).to(tl.float32),
                    0.0,
                )
                dy0 = tl.where(
                    active,
                    tl.load(dy_ptr + row * b_i64 + offs_b, mask=active, other=0.0).to(tl.float32),
                    0.0,
                )
                a0 = tl.abs(x0)
                m_k = tl.maximum(a0, SQRT_EPS_F32)
                s0 = a0 / m_k
                se = SQRT_EPS_F32 / m_k
                denom_s = s0 * s0 + se * se
                ell = tl.where(active, 2.0 * libdevice.log(m_k) + libdevice.log(denom_s), 0.0)

                x_tilde0 = (sqrt_w * (x0 * inv_half)) * inv_half
                hyp = _w3_hypot_f32(KAPPA_C_F32, tl.abs(x_tilde0))
                is_inf_h = hyp == _W3_F32_POS_INF
                cos_k = tl.where(is_inf_h, 0.0, KAPPA_C_F32 / hyp)
                u0 = tl.where(
                    is_inf_h,
                    tl.where(x0 >= 0.0, KAPPA_C_F32, -KAPPA_C_F32),
                    (x_tilde0 / hyp) * KAPPA_C_F32,
                )

                if NEED_DGAMMA:
                    dgam_acc = dgam_acc + tl.where(
                        active, dy0.to(tl.float64) * (scale_g * u0).to(tl.float64), 0.0
                    )

                du0 = dy0 * scale_u
                dy_u_gam = tl.where(active, dy0 * gam * alpha_era * u0, 0.0)
                dg_rad = tl.sum(dy_u_gam, axis=0)
                if NEED_DTHETA:
                    dth_acc = dth_acc + tl.where(
                        has_obs, (dg_rad * 0.5 * sech2_th * tanh_h).to(tl.float64), 0.0
                    )

                cos2 = cos_k * cos_k
                dx_tilde0 = du0 * cos2 * cos_k
                dlog_s_from_x = -tl.sum(tl.where(active, cos2 * du0 * u0, 0.0), axis=0)
                dlog_s_from_g = dg_rad * 0.25 * tanh_th * sech2_h
                dt_star = 0.5 * (dlog_s_from_g + dlog_s_from_x)

                # Exact max-shifted log-space softmax IFT backward (0 underflow cliff, W4-BUG-15)
                z_star = ell - t_star
                az = tl.abs(z_star)
                log_dp = -az - 2.0 * libdevice.log1p(_w3_exp_rn_f32(-az))
                pos_w = active & has_obs & (w > 0.0)
                log_w = tl.where(pos_w, libdevice.log(tl.where(pos_w, w, 1.0)), _W3_F32_NEG_INF)
                log_a = tl.where(pos_w, log_w + log_dp, _W3_F32_NEG_INF)
                max_log_a = tl.where(has_obs, tl.max(log_a, axis=0), 0.0)
                a_shifted = tl.where(
                    pos_w, _w3_exp_rn_f32(tl.where(pos_w, log_a - max_log_a, -100.0)), 0.0
                )
                a_sum = tl.maximum(tl.sum(a_shifted, axis=0), 1.0)
                dell = tl.where(pos_w, dt_star * (a_shifted / a_sum), 0.0)

                dxb_dir0 = ((dx_tilde0 * sqrt_w) * inv_half) * inv_half
                dxb_ell0 = (dell * (2.0 * (x0 / m_k) / denom_s)) / m_k
                dx0 = tl.where(active & has_obs, dxb_dir0 + dxb_ell0, 0.0)
                tl.store(
                    dx_ptr + row * b_i64 + offs_b, dx0, mask=b_mask, eviction_policy="evict_first"
                )
            else:
                base2 = row * (2 * b_i64) + offs_b * 2
                x0 = tl.where(
                    active,
                    tl.load(x_ptr + base2, mask=active, other=0.0).to(tl.float32),
                    0.0,
                )
                x1 = tl.where(
                    active,
                    tl.load(x_ptr + base2 + 1, mask=active, other=0.0).to(tl.float32),
                    0.0,
                )
                dy0 = tl.where(
                    active,
                    tl.load(dy_ptr + base2, mask=active, other=0.0).to(tl.float32),
                    0.0,
                )
                dy1 = tl.where(
                    active,
                    tl.load(dy_ptr + base2 + 1, mask=active, other=0.0).to(tl.float32),
                    0.0,
                )
                a0 = tl.abs(x0)
                a1 = tl.abs(x1)
                m_k = tl.maximum(tl.maximum(a0, a1), SQRT_EPS_F32)
                s0 = a0 / m_k
                s1 = a1 / m_k
                se = SQRT_EPS_F32 / m_k
                denom_s = s0 * s0 + s1 * s1 + se * se
                ell = tl.where(active, 2.0 * libdevice.log(m_k) + libdevice.log(denom_s), 0.0)

                x_tilde0 = (sqrt_w * (x0 * inv_half)) * inv_half
                x_tilde1 = (sqrt_w * (x1 * inv_half)) * inv_half
                r_blk = _w3_hypot_f32(x_tilde0, x_tilde1)
                hyp = _w3_hypot_f32(KAPPA_C_F32, r_blk)
                is_inf_h = hyp == _W3_F32_POS_INF
                cos_k = tl.where(is_inf_h, 0.0, KAPPA_C_F32 / hyp)
                r_dir = tl.maximum(libdevice.sqrt_rn(s0 * s0 + s1 * s1), _W3_F32_MIN_SCALE)
                dir0 = tl.where(x0 >= 0.0, s0, -s0) / r_dir
                dir1 = tl.where(x1 >= 0.0, s1, -s1) / r_dir
                u0 = tl.where(is_inf_h, dir0 * KAPPA_C_F32, (x_tilde0 / hyp) * KAPPA_C_F32)
                u1 = tl.where(is_inf_h, dir1 * KAPPA_C_F32, (x_tilde1 / hyp) * KAPPA_C_F32)

                if NEED_DGAMMA:
                    dgam_acc = dgam_acc + tl.where(
                        active,
                        (
                            dy0.to(tl.float64) * u0.to(tl.float64)
                            + dy1.to(tl.float64) * u1.to(tl.float64)
                        )
                        * scale_g.to(tl.float64),
                        0.0,
                    )

                du0 = dy0 * scale_u
                du1 = dy1 * scale_u
                dy_u_gam = tl.where(active, (dy0 * u0 + dy1 * u1) * gam * alpha_era, 0.0)
                dg_rad = tl.sum(dy_u_gam, axis=0)
                if NEED_DTHETA:
                    dth_acc = dth_acc + tl.where(
                        has_obs, (dg_rad * 0.5 * sech2_th * tanh_h).to(tl.float64), 0.0
                    )

                # Cancellation-free radial/tangential decomposition for block_size=2
                has_r = r_blk > 0.0
                safe_r = tl.where(has_r & (~is_inf_h), r_blk, 1.0)
                e0 = tl.where(is_inf_h, dir0, tl.where(has_r, x_tilde0 / safe_r, 0.0))
                e1 = tl.where(is_inf_h, dir1, tl.where(has_r, x_tilde1 / safe_r, 0.0))
                dot_e_du = e0 * du0 + e1 * du1
                du_par0 = dot_e_du * e0
                du_par1 = dot_e_du * e1
                du_perp0 = du0 - du_par0
                du_perp1 = du1 - du_par1
                cos2 = cos_k * cos_k
                cos3 = cos2 * cos_k
                dx_tilde0 = tl.where(has_r, cos_k * du_perp0 + cos3 * du_par0, du0)
                dx_tilde1 = tl.where(has_r, cos_k * du_perp1 + cos3 * du_par1, du1)

                dlog_s_from_x = -tl.sum(tl.where(active, cos2 * (du0 * u0 + du1 * u1), 0.0), axis=0)
                dlog_s_from_g = dg_rad * 0.25 * tanh_th * sech2_h
                dt_star = 0.5 * (dlog_s_from_g + dlog_s_from_x)

                # Exact max-shifted log-space softmax IFT backward (0 underflow cliff, W4-BUG-15)
                z_star = ell - t_star
                az = tl.abs(z_star)
                log_dp = -az - 2.0 * libdevice.log1p(_w3_exp_rn_f32(-az))
                pos_w = active & has_obs & (w > 0.0)
                log_w = tl.where(pos_w, libdevice.log(tl.where(pos_w, w, 1.0)), _W3_F32_NEG_INF)
                log_a = tl.where(pos_w, log_w + log_dp, _W3_F32_NEG_INF)
                max_log_a = tl.where(has_obs, tl.max(log_a, axis=0), 0.0)
                a_shifted = tl.where(
                    pos_w, _w3_exp_rn_f32(tl.where(pos_w, log_a - max_log_a, -100.0)), 0.0
                )
                a_sum = tl.maximum(tl.sum(a_shifted, axis=0), 1.0)
                dell = tl.where(pos_w, dt_star * (a_shifted / a_sum), 0.0)

                dxb_dir0 = ((dx_tilde0 * sqrt_w) * inv_half) * inv_half
                dxb_dir1 = ((dx_tilde1 * sqrt_w) * inv_half) * inv_half
                inv_md = 2.0 / denom_s
                dxb_ell0 = (dell * ((x0 / m_k) * inv_md)) / m_k
                dxb_ell1 = (dell * ((x1 / m_k) * inv_md)) / m_k
                dx0 = tl.where(active & has_obs, dxb_dir0 + dxb_ell0, 0.0)
                dx1 = tl.where(active & has_obs, dxb_dir1 + dxb_ell1, 0.0)
                tl.store(dx_ptr + base2, dx0, mask=b_mask, eviction_policy="evict_first")
                tl.store(dx_ptr + base2 + 1, dx1, mask=b_mask, eviction_policy="evict_first")

        if NEED_DGAMMA:
            tl.store(dgamma_part_ptr + pid * b_i64 + offs_b, dgam_acc, mask=b_mask)
        if NEED_DTHETA:
            tl.store(dtheta_part_ptr + pid, dth_acc)

    @triton.jit
    def _hsr_norm_fwd_tiled_kernel(
        x_ptr,
        gamma_ptr,
        theta_ptr,
        era_ptr,
        out_ptr,
        t_star_ptr,
        err_flag_ptr,
        M,
        B,
        KAPPA_C_F32: tl.float32,
        SQRT_EPS_F32: tl.float32,
        STALE_W_F32: tl.float32,
        NEWTON_ITERS,
        BLOCK_SIZE_ARG: tl.constexpr,
        HAS_ERA: tl.constexpr,
        ERA_FULL_D: tl.constexpr,
        HAS_ERR_FLAG: tl.constexpr,
        TILE_B: tl.constexpr,
    ) -> None:
        """Multi-tile arbitrary-width HSRNorm forward (D=4096, 8192+, STACK=0 B)."""
        row = tl.program_id(0).to(tl.int64)
        if row >= M:
            return
        b_i64 = tl.zeros([], dtype=tl.int64) + B
        lane_b = tl.arange(0, TILE_B).to(tl.int64)

        w_sum = tl.zeros([], dtype=tl.float32)
        lo = tl.full([], _W3_F32_POS_INF, dtype=tl.float32)
        hi = tl.full([], _W3_F32_NEG_INF, dtype=tl.float32)
        nan_cnt = tl.zeros([], dtype=tl.int32)
        err_cnt = tl.zeros([], dtype=tl.int32)

        # Pass 1: accumulate w_sum, [lo, hi] bracket, has_nan, and illegal-era flag across tiles
        for b_start in range(0, b_i64, TILE_B):
            offs_b = b_start + lane_b
            b_mask = offs_b < b_i64
            if HAS_ERA:
                if BLOCK_SIZE_ARG == 2 and ERA_FULL_D:
                    era_base = row * (2 * b_i64) + offs_b * 2
                    t0 = tl.load(era_ptr + era_base, mask=b_mask, other=1).to(tl.int32)
                    t1 = tl.load(era_ptr + era_base + 1, mask=b_mask, other=1).to(tl.int32)
                    ill = b_mask & ((t0 < -1) | (t0 > 1) | (t1 < -1) | (t1 > 1))
                    t0_s = tl.where((t0 < -1) | (t0 > 1), -1, t0)
                    t1_s = tl.where((t1 < -1) | (t1 > 1), -1, t1)
                    tag = tl.minimum(t0_s, t1_s)
                else:
                    tag_raw = tl.load(era_ptr + row * b_i64 + offs_b, mask=b_mask, other=1).to(
                        tl.int32
                    )
                    ill = b_mask & ((tag_raw < -1) | (tag_raw > 1))
                    tag = tl.where(ill, -1, tag_raw)
                if HAS_ERR_FLAG:
                    err_cnt = err_cnt + tl.sum(ill.to(tl.int32), axis=0)
                w = tl.where(
                    b_mask,
                    tl.where(tag == 1, 1.0, tl.where(tag == 0, STALE_W_F32, 0.0)),
                    0.0,
                )
                active = b_mask & (tag >= 0)
            else:
                w = tl.where(b_mask, 1.0, 0.0)
                active = b_mask

            if BLOCK_SIZE_ARG == 1:
                x0 = tl.where(
                    active,
                    tl.load(x_ptr + row * b_i64 + offs_b, mask=active, other=0.0).to(tl.float32),
                    0.0,
                )
                a0 = tl.abs(x0)
                m_k = tl.maximum(a0, SQRT_EPS_F32)
                s0 = a0 / m_k
                se = SQRT_EPS_F32 / m_k
                ell_raw = 2.0 * libdevice.log(m_k) + libdevice.log(s0 * s0 + se * se)
                nan_cnt = nan_cnt + tl.sum((active & (x0 != x0)).to(tl.int32), axis=0)
            else:
                base2 = row * (2 * b_i64) + offs_b * 2
                x0 = tl.where(
                    active,
                    tl.load(x_ptr + base2, mask=active, other=0.0).to(tl.float32),
                    0.0,
                )
                x1 = tl.where(
                    active,
                    tl.load(x_ptr + base2 + 1, mask=active, other=0.0).to(tl.float32),
                    0.0,
                )
                a0 = tl.abs(x0)
                a1 = tl.abs(x1)
                m_k = tl.maximum(tl.maximum(a0, a1), SQRT_EPS_F32)
                s0 = a0 / m_k
                s1 = a1 / m_k
                se = SQRT_EPS_F32 / m_k
                ell_raw = 2.0 * libdevice.log(m_k) + libdevice.log(s0 * s0 + s1 * s1 + se * se)
                nan_cnt = nan_cnt + tl.sum(
                    (active & ((x0 != x0) | (x1 != x1))).to(tl.int32), axis=0
                )

            w_sum = w_sum + tl.sum(w, axis=0)
            lo = tl.minimum(lo, tl.min(tl.where(active, ell_raw, _W3_F32_POS_INF), axis=0))
            hi = tl.maximum(hi, tl.max(tl.where(active, ell_raw, _W3_F32_NEG_INF), axis=0))

        if HAS_ERR_FLAG and HAS_ERA:
            if err_cnt > 0:
                tl.atomic_or(err_flag_ptr, 2)

        has_obs = w_sum > 0.0
        has_nan = nan_cnt > 0
        lo = tl.where(has_obs, lo - 1.0, 0.0)
        hi = tl.where(has_obs, hi + 1.0, 0.0)
        t_cur = 0.5 * (lo + hi)

        # Pass 2: safeguarded Newton-bisection across L1/L2-resident tiles (W4-GPU2-P1-03)
        w_diff_last = tl.zeros([], dtype=tl.float32)
        min_az_last = tl.full([], _W3_F32_POS_INF, dtype=tl.float32)
        for _ in range(0, NEWTON_ITERS):
            w_diff = tl.zeros([], dtype=tl.float32)
            h_tail = tl.zeros([], dtype=tl.float32)
            dh = tl.zeros([], dtype=tl.float32)
            min_az_iter = tl.full([], _W3_F32_POS_INF, dtype=tl.float32)
            for b_start in range(0, b_i64, TILE_B):
                offs_b = b_start + lane_b
                b_mask = offs_b < b_i64
                if HAS_ERA:
                    if BLOCK_SIZE_ARG == 2 and ERA_FULL_D:
                        era_base = row * (2 * b_i64) + offs_b * 2
                        t0 = tl.load(era_ptr + era_base, mask=b_mask, other=1).to(tl.int32)
                        t1 = tl.load(era_ptr + era_base + 1, mask=b_mask, other=1).to(tl.int32)
                        t0_s = tl.where((t0 < -1) | (t0 > 1), -1, t0)
                        t1_s = tl.where((t1 < -1) | (t1 > 1), -1, t1)
                        tag = tl.minimum(t0_s, t1_s)
                    else:
                        tag_raw = tl.load(era_ptr + row * b_i64 + offs_b, mask=b_mask, other=1).to(
                            tl.int32
                        )
                        tag = tl.where((tag_raw < -1) | (tag_raw > 1), -1, tag_raw)
                    w = tl.where(
                        b_mask,
                        tl.where(tag == 1, 1.0, tl.where(tag == 0, STALE_W_F32, 0.0)),
                        0.0,
                    )
                    active = b_mask & (tag >= 0)
                else:
                    w = tl.where(b_mask, 1.0, 0.0)
                    active = b_mask

                if BLOCK_SIZE_ARG == 1:
                    x0 = tl.where(
                        active,
                        tl.load(x_ptr + row * b_i64 + offs_b, mask=active, other=0.0).to(
                            tl.float32
                        ),
                        0.0,
                    )
                    a0 = tl.abs(x0)
                    m_k = tl.maximum(a0, SQRT_EPS_F32)
                    s0 = a0 / m_k
                    se = SQRT_EPS_F32 / m_k
                    ell = tl.where(
                        active, 2.0 * libdevice.log(m_k) + libdevice.log(s0 * s0 + se * se), 0.0
                    )
                else:
                    base2 = row * (2 * b_i64) + offs_b * 2
                    x0 = tl.where(
                        active,
                        tl.load(x_ptr + base2, mask=active, other=0.0).to(tl.float32),
                        0.0,
                    )
                    x1 = tl.where(
                        active,
                        tl.load(x_ptr + base2 + 1, mask=active, other=0.0).to(tl.float32),
                        0.0,
                    )
                    a0 = tl.abs(x0)
                    a1 = tl.abs(x1)
                    m_k = tl.maximum(tl.maximum(a0, a1), SQRT_EPS_F32)
                    s0 = a0 / m_k
                    s1 = a1 / m_k
                    se = SQRT_EPS_F32 / m_k
                    ell = tl.where(
                        active,
                        2.0 * libdevice.log(m_k) + libdevice.log(s0 * s0 + s1 * s1 + se * se),
                        0.0,
                    )

                z_cur = ell - t_cur
                pos_z = active & (z_cur > 0.0)
                neg_z = active & (z_cur < 0.0)
                az = tl.abs(z_cur)
                e_neg = _w3_exp_rn_f32(-az)
                inv_1pe = 1.0 / (1.0 + e_neg)
                tail_s = e_neg * inv_1pe
                w_diff = w_diff + tl.sum(tl.where(pos_z, w, 0.0) - tl.where(neg_z, w, 0.0), axis=0)
                h_tail = h_tail + tl.sum(
                    tl.where(neg_z, w * tail_s, 0.0) - tl.where(pos_z, w * tail_s, 0.0), axis=0
                )
                dh = dh - tl.sum(w * (tail_s * inv_1pe), axis=0)
                min_az_iter = tl.minimum(
                    min_az_iter,
                    tl.min(tl.where(active & (w > 0.0), az, _W3_F32_POS_INF), axis=0),
                )

            h_val = 0.5 * w_diff + h_tail
            w_diff_last = w_diff
            min_az_last = min_az_iter
            lo = tl.where(h_val > 0.0, t_cur, lo)
            hi = tl.where(h_val < 0.0, t_cur, hi)
            eq_z = h_val == 0.0
            lo = tl.where(eq_z, t_cur, lo)
            hi = tl.where(eq_z, t_cur, hi)
            t_newt = t_cur - h_val / tl.minimum(dh, _W3_F32_MIN_DH)
            in_b = (t_newt >= lo) & (t_newt <= hi)
            t_cur = tl.where(has_obs, tl.where(in_b, t_newt, 0.5 * (lo + hi)), 0.0)

        # Log-space asymptotic root jump when saturated 50/50 split freezes (0 cost on normal rows!)
        if has_obs and (w_diff_last == 0.0) and (min_az_last > 14.0):
            m_pos = tl.full([], _W3_F32_NEG_INF, dtype=tl.float32)
            m_neg = tl.full([], _W3_F32_NEG_INF, dtype=tl.float32)
            for b_start in range(0, b_i64, TILE_B):
                offs_b = b_start + lane_b
                b_mask = offs_b < b_i64
                if HAS_ERA:
                    if BLOCK_SIZE_ARG == 2 and ERA_FULL_D:
                        era_base = row * (2 * b_i64) + offs_b * 2
                        t0 = tl.load(era_ptr + era_base, mask=b_mask, other=1).to(tl.int32)
                        t1 = tl.load(era_ptr + era_base + 1, mask=b_mask, other=1).to(tl.int32)
                        t0_s = tl.where((t0 < -1) | (t0 > 1), -1, t0)
                        t1_s = tl.where((t1 < -1) | (t1 > 1), -1, t1)
                        tag = tl.minimum(t0_s, t1_s)
                    else:
                        tag_raw = tl.load(era_ptr + row * b_i64 + offs_b, mask=b_mask, other=1).to(
                            tl.int32
                        )
                        tag = tl.where((tag_raw < -1) | (tag_raw > 1), -1, tag_raw)
                    w = tl.where(
                        b_mask,
                        tl.where(tag == 1, 1.0, tl.where(tag == 0, STALE_W_F32, 0.0)),
                        0.0,
                    )
                    active = b_mask & (tag >= 0)
                else:
                    w = tl.where(b_mask, 1.0, 0.0)
                    active = b_mask

                if BLOCK_SIZE_ARG == 1:
                    x0 = tl.where(
                        active,
                        tl.load(x_ptr + row * b_i64 + offs_b, mask=active, other=0.0).to(
                            tl.float32
                        ),
                        0.0,
                    )
                    a0 = tl.abs(x0)
                    m_k = tl.maximum(a0, SQRT_EPS_F32)
                    s0 = a0 / m_k
                    se = SQRT_EPS_F32 / m_k
                    ell = tl.where(
                        active, 2.0 * libdevice.log(m_k) + libdevice.log(s0 * s0 + se * se), 0.0
                    )
                else:
                    base2 = row * (2 * b_i64) + offs_b * 2
                    x0 = tl.where(
                        active, tl.load(x_ptr + base2, mask=active, other=0.0).to(tl.float32), 0.0
                    )
                    x1 = tl.where(
                        active,
                        tl.load(x_ptr + base2 + 1, mask=active, other=0.0).to(tl.float32),
                        0.0,
                    )
                    a0 = tl.abs(x0)
                    a1 = tl.abs(x1)
                    m_k = tl.maximum(tl.maximum(a0, a1), SQRT_EPS_F32)
                    s0 = a0 / m_k
                    s1 = a1 / m_k
                    se = SQRT_EPS_F32 / m_k
                    ell = tl.where(
                        active,
                        2.0 * libdevice.log(m_k) + libdevice.log(s0 * s0 + s1 * s1 + se * se),
                        0.0,
                    )

                z_f = ell - t_cur
                pos_f = active & (w > 0.0) & (z_f > 0.0)
                neg_f = active & (w > 0.0) & (z_f < 0.0)
                lw_p = tl.where(
                    pos_f, libdevice.log(tl.where(pos_f, w, 1.0)) - ell, _W3_F32_NEG_INF
                )
                lw_n = tl.where(
                    neg_f, libdevice.log(tl.where(neg_f, w, 1.0)) + ell, _W3_F32_NEG_INF
                )
                m_pos = tl.maximum(m_pos, tl.max(lw_p, axis=0))
                m_neg = tl.maximum(m_neg, tl.max(lw_n, axis=0))

            s_pos = tl.zeros([], dtype=tl.float32)
            s_neg = tl.zeros([], dtype=tl.float32)
            for b_start in range(0, b_i64, TILE_B):
                offs_b = b_start + lane_b
                b_mask = offs_b < b_i64
                if HAS_ERA:
                    if BLOCK_SIZE_ARG == 2 and ERA_FULL_D:
                        era_base = row * (2 * b_i64) + offs_b * 2
                        t0 = tl.load(era_ptr + era_base, mask=b_mask, other=1).to(tl.int32)
                        t1 = tl.load(era_ptr + era_base + 1, mask=b_mask, other=1).to(tl.int32)
                        t0_s = tl.where((t0 < -1) | (t0 > 1), -1, t0)
                        t1_s = tl.where((t1 < -1) | (t1 > 1), -1, t1)
                        tag = tl.minimum(t0_s, t1_s)
                    else:
                        tag_raw = tl.load(era_ptr + row * b_i64 + offs_b, mask=b_mask, other=1).to(
                            tl.int32
                        )
                        tag = tl.where((tag_raw < -1) | (tag_raw > 1), -1, tag_raw)
                    w = tl.where(
                        b_mask,
                        tl.where(tag == 1, 1.0, tl.where(tag == 0, STALE_W_F32, 0.0)),
                        0.0,
                    )
                    active = b_mask & (tag >= 0)
                else:
                    w = tl.where(b_mask, 1.0, 0.0)
                    active = b_mask

                if BLOCK_SIZE_ARG == 1:
                    x0 = tl.where(
                        active,
                        tl.load(x_ptr + row * b_i64 + offs_b, mask=active, other=0.0).to(
                            tl.float32
                        ),
                        0.0,
                    )
                    a0 = tl.abs(x0)
                    m_k = tl.maximum(a0, SQRT_EPS_F32)
                    s0 = a0 / m_k
                    se = SQRT_EPS_F32 / m_k
                    ell = tl.where(
                        active, 2.0 * libdevice.log(m_k) + libdevice.log(s0 * s0 + se * se), 0.0
                    )
                else:
                    base2 = row * (2 * b_i64) + offs_b * 2
                    x0 = tl.where(
                        active, tl.load(x_ptr + base2, mask=active, other=0.0).to(tl.float32), 0.0
                    )
                    x1 = tl.where(
                        active,
                        tl.load(x_ptr + base2 + 1, mask=active, other=0.0).to(tl.float32),
                        0.0,
                    )
                    a0 = tl.abs(x0)
                    a1 = tl.abs(x1)
                    m_k = tl.maximum(tl.maximum(a0, a1), SQRT_EPS_F32)
                    s0 = a0 / m_k
                    s1 = a1 / m_k
                    se = SQRT_EPS_F32 / m_k
                    ell = tl.where(
                        active,
                        2.0 * libdevice.log(m_k) + libdevice.log(s0 * s0 + s1 * s1 + se * se),
                        0.0,
                    )

                z_f = ell - t_cur
                pos_f = active & (w > 0.0) & (z_f > 0.0)
                neg_f = active & (w > 0.0) & (z_f < 0.0)
                lw_p = tl.where(
                    pos_f, libdevice.log(tl.where(pos_f, w, 1.0)) - ell, _W3_F32_NEG_INF
                )
                lw_n = tl.where(
                    neg_f, libdevice.log(tl.where(neg_f, w, 1.0)) + ell, _W3_F32_NEG_INF
                )
                s_pos = s_pos + tl.sum(
                    tl.where(pos_f, _w3_exp_rn_f32(tl.where(pos_f, lw_p - m_pos, -100.0)), 0.0), 0
                )
                s_neg = s_neg + tl.sum(
                    tl.where(neg_f, _w3_exp_rn_f32(tl.where(neg_f, lw_n - m_neg, -100.0)), 0.0), 0
                )

            t_cur = 0.5 * (
                (m_neg + libdevice.log(tl.maximum(s_neg, 1.0)))
                - (m_pos + libdevice.log(tl.maximum(s_pos, 1.0)))
            )

        f32_nan = tl.full([], _W3_F32_BITS_NAN, dtype=tl.int32).to(tl.float32, bitcast=True)
        t_star = tl.where(has_nan, f32_nan, t_cur)
        tl.store(t_star_ptr + row, t_star, eviction_policy="evict_first")

        log_c = _W3_F32_LOG_C1 if BLOCK_SIZE_ARG == 1 else _W3_F32_LOG_C2
        log_s_m = log_c + 0.5 * t_star
        log_s_clamped = tl.minimum(tl.maximum(log_s_m, -170.0), 170.0)
        inv_half = 1.0 / _w3_exp_rn_f32(0.5 * log_s_clamped)
        alpha_era = libdevice.sqrt_rn(B.to(tl.float32) / (w_sum + 1.0)) if HAS_ERA else 1.0
        th = tl.load(theta_ptr).to(tl.float32)
        g_rad = 1.0 + 0.5 * _w3_tanh_rn_f32(th) * _w3_tanh_rn_f32(0.5 * log_s_m)

        # Pass 3: normalize & write output tiles
        for b_start in range(0, b_i64, TILE_B):
            offs_b = b_start + lane_b
            b_mask = offs_b < b_i64
            if HAS_ERA:
                if BLOCK_SIZE_ARG == 2 and ERA_FULL_D:
                    era_base = row * (2 * b_i64) + offs_b * 2
                    t0 = tl.load(era_ptr + era_base, mask=b_mask, other=1).to(tl.int32)
                    t1 = tl.load(era_ptr + era_base + 1, mask=b_mask, other=1).to(tl.int32)
                    t0_s = tl.where((t0 < -1) | (t0 > 1), -1, t0)
                    t1_s = tl.where((t1 < -1) | (t1 > 1), -1, t1)
                    tag = tl.minimum(t0_s, t1_s)
                else:
                    tag_raw = tl.load(era_ptr + row * b_i64 + offs_b, mask=b_mask, other=1).to(
                        tl.int32
                    )
                    tag = tl.where((tag_raw < -1) | (tag_raw > 1), -1, tag_raw)
                w = tl.where(
                    b_mask,
                    tl.where(tag == 1, 1.0, tl.where(tag == 0, STALE_W_F32, 0.0)),
                    0.0,
                )
                active = b_mask & (tag >= 0)
            else:
                w = tl.where(b_mask, 1.0, 0.0)
                active = b_mask

            sqrt_w = libdevice.sqrt_rn(w)
            gam = tl.load(gamma_ptr + offs_b, mask=b_mask, other=0.0).to(tl.float32)
            scale_out = tl.where(has_obs, gam * alpha_era * g_rad, 0.0)

            if BLOCK_SIZE_ARG == 1:
                x0 = tl.where(
                    active,
                    tl.load(x_ptr + row * b_i64 + offs_b, mask=active, other=0.0).to(tl.float32),
                    0.0,
                )
                x_tilde0 = (sqrt_w * (x0 * inv_half)) * inv_half
                hyp = _w3_hypot_f32(KAPPA_C_F32, tl.abs(x_tilde0))
                u0 = tl.where(
                    hyp == _W3_F32_POS_INF,
                    tl.where(x0 >= 0.0, KAPPA_C_F32, -KAPPA_C_F32),
                    (x_tilde0 / hyp) * KAPPA_C_F32,
                )
                y0 = tl.where(active, scale_out * u0, 0.0)
                y0 = tl.where(has_nan & active, f32_nan, y0)
                tl.store(
                    out_ptr + row * b_i64 + offs_b, y0, mask=b_mask, eviction_policy="evict_first"
                )
            else:
                base2 = row * (2 * b_i64) + offs_b * 2
                x0 = tl.where(
                    active,
                    tl.load(x_ptr + base2, mask=active, other=0.0).to(tl.float32),
                    0.0,
                )
                x1 = tl.where(
                    active,
                    tl.load(x_ptr + base2 + 1, mask=active, other=0.0).to(tl.float32),
                    0.0,
                )
                a0 = tl.abs(x0)
                a1 = tl.abs(x1)
                m_k = tl.maximum(tl.maximum(a0, a1), SQRT_EPS_F32)
                s0 = a0 / m_k
                s1 = a1 / m_k
                x_tilde0 = (sqrt_w * (x0 * inv_half)) * inv_half
                x_tilde1 = (sqrt_w * (x1 * inv_half)) * inv_half
                r_blk = _w3_hypot_f32(x_tilde0, x_tilde1)
                hyp = _w3_hypot_f32(KAPPA_C_F32, r_blk)
                r_dir = tl.maximum(libdevice.sqrt_rn(s0 * s0 + s1 * s1), _W3_F32_MIN_SCALE)
                dir0 = tl.where(x0 >= 0.0, s0, -s0) / r_dir
                dir1 = tl.where(x1 >= 0.0, s1, -s1) / r_dir
                u0 = tl.where(
                    hyp == _W3_F32_POS_INF, dir0 * KAPPA_C_F32, (x_tilde0 / hyp) * KAPPA_C_F32
                )
                u1 = tl.where(
                    hyp == _W3_F32_POS_INF, dir1 * KAPPA_C_F32, (x_tilde1 / hyp) * KAPPA_C_F32
                )
                y0 = tl.where(active, scale_out * u0, 0.0)
                y1 = tl.where(active, scale_out * u1, 0.0)
                y0 = tl.where(has_nan & active, f32_nan, y0)
                y1 = tl.where(has_nan & active, f32_nan, y1)
                tl.store(out_ptr + base2, y0, mask=b_mask, eviction_policy="evict_first")
                tl.store(out_ptr + base2 + 1, y1, mask=b_mask, eviction_policy="evict_first")

    @triton.jit
    def _hsr_norm_bwd_tiled_kernel(
        x_ptr,
        gamma_ptr,
        theta_ptr,
        era_ptr,
        t_star_ptr,
        dy_ptr,
        dx_ptr,
        dgamma_part_ptr,
        dtheta_part_ptr,
        M,
        B,
        KAPPA_C_F32: tl.float32,
        SQRT_EPS_F32: tl.float32,
        STALE_W_F32: tl.float32,
        BLOCK_SIZE_ARG: tl.constexpr,
        HAS_ERA: tl.constexpr,
        ERA_FULL_D: tl.constexpr,
        NEED_DGAMMA: tl.constexpr,
        NEED_DTHETA: tl.constexpr,
        TILE_B: tl.constexpr,
    ) -> None:
        """Multi-tile arbitrary-width zero-atomic HSRNorm IFT backward (D=4096+, STACK=0 B)."""
        pid = tl.program_id(0).to(tl.int64)
        stride_g = tl.num_programs(0).to(tl.int64)
        b_i64 = tl.zeros([], dtype=tl.int64) + B
        m_i64 = tl.zeros([], dtype=tl.int64) + M
        lane_b = tl.arange(0, TILE_B).to(tl.int64)

        th = tl.load(theta_ptr).to(tl.float32)
        tanh_th = _w3_tanh_rn_f32(th)
        e_m2th = _w3_exp_rn_f32(-2.0 * tl.abs(th))
        inv_1p_th = 1.0 / (1.0 + e_m2th)
        sech2_th = 4.0 * e_m2th * inv_1p_th * inv_1p_th
        log_c = _W3_F32_LOG_C1 if BLOCK_SIZE_ARG == 1 else _W3_F32_LOG_C2
        dth_acc = tl.zeros([], dtype=tl.float64)

        for row in range(pid, m_i64, stride_g):
            # Pass 1: row w_sum (skipped when HAS_ERA is False)
            if HAS_ERA:
                w_sum = tl.zeros([], dtype=tl.float32)
                for b_start in range(0, b_i64, TILE_B):
                    offs_b = b_start + lane_b
                    b_mask = offs_b < b_i64
                    if BLOCK_SIZE_ARG == 2 and ERA_FULL_D:
                        era_base = row * (2 * b_i64) + offs_b * 2
                        t0 = tl.load(era_ptr + era_base, mask=b_mask, other=1).to(tl.int32)
                        t1 = tl.load(era_ptr + era_base + 1, mask=b_mask, other=1).to(tl.int32)
                        t0_s = tl.where((t0 < -1) | (t0 > 1), -1, t0)
                        t1_s = tl.where((t1 < -1) | (t1 > 1), -1, t1)
                        tag = tl.minimum(t0_s, t1_s)
                    else:
                        tag_raw = tl.load(era_ptr + row * b_i64 + offs_b, mask=b_mask, other=1).to(
                            tl.int32
                        )
                        tag = tl.where((tag_raw < -1) | (tag_raw > 1), -1, tag_raw)
                    w = tl.where(
                        b_mask,
                        tl.where(tag == 1, 1.0, tl.where(tag == 0, STALE_W_F32, 0.0)),
                        0.0,
                    )
                    w_sum = w_sum + tl.sum(w, axis=0)
            else:
                w_sum = B.to(tl.float32)

            has_obs = w_sum > 0.0
            t_star = tl.load(t_star_ptr + row).to(tl.float32)
            log_s_m = log_c + 0.5 * t_star
            log_s_clamped = tl.minimum(tl.maximum(log_s_m, -170.0), 170.0)
            inv_half = 1.0 / _w3_exp_rn_f32(0.5 * log_s_clamped)
            alpha_era = libdevice.sqrt_rn(B.to(tl.float32) / (w_sum + 1.0)) if HAS_ERA else 1.0
            tanh_h = _w3_tanh_rn_f32(0.5 * log_s_m)
            e_m2h = _w3_exp_rn_f32(-tl.abs(log_s_m))
            inv_1p_h = 1.0 / (1.0 + e_m2h)
            sech2_h = 4.0 * e_m2h * inv_1p_h * inv_1p_h
            g_rad = 1.0 + 0.5 * tanh_th * tanh_h
            scale_g = tl.where(has_obs, alpha_era * g_rad, 0.0)

            dg_rad = tl.zeros([], dtype=tl.float32)
            dlog_s_from_x = tl.zeros([], dtype=tl.float32)
            max_log_a = tl.full([], _W3_F32_NEG_INF, dtype=tl.float32)

            # Pass 2: accumulate dg_rad, dlog_s_from_x, max_log_a, and exclusive dgamma_part[pid]
            for b_start in range(0, b_i64, TILE_B):
                offs_b = b_start + lane_b
                b_mask = offs_b < b_i64
                if HAS_ERA:
                    if BLOCK_SIZE_ARG == 2 and ERA_FULL_D:
                        era_base = row * (2 * b_i64) + offs_b * 2
                        t0 = tl.load(era_ptr + era_base, mask=b_mask, other=1).to(tl.int32)
                        t1 = tl.load(era_ptr + era_base + 1, mask=b_mask, other=1).to(tl.int32)
                        t0_s = tl.where((t0 < -1) | (t0 > 1), -1, t0)
                        t1_s = tl.where((t1 < -1) | (t1 > 1), -1, t1)
                        tag = tl.minimum(t0_s, t1_s)
                    else:
                        tag_raw = tl.load(era_ptr + row * b_i64 + offs_b, mask=b_mask, other=1).to(
                            tl.int32
                        )
                        tag = tl.where((tag_raw < -1) | (tag_raw > 1), -1, tag_raw)
                    w = tl.where(
                        b_mask,
                        tl.where(tag == 1, 1.0, tl.where(tag == 0, STALE_W_F32, 0.0)),
                        0.0,
                    )
                    active = b_mask & (tag >= 0)
                else:
                    w = tl.where(b_mask, 1.0, 0.0)
                    active = b_mask

                sqrt_w = libdevice.sqrt_rn(w)
                gam = tl.load(gamma_ptr + offs_b, mask=b_mask, other=0.0).to(tl.float32)
                scale_u = tl.where(has_obs, gam * alpha_era * g_rad, 0.0)

                if BLOCK_SIZE_ARG == 1:
                    x0 = tl.where(
                        active,
                        tl.load(x_ptr + row * b_i64 + offs_b, mask=active, other=0.0).to(
                            tl.float32
                        ),
                        0.0,
                    )
                    dy0 = tl.where(
                        active,
                        tl.load(dy_ptr + row * b_i64 + offs_b, mask=active, other=0.0).to(
                            tl.float32
                        ),
                        0.0,
                    )
                    a0 = tl.abs(x0)
                    m_k = tl.maximum(a0, SQRT_EPS_F32)
                    s0 = a0 / m_k
                    se = SQRT_EPS_F32 / m_k
                    ell = tl.where(
                        active, 2.0 * libdevice.log(m_k) + libdevice.log(s0 * s0 + se * se), 0.0
                    )
                    x_tilde0 = (sqrt_w * (x0 * inv_half)) * inv_half
                    hyp = _w3_hypot_f32(KAPPA_C_F32, tl.abs(x_tilde0))
                    is_inf_h = hyp == _W3_F32_POS_INF
                    cos_k = tl.where(is_inf_h, 0.0, KAPPA_C_F32 / hyp)
                    u0 = tl.where(
                        is_inf_h,
                        tl.where(x0 >= 0.0, KAPPA_C_F32, -KAPPA_C_F32),
                        (x_tilde0 / hyp) * KAPPA_C_F32,
                    )
                    du0 = dy0 * scale_u
                    if NEED_DGAMMA:
                        dg_ptr = dgamma_part_ptr + pid * b_i64 + offs_b
                        prev_dg = tl.load(dg_ptr, mask=b_mask, other=0.0)
                        tile_dg = tl.where(
                            active, dy0.to(tl.float64) * (scale_g * u0).to(tl.float64), 0.0
                        )
                        tl.store(dg_ptr, prev_dg + tile_dg, mask=b_mask)
                    dg_rad = dg_rad + tl.sum(tl.where(active, dy0 * gam * alpha_era * u0, 0.0), 0)
                    dlog_s_from_x = dlog_s_from_x - tl.sum(
                        tl.where(active, (cos_k * cos_k) * du0 * u0, 0.0), 0
                    )
                else:
                    base2 = row * (2 * b_i64) + offs_b * 2
                    x0 = tl.where(
                        active, tl.load(x_ptr + base2, mask=active, other=0.0).to(tl.float32), 0.0
                    )
                    x1 = tl.where(
                        active,
                        tl.load(x_ptr + base2 + 1, mask=active, other=0.0).to(tl.float32),
                        0.0,
                    )
                    dy0 = tl.where(
                        active, tl.load(dy_ptr + base2, mask=active, other=0.0).to(tl.float32), 0.0
                    )
                    dy1 = tl.where(
                        active,
                        tl.load(dy_ptr + base2 + 1, mask=active, other=0.0).to(tl.float32),
                        0.0,
                    )
                    a0 = tl.abs(x0)
                    a1 = tl.abs(x1)
                    m_k = tl.maximum(tl.maximum(a0, a1), SQRT_EPS_F32)
                    s0 = a0 / m_k
                    s1 = a1 / m_k
                    se = SQRT_EPS_F32 / m_k
                    ell = tl.where(
                        active,
                        2.0 * libdevice.log(m_k) + libdevice.log(s0 * s0 + s1 * s1 + se * se),
                        0.0,
                    )
                    x_tilde0 = (sqrt_w * (x0 * inv_half)) * inv_half
                    x_tilde1 = (sqrt_w * (x1 * inv_half)) * inv_half
                    r_blk = _w3_hypot_f32(x_tilde0, x_tilde1)
                    hyp = _w3_hypot_f32(KAPPA_C_F32, r_blk)
                    is_inf_h = hyp == _W3_F32_POS_INF
                    cos_k = tl.where(is_inf_h, 0.0, KAPPA_C_F32 / hyp)
                    r_dir = tl.maximum(libdevice.sqrt_rn(s0 * s0 + s1 * s1), _W3_F32_MIN_SCALE)
                    dir0 = tl.where(x0 >= 0.0, s0, -s0) / r_dir
                    dir1 = tl.where(x1 >= 0.0, s1, -s1) / r_dir
                    u0 = tl.where(is_inf_h, dir0 * KAPPA_C_F32, (x_tilde0 / hyp) * KAPPA_C_F32)
                    u1 = tl.where(is_inf_h, dir1 * KAPPA_C_F32, (x_tilde1 / hyp) * KAPPA_C_F32)
                    du0 = dy0 * scale_u
                    du1 = dy1 * scale_u
                    if NEED_DGAMMA:
                        dg_ptr = dgamma_part_ptr + pid * b_i64 + offs_b
                        prev_dg = tl.load(dg_ptr, mask=b_mask, other=0.0)
                        tile_dg = tl.where(
                            active,
                            (
                                dy0.to(tl.float64) * u0.to(tl.float64)
                                + dy1.to(tl.float64) * u1.to(tl.float64)
                            )
                            * scale_g.to(tl.float64),
                            0.0,
                        )
                        tl.store(dg_ptr, prev_dg + tile_dg, mask=b_mask)
                    dg_rad = dg_rad + tl.sum(
                        tl.where(active, (dy0 * u0 + dy1 * u1) * gam * alpha_era, 0.0), 0
                    )
                    dlog_s_from_x = dlog_s_from_x - tl.sum(
                        tl.where(active, (cos_k * cos_k) * (du0 * u0 + du1 * u1), 0.0), 0
                    )

                z_star = ell - t_star
                az = tl.abs(z_star)
                log_dp = -az - 2.0 * libdevice.log1p(_w3_exp_rn_f32(-az))
                pos_w = active & has_obs & (w > 0.0)
                log_w = tl.where(pos_w, libdevice.log(tl.where(pos_w, w, 1.0)), _W3_F32_NEG_INF)
                log_a = tl.where(pos_w, log_w + log_dp, _W3_F32_NEG_INF)
                max_log_a = tl.maximum(max_log_a, tl.max(log_a, axis=0))

            if NEED_DTHETA:
                dth_acc = dth_acc + tl.where(
                    has_obs, (dg_rad * 0.5 * sech2_th * tanh_h).to(tl.float64), 0.0
                )
            dlog_s_from_g = dg_rad * 0.25 * tanh_th * sech2_h
            dt_star = 0.5 * (dlog_s_from_g + dlog_s_from_x)
            max_log_a = tl.where(has_obs, max_log_a, 0.0)

            # Pass 3: compute max-shifted softmax denominator a_sum across tiles
            a_sum = tl.zeros([], dtype=tl.float32)
            for b_start in range(0, b_i64, TILE_B):
                offs_b = b_start + lane_b
                b_mask = offs_b < b_i64
                if HAS_ERA:
                    if BLOCK_SIZE_ARG == 2 and ERA_FULL_D:
                        era_base = row * (2 * b_i64) + offs_b * 2
                        t0 = tl.load(era_ptr + era_base, mask=b_mask, other=1).to(tl.int32)
                        t1 = tl.load(era_ptr + era_base + 1, mask=b_mask, other=1).to(tl.int32)
                        t0_s = tl.where((t0 < -1) | (t0 > 1), -1, t0)
                        t1_s = tl.where((t1 < -1) | (t1 > 1), -1, t1)
                        tag = tl.minimum(t0_s, t1_s)
                    else:
                        tag_raw = tl.load(era_ptr + row * b_i64 + offs_b, mask=b_mask, other=1).to(
                            tl.int32
                        )
                        tag = tl.where((tag_raw < -1) | (tag_raw > 1), -1, tag_raw)
                    w = tl.where(
                        b_mask,
                        tl.where(tag == 1, 1.0, tl.where(tag == 0, STALE_W_F32, 0.0)),
                        0.0,
                    )
                    active = b_mask & (tag >= 0)
                else:
                    w = tl.where(b_mask, 1.0, 0.0)
                    active = b_mask

                if BLOCK_SIZE_ARG == 1:
                    x0 = tl.where(
                        active,
                        tl.load(x_ptr + row * b_i64 + offs_b, mask=active, other=0.0).to(
                            tl.float32
                        ),
                        0.0,
                    )
                    a0 = tl.abs(x0)
                    m_k = tl.maximum(a0, SQRT_EPS_F32)
                    s0 = a0 / m_k
                    se = SQRT_EPS_F32 / m_k
                    ell = tl.where(
                        active, 2.0 * libdevice.log(m_k) + libdevice.log(s0 * s0 + se * se), 0.0
                    )
                else:
                    base2 = row * (2 * b_i64) + offs_b * 2
                    x0 = tl.where(
                        active, tl.load(x_ptr + base2, mask=active, other=0.0).to(tl.float32), 0.0
                    )
                    x1 = tl.where(
                        active,
                        tl.load(x_ptr + base2 + 1, mask=active, other=0.0).to(tl.float32),
                        0.0,
                    )
                    a0 = tl.abs(x0)
                    a1 = tl.abs(x1)
                    m_k = tl.maximum(tl.maximum(a0, a1), SQRT_EPS_F32)
                    s0 = a0 / m_k
                    s1 = a1 / m_k
                    se = SQRT_EPS_F32 / m_k
                    ell = tl.where(
                        active,
                        2.0 * libdevice.log(m_k) + libdevice.log(s0 * s0 + s1 * s1 + se * se),
                        0.0,
                    )

                z_star = ell - t_star
                az = tl.abs(z_star)
                log_dp = -az - 2.0 * libdevice.log1p(_w3_exp_rn_f32(-az))
                pos_w = active & has_obs & (w > 0.0)
                log_w = tl.where(pos_w, libdevice.log(tl.where(pos_w, w, 1.0)), _W3_F32_NEG_INF)
                log_a = tl.where(pos_w, log_w + log_dp, _W3_F32_NEG_INF)
                a_shifted = tl.where(
                    pos_w, _w3_exp_rn_f32(tl.where(pos_w, log_a - max_log_a, -100.0)), 0.0
                )
                a_sum = a_sum + tl.sum(a_shifted, axis=0)

            a_sum = tl.maximum(a_sum, 1.0)

            # Pass 4: compute & write dx tiles
            for b_start in range(0, b_i64, TILE_B):
                offs_b = b_start + lane_b
                b_mask = offs_b < b_i64
                if HAS_ERA:
                    if BLOCK_SIZE_ARG == 2 and ERA_FULL_D:
                        era_base = row * (2 * b_i64) + offs_b * 2
                        t0 = tl.load(era_ptr + era_base, mask=b_mask, other=1).to(tl.int32)
                        t1 = tl.load(era_ptr + era_base + 1, mask=b_mask, other=1).to(tl.int32)
                        t0_s = tl.where((t0 < -1) | (t0 > 1), -1, t0)
                        t1_s = tl.where((t1 < -1) | (t1 > 1), -1, t1)
                        tag = tl.minimum(t0_s, t1_s)
                    else:
                        tag_raw = tl.load(era_ptr + row * b_i64 + offs_b, mask=b_mask, other=1).to(
                            tl.int32
                        )
                        tag = tl.where((tag_raw < -1) | (tag_raw > 1), -1, tag_raw)
                    w = tl.where(
                        b_mask,
                        tl.where(tag == 1, 1.0, tl.where(tag == 0, STALE_W_F32, 0.0)),
                        0.0,
                    )
                    active = b_mask & (tag >= 0)
                else:
                    w = tl.where(b_mask, 1.0, 0.0)
                    active = b_mask

                sqrt_w = libdevice.sqrt_rn(w)
                gam = tl.load(gamma_ptr + offs_b, mask=b_mask, other=0.0).to(tl.float32)
                scale_u = tl.where(has_obs, gam * alpha_era * g_rad, 0.0)

                if BLOCK_SIZE_ARG == 1:
                    x0 = tl.where(
                        active,
                        tl.load(x_ptr + row * b_i64 + offs_b, mask=active, other=0.0).to(
                            tl.float32
                        ),
                        0.0,
                    )
                    dy0 = tl.where(
                        active,
                        tl.load(dy_ptr + row * b_i64 + offs_b, mask=active, other=0.0).to(
                            tl.float32
                        ),
                        0.0,
                    )
                    a0 = tl.abs(x0)
                    m_k = tl.maximum(a0, SQRT_EPS_F32)
                    s0 = a0 / m_k
                    se = SQRT_EPS_F32 / m_k
                    denom_s = s0 * s0 + se * se
                    ell = tl.where(active, 2.0 * libdevice.log(m_k) + libdevice.log(denom_s), 0.0)
                    x_tilde0 = (sqrt_w * (x0 * inv_half)) * inv_half
                    hyp = _w3_hypot_f32(KAPPA_C_F32, tl.abs(x_tilde0))
                    is_inf_h = hyp == _W3_F32_POS_INF
                    cos_k = tl.where(is_inf_h, 0.0, KAPPA_C_F32 / hyp)
                    du0 = dy0 * scale_u
                    dx_tilde0 = du0 * cos_k * cos_k * cos_k

                    z_star = ell - t_star
                    az = tl.abs(z_star)
                    log_dp = -az - 2.0 * libdevice.log1p(_w3_exp_rn_f32(-az))
                    pos_w = active & has_obs & (w > 0.0)
                    log_w = tl.where(pos_w, libdevice.log(tl.where(pos_w, w, 1.0)), _W3_F32_NEG_INF)
                    log_a = tl.where(pos_w, log_w + log_dp, _W3_F32_NEG_INF)
                    a_shifted = tl.where(
                        pos_w, _w3_exp_rn_f32(tl.where(pos_w, log_a - max_log_a, -100.0)), 0.0
                    )
                    dell = tl.where(pos_w, dt_star * (a_shifted / a_sum), 0.0)

                    dxb_dir0 = ((dx_tilde0 * sqrt_w) * inv_half) * inv_half
                    dxb_ell0 = (dell * (2.0 * (x0 / m_k) / denom_s)) / m_k
                    dx0 = tl.where(active & has_obs, dxb_dir0 + dxb_ell0, 0.0)
                    tl.store(
                        dx_ptr + row * b_i64 + offs_b,
                        dx0,
                        mask=b_mask,
                        eviction_policy="evict_first",
                    )
                else:
                    base2 = row * (2 * b_i64) + offs_b * 2
                    x0 = tl.where(
                        active, tl.load(x_ptr + base2, mask=active, other=0.0).to(tl.float32), 0.0
                    )
                    x1 = tl.where(
                        active,
                        tl.load(x_ptr + base2 + 1, mask=active, other=0.0).to(tl.float32),
                        0.0,
                    )
                    dy0 = tl.where(
                        active, tl.load(dy_ptr + base2, mask=active, other=0.0).to(tl.float32), 0.0
                    )
                    dy1 = tl.where(
                        active,
                        tl.load(dy_ptr + base2 + 1, mask=active, other=0.0).to(tl.float32),
                        0.0,
                    )
                    a0 = tl.abs(x0)
                    a1 = tl.abs(x1)
                    m_k = tl.maximum(tl.maximum(a0, a1), SQRT_EPS_F32)
                    s0 = a0 / m_k
                    s1 = a1 / m_k
                    se = SQRT_EPS_F32 / m_k
                    denom_s = s0 * s0 + s1 * s1 + se * se
                    ell = tl.where(active, 2.0 * libdevice.log(m_k) + libdevice.log(denom_s), 0.0)

                    x_tilde0 = (sqrt_w * (x0 * inv_half)) * inv_half
                    x_tilde1 = (sqrt_w * (x1 * inv_half)) * inv_half
                    r_blk = _w3_hypot_f32(x_tilde0, x_tilde1)
                    hyp = _w3_hypot_f32(KAPPA_C_F32, r_blk)
                    is_inf_h = hyp == _W3_F32_POS_INF
                    cos_k = tl.where(is_inf_h, 0.0, KAPPA_C_F32 / hyp)
                    r_dir = tl.maximum(libdevice.sqrt_rn(s0 * s0 + s1 * s1), _W3_F32_MIN_SCALE)
                    dir0 = tl.where(x0 >= 0.0, s0, -s0) / r_dir
                    dir1 = tl.where(x1 >= 0.0, s1, -s1) / r_dir
                    du0 = dy0 * scale_u
                    du1 = dy1 * scale_u
                    has_r = r_blk > 0.0
                    safe_r = tl.where(has_r & (~is_inf_h), r_blk, 1.0)
                    e0 = tl.where(is_inf_h, dir0, tl.where(has_r, x_tilde0 / safe_r, 0.0))
                    e1 = tl.where(is_inf_h, dir1, tl.where(has_r, x_tilde1 / safe_r, 0.0))
                    dot_e_du = e0 * du0 + e1 * du1
                    du_par0 = dot_e_du * e0
                    du_par1 = dot_e_du * e1
                    du_perp0 = du0 - du_par0
                    du_perp1 = du1 - du_par1
                    cos2 = cos_k * cos_k
                    cos3 = cos2 * cos_k
                    dx_tilde0 = tl.where(has_r, cos_k * du_perp0 + cos3 * du_par0, du0)
                    dx_tilde1 = tl.where(has_r, cos_k * du_perp1 + cos3 * du_par1, du1)

                    z_star = ell - t_star
                    az = tl.abs(z_star)
                    log_dp = -az - 2.0 * libdevice.log1p(_w3_exp_rn_f32(-az))
                    pos_w = active & has_obs & (w > 0.0)
                    log_w = tl.where(pos_w, libdevice.log(tl.where(pos_w, w, 1.0)), _W3_F32_NEG_INF)
                    log_a = tl.where(pos_w, log_w + log_dp, _W3_F32_NEG_INF)
                    a_shifted = tl.where(
                        pos_w, _w3_exp_rn_f32(tl.where(pos_w, log_a - max_log_a, -100.0)), 0.0
                    )
                    dell = tl.where(pos_w, dt_star * (a_shifted / a_sum), 0.0)

                    dxb_dir0 = ((dx_tilde0 * sqrt_w) * inv_half) * inv_half
                    dxb_dir1 = ((dx_tilde1 * sqrt_w) * inv_half) * inv_half
                    inv_md = 2.0 / denom_s
                    dxb_ell0 = (dell * ((x0 / m_k) * inv_md)) / m_k
                    dxb_ell1 = (dell * ((x1 / m_k) * inv_md)) / m_k
                    dx0 = tl.where(active & has_obs, dxb_dir0 + dxb_ell0, 0.0)
                    dx1 = tl.where(active & has_obs, dxb_dir1 + dxb_ell1, 0.0)
                    tl.store(dx_ptr + base2, dx0, mask=b_mask, eviction_policy="evict_first")
                    tl.store(dx_ptr + base2 + 1, dx1, mask=b_mask, eviction_policy="evict_first")

        if NEED_DTHETA:
            tl.store(dtheta_part_ptr + pid, dth_acc)

    # -----------------------------------------------------------------------
    # 2. ConicGLU Fused Forward & Analytical Backward Kernels
    # -----------------------------------------------------------------------

    @triton.jit
    def _conic_glu_fwd_kernel(
        g_ptr,
        u_ptr,
        tau_ptr,
        out_ptr,
        N_TOTAL,
        TAU_SCALAR_F32: tl.float32,
        TAU_IS_TENSOR: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ) -> None:
        """Overflow-free scale-factored ConicGLU forward in pure IEEE FP32."""
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = offs < N_TOTAL

        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if TAU_IS_TENSOR:
            tau = tl.load(tau_ptr).to(tl.float32)
        else:
            tau = TAU_SCALAR_F32

        m = tl.maximum(tl.maximum(tl.abs(g), tl.abs(u)), tl.maximum(tl.abs(tau), _W3_F32_MIN_SCALE))
        g_s = g / m
        u_s = u / m
        tau_s = tau / m
        r_s = libdevice.sqrt_rn(g_s * g_s + u_s * u_s + tau_s * tau_s)
        sig = _w3_sigmoid_safe_f32(g)
        silu_s = tl.where(sig > 0.0, g_s * sig, 0.0)
        y = (tau * silu_s) * (u / r_s)
        is_nan = (g != g) | (u != u) | (tau != tau)
        f32_nan = tl.full([], _W3_F32_BITS_NAN, dtype=tl.int32).to(tl.float32, bitcast=True)
        y = tl.where(is_nan, f32_nan, y)
        tl.store(out_ptr + offs, y, mask=mask, eviction_policy="evict_first")

    @triton.jit
    def _conic_glu_bwd_kernel(
        g_ptr,
        u_ptr,
        tau_ptr,
        dy_ptr,
        dg_ptr,
        du_ptr,
        dtau_part_ptr,
        N_TOTAL,
        TAU_SCALAR_F32: tl.float32,
        TAU_IS_TENSOR: tl.constexpr,
        NEED_DTAU: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ) -> None:
        """Cancellation-free, overflow-free ConicGLU analytical backward (0 atomics)."""
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = offs < N_TOTAL

        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if TAU_IS_TENSOR:
            tau = tl.load(tau_ptr).to(tl.float32)
        else:
            tau = TAU_SCALAR_F32

        m = tl.maximum(tl.maximum(tl.abs(g), tl.abs(u)), tl.maximum(tl.abs(tau), _W3_F32_MIN_SCALE))
        g_s = g / m
        u_s = u / m
        tau_s = tau / m
        inv_r_s = 1.0 / libdevice.sqrt_rn(g_s * g_s + u_s * u_s + tau_s * tau_s)
        g_hat = g_s * inv_r_s
        u_hat = u_s * inv_r_s
        tau_hat = tau_s * inv_r_s

        sig = _w3_sigmoid_safe_f32(g)
        neg_sig = _w3_sigmoid_safe_f32(-g)
        sig_pos = sig > 0.0
        g_hat_sig = tl.where(sig_pos, g_hat * sig, 0.0)

        # Cancellation-free identities: 1 - u_hat^2 == g_hat^2 + tau_hat^2, etc.
        du = dy * tau * g_hat_sig * (g_hat * g_hat + tau_hat * tau_hat)
        g_neg_sig = tl.where(neg_sig > 0.0, g * neg_sig, 0.0)
        dg = tl.where(
            sig_pos,
            dy * tau * u_hat * sig * ((u_hat * u_hat + tau_hat * tau_hat) + g_neg_sig),
            0.0,
        )

        is_nan = (g != g) | (u != u) | (tau != tau) | (dy != dy)
        f32_nan = tl.full([], _W3_F32_BITS_NAN, dtype=tl.int32).to(tl.float32, bitcast=True)
        dg = tl.where(is_nan, f32_nan, dg)
        du = tl.where(is_nan, f32_nan, du)
        tl.store(dg_ptr + offs, dg, mask=mask, eviction_policy="evict_first")
        tl.store(du_ptr + offs, du, mask=mask, eviction_policy="evict_first")

        if NEED_DTAU:
            dtau_e64 = (
                dy.to(tl.float64)
                * (g_hat_sig * (g_hat * g_hat + u_hat * u_hat)).to(tl.float64)
                * u.to(tl.float64)
            )
            dtau_e64 = tl.where(is_nan, f32_nan.to(tl.float64), dtau_e64)
            dtau_blk = tl.sum(tl.where(mask, dtau_e64, 0.0), axis=0)
            tl.store(dtau_part_ptr + pid, dtau_blk)

    # -----------------------------------------------------------------------
    # 3. BMDCRoPE Fused 4-Point Gauss-Hermite Real-Trig Forward & Backward
    # -----------------------------------------------------------------------

    @triton.jit
    def _bmdc_rope_fwd_kernel(
        u_ptr,
        tau_hi_ptr,
        tau_lo_ptr,
        raw_om_ptr,
        raw_sig_ptr,
        theta_gate_ptr,
        out_ptr,
        M,
        P,
        SIGMA_CAP_BITS: tl.int64,
        TAU_BROADCAST_P: tl.constexpr,
        HAS_TAU_LO: tl.constexpr,
        M_TILE: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ) -> None:
        """Coalesced 4-pt Gauss-Hermite real SO(2)^4 rotation (0 complex*, 100yr exact)."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_p = tl.program_id(1).to(tl.int64)
        offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
        p_mask = offs_p < P
        p_i64 = tl.zeros([], dtype=tl.int64) + P
        m_i64 = tl.zeros([], dtype=tl.int64) + M

        # Compute exact FP64 omega_eff[p, 0..3] ONCE per M_TILE rows -> split to DS-FP32
        half_pi64 = tl.full([], _W3_F64_BITS_HALF_PI, dtype=tl.int64).to(tl.float64, bitcast=True)
        c045_64 = tl.full([], _W3_F64_BITS_045, dtype=tl.int64).to(tl.float64, bitcast=True)
        sig_cap64 = tl.full([], SIGMA_CAP_BITS, dtype=tl.int64).to(tl.float64, bitcast=True)
        n0_64 = tl.full([], _W3_F64_BITS_GH_N0, dtype=tl.int64).to(tl.float64, bitcast=True)
        n1_64 = tl.full([], _W3_F64_BITS_GH_N1, dtype=tl.int64).to(tl.float64, bitcast=True)
        n2_64 = tl.full([], _W3_F64_BITS_GH_N2, dtype=tl.int64).to(tl.float64, bitcast=True)
        n3_64 = tl.full([], _W3_F64_BITS_GH_N3, dtype=tl.int64).to(tl.float64, bitcast=True)

        th_g64 = tl.load(theta_gate_ptr).to(tl.float64)
        g_gate64 = _w3_tanh_f64(th_g64)
        rom64 = tl.load(raw_om_ptr + offs_p, mask=p_mask, other=0.0).to(tl.float64)
        rsig64 = tl.load(raw_sig_ptr + offs_p, mask=p_mask, other=0.0).to(tl.float64)

        om_p64 = half_pi64 * _w3_tanh_f64(rom64)
        # Overflow-safe FP64 softplus: max(x, 0) + log1p(exp(-|x|))
        sp64 = tl.maximum(rsig64, 0.0) + _w3_log1p_unit_f64(libdevice.exp(-tl.abs(rsig64)))
        cap64 = tl.maximum(c045_64 * tl.abs(om_p64), sig_cap64)
        sig_p64 = tl.minimum(sp64, cap64)

        oe0_64 = g_gate64 * (om_p64 + sig_p64 * n0_64)
        oe1_64 = g_gate64 * (om_p64 + sig_p64 * n1_64)
        oe2_64 = g_gate64 * (om_p64 + sig_p64 * n2_64)
        oe3_64 = g_gate64 * (om_p64 + sig_p64 * n3_64)

        oh0 = oe0_64.to(tl.float32)
        ol0 = (oe0_64 - oh0.to(tl.float64)).to(tl.float32)
        oh1 = oe1_64.to(tl.float32)
        ol1 = (oe1_64 - oh1.to(tl.float64)).to(tl.float32)
        oh2 = oe2_64.to(tl.float32)
        ol2 = (oe2_64 - oh2.to(tl.float64)).to(tl.float32)
        oh3 = oe3_64.to(tl.float32)
        ol3 = (oe3_64 - oh3.to(tl.float64)).to(tl.float32)

        m_start = pid_m * M_TILE
        m_end = tl.minimum(m_start + M_TILE, m_i64)
        for m in range(m_start, m_end):
            u_base = (m * p_i64 + offs_p) * 2
            u0 = tl.load(u_ptr + u_base, mask=p_mask, other=0.0).to(tl.float32)
            u1 = tl.load(u_ptr + u_base + 1, mask=p_mask, other=0.0).to(tl.float32)

            if TAU_BROADCAST_P:
                t_hi = tl.load(tau_hi_ptr + m).to(tl.float32)
                if HAS_TAU_LO:
                    t_lo = tl.load(tau_lo_ptr + m).to(tl.float32)
                else:
                    t_lo = 0.0
            else:
                t_idx = m * p_i64 + offs_p
                t_hi = tl.load(tau_hi_ptr + t_idx, mask=p_mask, other=0.0).to(tl.float32)
                if HAS_TAU_LO:
                    t_lo = tl.load(tau_lo_ptr + t_idx, mask=p_mask, other=0.0).to(tl.float32)
                else:
                    t_lo = 0.0

            c0, s0 = _w3_cw_sincos_f32(t_hi, t_lo, oh0, ol0)
            c1, s1 = _w3_cw_sincos_f32(t_hi, t_lo, oh1, ol1)
            c2, s2 = _w3_cw_sincos_f32(t_hi, t_lo, oh2, ol2)
            c3, s3 = _w3_cw_sincos_f32(t_hi, t_lo, oh3, ol3)

            o_base = (m * p_i64 + offs_p) * 8
            tl.store(
                out_ptr + o_base + 0,
                _W3_F32_GH_SW_OUTER * (c0 * u0 - s0 * u1),
                mask=p_mask,
                eviction_policy="evict_first",
            )
            tl.store(
                out_ptr + o_base + 1,
                _W3_F32_GH_SW_OUTER * (s0 * u0 + c0 * u1),
                mask=p_mask,
                eviction_policy="evict_first",
            )
            tl.store(
                out_ptr + o_base + 2,
                _W3_F32_GH_SW_INNER * (c1 * u0 - s1 * u1),
                mask=p_mask,
                eviction_policy="evict_first",
            )
            tl.store(
                out_ptr + o_base + 3,
                _W3_F32_GH_SW_INNER * (s1 * u0 + c1 * u1),
                mask=p_mask,
                eviction_policy="evict_first",
            )
            tl.store(
                out_ptr + o_base + 4,
                _W3_F32_GH_SW_INNER * (c2 * u0 - s2 * u1),
                mask=p_mask,
                eviction_policy="evict_first",
            )
            tl.store(
                out_ptr + o_base + 5,
                _W3_F32_GH_SW_INNER * (s2 * u0 + c2 * u1),
                mask=p_mask,
                eviction_policy="evict_first",
            )
            tl.store(
                out_ptr + o_base + 6,
                _W3_F32_GH_SW_OUTER * (c3 * u0 - s3 * u1),
                mask=p_mask,
                eviction_policy="evict_first",
            )
            tl.store(
                out_ptr + o_base + 7,
                _W3_F32_GH_SW_OUTER * (s3 * u0 + c3 * u1),
                mask=p_mask,
                eviction_policy="evict_first",
            )

    @triton.jit
    def _bmdc_rope_bwd_kernel(
        u_ptr,
        tau_hi_ptr,
        tau_lo_ptr,
        raw_om_ptr,
        raw_sig_ptr,
        theta_gate_ptr,
        dout_ptr,
        du_ptr,
        dtau_ptr,
        domeff_part_ptr,
        M,
        P,
        G_M,
        SIGMA_CAP_BITS: tl.int64,
        TAU_BROADCAST_P: tl.constexpr,
        HAS_TAU_LO: tl.constexpr,
        NEED_DTAU: tl.constexpr,
        NEED_DOMEFF: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ) -> None:
        """Persistent zero-atomic analytical backward for 4-pt Gauss-Hermite BMDC-RoPE."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_p = tl.program_id(1).to(tl.int64)
        offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
        p_mask = offs_p < P
        p_i64 = tl.zeros([], dtype=tl.int64) + P
        m_i64 = tl.zeros([], dtype=tl.int64) + M
        gm_i64 = tl.zeros([], dtype=tl.int64) + G_M

        half_pi64 = tl.full([], _W3_F64_BITS_HALF_PI, dtype=tl.int64).to(tl.float64, bitcast=True)
        c045_64 = tl.full([], _W3_F64_BITS_045, dtype=tl.int64).to(tl.float64, bitcast=True)
        sig_cap64 = tl.full([], SIGMA_CAP_BITS, dtype=tl.int64).to(tl.float64, bitcast=True)
        n0_64 = tl.full([], _W3_F64_BITS_GH_N0, dtype=tl.int64).to(tl.float64, bitcast=True)
        n1_64 = tl.full([], _W3_F64_BITS_GH_N1, dtype=tl.int64).to(tl.float64, bitcast=True)
        n2_64 = tl.full([], _W3_F64_BITS_GH_N2, dtype=tl.int64).to(tl.float64, bitcast=True)
        n3_64 = tl.full([], _W3_F64_BITS_GH_N3, dtype=tl.int64).to(tl.float64, bitcast=True)

        th_g64 = tl.load(theta_gate_ptr).to(tl.float64)
        g_gate64 = _w3_tanh_f64(th_g64)
        rom64 = tl.load(raw_om_ptr + offs_p, mask=p_mask, other=0.0).to(tl.float64)
        rsig64 = tl.load(raw_sig_ptr + offs_p, mask=p_mask, other=0.0).to(tl.float64)

        om_p64 = half_pi64 * _w3_tanh_f64(rom64)
        sp64 = tl.maximum(rsig64, 0.0) + _w3_log1p_unit_f64(libdevice.exp(-tl.abs(rsig64)))
        cap64 = tl.maximum(c045_64 * tl.abs(om_p64), sig_cap64)
        sig_p64 = tl.minimum(sp64, cap64)

        oe0_64 = g_gate64 * (om_p64 + sig_p64 * n0_64)
        oe1_64 = g_gate64 * (om_p64 + sig_p64 * n1_64)
        oe2_64 = g_gate64 * (om_p64 + sig_p64 * n2_64)
        oe3_64 = g_gate64 * (om_p64 + sig_p64 * n3_64)

        oh0 = oe0_64.to(tl.float32)
        ol0 = (oe0_64 - oh0.to(tl.float64)).to(tl.float32)
        oh1 = oe1_64.to(tl.float32)
        ol1 = (oe1_64 - oh1.to(tl.float64)).to(tl.float32)
        oh2 = oe2_64.to(tl.float32)
        ol2 = (oe2_64 - oh2.to(tl.float64)).to(tl.float32)
        oh3 = oe3_64.to(tl.float32)
        ol3 = (oe3_64 - oh3.to(tl.float64)).to(tl.float32)

        acc0_64 = tl.zeros([BLOCK_P], dtype=tl.float64)
        acc1_64 = tl.zeros([BLOCK_P], dtype=tl.float64)
        acc2_64 = tl.zeros([BLOCK_P], dtype=tl.float64)
        acc3_64 = tl.zeros([BLOCK_P], dtype=tl.float64)

        for m in range(pid_m, m_i64, gm_i64):
            u_base = (m * p_i64 + offs_p) * 2
            u0 = tl.load(u_ptr + u_base, mask=p_mask, other=0.0).to(tl.float32)
            u1 = tl.load(u_ptr + u_base + 1, mask=p_mask, other=0.0).to(tl.float32)

            if TAU_BROADCAST_P:
                t_hi = tl.load(tau_hi_ptr + m).to(tl.float32)
                if HAS_TAU_LO:
                    t_lo = tl.load(tau_lo_ptr + m).to(tl.float32)
                else:
                    t_lo = 0.0
            else:
                t_idx = m * p_i64 + offs_p
                t_hi = tl.load(tau_hi_ptr + t_idx, mask=p_mask, other=0.0).to(tl.float32)
                if HAS_TAU_LO:
                    t_lo = tl.load(tau_lo_ptr + t_idx, mask=p_mask, other=0.0).to(tl.float32)
                else:
                    t_lo = 0.0

            o_base = (m * p_i64 + offs_p) * 8
            d00 = tl.load(dout_ptr + o_base + 0, mask=p_mask, other=0.0).to(tl.float32)
            d10 = tl.load(dout_ptr + o_base + 1, mask=p_mask, other=0.0).to(tl.float32)
            d01 = tl.load(dout_ptr + o_base + 2, mask=p_mask, other=0.0).to(tl.float32)
            d11 = tl.load(dout_ptr + o_base + 3, mask=p_mask, other=0.0).to(tl.float32)
            d02 = tl.load(dout_ptr + o_base + 4, mask=p_mask, other=0.0).to(tl.float32)
            d12 = tl.load(dout_ptr + o_base + 5, mask=p_mask, other=0.0).to(tl.float32)
            d03 = tl.load(dout_ptr + o_base + 6, mask=p_mask, other=0.0).to(tl.float32)
            d13 = tl.load(dout_ptr + o_base + 7, mask=p_mask, other=0.0).to(tl.float32)

            c0, s0 = _w3_cw_sincos_f32(t_hi, t_lo, oh0, ol0)
            c1, s1 = _w3_cw_sincos_f32(t_hi, t_lo, oh1, ol1)
            c2, s2 = _w3_cw_sincos_f32(t_hi, t_lo, oh2, ol2)
            c3, s3 = _w3_cw_sincos_f32(t_hi, t_lo, oh3, ol3)

            # Inverse SO(2) transpose for du = (du0, du1)
            du0 = (
                _W3_F32_GH_SW_OUTER * (c0 * d00 + s0 * d10)
                + _W3_F32_GH_SW_INNER * (c1 * d01 + s1 * d11)
                + _W3_F32_GH_SW_INNER * (c2 * d02 + s2 * d12)
                + _W3_F32_GH_SW_OUTER * (c3 * d03 + s3 * d13)
            )
            du1 = (
                _W3_F32_GH_SW_OUTER * (-s0 * d00 + c0 * d10)
                + _W3_F32_GH_SW_INNER * (-s1 * d01 + c1 * d11)
                + _W3_F32_GH_SW_INNER * (-s2 * d02 + c2 * d12)
                + _W3_F32_GH_SW_OUTER * (-s3 * d03 + c3 * d13)
            )
            tl.store(du_ptr + u_base, du0, mask=p_mask, eviction_policy="evict_first")
            tl.store(du_ptr + u_base + 1, du1, mask=p_mask, eviction_policy="evict_first")

            if NEED_DTAU or NEED_DOMEFF:
                r00 = _W3_F32_GH_SW_OUTER * (c0 * u0 - s0 * u1)
                r10 = _W3_F32_GH_SW_OUTER * (s0 * u0 + c0 * u1)
                r01 = _W3_F32_GH_SW_INNER * (c1 * u0 - s1 * u1)
                r11 = _W3_F32_GH_SW_INNER * (s1 * u0 + c1 * u1)
                r02 = _W3_F32_GH_SW_INNER * (c2 * u0 - s2 * u1)
                r12 = _W3_F32_GH_SW_INNER * (s2 * u0 + c2 * u1)
                r03 = _W3_F32_GH_SW_OUTER * (c3 * u0 - s3 * u1)
                r13 = _W3_F32_GH_SW_OUTER * (s3 * u0 + c3 * u1)

                da0 = d10 * r00 - d00 * r10
                da1 = d11 * r01 - d01 * r11
                da2 = d12 * r02 - d02 * r12
                da3 = d13 * r03 - d03 * r13

                if NEED_DTAU:
                    dtau_val = da0 * oh0 + da1 * oh1 + da2 * oh2 + da3 * oh3
                    tl.store(
                        dtau_ptr + m * p_i64 + offs_p,
                        dtau_val,
                        mask=p_mask,
                        eviction_policy="evict_first",
                    )

                if NEED_DOMEFF:
                    # W4-GPU-P1-03: exact FP64 accumulation (same 8x32-bit reg footprint,
                    # 0 overflow up to 1e300, STACK=0 B across sm_90/120/121!)
                    if HAS_TAU_LO:
                        tau64 = t_hi.to(tl.float64) + t_lo.to(tl.float64)
                    else:
                        tau64 = t_hi.to(tl.float64)
                    acc0_64 = acc0_64 + da0.to(tl.float64) * tau64
                    acc1_64 = acc1_64 + da1.to(tl.float64) * tau64
                    acc2_64 = acc2_64 + da2.to(tl.float64) * tau64
                    acc3_64 = acc3_64 + da3.to(tl.float64) * tau64

        if NEED_DOMEFF:
            p_base = (pid_m * p_i64 + offs_p) * 4
            tl.store(domeff_part_ptr + p_base + 0, acc0_64, mask=p_mask)
            tl.store(domeff_part_ptr + p_base + 1, acc1_64, mask=p_mask)
            tl.store(domeff_part_ptr + p_base + 2, acc2_64, mask=p_mask)
            tl.store(domeff_part_ptr + p_base + 3, acc3_64, mask=p_mask)

    @triton.jit
    def _bmdc_rope_param_epilogue_kernel(
        domeff_part_ptr,
        raw_om_ptr,
        raw_sig_ptr,
        theta_gate_ptr,
        draw_om_ptr,
        draw_sig_ptr,
        dth_part_ptr,
        G_M,
        P,
        SIGMA_CAP_BITS: tl.int64,
        NEED_DRAW_OM: tl.constexpr,
        NEED_DRAW_SIG: tl.constexpr,
        NEED_DTH: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ) -> None:
        """Zero-H2D fused FP64 parameter epilogue for BMDC-RoPE backward (CUDAGraph safe!)."""
        pid_p = tl.program_id(0).to(tl.int64)
        offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
        p_mask = offs_p < P
        p_i64 = tl.zeros([], dtype=tl.int64) + P

        d0 = tl.zeros([BLOCK_P], dtype=tl.float64)
        d1 = tl.zeros([BLOCK_P], dtype=tl.float64)
        d2 = tl.zeros([BLOCK_P], dtype=tl.float64)
        d3 = tl.zeros([BLOCK_P], dtype=tl.float64)
        for g in range(0, G_M):
            base = (g * p_i64 + offs_p) * 4
            d0 = d0 + tl.load(domeff_part_ptr + base + 0, mask=p_mask, other=0.0)
            d1 = d1 + tl.load(domeff_part_ptr + base + 1, mask=p_mask, other=0.0)
            d2 = d2 + tl.load(domeff_part_ptr + base + 2, mask=p_mask, other=0.0)
            d3 = d3 + tl.load(domeff_part_ptr + base + 3, mask=p_mask, other=0.0)

        half_pi64 = tl.full([], _W3_F64_BITS_HALF_PI, dtype=tl.int64).to(tl.float64, bitcast=True)
        c045_64 = tl.full([], _W3_F64_BITS_045, dtype=tl.int64).to(tl.float64, bitcast=True)
        sig_cap64 = tl.full([], SIGMA_CAP_BITS, dtype=tl.int64).to(tl.float64, bitcast=True)
        n0 = tl.full([], _W3_F64_BITS_GH_N0, dtype=tl.int64).to(tl.float64, bitcast=True)
        n1 = tl.full([], _W3_F64_BITS_GH_N1, dtype=tl.int64).to(tl.float64, bitcast=True)
        n2 = tl.full([], _W3_F64_BITS_GH_N2, dtype=tl.int64).to(tl.float64, bitcast=True)
        n3 = tl.full([], _W3_F64_BITS_GH_N3, dtype=tl.int64).to(tl.float64, bitcast=True)

        th64 = tl.load(theta_gate_ptr).to(tl.float64)
        g_gate = _w3_tanh_f64(th64)
        rom64 = tl.load(raw_om_ptr + offs_p, mask=p_mask, other=0.0).to(tl.float64)
        rsig64 = tl.load(raw_sig_ptr + offs_p, mask=p_mask, other=0.0).to(tl.float64)

        tanh_rom = _w3_tanh_f64(rom64)
        om_p = half_pi64 * tanh_rom
        sp = tl.maximum(rsig64, 0.0) + _w3_log1p_unit_f64(libdevice.exp(-tl.abs(rsig64)))
        cap_raw = c045_64 * tl.abs(om_p)
        cap_v = tl.maximum(cap_raw, sig_cap64)
        sig_p = tl.minimum(sp, cap_v)

        if NEED_DTH:
            b0 = om_p + sig_p * n0
            b1 = om_p + sig_p * n1
            b2 = om_p + sig_p * n2
            b3 = om_p + sig_p * n3
            dg_blk = tl.sum(tl.where(p_mask, d0 * b0 + d1 * b1 + d2 * b2 + d3 * b3, 0.0), axis=0)
            tl.store(dth_part_ptr + pid_p, dg_blk * (1.0 - g_gate * g_gate))

        d_om_p = (d0 + d1 + d2 + d3) * g_gate
        d_sig_p = (d0 * n0 + d1 * n1 + d2 * n2 + d3 * n3) * g_gate

        w_sp = tl.where(sp < cap_v, 1.0, tl.where(sp == cap_v, 0.5, 0.0))
        w_cap = 1.0 - w_sp

        if NEED_DRAW_SIG:
            pos_r = rsig64 >= 0.0
            ez_n = libdevice.exp(tl.where(pos_r, -rsig64, 0.0))
            ez_p = libdevice.exp(tl.where(pos_r, 0.0, rsig64))
            sig_r = tl.where(pos_r, 1.0 / (1.0 + ez_n), ez_p / (1.0 + ez_p))
            tl.store(draw_sig_ptr + offs_p, (d_sig_p * w_sp * sig_r).to(tl.float32), mask=p_mask)

        if NEED_DRAW_OM:
            d_cap_raw = tl.where(cap_raw >= sig_cap64, d_sig_p * w_cap, 0.0)
            sign_om = tl.where(om_p > 0.0, 1.0, tl.where(om_p < 0.0, -1.0, 0.0))
            d_om_tot = d_om_p + c045_64 * sign_om * d_cap_raw
            draw_om = (d_om_tot * half_pi64 * (1.0 - tanh_rom * tanh_rom)).to(tl.float32)
            tl.store(draw_om_ptr + offs_p, draw_om, mask=p_mask)

    # -----------------------------------------------------------------------
    # 4. ISOmHCResidual Fused Stream Mixing Kernels (S=4 Rodrigues, Small-S,
    #    and Tiled S>=16 tl.dot(..., input_precision="ieee"))
    # -----------------------------------------------------------------------

    @triton.jit
    def _iso_mhc_compute_h4_inline(
        skew_vec_ptr, rho_ptr, RHO_SCALAR_F32: tl.float32, RHO_IS_TENSOR: tl.constexpr
    ):
        """Compute exact 4x4 SO(3) Helmert-Rodrigues H_res in scalar FP64 -> FP32."""
        a0 = tl.load(skew_vec_ptr + 0).to(tl.float64)
        a1 = tl.load(skew_vec_ptr + 1).to(tl.float64)
        a2 = tl.load(skew_vec_ptr + 2).to(tl.float64)
        if RHO_IS_TENSOR:
            rho = tl.load(rho_ptr).to(tl.float64)
        else:
            rho = RHO_SCALAR_F32.to(tl.float64)

        sc = 2.0 / (1.0 + a0 * a0 + a1 * a1 + a2 * a2)
        q00 = 1.0 - sc * (a1 * a1 + a2 * a2)
        q01 = sc * (a2 + a0 * a1)
        q02 = sc * (-a1 + a0 * a2)
        q10 = sc * (-a2 + a0 * a1)
        q11 = 1.0 - sc * (a0 * a0 + a2 * a2)
        q12 = sc * (a0 + a1 * a2)
        q20 = sc * (a1 + a0 * a2)
        q21 = sc * (-a0 + a1 * a2)
        q22 = 1.0 - sc * (a0 * a0 + a1 * a1)

        u00 = tl.full([], _W3_F64_BITS_INV_SQRT2, dtype=tl.int64).to(tl.float64, bitcast=True)
        u01 = tl.full([], _W3_F64_BITS_INV_SQRT6, dtype=tl.int64).to(tl.float64, bitcast=True)
        u02 = tl.full([], _W3_F64_BITS_INV_SQRT12, dtype=tl.int64).to(tl.float64, bitcast=True)

        m00 = u00 * q00 + u01 * q10 + u02 * q20
        m01 = u00 * q01 + u01 * q11 + u02 * q21
        m02 = u00 * q02 + u01 * q12 + u02 * q22
        m10 = -u00 * q00 + u01 * q10 + u02 * q20
        m11 = -u00 * q01 + u01 * q11 + u02 * q21
        m12 = -u00 * q02 + u01 * q12 + u02 * q22
        m20 = -2.0 * u01 * q10 + u02 * q20
        m21 = -2.0 * u01 * q11 + u02 * q21
        m22 = -2.0 * u01 * q12 + u02 * q22
        m30 = -3.0 * u02 * q20
        m31 = -3.0 * u02 * q21
        m32 = -3.0 * u02 * q22

        h00 = (0.25 + rho * (m00 * u00 + m01 * u01 + m02 * u02)).to(tl.float32)
        h01 = (0.25 + rho * (-m00 * u00 + m01 * u01 + m02 * u02)).to(tl.float32)
        h02 = (0.25 + rho * (-2.0 * m01 * u01 + m02 * u02)).to(tl.float32)
        h03 = (0.25 + rho * (-3.0 * m02 * u02)).to(tl.float32)

        h10 = (0.25 + rho * (m10 * u00 + m11 * u01 + m12 * u02)).to(tl.float32)
        h11 = (0.25 + rho * (-m10 * u00 + m11 * u01 + m12 * u02)).to(tl.float32)
        h12 = (0.25 + rho * (-2.0 * m11 * u01 + m12 * u02)).to(tl.float32)
        h13 = (0.25 + rho * (-3.0 * m12 * u02)).to(tl.float32)

        h20 = (0.25 + rho * (m20 * u00 + m21 * u01 + m22 * u02)).to(tl.float32)
        h21 = (0.25 + rho * (-m20 * u00 + m21 * u01 + m22 * u02)).to(tl.float32)
        h22 = (0.25 + rho * (-2.0 * m21 * u01 + m22 * u02)).to(tl.float32)
        h23 = (0.25 + rho * (-3.0 * m22 * u02)).to(tl.float32)

        h30 = (0.25 + rho * (m30 * u00 + m31 * u01 + m32 * u02)).to(tl.float32)
        h31 = (0.25 + rho * (-m30 * u00 + m31 * u01 + m32 * u02)).to(tl.float32)
        h32 = (0.25 + rho * (-2.0 * m31 * u01 + m32 * u02)).to(tl.float32)
        h33 = (0.25 + rho * (-3.0 * m32 * u02)).to(tl.float32)

        return (
            h00,
            h01,
            h02,
            h03,
            h10,
            h11,
            h12,
            h13,
            h20,
            h21,
            h22,
            h23,
            h30,
            h31,
            h32,
            h33,
        )

    @triton.jit
    def _iso_mhc_s4_fwd_kernel(
        x_ptr,
        h_ptr,
        skew_vec_ptr,
        rho_ptr,
        out_ptr,
        M,
        D,
        N_D_TILES,
        RHO_SCALAR_F32: tl.float32,
        FROM_SKEW_VEC: tl.constexpr,
        RHO_IS_TENSOR: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        """Canonical S=4 fused Rodrigues-Cayley register-FMA stream mixer (0 SMEM, STACK=0)."""
        pid = tl.program_id(0).to(tl.int64)
        nd_i64 = tl.zeros([], dtype=tl.int64) + N_D_TILES
        m_idx = pid // nd_i64
        d_tile = pid - m_idx * nd_i64
        if m_idx >= M:
            return
        offs_d = d_tile * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = offs_d < D
        d_i64 = tl.zeros([], dtype=tl.int64) + D

        if FROM_SKEW_VEC:
            (
                h00,
                h01,
                h02,
                h03,
                h10,
                h11,
                h12,
                h13,
                h20,
                h21,
                h22,
                h23,
                h30,
                h31,
                h32,
                h33,
            ) = _iso_mhc_compute_h4_inline(skew_vec_ptr, rho_ptr, RHO_SCALAR_F32, RHO_IS_TENSOR)
        else:
            h00 = tl.load(h_ptr + 0).to(tl.float32)
            h01 = tl.load(h_ptr + 1).to(tl.float32)
            h02 = tl.load(h_ptr + 2).to(tl.float32)
            h03 = tl.load(h_ptr + 3).to(tl.float32)
            h10 = tl.load(h_ptr + 4).to(tl.float32)
            h11 = tl.load(h_ptr + 5).to(tl.float32)
            h12 = tl.load(h_ptr + 6).to(tl.float32)
            h13 = tl.load(h_ptr + 7).to(tl.float32)
            h20 = tl.load(h_ptr + 8).to(tl.float32)
            h21 = tl.load(h_ptr + 9).to(tl.float32)
            h22 = tl.load(h_ptr + 10).to(tl.float32)
            h23 = tl.load(h_ptr + 11).to(tl.float32)
            h30 = tl.load(h_ptr + 12).to(tl.float32)
            h31 = tl.load(h_ptr + 13).to(tl.float32)
            h32 = tl.load(h_ptr + 14).to(tl.float32)
            h33 = tl.load(h_ptr + 15).to(tl.float32)

        base = m_idx * (4 * d_i64) + offs_d
        x0 = tl.load(x_ptr + base + 0 * d_i64, mask=d_mask, other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + base + 1 * d_i64, mask=d_mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + base + 2 * d_i64, mask=d_mask, other=0.0).to(tl.float32)
        x3 = tl.load(x_ptr + base + 3 * d_i64, mask=d_mask, other=0.0).to(tl.float32)

        y0 = h00 * x0 + h01 * x1 + h02 * x2 + h03 * x3
        y1 = h10 * x0 + h11 * x1 + h12 * x2 + h13 * x3
        y2 = h20 * x0 + h21 * x1 + h22 * x2 + h23 * x3
        y3 = h30 * x0 + h31 * x1 + h32 * x2 + h33 * x3

        tl.store(out_ptr + base + 0 * d_i64, y0, mask=d_mask, eviction_policy="evict_first")
        tl.store(out_ptr + base + 1 * d_i64, y1, mask=d_mask, eviction_policy="evict_first")
        tl.store(out_ptr + base + 2 * d_i64, y2, mask=d_mask, eviction_policy="evict_first")
        tl.store(out_ptr + base + 3 * d_i64, y3, mask=d_mask, eviction_policy="evict_first")

    @triton.jit
    def _iso_mhc_s4_bwd_kernel(
        x_ptr,
        dy_ptr,
        h_ptr,
        skew_vec_ptr,
        rho_ptr,
        dx_ptr,
        dh_part_ptr,
        M,
        D,
        N_D_TILES,
        TOTAL_TILES,
        RHO_SCALAR_F32: tl.float32,
        FROM_SKEW_VEC: tl.constexpr,
        RHO_IS_TENSOR: tl.constexpr,
        NEED_DH: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        """Persistent zero-atomic S=4 ISO-mHC backward (FP32 tile dots + FP64 scalar sums)."""
        pid = tl.program_id(0).to(tl.int64)
        stride_g = tl.num_programs(0).to(tl.int64)
        nd_i64 = tl.zeros([], dtype=tl.int64) + N_D_TILES
        tot_i64 = tl.zeros([], dtype=tl.int64) + TOTAL_TILES
        d_i64 = tl.zeros([], dtype=tl.int64) + D
        lane_d = tl.arange(0, BLOCK_D).to(tl.int64)

        if FROM_SKEW_VEC:
            (
                h00,
                h01,
                h02,
                h03,
                h10,
                h11,
                h12,
                h13,
                h20,
                h21,
                h22,
                h23,
                h30,
                h31,
                h32,
                h33,
            ) = _iso_mhc_compute_h4_inline(skew_vec_ptr, rho_ptr, RHO_SCALAR_F32, RHO_IS_TENSOR)
        else:
            h00 = tl.load(h_ptr + 0).to(tl.float32)
            h01 = tl.load(h_ptr + 1).to(tl.float32)
            h02 = tl.load(h_ptr + 2).to(tl.float32)
            h03 = tl.load(h_ptr + 3).to(tl.float32)
            h10 = tl.load(h_ptr + 4).to(tl.float32)
            h11 = tl.load(h_ptr + 5).to(tl.float32)
            h12 = tl.load(h_ptr + 6).to(tl.float32)
            h13 = tl.load(h_ptr + 7).to(tl.float32)
            h20 = tl.load(h_ptr + 8).to(tl.float32)
            h21 = tl.load(h_ptr + 9).to(tl.float32)
            h22 = tl.load(h_ptr + 10).to(tl.float32)
            h23 = tl.load(h_ptr + 11).to(tl.float32)
            h30 = tl.load(h_ptr + 12).to(tl.float32)
            h31 = tl.load(h_ptr + 13).to(tl.float32)
            h32 = tl.load(h_ptr + 14).to(tl.float32)
            h33 = tl.load(h_ptr + 15).to(tl.float32)

        dh00 = tl.zeros([], dtype=tl.float64)
        dh01 = tl.zeros([], dtype=tl.float64)
        dh02 = tl.zeros([], dtype=tl.float64)
        dh03 = tl.zeros([], dtype=tl.float64)
        dh10 = tl.zeros([], dtype=tl.float64)
        dh11 = tl.zeros([], dtype=tl.float64)
        dh12 = tl.zeros([], dtype=tl.float64)
        dh13 = tl.zeros([], dtype=tl.float64)
        dh20 = tl.zeros([], dtype=tl.float64)
        dh21 = tl.zeros([], dtype=tl.float64)
        dh22 = tl.zeros([], dtype=tl.float64)
        dh23 = tl.zeros([], dtype=tl.float64)
        dh30 = tl.zeros([], dtype=tl.float64)
        dh31 = tl.zeros([], dtype=tl.float64)
        dh32 = tl.zeros([], dtype=tl.float64)
        dh33 = tl.zeros([], dtype=tl.float64)

        for tile_id in range(pid, tot_i64, stride_g):
            m_idx = tile_id // nd_i64
            d_tile = tile_id - m_idx * nd_i64
            offs_d = d_tile * BLOCK_D + lane_d
            d_mask = offs_d < d_i64
            base = m_idx * (4 * d_i64) + offs_d

            dy0 = tl.load(dy_ptr + base + 0 * d_i64, mask=d_mask, other=0.0).to(tl.float32)
            dy1 = tl.load(dy_ptr + base + 1 * d_i64, mask=d_mask, other=0.0).to(tl.float32)
            dy2 = tl.load(dy_ptr + base + 2 * d_i64, mask=d_mask, other=0.0).to(tl.float32)
            dy3 = tl.load(dy_ptr + base + 3 * d_i64, mask=d_mask, other=0.0).to(tl.float32)

            dx0 = h00 * dy0 + h10 * dy1 + h20 * dy2 + h30 * dy3
            dx1 = h01 * dy0 + h11 * dy1 + h21 * dy2 + h31 * dy3
            dx2 = h02 * dy0 + h12 * dy1 + h22 * dy2 + h32 * dy3
            dx3 = h03 * dy0 + h13 * dy1 + h23 * dy2 + h33 * dy3

            tl.store(dx_ptr + base + 0 * d_i64, dx0, mask=d_mask, eviction_policy="evict_first")
            tl.store(dx_ptr + base + 1 * d_i64, dx1, mask=d_mask, eviction_policy="evict_first")
            tl.store(dx_ptr + base + 2 * d_i64, dx2, mask=d_mask, eviction_policy="evict_first")
            tl.store(dx_ptr + base + 3 * d_i64, dx3, mask=d_mask, eviction_policy="evict_first")

            if NEED_DH:
                x0 = tl.load(x_ptr + base + 0 * d_i64, mask=d_mask, other=0.0).to(tl.float32)
                x1 = tl.load(x_ptr + base + 1 * d_i64, mask=d_mask, other=0.0).to(tl.float32)
                x2 = tl.load(x_ptr + base + 2 * d_i64, mask=d_mask, other=0.0).to(tl.float32)
                x3 = tl.load(x_ptr + base + 3 * d_i64, mask=d_mask, other=0.0).to(tl.float32)

                dh00 += tl.sum(dy0 * x0, axis=0).to(tl.float64)
                dh01 += tl.sum(dy0 * x1, axis=0).to(tl.float64)
                dh02 += tl.sum(dy0 * x2, axis=0).to(tl.float64)
                dh03 += tl.sum(dy0 * x3, axis=0).to(tl.float64)
                dh10 += tl.sum(dy1 * x0, axis=0).to(tl.float64)
                dh11 += tl.sum(dy1 * x1, axis=0).to(tl.float64)
                dh12 += tl.sum(dy1 * x2, axis=0).to(tl.float64)
                dh13 += tl.sum(dy1 * x3, axis=0).to(tl.float64)
                dh20 += tl.sum(dy2 * x0, axis=0).to(tl.float64)
                dh21 += tl.sum(dy2 * x1, axis=0).to(tl.float64)
                dh22 += tl.sum(dy2 * x2, axis=0).to(tl.float64)
                dh23 += tl.sum(dy2 * x3, axis=0).to(tl.float64)
                dh30 += tl.sum(dy3 * x0, axis=0).to(tl.float64)
                dh31 += tl.sum(dy3 * x1, axis=0).to(tl.float64)
                dh32 += tl.sum(dy3 * x2, axis=0).to(tl.float64)
                dh33 += tl.sum(dy3 * x3, axis=0).to(tl.float64)

        if NEED_DH:
            pbase = pid * 16
            tl.store(dh_part_ptr + pbase + 0, dh00)
            tl.store(dh_part_ptr + pbase + 1, dh01)
            tl.store(dh_part_ptr + pbase + 2, dh02)
            tl.store(dh_part_ptr + pbase + 3, dh03)
            tl.store(dh_part_ptr + pbase + 4, dh10)
            tl.store(dh_part_ptr + pbase + 5, dh11)
            tl.store(dh_part_ptr + pbase + 6, dh12)
            tl.store(dh_part_ptr + pbase + 7, dh13)
            tl.store(dh_part_ptr + pbase + 8, dh20)
            tl.store(dh_part_ptr + pbase + 9, dh21)
            tl.store(dh_part_ptr + pbase + 10, dh22)
            tl.store(dh_part_ptr + pbase + 11, dh23)
            tl.store(dh_part_ptr + pbase + 12, dh30)
            tl.store(dh_part_ptr + pbase + 13, dh31)
            tl.store(dh_part_ptr + pbase + 14, dh32)
            tl.store(dh_part_ptr + pbase + 15, dh33)

    @triton.jit
    def _iso_mhc_s4_param_epilogue_kernel(
        dh_part_ptr,
        skew_vec_ptr,
        rho_ptr,
        dskew_ptr,
        drho_ptr,
        N_GROUPS,
        RHO_SCALAR_BITS: tl.int64,
        RHO_IS_TENSOR: tl.constexpr,
        NEED_DSKEW: tl.constexpr,
        NEED_DRHO: tl.constexpr,
    ) -> None:
        """Single-CTA zero-H2D FP64 pullback dH[G,16] -> (d_skew_vec[3], d_rho[1])."""
        dh00 = tl.zeros([], dtype=tl.float64)
        dh01 = tl.zeros([], dtype=tl.float64)
        dh02 = tl.zeros([], dtype=tl.float64)
        dh03 = tl.zeros([], dtype=tl.float64)
        dh10 = tl.zeros([], dtype=tl.float64)
        dh11 = tl.zeros([], dtype=tl.float64)
        dh12 = tl.zeros([], dtype=tl.float64)
        dh13 = tl.zeros([], dtype=tl.float64)
        dh20 = tl.zeros([], dtype=tl.float64)
        dh21 = tl.zeros([], dtype=tl.float64)
        dh22 = tl.zeros([], dtype=tl.float64)
        dh23 = tl.zeros([], dtype=tl.float64)
        dh30 = tl.zeros([], dtype=tl.float64)
        dh31 = tl.zeros([], dtype=tl.float64)
        dh32 = tl.zeros([], dtype=tl.float64)
        dh33 = tl.zeros([], dtype=tl.float64)

        for g in range(0, N_GROUPS):
            p = g * 16
            dh00 += tl.load(dh_part_ptr + p + 0)
            dh01 += tl.load(dh_part_ptr + p + 1)
            dh02 += tl.load(dh_part_ptr + p + 2)
            dh03 += tl.load(dh_part_ptr + p + 3)
            dh10 += tl.load(dh_part_ptr + p + 4)
            dh11 += tl.load(dh_part_ptr + p + 5)
            dh12 += tl.load(dh_part_ptr + p + 6)
            dh13 += tl.load(dh_part_ptr + p + 7)
            dh20 += tl.load(dh_part_ptr + p + 8)
            dh21 += tl.load(dh_part_ptr + p + 9)
            dh22 += tl.load(dh_part_ptr + p + 10)
            dh23 += tl.load(dh_part_ptr + p + 11)
            dh30 += tl.load(dh_part_ptr + p + 12)
            dh31 += tl.load(dh_part_ptr + p + 13)
            dh32 += tl.load(dh_part_ptr + p + 14)
            dh33 += tl.load(dh_part_ptr + p + 15)

        u0 = tl.full([], _W3_F64_BITS_INV_SQRT2, dtype=tl.int64).to(tl.float64, bitcast=True)
        u1 = tl.full([], _W3_F64_BITS_INV_SQRT6, dtype=tl.int64).to(tl.float64, bitcast=True)
        u2 = tl.full([], _W3_F64_BITS_INV_SQRT12, dtype=tl.int64).to(tl.float64, bitcast=True)

        # T = U_p^T @ dH (3x4):
        # col0 of U_p = (u0, -u0, 0, 0)
        # col1 of U_p = (u1,  u1, -2*u1, 0)
        # col2 of U_p = (u2,  u2,    u2, -3*u2)
        t00 = u0 * (dh00 - dh10)
        t01 = u0 * (dh01 - dh11)
        t02 = u0 * (dh02 - dh12)
        t03 = u0 * (dh03 - dh13)

        t10 = u1 * (dh00 + dh10 - 2.0 * dh20)
        t11 = u1 * (dh01 + dh11 - 2.0 * dh21)
        t12 = u1 * (dh02 + dh12 - 2.0 * dh22)
        t13 = u1 * (dh03 + dh13 - 2.0 * dh23)

        t20 = u2 * (dh00 + dh10 + dh20 - 3.0 * dh30)
        t21 = u2 * (dh01 + dh11 + dh21 - 3.0 * dh31)
        t22 = u2 * (dh02 + dh12 + dh22 - 3.0 * dh32)
        t23 = u2 * (dh03 + dh13 + dh23 - 3.0 * dh33)

        # M = T @ U_p (3x3)
        mg00 = u0 * (t00 - t01)
        mg01 = u1 * (t00 + t01 - 2.0 * t02)
        mg02 = u2 * (t00 + t01 + t02 - 3.0 * t03)

        mg10 = u0 * (t10 - t11)
        mg11 = u1 * (t10 + t11 - 2.0 * t12)
        mg12 = u2 * (t10 + t11 + t12 - 3.0 * t13)

        mg20 = u0 * (t20 - t21)
        mg21 = u1 * (t20 + t21 - 2.0 * t22)
        mg22 = u2 * (t20 + t21 + t22 - 3.0 * t23)

        a0 = tl.load(skew_vec_ptr + 0).to(tl.float64)
        a1 = tl.load(skew_vec_ptr + 1).to(tl.float64)
        a2 = tl.load(skew_vec_ptr + 2).to(tl.float64)
        if RHO_IS_TENSOR:
            rho = tl.load(rho_ptr).to(tl.float64)
        else:
            rho = tl.full([], RHO_SCALAR_BITS, dtype=tl.int64).to(tl.float64, bitcast=True)

        sc = 2.0 / (1.0 + a0 * a0 + a1 * a1 + a2 * a2)
        # B = -A + A^2 (3x3)
        b00 = -(a1 * a1 + a2 * a2)
        b01 = a2 + a0 * a1
        b02 = -a1 + a0 * a2
        b10 = -a2 + a0 * a1
        b11 = -(a0 * a0 + a2 * a2)
        b12 = a0 + a1 * a2
        b20 = a1 + a0 * a2
        b21 = -a0 + a1 * a2
        b22 = -(a0 * a0 + a1 * a1)

        if NEED_DRHO:
            q00 = 1.0 + sc * b00
            q01 = sc * b01
            q02 = sc * b02
            q10 = sc * b10
            q11 = 1.0 + sc * b11
            q12 = sc * b12
            q20 = sc * b20
            q21 = sc * b21
            q22 = 1.0 + sc * b22
            drho = (
                mg00 * q00
                + mg01 * q01
                + mg02 * q02
                + mg10 * q10
                + mg11 * q11
                + mg12 * q12
                + mg20 * q20
                + mg21 * q21
                + mg22 * q22
            )
            tl.store(drho_ptr + 0, drho.to(tl.float32))

        if NEED_DSKEW:
            dq00 = rho * mg00
            dq01 = rho * mg01
            dq02 = rho * mg02
            dq10 = rho * mg10
            dq11 = rho * mg11
            dq12 = rho * mg12
            dq20 = rho * mg20
            dq21 = rho * mg21
            dq22 = rho * mg22

            ds = (
                dq00 * b00
                + dq01 * b01
                + dq02 * b02
                + dq10 * b10
                + dq11 * b11
                + dq12 * b12
                + dq20 * b20
                + dq21 * b21
                + dq22 * b22
            )
            # A^T = -A = [[0, a2, -a1], [-a2, 0, a0], [a1, -a0, 0]]
            # P = dQ @ A^T + A^T @ dQ - dQ; need off-diagonal differences:
            # da0 = sc * (P21 - P12) - sc^2 * a0 * ds
            # da1 = sc * (P02 - P20) - sc^2 * a1 * ds
            # da2 = sc * (P10 - P01) - sc^2 * a2 * ds
            p21 = (dq20 * a2 - dq22 * a0) + (a1 * dq01 - a0 * dq11) - dq21
            p12 = (-dq10 * a1 + dq11 * a0) + (-a2 * dq02 + a0 * dq22) - dq12
            p02 = (-dq00 * a1 + dq01 * a0) + (a2 * dq12 - a1 * dq22) - dq02
            p20 = (-dq21 * a2 + dq22 * a1) + (a1 * dq00 - a0 * dq10) - dq20
            p10 = (-dq11 * a2 + dq12 * a1) + (-a2 * dq00 + a0 * dq20) - dq10
            p01 = (dq00 * a2 - dq02 * a0) + (a2 * dq11 - a1 * dq21) - dq01

            sc2 = sc * sc
            da0 = sc * (p21 - p12) - sc2 * a0 * ds
            da1 = sc * (p02 - p20) - sc2 * a1 * ds
            da2 = sc * (p10 - p01) - sc2 * a2 * ds
            tl.store(dskew_ptr + 0, da0.to(tl.float32))
            tl.store(dskew_ptr + 1, da1.to(tl.float32))
            tl.store(dskew_ptr + 2, da2.to(tl.float32))

    @triton.jit
    def _iso_mhc_small_s_fwd_kernel(
        x_ptr,
        h_ptr,
        out_ptr,
        M,
        S,
        D,
        N_D_TILES,
        TRANSPOSE_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        """General small-S (<16) fused coalesced register FMA mixer (used for fwd & bwd dX)."""
        pid = tl.program_id(0).to(tl.int64)
        nd_i64 = tl.zeros([], dtype=tl.int64) + N_D_TILES
        m_idx = pid // nd_i64
        d_tile = pid - m_idx * nd_i64
        if m_idx >= M:
            return
        offs_d = d_tile * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = offs_d < D
        s_i64 = tl.zeros([], dtype=tl.int64) + S
        d_i64 = tl.zeros([], dtype=tl.int64) + D
        base = m_idx * (s_i64 * d_i64) + offs_d

        for i in range(0, S):
            acc = tl.zeros([BLOCK_D], dtype=tl.float32)
            for j in range(0, S):
                h_idx = j * s_i64 + i if TRANSPOSE_H else i * s_i64 + j
                hij = tl.load(h_ptr + h_idx).to(tl.float32)
                xj = tl.load(x_ptr + base + j * d_i64, mask=d_mask, other=0.0).to(tl.float32)
                acc = acc + hij * xj
            tl.store(out_ptr + base + i * d_i64, acc, mask=d_mask, eviction_policy="evict_first")

    @triton.jit
    def _iso_mhc_tiled_dot_fwd_kernel(
        x_ptr,
        h_ptr,
        out_ptr,
        M,
        S,
        D,
        N_D_TILES,
        N_S_TILES,
        TRANSPOSE_H: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ) -> None:
        """Tiled IEEE FP32 ``tl.dot(..., input_precision="ieee")`` stream mixer for S >= 16."""
        pid = tl.program_id(0).to(tl.int64)
        nd_i64 = tl.zeros([], dtype=tl.int64) + N_D_TILES
        ns_i64 = tl.zeros([], dtype=tl.int64) + N_S_TILES
        tiles_per_m = nd_i64 * ns_i64
        m_idx = pid // tiles_per_m
        rem = pid - m_idx * tiles_per_m
        s_tile = rem // nd_i64
        d_tile = rem - s_tile * nd_i64
        if m_idx >= M:
            return

        s_i64 = tl.zeros([], dtype=tl.int64) + S
        d_i64 = tl.zeros([], dtype=tl.int64) + D
        offs_s = s_tile * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        offs_d = d_tile * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        s_mask = offs_s < s_i64
        d_mask = offs_d < d_i64

        acc = tl.zeros([BLOCK_S, BLOCK_D], dtype=tl.float32)
        base_m = m_idx * (s_i64 * d_i64)
        for k_start in range(0, S, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = offs_k < s_i64
            if TRANSPOSE_H:
                h_ptrs = h_ptr + offs_k[None, :] * s_i64 + offs_s[:, None]
            else:
                h_ptrs = h_ptr + offs_s[:, None] * s_i64 + offs_k[None, :]
            h_blk = tl.load(h_ptrs, mask=s_mask[:, None] & k_mask[None, :], other=0.0).to(
                tl.float32
            )
            x_ptrs = x_ptr + base_m + offs_k[:, None] * d_i64 + offs_d[None, :]
            x_blk = tl.load(x_ptrs, mask=k_mask[:, None] & d_mask[None, :], other=0.0).to(
                tl.float32
            )
            acc = acc + tl.dot(h_blk, x_blk, input_precision="ieee")

        out_ptrs = out_ptr + base_m + offs_s[:, None] * d_i64 + offs_d[None, :]
        tl.store(
            out_ptrs,
            acc,
            mask=s_mask[:, None] & d_mask[None, :],
            eviction_policy="evict_first",
        )

    @triton.jit
    def _iso_mhc_dh_tiled_dot_kernel(
        dy_ptr,
        x_ptr,
        dh_part_ptr,
        M,
        S,
        D,
        N_S_TILES,
        BLOCK_S: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        """Deterministic tiled IEEE ``tl.dot(..., input_precision="ieee")`` partial dH."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_ij = tl.program_id(1).to(tl.int64)
        stride_m = tl.num_programs(0).to(tl.int64)
        ns_i64 = tl.zeros([], dtype=tl.int64) + N_S_TILES
        ti = pid_ij // ns_i64
        tj = pid_ij - ti * ns_i64

        s_i64 = tl.zeros([], dtype=tl.int64) + S
        d_i64 = tl.zeros([], dtype=tl.int64) + D
        m_i64 = tl.zeros([], dtype=tl.int64) + M
        offs_i = ti * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        offs_j = tj * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        i_mask = offs_i < s_i64
        j_mask = offs_j < s_i64

        acc64 = tl.zeros([BLOCK_S, BLOCK_S], dtype=tl.float64)
        for m in range(pid_m, m_i64, stride_m):
            base_m = m * (s_i64 * d_i64)
            for d_start in range(0, D, BLOCK_D):
                offs_d = d_start + tl.arange(0, BLOCK_D).to(tl.int64)
                d_mask = offs_d < d_i64
                dy_blk = tl.load(
                    dy_ptr + base_m + offs_i[:, None] * d_i64 + offs_d[None, :],
                    mask=i_mask[:, None] & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                xt_blk = tl.load(
                    x_ptr + base_m + offs_j[None, :] * d_i64 + offs_d[:, None],
                    mask=d_mask[:, None] & j_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                prod = tl.dot(dy_blk, xt_blk, input_precision="ieee")
                acc64 = acc64 + prod.to(tl.float64)

        out_ptrs = dh_part_ptr + pid_m * (s_i64 * s_i64) + offs_i[:, None] * s_i64 + offs_j[None, :]
        tl.store(out_ptrs, acc64, mask=i_mask[:, None] & j_mask[None, :])

    # -----------------------------------------------------------------------
    # 5. CKSMoERouter Fused Exact-K-Sparse Threshold Gate + Inline FM-8 Bitmask
    # -----------------------------------------------------------------------

    @triton.jit
    def _cks_validate_fm8_inline(part_i64):
        """Zero-LUT, zero-H2D exact 128-bit canonical FM-8 validator in registers."""
        is_pad = part_i64 == -1
        in_lo = (part_i64 >= 0) & (part_i64 < 64)
        in_hi = (part_i64 >= 64) & (part_i64 < 128)
        one64 = tl.full([], 1, dtype=tl.int64)
        bit_lo = tl.where(in_lo, one64 << tl.where(in_lo, part_i64, 0), 0)
        bit_hi = tl.where(in_hi, one64 << tl.where(in_hi, part_i64 - 64, 0), 0)
        is_legal = ((bit_lo & _W3_LEGAL_FM8_MASK_LO) != 0) | ((bit_hi & _W3_LEGAL_FM8_MASK_HI) != 0)
        is_illegal = ~(is_pad | is_legal)
        p_safe = tl.where(is_legal, part_i64, 0)
        return is_legal, p_safe, is_illegal

    @triton.jit
    def _cks_moe_gate_fwd_kernel(
        scores_ptr,
        tau0_ptr,
        kappa_ptr,
        fm8_ptr,
        bias_ptr,
        p_routed_ptr,
        p_shared_ptr,
        lam_ptr,
        akp1_ptr,
        idx_kp1_ptr,
        denom_ptr,
        err_flag_ptr,
        M,
        E,
        TOP_K,
        ROWS_PER_N,
        TAU0_SCALAR_F32: tl.float32,
        KAPPA_SCALAR_F32: tl.float32,
        TAU0_IS_TENSOR: tl.constexpr,
        KAPPA_IS_TENSOR: tl.constexpr,
        HAS_FM8: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BIAS_PER_FM8: tl.constexpr,
        HAS_ERR_FLAG: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ) -> None:
        """2D register-resident exact-K-sparse CKS gate + inline 128-bit FM-8 firewall."""
        pid = tl.program_id(0).to(tl.int64)
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_e = tl.arange(0, BLOCK_E).to(tl.int64)
        m_mask = offs_m < M
        e_mask = offs_e < E
        e_i64 = tl.zeros([], dtype=tl.int64) + E
        rpn_i64 = tl.zeros([], dtype=tl.int64) + ROWS_PER_N

        if TAU0_IS_TENSOR:
            tau0 = tl.load(tau0_ptr).to(tl.float32)
        else:
            tau0 = TAU0_SCALAR_F32
        if KAPPA_IS_TENSOR:
            kappa = tl.load(kappa_ptr).to(tl.float32)
        else:
            kappa = KAPPA_SCALAR_F32

        if HAS_FM8:
            n_idx = offs_m // rpn_i64
            part = tl.load(fm8_ptr + n_idx, mask=m_mask, other=-1).to(tl.int64)
            is_legal, p_safe, is_illegal = _cks_validate_fm8_inline(part)
            if HAS_ERR_FLAG:
                if tl.sum((m_mask & is_illegal).to(tl.int32), axis=0) > 0:
                    tl.atomic_or(err_flag_ptr, 1)
            row_valid = m_mask & is_legal
        else:
            p_safe = tl.zeros([BLOCK_M], dtype=tl.int64)
            row_valid = m_mask

        me_mask = row_valid[:, None] & e_mask[None, :]
        s_ptrs = scores_ptr + offs_m[:, None] * e_i64 + offs_e[None, :]
        s = tl.load(s_ptrs, mask=me_mask, other=0.0).to(tl.float32)

        if HAS_BIAS:
            if BIAS_PER_FM8:
                b_ptrs = bias_ptr + p_safe[:, None] * e_i64 + offs_e[None, :]
                b = tl.load(b_ptrs, mask=me_mask, other=0.0).to(tl.float32)
            else:
                b = tl.load(bias_ptr + offs_e[None, :], mask=e_mask[None, :], other=0.0).to(
                    tl.float32
                )
            s = tl.where(me_mask, s + b, 0.0)

        row_has_nan = (
            (tl.sum((me_mask & (s != s)).to(tl.int32), axis=1) > 0)
            | (tau0 != tau0)
            | (kappa != kappa)
        )

        # Iterative exact Top-K peel in registers -> (K+1)-th largest value a_kp1 & index idx_kp1
        work = tl.where(me_mask, s, _W3_F32_NEG_INF)
        for _ in range(0, TOP_K):
            idx_max = tl.argmax(work, axis=1).to(tl.int64)
            work = tl.where(offs_e[None, :] == idx_max[:, None], _W3_F32_NEG_INF, work)

        idx_kp1 = tl.argmax(work, axis=1).to(tl.int32)
        a_kp1 = tl.max(work, axis=1)
        lam_k = tl.maximum(tau0, a_kp1)

        margins = tl.where(me_mask, tl.maximum(s - lam_k[:, None], 0.0), 0.0)
        denom = kappa + tl.sum(margins, axis=1)

        p_routed = tl.where(me_mask, margins / denom[:, None], 0.0)
        p_shared = tl.where(row_valid, kappa / denom, 0.0)

        f32_nan = tl.full([], _W3_F32_BITS_NAN, dtype=tl.int32).to(tl.float32, bitcast=True)
        p_routed = tl.where(row_has_nan[:, None] & me_mask, f32_nan, p_routed)
        p_shared = tl.where(row_has_nan & row_valid, f32_nan, p_shared)

        out_mask_e = m_mask[:, None] & e_mask[None, :]
        tl.store(
            p_routed_ptr + offs_m[:, None] * e_i64 + offs_e[None, :],
            p_routed,
            mask=out_mask_e,
            eviction_policy="evict_first",
        )
        tl.store(p_shared_ptr + offs_m, p_shared, mask=m_mask, eviction_policy="evict_first")
        tl.store(lam_ptr + offs_m, tl.where(row_valid, lam_k, 0.0), mask=m_mask)
        tl.store(akp1_ptr + offs_m, tl.where(row_valid, a_kp1, 0.0), mask=m_mask)
        tl.store(idx_kp1_ptr + offs_m, tl.where(row_valid, idx_kp1, 0), mask=m_mask)
        tl.store(denom_ptr + offs_m, tl.where(row_valid, denom, 1.0), mask=m_mask)

    @triton.jit
    def _cks_moe_gate_bwd_kernel(
        scores_ptr,
        tau0_ptr,
        kappa_ptr,
        fm8_ptr,
        bias_ptr,
        p_routed_ptr,
        p_shared_ptr,
        lam_ptr,
        akp1_ptr,
        idx_kp1_ptr,
        denom_ptr,
        dpr_ptr,
        dps_ptr,
        dscores_ptr,
        dtau0_part_ptr,
        dkappa_part_ptr,
        M,
        E,
        ROWS_PER_N,
        TAU0_SCALAR_F32: tl.float32,
        TAU0_IS_TENSOR: tl.constexpr,
        HAS_FM8: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BIAS_PER_FM8: tl.constexpr,
        HAS_DPR: tl.constexpr,
        HAS_DPS: tl.constexpr,
        NEED_DTAU0: tl.constexpr,
        NEED_DKAPPA: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ) -> None:
        """2D fused exact-K-sparse CKS analytical backward (0 atomics, FM-8 PAD=0 leak)."""
        pid = tl.program_id(0).to(tl.int64)
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_e = tl.arange(0, BLOCK_E).to(tl.int64)
        m_mask = offs_m < M
        e_mask = offs_e < E
        e_i64 = tl.zeros([], dtype=tl.int64) + E
        rpn_i64 = tl.zeros([], dtype=tl.int64) + ROWS_PER_N

        if TAU0_IS_TENSOR:
            tau0 = tl.load(tau0_ptr).to(tl.float32)
        else:
            tau0 = TAU0_SCALAR_F32

        if HAS_FM8:
            n_idx = offs_m // rpn_i64
            part = tl.load(fm8_ptr + n_idx, mask=m_mask, other=-1).to(tl.int64)
            is_legal, p_safe, _is_illegal = _cks_validate_fm8_inline(part)
            row_valid = m_mask & is_legal
        else:
            p_safe = tl.zeros([BLOCK_M], dtype=tl.int64)
            row_valid = m_mask

        me_mask = row_valid[:, None] & e_mask[None, :]
        s = tl.load(
            scores_ptr + offs_m[:, None] * e_i64 + offs_e[None, :], mask=me_mask, other=0.0
        ).to(tl.float32)
        if HAS_BIAS:
            if BIAS_PER_FM8:
                b = tl.load(
                    bias_ptr + p_safe[:, None] * e_i64 + offs_e[None, :], mask=me_mask, other=0.0
                ).to(tl.float32)
            else:
                b = tl.load(bias_ptr + offs_e[None, :], mask=e_mask[None, :], other=0.0).to(
                    tl.float32
                )
            s = tl.where(me_mask, s + b, 0.0)

        pr = tl.load(
            p_routed_ptr + offs_m[:, None] * e_i64 + offs_e[None, :], mask=me_mask, other=0.0
        ).to(tl.float32)
        ps = tl.load(p_shared_ptr + offs_m, mask=row_valid, other=0.0).to(tl.float32)
        lam_k = tl.load(lam_ptr + offs_m, mask=row_valid, other=0.0).to(tl.float32)
        a_kp1 = tl.load(akp1_ptr + offs_m, mask=row_valid, other=0.0).to(tl.float32)
        idx_kp1 = tl.load(idx_kp1_ptr + offs_m, mask=row_valid, other=0).to(tl.int64)
        denom = tl.load(denom_ptr + offs_m, mask=row_valid, other=1.0).to(tl.float32)

        if HAS_DPR:
            dpr = tl.load(
                dpr_ptr + offs_m[:, None] * e_i64 + offs_e[None, :], mask=me_mask, other=0.0
            ).to(tl.float32)
        else:
            dpr = tl.zeros([BLOCK_M, BLOCK_E], dtype=tl.float32)
        if HAS_DPS:
            dps = tl.load(dps_ptr + offs_m, mask=row_valid, other=0.0).to(tl.float32)
        else:
            dps = tl.zeros([BLOCK_M], dtype=tl.float32)

        s_dot = tl.sum(tl.where(me_mask, dpr * pr, 0.0), axis=1) + tl.where(
            row_valid, dps * ps, 0.0
        )
        inv_denom = tl.where(row_valid, 1.0 / denom, 0.0)
        dm = tl.where(me_mask, (dpr - s_dot[:, None]) * inv_denom[:, None], 0.0)
        active_m = me_mask & (s > lam_k[:, None])
        dm_act = tl.where(active_m, dm, 0.0)
        dlam_k = -tl.sum(dm_act, axis=1)

        w_tau0 = tl.where(tau0 > a_kp1, 1.0, tl.where(tau0 == a_kp1, 0.5, 0.0))
        w_akp1 = 1.0 - w_tau0
        da_kp1 = tl.where(row_valid, w_akp1 * dlam_k, 0.0)

        ds = dm_act + tl.where(
            me_mask & (offs_e[None, :] == idx_kp1[:, None]), da_kp1[:, None], 0.0
        )
        out_mask_e = m_mask[:, None] & e_mask[None, :]
        tl.store(
            dscores_ptr + offs_m[:, None] * e_i64 + offs_e[None, :],
            tl.where(me_mask, ds, 0.0),
            mask=out_mask_e,
            eviction_policy="evict_first",
        )

        if NEED_DTAU0:
            dtau0_blk = tl.sum(tl.where(row_valid, w_tau0 * dlam_k, 0.0), axis=0).to(tl.float64)
            tl.store(dtau0_part_ptr + pid, dtau0_blk)
        if NEED_DKAPPA:
            dkappa_blk = tl.sum(tl.where(row_valid, (dps - s_dot) * inv_denom, 0.0), axis=0).to(
                tl.float64
            )
            tl.store(dkappa_part_ptr + pid, dkappa_blk)


# ===========================================================================
# EXACT PURE-IEEE FP64-INTERNAL CPU FALLBACKS (Matching Wave-3 Oracles)
# ===========================================================================


class _ImplicitLogMScaleCPUFn(torch.autograd.Function):
    """Exact FP64 50%-breakdown log M-scale solver with O(1)-memory IFT backward."""

    @staticmethod
    def forward(ctx: Any, ell: Tensor, weights: Tensor, n_iters: int) -> Tensor:
        w_sum = weights.sum(dim=-1, keepdim=True)
        has_obs = w_sum > 0.0
        pos_w = weights > 0.0
        lo = torch.where(pos_w, ell, torch.full_like(ell, float("inf"))).amin(dim=-1, keepdim=True)
        hi = torch.where(pos_w, ell, torch.full_like(ell, float("-inf"))).amax(dim=-1, keepdim=True)
        lo = torch.where(has_obs, lo - 1.0, torch.zeros_like(lo))
        hi = torch.where(has_obs, hi + 1.0, torch.zeros_like(hi))
        t_cur = 0.5 * (lo + hi)
        for _ in range(int(n_iters)):
            z_cur = ell - t_cur
            # Cancellation-free split residual (W4-GPU2-P1-03): exact 0.0 w_diff on 50/50 splits!
            pos_z = pos_w & (z_cur > 0.0)
            neg_z = pos_w & (z_cur < 0.0)
            az = z_cur.abs()
            e_neg = torch.exp(-az)
            inv_1pe = 1.0 / (1.0 + e_neg)
            tail_s = e_neg * inv_1pe
            w_diff = (
                torch.where(pos_z, weights, torch.zeros_like(weights))
                - torch.where(neg_z, weights, torch.zeros_like(weights))
            ).sum(dim=-1, keepdim=True)
            h_tail = (
                torch.where(neg_z, weights * tail_s, torch.zeros_like(weights))
                - torch.where(pos_z, weights * tail_s, torch.zeros_like(weights))
            ).sum(dim=-1, keepdim=True)
            h_val = 0.5 * w_diff + h_tail
            lo = torch.where(h_val > 0.0, t_cur, lo)
            hi = torch.where(h_val < 0.0, t_cur, hi)
            exact_zero = h_val == 0.0
            lo = torch.where(exact_zero, t_cur, lo)
            hi = torch.where(exact_zero, t_cur, hi)
            dp_cur = tail_s * inv_1pe
            dh = -(weights * dp_cur).sum(dim=-1, keepdim=True)
            t_newt = t_cur - h_val / dh.clamp_max(-1e-30)
            in_b = (t_newt >= lo) & (t_newt <= hi)
            t_cur = torch.where(in_b, t_newt, 0.5 * (lo + hi))
            t_cur = torch.where(has_obs, t_cur, torch.zeros_like(t_cur))

        # Log-space asymptotic root jump for saturated 50/50 bimodal splits (W4-GPU2-P1-03)
        z_fin = ell - t_cur
        pos_f = pos_w & (z_fin > 0.0)
        neg_f = pos_w & (z_fin < 0.0)
        w_diff_f = (
            torch.where(pos_f, weights, torch.zeros_like(weights))
            - torch.where(neg_f, weights, torch.zeros_like(weights))
        ).sum(dim=-1, keepdim=True)
        min_az_f = torch.where(pos_w, z_fin.abs(), torch.full_like(ell, float("inf"))).amin(
            dim=-1, keepdim=True
        )
        use_asymp = has_obs & (w_diff_f == 0.0) & (min_az_f > 20.0)
        log_w_safe = torch.log(weights.clamp_min(1e-300))
        lw_p = torch.where(pos_f, log_w_safe - ell, torch.full_like(ell, float("-inf")))
        lw_n = torch.where(neg_f, log_w_safe + ell, torch.full_like(ell, float("-inf")))
        lw_p_safe = torch.where(use_asymp, lw_p, torch.zeros_like(lw_p))
        lw_n_safe = torch.where(use_asymp, lw_n, torch.zeros_like(lw_n))
        t_asymp = 0.5 * (
            torch.logsumexp(lw_n_safe, dim=-1, keepdim=True)
            - torch.logsumexp(lw_p_safe, dim=-1, keepdim=True)
        )
        t_cur = torch.where(use_asymp, t_asymp, t_cur)
        ctx.save_for_backward(ell, weights, t_cur, has_obs)
        return t_cur

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor, Tensor | None, None]:
        assert_strict_ieee_fp32_runtime_policy(require_explicit_ieee=False, device=grad_out.device)
        ell, weights, t_star, has_obs = ctx.saved_tensors
        z_star = ell - t_star
        az = z_star.abs()
        pos_w = has_obs & (weights > 0.0)
        # Cancellation-free log-space softmax IFT backward (W4-BUG-15)
        log_dp = -az - 2.0 * torch.log1p(torch.exp(-az))
        log_w = torch.where(
            pos_w, torch.log(weights.clamp_min(1e-300)), torch.full_like(ell, float("-inf"))
        )
        log_a = torch.where(pos_w, log_w + log_dp, torch.full_like(ell, float("-inf")))
        log_a_safe = torch.where(has_obs, log_a, torch.zeros_like(log_a))
        norm_a = torch.where(pos_w, torch.softmax(log_a_safe, dim=-1), torch.zeros_like(ell))
        grad_ell = torch.where(has_obs, grad_out * norm_a, torch.zeros_like(ell))
        return grad_ell, None, None


class _HuberRadialScaleClipCPUFn(torch.autograd.Function):
    """Cancellation-free analytical radial-tangential Huber clip (W4-GPU2-P2-03)."""

    @staticmethod
    def forward(
        ctx: Any, xb_safe: Tensor, sqrt_w: Tensor, log_s_m: Tensor, kappa_c: float
    ) -> Tensor:
        log_s_clamped = log_s_m.clamp(-340.0, 340.0)
        half_exp = torch.exp(0.5 * log_s_clamped).unsqueeze(-1)
        inv_half = 1.0 / half_exp
        sw = sqrt_w.unsqueeze(-1)
        x_tilde = (sw * (xb_safe * inv_half)) * inv_half
        block_size = int(xb_safe.shape[-1])
        if block_size == 1:
            r_blk = x_tilde.abs()
            hyp = torch.hypot(torch.full_like(r_blk, kappa_c), r_blk)
            is_inf = torch.isinf(hyp)
            cos_k = torch.where(is_inf, torch.zeros_like(hyp), kappa_c / hyp)
            u_blk = torch.where(
                is_inf,
                torch.where(xb_safe >= 0.0, kappa_c, -kappa_c),
                (x_tilde / hyp) * kappa_c,
            )
        else:
            r_blk = torch.hypot(x_tilde[..., 0:1], x_tilde[..., 1:2])
            hyp = torch.hypot(torch.full_like(r_blk, kappa_c), r_blk)
            is_inf = torch.isinf(hyp)
            cos_k = torch.where(is_inf, torch.zeros_like(hyp), kappa_c / hyp)
            m_x = xb_safe.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-300)
            sx = xb_safe / m_x
            dir_x = sx / torch.hypot(sx[..., 0:1], sx[..., 1:2]).clamp_min(1e-300)
            u_blk = torch.where(is_inf, dir_x * kappa_c, (x_tilde / hyp) * kappa_c)
        ctx.save_for_backward(xb_safe, sw, inv_half, log_s_m, x_tilde, u_blk, r_blk, cos_k, is_inf)
        ctx.block_size = block_size
        return u_blk

    @staticmethod
    def backward(ctx: Any, grad_u: Tensor) -> tuple[Tensor | None, None, Tensor | None, None]:
        assert_strict_ieee_fp32_runtime_policy(require_explicit_ieee=False, device=grad_u.device)
        xb_safe, sw, inv_half, log_s_m, x_tilde, u_blk, r_blk, cos_k, is_inf = ctx.saved_tensors
        cos2 = cos_k * cos_k
        cos3 = cos2 * cos_k
        if ctx.block_size == 1:
            dx_tilde = grad_u * cos3
        else:
            has_r = r_blk > 0.0
            safe_r = torch.where(has_r & (~is_inf), r_blk, torch.ones_like(r_blk))
            m_x = xb_safe.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-300)
            sx = xb_safe / m_x
            dir_x = sx / torch.hypot(sx[..., 0:1], sx[..., 1:2]).clamp_min(1e-300)
            e_vec = torch.where(
                is_inf, dir_x, torch.where(has_r, x_tilde / safe_r, torch.zeros_like(x_tilde))
            )
            dot_e = (e_vec * grad_u).sum(dim=-1, keepdim=True)
            du_par = dot_e * e_vec
            du_perp = grad_u - du_par
            dx_tilde = torch.where(has_r, cos_k * du_perp + cos3 * du_par, grad_u)
        dxb = (((dx_tilde * sw) * inv_half) * inv_half) if ctx.needs_input_grad[0] else None
        if ctx.needs_input_grad[2]:
            in_clamp = (log_s_m >= -340.0) & (log_s_m <= 340.0)
            dlog_s = -(cos2 * (grad_u * u_blk).sum(dim=-1, keepdim=True)).sum(dim=-2)
            dlog_s = torch.where(in_clamp, dlog_s, torch.zeros_like(dlog_s))
        else:
            dlog_s = None
        return dxb, None, dlog_s, None


def _hsr_norm_cpu_fallback(
    x: Tensor,
    gamma: Tensor,
    theta_rad: Tensor,
    *,
    block_size: int,
    kappa_c: float,
    eps: float,
    newton_iters: int,
    era_tags: Tensor | None,
    stale_weight: float,
    out_err_flag: Tensor | None,
    strict_check: bool,
) -> Tensor:
    orig_dtype = x.dtype
    lead = x.shape[:-1]
    n_blocks = int(x.shape[-1]) // block_size
    xb = x.reshape(*lead, n_blocks, block_size)
    consistency_c = 1.635988 if block_size == 1 else 1.280462

    if era_tags is not None:
        if tuple(era_tags.shape) == tuple(x.shape) and block_size == 2:
            if x.device.type == "cpu":
                tags_full = _validate_era_tags_cpu_zero_sync(era_tags, tuple(x.shape))
                tags_blk = tags_full.reshape(*lead, n_blocks, 2).amin(dim=-1)
            else:
                tf = era_tags.to(dtype=torch.long)
                ill = (tf < -1) | (tf > 1)
                if out_err_flag is not None:
                    out_err_flag.bitwise_or_(
                        ill.any().to(dtype=torch.int32).reshape_as(out_err_flag) * 2
                    )
                if strict_check and bool(ill.any()):
                    raise ValueError(
                        "ILLEGAL_ERA_TAG: era_tags must belong strictly to {-1, 0, +1}"
                    )
                tags_blk = torch.where(ill, -1, tf).reshape(*lead, n_blocks, 2).amin(dim=-1)
        else:
            if x.device.type == "cpu":
                tags_blk = _validate_era_tags_cpu_zero_sync(era_tags, (*lead, n_blocks))
            else:
                if tuple(era_tags.shape) != (*lead, n_blocks):
                    raise ValueError(
                        f"era_tags must have shape {(*lead, n_blocks)}, got {tuple(era_tags.shape)}"
                    )
                tb = era_tags.to(dtype=torch.long)
                ill = (tb < -1) | (tb > 1)
                if out_err_flag is not None:
                    out_err_flag.bitwise_or_(
                        ill.any().to(dtype=torch.int32).reshape_as(out_err_flag) * 2
                    )
                if strict_check and bool(ill.any()):
                    raise ValueError(
                        "ILLEGAL_ERA_TAG: era_tags must belong strictly to {-1, 0, +1}"
                    )
                tags_blk = torch.where(ill, -1, tb)
        w64 = torch.where(
            tags_blk == 1,
            torch.ones((*lead, n_blocks), device=x.device, dtype=torch.float64),
            torch.where(
                tags_blk == 0,
                torch.full((*lead, n_blocks), stale_weight, device=x.device, dtype=torch.float64),
                torch.zeros((*lead, n_blocks), device=x.device, dtype=torch.float64),
            ),
        )
        active_blk = (tags_blk >= 0).unsqueeze(-1)
        xb_safe = torch.where(
            active_blk,
            xb.to(dtype=torch.float64),
            torch.zeros((*lead, n_blocks, block_size), device=x.device, dtype=torch.float64),
        )
        masked_mode = True
    else:
        w64 = torch.ones((*lead, n_blocks), device=x.device, dtype=torch.float64)
        xb_safe = xb.to(dtype=torch.float64)
        masked_mode = False

    m_k = xb_safe.detach().abs().amax(dim=-1).clamp_min(1e-150)
    xb_scaled = xb_safe / m_k.unsqueeze(-1)
    sq_scaled = (xb_scaled * xb_scaled).sum(dim=-1).clamp_min(1e-300)
    log_q = torch.log(sq_scaled) + 2.0 * torch.log(m_k)
    log_eps = torch.full_like(log_q, math.log(eps))
    ell = torch.where(w64 > 0.0, torch.logaddexp(log_q, log_eps), torch.zeros_like(log_q))

    t_star: Tensor = _ImplicitLogMScaleCPUFn.apply(ell, w64, newton_iters)
    log_s_m = math.log(consistency_c) + 0.5 * t_star

    u_blk: Tensor = _HuberRadialScaleClipCPUFn.apply(xb_safe, torch.sqrt(w64), log_s_m, kappa_c)

    w_sum = w64.sum(dim=-1, keepdim=True)
    has_obs = (w_sum > 0.0).unsqueeze(-1)
    if masked_mode:
        alpha_era = torch.sqrt(float(n_blocks) / (w_sum + 1.0)).unsqueeze(-1)
    else:
        alpha_era = torch.ones_like(w_sum).unsqueeze(-1)

    th64 = theta_rad.to(dtype=torch.float64).reshape(1)
    # Cancellation-free tanh(0.5 * log_s_m) whose autograd derivative equals exact sech^2
    # without 1 - tanh^2 underflow at |log_s_m| >= 37 (matches Triton sech^2 to <1e-5 at 1e35!)
    pos_l = log_s_m >= 0.0
    e_pos = torch.exp(-torch.where(pos_l, log_s_m, torch.zeros_like(log_s_m)))
    e_neg = torch.exp(torch.where(pos_l, torch.zeros_like(log_s_m), log_s_m))
    tanh_half = torch.where(
        pos_l, 1.0 - 2.0 * e_pos / (1.0 + e_pos), -1.0 + 2.0 * e_neg / (1.0 + e_neg)
    )
    g_rad = (1.0 + 0.5 * torch.tanh(th64) * tanh_half).unsqueeze(-1)
    gam64 = gamma.to(dtype=torch.float64).view(*([1] * len(lead)), n_blocks, 1)
    # W4-GPU-P1-02: mask every slot by per-block active_blk so NaN in grad_output on EraTag==-1
    # slots never leaks into valid x.grad, gamma.grad, or theta_rad.grad at any width!
    out_mask = (has_obs & active_blk) if masked_mode else has_obs
    y64 = torch.where(out_mask, gam64 * alpha_era * g_rad * u_blk, torch.zeros_like(u_blk))
    return attach_strict_ieee_fp32_backward_guard(y64.reshape(x.shape).to(dtype=orig_dtype))


def _conic_glu_cpu_fallback(g: Tensor, u: Tensor, tau: Tensor | float) -> Tensor:
    orig_dtype = g.dtype
    g64 = g.to(dtype=torch.float64)
    u64 = u.to(dtype=torch.float64)
    tau64 = (
        tau.to(dtype=torch.float64).reshape(())
        if isinstance(tau, Tensor)
        else torch.full((), float(tau), device=g.device, dtype=torch.float64)
    )
    m_scale = torch.maximum(
        torch.maximum(g64.detach().abs(), u64.detach().abs()),
        tau64.detach().abs(),
    ).clamp_min(1e-150)
    g_s = g64 / m_scale
    u_s = u64 / m_scale
    tau_s = tau64 / m_scale
    r_s = torch.sqrt(g_s * g_s + u_s * u_s + tau_s * tau_s)
    sig = torch.sigmoid(g64)
    silu_s = torch.where(sig > 0.0, g_s * sig, torch.zeros_like(g_s))
    out64 = (tau64 * silu_s) * (u64 / r_s)
    return attach_strict_ieee_fp32_backward_guard(out64.to(dtype=orig_dtype))


def _compute_dual_clock_tau64(
    lead: tuple[int, ...],
    n_scales: int,
    device: torch.device,
    *,
    tau_days: Tensor | None,
    timestamps_ns: Tensor | None,
    act_inc: Tensor | None,
    raw_clock_mix: Tensor | None,
) -> Tensor:
    """Compute exact FP64 dual-clock tau [..., P] with 0.000e+00 cross-asset bleed on 2D panels."""
    if tau_days is not None:
        if timestamps_ns is not None or act_inc is not None or raw_clock_mix is not None:
            raise ValueError(
                "Pass either tau_days OR dual-clock (timestamps_ns/act_inc/raw_clock_mix), not both"
            )
        _check_ieee_float_tensor(tau_days, "tau_days")
        if tau_days.device != device:
            raise ValueError(f"tau_days must reside on {device}, got {tau_days.device}")
        t64 = tau_days.to(dtype=torch.float64)
        if tuple(t64.shape) == lead:
            return t64.unsqueeze(-1).expand(*lead, n_scales)
        if tuple(t64.shape) == (*lead, n_scales):
            return t64
        raise ValueError(
            f"tau_days shape {tuple(tau_days.shape)} incompatible with lead={lead}, P={n_scales}"
        )

    is_panel_2d = len(lead) == 1
    if timestamps_ns is not None:
        if not isinstance(timestamps_ns, Tensor) or timestamps_ns.dtype not in (
            _SIGNED_INT_DTYPES + (torch.float32, torch.float64)
        ):
            raise TypeError("timestamps_ns must be a signed int or IEEE float Tensor")
        if timestamps_ns.device != device:
            raise ValueError(f"timestamps_ns must reside on {device}, got {timestamps_ns.device}")
        if tuple(timestamps_ns.shape) != lead:
            raise ValueError(
                f"timestamps_ns expected shape {lead}, got {tuple(timestamps_ns.shape)}"
            )
        if timestamps_ns.dtype in _SIGNED_INT_DTYPES:
            ts_i64 = timestamps_ns.to(dtype=torch.int64)
            if is_panel_2d or ts_i64.ndim == 0:
                ts_days = torch.div(ts_i64, _NS_PER_DAY_I64, rounding_mode="trunc")
                ts_rem = ts_i64 - ts_days * _NS_PER_DAY_I64
                t_civil = (ts_days - _BMDC_FIXED_EPOCH_DAYS_I64).to(
                    dtype=torch.float64
                ) + ts_rem.to(dtype=torch.float64) / _NS_PER_DAY_F64
            else:
                ts0 = ts_i64[..., 0:1]
                t_civil = (ts_i64 - ts0).to(dtype=torch.float64) / _NS_PER_DAY_F64
        else:
            _check_ieee_float_tensor(timestamps_ns, "timestamps_ns")
            ts_f64 = timestamps_ns.to(dtype=torch.float64)
            if is_panel_2d or ts_f64.ndim == 0:
                t_civil = ts_f64
            else:
                t_civil = ts_f64 - ts_f64[..., 0:1]
    elif len(lead) >= 2:
        grid = torch.arange(int(lead[-1]), device=device, dtype=torch.float64)
        t_civil = grid.expand(lead)
    else:
        t_civil = torch.zeros(lead, device=device, dtype=torch.float64)

    if act_inc is None:
        return t_civil.unsqueeze(-1).expand(*lead, n_scales)

    _check_ieee_float_tensor(act_inc, "act_inc")
    if act_inc.device != device:
        raise ValueError(f"act_inc must reside on {device}, got {act_inc.device}")
    if tuple(act_inc.shape) != lead:
        raise ValueError(f"act_inc expected shape {lead}, got {tuple(act_inc.shape)}")
    act64 = act_inc.to(dtype=torch.float64)
    # 0.000e+00 cross-asset bleed on 2D [N, D] panels (len(lead) == 1): NEVER cumsum across assets!
    tau_act = torch.cumsum(act64, dim=-1) if len(lead) >= 2 else act64

    if raw_clock_mix is None:
        alpha_p = torch.full((n_scales,), 0.5, device=device, dtype=torch.float64)
    else:
        _check_ieee_float_tensor(raw_clock_mix, "raw_clock_mix")
        if raw_clock_mix.device != device:
            raise ValueError(f"raw_clock_mix must reside on {device}, got {raw_clock_mix.device}")
        if tuple(raw_clock_mix.shape) != (n_scales,):
            raise ValueError(
                f"raw_clock_mix expected shape ({n_scales},), got {tuple(raw_clock_mix.shape)}"
            )
        alpha_p = torch.sigmoid(raw_clock_mix.to(dtype=torch.float64))

    return (1.0 - alpha_p) * t_civil.unsqueeze(-1) + alpha_p * tau_act.unsqueeze(-1)


def _bmdc_rope_cpu_fallback(
    u_pairs: Tensor,
    tau64: Tensor,
    raw_omega: Tensor,
    raw_sigma: Tensor,
    theta_gate: Tensor,
    *,
    max_span_days: float,
) -> Tensor:
    orig_dtype = u_pairs.dtype
    u64 = u_pairs.to(dtype=torch.float64)
    n_scales = int(u64.shape[-2])
    g_gate = torch.tanh(theta_gate.to(dtype=torch.float64).reshape(1))
    omega_p = (0.5 * math.pi) * torch.tanh(raw_omega.to(dtype=torch.float64))
    sigma_cap = 2.5 / max_span_days
    sigma_p = torch.minimum(
        F.softplus(raw_sigma.to(dtype=torch.float64)),
        torch.clamp(0.45 * omega_p.abs(), min=sigma_cap),
    )
    nodes = torch.stack(
        [torch.full((), v, device=u_pairs.device, dtype=torch.float64) for v in _GH4_NODES_TUPLE]
    )
    sqrt_w = torch.stack(
        [
            torch.full((), v, device=u_pairs.device, dtype=torch.float64)
            for v in _GH4_SQRT_WEIGHTS_TUPLE
        ]
    )
    omega_eff = g_gate * (omega_p.unsqueeze(-1) + sigma_p.unsqueeze(-1) * nodes)
    angles = torch.remainder(tau64.unsqueeze(-1) * omega_eff, _TWO_PI_F64)
    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)
    u0 = u64[..., 0:1]
    u1 = u64[..., 1:2]
    rot0 = sqrt_w * (cos_a * u0 - sin_a * u1)
    rot1 = sqrt_w * (sin_a * u0 + cos_a * u1)
    out8 = torch.stack((rot0, rot1), dim=-1).reshape(*u64.shape[:-2], n_scales, 8)
    return attach_strict_ieee_fp32_backward_guard(out8.to(dtype=orig_dtype))


def _cks_moe_gate_cpu_fallback(
    scores: Tensor,
    tau0: Tensor | float,
    kappa: Tensor | float,
    *,
    top_k: int,
    fm8_partition_ids: Tensor | None,
    fm8_balance_bias: Tensor | None,
    out_err_flag: Tensor | None,
    strict_check: bool,
) -> tuple[Tensor, Tensor]:
    orig_dtype = scores.dtype
    s64 = scores.to(dtype=torch.float64)
    valid_p: Tensor | None = None
    p_safe: Tensor | None = None
    if fm8_partition_ids is not None:
        valid_p, p_safe = _validate_fm8_cpu_zero_sync(
            fm8_partition_ids,
            int(scores.shape[0]),
            scores.device,
            out_err_flag=out_err_flag,
            strict_check=strict_check,
        )
        vmask_s = valid_p.view(int(scores.shape[0]), *([1] * (scores.ndim - 1)))
        s64 = torch.where(vmask_s, s64, torch.zeros_like(s64))

    if fm8_balance_bias is not None:
        b64 = fm8_balance_bias.to(dtype=torch.float64)
        if valid_p is not None and p_safe is not None and b64.ndim == 2:
            bp = b64[p_safe]
            while bp.ndim < s64.ndim:
                bp = bp.unsqueeze(1)
            s64 = s64 + bp
        else:
            s64 = s64 + b64

    tau0_64 = (
        tau0.to(dtype=torch.float64).reshape(())
        if isinstance(tau0, Tensor)
        else torch.full((), float(tau0), device=scores.device, dtype=torch.float64)
    )
    kappa_64 = (
        kappa.to(dtype=torch.float64).reshape(())
        if isinstance(kappa, Tensor)
        else torch.full((), float(kappa), device=scores.device, dtype=torch.float64)
    )
    topk_vals = torch.topk(s64, k=top_k + 1, dim=-1).values
    a_kp1 = topk_vals[..., top_k : top_k + 1]
    lam_k = torch.maximum(tau0_64, a_kp1)
    margins = F.relu(s64 - lam_k)
    denom = kappa_64 + margins.sum(dim=-1, keepdim=True)
    p_routed = margins / denom
    p_shared = kappa_64 / denom
    if valid_p is not None:
        vmask = valid_p.view(int(scores.shape[0]), *([1] * (scores.ndim - 2)), 1)
        p_routed = torch.where(vmask, p_routed, torch.zeros_like(p_routed))
        p_shared = torch.where(vmask, p_shared, torch.zeros_like(p_shared))
    return (
        attach_strict_ieee_fp32_backward_guard(p_routed.to(dtype=orig_dtype)),
        attach_strict_ieee_fp32_backward_guard(p_shared.to(dtype=orig_dtype)),
    )


# ===========================================================================
# CUSTOM AUTOGRAD FUNCTIONS (Fused Blackwell/H100 IEEE FP32 Triton Fwd + Bwd)
# ===========================================================================


class _TritonHSRNormFn(torch.autograd.Function):
    """Fused Blackwell IEEE FP32 HSRNorm forward + persistent zero-atomic IFT backward."""

    @staticmethod
    def forward(
        ctx: Any,
        x: Tensor,
        gamma: Tensor,
        theta_rad: Tensor,
        era_tags: Tensor | None,
        block_size: int,
        kappa_c: float,
        eps: float,
        newton_iters: int,
        stale_weight: float,
        out_err_flag: Tensor | None,
        strict_check: bool,
    ) -> Tensor:
        lead = x.shape[:-1]
        d_model = int(x.shape[-1])
        n_blocks = d_model // block_size
        x_2d = x.contiguous().reshape(-1, d_model)
        m_rows = int(x_2d.shape[0])
        gam_c = gamma.contiguous().reshape(n_blocks)
        th_c = theta_rad.contiguous().reshape(1)

        out_2d = torch.empty_like(x_2d)
        t_star = torch.empty((m_rows,), device=x.device, dtype=torch.float32)

        has_era = era_tags is not None
        era_full_d = bool(has_era and tuple(era_tags.shape) == tuple(x.shape) and block_size == 2)
        if has_era and era_tags is not None:
            era_c = era_tags.contiguous().reshape(m_rows, -1)
        else:
            era_c = t_star  # unused dummy pointer

        err_buf = out_err_flag
        if err_buf is None and strict_check and has_era:
            err_buf = torch.zeros((1,), device=x.device, dtype=torch.int32)
        has_err = err_buf is not None
        err_ptr = err_buf if err_buf is not None else t_star

        arch = _detect_cuda_arch(x.device)
        cfg = select_wave3_arch_config("hsr_norm", arch, n_rows=m_rows, dim=n_blocks)
        block_b = cfg.block_n
        use_tiled = (n_blocks > 2048) if block_size == 1 else (n_blocks > 512)
        tiled_b = 1024 if block_size == 1 else 512
        if m_rows > 0:
            if not use_tiled:
                _hsr_norm_fwd_kernel[(m_rows,)](
                    x_2d,
                    gam_c,
                    th_c,
                    era_c,
                    out_2d,
                    t_star,
                    err_ptr,
                    m_rows,
                    n_blocks,
                    _f32_exact(kappa_c),
                    _f32_exact(math.sqrt(eps)),
                    _f32_exact(stale_weight),
                    newton_iters,
                    BLOCK_SIZE_ARG=block_size,
                    HAS_ERA=has_era,
                    ERA_FULL_D=era_full_d,
                    HAS_ERR_FLAG=has_err,
                    BLOCK_B=block_b,
                    num_warps=cfg.num_warps,
                    num_stages=cfg.num_stages,
                    enable_reflect_ftz=False,
                )
            else:
                _hsr_norm_fwd_tiled_kernel[(m_rows,)](
                    x_2d,
                    gam_c,
                    th_c,
                    era_c,
                    out_2d,
                    t_star,
                    err_ptr,
                    m_rows,
                    n_blocks,
                    _f32_exact(kappa_c),
                    _f32_exact(math.sqrt(eps)),
                    _f32_exact(stale_weight),
                    newton_iters,
                    BLOCK_SIZE_ARG=block_size,
                    HAS_ERA=has_era,
                    ERA_FULL_D=era_full_d,
                    HAS_ERR_FLAG=has_err,
                    TILE_B=tiled_b,
                    num_warps=4 if block_size == 2 else 8,
                    num_stages=1,
                    enable_reflect_ftz=False,
                )
            if strict_check and err_buf is not None:
                _strict_flag_check(
                    err_buf,
                    2,
                    "ILLEGAL_ERA_TAG: era_tags must belong strictly to {-1, 0, +1}",
                )

        ctx.save_for_backward(
            x_2d,
            gam_c,
            th_c,
            t_star,
            era_c if has_era else torch.empty((0,), device=x.device, dtype=torch.int32),
        )
        ctx.meta = (
            lead,
            d_model,
            n_blocks,
            block_size,
            kappa_c,
            eps,
            stale_weight,
            has_era,
            era_full_d,
            tuple(theta_rad.shape),
            arch,
        )
        return out_2d.reshape(*lead, d_model)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Any, ...]:
        assert_strict_ieee_fp32_runtime_policy(require_explicit_ieee=False, device=grad_out.device)
        _check_ieee_float_tensor(grad_out, "grad_output", fp32_only=True)
        x_2d, gam_c, th_c, t_star, era_saved = ctx.saved_tensors
        (
            lead,
            d_model,
            n_blocks,
            block_size,
            kappa_c,
            eps,
            stale_weight,
            has_era,
            era_full_d,
            th_shape,
            arch,
        ) = ctx.meta
        m_rows = int(x_2d.shape[0])
        dy_2d = grad_out.contiguous().reshape(m_rows, d_model)
        dx_2d = torch.empty_like(x_2d)

        need_dgam = bool(ctx.needs_input_grad[1])
        need_dth = bool(ctx.needs_input_grad[2])
        cfg = select_wave3_arch_config("hsr_norm", arch, n_rows=m_rows, dim=n_blocks)
        sm_cnt = WAVE3_ARCH_SPECS[arch].sm_count
        n_groups = min(m_rows, max(1, 2 * sm_cnt)) if m_rows > 0 else 1

        use_tiled = (n_blocks > 2048) if block_size == 1 else (n_blocks > 512)
        tiled_b = 1024 if block_size == 1 else 512
        if need_dgam:
            dgam_part = (
                torch.zeros((n_groups, n_blocks), device=x_2d.device, dtype=torch.float64)
                if use_tiled
                else torch.empty((n_groups, n_blocks), device=x_2d.device, dtype=torch.float64)
            )
        else:
            dgam_part = t_star
        dth_part = (
            torch.empty((n_groups,), device=x_2d.device, dtype=torch.float64)
            if need_dth
            else t_star
        )

        if m_rows > 0:
            if not use_tiled:
                _hsr_norm_bwd_kernel[(n_groups,)](
                    x_2d,
                    gam_c,
                    th_c,
                    era_saved if has_era else t_star,
                    t_star,
                    dy_2d,
                    dx_2d,
                    dgam_part,
                    dth_part,
                    m_rows,
                    n_blocks,
                    _f32_exact(kappa_c),
                    _f32_exact(math.sqrt(eps)),
                    _f32_exact(stale_weight),
                    BLOCK_SIZE_ARG=block_size,
                    HAS_ERA=has_era,
                    ERA_FULL_D=era_full_d,
                    NEED_DGAMMA=need_dgam,
                    NEED_DTHETA=need_dth,
                    BLOCK_B=cfg.block_n,
                    num_warps=cfg.num_warps,
                    num_stages=cfg.num_stages,
                    enable_reflect_ftz=False,
                )
            else:
                _hsr_norm_bwd_tiled_kernel[(n_groups,)](
                    x_2d,
                    gam_c,
                    th_c,
                    era_saved if has_era else t_star,
                    t_star,
                    dy_2d,
                    dx_2d,
                    dgam_part,
                    dth_part,
                    m_rows,
                    n_blocks,
                    _f32_exact(kappa_c),
                    _f32_exact(math.sqrt(eps)),
                    _f32_exact(stale_weight),
                    BLOCK_SIZE_ARG=block_size,
                    HAS_ERA=has_era,
                    ERA_FULL_D=era_full_d,
                    NEED_DGAMMA=need_dgam,
                    NEED_DTHETA=need_dth,
                    TILE_B=tiled_b,
                    num_warps=8,
                    num_stages=1,
                    enable_reflect_ftz=False,
                )

        dx = dx_2d.reshape(*lead, d_model) if ctx.needs_input_grad[0] else None
        if need_dgam:
            dgam = (
                dgam_part.sum(dim=0, dtype=torch.float64).to(dtype=torch.float32)
                if m_rows > 0
                else torch.zeros_like(gam_c)
            )
        else:
            dgam = None
        if need_dth:
            dth = (
                dth_part.sum(dtype=torch.float64).to(dtype=torch.float32).reshape(th_shape)
                if m_rows > 0
                else torch.zeros(th_shape, device=x_2d.device, dtype=torch.float32)
            )
        else:
            dth = None
        return (dx, dgam, dth, None, None, None, None, None, None, None, None)


class _TritonConicGLUFn(torch.autograd.Function):
    """Fused Blackwell IEEE FP32 ConicGLU forward + cancellation-free analytical backward."""

    @staticmethod
    def forward(
        ctx: Any, g: Tensor, u: Tensor, tau_tensor: Tensor | None, tau_scalar: float
    ) -> Tensor:
        g_c = g.contiguous()
        u_c = u.contiguous()
        n_total = int(g_c.numel())
        out = torch.empty_like(g_c)
        tau_is_tensor = tau_tensor is not None
        tau_c = tau_tensor.contiguous().reshape(1) if tau_tensor is not None else out

        arch = _detect_cuda_arch(g.device)
        cfg = select_wave3_arch_config("conic_glu", arch, n_rows=max(1, n_total // 256), dim=256)
        block_n = cfg.block_n
        if n_total > 0:
            grid = ((n_total + block_n - 1) // block_n,)
            _conic_glu_fwd_kernel[grid](
                g_c,
                u_c,
                tau_c,
                out,
                n_total,
                _f32_exact(tau_scalar),
                TAU_IS_TENSOR=tau_is_tensor,
                BLOCK_N=block_n,
                num_warps=cfg.num_warps,
                num_stages=cfg.num_stages,
                enable_reflect_ftz=False,
            )

        ctx.save_for_backward(
            g_c,
            u_c,
            tau_c if tau_is_tensor else torch.empty((0,), device=g.device, dtype=torch.float32),
        )
        ctx.meta = (
            tau_is_tensor,
            tau_scalar,
            tuple(tau_tensor.shape) if tau_tensor is not None else (),
            arch,
        )
        return out

    @staticmethod
    def backward(
        ctx: Any, grad_out: Tensor
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None, None]:
        assert_strict_ieee_fp32_runtime_policy(require_explicit_ieee=False, device=grad_out.device)
        _check_ieee_float_tensor(grad_out, "grad_output", fp32_only=True)
        g_c, u_c, tau_saved = ctx.saved_tensors
        tau_is_tensor, tau_scalar, tau_shape, arch = ctx.meta
        dy_c = grad_out.contiguous()
        n_total = int(g_c.numel())
        dg = torch.empty_like(g_c)
        du = torch.empty_like(u_c)

        need_dtau = bool(tau_is_tensor and ctx.needs_input_grad[2])
        cfg = select_wave3_arch_config("conic_glu", arch, n_rows=max(1, n_total // 256), dim=256)
        block_n = cfg.block_n
        n_blocks = max(1, (n_total + block_n - 1) // block_n)
        dtau_part = (
            torch.empty((n_blocks,), device=g_c.device, dtype=torch.float64) if need_dtau else dg
        )

        if n_total > 0:
            _conic_glu_bwd_kernel[(n_blocks,)](
                g_c,
                u_c,
                tau_saved if tau_is_tensor else dg,
                dy_c,
                dg,
                du,
                dtau_part,
                n_total,
                _f32_exact(tau_scalar),
                TAU_IS_TENSOR=tau_is_tensor,
                NEED_DTAU=need_dtau,
                BLOCK_N=block_n,
                num_warps=cfg.num_warps,
                num_stages=cfg.num_stages,
                enable_reflect_ftz=False,
            )

        if need_dtau:
            dtau = (
                dtau_part.sum(dtype=torch.float64).to(dtype=torch.float32).reshape(tau_shape)
                if n_total > 0
                else torch.zeros(tau_shape, device=g_c.device, dtype=torch.float32)
            )
        else:
            dtau = None
        return (
            dg if ctx.needs_input_grad[0] else None,
            du if ctx.needs_input_grad[1] else None,
            dtau,
            None,
        )


class _TritonBMDCRoPECoreFn(torch.autograd.Function):
    """Fused 4-pt Gauss-Hermite real-trig rotary forward + persistent zero-atomic backward."""

    @staticmethod
    def forward(
        ctx: Any,
        u_pairs: Tensor,
        tau_hi: Tensor,
        tau_lo: Tensor | None,
        raw_omega: Tensor,
        raw_sigma: Tensor,
        theta_gate: Tensor,
        max_span_days: float,
        tau_broadcast_p: bool,
    ) -> Tensor:
        lead = u_pairs.shape[:-2]
        n_scales = int(u_pairs.shape[-2])
        u_3d = u_pairs.contiguous().reshape(-1, n_scales, 2)
        m_rows = int(u_3d.shape[0])
        tau_hi_c = (
            tau_hi.contiguous().reshape(m_rows)
            if tau_broadcast_p
            else tau_hi.contiguous().reshape(m_rows, n_scales)
        )
        has_tau_lo = tau_lo is not None
        tau_lo_c = (
            (
                tau_lo.contiguous().reshape(m_rows)
                if tau_broadcast_p
                else tau_lo.contiguous().reshape(m_rows, n_scales)
            )
            if tau_lo is not None
            else tau_hi_c
        )
        rom_c = raw_omega.contiguous().reshape(n_scales)
        rsig_c = raw_sigma.contiguous().reshape(n_scales)
        th_c = theta_gate.contiguous().reshape(1)

        out_3d = torch.empty((m_rows, n_scales, 8), device=u_pairs.device, dtype=torch.float32)
        arch = _detect_cuda_arch(u_pairs.device)
        cfg = select_wave3_arch_config("bmdc_rope", arch, n_rows=m_rows, dim=n_scales)
        m_tile = cfg.block_m
        block_p = cfg.block_n
        sig_cap_bits = _f64_to_i64_bits(2.5 / max_span_days)

        if m_rows > 0:
            grid = (
                (m_rows + m_tile - 1) // m_tile,
                (n_scales + block_p - 1) // block_p,
            )
            _bmdc_rope_fwd_kernel[grid](
                u_3d,
                tau_hi_c,
                tau_lo_c,
                rom_c,
                rsig_c,
                th_c,
                out_3d,
                m_rows,
                n_scales,
                sig_cap_bits,
                TAU_BROADCAST_P=tau_broadcast_p,
                HAS_TAU_LO=has_tau_lo,
                M_TILE=m_tile,
                BLOCK_P=block_p,
                num_warps=cfg.num_warps,
                num_stages=cfg.num_stages,
                enable_reflect_ftz=False,
            )

        ctx.save_for_backward(
            u_3d,
            tau_hi_c,
            tau_lo_c
            if has_tau_lo
            else torch.empty((0,), device=u_pairs.device, dtype=torch.float32),
            rom_c,
            rsig_c,
            th_c,
        )
        ctx.meta = (
            lead,
            n_scales,
            max_span_days,
            tau_broadcast_p,
            has_tau_lo,
            tuple(tau_hi.shape),
            tuple(theta_gate.shape),
            arch,
        )
        return out_3d.reshape(*lead, n_scales, 8)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Any, ...]:
        assert_strict_ieee_fp32_runtime_policy(require_explicit_ieee=False, device=grad_out.device)
        _check_ieee_float_tensor(grad_out, "grad_output", fp32_only=True)
        u_3d, tau_hi_c, tau_lo_saved, rom_c, rsig_c, th_c = ctx.saved_tensors
        lead, n_scales, max_span_days, tau_bcast, has_tau_lo, tau_shape, th_shape, arch = ctx.meta
        m_rows = int(u_3d.shape[0])
        dout_3d = grad_out.contiguous().reshape(m_rows, n_scales, 8)
        du_3d = torch.empty_like(u_3d)

        need_dtau = bool(ctx.needs_input_grad[1] or (has_tau_lo and ctx.needs_input_grad[2]))
        need_domeff = bool(
            ctx.needs_input_grad[3] or ctx.needs_input_grad[4] or ctx.needs_input_grad[5]
        )

        cfg = select_wave3_arch_config("bmdc_rope", arch, n_rows=m_rows, dim=n_scales)
        block_p = cfg.block_n
        p_tiles = (n_scales + block_p - 1) // block_p
        sm_cnt = WAVE3_ARCH_SPECS[arch].sm_count
        g_m = min(m_rows, max(1, (2 * sm_cnt + p_tiles - 1) // p_tiles)) if m_rows > 0 else 1

        dtau_mp = (
            torch.empty((m_rows, n_scales), device=u_3d.device, dtype=torch.float32)
            if need_dtau
            else du_3d
        )
        domeff_part = (
            torch.empty((g_m, n_scales, 4), device=u_3d.device, dtype=torch.float64)
            if need_domeff
            else du_3d
        )

        sig_cap_bits = _f64_to_i64_bits(2.5 / max_span_days)
        if m_rows > 0:
            _bmdc_rope_bwd_kernel[(g_m, p_tiles)](
                u_3d,
                tau_hi_c,
                tau_lo_saved if has_tau_lo else tau_hi_c,
                rom_c,
                rsig_c,
                th_c,
                dout_3d,
                du_3d,
                dtau_mp,
                domeff_part,
                m_rows,
                n_scales,
                g_m,
                sig_cap_bits,
                TAU_BROADCAST_P=tau_bcast,
                HAS_TAU_LO=has_tau_lo,
                NEED_DTAU=need_dtau,
                NEED_DOMEFF=need_domeff,
                BLOCK_P=block_p,
                num_warps=cfg.num_warps,
                num_stages=cfg.num_stages,
                enable_reflect_ftz=False,
            )

        du = du_3d.reshape(*lead, n_scales, 2) if ctx.needs_input_grad[0] else None

        dtau_hi: Tensor | None = None
        dtau_lo: Tensor | None = None
        if need_dtau:
            if m_rows == 0:
                dtau_res = torch.zeros(tau_shape, device=u_3d.device, dtype=torch.float32)
            elif tau_bcast:
                dtau_res = (
                    dtau_mp.sum(dim=-1, dtype=torch.float64)
                    .to(dtype=torch.float32)
                    .reshape(tau_shape)
                )
            else:
                dtau_res = dtau_mp.reshape(tau_shape)
            if ctx.needs_input_grad[1]:
                dtau_hi = dtau_res
            if has_tau_lo and ctx.needs_input_grad[2]:
                dtau_lo = dtau_res

        draw_om: Tensor | None = None
        draw_sig: Tensor | None = None
        dth_g: Tensor | None = None
        if need_domeff:
            if m_rows == 0:
                draw_om = torch.zeros_like(rom_c) if ctx.needs_input_grad[3] else None
                draw_sig = torch.zeros_like(rsig_c) if ctx.needs_input_grad[4] else None
                dth_g = (
                    torch.zeros(th_shape, device=u_3d.device, dtype=torch.float32)
                    if ctx.needs_input_grad[5]
                    else None
                )
            else:
                # Zero-H2D fused FP64 parameter epilogue (CUDAGraph-safe!)
                need_om = bool(ctx.needs_input_grad[3])
                need_sig = bool(ctx.needs_input_grad[4])
                need_th = bool(ctx.needs_input_grad[5])
                ep_p = min(128, max(16, _next_pow2(n_scales)))
                ep_tiles = (n_scales + ep_p - 1) // ep_p
                draw_om_buf = torch.empty_like(rom_c) if need_om else du_3d
                draw_sig_buf = torch.empty_like(rsig_c) if need_sig else du_3d
                dth_part = (
                    torch.empty((ep_tiles,), device=u_3d.device, dtype=torch.float64)
                    if need_th
                    else du_3d
                )
                _bmdc_rope_param_epilogue_kernel[(ep_tiles,)](
                    domeff_part,
                    rom_c,
                    rsig_c,
                    th_c,
                    draw_om_buf,
                    draw_sig_buf,
                    dth_part,
                    g_m,
                    n_scales,
                    sig_cap_bits,
                    NEED_DRAW_OM=need_om,
                    NEED_DRAW_SIG=need_sig,
                    NEED_DTH=need_th,
                    BLOCK_P=ep_p,
                    num_warps=2,
                    num_stages=1,
                    enable_reflect_ftz=False,
                )
                draw_om = draw_om_buf if need_om else None
                draw_sig = draw_sig_buf if need_sig else None
                dth_g = (
                    dth_part.sum(dtype=torch.float64).to(dtype=torch.float32).reshape(th_shape)
                    if need_th
                    else None
                )

        return (du, dtau_hi, dtau_lo, draw_om, draw_sig, dth_g, None, None)


class _TritonISOmHCMixS4Fn(torch.autograd.Function):
    """Canonical S=4 fused Rodrigues-Cayley ISO-mHC forward + deterministic backward."""

    @staticmethod
    def forward(
        ctx: Any,
        streams: Tensor,
        skew_vec: Tensor | None,
        rho_tensor: Tensor | None,
        h_res: Tensor | None,
        rho_scalar: float,
    ) -> Tensor:
        lead = streams.shape[:-2]
        d_dim = int(streams.shape[-1])
        x_3d = streams.contiguous().reshape(-1, 4, d_dim)
        m_rows = int(x_3d.shape[0])
        out_3d = torch.empty_like(x_3d)

        from_skew = skew_vec is not None
        rho_is_tensor = rho_tensor is not None
        skew_c = skew_vec.contiguous().reshape(3) if skew_vec is not None else out_3d
        rho_c = rho_tensor.contiguous().reshape(1) if rho_tensor is not None else out_3d
        h_c = h_res.contiguous().reshape(4, 4) if h_res is not None else out_3d

        arch = _detect_cuda_arch(streams.device)
        cfg = select_wave3_arch_config("iso_mhc", arch, n_rows=m_rows, dim=d_dim, n_streams=4)
        block_d = cfg.block_n
        n_d_tiles = max(1, (d_dim + block_d - 1) // block_d)
        total_tiles = m_rows * n_d_tiles

        if total_tiles > 0:
            _iso_mhc_s4_fwd_kernel[(total_tiles,)](
                x_3d,
                h_c,
                skew_c,
                rho_c,
                out_3d,
                m_rows,
                d_dim,
                n_d_tiles,
                _f32_exact(rho_scalar),
                FROM_SKEW_VEC=from_skew,
                RHO_IS_TENSOR=rho_is_tensor,
                BLOCK_D=block_d,
                num_warps=cfg.num_warps,
                num_stages=cfg.num_stages,
                enable_reflect_ftz=False,
            )

        empty_f = torch.empty((0,), device=streams.device, dtype=torch.float32)
        ctx.save_for_backward(
            x_3d,
            skew_c if from_skew else empty_f,
            rho_c if rho_is_tensor else empty_f,
            h_c if not from_skew else empty_f,
        )
        ctx.meta = (
            lead,
            d_dim,
            from_skew,
            rho_is_tensor,
            rho_scalar,
            tuple(rho_tensor.shape) if rho_tensor is not None else (),
            arch,
        )
        return out_3d.reshape(*lead, 4, d_dim)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Any, ...]:
        assert_strict_ieee_fp32_runtime_policy(require_explicit_ieee=False, device=grad_out.device)
        _check_ieee_float_tensor(grad_out, "grad_output", fp32_only=True)
        x_3d, skew_s, rho_s, h_s = ctx.saved_tensors
        lead, d_dim, from_skew, rho_is_tensor, rho_scalar, rho_shape, arch = ctx.meta
        m_rows = int(x_3d.shape[0])
        dy_3d = grad_out.contiguous().reshape(m_rows, 4, d_dim)
        dx_3d = torch.empty_like(x_3d)

        need_dh = bool(
            (from_skew and (ctx.needs_input_grad[1] or (rho_is_tensor and ctx.needs_input_grad[2])))
            or ((not from_skew) and ctx.needs_input_grad[3])
        )
        cfg = select_wave3_arch_config("iso_mhc", arch, n_rows=m_rows, dim=d_dim, n_streams=4)
        block_d = cfg.block_n
        n_d_tiles = max(1, (d_dim + block_d - 1) // block_d)
        total_tiles = m_rows * n_d_tiles
        sm_cnt = WAVE3_ARCH_SPECS[arch].sm_count
        n_groups = min(total_tiles, max(1, 2 * sm_cnt)) if total_tiles > 0 else 1

        dh_part = (
            torch.empty((n_groups, 16), device=x_3d.device, dtype=torch.float64)
            if need_dh
            else dx_3d
        )

        if total_tiles > 0:
            _iso_mhc_s4_bwd_kernel[(n_groups,)](
                x_3d,
                dy_3d,
                h_s if not from_skew else dx_3d,
                skew_s if from_skew else dx_3d,
                rho_s if rho_is_tensor else dx_3d,
                dx_3d,
                dh_part,
                m_rows,
                d_dim,
                n_d_tiles,
                total_tiles,
                _f32_exact(rho_scalar),
                FROM_SKEW_VEC=from_skew,
                RHO_IS_TENSOR=rho_is_tensor,
                NEED_DH=need_dh,
                BLOCK_D=block_d,
                num_warps=cfg.num_warps,
                num_stages=cfg.num_stages,
                enable_reflect_ftz=False,
            )

        dx = dx_3d.reshape(*lead, 4, d_dim) if ctx.needs_input_grad[0] else None
        d_skew: Tensor | None = None
        d_rho: Tensor | None = None
        d_hres: Tensor | None = None

        if need_dh:
            if from_skew:
                need_dskew = bool(ctx.needs_input_grad[1])
                need_drho = bool(rho_is_tensor and ctx.needs_input_grad[2])
                if total_tiles == 0:
                    d_skew = torch.zeros_like(skew_s) if need_dskew else None
                    d_rho = (
                        torch.zeros(rho_shape, device=x_3d.device, dtype=torch.float32)
                        if need_drho
                        else None
                    )
                else:
                    dskew_buf = (
                        torch.empty((3,), device=x_3d.device, dtype=torch.float32)
                        if need_dskew
                        else dx_3d
                    )
                    drho_buf = (
                        torch.empty((1,), device=x_3d.device, dtype=torch.float32)
                        if need_drho
                        else dx_3d
                    )
                    _iso_mhc_s4_param_epilogue_kernel[(1,)](
                        dh_part,
                        skew_s,
                        rho_s if rho_is_tensor else dx_3d,
                        dskew_buf,
                        drho_buf,
                        n_groups,
                        _f64_to_i64_bits(rho_scalar),
                        RHO_IS_TENSOR=rho_is_tensor,
                        NEED_DSKEW=need_dskew,
                        NEED_DRHO=need_drho,
                        num_warps=1,
                        num_stages=1,
                        enable_reflect_ftz=False,
                    )
                    d_skew = dskew_buf if need_dskew else None
                    d_rho = drho_buf.reshape(rho_shape) if need_drho else None
            else:
                dh64 = (
                    dh_part.sum(dim=0, dtype=torch.float64).reshape(4, 4)
                    if total_tiles > 0
                    else torch.zeros((4, 4), device=x_3d.device, dtype=torch.float64)
                )
                d_hres = dh64.to(dtype=torch.float32)

        return (dx, d_skew, d_rho, d_hres, None)


class _TritonISOmHCMixGeneralFn(torch.autograd.Function):
    """General S!=4 fused ISO-mHC mixer (register FMA for S<16, IEEE tl.dot for S>=16)."""

    @staticmethod
    def forward(ctx: Any, streams: Tensor, h_res: Tensor) -> Tensor:
        lead = streams.shape[:-2]
        n_streams = int(streams.shape[-2])
        d_dim = int(streams.shape[-1])
        x_3d = streams.contiguous().reshape(-1, n_streams, d_dim)
        m_rows = int(x_3d.shape[0])
        h_c = h_res.contiguous().reshape(n_streams, n_streams)
        out_3d = torch.empty_like(x_3d)

        arch = _detect_cuda_arch(streams.device)
        cfg = select_wave3_arch_config(
            "iso_mhc", arch, n_rows=m_rows, dim=d_dim, n_streams=n_streams
        )

        if m_rows > 0:
            if n_streams >= 16:
                block_s = cfg.block_m
                block_d = cfg.block_n
                block_k = cfg.block_k
                n_s_tiles = (n_streams + block_s - 1) // block_s
                n_d_tiles = (d_dim + block_d - 1) // block_d
                _iso_mhc_tiled_dot_fwd_kernel[(m_rows * n_s_tiles * n_d_tiles,)](
                    x_3d,
                    h_c,
                    out_3d,
                    m_rows,
                    n_streams,
                    d_dim,
                    n_d_tiles,
                    n_s_tiles,
                    TRANSPOSE_H=False,
                    BLOCK_S=block_s,
                    BLOCK_D=block_d,
                    BLOCK_K=block_k,
                    num_warps=cfg.num_warps,
                    num_stages=cfg.num_stages,
                    enable_reflect_ftz=False,
                )
            else:
                block_d = cfg.block_n
                n_d_tiles = (d_dim + block_d - 1) // block_d
                _iso_mhc_small_s_fwd_kernel[(m_rows * n_d_tiles,)](
                    x_3d,
                    h_c,
                    out_3d,
                    m_rows,
                    n_streams,
                    d_dim,
                    n_d_tiles,
                    TRANSPOSE_H=False,
                    BLOCK_D=block_d,
                    num_warps=cfg.num_warps,
                    num_stages=cfg.num_stages,
                    enable_reflect_ftz=False,
                )

        ctx.save_for_backward(x_3d, h_c)
        ctx.meta = (lead, n_streams, d_dim, arch)
        return out_3d.reshape(*lead, n_streams, d_dim)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, Tensor | None]:
        assert_strict_ieee_fp32_runtime_policy(require_explicit_ieee=False, device=grad_out.device)
        _check_ieee_float_tensor(grad_out, "grad_output", fp32_only=True)
        x_3d, h_c = ctx.saved_tensors
        lead, n_streams, d_dim, arch = ctx.meta
        m_rows = int(x_3d.shape[0])
        dy_3d = grad_out.contiguous().reshape(m_rows, n_streams, d_dim)
        cfg = select_wave3_arch_config(
            "iso_mhc", arch, n_rows=m_rows, dim=d_dim, n_streams=n_streams
        )

        dx: Tensor | None = None
        if ctx.needs_input_grad[0]:
            dx_3d = torch.empty_like(x_3d)
            if m_rows > 0:
                if n_streams >= 16:
                    block_s = cfg.block_m
                    block_d = cfg.block_n
                    block_k = cfg.block_k
                    n_s_tiles = (n_streams + block_s - 1) // block_s
                    n_d_tiles = (d_dim + block_d - 1) // block_d
                    _iso_mhc_tiled_dot_fwd_kernel[(m_rows * n_s_tiles * n_d_tiles,)](
                        dy_3d,
                        h_c,
                        dx_3d,
                        m_rows,
                        n_streams,
                        d_dim,
                        n_d_tiles,
                        n_s_tiles,
                        TRANSPOSE_H=True,
                        BLOCK_S=block_s,
                        BLOCK_D=block_d,
                        BLOCK_K=block_k,
                        num_warps=cfg.num_warps,
                        num_stages=cfg.num_stages,
                        enable_reflect_ftz=False,
                    )
                else:
                    block_d = cfg.block_n
                    n_d_tiles = (d_dim + block_d - 1) // block_d
                    _iso_mhc_small_s_fwd_kernel[(m_rows * n_d_tiles,)](
                        dy_3d,
                        h_c,
                        dx_3d,
                        m_rows,
                        n_streams,
                        d_dim,
                        n_d_tiles,
                        TRANSPOSE_H=True,
                        BLOCK_D=block_d,
                        num_warps=cfg.num_warps,
                        num_stages=cfg.num_stages,
                        enable_reflect_ftz=False,
                    )
            dx = dx_3d.reshape(*lead, n_streams, d_dim)

        dh: Tensor | None = None
        if ctx.needs_input_grad[1]:
            if m_rows == 0:
                dh = torch.zeros_like(h_c)
            elif n_streams >= 16:
                block_s = 16
                block_d = 64
                n_s_tiles = (n_streams + block_s - 1) // block_s
                sm_cnt = WAVE3_ARCH_SPECS[arch].sm_count
                g_m = min(m_rows, max(1, (2 * sm_cnt) // max(1, n_s_tiles * n_s_tiles)))
                dh_part = torch.empty(
                    (g_m, n_streams, n_streams), device=x_3d.device, dtype=torch.float64
                )
                _iso_mhc_dh_tiled_dot_kernel[(g_m, n_s_tiles * n_s_tiles)](
                    dy_3d,
                    x_3d,
                    dh_part,
                    m_rows,
                    n_streams,
                    d_dim,
                    n_s_tiles,
                    BLOCK_S=block_s,
                    BLOCK_D=block_d,
                    num_warps=4,
                    num_stages=2,
                    enable_reflect_ftz=False,
                )
                dh = dh_part.sum(dim=0, dtype=torch.float64).to(dtype=torch.float32)
            else:
                # Exact IEEE FP64 reduction for small S < 16 (S <= 15)
                dh = torch.einsum(
                    "mid,mjd->ij", dy_3d.to(dtype=torch.float64), x_3d.to(dtype=torch.float64)
                ).to(dtype=torch.float32)

        return (dx, dh)


class _TritonCKSMoEGateFn(torch.autograd.Function):
    """Fused Blackwell IEEE FP32 exact-K-sparse CKS gate + inline 128-bit FM-8 firewall."""

    @staticmethod
    def forward(
        ctx: Any,
        scores: Tensor,
        tau0_tensor: Tensor | None,
        kappa_tensor: Tensor | None,
        fm8_partition_ids: Tensor | None,
        fm8_balance_bias: Tensor | None,
        top_k: int,
        tau0_scalar: float,
        kappa_scalar: float,
        out_err_flag: Tensor | None,
        strict_check: bool,
    ) -> tuple[Tensor, Tensor]:
        lead = scores.shape[:-1]
        n_experts = int(scores.shape[-1])
        s_2d = scores.contiguous().reshape(-1, n_experts)
        m_rows = int(s_2d.shape[0])

        p_routed_2d = torch.empty_like(s_2d)
        p_shared_1d = torch.empty((m_rows,), device=scores.device, dtype=torch.float32)
        lam_1d = torch.empty((m_rows,), device=scores.device, dtype=torch.float32)
        akp1_1d = torch.empty((m_rows,), device=scores.device, dtype=torch.float32)
        idx_kp1_1d = torch.empty((m_rows,), device=scores.device, dtype=torch.int32)
        denom_1d = torch.empty((m_rows,), device=scores.device, dtype=torch.float32)

        tau0_is_t = tau0_tensor is not None
        kappa_is_t = kappa_tensor is not None
        tau0_c = tau0_tensor.contiguous().reshape(1) if tau0_tensor is not None else p_shared_1d
        kappa_c = kappa_tensor.contiguous().reshape(1) if kappa_tensor is not None else p_shared_1d

        has_fm8 = fm8_partition_ids is not None
        rows_per_n = (
            (m_rows // int(scores.shape[0])) if (has_fm8 and int(scores.shape[0]) > 0) else 1
        )
        fm8_c = (
            fm8_partition_ids.contiguous().reshape(-1)
            if fm8_partition_ids is not None
            else idx_kp1_1d
        )

        has_bias = fm8_balance_bias is not None
        bias_per_fm8 = bool(
            has_bias and has_fm8 and fm8_balance_bias is not None and fm8_balance_bias.ndim == 2
        )
        bias_c = fm8_balance_bias.contiguous() if fm8_balance_bias is not None else p_shared_1d

        err_buf = out_err_flag
        if err_buf is None and strict_check and has_fm8:
            err_buf = torch.zeros((1,), device=scores.device, dtype=torch.int32)
        has_err = err_buf is not None
        err_ptr = err_buf if err_buf is not None else idx_kp1_1d

        arch = _detect_cuda_arch(scores.device)
        cfg = select_wave3_arch_config("cks_moe", arch, n_rows=m_rows, n_experts=n_experts)
        block_m = cfg.block_m
        block_e = cfg.block_n

        if m_rows > 0:
            grid = ((m_rows + block_m - 1) // block_m,)
            _cks_moe_gate_fwd_kernel[grid](
                s_2d,
                tau0_c,
                kappa_c,
                fm8_c,
                bias_c,
                p_routed_2d,
                p_shared_1d,
                lam_1d,
                akp1_1d,
                idx_kp1_1d,
                denom_1d,
                err_ptr,
                m_rows,
                n_experts,
                top_k,
                rows_per_n,
                _f32_exact(tau0_scalar),
                _f32_exact(kappa_scalar),
                TAU0_IS_TENSOR=tau0_is_t,
                KAPPA_IS_TENSOR=kappa_is_t,
                HAS_FM8=has_fm8,
                HAS_BIAS=has_bias,
                BIAS_PER_FM8=bias_per_fm8,
                HAS_ERR_FLAG=has_err,
                BLOCK_M=block_m,
                BLOCK_E=block_e,
                num_warps=cfg.num_warps,
                num_stages=cfg.num_stages,
                enable_reflect_ftz=False,
            )
            if strict_check and err_buf is not None:
                _strict_flag_check(
                    err_buf,
                    1,
                    "ILLEGAL_FM8_PARTITION_ID: fm8_partition_ids contains code outside "
                    f"{{-1}} | canonical legal FM-8 set {sorted(LEGAL_FM8_PARTITION_IDS)}",
                )

        empty_f = torch.empty((0,), device=scores.device, dtype=torch.float32)
        empty_i = torch.empty((0,), device=scores.device, dtype=torch.int32)
        ctx.save_for_backward(
            s_2d,
            tau0_c if tau0_is_t else empty_f,
            kappa_c if kappa_is_t else empty_f,
            fm8_c if has_fm8 else empty_i,
            bias_c if has_bias else empty_f,
            p_routed_2d,
            p_shared_1d,
            lam_1d,
            akp1_1d,
            idx_kp1_1d,
            denom_1d,
        )
        ctx.meta = (
            lead,
            n_experts,
            rows_per_n,
            tau0_scalar,
            tau0_is_t,
            kappa_is_t,
            has_fm8,
            has_bias,
            bias_per_fm8,
            tuple(tau0_tensor.shape) if tau0_tensor is not None else (),
            tuple(kappa_tensor.shape) if kappa_tensor is not None else (),
            arch,
        )
        return p_routed_2d.reshape(*lead, n_experts), p_shared_1d.reshape(*lead, 1)

    @staticmethod
    def backward(ctx: Any, grad_pr: Tensor | None, grad_ps: Tensor | None) -> tuple[Any, ...]:
        ref_g = grad_pr if grad_pr is not None else grad_ps
        if ref_g is None:
            return (None,) * 10
        assert_strict_ieee_fp32_runtime_policy(require_explicit_ieee=False, device=ref_g.device)
        if grad_pr is not None:
            _check_ieee_float_tensor(grad_pr, "grad_p_routed", fp32_only=True)
        if grad_ps is not None:
            _check_ieee_float_tensor(grad_ps, "grad_p_shared", fp32_only=True)

        (
            s_2d,
            tau0_s,
            kappa_s,
            fm8_s,
            bias_s,
            pr_2d,
            ps_1d,
            lam_1d,
            akp1_1d,
            idx_kp1_1d,
            denom_1d,
        ) = ctx.saved_tensors
        (
            lead,
            n_experts,
            rows_per_n,
            tau0_scalar,
            tau0_is_t,
            kappa_is_t,
            has_fm8,
            has_bias,
            bias_per_fm8,
            tau0_shape,
            kappa_shape,
            arch,
        ) = ctx.meta
        m_rows = int(s_2d.shape[0])
        ds_2d = torch.empty_like(s_2d)

        has_dpr = grad_pr is not None
        has_dps = grad_ps is not None
        dpr_c = grad_pr.contiguous().reshape(m_rows, n_experts) if grad_pr is not None else ds_2d
        dps_c = grad_ps.contiguous().reshape(m_rows) if grad_ps is not None else ps_1d

        need_dtau0 = bool(tau0_is_t and ctx.needs_input_grad[1])
        need_dkappa = bool(kappa_is_t and ctx.needs_input_grad[2])

        cfg = select_wave3_arch_config("cks_moe", arch, n_rows=m_rows, n_experts=n_experts)
        block_m = cfg.block_m
        block_e = cfg.block_n
        n_blocks = max(1, (m_rows + block_m - 1) // block_m)

        dtau0_part = (
            torch.empty((n_blocks,), device=s_2d.device, dtype=torch.float64)
            if need_dtau0
            else ps_1d
        )
        dkappa_part = (
            torch.empty((n_blocks,), device=s_2d.device, dtype=torch.float64)
            if need_dkappa
            else ps_1d
        )

        if m_rows > 0:
            _cks_moe_gate_bwd_kernel[(n_blocks,)](
                s_2d,
                tau0_s if tau0_is_t else ps_1d,
                kappa_s if kappa_is_t else ps_1d,
                fm8_s if has_fm8 else idx_kp1_1d,
                bias_s if has_bias else ps_1d,
                pr_2d,
                ps_1d,
                lam_1d,
                akp1_1d,
                idx_kp1_1d,
                denom_1d,
                dpr_c,
                dps_c,
                ds_2d,
                dtau0_part,
                dkappa_part,
                m_rows,
                n_experts,
                rows_per_n,
                _f32_exact(tau0_scalar),
                TAU0_IS_TENSOR=tau0_is_t,
                HAS_FM8=has_fm8,
                HAS_BIAS=has_bias,
                BIAS_PER_FM8=bias_per_fm8,
                HAS_DPR=has_dpr,
                HAS_DPS=has_dps,
                NEED_DTAU0=need_dtau0,
                NEED_DKAPPA=need_dkappa,
                BLOCK_M=block_m,
                BLOCK_E=block_e,
                num_warps=cfg.num_warps,
                num_stages=cfg.num_stages,
                enable_reflect_ftz=False,
            )

        ds = ds_2d.reshape(*lead, n_experts) if ctx.needs_input_grad[0] else None
        dtau0 = (
            (
                dtau0_part.sum(dtype=torch.float64).to(dtype=torch.float32).reshape(tau0_shape)
                if m_rows > 0
                else torch.zeros(tau0_shape, device=s_2d.device, dtype=torch.float32)
            )
            if need_dtau0
            else None
        )
        dkappa = (
            (
                dkappa_part.sum(dtype=torch.float64).to(dtype=torch.float32).reshape(kappa_shape)
                if m_rows > 0
                else torch.zeros(kappa_shape, device=s_2d.device, dtype=torch.float32)
            )
            if need_dkappa
            else None
        )
        need_dbias = bool(has_bias and ctx.needs_input_grad[4])
        if need_dbias:
            if m_rows == 0:
                dbias: Tensor | None = torch.zeros_like(bias_s)
            elif bias_per_fm8 and has_fm8:
                n_n = int(fm8_s.shape[0])
                valid_p, p_safe = _validate_fm8_cpu_zero_sync(
                    fm8_s, n_n, s_2d.device, out_err_flag=None, strict_check=False
                )
                ds_n64 = ds_2d.reshape(n_n, rows_per_n, n_experts).sum(dim=1, dtype=torch.float64)
                ds_n64 = ds_n64 * valid_p.to(dtype=torch.float64).unsqueeze(-1)
                dbias64 = torch.zeros(
                    (FM8_NUM_BUCKETS, n_experts), device=s_2d.device, dtype=torch.float64
                )
                dbias64.scatter_add_(0, p_safe.unsqueeze(-1).expand(n_n, n_experts), ds_n64)
                dbias = dbias64.to(dtype=torch.float32)
            else:
                dbias = ds_2d.sum(dim=0, dtype=torch.float64).to(dtype=torch.float32)
        else:
            dbias = None
        return (ds, dtau0, dkappa, None, dbias, None, None, None, None, None)


# ===========================================================================
# PUBLIC WAVE-4 BLACKWELL / H100 IEEE FP32 KERNEL ENTRYPOINTS
# ===========================================================================


def triton_hsr_norm_fp32(
    x: Tensor,
    gamma: Tensor | None = None,
    theta_rad: Tensor | None = None,
    *,
    block_size: int = 1,
    kappa_c: float = 4.0,
    eps: float = 1e-12,
    newton_iters: int = 20,
    era_tags: Tensor | None = None,
    stale_weight: float = 0.5,
    out_err_flag: Tensor | None = None,
    strict_check: bool = False,
    enabled: bool = True,
    backend: BackendMode = "auto",
) -> Tensor:
    """Fused Blackwell/H100 IEEE ``FP32`` ``HSRNorm`` (50%-breakdown log M-scale + IFT backward)."""
    _require_strict_bool(enabled, "enabled")
    _require_strict_bool(strict_check, "strict_check")
    _require_pos_int(block_size, "block_size", min_value=1)
    if block_size not in (1, 2):
        raise ValueError(f"block_size must be 1 or 2, got {block_size!r}")
    kappa_val = _require_pos_float(kappa_c, "kappa_c")
    eps_val = _require_pos_float(eps, "eps")
    iters_val = _require_pos_int(newton_iters, "newton_iters", min_value=4)
    stale_val = _require_pos_float(stale_weight, "stale_weight")

    assert_wave3_kernel_strict_ieee_fp32(x, gamma, theta_rad)
    if x.ndim < 1 or int(x.shape[-1]) < 2 or int(x.shape[-1]) % block_size != 0:
        raise ValueError(
            f"triton_hsr_norm_fp32 expected x with trailing dim >= 2 divisible by "
            f"block_size={block_size}, got shape {tuple(x.shape)}"
        )
    n_blocks = int(x.shape[-1]) // block_size
    if gamma is None:
        gam_t = torch.ones((n_blocks,), device=x.device, dtype=x.dtype)
    else:
        if tuple(gamma.shape) != (n_blocks,):
            raise ValueError(f"gamma expected shape ({n_blocks},), got {tuple(gamma.shape)}")
        gam_t = gamma
    if theta_rad is None:
        th_t = torch.zeros((1,), device=x.device, dtype=x.dtype)
    else:
        if theta_rad.numel() != 1:
            raise ValueError(
                f"theta_rad expected 1-element tensor, got shape {tuple(theta_rad.shape)}"
            )
        th_t = theta_rad

    _assert_same_device([("gamma", gam_t), ("theta_rad", th_t)], x.device)
    if era_tags is not None:
        if not isinstance(era_tags, Tensor) or era_tags.dtype not in _SIGNED_INT_DTYPES:
            got = era_tags.dtype if isinstance(era_tags, Tensor) else type(era_tags).__name__
            raise TypeError(f"era_tags must be a signed integer Tensor, got {got}")
        if era_tags.device != x.device:
            raise ValueError(f"era_tags must reside on device {x.device}, got {era_tags.device}")
        lead = x.shape[:-1]
        valid_shapes = (
            ((*lead, n_blocks), tuple(x.shape)) if block_size == 2 else ((*lead, n_blocks),)
        )
        if tuple(era_tags.shape) not in valid_shapes:
            raise ValueError(
                f"era_tags expected shape in {valid_shapes}, got {tuple(era_tags.shape)}"
            )
    err_flag = _validate_out_err_flag(out_err_flag, x.device)
    resolved = _resolve_wave3_backend(backend, x.device, x.dtype)

    if not enabled:
        return attach_strict_ieee_fp32_backward_guard(x)

    if resolved == "triton":
        _check_ieee_float_tensor(gam_t, "gamma", fp32_only=True)
        _check_ieee_float_tensor(th_t, "theta_rad", fp32_only=True)
        out: Tensor = _TritonHSRNormFn.apply(
            x,
            gam_t,
            th_t,
            era_tags,
            block_size,
            kappa_val,
            eps_val,
            iters_val,
            stale_val,
            err_flag,
            strict_check,
        )
        return out

    return _hsr_norm_cpu_fallback(
        x,
        gam_t,
        th_t,
        block_size=block_size,
        kappa_c=kappa_val,
        eps=eps_val,
        newton_iters=iters_val,
        era_tags=era_tags,
        stale_weight=stale_val,
        out_err_flag=err_flag,
        strict_check=strict_check,
    )


def triton_conic_glu_fp32(
    g: Tensor,
    u: Tensor,
    tau: Tensor | float = 2.0,
    *,
    enabled: bool = True,
    backend: BackendMode = "auto",
) -> Tensor:
    """Fused Blackwell/H100 IEEE ``FP32`` ``ConicGLU`` (globally ``1.0998*tau``-Lipschitz)."""
    _require_strict_bool(enabled, "enabled")
    tau_t: Tensor | None = None
    tau_f: float = 2.0
    if isinstance(tau, Tensor):
        assert_wave3_kernel_strict_ieee_fp32(g, u, tau)
        if tau.numel() != 1:
            raise ValueError(f"tau Tensor must have 1 element, got shape {tuple(tau.shape)}")
        tau_t = tau
    else:
        assert_wave3_kernel_strict_ieee_fp32(g, u)
        tau_f = _require_pos_float(tau, "tau")

    if g.shape != u.shape:
        raise ValueError(f"g and u shapes must match, got {tuple(g.shape)} vs {tuple(u.shape)}")
    _assert_same_device([("u", u), ("tau", tau_t)], g.device)
    if g.dtype != u.dtype:
        raise TypeError(f"g and u must share dtype, got {g.dtype} vs {u.dtype}")
    resolved = _resolve_wave3_backend(backend, g.device, g.dtype)

    if not enabled:
        return attach_strict_ieee_fp32_backward_guard(u)

    if resolved == "triton":
        if tau_t is not None:
            _check_ieee_float_tensor(tau_t, "tau", fp32_only=True)
        out: Tensor = _TritonConicGLUFn.apply(g, u, tau_t, tau_f)
        return out

    return _conic_glu_cpu_fallback(g, u, tau_t if tau_t is not None else tau_f)


def triton_bmdc_rope_fp32(
    u_pairs: Tensor,
    raw_omega: Tensor,
    raw_sigma: Tensor,
    theta_gate: Tensor,
    *,
    tau_days: Tensor | None = None,
    timestamps_ns: Tensor | None = None,
    act_inc: Tensor | None = None,
    raw_clock_mix: Tensor | None = None,
    max_span_days: float = 256.0,
    enabled: bool = True,
    backend: BackendMode = "auto",
) -> Tensor:
    """Fused Blackwell/H100 IEEE ``FP32`` 4-pt Gauss-Hermite ``BMDCRoPE`` (0 ``complex*``)."""
    _require_strict_bool(enabled, "enabled")
    span_val = _require_pos_float(max_span_days, "max_span_days")
    assert_wave3_kernel_strict_ieee_fp32(u_pairs, raw_omega, raw_sigma, theta_gate)
    if u_pairs.ndim < 2 or int(u_pairs.shape[-1]) != 2:
        raise ValueError(
            f"triton_bmdc_rope_fp32 expected u_pairs with trailing dim 2 ([..., P, 2]), "
            f"got {tuple(u_pairs.shape)}"
        )
    n_scales = int(u_pairs.shape[-2])
    if n_scales < 1:
        raise ValueError(f"u_pairs n_scales must be >= 1, got {n_scales}")
    if tuple(raw_omega.shape) != (n_scales,):
        raise ValueError(f"raw_omega expected shape ({n_scales},), got {tuple(raw_omega.shape)}")
    if tuple(raw_sigma.shape) != (n_scales,):
        raise ValueError(f"raw_sigma expected shape ({n_scales},), got {tuple(raw_sigma.shape)}")
    if theta_gate.numel() != 1:
        raise ValueError(
            f"theta_gate expected 1-element tensor, got shape {tuple(theta_gate.shape)}"
        )
    _assert_same_device(
        [("raw_omega", raw_omega), ("raw_sigma", raw_sigma), ("theta_gate", theta_gate)],
        u_pairs.device,
    )
    resolved = _resolve_wave3_backend(backend, u_pairs.device, u_pairs.dtype)
    lead = tuple(int(s) for s in u_pairs.shape[:-2])

    if not enabled:
        # Exact unrotated isometric lift (angles == 0 -> ||out||_2 == ||u_pairs||_2, 0 H2D copies!)
        sw0, sw1, sw2, sw3 = _GH4_SQRT_WEIGHTS_TUPLE
        u0 = u_pairs[..., 0:1]
        u1 = u_pairs[..., 1:2]
        out_id = torch.cat(
            (sw0 * u0, sw0 * u1, sw1 * u0, sw1 * u1, sw2 * u0, sw2 * u1, sw3 * u0, sw3 * u1),
            dim=-1,
        )
        return attach_strict_ieee_fp32_backward_guard(out_id)

    if resolved == "triton":
        _check_ieee_float_tensor(raw_omega, "raw_omega", fp32_only=True)
        _check_ieee_float_tensor(raw_sigma, "raw_sigma", fp32_only=True)
        _check_ieee_float_tensor(theta_gate, "theta_gate", fp32_only=True)
        if (
            tau_days is not None
            and timestamps_ns is None
            and act_inc is None
            and raw_clock_mix is None
            and tau_days.dtype == torch.float32
        ):
            _check_ieee_float_tensor(tau_days, "tau_days", fp32_only=True)
            if tau_days.device != u_pairs.device:
                raise ValueError(f"tau_days must reside on {u_pairs.device}, got {tau_days.device}")
            if tuple(tau_days.shape) == lead:
                tau_bcast = True
            elif tuple(tau_days.shape) == (*lead, n_scales):
                tau_bcast = False
            else:
                raise ValueError(
                    f"tau_days shape {tuple(tau_days.shape)} incompatible with "
                    f"u_pairs {tuple(u_pairs.shape)}"
                )
            out_direct: Tensor = _TritonBMDCRoPECoreFn.apply(
                u_pairs,
                tau_days,
                None,
                raw_omega,
                raw_sigma,
                theta_gate,
                span_val,
                tau_bcast,
            )
            return out_direct

        # Dual-clock or FP64 tau path: compute exact FP64 tau -> lossless (tau_hi, tau_lo) split!
        tau64 = _compute_dual_clock_tau64(
            lead,
            n_scales,
            u_pairs.device,
            tau_days=tau_days,
            timestamps_ns=timestamps_ns,
            act_inc=act_inc,
            raw_clock_mix=raw_clock_mix,
        )
        tau_hi = tau64.to(dtype=torch.float32)
        tau_lo = (tau64 - tau_hi.to(dtype=torch.float64)).to(dtype=torch.float32)
        out_dc: Tensor = _TritonBMDCRoPECoreFn.apply(
            u_pairs,
            tau_hi,
            tau_lo,
            raw_omega,
            raw_sigma,
            theta_gate,
            span_val,
            False,
        )
        return out_dc

    tau64_cpu = _compute_dual_clock_tau64(
        lead,
        n_scales,
        u_pairs.device,
        tau_days=tau_days,
        timestamps_ns=timestamps_ns,
        act_inc=act_inc,
        raw_clock_mix=raw_clock_mix,
    )
    return _bmdc_rope_cpu_fallback(
        u_pairs,
        tau64_cpu,
        raw_omega,
        raw_sigma,
        theta_gate,
        max_span_days=span_val,
    )


def triton_iso_mhc_mix_fp32(
    streams: Tensor,
    *,
    skew_vec: Tensor | None = None,
    skew_mat: Tensor | None = None,
    rho: Tensor | float = 1.0,
    h_res: Tensor | None = None,
    schulz_iters: int = 12,
    enabled: bool = True,
    backend: BackendMode = "auto",
) -> Tensor:
    """Fused Blackwell/H100 IEEE ``FP32`` ``ISOmHCResidual`` Cayley ``S``-stream mixing."""
    _require_strict_bool(enabled, "enabled")
    iters_val = _require_pos_int(schulz_iters, "schulz_iters", min_value=2)
    if streams.ndim < 2 or int(streams.shape[-2]) < 2 or int(streams.shape[-1]) < 1:
        raise ValueError(
            "triton_iso_mhc_mix_fp32 expected streams [..., S>=2, D>=1], "
            f"got {tuple(streams.shape)}"
        )
    n_streams = int(streams.shape[-2])
    n_modes = int(skew_vec is not None) + int(skew_mat is not None) + int(h_res is not None)
    if n_modes != 1:
        raise ValueError("Provide exactly one of skew_vec, skew_mat, or h_res")

    rho_t: Tensor | None = None
    rho_f: float = 1.0
    if isinstance(rho, Tensor):
        if rho.numel() != 1:
            raise ValueError(f"rho Tensor must have 1 element, got shape {tuple(rho.shape)}")
        rho_t = rho
    else:
        rho_f = _require_pos_float(rho, "rho")
        if rho_f > 1.0:
            raise ValueError(f"rho must be in (0, 1], got {rho!r}")

    assert_wave3_kernel_strict_ieee_fp32(streams, skew_vec, skew_mat, h_res, rho_t)
    _assert_same_device(
        [("skew_vec", skew_vec), ("skew_mat", skew_mat), ("h_res", h_res), ("rho", rho_t)],
        streams.device,
    )

    if skew_vec is not None:
        if n_streams != 4 or tuple(skew_vec.shape) != (3,):
            raise ValueError(
                f"skew_vec requires n_streams=4 and shape (3,), got S={n_streams}, "
                f"shape={tuple(skew_vec.shape)}"
            )
    if skew_mat is not None:
        exp_m = (n_streams - 1, n_streams - 1)
        if tuple(skew_mat.shape) != exp_m:
            raise ValueError(f"skew_mat expected shape {exp_m}, got {tuple(skew_mat.shape)}")
    if h_res is not None:
        exp_h = (n_streams, n_streams)
        if tuple(h_res.shape) != exp_h:
            raise ValueError(f"h_res expected shape {exp_h}, got {tuple(h_res.shape)}")

    resolved = _resolve_wave3_backend(backend, streams.device, streams.dtype)
    if not enabled:
        return attach_strict_ieee_fp32_backward_guard(streams)

    if resolved == "triton":
        if n_streams == 4 and (skew_vec is not None or h_res is not None):
            if skew_vec is not None:
                _check_ieee_float_tensor(skew_vec, "skew_vec", fp32_only=True)
            if rho_t is not None:
                _check_ieee_float_tensor(rho_t, "rho", fp32_only=True)
            if h_res is not None:
                _check_ieee_float_tensor(h_res, "h_res", fp32_only=True)
            out_s4: Tensor = _TritonISOmHCMixS4Fn.apply(streams, skew_vec, rho_t, h_res, rho_f)
            return out_s4

        if h_res is not None:
            _check_ieee_float_tensor(h_res, "h_res", fp32_only=True)
            h_f32 = h_res
        else:
            rho_val_t = (
                rho_t
                if rho_t is not None
                else torch.full((), rho_f, device=streams.device, dtype=torch.float64)
            )
            h_f32 = _build_iso_mhc_hres_fp64(
                n_streams,
                streams.device,
                skew_vec=skew_vec,
                skew_mat=skew_mat,
                rho_t=rho_val_t,
                schulz_iters=iters_val,
            ).to(dtype=torch.float32)
        out_gen: Tensor = _TritonISOmHCMixGeneralFn.apply(streams, h_f32)
        return out_gen

    # Pure IEEE FP64 CPU/reference fallback
    if h_res is not None:
        h64 = h_res.to(dtype=torch.float64)
    else:
        rho_val_t = (
            rho_t
            if rho_t is not None
            else torch.full((), rho_f, device=streams.device, dtype=torch.float64)
        )
        h64 = _build_iso_mhc_hres_fp64(
            n_streams,
            streams.device,
            skew_vec=skew_vec,
            skew_mat=skew_mat,
            rho_t=rho_val_t,
            schulz_iters=iters_val,
        )
    mixed64 = torch.einsum("ij,...jd->...id", h64, streams.to(dtype=torch.float64))
    return attach_strict_ieee_fp32_backward_guard(mixed64.to(dtype=streams.dtype))


def triton_cks_moe_gate_fp32(
    scores: Tensor,
    tau0: Tensor | float,
    kappa: Tensor | float,
    *,
    top_k: int = 2,
    fm8_partition_ids: Tensor | None = None,
    fm8_balance_bias: Tensor | None = None,
    out_err_flag: Tensor | None = None,
    strict_check: bool = False,
    enabled: bool = True,
    backend: BackendMode = "auto",
) -> tuple[Tensor, Tensor]:
    """Fused Blackwell/H100 IEEE ``FP32`` exact-``K``-sparse ``CKSMoERouter`` gate + FM-8."""
    _require_strict_bool(enabled, "enabled")
    _require_strict_bool(strict_check, "strict_check")
    k_val = _require_pos_int(top_k, "top_k", min_value=1)

    tau0_t: Tensor | None = None
    tau0_f: float = 0.0
    if isinstance(tau0, Tensor):
        if tau0.numel() != 1:
            raise ValueError(f"tau0 Tensor must have 1 element, got shape {tuple(tau0.shape)}")
        tau0_t = tau0
    else:
        tau0_f = _require_finite_float(tau0, "tau0")

    kappa_t: Tensor | None = None
    kappa_f: float = 0.5
    if isinstance(kappa, Tensor):
        if kappa.numel() != 1:
            raise ValueError(f"kappa Tensor must have 1 element, got shape {tuple(kappa.shape)}")
        kappa_t = kappa
    else:
        kappa_f = _require_pos_float(kappa, "kappa")

    assert_wave3_kernel_strict_ieee_fp32(scores, tau0_t, kappa_t, fm8_balance_bias)
    if scores.ndim < 1 or int(scores.shape[-1]) < 2:
        raise ValueError(
            f"triton_cks_moe_gate_fp32 expected scores [..., E>=2], got {tuple(scores.shape)}"
        )
    n_experts = int(scores.shape[-1])
    if k_val >= n_experts:
        raise ValueError(f"top_k={k_val} must be strictly < n_experts={n_experts}")
    _assert_same_device(
        [("tau0", tau0_t), ("kappa", kappa_t), ("fm8_balance_bias", fm8_balance_bias)],
        scores.device,
    )

    if fm8_partition_ids is not None:
        if scores.ndim < 2:
            raise ValueError("fm8_partition_ids requires scores with ndim >= 2 ([N, ..., E])")
        if (
            not isinstance(fm8_partition_ids, Tensor)
            or fm8_partition_ids.dtype not in _SIGNED_INT_DTYPES
        ):
            got = (
                fm8_partition_ids.dtype
                if isinstance(fm8_partition_ids, Tensor)
                else type(fm8_partition_ids).__name__
            )
            raise TypeError(f"fm8_partition_ids must be a signed integer Tensor, got {got}")
        if fm8_partition_ids.device != scores.device:
            raise ValueError(
                f"fm8_partition_ids must reside on {scores.device}, got {fm8_partition_ids.device}"
            )
        if fm8_partition_ids.ndim != 1 or int(fm8_partition_ids.shape[0]) != int(scores.shape[0]):
            raise ValueError(
                f"fm8_partition_ids must be 1D with shape ({int(scores.shape[0])},), "
                f"got {tuple(fm8_partition_ids.shape)}"
            )

    bias_eff: Tensor | None = fm8_balance_bias
    if fm8_balance_bias is not None:
        if tuple(fm8_balance_bias.shape) == (FM8_NUM_BUCKETS, n_experts):
            if fm8_partition_ids is None:
                # Match CKSMoERouter.route_weights (wave3_mathematical_innovations.py:1126)
                bias_eff = fm8_balance_bias[0]
        elif tuple(fm8_balance_bias.shape) != (n_experts,):
            raise ValueError(
                f"fm8_balance_bias expected shape ({FM8_NUM_BUCKETS}, {n_experts}) or "
                f"({n_experts},), got {tuple(fm8_balance_bias.shape)}"
            )

    err_flag = _validate_out_err_flag(out_err_flag, scores.device)
    resolved = _resolve_wave3_backend(backend, scores.device, scores.dtype)

    if not enabled:
        p_routed_z = torch.zeros_like(scores)
        p_shared_o = torch.ones((*scores.shape[:-1], 1), device=scores.device, dtype=scores.dtype)
        if fm8_partition_ids is not None:
            valid_p, _ = _validate_fm8_cpu_zero_sync(
                fm8_partition_ids,
                int(scores.shape[0]),
                scores.device,
                out_err_flag=err_flag,
                strict_check=strict_check,
            )
            vmask = valid_p.view(int(scores.shape[0]), *([1] * (scores.ndim - 2)), 1)
            p_shared_o = torch.where(vmask, p_shared_o, torch.zeros_like(p_shared_o))
        # W4-GPU-P0-02: anchor disabled outputs via NaN/Inf-safe zero graph edges so #1934
        # mid-graph backward guard ALWAYS fires and .backward() yields exact 0.000e+00 grads.
        zero_edge: Tensor | None = None
        if scores.requires_grad:
            zero_edge = torch.where(
                torch.zeros_like(scores, dtype=torch.bool), scores, torch.zeros_like(scores)
            )
        for opt_t in (tau0_t, kappa_t, bias_eff):
            if opt_t is not None and opt_t.requires_grad:
                z_s = torch.where(
                    torch.zeros_like(opt_t, dtype=torch.bool), opt_t, torch.zeros_like(opt_t)
                ).sum()
                zero_edge = z_s if zero_edge is None else (zero_edge + z_s)
        if zero_edge is not None:
            p_routed_z = p_routed_z + zero_edge
            z_scalar = zero_edge[..., :1] if zero_edge.ndim > 0 else zero_edge
            p_shared_o = p_shared_o + z_scalar
        return (
            attach_strict_ieee_fp32_backward_guard(p_routed_z),
            attach_strict_ieee_fp32_backward_guard(p_shared_o),
        )

    if resolved == "triton":
        if n_experts > 1024:
            if backend == "triton":
                raise ValueError(
                    f"backend='triton' supports n_experts <= 1024, got {n_experts}; "
                    "use backend='auto' for >1024 experts"
                )
        else:
            if tau0_t is not None:
                _check_ieee_float_tensor(tau0_t, "tau0", fp32_only=True)
            if kappa_t is not None:
                _check_ieee_float_tensor(kappa_t, "kappa", fp32_only=True)
            if bias_eff is not None:
                _check_ieee_float_tensor(bias_eff, "fm8_balance_bias", fp32_only=True)
            pr_t, ps_t = _TritonCKSMoEGateFn.apply(
                scores,
                tau0_t,
                kappa_t,
                fm8_partition_ids,
                bias_eff,
                k_val,
                tau0_f,
                kappa_f,
                err_flag,
                strict_check,
            )
            return pr_t, ps_t

    return _cks_moe_gate_cpu_fallback(
        scores,
        tau0_t if tau0_t is not None else tau0_f,
        kappa_t if kappa_t is not None else kappa_f,
        top_k=k_val,
        fm8_partition_ids=fm8_partition_ids,
        fm8_balance_bias=bias_eff,
        out_err_flag=err_flag,
        strict_check=strict_check,
    )


def triton_cks_moe_route_weights_fp32(
    x: Tensor,
    prototypes: Tensor,
    tau0: Tensor | float,
    kappa: Tensor | float,
    *,
    top_k: int = 2,
    gamma_r: float = 4.0,
    tau_r: float = 1.0,
    fm8_partition_ids: Tensor | None = None,
    fm8_balance_bias: Tensor | None = None,
    out_err_flag: Tensor | None = None,
    strict_check: bool = False,
    enabled: bool = True,
    backend: BackendMode = "auto",
) -> tuple[Tensor, Tensor]:
    """Full bounded radial-cosine ``CKSMoERouter.route_weights`` + fused Triton CKS gate."""
    _require_strict_bool(enabled, "enabled")
    _require_strict_bool(strict_check, "strict_check")
    gamma_val = _require_pos_float(gamma_r, "gamma_r")
    tau_r_val = _require_pos_float(tau_r, "tau_r")
    assert_wave3_kernel_strict_ieee_fp32(x, prototypes)
    if (
        x.ndim < 2
        or prototypes.ndim != 2
        or int(x.shape[-1]) < 1
        or int(x.shape[-1]) != int(prototypes.shape[-1])
    ):
        raise ValueError(
            f"Expected x [..., D] (ndim>=2) and prototypes [E, D], got {tuple(x.shape)} vs "
            f"{tuple(prototypes.shape)}"
        )
    if x.device != prototypes.device:
        raise ValueError(f"prototypes must reside on {x.device}, got {prototypes.device}")

    n_experts = int(prototypes.shape[0])
    if not enabled:
        dummy_scores = torch.zeros((*x.shape[:-1], n_experts), device=x.device, dtype=x.dtype)
        # W4-GPU-P0-02: anchor x & prototypes via NaN/Inf-safe zero edges before delegating.
        if x.requires_grad:
            z_x = torch.where(
                torch.zeros_like(x[..., :1], dtype=torch.bool),
                x[..., :1],
                torch.zeros_like(x[..., :1]),
            )
            dummy_scores = dummy_scores + z_x
        if prototypes.requires_grad:
            z_p = torch.where(
                torch.zeros_like(prototypes[:, :1], dtype=torch.bool),
                prototypes[:, :1],
                torch.zeros_like(prototypes[:, :1]),
            ).squeeze(-1)
            dummy_scores = dummy_scores + z_p
        return triton_cks_moe_gate_fp32(
            dummy_scores,
            tau0,
            kappa,
            top_k=top_k,
            fm8_partition_ids=fm8_partition_ids,
            fm8_balance_bias=fm8_balance_bias,
            out_err_flag=out_err_flag,
            strict_check=strict_check,
            enabled=False,
            backend=backend,
        )

    # Mask PAD/-1 rows BEFORE radial-cosine projection (0.000e+00 bleed under NaN/1e35 poison!)
    x_clean = x
    if fm8_partition_ids is not None:
        valid_p, _ = _validate_fm8_cpu_zero_sync(
            fm8_partition_ids,
            int(x.shape[0]),
            x.device,
            out_err_flag=out_err_flag,
            strict_check=strict_check,
        )
        vmask_x = valid_p.view(int(x.shape[0]), *([1] * (x.ndim - 1)))
        x_clean = torch.where(vmask_x, x, torch.zeros_like(x))

    # W4-GPU-P2-01: algebraically cancelled scale-factored radial-cosine (overflow-free to FLT_MAX)
    r_scale = x_clean.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
    xs = x_clean / r_scale
    tr_s = tau_r_val / r_scale
    x_unit = xs * torch.rsqrt((xs * xs).sum(dim=-1, keepdim=True) + tr_s * tr_s)

    u_scale = prototypes.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
    us = prototypes / u_scale
    eps_u_s = (1e-6 / u_scale).square()
    u_unit = us * torch.rsqrt((us * us).sum(dim=-1, keepdim=True) + eps_u_s)

    z_raw = gamma_val * (x_unit @ u_unit.transpose(0, 1))
    return triton_cks_moe_gate_fp32(
        z_raw,
        tau0,
        kappa,
        top_k=top_k,
        fm8_partition_ids=fm8_partition_ids,
        fm8_balance_bias=fm8_balance_bias,
        out_err_flag=out_err_flag,
        strict_check=strict_check,
        enabled=True,
        backend=backend,
    )


# ---------------------------------------------------------------------------
# 6. Fused Triton IEEE FP32/FP64 Safe-EFDD RMSNorm (`EXP-20EP-BUG-02`)
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _dd_two_sum_f64(a, b):
        """Exact Knuth TwoSum `(s, e)` in IEEE binary64 (`s + e == a + b`)."""
        s = a + b
        v = s - a
        e = (a - (s - v)) + (b - v)
        return s, e

    @triton.jit
    def _dd_add_f64(ah, al, bh, bl):
        """106-bit double-double addition `(ah, al) + (bh, bl)` in IEEE binary64."""
        sh, sl = _dd_two_sum_f64(ah, bh)
        th, tl_v = _dd_two_sum_f64(al, bl)
        sh, sl = _dd_two_sum_f64(sh, sl + th)
        sh, sl = _dd_two_sum_f64(sh, sl + tl_v)
        return sh, sl

    @triton.jit
    def _dd_mul_f64(ah, al, bh, bl):
        """106-bit hardware-FMA double-double multiplication `(ah, al) * (bh, bl)`."""
        ph = ah * bh
        pl = libdevice.fma(ah, bh, -ph) + (ah * bl + al * bh)
        return _dd_two_sum_f64(ph, pl)

    @triton.jit
    def _dd_div_f64(ah, al, bh, bl):
        """106-bit double-double division `(ah, al) / (bh, bl)` (zero when `bh == 0`)."""
        nz = bh != 0.0
        sbh = tl.where(nz, bh, 1.0)
        sbl = tl.where(nz, bl, 0.0)
        q1 = ah / sbh
        ph = q1 * sbh
        pl = libdevice.fma(q1, sbh, -ph) + q1 * sbl
        ph, pl = _dd_two_sum_f64(ph, pl)
        rh, rl = _dd_add_f64(ah, al, -ph, -pl)
        q2 = (rh + rl) / sbh
        qh, ql = _dd_two_sum_f64(q1, q2)
        return tl.where(nz, qh, 0.0), tl.where(nz, ql, 0.0)

    @triton.jit
    def _dd_sqrt_f64(ah, al):
        """106-bit double-double square root for non-negative `(ah, al)`."""
        nz = ah > 0.0
        sh = tl.where(nz, ah, 1.0)
        sl = tl.where(nz, al, 0.0)
        s = libdevice.sqrt(sh)
        ph = s * s
        pl = libdevice.fma(s, s, -ph)
        rh, rl = _dd_add_f64(sh, sl, -ph, -pl)
        ds = (rh + rl) / (2.0 * s)
        rh2, rl2 = _dd_two_sum_f64(s, ds)
        return tl.where(nz, rh2, 0.0), tl.where(nz, rl2, 0.0)

    @triton.jit
    def _dd_reduce_combine_f64(ah, al, bh, bl):
        """Associative 106-bit double-double tree-reduction combiner (0 stack spill)."""
        sh = ah + bh
        v = sh - ah
        e = (ah - (sh - v)) + (bh - v)
        sl = (al + bl) + e
        s2 = sh + sl
        l2 = sl - (s2 - sh)
        return s2, l2

    @triton.jit
    def _f64_exp_i32(v):
        """Exact unbiased IEEE-754 binary64 exponent (`-1000000` for zero; subnormal-safe)."""
        av = tl.abs(v)
        is_nz = av > 0.0
        th_sub = tl.full([], _W3_F64_BITS_POW2_NEG1000, dtype=tl.int64).to(tl.float64, bitcast=True)
        p64 = tl.full([], _W3_F64_BITS_POW2_64, dtype=tl.int64).to(tl.float64, bitcast=True)
        is_sub = is_nz & (av < th_sub)
        av_n = tl.where(is_sub, av * p64, av)
        bits = av_n.to(tl.uint64, bitcast=True)
        raw_e = ((bits >> 52) & 0x7FF).to(tl.int32) - 1023
        e = tl.where(is_sub, raw_e - 64, raw_e)
        return tl.where(is_nz, e, -1000000)

    @triton.jit
    def _pow2_f64(exp_i32):
        """Exact `2^exp_i32` in IEEE binary64 for `exp_i32 in [-1022, 1023]`."""
        clamped = tl.maximum(tl.minimum(exp_i32, 1023), -1022)
        bits = (clamped + 1023).to(tl.uint64) << 52
        return bits.to(tl.float64, bitcast=True)

    @triton.jit
    def _scale_pow2_f64(val, exp_i32):
        """Exact dyadic `val * 2^exp_i32` supporting shifts up to `[-3022, +3023]`."""
        e1 = tl.maximum(tl.minimum(exp_i32, 1000), -1000)
        rem = exp_i32 - e1
        e2 = tl.maximum(tl.minimum(rem, 1000), -1000)
        e3 = rem - e2
        return ((val * _pow2_f64(e1)) * _pow2_f64(e2)) * _pow2_f64(e3)

    @triton.jit
    def _copysign_f64(mag, sgn):
        """Exact branchless IEEE-754 binary64 copysign via bitwise sign splice."""
        m_bits = mag.to(tl.uint64, bitcast=True) & 0x7FFFFFFFFFFFFFFF
        s_bits = sgn.to(tl.uint64, bitcast=True) & 0x8000000000000000
        return (m_bits | s_bits).to(tl.float64, bitcast=True)

    @triton.jit
    def _rmsnorm_efdd_fwd_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        r_hi_ptr,
        r_lo_ptr,
        nsq_hi_ptr,
        nsq_lo_ptr,
        flags_ptr,
        M,
        D,
        eps_bits_i64,
        OUT_FP64: tl.constexpr,
        TILE_D: tl.constexpr,
    ) -> None:
        """Fused arbitrary-width 106-bit Safe-EFDD RMSNorm forward (inv_r precomp, STACK=0 B)."""
        row = tl.program_id(0).to(tl.int64)
        if row >= M:
            return
        d_i64 = tl.zeros([], dtype=tl.int64) + D
        lane = tl.arange(0, TILE_D).to(tl.int64)
        row_base = row * d_i64

        pos_inf = tl.full([], _W3_F64_BITS_POS_INF, dtype=tl.int64).to(tl.float64, bitcast=True)
        nan_f64 = tl.full([], _W3_F64_BITS_NAN, dtype=tl.int64).to(tl.float64, bitcast=True)
        eps_f64 = (tl.zeros([], dtype=tl.int64) + eps_bits_i64).to(tl.float64, bitcast=True)

        # Pass 1: detect row NaN/Inf and accumulate ||x||^2 in compensated FP64 across tiles
        nsq_h = tl.zeros([], dtype=tl.float64)
        nsq_l = tl.zeros([], dtype=tl.float64)
        nan_cnt = tl.zeros([], dtype=tl.int32)
        inf_cnt = tl.zeros([], dtype=tl.int32)

        for d0 in range(0, d_i64, TILE_D):
            offs = d0 + lane
            mask = offs < d_i64
            xv = tl.load(x_ptr + row_base + offs, mask=mask, other=0.0).to(tl.float64)
            is_nan = mask & (xv != xv)
            is_inf = mask & (tl.abs(xv) == pos_inf)
            nan_cnt = nan_cnt + tl.sum(is_nan.to(tl.int32), axis=0)
            inf_cnt = inf_cnt + tl.sum(is_inf.to(tl.int32), axis=0)
            xf = tl.where(mask & (~is_nan) & (~is_inf), xv, 0.0)
            sq = xf * xf
            th = tl.sum(sq, axis=0)
            nsq_h, nsq_l = _dd_add_f64(nsq_h, nsq_l, th, 0.0)

        row_x_nan = nan_cnt > 0
        row_x_inf = (~row_x_nan) & (inf_cnt > 0)
        row_x_nonfin = row_x_nan | row_x_inf
        nsq_h = tl.where(row_x_nonfin, 0.0, nsq_h)
        nsq_l = tl.where(row_x_nonfin, 0.0, nsq_l)

        d_f64 = d_i64.to(tl.float64)
        msq_h, msq_l = _dd_div_f64(nsq_h, nsq_l, d_f64, 0.0)
        rsq_h, rsq_l = _dd_add_f64(msq_h, msq_l, eps_f64, 0.0)
        r_h, r_l = _dd_sqrt_f64(rsq_h, rsq_l)
        # Precompute 106-bit 1/r ONCE per row (eliminates 4.19M per-element FP64 divisions!)
        inv_r_h, inv_r_l = _dd_div_f64(1.0, 0.0, r_h, r_l)

        has_x = nsq_h > 0.0
        has_denom = r_h > 0.0
        flags = (
            tl.where(has_x, 1, 0)
            | tl.where(has_denom, 2, 0)
            | tl.where(row_x_nan, 4, 0)
            | tl.where(row_x_inf, 8, 0)
        ).to(tl.int32)
        tl.store(r_hi_ptr + row, inv_r_h)
        tl.store(r_lo_ptr + row, inv_r_l)
        tl.store(nsq_hi_ptr + row, nsq_h)
        tl.store(nsq_lo_ptr + row, nsq_l)
        tl.store(flags_ptr + row, flags)

        # Pass 2: fast 106-bit multiply by inv_r (0 per-element divisions!) + IEEE non-finite
        for d0 in range(0, d_i64, TILE_D):
            offs = d0 + lane
            mask = offs < d_i64
            xv = tl.load(x_ptr + row_base + offs, mask=mask, other=0.0).to(tl.float64)
            wv = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float64)
            w_nonfin = (wv != wv) | (tl.abs(wv) == pos_inf)
            xf = tl.where(row_x_nonfin, 0.0, xv)
            wf = tl.where(w_nonfin, 0.0, wv)

            xw_h = xf * wf
            xw_l = libdevice.fma(xf, wf, -xw_h)
            out_v = tl.where(
                has_denom,
                libdevice.fma(xw_h, inv_r_h, xw_h * inv_r_l + xw_l * inv_r_h),
                0.0,
            )

            norm_fin = tl.where(has_denom, libdevice.fma(xf, inv_r_h, xf * inv_r_l), 0.0)
            out_v = tl.where((~row_x_nonfin) & w_nonfin, norm_fin * wv, out_v)

            is_x_inf = tl.abs(xv) == pos_inf
            inf_norm = tl.where(
                is_x_inf, nan_f64, _copysign_f64(tl.zeros([TILE_D], dtype=tl.float64), xv)
            )
            out_v = tl.where(row_x_inf, inf_norm * wv, out_v)
            out_v = tl.where(row_x_nan, nan_f64, out_v)

            if OUT_FP64:
                tl.store(out_ptr + row_base + offs, out_v, mask=mask)
            else:
                tl.store(out_ptr + row_base + offs, out_v.to(tl.float32), mask=mask)

    @triton.jit
    def _rmsnorm_efdd_bwd_dx_kernel(
        x_ptr,
        w_ptr,
        dy_ptr,
        r_hi_ptr,
        r_lo_ptr,
        nsq_hi_ptr,
        nsq_lo_ptr,
        flags_ptr,
        dx_ptr,
        M,
        D,
        eps_bits_i64,
        DX_FP64: tl.constexpr,
        TILE_D: tl.constexpr,
    ) -> None:
        """Fused 2-pass fast-path + exact 106-bit EFDD/Lagrange fallback `dx` (STACK=0 B)."""
        row = tl.program_id(0).to(tl.int64)
        if row >= M:
            return
        d_i64 = tl.zeros([], dtype=tl.int64) + D
        lane = tl.arange(0, TILE_D).to(tl.int64)
        row_base = row * d_i64

        pos_inf = tl.full([], _W3_F64_BITS_POS_INF, dtype=tl.int64).to(tl.float64, bitcast=True)
        nan_f64 = tl.full([], _W3_F64_BITS_NAN, dtype=tl.int64).to(tl.float64, bitcast=True)
        p_neg15 = tl.full([], _W3_F64_BITS_POW2_NEG15, dtype=tl.int64).to(tl.float64, bitcast=True)
        eps_f64 = (tl.zeros([], dtype=tl.int64) + eps_bits_i64).to(tl.float64, bitcast=True)

        inv_r_h = tl.load(r_hi_ptr + row).to(tl.float64)
        inv_r_l = tl.load(r_lo_ptr + row).to(tl.float64)
        nsq_h = tl.load(nsq_hi_ptr + row).to(tl.float64)
        nsq_l = tl.load(nsq_lo_ptr + row).to(tl.float64)
        flags = tl.load(flags_ptr + row).to(tl.int32)
        has_x = (flags & 1) != 0
        has_denom = (flags & 2) != 0
        row_x_nan = (flags & 4) != 0
        row_x_inf = (flags & 8) != 0
        row_x_nonfin = row_x_nan | row_x_inf

        # Pass 1 (fused stats + unscaled dot): 1 pass covers 99.999% of rows!
        e_g_max = tl.full([], -1000000, dtype=tl.int32)
        x_abs_max = tl.full([], -1.0, dtype=tl.float64)
        dom_idx = tl.zeros([], dtype=tl.int64)
        gw_nan_cnt = tl.zeros([], dtype=tl.int32)
        gw_inf_cnt = tl.zeros([], dtype=tl.int32)
        dot_h = tl.zeros([], dtype=tl.float64)
        dot_l = tl.zeros([], dtype=tl.float64)
        sum_abs_dot = tl.zeros([], dtype=tl.float64)

        for d0 in range(0, d_i64, TILE_D):
            offs = d0 + lane
            mask = offs < d_i64
            xv = tl.load(x_ptr + row_base + offs, mask=mask, other=0.0).to(tl.float64)
            wv = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float64)
            gv = tl.load(dy_ptr + row_base + offs, mask=mask, other=0.0).to(tl.float64)

            g_nan = gv != gv
            w_nan = wv != wv
            g_inf = tl.abs(gv) == pos_inf
            w_inf = tl.abs(wv) == pos_inf
            g_fin_m = (~g_nan) & (~g_inf)
            w_fin_m = (~w_nan) & (~w_inf)

            gw_nan = mask & (g_nan | w_nan | (g_inf & (wv == 0.0)) | (w_inf & (gv == 0.0)))
            gw_inf = mask & (
                (g_inf & w_fin_m & (wv != 0.0)) | (w_inf & g_fin_m & (gv != 0.0)) | (g_inf & w_inf)
            )
            gw_nan_cnt = gw_nan_cnt + tl.sum(gw_nan.to(tl.int32), axis=0)
            gw_inf_cnt = gw_inf_cnt + tl.sum(gw_inf.to(tl.int32), axis=0)

            gf = tl.where(mask & g_fin_m, gv, 0.0)
            wf = tl.where(mask & w_fin_m, wv, 0.0)
            xf = tl.where(mask & (~row_x_nonfin), xv, 0.0)

            eg_t = tl.max(_f64_exp_i32(gf), axis=0)
            e_g_max = tl.maximum(e_g_max, eg_t)

            ax = tl.where(mask, tl.abs(xf), -1.0)
            t_max = tl.max(ax, axis=0)
            if t_max > x_abs_max:
                x_abs_max = t_max
                cand_idx = tl.where(mask & (ax == t_max), offs, d_i64)
                dom_idx = tl.min(cand_idx, axis=0)

            prod = (gf * wf) * xf
            sum_abs_dot = sum_abs_dot + tl.sum(tl.abs(prod), axis=0)
            dot_h, dot_l = _dd_add_f64(dot_h, dot_l, tl.sum(prod, axis=0), 0.0)

        row_gw_nan = gw_nan_cnt > 0
        row_gw_inf = gw_inf_cnt > 0
        row_force_nan = row_x_nonfin | row_gw_nan
        need_g_shift = (e_g_max > 300) | ((e_g_max > -500000) & (e_g_max < -300))
        g_shift = tl.where(
            e_g_max > 300,
            e_g_max - 200,
            tl.where((e_g_max > -500000) & (e_g_max < -300), e_g_max + 200, 0),
        )

        # Rare rescaled dot pass ONLY if |g| > 2^300 or < 2^-300
        ran_exact_dot = tl.zeros([], dtype=tl.int32)
        if need_g_shift & (~row_force_nan) & has_denom & has_x & (d_i64 > 1):
            ran_exact_dot = tl.full([], 1, dtype=tl.int32)
            dot_h = tl.zeros([], dtype=tl.float64)
            dot_l = tl.zeros([], dtype=tl.float64)
            sum_abs_dot = tl.zeros([], dtype=tl.float64)
            for d0 in range(0, d_i64, TILE_D):
                offs = d0 + lane
                mask = offs < d_i64
                xv = tl.load(x_ptr + row_base + offs, mask=mask, other=0.0).to(tl.float64)
                wv = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float64)
                gv = tl.load(dy_ptr + row_base + offs, mask=mask, other=0.0).to(tl.float64)
                gf_ok = mask & (gv == gv) & (tl.abs(gv) != pos_inf)
                wf_ok = mask & (wv == wv) & (tl.abs(wv) != pos_inf)
                gs = _scale_pow2_f64(tl.where(gf_ok, gv, 0.0), -g_shift)
                wf = tl.where(wf_ok, wv, 0.0)
                xf = tl.where(mask, xv, 0.0)
                uh = gs * wf
                ul = libdevice.fma(gs, wf, -uh)
                ph, pl = _dd_mul_f64(uh, ul, xf, tl.zeros([TILE_D], dtype=tl.float64))
                sum_abs_dot = sum_abs_dot + tl.sum(tl.abs(ph), axis=0)
                th, tl_v = tl.reduce((ph, pl), axis=0, combine_fn=_dd_reduce_combine_f64)
                dot_h, dot_l = _dd_add_f64(dot_h, dot_l, th, tl_v)

        # Rare cancellation guard: exact 16 descending 36-bit exponent bands + post-16 residual fold
        if (~row_force_nan) & has_denom & has_x & (d_i64 > 1):
            if (sum_abs_dot > 0.0) & (
                (tl.abs(dot_h) < sum_abs_dot * p_neg15)
                | (dot_h != dot_h)
                | (tl.abs(dot_h) == pos_inf)
            ):
                ran_exact_dot = tl.full([], 1, dtype=tl.int32)
                b_dot_h = tl.zeros([], dtype=tl.float64)
                b_dot_l = tl.zeros([], dtype=tl.float64)
                upper_e = tl.full([], 1000000, dtype=tl.int32)
                for _band in range(17):
                    e_top = tl.full([], -1000000, dtype=tl.int32)
                    for d0 in range(0, d_i64, TILE_D):
                        offs = d0 + lane
                        mask = offs < d_i64
                        xv = tl.load(x_ptr + row_base + offs, mask=mask, other=0.0).to(tl.float64)
                        wv = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float64)
                        gv = tl.load(dy_ptr + row_base + offs, mask=mask, other=0.0).to(tl.float64)
                        gf_ok = mask & (gv == gv) & (tl.abs(gv) != pos_inf)
                        wf_ok = mask & (wv == wv) & (tl.abs(wv) != pos_inf)
                        gs = _scale_pow2_f64(tl.where(gf_ok, gv, 0.0), -g_shift)
                        wf = tl.where(wf_ok, wv, 0.0)
                        xf = tl.where(mask, xv, 0.0)
                        uh = gs * wf
                        ul = libdevice.fma(gs, wf, -uh)
                        ph, pl = _dd_mul_f64(uh, ul, xf, tl.zeros([TILE_D], dtype=tl.float64))
                        eh = _f64_exp_i32(ph)
                        el = _f64_exp_i32(pl)
                        eh_rem = tl.where(eh < upper_e, eh, -1000000)
                        el_rem = tl.where(el < upper_e, el, -1000000)
                        e_top = tl.maximum(e_top, tl.max(tl.maximum(eh_rem, el_rem), axis=0))
                    acc_e = _f64_exp_i32(b_dot_h)
                    band_active = (e_top > -500000) & ((b_dot_h == 0.0) | (e_top >= acc_e - 160))
                    if band_active:
                        lo_e = tl.where(_band < 16, e_top - 36, -1000000)
                        bh_sum = tl.zeros([], dtype=tl.float64)
                        bl_sum = tl.zeros([], dtype=tl.float64)
                        for d0 in range(0, d_i64, TILE_D):
                            offs = d0 + lane
                            mask = offs < d_i64
                            xv = tl.load(x_ptr + row_base + offs, mask=mask, other=0.0).to(
                                tl.float64
                            )
                            wv = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float64)
                            gv = tl.load(dy_ptr + row_base + offs, mask=mask, other=0.0).to(
                                tl.float64
                            )
                            gf_ok = mask & (gv == gv) & (tl.abs(gv) != pos_inf)
                            wf_ok = mask & (wv == wv) & (tl.abs(wv) != pos_inf)
                            gs = _scale_pow2_f64(tl.where(gf_ok, gv, 0.0), -g_shift)
                            wf = tl.where(wf_ok, wv, 0.0)
                            xf = tl.where(mask, xv, 0.0)
                            uh = gs * wf
                            ul = libdevice.fma(gs, wf, -uh)
                            ph, pl = _dd_mul_f64(uh, ul, xf, tl.zeros([TILE_D], dtype=tl.float64))
                            eh = _f64_exp_i32(ph)
                            el = _f64_exp_i32(pl)
                            vh = tl.where((eh < upper_e) & (eh >= lo_e), ph, 0.0)
                            vl = tl.where((el < upper_e) & (el >= lo_e), pl, 0.0)
                            t1h, t1l = tl.reduce(
                                (vh, tl.zeros([TILE_D], dtype=tl.float64)),
                                axis=0,
                                combine_fn=_dd_reduce_combine_f64,
                            )
                            t2h, t2l = tl.reduce(
                                (vl, tl.zeros([TILE_D], dtype=tl.float64)),
                                axis=0,
                                combine_fn=_dd_reduce_combine_f64,
                            )
                            bh_sum, bl_sum = _dd_add_f64(bh_sum, bl_sum, t1h, t1l)
                            bh_sum, bl_sum = _dd_add_f64(bh_sum, bl_sum, t2h, t2l)
                        b_dot_h, b_dot_l = _dd_add_f64(b_dot_h, b_dot_l, bh_sum, bl_sum)
                        upper_e = lo_e
                    else:
                        upper_e = -1000000
                dot_h = b_dot_h
                dot_l = b_dot_l

        d_f64 = d_i64.to(tl.float64)
        msq_h, msq_l = _dd_div_f64(nsq_h, nsq_l, d_f64, 0.0)
        rsq_h, rsq_l = _dd_add_f64(msq_h, msq_l, eps_f64, 0.0)
        eps_dominates = (eps_f64 > 0.0) & ((~has_x) | (eps_f64 >= msq_h))

        # Overflow- & underflow-safe exponent-normalized scalar coeff = (dot / rsq / D) * inv_r
        e_rsq = tl.where(has_denom, _f64_exp_i32(rsq_h), 0)
        rsq_s_h = tl.where(has_denom, _scale_pow2_f64(rsq_h, -e_rsq), 1.0)
        rsq_s_l = tl.where(has_denom, _scale_pow2_f64(rsq_l, -e_rsq), 0.0)
        ce0_h, ce0_l = _dd_div_f64(dot_h, dot_l, rsq_s_h, rsq_s_l)
        ce1_h, ce1_l = _dd_div_f64(ce0_h, ce0_l, d_f64, 0.0)
        ce_h = _scale_pow2_f64(ce1_h, -e_rsq)
        ce_l = _scale_pow2_f64(ce1_l, -e_rsq)
        coeff_h, _coeff_l = _dd_mul_f64(ce_h, ce_l, inv_r_h, inv_r_l)

        e_eps = tl.where(eps_f64 > 0.0, _f64_exp_i32(eps_f64), 0)
        eps_s = _scale_pow2_f64(eps_f64, -e_eps)
        ef_s_h, ef_s_l = _dd_div_f64(eps_s, 0.0, rsq_s_h, rsq_s_l)
        d1_scale_h, _d1_scale_l = _dd_mul_f64(inv_r_h, inv_r_l, ef_s_h, ef_s_l)
        d1_shift = tl.where(has_x & (eps_f64 > 0.0), g_shift + e_eps - e_rsq, g_shift)

        # Dynamic combined bit-loss guard:
        # - DX_FP64=False (FP32 out): Pass-1 + Pass-2 <= 27 bits (>= 26 bits kept, <= 1 FP32 ULP!)
        # - DX_FP64=True  (FP64 out): Pass-1 + Pass-2 <= 6 bits (>= 47 bits kept; Pass-3 -> ~1e-16!)
        dot_loss = tl.where(
            (ran_exact_dot != 0) | (sum_abs_dot <= 0.0) | (dot_h == 0.0),
            0,
            tl.maximum(_f64_exp_i32(sum_abs_dot) - _f64_exp_i32(dot_h), 0),
        )
        if DX_FP64:
            p2_bits = tl.maximum(6 - dot_loss, 0)
        else:
            p2_bits = tl.maximum(27 - dot_loss, 10)
        p2_thresh = _pow2_f64(-p2_bits)

        # Pass 2: Fast 4-op FP64 VJP write (0 per-element divisions!) + combined-loss detector
        any_cancel = tl.zeros([], dtype=tl.int32)
        for d0 in range(0, d_i64, TILE_D):
            offs = d0 + lane
            mask = offs < d_i64
            xv = tl.load(x_ptr + row_base + offs, mask=mask, other=0.0).to(tl.float64)
            wv = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float64)
            gv = tl.load(dy_ptr + row_base + offs, mask=mask, other=0.0).to(tl.float64)

            g_nan = gv != gv
            w_nan = wv != wv
            g_inf = tl.abs(gv) == pos_inf
            w_inf = tl.abs(wv) == pos_inf
            g_fin_m = (~g_nan) & (~g_inf)
            w_fin_m = (~w_nan) & (~w_inf)
            gw_inf = (
                (g_inf & w_fin_m & (wv != 0.0)) | (w_inf & g_fin_m & (gv != 0.0)) | (g_inf & w_inf)
            )
            gs = _scale_pow2_f64(tl.where(mask & g_fin_m, gv, 0.0), -g_shift)
            wf = tl.where(mask & w_fin_m, wv, 0.0)
            xf = tl.where(mask & (~row_x_nonfin), xv, 0.0)
            u_val = gs * wf

            if d_i64 == 1:
                if eps_f64 > 0.0:
                    gx_s = tl.where(has_x, u_val * d1_scale_h, u_val * inv_r_h)
                else:
                    gx_s = tl.zeros([TILE_D], dtype=tl.float64)
                out_shift = d1_shift
            else:
                t1 = u_val * inv_r_h
                t2 = xf * coeff_h
                gx_s = t1 - t2
                both_nz = mask & (t1 != 0.0) & (t2 != 0.0)
                c_trig = both_nz & (tl.abs(gx_s) < tl.maximum(tl.abs(t1), tl.abs(t2)) * p2_thresh)
                any_cancel = any_cancel + tl.sum(c_trig.to(tl.int32), axis=0)
                out_shift = g_shift

            gx_val = tl.where(has_denom, _scale_pow2_f64(gx_s, out_shift), 0.0)
            inf_sgn = _copysign_f64(tl.full([TILE_D], pos_inf, dtype=tl.float64), gv) * (
                _copysign_f64(tl.full([TILE_D], 1.0, dtype=tl.float64), wv)
            )
            zero_x_inf = (~row_x_nonfin) & (~row_gw_nan) & (~has_x) & has_denom & gw_inf
            gx_val = tl.where(zero_x_inf, inf_sgn, gx_val)
            if (d_i64 == 1) & (eps_f64 > 0.0):
                d1_inf = (~row_x_nonfin) & (~row_gw_nan) & has_x & gw_inf
                gx_val = tl.where(d1_inf, inf_sgn, gx_val)
            else:
                coupled_inf = (~row_x_nonfin) & (~row_gw_nan) & row_gw_inf & (has_x | (~has_denom))
                gx_val = tl.where(coupled_inf, nan_f64, gx_val)
            gx_val = tl.where(row_force_nan, nan_f64, gx_val)

            if DX_FP64:
                tl.store(dx_ptr + row_base + offs, gx_val, mask=mask)
            else:
                tl.store(dx_ptr + row_base + offs, gx_val.to(tl.float32), mask=mask)

        # Pass 3 (RARE cancellation/collinear fallback ONLY): exact 106-bit Direct + Lagrange
        need_pass3 = (any_cancel > 0) | (dot_loss > 4) if DX_FP64 else (any_cancel > 0)
        if need_pass3 & (~row_force_nan) & has_denom & has_x & (d_i64 > 1):
            if ran_exact_dot == 0:
                dot_h = tl.zeros([], dtype=tl.float64)
                dot_l = tl.zeros([], dtype=tl.float64)
                for d0 in range(0, d_i64, TILE_D):
                    offs = d0 + lane
                    mask = offs < d_i64
                    xv = tl.load(x_ptr + row_base + offs, mask=mask, other=0.0).to(tl.float64)
                    wv = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float64)
                    gv = tl.load(dy_ptr + row_base + offs, mask=mask, other=0.0).to(tl.float64)
                    gf_ok = mask & (gv == gv) & (tl.abs(gv) != pos_inf)
                    wf_ok = mask & (wv == wv) & (tl.abs(wv) != pos_inf)
                    gs = _scale_pow2_f64(tl.where(gf_ok, gv, 0.0), -g_shift)
                    wf = tl.where(wf_ok, wv, 0.0)
                    xf = tl.where(mask, xv, 0.0)
                    uh = gs * wf
                    ul = libdevice.fma(gs, wf, -uh)
                    ph, pl = _dd_mul_f64(uh, ul, xf, tl.zeros([TILE_D], dtype=tl.float64))
                    th, tl_v = tl.reduce((ph, pl), axis=0, combine_fn=_dd_reduce_combine_f64)
                    dot_h, dot_l = _dd_add_f64(dot_h, dot_l, th, tl_v)
                ce0_h, ce0_l = _dd_div_f64(dot_h, dot_l, rsq_s_h, rsq_s_l)
                ce1_h, ce1_l = _dd_div_f64(ce0_h, ce0_l, d_f64, 0.0)
                ce_h = _scale_pow2_f64(ce1_h, -e_rsq)
                ce_l = _scale_pow2_f64(ce1_l, -e_rsq)

            xk = tl.load(x_ptr + row_base + dom_idx).to(tl.float64)
            wk_raw = tl.load(w_ptr + dom_idx).to(tl.float64)
            gk_raw = tl.load(dy_ptr + row_base + dom_idx).to(tl.float64)
            gk_ok = (gk_raw == gk_raw) & (tl.abs(gk_raw) != pos_inf)
            wk_ok = (wk_raw == wk_raw) & (tl.abs(wk_raw) != pos_inf)
            gks = _scale_pow2_f64(tl.where(gk_ok, gk_raw, 0.0), -g_shift)
            wkf = tl.where(wk_ok, wk_raw, 0.0)
            uk_h = gks * wkf
            uk_l = libdevice.fma(gks, wkf, -uk_h)

            xd_h = tl.zeros([], dtype=tl.float64)
            xd_l = tl.zeros([], dtype=tl.float64)
            sum_abs_xd = tl.zeros([], dtype=tl.float64)
            if ~eps_dominates:
                for d0 in range(0, d_i64, TILE_D):
                    offs = d0 + lane
                    mask = offs < d_i64
                    is_dom = offs == dom_idx
                    xv = tl.load(x_ptr + row_base + offs, mask=mask, other=0.0).to(tl.float64)
                    wv = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float64)
                    gv = tl.load(dy_ptr + row_base + offs, mask=mask, other=0.0).to(tl.float64)
                    gf_ok = mask & (gv == gv) & (tl.abs(gv) != pos_inf)
                    wf_ok = mask & (wv == wv) & (tl.abs(wv) != pos_inf)
                    gs = _scale_pow2_f64(tl.where(gf_ok, gv, 0.0), -g_shift)
                    wf = tl.where(wf_ok, wv, 0.0)
                    xf = tl.where(mask, xv, 0.0)
                    uh = gs * wf
                    ul = libdevice.fma(gs, wf, -uh)
                    p1h, p1l = _dd_mul_f64(uh, ul, xk, 0.0)
                    p2h, p2l = _dd_mul_f64(uk_h, uk_l, xf, tl.zeros([TILE_D], dtype=tl.float64))
                    djh, djl = _dd_add_f64(p1h, p1l, -p2h, -p2l)
                    djh = tl.where(mask & (~is_dom), djh, 0.0)
                    djl = tl.where(mask & (~is_dom), djl, 0.0)
                    qjh, qjl = _dd_mul_f64(-xf, tl.zeros([TILE_D], dtype=tl.float64), djh, djl)
                    sum_abs_xd = sum_abs_xd + tl.sum(tl.abs(qjh), axis=0)
                    th, tl_v = tl.reduce((qjh, qjl), axis=0, combine_fn=_dd_reduce_combine_f64)
                    xd_h, xd_l = _dd_add_f64(xd_h, xd_l, th, tl_v)

                if (sum_abs_xd > 0.0) & (tl.abs(xd_h) < sum_abs_xd * p_neg15):
                    b_xd_h = tl.zeros([], dtype=tl.float64)
                    b_xd_l = tl.zeros([], dtype=tl.float64)
                    upper_e = tl.full([], 1000000, dtype=tl.int32)
                    for _band in range(17):
                        e_top = tl.full([], -1000000, dtype=tl.int32)
                        for d0 in range(0, d_i64, TILE_D):
                            offs = d0 + lane
                            mask = offs < d_i64
                            is_dom = offs == dom_idx
                            xv = tl.load(x_ptr + row_base + offs, mask=mask, other=0.0).to(
                                tl.float64
                            )
                            wv = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float64)
                            gv = tl.load(dy_ptr + row_base + offs, mask=mask, other=0.0).to(
                                tl.float64
                            )
                            gf_ok = mask & (gv == gv) & (tl.abs(gv) != pos_inf)
                            wf_ok = mask & (wv == wv) & (tl.abs(wv) != pos_inf)
                            gs = _scale_pow2_f64(tl.where(gf_ok, gv, 0.0), -g_shift)
                            wf = tl.where(wf_ok, wv, 0.0)
                            xf = tl.where(mask, xv, 0.0)
                            uh = gs * wf
                            ul = libdevice.fma(gs, wf, -uh)
                            p1h, p1l = _dd_mul_f64(uh, ul, xk, 0.0)
                            p2h, p2l = _dd_mul_f64(
                                uk_h, uk_l, xf, tl.zeros([TILE_D], dtype=tl.float64)
                            )
                            djh, djl = _dd_add_f64(p1h, p1l, -p2h, -p2l)
                            djh = tl.where(mask & (~is_dom), djh, 0.0)
                            djl = tl.where(mask & (~is_dom), djl, 0.0)
                            qjh, qjl = _dd_mul_f64(
                                -xf, tl.zeros([TILE_D], dtype=tl.float64), djh, djl
                            )
                            eh = _f64_exp_i32(qjh)
                            el = _f64_exp_i32(qjl)
                            eh_rem = tl.where(eh < upper_e, eh, -1000000)
                            el_rem = tl.where(el < upper_e, el, -1000000)
                            e_top = tl.maximum(e_top, tl.max(tl.maximum(eh_rem, el_rem), axis=0))
                        acc_e = _f64_exp_i32(b_xd_h)
                        band_active = (e_top > -500000) & ((b_xd_h == 0.0) | (e_top >= acc_e - 160))
                        if band_active:
                            lo_e = tl.where(_band < 16, e_top - 36, -1000000)
                            bh_s = tl.zeros([], dtype=tl.float64)
                            bl_s = tl.zeros([], dtype=tl.float64)
                            for d0 in range(0, d_i64, TILE_D):
                                offs = d0 + lane
                                mask = offs < d_i64
                                is_dom = offs == dom_idx
                                xv = tl.load(x_ptr + row_base + offs, mask=mask, other=0.0).to(
                                    tl.float64
                                )
                                wv = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float64)
                                gv = tl.load(dy_ptr + row_base + offs, mask=mask, other=0.0).to(
                                    tl.float64
                                )
                                gf_ok = mask & (gv == gv) & (tl.abs(gv) != pos_inf)
                                wf_ok = mask & (wv == wv) & (tl.abs(wv) != pos_inf)
                                gs = _scale_pow2_f64(tl.where(gf_ok, gv, 0.0), -g_shift)
                                wf = tl.where(wf_ok, wv, 0.0)
                                xf = tl.where(mask, xv, 0.0)
                                uh = gs * wf
                                ul = libdevice.fma(gs, wf, -uh)
                                p1h, p1l = _dd_mul_f64(uh, ul, xk, 0.0)
                                p2h, p2l = _dd_mul_f64(
                                    uk_h, uk_l, xf, tl.zeros([TILE_D], dtype=tl.float64)
                                )
                                djh, djl = _dd_add_f64(p1h, p1l, -p2h, -p2l)
                                djh = tl.where(mask & (~is_dom), djh, 0.0)
                                djl = tl.where(mask & (~is_dom), djl, 0.0)
                                qjh, qjl = _dd_mul_f64(
                                    -xf, tl.zeros([TILE_D], dtype=tl.float64), djh, djl
                                )
                                eh = _f64_exp_i32(qjh)
                                el = _f64_exp_i32(qjl)
                                vh = tl.where((eh < upper_e) & (eh >= lo_e), qjh, 0.0)
                                vl = tl.where((el < upper_e) & (el >= lo_e), qjl, 0.0)
                                t1h, t1l = tl.reduce(
                                    (vh, tl.zeros([TILE_D], dtype=tl.float64)),
                                    axis=0,
                                    combine_fn=_dd_reduce_combine_f64,
                                )
                                t2h, t2l = tl.reduce(
                                    (vl, tl.zeros([TILE_D], dtype=tl.float64)),
                                    axis=0,
                                    combine_fn=_dd_reduce_combine_f64,
                                )
                                bh_s, bl_s = _dd_add_f64(bh_s, bl_s, t1h, t1l)
                                bh_s, bl_s = _dd_add_f64(bh_s, bl_s, t2h, t2l)
                            b_xd_h, b_xd_l = _dd_add_f64(b_xd_h, b_xd_l, bh_s, bl_s)
                            upper_e = lo_e
                        else:
                            upper_e = -1000000
                    xd_h = b_xd_h
                    xd_l = b_xd_l

            upk_h, upk_l = _dd_div_f64(xd_h, xd_l, nsq_h, nsq_l)
            e_upk = _f64_exp_i32(upk_h)
            e_dot = _f64_exp_i32(dot_h)
            e_nsq = _f64_exp_i32(nsq_h)

            for d0 in range(0, d_i64, TILE_D):
                offs = d0 + lane
                mask = offs < d_i64
                is_dom = offs == dom_idx
                xv = tl.load(x_ptr + row_base + offs, mask=mask, other=0.0).to(tl.float64)
                wv = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float64)
                gv = tl.load(dy_ptr + row_base + offs, mask=mask, other=0.0).to(tl.float64)
                gf_ok = mask & (gv == gv) & (tl.abs(gv) != pos_inf)
                wf_ok = mask & (wv == wv) & (tl.abs(wv) != pos_inf)
                gs = _scale_pow2_f64(tl.where(gf_ok, gv, 0.0), -g_shift)
                wf = tl.where(wf_ok, wv, 0.0)
                xf = tl.where(mask, xv, 0.0)
                uh = gs * wf
                ul = libdevice.fma(gs, wf, -uh)

                if eps_dominates:
                    sub_h, sub_l = _dd_mul_f64(ce_h, ce_l, xf, tl.zeros([TILE_D], dtype=tl.float64))
                    ed_num_h, ed_num_l = _dd_add_f64(uh, ul, -sub_h, -sub_l)
                    gxh, gxl = _dd_mul_f64(ed_num_h, ed_num_l, inv_r_h, inv_r_l)
                    gx_val = _scale_pow2_f64(gxh + gxl, g_shift)
                else:
                    t1h, t1l = _dd_mul_f64(uh, ul, nsq_h, nsq_l)
                    t2h, t2l = _dd_mul_f64(xf, tl.zeros([TILE_D], dtype=tl.float64), dot_h, dot_l)
                    num_h, num_l = _dd_add_f64(t1h, t1l, -t2h, -t2l)
                    e_t1 = _f64_exp_i32(t1h)
                    e_t2 = _f64_exp_i32(t2h)
                    e_nr = _f64_exp_i32(num_h)
                    loss40 = (
                        (t1h != 0.0)
                        & (t2h != 0.0)
                        & ((num_h == 0.0) | (tl.maximum(e_t1, e_t2) - e_nr > 40))
                    )
                    e_xd = tl.where(
                        (xf != 0.0) & (dot_h != 0.0), _f64_exp_i32(xf) + e_dot - e_nsq, -1000000
                    )
                    e_scale_dir = tl.maximum(_f64_exp_i32(uh), e_xd)

                    up_dir_h, up_dir_l = _dd_div_f64(num_h, num_l, nsq_h, nsq_l)
                    p1h, p1l = _dd_mul_f64(uh, ul, xk, 0.0)
                    p2h, p2l = _dd_mul_f64(uk_h, uk_l, xf, tl.zeros([TILE_D], dtype=tl.float64))
                    djh, djl = _dd_add_f64(p1h, p1l, -p2h, -p2l)
                    djh = tl.where(~is_dom, djh, 0.0)
                    djl = tl.where(~is_dom, djl, 0.0)
                    dxk_h, dxk_l = _dd_div_f64(djh, djl, xk, 0.0)
                    xxk_h, xxk_l = _dd_div_f64(xf, tl.zeros([TILE_D], dtype=tl.float64), xk, 0.0)
                    spk_h, spk_l = _dd_mul_f64(xxk_h, xxk_l, upk_h, upk_l)
                    upl_nd_h, upl_nd_l = _dd_add_f64(dxk_h, dxk_l, spk_h, spk_l)
                    upl_h = tl.where(is_dom, upk_h, upl_nd_h)
                    upl_l = tl.where(is_dom, upk_l, upl_nd_l)

                    e_scale_lag = tl.where(
                        is_dom, e_upk, tl.maximum(_f64_exp_i32(dxk_h), _f64_exp_i32(spk_h))
                    )
                    use_lag = loss40 & (is_dom | (e_scale_lag < e_scale_dir))
                    up_h = tl.where(use_lag, upl_h, up_dir_h)
                    up_l = tl.where(use_lag, upl_l, up_dir_l)
                    up_h = tl.where(xf != 0.0, up_h, uh)
                    up_l = tl.where(xf != 0.0, up_l, ul)

                    p_h, p_l = _dd_mul_f64(up_h, up_l, inv_r_h, inv_r_l)
                    p_out_h = _scale_pow2_f64(p_h, g_shift)
                    p_out_l = _scale_pow2_f64(p_l, g_shift)
                    if eps_f64 > 0.0:
                        dn_h, dn_l = _dd_div_f64(dot_h, dot_l, nsq_h, nsq_l)
                        rn_h, rn_l = _dd_mul_f64(ef_s_h, ef_s_l, dn_h, dn_l)
                        xn_h, xn_l = _dd_mul_f64(
                            xf, tl.zeros([TILE_D], dtype=tl.float64), inv_r_h, inv_r_l
                        )
                        rd_h, rd_l = _dd_mul_f64(rn_h, rn_l, xn_h, xn_l)
                        rd_shift = g_shift + e_eps - e_rsq
                        rd_out_h = _scale_pow2_f64(rd_h, rd_shift)
                        rd_out_l = _scale_pow2_f64(rd_l, rd_shift)
                        tot_h, tot_l = _dd_add_f64(p_out_h, p_out_l, rd_out_h, rd_out_l)
                        gx_val = tot_h + tot_l
                    else:
                        gx_val = p_out_h + p_out_l

                gx_val = tl.where(row_gw_inf, nan_f64, gx_val)
                if DX_FP64:
                    tl.store(dx_ptr + row_base + offs, gx_val, mask=mask)
                else:
                    tl.store(dx_ptr + row_base + offs, gx_val.to(tl.float32), mask=mask)

    @triton.jit
    def _rmsnorm_efdd_bwd_dw_kernel(
        x_ptr,
        dy_ptr,
        r_hi_ptr,
        r_lo_ptr,
        flags_ptr,
        dw_ptr,
        M,
        D,
        DW_FP64: tl.constexpr,
        TILE_M: tl.constexpr,
        TILE_D: tl.constexpr,
    ) -> None:
        """2D-tiled coalesced zero-atomic compensated `dw` column reduction (STACK=0 B)."""
        pid = tl.program_id(0).to(tl.int64)
        d_i64 = tl.zeros([], dtype=tl.int64) + D
        m_i64 = tl.zeros([], dtype=tl.int64) + M
        offs_d = pid * TILE_D + tl.arange(0, TILE_D).to(tl.int64)
        mask_d = offs_d < d_i64
        lane_m = tl.arange(0, TILE_M).to(tl.int64)

        pos_inf = tl.full([], _W3_F64_BITS_POS_INF, dtype=tl.int64).to(tl.float64, bitcast=True)
        nan_f64 = tl.full([], _W3_F64_BITS_NAN, dtype=tl.int64).to(tl.float64, bitcast=True)
        p_dw_bits = _W3_F64_BITS_POW2_NEG18 if DW_FP64 else _W3_F64_BITS_POW2_NEG24
        p_dw = tl.full([], p_dw_bits, dtype=tl.int64).to(tl.float64, bitcast=True)

        acc_h = tl.zeros([TILE_D], dtype=tl.float64)
        acc_l = tl.zeros([TILE_D], dtype=tl.float64)
        sum_abs = tl.zeros([TILE_D], dtype=tl.float64)
        e_g_max = tl.full([TILE_D], -1000000, dtype=tl.int32)
        nf_sum = tl.zeros([TILE_D], dtype=tl.float64)
        has_nf = tl.zeros([TILE_D], dtype=tl.int32)

        for m0 in range(0, m_i64, TILE_M):
            offs_m = m0 + lane_m
            mask_m = offs_m < m_i64
            inv_r_h = tl.load(r_hi_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float64)[:, None]
            inv_r_l = tl.load(r_lo_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float64)[:, None]
            flags = tl.load(flags_ptr + offs_m, mask=mask_m, other=0).to(tl.int32)[:, None]
            has_denom = (flags & 2) != 0
            row_x_nan = (flags & 4) != 0
            row_x_inf = (flags & 8) != 0
            row_x_nonfin = row_x_nan | row_x_inf

            mask_2d = mask_m[:, None] & mask_d[None, :]
            idx_2d = offs_m[:, None] * d_i64 + offs_d[None, :]
            xv = tl.load(x_ptr + idx_2d, mask=mask_2d, other=0.0).to(tl.float64)
            gv = tl.load(dy_ptr + idx_2d, mask=mask_2d, other=0.0).to(tl.float64)
            g_nonfin = (gv != gv) | (tl.abs(gv) == pos_inf)
            fin_entry = mask_2d & has_denom & (~row_x_nonfin) & (~g_nonfin)

            xf = tl.where(fin_entry, xv, 0.0)
            gf = tl.where(fin_entry, gv, 0.0)
            e_g_max = tl.maximum(e_g_max, tl.max(_f64_exp_i32(gf), axis=0))
            norm_2d = libdevice.fma(xf, inv_r_h, xf * inv_r_l)
            term_2d = gf * norm_2d
            sum_abs = sum_abs + tl.sum(tl.abs(term_2d), axis=0)
            tile_sum = tl.sum(term_2d, axis=0)
            acc_h, acc_l = _dd_add_f64(acc_h, acc_l, tile_sum, tl.zeros([TILE_D], dtype=tl.float64))

            nf_entry = mask_2d & (g_nonfin | row_x_inf | row_x_nan)
            if tl.sum(nf_entry.to(tl.int32)) > 0:
                norm_nf = tl.where(has_denom, xv * inv_r_h, 0.0)
                is_x_inf = tl.abs(xv) == pos_inf
                inf_norm = tl.where(
                    is_x_inf,
                    nan_f64,
                    _copysign_f64(tl.zeros([TILE_M, TILE_D], dtype=tl.float64), xv),
                )
                nf_c = tl.where((~row_x_nonfin) & g_nonfin, gv * norm_nf, 0.0)
                nf_c = tl.where(row_x_inf, gv * inf_norm, nf_c)
                nf_c = tl.where(row_x_nan, nan_f64, nf_c)
                nf_c = tl.where(nf_entry, nf_c, 0.0)
                nf_sum = nf_sum + tl.sum(nf_c, axis=0)
                has_nf = has_nf | (tl.sum(nf_entry.to(tl.int32), axis=0) > 0).to(tl.int32)

        # Rare batch cancellation / extreme-g guard: g_shift + 16 descending 36-bit bands + fold
        need_g_shift = mask_d & ((e_g_max > 300) | ((e_g_max > -500000) & (e_g_max < -300)))
        g_shift = tl.where(
            e_g_max > 300,
            e_g_max - 200,
            tl.where((e_g_max > -500000) & (e_g_max < -300), e_g_max + 200, 0),
        )
        need_band = mask_d & (
            need_g_shift
            | ((sum_abs > 0.0) & (tl.abs(acc_h) < sum_abs * p_dw))
            | (acc_h != acc_h)
            | (tl.abs(acc_h) == pos_inf)
        )
        if tl.sum(need_band.to(tl.int32), axis=0) > 0:
            b_acc_h = tl.zeros([TILE_D], dtype=tl.float64)
            b_acc_l = tl.zeros([TILE_D], dtype=tl.float64)
            upper_e = tl.full([TILE_D], 1000000, dtype=tl.int32)
            for _band in range(17):
                if tl.sum((need_band & (upper_e > -500000)).to(tl.int32), axis=0) > 0:
                    e_top = tl.full([TILE_D], -1000000, dtype=tl.int32)
                    for row in range(0, m_i64):
                        inv_r_h = tl.load(r_hi_ptr + row).to(tl.float64)
                        inv_r_l = tl.load(r_lo_ptr + row).to(tl.float64)
                        flags = tl.load(flags_ptr + row).to(tl.int32)
                        has_denom = (flags & 2) != 0
                        row_x_nonfin = (flags & 12) != 0
                        idx = row * d_i64 + offs_d
                        xv = tl.load(x_ptr + idx, mask=mask_d, other=0.0).to(tl.float64)
                        gv = tl.load(dy_ptr + idx, mask=mask_d, other=0.0).to(tl.float64)
                        g_nonfin = (gv != gv) | (tl.abs(gv) == pos_inf)
                        use_fin = need_band & has_denom & (~row_x_nonfin) & (~g_nonfin)
                        gs = _scale_pow2_f64(tl.where(use_fin, gv, 0.0), -g_shift)
                        nh, nl = _dd_mul_f64(
                            tl.where(use_fin, xv, 0.0),
                            tl.zeros([TILE_D], dtype=tl.float64),
                            inv_r_h,
                            inv_r_l,
                        )
                        th, tl_v = _dd_mul_f64(gs, tl.zeros([TILE_D], dtype=tl.float64), nh, nl)
                        eh = _f64_exp_i32(th)
                        el = _f64_exp_i32(tl_v)
                        e_top = tl.maximum(
                            e_top,
                            tl.maximum(
                                tl.where(eh < upper_e, eh, -1000000),
                                tl.where(el < upper_e, el, -1000000),
                            ),
                        )
                    acc_e = _f64_exp_i32(b_acc_h)
                    col_act = (
                        need_band & (e_top > -500000) & ((b_acc_h == 0.0) | (e_top >= acc_e - 160))
                    )
                    if tl.sum(col_act.to(tl.int32), axis=0) > 0:
                        lo_e = tl.where(_band < 16, e_top - 36, -1000000)
                        bh_s = tl.zeros([TILE_D], dtype=tl.float64)
                        bl_s = tl.zeros([TILE_D], dtype=tl.float64)
                        for row in range(0, m_i64):
                            inv_r_h = tl.load(r_hi_ptr + row).to(tl.float64)
                            inv_r_l = tl.load(r_lo_ptr + row).to(tl.float64)
                            flags = tl.load(flags_ptr + row).to(tl.int32)
                            has_denom = (flags & 2) != 0
                            row_x_nonfin = (flags & 12) != 0
                            idx = row * d_i64 + offs_d
                            xv = tl.load(x_ptr + idx, mask=mask_d, other=0.0).to(tl.float64)
                            gv = tl.load(dy_ptr + idx, mask=mask_d, other=0.0).to(tl.float64)
                            g_nonfin = (gv != gv) | (tl.abs(gv) == pos_inf)
                            use_fin = col_act & has_denom & (~row_x_nonfin) & (~g_nonfin)
                            gs = _scale_pow2_f64(tl.where(use_fin, gv, 0.0), -g_shift)
                            nh, nl = _dd_mul_f64(
                                tl.where(use_fin, xv, 0.0),
                                tl.zeros([TILE_D], dtype=tl.float64),
                                inv_r_h,
                                inv_r_l,
                            )
                            th, tl_v = _dd_mul_f64(gs, tl.zeros([TILE_D], dtype=tl.float64), nh, nl)
                            eh = _f64_exp_i32(th)
                            el = _f64_exp_i32(tl_v)
                            vh = tl.where((eh < upper_e) & (eh >= lo_e), th, 0.0)
                            vl = tl.where((el < upper_e) & (el >= lo_e), tl_v, 0.0)
                            z_t = tl.zeros([TILE_D], dtype=tl.float64)
                            bh_s, bl_s = _dd_add_f64(bh_s, bl_s, vh, z_t)
                            bh_s, bl_s = _dd_add_f64(bh_s, bl_s, vl, z_t)
                        b_acc_h, b_acc_l = _dd_add_f64(
                            b_acc_h,
                            b_acc_l,
                            tl.where(col_act, bh_s, 0.0),
                            tl.where(col_act, bl_s, 0.0),
                        )
                        upper_e = tl.where(col_act, lo_e, -1000000)
                    else:
                        upper_e = tl.full([TILE_D], -1000000, dtype=tl.int32)
            acc_h = tl.where(need_band, _scale_pow2_f64(b_acc_h, g_shift), acc_h)
            acc_l = tl.where(need_band, _scale_pow2_f64(b_acc_l, g_shift), acc_l)

        out_w = tl.where(has_nf != 0, (acc_h + acc_l) + nf_sum, acc_h + acc_l)
        if DW_FP64:
            tl.store(dw_ptr + offs_d, out_w, mask=mask_d)
        else:
            tl.store(dw_ptr + offs_d, out_w.to(tl.float32), mask=mask_d)


def _triton_fp64_safe_rmsnorm_fwd_raw(
    x: Tensor,
    weight: Tensor,
    eps_f: float,
    *,
    out_dtype: torch.dtype,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Launch fused Safe-EFDD RMSNorm forward kernel (`1` launch, `0` syncs, arbitrary `D`)."""
    orig_shape = tuple(x.shape)
    d_dim = int(orig_shape[-1])
    x_c = x.contiguous().reshape(-1, d_dim)
    w_c = weight.contiguous()
    m_rows = int(x_c.shape[0])
    dev = x_c.device
    arch = _detect_cuda_arch(dev)
    cfg = select_wave3_arch_config("fp64_safe_rmsnorm", arch, n_rows=m_rows, dim=d_dim)

    out_flat = torch.empty((m_rows, d_dim), device=dev, dtype=out_dtype)
    r_hi = torch.empty((m_rows,), device=dev, dtype=torch.float64)
    r_lo = torch.empty((m_rows,), device=dev, dtype=torch.float64)
    nsq_hi = torch.empty((m_rows,), device=dev, dtype=torch.float64)
    nsq_lo = torch.empty((m_rows,), device=dev, dtype=torch.float64)
    row_flags = torch.empty((m_rows,), device=dev, dtype=torch.int32)

    eps_bits = _f64_to_i64_bits(eps_f)
    _rmsnorm_efdd_fwd_kernel[(m_rows,)](
        x_c,
        w_c,
        out_flat,
        r_hi,
        r_lo,
        nsq_hi,
        nsq_lo,
        row_flags,
        m_rows,
        d_dim,
        eps_bits,
        OUT_FP64=(out_dtype == torch.float64),
        TILE_D=cfg.block_n,
        num_warps=cfg.num_warps,
        num_stages=cfg.num_stages,
        enable_reflect_ftz=False,
    )
    return out_flat.view(orig_shape), x_c, w_c, r_hi, r_lo, nsq_hi, nsq_lo, row_flags


def _triton_fp64_safe_rmsnorm_bwd_raw(
    x_c: Tensor,
    w_c: Tensor,
    grad_out: Tensor,
    r_hi: Tensor,
    r_lo: Tensor,
    nsq_hi: Tensor,
    nsq_lo: Tensor,
    row_flags: Tensor,
    eps_f: float,
    x_shape: tuple[int, ...],
    *,
    need_dx: bool,
    need_dw: bool,
    x_dtype: torch.dtype,
    w_dtype: torch.dtype,
    w_device: torch.device,
) -> tuple[Tensor | None, Tensor | None]:
    """Launch fused Safe-EFDD RMSNorm backward kernels (`<= 2` launches, `0` syncs)."""
    m_rows = int(x_c.shape[0])
    d_dim = int(x_c.shape[1])
    dev = x_c.device
    dy_c = grad_out.to(device=dev).contiguous().reshape(m_rows, d_dim)
    arch = _detect_cuda_arch(dev)
    cfg = select_wave3_arch_config("fp64_safe_rmsnorm", arch, n_rows=m_rows, dim=d_dim)
    eps_bits = _f64_to_i64_bits(eps_f)

    grad_x: Tensor | None = None
    grad_w: Tensor | None = None
    if need_dx:
        dx_flat = torch.empty((m_rows, d_dim), device=dev, dtype=x_dtype)
        _rmsnorm_efdd_bwd_dx_kernel[(m_rows,)](
            x_c,
            w_c,
            dy_c,
            r_hi,
            r_lo,
            nsq_hi,
            nsq_lo,
            row_flags,
            dx_flat,
            m_rows,
            d_dim,
            eps_bits,
            DX_FP64=(x_dtype == torch.float64),
            TILE_D=cfg.block_n,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
            enable_reflect_ftz=False,
        )
        grad_x = dx_flat.view(x_shape)
    if need_dw:
        dw_out = torch.empty((d_dim,), device=dev, dtype=w_dtype)
        grid_dw = (triton.cdiv(d_dim, cfg.block_k),)
        _rmsnorm_efdd_bwd_dw_kernel[grid_dw](
            x_c,
            dy_c,
            r_hi,
            r_lo,
            row_flags,
            dw_out,
            m_rows,
            d_dim,
            DW_FP64=(w_dtype == torch.float64),
            TILE_M=cfg.block_m,
            TILE_D=cfg.block_k,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
            enable_reflect_ftz=False,
        )
        grad_w = dw_out if w_device == dev else dw_out.to(device=w_device)
    return grad_x, grad_w


class _TritonFP64SafeRMSNormFn(torch.autograd.Function):
    """Autograd wrapper for fused Triton 106-bit Safe-EFDD RMSNorm (`EXP-20EP-BUG-02`)."""

    @staticmethod
    def forward(
        ctx: Any,
        x: Tensor,
        weight: Tensor,
        eps_f: float,
        out_dtype: torch.dtype,
    ) -> Tensor:
        out, x_c, w_c, r_hi, r_lo, nsq_hi, nsq_lo, row_flags = _triton_fp64_safe_rmsnorm_fwd_raw(
            x, weight, eps_f, out_dtype=out_dtype
        )
        ctx.save_for_backward(x_c, w_c, r_hi, r_lo, nsq_hi, nsq_lo, row_flags)
        ctx.eps_f = eps_f
        ctx.x_shape = tuple(x.shape)
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        ctx.w_device = weight.device
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, Tensor | None, None, None]:
        assert_wave3_kernel_strict_ieee_fp32(grad_out)
        x_c, w_c, r_hi, r_lo, nsq_hi, nsq_lo, row_flags = ctx.saved_tensors
        grad_x, grad_w = _triton_fp64_safe_rmsnorm_bwd_raw(
            x_c,
            w_c,
            grad_out,
            r_hi,
            r_lo,
            nsq_hi,
            nsq_lo,
            row_flags,
            float(ctx.eps_f),
            ctx.x_shape,
            need_dx=bool(ctx.needs_input_grad[0]),
            need_dw=bool(ctx.needs_input_grad[1]),
            x_dtype=ctx.x_dtype,
            w_dtype=ctx.w_dtype,
            w_device=ctx.w_device,
        )
        return grad_x, grad_w, None, None


def triton_fp64_safe_rmsnorm_fp32(
    x: Tensor,
    weight: Tensor,
    eps: float = 1e-6,
    *,
    out_dtype: torch.dtype | None = None,
    enabled: bool = True,
    backend: BackendMode = "auto",
) -> Tensor:
    """Fused Blackwell/H100 IEEE ``FP32``/``FP64`` Safe-EFDD RMSNorm (arbitrary ``D = 1..8192+``).

    Executes exact 106-bit compensated ``tl.float64`` reduction + cancellation-free analytical
    backward in ``<= 3`` kernel launches (``STACK = 0 B``, ``0`` host syncs, ``CUDAGraph``-safe).
    """
    _require_strict_bool(enabled, "enabled")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise TypeError(f"eps must be a finite real float >= 0.0, got {type(eps).__name__}")
    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f < 0.0:
        raise ValueError(f"eps must be finite >= 0.0, got {eps!r}")

    assert_wave3_kernel_strict_ieee_fp32(x, weight)
    if x.ndim < 1:
        raise ValueError(
            f"triton_fp64_safe_rmsnorm_fp32 requires x.ndim >= 1, got shape {tuple(x.shape)}"
        )
    d_dim = int(x.shape[-1])
    if weight.ndim != 1 or int(weight.shape[0]) != d_dim:
        raise ValueError(f"weight shape {tuple(weight.shape)} must equal ({d_dim},)")
    _assert_same_device([("weight", weight)], x.device)

    eff_out_dtype = x.dtype if out_dtype is None else out_dtype
    if eff_out_dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): out_dtype must be float32 or float64, "
            f"got {eff_out_dtype}"
        )

    resolved = _resolve_wave3_backend(backend, x.device, x.dtype)
    if backend == "auto" and resolved == "triton" and weight.dtype != torch.float32:
        resolved = "cpu"

    if not enabled:
        out_off = x.to(dtype=eff_out_dtype)
        if weight.requires_grad:
            z_w = torch.where(
                torch.zeros_like(weight, dtype=torch.bool), weight, torch.zeros_like(weight)
            ).sum()
            out_off = out_off + z_w.to(dtype=eff_out_dtype)
        return attach_strict_ieee_fp32_backward_guard(out_off)

    if x.numel() == 0 or d_dim == 0:
        out_empty = (x.to(dtype=eff_out_dtype) * 0.0) + (
            weight.to(device=x.device, dtype=eff_out_dtype).sum() * 0.0
        )
        return attach_strict_ieee_fp32_backward_guard(out_empty)

    if resolved == "triton":
        _check_ieee_float_tensor(weight, "weight", fp32_only=True)
        out_t = _TritonFP64SafeRMSNormFn.apply(x, weight, eps_f, eff_out_dtype)
        return attach_strict_ieee_fp32_backward_guard(out_t)

    from mars_titan.v15.tier_b.candle_image_denoised_signals import _FP64SafeRMSNormFn

    # CPU/FP64 exact 106-bit EFDD reference path (avoid infinite recursion by using FP64 tensors!)
    x64_in = x.to(dtype=torch.float64)
    w64_in = weight.to(device=x.device, dtype=torch.float64)
    out_ref = _FP64SafeRMSNormFn.apply(x64_in, w64_in, eps_f)
    return attach_strict_ieee_fp32_backward_guard(out_ref.to(dtype=eff_out_dtype))
