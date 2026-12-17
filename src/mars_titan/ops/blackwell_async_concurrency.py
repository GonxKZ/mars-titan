"""OOM-Proof Blackwell ``sm_120`` & ``sm_121`` Concurrency, Async Pipeline & CUDA-Graph Engine.

Provides four fail-closed, strictly Pure IEEE-754 ``FP32`` (policy ``#1934``) operational engines
for NVIDIA Blackwell ``sm_120`` (RTX PRO 6000, discrete 96 GiB GDDR7, 84.0 GiB usable, 188 SMs,
128 MB L2) and ``sm_121`` (DGX Spark GB10, unified 121.69 GiB LPDDR5X, 54.0 GiB usable reserving
>= 67 GiB OS headroom, 48 SMs, 24 MB L2), plus ``sm_90`` (H100 80 GiB) and deterministic CPU:

1. **Exact Rational Concurrency & Dynamic MPS Planner**:
   ``compute_oom_proof_concurrency_plan``, ``pack_oom_proof_waves``, and ``MPSWaveScheduler``.
   All memory inequalities are verified in exact ``fractions.Fraction`` arithmetic with
   upward-rounded ``FP64`` usage reports and downward-rounded ``memory_fraction`` caps strictly
   below ``slot_budget / total_vram``. On unified ``sm_121``, GPU VRAM, worker host RAM, shared
   OS page-cache slab (counted once, never ``W`` times), CUDA context overhead, and allocator
   reserve are all drawn from the SAME single ``<= 54.0 GiB`` pool with ``pin_memory=False`` and
   ``safety_mult >= 1.25``.
2. **Runtime OOM Circuit-Breaker & Auto-Backoff (``OOMProofSlotGuard``)**:
   Deterministic escalation ladder:
   ``normal -> enable_grad_ckpt -> halve_microbatch -> empty_cache_retry -> pause_slot_fail_closed``
   using ``torch.cuda.mem_get_info`` or an explicit injected oracle callback. Never silently drops
   precision below strict IEEE ``FP32``.
3. **Triple-Stream Async Pipeline (``BlackwellAsyncPrefetchPipeline``)**:
   Double-buffered ``h2d_stream`` (``pin_memory=True``, ``non_blocking=True``), ``compute_stream``,
   and ``telemetry_stream`` (async D2H metrics) on discrete CUDA targets with mandatory
   ``record_event`` / ``wait_event`` and ``tensor.record_stream(...)`` race protection. Unified
   ``sm_121`` and CPU execute a zero-copy non-pinned path (zero double-buffer inflation).
4. **Pure-IEEE-``FP32`` Static-Shape CUDA Graph Runner (``PureFP32CUDAGraphRunner``)**:
   Asserts all 9 PyTorch ``2.14.0+cu130`` ``fp32_precision='ieee'`` knobs before warmup, before
   capture, and before every ``replay()``, without calling ``hasattr`` on ``ContextProp`` and
   without writing ``mkldnn.allow_tf32`` unconditionally. Zero host-device syncs inside ``replay``.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import os
import warnings
import weakref
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from mars_titan.ops.blackwell_fp32_profile import (
    DEFAULT_CUDA_ALLOCATOR_CONF,
    DEFAULT_MAX_UNIFIED_SYSTEM_GIB,
    DEFAULT_MIN_OS_HEADROOM_GIB,
    DEFAULT_UNIFIED_SAFETY_MARGIN_GIB,
    HARDWARE_SPECS,
    SM120_CUDA_ALLOCATOR_CONF,
    HardwareTarget,
    compute_safe_unified_cuda_memory_fraction,
    read_linux_proc_meminfo_bytes,
)

__all__ = [
    "BEMA_OFFLOAD_OPTIMIZER_MODES",
    "BEMA_OFFLOAD_PINNED_RING_BYTES",
    "CANONICAL_FAMILY_EFFECTIVE_DEPTH",
    "CANONICAL_FAMILY_PARAM_POLYNOMIALS",
    "CANONICAL_WIDTH_LADDER",
    "MEMORY_POOL_SPECS",
    "OPTIMIZER_STATE_BYTES_PER_PARAM",
    "PYTORCH_FP32_PRECISION_KNOB_NAMES",
    "SM120_MAX_DYNAMIC_MPS_WORKERS",
    "SM121_MIN_OS_HEADROOM_GIB",
    "SM121_MIN_SAFETY_MULT",
    "SM121_TOTAL_UNIFIED_GIB",
    "SM121_USABLE_UNIFIED_GIB",
    "V15_CANONICAL_DEFAULT_DEPTH",
    "V15_FULLSTACK_FAMILY_PARAM_SPECS",
    "VALID_CONCURRENCY_POLICIES",
    "VALID_SHARDING_MODES",
    "AsyncTelemetryHandle",
    "BackoffStage",
    "BlackwellAsyncPrefetchPipeline",
    "BlackwellMemoryPoolSpec",
    "CUDAGraphContractError",
    "ConcurrencyJobSpec",
    "ConcurrencyPlan",
    "ConcurrencyPolicy",
    "DynamicHardwareMemoryPool",
    "MPSWaveScheduler",
    "OOMBudgetInfeasibleError",
    "OOMProofCertificate",
    "OOMProofSlotGuard",
    "PlannedWave",
    "PureFP32CUDAGraphRunner",
    "ShardingMode",
    "SlotGuardDecision",
    "SlotPausedFailClosedError",
    "StrictFP32ViolationError",
    "TensorStaticSpec",
    "UltraWideFeasibilityVerdict",
    "V15FullStackFeasibilityVerdict",
    "V15FullStackParamEstimate",
    "WaveSchedulePlan",
    "WorkerSlotAssignment",
    "assert_strict_ieee_fp32_knobs",
    "assert_strict_ieee_fp32_runtime_policy",
    "attach_strict_ieee_fp32_backward_guard",
    "compute_oom_proof_concurrency_plan",
    "enforce_strict_ieee_fp32_knobs",
    "evaluate_ultrawide_family_feasibility",
    "evaluate_v15_fullstack_feasibility",
    "exact_family_param_count",
    "exact_v15_fullstack_param_count",
    "get_memory_pool_spec",
    "normalize_hardware_target",
    "pack_oom_proof_waves",
    "read_fp32_precision_knobs",
    "resolve_dynamic_memory_pool_spec",
    "strict_ieee_fp32_guard",
    "validate_bema_cpu_offload_policy",
    "validate_strict_fp32_tensor",
]

_logger = logging.getLogger(__name__)

ConcurrencyPolicy = Literal["rung3_strict_cap2", "dynamic_mps_oom_proof"]
ShardingMode = Literal["ddp", "zero2", "fsdp"]

VALID_CONCURRENCY_POLICIES: tuple[ConcurrencyPolicy, ...] = (
    "rung3_strict_cap2",
    "dynamic_mps_oom_proof",
)
VALID_SHARDING_MODES: tuple[ShardingMode, ...] = ("ddp", "zero2", "fsdp")
_SHARDING_MODE_ALIASES: Mapping[str, ShardingMode] = MappingProxyType(
    {
        "ddp": "ddp",
        "replicated_ddp": "ddp",
        "zero2": "zero2",
        "zero_2": "zero2",
        "fsdp": "fsdp",
        "fsdp_zero3": "fsdp",
        "zero3": "fsdp",
    }
)

PYTORCH_FP32_PRECISION_KNOB_NAMES: tuple[str, ...] = (
    "backends",
    "cuda.matmul",
    "cudnn",
    "cudnn.conv",
    "cudnn.rnn",
    "mkldnn",
    "mkldnn.matmul",
    "mkldnn.conv",
    "mkldnn.rnn",
)

CANONICAL_WIDTH_LADDER: tuple[int, ...] = (
    128,
    192,
    256,
    384,
    512,
    640,
    768,
    1024,
    1280,
    1536,
    1792,
    2048,
    2560,
    3072,
    3584,
    4096,
    5120,
    6144,
    7168,
    8192,
)

# Exact rational parameter polynomials P_f(D) = a2 * D^2 + a1 * D + a0 (0-param error across
# D in {128, 256, 512, 768} on canonical Super-Champion F1..F5 architectures; strictly 5 families).
CANONICAL_FAMILY_PARAM_POLYNOMIALS: Mapping[str, tuple[Fraction, Fraction, Fraction]] = (
    MappingProxyType(
        {
            "F1": (Fraction(687, 16), Fraction(1153, 2), Fraction(1729, 1)),
            "F2": (Fraction(839, 16), Fraction(935, 1), Fraction(2578, 1)),
            "F3": (Fraction(1399, 16), Fraction(4223, 4), Fraction(4601, 1)),
            "F4": (Fraction(1047, 16), Fraction(4285, 4), Fraction(7601, 1)),
            "F5": (Fraction(1519, 16), Fraction(3457, 4), Fraction(3030, 1)),
        }
    )
)

CANONICAL_FAMILY_EFFECTIVE_DEPTH: Mapping[str, int] = MappingProxyType(
    {
        "F1": 4,
        "F2": 4,
        "F3": 6,
        "F4": 5,
        "F5": 6,
    }
)

# Calibrated V15 full-stack (Backbone + V15Coupling/Era + DualSSA + UHH + Wave-3 + Wave-4 +
# HEDLoss) exact rational parameter specs per canonical family F1..F5 matching #3160/#3186
# exact meta-device counts within <0.35% across 500M, 1B, and 4B for BOTH DS2 and DS1_MM3,
# plus exact frozen_shadowed_params (+4 B/p static VRAM only, 0 B/p optimizer state).
V15_FULLSTACK_FAMILY_PARAM_SPECS: Mapping[str, Mapping[str, Fraction]] = MappingProxyType(
    {
        "F1": MappingProxyType(
            {
                "backbone_base_d2_ds2": Fraction(1853, 100),
                "backbone_base_d2_ds1_mm3": Fraction(3035, 100),
                "per_layer_d2": Fraction(4, 1),
                "v15_native_d2": Fraction(61, 2),
                "wave3_d2": Fraction(623, 10),
                "wave4_d2": Fraction(16, 1),
                "linear_d": Fraction(2000, 1),
                "phys_d_mult": Fraction(4, 1),
                "frozen_d2": Fraction(7, 1),
                "frozen_d1": Fraction(47, 1),
            }
        ),
        "F2": MappingProxyType(
            {
                "backbone_base_d2_ds2": Fraction(31, 1),
                "backbone_base_d2_ds1_mm3": Fraction(45, 1),
                "per_layer_d2": Fraction(4, 1),
                "v15_native_d2": Fraction(61, 2),
                "wave3_d2": Fraction(227, 4),
                "wave4_d2": Fraction(20, 1),
                "linear_d": Fraction(2100, 1),
                "phys_d_mult": Fraction(4, 1),
                "frozen_d2": Fraction(2, 1),
                "frozen_d1": Fraction(30, 1),
            }
        ),
        "F3": MappingProxyType(
            {
                "backbone_base_d2_ds2": Fraction(7793, 100),
                "backbone_base_d2_ds1_mm3": Fraction(801, 10),
                "per_layer_d2": Fraction(4, 1),
                "v15_native_d2": Fraction(61, 2),
                "wave3_d2": Fraction(231, 4),
                "wave4_d2": Fraction(16, 1),
                "linear_d": Fraction(2100, 1),
                "phys_d_mult": Fraction(4, 1),
                "frozen_d2": Fraction(6, 1),
                "frozen_d1": Fraction(34, 1),
            }
        ),
        "F4": MappingProxyType(
            {
                "backbone_base_d2_ds2": Fraction(44, 1),
                "backbone_base_d2_ds1_mm3": Fraction(5605, 100),
                "per_layer_d2": Fraction(4, 1),
                "v15_native_d2": Fraction(61, 2),
                "wave3_d2": Fraction(251, 4),
                "wave4_d2": Fraction(20, 1),
                "linear_d": Fraction(2100, 1),
                "phys_d_mult": Fraction(4, 1),
                "frozen_d2": Fraction(9, 2),
                "frozen_d1": Fraction(76, 1),
            }
        ),
        "F5": MappingProxyType(
            {
                "backbone_base_d2_ds2": Fraction(8957, 100),
                "backbone_base_d2_ds1_mm3": Fraction(90, 1),
                "per_layer_d2": Fraction(4, 1),
                "v15_native_d2": Fraction(61, 2),
                "wave3_d2": Fraction(673, 10),
                "wave4_d2": Fraction(16, 1),
                "linear_d": Fraction(2000, 1),
                "phys_d_mult": Fraction(4, 1),
                "frozen_d2": Fraction(4, 1),
                "frozen_d1": Fraction(17, 1),
            }
        ),
    }
)

V15_CANONICAL_DEFAULT_DEPTH: Mapping[str, int] = MappingProxyType(
    {
        "F1": 5,
        "F2": 5,
        "F3": 8,
        "F4": 5,
        "F5": 5,
    }
)

_V15_CANONICAL_4B_DEPTH: Mapping[str, int] = MappingProxyType(
    {
        "F1": 6,
        "F2": 6,
        "F3": 8,
        "F4": 6,
        "F5": 6,
    }
)

# 4 x 16 MiB pinned D2H/H2D staging ring for discrete ScheduleFreeMuon BEMA CPU offload.
BEMA_OFFLOAD_PINNED_RING_BYTES: int = 64 * 1024 * 1024
BEMA_OFFLOAD_OPTIMIZER_MODES: frozenset[str] = frozenset(
    {
        "sf_muon_bema_cpu_offload",
        "sf_muon_mom0_bema_cpu_offload",
    }
)

# Pure-IEEE-FP32 (vram_bytes_per_param, host_offload_bytes_per_param) optimizer layouts.
OPTIMIZER_STATE_BYTES_PER_PARAM: Mapping[str, tuple[int, int]] = MappingProxyType(
    {
        "adamw_16b": (16, 0),
        "adamw_cpu_offload_8b": (8, 8),
        "muon_12b": (12, 0),
        "muon_cpu_offload_8b": (8, 4),
        # V15 ScheduleFreeMuonOptimizer pure IEEE FP32 (#1934) layouts:
        "sf_muon_pre_cooldown_20b": (20, 0),
        "sf_muon_20b": (20, 0),
        "sf_muon_wsd_bema_28b": (28, 0),
        "sf_muon_bema_cpu_offload": (20, 8),
        "sf_muon_mom0_16b": (16, 0),
        "sf_muon_mom0_wsd_bema_24b": (24, 0),
        "sf_muon_mom0_bema_cpu_offload": (16, 8),
    }
)

SM120_MAX_DYNAMIC_MPS_WORKERS: int = 8
SM121_MAX_DYNAMIC_MPS_WORKERS: int = 2
SM90_MAX_DYNAMIC_MPS_WORKERS: int = 6

SM121_TOTAL_UNIFIED_GIB: Fraction = Fraction(12169, 100)  # <= 121.6901 GiB live GB10 LPDDR5X
SM121_USABLE_UNIFIED_GIB: Fraction = Fraction(54, 1)  # 54.0 GiB safe cap (>= 67.69 GiB OS free)
SM121_MIN_OS_HEADROOM_GIB: Fraction = Fraction(67, 1)  # >= 67.0 GiB OS/desktop headroom
SM121_MIN_SAFETY_MULT: Fraction = Fraction(5, 4)  # >= 1.25 unified-memory safety factor

_STRICT_FP32_POLICY: Literal["strict_ieee_fp32"] = "strict_ieee_fp32"
_SELECTIVE_CKPT_ACT_FACTOR: Fraction = Fraction(547, 1000)  # Real Wave-7I measured factor
_BYTES_PER_GIB: int = 1024**3
_MAX_INT_BIT_LENGTH: int = 2048  # Covers all binary64 floats (5e-324..DBL_MAX); blocks DoS
_MAX_FRAC_DEC_BITS: int = 12000  # ~3612 decimal digits < Python 4300 int_max_str_digits limit
_MAX_TREE_DEPTH: int = 64
_MAX_TREE_NODES: int = 65_536
_FORBIDDEN_SEQUENCE_TYPES: tuple[type[Any], ...] = (str, bytes, bytearray, memoryview, range)
_ALLOWED_NP_INT_TYPES: frozenset[type[Any]] = frozenset(
    {np.int8, np.int16, np.int32, np.int64, np.longlong}
)
_ALLOWED_NP_FLOAT_TYPES: tuple[type[Any], ...] = (np.float32, np.float64)
_ALLOWED_DISPATCH_DTYPES_FP32: frozenset[torch.dtype] = frozenset(
    {
        torch.float32,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.bool,
        # Retained solely for opaque cuDNN RNN reserve space (e.g. aten._cudnn_rnn.default) & RNG.
        torch.uint8,
    }
)
_ALLOWED_DISPATCH_DTYPES_FP64: frozenset[torch.dtype] = _ALLOWED_DISPATCH_DTYPES_FP32 | frozenset(
    {torch.float64}
)
_ALLOWED_AUX_TORCH_DTYPES: frozenset[torch.dtype] = frozenset(
    {
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.bool,
    }
)

_TARGET_ALIASES: Mapping[str, HardwareTarget] = MappingProxyType(
    {
        "sm_120": "sm_120",
        "1x_rtx_pro_6000": "sm_120",
        "1x_rtx_pro_6000_96g": "sm_120",
        "rtx_pro_6000": "sm_120",
        "rtx_pro_6000_sm120": "sm_120",
        "rtx_pro_6000_blackwell": "sm_120",
        "2x_rtx_pro_6000": "sm_120",
        "2x_rtx_pro_6000_192g": "sm_120",
        "2x_rtx_pro_6000_sm120": "sm_120",
        "2x_sm_120": "sm_120",
        "dual_rtx_pro_6000": "sm_120",
        "colab_g4": "sm_120",
        "colab_g4_sm120": "sm_120",
        "colab_g4_rtx_pro_6000": "sm_120",
        "gb202": "sm_120",
        "sm_121": "sm_121",
        "dgx_gb10": "sm_121",
        "dgx_gb10_unified_le117g": "sm_121",
        "gb10": "sm_121",
        "gb10_sm121": "sm_121",
        "dgx_spark": "sm_121",
        "sm_90": "sm_90",
        "sm_90a": "sm_90",
        "h100": "sm_90",
        "h100_80g": "sm_90",
        "h100_80gb": "sm_90",
        "h100_sm90": "sm_90",
        "h100_sxm5": "sm_90",
        "colab_h100": "sm_90",
        "gh100": "sm_90",
        "cpu": "cpu",
    }
)

_MULTI_GPU_TARGET_COUNTS: Mapping[str, int] = MappingProxyType(
    {
        "2x_rtx_pro_6000": 2,
        "2x_rtx_pro_6000_192g": 2,
        "2x_rtx_pro_6000_sm120": 2,
        "2x_sm_120": 2,
        "dual_rtx_pro_6000": 2,
    }
)


# ---------------------------------------------------------------------------
# Custom Fail-Closed Exceptions
# ---------------------------------------------------------------------------


class OOMBudgetInfeasibleError(ValueError):
    """Raised fail-closed when a job or wave cannot fit inside proven memory bounds."""

    def __init__(
        self,
        message: str,
        *,
        job_id: str | None = None,
        target: str,
        pool_name: str,
        required_gib: float,
        available_gib: float,
        recommendations: Sequence[str] = (),
    ) -> None:
        super().__init__(message)
        self.job_id: str | None = job_id
        self.target: str = target
        self.pool_name: str = pool_name
        self.required_gib: float = required_gib
        self.available_gib: float = available_gib
        self.recommendations: tuple[str, ...] = tuple(recommendations)


class StrictFP32ViolationError(RuntimeError):
    """Raised fail-closed when any PyTorch IEEE FP32 knob or autocast policy is violated."""

    def __init__(self, message: str, *, violations: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.violations: tuple[str, ...] = tuple(violations)


class CUDAGraphContractError(ValueError):
    """Raised fail-closed when static CUDA graph shape, device, or layout contracts drift."""


class SlotPausedFailClosedError(RuntimeError):
    """Raised fail-closed when ``OOMProofSlotGuard`` escalates to ``pause_slot_fail_closed``."""


# ---------------------------------------------------------------------------
# Strict Input & Exact Rational Arithmetic Helpers
# ---------------------------------------------------------------------------


def _safe_repr(val: Any) -> str:
    """Format value for diagnostics without triggering Python's 4300-digit int str DoS limit."""
    if isinstance(val, int) and not isinstance(val, bool) and val.bit_length() > 1024:
        sign = "-" if val < 0 else "+"
        return f"<{type(val).__name__} sign={sign} bit_length={val.bit_length()}>"
    if isinstance(val, Fraction) and (
        val.numerator.bit_length() > 1024 or val.denominator.bit_length() > 1024
    ):
        return (
            f"<{type(val).__name__} num_bits={val.numerator.bit_length()} "
            f"den_bits={val.denominator.bit_length()}>"
        )
    try:
        rendered = repr(val)
    except ValueError:
        return f"<{type(val).__name__} repr_exceeds_limit>"
    if len(rendered) > 256:
        return f"{rendered[:120]}...<{type(val).__name__} len={len(rendered)}>"
    return rendered


def _safe_frac_str(value: Fraction) -> str:
    """Serialize exact ``Fraction`` as ``num/den`` (hex fallback if huge; avoids 4300-digit DoS)."""
    if (
        value.numerator.bit_length() > _MAX_FRAC_DEC_BITS
        or value.denominator.bit_length() > _MAX_FRAC_DEC_BITS
    ):
        return f"0x{value.numerator:x}/0x{value.denominator:x}"
    return f"{value.numerator}/{value.denominator}"


def _require_strict_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise TypeError(f"{name} must be strict bool, got {type(val).__name__} ({_safe_repr(val)})")
    return val


def _require_strict_int(
    val: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if type(val) is int:
        iv = val
    elif type(val) in _ALLOWED_NP_INT_TYPES:
        iv = int(val)
    else:
        raise TypeError(f"{name} must be strict signed int, got {type(val).__name__}")
    if iv.bit_length() > _MAX_INT_BIT_LENGTH:
        raise ValueError(
            f"INTEGER_MAGNITUDE_EXCEEDED: {name} exceeds max {_MAX_INT_BIT_LENGTH}-bit magnitude "
            f"({_safe_repr(iv)})"
        )
    if min_value is not None and iv < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {_safe_repr(iv)}")
    if max_value is not None and iv > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {_safe_repr(iv)}")
    return iv


def _require_nonempty_id(val: Any, name: str) -> str:
    if type(val) is not str:
        raise TypeError(f"{name} must be str, got {type(val).__name__}")
    if not val or val != val.strip():
        raise ValueError(f"{name} must be a non-empty stripped str without padding, got {val!r}")
    if any(ord(ch) < 32 or 127 <= ord(ch) <= 159 for ch in val):
        raise ValueError(f"{name} must not contain control characters, got {val!r}")
    return val


def _require_rational(
    val: Any,
    name: str,
    *,
    allow_zero: bool = False,
    min_value: Fraction | None = None,
    max_value: Fraction | None = None,
) -> Fraction:
    """Parse finite scalar to exact ``Fraction`` (strict allowlist; no longdouble/subclasses)."""
    if type(val) is Fraction:
        if (
            val.numerator.bit_length() > _MAX_INT_BIT_LENGTH
            or val.denominator.bit_length() > _MAX_INT_BIT_LENGTH
        ):
            raise ValueError(
                f"RATIONAL_PRECISION_EXCEEDED: {name} exceeds max {_MAX_INT_BIT_LENGTH}-bit "
                f"numerator/denominator ({_safe_repr(val)})"
            )
        frac = val
    elif type(val) is int:
        if val.bit_length() > _MAX_INT_BIT_LENGTH:
            raise ValueError(
                f"RATIONAL_MAGNITUDE_EXCEEDED: {name} exceeds max {_MAX_INT_BIT_LENGTH}-bit "
                f"magnitude ({_safe_repr(val)})"
            )
        frac = Fraction(val, 1)
    elif type(val) in _ALLOWED_NP_INT_TYPES:
        frac = Fraction(int(val), 1)
    elif type(val) is float:
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite (no NaN/Inf), got {val!r}")
        frac = Fraction(val)
    elif isinstance(val, np.floating):
        if type(val) not in _ALLOWED_NP_FLOAT_TYPES:
            raise TypeError(
                f"PRECISION_POLICY_VIOLATION: {name} has forbidden numpy float dtype "
                f"{val.dtype} (strictly float32/float64 only; no float16/longdouble)"
            )
        fv = float(val)
        if not math.isfinite(fv):
            raise ValueError(f"{name} must be finite (no NaN/Inf), got {val!r}")
        frac = Fraction(fv)
    else:
        raise TypeError(
            f"{name} must be finite signed int, IEEE float32/float64, or exact Fraction; "
            f"got {type(val).__name__}"
        )
    if allow_zero:
        if frac < 0:
            raise ValueError(f"{name} must be >= 0, got {_safe_repr(val)}")
    elif frac <= 0:
        raise ValueError(f"{name} must be > 0, got {_safe_repr(val)}")
    if min_value is not None and frac < min_value:
        raise ValueError(
            f"{name} must be >= {_ceil_fp64_or_inf(min_value)} ({_safe_frac_str(min_value)}), "
            f"got {_safe_repr(val)}"
        )
    if max_value is not None and frac > max_value:
        raise ValueError(
            f"{name} must be <= {_floor_fp64_or_inf(max_value)} ({_safe_frac_str(max_value)}), "
            f"got {_safe_repr(val)}"
        )
    return frac


def _ceil_fp64(value: Fraction) -> float:
    """Convert non-negative exact ``Fraction`` to IEEE-754 FP64 guaranteed ``>= value``."""
    try:
        fv = float(value)
    except OverflowError as exc:
        raise ValueError(f"Rational value {_safe_repr(value)} overflows IEEE-754 FP64") from exc
    if not math.isfinite(fv):
        raise ValueError(f"Rational value {_safe_repr(value)} overflows IEEE-754 FP64")
    while Fraction(fv) < value:
        nxt = math.nextafter(fv, math.inf)
        if not math.isfinite(nxt):
            raise ValueError(
                f"Upward-rounded value for {_safe_repr(value)} overflows IEEE-754 FP64"
            )
        fv = nxt
    return fv


def _ceil_fp64_or_inf(value: Fraction) -> float:
    """Convert non-negative exact ``Fraction`` to FP64 ``>= value``, or ``math.inf`` on overflow."""
    try:
        return _ceil_fp64(value)
    except ValueError:
        return math.inf


def _floor_fp64(value: Fraction) -> float:
    """Convert exact ``Fraction`` to IEEE-754 FP64 guaranteed ``<= value``."""
    try:
        fv = float(value)
    except OverflowError as exc:
        raise ValueError(f"Rational value {_safe_repr(value)} overflows IEEE-754 FP64") from exc
    if not math.isfinite(fv):
        raise ValueError(f"Rational value {_safe_repr(value)} overflows IEEE-754 FP64")
    while Fraction(fv) > value:
        nxt = math.nextafter(fv, -math.inf)
        if not math.isfinite(nxt):
            raise ValueError(
                f"Downward-rounded value for {_safe_repr(value)} underflows IEEE-754 FP64"
            )
        fv = nxt
    return fv


def _floor_fp64_or_inf(value: Fraction) -> float:
    """Convert non-negative exact ``Fraction`` to FP64 ``<= value``, or ``math.inf`` on overflow."""
    try:
        return _floor_fp64(value)
    except ValueError:
        return math.inf


def _strict_lt_memory_fraction(slot_budget: Fraction, total_vram: Fraction) -> float:
    """Return an IEEE-754 FP64 fraction strictly inside ``(0.0, slot_budget / total_vram)``."""
    if slot_budget <= 0 or total_vram <= 0:
        raise ValueError("slot_budget and total_vram must be strictly positive")
    ratio = slot_budget / total_vram
    if ratio > 1:
        ratio = Fraction(1, 1)
    fv = _floor_fp64(ratio)
    fp_ratio = _ceil_fp64_or_inf(slot_budget) / _floor_fp64(total_vram)
    while Fraction(fv) >= ratio or fv >= fp_ratio or fv >= 1.0:
        fv = math.nextafter(fv, -math.inf)
        if fv <= 0.0:
            raise ValueError(
                f"slot_budget={_safe_repr(slot_budget)} / total_vram={_safe_repr(total_vram)} "
                "underflows representable positive FP64 memory_fraction"
            )
    return fv


def normalize_hardware_target(target: Any) -> HardwareTarget:
    """Normalize hardware target identifier fail-closed to ``sm_120|sm_121|sm_90|cpu``."""
    if type(target) is not str:
        raise TypeError(f"target must be str, got {type(target).__name__}")
    norm = target.strip().lower()
    resolved = _TARGET_ALIASES.get(norm)
    if resolved is None:
        raise ValueError(
            f"Unsupported hardware target {target!r}; supported aliases: {sorted(_TARGET_ALIASES)}"
        )
    return resolved


def _normalize_policy(policy: Any) -> ConcurrencyPolicy:
    if type(policy) is not str:
        raise TypeError(f"policy must be str, got {type(policy).__name__}")
    if policy == "rung3_strict_cap2":
        return "rung3_strict_cap2"
    if policy == "dynamic_mps_oom_proof":
        return "dynamic_mps_oom_proof"
    raise ValueError(
        f"Unsupported concurrency policy {policy!r}; expected one of {VALID_CONCURRENCY_POLICIES}"
    )


# ---------------------------------------------------------------------------
# Hardware Memory Pool Specs (sm_120 Discrete, sm_121 Unified, sm_90, cpu)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BlackwellMemoryPoolSpec:
    """Immutable hardware memory-pool specification backed by exact ``Fraction`` capacities."""

    target: HardwareTarget
    name: str
    is_unified_memory: bool
    total_vram_gib: Fraction
    usable_vram_gib: Fraction
    total_host_ram_gib: Fraction
    usable_host_ram_gib: Fraction
    sms: int
    l2_cache_mb: int
    bandwidth_gbs: float
    cuda_arch_list: str
    allocator_conf: str
    default_cuda_ctx_overhead_gib: Fraction
    default_allocator_reserve_gib: Fraction
    default_safety_mult: Fraction
    min_safety_mult: Fraction
    rung3_max_workers: int
    dynamic_mps_max_workers: int
    pin_memory_allowed: bool
    min_os_headroom_gib: Fraction
    min_host_os_headroom_gib: Fraction


MEMORY_POOL_SPECS: Mapping[HardwareTarget, BlackwellMemoryPoolSpec] = MappingProxyType(
    {
        "sm_120": BlackwellMemoryPoolSpec(
            target="sm_120",
            name=HARDWARE_SPECS["sm_120"].name,
            is_unified_memory=False,
            total_vram_gib=Fraction(96, 1),
            usable_vram_gib=Fraction(84, 1),
            total_host_ram_gib=Fraction(96, 1),
            usable_host_ram_gib=Fraction(80, 1),
            sms=188,
            l2_cache_mb=128,
            bandwidth_gbs=1597.0,
            cuda_arch_list="12.0",
            allocator_conf=SM120_CUDA_ALLOCATOR_CONF,
            default_cuda_ctx_overhead_gib=Fraction(1, 1),
            default_allocator_reserve_gib=Fraction(1, 1),
            default_safety_mult=Fraction(23, 20),  # 1.15
            min_safety_mult=Fraction(1, 1),
            rung3_max_workers=2,
            dynamic_mps_max_workers=SM120_MAX_DYNAMIC_MPS_WORKERS,
            pin_memory_allowed=True,
            min_os_headroom_gib=Fraction(12, 1),
            min_host_os_headroom_gib=Fraction(16, 1),
        ),
        "sm_121": BlackwellMemoryPoolSpec(
            target="sm_121",
            name=HARDWARE_SPECS["sm_121"].name,
            is_unified_memory=True,
            total_vram_gib=SM121_TOTAL_UNIFIED_GIB,
            usable_vram_gib=SM121_USABLE_UNIFIED_GIB,
            total_host_ram_gib=SM121_TOTAL_UNIFIED_GIB,
            usable_host_ram_gib=SM121_USABLE_UNIFIED_GIB,
            sms=48,
            l2_cache_mb=24,
            bandwidth_gbs=273.0,
            cuda_arch_list="12.1",
            allocator_conf=DEFAULT_CUDA_ALLOCATOR_CONF,
            default_cuda_ctx_overhead_gib=Fraction(1, 1),
            default_allocator_reserve_gib=Fraction(1, 1),
            default_safety_mult=SM121_MIN_SAFETY_MULT,  # 1.25
            min_safety_mult=SM121_MIN_SAFETY_MULT,  # mandatory >= 1.25
            rung3_max_workers=1,
            dynamic_mps_max_workers=SM121_MAX_DYNAMIC_MPS_WORKERS,
            pin_memory_allowed=False,  # Zero double-buffer inflation on unified memory
            min_os_headroom_gib=SM121_MIN_OS_HEADROOM_GIB,
            min_host_os_headroom_gib=SM121_MIN_OS_HEADROOM_GIB,
        ),
        "sm_90": BlackwellMemoryPoolSpec(
            target="sm_90",
            name=HARDWARE_SPECS["sm_90"].name,
            is_unified_memory=False,
            total_vram_gib=Fraction(80, 1),
            usable_vram_gib=Fraction(72, 1),
            total_host_ram_gib=Fraction(160, 1),
            usable_host_ram_gib=Fraction(128, 1),
            sms=132,
            l2_cache_mb=50,
            bandwidth_gbs=3350.0,
            cuda_arch_list="9.0",
            allocator_conf=DEFAULT_CUDA_ALLOCATOR_CONF,
            default_cuda_ctx_overhead_gib=Fraction(1, 1),
            default_allocator_reserve_gib=Fraction(1, 1),
            default_safety_mult=Fraction(23, 20),  # 1.15
            min_safety_mult=Fraction(1, 1),
            rung3_max_workers=2,
            dynamic_mps_max_workers=SM90_MAX_DYNAMIC_MPS_WORKERS,
            pin_memory_allowed=True,
            min_os_headroom_gib=Fraction(8, 1),
            min_host_os_headroom_gib=Fraction(32, 1),
        ),
        "cpu": BlackwellMemoryPoolSpec(
            target="cpu",
            name=HARDWARE_SPECS["cpu"].name,
            is_unified_memory=False,
            total_vram_gib=Fraction(0, 1),
            usable_vram_gib=Fraction(0, 1),
            total_host_ram_gib=Fraction(64, 1),
            usable_host_ram_gib=Fraction(48, 1),
            sms=0,
            l2_cache_mb=0,
            bandwidth_gbs=80.0,
            cuda_arch_list="",
            allocator_conf="",
            default_cuda_ctx_overhead_gib=Fraction(0, 1),
            default_allocator_reserve_gib=Fraction(0, 1),
            default_safety_mult=Fraction(23, 20),  # 1.15
            min_safety_mult=Fraction(1, 1),
            rung3_max_workers=1,
            dynamic_mps_max_workers=1,
            pin_memory_allowed=False,
            min_os_headroom_gib=Fraction(0, 1),
            min_host_os_headroom_gib=Fraction(16, 1),
        ),
    }
)


def get_memory_pool_spec(target: str) -> BlackwellMemoryPoolSpec:
    """Return the immutable ``BlackwellMemoryPoolSpec`` for ``target``."""
    return MEMORY_POOL_SPECS[normalize_hardware_target(target)]


@dataclass(frozen=True, slots=True)
class UltraWideFeasibilityVerdict:
    """Exact ``Fraction`` OOM feasibility verdict for canonical ``F1..F5`` up to ``D <= 8192``."""

    family_id: str
    width: int
    target: HardwareTarget
    optimizer_mode: str
    grad_ckpt: bool
    batch_rows: int
    param_count: int
    is_unified_memory: bool
    feasible: bool
    max_safe_workers: int
    vram_bytes_exact: Fraction
    host_offload_bytes_exact: Fraction
    required_pool_gib_exact: Fraction
    pool_limit_gib_exact: Fraction
    vram_req_gib_exact: Fraction
    host_req_gib_exact: Fraction
    unified_req_gib_exact: Fraction | None
    cpu_offload_vram_saved_bytes_exact: Fraction
    bottleneck_resource: Literal["vram", "host_ram", "unified_memory", "policy_cap"]
    remediations: tuple[str, ...]


def exact_family_param_count(family_id: str, width: int) -> int:
    """Return exact integer trainable parameter count ``P_f(D)`` for canonical ``F1..F5``."""
    fid = _require_nonempty_id(family_id, "family_id")
    if fid not in CANONICAL_FAMILY_PARAM_POLYNOMIALS:
        raise ValueError(
            f"family_id must be one of {tuple(CANONICAL_FAMILY_PARAM_POLYNOMIALS)}, got {fid!r}"
        )
    d_int = _require_strict_int(width, "width", min_value=64, max_value=8192)
    if d_int % 4 != 0:
        raise ValueError(f"width must be divisible by 4 for exact rational polynomial, got {d_int}")
    a2, a1, a0 = CANONICAL_FAMILY_PARAM_POLYNOMIALS[fid]
    total = a2 * (d_int * d_int) + a1 * d_int + a0
    if total.denominator != 1:
        raise ValueError(
            f"Non-integer parameter polynomial value {total} for family={fid!r}, width={d_int}"
        )
    return int(total.numerator)


def evaluate_ultrawide_family_feasibility(
    family_id: str,
    width: int,
    *,
    target: str = "sm_120",
    batch_rows: int = 4096,
    grad_ckpt: bool = True,
    optimizer_mode: str = "adamw_16b",
    shared_slab_gib: float | int | Fraction = Fraction(2, 1),
    extra_worker_host_ram_gib: float | int | Fraction = Fraction(0, 1),
    extra_state_bytes_per_param: int = 0,
    policy: ConcurrencyPolicy = "dynamic_mps_oom_proof",
    usable_vram_gib: float | int | Fraction | None = None,
    usable_host_ram_gib: float | int | Fraction | None = None,
) -> UltraWideFeasibilityVerdict:
    """Prove exact-``Fraction`` OOM feasibility for ``F1..F5`` at ``D <= 8192``.

    Accurately models the hardware asymmetry between unified ``sm_121`` (``54 GiB`` single pool,
    where CPU optimizer offload saves exactly ``0`` bytes and ``D = 8192`` is strictly infeasible
    for all canonical families under default ``adamw_16b``, whereas ``F1`` fits under
    ``muon_12b`` at ``45.87 GiB <= 54.0 GiB``) and discrete ``sm_120`` (``84 GiB`` VRAM +
    ``80 GiB`` usable host RAM, where ``adamw_cpu_offload_8b`` and ``muon_12b`` /
    ``muon_cpu_offload_8b`` unlock ``D = 8192``).
    """
    grad_ckpt_b = _require_strict_bool(grad_ckpt, "grad_ckpt")
    opt_key = _require_nonempty_id(optimizer_mode, "optimizer_mode")
    if opt_key not in OPTIMIZER_STATE_BYTES_PER_PARAM:
        raise ValueError(
            f"optimizer_mode must be one of {tuple(OPTIMIZER_STATE_BYTES_PER_PARAM)}, "
            f"got {opt_key!r}"
        )
    rows_i = _require_strict_int(batch_rows, "batch_rows", min_value=1)
    extra_bpp = _require_strict_int(
        extra_state_bytes_per_param, "extra_state_bytes_per_param", min_value=0
    )
    p_cnt = exact_family_param_count(family_id, width)
    d_int = int(width)
    d_eff = CANONICAL_FAMILY_EFFECTIVE_DEPTH[family_id]
    vram_bpp, host_bpp = OPTIMIZER_STATE_BYTES_PER_PARAM[opt_key]

    ckpt_factor = _SELECTIVE_CKPT_ACT_FACTOR if grad_ckpt_b else Fraction(1, 1)
    act_bytes = Fraction(9, 2) * d_eff * rows_i * d_int * 4 * ckpt_factor + Fraction(
        rows_i * (12 * 20 * 8 + 286 * 4), 1
    )
    params = _resolve_budget_params(
        target=target,
        policy=policy,
        shared_slab_gib=shared_slab_gib,
        safety_mult=None,
        cuda_ctx_overhead_gib=None,
        allocator_reserve_gib=None,
        usable_vram_gib=usable_vram_gib,
        usable_host_ram_gib=usable_host_ram_gib,
        max_workers=None,
    )
    spec = params.spec

    model_vram_bytes = Fraction(p_cnt * (vram_bpp + extra_bpp), 1)
    host_offload_bytes = Fraction(p_cnt * host_bpp, 1)
    ring_bytes = (
        Fraction(BEMA_OFFLOAD_PINNED_RING_BYTES, 1)
        if opt_key in BEMA_OFFLOAD_OPTIMIZER_MODES
        else Fraction(0, 1)
    )
    total_vram_bytes = model_vram_bytes + act_bytes + ring_bytes

    extra_host_f = _require_rational(
        extra_worker_host_ram_gib, "extra_worker_host_ram_gib", allow_zero=True
    )
    vram_gib_f = total_vram_bytes / _BYTES_PER_GIB
    # On unified sm_121, peak_vram_gib + worker_private_ram_gib share one physical pool, so add
    # ring_bytes once (in total_vram_bytes) rather than double-counting it on host_priv_gib_f.
    host_ring_bytes = Fraction(0, 1) if spec.is_unified_memory else ring_bytes
    host_priv_gib_f = (host_offload_bytes + host_ring_bytes) / _BYTES_PER_GIB + extra_host_f
    saved_bytes = Fraction(0, 1) if spec.is_unified_memory else host_offload_bytes
    job_tmpl = ConcurrencyJobSpec(
        job_id=f"{family_id}_d{d_int}",
        peak_vram_gib=vram_gib_f,
        worker_private_ram_gib=host_priv_gib_f,
        estimated_duration_s=1.0,
        width=d_int,
        grad_ckpt=grad_ckpt_b,
        microbatch_size=rows_i,
    )
    v1, h1, u1 = _wave_totals_exact((job_tmpl,), params)
    ok1, reason1 = _wave_fits_exact((job_tmpl,), params)
    if not ok1:
        if spec.is_unified_memory:
            pool_name = "unified_memory"
            req_pool = u1 if u1 is not None else v1
            lim_pool = params.usable_vram_gib
            avail_raw = (
                lim_pool
                - params.shared_slab_gib
                - params.cuda_ctx_overhead_gib
                - params.allocator_reserve_gib
            ) / params.safety_mult - host_priv_gib_f
            bn: Literal["vram", "host_ram", "unified_memory", "policy_cap"] = "unified_memory"
        elif reason1 == "host_ram" or spec.target == "cpu":
            pool_name = "host_ram"
            req_pool = h1
            lim_pool = params.usable_host_ram_gib
            avail_raw = (lim_pool - params.shared_slab_gib) / params.safety_mult
            bn = "host_ram"
        else:
            pool_name = "vram"
            req_pool = v1
            lim_pool = params.usable_vram_gib
            avail_raw = (
                lim_pool - params.cuda_ctx_overhead_gib - params.allocator_reserve_gib
            ) / params.safety_mult
            bn = "vram"
        recs = _recommend_remediations(
            job=job_tmpl,
            params=params,
            pool_name=pool_name,
            available_for_job_raw_gib=avail_raw,
        )
        return UltraWideFeasibilityVerdict(
            family_id=family_id,
            width=d_int,
            target=spec.target,
            optimizer_mode=opt_key,
            grad_ckpt=grad_ckpt_b,
            batch_rows=rows_i,
            param_count=p_cnt,
            is_unified_memory=spec.is_unified_memory,
            feasible=False,
            max_safe_workers=0,
            vram_bytes_exact=total_vram_bytes,
            host_offload_bytes_exact=host_offload_bytes,
            required_pool_gib_exact=req_pool,
            pool_limit_gib_exact=lim_pool,
            vram_req_gib_exact=v1,
            host_req_gib_exact=h1,
            unified_req_gib_exact=u1,
            cpu_offload_vram_saved_bytes_exact=saved_bytes,
            bottleneck_resource=bn,
            remediations=recs,
        )

    plan = compute_oom_proof_concurrency_plan(
        vram_gib_f,
        target=spec.target,
        worker_private_ram_gib=host_priv_gib_f,
        shared_slab_gib=params.shared_slab_gib,
        policy=params.policy,
        usable_vram_gib=params.usable_vram_gib,
        usable_host_ram_gib=params.usable_host_ram_gib,
        width=d_int,
        grad_ckpt=grad_ckpt_b,
        microbatch_size=rows_i,
    )
    vw, hw, uw = _wave_totals_exact(
        tuple(job_tmpl for _ in range(plan.max_safe_workers)),
        params,
    )
    if spec.is_unified_memory:
        req_pool_w = uw if uw is not None else vw
        lim_pool_w = params.usable_vram_gib
    elif spec.target == "cpu":
        req_pool_w = hw
        lim_pool_w = params.usable_host_ram_gib
    else:
        req_pool_w = vw
        lim_pool_w = params.usable_vram_gib
    return UltraWideFeasibilityVerdict(
        family_id=family_id,
        width=d_int,
        target=spec.target,
        optimizer_mode=opt_key,
        grad_ckpt=grad_ckpt_b,
        batch_rows=rows_i,
        param_count=p_cnt,
        is_unified_memory=spec.is_unified_memory,
        feasible=True,
        max_safe_workers=plan.max_safe_workers,
        vram_bytes_exact=total_vram_bytes,
        host_offload_bytes_exact=host_offload_bytes,
        required_pool_gib_exact=req_pool_w,
        pool_limit_gib_exact=lim_pool_w,
        vram_req_gib_exact=vw,
        host_req_gib_exact=hw,
        unified_req_gib_exact=uw,
        cpu_offload_vram_saved_bytes_exact=saved_bytes,
        bottleneck_resource=plan.bottleneck_resource,
        remediations=(),
    )


# ---------------------------------------------------------------------------
# V15 Full-Stack 500M / 1B / 4B Unified vs Discrete Memory & Sharding Engine
# (MEM-BUG-02, MEM-BUG-03, MEM-BUG-05, MEM-BUG-06)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DynamicHardwareMemoryPool:
    """Dynamic /proc/meminfo-aware unified vs discrete hardware pool in exact ``Fraction`` GiB."""

    tier_id: str
    target: HardwareTarget
    is_unified_memory: bool
    num_gpus: int
    per_device_vram_gib: Fraction
    per_device_usable_vram_gib: Fraction
    aggregate_vram_gib: Fraction
    aggregate_usable_vram_gib: Fraction
    total_host_ram_gib: Fraction
    usable_host_ram_gib: Fraction
    host_used_gib: Fraction
    max_unified_system_gib: Fraction | None
    bema_cpu_offload_allowed: bool


@dataclass(frozen=True, slots=True)
class V15FullStackParamEstimate:
    """Calibrated V15 full-stack trainable & frozen_shadowed parameter breakdown (F1..F5)."""

    family_id: str
    width: int
    depth: int
    multimodal_tier: Literal["DS2", "DS1_MM3"]
    phys_dim: int
    backbone_params: int
    v15_native_params: int
    wave3_params: int
    wave4_params: int
    trainable_params: int
    frozen_shadowed_params: int
    total_resident_params: int


@dataclass(frozen=True, slots=True)
class V15FullStackFeasibilityVerdict:
    """Exact-``Fraction`` V15 500M/1B/4B feasibility verdict across unified & discrete tiers."""

    family_id: str
    width: int
    depth: int
    multimodal_tier: Literal["DS2", "DS1_MM3"]
    target: HardwareTarget
    tier_id: str
    num_gpus: int
    sharding_mode: ShardingMode
    optimizer_mode: str
    bema_cpu_offload_requested: bool
    bema_cpu_offload_effective: bool
    is_unified_memory: bool
    trainable_params: int
    frozen_shadowed_params: int
    total_resident_params: int
    feasible: bool
    per_gpu_static_vram_bytes_exact: Fraction
    frozen_static_vram_bytes_exact: Fraction
    bema_pinned_ring_bytes_exact: Fraction
    host_offload_bytes_exact: Fraction
    cpu_offload_vram_saved_bytes_exact: Fraction
    per_gpu_vram_req_gib_exact: Fraction
    per_gpu_vram_limit_gib_exact: Fraction
    host_req_gib_exact: Fraction
    host_limit_gib_exact: Fraction
    unified_req_gib_exact: Fraction | None
    unified_limit_gib_exact: Fraction | None
    bottleneck_resource: Literal["vram", "host_ram", "unified_memory", "none"]
    remediations: tuple[str, ...]


def _normalize_sharding_mode(sharding_mode: Any) -> ShardingMode:
    if type(sharding_mode) is not str:
        raise TypeError(f"sharding_mode must be str, got {type(sharding_mode).__name__}")
    resolved = _SHARDING_MODE_ALIASES.get(sharding_mode.strip().lower())
    if resolved is None:
        raise ValueError(
            f"sharding_mode must be one of {VALID_SHARDING_MODES}, got {sharding_mode!r}"
        )
    return resolved


def _normalize_multimodal_tier(multimodal_tier: Any) -> Literal["DS2", "DS1_MM3"]:
    if type(multimodal_tier) is not str:
        raise TypeError(f"multimodal_tier must be str, got {type(multimodal_tier).__name__}")
    norm = multimodal_tier.strip().upper()
    if norm == "DS2":
        return "DS2"
    if norm in ("DS1_MM3", "DS1"):
        return "DS1_MM3"
    raise ValueError(f"multimodal_tier must be 'DS2' or 'DS1_MM3', got {multimodal_tier!r}")


def resolve_dynamic_memory_pool_spec(
    target: str,
    *,
    num_gpus: int | None = None,
    meminfo_path: str | Path | None = None,
    host_total_bytes: int | None = None,
    host_available_bytes: int | None = None,
    max_unified_system_gib: float = DEFAULT_MAX_UNIFIED_SYSTEM_GIB,
    min_os_headroom_gib: float = DEFAULT_MIN_OS_HEADROOM_GIB,
    safety_margin_gib: float = DEFAULT_UNIFIED_SAFETY_MARGIN_GIB,
    min_discrete_host_os_headroom_gib: float = 16.0,
) -> DynamicHardwareMemoryPool:
    """Resolve dynamic unified (``<= 117 GiB``) vs discrete (``/proc/meminfo`` host) pool."""
    raw_key = _require_nonempty_id(target, "target").lower()
    hw_target = normalize_hardware_target(target)
    base_spec = MEMORY_POOL_SPECS[hw_target]

    inferred_gpus = _MULTI_GPU_TARGET_COUNTS.get(raw_key, 1)
    gpu_count = (
        inferred_gpus
        if num_gpus is None
        else _require_strict_int(num_gpus, "num_gpus", min_value=1)
    )
    if base_spec.is_unified_memory and gpu_count != 1:
        raise ValueError(
            f"Unified-memory target {target!r} ({hw_target}) supports num_gpus=1 only, "
            f"got num_gpus={gpu_count}"
        )

    max_uni_f = _require_rational(max_unified_system_gib, "max_unified_system_gib")
    min_os_f = _require_rational(min_os_headroom_gib, "min_os_headroom_gib")
    margin_f = _require_rational(safety_margin_gib, "safety_margin_gib")
    disc_os_f = _require_rational(
        min_discrete_host_os_headroom_gib, "min_discrete_host_os_headroom_gib", allow_zero=True
    )

    if (host_total_bytes is None) != (host_available_bytes is None):
        raise ValueError(
            "Partial host memory telemetry: provide BOTH host_total_bytes and host_available_bytes"
        )

    h_tot_b: int | None = None
    h_avail_b: int | None = None
    if host_total_bytes is not None and host_available_bytes is not None:
        h_tot_b = _require_strict_int(host_total_bytes, "host_total_bytes", min_value=1)
        h_avail_b = _require_strict_int(host_available_bytes, "host_available_bytes", min_value=1)
        if h_avail_b > h_tot_b:
            raise ValueError(
                f"host_available_bytes ({h_avail_b}) cannot exceed host_total_bytes ({h_tot_b})"
            )
    elif meminfo_path is not None:
        h_tot_b, h_avail_b = read_linux_proc_meminfo_bytes(meminfo_path)

    if base_spec.is_unified_memory:
        if h_tot_b is None or h_avail_b is None:
            proc_mi = Path("/proc/meminfo")
            if proc_mi.is_file():
                try:
                    probe_tot, probe_avail = read_linux_proc_meminfo_bytes(proc_mi)
                    probe_gib = float(probe_tot) / float(_BYTES_PER_GIB)
                    if 100.0 <= probe_gib <= 140.0:
                        h_tot_b, h_avail_b = probe_tot, probe_avail
                except (OSError, ValueError):
                    h_tot_b, h_avail_b = None, None
        if h_tot_b is None or h_avail_b is None:
            # Canonical headless DGX GB10 baseline: 121.69 GiB total, 10.0 GiB OS baseline
            h_tot_b = int(round(float(SM121_TOTAL_UNIFIED_GIB) * _BYTES_PER_GIB))
            h_avail_b = h_tot_b - 10 * _BYTES_PER_GIB

        safe_frac = compute_safe_unified_cuda_memory_fraction(
            host_total_bytes=h_tot_b,
            host_available_bytes=h_avail_b,
            gpu_total_bytes=h_tot_b,
            max_total_system_gib=float(max_uni_f),
            min_os_headroom_gib=float(min_os_f),
            safety_margin_gib=float(margin_f),
        )
        tot_gib = Fraction(h_tot_b, _BYTES_PER_GIB)
        used_gib = Fraction(h_tot_b - h_avail_b, _BYTES_PER_GIB)
        usable_gib = Fraction(safe_frac) * tot_gib
        hard_rem = max_uni_f - used_gib
        if usable_gib > hard_rem:
            usable_gib = hard_rem
        if usable_gib <= 0:
            raise MemoryError(
                f"Insufficient unified-memory headroom on {target!r}: "
                f"host_used={_ceil_fp64(used_gib):.2f} GiB, cap={float(max_uni_f):.1f} GiB"
            )
        return DynamicHardwareMemoryPool(
            tier_id="dgx_gb10_unified_le117g",
            target="sm_121",
            is_unified_memory=True,
            num_gpus=1,
            per_device_vram_gib=tot_gib,
            per_device_usable_vram_gib=usable_gib,
            aggregate_vram_gib=tot_gib,
            aggregate_usable_vram_gib=usable_gib,
            total_host_ram_gib=tot_gib,
            usable_host_ram_gib=usable_gib,
            host_used_gib=used_gib,
            max_unified_system_gib=max_uni_f,
            bema_cpu_offload_allowed=False,
        )

    # Discrete GPU or CPU target: read live /proc/meminfo host DDR5 when available!
    if h_tot_b is None or h_avail_b is None:
        proc_mi = Path("/proc/meminfo")
        if proc_mi.is_file():
            try:
                h_tot_b, h_avail_b = read_linux_proc_meminfo_bytes(proc_mi)
            except (OSError, ValueError):
                h_tot_b, h_avail_b = None, None

    if h_tot_b is not None and h_avail_b is not None:
        tot_host_gib = Fraction(h_tot_b, _BYTES_PER_GIB)
        avail_host_gib = Fraction(h_avail_b, _BYTES_PER_GIB)
        used_host_gib = tot_host_gib - avail_host_gib
        usable_host_gib = max(Fraction(0, 1), avail_host_gib - disc_os_f)
    else:
        if hw_target == "sm_120":
            tot_host_gib = Fraction(256, 1) if gpu_count >= 2 else Fraction(176, 1)
            usable_host_gib = max(Fraction(0, 1), tot_host_gib - disc_os_f)
            used_host_gib = Fraction(0, 1)
        else:
            tot_host_gib = base_spec.total_host_ram_gib
            usable_host_gib = base_spec.usable_host_ram_gib
            used_host_gib = tot_host_gib - usable_host_gib

    if hw_target == "sm_120":
        tier_id = (
            "2x_rtx_pro_6000_192g"
            if gpu_count == 2
            else (
                "1x_rtx_pro_6000_96g"
                if gpu_count == 1
                else f"{gpu_count}x_rtx_pro_6000_{gpu_count * 96}g"
            )
        )
    elif hw_target == "sm_90":
        tier_id = "h100_80g" if gpu_count == 1 else f"{gpu_count}x_h100_{gpu_count * 80}g"
    else:
        tier_id = "cpu"

    return DynamicHardwareMemoryPool(
        tier_id=tier_id,
        target=hw_target,
        is_unified_memory=False,
        num_gpus=gpu_count,
        per_device_vram_gib=base_spec.total_vram_gib,
        per_device_usable_vram_gib=base_spec.usable_vram_gib,
        aggregate_vram_gib=base_spec.total_vram_gib * gpu_count,
        aggregate_usable_vram_gib=base_spec.usable_vram_gib * gpu_count,
        total_host_ram_gib=tot_host_gib,
        usable_host_ram_gib=usable_host_gib,
        host_used_gib=used_host_gib,
        max_unified_system_gib=None,
        bema_cpu_offload_allowed=(hw_target != "cpu"),
    )


def validate_bema_cpu_offload_policy(
    target_or_pool: str | BlackwellMemoryPoolSpec | DynamicHardwareMemoryPool,
    *,
    bema_cpu_offload: bool,
) -> bool:
    """Fail-closed guard forbidding ``bema_cpu_offload=True`` on unified-memory GPUs & CPU."""
    offload_b = _require_strict_bool(bema_cpu_offload, "bema_cpu_offload")
    if isinstance(target_or_pool, str):
        spec = get_memory_pool_spec(target_or_pool)
        is_unified = spec.is_unified_memory
        target_name = spec.target
        label = f"{target_or_pool!r} ({spec.target})"
    elif isinstance(target_or_pool, BlackwellMemoryPoolSpec | DynamicHardwareMemoryPool):
        is_unified = target_or_pool.is_unified_memory
        target_name = target_or_pool.target
        label = target_or_pool.target
    else:
        raise TypeError(
            "target_or_pool must be str, BlackwellMemoryPoolSpec, or DynamicHardwareMemoryPool, "
            f"got {type(target_or_pool).__name__}"
        )
    if offload_b and is_unified:
        raise ValueError(
            f"BEMA_CPU_OFFLOAD_FORBIDDEN_UNIFIED_MEMORY: bema_cpu_offload=True is forbidden on "
            f"unified-memory architecture {label}: CPU and GPU share physical LPDDR5X RAM "
            "(saved_bytes=0, +64 MiB ring overhead, and host allocations bypass "
            "set_per_process_memory_fraction)."
        )
    if offload_b and target_name == "cpu":
        raise ValueError(
            f"BEMA_CPU_OFFLOAD_FORBIDDEN_CPU_TARGET: bema_cpu_offload=True is invalid on "
            f"CPU-only target {label}: all tensors already reside in Host RAM (saved_bytes=0)."
        )
    return offload_b


def exact_v15_fullstack_param_count(
    family_id: str,
    width: int,
    *,
    depth: int | None = None,
    multimodal_tier: Literal["DS2", "DS1_MM3"] = "DS2",
    phys_dim: int | None = None,
) -> V15FullStackParamEstimate:
    """Return calibrated V15 full-stack trainable & frozen_shadowed counts for ``F1..F5``."""
    fid = _require_nonempty_id(family_id, "family_id")
    if fid not in V15_FULLSTACK_FAMILY_PARAM_SPECS:
        raise ValueError(
            f"family_id must be one of {tuple(V15_FULLSTACK_FAMILY_PARAM_SPECS)}, got {fid!r}"
        )
    d_int = _require_strict_int(width, "width", min_value=64, max_value=8192)
    if d_int % 4 != 0:
        raise ValueError(f"width must be divisible by 4, got {d_int}")
    tier = _normalize_multimodal_tier(multimodal_tier)
    if depth is None:
        l_int = _V15_CANONICAL_4B_DEPTH[fid] if d_int >= 4160 else V15_CANONICAL_DEFAULT_DEPTH[fid]
    else:
        l_int = _require_strict_int(depth, "depth", min_value=1, max_value=64)
    p_dim = (
        (253 if tier == "DS1_MM3" else 169)
        if phys_dim is None
        else _require_strict_int(phys_dim, "phys_dim", min_value=1)
    )

    spec = V15_FULLSTACK_FAMILY_PARAM_SPECS[fid]
    d_sq = Fraction(d_int * d_int, 1)
    d_lin = Fraction(d_int, 1)
    bb_base = (
        spec["backbone_base_d2_ds1_mm3"] if tier == "DS1_MM3" else spec["backbone_base_d2_ds2"]
    )
    bb_frac = (bb_base + spec["per_layer_d2"] * l_int) * d_sq + (
        spec["phys_d_mult"] * p_dim + l_int
    ) * d_lin
    nat_frac = spec["v15_native_d2"] * d_sq + Fraction(1806, 1) * d_lin
    w3_frac = spec["wave3_d2"] * d_sq + (spec["linear_d"] - Fraction(1848, 1)) * d_lin
    w4_frac = spec["wave4_d2"] * d_sq + Fraction(42, 1) * d_lin
    frz_frac = spec["frozen_d2"] * d_sq + spec["frozen_d1"] * d_lin

    bb_i = int(round(bb_frac))
    nat_i = int(round(nat_frac))
    w3_i = int(round(w3_frac))
    w4_i = int(round(w4_frac))
    trainable_i = bb_i + nat_i + w3_i + w4_i
    frozen_i = int(round(frz_frac))
    return V15FullStackParamEstimate(
        family_id=fid,
        width=d_int,
        depth=l_int,
        multimodal_tier=tier,
        phys_dim=p_dim,
        backbone_params=bb_i,
        v15_native_params=nat_i,
        wave3_params=w3_i,
        wave4_params=w4_i,
        trainable_params=trainable_i,
        frozen_shadowed_params=frozen_i,
        total_resident_params=trainable_i + frozen_i,
    )


def evaluate_v15_fullstack_feasibility(
    family_id: str,
    width: int,
    *,
    depth: int | None = None,
    target: str = "1x_rtx_pro_6000_96g",
    optimizer_mode: str = "sf_muon_wsd_bema_28b",
    multimodal_tier: Literal["DS2", "DS1_MM3"] = "DS2",
    sharding_mode: ShardingMode = "ddp",
    bema_cpu_offload: bool | None = None,
    num_gpus: int | None = None,
    batch_rows: int = 256,
    grad_ckpt: bool = True,
    phys_dim: int | None = None,
    usable_vram_gib: float | int | Fraction | None = None,
    usable_host_ram_gib: float | int | Fraction | None = None,
    meminfo_path: str | Path | None = None,
    host_total_bytes: int | None = None,
    host_available_bytes: int | None = None,
    max_unified_system_gib: float = DEFAULT_MAX_UNIFIED_SYSTEM_GIB,
    forbid_unified_bema_offload: bool = False,
) -> V15FullStackFeasibilityVerdict:
    """Exact-``Fraction`` V15 500M/1B/4B feasibility across unified GB10 vs discrete GPUs.

    Enforces:
      - ``MEM-BUG-02``: calibrated V15 full-stack params + ScheduleFreeMuon 16/20/24/28 B/p
        and discrete ``bema_cpu_offload`` (``20 B/p`` GPU + ``8 B/p`` Host + ``64 MiB`` ring;
        strictly ``0 B`` saved and ``+64 MiB`` net loss on unified ``sm_121``).
      - ``MEM-BUG-03``: ``2x_rtx_pro_6000_192g`` unsharded ``ddp`` strictly caps per-GPU VRAM
        at ``84.0 GiB`` (NEVER ``168 GiB`` flat); ``> 84 GiB`` requires ``fsdp`` / ``zero2`` or
        discrete ``bema_cpu_offload=True``.
      - ``MEM-BUG-05`` / ``MEM-BUG-06``: dynamic ``/proc/meminfo`` headroom & ``+4 B/p``
        ``frozen_shadowed_params`` static VRAM accounting.
    """
    grad_ckpt_b = _require_strict_bool(grad_ckpt, "grad_ckpt")
    forbid_uni_b = _require_strict_bool(forbid_unified_bema_offload, "forbid_unified_bema_offload")
    opt_key = _require_nonempty_id(optimizer_mode, "optimizer_mode")
    if opt_key not in OPTIMIZER_STATE_BYTES_PER_PARAM:
        raise ValueError(
            f"optimizer_mode must be one of {tuple(OPTIMIZER_STATE_BYTES_PER_PARAM)}, "
            f"got {opt_key!r}"
        )
    smode = _normalize_sharding_mode(sharding_mode)
    rows_i = _require_strict_int(batch_rows, "batch_rows", min_value=1)

    pool = resolve_dynamic_memory_pool_spec(
        target,
        num_gpus=num_gpus,
        meminfo_path=meminfo_path,
        host_total_bytes=host_total_bytes,
        host_available_bytes=host_available_bytes,
        max_unified_system_gib=max_unified_system_gib,
    )
    if smode in ("fsdp", "zero2") and pool.num_gpus < 2:
        raise ValueError(
            f"SHARDING_REQUIRES_MULTI_GPU: sharding_mode={smode!r} requires num_gpus >= 2, "
            f"got num_gpus={pool.num_gpus} on target={target!r}"
        )

    vram_bpp_raw, host_bpp_raw = OPTIMIZER_STATE_BYTES_PER_PARAM[opt_key]
    offload_from_mode = opt_key in BEMA_OFFLOAD_OPTIMIZER_MODES
    if bema_cpu_offload is None:
        offload_req = offload_from_mode
    else:
        offload_req = _require_strict_bool(bema_cpu_offload, "bema_cpu_offload")
        if offload_req and not offload_from_mode:
            if vram_bpp_raw in (24, 28):
                # Active WSD+BEMA cooldown (8 B/p BEMA allocated): move 8 B/p BEMA to Host DDR5.
                vram_bpp_raw -= 8
                host_bpp_raw += 8
            # Pre-cooldown (sf_muon_20b, sf_muon_pre_cooldown_20b, sf_muon_mom0_16b) and non-BEMA
            # modes (adamw_16b, muon_12b) allocate 0 BEMA bytes: never fabricate +8 B/p host state.
        elif (not offload_req) and offload_from_mode:
            vram_bpp_raw += 8
            host_bpp_raw -= 8

    if offload_req and forbid_uni_b and (pool.is_unified_memory or pool.target == "cpu"):
        validate_bema_cpu_offload_policy(pool, bema_cpu_offload=True)

    est = exact_v15_fullstack_param_count(
        family_id,
        width,
        depth=depth,
        multimodal_tier=multimodal_tier,
        phys_dim=phys_dim,
    )
    n_tr = est.trainable_params
    n_frz = est.frozen_shadowed_params
    g_cnt = pool.num_gpus

    bema_capable = opt_key in (
        "sf_muon_wsd_bema_28b",
        "sf_muon_bema_cpu_offload",
        "sf_muon_mom0_wsd_bema_24b",
        "sf_muon_mom0_bema_cpu_offload",
    )
    bema_offload_active = offload_req and bema_capable and (host_bpp_raw > 0)
    ring_bytes = (
        Fraction(BEMA_OFFLOAD_PINNED_RING_BYTES, 1)
        if (bema_offload_active and pool.target != "cpu")
        else Fraction(0, 1)
    )

    if pool.is_unified_memory:
        # Unified LPDDR5X: CPU offload saves strictly 0 B (both GPU & host share 1 pool!).
        eff_offload = False
        gpu_bpp_eff = Fraction(vram_bpp_raw + host_bpp_raw, 1)
        saved_bytes = Fraction(0, 1)
        host_offload_bytes = Fraction(0, 1)
        frz_bytes = Fraction(4 * n_frz, 1)
    elif pool.target == "cpu":
        # CPU-only host: all model + optimizer + frozen + activation bytes reside in Host RAM.
        eff_offload = False
        gpu_bpp_eff = Fraction(vram_bpp_raw + host_bpp_raw, 1)
        saved_bytes = Fraction(0, 1)
        host_offload_bytes = Fraction(0, 1)
        frz_bytes = Fraction(4 * n_frz, 1)
    else:
        eff_offload = bema_offload_active
        has_host_offload = host_bpp_raw > 0
        if smode == "ddp":
            gpu_bpp_eff = Fraction(vram_bpp_raw, 1)
            frz_bytes = Fraction(4 * n_frz, 1)
            saved_bytes = Fraction(host_bpp_raw * n_tr, 1) if has_host_offload else Fraction(0, 1)
        elif smode == "zero2":
            # Weights (4 B/p + frozen) replicated; grads + GPU optimizer state sharded by 1/G.
            gpu_bpp_eff = Fraction(4, 1) + Fraction(max(0, vram_bpp_raw - 4), g_cnt)
            frz_bytes = Fraction(4 * n_frz, 1)
            saved_bytes = (
                Fraction(host_bpp_raw * n_tr, g_cnt) if has_host_offload else Fraction(0, 1)
            )
        else:
            # FSDP / ZeRO-3: weights, frozen, grads, and optimizer states sharded by 1/G.
            gpu_bpp_eff = Fraction(vram_bpp_raw, g_cnt)
            frz_bytes = Fraction(4 * n_frz, g_cnt)
            saved_bytes = (
                Fraction(host_bpp_raw * n_tr, g_cnt) if has_host_offload else Fraction(0, 1)
            )
        if has_host_offload:
            # Replicated DDP holds G independent copies on host; sharded FSDP/ZeRO-2 holds 1x
            # total across G ranks (+ G pinned staging rings when BEMA offload is active).
            host_copies = g_cnt if smode == "ddp" else 1
            host_offload_bytes = Fraction(host_copies * host_bpp_raw * n_tr, 1) + g_cnt * ring_bytes
        else:
            host_offload_bytes = Fraction(0, 1)

    static_trainable_bytes = gpu_bpp_eff * n_tr
    per_gpu_static_bytes = static_trainable_bytes + frz_bytes

    # Calibrated Blueprint Sec 2.2 runtime overhead (CUDA ctx + NS-5 workspace + ckpt acts + VMM):
    # 500M (D<=1920): ~2.40 GiB; 1B (D<=2688): ~3.40 GiB; 4B (D>2688): ~5.65 GiB at N=256 ckpt=True.
    act_base_bytes = Fraction(
        rows_i * est.width * (16 + 4 * est.depth) * 4 + rows_i * est.phys_dim * 16 * 4, 1
    )
    act_bytes = act_base_bytes if grad_ckpt_b else act_base_bytes * 12
    if est.width <= 1024:
        ws_gib = Fraction(6, 5)  # 1.20 GiB
    elif est.width <= 1920:
        ws_gib = Fraction(2, 1)  # 2.00 GiB
    elif est.width <= 2688:
        ws_gib = Fraction(57, 20)  # 2.85 GiB
    else:
        ws_gib = Fraction(47, 10)  # 4.70 GiB
    dyn_gib = (act_bytes / _BYTES_PER_GIB + ws_gib) * Fraction(23, 20) + Fraction(1, 50)

    per_gpu_vram_req_gib = (per_gpu_static_bytes + ring_bytes) / _BYTES_PER_GIB + dyn_gib
    per_gpu_vram_limit_gib = (
        pool.per_device_usable_vram_gib
        if usable_vram_gib is None
        else _require_rational(usable_vram_gib, "usable_vram_gib")
    )
    host_limit_gib = (
        pool.usable_host_ram_gib
        if usable_host_ram_gib is None
        else _require_rational(usable_host_ram_gib, "usable_host_ram_gib")
    )
    host_req_gib = (
        per_gpu_vram_req_gib if pool.target == "cpu" else (host_offload_bytes / _BYTES_PER_GIB)
    )

    recs: list[str] = []
    if pool.is_unified_memory:
        unified_req_gib: Fraction | None = per_gpu_vram_req_gib
        unified_limit_gib: Fraction | None = per_gpu_vram_limit_gib
        if offload_req:
            feasible = False
            bottleneck: Literal["vram", "host_ram", "unified_memory", "none"] = "unified_memory"
            recs.append(
                "BEMA_CPU_OFFLOAD_FORBIDDEN_UNIFIED_MEMORY: disable bema_cpu_offload on unified "
                "sm_121 (saved_bytes=0; host allocations bypass set_per_process_memory_fraction)"
            )
            if unified_req_gib > unified_limit_gib:
                recs.append(
                    "unified_memory_cap_exceeded (use muon_momentum=0.0 [24 B/p] or reduce width)"
                )
        elif unified_req_gib <= unified_limit_gib:
            feasible = True
            bottleneck = "none"
        else:
            feasible = False
            bottleneck = "unified_memory"
            recs.append(
                "unified_memory_cap_exceeded (CPU offload saves 0 B on sm_121; use "
                "muon_momentum=0.0 [24 B/p] or reduce width/depth)"
            )
    elif pool.target == "cpu":
        unified_req_gib = None
        unified_limit_gib = None
        if offload_req:
            feasible = False
            bottleneck = "host_ram"
            recs.append(
                "BEMA_CPU_OFFLOAD_FORBIDDEN_CPU_TARGET: bema_cpu_offload=True is invalid on "
                "CPU-only target (all tensors reside in Host RAM, saved_bytes=0)"
            )
            if host_req_gib > host_limit_gib:
                recs.append(
                    "insufficient_host_ram_for_cpu_execution (reduce width/depth or use GPU)"
                )
        elif host_req_gib > host_limit_gib:
            feasible = False
            bottleneck = "host_ram"
            recs.append("insufficient_host_ram_for_cpu_execution (reduce width/depth or use GPU)")
        else:
            feasible = True
            bottleneck = "none"
    else:
        unified_req_gib = None
        unified_limit_gib = None
        if per_gpu_vram_req_gib > per_gpu_vram_limit_gib:
            feasible = False
            bottleneck = "vram"
            if not eff_offload:
                recs.append("enable_bema_cpu_offload (discrete GPU only: saves 8 B/p VRAM)")
            if smode == "ddp" and pool.num_gpus >= 2:
                recs.append("enable_sharding (set sharding_mode='fsdp' or 'zero2' across 2 GPUs)")
            recs.append("downgrade_width_or_use_muon_momentum_zero")
        elif host_req_gib > host_limit_gib:
            feasible = False
            bottleneck = "host_ram"
            recs.append("insufficient_host_ram_for_bema_offload (increase host DDR5 or use FSDP)")
        else:
            feasible = True
            bottleneck = "none"

    return V15FullStackFeasibilityVerdict(
        family_id=est.family_id,
        width=est.width,
        depth=est.depth,
        multimodal_tier=est.multimodal_tier,
        target=pool.target,
        tier_id=pool.tier_id,
        num_gpus=pool.num_gpus,
        sharding_mode=smode,
        optimizer_mode=opt_key,
        bema_cpu_offload_requested=offload_req,
        bema_cpu_offload_effective=eff_offload,
        is_unified_memory=pool.is_unified_memory,
        trainable_params=n_tr,
        frozen_shadowed_params=n_frz,
        total_resident_params=est.total_resident_params,
        feasible=feasible,
        per_gpu_static_vram_bytes_exact=per_gpu_static_bytes,
        frozen_static_vram_bytes_exact=frz_bytes,
        bema_pinned_ring_bytes_exact=ring_bytes,
        host_offload_bytes_exact=host_offload_bytes,
        cpu_offload_vram_saved_bytes_exact=saved_bytes,
        per_gpu_vram_req_gib_exact=per_gpu_vram_req_gib,
        per_gpu_vram_limit_gib_exact=per_gpu_vram_limit_gib,
        host_req_gib_exact=host_req_gib,
        host_limit_gib_exact=host_limit_gib,
        unified_req_gib_exact=unified_req_gib,
        unified_limit_gib_exact=unified_limit_gib,
        bottleneck_resource=bottleneck,
        remediations=tuple(recs),
    )


# ---------------------------------------------------------------------------
# Strict Pure IEEE-754 FP32 Enforcement (All 9 PyTorch 2.14+ Knobs, #1934)
# ---------------------------------------------------------------------------


def _iter_fp32_precision_nodes() -> tuple[tuple[str, Any], ...]:
    """Return all 9 PyTorch 2.14+ ``fp32_precision`` backend nodes without ``hasattr``."""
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


def read_fp32_precision_knobs() -> dict[str, str | None]:
    """Read all 9 PyTorch 2.14+ ``fp32_precision`` knobs safely (never calls ``hasattr``)."""
    result: dict[str, str | None] = {}
    for label, node in _iter_fp32_precision_nodes():
        if node is None:
            result[label] = None
            continue
        try:
            val = getattr(node, "fp32_precision", None)
        except (AttributeError, RuntimeError):
            val = None
        result[label] = None if val is None else str(val)
    return result


def enforce_strict_ieee_fp32_knobs(
    *, enforce_deterministic: bool = False, fill_uninitialized_memory: bool = True
) -> dict[str, str | None]:
    """Set legacy CUDA/cuDNN TF32 flags off and all 9 ``fp32_precision`` knobs to ``'ieee'``.

    Follows the 3-step PyTorch 2.14+ transition (``'none'`` -> legacy ``allow_tf32=False`` /
    ``'highest'`` -> ``'ieee'``) so subsequent legacy reads never hit mixed-API ``RuntimeError``.
    Never calls ``hasattr`` on ``ContextProp`` and never writes ``mkldnn.allow_tf32`` (avoiding
    Intel-XPU ``UserWarning`` under ``pytest -W error``).
    Optional ``enforce_deterministic=True`` closes Wave-5 ``W5-BUG-03`` (CUDA backward drift at
    ``D >= 512``) while preserving explicit control over ``fill_uninitialized_memory``.
    """
    if torch.get_default_dtype() not in (torch.float32, torch.float64):
        torch.set_default_dtype(torch.float32)

    nodes = _iter_fp32_precision_nodes()
    for _label, node in nodes:
        if node is None:
            continue
        try:
            node.fp32_precision = "none"
        except (AttributeError, RuntimeError):
            pass

    set_mp = getattr(torch, "set_float32_matmul_precision", None)
    if callable(set_mp):
        try:
            set_mp("highest")
        except RuntimeError:
            pass

    node_map = dict(nodes)
    matmul_be = node_map.get("cuda.matmul")
    if matmul_be is not None:
        try:
            matmul_be.allow_tf32 = False
        except (AttributeError, RuntimeError):
            pass
    cudnn_be = node_map.get("cudnn")
    if cudnn_be is not None:
        try:
            cudnn_be.allow_tf32 = False
        except (AttributeError, RuntimeError):
            pass

    for _label, node in nodes:
        if node is None:
            continue
        try:
            node.fp32_precision = "ieee"
        except (AttributeError, RuntimeError):
            pass

    if bool(enforce_deterministic):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        use_det = getattr(torch, "use_deterministic_algorithms", None)
        if callable(use_det):
            use_det(True, warn_only=True)
        det_mod = getattr(torch.utils, "deterministic", None)
        if det_mod is not None and getattr(det_mod, "fill_uninitialized_memory", None) is not None:
            det_mod.fill_uninitialized_memory = bool(fill_uninitialized_memory)
        cuda_be = getattr(torch.backends, "cuda", None)
        if cuda_be is not None:
            for fn_name, val in (
                ("enable_mem_efficient_sdp", False),
                ("enable_flash_sdp", False),
                ("enable_math_sdp", True),
            ):
                fn = getattr(cuda_be, fn_name, None)
                if callable(fn):
                    try:
                        fn(val)
                    except RuntimeError:
                        pass

    return read_fp32_precision_knobs()


def assert_strict_ieee_fp32_runtime_policy(
    *,
    require_explicit_ieee: bool = False,
    device: torch.device | None = None,
) -> dict[str, str]:
    """Fail closed on active autocast, TF32/BF16 across all 9 PyTorch 2.14+ knobs, or sub-FP32.

    When ``require_explicit_ieee=True``, delegates to ``assert_strict_ieee_fp32_knobs()``. When
    ``False``, accepts ``'ieee'`` and ``'none'`` while rejecting ``'tf32'``/``'bf16'``/``'fp16'``,
    ``allow_tf32=True``, non-``'highest'`` matmul precision, sub-FP32 default dtype, and active
    CPU/CUDA/device autocast. Zero ``hasattr`` on ``ContextProp`` and zero CUDA syncs.
    """
    if require_explicit_ieee:
        return assert_strict_ieee_fp32_knobs()

    violations: list[str] = []
    is_ac = getattr(torch, "is_autocast_enabled", None)
    if callable(is_ac):
        ac_devs: list[str] = ["cuda", "cpu"]
        if device is not None and device.type not in ("cuda", "cpu"):
            ac_devs.append(device.type)
        for ac_dev in ac_devs:
            try:
                if bool(is_ac(ac_dev)):
                    violations.append(f"torch.is_autocast_enabled({ac_dev!r})=True (forbidden)")
            except RuntimeError:
                pass

    default_dt = torch.get_default_dtype()
    if default_dt not in (torch.float32, torch.float64):
        violations.append(
            f"torch default dtype={default_dt} (expected torch.float32 or torch.float64)"
        )

    nodes = _iter_fp32_precision_nodes()
    knob_vals: dict[str, str] = {}
    for label, node in nodes:
        fqn = "torch.backends" if label == "backends" else f"torch.backends.{label}"
        if node is None:
            continue
        try:
            prec = getattr(node, "fp32_precision", None)
        except (AttributeError, RuntimeError) as exc:
            violations.append(f"{fqn}.fp32_precision mixed-API error: {exc}")
            continue
        if prec is None:
            continue
        prec_l = str(prec).lower()
        knob_vals[label] = prec_l
        if prec_l not in ("ieee", "none"):
            extra = " (cudnn.allow_tf32)" if label.startswith("cudnn") else ""
            violations.append(
                f"{fqn}.fp32_precision={prec!r} forbidden{extra} (expected 'ieee' or 'none')"
            )

    get_mp = getattr(torch, "get_float32_matmul_precision", None)
    if callable(get_mp):
        try:
            mp = str(get_mp())
            if mp != "highest":
                violations.append(f"torch.get_float32_matmul_precision()={mp!r} != 'highest'")
        except RuntimeError as exc:
            if knob_vals.get("cuda.matmul") != "ieee":
                violations.append(f"float32_matmul_precision mixed-API error: {exc}")

    node_map = dict(nodes)
    matmul_be = node_map.get("cuda.matmul")
    if matmul_be is not None:
        try:
            if getattr(matmul_be, "allow_tf32", False) is True:
                violations.append("torch.backends.cuda.matmul.allow_tf32=True (expected False)")
        except (AttributeError, RuntimeError) as exc:
            if knob_vals.get("cuda.matmul") != "ieee":
                violations.append(f"cuda.matmul.allow_tf32 mixed-API error: {exc}")

    cudnn_be = node_map.get("cudnn")
    cudnn_all_ieee = (
        knob_vals.get("cudnn") == "ieee"
        and knob_vals.get("cudnn.conv") == "ieee"
        and knob_vals.get("cudnn.rnn") == "ieee"
    )
    if cudnn_be is not None and not cudnn_all_ieee:
        try:
            if getattr(cudnn_be, "allow_tf32", False) is True:
                violations.append("torch.backends.cudnn.allow_tf32=True (expected False)")
        except (AttributeError, RuntimeError) as exc:
            violations.append(f"cudnn.allow_tf32 mixed-API error: {exc}")

    mkldnn_be = node_map.get("mkldnn")
    mkldnn_all_ieee = (
        knob_vals.get("mkldnn") == "ieee"
        and knob_vals.get("mkldnn.matmul") == "ieee"
        and knob_vals.get("mkldnn.conv") == "ieee"
        and knob_vals.get("mkldnn.rnn") == "ieee"
    )
    if mkldnn_be is not None and not mkldnn_all_ieee:
        try:
            if getattr(mkldnn_be, "allow_tf32", None) is True:
                violations.append("torch.backends.mkldnn.allow_tf32=True (expected not True)")
        except (AttributeError, RuntimeError) as exc:
            violations.append(f"mkldnn.allow_tf32 mixed-API error: {exc}")

    if violations:
        raise StrictFP32ViolationError(
            "STRICT_FP32_POLICY_VIOLATION (#1934): " + "; ".join(violations),
            violations=violations,
        )
    return knob_vals


class _StrictIEEEFP32BackwardGuardFn(torch.autograd.Function):
    """Identity pass-through enforcing strict IEEE FP32/FP64 during autograd backward."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, require_explicit_ieee: bool) -> torch.Tensor:
        ctx.require_explicit_ieee = require_explicit_ieee
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        assert_strict_ieee_fp32_runtime_policy(
            require_explicit_ieee=bool(ctx.require_explicit_ieee),
            device=grad_output.device,
        )
        if grad_output.dtype not in (torch.float32, torch.float64):
            raise TypeError(
                f"STRICT_FP32_POLICY_VIOLATION (#1934): backward grad dtype {grad_output.dtype} "
                "forbidden; expected torch.float32 or torch.float64"
            )
        return grad_output, None


def attach_strict_ieee_fp32_backward_guard(
    tensor: torch.Tensor,
    *,
    require_explicit_ieee: bool = False,
) -> torch.Tensor:
    """Attach backward-pass `#1934` strict IEEE FP32/FP64 guard when autograd tracks ``tensor``."""
    if torch.is_grad_enabled() and tensor.requires_grad and tensor.is_floating_point():
        guarded: torch.Tensor = _StrictIEEEFP32BackwardGuardFn.apply(tensor, require_explicit_ieee)
        return guarded
    return tensor


def assert_strict_ieee_fp32_knobs() -> dict[str, str]:
    """Assert ALL 9 PyTorch 2.14+ ``fp32_precision`` knobs are ``'ieee'`` and autocast is off.

    Never invokes ``hasattr`` on ``ContextProp`` and performs zero CUDA host-device syncs.
    Raises ``StrictFP32ViolationError`` (subclass of ``RuntimeError``) on any drift.
    """
    violations: list[str] = []
    nodes = _iter_fp32_precision_nodes()
    knob_vals: dict[str, str] = {}

    for label, node in nodes:
        fqn = "torch.backends" if label == "backends" else f"torch.backends.{label}"
        if node is None:
            violations.append(f"{fqn} is unavailable (None)")
            continue
        try:
            prec = getattr(node, "fp32_precision", None)
        except (AttributeError, RuntimeError) as exc:
            violations.append(f"{fqn}.fp32_precision error: {exc}")
            continue
        if prec is None:
            violations.append(f"{fqn}.fp32_precision is None (expected 'ieee')")
            continue
        prec_l = str(prec).lower()
        knob_vals[label] = prec_l
        if prec_l != "ieee":
            violations.append(f"{fqn}.fp32_precision={prec!r} (expected 'ieee')")

    get_mp = getattr(torch, "get_float32_matmul_precision", None)
    if callable(get_mp):
        try:
            mp = str(get_mp())
            if mp != "highest":
                violations.append(f"torch.get_float32_matmul_precision()={mp!r} != 'highest'")
        except RuntimeError as exc:
            if knob_vals.get("cuda.matmul") != "ieee":
                violations.append(f"float32_matmul_precision mixed-API error: {exc}")

    node_map = dict(nodes)
    matmul_be = node_map.get("cuda.matmul")
    if matmul_be is not None:
        try:
            if getattr(matmul_be, "allow_tf32", False) is True:
                violations.append("torch.backends.cuda.matmul.allow_tf32=True (expected False)")
        except (AttributeError, RuntimeError) as exc:
            if knob_vals.get("cuda.matmul") != "ieee":
                violations.append(f"cuda.matmul.allow_tf32 mixed-API error: {exc}")

    cudnn_be = node_map.get("cudnn")
    cudnn_all_ieee = (
        knob_vals.get("cudnn") == "ieee"
        and knob_vals.get("cudnn.conv") == "ieee"
        and knob_vals.get("cudnn.rnn") == "ieee"
    )
    if cudnn_be is not None:
        try:
            if getattr(cudnn_be, "allow_tf32", False) is True:
                violations.append("torch.backends.cudnn.allow_tf32=True (expected False)")
        except (AttributeError, RuntimeError) as exc:
            if not cudnn_all_ieee:
                violations.append(f"cudnn.allow_tf32 mixed-API error: {exc}")

    mkldnn_be = node_map.get("mkldnn")
    mkldnn_all_ieee = (
        knob_vals.get("mkldnn") == "ieee"
        and knob_vals.get("mkldnn.matmul") == "ieee"
        and knob_vals.get("mkldnn.conv") == "ieee"
        and knob_vals.get("mkldnn.rnn") == "ieee"
    )
    if mkldnn_be is not None:
        try:
            if getattr(mkldnn_be, "allow_tf32", None) is True:
                violations.append("torch.backends.mkldnn.allow_tf32=True (expected not True)")
        except (AttributeError, RuntimeError) as exc:
            if not mkldnn_all_ieee:
                violations.append(f"mkldnn.allow_tf32 mixed-API error: {exc}")

    default_dt = torch.get_default_dtype()
    if default_dt not in (torch.float32, torch.float64):
        violations.append(
            f"torch.get_default_dtype()={default_dt} (expected torch.float32 or torch.float64)"
        )

    is_ac = getattr(torch, "is_autocast_enabled", None)
    if callable(is_ac):
        for ac_dev in ("cuda", "cpu"):
            try:
                if bool(is_ac(ac_dev)):
                    violations.append(f"torch.is_autocast_enabled({ac_dev!r})=True (forbidden)")
            except RuntimeError:
                pass

    if violations:
        raise StrictFP32ViolationError(
            "STRICT_FP32_POLICY_VIOLATION: " + "; ".join(violations),
            violations=violations,
        )
    return knob_vals


@contextlib.contextmanager
def strict_ieee_fp32_guard() -> Iterator[dict[str, str]]:
    """Scoped context setting all 9 ``fp32_precision`` knobs to ``'ieee'`` and restoring on exit."""
    prev_knobs = read_fp32_precision_knobs()
    prev_default_dtype = torch.get_default_dtype()
    prev_mp: str | None = None
    get_mp = getattr(torch, "get_float32_matmul_precision", None)
    if callable(get_mp):
        try:
            prev_mp = str(get_mp())
        except RuntimeError:
            prev_mp = None

    node_map = dict(_iter_fp32_precision_nodes())
    prev_matmul_tf32: bool | None = None
    matmul_be = node_map.get("cuda.matmul")
    if matmul_be is not None:
        try:
            v = getattr(matmul_be, "allow_tf32", None)
            if type(v) is bool:
                prev_matmul_tf32 = v
        except (AttributeError, RuntimeError):
            prev_matmul_tf32 = None

    prev_cudnn_tf32: bool | None = None
    cudnn_be = node_map.get("cudnn")
    if cudnn_be is not None:
        try:
            v = getattr(cudnn_be, "allow_tf32", None)
            if type(v) is bool:
                prev_cudnn_tf32 = v
        except (AttributeError, RuntimeError):
            prev_cudnn_tf32 = None

    try:
        enforce_strict_ieee_fp32_knobs()
        with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False):
            verified = assert_strict_ieee_fp32_knobs()
            yield verified
    finally:
        set_mp = getattr(torch, "set_float32_matmul_precision", None)
        if prev_mp is not None and callable(set_mp):
            try:
                set_mp(prev_mp)
            except RuntimeError:
                pass
        if matmul_be is not None and prev_matmul_tf32 is not None:
            try:
                matmul_be.allow_tf32 = prev_matmul_tf32
            except (AttributeError, RuntimeError):
                pass
        if cudnn_be is not None and prev_cudnn_tf32 is not None:
            try:
                cudnn_be.allow_tf32 = prev_cudnn_tf32
            except (AttributeError, RuntimeError):
                pass
        for label, node in _iter_fp32_precision_nodes():
            kval = prev_knobs.get(label)
            if node is None or kval is None:
                continue
            try:
                node.fp32_precision = kval
            except (AttributeError, RuntimeError):
                pass
        torch.set_default_dtype(prev_default_dtype)


def validate_strict_fp32_tensor(
    tensor: Any,
    name: str = "tensor",
    *,
    allow_float64: bool = False,
    allow_auxiliary_int_bool: bool = True,
    require_contiguous: bool = False,
) -> torch.Tensor:
    """Validate that ``tensor`` uses strictly allowlisted Pure IEEE ``FP32`` dtype & strided layout.

    Rejects ``bf16``, ``fp16``, all ``float8_*``, all ``float4_*``, all ``complex*``, all ``uint*``,
    quantized/bits dtypes, and non-strided layouts by strict allowlist.
    """
    allow_f64 = _require_strict_bool(allow_float64, "allow_float64")
    allow_aux = _require_strict_bool(allow_auxiliary_int_bool, "allow_auxiliary_int_bool")
    req_contig = _require_strict_bool(require_contiguous, "require_contiguous")
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be torch.Tensor, got {type(tensor).__name__}")
    if bool(getattr(tensor, "is_nested", False)):
        raise CUDAGraphContractError(
            f"PRECISION_POLICY_VIOLATION: {name} must not be a nested tensor"
        )
    if tensor.layout != torch.strided:
        raise CUDAGraphContractError(
            f"PRECISION_POLICY_VIOLATION: {name} must have torch.strided layout, "
            f"got {tensor.layout}"
        )
    dt = tensor.dtype
    is_allowed_float = dt == torch.float32 or (allow_f64 and dt == torch.float64)
    is_allowed_aux = allow_aux and dt in _ALLOWED_AUX_TORCH_DTYPES
    if not (is_allowed_float or is_allowed_aux):
        allowed_desc = "torch.float32" + ("/torch.float64" if allow_f64 else "")
        if allow_aux:
            allowed_desc += " or signed int8..int64/bool"
        raise TypeError(
            f"PRECISION_POLICY_VIOLATION: {name} has forbidden dtype {dt}; "
            f"expected strictly {allowed_desc} (zero bf16/fp16/fp8/fp4/complex/uint)"
        )
    if req_contig and not tensor.is_contiguous():
        raise CUDAGraphContractError(
            f"NON_CONTIGUOUS_TENSOR: {name} must be contiguous, "
            f"got shape={tuple(tensor.shape)} stride={tuple(tensor.stride())}"
        )
    return tensor


# ---------------------------------------------------------------------------
# 1. Exact Rational OOM-Proof Concurrency & Dynamic MPS Planner
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ConcurrencyJobSpec:
    """Immutable resource envelope preserving exact ``Fraction`` values alongside FP64 views."""

    job_id: str
    peak_vram_gib: float | int | Fraction
    worker_private_ram_gib: float | int | Fraction = 1.0
    estimated_duration_s: float | int | Fraction = 60.0
    width: int | None = None
    grad_ckpt: bool = False
    microbatch_size: int = 1
    family_id: str | None = None
    peak_vram_exact: Fraction = field(init=False, repr=False)
    worker_private_ram_exact: Fraction = field(init=False, repr=False)
    estimated_duration_exact: Fraction = field(init=False, repr=False)

    def __post_init__(self) -> None:
        _require_nonempty_id(self.job_id, "job_id")
        v_frac = _require_rational(self.peak_vram_gib, f"{self.job_id}.peak_vram_gib")
        r_frac = _require_rational(
            self.worker_private_ram_gib,
            f"{self.job_id}.worker_private_ram_gib",
            allow_zero=True,
        )
        d_frac = _require_rational(
            self.estimated_duration_s,
            f"{self.job_id}.estimated_duration_s",
        )
        object.__setattr__(self, "peak_vram_exact", v_frac)
        object.__setattr__(self, "worker_private_ram_exact", r_frac)
        object.__setattr__(self, "estimated_duration_exact", d_frac)
        object.__setattr__(self, "peak_vram_gib", _ceil_fp64_or_inf(v_frac))
        object.__setattr__(self, "worker_private_ram_gib", _ceil_fp64_or_inf(r_frac))
        object.__setattr__(self, "estimated_duration_s", _ceil_fp64_or_inf(d_frac))
        if self.width is not None:
            w_i = _require_strict_int(self.width, f"{self.job_id}.width", min_value=1)
            object.__setattr__(self, "width", w_i)
        _require_strict_bool(self.grad_ckpt, f"{self.job_id}.grad_ckpt")
        mb_i = _require_strict_int(
            self.microbatch_size, f"{self.job_id}.microbatch_size", min_value=1
        )
        object.__setattr__(self, "microbatch_size", mb_i)
        if self.family_id is not None:
            _require_nonempty_id(self.family_id, f"{self.job_id}.family_id")


@dataclass(frozen=True, slots=True)
class WorkerSlotAssignment:
    """Immutable per-worker slot allocation inside a proven OOM-free wave."""

    job: ConcurrencyJobSpec
    slot_index: int
    wave_index: int
    sm_active_thread_pct: int
    mps_enabled: bool
    pin_memory: bool
    slot_vram_budget_gib: float
    memory_fraction: float
    env_vars: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class OOMProofCertificate:
    """Cryptographically hashed exact-rational OOM-freedom certificate for one wave.

    Float views use conservative interval rounding: required amounts round UP (``_ceil_fp64``)
    and usable capacities / headrooms round DOWN (``_floor_fp64``). For non-dyadic ``Fraction``
    capacities at an exact tie (``headroom == 0``), refer to ``exact_proof_fractions`` for exact
    ``num/den`` equality.
    """

    target: HardwareTarget
    policy: ConcurrencyPolicy
    is_unified_memory: bool
    wave_index: int
    worker_count: int
    safety_mult: float
    shared_slab_gib: float
    cuda_ctx_overhead_gib: float
    allocator_reserve_gib: float
    total_vram_required_gib: float
    usable_vram_gib: float
    vram_headroom_gib: float
    total_host_ram_required_gib: float
    usable_host_ram_gib: float
    host_ram_headroom_gib: float
    total_unified_required_gib: float | None
    usable_unified_gib: float | None
    unified_headroom_gib: float | None
    sm_pct_per_worker: int
    sm_pct_sum: int
    pin_memory_allowed: bool
    exact_proof_fractions: Mapping[str, str]
    proven_oom_free: Literal[True]
    certificate_sha256: str


@dataclass(frozen=True, slots=True)
class PlannedWave:
    """One concurrent wave of worker assignments backed by an ``OOMProofCertificate``."""

    wave_index: int
    assignments: tuple[WorkerSlotAssignment, ...]
    estimated_wave_duration_s: float
    certificate: OOMProofCertificate


@dataclass(frozen=True, slots=True)
class ConcurrencyPlan:
    """Homogeneous OOM-proof concurrency plan for ``W`` identical workers."""

    target: HardwareTarget
    policy: ConcurrencyPolicy
    max_safe_workers: int
    policy_worker_cap: int
    sm_active_thread_pct: int
    mps_enabled: bool
    pin_memory: bool
    slot_vram_budget_gib: float
    memory_fraction: float
    env_vars: Mapping[str, str]
    certificate: OOMProofCertificate
    bottleneck_resource: Literal["vram", "host_ram", "unified_memory", "policy_cap"]


@dataclass(frozen=True, slots=True)
class WaveSchedulePlan:
    """Deterministic greedy-LPT multi-wave schedule where every wave is proven OOM-free."""

    target: HardwareTarget
    policy: ConcurrencyPolicy
    total_jobs: int
    total_waves: int
    max_wave_width: int
    waves: tuple[PlannedWave, ...]
    serial_duration_s: float
    makespan_s: float
    estimated_speedup: float
    all_certificates_verified: Literal[True]
    schedule_sha256: str


@dataclass(frozen=True, slots=True)
class _ResolvedBudgetParams:
    spec: BlackwellMemoryPoolSpec
    policy: ConcurrencyPolicy
    safety_mult: Fraction
    shared_slab_gib: Fraction
    cuda_ctx_overhead_gib: Fraction
    allocator_reserve_gib: Fraction
    usable_vram_gib: Fraction
    usable_host_ram_gib: Fraction
    policy_worker_cap: int


def _resolve_budget_params(
    *,
    target: str,
    policy: ConcurrencyPolicy,
    shared_slab_gib: float | int | Fraction,
    safety_mult: float | int | Fraction | None,
    cuda_ctx_overhead_gib: float | int | Fraction | None,
    allocator_reserve_gib: float | int | Fraction | None,
    usable_vram_gib: float | int | Fraction | None,
    usable_host_ram_gib: float | int | Fraction | None,
    max_workers: int | None,
) -> _ResolvedBudgetParams:
    spec = get_memory_pool_spec(target)
    pol = _normalize_policy(policy)

    slab_f = _require_rational(shared_slab_gib, "shared_slab_gib", allow_zero=True)
    sm_f = (
        spec.default_safety_mult
        if safety_mult is None
        else _require_rational(safety_mult, "safety_mult")
    )
    if sm_f < spec.min_safety_mult:
        raise ValueError(
            f"SAFETY_MULT_TOO_LOW: target={spec.target!r} requires safety_mult >= "
            f"{_ceil_fp64_or_inf(spec.min_safety_mult)} ({_safe_frac_str(spec.min_safety_mult)}), "
            f"got {_safe_repr(sm_f)}"
        )

    ctx_f = (
        spec.default_cuda_ctx_overhead_gib
        if cuda_ctx_overhead_gib is None
        else _require_rational(cuda_ctx_overhead_gib, "cuda_ctx_overhead_gib", allow_zero=True)
    )
    res_f = (
        spec.default_allocator_reserve_gib
        if allocator_reserve_gib is None
        else _require_rational(allocator_reserve_gib, "allocator_reserve_gib", allow_zero=True)
    )

    if spec.target == "cpu":
        v_cap = (
            Fraction(0, 1)
            if usable_vram_gib is None
            else _require_rational(usable_vram_gib, "usable_vram_gib", allow_zero=True)
        )
        if v_cap != 0:
            raise ValueError(
                f"cpu target cannot have non-zero usable_vram_gib={_ceil_fp64_or_inf(v_cap)}"
            )
        max_safe_host = spec.total_host_ram_gib - spec.min_host_os_headroom_gib
        h_cap = (
            spec.usable_host_ram_gib
            if usable_host_ram_gib is None
            else _require_rational(usable_host_ram_gib, "usable_host_ram_gib")
        )
        if h_cap > max_safe_host:
            raise ValueError(
                f"HOST_RAM_HEADROOM_VIOLATION: target='cpu' has "
                f"{_floor_fp64(spec.total_host_ram_gib):.1f} GiB host RAM and MUST reserve >= "
                f"{_ceil_fp64(spec.min_host_os_headroom_gib):.1f} GiB OS headroom "
                f"(usable_host_ram_gib <= {_floor_fp64(max_safe_host):.1f} GiB, "
                f"got {_ceil_fp64_or_inf(h_cap):.3f})"
            )
    elif spec.is_unified_memory:
        v_cap = (
            spec.usable_vram_gib
            if usable_vram_gib is None
            else _require_rational(usable_vram_gib, "usable_vram_gib")
        )
        max_safe_unified = min(
            spec.usable_vram_gib,
            spec.total_vram_gib - spec.min_os_headroom_gib,
        )
        if v_cap > max_safe_unified:
            raise ValueError(
                f"UNIFIED_OS_HEADROOM_VIOLATION: target={spec.target!r} has "
                f"{_floor_fp64(spec.total_vram_gib):.2f} GiB unified LPDDR5X and MUST reserve >= "
                f"{_ceil_fp64(spec.min_os_headroom_gib):.1f} GiB OS headroom "
                f"(usable_vram_gib <= {_floor_fp64(max_safe_unified):.1f} GiB, "
                f"got {_ceil_fp64_or_inf(v_cap):.3f})"
            )
        if usable_host_ram_gib is not None:
            h_override = _require_rational(usable_host_ram_gib, "usable_host_ram_gib")
            if h_override > max_safe_unified:
                raise ValueError(
                    f"UNIFIED_OS_HEADROOM_VIOLATION: "
                    f"usable_host_ram_gib={_ceil_fp64_or_inf(h_override):.3f} "
                    f"exceeds unified safe cap {_floor_fp64(max_safe_unified):.1f} GiB"
                )
            v_cap = min(v_cap, h_override)
        h_cap = v_cap
    else:
        max_safe_vram = spec.total_vram_gib - spec.min_os_headroom_gib
        v_cap = (
            spec.usable_vram_gib
            if usable_vram_gib is None
            else _require_rational(usable_vram_gib, "usable_vram_gib")
        )
        if v_cap > max_safe_vram:
            raise ValueError(
                f"VRAM_HEADROOM_VIOLATION: target={spec.target!r} has "
                f"{_floor_fp64(spec.total_vram_gib):.1f} GiB VRAM and MUST reserve >= "
                f"{_ceil_fp64(spec.min_os_headroom_gib):.1f} GiB driver/allocator headroom "
                f"(usable_vram_gib <= {_floor_fp64(max_safe_vram):.1f} GiB, "
                f"got {_ceil_fp64_or_inf(v_cap):.3f})"
            )
        max_safe_host = spec.total_host_ram_gib - spec.min_host_os_headroom_gib
        h_cap = (
            spec.usable_host_ram_gib
            if usable_host_ram_gib is None
            else _require_rational(usable_host_ram_gib, "usable_host_ram_gib")
        )
        if h_cap > max_safe_host:
            raise ValueError(
                f"HOST_RAM_HEADROOM_VIOLATION: target={spec.target!r} has "
                f"{_floor_fp64(spec.total_host_ram_gib):.1f} GiB host RAM and MUST reserve >= "
                f"{_ceil_fp64(spec.min_host_os_headroom_gib):.1f} GiB OS headroom "
                f"(usable_host_ram_gib <= {_floor_fp64(max_safe_host):.1f} GiB, "
                f"got {_ceil_fp64_or_inf(h_cap):.3f})"
            )

    pol_ceiling = (
        spec.rung3_max_workers if pol == "rung3_strict_cap2" else spec.dynamic_mps_max_workers
    )
    if max_workers is not None:
        mw = _require_strict_int(max_workers, "max_workers", min_value=1)
        if mw > pol_ceiling:
            raise ValueError(
                f"POLICY_WORKER_CAP_EXCEEDED: max_workers={mw} exceeds ceiling {pol_ceiling} "
                f"for target={spec.target!r} under policy={pol!r}"
            )
        worker_cap = mw
    else:
        worker_cap = pol_ceiling

    return _ResolvedBudgetParams(
        spec=spec,
        policy=pol,
        safety_mult=sm_f,
        shared_slab_gib=slab_f,
        cuda_ctx_overhead_gib=ctx_f,
        allocator_reserve_gib=res_f,
        usable_vram_gib=v_cap,
        usable_host_ram_gib=h_cap,
        policy_worker_cap=worker_cap,
    )


def _recommend_remediations(
    *,
    job: ConcurrencyJobSpec,
    params: _ResolvedBudgetParams,
    pool_name: str,
    available_for_job_raw_gib: Fraction,
) -> tuple[str, ...]:
    recs: list[str] = []
    if not job.grad_ckpt:
        recs.append(
            f"enable_grad_ckpt (reduces activations by ~"
            f"{float((1 - _SELECTIVE_CKPT_ACT_FACTOR) * 100):.1f}% via Wave-7I factor 0.547)"
        )
    v_job = job.peak_vram_exact
    if available_for_job_raw_gib > 0 and v_job > 0:
        ratio = v_job / available_for_job_raw_gib
        raw_split = max(2, math.ceil(ratio))
        if raw_split > (1 << 30):
            recs.append(
                f"microbatch_split=>=2^30 (infeasible_via_splitting_alone; "
                f"current microbatch_size={job.microbatch_size})"
            )
        else:
            pow2_split = 1 << (raw_split - 1).bit_length()
            recs.append(
                f"microbatch_split={pow2_split} (current microbatch_size={job.microbatch_size})"
            )
    else:
        recs.append(
            "microbatch_split=2 (and reduce shared_slab_gib / cuda_ctx_overhead_gib / "
            "allocator_reserve_gib before scheduling)"
        )

    if job.width is not None:
        smaller = [w for w in CANONICAL_WIDTH_LADDER if w < job.width]
        if smaller:
            picked = smaller[0]
            if available_for_job_raw_gib > 0 and v_job > 0:
                scale_sq = available_for_job_raw_gib / v_job
                for cand in reversed(smaller):
                    if Fraction(cand * cand, job.width * job.width) <= scale_sq:
                        picked = cand
                        break
            recs.append(f"downgrade_width={picked} (from width={job.width})")
        else:
            recs.append(f"downgrade_width=min_rung (width={job.width} already <= 128)")
    else:
        recs.append("downgrade_width (step down one rung on CANONICAL_WIDTH_LADDER)")

    slab_disp = _ceil_fp64_or_inf(params.shared_slab_gib)
    if pool_name == "unified_memory":
        recs.append(
            "reduce_unified_host_overhead (keep pin_memory=False; stream shared_slab_gib "
            f"={slab_disp:.2f} GiB in smaller mmap chunks)"
        )
    elif pool_name == "host_ram":
        recs.append(
            "reduce_host_ram (lower worker_private_ram_gib or stream shared_slab_gib "
            f"={slab_disp:.2f} GiB via mmap page cache)"
        )
    return tuple(recs)


def _wave_totals_exact(
    jobs: Sequence[ConcurrencyJobSpec],
    params: _ResolvedBudgetParams,
) -> tuple[Fraction, Fraction, Fraction | None]:
    """Return exact ``(vram_req, host_ram_req, unified_req_or_none)`` for ``jobs``."""
    w = len(jobs)
    sum_v = sum((j.peak_vram_exact for j in jobs), Fraction(0, 1))
    sum_r = sum((j.worker_private_ram_exact for j in jobs), Fraction(0, 1))
    sm = params.safety_mult
    if params.spec.target == "cpu":
        host_req = (sum_v + sum_r) * sm + params.shared_slab_gib
        return Fraction(0, 1), host_req, None
    vram_req = sum_v * sm + w * params.cuda_ctx_overhead_gib + params.allocator_reserve_gib
    host_req = sum_r * sm + params.shared_slab_gib
    if params.spec.is_unified_memory:
        unified_req = (
            (sum_v + sum_r) * sm
            + params.shared_slab_gib
            + w * params.cuda_ctx_overhead_gib
            + params.allocator_reserve_gib
        )
        return vram_req, host_req, unified_req
    return vram_req, host_req, None


def _wave_fits_exact(
    jobs: Sequence[ConcurrencyJobSpec],
    params: _ResolvedBudgetParams,
) -> tuple[bool, str | None]:
    w = len(jobs)
    if w == 0:
        return True, None
    if w > params.policy_worker_cap:
        return False, "policy_cap"
    vram_req, host_req, unified_req = _wave_totals_exact(jobs, params)
    if params.spec.is_unified_memory:
        if unified_req is not None and unified_req > params.usable_vram_gib:
            return False, "unified_memory"
        return True, None
    if params.spec.target != "cpu" and vram_req > params.usable_vram_gib:
        return False, "vram"
    if host_req > params.usable_host_ram_gib:
        return False, "host_ram"
    if params.spec.target != "cpu":
        sm_pct = 100 // w
        if sm_pct < 1 or sm_pct * w > 100:
            return False, "policy_cap"
    return True, None


def _build_worker_env(
    *,
    spec: BlackwellMemoryPoolSpec,
    sm_pct: int,
    memory_fraction: float,
    pin_memory: bool,
) -> Mapping[str, str]:
    env: dict[str, str] = {
        "NVIDIA_TF32_OVERRIDE": "0",
        "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "0",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "MARS_TITAN_STRICT_IEEE_FP32": "1",
        "MARS_TITAN_HARDWARE_TARGET": spec.target,
        "MARS_TITAN_PIN_MEMORY": "1" if pin_memory else "0",
        "OMP_NUM_THREADS": "1",
    }
    if spec.target != "cpu":
        env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(sm_pct)
        env["PYTORCH_CUDA_ALLOC_CONF"] = spec.allocator_conf
        env["TORCH_CUDA_ARCH_LIST"] = spec.cuda_arch_list
        env["CUDA_MODULE_LOADING"] = "LAZY"
        # Exact IEEE-754 binary64 round-trip representation (NEVER :.12g round-up!)
        env["MARS_TITAN_MEMORY_FRACTION"] = repr(memory_fraction)
    return MappingProxyType(env)


def _build_verified_wave(
    *,
    wave_index: int,
    jobs: Sequence[ConcurrencyJobSpec],
    params: _ResolvedBudgetParams,
) -> PlannedWave:
    """Build & independently verify exact rational OOM-freedom for one wave."""
    w = len(jobs)
    if w < 1:
        raise ValueError("Cannot build PlannedWave from empty job list")
    fits, failed_pool = _wave_fits_exact(jobs, params)
    vram_req, host_req, unified_req = _wave_totals_exact(jobs, params)
    if not fits:
        pool_lbl = failed_pool or "vram"
        req_f = (
            unified_req
            if pool_lbl == "unified_memory" and unified_req is not None
            else (host_req if pool_lbl == "host_ram" else vram_req)
        )
        avail_f = params.usable_host_ram_gib if pool_lbl == "host_ram" else params.usable_vram_gib
        req_fp = _ceil_fp64_or_inf(req_f)
        avail_fp = _floor_fp64(avail_f)
        raise OOMBudgetInfeasibleError(
            f"OOM_PROOF_FAILED: wave {wave_index} (W={w}) exceeds {pool_lbl} budget on "
            f"{params.spec.target}: required={req_fp:.4f} GiB > "
            f"available={avail_fp:.4f} GiB",
            job_id=jobs[0].job_id if w == 1 else None,
            target=params.spec.target,
            pool_name=pool_lbl,
            required_gib=req_fp,
            available_gib=avail_fp,
            recommendations=_recommend_remediations(
                job=jobs[0],
                params=params,
                pool_name=pool_lbl,
                available_for_job_raw_gib=Fraction(0, 1),
            ),
        )

    spec = params.spec
    sm_pct = 0 if spec.target == "cpu" else (100 // w)
    sm_sum = sm_pct * w
    if spec.target != "cpu" and (sm_pct < 1 or sm_sum > 100):
        raise ValueError(f"SM percentage partition invalid: W={w}, sm_pct={sm_pct}")

    mps_enabled = (spec.target != "cpu") and (w >= 2)
    pin_memory = spec.pin_memory_allowed

    assignments: list[WorkerSlotAssignment] = []
    for slot_idx, job in enumerate(jobs):
        slot_budget_f = job.peak_vram_exact * params.safety_mult
        slot_budget_gib = _ceil_fp64(slot_budget_f)
        if spec.target == "cpu":
            mem_frac = 0.0
        else:
            mem_frac = _strict_lt_memory_fraction(slot_budget_f, spec.total_vram_gib)
        env = _build_worker_env(
            spec=spec,
            sm_pct=sm_pct,
            memory_fraction=mem_frac,
            pin_memory=pin_memory,
        )
        assignments.append(
            WorkerSlotAssignment(
                job=job,
                slot_index=slot_idx,
                wave_index=wave_index,
                sm_active_thread_pct=sm_pct,
                mps_enabled=mps_enabled,
                pin_memory=pin_memory,
                slot_vram_budget_gib=slot_budget_gib,
                memory_fraction=mem_frac,
                env_vars=env,
            )
        )

    vram_headroom = params.usable_vram_gib - vram_req
    host_headroom = params.usable_host_ram_gib - host_req
    if spec.is_unified_memory:
        if unified_req is None:
            raise RuntimeError("Internal invariant error: unified_req is None on unified target")
        uni_headroom = params.usable_vram_gib - unified_req
        tot_uni_fp: float | None = _ceil_fp64(unified_req)
        use_uni_fp: float | None = _floor_fp64(params.usable_vram_gib)
        head_uni_fp: float | None = max(0.0, _floor_fp64(uni_headroom))
    else:
        uni_headroom = None
        tot_uni_fp = None
        use_uni_fp = None
        head_uni_fp = None

    exact_fracs: dict[str, str] = {
        "safety_mult": _safe_frac_str(params.safety_mult),
        "shared_slab_gib": _safe_frac_str(params.shared_slab_gib),
        "cuda_ctx_overhead_gib": _safe_frac_str(params.cuda_ctx_overhead_gib),
        "allocator_reserve_gib": _safe_frac_str(params.allocator_reserve_gib),
        "vram_required_gib": _safe_frac_str(vram_req),
        "usable_vram_gib": _safe_frac_str(params.usable_vram_gib),
        "host_ram_required_gib": _safe_frac_str(host_req),
        "usable_host_ram_gib": _safe_frac_str(params.usable_host_ram_gib),
    }
    if unified_req is not None:
        exact_fracs["unified_required_gib"] = _safe_frac_str(unified_req)
        exact_fracs["usable_unified_gib"] = _safe_frac_str(params.usable_vram_gib)

    payload = {
        "target": spec.target,
        "policy": params.policy,
        "wave_index": wave_index,
        "job_ids": [j.job_id for j in jobs],
        "sm_pct_per_worker": sm_pct,
        "pin_memory_allowed": pin_memory,
        "exact_proof_fractions": exact_fracs,
    }
    cert_sha = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()

    cert = OOMProofCertificate(
        target=spec.target,
        policy=params.policy,
        is_unified_memory=spec.is_unified_memory,
        wave_index=wave_index,
        worker_count=w,
        safety_mult=_ceil_fp64_or_inf(params.safety_mult),
        shared_slab_gib=_ceil_fp64_or_inf(params.shared_slab_gib),
        cuda_ctx_overhead_gib=_ceil_fp64_or_inf(params.cuda_ctx_overhead_gib),
        allocator_reserve_gib=_ceil_fp64_or_inf(params.allocator_reserve_gib),
        total_vram_required_gib=_ceil_fp64(vram_req),
        usable_vram_gib=_floor_fp64(params.usable_vram_gib),
        vram_headroom_gib=max(0.0, _floor_fp64(vram_headroom)),
        total_host_ram_required_gib=_ceil_fp64(host_req),
        usable_host_ram_gib=_floor_fp64(params.usable_host_ram_gib),
        host_ram_headroom_gib=max(0.0, _floor_fp64(host_headroom)),
        total_unified_required_gib=tot_uni_fp,
        usable_unified_gib=use_uni_fp,
        unified_headroom_gib=head_uni_fp,
        sm_pct_per_worker=sm_pct,
        sm_pct_sum=sm_sum,
        pin_memory_allowed=pin_memory,
        exact_proof_fractions=MappingProxyType(exact_fracs),
        proven_oom_free=True,
        certificate_sha256=cert_sha,
    )
    wave_dur = max(j.estimated_duration_s for j in jobs)
    return PlannedWave(
        wave_index=wave_index,
        assignments=tuple(assignments),
        estimated_wave_duration_s=wave_dur,
        certificate=cert,
    )


def _check_single_job_feasible(job: ConcurrencyJobSpec, params: _ResolvedBudgetParams) -> None:
    fits, failed_pool = _wave_fits_exact((job,), params)
    if fits:
        return
    vram_req, host_req, unified_req = _wave_totals_exact((job,), params)
    pool_lbl = failed_pool or "vram"
    if pool_lbl == "unified_memory" and unified_req is not None:
        req_f = unified_req
        avail_f = params.usable_vram_gib
        raw_for_vram = (
            params.usable_vram_gib
            - params.shared_slab_gib
            - params.cuda_ctx_overhead_gib
            - params.allocator_reserve_gib
        ) / params.safety_mult - job.worker_private_ram_exact
    elif pool_lbl == "host_ram":
        req_f = host_req
        avail_f = params.usable_host_ram_gib
        raw_for_vram = (params.usable_host_ram_gib - params.shared_slab_gib) / params.safety_mult
    else:
        req_f = vram_req
        avail_f = params.usable_vram_gib
        raw_for_vram = (
            params.usable_vram_gib - params.cuda_ctx_overhead_gib - params.allocator_reserve_gib
        ) / params.safety_mult

    recs = _recommend_remediations(
        job=job,
        params=params,
        pool_name=pool_lbl,
        available_for_job_raw_gib=raw_for_vram,
    )
    req_fp = _ceil_fp64_or_inf(req_f)
    avail_fp = _floor_fp64(avail_f)
    raise OOMBudgetInfeasibleError(
        f"OOM_BUDGET_INFEASIBLE: job={job.job_id!r} cannot fit even at W=1 on "
        f"target={params.spec.target!r} ({pool_lbl}: required={req_fp:.4f} GiB > "
        f"available={avail_fp:.4f} GiB); recommendations: {'; '.join(recs)}",
        job_id=job.job_id,
        target=params.spec.target,
        pool_name=pool_lbl,
        required_gib=req_fp,
        available_gib=avail_fp,
        recommendations=recs,
    )


def compute_oom_proof_concurrency_plan(
    peak_vram_gib: float | int | Fraction,
    target: str = "sm_120",
    *,
    worker_private_ram_gib: float | int | Fraction = 1.0,
    shared_slab_gib: float | int | Fraction = 0.0,
    policy: ConcurrencyPolicy = "rung3_strict_cap2",
    safety_mult: float | int | Fraction | None = None,
    cuda_ctx_overhead_gib: float | int | Fraction | None = None,
    allocator_reserve_gib: float | int | Fraction | None = None,
    usable_vram_gib: float | int | Fraction | None = None,
    usable_host_ram_gib: float | int | Fraction | None = None,
    max_workers: int | None = None,
    width: int | None = None,
    grad_ckpt: bool = False,
    microbatch_size: int = 1,
) -> ConcurrencyPlan:
    """Compute the largest mathematically OOM-proof worker count ``W`` for homogeneous jobs."""
    params = _resolve_budget_params(
        target=target,
        policy=policy,
        shared_slab_gib=shared_slab_gib,
        safety_mult=safety_mult,
        cuda_ctx_overhead_gib=cuda_ctx_overhead_gib,
        allocator_reserve_gib=allocator_reserve_gib,
        usable_vram_gib=usable_vram_gib,
        usable_host_ram_gib=usable_host_ram_gib,
        max_workers=max_workers,
    )
    v_f = _require_rational(peak_vram_gib, "peak_vram_gib")
    r_f = _require_rational(worker_private_ram_gib, "worker_private_ram_gib", allow_zero=True)
    template = ConcurrencyJobSpec(
        job_id="worker_0",
        peak_vram_gib=v_f,
        worker_private_ram_gib=r_f,
        estimated_duration_s=1.0,
        width=width,
        grad_ckpt=grad_ckpt,
        microbatch_size=microbatch_size,
    )
    _check_single_job_feasible(template, params)

    best_w = 1
    bottleneck: Literal["vram", "host_ram", "unified_memory", "policy_cap"] = "policy_cap"
    for cand_w in range(2, params.policy_worker_cap + 1):
        trial_jobs = tuple(
            ConcurrencyJobSpec(
                job_id=f"worker_{i}",
                peak_vram_gib=v_f,
                worker_private_ram_gib=r_f,
                estimated_duration_s=1.0,
                width=width,
                grad_ckpt=grad_ckpt,
                microbatch_size=microbatch_size,
            )
            for i in range(cand_w)
        )
        ok, reason = _wave_fits_exact(trial_jobs, params)
        if ok:
            best_w = cand_w
        else:
            if reason == "unified_memory":
                bottleneck = "unified_memory"
            elif reason == "host_ram":
                bottleneck = "host_ram"
            elif reason == "vram":
                bottleneck = "vram"
            else:
                bottleneck = "policy_cap"
            break

    final_jobs = tuple(
        ConcurrencyJobSpec(
            job_id=f"worker_{i}",
            peak_vram_gib=v_f,
            worker_private_ram_gib=r_f,
            estimated_duration_s=1.0,
            width=width,
            grad_ckpt=grad_ckpt,
            microbatch_size=microbatch_size,
        )
        for i in range(best_w)
    )
    wave = _build_verified_wave(wave_index=0, jobs=final_jobs, params=params)
    slot0 = wave.assignments[0]
    return ConcurrencyPlan(
        target=params.spec.target,
        policy=params.policy,
        max_safe_workers=best_w,
        policy_worker_cap=params.policy_worker_cap,
        sm_active_thread_pct=slot0.sm_active_thread_pct,
        mps_enabled=slot0.mps_enabled,
        pin_memory=slot0.pin_memory,
        slot_vram_budget_gib=slot0.slot_vram_budget_gib,
        memory_fraction=slot0.memory_fraction,
        env_vars=slot0.env_vars,
        certificate=wave.certificate,
        bottleneck_resource=bottleneck,
    )


def pack_oom_proof_waves(
    jobs: Sequence[ConcurrencyJobSpec],
    target: str = "sm_120",
    *,
    policy: ConcurrencyPolicy = "rung3_strict_cap2",
    shared_slab_gib: float | int | Fraction = 0.0,
    safety_mult: float | int | Fraction | None = None,
    cuda_ctx_overhead_gib: float | int | Fraction | None = None,
    allocator_reserve_gib: float | int | Fraction | None = None,
    usable_vram_gib: float | int | Fraction | None = None,
    usable_host_ram_gib: float | int | Fraction | None = None,
    max_workers: int | None = None,
) -> WaveSchedulePlan:
    """Deterministically pack heterogeneous jobs via greedy LPT into proven OOM-free waves."""
    if isinstance(jobs, _FORBIDDEN_SEQUENCE_TYPES) or not isinstance(jobs, Sequence):
        raise TypeError(f"jobs must be a sequence of ConcurrencyJobSpec, got {type(jobs).__name__}")
    params = _resolve_budget_params(
        target=target,
        policy=policy,
        shared_slab_gib=shared_slab_gib,
        safety_mult=safety_mult,
        cuda_ctx_overhead_gib=cuda_ctx_overhead_gib,
        allocator_reserve_gib=allocator_reserve_gib,
        usable_vram_gib=usable_vram_gib,
        usable_host_ram_gib=usable_host_ram_gib,
        max_workers=max_workers,
    )

    seen_ids: set[str] = set()
    validated: list[ConcurrencyJobSpec] = []
    for idx, job in enumerate(jobs):
        if not isinstance(job, ConcurrencyJobSpec):
            raise TypeError(f"jobs[{idx}] must be ConcurrencyJobSpec, got {type(job).__name__}")
        if job.job_id in seen_ids:
            raise ValueError(f"DUPLICATE_JOB_ID: duplicate job_id={job.job_id!r} in jobs")
        seen_ids.add(job.job_id)
        _check_single_job_feasible(job, params)
        validated.append(job)

    if not validated:
        empty_sha = hashlib.sha256(
            json.dumps(
                {"target": params.spec.target, "policy": params.policy, "waves": []},
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
        return WaveSchedulePlan(
            target=params.spec.target,
            policy=params.policy,
            total_jobs=0,
            total_waves=0,
            max_wave_width=0,
            waves=(),
            serial_duration_s=0.0,
            makespan_s=0.0,
            estimated_speedup=1.0,
            all_certificates_verified=True,
            schedule_sha256=empty_sha,
        )

    # Pure Longest-Processing-Time (LPT) deterministic total ordering using exact Fractions
    ordered = sorted(
        validated,
        key=lambda j: (
            -j.estimated_duration_exact,
            -j.peak_vram_exact,
            -j.worker_private_ram_exact,
            j.job_id,
        ),
    )

    bins: list[list[ConcurrencyJobSpec]] = []
    bin_max_dur: list[Fraction] = []
    for job in ordered:
        # Because `ordered` is sorted descending in `estimated_duration_exact`, placing `job`
        # into any existing bin never increases that bin's max duration; select the lowest-load
        # feasible bin (breaking ties by earliest bin index).
        best_idx: int | None = None
        best_key: tuple[Fraction, int] | None = None
        for b_idx, b_jobs in enumerate(bins):
            candidate = (*b_jobs, job)
            ok, _ = _wave_fits_exact(candidate, params)
            if not ok:
                continue
            vram_req, host_req, unified_req = _wave_totals_exact(candidate, params)
            load_metric = (
                unified_req
                if unified_req is not None
                else (host_req if params.spec.target == "cpu" else vram_req)
            )
            key = (load_metric, b_idx)
            if best_key is None or key < best_key:
                best_key = key
                best_idx = b_idx
        if best_idx is None:
            bins.append([job])
            bin_max_dur.append(job.estimated_duration_exact)
        else:
            bins[best_idx].append(job)

    planned_waves = tuple(
        _build_verified_wave(wave_index=w_idx, jobs=b_jobs, params=params)
        for w_idx, b_jobs in enumerate(bins)
    )
    serial_f = sum((j.estimated_duration_exact for j in validated), Fraction(0, 1))
    makespan_f = sum(bin_max_dur, Fraction(0, 1))
    serial_s = _ceil_fp64_or_inf(serial_f)
    makespan_s = _ceil_fp64_or_inf(makespan_f)
    speedup = float(serial_f / makespan_f) if makespan_f > 0 else 1.0

    sched_payload = {
        "target": params.spec.target,
        "policy": params.policy,
        "wave_certificates": [w.certificate.certificate_sha256 for w in planned_waves],
    }
    sched_sha = hashlib.sha256(
        json.dumps(sched_payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
    ).hexdigest()

    return WaveSchedulePlan(
        target=params.spec.target,
        policy=params.policy,
        total_jobs=len(validated),
        total_waves=len(planned_waves),
        max_wave_width=max(len(w.assignments) for w in planned_waves),
        waves=planned_waves,
        serial_duration_s=serial_s,
        makespan_s=makespan_s,
        estimated_speedup=speedup,
        all_certificates_verified=True,
        schedule_sha256=sched_sha,
    )


class MPSWaveScheduler:
    """Stateful deterministic wave scheduler enforcing OOM-proof certificates per wave."""

    def __init__(
        self,
        target: str = "sm_120",
        *,
        policy: ConcurrencyPolicy = "rung3_strict_cap2",
        shared_slab_gib: float | int | Fraction = 0.0,
        safety_mult: float | int | Fraction | None = None,
        cuda_ctx_overhead_gib: float | int | Fraction | None = None,
        allocator_reserve_gib: float | int | Fraction | None = None,
        usable_vram_gib: float | int | Fraction | None = None,
        usable_host_ram_gib: float | int | Fraction | None = None,
        max_workers: int | None = None,
    ) -> None:
        self._params = _resolve_budget_params(
            target=target,
            policy=policy,
            shared_slab_gib=shared_slab_gib,
            safety_mult=safety_mult,
            cuda_ctx_overhead_gib=cuda_ctx_overhead_gib,
            allocator_reserve_gib=allocator_reserve_gib,
            usable_vram_gib=usable_vram_gib,
            usable_host_ram_gib=usable_host_ram_gib,
            max_workers=max_workers,
        )
        self._plan: WaveSchedulePlan | None = None
        self._next_idx: int = 0
        self._completed: set[int] = set()

    @property
    def target(self) -> HardwareTarget:
        return self._params.spec.target

    @property
    def policy(self) -> ConcurrencyPolicy:
        return self._params.policy

    @property
    def current_plan(self) -> WaveSchedulePlan | None:
        return self._plan

    def plan_homogeneous(
        self,
        peak_vram_gib: float | int | Fraction,
        *,
        worker_private_ram_gib: float | int | Fraction = 1.0,
        width: int | None = None,
        grad_ckpt: bool = False,
        microbatch_size: int = 1,
    ) -> ConcurrencyPlan:
        """Compute homogeneous ``W`` under this scheduler's validated hardware budget."""
        return compute_oom_proof_concurrency_plan(
            peak_vram_gib=peak_vram_gib,
            target=self._params.spec.target,
            worker_private_ram_gib=worker_private_ram_gib,
            shared_slab_gib=self._params.shared_slab_gib,
            policy=self._params.policy,
            safety_mult=self._params.safety_mult,
            cuda_ctx_overhead_gib=self._params.cuda_ctx_overhead_gib,
            allocator_reserve_gib=self._params.allocator_reserve_gib,
            usable_vram_gib=self._params.usable_vram_gib,
            usable_host_ram_gib=self._params.usable_host_ram_gib,
            max_workers=self._params.policy_worker_cap,
            width=width,
            grad_ckpt=grad_ckpt,
            microbatch_size=microbatch_size,
        )

    def plan_waves(
        self, jobs: Sequence[ConcurrencyJobSpec], *, force: bool = False
    ) -> WaveSchedulePlan:
        """Pack ``jobs`` into OOM-proof waves and reset dispatch cursor to wave 0."""
        force_b = _require_strict_bool(force, "force")
        if (
            not force_b
            and self._plan is not None
            and self._next_idx > 0
            and (self._next_idx - 1) not in self._completed
        ):
            raise RuntimeError(
                f"WAVE_IN_FLIGHT: cannot replan while wave {self._next_idx - 1} is still "
                "in flight (complete it first or pass force=True)"
            )
        plan = pack_oom_proof_waves(
            jobs,
            target=self._params.spec.target,
            policy=self._params.policy,
            shared_slab_gib=self._params.shared_slab_gib,
            safety_mult=self._params.safety_mult,
            cuda_ctx_overhead_gib=self._params.cuda_ctx_overhead_gib,
            allocator_reserve_gib=self._params.allocator_reserve_gib,
            usable_vram_gib=self._params.usable_vram_gib,
            usable_host_ram_gib=self._params.usable_host_ram_gib,
            max_workers=self._params.policy_worker_cap,
        )
        self._plan = plan
        self._next_idx = 0
        self._completed = set()
        return plan

    def next_wave(self) -> PlannedWave | None:
        """Return the next wave awaiting dispatch (only after previous wave completed)."""
        if self._plan is None:
            raise RuntimeError("SCHEDULER_NOT_PLANNED: call plan_waves() before next_wave()")
        if self._next_idx > 0 and (self._next_idx - 1) not in self._completed:
            raise RuntimeError(
                f"WAVE_IN_FLIGHT: wave {self._next_idx - 1} must be marked complete "
                f"before dispatching wave {self._next_idx} to prevent OOM overlap"
            )
        if self._next_idx >= self._plan.total_waves:
            return None
        wave = self._plan.waves[self._next_idx]
        self._next_idx += 1
        return wave

    def mark_wave_complete(self, wave_index: int) -> None:
        """Mark a dispatched wave complete so the next wave may launch safely."""
        if self._plan is None:
            raise RuntimeError(
                "SCHEDULER_NOT_PLANNED: call plan_waves() before mark_wave_complete()"
            )
        if self._plan.total_waves == 0:
            raise ValueError("WAVE_PLAN_EMPTY: no waves exist in the current schedule plan")
        idx = _require_strict_int(
            wave_index, "wave_index", min_value=0, max_value=self._plan.total_waves - 1
        )
        if idx >= self._next_idx:
            raise ValueError(f"WAVE_NOT_DISPATCHED: wave {idx} has not been dispatched yet")
        if idx in self._completed:
            raise ValueError(f"WAVE_ALREADY_COMPLETED: wave {idx} was already marked complete")
        self._completed.add(idx)

    @property
    def completed_wave_indices(self) -> tuple[int, ...]:
        return tuple(sorted(self._completed))

    @property
    def remaining_wave_count(self) -> int:
        if self._plan is None:
            return 0
        return self._plan.total_waves - len(self._completed)

    def run_waves(
        self,
        jobs: Sequence[ConcurrencyJobSpec],
        executor: Callable[[PlannedWave], Any],
    ) -> list[Any]:
        """Plan and execute waves sequentially (zero cross-wave overlap)."""
        if not callable(executor):
            raise TypeError(f"executor must be callable, got {type(executor).__name__}")
        self.plan_waves(jobs)
        results: list[Any] = []
        while True:
            wave = self.next_wave()
            if wave is None:
                break
            out = executor(wave)
            self.mark_wave_complete(wave.wave_index)
            results.append(out)
        return results


# ---------------------------------------------------------------------------
# 2. Runtime OOM Circuit-Breaker & Auto-Backoff (OOMProofSlotGuard)
# ---------------------------------------------------------------------------


class BackoffStage(StrEnum):
    """Deterministic Pure-FP32 OOM auto-backoff escalation ladder (never drops precision)."""

    NORMAL = "normal"
    ENABLE_GRAD_CKPT = "enable_grad_ckpt"
    HALVE_MICROBATCH = "halve_microbatch"
    EMPTY_CACHE_RETRY = "empty_cache_retry"
    PAUSE_SLOT_FAIL_CLOSED = "pause_slot_fail_closed"


@dataclass(frozen=True, slots=True)
class SlotGuardDecision:
    """Immutable decision record emitted on each pre-step watermark check or OOM trigger."""

    step: int | None
    stage: BackoffStage
    used_fraction: float
    used_fraction_exact: str
    free_gib: float
    total_gib: float
    grad_ckpt_enabled: bool
    microbatch_size: int
    empty_cache_retries_used: int
    cache_emptied: bool
    paused: bool
    reason: str
    precision_policy: Literal["strict_ieee_fp32"] = "strict_ieee_fp32"
    dtype_str: Literal["torch.float32"] = "torch.float32"
    allow_tf32: Literal[False] = False
    autocast_enabled: Literal[False] = False


class OOMProofSlotGuard:
    """Pre-step VRAM watermark monitor and deterministic Pure-IEEE-FP32 backoff state machine.

    Escalation order under pressure (or on caught OOM exception):
      ``normal -> enable_grad_ckpt -> halve_microbatch -> empty_cache_retry
      -> pause_slot_fail_closed``
    Never downgrades precision to BF16/FP16/FP8/FP4/TF32. Once paused, stays paused until an
    explicit operator ``reset(...)``.
    """

    def __init__(
        self,
        *,
        initial_microbatch_size: int = 8,
        min_microbatch_size: int = 1,
        grad_ckpt_enabled: bool = False,
        warn_watermark: float | Fraction = 0.80,
        high_watermark: float | Fraction = 0.85,
        min_free_gib: float | int | Fraction | None = None,
        max_empty_cache_retries: int = 1,
        cooldown_steps: int = 8,
        max_history: int | None = 10_000,
        device_index: int = 0,
        mem_info_oracle: Callable[[], tuple[int, int]] | None = None,
        empty_cache_fn: Callable[[], None] | None = None,
    ) -> None:
        init_mb = _require_strict_int(
            initial_microbatch_size, "initial_microbatch_size", min_value=1
        )
        min_mb = _require_strict_int(min_microbatch_size, "min_microbatch_size", min_value=1)
        if min_mb > init_mb:
            raise ValueError(
                f"min_microbatch_size={min_mb} cannot exceed initial_microbatch_size={init_mb}"
            )
        ckpt_b = _require_strict_bool(grad_ckpt_enabled, "grad_ckpt_enabled")
        warn_f = _require_rational(warn_watermark, "warn_watermark", max_value=Fraction(1, 1))
        high_f = _require_rational(high_watermark, "high_watermark", max_value=Fraction(1, 1))
        if warn_f >= 1 or high_f >= 1:
            raise ValueError("warn_watermark and high_watermark must be strictly < 1.0")
        if warn_f > high_f:
            raise ValueError(
                f"warn_watermark={_ceil_fp64_or_inf(warn_f)} must be <= "
                f"high_watermark={_floor_fp64_or_inf(high_f)}"
            )
        min_free_bytes: int | None = None
        if min_free_gib is not None:
            mf_f = _require_rational(min_free_gib, "min_free_gib", allow_zero=True)
            min_free_bytes = math.ceil(mf_f * _BYTES_PER_GIB)

        max_retries = _require_strict_int(
            max_empty_cache_retries, "max_empty_cache_retries", min_value=0
        )
        cooldown = _require_strict_int(cooldown_steps, "cooldown_steps", min_value=1)
        max_hist_i = (
            None
            if max_history is None
            else _require_strict_int(max_history, "max_history", min_value=1)
        )
        dev_idx = _require_strict_int(device_index, "device_index", min_value=0)
        if mem_info_oracle is not None and not callable(mem_info_oracle):
            raise TypeError(
                f"mem_info_oracle must be callable or None, got {type(mem_info_oracle).__name__}"
            )
        if empty_cache_fn is not None and not callable(empty_cache_fn):
            raise TypeError(
                f"empty_cache_fn must be callable or None, got {type(empty_cache_fn).__name__}"
            )

        self._initial_microbatch_size = init_mb
        self._min_microbatch_size = min_mb
        self._initial_grad_ckpt = ckpt_b
        self._warn_watermark = warn_f
        self._high_watermark = high_f
        self._min_free_bytes = min_free_bytes
        self._max_empty_cache_retries = max_retries
        self._cooldown_steps = cooldown
        self._max_history = max_hist_i
        self._device_index = dev_idx
        self._mem_info_oracle = mem_info_oracle
        self._empty_cache_fn = empty_cache_fn

        self._grad_ckpt_enabled: bool = ckpt_b
        self._microbatch_size: int = init_mb
        self._empty_cache_retries_used: int = 0
        self._healthy_streak: int = 0
        self._paused: bool = False
        self._stage: BackoffStage = BackoffStage.NORMAL
        self._history: deque[SlotGuardDecision] = deque(maxlen=max_hist_i)

    @property
    def precision_policy(self) -> Literal["strict_ieee_fp32"]:
        return _STRICT_FP32_POLICY

    @property
    def stage(self) -> BackoffStage:
        return self._stage

    @property
    def grad_ckpt_enabled(self) -> bool:
        return self._grad_ckpt_enabled

    @property
    def microbatch_size(self) -> int:
        return self._microbatch_size

    @property
    def empty_cache_retries_used(self) -> int:
        return self._empty_cache_retries_used

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def history(self) -> tuple[SlotGuardDecision, ...]:
        return tuple(self._history)

    def _read_mem_bytes(self) -> tuple[int, int]:
        if self._mem_info_oracle is not None:
            raw = self._mem_info_oracle()
        elif torch.cuda.is_available():
            raw = torch.cuda.mem_get_info(self._device_index)
        else:
            raise RuntimeError(
                "MEM_ORACLE_REQUIRED_ON_CPU: CUDA is unavailable and no mem_info_oracle was given"
            )
        if not isinstance(raw, tuple) or len(raw) != 2:
            raise TypeError(
                f"mem_info_oracle must return (free_bytes, total_bytes) 2-tuple, "
                f"got {_safe_repr(raw)}"
            )
        free_b = _require_strict_int(raw[0], "mem_info.free_bytes", min_value=0)
        total_b = _require_strict_int(raw[1], "mem_info.total_bytes", min_value=1)
        if free_b > total_b:
            raise ValueError(
                f"INVALID_MEM_INFO: free_bytes={_safe_repr(free_b)} exceeds "
                f"total_bytes={_safe_repr(total_b)}"
            )
        return free_b, total_b

    def _run_empty_cache(self) -> None:
        if self._empty_cache_fn is not None:
            self._empty_cache_fn()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _escalate(
        self,
        *,
        step: int | None,
        free_b: int,
        total_b: int,
        trigger: str,
        enforce: bool,
    ) -> SlotGuardDecision:
        used_frac = Fraction(total_b - free_b, total_b)
        free_gib = _floor_fp64_or_inf(Fraction(free_b, _BYTES_PER_GIB))
        total_gib = _floor_fp64_or_inf(Fraction(total_b, _BYTES_PER_GIB))
        self._healthy_streak = 0
        cache_emptied = False

        if self._paused:
            stage = BackoffStage.PAUSE_SLOT_FAIL_CLOSED
            reason = f"slot_already_paused_fail_closed ({trigger})"
        elif not self._grad_ckpt_enabled:
            self._grad_ckpt_enabled = True
            stage = BackoffStage.ENABLE_GRAD_CKPT
            reason = f"escalated_enable_grad_ckpt ({trigger})"
        elif self._microbatch_size > self._min_microbatch_size:
            prev_mb = self._microbatch_size
            self._microbatch_size = max(self._min_microbatch_size, self._microbatch_size // 2)
            stage = BackoffStage.HALVE_MICROBATCH
            reason = f"escalated_halve_microbatch {prev_mb}->{self._microbatch_size} ({trigger})"
        elif self._empty_cache_retries_used < self._max_empty_cache_retries:
            self._run_empty_cache()
            cache_emptied = True
            self._empty_cache_retries_used += 1
            stage = BackoffStage.EMPTY_CACHE_RETRY
            reason = (
                f"escalated_empty_cache_retry "
                f"{self._empty_cache_retries_used}/{self._max_empty_cache_retries} ({trigger})"
            )
        else:
            self._paused = True
            stage = BackoffStage.PAUSE_SLOT_FAIL_CLOSED
            reason = f"escalated_pause_slot_fail_closed_exhausted_backoff ({trigger})"

        self._stage = stage
        decision = SlotGuardDecision(
            step=step,
            stage=stage,
            used_fraction=_ceil_fp64(used_frac),
            used_fraction_exact=_safe_frac_str(used_frac),
            free_gib=free_gib,
            total_gib=total_gib,
            grad_ckpt_enabled=self._grad_ckpt_enabled,
            microbatch_size=self._microbatch_size,
            empty_cache_retries_used=self._empty_cache_retries_used,
            cache_emptied=cache_emptied,
            paused=self._paused,
            reason=reason,
        )
        self._history.append(decision)
        if enforce and stage == BackoffStage.PAUSE_SLOT_FAIL_CLOSED:
            raise SlotPausedFailClosedError(
                f"SLOT_PAUSED_FAIL_CLOSED: {reason}; precision remains strict_ieee_fp32"
            )
        return decision

    def check_step(
        self,
        *,
        step: int | None = None,
        enforce: bool = False,
    ) -> SlotGuardDecision:
        """Inspect current VRAM watermark before a step and escalate deterministically if high."""
        enforce_b = _require_strict_bool(enforce, "enforce")
        step_i = None if step is None else _require_strict_int(step, "step", min_value=0)
        free_b, total_b = self._read_mem_bytes()
        used_frac = Fraction(total_b - free_b, total_b)

        if self._paused:
            return self._escalate(
                step=step_i,
                free_b=free_b,
                total_b=total_b,
                trigger="sticky_pause_latch",
                enforce=enforce_b,
            )

        low_free = self._min_free_bytes is not None and free_b < self._min_free_bytes
        if used_frac >= self._high_watermark or low_free:
            trigger = (
                f"used={float(used_frac):.4f}>=high={float(self._high_watermark):.4f}"
                if used_frac >= self._high_watermark
                else (
                    f"free_bytes={_safe_repr(free_b)}<"
                    f"min_free_bytes={_safe_repr(self._min_free_bytes)}"
                )
            )
            return self._escalate(
                step=step_i,
                free_b=free_b,
                total_b=total_b,
                trigger=trigger,
                enforce=enforce_b,
            )

        if used_frac < self._warn_watermark:
            self._healthy_streak += 1
            if self._healthy_streak >= self._cooldown_steps:
                self._empty_cache_retries_used = 0
                self._healthy_streak = 0
            reason = f"healthy used={float(used_frac):.4f}<warn={float(self._warn_watermark):.4f}"
        else:
            self._healthy_streak = 0
            reason = (
                f"warn_band warn={float(self._warn_watermark):.4f}<="
                f"used={float(used_frac):.4f}<high={float(self._high_watermark):.4f}"
            )

        self._stage = BackoffStage.NORMAL
        decision = SlotGuardDecision(
            step=step_i,
            stage=BackoffStage.NORMAL,
            used_fraction=_ceil_fp64(used_frac),
            used_fraction_exact=_safe_frac_str(used_frac),
            free_gib=_floor_fp64_or_inf(Fraction(free_b, _BYTES_PER_GIB)),
            total_gib=_floor_fp64_or_inf(Fraction(total_b, _BYTES_PER_GIB)),
            grad_ckpt_enabled=self._grad_ckpt_enabled,
            microbatch_size=self._microbatch_size,
            empty_cache_retries_used=self._empty_cache_retries_used,
            cache_emptied=False,
            paused=False,
            reason=reason,
        )
        self._history.append(decision)
        return decision

    def record_oom_exception(
        self,
        exc: BaseException,
        *,
        step: int | None = None,
        enforce: bool = False,
    ) -> SlotGuardDecision:
        """Advance the escalation ladder upon catching an actual runtime OOM exception."""
        if not isinstance(exc, BaseException):
            raise TypeError(f"exc must be BaseException, got {type(exc).__name__}")
        enforce_b = _require_strict_bool(enforce, "enforce")
        step_i = None if step is None else _require_strict_int(step, "step", min_value=0)
        free_b, total_b = self._read_mem_bytes()
        return self._escalate(
            step=step_i,
            free_b=free_b,
            total_b=total_b,
            trigger=f"oom_exception:{type(exc).__name__}",
            enforce=enforce_b,
        )

    def reset(
        self,
        *,
        microbatch_size: int | None = None,
        grad_ckpt_enabled: bool | None = None,
        clear_history: bool = False,
    ) -> None:
        """Atomic operator reset clearing a paused latch and restoring backoff state."""
        clear_b = _require_strict_bool(clear_history, "clear_history")
        new_mb = (
            _require_strict_int(
                microbatch_size, "microbatch_size", min_value=self._min_microbatch_size
            )
            if microbatch_size is not None
            else self._initial_microbatch_size
        )
        new_ckpt = (
            _require_strict_bool(grad_ckpt_enabled, "grad_ckpt_enabled")
            if grad_ckpt_enabled is not None
            else self._initial_grad_ckpt
        )
        # All inputs validated; commit state transition atomically.
        self._microbatch_size = new_mb
        self._grad_ckpt_enabled = new_ckpt
        self._empty_cache_retries_used = 0
        self._healthy_streak = 0
        self._paused = False
        self._stage = BackoffStage.NORMAL
        if clear_b:
            self._history.clear()


# ---------------------------------------------------------------------------
# Recursive Pure-FP32 Tensor Tree Helpers (Cycle-Safe & Depth-Bounded)
# ---------------------------------------------------------------------------


def _map_tensor_tree(obj: Any, fn: Callable[[torch.Tensor, str], torch.Tensor], path: str) -> Any:
    """Map ``fn`` across nested tensor trees, rejecting cycles and exponential diamond DAGs."""
    active: set[int] = set()
    visited = 0

    def _rec(node: Any, p: str, depth: int) -> Any:
        nonlocal visited
        visited += 1
        if visited > _MAX_TREE_NODES:
            raise ValueError(
                f"TENSOR_TREE_TOO_LARGE: {p} exceeds max {_MAX_TREE_NODES} visited nodes"
            )
        if depth > _MAX_TREE_DEPTH:
            raise ValueError(
                f"TENSOR_TREE_TOO_DEEP: {p} exceeds max nesting depth {_MAX_TREE_DEPTH}"
            )
        if isinstance(node, torch.Tensor):
            return fn(node, p)
        if node is None:
            return None
        t_node = type(node)
        if t_node not in (tuple, list, dict):
            raise TypeError(
                f"UNSUPPORTED_TREE_LEAF: {p} has unsupported type {t_node.__name__}; "
                "expected torch.Tensor, tuple, list, dict, or None"
            )
        nid = id(node)
        if nid in active:
            raise ValueError(f"CYCLIC_TENSOR_TREE: cyclic {t_node.__name__} detected at {p}")
        active.add(nid)
        try:
            if t_node is tuple:
                return tuple(_rec(v, f"{p}[{i}]", depth + 1) for i, v in enumerate(node))
            if t_node is list:
                return [_rec(v, f"{p}[{i}]", depth + 1) for i, v in enumerate(node)]
            return {k: _rec(v, f"{p}[{_safe_repr(k)}]", depth + 1) for k, v in node.items()}
        finally:
            active.remove(nid)

    return _rec(obj, path, 0)


def _walk_tensors(obj: Any, path: str = "root") -> Iterator[tuple[str, torch.Tensor]]:
    """Yield ``(path, tensor)`` across nested trees, rejecting cycles & diamond-DAG blowup."""
    active: set[int] = set()
    visited = 0

    def _rec(node: Any, p: str, depth: int) -> Iterator[tuple[str, torch.Tensor]]:
        nonlocal visited
        visited += 1
        if visited > _MAX_TREE_NODES:
            raise ValueError(
                f"TENSOR_TREE_TOO_LARGE: {p} exceeds max {_MAX_TREE_NODES} visited nodes"
            )
        if depth > _MAX_TREE_DEPTH:
            raise ValueError(
                f"TENSOR_TREE_TOO_DEEP: {p} exceeds max nesting depth {_MAX_TREE_DEPTH}"
            )
        if isinstance(node, torch.Tensor):
            yield p, node
            return
        if node is None:
            return
        t_node = type(node)
        if t_node not in (tuple, list, dict):
            raise TypeError(
                f"UNSUPPORTED_TREE_LEAF: {p} has unsupported type {t_node.__name__}; "
                "expected torch.Tensor, tuple, list, dict, or None"
            )
        nid = id(node)
        if nid in active:
            raise ValueError(f"CYCLIC_TENSOR_TREE: cyclic {t_node.__name__} detected at {p}")
        active.add(nid)
        try:
            if t_node in (tuple, list):
                for i, v in enumerate(node):
                    yield from _rec(v, f"{p}[{i}]", depth + 1)
            else:
                for k, v in node.items():
                    yield from _rec(v, f"{p}[{_safe_repr(k)}]", depth + 1)
        finally:
            active.remove(nid)

    yield from _rec(obj, path, 0)


def _tree_flatten(obj: Any, path: str = "root") -> tuple[Any, list[tuple[str, torch.Tensor]]]:
    """Flatten nested ``Tensor`` / ``tuple`` / ``list`` / ``dict`` (cycle/depth/node-bounded)."""
    leaves: list[tuple[str, torch.Tensor]] = []
    active: set[int] = set()
    visited = 0

    def _rec(node: Any, p: str, depth: int) -> Any:
        nonlocal visited
        visited += 1
        if visited > _MAX_TREE_NODES:
            raise ValueError(
                f"TENSOR_TREE_TOO_LARGE: {p} exceeds max {_MAX_TREE_NODES} visited nodes"
            )
        if depth > _MAX_TREE_DEPTH:
            raise ValueError(
                f"TENSOR_TREE_TOO_DEEP: {p} exceeds max nesting depth {_MAX_TREE_DEPTH}"
            )
        if isinstance(node, torch.Tensor):
            idx = len(leaves)
            leaves.append((p, node))
            return ("T", idx)
        t_node = type(node)
        if t_node not in (tuple, list, dict):
            raise TypeError(
                f"UNSUPPORTED_GRAPH_INPUT: {p} has non-tensor type {t_node.__name__}; "
                "static CUDA graph inputs must be torch.Tensor or tuple/list/dict of tensors"
            )
        nid = id(node)
        if nid in active:
            raise ValueError(f"CYCLIC_TENSOR_TREE: cyclic {t_node.__name__} detected at {p}")
        active.add(nid)
        try:
            if t_node is tuple:
                return ("tuple", tuple(_rec(v, f"{p}[{i}]", depth + 1) for i, v in enumerate(node)))
            if t_node is list:
                return ("list", tuple(_rec(v, f"{p}[{i}]", depth + 1) for i, v in enumerate(node)))
            for k in node:
                if type(k) is not str:
                    raise TypeError(
                        f"DICT_KEY_MUST_BE_STR: {p} key {_safe_repr(k)} has type {type(k).__name__}"
                    )
            keys = tuple(sorted(node.keys()))
            return ("dict", tuple((k, _rec(node[k], f"{p}[{k!r}]", depth + 1)) for k in keys))
        finally:
            active.remove(nid)

    struct = _rec(obj, path, 0)
    return struct, leaves


def _copy_into_static_tree(dst: Any, src: Any) -> bool:
    """Copy ``src`` tensor leaves in-place into matching ``dst`` static leaves.

    Returns ``True`` if tree structure/shapes/dtypes/devices matched and all leaves were copied
    in-place, ``False`` if structure/shape/dtype/device changed dynamically.
    """
    if dst is None and src is None:
        return True
    if isinstance(dst, torch.Tensor) and isinstance(src, torch.Tensor):
        if (
            tuple(dst.shape) != tuple(src.shape)
            or dst.dtype != src.dtype
            or dst.device != src.device
        ):
            return False
        dst.copy_(src)
        return True
    t_dst = type(dst)
    if t_dst is not type(src):
        return False
    if t_dst in (tuple, list):
        if len(dst) != len(src):
            return False
        return all(_copy_into_static_tree(d, s) for d, s in zip(dst, src, strict=True))
    if t_dst is dict:
        if dst.keys() != src.keys():
            return False
        return all(_copy_into_static_tree(dst[k], src[k]) for k in dst)
    return False


def _has_overlapping_strides(tensor: torch.Tensor) -> bool:
    """Return ``True`` if ``tensor`` has negative, zero-broadcast, or overlapping strides."""
    if tensor.numel() <= 1:
        return False
    active_dims: list[tuple[int, int]] = []
    for sz, st in zip(tensor.shape, tensor.stride(), strict=True):
        if sz <= 1:
            continue
        if st <= 0:
            return True
        active_dims.append((st, sz))
    active_dims.sort()
    max_offset = 0
    for st, sz in active_dims:
        if st <= max_offset:
            return True
        max_offset += (sz - 1) * st
    return False


def _allocate_static_input_clone(tensor: torch.Tensor, path: str) -> torch.Tensor:
    """Allocate a writable static input clone preserving exact strides (rejecting overlap)."""
    if tensor.is_contiguous():
        return tensor.detach().clone()
    if _has_overlapping_strides(tensor):
        raise CUDAGraphContractError(
            f"OVERLAPPING_STRIDE_UNSUPPORTED: {path} has non-injective/broadcast stride "
            f"{tuple(tensor.stride())} for shape {tuple(tensor.shape)}; make contiguous first"
        )
    buf = torch.empty_strided(
        tuple(tensor.shape),
        tuple(tensor.stride()),
        dtype=tensor.dtype,
        device=tensor.device,
    )
    with torch.no_grad():
        buf.copy_(tensor.detach())
    return buf


def _tree_unflatten(struct: Any, flat_values: Sequence[torch.Tensor]) -> Any:
    tag, payload = struct
    if tag == "T":
        return flat_values[payload]
    if tag == "tuple":
        return tuple(_tree_unflatten(s, flat_values) for s in payload)
    if tag == "list":
        return [_tree_unflatten(s, flat_values) for s in payload]
    if tag == "dict":
        return {k: _tree_unflatten(s, flat_values) for k, s in payload}
    raise RuntimeError(f"Unknown internal tree tag {tag!r}")


# ---------------------------------------------------------------------------
# 3. Triple-Stream Async Pipeline (BlackwellAsyncPrefetchPipeline)
# ---------------------------------------------------------------------------


class AsyncTelemetryHandle:
    """Handle for a non-blocking D2H metric snapshot queued on ``telemetry_stream``.

    Calling ``pipeline.close()`` drains pending D2H transfers and migrates any pinned host buffers
    to ordinary unpinned CPU tensors so payloads remain intact post-close with zero leaked pinned
    pages. Calling ``release()`` explicitly disposes the payload, after which ``materialize()``
    fails closed with ``RuntimeError("TELEMETRY_HANDLE_RELEASED: ...")``.
    """

    def __init__(
        self,
        *,
        host_tensors: Mapping[str, torch.Tensor],
        done_event: Any = None,
        src_refs: Sequence[torch.Tensor] = (),
    ) -> None:
        self._host_tensors: dict[str, torch.Tensor] = dict(host_tensors)
        self._done_event = done_event
        self._src_refs: list[torch.Tensor] = list(src_refs)
        self._materialized: bool = done_event is None
        self._released: bool = False

    @property
    def is_released(self) -> bool:
        return self._released

    @property
    def is_ready(self) -> bool:
        if self._released or self._materialized or self._done_event is None:
            return True
        return bool(self._done_event.query())

    def _has_pinned_or_pending(self) -> bool:
        if self._released:
            return False
        if not self._materialized and self._done_event is not None:
            return True
        return any(t.is_pinned() for t in self._host_tensors.values())

    def finalize_to_unpinned(self) -> None:
        """Synchronize pending D2H event and copy pinned tensors to unpinned CPU memory."""
        if self._released:
            return
        try:
            if not self._materialized and self._done_event is not None:
                self._done_event.synchronize()
                self._materialized = True
                self._done_event = None
            self._src_refs.clear()
            for k, t in list(self._host_tensors.items()):
                if t.is_pinned():
                    unpinned = torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=False)
                    unpinned.copy_(t)
                    self._host_tensors[k] = unpinned
        except BaseException:
            self._done_event = None
            self._src_refs.clear()
            self._host_tensors.clear()
            self._materialized = True
            self._released = True
            raise

    def materialize(self) -> dict[str, torch.Tensor]:
        """Synchronize only the telemetry D2H event (if pending) and return unpinned CPU tensors."""
        if self._released:
            raise RuntimeError(
                "TELEMETRY_HANDLE_RELEASED: cannot materialize a released AsyncTelemetryHandle"
            )
        self.finalize_to_unpinned()
        return {k: v.clone() for k, v in self._host_tensors.items()}

    def release(self) -> None:
        """Synchronize pending D2H event (if any) and explicitly dispose host payload."""
        if self._released:
            return
        try:
            if not self._materialized and self._done_event is not None:
                self._done_event.synchronize()
        finally:
            self._done_event = None
            self._src_refs.clear()
            self._materialized = True
            self._released = True
            self._host_tensors.clear()


class BlackwellAsyncPrefetchPipeline:
    """Triple-stream async H2D/compute/D2H pipeline with unified-memory zero-copy path.

    - Discrete CUDA targets (``sm_120``, ``sm_90``): double-buffered ``h2d_stream``
      (``pin_memory=True`` + ``non_blocking=True`` prefetch of batch ``t+1``), ``compute_stream``
      (batch ``t``), and ``telemetry_stream`` (async non-blocking D2H metrics), synchronized via
      ``record_event`` / ``wait_event`` and protected with ``tensor.record_stream(...)`` against
      caching-allocator use-after-free races.
    - Unified ``sm_121`` (DGX GB10) & CPU: zero-copy non-pinned path (``pin_memory=False``,
      strictly rejecting ``pin_memory=True`` on ``sm_121`` to prevent double-buffer bloat!).
    - Every batch is checked against all 9 PyTorch 2.14+ ``fp32_precision='ieee'`` knobs and the
      strict IEEE ``FP32`` dtype allowlist.
    """

    def __init__(
        self,
        target: str = "sm_120",
        *,
        device: str | torch.device | None = None,
        pin_memory: bool | None = None,
        allow_float64: bool = False,
        enforce_ieee_knobs: bool = True,
    ) -> None:
        self._spec = get_memory_pool_spec(target)
        self._allow_float64 = _require_strict_bool(allow_float64, "allow_float64")
        self._enforce_ieee_knobs = _require_strict_bool(enforce_ieee_knobs, "enforce_ieee_knobs")

        if device is None:
            if self._spec.target != "cpu" and torch.cuda.is_available():
                resolved_dev = torch.device("cuda", torch.cuda.current_device())
            else:
                resolved_dev = torch.device("cpu")
        else:
            if type(device) is not str and type(device) is not torch.device:
                raise TypeError(
                    f"device must be exact str, torch.device, or None; got {type(device).__name__}"
                )
            resolved_dev = torch.device(device)

        if resolved_dev.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA_UNAVAILABLE: requested device={resolved_dev} but CUDA is not available"
            )
        if resolved_dev.type == "cuda" and resolved_dev.index is None:
            resolved_dev = torch.device("cuda", torch.cuda.current_device())
        if self._spec.target == "cpu" and resolved_dev.type != "cpu":
            raise ValueError(
                f"DEVICE_TARGET_MISMATCH: target='cpu' requires CPU device, got {resolved_dev}"
            )
        if resolved_dev.type not in ("cpu", "cuda"):
            raise ValueError(f"Unsupported device type {resolved_dev.type!r} (expected cpu/cuda)")

        if pin_memory is not None:
            pin_b = _require_strict_bool(pin_memory, "pin_memory")
            if pin_b and self._spec.is_unified_memory:
                raise ValueError(
                    f"UNIFIED_MEMORY_PIN_FORBIDDEN: pin_memory=True is forbidden on unified "
                    f"target={self._spec.target!r} to prevent double-buffer RAM inflation"
                )
            if pin_b and resolved_dev.type != "cuda":
                raise ValueError("pin_memory=True requires a CUDA device")
            resolved_pin = pin_b
        else:
            resolved_pin = self._spec.pin_memory_allowed and (resolved_dev.type == "cuda")

        self._device: torch.device = resolved_dev
        self._pin_memory: bool = resolved_pin
        self._use_triple_stream: bool = (
            resolved_dev.type == "cuda" and not self._spec.is_unified_memory
        )
        self._closed: bool = False
        self._iterating: bool = False

        self._h2d_stream: Any = None
        self._compute_stream: Any = None
        self._telemetry_stream: Any = None
        self._h2d_events: tuple[Any, Any] | None = None
        self._compute_events: tuple[Any, Any] | None = None
        self._pinned_slots: list[list[torch.Tensor]] = [[], []]
        self._src_cuda_refs: list[list[torch.Tensor]] = [[], []]
        self._telemetry_handles: list[weakref.ref[AsyncTelemetryHandle]] = []

        self._batches_yielded: int = 0
        self._telemetry_submitted: int = 0
        self._pinned_staging_bytes_peak: int = 0
        self._record_stream_calls: int = 0

        if self._use_triple_stream:
            self._h2d_stream = torch.cuda.Stream(device=self._device)
            self._compute_stream = torch.cuda.Stream(device=self._device)
            self._telemetry_stream = torch.cuda.Stream(device=self._device)
            self._h2d_events = (
                torch.cuda.Event(enable_timing=False),
                torch.cuda.Event(enable_timing=False),
            )
            self._compute_events = (
                torch.cuda.Event(enable_timing=False),
                torch.cuda.Event(enable_timing=False),
            )

    @property
    def target(self) -> HardwareTarget:
        return self._spec.target

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def pin_memory(self) -> bool:
        return self._pin_memory

    @property
    def is_triple_stream_active(self) -> bool:
        return self._use_triple_stream

    @property
    def is_zero_copy_unified(self) -> bool:
        return self._spec.is_unified_memory

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def batches_yielded(self) -> int:
        return self._batches_yielded

    @property
    def telemetry_submitted(self) -> int:
        return self._telemetry_submitted

    @property
    def pinned_staging_bytes_peak(self) -> int:
        return self._pinned_staging_bytes_peak

    @property
    def active_pinned_tensor_count(self) -> int:
        return len(self._pinned_slots[0]) + len(self._pinned_slots[1])

    @property
    def record_stream_calls(self) -> int:
        return self._record_stream_calls

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("PIPELINE_CLOSED: BlackwellAsyncPrefetchPipeline has been closed")

    def _check_knobs(self) -> None:
        if self._enforce_ieee_knobs:
            assert_strict_ieee_fp32_knobs()

    def _validate_batch(self, batch: Any) -> Any:
        def _val(t: torch.Tensor, path: str) -> torch.Tensor:
            return validate_strict_fp32_tensor(
                t,
                path,
                allow_float64=self._allow_float64,
                allow_auxiliary_int_bool=True,
            )

        return _map_tensor_tree(batch, _val, "batch")

    def _stage_batch_triple_stream(
        self,
        batch: Any,
        slot: int,
        wait_compute: bool,
        producer_stream: Any = None,
    ) -> Any:
        # Validate the entire batch tree atomically before touching CUDA streams or pinned slots.
        self._validate_batch(batch)
        pinned_refs: list[torch.Tensor] = []
        src_cuda_refs: list[torch.Tensor] = []
        synced_devices: set[torch.device] = set()
        cross_gpu_devices: set[torch.device] = set()

        if wait_compute and self._compute_events is not None:
            self._h2d_stream.wait_event(self._compute_events[slot])
        if producer_stream is not None:
            self._h2d_stream.wait_stream(producer_stream)

        def _sync_source_cuda_device(src_dev: torch.device) -> None:
            if src_dev in synced_devices:
                return
            synced_devices.add(src_dev)
            if src_dev == self._device:
                self._h2d_stream.wait_stream(torch.cuda.current_stream(self._device))
            else:  # pragma: no cover - requires >= 2 CUDA devices
                with torch.cuda.device(src_dev):
                    ev = torch.cuda.Event(enable_timing=False)
                    ev.record(torch.cuda.current_stream(src_dev))
                self._h2d_stream.wait_event(ev)

        def _stage_leaf(t: torch.Tensor, _path: str) -> torch.Tensor:
            if t.device == self._device:
                # Synchronize per batch with caller/producer stream AFTER next(it) enqueued writes
                _sync_source_cuda_device(self._device)
                t.record_stream(self._h2d_stream)
                src_cuda_refs.append(t)
                return t
            if t.device.type == "cuda":  # pragma: no cover - requires >= 2 CUDA devices
                _sync_source_cuda_device(t.device)
                cross_gpu_devices.add(t.device)
                src_cuda_refs.append(t)
                with torch.cuda.stream(self._h2d_stream):
                    return t.to(device=self._device, non_blocking=True)
            src = t.contiguous()
            if self._pin_memory:
                if not src.is_pinned():
                    src = src.pin_memory()
                pinned_refs.append(src)
            with torch.cuda.stream(self._h2d_stream):
                return src.to(device=self._device, non_blocking=self._pin_memory)

        gpu_batch = _map_tensor_tree(batch, _stage_leaf, "batch")
        self._pinned_slots[slot] = pinned_refs
        self._src_cuda_refs[slot] = src_cuda_refs
        total_active_bytes = sum(
            pt.numel() * pt.element_size() for sl in self._pinned_slots for pt in sl
        )
        if total_active_bytes > self._pinned_staging_bytes_peak:
            self._pinned_staging_bytes_peak = total_active_bytes
        if self._h2d_events is not None:
            self._h2d_events[slot].record(self._h2d_stream)
            for xdev in cross_gpu_devices:  # pragma: no cover - requires >= 2 CUDA devices
                torch.cuda.current_stream(xdev).wait_event(self._h2d_events[slot])
        return gpu_batch

    def _record_batch_on_stream(self, batch: Any, stream: Any) -> None:
        for _path, t in _walk_tensors(batch, "batch"):
            if t.device.type == "cuda":
                t.record_stream(stream)
                self._record_stream_calls += 1

    def iter_batches(
        self,
        batches: Iterable[Any],
        *,
        producer_stream: Any = None,
    ) -> Iterator[Any]:
        """Yield validated FP32 batches in exact source order using target-optimal transfers."""
        self._require_open()
        self._check_knobs()
        if isinstance(batches, _FORBIDDEN_SEQUENCE_TYPES):
            raise TypeError(
                f"batches must be an iterable of tensor batches, got {type(batches).__name__}"
            )
        if self._iterating:
            raise RuntimeError(
                "PIPELINE_REENTRANT_ITERATION: concurrent iter_batches() on the same "
                "BlackwellAsyncPrefetchPipeline instance is forbidden"
            )
        if producer_stream is not None and not isinstance(producer_stream, torch.cuda.Stream):
            raise TypeError(
                f"producer_stream must be torch.cuda.Stream or None, "
                f"got {type(producer_stream).__name__}"
            )

        self._iterating = True
        try:
            if not self._use_triple_stream:
                for raw_batch in batches:
                    self._require_open()
                    self._check_knobs()
                    # Validate entire batch tree atomically BEFORE syncing or converting any leaf.
                    self._validate_batch(raw_batch)
                    cur_s = (
                        torch.cuda.current_stream(self._device)
                        if self._device.type == "cuda"
                        else None
                    )
                    if producer_stream is not None and cur_s is not None:
                        cur_s.wait_stream(producer_stream)
                    synced_xdevs: set[torch.device] = set()

                    def _move_zero_copy(
                        t: torch.Tensor,
                        _path: str,
                        _cur_s: Any = cur_s,
                        _synced: set[torch.device] = synced_xdevs,
                    ) -> torch.Tensor:
                        if t.device == self._device:
                            if producer_stream is not None and _cur_s is not None:
                                # Prevent CUDACachingAllocator from reclaiming producer_stream's
                                # storage while async consumer kernels on _cur_s still read it!
                                t.record_stream(_cur_s)
                                self._record_stream_calls += 1
                            return t
                        if (
                            t.device.type == "cuda" and _cur_s is not None
                        ):  # pragma: no cover - requires >= 2 CUDA devices
                            if t.device not in _synced:
                                _synced.add(t.device)
                                with torch.cuda.device(t.device):
                                    x_ev = torch.cuda.Event(enable_timing=False)
                                    x_ev.record(torch.cuda.current_stream(t.device))
                                _cur_s.wait_event(x_ev)
                        # Unified sm_121 / CPU: strictly non-pinned, non-double-buffered transfer
                        return t.to(device=self._device, non_blocking=False)

                    out_batch = _map_tensor_tree(raw_batch, _move_zero_copy, "batch")
                    self._batches_yielded += 1
                    yield out_batch
                return

            caller_stream = torch.cuda.current_stream(self._device)
            it = iter(batches)
            slot_used_compute = [False, False]

            try:
                try:
                    first_raw = next(it)
                except StopIteration:
                    return
                cur_slot = 0
                cur_batch = self._stage_batch_triple_stream(
                    first_raw, cur_slot, wait_compute=False, producer_stream=producer_stream
                )
                self._record_batch_on_stream(cur_batch, self._compute_stream)

                while True:
                    self._require_open()
                    self._check_knobs()
                    next_slot = 1 - cur_slot
                    has_next = False
                    next_batch: Any = None
                    try:
                        nxt_raw = next(it)
                        has_next = True
                    except StopIteration:
                        has_next = False

                    if has_next:
                        next_batch = self._stage_batch_triple_stream(
                            nxt_raw,
                            next_slot,
                            wait_compute=slot_used_compute[next_slot],
                            producer_stream=producer_stream,
                        )
                        self._record_batch_on_stream(next_batch, self._compute_stream)

                    if self._h2d_events is not None:
                        self._compute_stream.wait_event(self._h2d_events[cur_slot])

                    with torch.cuda.stream(self._compute_stream):
                        self._batches_yielded += 1
                        yield cur_batch

                    if self._compute_events is not None:
                        self._compute_events[cur_slot].record(self._compute_stream)
                    slot_used_compute[cur_slot] = True
                    self._pinned_slots[cur_slot] = []
                    self._src_cuda_refs[cur_slot] = []

                    if not has_next:
                        break
                    cur_slot = next_slot
                    cur_batch = next_batch
            finally:
                # Maintain GPU-side ordering for caller stream without blocking host unnecessarily,
                # while releasing all pinned host slot references safely via caching host allocator.
                exit_stream = torch.cuda.current_stream(self._device)
                for target_s in (caller_stream, exit_stream):
                    if self._compute_stream is not None:
                        target_s.wait_stream(self._compute_stream)
                    if self._h2d_stream is not None:
                        target_s.wait_stream(self._h2d_stream)
                self._pinned_slots[0] = []
                self._pinned_slots[1] = []
                self._src_cuda_refs[0] = []
                self._src_cuda_refs[1] = []
        finally:
            self._iterating = False

    def submit_telemetry(self, metrics: Mapping[str, torch.Tensor]) -> AsyncTelemetryHandle:
        """Queue async non-blocking D2H telemetry snapshot on ``telemetry_stream``."""
        self._require_open()
        self._check_knobs()
        if not isinstance(metrics, Mapping):
            raise TypeError(f"metrics must be Mapping[str, Tensor], got {type(metrics).__name__}")

        # Validate every key and tensor atomically before issuing any stream events or copies.
        validated_items: list[tuple[str, torch.Tensor]] = []
        for k, t in metrics.items():
            key = _require_nonempty_id(k, "metrics.key")
            vt = validate_strict_fp32_tensor(
                t,
                f"metrics[{key!r}]",
                allow_float64=self._allow_float64,
                allow_auxiliary_int_bool=True,
            )
            validated_items.append((key, vt))

        if not self._use_triple_stream:
            host_map: dict[str, torch.Tensor] = {
                key: vt.detach().to(device="cpu", non_blocking=False).clone()
                for key, vt in validated_items
            }
            self._telemetry_submitted += 1
            return AsyncTelemetryHandle(host_tensors=host_map, done_event=None)

        # Synchronize telemetry_stream against the active stream on EVERY source CUDA device.
        src_cuda_devs: set[torch.device] = {
            vt.device for _, vt in validated_items if vt.device.type == "cuda"
        }
        src_cuda_devs.add(self._device)
        for s_dev in src_cuda_devs:
            if s_dev == self._device:
                ready_ev = torch.cuda.Event(enable_timing=False)
                ready_ev.record(torch.cuda.current_stream(self._device))
                self._telemetry_stream.wait_event(ready_ev)
            else:  # pragma: no cover - requires >= 2 CUDA devices
                with torch.cuda.device(s_dev):
                    x_ev = torch.cuda.Event(enable_timing=False)
                    x_ev.record(torch.cuda.current_stream(s_dev))
                self._telemetry_stream.wait_event(x_ev)

        host_map_async: dict[str, torch.Tensor] = {}
        cross_src_refs: list[torch.Tensor] = []
        cross_devs: set[torch.device] = set()
        with torch.cuda.stream(self._telemetry_stream):
            for key, vt in validated_items:
                det = vt.detach()
                if det.device.type == "cuda":
                    if det.device == self._device:
                        det.record_stream(self._telemetry_stream)
                        self._record_stream_calls += 1
                    else:  # pragma: no cover - requires >= 2 CUDA devices
                        det.record_stream(torch.cuda.current_stream(det.device))
                        cross_devs.add(det.device)
                        cross_src_refs.append(det)
                    dst = torch.empty(
                        det.shape,
                        dtype=det.dtype,
                        device="cpu",
                        pin_memory=self._pin_memory,
                    )
                    dst.copy_(det, non_blocking=self._pin_memory)
                    host_map_async[key] = dst
                else:
                    host_map_async[key] = det.clone()

        done_ev = torch.cuda.Event(enable_timing=False)
        done_ev.record(self._telemetry_stream)
        for xdev in cross_devs:  # pragma: no cover - requires >= 2 CUDA devices
            torch.cuda.current_stream(xdev).wait_event(done_ev)
        handle = AsyncTelemetryHandle(
            host_tensors=host_map_async, done_event=done_ev, src_refs=cross_src_refs
        )
        # Track handles via weak references so dropped unmaterialized handles are GC-able
        # immediately without unbounded retention, while live handles are deterministically
        # migrated to unpinned CPU tensors on close() with zero payload loss.
        alive_refs: list[weakref.ref[AsyncTelemetryHandle]] = []
        for ref in self._telemetry_handles:
            prev_h = ref()
            if prev_h is not None and prev_h._has_pinned_or_pending():
                alive_refs.append(ref)
        alive_refs.append(weakref.ref(handle))
        self._telemetry_handles = alive_refs
        self._telemetry_submitted += 1
        return handle

    def close(self) -> None:
        """Synchronize owned CUDA streams and unpin live staging/telemetry buffers (idempotent)."""
        if self._closed:
            return
        self._closed = True
        first_exc: BaseException | None = None
        for stream in (self._h2d_stream, self._compute_stream, self._telemetry_stream):
            if stream is not None:
                try:
                    stream.synchronize()
                except BaseException as exc:  # pragma: no cover - hardware fault cleanup
                    if first_exc is None:
                        first_exc = exc
        for ref in self._telemetry_handles:
            h = ref()
            if h is None:
                continue
            try:
                if first_exc is None:
                    h.finalize_to_unpinned()
                else:  # pragma: no cover - hardware fault cleanup
                    h.release()
            except BaseException as exc:  # pragma: no cover - hardware fault cleanup
                if first_exc is None:
                    first_exc = exc
        self._telemetry_handles.clear()
        self._pinned_slots[0] = []
        self._pinned_slots[1] = []
        self._src_cuda_refs[0] = []
        self._src_cuda_refs[1] = []
        self._h2d_events = None
        self._compute_events = None
        self._h2d_stream = None
        self._compute_stream = None
        self._telemetry_stream = None
        if first_exc is not None:
            raise first_exc

    def __enter__(self) -> BlackwellAsyncPrefetchPipeline:
        self._require_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# 4. Pure-IEEE-FP32 Static-Shape CUDA Graph Runner (PureFP32CUDAGraphRunner)
# ---------------------------------------------------------------------------


class _StrictFP32CaptureDispatchMode(TorchDispatchMode):
    """Per-op guard active during warmup/capture/eager-replay rejecting forbidden dtypes & TF32."""

    def __init__(self, *, allow_float64: bool) -> None:
        super().__init__()
        self._allowed_dtypes = (
            _ALLOWED_DISPATCH_DTYPES_FP64 if allow_float64 else _ALLOWED_DISPATCH_DTYPES_FP32
        )

    def _check_dtype(self, dt: torch.dtype, context: str) -> None:
        if dt not in self._allowed_dtypes:
            raise StrictFP32ViolationError(
                f"STRICT_FP32_POLICY_VIOLATION: covert forbidden dtype {dt} dispatched in "
                f"{context} (bf16/fp16/fp8/fp4/complex/quantized/uint16..64 banned)",
                violations=(f"{context}:{dt}",),
            )

    def _scan(self, obj: Any, context: str) -> None:
        if isinstance(obj, torch.Tensor):
            self._check_dtype(obj.dtype, context)
        elif type(obj) in (tuple, list):
            for item in obj:
                self._scan(item, context)
        elif type(obj) is dict:
            for item in obj.values():
                self._scan(item, context)

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        assert_strict_ieee_fp32_knobs()
        kw = kwargs or {}
        req_dt = kw.get("dtype")
        if isinstance(req_dt, torch.dtype):
            self._check_dtype(req_dt, f"{func}.dtype")
        self._scan(args, f"{func}.args")
        self._scan(kw, f"{func}.kwargs")
        out = func(*args, **kw)
        self._scan(out, f"{func}.out")
        return out


@dataclass(frozen=True, slots=True)
class TensorStaticSpec:
    """Immutable static input signature verified on every ``replay()``."""

    path: str
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device
    requires_grad: bool
    is_contiguous: bool


class PureFP32CUDAGraphRunner:
    """Static-shape CUDA Graph runner enforcing strict Pure IEEE ``FP32`` (all 9 PyTorch knobs).

    Invariants:
      - Asserts all 9 PyTorch ``2.14.0+cu130`` ``fp32_precision='ieee'`` knobs BEFORE warmup,
        BEFORE & AFTER capture (plus per-ATen-op ``TorchDispatchMode`` blocking covert in-callable
        ``autocast``/``tf32`` flips!), AND BEFORE every ``replay()`` (plus AFTER eager/CPU replay).
      - Dedicated private capture stream with ``warmup_steps >= 3``. Static input clones are
        re-populated from the caller's tensors before each warmup iteration so in-place ops never
        mutate caller inputs or accumulate ``3x`` state across warmup.
      - Rejects ``requires_grad=True`` input or output tensors fail-closed
        (``AUTOGRAD_REQUIRES_GRAD_FORBIDDEN``) because caller-side ``.backward()`` cannot traverse
        ``no_grad()`` static-buffer copies. Full training steps must keep batch inputs
        ``requires_grad=False``, run ``.backward()`` / optimizer updates inside ``fn``, and return
        detached tensors (or ``None``).
      - Rejects forbidden dtypes (``bf16``/``fp16``/``fp8``/``fp4``/``complex*``/``uint*``) and
        dtype drift with ``TypeError`` ALWAYS (even when ``auto_fallback_eager=True``).
      - Rejects shape, contiguity, and stride drift with ``CUDAGraphContractError`` (subclass of
        ``ValueError``) unless ``auto_fallback_eager=True``, in which case it runs eagerly while
        still enforcing all IEEE ``FP32`` guards.
      - **Output aliasing semantics (identical on CPU fallback & CUDA graph):** when
        ``clone_output=False`` (default), ``replay()`` returns a reference to the runner's static
        output buffer, which is overwritten in-place on subsequent replays (``y1 is y2``). Pass
        ``clone_output=True`` whenever callers retain outputs across multiple replays.
      - **Modes:** ``"uninitialized"``, ``"cuda_graph"`` (live captured CUDA graph),
        ``"cuda_eager_fallback"`` (empty CUDA graph with ``auto_fallback_eager=True``),
        ``"cpu_eager_fallback"`` (CPU device), and ``"closed"``.
      - Zero host-device synchronizations inside live CUDA graph ``replay()``.
      - Keyword argument name ``'clone_output'`` is reserved by ``replay()`` and rejected if
        passed to ``capture()``.
    """

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        warmup_steps: int = 3,
        auto_fallback_eager: bool = False,
        allow_float64: bool = False,
        require_contiguous: bool = True,
        device: str | torch.device | None = None,
        pool: Any = None,
    ) -> None:
        if not callable(fn):
            raise TypeError(f"fn must be callable, got {type(fn).__name__}")
        w_steps = _require_strict_int(warmup_steps, "warmup_steps", min_value=3)
        self._fn = fn
        self._warmup_steps = w_steps
        self._auto_fallback_eager = _require_strict_bool(auto_fallback_eager, "auto_fallback_eager")
        self._allow_float64 = _require_strict_bool(allow_float64, "allow_float64")
        self._require_contiguous = _require_strict_bool(require_contiguous, "require_contiguous")
        self._pool = pool

        self._requested_device: torch.device | None = None
        if device is not None:
            if type(device) is not str and type(device) is not torch.device:
                raise TypeError(
                    f"device must be exact str, torch.device, or None; got {type(device).__name__}"
                )
            req = torch.device(device)
            if req.type not in ("cpu", "cuda"):
                raise ValueError(f"Unsupported device type {req.type!r} (expected cpu/cuda)")
            if req.type == "cuda" and not torch.cuda.is_available():
                raise RuntimeError(
                    f"CUDA_UNAVAILABLE: requested device={req} but CUDA is not available"
                )
            if req.type == "cuda" and req.index is None:
                req = torch.device("cuda", torch.cuda.current_device())
            self._requested_device = req

        self._captured: bool = False
        self._closed: bool = False
        self._mode: Literal[
            "uninitialized",
            "cuda_graph",
            "cuda_eager_fallback",
            "cpu_eager_fallback",
            "closed",
        ] = "uninitialized"
        self._device: torch.device | None = None
        self._input_struct: Any = None
        self._input_specs: tuple[TensorStaticSpec, ...] = ()
        self._static_flat_inputs: tuple[torch.Tensor, ...] = ()
        self._static_output: Any = None
        self._graph: Any = None
        self._capture_stream: Any = None
        self._replay_count: int = 0
        self._eager_fallback_count: int = 0

    @property
    def warmup_steps(self) -> int:
        return self._warmup_steps

    @property
    def auto_fallback_eager(self) -> bool:
        return self._auto_fallback_eager

    @property
    def is_captured(self) -> bool:
        return self._captured

    @property
    def is_cuda_graph_active(self) -> bool:
        return self._mode == "cuda_graph"

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def mode(
        self,
    ) -> Literal[
        "uninitialized",
        "cuda_graph",
        "cuda_eager_fallback",
        "cpu_eager_fallback",
        "closed",
    ]:
        return self._mode

    @property
    def device(self) -> torch.device | None:
        return self._device

    @property
    def replay_count(self) -> int:
        return self._replay_count

    @property
    def eager_fallback_count(self) -> int:
        return self._eager_fallback_count

    @property
    def input_specs(self) -> tuple[TensorStaticSpec, ...]:
        return self._input_specs

    def _validate_output_tree(self, out: Any) -> Any:
        def _val_out(t: torch.Tensor, path: str) -> torch.Tensor:
            vt = validate_strict_fp32_tensor(
                t,
                path,
                allow_float64=self._allow_float64,
                allow_auxiliary_int_bool=True,
            )
            if vt.requires_grad:
                raise CUDAGraphContractError(
                    f"AUTOGRAD_REQUIRES_GRAD_FORBIDDEN: {path} has requires_grad=True; "
                    "wrap inference in torch.no_grad() or run backward() inside fn and "
                    "return detached tensors"
                )
            return vt

        return _map_tensor_tree(out, _val_out, "output")

    def _clone_tree(self, out: Any) -> Any:
        return _map_tensor_tree(out, lambda t, _p: t.clone(), "output")

    def _release_graph(self) -> None:
        if self._capture_stream is not None:
            try:
                self._capture_stream.synchronize()
            except Exception as exc:  # pragma: no cover - hardware cleanup
                _logger.debug("Ignoring capture_stream.synchronize() error during cleanup: %s", exc)
        if self._graph is not None:
            reset_fn = getattr(self._graph, "reset", None)
            if callable(reset_fn):
                try:
                    reset_fn()
                except Exception as exc:  # pragma: no cover - hardware cleanup
                    _logger.debug("Ignoring graph.reset() error during cleanup: %s", exc)
        self._graph = None
        self._capture_stream = None
        self._static_flat_inputs = ()
        self._static_output = None
        self._input_struct = None
        self._input_specs = ()
        self._captured = False
        self._device = None
        self._mode = "uninitialized"

    def capture(self, *args: Any, **kwargs: Any) -> Any:
        """Warm up (``warmup_steps >= 3``) and capture static Pure-IEEE-``FP32`` execution graph."""
        if self._closed:
            raise RuntimeError("CUDA_GRAPH_RUNNER_CLOSED: runner has been closed")

        # Mandatory check BEFORE warmup
        assert_strict_ieee_fp32_knobs()

        if "clone_output" in kwargs:
            raise CUDAGraphContractError(
                "RESERVED_KWARG_NAME: 'clone_output' is reserved by replay(); "
                "rename the callable keyword argument or pass it positionally"
            )

        struct, leaves = _tree_flatten((args, kwargs), "inputs")
        specs: list[TensorStaticSpec] = []
        inferred_dev: torch.device | None = self._requested_device

        for path, t in leaves:
            validate_strict_fp32_tensor(
                t,
                path,
                allow_float64=self._allow_float64,
                allow_auxiliary_int_bool=True,
                require_contiguous=self._require_contiguous,
            )
            if t.requires_grad:
                raise CUDAGraphContractError(
                    f"AUTOGRAD_REQUIRES_GRAD_FORBIDDEN: {path} has requires_grad=True; "
                    "caller-side backward() cannot traverse static-buffer copies. Pass "
                    "detached batch inputs and execute backward()/optimizer steps inside fn"
                )
            t_dev = t.device
            if t_dev.type not in ("cpu", "cuda"):
                raise CUDAGraphContractError(
                    f"UNSUPPORTED_INPUT_DEVICE: {path} resides on {t_dev} (expected cpu/cuda)"
                )
            if inferred_dev is None:
                inferred_dev = t_dev
            elif t_dev != inferred_dev:
                raise CUDAGraphContractError(
                    f"DEVICE_MISMATCH: {path} is on {t_dev}, expected {inferred_dev}"
                )
            specs.append(
                TensorStaticSpec(
                    path=path,
                    shape=tuple(t.shape),
                    stride=tuple(t.stride()),
                    dtype=t.dtype,
                    device=t_dev,
                    requires_grad=False,
                    is_contiguous=bool(t.is_contiguous()),
                )
            )

        if inferred_dev is None:
            inferred_dev = torch.device("cpu")

        if self._captured:
            self._release_graph()

        static_flat = tuple(_allocate_static_input_clone(t, path) for path, t in leaves)
        static_args, static_kwargs = _tree_unflatten(struct, static_flat)
        dispatch_guard = _StrictFP32CaptureDispatchMode(allow_float64=self._allow_float64)

        if inferred_dev.type == "cpu" or not torch.cuda.is_available():
            if inferred_dev.type == "cuda":
                raise RuntimeError("CUDA_UNAVAILABLE: cannot capture CUDA graph without CUDA")
            last_out: Any = None
            for _ in range(self._warmup_steps):
                assert_strict_ieee_fp32_knobs()
                with torch.no_grad():
                    for s_leaf, (_p, orig_leaf) in zip(static_flat, leaves, strict=True):
                        s_leaf.copy_(orig_leaf)
                with dispatch_guard:
                    last_out = self._fn(*static_args, **static_kwargs)
                assert_strict_ieee_fp32_knobs()
            self._validate_output_tree(last_out)
            self._device = inferred_dev
            self._input_struct = struct
            self._input_specs = tuple(specs)
            self._static_flat_inputs = static_flat
            self._static_output = self._clone_tree(last_out)
            self._captured = True
            self._mode = "cpu_eager_fallback"
            return self._clone_tree(last_out)

        # Live CUDA Graph capture on dedicated private stream
        capture_stream = torch.cuda.Stream(device=inferred_dev)
        caller_stream = torch.cuda.current_stream(inferred_dev)
        graph = torch.cuda.CUDAGraph()
        empty_graph_warned = False

        try:
            capture_stream.wait_stream(caller_stream)
            last_warmup_out: Any = None
            with torch.cuda.stream(capture_stream):
                for _ in range(self._warmup_steps):
                    assert_strict_ieee_fp32_knobs()
                    with torch.no_grad():
                        for s_leaf, (_p, orig_leaf) in zip(static_flat, leaves, strict=True):
                            s_leaf.copy_(orig_leaf)
                    with dispatch_guard:
                        last_warmup_out = self._fn(*static_args, **static_kwargs)
                    assert_strict_ieee_fp32_knobs()
                with torch.no_grad():
                    for s_leaf, (_p, orig_leaf) in zip(static_flat, leaves, strict=True):
                        s_leaf.copy_(orig_leaf)
            capture_stream.synchronize()

            # Mandatory check IMMEDIATELY BEFORE and IMMEDIATELY AFTER graph capture,
            # plus per-op TorchDispatchMode rejecting covert mid-capture autocast/tf32!
            assert_strict_ieee_fp32_knobs()
            with warnings.catch_warnings(record=True) as caught:
                warnings.filterwarnings(
                    "always",
                    message=r".*The CUDA Graph is empty.*",
                    category=UserWarning,
                )
                with (
                    torch.cuda.graph(graph, pool=self._pool, stream=capture_stream),
                    dispatch_guard,
                ):
                    static_out = self._fn(*static_args, **static_kwargs)
            assert_strict_ieee_fp32_knobs()
            for w_rec in caught:
                if "The CUDA Graph is empty" in str(w_rec.message):
                    empty_graph_warned = True
                else:  # pragma: no cover - forward unrelated warnings verbatim
                    warnings.warn_explicit(
                        w_rec.message,
                        w_rec.category,
                        w_rec.filename,
                        w_rec.lineno,
                    )
            caller_stream.wait_stream(capture_stream)
            self._validate_output_tree(static_out)
            self._validate_output_tree(last_warmup_out)
            if empty_graph_warned and not self._auto_fallback_eager:
                raise CUDAGraphContractError(
                    "EMPTY_CUDA_GRAPH_REJECTED: captured callable launched zero CUDA kernels "
                    "(e.g. empty zero-element tensor or wrong stream); pass "
                    "auto_fallback_eager=True to execute empty batches eagerly"
                )
        except BaseException:
            self._capture_stream = capture_stream
            self._graph = graph
            self._release_graph()
            self._mode = "uninitialized"
            raise

        if empty_graph_warned:
            # Cleanly drop the empty CUDA graph and serve replays via strict-FP32 eager mode
            self._capture_stream = capture_stream
            self._graph = graph
            self._release_graph()
            self._device = inferred_dev
            self._input_struct = struct
            self._input_specs = tuple(specs)
            self._static_flat_inputs = static_flat
            self._static_output = self._clone_tree(last_warmup_out)
            self._captured = True
            self._mode = "cuda_eager_fallback"
            return self._clone_tree(last_warmup_out)

        self._device = inferred_dev
        self._input_struct = struct
        self._input_specs = tuple(specs)
        self._static_flat_inputs = static_flat
        self._static_output = static_out
        self._graph = graph
        self._capture_stream = capture_stream
        self._captured = True
        self._mode = "cuda_graph"
        return last_warmup_out

    def replay(self, *args: Any, clone_output: bool = False, **kwargs: Any) -> Any:
        """Validate strict IEEE ``FP32`` & static contract, then replay with ZERO host syncs.

        Note: When ``clone_output=False`` (default), returns the runner's persistent static output
        buffer directly (overwritten in-place on subsequent replays on BOTH CUDA and CPU fallback).
        Pass ``clone_output=True`` when retaining outputs across consecutive replays.
        """
        clone_b = _require_strict_bool(clone_output, "clone_output")
        if self._closed:
            raise RuntimeError("CUDA_GRAPH_RUNNER_CLOSED: runner has been closed")
        if not self._captured:
            raise RuntimeError("CUDA_GRAPH_NOT_CAPTURED: call capture() before replay()")

        # Mandatory check BEFORE EVERY replay (zero host-device sync)
        assert_strict_ieee_fp32_knobs()

        struct, leaves = _tree_flatten((args, kwargs), "inputs")
        if struct != self._input_struct or len(leaves) != len(self._input_specs):
            raise CUDAGraphContractError(
                "INPUT_STRUCTURE_MISMATCH: replay() input tree structure does not match capture()"
            )

        shape_drift_details: list[str] = []
        stride_drift_details: list[str] = []
        for (path, t), spec in zip(leaves, self._input_specs, strict=True):
            # Forbidden dtypes ALWAYS fail closed with TypeError (never eager fallback!).
            # When auto_fallback_eager=True, route contiguity drift into stride_drift_details.
            validate_strict_fp32_tensor(
                t,
                path,
                allow_float64=self._allow_float64,
                allow_auxiliary_int_bool=True,
                require_contiguous=self._require_contiguous and not self._auto_fallback_eager,
            )
            if t.dtype != spec.dtype:
                raise TypeError(
                    f"DTYPE_MISMATCH: {path} has dtype {t.dtype}, expected captured {spec.dtype}"
                )
            if t.device != spec.device:
                raise CUDAGraphContractError(
                    f"DEVICE_MISMATCH: {path} is on {t.device}, expected captured {spec.device}"
                )
            if t.requires_grad:
                raise CUDAGraphContractError(
                    f"AUTOGRAD_REQUIRES_GRAD_FORBIDDEN: {path} has requires_grad=True "
                    "(expected captured False)"
                )
            if tuple(t.shape) != spec.shape:
                shape_drift_details.append(
                    f"{path}: got shape {tuple(t.shape)} != captured {spec.shape}"
                )
            elif bool(t.is_contiguous()) != spec.is_contiguous or tuple(t.stride()) != spec.stride:
                stride_drift_details.append(
                    f"{path}: got stride {tuple(t.stride())} "
                    f"(contiguous={bool(t.is_contiguous())}) != captured {spec.stride} "
                    f"(contiguous={spec.is_contiguous})"
                )

        if shape_drift_details or stride_drift_details:
            if not self._auto_fallback_eager:
                if shape_drift_details:
                    raise CUDAGraphContractError(
                        "SHAPE_DRIFT_REJECTED: " + "; ".join(shape_drift_details)
                    )
                raise CUDAGraphContractError(
                    "STRIDE_DRIFT_REJECTED: " + "; ".join(stride_drift_details)
                )
            with _StrictFP32CaptureDispatchMode(allow_float64=self._allow_float64):
                eager_out = self._fn(*args, **kwargs)
            assert_strict_ieee_fp32_knobs()
            self._validate_output_tree(eager_out)
            out = self._clone_tree(eager_out) if clone_b else eager_out
            self._eager_fallback_count += 1
            return out

        if self._mode in ("cpu_eager_fallback", "cuda_eager_fallback"):
            with torch.no_grad():
                for static_leaf, (_path, in_leaf) in zip(
                    self._static_flat_inputs, leaves, strict=True
                ):
                    static_leaf.copy_(in_leaf)
            s_args, s_kwargs = _tree_unflatten(self._input_struct, self._static_flat_inputs)
            with _StrictFP32CaptureDispatchMode(allow_float64=self._allow_float64):
                cpu_out = self._fn(*s_args, **s_kwargs)
            assert_strict_ieee_fp32_knobs()
            self._validate_output_tree(cpu_out)
            with torch.no_grad():
                if not _copy_into_static_tree(self._static_output, cpu_out):
                    self._static_output = self._clone_tree(cpu_out)
            out = self._clone_tree(self._static_output) if clone_b else self._static_output
            self._replay_count += 1
            return out

        # Live CUDA Graph replay: device-to-device copy_ + graph.replay() on current stream.
        # ZERO host-device synchronizations!
        with torch.no_grad():
            for static_leaf, (_path, in_leaf) in zip(self._static_flat_inputs, leaves, strict=True):
                static_leaf.copy_(in_leaf)
        self._graph.replay()
        self._replay_count += 1
        return self._clone_tree(self._static_output) if clone_b else self._static_output

    def close(self) -> None:
        """Release captured CUDA graph, private stream, and static buffers (idempotent)."""
        if self._closed:
            return
        self._release_graph()
        self._closed = True
        self._mode = "closed"

    def __enter__(self) -> PureFP32CUDAGraphRunner:
        if self._closed:
            raise RuntimeError("CUDA_GRAPH_RUNNER_CLOSED: runner has been closed")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
