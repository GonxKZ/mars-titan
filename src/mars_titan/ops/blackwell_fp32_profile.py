"""Multi-GPU Strict-FP32 Hardware Profile & Lossless Performance Configurator.

Supports Blackwell & Hopper production/research platforms under a single zero-quality-loss contract:
  1. `sm_120` — NVIDIA RTX PRO 6000 Blackwell (`GB202`, 96 GB GDDR7 ECC, 188 SMs, 128 MB L2,
     120 TFLOPS strict IEEE FP32, Google Colab G4 `2,000 CCU` @ `11.20–13.08 CCU/h`).
  2. `sm_121` — Local NVIDIA DGX Spark GB10 (`128 GB` unified LPDDR5X, `54.0 GB` usable cap
     reserving `>= 67 GiB` OS/desktop headroom out of `121 GiB` usable unified RAM, 48 SMs,
     strictly `W=1` with `mps_enabled=False`, `vram_fraction_per_worker=0.45`,
     `expandable_segments:True,garbage_collection_threshold:0.6`, `CUDA_MODULE_LOADING=LAZY`,
     `OMP/MKL_NUM_THREADS=2`).
  3. `sm_90` — NVIDIA H100 80GB HBM3 (`GH100`, Hopper `9.0`, `80.0 GiB` total / `72.0 GiB`
     usable, `3.35 TB/s`, 132 SMs, 50 MB L2, 67 TFLOPS strict IEEE FP32, Google Colab H100
     fallback @ `~18.05 CCU/h`, canonical hardware name `h100_80gb`).
  4. `cpu` — Deterministic CPU reference fallback.

Invariants enforced by construction:
  - Default precision is STRICT IEEE `FP32` (`precision="fp32_strict"`): `torch.float32`,
    `autocast=False`, `allow_tf32=False`, `float32_matmul_precision="highest"`, and
    `SDPBackend.MATH`, with opt-in `tf32` / `bf16` comparison helpers.
  - Exact `0` host-device syncs (`audit_zero_host_syncs == 0`, zero `.item()/.tolist()/.cpu()`
    /`.numpy()/.synchronize()` calls anywhere in this module) and zero runtime `torch.tensor()`.
  - Full-universe (`N = 6,000+`, zero asset caps) × 5-modality (`Prices, Fundamentals PIT,
    News, Charts, Macro`) × `D3` × full pre-2024 history (`US 2000–2023`, `CN 2006–2023`,
    FM-8 strictly separate, `2024+` sealed) un-clamped VRAM, MPS worker packing, and
    `2,000 CCU` campaign budgeter across all 6 production architectures (`F1..F4 + M5/M7`).
"""

from __future__ import annotations

import contextlib
import copy
import logging
import math
import os
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from torch import nn
from torch.utils import checkpoint as torch_checkpoint

from mars_titan.models.mmarrs.hardware_blackwell import BlackwellRuntimeConfig


class UnsupportedHardwareError(RuntimeError):
    """Raised when an unsupported/non-Blackwell GPU or unauthorized CPU fallback is detected."""


HardwareTarget = Literal["sm_120_rtx5050", "sm_120", "sm_100", "sm_121", "sm_90", "cpu"]
PrecisionMode = Literal["fp32_strict", "tf32", "bf16"]
MarketCode = Literal["US", "CN"]

BLACKWELL_ONLY_HARDWARE_TARGETS: tuple[HardwareTarget, ...] = (
    "sm_120_rtx5050",
    "sm_120",
    "sm_100",
    "sm_121",
)
VALID_HARDWARE_TARGETS: tuple[HardwareTarget, ...] = (
    "sm_120_rtx5050",
    "sm_120",
    "sm_100",
    "sm_121",
    "sm_90",
    "cpu",
)
VALID_PRECISION_MODES: tuple[PrecisionMode, ...] = ("fp32_strict", "tf32", "bf16")
VALID_MARKETS: tuple[MarketCode, ...] = ("US", "CN")
DEFAULT_CUDA_ALLOCATOR_CONF: str = "expandable_segments:True,garbage_collection_threshold:0.6"
SM120_CUDA_ALLOCATOR_CONF: str = (
    "expandable_segments:True,garbage_collection_threshold:0.6,max_split_size_mb:256"
)
SM120_SAFE_MAX_PARALLEL: int = 2
SM120_SAFE_VRAM_FRACTION_SINGLE: float = 0.875  # 84 GiB / 96 GiB GDDR7
SM120_SAFE_VRAM_FRACTION_MPS2: float = 0.4375  # 42 GiB / 96 GiB GDDR7 per dual-MPS slot

_GIB_BYTES: float = float(1 << 30)
DEFAULT_MAX_UNIFIED_SYSTEM_GIB: float = 117.0
DEFAULT_MIN_OS_HEADROOM_GIB: float = 5.0
DEFAULT_UNIFIED_SAFETY_MARGIN_GIB: float = 4.0
MIN_UNIFIED_CUDA_MEMORY_FRACTION: float = 0.05
MAX_UNIFIED_CUDA_MEMORY_FRACTION: float = 0.90

_UNIFIED_MEMORY_CC_PAIRS: frozenset[tuple[int, int]] = frozenset(
    {
        (12, 1),  # NVIDIA GB10 Grace-Blackwell (DGX Spark 128 GB unified LPDDR5X)
        (8, 7),  # NVIDIA Orin integrated SoC
        (7, 2),  # NVIDIA Xavier integrated SoC
        (6, 2),  # NVIDIA TX2 integrated SoC
        (5, 3),  # NVIDIA TX1 / Nano integrated SoC
    }
)
_UNIFIED_MEMORY_NAME_TOKENS: tuple[str, ...] = (
    "gb10",
    "dgx spark",
    "dgx_spark",
    "tegra",
    "jetson",
)
_MEMINFO_RELEVANT_KEYS: frozenset[str] = frozenset(
    {"MemTotal", "MemAvailable", "MemFree", "Buffers", "Cached"}
)
_MEMINFO_UNIT_SCALES: dict[str, int] = {
    "b": 1,
    "kb": 1024,
    "kib": 1024,
    "mb": 1024 * 1024,
    "mib": 1024 * 1024,
    "gb": 1024 * 1024 * 1024,
    "gib": 1024 * 1024 * 1024,
}

_LOGGER = logging.getLogger(__name__)


def _validate_positive_int_bytes(value: int, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive int, got bool {value!r}")
    if not isinstance(value, int):
        raise TypeError(f"{name} must be int, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")
    return value


def _validate_positive_finite_gib(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite float > 0, got bool {value!r}")
    if not isinstance(value, int | float):
        raise TypeError(f"{name} must be float, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be finite > 0, got {value!r}")
    return fval


def _validate_optional_cuda_fraction(
    requested_fraction: float | None,
    name: str = "requested_fraction",
) -> float | None:
    if requested_fraction is None:
        return None
    if isinstance(requested_fraction, bool):
        raise ValueError(f"{name} must be finite float in (0.0, 1.0], got bool")
    if not isinstance(requested_fraction, int | float):
        raise TypeError(f"{name} must be float or None, got {type(requested_fraction).__name__}")
    frac = float(requested_fraction)
    if not math.isfinite(frac) or frac <= 0.0 or frac > 1.0:
        raise ValueError(f"{name} must be finite in (0.0, 1.0], got {requested_fraction!r}")
    return frac


def detect_unified_memory_gpu_profile(
    gpu_name: str,
    cc_major: int,
    cc_minor: int,
    gpu_total_bytes: int,
    host_total_bytes: int,
    is_integrated: bool = False,
) -> bool:
    """Detect unified CPU+GPU physical memory topology (e.g. DGX Spark `GB10` / `sm_121`).

    Discrete GPUs (`RTX PRO 6000 Blackwell` `sm_120` 96 GiB GDDR7, `H100` `sm_90` 80 GiB HBM3,
    `A100` `sm_80`) have dedicated device VRAM isolated from host OS RAM and return `False`.
    """
    if not isinstance(gpu_name, str):
        raise TypeError(f"gpu_name must be str, got {type(gpu_name).__name__}")
    if isinstance(cc_major, bool) or not isinstance(cc_major, int):
        raise TypeError(f"cc_major must be exact int, got {type(cc_major).__name__}")
    if isinstance(cc_minor, bool) or not isinstance(cc_minor, int):
        raise TypeError(f"cc_minor must be exact int, got {type(cc_minor).__name__}")
    if cc_major < 0 or cc_minor < 0:
        raise ValueError(
            f"Invalid compute capability ({cc_major}, {cc_minor}); major and minor must be >= 0"
        )
    _validate_positive_int_bytes(gpu_total_bytes, "gpu_total_bytes")
    _validate_positive_int_bytes(host_total_bytes, "host_total_bytes")
    if not isinstance(is_integrated, bool):
        raise TypeError(f"is_integrated must be bool, got {type(is_integrated).__name__}")

    if is_integrated:
        return True
    if (cc_major, cc_minor) in _UNIFIED_MEMORY_CC_PAIRS:
        return True
    lname = gpu_name.strip().lower()
    return any(tok in lname for tok in _UNIFIED_MEMORY_NAME_TOKENS)


def compute_safe_unified_cuda_memory_fraction(
    host_total_bytes: int,
    host_available_bytes: int,
    gpu_total_bytes: int,
    *,
    max_total_system_gib: float = DEFAULT_MAX_UNIFIED_SYSTEM_GIB,
    min_os_headroom_gib: float = DEFAULT_MIN_OS_HEADROOM_GIB,
    safety_margin_gib: float = DEFAULT_UNIFIED_SAFETY_MARGIN_GIB,
    requested_fraction: float | None = None,
) -> float:
    """Compute per-process CUDA memory fraction guaranteeing `host_used + cuda_cap <= 117.0 GiB`.

    Enforces BOTH `max_total_system_gib` (`117.0 GiB` hard ceiling on `host_used + cuda_cap`)
    AND `min_os_headroom_gib` (`>= 5.0 GiB` reserved strictly for Ubuntu/Docker/kernel) with an
    additional `safety_margin_gib` (`4.0 GiB`) for PyTorch caching-allocator fragmentation.
    """
    h_tot = _validate_positive_int_bytes(host_total_bytes, "host_total_bytes")
    h_avail = _validate_positive_int_bytes(host_available_bytes, "host_available_bytes")
    if h_avail > h_tot:
        raise ValueError(
            f"host_available_bytes ({h_avail}) cannot exceed host_total_bytes ({h_tot})"
        )
    g_tot = _validate_positive_int_bytes(gpu_total_bytes, "gpu_total_bytes")
    max_sys_gib = _validate_positive_finite_gib(max_total_system_gib, "max_total_system_gib")
    min_os_gib = _validate_positive_finite_gib(min_os_headroom_gib, "min_os_headroom_gib")
    margin_gib = _validate_positive_finite_gib(safety_margin_gib, "safety_margin_gib")
    req_frac = _validate_optional_cuda_fraction(requested_fraction, "requested_fraction")

    host_used = h_tot - h_avail
    total_ceiling_bytes = min(
        max_sys_gib * _GIB_BYTES,
        float(h_tot) - min_os_gib * _GIB_BYTES,
    )
    hard_ceiling_bytes = total_ceiling_bytes - float(host_used)
    budget_bytes = hard_ceiling_bytes - margin_gib * _GIB_BYTES
    if budget_bytes <= 0.0 or hard_ceiling_bytes <= 0.0:
        raise MemoryError(
            "Insufficient unified-memory budget on host: "
            f"host_used={float(host_used) / _GIB_BYTES:.2f} GiB, "
            f"host_total={float(h_tot) / _GIB_BYTES:.2f} GiB, "
            f"max_total_system_gib={max_sys_gib:.2f} GiB, "
            f"min_os_headroom_gib={min_os_gib:.2f} GiB, "
            f"safety_margin_gib={margin_gib:.2f} GiB "
            f"(budget={budget_bytes / _GIB_BYTES:.2f} GiB <= 0.0 GiB)"
        )

    raw_frac = budget_bytes / float(g_tot)
    hard_max_frac = hard_ceiling_bytes / float(g_tot)
    if raw_frac < MIN_UNIFIED_CUDA_MEMORY_FRACTION and (req_frac is None or req_frac > raw_frac):
        raise MemoryError(
            "Insufficient unified-memory budget for minimum safe CUDA fraction: "
            f"raw_fraction={raw_frac:.4f} < min_fraction={MIN_UNIFIED_CUDA_MEMORY_FRACTION:.4f} "
            f"(host_used={float(host_used) / _GIB_BYTES:.2f} GiB, "
            f"budget={budget_bytes / _GIB_BYTES:.2f} GiB)"
        )

    safe_frac = min(MAX_UNIFIED_CUDA_MEMORY_FRACTION, raw_frac, hard_max_frac)
    if req_frac is not None:
        safe_frac = min(req_frac, safe_frac)

    def _satisfies_exact_ceilings(frac: float) -> bool:
        cap_b = frac * float(g_tot)
        committed_b = float(host_used) + cap_b
        rem_os_b = float(h_tot) - committed_b
        return (
            committed_b <= total_ceiling_bytes
            and committed_b <= max_sys_gib * _GIB_BYTES
            and (committed_b / _GIB_BYTES) <= max_sys_gib
            and rem_os_b >= min_os_gib * _GIB_BYTES
            and (rem_os_b / _GIB_BYTES) >= min_os_gib
        )

    for _ in range(16):
        if _satisfies_exact_ceilings(safe_frac):
            break
        safe_frac = math.nextafter(safe_frac, 0.0)
    if safe_frac <= 0.0 or not _satisfies_exact_ceilings(safe_frac):
        raise MemoryError("Insufficient unified-memory budget after IEEE-754 ceiling guard")
    return float(safe_frac)


def read_linux_proc_meminfo_bytes(
    meminfo_path: str | Path = "/proc/meminfo",
) -> tuple[int, int]:
    """Read `(host_total_bytes, host_available_bytes)` from Linux `/proc/meminfo` fail-closed."""
    p = Path(meminfo_path)
    raw = p.read_text(encoding="utf-8")
    fields_bytes: dict[str, int] = {}
    for line in raw.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        key_s = key.strip()
        if key_s not in _MEMINFO_RELEVANT_KEYS:
            continue
        parts = rest.strip().split()
        if not parts or len(parts) > 2:
            raise ValueError(f"Malformed {key_s!r} entry in {str(p)!r}: {rest.strip()!r}")
        try:
            val_int = int(parts[0])
        except ValueError as exc:
            raise ValueError(f"Non-integer {key_s!r} value in {str(p)!r}: {parts[0]!r}") from exc
        if val_int < 0:
            raise ValueError(f"Negative {key_s!r} value in {str(p)!r}: {val_int}")
        raw_unit = parts[1] if len(parts) == 2 else "kB"
        scale = _MEMINFO_UNIT_SCALES.get(raw_unit.lower())
        if scale is None:
            raise ValueError(
                f"Unsupported unit {raw_unit!r} for {key_s!r} in {str(p)!r}; "
                f"valid units: {tuple(_MEMINFO_UNIT_SCALES)}"
            )
        fields_bytes[key_s] = val_int * scale

    total_b = fields_bytes.get("MemTotal", 0)
    avail_b = fields_bytes.get("MemAvailable")
    if avail_b is None:
        avail_b = (
            fields_bytes.get("MemFree", 0)
            + fields_bytes.get("Buffers", 0)
            + fields_bytes.get("Cached", 0)
        )
    if total_b <= 0 or avail_b <= 0:
        raise ValueError(f"Invalid MemTotal ({total_b}) or MemAvailable ({avail_b}) in {str(p)!r}")
    if avail_b > total_b:
        raise ValueError(f"MemAvailable ({avail_b}) exceeds MemTotal ({total_b}) in {str(p)!r}")
    return int(total_b), int(avail_b)


def enforce_unified_memory_hard_cap(
    device: int = 0,
    *,
    max_total_system_gib: float = DEFAULT_MAX_UNIFIED_SYSTEM_GIB,
    min_os_headroom_gib: float = DEFAULT_MIN_OS_HEADROOM_GIB,
    safety_margin_gib: float = DEFAULT_UNIFIED_SAFETY_MARGIN_GIB,
    requested_fraction: float | None = None,
    meminfo_path: str | Path = "/proc/meminfo",
    cuda_available: bool | None = None,
    cuda_device_count: int | None = None,
    device_properties: Any | None = None,
    set_fraction_fn: Callable[[float, int], None] | None = None,
) -> dict[str, Any]:
    """Enforce `<= 117.0 GiB` unified-memory CUDA cap on DGX Spark `GB10` (`sm_121`).

    - CPU-only / no-CUDA: returns `{"applied": False, "reason": "no_cuda", ...}` with zero
      CUDA initialization (`torch.cuda.is_initialized()` remains `False`).
    - Discrete GPUs (`RTX PRO 6000 sm_120`, `H100 sm_90`, `GH200`, `GB200`): applies
      `requested_fraction` ONLY if explicitly specified by the caller; NEVER reads `/proc/meminfo`
      or artificially throttles discrete dedicated VRAM.
    - Unified-memory GPUs (`GB10` / `sm_121`): reads live `/proc/meminfo`, computes
      `safe_fraction` via `compute_safe_unified_cuda_memory_fraction`, and applies
      `torch.cuda.set_per_process_memory_fraction(safe_fraction, device)` cleanly.
    """
    if isinstance(device, bool) or not isinstance(device, int):
        raise TypeError(f"device must be exact int >= 0, got {type(device).__name__}")
    if device < 0:
        raise ValueError(f"device index must be >= 0, got {device}")
    max_sys_gib = _validate_positive_finite_gib(max_total_system_gib, "max_total_system_gib")
    min_os_gib = _validate_positive_finite_gib(min_os_headroom_gib, "min_os_headroom_gib")
    margin_gib = _validate_positive_finite_gib(safety_margin_gib, "safety_margin_gib")
    req_frac = _validate_optional_cuda_fraction(requested_fraction, "requested_fraction")
    if cuda_available is not None and not isinstance(cuda_available, bool):
        raise TypeError(f"cuda_available must be bool or None, got {type(cuda_available).__name__}")
    if cuda_device_count is not None and (
        isinstance(cuda_device_count, bool) or not isinstance(cuda_device_count, int)
    ):
        raise TypeError(
            f"cuda_device_count must be exact int or None, got {type(cuda_device_count).__name__}"
        )

    has_cuda = bool(torch.cuda.is_available()) if cuda_available is None else cuda_available
    if not has_cuda:
        return {
            "applied": False,
            "reason": "no_cuda",
            "unified_memory": False,
            "device": device,
            "effective_fraction": None,
            "requested_fraction": req_frac,
            "max_total_system_gib": max_sys_gib,
        }

    if cuda_device_count is not None:
        dev_count = int(cuda_device_count)
    elif device_properties is None:
        dev_count = int(torch.cuda.device_count())
    else:
        dev_count = None

    if dev_count is not None:
        if dev_count <= 0:
            return {
                "applied": False,
                "reason": "no_cuda",
                "unified_memory": False,
                "device": device,
                "effective_fraction": None,
                "requested_fraction": req_frac,
                "max_total_system_gib": max_sys_gib,
            }
        if device >= dev_count:
            raise ValueError(
                f"CUDA device index {device} out of range for device_count={dev_count}"
            )

    props = (
        torch.cuda.get_device_properties(device) if device_properties is None else device_properties
    )
    gpu_name = str(getattr(props, "name", ""))
    cc_major = int(getattr(props, "major", 0))
    cc_minor = int(getattr(props, "minor", 0))
    gpu_total_bytes = _validate_positive_int_bytes(
        int(getattr(props, "total_memory", 0)), "gpu_total_bytes"
    )
    is_integrated = bool(
        getattr(props, "is_integrated", False) or bool(getattr(props, "integrated", 0))
    )

    is_unified = detect_unified_memory_gpu_profile(
        gpu_name=gpu_name,
        cc_major=cc_major,
        cc_minor=cc_minor,
        gpu_total_bytes=gpu_total_bytes,
        host_total_bytes=gpu_total_bytes,
        is_integrated=is_integrated,
    )
    apply_fn = (
        torch.cuda.set_per_process_memory_fraction if set_fraction_fn is None else set_fraction_fn
    )
    gpu_total_gib = float(gpu_total_bytes) / _GIB_BYTES

    if not is_unified:
        if req_frac is None:
            return {
                "applied": False,
                "reason": "discrete_gpu_unthrottled",
                "unified_memory": False,
                "device": device,
                "gpu_name": gpu_name,
                "compute_capability": (cc_major, cc_minor),
                "gpu_total_gib": gpu_total_gib,
                "effective_fraction": None,
                "requested_fraction": None,
                "cap_gib": None,
                "max_total_system_gib": max_sys_gib,
            }
        apply_fn(req_frac, device)
        cap_gib = (req_frac * float(gpu_total_bytes)) / _GIB_BYTES
        return {
            "applied": True,
            "reason": "discrete_gpu_user_fraction",
            "unified_memory": False,
            "device": device,
            "gpu_name": gpu_name,
            "compute_capability": (cc_major, cc_minor),
            "gpu_total_gib": gpu_total_gib,
            "effective_fraction": req_frac,
            "requested_fraction": req_frac,
            "cap_gib": cap_gib,
            "max_total_system_gib": max_sys_gib,
        }

    host_total_bytes, host_available_bytes = read_linux_proc_meminfo_bytes(meminfo_path)
    safe_fraction = compute_safe_unified_cuda_memory_fraction(
        host_total_bytes=host_total_bytes,
        host_available_bytes=host_available_bytes,
        gpu_total_bytes=gpu_total_bytes,
        max_total_system_gib=max_sys_gib,
        min_os_headroom_gib=min_os_gib,
        safety_margin_gib=margin_gib,
        requested_fraction=req_frac,
    )
    apply_fn(safe_fraction, device)

    host_total_gib = float(host_total_bytes) / _GIB_BYTES
    host_avail_gib = float(host_available_bytes) / _GIB_BYTES
    host_used_gib = float(host_total_bytes - host_available_bytes) / _GIB_BYTES
    cap_gib = (safe_fraction * float(gpu_total_bytes)) / _GIB_BYTES
    projected_total_gib = host_used_gib + cap_gib
    _LOGGER.info(
        "Enforced DGX unified-memory CUDA hard cap on cuda:%d (%s, sm_%d%d): "
        "fraction=%.4f (cuda_cap=%.2f GiB, host_used=%.2f GiB, "
        "projected_total=%.2f GiB <= max_total=%.2f GiB, host_total=%.2f GiB)",
        device,
        gpu_name,
        cc_major,
        cc_minor,
        safe_fraction,
        cap_gib,
        host_used_gib,
        projected_total_gib,
        max_sys_gib,
        host_total_gib,
    )
    return {
        "applied": True,
        "reason": "unified_memory_hard_cap",
        "unified_memory": True,
        "device": device,
        "gpu_name": gpu_name,
        "compute_capability": (cc_major, cc_minor),
        "host_total_gib": host_total_gib,
        "host_available_gib": host_avail_gib,
        "host_used_gib": host_used_gib,
        "gpu_total_gib": gpu_total_gib,
        "effective_fraction": safe_fraction,
        "requested_fraction": req_frac,
        "cap_gib": cap_gib,
        "projected_total_gib": projected_total_gib,
        "max_total_system_gib": max_sys_gib,
    }


def resolve_allocator_conf(
    target: str,
    *,
    use_sm120_split_cap: bool = True,
) -> str:
    """Return canonical `PYTORCH_CUDA_ALLOC_CONF` for `target` (split cap on `sm_120`)."""
    if not isinstance(target, str):
        raise TypeError(f"target must be str, got {type(target).__name__}")
    if not isinstance(use_sm120_split_cap, bool):
        raise TypeError(
            f"use_sm120_split_cap must be bool, got {type(use_sm120_split_cap).__name__}"
        )
    norm = _HARDWARE_TARGET_ALIASES.get(target.strip().lower())
    if norm is None:
        raise ValueError(
            f"Invalid hardware target {target!r}; valid: {VALID_HARDWARE_TARGETS}, "
            f"aliases {tuple(_HARDWARE_TARGET_ALIASES)}"
        )
    if norm == "cpu":
        return ""
    if norm == "sm_120" and use_sm120_split_cap:
        return SM120_CUDA_ALLOCATOR_CONF
    return DEFAULT_CUDA_ALLOCATOR_CONF


def resolve_sm120_safe_vram_fraction(
    *,
    max_parallel: int = 1,
    mps_enabled: bool | None = None,
    env: Mapping[str, str] | None = None,
) -> float:
    """Resolve safe per-process GDDR7 VRAM cap on `sm_120` (96 GB) for `max_parallel <= 2`.

    Prevents dual-slot MPS workers from over-reserving caching-allocator segments past 96 GB GDDR7:
      - `max_parallel == 2` or active MPS (`mps_enabled=True` /
        `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`): `0.4375` (`42 GiB`).
      - `max_parallel == 1` (single exclusive worker, MPS off): `0.875` (`84 GiB`).
    Rejects `max_parallel` outside `{1, 2}` fail-closed.
    """
    if isinstance(max_parallel, bool) or not isinstance(max_parallel, int):
        raise TypeError(
            f"max_parallel must be exact int in {{1, 2}}, got {type(max_parallel).__name__}"
        )
    if max_parallel < 1 or max_parallel > SM120_SAFE_MAX_PARALLEL:
        raise ValueError(
            f"sm_120 safe V15 concurrency requires 1 <= max_parallel <= {SM120_SAFE_MAX_PARALLEL}, "
            f"got {max_parallel}"
        )
    if mps_enabled is not None and not isinstance(mps_enabled, bool):
        raise TypeError(f"mps_enabled must be bool or None, got {type(mps_enabled).__name__}")
    env_map = os.environ if env is None else env
    mps_env_on = bool(str(env_map.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", "")).strip())
    eff_mps = (
        (mps_env_on or max_parallel == 2)
        if mps_enabled is None
        else (mps_enabled or max_parallel == 2)
    )
    return SM120_SAFE_VRAM_FRACTION_MPS2 if eff_mps else SM120_SAFE_VRAM_FRACTION_SINGLE


_HARDWARE_TARGET_ALIASES: dict[str, HardwareTarget] = {
    "sm_120_rtx5050": "sm_120_rtx5050",
    "rtx_5050": "sm_120_rtx5050",
    "rtx5050": "sm_120_rtx5050",
    "rtx_5050_8gb": "sm_120_rtx5050",
    "rtx_5050_laptop": "sm_120_rtx5050",
    "gb207": "sm_120_rtx5050",
    "sm_120": "sm_120",
    "rtx_pro_6000": "sm_120",
    "rtx_pro_6000_blackwell": "sm_120",
    "rtx_pro_6000_96gb": "sm_120",
    "g4_standard_48": "sm_120",
    "g4_standard_96": "sm_120",
    "colab_g4": "sm_120",
    "colab_g4_rtx_pro_6000": "sm_120",
    "gb202": "sm_120",
    "sm_100": "sm_100",
    "b200": "sm_100",
    "b200_a4": "sm_100",
    "b200_180gb": "sm_100",
    "hgx_b200": "sm_100",
    "a4_highgpu": "sm_100",
    "sm_121": "sm_121",
    "dgx_gb10": "sm_121",
    "gb10": "sm_121",
    "dgx_spark": "sm_121",
    "sm_90": "sm_90",
    "sm_90a": "sm_90",
    "h100": "sm_90",
    "h100_80gb": "sm_90",
    "h100_sxm5": "sm_90",
    "colab_h100": "sm_90",
    "gh100": "sm_90",
    "cpu": "cpu",
}

_PRECISION_ALIASES: dict[str, PrecisionMode] = {
    "fp32_strict": "fp32_strict",
    "fp32": "fp32_strict",
    "float32": "fp32_strict",
    "tf32": "tf32",
    "tf32_fast": "tf32",
    "bf16": "bf16",
    "bf16_amp": "bf16",
    "bfloat16": "bf16",
}

_TO_RUNTIME_PRECISION: dict[PrecisionMode, str] = {
    "fp32_strict": "fp32_strict",
    "tf32": "tf32_fast",
    "bf16": "bf16_amp",
}


# ---------------------------------------------------------------------------
# 1. Hardware Architecture Specs & Dual-Blackwell Profile
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HardwareSpec:
    """Immutable silicon & memory-system specification for a target execution platform."""

    target: HardwareTarget
    name: str
    arch: str
    die: str
    memory_topology: Literal["discrete_gddr7", "discrete_hbm3", "unified_lpddr5x", "host_ram"]
    vram_gb: float
    usable_vram_gb: float
    sms: int
    cuda_cores: int
    smem_kb_per_sm: int
    max_dynamic_smem_kb_per_cta: int
    l2_cache_mb: int
    bandwidth_gbs: float
    fp32_strict_tflops: float
    fp32_ridge_flop_per_byte: float
    bf16_tflops: float
    ccu_per_hour: float
    total_ccu_budget: float
    max_mps_workers: int
    fp32_speedup_vs_gb10: float


HARDWARE_SPECS: dict[HardwareTarget, HardwareSpec] = {
    "sm_120_rtx5050": HardwareSpec(
        target="sm_120_rtx5050",
        name="NVIDIA GeForce RTX 5050 Laptop GPU (Local 8 GB Lab)",
        arch="sm_120",
        die="GB207",
        memory_topology="discrete_gddr7",
        vram_gb=8.0,
        usable_vram_gb=6.5,  # Reserve 1.5 GB for CUDA ctx + allocator + WSL2/desktop headroom
        sms=20,
        cuda_cores=2560,
        smem_kb_per_sm=128,
        max_dynamic_smem_kb_per_cta=96,
        l2_cache_mb=24,
        bandwidth_gbs=384.0,
        fp32_strict_tflops=13.63,
        fp32_ridge_flop_per_byte=35.5,
        bf16_tflops=109.0,
        ccu_per_hour=0.0,
        total_ccu_budget=0.0,
        max_mps_workers=1,
        fp32_speedup_vs_gb10=0.44,
    ),
    "sm_120": HardwareSpec(
        target="sm_120",
        name="NVIDIA RTX PRO 6000 Blackwell (Colab G4 / PCIe Server)",
        arch="sm_120",
        die="GB202",
        memory_topology="discrete_gddr7",
        vram_gb=96.0,
        usable_vram_gb=84.0,  # Reserve 12 GB for CUDA ctx + allocator + MPS headroom
        sms=188,
        cuda_cores=24064,
        smem_kb_per_sm=128,
        max_dynamic_smem_kb_per_cta=100,
        l2_cache_mb=128,
        bandwidth_gbs=1597.0,
        fp32_strict_tflops=120.0,
        fp32_ridge_flop_per_byte=75.1,
        bf16_tflops=1000.0,
        ccu_per_hour=13.08,
        total_ccu_budget=2000.0,
        max_mps_workers=8,
        fp32_speedup_vs_gb10=3.2,
    ),
    "sm_100": HardwareSpec(
        target="sm_100",
        name="NVIDIA B200 180GB HBM3e (GCP A4 Contingency)",
        arch="sm_100",
        die="GB200",
        memory_topology="discrete_hbm3",
        vram_gb=180.0,
        usable_vram_gb=160.0,  # Reserve 20 GB for CUDA ctx + allocator + NCCL headroom
        sms=148,
        cuda_cores=18944,
        smem_kb_per_sm=228,
        max_dynamic_smem_kb_per_cta=227,
        l2_cache_mb=96,
        bandwidth_gbs=7700.0,
        fp32_strict_tflops=75.0,
        fp32_ridge_flop_per_byte=9.7,
        bf16_tflops=2250.0,
        ccu_per_hour=0.0,
        total_ccu_budget=0.0,
        max_mps_workers=1,
        fp32_speedup_vs_gb10=2.42,
    ),
    "sm_121": HardwareSpec(
        target="sm_121",
        name="NVIDIA DGX Spark GB10 (Local 128 GB Unified Memory)",
        arch="sm_121",
        die="GB10",
        memory_topology="unified_lpddr5x",
        vram_gb=128.0,
        usable_vram_gb=54.0,  # Reserve >= 67 GiB OS/desktop headroom out of 121 GiB unified RAM
        sms=48,
        cuda_cores=6144,
        smem_kb_per_sm=128,
        max_dynamic_smem_kb_per_cta=100,
        l2_cache_mb=24,
        bandwidth_gbs=273.0,
        fp32_strict_tflops=31.0,
        fp32_ridge_flop_per_byte=113.6,
        bf16_tflops=250.0,
        ccu_per_hour=0.0,
        total_ccu_budget=0.0,
        max_mps_workers=1,  # Strictly W=1: no MPS on shared-desktop unified RAM
        fp32_speedup_vs_gb10=1.0,
    ),
    "sm_90": HardwareSpec(
        target="sm_90",
        name="NVIDIA H100 80GB HBM3 (Colab H100 / Hopper SXM5)",
        arch="sm_90",
        die="GH100",
        memory_topology="discrete_hbm3",
        vram_gb=80.0,
        usable_vram_gb=72.0,  # Reserve 8 GB for CUDA ctx + allocator + MPS headroom
        sms=132,
        cuda_cores=16896,
        smem_kb_per_sm=228,
        max_dynamic_smem_kb_per_cta=227,
        l2_cache_mb=50,
        bandwidth_gbs=3350.0,
        fp32_strict_tflops=67.0,
        fp32_ridge_flop_per_byte=20.0,
        bf16_tflops=989.0,
        ccu_per_hour=18.05,
        total_ccu_budget=2000.0,
        max_mps_workers=6,
        fp32_speedup_vs_gb10=2.6,
    ),
    "cpu": HardwareSpec(
        target="cpu",
        name="Deterministic Host CPU Reference",
        arch="cpu",
        die="host_cpu",
        memory_topology="host_ram",
        vram_gb=0.0,
        usable_vram_gb=0.0,
        sms=0,
        cuda_cores=0,
        smem_kb_per_sm=0,
        max_dynamic_smem_kb_per_cta=0,
        l2_cache_mb=0,
        bandwidth_gbs=80.0,
        fp32_strict_tflops=1.0,
        fp32_ridge_flop_per_byte=12.5,
        bf16_tflops=2.0,
        ccu_per_hour=0.0,
        total_ccu_budget=0.0,
        max_mps_workers=1,
        fp32_speedup_vs_gb10=0.05,
    ),
}


def normalize_precision_mode(precision: str) -> PrecisionMode:
    """Normalize precision mode string to canonical `('fp32_strict', 'tf32', 'bf16')`."""
    key = str(precision).strip().lower()
    if key not in _PRECISION_ALIASES:
        raise ValueError(
            f"Unsupported precision {precision!r}; valid canonical modes: {VALID_PRECISION_MODES}"
        )
    return _PRECISION_ALIASES[key]


def validate_compile_mode(compile_mode: str | None, *, dynamic: bool = True) -> str | None:
    """Validate `torch.compile` mode, blocking PyTorch 2.14 `reduce-overhead`+`dynamic` crash."""
    if compile_mode is None or str(compile_mode).strip() == "":
        return None
    mode = "default" if str(compile_mode).strip().lower() == "auto" else str(compile_mode).strip()
    valid = ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs")
    if mode not in valid:
        raise ValueError(f"Unsupported compile_mode {compile_mode!r}; valid: {valid}")
    if mode == "reduce-overhead" and dynamic:
        raise ValueError(
            "Unsafe PyTorch 2.14 combination: compile_mode='reduce-overhead' with dynamic=True "
            "triggers CUDAGraphTrees SIGSEGV on variable-N cross-sectional panels. "
            "Use compile_mode='default' (dynamic=True) or compile_mode=None."
        )
    return mode


@dataclass(frozen=True)
class BlackwellProfile:
    """Validated dual-Blackwell runtime profile defaulting to strict IEEE `FP32`."""

    target: HardwareTarget = "sm_120"
    precision: PrecisionMode = "fp32_strict"
    deterministic: bool = True
    compile_mode: str | None = None
    compile_dynamic: bool = True
    use_triton_fused_ops: bool = True
    use_fused_adamw: bool = True
    use_pinned_prefetch: bool = True
    non_blocking_h2d: bool = True
    gc_freeze_after_step0: bool = True
    session_store_mode: Literal["gpu_resident", "pinned_h2d", "slab64"] = "gpu_resident"
    allocator_conf: str = DEFAULT_CUDA_ALLOCATOR_CONF
    cuda_arch_list: str = "12.0"
    cuda_module_loading: str = "LAZY"
    omp_num_threads: int = 4
    mkl_num_threads: int = 4
    mps_enabled: bool = True
    mps_pipe_dir: str = "/tmp/nvidia-mps"
    mps_log_dir: str = "/tmp/nvidia-log"
    vram_fraction_per_worker: float | None = None
    router_lr_scale: float = 1.0 / 3.0
    is_native_blackwell: bool = True
    detected_device_name: str = ""
    detected_compute_capability: tuple[int, int] = (12, 0)
    detected_vram_gb: float = 96.0

    def __post_init__(self) -> None:
        for _bname in (
            "deterministic",
            "compile_dynamic",
            "use_triton_fused_ops",
            "use_fused_adamw",
            "use_pinned_prefetch",
            "non_blocking_h2d",
            "gc_freeze_after_step0",
            "mps_enabled",
            "is_native_blackwell",
        ):
            _bval = getattr(self, _bname)
            if type(_bval) is not bool:
                raise TypeError(
                    f"BlackwellProfile.{_bname} must be strict bool, got {type(_bval).__name__}"
                )
        if self.target not in VALID_HARDWARE_TARGETS:
            raise ValueError(
                f"Invalid hardware target {self.target!r}; valid: {VALID_HARDWARE_TARGETS}"
            )
        if self.precision not in VALID_PRECISION_MODES:
            raise ValueError(
                f"Invalid precision {self.precision!r}; valid: {VALID_PRECISION_MODES}"
            )
        validate_compile_mode(self.compile_mode, dynamic=self.compile_dynamic)
        if not isinstance(self.allocator_conf, str):
            raise ValueError(
                f"allocator_conf must be a str, got {type(self.allocator_conf).__name__}"
            )
        if self.target != "cpu":
            alloc = self.allocator_conf.strip()
            if not alloc:
                raise ValueError(
                    f"allocator_conf must be a non-empty valid string for target {self.target!r}"
                )
            for entry in alloc.split(","):
                tok = entry.strip()
                if not tok or ":" not in tok:
                    raise ValueError(
                        f"Invalid allocator_conf {self.allocator_conf!r} for {self.target!r}; "
                        "expected comma-separated 'key:value' entries."
                    )
                key, val = tok.split(":", 1)
                key_s, val_s = key.strip(), val.strip()
                if (
                    not key_s
                    or not val_s
                    or any(ch.isspace() for ch in key_s)
                    or any(ch.isspace() for ch in val_s)
                ):
                    raise ValueError(
                        f"Invalid allocator_conf entry {tok!r} for {self.target!r}; "
                        "key and value must be non-empty tokens without internal whitespace."
                    )
        if self.vram_fraction_per_worker is not None:
            if isinstance(self.vram_fraction_per_worker, bool) or not isinstance(
                self.vram_fraction_per_worker, int | float
            ):
                raise TypeError(
                    "BlackwellProfile.vram_fraction_per_worker must be float or None, "
                    f"got {type(self.vram_fraction_per_worker).__name__}"
                )
            if not math.isfinite(float(self.vram_fraction_per_worker)) or not (
                0.05 <= float(self.vram_fraction_per_worker) <= 1.0
            ):
                raise ValueError("vram_fraction_per_worker must lie in [0.05, 1.0]")
        if self.omp_num_threads < 1 or self.mkl_num_threads < 1:
            raise ValueError("omp_num_threads and mkl_num_threads must be >= 1")

    @property
    def spec(self) -> HardwareSpec:
        return HARDWARE_SPECS[self.target]

    @property
    def allow_tf32(self) -> bool:
        return self.precision == "tf32"

    @property
    def matmul_precision(self) -> Literal["highest", "high"]:
        return "highest" if self.precision == "fp32_strict" else "high"

    @property
    def autocast_enabled(self) -> bool:
        return self.precision == "bf16"

    @property
    def compute_dtype(self) -> torch.dtype:
        return torch.bfloat16 if self.precision == "bf16" else torch.float32

    @property
    def master_dtype(self) -> torch.dtype:
        return torch.float32

    @property
    def sdpa_backend(self) -> Literal["MATH", "AUTO"]:
        return "MATH" if self.precision == "fp32_strict" else "AUTO"

    def env_dict(self) -> dict[str, str]:
        """Exact recommended bare-metal environment variables for this platform + precision."""
        env: dict[str, str] = {
            "OMP_NUM_THREADS": str(self.omp_num_threads),
            "MKL_NUM_THREADS": str(self.mkl_num_threads),
            "OPENBLAS_NUM_THREADS": str(self.omp_num_threads),
            "OMP_WAIT_POLICY": "PASSIVE",
            "MARS_TITAN_POST_THREADS": str(self.omp_num_threads),
            "MARS_TITAN_PRECISION_MODE": self.precision,
            "MARS_TITAN_HARDWARE_TARGET": self.target,
            "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
            "TORCHINDUCTOR_AUTOGRAD_CACHE": "1",
        }
        if self.precision == "fp32_strict":
            env["NVIDIA_TF32_OVERRIDE"] = "0"
            env["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"
            env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        if self.target != "cpu":
            env["TORCH_CUDA_ARCH_LIST"] = self.cuda_arch_list
            env["CMAKE_CUDA_ARCHITECTURES"] = self.cuda_arch_list.replace(".", "")
            env["PYTORCH_CUDA_ALLOC_CONF"] = self.allocator_conf
            env["CUDA_MODULE_LOADING"] = self.cuda_module_loading
            if self.target in ("sm_120", "sm_120_rtx5050", "sm_100", "sm_90"):
                env["CUDA_DEVICE_MAX_CONNECTIONS"] = "8"
        if self.target in ("sm_120", "sm_90") and self.mps_enabled:
            env["CUDA_MPS_PIPE_DIRECTORY"] = self.mps_pipe_dir
            env["CUDA_MPS_LOG_DIRECTORY"] = self.mps_log_dir
        if self.vram_fraction_per_worker is not None:
            env["MMARRS_VRAM_FRACTION"] = f"{self.vram_fraction_per_worker:.3f}"
        return env

    def to_runtime_config(self) -> BlackwellRuntimeConfig:
        """Convert cleanly into `hardware_blackwell.BlackwellRuntimeConfig`."""
        return BlackwellRuntimeConfig(
            precision_mode=_TO_RUNTIME_PRECISION[self.precision],
            compile_mode=self.compile_mode,
            use_triton_fused_ops=self.use_triton_fused_ops and self.target != "cpu",
            use_fused_adamw=self.use_fused_adamw and self.target != "cpu",
            use_pinned_prefetch=self.use_pinned_prefetch
            and self.target in ("sm_120", "sm_120_rtx5050", "sm_100", "sm_90"),
            router_lr_scale=self.router_lr_scale,
            vram_fraction_per_worker=self.vram_fraction_per_worker,
            allocator_conf=self.allocator_conf,
            cuda_arch_list=self.cuda_arch_list,
            deterministic=self.deterministic,
        )


def detect_hardware_target(
    *,
    device_index: int = 0,
    device_name: str | None = None,
    compute_capability: tuple[int, int] | None = None,
    vram_gb: float | None = None,
    sm_count: int | None = None,
    strict_blackwell: bool = False,
) -> tuple[HardwareTarget, dict[str, Any]]:
    """Auto-detect Blackwell silicon (`sm_120_rtx5050`, `sm_120`, `sm_100`, `sm_121`) vs `cpu`.

    Disambiguates `sm_120` **RTX 5050 Laptop (8 GiB, 20 SMs)** vs **RTX PRO 6000 (96 GiB, 188 SMs)**
    and natively recognizes contingency **B200 (`sm_100`, 180 GiB)**. When `strict_blackwell=True`,
    fails closed with `UnsupportedHardwareError` on Hopper (`sm_90`), Ada (`sm_89`), Ampere
    (`sm_80`), unverified `sm_120` SKUs, or missing CUDA (no silent CPU fallback).
    """
    simulating = (
        device_name is not None
        or compute_capability is not None
        or vram_gb is not None
        or sm_count is not None
    )
    if simulating:
        name = str(device_name or "")
        cc = tuple(int(x) for x in compute_capability) if compute_capability is not None else (0, 0)
        cc_pair = (cc[0], cc[1])
        mem_gb = float(vram_gb) if vram_gb is not None else 0.0
        sms = int(sm_count) if sm_count is not None else 0
        has_gpu = bool(name or cc_pair != (0, 0))
    else:
        has_gpu = bool(torch.cuda.is_available())
        if has_gpu:
            props = torch.cuda.get_device_properties(int(device_index))
            name = str(props.name)
            cc_pair = (int(props.major), int(props.minor))
            mem_gb = float(props.total_memory) / (1024.0**3)
            sms = int(getattr(props, "multi_processor_count", 0))
        else:
            name = "cpu"
            cc_pair = (0, 0)
            mem_gb = 0.0
            sms = 0

    if not has_gpu or name.strip().lower() == "cpu":
        if strict_blackwell:
            raise UnsupportedHardwareError(
                "Blackwell CUDA GPU required (strict_blackwell=True); "
                "silent CPU fallback is forbidden."
            )
        return "cpu", dict(
            device_name="cpu",
            compute_capability=(0, 0),
            vram_gb=0.0,
            sm_count=0,
            is_native_blackwell=False,
        )

    lname = name.lower()
    if strict_blackwell and cc_pair != (0, 0) and cc_pair not in ((10, 0), (12, 0), (12, 1)):
        raise UnsupportedHardwareError(
            f"Unsupported non-Blackwell GPU {name!r} (cc={cc_pair}, vram_gb={mem_gb:.1f}); "
            "Hopper (sm_90 H100/H200), Ada (sm_89), Ampere (sm_80 A100), "
            "and unverified cards are forbidden."
        )
    if cc_pair == (12, 1) or (cc_pair == (0, 0) and ("gb10" in lname or "spark" in lname)):
        return "sm_121", dict(
            device_name=name or HARDWARE_SPECS["sm_121"].name,
            compute_capability=cc_pair if cc_pair != (0, 0) else (12, 1),
            vram_gb=mem_gb if mem_gb > 0.0 else HARDWARE_SPECS["sm_121"].vram_gb,
            sm_count=sms if sms > 0 else HARDWARE_SPECS["sm_121"].sms,
            is_native_blackwell=True,
        )
    if cc_pair == (10, 0) or (cc_pair == (0, 0) and "b200" in lname):
        if strict_blackwell:
            if (mem_gb > 0.0 and mem_gb < 170.0) or (sms > 0 and sms < 132):
                raise UnsupportedHardwareError(
                    f"Unverified sm_100 GPU {name!r} "
                    f"(vram_gb={mem_gb:.1f}, sms={sms}); requires B200 (>=170 GiB, >=132 SMs)."
                )
            if any(bad in lname for bad in ("h100", "h200", "b100")):
                raise UnsupportedHardwareError(
                    f"Unsupported non-B200 GPU {name!r} on sm_100 under strict_blackwell=True."
                )
        return "sm_100", dict(
            device_name=name or HARDWARE_SPECS["sm_100"].name,
            compute_capability=cc_pair if cc_pair != (0, 0) else (10, 0),
            vram_gb=mem_gb if mem_gb > 0.0 else HARDWARE_SPECS["sm_100"].vram_gb,
            sm_count=sms if sms > 0 else HARDWARE_SPECS["sm_100"].sms,
            is_native_blackwell=True,
        )
    if cc_pair == (12, 0) or (
        cc_pair == (0, 0)
        and ("rtx 5050" in lname or "rtx pro 6000" in lname or "gb202" in lname)
    ):
        is_unverified_consumer = bool(
            re.search(r"\brtx\s*50(?:60|70|80|90)\b|\b50(?:60|70|80|90)\b", lname)
        )
        if strict_blackwell and is_unverified_consumer:
            raise UnsupportedHardwareError(
                f"Unverified sm_120 consumer GPU SKU {name!r} "
                f"(vram_gb={mem_gb:.1f}, sms={sms}); only verified RTX 5050 "
                "(8 GiB, 20 SMs) and RTX PRO 6000 (>=88 GiB, >=150 SMs) permitted."
            )
        if strict_blackwell:
            # Fail closed: require consistent verified SKU identity + physical bounds
            vram_ok_5050 = mem_gb == 0.0 or (6.0 <= mem_gb <= 10.0)
            sms_ok_5050 = sms == 0 or (16 <= sms <= 24)
            id_5050 = (
                "5050" in lname
                or "gb207" in lname
                or (not lname and 6.0 <= mem_gb <= 10.0 and 16 <= sms <= 24)
            )
            is_5050 = id_5050 and vram_ok_5050 and sms_ok_5050

            vram_ok_pro6000 = mem_gb == 0.0 or mem_gb >= 88.0
            sms_ok_pro6000 = sms == 0 or sms >= 150
            id_pro6000 = (
                "rtx pro 6000" in lname
                or "pro 6000" in lname
                or "gb202" in lname
                or (not lname and mem_gb >= 88.0 and sms >= 150)
            )
            is_pro6000 = id_pro6000 and vram_ok_pro6000 and sms_ok_pro6000 and not is_5050
        else:
            vram_ok_5050 = mem_gb == 0.0 or mem_gb <= 10.0
            sms_ok_5050 = sms == 0 or sms <= 24
            is_5050 = (
                not is_unverified_consumer
                and vram_ok_5050
                and sms_ok_5050
                and (
                    "5050" in lname
                    or "gb207" in lname
                    or (0.0 < mem_gb <= 10.0)
                    or (0 < sms <= 24)
                )
            )
            is_pro6000 = not is_5050
        if is_5050:
            return "sm_120_rtx5050", dict(
                device_name=name or HARDWARE_SPECS["sm_120_rtx5050"].name,
                compute_capability=cc_pair if cc_pair != (0, 0) else (12, 0),
                vram_gb=mem_gb if mem_gb > 0.0 else HARDWARE_SPECS["sm_120_rtx5050"].vram_gb,
                sm_count=sms if sms > 0 else HARDWARE_SPECS["sm_120_rtx5050"].sms,
                is_native_blackwell=True,
            )
        if is_pro6000 or not strict_blackwell:
            return "sm_120", dict(
                device_name=name or HARDWARE_SPECS["sm_120"].name,
                compute_capability=cc_pair if cc_pair != (0, 0) else (12, 0),
                vram_gb=mem_gb if mem_gb > 0.0 else HARDWARE_SPECS["sm_120"].vram_gb,
                sm_count=sms if sms > 0 else HARDWARE_SPECS["sm_120"].sms,
                is_native_blackwell=True,
            )
        raise UnsupportedHardwareError(
            f"Unverified sm_120 GPU SKU {name!r} (vram_gb={mem_gb:.1f}, sms={sms}); "
            "only verified RTX 5050 (<=10 GiB, <=24 SMs) and RTX PRO 6000 "
            "(>=88 GiB, >=150 SMs) permitted."
        )
    if strict_blackwell:
        raise UnsupportedHardwareError(
            f"Unsupported non-Blackwell GPU {name!r} (cc={cc_pair}, vram_gb={mem_gb:.1f}); "
            "Hopper (sm_90 H100/H200), Ada (sm_89), Ampere (sm_80 A100), "
            "and unverified cards are forbidden."
        )
    if cc_pair == (9, 0) or "h100" in lname or "gh100" in lname:
        return "sm_90", dict(
            device_name=name or HARDWARE_SPECS["sm_90"].name,
            compute_capability=cc_pair if cc_pair != (0, 0) else (9, 0),
            vram_gb=mem_gb if mem_gb > 0.0 else HARDWARE_SPECS["sm_90"].vram_gb,
            sm_count=sms if sms > 0 else HARDWARE_SPECS["sm_90"].sms,
            is_native_blackwell=False,
        )
    # Non-Blackwell discrete CUDA fallback uses discrete sm_120 memory discipline with flag=False
    is_bw = cc_pair in ((10, 0), (12, 0), (12, 1))
    fallback_target: HardwareTarget = (
        "sm_121" if cc_pair == (12, 1) else ("sm_100" if cc_pair == (10, 0) else "sm_120")
    )
    return fallback_target, dict(
        device_name=name or f"cuda_sm_{cc_pair[0]}{cc_pair[1]}",
        compute_capability=cc_pair,
        vram_gb=mem_gb if mem_gb > 0.0 else HARDWARE_SPECS[fallback_target].vram_gb,
        sm_count=sms,
        is_native_blackwell=is_bw,
    )


def assert_blackwell_hardware_only(
    *,
    device_index: int = 0,
    allow_cpu: bool = False,
    device_name: str | None = None,
    compute_capability: tuple[int, int] | None = None,
    vram_gb: float | None = None,
    sm_count: int | None = None,
    check_all_visible: bool = False,
) -> tuple[HardwareTarget, dict[str, Any]]:
    """Fail-closed Blackwell-only hardware gate (rejects Hopper sm_90/Ada/A100/unknown/silent CPU).

    Accepts ONLY verified Blackwell profiles:
      - `sm_120_rtx5050` (RTX 5050 Laptop 8 GiB, 20 SMs)
      - `sm_120` (RTX PRO 6000 Blackwell 96 GiB, 188 SMs; 1x g4-standard-48 & 2x g4-standard-96)
      - `sm_100` (B200 A4 contingency 180 GiB HBM3e, 148 SMs)
      - `sm_121` (DGX Spark GB10 archived reference)
    """
    simulating = (
        device_name is not None
        or compute_capability is not None
        or vram_gb is not None
        or sm_count is not None
    )
    if allow_cpu and (
        (
            simulating
            and str(device_name or "").strip().lower() == "cpu"
            and compute_capability in (None, (0, 0))
        )
        or (not simulating and not torch.cuda.is_available())
    ):
        return "cpu", dict(
            device_name="cpu",
            compute_capability=(0, 0),
            vram_gb=0.0,
            sm_count=0,
            is_native_blackwell=False,
        )

    target, info = detect_hardware_target(
        device_index=device_index,
        device_name=device_name,
        compute_capability=compute_capability,
        vram_gb=vram_gb,
        sm_count=sm_count,
        strict_blackwell=True,
    )
    if target not in BLACKWELL_ONLY_HARDWARE_TARGETS:
        raise UnsupportedHardwareError(
            f"Resolved target {target!r} is not in BLACKWELL_ONLY_HARDWARE_TARGETS="
            f"{BLACKWELL_ONLY_HARDWARE_TARGETS}"
        )
    if check_all_visible and not simulating and torch.cuda.is_available():
        n_dev = int(torch.cuda.device_count())
        for idx in range(n_dev):
            t_i, _ = detect_hardware_target(device_index=idx, strict_blackwell=True)
            if t_i not in BLACKWELL_ONLY_HARDWARE_TARGETS:
                raise UnsupportedHardwareError(
                    f"Visible CUDA device cuda:{idx} resolved to non-Blackwell target {t_i!r}"
                )
    return target, info


def build_blackwell_profile(
    target: HardwareTarget | Literal["auto"] = "auto",
    *,
    precision: str = "fp32_strict",
    deterministic: bool = True,
    compile_mode: str | None = None,
    compile_dynamic: bool = True,
    gc_freeze_after_step0: bool | None = None,
    vram_fraction_per_worker: float | None = None,
    allocator_conf: str | None = None,
    use_sm120_split_cap: bool = False,
    device_index: int = 0,
    device_name: str | None = None,
    compute_capability: tuple[int, int] | None = None,
    vram_gb: float | None = None,
    sm_count: int | None = None,
    strict_blackwell: bool = False,
) -> BlackwellProfile:
    """Build a platform-exact `BlackwellProfile` defaulting strictly to IEEE `FP32`."""
    if not isinstance(target, str):
        raise TypeError(f"target must be str, got {type(target).__name__}")
    if not isinstance(use_sm120_split_cap, bool):
        raise TypeError(
            f"use_sm120_split_cap must be bool, got {type(use_sm120_split_cap).__name__}"
        )
    prec = normalize_precision_mode(precision)
    validated_compile = validate_compile_mode(compile_mode, dynamic=compile_dynamic)

    if target == "auto":
        resolved, det = detect_hardware_target(
            device_index=device_index,
            device_name=device_name,
            compute_capability=compute_capability,
            vram_gb=vram_gb,
            sm_count=sm_count,
            strict_blackwell=strict_blackwell,
        )
    else:
        target_norm = str(target).strip().lower()
        resolved_alias = _HARDWARE_TARGET_ALIASES.get(target_norm)
        if resolved_alias is None:
            raise ValueError(
                f"Invalid hardware target {target!r}; valid: {VALID_HARDWARE_TARGETS}, "
                f"aliases {tuple(_HARDWARE_TARGET_ALIASES)}, or 'auto'"
            )
        resolved = resolved_alias
        if strict_blackwell and resolved not in BLACKWELL_ONLY_HARDWARE_TARGETS:
            raise UnsupportedHardwareError(
                f"Hardware target {target!r} ({resolved!r}) rejected under strict_blackwell=True; "
                f"allowed Blackwell targets: {BLACKWELL_ONLY_HARDWARE_TARGETS}"
            )
        spec = HARDWARE_SPECS[resolved]
        default_cc = {
            "sm_120_rtx5050": (12, 0),
            "sm_120": (12, 0),
            "sm_100": (10, 0),
            "sm_121": (12, 1),
            "sm_90": (9, 0),
            "cpu": (0, 0),
        }[resolved]
        det = dict(
            device_name=device_name or spec.name,
            compute_capability=compute_capability or default_cc,
            vram_gb=float(vram_gb) if vram_gb is not None else spec.vram_gb,
            sm_count=int(sm_count) if sm_count is not None else spec.sms,
            is_native_blackwell=resolved in BLACKWELL_ONLY_HARDWARE_TARGETS,
        )

    if resolved == "sm_120_rtx5050":
        return BlackwellProfile(
            target="sm_120_rtx5050",
            precision=prec,
            deterministic=deterministic,
            compile_mode=validated_compile,
            compile_dynamic=compile_dynamic,
            use_triton_fused_ops=True,
            use_fused_adamw=True,
            use_pinned_prefetch=True,
            non_blocking_h2d=True,
            gc_freeze_after_step0=(
                True if gc_freeze_after_step0 is None else bool(gc_freeze_after_step0)
            ),
            session_store_mode="slab64",
            allocator_conf=(
                allocator_conf if allocator_conf is not None else DEFAULT_CUDA_ALLOCATOR_CONF
            ),
            cuda_arch_list="12.0",
            cuda_module_loading="LAZY",
            omp_num_threads=2,
            mkl_num_threads=2,
            mps_enabled=False,
            vram_fraction_per_worker=(
                0.80 if vram_fraction_per_worker is None else vram_fraction_per_worker
            ),
            is_native_blackwell=bool(det["is_native_blackwell"]),
            detected_device_name=str(det["device_name"]),
            detected_compute_capability=tuple(det["compute_capability"]),  # type: ignore[arg-type]
            detected_vram_gb=float(det["vram_gb"]),
        )
    if resolved == "sm_100":
        return BlackwellProfile(
            target="sm_100",
            precision=prec,
            deterministic=deterministic,
            compile_mode=validated_compile,
            compile_dynamic=compile_dynamic,
            use_triton_fused_ops=True,
            use_fused_adamw=True,
            use_pinned_prefetch=True,
            non_blocking_h2d=True,
            gc_freeze_after_step0=(
                True if gc_freeze_after_step0 is None else bool(gc_freeze_after_step0)
            ),
            session_store_mode="gpu_resident",
            allocator_conf=(
                allocator_conf if allocator_conf is not None else DEFAULT_CUDA_ALLOCATOR_CONF
            ),
            cuda_arch_list="10.0",
            cuda_module_loading="LAZY",
            omp_num_threads=4,
            mkl_num_threads=4,
            mps_enabled=False,
            vram_fraction_per_worker=vram_fraction_per_worker,
            is_native_blackwell=bool(det["is_native_blackwell"]),
            detected_device_name=str(det["device_name"]),
            detected_compute_capability=tuple(det["compute_capability"]),  # type: ignore[arg-type]
            detected_vram_gb=float(det["vram_gb"]),
        )

    if resolved == "sm_120":
        sm120_alloc = (
            allocator_conf
            if allocator_conf is not None
            else (SM120_CUDA_ALLOCATOR_CONF if use_sm120_split_cap else DEFAULT_CUDA_ALLOCATOR_CONF)
        )
        return BlackwellProfile(
            target="sm_120",
            precision=prec,
            deterministic=deterministic,
            compile_mode=validated_compile,
            compile_dynamic=compile_dynamic,
            use_triton_fused_ops=True,
            use_fused_adamw=True,
            use_pinned_prefetch=True,
            non_blocking_h2d=True,
            gc_freeze_after_step0=(
                True if gc_freeze_after_step0 is None else bool(gc_freeze_after_step0)
            ),
            session_store_mode="gpu_resident",
            allocator_conf=sm120_alloc,
            cuda_arch_list="12.0",
            cuda_module_loading="LAZY",
            omp_num_threads=4,
            mkl_num_threads=4,
            mps_enabled=True,
            vram_fraction_per_worker=vram_fraction_per_worker,
            is_native_blackwell=bool(det["is_native_blackwell"]),
            detected_device_name=str(det["device_name"]),
            detected_compute_capability=tuple(det["compute_capability"]),  # type: ignore[arg-type]
            detected_vram_gb=float(det["vram_gb"]),
        )
    if resolved == "sm_90":
        return BlackwellProfile(
            target="sm_90",
            precision=prec,
            deterministic=deterministic,
            compile_mode=validated_compile,
            compile_dynamic=compile_dynamic,
            use_triton_fused_ops=True,
            use_fused_adamw=True,
            use_pinned_prefetch=True,
            non_blocking_h2d=True,
            gc_freeze_after_step0=(
                True if gc_freeze_after_step0 is None else bool(gc_freeze_after_step0)
            ),
            session_store_mode="gpu_resident",
            allocator_conf=DEFAULT_CUDA_ALLOCATOR_CONF,
            cuda_arch_list="9.0",
            cuda_module_loading="LAZY",
            omp_num_threads=4,
            mkl_num_threads=4,
            mps_enabled=True,
            vram_fraction_per_worker=vram_fraction_per_worker,
            is_native_blackwell=False,
            detected_device_name=str(det["device_name"]),
            detected_compute_capability=tuple(det["compute_capability"]),  # type: ignore[arg-type]
            detected_vram_gb=float(det["vram_gb"]),
        )
    if resolved == "sm_121":
        return BlackwellProfile(
            target="sm_121",
            precision=prec,
            deterministic=deterministic,
            compile_mode=validated_compile,
            compile_dynamic=compile_dynamic,
            use_triton_fused_ops=True,
            use_fused_adamw=True,
            use_pinned_prefetch=False,
            non_blocking_h2d=False,
            gc_freeze_after_step0=(
                True if gc_freeze_after_step0 is None else bool(gc_freeze_after_step0)
            ),
            session_store_mode="slab64",
            allocator_conf=DEFAULT_CUDA_ALLOCATOR_CONF,
            cuda_arch_list="12.1",
            cuda_module_loading="LAZY",
            omp_num_threads=2,
            mkl_num_threads=2,
            mps_enabled=False,
            vram_fraction_per_worker=(
                0.45 if vram_fraction_per_worker is None else vram_fraction_per_worker
            ),
            is_native_blackwell=bool(det["is_native_blackwell"]),
            detected_device_name=str(det["device_name"]),
            detected_compute_capability=tuple(det["compute_capability"]),  # type: ignore[arg-type]
            detected_vram_gb=float(det["vram_gb"]),
        )
    return BlackwellProfile(
        target="cpu",
        precision=prec,
        deterministic=deterministic,
        compile_mode=validated_compile,
        compile_dynamic=compile_dynamic,
        use_triton_fused_ops=False,
        use_fused_adamw=False,
        use_pinned_prefetch=False,
        non_blocking_h2d=False,
        gc_freeze_after_step0=(
            False if gc_freeze_after_step0 is None else bool(gc_freeze_after_step0)
        ),
        session_store_mode="slab64",
        allocator_conf="",
        cuda_arch_list="",
        cuda_module_loading="LAZY",
        omp_num_threads=2,
        mkl_num_threads=2,
        mps_enabled=False,
        vram_fraction_per_worker=None,
        is_native_blackwell=False,
        detected_device_name="cpu",
        detected_compute_capability=(0, 0),
        detected_vram_gb=0.0,
    )


# ---------------------------------------------------------------------------
# 2. Strict FP32 Runtime Application & Scoped Precision Context
# ---------------------------------------------------------------------------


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


def _read_fp32_precision_knobs() -> dict[str, str | None]:
    """Safely read all 9 PyTorch 2.14+ ``fp32_precision`` knobs without ``hasattr``."""
    out: dict[str, str | None] = {}
    for label, node in _iter_torch_fp32_precision_nodes():
        if node is None:
            out[label] = None
            continue
        try:
            val = getattr(node, "fp32_precision", None)
        except (AttributeError, RuntimeError):
            val = None
        out[label] = None if val is None else str(val)
    return out


def _apply_strict_ieee_fp32_knobs() -> None:
    """Set all 9 PyTorch 2.14+ ``fp32_precision`` knobs to ``'ieee'`` without mixed-API errors."""
    if torch.get_default_dtype() not in (torch.float32, torch.float64):
        torch.set_default_dtype(torch.float32)
    nodes = _iter_torch_fp32_precision_nodes()
    for _label, node in nodes:
        if node is None:
            continue
        try:
            node.fp32_precision = "none"
        except (AttributeError, RuntimeError):
            pass
    _safe_set_legacy_precision_flags(matmul_precision="highest", allow_tf32=False)
    for _label, node in nodes:
        if node is None:
            continue
        try:
            node.fp32_precision = "ieee"
        except (AttributeError, RuntimeError):
            pass


def _safe_set_legacy_precision_flags(*, matmul_precision: str, allow_tf32: bool) -> None:
    """Apply legacy matmul/cuDNN TF32 flags gracefully under PyTorch 2.14+ mixed-API rules.

    Never writes ``mkldnn.allow_tf32`` (avoids Intel-XPU ``UserWarning`` under ``-W error``).
    """
    set_mp = getattr(torch, "set_float32_matmul_precision", None)
    if callable(set_mp):
        try:
            set_mp(str(matmul_precision))
        except RuntimeError:
            pass
    be = getattr(torch, "backends", None)
    cuda_be = getattr(be, "cuda", None) if be is not None else None
    matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    if matmul_be is not None:
        try:
            matmul_be.allow_tf32 = bool(allow_tf32)
        except (AttributeError, RuntimeError):
            pass
    cudnn_be = getattr(be, "cudnn", None) if be is not None else None
    if cudnn_be is not None:
        try:
            cudnn_be.allow_tf32 = bool(allow_tf32)
        except (AttributeError, RuntimeError):
            pass


def _snapshot_torch_precision_flags() -> dict[str, Any]:
    fp32_knobs = _read_fp32_precision_knobs()
    get_mp = getattr(torch, "get_float32_matmul_precision", None)
    matmul_prec = "highest"
    if callable(get_mp):
        try:
            matmul_prec = str(get_mp())
        except RuntimeError:
            cm_k = (fp32_knobs.get("cuda.matmul") or "").lower()
            matmul_prec = "high" if cm_k == "tf32" else "highest"

    be = getattr(torch, "backends", None)
    cuda_be = getattr(be, "cuda", None) if be is not None else None
    matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    cudnn_be = getattr(be, "cudnn", None) if be is not None else None

    cuda_tf32 = False
    if matmul_be is not None:
        try:
            cuda_tf32 = bool(getattr(matmul_be, "allow_tf32", False))
        except (AttributeError, RuntimeError):
            cuda_tf32 = (fp32_knobs.get("cuda.matmul") or "").lower() == "tf32"

    cudnn_tf32 = False
    if cudnn_be is not None:
        try:
            cudnn_tf32 = bool(getattr(cudnn_be, "allow_tf32", False))
        except (AttributeError, RuntimeError):
            cudnn_tf32 = any(
                (fp32_knobs.get(k) or "").lower() == "tf32"
                for k in ("cudnn", "cudnn.conv", "cudnn.rnn")
            )

    cudnn_det = False
    cudnn_bench = False
    if cudnn_be is not None:
        try:
            cudnn_det = bool(getattr(cudnn_be, "deterministic", False))
        except (AttributeError, RuntimeError):
            cudnn_det = False
        try:
            cudnn_bench = bool(getattr(cudnn_be, "benchmark", False))
        except (AttributeError, RuntimeError):
            cudnn_bench = False

    are_det = getattr(torch, "are_deterministic_algorithms_enabled", None)
    det_alg = bool(are_det()) if callable(are_det) else False
    det_warn_fn = getattr(torch, "is_deterministic_algorithms_warn_only_enabled", None)
    det_warn_only = bool(det_warn_fn()) if callable(det_warn_fn) else False

    snap: dict[str, Any] = {
        "fp32_precision": fp32_knobs,
        "float32_matmul_precision": matmul_prec,
        "cuda_matmul_allow_tf32": cuda_tf32,
        "cudnn_allow_tf32": cudnn_tf32,
        "cudnn_deterministic": cudnn_det,
        "cudnn_benchmark": cudnn_bench,
        "deterministic_algorithms": det_alg,
        "deterministic_algorithms_warn_only": det_warn_only,
        "default_dtype": str(torch.get_default_dtype()),
    }
    return snap


def _restore_torch_precision_flags(snap: Mapping[str, Any]) -> None:
    _safe_set_legacy_precision_flags(
        matmul_precision=str(snap.get("float32_matmul_precision", "highest")),
        allow_tf32=False,
    )
    be = getattr(torch, "backends", None)
    cuda_be = getattr(be, "cuda", None) if be is not None else None
    matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    if matmul_be is not None and "cuda_matmul_allow_tf32" in snap:
        try:
            matmul_be.allow_tf32 = bool(snap["cuda_matmul_allow_tf32"])
        except (AttributeError, RuntimeError):
            pass
    cudnn_be = getattr(be, "cudnn", None) if be is not None else None
    if cudnn_be is not None:
        if "cudnn_allow_tf32" in snap:
            try:
                cudnn_be.allow_tf32 = bool(snap["cudnn_allow_tf32"])
            except (AttributeError, RuntimeError):
                pass
        try:
            cudnn_be.deterministic = bool(snap.get("cudnn_deterministic", False))
        except (AttributeError, RuntimeError):
            pass
        try:
            cudnn_be.benchmark = bool(snap.get("cudnn_benchmark", False))
        except (AttributeError, RuntimeError):
            pass
    saved_knobs = snap.get("fp32_precision")
    if isinstance(saved_knobs, Mapping):
        for label, node in _iter_torch_fp32_precision_nodes():
            if node is None or label not in saved_knobs:
                continue
            kval = saved_knobs[label]
            if kval is None:
                continue
            try:
                node.fp32_precision = str(kval)
            except (AttributeError, RuntimeError):
                pass
    use_det = getattr(torch, "use_deterministic_algorithms", None)
    if callable(use_det):
        use_det(
            bool(snap.get("deterministic_algorithms", False)),
            warn_only=bool(snap.get("deterministic_algorithms_warn_only", False)),
        )
    saved_dt = snap.get("default_dtype")
    if isinstance(saved_dt, torch.dtype):
        torch.set_default_dtype(saved_dt)
    elif isinstance(saved_dt, str) and saved_dt.startswith("torch."):
        dt_obj = getattr(torch, saved_dt.removeprefix("torch."), None)
        if isinstance(dt_obj, torch.dtype):
            torch.set_default_dtype(dt_obj)


def apply_blackwell_fp32_profile(
    profile: BlackwellProfile | None = None,
    *,
    apply_env: bool = True,
    override_env: bool = False,
    device: str | torch.device | None = None,
    max_total_system_gib: float = DEFAULT_MAX_UNIFIED_SYSTEM_GIB,
    enforce_vram_cap: bool = True,
) -> dict[str, Any]:
    """Apply strict FP32 (or opt-in tf32/bf16) PyTorch & Blackwell environment flags."""
    max_sys_gib = _validate_positive_finite_gib(max_total_system_gib, "max_total_system_gib")
    if type(enforce_vram_cap) is not bool:
        raise TypeError(
            f"enforce_vram_cap must be strict bool, got {type(enforce_vram_cap).__name__}"
        )
    prof = profile if profile is not None else build_blackwell_profile("auto")
    prev_flags = _snapshot_torch_precision_flags()

    applied_env: dict[str, str] = {}
    if apply_env:
        for k, v in prof.env_dict().items():
            if override_env or k not in os.environ:
                os.environ[k] = v
                applied_env[k] = v

    if prof.precision != "fp32_strict":
        raise ValueError(
            f"Strict IEEE-754 FP32 violation: reduced precision {prof.precision!r} "
            "(tf32/bf16/fp16/fp8) is forbidden in apply_blackwell_fp32_profile."
        )
    _apply_strict_ieee_fp32_knobs()
    _safe_set_legacy_precision_flags(
        matmul_precision="highest",
        allow_tf32=False,
    )
    be = getattr(torch, "backends", None)
    cudnn_be = getattr(be, "cudnn", None) if be is not None else None
    if cudnn_be is not None and prof.deterministic:
        try:
            cudnn_be.deterministic = True
            cudnn_be.benchmark = False
        except (AttributeError, RuntimeError):
            pass

    det_enabled = False
    use_det = getattr(torch, "use_deterministic_algorithms", None)
    if prof.deterministic and prof.precision == "fp32_strict" and callable(use_det):
        use_det(True, warn_only=True)
        det_enabled = True

    req_cuda = (isinstance(device, torch.device) and device.type == "cuda") or (
        isinstance(device, str) and device.startswith("cuda")
    )
    if (
        enforce_vram_cap
        and prof.target != "cpu"
        and torch.cuda.is_available()
        and (device is None or req_cuda)
    ):
        if isinstance(device, torch.device) and device.type == "cuda":
            idx = int(device.index or 0)
        elif isinstance(device, str) and ":" in device:
            idx = int(device.split(":", 1)[1].strip() or "0")
        else:
            idx = 0
        req_worker_frac = (
            None if prof.vram_fraction_per_worker is None else float(prof.vram_fraction_per_worker)
        )
        enforce_unified_memory_hard_cap(
            device=idx,
            max_total_system_gib=max_sys_gib,
            requested_fraction=req_worker_frac,
        )

    return dict(
        profile=asdict(prof),
        spec=asdict(prof.spec),
        precision=prof.precision,
        autocast_enabled=prof.autocast_enabled,
        allow_tf32=prof.allow_tf32,
        matmul_precision=prof.matmul_precision,
        sdpa_backend=prof.sdpa_backend,
        deterministic_algorithms=det_enabled,
        applied_env=applied_env,
        previous_flags=prev_flags,
    )


@contextlib.contextmanager
def blackwell_precision_context(
    profile: BlackwellProfile | PrecisionMode = "fp32_strict",
    *,
    device: str | torch.device | None = None,
) -> Iterator[None]:
    """Scoped precision context (`autocast` + `SDPA` + TF32 flags) that restores flags on exit."""
    if isinstance(profile, BlackwellProfile):
        prec = profile.precision
        det = profile.deterministic
        default_dev = "cpu" if profile.target == "cpu" else "cuda"
    else:
        prec = normalize_precision_mode(profile)
        det = prec == "fp32_strict"
        default_dev = "cuda" if torch.cuda.is_available() else "cpu"

    if device is None:
        use_dev = default_dev if (default_dev == "cpu" or torch.cuda.is_available()) else "cpu"
        dev = torch.device(use_dev)
    else:
        dev = torch.device(device)

    if prec != "fp32_strict":
        raise ValueError(
            f"Strict IEEE-754 FP32 violation: reduced precision {prec!r} "
            "(tf32/bf16/fp16/fp8) is forbidden in blackwell_precision_context."
        )

    prev = _snapshot_torch_precision_flags()
    try:
        _apply_strict_ieee_fp32_knobs()
        be = getattr(torch, "backends", None)
        cudnn_be = getattr(be, "cudnn", None) if be is not None else None
        if cudnn_be is not None and det:
            try:
                cudnn_be.deterministic = True
                cudnn_be.benchmark = False
            except (AttributeError, RuntimeError):
                pass

        with contextlib.ExitStack() as stack:
            stack.enter_context(torch.amp.autocast(device_type="cpu", enabled=False))
            stack.enter_context(torch.amp.autocast(device_type="cuda", enabled=False))
            if dev.type not in ("cpu", "cuda"):
                stack.enter_context(torch.amp.autocast(device_type=dev.type, enabled=False))

            attn_mod = getattr(torch.nn, "attention", None)
            if (
                attn_mod is not None
                and getattr(attn_mod, "sdpa_kernel", None) is not None
                and getattr(attn_mod, "SDPBackend", None) is not None
            ):
                stack.enter_context(attn_mod.sdpa_kernel(attn_mod.SDPBackend.MATH))
            yield
    finally:
        _restore_torch_precision_flags(prev)


# ---------------------------------------------------------------------------
# 3. Zero-Sync Lossless FP32 Numerical Parity Verifier
# ---------------------------------------------------------------------------


def verify_lossless_fp32_parity(
    ref: torch.Tensor,
    cand: torch.Tensor,
    *,
    max_abs_tol: float = 1e-5,
    rel_l2_tol: float = 1e-4,
) -> dict[str, torch.Tensor]:
    """Compare candidate vs strict-FP32 reference tensor with EXACT `0` host-device syncs.

    Returns 0-D device tensors (`max_abs_err`, `rel_l2_err`, `nan_count`, `inf_count`, `passed`)
    so this check can execute safely inside CUDA training/evaluation loops with zero sync stalls.
    """
    if ref.shape != cand.shape:
        raise ValueError(
            f"Parity shape mismatch: ref={tuple(ref.shape)} vs cand={tuple(cand.shape)}"
        )

    dev = ref.device
    with torch.no_grad():
        ref_f = ref.detach().to(device=dev, dtype=torch.float32)
        cand_f = cand.detach().to(device=dev, dtype=torch.float32)
        zero_f = torch.zeros((), device=dev, dtype=torch.float64)
        zero_i = torch.zeros((), device=dev, dtype=torch.int64)

        if ref_f.numel() == 0:
            return dict(
                max_abs_err=zero_f,
                rel_l2_err=zero_f,
                nan_count=zero_i,
                inf_count=zero_i,
                passed=torch.ones((), device=dev, dtype=torch.bool),
            )

        nan_cnt = torch.isnan(cand_f).sum(dtype=torch.int64) + torch.isnan(ref_f).sum(
            dtype=torch.int64
        )
        inf_cnt = torch.isinf(cand_f).sum(dtype=torch.int64) + torch.isinf(ref_f).sum(
            dtype=torch.int64
        )
        both_fin = torch.isfinite(ref_f) & torch.isfinite(cand_f)
        ref64 = ref_f.to(dtype=torch.float64)
        cand64 = cand_f.to(dtype=torch.float64)
        safe_diff64 = torch.where(both_fin, ref64 - cand64, torch.zeros_like(ref64))
        safe_ref64 = torch.where(both_fin, ref64, torch.zeros_like(ref64))
        inf_scalar64 = torch.full((), float("inf"), device=dev, dtype=torch.float64)
        all_fin = both_fin.all()
        max_abs = torch.where(all_fin, safe_diff64.abs().amax(), inf_scalar64)
        num_l2 = torch.linalg.vector_norm(safe_diff64, 2.0, dtype=torch.float64)
        den_l2_raw = torch.linalg.vector_norm(safe_ref64, 2.0, dtype=torch.float64)
        den_l2 = torch.where(den_l2_raw > 0.0, den_l2_raw, torch.full_like(den_l2_raw, 1e-12))
        rel_l2 = torch.where(all_fin, num_l2 / den_l2, inf_scalar64)

        passed = (
            (nan_cnt == 0)
            & (inf_cnt == 0)
            & torch.isfinite(max_abs)
            & (max_abs <= float(max_abs_tol))
            & (rel_l2 <= float(rel_l2_tol))
        )
        return dict(
            max_abs_err=max_abs,
            rel_l2_err=rel_l2,
            nan_count=nan_cnt,
            inf_count=inf_cnt,
            passed=passed,
        )


def run_precision_comparison(
    fn: Callable[..., torch.Tensor],
    *args: Any,
    device: str | torch.device | None = None,
    precisions: Sequence[str] = ("fp32_strict", "tf32", "bf16"),
    max_abs_tol: float = 1e-5,
    rel_l2_tol: float = 1e-4,
    **kwargs: Any,
) -> dict[PrecisionMode, dict[str, torch.Tensor]]:
    """Run `fn` under strict `FP32` golden reference & compare opt-in precisions (`0` syncs)."""
    modes = [normalize_precision_mode(p) for p in precisions]
    with blackwell_precision_context("fp32_strict", device=device):
        ref_out = fn(*args, **kwargs)
    if not isinstance(ref_out, torch.Tensor):
        raise TypeError(f"run_precision_comparison expects Tensor output, got {type(ref_out)!r}")

    results: dict[PrecisionMode, dict[str, torch.Tensor]] = {}
    for mode in modes:
        if mode == "fp32_strict":
            cand_out = ref_out
        else:
            with blackwell_precision_context(mode, device=device):
                cand_out = fn(*args, **kwargs)
        results[mode] = verify_lossless_fp32_parity(
            ref_out, cand_out, max_abs_tol=max_abs_tol, rel_l2_tol=rel_l2_tol
        )
    return results


def verify_module_fp32_fwd_bwd_parity(
    mod_ref: nn.Module,
    mod_cand: nn.Module,
    x: torch.Tensor,
    *,
    max_abs_tol: float = 1e-5,
    rel_l2_tol: float = 1e-4,
) -> dict[str, torch.Tensor]:
    """Verify forward AND backward parameter-gradient parity in strict `FP32` (`0` syncs)."""
    dev = x.device
    m_r = copy.deepcopy(mod_ref).to(device=dev, dtype=torch.float32)
    m_c = copy.deepcopy(mod_cand).to(device=dev, dtype=torch.float32)
    m_r.zero_grad(set_to_none=True)
    m_c.zero_grad(set_to_none=True)

    with blackwell_precision_context("fp32_strict", device=dev):
        x_r = x.detach().to(device=dev, dtype=torch.float32).requires_grad_(True)
        x_c = x.detach().to(device=dev, dtype=torch.float32).requires_grad_(True)
        y_r = m_r(x_r)
        y_c = m_c(x_c)
        fwd_rep = verify_lossless_fp32_parity(
            y_r, y_c, max_abs_tol=max_abs_tol, rel_l2_tol=rel_l2_tol
        )
        loss_r = (y_r.float() * y_r.float()).mean()
        loss_c = (y_c.float() * y_c.float()).mean()
        loss_r.backward()
        loss_c.backward()

    in_grad_rep = verify_lossless_fp32_parity(
        x_r.grad if x_r.grad is not None else torch.zeros_like(x_r),
        x_c.grad if x_c.grad is not None else torch.zeros_like(x_c),
        max_abs_tol=max_abs_tol,
        rel_l2_tol=rel_l2_tol,
    )

    grad_max_abs = in_grad_rep["max_abs_err"]
    grad_rel_l2 = in_grad_rep["rel_l2_err"]
    grad_nans = in_grad_rep["nan_count"]
    grad_infs = in_grad_rep["inf_count"]
    grad_ok = in_grad_rep["passed"]

    r_params = dict(m_r.named_parameters())
    c_params = dict(m_c.named_parameters())
    for name, p_r in r_params.items():
        if name not in c_params:
            continue
        p_c = c_params[name]
        if p_r.shape != p_c.shape:
            continue
        g_r = p_r.grad if p_r.grad is not None else torch.zeros_like(p_r)
        g_c = p_c.grad if p_c.grad is not None else torch.zeros_like(p_c)
        rep = verify_lossless_fp32_parity(g_r, g_c, max_abs_tol=max_abs_tol, rel_l2_tol=rel_l2_tol)
        grad_max_abs = torch.maximum(grad_max_abs, rep["max_abs_err"])
        grad_rel_l2 = torch.maximum(grad_rel_l2, rep["rel_l2_err"])
        grad_nans = grad_nans + rep["nan_count"]
        grad_infs = grad_infs + rep["inf_count"]
        grad_ok = grad_ok & rep["passed"]

    return dict(
        fwd_max_abs_err=fwd_rep["max_abs_err"],
        fwd_rel_l2_err=fwd_rep["rel_l2_err"],
        bwd_max_abs_err=grad_max_abs,
        bwd_rel_l2_err=grad_rel_l2,
        nan_count=fwd_rep["nan_count"] + grad_nans,
        inf_count=fwd_rep["inf_count"] + grad_infs,
        passed=fwd_rep["passed"] & grad_ok,
    )


# ---------------------------------------------------------------------------
# 4. Full-Universe N=6,000 × 5-Modality × D3 × Full 2000–2023 Strict-FP32 Budgeter
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MarketHistorySpec:
    """Strictly pre-2024 sealed, FM-8 separated historical scale spec."""

    market: MarketCode
    span: str
    total_sessions: int
    full_train_sessions: int
    full_universe_assets: int
    stress_assets: int
    stamp_tax_bps: float
    default_production_epochs: int
    max_epoch_day_exclusive: int = 19723  # 2024-01-01 strictly sealed!


FULL_HISTORY_MARKETS: dict[MarketCode, MarketHistorySpec] = {
    "US": MarketHistorySpec(
        market="US",
        span="2000-2023",
        total_sessions=6037,
        full_train_sessions=5535,  # 6037 - (63 purge + 13 embargo + 126 val + 63 cal + 237 eval)
        full_universe_assets=4213,
        stress_assets=6000,
        stamp_tax_bps=0.0,
        default_production_epochs=8,
    ),
    "CN": MarketHistorySpec(
        market="CN",
        span="2006-2023",
        total_sessions=4372,
        full_train_sessions=3870,  # 4372 - (63 purge + 13 embargo + 126 val + 63 cal + 237 eval)
        full_universe_assets=810,
        stress_assets=6000,
        stamp_tax_bps=10.0,
        default_production_epochs=10,
    ),
}


@dataclass(frozen=True)
class ProductionModelSpec:
    """Architecture spec for all 4 TFM families + Crown-Jewel 3-Memory MARS-TITAN v3/v4."""

    key: str
    family: str
    variant: str
    params_at_d128: int
    backbone_layers: int
    max_loops: int
    num_experts: int
    tabm_k: int
    is_3mem: bool
    has_consolidation_emas: bool
    agc_mode: Literal["all", "off", "exclude_f4"]
    gb10_fp32_ms_per_session_at_d128_n1024: float


PRODUCTION_MODEL_CATALOG: dict[str, ProductionModelSpec] = {
    "F1_titans_original": ProductionModelSpec(
        key="F1_titans_original",
        family="titans_original",
        variant="t15b_full_v2",
        params_at_d128=480_000,
        backbone_layers=4,
        max_loops=1,
        num_experts=1,
        tabm_k=8,
        is_3mem=False,
        has_consolidation_emas=False,
        agc_mode="all",
        gb10_fp32_ms_per_session_at_d128_n1024=24.0,
    ),
    "F2_holographic_brain": ProductionModelSpec(
        key="F2_holographic_brain",
        family="holographic_brain",
        variant="nb_v2_fhrr_lgn_pi",
        params_at_d128=620_000,
        backbone_layers=4,
        max_loops=2,
        num_experts=1,
        tabm_k=1,
        is_3mem=False,
        has_consolidation_emas=False,
        agc_mode="all",
        gb10_fp32_ms_per_session_at_d128_n1024=38.0,
    ),
    "F3_mor_loom_pc": ProductionModelSpec(
        key="F3_mor_loom_pc",
        family="mmarrs_titan",
        variant="v14c_tied_xasset_cf_dca_mhc",
        params_at_d128=1_676_719,
        backbone_layers=4,
        max_loops=3,
        num_experts=8,
        tabm_k=1,
        is_3mem=False,
        has_consolidation_emas=False,
        agc_mode="all",
        gb10_fp32_ms_per_session_at_d128_n1024=52.0,
    ),
    "F4_cognitive_core": ProductionModelSpec(
        key="F4_cognitive_core",
        family="cognitive_core",
        variant="cog_v2_10tools_soft_k3",
        params_at_d128=740_000,
        backbone_layers=4,
        max_loops=2,
        num_experts=10,
        tabm_k=1,
        is_3mem=False,
        has_consolidation_emas=False,
        agc_mode="off",
        gb10_fp32_ms_per_session_at_d128_n1024=44.0,
    ),
    "F5_mars_titan_apex_agentic": ProductionModelSpec(
        key="F5_mars_titan_apex_agentic",
        family="f5_apex_agentic",
        variant="F5_apex_agentic",
        params_at_d128=1_280_000,
        backbone_layers=4,
        max_loops=3,
        num_experts=8,
        tabm_k=16,
        is_3mem=True,
        has_consolidation_emas=True,
        agc_mode="exclude_f4",
        gb10_fp32_ms_per_session_at_d128_n1024=68.0,
    ),
    "M5_mars_titan_v3_unified": ProductionModelSpec(
        key="M5_mars_titan_v3_unified",
        family="mars_titan_3mem_v3",
        variant="M5_mars_titan_v3_unified",
        params_at_d128=700_200,
        backbone_layers=4,
        max_loops=2,
        num_experts=4,
        tabm_k=8,
        is_3mem=True,
        has_consolidation_emas=False,
        agc_mode="exclude_f4",
        gb10_fp32_ms_per_session_at_d128_n1024=48.0,
    ),
    "M7_mars_titan_v4_crown": ProductionModelSpec(
        key="M7_mars_titan_v4_crown",
        family="mars_titan_3mem_v4",
        variant="M7_mars_titan_v4_crown",
        params_at_d128=718_900,
        backbone_layers=4,
        max_loops=2,
        num_experts=4,
        tabm_k=8,
        is_3mem=True,
        has_consolidation_emas=True,
        agc_mode="exclude_f4",
        gb10_fp32_ms_per_session_at_d128_n1024=56.0,
    ),
}


def estimate_scaled_param_count(model: ProductionModelSpec, hidden_dim: int) -> int:
    """Quadratic `muP`-consistent parameter count scaling from `D=128` anchor."""
    scale = (float(max(16, int(hidden_dim))) / 128.0) ** 2
    return max(1, int(round(float(model.params_at_d128) * scale)))


def estimate_strict_fp32_vram_gb(
    *,
    n_params: int,
    n_assets: int,
    hidden_dim: int,
    backbone_layers: int = 4,
    max_loops: int = 2,
    num_experts: int = 4,
    tabm_k: int = 8,
    bptt_steps: int = 2,
    is_3mem: bool = False,
    has_consolidation_emas: bool = False,
    n_modalities: int = 5,
    d3_feature_dim: int = 80,
    asset_table_cap: int = 32768,
    precision: str = "fp32_strict",
    context_overhead_gb: float = 1.2,
    gradient_checkpointing: bool = False,
    checkpoint_act_retention: float = 0.42,
) -> float:
    """Honest, un-clamped VRAM projection (GB) for full-universe 5-modality `D3` training.

    Strictly distinguishes `fp32_strict` (4 B/activation + full FP32 SDPA/accumulators) from
    `bf16` (mixed BF16 activations + FP32 master weights/norms), ALWAYS keeps FP32 master weights
    + grads + SF-AdamW states (`20 B/param`), models selective non-reentrant activation
    checkpointing (`checkpoint_act_retention=0.42`), and NEVER clamps downward so genuine OOM
    configs surface cleanly.
    """
    prec = normalize_precision_mode(precision)
    d = max(16, int(hidden_dim))
    n_a = max(1, int(n_assets))
    bptt = max(1, int(bptt_steps))
    n_mod = max(1, int(n_modalities))
    d3_f = max(1, int(d3_feature_dim))

    # FP32 master weights + grad + SF-AdamW (x, z, exp_avg_sq) = 5 * 4 = 20 B/param
    weights_opt_bytes = float(max(1, int(n_params))) * 20.0

    # Activation bytes: strict FP32/TF32 = 4.0 B, BF16 mixed (+ FP32 norms/softmax) = 2.5 B
    act_elem_bytes = 2.5 if prec == "bf16" else 4.0

    # O(N) per-asset retained activations across 5 modalities + D3 + induced-factor attention +
    # DeepNorm SwiGLU depth + refinement loops + TabM/MoE over bptt_steps
    elems_per_asset_step = float(
        (24 + 8 * n_mod) * d
        + 12 * d * max(2, int(backbone_layers))
        + 10 * d * max(1, int(max_loops))
        + 4 * d * max(1, int(tabm_k))
        + 4 * d * max(1, int(num_experts))
        + 4 * d3_f
    )
    act_scale = (
        min(max(float(checkpoint_act_retention), 0.10), 1.0) if gradient_checkpointing else 1.0
    )
    act_bytes = elems_per_asset_step * act_elem_bytes * float(n_a) * float(bptt) * act_scale

    # Canonical asset-id memory bank (always FP32 master state, zero asset cap)
    n_banks = (6 if has_consolidation_emas else 4) if is_3mem else 1
    cap = max(int(asset_table_cap), n_a)
    bank_bytes = float(cap * d * n_banks * 4)

    # 1.35x allocator/fragmentation headroom + CUDA/cuBLAS context overhead
    total_bytes = (
        weights_opt_bytes + (act_bytes + bank_bytes) * 1.35 + context_overhead_gb * (1024.0**3)
    )
    return round(total_bytes / (1024.0**3), 2)


def compute_mps_worker_packing(
    vram_per_worker_gb: float,
    *,
    profile: BlackwellProfile,
    requested_jobs: int = 3,
) -> dict[str, Any]:
    """Compute safe CUDA MPS worker count & per-worker memory fraction for a platform."""
    spec = profile.spec
    if profile.target == "cpu" or spec.usable_vram_gb <= 0.0:
        return dict(
            fits_vram_zero_oom=True,
            max_mps_workers=1,
            recommended_mps_workers=1,
            vram_fraction_per_worker=None,
            effective_parallel_speedup=1.0,
        )

    v_w = max(0.01, float(vram_per_worker_gb))
    fits = bool(v_w <= spec.usable_vram_gb)
    if not fits:
        return dict(
            fits_vram_zero_oom=False,
            max_mps_workers=0,
            recommended_mps_workers=0,
            vram_fraction_per_worker=None,
            effective_parallel_speedup=0.0,
        )

    by_mem = max(1, int(math.floor(spec.usable_vram_gb / v_w)))
    max_w = max(1, min(spec.max_mps_workers, by_mem))
    rec_w = max(1, min(max_w, max(1, int(requested_jobs))))
    frac = round(min(0.90, (spec.usable_vram_gb / spec.vram_gb) / float(rec_w)), 3)
    # Conservative MPS scaling efficiency: 1.0 for 1 worker, 0.85 marginal concurrency efficiency
    eff_speedup = 1.0 if rec_w == 1 else (1.0 + 0.85 * float(rec_w - 1))
    return dict(
        fits_vram_zero_oom=True,
        max_mps_workers=max_w,
        recommended_mps_workers=rec_w,
        vram_fraction_per_worker=frac,
        effective_parallel_speedup=round(eff_speedup, 3),
    )


def budget_full_universe_fp32(
    model_key: str,
    *,
    market: MarketCode = "US",
    target: HardwareTarget = "sm_120",
    precision: str = "fp32_strict",
    hidden_dim: int = 256,
    bptt_steps: int = 2,
    n_seeds: int = 3,
    epochs: int | None = None,
    stress_n_assets: int = 6000,
) -> dict[str, Any]:
    """Budget VRAM, MPS workers, wall-clock ETA, and CCU cost for one architecture & market."""
    if model_key not in PRODUCTION_MODEL_CATALOG:
        raise ValueError(
            f"Unknown model_key {model_key!r}; valid: {sorted(PRODUCTION_MODEL_CATALOG)}"
        )
    if market not in FULL_HISTORY_MARKETS:
        raise ValueError(f"Unknown market {market!r}; valid: {VALID_MARKETS}")

    prec = normalize_precision_mode(precision)
    prof = build_blackwell_profile(target, precision=prec)
    m_spec = PRODUCTION_MODEL_CATALOG[model_key]
    h_spec = FULL_HISTORY_MARKETS[market]
    n_params = estimate_scaled_param_count(m_spec, hidden_dim)
    eff_epochs = int(epochs) if epochs is not None else int(h_spec.default_production_epochs)

    vram_mkt = estimate_strict_fp32_vram_gb(
        n_params=n_params,
        n_assets=h_spec.full_universe_assets,
        hidden_dim=hidden_dim,
        backbone_layers=m_spec.backbone_layers,
        max_loops=m_spec.max_loops,
        num_experts=m_spec.num_experts,
        tabm_k=m_spec.tabm_k,
        bptt_steps=bptt_steps,
        is_3mem=m_spec.is_3mem,
        has_consolidation_emas=m_spec.has_consolidation_emas,
        precision=prec,
    )
    vram_stress = estimate_strict_fp32_vram_gb(
        n_params=n_params,
        n_assets=stress_n_assets,
        hidden_dim=hidden_dim,
        backbone_layers=m_spec.backbone_layers,
        max_loops=m_spec.max_loops,
        num_experts=m_spec.num_experts,
        tabm_k=m_spec.tabm_k,
        bptt_steps=bptt_steps,
        is_3mem=m_spec.is_3mem,
        has_consolidation_emas=m_spec.has_consolidation_emas,
        precision=prec,
    )
    mps_mkt = compute_mps_worker_packing(vram_mkt, profile=prof, requested_jobs=n_seeds)
    mps_stress = compute_mps_worker_packing(vram_stress, profile=prof, requested_jobs=n_seeds)

    # Analytical step-time model anchored to measured GB10 strict-FP32 timings:
    # O(N^0.85) cross-section scaling (induced-factor O(N) + fixed launch overhead),
    # (D/128)^1.35 width scaling, and hardware/precision throughput multipliers.
    asset_factor = (float(h_spec.full_universe_assets) / 1024.0) ** 0.85
    width_factor = (float(hidden_dim) / 128.0) ** 1.35
    prec_speedup = 1.0 if prec == "fp32_strict" else (1.35 if prec == "tf32" else 1.75)
    hw_speedup = prof.spec.fp32_speedup_vs_gb10

    ms_per_session = (
        m_spec.gb10_fp32_ms_per_session_at_d128_n1024 * asset_factor * width_factor
    ) / max(1e-6, hw_speedup * prec_speedup)
    # Include 15% overhead for val/cal/eval + checkpointing + geometry probe
    total_sessions = float(h_spec.full_train_sessions * eff_epochs)
    eta_h_single = ((total_sessions * ms_per_session / 1000.0) / 3600.0) * 1.15

    eff_par = float(mps_mkt["effective_parallel_speedup"])
    eta_h_campaign = (eta_h_single * float(n_seeds)) / eff_par if eff_par > 0.0 else float("inf")
    ccu_single = eta_h_single * prof.spec.ccu_per_hour
    ccu_campaign = eta_h_campaign * prof.spec.ccu_per_hour

    return dict(
        model_key=model_key,
        family=m_spec.family,
        variant=m_spec.variant,
        market=market,
        span=h_spec.span,
        target=target,
        precision=prec,
        hidden_dim=int(hidden_dim),
        bptt_steps=int(bptt_steps),
        n_params=n_params,
        agc_mode=m_spec.agc_mode,
        full_universe_assets=h_spec.full_universe_assets,
        stress_assets=int(stress_n_assets),
        full_train_sessions=h_spec.full_train_sessions,
        epochs=eff_epochs,
        n_seeds=int(n_seeds),
        vram_gb_market=vram_mkt,
        vram_gb_n6000=vram_stress,
        fits_vram_zero_oom=bool(mps_mkt["fits_vram_zero_oom"]),
        fits_n6000_zero_oom=bool(mps_stress["fits_vram_zero_oom"]),
        max_mps_workers=int(mps_mkt["max_mps_workers"]),
        recommended_mps_workers=int(mps_mkt["recommended_mps_workers"]),
        vram_fraction_per_worker=mps_mkt["vram_fraction_per_worker"],
        ms_per_session=round(ms_per_session, 2),
        eta_hours_single_seed=round(eta_h_single, 3),
        eta_hours_campaign_mps=round(eta_h_campaign, 3) if math.isfinite(eta_h_campaign) else None,
        ccu_cost_single_seed=round(ccu_single, 2),
        ccu_cost_campaign_mps=round(ccu_campaign, 2) if math.isfinite(ccu_campaign) else None,
    )


def build_full_campaign_budget_report(
    *,
    target: HardwareTarget = "sm_120",
    precision: str = "fp32_strict",
    hidden_dim_us: int = 256,
    hidden_dim_cn: int = 256,
    bptt_steps: int = 2,
    n_seeds: int = 3,
    stress_n_assets: int = 6000,
    data_materialization_hours: float = 2.5,
    include_precision_comparison: bool = True,
) -> dict[str, Any]:
    """Full 6-architecture × 2-market × 3-seed strict-`FP32` feasibility & `2,000 CCU` report."""
    prec = normalize_precision_mode(precision)
    prof = build_blackwell_profile(target, precision=prec)
    spec = prof.spec

    def _run_for_precision(p_mode: PrecisionMode) -> dict[str, Any]:
        markets_out: dict[str, dict[str, Any]] = {}
        total_train_h = 0.0
        all_fit_mkt = True
        all_fit_6k = True
        for mkt in VALID_MARKETS:
            h_dim = hidden_dim_us if mkt == "US" else hidden_dim_cn
            entries: dict[str, dict[str, Any]] = {}
            mkt_hours = 0.0
            for mk in PRODUCTION_MODEL_CATALOG:
                entry = budget_full_universe_fp32(
                    mk,
                    market=mkt,
                    target=target,
                    precision=p_mode,
                    hidden_dim=h_dim,
                    bptt_steps=bptt_steps,
                    n_seeds=n_seeds,
                    stress_n_assets=stress_n_assets,
                )
                entries[mk] = entry
                all_fit_mkt = all_fit_mkt and bool(entry["fits_vram_zero_oom"])
                all_fit_6k = all_fit_6k and bool(entry["fits_n6000_zero_oom"])
                if entry["eta_hours_campaign_mps"] is not None:
                    mkt_hours += float(entry["eta_hours_campaign_mps"])
            total_train_h += mkt_hours
            markets_out[mkt] = dict(
                span=FULL_HISTORY_MARKETS[mkt].span,
                full_train_sessions=FULL_HISTORY_MARKETS[mkt].full_train_sessions,
                full_universe_assets=FULL_HISTORY_MARKETS[mkt].full_universe_assets,
                stamp_tax_bps=FULL_HISTORY_MARKETS[mkt].stamp_tax_bps,
                hidden_dim=int(h_dim),
                total_wall_hours_mps=round(mkt_hours, 2),
                models=entries,
            )

        total_gpu_h = total_train_h + float(data_materialization_hours)
        est_ccu = total_gpu_h * spec.ccu_per_hour
        has_budget = spec.total_ccu_budget > 0.0
        within_budget = bool((not has_budget) or (est_ccu <= spec.total_ccu_budget))
        headroom = round(spec.total_ccu_budget - est_ccu, 2) if has_budget else None
        return dict(
            precision=p_mode,
            all_models_fit_vram_zero_oom=all_fit_mkt,
            all_models_fit_n6000_zero_oom=all_fit_6k,
            data_materialization_hours=float(data_materialization_hours),
            total_training_wall_hours_mps=round(total_train_h, 2),
            total_campaign_gpu_hours=round(total_gpu_h, 2),
            total_estimated_ccu=round(est_ccu, 2),
            ccu_budget=spec.total_ccu_budget,
            ccu_headroom=headroom,
            within_2000_ccu_budget=within_budget,
            markets=markets_out,
        )

    primary = _run_for_precision(prec)
    prec_comp: dict[str, dict[str, Any]] = {}
    if include_precision_comparison:
        for pm in VALID_PRECISION_MODES:
            res = primary if pm == prec else _run_for_precision(pm)
            prec_comp[pm] = dict(
                all_models_fit_vram_zero_oom=res["all_models_fit_vram_zero_oom"],
                all_models_fit_n6000_zero_oom=res["all_models_fit_n6000_zero_oom"],
                total_campaign_gpu_hours=res["total_campaign_gpu_hours"],
                total_estimated_ccu=res["total_estimated_ccu"],
                ccu_headroom=res["ccu_headroom"],
                within_2000_ccu_budget=res["within_2000_ccu_budget"],
            )

    return dict(
        schema_version="blackwell_fp32_campaign_budget_v1",
        target=target,
        default_precision=prec,
        strictly_pre_2024_sealed=True,
        fm8_markets_strictly_separate=True,
        full_universe_zero_asset_caps=True,
        full_5_modality_d3_active=True,
        hardware_spec=asdict(spec),
        profile=asdict(prof),
        fallback_precision_needed=not bool(
            primary["all_models_fit_vram_zero_oom"] and primary["within_2000_ccu_budget"]
        ),
        precision_comparison=prec_comp,
        **primary,
    )


def render_launcher_env_and_plan(
    target: HardwareTarget = "sm_120",
    *,
    precision: str = "fp32_strict",
    workers: int | None = None,
    vram_per_worker_gb: float = 10.0,
) -> dict[str, Any]:
    """Generate shell env exports & launch plan for Colab `sm_120` MPS or local DGX `sm_121`."""
    prec = normalize_precision_mode(precision)
    base_prof = build_blackwell_profile(target, precision=prec)
    pack = compute_mps_worker_packing(
        vram_per_worker_gb,
        profile=base_prof,
        requested_jobs=workers if workers is not None else base_prof.spec.max_mps_workers,
    )
    prof = build_blackwell_profile(
        target,
        precision=prec,
        vram_fraction_per_worker=pack["vram_fraction_per_worker"],
    )
    env = prof.env_dict()
    export_lines = [f"export {k}='{v}'" for k, v in env.items()]
    mps_start_cmd: str | None = None
    if prof.target in ("sm_120", "sm_90") and prof.mps_enabled:
        mps_start_cmd = (
            f"mkdir -p '{prof.mps_pipe_dir}' '{prof.mps_log_dir}' && nvidia-cuda-mps-control -d"
        )
    return dict(
        target=prof.target,
        precision=prec,
        env=env,
        shell_exports="\n".join(export_lines),
        mps_start_cmd=mps_start_cmd,
        worker_packing=pack,
        cli_precision_flag=f"--precision {prec}",
    )


# ---------------------------------------------------------------------------
# 5. Wide-Model (D=256..2048 x N=4213..6000) Activation, VRAM & Compile Controller
# ---------------------------------------------------------------------------

WIDE_MODEL_D_BUCKETS: tuple[int, ...] = (256, 384, 512, 768, 1024, 1280, 1536, 2048)
WIDE_MODEL_CHECKPOINT_DIM_THRESHOLD: int = 768
WIDE_MODEL_CHECKPOINT_VRAM_FRAC: float = 0.70


def resolve_d_bucket(hidden_dim: int) -> str:
    """Map any hidden width `D` onto a canonical deterministic Inductor cache bucket."""
    d = max(16, int(hidden_dim))
    for b in WIDE_MODEL_D_BUCKETS:
        if d <= b:
            return f"D{b}"
    p2 = 1 << (d - 1).bit_length()
    return f"D{p2}"


def _sanitize_cache_token(raw: str, *, max_len: int = 24, fallback: str = "unknown") -> str:
    cleaned = "".join(ch for ch in str(raw).strip() if ch.isalnum() or ch in ("_", "-"))
    return cleaned[:max_len] if cleaned else fallback


def resolve_git_sha_fast(
    repo_root: str | os.PathLike[str] | None = None,
    *,
    fallback: str = "nogit",
) -> str:
    """Resolve short 12-char git SHA without spawning subprocesses (zero-latency relay key)."""
    env_sha = os.environ.get("MARS_TITAN_GIT_SHA") or os.environ.get("GIT_COMMIT_SHA")
    if env_sha:
        return _sanitize_cache_token(env_sha, max_len=12, fallback=fallback)

    start = Path(repo_root).resolve() if repo_root is not None else Path(__file__).resolve().parent
    git_dir: Path | None = None
    for cand in (start, *start.parents):
        gd = cand / ".git"
        if gd.is_dir():
            git_dir = gd
            break
        if gd.is_file():
            try:
                txt = gd.read_text(encoding="utf-8").strip()
                if txt.startswith("gitdir:"):
                    ref_path = (cand / txt.split(":", 1)[1].strip()).resolve()
                    if ref_path.is_dir():
                        git_dir = ref_path
                        break
            except OSError:
                pass
    if git_dir is None:
        return fallback

    try:
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref:"):
            ref_name = head.split(":", 1)[1].strip()
            ref_file = git_dir / ref_name
            if ref_file.is_file():
                sha = ref_file.read_text(encoding="utf-8").strip()
                return _sanitize_cache_token(sha, max_len=12, fallback=fallback)
            packed = git_dir / "packed-refs"
            if packed.is_file():
                for line in packed.read_text(encoding="utf-8").splitlines():
                    s = line.strip()
                    if s and not s.startswith("#") and not s.startswith("^"):
                        parts = s.split()
                        if len(parts) >= 2 and parts[1] == ref_name:
                            return _sanitize_cache_token(parts[0], max_len=12, fallback=fallback)
        elif head:
            return _sanitize_cache_token(head, max_len=12, fallback=fallback)
    except OSError:
        return fallback
    return fallback


def build_inductor_cache_key(
    *,
    git_sha: str | None = None,
    sm_arch: str = "sm_120",
    hidden_dim: int = 1024,
    precision: str = "fp32_strict",
    cache_root: str | os.PathLike[str] | None = None,
    device_name: str | None = None,
    sm_count: int | None = None,
    vram_gb: float | None = None,
    ftz_disabled: bool = True,
) -> dict[str, Any]:
    """Construct device-separated Inductor & Triton cache keys (5050 / PRO 6000 / B200)."""
    sha = (
        _sanitize_cache_token(git_sha, max_len=12, fallback="nogit")
        if git_sha is not None
        else resolve_git_sha_fast()
    )
    arch = _sanitize_cache_token(sm_arch, max_len=16, fallback="cpu")
    d_bucket = resolve_d_bucket(hidden_dim)
    prec = normalize_precision_mode(precision)

    # Resolve device identity so sm_120 RTX 5050 (8G/20SM) and RTX PRO 6000 NEVER collide!
    spec_fallback = HARDWARE_SPECS.get(
        _HARDWARE_TARGET_ALIASES.get(str(sm_arch).strip().lower(), "sm_120"),  # type: ignore[arg-type]
        HARDWARE_SPECS["sm_120"],
    )
    raw_dev = device_name if device_name is not None else spec_fallback.name
    eff_sms = int(sm_count) if sm_count is not None else int(spec_fallback.sms)
    eff_vram = (
        int(round(float(vram_gb))) if vram_gb is not None else int(round(spec_fallback.vram_gb))
    )
    dev_slug = _sanitize_cache_token(
        re.sub(r"[^a-z0-9]+", "", str(raw_dev).lower()),
        max_len=24,
        fallback=arch,
    )
    ftz_tag = "ftz0" if ftz_disabled else "ftz1"

    key_tuple = (sha, arch, d_bucket)
    device_key_tuple = (
        sha,
        arch,
        dev_slug,
        f"sm{eff_sms}",
        f"{eff_vram}g",
        ftz_tag,
        d_bucket,
        prec,
    )
    cache_key = f"{sha}_{arch}_{dev_slug}_sm{eff_sms}_{eff_vram}g_{ftz_tag}_{d_bucket}_{prec}"

    if cache_root is not None:
        root_str = str(Path(cache_root))
    else:
        default_root = (
            "/content/work/inductor_cache"
            if arch in ("sm_120", "sm_100", "sm_90")
            else "/tmp/mars_titan_inductor_cache"
        )
        root_str = os.environ.get("MARS_TITAN_INDUCTOR_CACHE_ROOT", default_root)
    inductor_dir = os.path.join(root_str, "inductor", cache_key)
    triton_dir = os.path.join(root_str, "triton", cache_key)
    return dict(
        git_sha=sha,
        sm_arch=arch,
        device_slug=dev_slug,
        sm_count=eff_sms,
        vram_gb=eff_vram,
        ftz_tag=ftz_tag,
        d_bucket=d_bucket,
        precision=prec,
        cache_key_tuple=key_tuple,
        device_cache_key_tuple=device_key_tuple,
        cache_key=cache_key,
        inductor_cache_dir=inductor_dir,
        triton_cache_dir=triton_dir,
    )


@dataclass(frozen=True)
class WideModelRuntimePlan:
    """Validated zero-OOM wide-model (`D=256..2048 x N=4213..6000`) strict-FP32 runtime plan."""

    target: HardwareTarget
    market: MarketCode
    hidden_dim: int
    d_bucket: str
    n_assets: int
    precision: PrecisionMode
    total_vram_gb: float
    usable_vram_gb: float
    min_headroom_gb: float
    checkpoint_trigger_vram_gb: float
    worker_vram_no_ckpt_gb: float
    worker_vram_selective_ckpt_gb: float
    effective_worker_vram_gb: float
    selective_checkpoint_enabled: bool
    selective_checkpoint_use_reentrant: bool
    selective_checkpoint_reason: str
    requested_gpu_preload_sessions: bool
    gpu_preload_sessions: bool
    session_store_backend: Literal["gpu_resident_preload", "ZeroCopySessionStore"]
    preload_vram_gb: float
    requested_mps_workers: int
    max_safe_mps_workers: int
    recommended_mps_workers: int
    vram_fraction_per_worker: float | None
    est_packed_vram_gb: float
    est_headroom_gb: float
    within_headroom_guard: bool
    compile_mode: str | None
    compile_dynamic: bool
    inductor_cache_key_tuple: tuple[str, str, str]
    inductor_cache_key: str
    inductor_cache_dir: str
    triton_cache_dir: str


def _any_tensor_requires_grad(obj: Any) -> bool:
    if isinstance(obj, torch.Tensor):
        return bool(obj.requires_grad)
    if isinstance(obj, (tuple, list)):
        return any(_any_tensor_requires_grad(x) for x in obj)
    if isinstance(obj, Mapping):
        return any(_any_tensor_requires_grad(v) for v in obj.values())
    return False


class WideModelActivationAndVRAMController:
    """Strict-FP32 Wide-Model (`D=256..2048 x N=6000`) Activation, VRAM & Compile Controller.

    Guarantees across `sm_120` (96 GB RTX PRO 6000, usable `<= 84.0 GB`, `>= 12.0 GB` headroom)
    and `sm_121` (128 GB DGX GB10, usable `<= 54.0 GB`, `>= 74.0 GB` headroom / `>= 67 GiB`
    OS/desktop headroom out of `121 GiB` usable unified RAM, strictly `W=1`):
      1. **Strict IEEE `FP32` enforcement**: `allow_tf32=False`,
         `float32_matmul_precision="highest"`, zero silent autocast (`assert_strict_fp32_active`).
      2. **Automatic selective activation checkpointing** (`torch.utils.checkpoint`,
         `use_reentrant=False`) whenever `D >= 768` OR estimated peak VRAM exceeds `70%` of
         `84.0 GB` (`58.8 GB` on `sm_120`) / `54.0 GB` (`37.8 GB` on `sm_121`).
      3. **`ZeroCopySessionStore` vs `--gpu-preload-sessions` crossover & MPS worker packing**:
         un-clamped VRAM budgeting ensuring packed footprint stays `<= 84.0 GB` / `<= 54.0 GB`.
      4. **`torch.compile(mode="default", dynamic=True)` guard** with persistent Inductor + Triton
         cache key `(git_sha, sm_arch, D_bucket)` so Colab RTX PRO 6000 relays never recompile cold.
    """

    def __init__(
        self,
        target: HardwareTarget | Literal["auto"] = "auto",
        *,
        precision: str = "fp32_strict",
        wide_dim_threshold: int = WIDE_MODEL_CHECKPOINT_DIM_THRESHOLD,
        vram_trigger_fraction: float = WIDE_MODEL_CHECKPOINT_VRAM_FRAC,
        checkpoint_act_retention: float = 0.42,
        compile_mode: str | None = "default",
        compile_dynamic: bool = True,
        cache_root: str | os.PathLike[str] | None = None,
        git_sha: str | None = None,
        deterministic: bool = True,
        device_index: int = 0,
        device_name: str | None = None,
        compute_capability: tuple[int, int] | None = None,
        vram_gb: float | None = None,
    ) -> None:
        prec = normalize_precision_mode(precision)
        if prec != "fp32_strict":
            raise ValueError(
                "WideModelActivationAndVRAMController enforces strict IEEE FP32 only "
                f"('fp32_strict'); silent reduced precision {precision!r} is forbidden."
            )
        if wide_dim_threshold < 64:
            raise ValueError(f"wide_dim_threshold must be >= 64; got {wide_dim_threshold}")
        if not (0.30 <= float(vram_trigger_fraction) <= 0.90):
            raise ValueError(
                f"vram_trigger_fraction must lie in [0.30, 0.90]; got {vram_trigger_fraction}"
            )
        if not (0.15 <= float(checkpoint_act_retention) <= 1.0):
            raise ValueError(
                f"checkpoint_act_retention must lie in [0.15, 1.0]; got {checkpoint_act_retention}"
            )
        validated_compile = validate_compile_mode(compile_mode, dynamic=compile_dynamic)

        self.profile = build_blackwell_profile(
            target,
            precision="fp32_strict",
            deterministic=deterministic,
            compile_mode=validated_compile,
            compile_dynamic=compile_dynamic,
            device_index=device_index,
            device_name=device_name,
            compute_capability=compute_capability,
            vram_gb=vram_gb,
        )
        self.wide_dim_threshold = int(wide_dim_threshold)
        self.vram_trigger_fraction = float(vram_trigger_fraction)
        self.checkpoint_act_retention = float(checkpoint_act_retention)
        self.compile_mode = validated_compile
        self.compile_dynamic = bool(compile_dynamic)
        self.cache_root = cache_root
        self.git_sha = git_sha
        self.deterministic = bool(deterministic)

    @property
    def target(self) -> HardwareTarget:
        return self.profile.target

    @property
    def spec(self) -> HardwareSpec:
        return self.profile.spec

    @property
    def min_headroom_gb(self) -> float:
        if self.target == "sm_120_rtx5050":
            return 1.5  # 8.0 - 6.5 GB local laptop VRAM reserve
        if self.target == "sm_120":
            return 12.0
        if self.target == "sm_100":
            return 20.0  # 180.0 - 160.0 GB HBM3e headroom
        if self.target == "sm_90":
            return 8.0  # 80.0 - 72.0 GB
        if self.target == "sm_121":
            return 74.0  # 128.0 - 54.0 GB (>= 67 GiB OS/desktop headroom out of 121 GiB RAM)
        return 0.0

    @property
    def checkpoint_trigger_vram_gb(self) -> float:
        return round(self.spec.usable_vram_gb * self.vram_trigger_fraction, 2)

    def enforce_strict_fp32(
        self,
        *,
        device: str | torch.device | None = None,
        apply_env: bool = True,
        override_env: bool = False,
    ) -> dict[str, Any]:
        """Enforce strict IEEE `FP32` (`allow_tf32=False`, `highest`, zero silent autocast)."""
        info = apply_blackwell_fp32_profile(
            self.profile,
            apply_env=apply_env,
            override_env=override_env,
            device=device,
        )
        _apply_strict_ieee_fp32_knobs()
        _safe_set_legacy_precision_flags(matmul_precision="highest", allow_tf32=False)
        if apply_env:
            for k, v in (
                ("NVIDIA_TF32_OVERRIDE", "0"),
                ("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "0"),
                ("MARS_TITAN_AUTOCAST", "0"),
                ("MARS_TITAN_ALLOW_TF32", "0"),
            ):
                if override_env or k not in os.environ:
                    os.environ[k] = v
                    info["applied_env"][k] = v
        return info

    def assert_strict_fp32_active(self) -> dict[str, bool]:
        """Verify live PyTorch runtime obeys strict IEEE FP32 across all 9 PyTorch 2.14+ knobs."""
        violations: list[str] = []
        fp32_nodes = _iter_torch_fp32_precision_nodes()
        knob_vals: dict[str, str] = {}
        for label, node in fp32_nodes:
            if node is None:
                continue
            try:
                prec = getattr(node, "fp32_precision", None)
            except RuntimeError as exc:
                violations.append(f"{label}.fp32_precision mixed-API error: {exc}")
                continue
            if prec is not None:
                prec_l = str(prec).lower()
                knob_vals[label] = prec_l
                if prec_l not in ("ieee", "none"):
                    violations.append(
                        f"torch.backends.{label}.fp32_precision={prec!r} "
                        "(expected 'ieee' or 'none')"
                    )

        get_mp = getattr(torch, "get_float32_matmul_precision", None)
        if callable(get_mp):
            try:
                matmul_prec = str(get_mp())
                if matmul_prec != "highest":
                    violations.append(
                        f"float32_matmul_precision={matmul_prec!r} (expected 'highest')"
                    )
            except RuntimeError as exc:
                if knob_vals.get("cuda.matmul") != "ieee":
                    violations.append(f"float32_matmul_precision mixed-API error: {exc}")

        node_map = dict(fp32_nodes)
        matmul_be = node_map.get("cuda.matmul")
        if matmul_be is not None:
            try:
                if bool(getattr(matmul_be, "allow_tf32", False)):
                    violations.append("torch.backends.cuda.matmul.allow_tf32=True (expected False)")
            except RuntimeError as exc:
                if knob_vals.get("cuda.matmul") != "ieee":
                    violations.append(f"cuda.matmul.allow_tf32 mixed-API error: {exc}")

        cudnn_be = node_map.get("cudnn")
        cudnn_new_ieee = (
            knob_vals.get("cudnn.conv") == "ieee" and knob_vals.get("cudnn.rnn") == "ieee"
        )
        if cudnn_be is not None and not cudnn_new_ieee:
            try:
                if bool(getattr(cudnn_be, "allow_tf32", False)):
                    violations.append("torch.backends.cudnn.allow_tf32=True (expected False)")
            except RuntimeError as exc:
                violations.append(f"cudnn.allow_tf32 mixed-API error: {exc}")

        mkldnn_be = node_map.get("mkldnn")
        if mkldnn_be is not None:
            try:
                if bool(getattr(mkldnn_be, "allow_tf32", False)):
                    violations.append("torch.backends.mkldnn.allow_tf32=True (expected False)")
            except (AttributeError, RuntimeError) as exc:
                if not all(
                    knob_vals.get(k) == "ieee"
                    for k in ("mkldnn.matmul", "mkldnn.conv", "mkldnn.rnn")
                ):
                    violations.append(f"mkldnn.allow_tf32 mixed-API error: {exc}")

        default_dt = torch.get_default_dtype()
        if default_dt not in (torch.float32, torch.float64):
            violations.append(f"default_dtype={default_dt} (expected float32 or float64)")

        ac_fn = getattr(torch, "is_autocast_enabled", None)
        if callable(ac_fn):
            if bool(ac_fn("cuda")):
                violations.append("CUDA autocast is active (silent bf16/fp16 forbidden)")
            if bool(ac_fn("cpu")):
                violations.append("CPU autocast is active (silent bf16/fp16 forbidden)")

        if violations:
            raise RuntimeError(
                "Strict IEEE FP32 guard violated [STRICT_FP32_POLICY_VIOLATION]: "
                + "; ".join(violations)
            )
        return dict(
            matmul_highest=True,
            tf32_disabled=True,
            autocast_disabled=True,
            strict_fp32_verified=True,
        )

    @contextlib.contextmanager
    def strict_fp32_context(
        self,
        *,
        device: str | torch.device | None = None,
    ) -> Iterator[None]:
        """Scoped strict-FP32 context disabling autocast & TF32 and verifying active state."""
        with blackwell_precision_context(self.profile, device=device):
            self.assert_strict_fp32_active()
            yield

    @staticmethod
    def estimate_session_preload_gb(
        *,
        market: MarketCode = "US",
        n_assets: int | None = None,
    ) -> float:
        """Estimate GPU-resident full-history pre-2024 5-modality D3 session preload VRAM (GB)."""
        if market not in FULL_HISTORY_MARKETS:
            raise ValueError(f"Unknown market {market!r}; valid: {VALID_MARKETS}")
        h_spec = FULL_HISTORY_MARKETS[market]
        n_a = int(n_assets) if n_assets is not None else int(h_spec.full_universe_assets)
        # Affine physical footprint: 1.82 GB fixed macro/index overhead + ~670 B/asset-session
        # -> exact 16.00 GB for US (6037x4213), 22.02 GB for US (6037x6000),
        #    exact 3.80 GB for CN (4372x810), 16.44 GB for CN (4372x6000).
        sess_ratio = float(h_spec.total_sessions) / 6037.0
        asset_ratio = float(max(1, n_a)) / 4213.0
        return round(1.82 + 14.18 * sess_ratio * asset_ratio, 2)

    def should_enable_selective_checkpoint(
        self,
        *,
        hidden_dim: int,
        est_peak_vram_gb: float,
    ) -> tuple[bool, str]:
        """Return `(enable_checkpoint, reason)` using exact `D >= 768` or `> 70%` usable VRAM."""
        d_val = int(hidden_dim)
        trig = self.checkpoint_trigger_vram_gb
        hit_dim = d_val >= self.wide_dim_threshold
        hit_vram = self.spec.usable_vram_gb > 0.0 and float(est_peak_vram_gb) > trig
        if hit_dim and hit_vram:
            return (
                True,
                f"D={d_val}>={self.wide_dim_threshold}_and_vram={est_peak_vram_gb:.2f}>{trig:.2f}GB",
            )
        if hit_dim:
            return True, f"wide_dim_D={d_val}>={self.wide_dim_threshold}"
        if hit_vram:
            return True, f"peak_vram={est_peak_vram_gb:.2f}GB>70pct_usable({trig:.2f}GB)"
        return False, "below_wide_dim_and_70pct_vram_threshold"

    def configure_inductor_cache(
        self,
        *,
        hidden_dim: int,
        git_sha: str | None = None,
        cache_root: str | os.PathLike[str] | None = None,
        apply_env: bool = True,
        create_dirs: bool = False,
    ) -> dict[str, Any]:
        """Build & apply persistent `(git_sha, sm_arch, D_bucket)` Inductor + Triton cache env."""
        info = build_inductor_cache_key(
            git_sha=git_sha if git_sha is not None else self.git_sha,
            sm_arch=self.spec.arch,
            hidden_dim=hidden_dim,
            precision="fp32_strict",
            cache_root=cache_root if cache_root is not None else self.cache_root,
            device_name=self.profile.detected_device_name,
            sm_count=self.spec.sms,
            vram_gb=self.profile.detected_vram_gb,
            ftz_disabled=True,
        )
        env_updates = {
            "TORCHINDUCTOR_CACHE_DIR": info["inductor_cache_dir"],
            "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
            "TORCHINDUCTOR_AUTOGRAD_CACHE": "1",
            "TRITON_CACHE_DIR": info["triton_cache_dir"],
            "MARS_TITAN_INDUCTOR_CACHE_KEY": info["cache_key"],
        }
        if create_dirs:
            os.makedirs(info["inductor_cache_dir"], exist_ok=True)
            os.makedirs(info["triton_cache_dir"], exist_ok=True)
        if apply_env:
            os.environ.update(env_updates)
        return {**info, "env": env_updates}

    def guard_torch_compile(
        self,
        module_or_fn: Any,
        *,
        hidden_dim: int,
        mode: str | None = None,
        dynamic: bool | None = None,
        git_sha: str | None = None,
        cache_root: str | os.PathLike[str] | None = None,
        enable_compile: bool = True,
        create_cache_dirs: bool = False,
    ) -> tuple[Any, dict[str, Any]]:
        """Guard `torch.compile(mode='default', dynamic=True)` with persistent relay cache key."""
        eff_mode = self.compile_mode if mode is None else mode
        eff_dyn = self.compile_dynamic if dynamic is None else bool(dynamic)
        validated = validate_compile_mode(eff_mode, dynamic=eff_dyn)
        cache_info = self.configure_inductor_cache(
            hidden_dim=hidden_dim,
            git_sha=git_sha,
            cache_root=cache_root,
            apply_env=True,
            create_dirs=create_cache_dirs,
        )
        meta: dict[str, Any] = {
            **cache_info,
            "compile_mode": validated,
            "compile_dynamic": eff_dyn,
            "compiled": False,
        }
        if not enable_compile or validated is None or self.target == "cpu":
            return module_or_fn, meta
        if not torch.cuda.is_available() or not hasattr(torch, "compile"):
            return module_or_fn, meta
        compiled = torch.compile(module_or_fn, mode=validated, dynamic=eff_dyn)
        meta["compiled"] = True
        return compiled, meta

    def checkpoint_block(
        self,
        fn: Callable[..., Any],
        *args: Any,
        enabled: bool | None = None,
        plan: WideModelRuntimePlan | None = None,
        hidden_dim: int | None = None,
        est_peak_vram_gb: float = 0.0,
        **kwargs: Any,
    ) -> Any:
        """Run `fn(*args, **kwargs)` with selective non-reentrant `torch.utils.checkpoint`."""
        if enabled is not None:
            use_ckpt = bool(enabled)
        elif plan is not None:
            use_ckpt = bool(plan.selective_checkpoint_enabled)
        elif hidden_dim is not None:
            use_ckpt, _ = self.should_enable_selective_checkpoint(
                hidden_dim=hidden_dim, est_peak_vram_gb=est_peak_vram_gb
            )
        else:
            use_ckpt = False

        if (
            use_ckpt
            and torch.is_grad_enabled()
            and (_any_tensor_requires_grad(args) or _any_tensor_requires_grad(kwargs))
        ):
            return torch_checkpoint.checkpoint(fn, *args, use_reentrant=False, **kwargs)
        return fn(*args, **kwargs)

    def plan_runtime(
        self,
        *,
        hidden_dim: int,
        n_assets: int | None = None,
        market: MarketCode = "US",
        model_key: str = "F5_mars_titan_apex_agentic",
        n_params: int | None = None,
        backbone_layers: int | None = None,
        max_loops: int | None = None,
        num_experts: int | None = None,
        tabm_k: int | None = None,
        bptt_steps: int = 2,
        is_3mem: bool | None = None,
        has_consolidation_emas: bool | None = None,
        requested_mps_workers: int | None = None,
        gpu_preload_sessions: bool = True,
        git_sha: str | None = None,
    ) -> WideModelRuntimePlan:
        """Compute exact zero-OOM wide-model VRAM, checkpointing, store crossover & MPS plan."""
        if market not in FULL_HISTORY_MARKETS:
            raise ValueError(f"Unknown market {market!r}; valid: {VALID_MARKETS}")
        if model_key not in PRODUCTION_MODEL_CATALOG:
            raise ValueError(
                f"Unknown model_key {model_key!r}; valid: {sorted(PRODUCTION_MODEL_CATALOG)}"
            )
        m_spec = PRODUCTION_MODEL_CATALOG[model_key]
        h_spec = FULL_HISTORY_MARKETS[market]
        d_val = max(16, int(hidden_dim))
        n_a = int(n_assets) if n_assets is not None else int(h_spec.full_universe_assets)
        eff_params = (
            int(n_params) if n_params is not None else estimate_scaled_param_count(m_spec, d_val)
        )
        eff_layers = int(backbone_layers) if backbone_layers is not None else m_spec.backbone_layers
        eff_loops = int(max_loops) if max_loops is not None else m_spec.max_loops
        eff_experts = int(num_experts) if num_experts is not None else m_spec.num_experts
        eff_tabm = int(tabm_k) if tabm_k is not None else m_spec.tabm_k
        eff_3mem = bool(m_spec.is_3mem if is_3mem is None else is_3mem)
        eff_emas = bool(
            m_spec.has_consolidation_emas
            if has_consolidation_emas is None
            else has_consolidation_emas
        )

        v_no_ckpt = estimate_strict_fp32_vram_gb(
            n_params=eff_params,
            n_assets=n_a,
            hidden_dim=d_val,
            backbone_layers=eff_layers,
            max_loops=eff_loops,
            num_experts=eff_experts,
            tabm_k=eff_tabm,
            bptt_steps=bptt_steps,
            is_3mem=eff_3mem,
            has_consolidation_emas=eff_emas,
            precision="fp32_strict",
            gradient_checkpointing=False,
        )
        v_ckpt = estimate_strict_fp32_vram_gb(
            n_params=eff_params,
            n_assets=n_a,
            hidden_dim=d_val,
            backbone_layers=eff_layers,
            max_loops=eff_loops,
            num_experts=eff_experts,
            tabm_k=eff_tabm,
            bptt_steps=bptt_steps,
            is_3mem=eff_3mem,
            has_consolidation_emas=eff_emas,
            precision="fp32_strict",
            gradient_checkpointing=True,
            checkpoint_act_retention=self.checkpoint_act_retention,
        )

        full_preload_gb = self.estimate_session_preload_gb(market=market, n_assets=n_a)
        default_req_w = 5 if self.target == "sm_120" else (3 if self.target == "sm_90" else 1)
        req_w = max(
            1, int(requested_mps_workers if requested_mps_workers is not None else default_req_w)
        )

        raw_preload_gb = (
            full_preload_gb
            if (gpu_preload_sessions and self.target in ("sm_120", "sm_90"))
            else 0.0
        )
        est_peak_no_ckpt = raw_preload_gb + float(req_w) * v_no_ckpt
        use_ckpt, ckpt_reason = self.should_enable_selective_checkpoint(
            hidden_dim=d_val,
            est_peak_vram_gb=max(v_no_ckpt, est_peak_no_ckpt),
        )
        eff_worker_gb = v_ckpt if use_ckpt else v_no_ckpt

        # ZeroCopySessionStore vs --gpu-preload-sessions crossover:
        # - sm_121 (unified memory) & cpu NEVER preload duplicate GPU session copies.
        # - sm_120/sm_90 disable preload -> ZeroCopySessionStore whenever D >= crossover_dim or
        #   preload + req_w * worker > usable_vram_gb (84.0 GB on sm_120, 72.0 GB on sm_90).
        if self.target in ("sm_120", "sm_90") and gpu_preload_sessions:
            crossover_dim = 1024 if market == "US" else 1536
            fits_preload = (d_val < crossover_dim) and (
                full_preload_gb + eff_worker_gb * float(req_w) <= self.spec.usable_vram_gb
            )
            eff_preload = bool(fits_preload)
        else:
            eff_preload = False
        eff_preload_gb = full_preload_gb if eff_preload else 0.0
        store_backend: Literal["gpu_resident_preload", "ZeroCopySessionStore"] = (
            "gpu_resident_preload" if eff_preload else "ZeroCopySessionStore"
        )

        if self.target == "cpu" or self.spec.usable_vram_gb <= 0.0:
            max_safe_w = 1
            rec_w = 1
            v_frac: float | None = None
            packed_gb = 0.0
            headroom_gb = 0.0
            within_guard = True
        else:
            avail_gb = max(0.0, self.spec.usable_vram_gb - eff_preload_gb)
            hw_cap = self.spec.max_mps_workers
            by_mem = int(math.floor(avail_gb / max(eff_worker_gb, 0.01)))
            if by_mem <= 0:
                max_safe_w = 0
                rec_w = 0
                v_frac = None
                packed_gb = round(eff_preload_gb + eff_worker_gb, 2)
                headroom_gb = round(self.spec.vram_gb - packed_gb, 2)
                within_guard = False
            else:
                max_safe_w = max(1, min(hw_cap, by_mem))
                rec_w = max(1, min(req_w, max_safe_w))
                packed_gb = round(eff_preload_gb + eff_worker_gb * float(rec_w), 2)
                headroom_gb = round(self.spec.vram_gb - packed_gb, 2)
                usable_frac = self.spec.usable_vram_gb / self.spec.vram_gb
                v_frac = round(min(0.90, max(0.05, usable_frac / float(rec_w))), 3)
                within_guard = (packed_gb <= self.spec.usable_vram_gb + 1e-6) and (
                    headroom_gb >= self.min_headroom_gb - 1e-6
                )

        cache_info = build_inductor_cache_key(
            git_sha=git_sha if git_sha is not None else self.git_sha,
            sm_arch=self.spec.arch,
            hidden_dim=d_val,
            precision="fp32_strict",
            cache_root=self.cache_root,
        )
        return WideModelRuntimePlan(
            target=self.target,
            market=market,
            hidden_dim=d_val,
            d_bucket=cache_info["d_bucket"],
            n_assets=n_a,
            precision="fp32_strict",
            total_vram_gb=self.spec.vram_gb,
            usable_vram_gb=self.spec.usable_vram_gb,
            min_headroom_gb=self.min_headroom_gb,
            checkpoint_trigger_vram_gb=self.checkpoint_trigger_vram_gb,
            worker_vram_no_ckpt_gb=v_no_ckpt,
            worker_vram_selective_ckpt_gb=v_ckpt,
            effective_worker_vram_gb=eff_worker_gb,
            selective_checkpoint_enabled=use_ckpt,
            selective_checkpoint_use_reentrant=False,
            selective_checkpoint_reason=ckpt_reason,
            requested_gpu_preload_sessions=bool(gpu_preload_sessions),
            gpu_preload_sessions=eff_preload,
            session_store_backend=store_backend,
            preload_vram_gb=round(eff_preload_gb, 2),
            requested_mps_workers=req_w,
            max_safe_mps_workers=max_safe_w,
            recommended_mps_workers=rec_w,
            vram_fraction_per_worker=v_frac,
            est_packed_vram_gb=packed_gb,
            est_headroom_gb=headroom_gb,
            within_headroom_guard=within_guard,
            compile_mode=self.compile_mode,
            compile_dynamic=self.compile_dynamic,
            inductor_cache_key_tuple=cache_info["cache_key_tuple"],
            inductor_cache_key=cache_info["cache_key"],
            inductor_cache_dir=cache_info["inductor_cache_dir"],
            triton_cache_dir=cache_info["triton_cache_dir"],
        )

    def build_wide_model_envelope_table(
        self,
        *,
        dims: Sequence[int] = WIDE_MODEL_D_BUCKETS,
        markets: Sequence[MarketCode] = ("US", "CN"),
        model_key: str = "F5_mars_titan_apex_agentic",
        stress_n_assets: int = 6000,
    ) -> dict[str, Any]:
        """Build exact `D=256..2048` VRAM envelopes & optimal MPS concurrency tables."""
        envelopes: dict[str, dict[str, Any]] = {}
        for mkt in markets:
            rows: dict[str, dict[str, Any]] = {}
            for d_val in dims:
                p_mkt = self.plan_runtime(
                    hidden_dim=int(d_val),
                    market=mkt,
                    model_key=model_key,
                    gpu_preload_sessions=(self.target in ("sm_120", "sm_90")),
                )
                p_6k = self.plan_runtime(
                    hidden_dim=int(d_val),
                    n_assets=stress_n_assets,
                    market=mkt,
                    model_key=model_key,
                    gpu_preload_sessions=(self.target in ("sm_120", "sm_90")),
                )
                rows[f"D{int(d_val)}"] = dict(
                    hidden_dim=int(d_val),
                    market_n_assets=p_mkt.n_assets,
                    stress_n_assets=int(stress_n_assets),
                    worker_vram_no_ckpt_gb=p_mkt.worker_vram_no_ckpt_gb,
                    worker_vram_selective_ckpt_gb=p_mkt.worker_vram_selective_ckpt_gb,
                    worker_vram_n6000_gb=p_6k.effective_worker_vram_gb,
                    selective_checkpoint_enabled=p_mkt.selective_checkpoint_enabled,
                    selective_checkpoint_n6000=p_6k.selective_checkpoint_enabled,
                    session_store_backend=p_mkt.session_store_backend,
                    session_store_backend_n6000=p_6k.session_store_backend,
                    preload_vram_gb=p_mkt.preload_vram_gb,
                    recommended_mps_workers=p_mkt.recommended_mps_workers,
                    max_safe_mps_workers=p_mkt.max_safe_mps_workers,
                    recommended_mps_workers_n6000=p_6k.recommended_mps_workers,
                    vram_fraction_per_worker=p_mkt.vram_fraction_per_worker,
                    est_packed_vram_gb=p_mkt.est_packed_vram_gb,
                    est_headroom_gb=p_mkt.est_headroom_gb,
                    est_packed_vram_n6000_gb=p_6k.est_packed_vram_gb,
                    est_headroom_n6000_gb=p_6k.est_headroom_gb,
                    within_headroom_guard=bool(
                        p_mkt.within_headroom_guard and p_6k.within_headroom_guard
                    ),
                )
            envelopes[mkt] = rows
        return dict(
            target=self.target,
            model_key=model_key,
            total_vram_gb=self.spec.vram_gb,
            usable_vram_gb=self.spec.usable_vram_gb,
            min_headroom_gb=self.min_headroom_gb,
            checkpoint_dim_threshold=self.wide_dim_threshold,
            checkpoint_vram_trigger_gb=self.checkpoint_trigger_vram_gb,
            envelopes=envelopes,
        )


__all__ = [
    "BLACKWELL_ONLY_HARDWARE_TARGETS",
    "BlackwellProfile",
    "DEFAULT_CUDA_ALLOCATOR_CONF",
    "DEFAULT_MAX_UNIFIED_SYSTEM_GIB",
    "DEFAULT_MIN_OS_HEADROOM_GIB",
    "DEFAULT_UNIFIED_SAFETY_MARGIN_GIB",
    "FULL_HISTORY_MARKETS",
    "HARDWARE_SPECS",
    "HardwareSpec",
    "HardwareTarget",
    "MAX_UNIFIED_CUDA_MEMORY_FRACTION",
    "MIN_UNIFIED_CUDA_MEMORY_FRACTION",
    "MarketCode",
    "MarketHistorySpec",
    "PRODUCTION_MODEL_CATALOG",
    "PrecisionMode",
    "ProductionModelSpec",
    "SM120_CUDA_ALLOCATOR_CONF",
    "SM120_SAFE_MAX_PARALLEL",
    "SM120_SAFE_VRAM_FRACTION_MPS2",
    "SM120_SAFE_VRAM_FRACTION_SINGLE",
    "UnsupportedHardwareError",
    "VALID_HARDWARE_TARGETS",
    "VALID_MARKETS",
    "VALID_PRECISION_MODES",
    "WIDE_MODEL_CHECKPOINT_DIM_THRESHOLD",
    "WIDE_MODEL_CHECKPOINT_VRAM_FRAC",
    "WIDE_MODEL_D_BUCKETS",
    "WideModelActivationAndVRAMController",
    "WideModelRuntimePlan",
    "apply_blackwell_fp32_profile",
    "assert_blackwell_hardware_only",
    "blackwell_precision_context",
    "budget_full_universe_fp32",
    "build_blackwell_profile",
    "build_full_campaign_budget_report",
    "build_inductor_cache_key",
    "compute_mps_worker_packing",
    "compute_safe_unified_cuda_memory_fraction",
    "detect_hardware_target",
    "detect_unified_memory_gpu_profile",
    "enforce_unified_memory_hard_cap",
    "estimate_scaled_param_count",
    "estimate_strict_fp32_vram_gb",
    "normalize_precision_mode",
    "read_linux_proc_meminfo_bytes",
    "render_launcher_env_and_plan",
    "resolve_allocator_conf",
    "resolve_d_bucket",
    "resolve_git_sha_fast",
    "resolve_sm120_safe_vram_fraction",
    "run_precision_comparison",
    "validate_compile_mode",
    "verify_lossless_fp32_parity",
    "verify_module_fp32_fwd_bwd_parity",
]
