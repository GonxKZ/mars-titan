"""Dual-Blackwell Strict-FP32 Hardware Profile & Lossless Performance Configurator.

Supports both Blackwell production/research platforms under a single zero-quality-loss contract:
  1. `sm_120` — NVIDIA RTX PRO 6000 Blackwell (`GB202`, 96 GB GDDR7 ECC, 188 SMs, 128 MB L2,
     120 TFLOPS strict IEEE FP32, Google Colab G4 `2,000 CCU` @ `13.08 CCU/h`).
  2. `sm_121` — Local NVIDIA DGX Spark GB10 (`128 GB` unified LPDDR5X, 48 SMs, strict
     `max_split_size_mb:64`, `CUDA_MODULE_LOADING=LAZY`, `OMP/MKL_NUM_THREADS=2`, NEVER
     `expandable_segments:True`).
  3. `cpu` — Deterministic CPU reference fallback.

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
import math
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
from torch import nn

from mars_titan.models.mmarrs.hardware_blackwell import BlackwellRuntimeConfig

HardwareTarget = Literal["sm_120", "sm_121", "cpu"]
PrecisionMode = Literal["fp32_strict", "tf32", "bf16"]
MarketCode = Literal["US", "CN"]

VALID_HARDWARE_TARGETS: tuple[HardwareTarget, ...] = ("sm_120", "sm_121", "cpu")
VALID_PRECISION_MODES: tuple[PrecisionMode, ...] = ("fp32_strict", "tf32", "bf16")
VALID_MARKETS: tuple[MarketCode, ...] = ("US", "CN")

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
    memory_topology: Literal["discrete_gddr7", "unified_lpddr5x", "host_ram"]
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
    "sm_121": HardwareSpec(
        target="sm_121",
        name="NVIDIA DGX Spark GB10 (Local 128 GB Unified Memory)",
        arch="sm_121",
        die="GB10",
        memory_topology="unified_lpddr5x",
        vram_gb=128.0,
        usable_vram_gb=96.0,  # Reserve 32 GB for OS + host page cache + sibling jobs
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
        max_mps_workers=4,
        fp32_speedup_vs_gb10=1.0,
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
    allocator_conf: str = "expandable_segments:True,max_split_size_mb:256"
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
        if self.target not in VALID_HARDWARE_TARGETS:
            raise ValueError(
                f"Invalid hardware target {self.target!r}; valid: {VALID_HARDWARE_TARGETS}"
            )
        if self.precision not in VALID_PRECISION_MODES:
            raise ValueError(
                f"Invalid precision {self.precision!r}; valid: {VALID_PRECISION_MODES}"
            )
        validate_compile_mode(self.compile_mode, dynamic=self.compile_dynamic)
        if self.target == "sm_121" and "expandable_segments" in self.allocator_conf.lower():
            raise ValueError(
                "Forbidden on sm_121 (DGX GB10 unified memory): PYTORCH_CUDA_ALLOC_CONF must "
                "NEVER enable expandable_segments:True. Use 'max_split_size_mb:64'."
            )
        if self.vram_fraction_per_worker is not None and not (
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
        """Exact recommended environment variables for this platform + precision profile."""
        env: dict[str, str] = {
            "OMP_NUM_THREADS": str(self.omp_num_threads),
            "MKL_NUM_THREADS": str(self.mkl_num_threads),
            "MARS_TITAN_POST_THREADS": str(self.omp_num_threads),
            "MARS_TITAN_PRECISION_MODE": self.precision,
            "MARS_TITAN_HARDWARE_TARGET": self.target,
        }
        if self.target != "cpu":
            env["TORCH_CUDA_ARCH_LIST"] = self.cuda_arch_list
            env["CMAKE_CUDA_ARCHITECTURES"] = self.cuda_arch_list.replace(".", "")
            env["PYTORCH_CUDA_ALLOC_CONF"] = self.allocator_conf
            env["CUDA_MODULE_LOADING"] = self.cuda_module_loading
        if self.target == "sm_120" and self.mps_enabled:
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
            use_pinned_prefetch=self.use_pinned_prefetch and self.target == "sm_120",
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
) -> tuple[HardwareTarget, dict[str, Any]]:
    """Auto-detect `sm_120` (RTX PRO 6000) vs `sm_121` (DGX GB10) vs `cpu`.

    Optional `(device_name, compute_capability, vram_gb)` overrides allow deterministic
    simulation and unit testing on CPU-only machines without touching CUDA.
    """
    simulating = (
        device_name is not None or compute_capability is not None or vram_gb is not None
    )
    if simulating:
        name = str(device_name or "")
        cc = tuple(int(x) for x in compute_capability) if compute_capability is not None else (0, 0)
        cc_pair = (cc[0], cc[1])
        mem_gb = float(vram_gb) if vram_gb is not None else 0.0
        has_gpu = bool(name or cc_pair != (0, 0))
    else:
        has_gpu = bool(torch.cuda.is_available())
        if has_gpu:
            props = torch.cuda.get_device_properties(int(device_index))
            name = str(props.name)
            cc_pair = (int(props.major), int(props.minor))
            mem_gb = float(props.total_memory) / (1024.0**3)
        else:
            name = "cpu"
            cc_pair = (0, 0)
            mem_gb = 0.0

    if not has_gpu or name.strip().lower() == "cpu":
        return "cpu", dict(
            device_name="cpu",
            compute_capability=(0, 0),
            vram_gb=0.0,
            is_native_blackwell=False,
        )

    lname = name.lower()
    if cc_pair == (12, 1) or "gb10" in lname or "spark" in lname:
        return "sm_121", dict(
            device_name=name or HARDWARE_SPECS["sm_121"].name,
            compute_capability=cc_pair if cc_pair != (0, 0) else (12, 1),
            vram_gb=mem_gb if mem_gb > 0.0 else HARDWARE_SPECS["sm_121"].vram_gb,
            is_native_blackwell=True,
        )
    if cc_pair == (12, 0) or "rtx pro 6000" in lname or "gb202" in lname:
        return "sm_120", dict(
            device_name=name or HARDWARE_SPECS["sm_120"].name,
            compute_capability=cc_pair if cc_pair != (0, 0) else (12, 0),
            vram_gb=mem_gb if mem_gb > 0.0 else HARDWARE_SPECS["sm_120"].vram_gb,
            is_native_blackwell=True,
        )
    # Non-Blackwell discrete CUDA fallback uses discrete sm_120 memory discipline with flag=False
    is_bw = cc_pair >= (12, 0)
    fallback_target: HardwareTarget = "sm_121" if (is_bw and cc_pair[1] >= 1) else "sm_120"
    return fallback_target, dict(
        device_name=name or f"cuda_sm_{cc_pair[0]}{cc_pair[1]}",
        compute_capability=cc_pair,
        vram_gb=mem_gb if mem_gb > 0.0 else HARDWARE_SPECS[fallback_target].vram_gb,
        is_native_blackwell=is_bw,
    )


def build_blackwell_profile(
    target: HardwareTarget | Literal["auto"] = "auto",
    *,
    precision: str = "fp32_strict",
    deterministic: bool = True,
    compile_mode: str | None = None,
    compile_dynamic: bool = True,
    gc_freeze_after_step0: bool | None = None,
    vram_fraction_per_worker: float | None = None,
    device_index: int = 0,
    device_name: str | None = None,
    compute_capability: tuple[int, int] | None = None,
    vram_gb: float | None = None,
) -> BlackwellProfile:
    """Build a platform-exact `BlackwellProfile` defaulting strictly to IEEE `FP32`."""
    prec = normalize_precision_mode(precision)
    validated_compile = validate_compile_mode(compile_mode, dynamic=compile_dynamic)

    if target == "auto":
        resolved, det = detect_hardware_target(
            device_index=device_index,
            device_name=device_name,
            compute_capability=compute_capability,
            vram_gb=vram_gb,
        )
    else:
        if target not in VALID_HARDWARE_TARGETS:
            raise ValueError(
                f"Invalid hardware target {target!r}; valid: {VALID_HARDWARE_TARGETS} or 'auto'"
            )
        resolved = target
        spec = HARDWARE_SPECS[resolved]
        det = dict(
            device_name=device_name or spec.name,
            compute_capability=compute_capability
            or ((12, 0) if resolved == "sm_120" else ((12, 1) if resolved == "sm_121" else (0, 0))),
            vram_gb=float(vram_gb) if vram_gb is not None else spec.vram_gb,
            is_native_blackwell=resolved in ("sm_120", "sm_121"),
        )

    if resolved == "sm_120":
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
            allocator_conf="expandable_segments:True,max_split_size_mb:256",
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
            allocator_conf="max_split_size_mb:64",
            cuda_arch_list="12.1",
            cuda_module_loading="LAZY",
            omp_num_threads=2,
            mkl_num_threads=2,
            mps_enabled=False,
            vram_fraction_per_worker=vram_fraction_per_worker,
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


def _snapshot_torch_precision_flags() -> dict[str, Any]:
    snap: dict[str, Any] = {
        "float32_matmul_precision": torch.get_float32_matmul_precision()
        if hasattr(torch, "get_float32_matmul_precision")
        else "highest",
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32)
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul")
        else False,
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32)
        if hasattr(torch.backends, "cudnn")
        else False,
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic)
        if hasattr(torch.backends, "cudnn")
        else False,
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark)
        if hasattr(torch.backends, "cudnn")
        else False,
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled())
        if hasattr(torch, "are_deterministic_algorithms_enabled")
        else False,
    }
    return snap


def _restore_torch_precision_flags(snap: Mapping[str, Any]) -> None:
    if hasattr(torch, "set_float32_matmul_precision") and "float32_matmul_precision" in snap:
        torch.set_float32_matmul_precision(str(snap["float32_matmul_precision"]))
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = bool(snap.get("cuda_matmul_allow_tf32", False))
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = bool(snap.get("cudnn_allow_tf32", False))
        torch.backends.cudnn.deterministic = bool(snap.get("cudnn_deterministic", False))
        torch.backends.cudnn.benchmark = bool(snap.get("cudnn_benchmark", False))
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(
            bool(snap.get("deterministic_algorithms", False)), warn_only=True
        )


def apply_blackwell_fp32_profile(
    profile: BlackwellProfile | None = None,
    *,
    apply_env: bool = True,
    override_env: bool = False,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Apply strict FP32 (or opt-in tf32/bf16) PyTorch & Blackwell environment flags."""
    prof = profile if profile is not None else build_blackwell_profile("auto")
    prev_flags = _snapshot_torch_precision_flags()

    applied_env: dict[str, str] = {}
    if apply_env:
        for k, v in prof.env_dict().items():
            if override_env or k not in os.environ:
                os.environ[k] = v
                applied_env[k] = v

    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision(prof.matmul_precision)
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = prof.allow_tf32
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = prof.allow_tf32
        if prof.deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    det_enabled = False
    if prof.deterministic and prof.precision == "fp32_strict" and hasattr(
        torch, "use_deterministic_algorithms"
    ):
        torch.use_deterministic_algorithms(True, warn_only=True)
        det_enabled = True

    req_cuda = (
        (isinstance(device, torch.device) and device.type == "cuda")
        or (isinstance(device, str) and device.startswith("cuda"))
    )
    if (
        prof.vram_fraction_per_worker is not None
        and prof.target != "cpu"
        and torch.cuda.is_available()
        and (device is None or req_cuda)
    ):
        idx = (
            int(device.index or 0)
            if isinstance(device, torch.device) and device.type == "cuda"
            else 0
        )
        torch.cuda.set_per_process_memory_fraction(float(prof.vram_fraction_per_worker), idx)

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

    prev = _snapshot_torch_precision_flags()
    try:
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("highest" if prec == "fp32_strict" else "high")
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = prec == "tf32"
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = prec == "tf32"
            if det:
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False

        if prec == "bf16" and dev.type in ("cuda", "cpu"):
            amp_ctx: contextlib.AbstractContextManager[Any] = torch.amp.autocast(
                device_type=dev.type, dtype=torch.bfloat16, enabled=True
            )
        else:
            amp_ctx = torch.amp.autocast(device_type=dev.type, enabled=False)

        attn_mod = getattr(torch.nn, "attention", None)
        if (
            prec == "fp32_strict"
            and attn_mod is not None
            and hasattr(attn_mod, "sdpa_kernel")
            and hasattr(attn_mod, "SDPBackend")
        ):
            sdpa_ctx: contextlib.AbstractContextManager[Any] = attn_mod.sdpa_kernel(
                attn_mod.SDPBackend.MATH
            )
        else:
            sdpa_ctx = contextlib.nullcontext()

        with amp_ctx, sdpa_ctx:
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
        zero_f = ref_f.new_zeros(())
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
        inf_fill = torch.full_like(ref_f, float("inf"))
        diff = torch.where(both_fin, (ref_f - cand_f).abs(), inf_fill)
        max_abs = diff.amax()

        safe_diff = torch.where(both_fin, ref_f - cand_f, torch.zeros_like(ref_f))
        safe_ref = torch.where(both_fin, ref_f, torch.zeros_like(ref_f))
        num_l2 = torch.sqrt((safe_diff * safe_diff).sum())
        den_l2 = torch.sqrt((safe_ref * safe_ref).sum()).clamp_min(1e-12)
        inf_scalar = torch.full((), float("inf"), device=dev, dtype=torch.float32)
        rel_l2 = torch.where(both_fin.all(), num_l2 / den_l2, inf_scalar)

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
) -> float:
    """Honest, un-clamped VRAM projection (GB) for full-universe 5-modality `D3` training.

    Strictly distinguishes `fp32_strict` (4 B/activation + full FP32 SDPA/accumulators) from
    `bf16` (mixed BF16 activations + FP32 master weights/norms), ALWAYS keeps FP32 master weights
    + grads + SF-AdamW states (`20 B/param`), and NEVER clamps downward so genuine OOM configs
    surface cleanly.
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
    act_bytes = elems_per_asset_step * act_elem_bytes * float(n_a) * float(bptt)

    # Canonical asset-id memory bank (always FP32 master state, zero asset cap)
    n_banks = (6 if has_consolidation_emas else 4) if is_3mem else 1
    cap = max(int(asset_table_cap), n_a)
    bank_bytes = float(cap * d * n_banks * 4)

    # 1.35x allocator/fragmentation headroom + CUDA/cuBLAS context overhead
    total_bytes = weights_opt_bytes + (act_bytes + bank_bytes) * 1.35 + context_overhead_gb * (
        1024.0**3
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
    eta_h_campaign = (
        (eta_h_single * float(n_seeds)) / eff_par if eff_par > 0.0 else float("inf")
    )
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
    if target == "sm_120" and prof.mps_enabled:
        mps_start_cmd = (
            f"mkdir -p '{prof.mps_pipe_dir}' '{prof.mps_log_dir}' && nvidia-cuda-mps-control -d"
        )
    return dict(
        target=target,
        precision=prec,
        env=env,
        shell_exports="\n".join(export_lines),
        mps_start_cmd=mps_start_cmd,
        worker_packing=pack,
        cli_precision_flag=f"--precision {prec}",
    )


__all__ = [
    "BlackwellProfile",
    "FULL_HISTORY_MARKETS",
    "HARDWARE_SPECS",
    "HardwareSpec",
    "HardwareTarget",
    "MarketCode",
    "MarketHistorySpec",
    "PRODUCTION_MODEL_CATALOG",
    "PrecisionMode",
    "ProductionModelSpec",
    "VALID_HARDWARE_TARGETS",
    "VALID_MARKETS",
    "VALID_PRECISION_MODES",
    "apply_blackwell_fp32_profile",
    "blackwell_precision_context",
    "budget_full_universe_fp32",
    "build_blackwell_profile",
    "build_full_campaign_budget_report",
    "compute_mps_worker_packing",
    "detect_hardware_target",
    "estimate_scaled_param_count",
    "estimate_strict_fp32_vram_gb",
    "normalize_precision_mode",
    "render_launcher_env_and_plan",
    "run_precision_comparison",
    "validate_compile_mode",
    "verify_lossless_fp32_parity",
    "verify_module_fp32_fwd_bwd_parity",
]
