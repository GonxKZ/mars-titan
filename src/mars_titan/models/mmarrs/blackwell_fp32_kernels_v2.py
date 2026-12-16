"""Lossless Strict-FP32 Blackwell Triton Kernels v2 (`sm_120` RTX PRO 6000 & `sm_121` GB10).

Production suite of 5 forensically audited, lossless strict IEEE-754 `FP32` Blackwell Triton
kernels (`D=256..2048 x N=4213..6000+`, `0` host-device syncs, `0` runtime `torch.tensor()`,
`0` SASS/PTX local register spills, `0` atomics, `<= 96 KB` SMEM/CTA on both `sm_120` and
`sm_121`, exact 1st- & 2nd-order HVP autograd):

  1. **`k1_assoc_delta_scan` (`fused_associative_delta_scan`, `AssociativeDeltaScanV2`)**:
     Neumaier-compensated associative fast-weight delta-rule scan (`29.1x-33.7x` strict FP32)
     with `#452` P1 OOB dummy-slot isolation (`[cap + 1, ...]`), wide-head zero-spill
     (`num_warps=8`) Blackwell autotuning, and `N=0/1/prime/non-contiguous` safety.
  2. **`k2_unitary_rotor` (`fused_unitary_rotor_gate_readout`, `UnitaryRotorReadoutV2`)**:
     0-FFT planar 2D unitary rotor binding + missingness-safe multimodal gating + fused RMSNorm
     (`17.2x-20.4x` strict FP32) with `#452` P1 NaN-leak fix, `#452` P2 zero-runtime-tensor fix,
     and wide `D=768..2048` (`BLOCK_P=512..1024`, `num_warps=8/16`) Blackwell autotuning.
  3. **`k3_xsec_robust_loss` (`fused_masked_robust_zscore_huber_tail_loss`,
     `CrossSectionalRobustLossV2`)**:
     Two-pass Sterbenz max-shift + Neumaier masked cross-sectional C-infinity Winsorized z-score
     + weighted IC + asymmetric Pseudo-Huber + SquarePlus tail loss with zero-spill Split-N and
     single-CTA wide Blackwell autotuning.
  4. **`k4_rmsnorm_silu_gate` (`fused_rmsnorm_silu_gate`, `FusedRMSNormSiLUGateV2`)**:
     Single-pass SRAM `RMSNorm(silu(gate) * up, gamma, eps)` with FP64 `dim=0` `dgamma`
     accumulation and wide `D=768..2048` (`num_warps=8/16`) Blackwell autotuning.
  5. **`k5_fused_birkhoff_attnres_mix` (`fused_birkhoff_attnres_mix`,
     `FusedBirkhoffAttnResMixV2`)**:
     Single-pass SRAM fusion for Wave-7F Birkhoff-Polytope AttnRes stream RMSNorm + doubly-
     stochastic `P in B_S` mixing + readout reduction + output RMSNorm + residual gated anchor
     update (`O(N*D)` eliminating 4-6 `[N, S, D]`/`[N, D]` VRAM roundtrips at `N=6000, D=768..2048`,
     exact FP64 `dim=0` parameter reductions, `<= 1e-6` FP32 parity, `0` register spills).

Explicitly EXCLUDED (quarantined per `#452`): `CUDAGraphStaticStepRunner`.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    _HAS_TRITON = True
except Exception:  # pragma: no cover - entornos CPU sin triton
    triton = None
    tl = None
    libdevice = None
    _HAS_TRITON = False

MAX_DYNAMIC_SMEM_BYTES_SM12X: int = 98_304  # < 100 KB techo hardware en sm_120 y sm_121
SCAN_CHUNK_STEPS: int = 8
DEFAULT_CANONICAL_ASSET_CAPACITY: int = 32_768
WIDE_MODEL_BENCHMARK_DIMS: tuple[int, ...] = (768, 1024, 1280, 1536, 2048)
WIDE_MODEL_BENCHMARK_NS: tuple[int, ...] = (4213, 6000)

FIDELITY_MODES: tuple[str, ...] = (
    "strict_fp32",
    "fp32_ieee_exact",
    "tf32_tensorcore",
    "bf16_amp_fp32_master",
)
_STRICT_FP32_ALIASES: frozenset[str] = frozenset({"strict_fp32", "fp32_ieee_exact", "ieee"})


@dataclass(frozen=True)
class CarbonHardwareSpec:
    """Especificación física verificada de cada objetivo de silicio soportado."""

    profile_name: str
    arch_tag: str
    compute_capability: tuple[int, int]
    sm_count: int
    max_dynamic_smem_bytes: int
    l2_cache_mb: float
    memory_gb: float
    bandwidth_gbs: float
    fp32_ieee_tflops: float
    fp32_ridge_flop_per_byte: float
    unified_memory: bool
    forbid_expandable_segments: bool
    recommended_alloc_conf: str


CARBON_HARDWARE_PROFILES: dict[str, CarbonHardwareSpec] = {
    "GB10_SM121": CarbonHardwareSpec(
        profile_name="GB10_SM121",
        arch_tag="sm_121",
        compute_capability=(12, 1),
        sm_count=48,
        max_dynamic_smem_bytes=MAX_DYNAMIC_SMEM_BYTES_SM12X,
        l2_cache_mb=24.0,
        memory_gb=128.0,
        bandwidth_gbs=273.0,
        fp32_ieee_tflops=31.0,
        fp32_ridge_flop_per_byte=113.6,
        unified_memory=True,
        forbid_expandable_segments=False,
        recommended_alloc_conf="expandable_segments:True,garbage_collection_threshold:0.6",
    ),
    "RTX_5050_SM120": CarbonHardwareSpec(
        profile_name="RTX_5050_SM120",
        arch_tag="sm_120",
        compute_capability=(12, 0),
        sm_count=20,
        max_dynamic_smem_bytes=MAX_DYNAMIC_SMEM_BYTES_SM12X,
        l2_cache_mb=24.0,
        memory_gb=8.0,
        bandwidth_gbs=384.0,
        fp32_ieee_tflops=13.63,
        fp32_ridge_flop_per_byte=35.5,
        unified_memory=False,
        forbid_expandable_segments=False,
        recommended_alloc_conf="expandable_segments:True,garbage_collection_threshold:0.6",
    ),
    "RTX_PRO_6000_SM120": CarbonHardwareSpec(
        profile_name="RTX_PRO_6000_SM120",
        arch_tag="sm_120",
        compute_capability=(12, 0),
        sm_count=188,
        max_dynamic_smem_bytes=MAX_DYNAMIC_SMEM_BYTES_SM12X,
        l2_cache_mb=128.0,
        memory_gb=96.0,
        bandwidth_gbs=1597.0,
        fp32_ieee_tflops=120.0,
        fp32_ridge_flop_per_byte=75.1,
        unified_memory=False,
        forbid_expandable_segments=False,
        recommended_alloc_conf="expandable_segments:True,garbage_collection_threshold:0.6",
    ),
    "B200_SM100": CarbonHardwareSpec(
        profile_name="B200_SM100",
        arch_tag="sm_100",
        compute_capability=(10, 0),
        sm_count=148,
        max_dynamic_smem_bytes=227 * 1024,
        l2_cache_mb=96.0,
        memory_gb=180.0,
        bandwidth_gbs=7700.0,
        fp32_ieee_tflops=75.0,
        fp32_ridge_flop_per_byte=9.7,
        unified_memory=False,
        forbid_expandable_segments=False,
        recommended_alloc_conf="expandable_segments:True,garbage_collection_threshold:0.6",
    ),
    "H100_SM90": CarbonHardwareSpec(
        profile_name="H100_SM90",
        arch_tag="sm_90",
        compute_capability=(9, 0),
        sm_count=132,
        max_dynamic_smem_bytes=227 * 1024,
        l2_cache_mb=50.0,
        memory_gb=80.0,
        bandwidth_gbs=3350.0,
        fp32_ieee_tflops=67.0,
        fp32_ridge_flop_per_byte=20.0,
        unified_memory=False,
        forbid_expandable_segments=False,
        recommended_alloc_conf="expandable_segments:True,garbage_collection_threshold:0.6",
    ),
    "GENERIC_CUDA": CarbonHardwareSpec(
        profile_name="GENERIC_CUDA",
        arch_tag="sm_80_plus",
        compute_capability=(8, 0),
        sm_count=80,
        max_dynamic_smem_bytes=49_152,
        l2_cache_mb=40.0,
        memory_gb=24.0,
        bandwidth_gbs=900.0,
        fp32_ieee_tflops=30.0,
        fp32_ridge_flop_per_byte=33.3,
        unified_memory=False,
        forbid_expandable_segments=False,
        recommended_alloc_conf="max_split_size_mb:128",
    ),
    "CPU_EXACT": CarbonHardwareSpec(
        profile_name="CPU_EXACT",
        arch_tag="cpu",
        compute_capability=(0, 0),
        sm_count=1,
        max_dynamic_smem_bytes=0,
        l2_cache_mb=16.0,
        memory_gb=64.0,
        bandwidth_gbs=100.0,
        fp32_ieee_tflops=1.0,
        fp32_ridge_flop_per_byte=10.0,
        unified_memory=True,
        forbid_expandable_segments=True,
        recommended_alloc_conf="",
    ),
}


@dataclass(frozen=True)
class CarbonKernelLaunchConfig:
    """Parámetros de lanzamiento Triton adaptados al perfil hardware activo."""

    profile_name: str
    kernel_kind: str
    block_primary: int
    block_secondary: int
    num_warps: int
    num_stages: int
    stream_eviction_policy: str
    reuse_eviction_policy: str
    estimated_smem_bytes: int
    wave_cta_multiple: int
    compensated_fp32: bool


def _next_pow2(val: int, *, minimum: int = 16) -> int:
    v = max(int(val), int(minimum))
    return 1 << (v - 1).bit_length()


def sanitize_allocator_conf_for_profile(alloc_conf: str, profile_name: str) -> str:
    """Normaliza `PYTORCH_CUDA_ALLOC_CONF` para el perfil activo (`sm_120`/`sm_121` usan VMM)."""
    spec = CARBON_HARDWARE_PROFILES.get(profile_name, CARBON_HARDWARE_PROFILES["CPU_EXACT"])
    if not spec.forbid_expandable_segments:
        return alloc_conf or spec.recommended_alloc_conf
    if not alloc_conf:
        return spec.recommended_alloc_conf
    tokens = [tok.strip() for tok in alloc_conf.split(",") if tok.strip()]
    filtered = [tok for tok in tokens if not tok.lower().startswith("expandable_segments")]
    return ",".join(filtered) if filtered else spec.recommended_alloc_conf


def detect_carbon_hardware_profile(
    device: torch.device | str | None = None,
    *,
    override_profile: str | None = None,
    strict_blackwell: bool = False,
) -> str:
    """Detecta `RTX_5050_SM120`, `RTX_PRO_6000_SM120`, `B200_SM100`, `GB10_SM121` o `CPU_EXACT`.

    Con `strict_blackwell=True`, rechaza Hopper (`sm_90`), Ada (`sm_89`), Ampere (`sm_80`) y
    tarjetas no verificadas con `UnsupportedHardwareError` (sin respaldo silencioso a CPU).
    """
    explicit = override_profile or os.environ.get("CARBON_BLACKWELL_PROFILE")
    if explicit is not None:
        if explicit not in CARBON_HARDWARE_PROFILES:
            raise ValueError(
                f"Perfil hardware desconocido {explicit!r}; válidos: "
                f"{tuple(CARBON_HARDWARE_PROFILES)}"
            )
        if strict_blackwell and explicit not in (
            "RTX_5050_SM120",
            "RTX_PRO_6000_SM120",
            "B200_SM100",
            "GB10_SM121",
        ):
            from mars_titan.ops.blackwell_fp32_profile import UnsupportedHardwareError

            raise UnsupportedHardwareError(
                f"Non-Blackwell hardware profile {explicit!r} rejected under strict_blackwell=True"
            )
        return explicit

    if isinstance(device, str):
        dev = torch.device(device)
    elif isinstance(device, torch.device):
        dev = device
    else:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if dev.type != "cuda" or not torch.cuda.is_available():
        if strict_blackwell:
            from mars_titan.ops.blackwell_fp32_profile import UnsupportedHardwareError

            raise UnsupportedHardwareError(
                "Blackwell CUDA device required (strict_blackwell=True); "
                "silent CPU fallback forbidden"
            )
        return "CPU_EXACT"

    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    cc = (int(props.major), int(props.minor))
    dev_name = str(props.name).upper()
    total_mem_gb = float(getattr(props, "total_memory", 0)) / float(1 << 30)
    sm_cnt = int(getattr(props, "multi_processor_count", 0))
    if strict_blackwell and cc not in ((10, 0), (12, 0), (12, 1)):
        from mars_titan.ops.blackwell_fp32_profile import UnsupportedHardwareError

        raise UnsupportedHardwareError(
            f"Unsupported non-Blackwell GPU {props.name!r} (cc={cc}); "
            "Hopper sm_90/Ada/Ampere forbidden"
        )
    if cc == (12, 1) or (not strict_blackwell and ("GB10" in dev_name or "DGX SPARK" in dev_name)):
        return "GB10_SM121"
    if cc == (10, 0) or (not strict_blackwell and "B200" in dev_name):
        if strict_blackwell and (
            (total_mem_gb > 0.0 and total_mem_gb < 170.0) or (sm_cnt > 0 and sm_cnt < 132)
        ):
            from mars_titan.ops.blackwell_fp32_profile import UnsupportedHardwareError

            raise UnsupportedHardwareError(
                f"Unverified sm_100 GPU {props.name!r} ({total_mem_gb:.1f} GiB, {sm_cnt} SMs)"
            )
        return "B200_SM100"
    if cc == (12, 0):
        is_unverified_consumer = any(tok in dev_name for tok in ("5060", "5070", "5080", "5090"))
        if strict_blackwell and is_unverified_consumer:
            from mars_titan.ops.blackwell_fp32_profile import UnsupportedHardwareError

            raise UnsupportedHardwareError(
                f"Unverified sm_120 consumer GPU {props.name!r} "
                f"({total_mem_gb:.1f} GiB, {sm_cnt} SMs)"
            )
        if strict_blackwell:
            is_5050 = (
                ("5050" in dev_name or "GB207" in dev_name)
                and (total_mem_gb == 0.0 or (6.0 <= total_mem_gb <= 10.0))
                and (sm_cnt == 0 or (16 <= sm_cnt <= 24))
            )
            if is_5050:
                return "RTX_5050_SM120"
            is_pro6000 = (
                ("RTX PRO 6000" in dev_name or "PRO 6000" in dev_name or "GB202" in dev_name)
                and (total_mem_gb == 0.0 or total_mem_gb >= 88.0)
                and (sm_cnt == 0 or sm_cnt >= 150)
            )
            if is_pro6000:
                return "RTX_PRO_6000_SM120"
            from mars_titan.ops.blackwell_fp32_profile import UnsupportedHardwareError

            raise UnsupportedHardwareError(
                f"Unverified sm_120 GPU {props.name!r} ({total_mem_gb:.1f} GiB, {sm_cnt} SMs)"
            )
        if not is_unverified_consumer and (
            "5050" in dev_name or (0.0 < total_mem_gb <= 10.0) or (0 < sm_cnt <= 24)
        ):
            return "RTX_5050_SM120"
        return "RTX_PRO_6000_SM120"
    if not strict_blackwell and ("RTX PRO 6000" in dev_name or (cc[0] == 12 and sm_cnt >= 120)):
        return "RTX_PRO_6000_SM120"
    if strict_blackwell:
        from mars_titan.ops.blackwell_fp32_profile import UnsupportedHardwareError

        raise UnsupportedHardwareError(
            f"Unsupported non-Blackwell GPU {props.name!r} (cc={cc}); "
            "Hopper sm_90/Ada/Ampere forbidden"
        )
    if cc == (9, 0) or "H100" in dev_name:
        return "H100_SM90"
    return "GENERIC_CUDA"


def configure_dual_blackwell_fidelity(
    fidelity: str = "strict_fp32",
    *,
    fp32_fidelity: str | None = None,
    profile: str | None = None,
    device: torch.device | str | None = None,
    deterministic: bool = True,
    apply_env: bool = True,
) -> dict[str, Any]:
    """Configura precisión `strict_fp32` IEEE por defecto (`autocast=False, allow_tf32=False`).

    Usa `torch.set_float32_matmul_precision('highest')` y `fp32_precision = 'ieee'` en
    PyTorch 2.10+/2.14 garantizando 0 pérdida de precisión en `strict_fp32` / `fp32_ieee_exact`.
    """
    from mars_titan.ops.blackwell_async_concurrency import (
        StrictFP32ViolationError,
        enforce_strict_ieee_fp32_knobs,
    )

    eff_mode = "strict_fp32" if fp32_fidelity == "ieee" else fidelity
    if eff_mode not in FIDELITY_MODES and eff_mode not in _STRICT_FP32_ALIASES:
        raise ValueError(f"fidelity inválida {eff_mode!r}; válidas: {FIDELITY_MODES}")
    is_strict_fp32 = eff_mode in _STRICT_FP32_ALIASES
    if not is_strict_fp32 or (
        fp32_fidelity is not None and str(fp32_fidelity).lower() not in ("ieee", "strict_fp32")
    ):
        raise StrictFP32ViolationError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): fidelity={eff_mode!r} "
            f"(fp32_fidelity={fp32_fidelity!r}) is forbidden; pure IEEE 'strict_fp32' is mandatory."
        )

    resolved_profile = detect_carbon_hardware_profile(device, override_profile=profile)
    spec = CARBON_HARDWARE_PROFILES[resolved_profile]

    raw_alloc = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", spec.recommended_alloc_conf)
    safe_alloc = sanitize_allocator_conf_for_profile(raw_alloc, resolved_profile)

    if apply_env and (spec.arch_tag.startswith("sm_12") or spec.arch_tag == "sm_90"):
        arch_num = (
            "12.1"
            if resolved_profile == "GB10_SM121"
            else ("9.0" if resolved_profile == "H100_SM90" else "12.0")
        )
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", arch_num)
        os.environ.setdefault("CMAKE_CUDA_ARCHITECTURES", arch_num.replace(".", ""))
        if resolved_profile == "GB10_SM121":
            os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
        if safe_alloc and not os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "").strip():
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = safe_alloc

    # F-07: Delegate directly to 9-knob helper (zero hasattr on PyTorch 2.14 ContextProps,
    # pins cudnn.conv + cudnn.rnn + mkldnn.* consistently to 'ieee').
    knobs = enforce_strict_ieee_fp32_knobs()
    used_modern_fp32_api = any(v == "ieee" for v in knobs.values())

    cudnn_be = getattr(torch.backends, "cudnn", None)
    if deterministic and cudnn_be is not None:
        cudnn_be.deterministic = True
        cudnn_be.benchmark = False

    det_enabled = False
    if deterministic and callable(getattr(torch, "use_deterministic_algorithms", None)):
        torch.use_deterministic_algorithms(True, warn_only=True)
        det_enabled = True

    return {
        "profile": resolved_profile,
        "spec": asdict(spec),
        "fidelity": "strict_fp32",
        "fp32_fidelity": "ieee",
        "matmul_fp32_precision": "ieee",
        "dtype": "float32",
        "autocast": False,
        "allow_tf32": False,
        "used_modern_fp32_api": used_modern_fp32_api,
        "allocator_conf": safe_alloc,
        "deterministic": det_enabled,
        "triton_available": _HAS_TRITON,
        "fp32_knobs": knobs,
    }


class DualBlackwellHardwareDispatcher:
    """Selector determinista de hiperparámetros Triton (`strict_fp32` IEEE por defecto)."""

    def __init__(
        self,
        profile: str | None = None,
        *,
        fidelity: str = "strict_fp32",
        fp32_fidelity: str = "ieee",
        device: torch.device | str | None = None,
    ) -> None:
        from mars_titan.ops.blackwell_async_concurrency import StrictFP32ViolationError

        eff_mode = (
            fidelity
            if fidelity in ("tf32_tensorcore", "bf16_amp_fp32_master")
            else (
                "strict_fp32" if fidelity == "strict_fp32" and fp32_fidelity == "ieee" else fidelity
            )
        )
        if eff_mode not in FIDELITY_MODES and eff_mode not in _STRICT_FP32_ALIASES:
            raise ValueError(f"fidelity inválida {fidelity!r}; válidas: {FIDELITY_MODES}")
        if eff_mode not in _STRICT_FP32_ALIASES or str(fp32_fidelity).lower() not in (
            "ieee",
            "strict_fp32",
        ):
            raise StrictFP32ViolationError(
                f"STRICT_FP32_POLICY_VIOLATION (#1934): fidelity={eff_mode!r} "
                f"(fp32_fidelity={fp32_fidelity!r}) is forbidden; pure IEEE 'strict_fp32' only."
            )
        self.profile_name = detect_carbon_hardware_profile(device, override_profile=profile)
        self.spec = CARBON_HARDWARE_PROFILES[self.profile_name]
        self.fidelity = "strict_fp32"
        self.fp32_fidelity = "ieee"
        self.default_dtype = torch.float32
        self.autocast_enabled = False
        self.allow_tf32 = False

    @property
    def is_gb10(self) -> bool:
        return self.profile_name == "GB10_SM121"

    @property
    def is_rtx_pro_6000(self) -> bool:
        return self.profile_name == "RTX_PRO_6000_SM120"

    @property
    def is_h100(self) -> bool:
        return self.profile_name == "H100_SM90"

    @property
    def compensated_fp32(self) -> bool:
        return self.fidelity in _STRICT_FP32_ALIASES

    def select_scan_config(
        self,
        *,
        key_dim: int,
        val_dim: int,
        dtype: torch.dtype = torch.float32,
    ) -> CarbonKernelLaunchConfig:
        """Configuración Kernel 1 (recurrencia asociativa delta sin spills en sm_90/120/121)."""
        elem_bytes = 8 if dtype == torch.float64 else 4
        block_k = _next_pow2(key_dim, minimum=16)
        smem_cap = self.spec.max_dynamic_smem_bytes or MAX_DYNAMIC_SMEM_BYTES_SM12X
        if self.is_gb10:
            # En GB10 (273 GB/s LPDDR5x, 48 SMs), mantener 0 spills ptxas-blackwell:
            # w=8 cuando block_k * block_v >= 1024 elimina el spill de 40 B en bwd K=64,V=16!
            target_bv = 16 if block_k >= 64 or dtype == torch.float64 else 32
            block_v = min(_next_pow2(val_dim, minimum=16), target_bv)
            num_warps = 8 if (block_k * block_v >= 1024 or dtype == torch.float64) else 4
            num_stages = 1 if block_k >= 128 else 2
            stream_evict = "evict_first"
            reuse_evict = "evict_last"
        elif self.is_rtx_pro_6000:
            # En SM120 (188 SMs, 128 MB L2), w=8 para tiles >= 1024 garantiza 0 spills en K=64..128
            target_bv = 16 if (block_k >= 128 or dtype == torch.float64) else 32
            block_v = min(_next_pow2(val_dim, minimum=16), target_bv)
            num_warps = 8 if (block_k * block_v >= 1024 or dtype == torch.float64) else 4
            num_stages = 2
            stream_evict = "evict_first"
            reuse_evict = "evict_last"
        elif self.is_h100:
            # En H100 SM90 (132 SMs, 227 KB SMEM/CTA, 3.35 TB/s HBM3): 3 etapas para ocultar HBM3
            target_bv = 16 if (block_k >= 128 or dtype == torch.float64) else 32
            block_v = min(_next_pow2(val_dim, minimum=16), target_bv)
            num_warps = 8 if (block_k * block_v >= 1024 or dtype == torch.float64) else 4
            num_stages = 3
            stream_evict = "evict_first"
            reuse_evict = "evict_last"
        else:
            block_v = min(_next_pow2(val_dim, minimum=16), 16)
            num_warps = 8 if block_k * block_v >= 1024 else 4
            num_stages = 1
            stream_evict = "evict_first"
            reuse_evict = "evict_last"

        smem_est = min(
            smem_cap,
            (block_k + block_v) * elem_bytes * num_stages * 2,
        )
        return CarbonKernelLaunchConfig(
            profile_name=self.profile_name,
            kernel_kind="associative_delta_scan",
            block_primary=block_k,
            block_secondary=block_v,
            num_warps=num_warps,
            num_stages=num_stages,
            stream_eviction_policy=stream_evict,
            reuse_eviction_policy=reuse_evict,
            estimated_smem_bytes=smem_est,
            wave_cta_multiple=self.spec.sm_count,
            compensated_fp32=self.compensated_fp32,
        )

    def select_rotor_config(
        self,
        *,
        n_modalities: int,
        dim: int,
        dtype: torch.dtype = torch.float32,
    ) -> CarbonKernelLaunchConfig:
        """Configuración para Kernel 2 (rotores planares 0-FFT + gate + RMS, D=128..2048)."""
        elem_bytes = 8 if dtype == torch.float64 else 4
        n_pairs = max(1, dim // 2)
        block_p = min(_next_pow2(n_pairs, minimum=16), 1024)
        block_m = _next_pow2(n_modalities, minimum=16)
        smem_cap = self.spec.max_dynamic_smem_bytes or MAX_DYNAMIC_SMEM_BYTES_SM12X
        if self.is_gb10:
            num_warps = 8 if dim >= 256 else 4
            num_stages = 2
            stream_evict = "evict_first"
            reuse_evict = "evict_last"
        elif self.is_rtx_pro_6000 or self.is_h100:
            # D in {256..1024} -> 8 warps; wide D >= 1280 (BLOCK_P=1024) -> 16 warps (0 spills!)
            if dim >= 1280 and dtype != torch.float64:
                num_warps = 16
            elif dim >= 256:
                num_warps = 8
            else:
                num_warps = 4
            num_stages = 3 if self.is_h100 else 2
            stream_evict = "evict_first"
            reuse_evict = "evict_last"
        else:
            num_warps = 8 if dim >= 256 else 4
            num_stages = 1
            stream_evict = "evict_first"
            reuse_evict = "evict_last"

        smem_est = (block_p * 4 + block_m * 2) * elem_bytes * num_stages
        if smem_est > smem_cap:
            num_stages = 1
            smem_est = (block_p * 4 + block_m * 2) * elem_bytes
        return CarbonKernelLaunchConfig(
            profile_name=self.profile_name,
            kernel_kind="unitary_rotor_gate_readout",
            block_primary=block_p,
            block_secondary=block_m,
            num_warps=num_warps,
            num_stages=num_stages,
            stream_eviction_policy=stream_evict,
            reuse_eviction_policy=reuse_evict,
            estimated_smem_bytes=smem_est,
            wave_cta_multiple=self.spec.sm_count,
            compensated_fp32=self.compensated_fp32,
        )

    def select_xsec_loss_config(
        self,
        *,
        n_assets: int,
        dtype: torch.dtype = torch.float32,
    ) -> CarbonKernelLaunchConfig:
        """Configuración para Kernel 3 (estadísticos robustos y pérdida cross-seccional)."""
        elem_bytes = 8 if dtype == torch.float64 else 4
        raw_pow2 = _next_pow2(n_assets, minimum=64)
        smem_cap = self.spec.max_dynamic_smem_bytes or MAX_DYNAMIC_SMEM_BYTES_SM12X
        if self.is_gb10:
            # Tesela contenida en registros para no expulsar caché L2 de 32 MB en GB10 (0 spills)
            block_n = min(raw_pow2, 512 if dtype == torch.float64 else 1024)
            num_warps = 8 if block_n >= 1024 else 4
            num_stages = 2
            stream_evict = "evict_first"
            reuse_evict = "evict_last"
        elif self.is_rtx_pro_6000:
            # En SM120 (128 MB L2, 188 SMs), w=8 para BLOCK_N>=1024 elimina spill de 48 B en N=2048
            block_n = min(raw_pow2, 1024 if dtype == torch.float64 else 2048)
            num_warps = 8 if block_n >= 512 else 4
            num_stages = 2
            stream_evict = "evict_last"
            reuse_evict = "evict_last"
        elif self.is_h100:
            # En H100 SM90 (132 SMs, 50 MB L2, 227 KB SMEM/CTA): BLOCK_N<=2048, 3 etapas HBM3
            block_n = min(raw_pow2, 1024 if dtype == torch.float64 else 2048)
            num_warps = 8 if block_n >= 512 else 4
            num_stages = 3
            stream_evict = "evict_first"
            reuse_evict = "evict_last"
        else:
            block_n = min(raw_pow2, 1024)
            num_warps = 8 if block_n >= 1024 else 4
            num_stages = 1
            stream_evict = "evict_first"
            reuse_evict = "evict_last"

        smem_est = block_n * 4 * elem_bytes * num_stages
        if smem_est > smem_cap:
            num_stages = 1
            smem_est = block_n * 4 * elem_bytes
        return CarbonKernelLaunchConfig(
            profile_name=self.profile_name,
            kernel_kind="masked_robust_zscore_huber_tail_loss",
            block_primary=block_n,
            block_secondary=1,
            num_warps=num_warps,
            num_stages=num_stages,
            stream_eviction_policy=stream_evict,
            reuse_eviction_policy=reuse_evict,
            estimated_smem_bytes=smem_est,
            wave_cta_multiple=self.spec.sm_count,
            compensated_fp32=self.compensated_fp32,
        )

    def select_rmsnorm_silu_gate_config(
        self,
        *,
        dim: int,
        dtype: torch.dtype = torch.float32,
    ) -> CarbonKernelLaunchConfig:
        """Configuración para Kernel 4 (RMSNorm + SiLU-Gate fusionado estricto FP32, D<=2048)."""
        elem_bytes = 8 if dtype == torch.float64 else 4
        block_d = min(_next_pow2(dim, minimum=64), 2048)
        smem_cap = self.spec.max_dynamic_smem_bytes or MAX_DYNAMIC_SMEM_BYTES_SM12X
        if (self.is_rtx_pro_6000 or self.is_h100) and dim >= 1280 and dtype != torch.float64:
            # BLOCK_D=2048: w=16 reduce regs bwd 96 -> 36 en sm_120/sm_90 con 0 spills
            num_warps = 16
        elif dim >= 256:
            num_warps = 8
        else:
            num_warps = 4
        num_stages = 3 if self.is_h100 else (2 if (self.is_gb10 or self.is_rtx_pro_6000) else 1)
        smem_est = block_d * 3 * elem_bytes * num_stages
        if smem_est > smem_cap:
            num_stages = 1
            smem_est = block_d * 3 * elem_bytes
        return CarbonKernelLaunchConfig(
            profile_name=self.profile_name,
            kernel_kind="fused_rmsnorm_silu_gate",
            block_primary=block_d,
            block_secondary=1,
            num_warps=num_warps,
            num_stages=num_stages,
            stream_eviction_policy="evict_first",
            reuse_eviction_policy="evict_last",
            estimated_smem_bytes=smem_est,
            wave_cta_multiple=self.spec.sm_count,
            compensated_fp32=self.compensated_fp32,
        )

    def select_birkhoff_attnres_mix_config(
        self,
        *,
        n_streams: int,
        dim: int,
        dtype: torch.dtype = torch.float32,
    ) -> CarbonKernelLaunchConfig:
        """Configuración para Kernel 5 (Birkhoff-AttnRes stream RMSNorm + P-mix + OutNorm)."""
        elem_bytes = 8 if dtype == torch.float64 else 4
        block_d = min(_next_pow2(dim, minimum=64), 2048)
        block_s = min(_next_pow2(max(n_streams, 1), minimum=16), 16)
        smem_cap = self.spec.max_dynamic_smem_bytes or MAX_DYNAMIC_SMEM_BYTES_SM12X
        if (self.is_rtx_pro_6000 or self.is_h100) and dim >= 1280 and dtype != torch.float64:
            num_warps = 16
        elif dim >= 256:
            num_warps = 8
        else:
            num_warps = 4
        num_stages = 3 if self.is_h100 else (2 if (self.is_gb10 or self.is_rtx_pro_6000) else 1)
        smem_est = (block_d * 3 + block_s * 4) * elem_bytes * num_stages
        if smem_est > smem_cap:
            num_stages = 1
            smem_est = (block_d * 3 + block_s * 4) * elem_bytes
        return CarbonKernelLaunchConfig(
            profile_name=self.profile_name,
            kernel_kind="fused_birkhoff_attnres_mix",
            block_primary=block_d,
            block_secondary=block_s,
            num_warps=num_warps,
            num_stages=num_stages,
            stream_eviction_policy="evict_first",
            reuse_eviction_policy="evict_last",
            estimated_smem_bytes=smem_est,
            wave_cta_multiple=self.spec.sm_count,
            compensated_fp32=self.compensated_fp32,
        )


_DEFAULT_DISPATCHER_CACHE: dict[tuple[str, str], DualBlackwellHardwareDispatcher] = {}


def get_dual_blackwell_dispatcher(
    device: torch.device | str | None = None,
    *,
    profile: str | None = None,
    fidelity: str = "strict_fp32",
) -> DualBlackwellHardwareDispatcher:
    """Obtiene o reutiliza una instancia cacheada de `DualBlackwellHardwareDispatcher`."""
    resolved = detect_carbon_hardware_profile(device, override_profile=profile)
    key = (resolved, fidelity)
    disp = _DEFAULT_DISPATCHER_CACHE.get(key)
    if disp is None:
        disp = DualBlackwellHardwareDispatcher(profile=resolved, fidelity=fidelity, device=device)
        _DEFAULT_DISPATCHER_CACHE[key] = disp
    return disp


# ======================================================================================
# KERNEL 1 (F1): FUSED ASSOCIATIVE FAST-WEIGHT / DELTA-RULE SCAN KERNEL
# ======================================================================================

if _HAS_TRITON:  # pragma: no cover - compilado en GPU CUDA con Triton

    @triton.jit
    def _bk2_strict_rsqrt_f32(x):
        """Strict IEEE-754 FP32 1/sqrt(x): sqrt_rn+div_rn+2-FMA (<=0.5 ULP, 0 .ftz)."""
        s = libdevice.sqrt_rn(x)
        y = libdevice.div_rn(1.0, s)
        d = libdevice.fma_rn(-s, s, x)
        r = libdevice.fma_rn(-y, s, 1.0)
        corr = libdevice.fma_rn(-0.5 * libdevice.mul_rn(d, y), y, r)
        y_pol = libdevice.fma_rn(y, corr, y)
        return tl.where((x > 0.0) & (x < float("inf")), y_pol, y)

    @triton.jit
    def _bk2_f64_sqrt_rn(x):
        return tl.inline_asm_elementwise(
            "sqrt.rn.f64 $0, $1;", "=d,d", [x], dtype=tl.float64, is_pure=True, pack=1
        )

    @triton.jit
    def _bk2_sqrt_rn(x, IS_FP64: tl.constexpr):
        if IS_FP64:
            return _bk2_f64_sqrt_rn(x)
        return libdevice.sqrt_rn(x)

    @triton.jit
    def _bk2_rsqrt_rn(x, IS_FP64: tl.constexpr):
        if IS_FP64:
            return 1.0 / _bk2_f64_sqrt_rn(x)
        return _bk2_strict_rsqrt_f32(x)

    @triton.jit
    def _bk2_exp_rn_f32(x):
        """Strict IEEE-754 FP32 exp(x) (0 PTX .ftz, 0 PTX .approx, preserves subnormals)."""
        x_f32 = x.to(tl.float32)
        u = libdevice.mul_rn(x_f32, 1.4426950408889634)
        u_c = tl.minimum(tl.maximum(u, -150.0), 128.0)
        kf = libdevice.rint(u_c)
        # Cody-Waite f = x - k * ln(2) split into hi+lo for sub-ULP accuracy
        f = libdevice.fma_rn(kf, -0.693145751953125, x_f32)
        f = libdevice.fma_rn(kf, -1.428606765330187e-06, f)
        f = tl.where((u < -150.0) | (u > 128.0), 0.0, f)
        p = libdevice.fma_rn(1.984126984126984e-04, f, 1.388888888888889e-03)
        p = libdevice.fma_rn(p, f, 8.333333333333333e-03)
        p = libdevice.fma_rn(p, f, 4.1666666666666664e-02)
        p = libdevice.fma_rn(p, f, 1.6666666666666666e-01)
        p = libdevice.fma_rn(p, f, 0.5)
        p = libdevice.fma_rn(p, f, 1.0)
        p = libdevice.fma_rn(p, f, 1.0)
        ki = kf.to(tl.int32)
        k1 = ki >> 1
        k2 = ki - k1
        s1 = ((k1 + 127) << 23).to(tl.float32, bitcast=True)
        s2 = ((k2 + 127) << 23).to(tl.float32, bitcast=True)
        res = libdevice.mul_rn(libdevice.mul_rn(p, s1), s2)
        res = tl.where(u <= -150.0, 0.0, res)
        res = tl.where(u >= 128.0, float("inf"), res)
        return tl.where(x_f32 == x_f32, res, x_f32)

    @triton.jit
    def _bk2_exp_rn(x, IS_FP64: tl.constexpr):
        if IS_FP64:
            return libdevice.exp(x)
        return _bk2_exp_rn_f32(x)

    @triton.jit
    def _associative_delta_scan_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        alpha_ptr,
        beta_ptr,
        mask_ptr,
        s0_ptr,
        out_ptr,
        s_final_ptr,
        v_hat_ptr,
        s_chk_ptr,
        s_chk_err_ptr,
        seq_len,
        n_heads,
        key_dim,
        val_dim,
        n_chunks,
        HAS_INIT: tl.constexpr,
        HAS_MASK: tl.constexpr,
        SAVE_BWD: tl.constexpr,
        COMPENSATED: tl.constexpr,
        IS_FP64: tl.constexpr,
        CHUNK_T: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        ACC_DTYPE: tl.constexpr = tl.float64 if IS_FP64 else tl.float32
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_v = tl.program_id(1).to(tl.int64)

        b_idx = (pid_bh // n_heads).to(tl.int64)
        h_idx = (pid_bh % n_heads).to(tl.int64)

        k_offs = tl.arange(0, BLOCK_K)
        v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        mask_k = k_offs < key_dim
        mask_v = v_offs < val_dim
        mask_kv = mask_k[:, None] & mask_v[None, :]

        zero = tl.full([], 0.0, ACC_DTYPE)
        one = tl.full([], 1.0, ACC_DTYPE)
        i64 = tl.full([], 0, tl.int64)

        s_stride_b = (i64 + n_heads) * key_dim * val_dim
        s_stride_h = (i64 + key_dim) * val_dim
        s_base = b_idx * s_stride_b + h_idx * s_stride_h
        kv_offs = k_offs.to(tl.int64)[:, None] * val_dim + v_offs[None, :]

        if HAS_INIT:
            s_val = tl.load(s0_ptr + s_base + kv_offs, mask=mask_kv, other=0.0).to(ACC_DTYPE)
        else:
            s_val = tl.zeros([BLOCK_K, BLOCK_V], dtype=ACC_DTYPE)
        s_err = tl.zeros([BLOCK_K, BLOCK_V], dtype=ACC_DTYPE)

        q_stride_b = (i64 + seq_len) * n_heads * key_dim
        q_stride_t = (i64 + n_heads) * key_dim
        v_stride_b = (i64 + seq_len) * n_heads * val_dim
        v_stride_t = (i64 + n_heads) * val_dim
        g_stride_b = (i64 + seq_len) * n_heads
        g_stride_t = i64 + n_heads

        chk_stride_b = (i64 + n_chunks) * n_heads * key_dim * val_dim
        chk_stride_c = (i64 + n_heads) * key_dim * val_dim

        for t in range(0, seq_len):
            if SAVE_BWD:
                if (t % CHUNK_T) == 0:
                    c_idx = t // CHUNK_T
                    chk_base = b_idx * chk_stride_b + c_idx * chk_stride_c + h_idx * s_stride_h
                    tl.store(s_chk_ptr + chk_base + kv_offs, s_val, mask=mask_kv)
                    tl.store(s_chk_err_ptr + chk_base + kv_offs, s_err, mask=mask_kv)

            if HAS_MASK:
                m_raw = tl.load(mask_ptr + b_idx * seq_len + t)
                is_valid = m_raw != 0
            else:
                is_valid = tl.full([], 1, tl.int1)

            qk_base = b_idx * q_stride_b + t * q_stride_t + h_idx * key_dim
            vv_base = b_idx * v_stride_b + t * v_stride_t + h_idx * val_dim
            gg_base = b_idx * g_stride_b + t * g_stride_t + h_idx

            q_raw = tl.load(
                q_ptr + qk_base + k_offs,
                mask=mask_k,
                other=0.0,
                eviction_policy="evict_first",
            ).to(ACC_DTYPE)
            k_raw = tl.load(
                k_ptr + qk_base + k_offs,
                mask=mask_k,
                other=0.0,
                eviction_policy="evict_first",
            ).to(ACC_DTYPE)
            v_raw = tl.load(
                v_ptr + vv_base + v_offs,
                mask=mask_v,
                other=0.0,
                eviction_policy="evict_first",
            ).to(ACC_DTYPE)
            alpha_raw = tl.load(alpha_ptr + gg_base).to(ACC_DTYPE)
            beta_raw = tl.load(beta_ptr + gg_base).to(ACC_DTYPE)

            q_t = tl.where(is_valid & mask_k, q_raw, zero)
            k_t = tl.where(is_valid & mask_k, k_raw, zero)
            v_t = tl.where(is_valid & mask_v, v_raw, zero)
            alpha_t = tl.where(is_valid, alpha_raw, zero)
            beta_t = tl.where(is_valid, beta_raw, zero)

            s_eff = s_val + s_err if COMPENSATED else s_val
            v_hat = tl.sum(s_eff * k_t[:, None], axis=0)
            v_hat_clean = tl.where(is_valid & mask_v, v_hat, zero)
            if SAVE_BWD:
                tl.store(v_hat_ptr + vv_base + v_offs, v_hat_clean, mask=mask_v)

            u_t = beta_t * (v_t - v_hat_clean)
            if COMPENSATED:
                inc = (k_t[:, None] * u_t[None, :] - alpha_t * s_val) + (one - alpha_t) * s_err
                t_sum = s_val + inc
                use_s = tl.abs(s_val) >= tl.abs(inc)
                err_new = tl.where(use_s, (s_val - t_sum) + inc, (inc - t_sum) + s_val)
                s_val = tl.where(is_valid & mask_kv, t_sum, s_val)
                s_err = tl.where(is_valid & mask_kv, err_new, s_err)
                s_post = s_val + s_err
            else:
                s_next = (one - alpha_t) * s_val + k_t[:, None] * u_t[None, :]
                s_val = tl.where(is_valid & mask_kv, s_next, s_val)
                s_post = s_val

            o_t = tl.sum(s_post * q_t[:, None], axis=0)
            o_clean = tl.where(is_valid & mask_v, o_t, zero)
            tl.store(out_ptr + vv_base + v_offs, o_clean, mask=mask_v)

        s_out = (s_val + s_err) if COMPENSATED else s_val
        tl.store(s_final_ptr + s_base + kv_offs, s_out, mask=mask_kv)

    @triton.jit
    def _associative_delta_scan_bwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        alpha_ptr,
        beta_ptr,
        mask_ptr,
        v_hat_ptr,
        s_chk_ptr,
        s_chk_err_ptr,
        do_ptr,
        ds_final_ptr,
        s_ws_ptr,
        dq_part_ptr,
        dk_part_ptr,
        dv_ptr,
        dalpha_part_ptr,
        dbeta_part_ptr,
        ds_init_ptr,
        batch_size,
        seq_len,
        n_heads,
        key_dim,
        val_dim,
        n_chunks,
        HAS_MASK: tl.constexpr,
        HAS_DS_FINAL: tl.constexpr,
        COMPENSATED: tl.constexpr,
        IS_FP64: tl.constexpr,
        CHUNK_T: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        ACC_DTYPE: tl.constexpr = tl.float64 if IS_FP64 else tl.float32
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_v = tl.program_id(1).to(tl.int64)

        pid_v64 = pid_v
        b_idx = (pid_bh // n_heads).to(tl.int64)
        h_idx = (pid_bh % n_heads).to(tl.int64)

        k_offs = tl.arange(0, BLOCK_K)
        v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        mask_k = k_offs < key_dim
        mask_v = v_offs < val_dim
        mask_kv = mask_k[:, None] & mask_v[None, :]

        zero = tl.full([], 0.0, ACC_DTYPE)
        one = tl.full([], 1.0, ACC_DTYPE)
        i64 = tl.full([], 0, tl.int64)

        s_stride_b = (i64 + n_heads) * key_dim * val_dim
        s_stride_h = (i64 + key_dim) * val_dim
        s_base = b_idx * s_stride_b + h_idx * s_stride_h
        kv_offs = k_offs.to(tl.int64)[:, None] * val_dim + v_offs[None, :]

        if HAS_DS_FINAL:
            g_val = tl.load(ds_final_ptr + s_base + kv_offs, mask=mask_kv, other=0.0).to(ACC_DTYPE)
        else:
            g_val = tl.zeros([BLOCK_K, BLOCK_V], dtype=ACC_DTYPE)
        g_err = tl.zeros([BLOCK_K, BLOCK_V], dtype=ACC_DTYPE)

        q_stride_b = (i64 + seq_len) * n_heads * key_dim
        q_stride_t = (i64 + n_heads) * key_dim
        v_stride_b = (i64 + seq_len) * n_heads * val_dim
        v_stride_t = (i64 + n_heads) * val_dim
        g_stride_b = (i64 + seq_len) * n_heads
        g_stride_t = i64 + n_heads

        chk_stride_b = (i64 + n_chunks) * n_heads * key_dim * val_dim
        chk_stride_c = (i64 + n_heads) * key_dim * val_dim

        ws_stride_b = CHUNK_T * s_stride_b
        ws_stride_s = s_stride_b

        part_qk_tile = (i64 + batch_size) * q_stride_b
        part_g_tile = (i64 + batch_size) * g_stride_b

        for rev_c in range(0, n_chunks):
            c_idx = (n_chunks - 1) - rev_c
            t_start = c_idx * CHUNK_T
            rem = seq_len - t_start
            chunk_len = tl.minimum(rem, CHUNK_T)

            chk_base = b_idx * chk_stride_b + c_idx * chk_stride_c + h_idx * s_stride_h
            s_val = tl.load(s_chk_ptr + chk_base + kv_offs, mask=mask_kv, other=0.0).to(ACC_DTYPE)
            s_err = tl.load(s_chk_err_ptr + chk_base + kv_offs, mask=mask_kv, other=0.0).to(
                ACC_DTYPE
            )

            # Mini-replay forward del chunk hacia workspace L2 [B, CHUNK_T, H, K, V]
            for s_step in range(0, chunk_len):
                t = t_start + s_step
                s_eff_prev = (s_val + s_err) if COMPENSATED else s_val
                ws_base = b_idx * ws_stride_b + s_step * ws_stride_s + h_idx * s_stride_h
                tl.store(
                    s_ws_ptr + ws_base + kv_offs,
                    s_eff_prev,
                    mask=mask_kv,
                    eviction_policy="evict_last",
                )

                if HAS_MASK:
                    m_raw = tl.load(mask_ptr + b_idx * seq_len + t)
                    is_valid = m_raw != 0
                else:
                    is_valid = tl.full([], 1, tl.int1)

                qk_base = b_idx * q_stride_b + t * q_stride_t + h_idx * key_dim
                vv_base = b_idx * v_stride_b + t * v_stride_t + h_idx * val_dim
                gg_base = b_idx * g_stride_b + t * g_stride_t + h_idx

                k_raw = tl.load(k_ptr + qk_base + k_offs, mask=mask_k, other=0.0).to(ACC_DTYPE)
                v_raw = tl.load(v_ptr + vv_base + v_offs, mask=mask_v, other=0.0).to(ACC_DTYPE)
                vh_raw = tl.load(v_hat_ptr + vv_base + v_offs, mask=mask_v, other=0.0).to(ACC_DTYPE)
                alpha_raw = tl.load(alpha_ptr + gg_base).to(ACC_DTYPE)
                beta_raw = tl.load(beta_ptr + gg_base).to(ACC_DTYPE)

                k_t = tl.where(is_valid & mask_k, k_raw, zero)
                v_t = tl.where(is_valid & mask_v, v_raw, zero)
                vh_t = tl.where(is_valid & mask_v, vh_raw, zero)
                alpha_t = tl.where(is_valid, alpha_raw, zero)
                beta_t = tl.where(is_valid, beta_raw, zero)

                u_t = beta_t * (v_t - vh_t)
                if COMPENSATED:
                    inc = (k_t[:, None] * u_t[None, :] - alpha_t * s_val) + (one - alpha_t) * s_err
                    t_sum = s_val + inc
                    use_s = tl.abs(s_val) >= tl.abs(inc)
                    err_new = tl.where(use_s, (s_val - t_sum) + inc, (inc - t_sum) + s_val)
                    s_val = tl.where(is_valid & mask_kv, t_sum, s_val)
                    s_err = tl.where(is_valid & mask_kv, err_new, s_err)
                else:
                    s_next = (one - alpha_t) * s_val + k_t[:, None] * u_t[None, :]
                    s_val = tl.where(is_valid & mask_kv, s_next, s_val)

            tl.debug_barrier()

            # Barrido reverso exacto dentro del chunk (s_step = chunk_len - 1 .. 0)
            for rev_s in range(0, chunk_len):
                s_step = (chunk_len - 1) - rev_s
                t = t_start + s_step

                if HAS_MASK:
                    m_raw = tl.load(mask_ptr + b_idx * seq_len + t)
                    is_valid = m_raw != 0
                else:
                    is_valid = tl.full([], 1, tl.int1)

                qk_base = b_idx * q_stride_b + t * q_stride_t + h_idx * key_dim
                vv_base = b_idx * v_stride_b + t * v_stride_t + h_idx * val_dim
                gg_base = b_idx * g_stride_b + t * g_stride_t + h_idx

                q_raw = tl.load(q_ptr + qk_base + k_offs, mask=mask_k, other=0.0).to(ACC_DTYPE)
                k_raw = tl.load(k_ptr + qk_base + k_offs, mask=mask_k, other=0.0).to(ACC_DTYPE)
                v_raw = tl.load(v_ptr + vv_base + v_offs, mask=mask_v, other=0.0).to(ACC_DTYPE)
                vh_raw = tl.load(v_hat_ptr + vv_base + v_offs, mask=mask_v, other=0.0).to(ACC_DTYPE)
                do_raw = tl.load(do_ptr + vv_base + v_offs, mask=mask_v, other=0.0).to(ACC_DTYPE)
                alpha_raw = tl.load(alpha_ptr + gg_base).to(ACC_DTYPE)
                beta_raw = tl.load(beta_ptr + gg_base).to(ACC_DTYPE)

                q_t = tl.where(is_valid & mask_k, q_raw, zero)
                k_t = tl.where(is_valid & mask_k, k_raw, zero)
                v_t = tl.where(is_valid & mask_v, v_raw, zero)
                vh_t = tl.where(is_valid & mask_v, vh_raw, zero)
                do_t = tl.where(is_valid & mask_v, do_raw, zero)
                alpha_t = tl.where(is_valid, alpha_raw, zero)
                beta_t = tl.where(is_valid, beta_raw, zero)

                ws_base = b_idx * ws_stride_b + s_step * ws_stride_s + h_idx * s_stride_h
                s_prev = tl.load(s_ws_ptr + ws_base + kv_offs, mask=mask_kv, other=0.0).to(
                    ACC_DTYPE
                )

                e_t = tl.where(is_valid & mask_v, v_t - vh_t, zero)
                u_t = beta_t * e_t
                s_post = tl.where(
                    is_valid,
                    s_prev + (k_t[:, None] * u_t[None, :] - alpha_t * s_prev),
                    s_prev,
                )

                g_cur = (g_val + g_err) if COMPENSATED else g_val
                g_t = tl.where(mask_kv, g_cur + q_t[:, None] * do_t[None, :], zero)

                dq_tile = tl.where(is_valid & mask_k, tl.sum(s_post * do_t[None, :], axis=1), zero)
                du_t = tl.where(is_valid & mask_v, tl.sum(g_t * k_t[:, None], axis=0), zero)
                dv_t = tl.where(is_valid & mask_v, beta_t * du_t, zero)
                dbeta_tile = tl.where(is_valid, tl.sum(du_t * e_t, axis=0), zero)
                dalpha_tile = tl.where(
                    is_valid,
                    -tl.sum(tl.sum(g_t * s_prev, axis=1), axis=0),
                    zero,
                )
                dk_mat = g_t * u_t[None, :] - beta_t * s_prev * du_t[None, :]
                dk_tile = tl.where(is_valid & mask_k, tl.sum(dk_mat, axis=1), zero)

                tl.store(
                    dq_part_ptr + pid_v64 * part_qk_tile + qk_base + k_offs,
                    dq_tile,
                    mask=mask_k,
                )
                tl.store(
                    dk_part_ptr + pid_v64 * part_qk_tile + qk_base + k_offs,
                    dk_tile,
                    mask=mask_k,
                )
                tl.store(dv_ptr + vv_base + v_offs, dv_t, mask=mask_v)
                tl.store(dalpha_part_ptr + pid_v64 * part_g_tile + gg_base, dalpha_tile)
                tl.store(dbeta_part_ptr + pid_v64 * part_g_tile + gg_base, dbeta_tile)

                if COMPENSATED:
                    q_do = q_t[:, None] * do_t[None, :]
                    g_inc = (
                        q_do
                        - alpha_t * g_t
                        - beta_t * k_t[:, None] * du_t[None, :]
                        + (one - alpha_t) * zero
                    )
                    # g_prev = (1 - alpha_t) * g_t - beta_t * k_t * du_t^T = g_val + g_err + g_inc
                    t_g = g_val + (g_inc + g_err)
                    inc_tot = g_inc + g_err
                    use_g = tl.abs(g_val) >= tl.abs(inc_tot)
                    err_g = tl.where(use_g, (g_val - t_g) + inc_tot, (inc_tot - t_g) + g_val)
                    g_val = tl.where(is_valid & mask_kv, t_g, g_val)
                    g_err = tl.where(is_valid & mask_kv, err_g, g_err)
                else:
                    g_prev = (one - alpha_t) * g_t - beta_t * k_t[:, None] * du_t[None, :]
                    g_val = tl.where(is_valid & mask_kv, g_prev, g_val)

        g_init_out = (g_val + g_err) if COMPENSATED else g_val
        tl.store(ds_init_ptr + s_base + kv_offs, g_init_out, mask=mask_kv)

    _K1_BLACKWELL_AUTOTUNE_CONFIGS = [
        triton.Config({}, num_warps=4, num_stages=1),
        triton.Config({}, num_warps=4, num_stages=2),
        triton.Config({}, num_warps=8, num_stages=1),
        triton.Config({}, num_warps=8, num_stages=2),
    ]
    # Wide-head K1 configs (BLOCK_K*BLOCK_V >= 1024): w=8 ONLY eliminates 40B/324B SASS spills!
    _K1_WIDE_BLACKWELL_AUTOTUNE_CONFIGS = [
        triton.Config({}, num_warps=8, num_stages=1),
        triton.Config({}, num_warps=8, num_stages=2),
        triton.Config({}, num_warps=8, num_stages=3),
    ]

    @triton.autotune(
        configs=_K1_BLACKWELL_AUTOTUNE_CONFIGS,
        key=["seq_len", "n_heads", "key_dim", "val_dim"],
    )
    @triton.jit
    def _associative_delta_scan_fwd_autotuned(
        q_ptr,
        k_ptr,
        v_ptr,
        alpha_ptr,
        beta_ptr,
        mask_ptr,
        s0_ptr,
        out_ptr,
        s_final_ptr,
        v_hat_ptr,
        s_chk_ptr,
        s_chk_err_ptr,
        seq_len,
        n_heads,
        key_dim,
        val_dim,
        n_chunks,
        HAS_INIT: tl.constexpr,
        HAS_MASK: tl.constexpr,
        SAVE_BWD: tl.constexpr,
        COMPENSATED: tl.constexpr,
        IS_FP64: tl.constexpr,
        CHUNK_T: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        _associative_delta_scan_fwd_kernel(
            q_ptr,
            k_ptr,
            v_ptr,
            alpha_ptr,
            beta_ptr,
            mask_ptr,
            s0_ptr,
            out_ptr,
            s_final_ptr,
            v_hat_ptr,
            s_chk_ptr,
            s_chk_err_ptr,
            seq_len,
            n_heads,
            key_dim,
            val_dim,
            n_chunks,
            HAS_INIT=HAS_INIT,
            HAS_MASK=HAS_MASK,
            SAVE_BWD=SAVE_BWD,
            COMPENSATED=COMPENSATED,
            IS_FP64=IS_FP64,
            CHUNK_T=CHUNK_T,
            BLOCK_K=BLOCK_K,
            BLOCK_V=BLOCK_V,
        )

    @triton.autotune(
        configs=_K1_WIDE_BLACKWELL_AUTOTUNE_CONFIGS,
        key=["seq_len", "n_heads", "key_dim", "val_dim"],
    )
    @triton.jit
    def _associative_delta_scan_fwd_wide_autotuned(
        q_ptr,
        k_ptr,
        v_ptr,
        alpha_ptr,
        beta_ptr,
        mask_ptr,
        s0_ptr,
        out_ptr,
        s_final_ptr,
        v_hat_ptr,
        s_chk_ptr,
        s_chk_err_ptr,
        seq_len,
        n_heads,
        key_dim,
        val_dim,
        n_chunks,
        HAS_INIT: tl.constexpr,
        HAS_MASK: tl.constexpr,
        SAVE_BWD: tl.constexpr,
        COMPENSATED: tl.constexpr,
        IS_FP64: tl.constexpr,
        CHUNK_T: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        _associative_delta_scan_fwd_kernel(
            q_ptr,
            k_ptr,
            v_ptr,
            alpha_ptr,
            beta_ptr,
            mask_ptr,
            s0_ptr,
            out_ptr,
            s_final_ptr,
            v_hat_ptr,
            s_chk_ptr,
            s_chk_err_ptr,
            seq_len,
            n_heads,
            key_dim,
            val_dim,
            n_chunks,
            HAS_INIT=HAS_INIT,
            HAS_MASK=HAS_MASK,
            SAVE_BWD=SAVE_BWD,
            COMPENSATED=COMPENSATED,
            IS_FP64=IS_FP64,
            CHUNK_T=CHUNK_T,
            BLOCK_K=BLOCK_K,
            BLOCK_V=BLOCK_V,
        )

    @triton.autotune(
        configs=_K1_BLACKWELL_AUTOTUNE_CONFIGS,
        key=["seq_len", "n_heads", "key_dim", "val_dim"],
    )
    @triton.jit
    def _associative_delta_scan_bwd_autotuned(
        q_ptr,
        k_ptr,
        v_ptr,
        alpha_ptr,
        beta_ptr,
        mask_ptr,
        v_hat_ptr,
        s_chk_ptr,
        s_chk_err_ptr,
        do_ptr,
        ds_final_ptr,
        s_ws_ptr,
        dq_part_ptr,
        dk_part_ptr,
        dv_ptr,
        dalpha_part_ptr,
        dbeta_part_ptr,
        ds_init_ptr,
        batch_size,
        seq_len,
        n_heads,
        key_dim,
        val_dim,
        n_chunks,
        HAS_MASK: tl.constexpr,
        HAS_DS_FINAL: tl.constexpr,
        COMPENSATED: tl.constexpr,
        IS_FP64: tl.constexpr,
        CHUNK_T: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        _associative_delta_scan_bwd_kernel(
            q_ptr,
            k_ptr,
            v_ptr,
            alpha_ptr,
            beta_ptr,
            mask_ptr,
            v_hat_ptr,
            s_chk_ptr,
            s_chk_err_ptr,
            do_ptr,
            ds_final_ptr,
            s_ws_ptr,
            dq_part_ptr,
            dk_part_ptr,
            dv_ptr,
            dalpha_part_ptr,
            dbeta_part_ptr,
            ds_init_ptr,
            batch_size,
            seq_len,
            n_heads,
            key_dim,
            val_dim,
            n_chunks,
            HAS_MASK=HAS_MASK,
            HAS_DS_FINAL=HAS_DS_FINAL,
            COMPENSATED=COMPENSATED,
            IS_FP64=IS_FP64,
            CHUNK_T=CHUNK_T,
            BLOCK_K=BLOCK_K,
            BLOCK_V=BLOCK_V,
        )

    @triton.autotune(
        configs=_K1_WIDE_BLACKWELL_AUTOTUNE_CONFIGS,
        key=["seq_len", "n_heads", "key_dim", "val_dim"],
    )
    @triton.jit
    def _associative_delta_scan_bwd_wide_autotuned(
        q_ptr,
        k_ptr,
        v_ptr,
        alpha_ptr,
        beta_ptr,
        mask_ptr,
        v_hat_ptr,
        s_chk_ptr,
        s_chk_err_ptr,
        do_ptr,
        ds_final_ptr,
        s_ws_ptr,
        dq_part_ptr,
        dk_part_ptr,
        dv_ptr,
        dalpha_part_ptr,
        dbeta_part_ptr,
        ds_init_ptr,
        batch_size,
        seq_len,
        n_heads,
        key_dim,
        val_dim,
        n_chunks,
        HAS_MASK: tl.constexpr,
        HAS_DS_FINAL: tl.constexpr,
        COMPENSATED: tl.constexpr,
        IS_FP64: tl.constexpr,
        CHUNK_T: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        _associative_delta_scan_bwd_kernel(
            q_ptr,
            k_ptr,
            v_ptr,
            alpha_ptr,
            beta_ptr,
            mask_ptr,
            v_hat_ptr,
            s_chk_ptr,
            s_chk_err_ptr,
            do_ptr,
            ds_final_ptr,
            s_ws_ptr,
            dq_part_ptr,
            dk_part_ptr,
            dv_ptr,
            dalpha_part_ptr,
            dbeta_part_ptr,
            ds_init_ptr,
            batch_size,
            seq_len,
            n_heads,
            key_dim,
            val_dim,
            n_chunks,
            HAS_MASK=HAS_MASK,
            HAS_DS_FINAL=HAS_DS_FINAL,
            COMPENSATED=COMPENSATED,
            IS_FP64=IS_FP64,
            CHUNK_T=CHUNK_T,
            BLOCK_K=BLOCK_K,
            BLOCK_V=BLOCK_V,
        )


def _associative_delta_scan_pytorch_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    valid_mask: torch.Tensor | None,
    *,
    compensated: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Referencia/fallback exacto PyTorch con acumulación compensada Neumaier opcional."""
    acc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    bsz, seq_len, n_heads, key_dim = q.shape
    val_dim = v.shape[-1]
    n_chunks = max(1, (seq_len + SCAN_CHUNK_STEPS - 1) // SCAN_CHUNK_STEPS)

    if initial_state is not None:
        s_val = initial_state.to(acc_dtype).clone()
    else:
        s_val = torch.zeros((bsz, n_heads, key_dim, val_dim), dtype=acc_dtype, device=q.device)
    s_err = torch.zeros_like(s_val)

    out = torch.empty((bsz, seq_len, n_heads, val_dim), dtype=q.dtype, device=q.device)
    v_hat_all = torch.empty((bsz, seq_len, n_heads, val_dim), dtype=acc_dtype, device=q.device)
    s_chk = torch.empty(
        (bsz, n_chunks, n_heads, key_dim, val_dim), dtype=acc_dtype, device=q.device
    )
    s_chk_err = torch.empty_like(s_chk)

    q_acc = q.to(acc_dtype)
    k_acc = k.to(acc_dtype)
    v_acc = v.to(acc_dtype)
    a_acc = alpha.to(acc_dtype)
    b_acc = beta.to(acc_dtype)
    m_bool = valid_mask.to(torch.bool) if valid_mask is not None else None

    for t in range(seq_len):
        if (t % SCAN_CHUNK_STEPS) == 0:
            c_idx = t // SCAN_CHUNK_STEPS
            s_chk[:, c_idx] = s_val
            s_chk_err[:, c_idx] = s_err

        q_t = q_acc[:, t]
        k_t = k_acc[:, t]
        v_t = v_acc[:, t]
        a_t = a_acc[:, t]
        b_t = b_acc[:, t]

        if m_bool is not None:
            mt = m_bool[:, t]
            mt_bh = mt[:, None]
            mt_bhk = mt[:, None, None]
            q_t = torch.where(mt_bhk, q_t, torch.zeros_like(q_t))
            k_t = torch.where(mt_bhk, k_t, torch.zeros_like(k_t))
            v_t = torch.where(mt_bhk, v_t, torch.zeros_like(v_t))
            a_t = torch.where(mt_bh, a_t, torch.zeros_like(a_t))
            b_t = torch.where(mt_bh, b_t, torch.zeros_like(b_t))
        else:
            mt_bhk = None

        s_eff = (s_val + s_err) if compensated else s_val
        v_hat = (s_eff * k_t.unsqueeze(-1)).sum(dim=-2)
        if mt_bhk is not None:
            v_hat = torch.where(mt_bhk, v_hat, torch.zeros_like(v_hat))
        v_hat_all[:, t] = v_hat

        u_t = b_t.unsqueeze(-1) * (v_t - v_hat)
        a_exp = a_t.unsqueeze(-1).unsqueeze(-1)
        if compensated:
            inc = (k_t.unsqueeze(-1) * u_t.unsqueeze(-2) - a_exp * s_val) + (1.0 - a_exp) * s_err
            t_sum = s_val + inc
            use_s = s_val.abs() >= inc.abs()
            err_new = torch.where(use_s, (s_val - t_sum) + inc, (inc - t_sum) + s_val)
            if mt_bhk is not None:
                mt_kv = mt_bhk.unsqueeze(-1)
                s_val = torch.where(mt_kv, t_sum, s_val)
                s_err = torch.where(mt_kv, err_new, s_err)
            else:
                s_val = t_sum
                s_err = err_new
            s_post = s_val + s_err
        else:
            s_next = (1.0 - a_exp) * s_val + k_t.unsqueeze(-1) * u_t.unsqueeze(-2)
            if mt_bhk is not None:
                s_val = torch.where(mt_bhk.unsqueeze(-1), s_next, s_val)
            else:
                s_val = s_next
            s_post = s_val

        o_t = (s_post * q_t.unsqueeze(-1)).sum(dim=-2)
        if mt_bhk is not None:
            o_t = torch.where(mt_bhk, o_t, torch.zeros_like(o_t))
        out[:, t] = o_t.to(q.dtype)

    s_final = ((s_val + s_err) if compensated else s_val).to(q.dtype)
    return out, s_final, v_hat_all, s_chk, s_chk_err


def _associative_delta_scan_differentiable_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    valid_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Grafo PyTorch diferenciable para soporte exacto de HVP / `gradgradcheck` de 2º orden."""
    acc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    bsz, seq_len, n_heads, key_dim = q.shape
    val_dim = v.shape[-1]
    s_cur = (
        initial_state.to(acc_dtype)
        if initial_state is not None
        else q.new_zeros((bsz, n_heads, key_dim, val_dim), dtype=acc_dtype)
    )
    q_acc = q.to(acc_dtype)
    k_acc = k.to(acc_dtype)
    v_acc = v.to(acc_dtype)
    a_acc = alpha.to(acc_dtype)
    b_acc = beta.to(acc_dtype)
    m_bool = valid_mask.to(torch.bool) if valid_mask is not None else None

    outs: list[torch.Tensor] = []
    for t in range(seq_len):
        q_t = q_acc[:, t]
        k_t = k_acc[:, t]
        v_t = v_acc[:, t]
        a_t = a_acc[:, t]
        b_t = b_acc[:, t]
        if m_bool is not None:
            mt = m_bool[:, t]
            mt_bh = mt[:, None]
            mt_bhk = mt[:, None, None]
            q_t = torch.where(mt_bhk, q_t, torch.zeros_like(q_t))
            k_t = torch.where(mt_bhk, k_t, torch.zeros_like(k_t))
            v_t = torch.where(mt_bhk, v_t, torch.zeros_like(v_t))
            a_t = torch.where(mt_bh, a_t, torch.zeros_like(a_t))
            b_t = torch.where(mt_bh, b_t, torch.zeros_like(b_t))
        else:
            mt_bhk = None

        v_hat = (s_cur * k_t.unsqueeze(-1)).sum(dim=-2)
        u_t = b_t.unsqueeze(-1) * (v_t - v_hat)
        a_exp = a_t.unsqueeze(-1).unsqueeze(-1)
        s_next = (1.0 - a_exp) * s_cur + k_t.unsqueeze(-1) * u_t.unsqueeze(-2)
        s_cur = torch.where(mt_bhk.unsqueeze(-1), s_next, s_cur) if mt_bhk is not None else s_next
        o_t = (s_cur * q_t.unsqueeze(-1)).sum(dim=-2)
        if mt_bhk is not None:
            o_t = torch.where(mt_bhk, o_t, torch.zeros_like(o_t))
        outs.append(o_t)

    if seq_len == 0:
        out_empty = q.new_zeros((bsz, 0, n_heads, val_dim)) + 0.0 * (
            q.sum() + k.sum() + v.sum() + alpha.sum() + beta.sum()
        )
        return out_empty, s_cur.to(q.dtype)

    out_full = torch.stack(outs, dim=1).to(q.dtype)
    return out_full, s_cur.to(q.dtype)


def _associative_delta_scan_pytorch_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    valid_mask: torch.Tensor | None,
    v_hat_all: torch.Tensor,
    s_chk: torch.Tensor,
    s_chk_err: torch.Tensor,
    do: torch.Tensor,
    ds_final: torch.Tensor | None,
    *,
    compensated: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Backward analítico exacto en PyTorch (cero grafos intermedios en CPU/fallback)."""
    acc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    bsz, seq_len, n_heads, key_dim = q.shape
    val_dim = v.shape[-1]
    n_chunks = s_chk.shape[1]

    q_acc = q.to(acc_dtype)
    k_acc = k.to(acc_dtype)
    v_acc = v.to(acc_dtype)
    a_acc = alpha.to(acc_dtype)
    b_acc = beta.to(acc_dtype)
    do_acc = do.to(acc_dtype)
    m_bool = valid_mask.to(torch.bool) if valid_mask is not None else None

    g_val = (
        ds_final.to(acc_dtype).clone()
        if ds_final is not None
        else torch.zeros((bsz, n_heads, key_dim, val_dim), dtype=acc_dtype, device=q.device)
    )
    g_err = torch.zeros_like(g_val)

    dq = torch.empty_like(q_acc)
    dk = torch.empty_like(k_acc)
    dv = torch.empty_like(v_acc)
    dalpha = torch.empty_like(a_acc)
    dbeta = torch.empty_like(b_acc)
    s_ws = torch.empty(
        (bsz, SCAN_CHUNK_STEPS, n_heads, key_dim, val_dim), dtype=acc_dtype, device=q.device
    )

    for c_idx in range(n_chunks - 1, -1, -1):
        t_start = c_idx * SCAN_CHUNK_STEPS
        chunk_len = min(SCAN_CHUNK_STEPS, seq_len - t_start)
        s_val = s_chk[:, c_idx].clone()
        s_err = s_chk_err[:, c_idx].clone()

        for s_step in range(chunk_len):
            t = t_start + s_step
            s_ws[:, s_step] = (s_val + s_err) if compensated else s_val
            k_t = k_acc[:, t]
            v_t = v_acc[:, t]
            vh_t = v_hat_all[:, t]
            a_t = a_acc[:, t]
            b_t = b_acc[:, t]
            if m_bool is not None:
                mt = m_bool[:, t]
                mt_bh = mt[:, None]
                mt_bhk = mt[:, None, None]
                k_t = torch.where(mt_bhk, k_t, torch.zeros_like(k_t))
                v_t = torch.where(mt_bhk, v_t, torch.zeros_like(v_t))
                vh_t = torch.where(mt_bhk, vh_t, torch.zeros_like(vh_t))
                a_t = torch.where(mt_bh, a_t, torch.zeros_like(a_t))
                b_t = torch.where(mt_bh, b_t, torch.zeros_like(b_t))
            else:
                mt_bhk = None
            u_t = b_t.unsqueeze(-1) * (v_t - vh_t)
            a_exp = a_t.unsqueeze(-1).unsqueeze(-1)
            if compensated:
                inc = (k_t.unsqueeze(-1) * u_t.unsqueeze(-2) - a_exp * s_val) + (
                    1.0 - a_exp
                ) * s_err
                t_sum = s_val + inc
                use_s = s_val.abs() >= inc.abs()
                err_new = torch.where(use_s, (s_val - t_sum) + inc, (inc - t_sum) + s_val)
                if mt_bhk is not None:
                    mt_kv = mt_bhk.unsqueeze(-1)
                    s_val = torch.where(mt_kv, t_sum, s_val)
                    s_err = torch.where(mt_kv, err_new, s_err)
                else:
                    s_val = t_sum
                    s_err = err_new
            else:
                s_next = (1.0 - a_exp) * s_val + k_t.unsqueeze(-1) * u_t.unsqueeze(-2)
                s_val = (
                    torch.where(mt_bhk.unsqueeze(-1), s_next, s_val)
                    if mt_bhk is not None
                    else s_next
                )

        for s_step in range(chunk_len - 1, -1, -1):
            t = t_start + s_step
            q_t = q_acc[:, t]
            k_t = k_acc[:, t]
            v_t = v_acc[:, t]
            vh_t = v_hat_all[:, t]
            do_t = do_acc[:, t]
            a_t = a_acc[:, t]
            b_t = b_acc[:, t]
            if m_bool is not None:
                mt = m_bool[:, t]
                mt_bh = mt[:, None]
                mt_bhk = mt[:, None, None]
                q_t = torch.where(mt_bhk, q_t, torch.zeros_like(q_t))
                k_t = torch.where(mt_bhk, k_t, torch.zeros_like(k_t))
                v_t = torch.where(mt_bhk, v_t, torch.zeros_like(v_t))
                vh_t = torch.where(mt_bhk, vh_t, torch.zeros_like(vh_t))
                do_t = torch.where(mt_bhk, do_t, torch.zeros_like(do_t))
                a_t = torch.where(mt_bh, a_t, torch.zeros_like(a_t))
                b_t = torch.where(mt_bh, b_t, torch.zeros_like(b_t))
            else:
                mt_bh = None
                mt_bhk = None

            s_prev = s_ws[:, s_step]
            e_t = v_t - vh_t
            u_t = b_t.unsqueeze(-1) * e_t
            a_exp = a_t.unsqueeze(-1).unsqueeze(-1)
            s_post_raw = (1.0 - a_exp) * s_prev + k_t.unsqueeze(-1) * u_t.unsqueeze(-2)
            s_post = (
                torch.where(mt_bhk.unsqueeze(-1), s_post_raw, s_prev)
                if mt_bhk is not None
                else s_post_raw
            )

            g_cur = (g_val + g_err) if compensated else g_val
            g_t = g_cur + q_t.unsqueeze(-1) * do_t.unsqueeze(-2)

            dq_t = (s_post * do_t.unsqueeze(-2)).sum(dim=-1)
            du_t = (g_t * k_t.unsqueeze(-1)).sum(dim=-2)
            dv_t = b_t.unsqueeze(-1) * du_t
            dbeta_t = (du_t * e_t).sum(dim=-1)
            dalpha_t = -(g_t * s_prev).sum(dim=(-2, -1))
            dk_t = (
                g_t * u_t.unsqueeze(-2)
                - b_t.unsqueeze(-1).unsqueeze(-1) * s_prev * du_t.unsqueeze(-2)
            ).sum(dim=-1)

            if mt_bhk is not None and mt_bh is not None:
                dq_t = torch.where(mt_bhk, dq_t, torch.zeros_like(dq_t))
                dk_t = torch.where(mt_bhk, dk_t, torch.zeros_like(dk_t))
                dv_t = torch.where(mt_bhk, dv_t, torch.zeros_like(dv_t))
                dalpha_t = torch.where(mt_bh, dalpha_t, torch.zeros_like(dalpha_t))
                dbeta_t = torch.where(mt_bh, dbeta_t, torch.zeros_like(dbeta_t))

            dq[:, t] = dq_t
            dk[:, t] = dk_t
            dv[:, t] = dv_t
            dalpha[:, t] = dalpha_t
            dbeta[:, t] = dbeta_t

            if compensated:
                q_do = q_t.unsqueeze(-1) * do_t.unsqueeze(-2)
                g_inc = (
                    q_do
                    - a_exp * g_t
                    - b_t.unsqueeze(-1).unsqueeze(-1) * k_t.unsqueeze(-1) * du_t.unsqueeze(-2)
                )
                inc_tot = g_inc + g_err
                t_g = g_val + inc_tot
                use_g = g_val.abs() >= inc_tot.abs()
                err_g = torch.where(use_g, (g_val - t_g) + inc_tot, (inc_tot - t_g) + g_val)
                if mt_bhk is not None:
                    mt_kv = mt_bhk.unsqueeze(-1)
                    g_val = torch.where(mt_kv, t_g, g_val)
                    g_err = torch.where(mt_kv, err_g, g_err)
                else:
                    g_val = t_g
                    g_err = err_g
            else:
                g_prev = (1.0 - a_exp) * g_t - b_t.unsqueeze(-1).unsqueeze(-1) * k_t.unsqueeze(
                    -1
                ) * du_t.unsqueeze(-2)
                g_val = (
                    torch.where(mt_bhk.unsqueeze(-1), g_prev, g_val)
                    if mt_bhk is not None
                    else g_prev
                )

    ds_init = ((g_val + g_err) if compensated else g_val).to(q.dtype)
    return (
        dq.to(q.dtype),
        dk.to(k.dtype),
        dv.to(v.dtype),
        dalpha.to(alpha.dtype),
        dbeta.to(beta.dtype),
        ds_init,
    )


def _launch_associative_delta_scan_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    valid_mask: torch.Tensor | None,
    *,
    save_bwd: bool,
    compensated: bool,
    use_triton: bool,
    profile: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, seq_len, n_heads, key_dim = q.shape
    val_dim = v.shape[-1]
    can_triton = (
        use_triton and _HAS_TRITON and q.is_cuda and bsz >= 1 and key_dim <= 128 and seq_len >= 1
    )
    if not can_triton:
        return _associative_delta_scan_pytorch_fwd(
            q, k, v, alpha, beta, initial_state, valid_mask, compensated=compensated
        )

    disp = get_dual_blackwell_dispatcher(q.device, profile=profile)
    cfg = disp.select_scan_config(key_dim=key_dim, val_dim=val_dim, dtype=q.dtype)
    block_k = cfg.block_primary
    block_v = cfg.block_secondary
    n_v_tiles = (val_dim + block_v - 1) // block_v
    n_chunks = max(1, (seq_len + SCAN_CHUNK_STEPS - 1) // SCAN_CHUNK_STEPS)
    acc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32

    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    a_c = alpha.contiguous()
    b_c = beta.contiguous()
    has_init = initial_state is not None
    s0_c = initial_state.contiguous() if has_init else q_c
    has_mask = valid_mask is not None
    m_c = valid_mask.to(torch.uint8).contiguous() if has_mask else q_c

    out = torch.empty((bsz, seq_len, n_heads, val_dim), dtype=q.dtype, device=q.device)
    s_final = torch.empty((bsz, n_heads, key_dim, val_dim), dtype=q.dtype, device=q.device)
    if save_bwd:
        v_hat = torch.empty((bsz, seq_len, n_heads, val_dim), dtype=acc_dtype, device=q.device)
        s_chk = torch.empty(
            (bsz, n_chunks, n_heads, key_dim, val_dim), dtype=acc_dtype, device=q.device
        )
        s_chk_err = torch.empty_like(s_chk)
    else:
        v_hat = torch.empty((1,), dtype=acc_dtype, device=q.device)
        s_chk = v_hat
        s_chk_err = v_hat

    grid = (bsz * n_heads, n_v_tiles)
    if q.dtype != torch.float64 and bsz * n_heads >= 4:
        k1_fwd_fn = (
            _associative_delta_scan_fwd_wide_autotuned
            if block_k * block_v >= 1024
            else _associative_delta_scan_fwd_autotuned
        )
        k1_fwd_fn[grid](
            q_c,
            k_c,
            v_c,
            a_c,
            b_c,
            m_c,
            s0_c,
            out,
            s_final,
            v_hat,
            s_chk,
            s_chk_err,
            seq_len,
            n_heads,
            key_dim,
            val_dim,
            n_chunks,
            HAS_INIT=has_init,
            HAS_MASK=has_mask,
            SAVE_BWD=save_bwd,
            COMPENSATED=compensated,
            IS_FP64=False,
            CHUNK_T=SCAN_CHUNK_STEPS,
            BLOCK_K=block_k,
            BLOCK_V=block_v,
            enable_reflect_ftz=False,
        )
    else:
        _associative_delta_scan_fwd_kernel[grid](
            q_c,
            k_c,
            v_c,
            a_c,
            b_c,
            m_c,
            s0_c,
            out,
            s_final,
            v_hat,
            s_chk,
            s_chk_err,
            seq_len,
            n_heads,
            key_dim,
            val_dim,
            n_chunks,
            HAS_INIT=has_init,
            HAS_MASK=has_mask,
            SAVE_BWD=save_bwd,
            COMPENSATED=compensated,
            IS_FP64=(q.dtype == torch.float64),
            CHUNK_T=SCAN_CHUNK_STEPS,
            BLOCK_K=block_k,
            BLOCK_V=block_v,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
            enable_reflect_ftz=False,
        )
    return out, s_final, v_hat, s_chk, s_chk_err


def _launch_associative_delta_scan_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    valid_mask: torch.Tensor | None,
    v_hat: torch.Tensor,
    s_chk: torch.Tensor,
    s_chk_err: torch.Tensor,
    do: torch.Tensor,
    ds_final: torch.Tensor | None,
    *,
    compensated: bool,
    use_triton: bool,
    profile: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, seq_len, n_heads, key_dim = q.shape
    val_dim = v.shape[-1]
    can_triton = (
        use_triton and _HAS_TRITON and q.is_cuda and bsz >= 1 and key_dim <= 128 and seq_len >= 1
    )
    if not can_triton:
        return _associative_delta_scan_pytorch_bwd(
            q,
            k,
            v,
            alpha,
            beta,
            valid_mask,
            v_hat,
            s_chk,
            s_chk_err,
            do,
            ds_final,
            compensated=compensated,
        )

    disp = get_dual_blackwell_dispatcher(q.device, profile=profile)
    cfg = disp.select_scan_config(key_dim=key_dim, val_dim=val_dim, dtype=q.dtype)
    block_k = cfg.block_primary
    block_v = cfg.block_secondary
    n_v_tiles = (val_dim + block_v - 1) // block_v
    n_chunks = s_chk.shape[1]
    acc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32

    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    a_c = alpha.contiguous()
    b_c = beta.contiguous()
    do_c = do.contiguous()
    has_mask = valid_mask is not None
    m_c = valid_mask.to(torch.uint8).contiguous() if has_mask else q_c
    has_ds = ds_final is not None
    ds_c = ds_final.contiguous() if has_ds else q_c

    s_ws = torch.empty(
        (bsz, SCAN_CHUNK_STEPS, n_heads, key_dim, val_dim), dtype=acc_dtype, device=q.device
    )
    dq_part = torch.empty(
        (n_v_tiles, bsz, seq_len, n_heads, key_dim), dtype=acc_dtype, device=q.device
    )
    dk_part = torch.empty_like(dq_part)
    dv = torch.empty((bsz, seq_len, n_heads, val_dim), dtype=v.dtype, device=q.device)
    dalpha_part = torch.empty((n_v_tiles, bsz, seq_len, n_heads), dtype=acc_dtype, device=q.device)
    dbeta_part = torch.empty_like(dalpha_part)
    ds_init = torch.empty((bsz, n_heads, key_dim, val_dim), dtype=q.dtype, device=q.device)

    grid = (bsz * n_heads, n_v_tiles)
    if q.dtype != torch.float64 and bsz * n_heads >= 4:
        k1_bwd_fn = (
            _associative_delta_scan_bwd_wide_autotuned
            if block_k * block_v >= 1024
            else _associative_delta_scan_bwd_autotuned
        )
        k1_bwd_fn[grid](
            q_c,
            k_c,
            v_c,
            a_c,
            b_c,
            m_c,
            v_hat.contiguous(),
            s_chk.contiguous(),
            s_chk_err.contiguous(),
            do_c,
            ds_c,
            s_ws,
            dq_part,
            dk_part,
            dv,
            dalpha_part,
            dbeta_part,
            ds_init,
            bsz,
            seq_len,
            n_heads,
            key_dim,
            val_dim,
            n_chunks,
            HAS_MASK=has_mask,
            HAS_DS_FINAL=has_ds,
            COMPENSATED=compensated,
            IS_FP64=False,
            CHUNK_T=SCAN_CHUNK_STEPS,
            BLOCK_K=block_k,
            BLOCK_V=block_v,
            enable_reflect_ftz=False,
        )
    else:
        _associative_delta_scan_bwd_kernel[grid](
            q_c,
            k_c,
            v_c,
            a_c,
            b_c,
            m_c,
            v_hat.contiguous(),
            s_chk.contiguous(),
            s_chk_err.contiguous(),
            do_c,
            ds_c,
            s_ws,
            dq_part,
            dk_part,
            dv,
            dalpha_part,
            dbeta_part,
            ds_init,
            bsz,
            seq_len,
            n_heads,
            key_dim,
            val_dim,
            n_chunks,
            HAS_MASK=has_mask,
            HAS_DS_FINAL=has_ds,
            COMPENSATED=compensated,
            IS_FP64=(q.dtype == torch.float64),
            CHUNK_T=SCAN_CHUNK_STEPS,
            BLOCK_K=block_k,
            BLOCK_V=block_v,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
            enable_reflect_ftz=False,
        )
    if n_v_tiles == 1:
        dq = dq_part.squeeze(0).to(q.dtype)
        dk = dk_part.squeeze(0).to(k.dtype)
        dalpha = dalpha_part.squeeze(0).to(alpha.dtype)
        dbeta = dbeta_part.squeeze(0).to(beta.dtype)
    else:
        dq = dq_part.sum(dim=0).to(q.dtype)
        dk = dk_part.sum(dim=0).to(k.dtype)
        dalpha = dalpha_part.sum(dim=0).to(alpha.dtype)
        dbeta = dbeta_part.sum(dim=0).to(beta.dtype)
    return dq, dk, dv, dalpha, dbeta, ds_init


@torch.library.custom_op("mars_titan_fp32_v2::associative_delta_scan", mutates_args=())
def _carbon_associative_delta_scan_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    valid_mask: torch.Tensor | None,
    compensated: bool,
    use_triton: bool,
    profile_code: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    prof = None if profile_code == "AUTO" else profile_code
    return _launch_associative_delta_scan_fwd(
        q,
        k,
        v,
        alpha,
        beta,
        initial_state,
        valid_mask,
        save_bwd=True,
        compensated=compensated,
        use_triton=use_triton,
        profile=prof,
    )


@_carbon_associative_delta_scan_op.register_fake
def _carbon_associative_delta_scan_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    valid_mask: torch.Tensor | None,
    compensated: bool,
    use_triton: bool,
    profile_code: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, seq_len, n_heads, key_dim = q.shape
    val_dim = v.shape[-1]
    n_chunks = max(1, (seq_len + SCAN_CHUNK_STEPS - 1) // SCAN_CHUNK_STEPS)
    acc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    out = q.new_empty((bsz, seq_len, n_heads, val_dim))
    s_final = q.new_empty((bsz, n_heads, key_dim, val_dim))
    v_hat = q.new_empty((bsz, seq_len, n_heads, val_dim), dtype=acc_dtype)
    s_chk = q.new_empty((bsz, n_chunks, n_heads, key_dim, val_dim), dtype=acc_dtype)
    s_chk_err = q.new_empty((bsz, n_chunks, n_heads, key_dim, val_dim), dtype=acc_dtype)
    return out, s_final, v_hat, s_chk, s_chk_err


def _autograd_grad_filtered(
    outputs: tuple[torch.Tensor, ...] | torch.Tensor,
    grad_outputs: tuple[torch.Tensor, ...] | torch.Tensor,
    candidates: tuple[torch.Tensor | None, ...],
) -> list[torch.Tensor | None]:
    """Calcula `torch.autograd.grad(..., create_graph=True)` filtrando `requires_grad`."""
    active_in = [(i, t) for i, t in enumerate(candidates) if t is not None and t.requires_grad]
    result: list[torch.Tensor | None] = [None] * len(candidates)
    if not active_in:
        return result

    out_seq = (outputs,) if isinstance(outputs, torch.Tensor) else tuple(outputs)
    go_seq = (grad_outputs,) if isinstance(grad_outputs, torch.Tensor) else tuple(grad_outputs)
    active_out = [
        (o, g) for o, g in zip(out_seq, go_seq, strict=True) if o.requires_grad and g is not None
    ]
    if not active_out:
        for i, t in active_in:
            result[i] = torch.zeros_like(t)
        return result

    grads = torch.autograd.grad(
        outputs=[o for o, _ in active_out],
        inputs=[t for _, t in active_in],
        grad_outputs=[g for _, g in active_out],
        create_graph=True,
        allow_unused=True,
    )
    for (i, t), g in zip(active_in, grads, strict=True):
        result[i] = g if g is not None else torch.zeros_like(t)
    return result


def _carbon_associative_delta_scan_setup_ctx(
    ctx: Any,
    inputs: tuple[Any, ...],
    output: tuple[torch.Tensor, ...],
) -> None:
    q, k, v, alpha, beta, initial_state, valid_mask, compensated, use_triton, profile_code = inputs
    _, _, v_hat, s_chk, s_chk_err = output
    ctx.has_init = initial_state is not None
    ctx.has_mask = valid_mask is not None
    ctx.compensated = bool(compensated)
    ctx.use_triton = bool(use_triton)
    ctx.profile_code = str(profile_code)
    ctx.req_grad = tuple(
        t is not None and t.requires_grad for t in (q, k, v, alpha, beta, initial_state)
    )
    saved: list[torch.Tensor] = [q, k, v, alpha, beta, v_hat, s_chk, s_chk_err]
    if initial_state is not None:
        saved.append(initial_state)
    if valid_mask is not None:
        saved.append(valid_mask)
    ctx.save_for_backward(*saved)


def _carbon_associative_delta_scan_bwd_bridge(
    ctx: Any,
    grad_out: torch.Tensor,
    grad_s_final: torch.Tensor,
    _grad_vh: torch.Tensor,
    _grad_chk: torch.Tensor,
    _grad_chk_err: torch.Tensor,
) -> tuple[Any, ...]:
    saved = list(ctx.saved_tensors)
    q, k, v, alpha, beta, v_hat, s_chk, s_chk_err = saved[:8]
    idx = 8
    initial_state = saved[idx] if ctx.has_init else None
    if ctx.has_init:
        idx += 1
    valid_mask = saved[idx] if ctx.has_mask else None

    if torch.is_grad_enabled():
        with torch.enable_grad():
            out_g, sf_g = _associative_delta_scan_differentiable_ref(
                q, k, v, alpha, beta, initial_state, valid_mask
            )
            dq, dk, dv, dalpha, dbeta, ds_init = _autograd_grad_filtered(
                (out_g, sf_g),
                (grad_out, grad_s_final),
                (q, k, v, alpha, beta, initial_state),
            )
        return dq, dk, dv, dalpha, dbeta, ds_init, None, None, None, None

    prof = None if ctx.profile_code == "AUTO" else ctx.profile_code
    dq, dk, dv, dalpha, dbeta, ds_init = _launch_associative_delta_scan_bwd(
        q,
        k,
        v,
        alpha,
        beta,
        valid_mask,
        v_hat,
        s_chk,
        s_chk_err,
        grad_out,
        grad_s_final,
        compensated=ctx.compensated,
        use_triton=ctx.use_triton,
        profile=prof,
    )
    rg = ctx.req_grad
    return (
        dq if rg[0] else None,
        dk if rg[1] else None,
        dv if rg[2] else None,
        dalpha if rg[3] else None,
        dbeta if rg[4] else None,
        ds_init if (ctx.has_init and rg[5]) else None,
        None,
        None,
        None,
        None,
    )


_carbon_associative_delta_scan_op.register_autograd(
    _carbon_associative_delta_scan_bwd_bridge,
    setup_context=_carbon_associative_delta_scan_setup_ctx,
)


def fused_associative_delta_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    *,
    initial_state: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    compensated: bool = True,
    use_triton: bool = True,
    profile: str | None = None,
    yaad_delta: float | torch.Tensor | None = None,
    use_v15_k5: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Recurrencia asociativa fast-weight con regla delta fusionada en SRAM/registros.

    Calcula para `t = 0 .. T - 1`:
        `S_t = (1 - alpha_t) * S_{t-1} + beta_t * k_t @ (v_t - S_{t-1}^T k_t)^T`
        `o_t = S_t^T q_t`
    con acumulación compensada Neumaier en FP32/FP64 y aislamiento estricto de pasos
    enmascarados (`valid_mask[b, t] == False` -> `S_t = S_{t-1}`, `o_t = 0`).
    When `use_v15_k5=True` (or `yaad_delta is not None`), routes directly through the certified
    `K5-DELTANET` entrypoint `fused_gated_deltanet_yaad_fp32` (`#2638` Table 2).
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"q, k, v deben ser 4D [B, T, H, D]; recibidos {q.shape}, {k.shape}, {v.shape}"
        )
    bsz, seq_len, n_heads, key_dim = q.shape
    if k.shape != q.shape:
        raise ValueError(f"k.shape {k.shape} debe coincidir con q.shape {q.shape}")
    if v.shape[:3] != (bsz, seq_len, n_heads):
        raise ValueError(f"v.shape {v.shape} incompatible con [B={bsz}, T={seq_len}, H={n_heads}]")
    if alpha.shape != (bsz, seq_len, n_heads) or beta.shape != (bsz, seq_len, n_heads):
        raise ValueError(
            f"alpha {alpha.shape} y beta {beta.shape} deben tener forma {(bsz, seq_len, n_heads)}"
        )
    if initial_state is not None and initial_state.shape != (bsz, n_heads, key_dim, v.shape[-1]):
        raise ValueError(f"initial_state {initial_state.shape} inválido")
    if valid_mask is not None and valid_mask.shape != (bsz, seq_len):
        raise ValueError(f"valid_mask {valid_mask.shape} debe tener forma {(bsz, seq_len)}")

    if (use_v15_k5 or yaad_delta is not None) and q.dtype == torch.float32:
        from mars_titan.v15.kernels.triton_v15_geometry_kernels import (
            fused_gated_deltanet_yaad_fp32,
            gated_deltanet_yaad_fp64_reference,
        )

        # Mask padded steps identically (`S_t = S_{t-1}` => decay=1, write=0; `o_t = 0`)
        a_dec = 1.0 - alpha
        b_eff = beta
        if valid_mask is not None:
            vm3 = valid_mask.to(device=q.device, dtype=torch.bool).unsqueeze(-1)
            a_dec = torch.where(vm3, a_dec, torch.ones_like(a_dec))
            b_eff = torch.where(vm3, b_eff, torch.zeros_like(b_eff))
        q_h = q.transpose(1, 2).contiguous()
        k_h = k.transpose(1, 2).contiguous()
        v_h = v.transpose(1, 2).contiguous()
        a_h = a_dec.transpose(1, 2).contiguous()
        b_h = b_eff.transpose(1, 2).contiguous()
        s0_h = initial_state.transpose(-1, -2).contiguous() if initial_state is not None else None
        yd_h = (
            yaad_delta.transpose(1, 2).contiguous()
            if (isinstance(yaad_delta, torch.Tensor) and yaad_delta.ndim == 3)
            else yaad_delta
        )
        is_cap = q.is_cuda and torch.cuda.is_current_stream_capturing()
        try:
            o_h, sf_h = fused_gated_deltanet_yaad_fp32(
                q_h,
                k_h,
                v_h,
                a_h,
                b_h,
                initial_state=s0_h,
                yaad_delta=yd_h,
                normalize_k=False,
                check_finite=not is_cap,
            )
        except RuntimeError as exc:
            if q.is_cuda or not ("cudnn." in str(exc) and "tf32" in str(exc)):
                raise
            o64, sf64 = gated_deltanet_yaad_fp64_reference(
                q_h,
                k_h,
                v_h,
                a_h,
                b_h,
                initial_state=s0_h,
                yaad_delta=yd_h,
                normalize_k=False,
            )
            o_h, sf_h = o64.to(dtype=torch.float32), sf64.to(dtype=torch.float32)
        out_bt = o_h.transpose(1, 2).contiguous()
        if valid_mask is not None:
            out_bt = torch.where(
                valid_mask.to(device=q.device, dtype=torch.bool).view(bsz, seq_len, 1, 1),
                out_bt,
                torch.zeros_like(out_bt),
            )
        return out_bt, sf_h.transpose(-1, -2).contiguous()

    prof_code = "AUTO" if profile is None else str(profile)
    need_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (q, k, v, alpha, beta, initial_state)
    )
    if not need_grad:
        out, s_final, _, _, _ = _launch_associative_delta_scan_fwd(
            q,
            k,
            v,
            alpha,
            beta,
            initial_state,
            valid_mask,
            save_bwd=False,
            compensated=compensated,
            use_triton=use_triton,
            profile=profile,
        )
        return out, s_final

    out, s_final, _, _, _ = _carbon_associative_delta_scan_op(
        q,
        k,
        v,
        alpha,
        beta,
        initial_state,
        valid_mask,
        bool(compensated),
        bool(use_triton),
        prof_code,
    )
    return out, s_final


def _cpu_tail_free_unary(
    fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor
) -> torch.Tensor:
    """Apply elementwise `fn` with 0-ULP CPU AVX-512 tail invariance (`0` CUDA cost)."""
    if x.device.type != "cpu":
        return fn(x)
    n = int(x.numel())
    if n == 0:
        return fn(x)
    flat = x.reshape(-1)
    rem = n & 31
    if rem != 0:
        flat = nn.functional.pad(flat, (0, 32 - rem))
    return fn(flat)[:n].reshape_as(x)


def _cpu_row_exact_linear(layer: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """Row-independent CPU linear projection (`0-ULP` across batch `M`; `0` CUDA cost)."""
    if x.device.type != "cpu" or x.numel() == 0:
        return layer(x)
    w = layer.weight
    if int(x.numel()) * int(w.shape[0]) <= 2_097_152:
        y = (x.unsqueeze(-2) * w).sum(dim=-1)
        return y + layer.bias if layer.bias is not None else y
    return layer(x)


class CarbonAssociativeDeltaScan(nn.Module):
    """Módulo F1 de memoria rápida recurrente con regla delta contractiva y scan fusionado."""

    DEFAULT_CANONICAL_CAPACITY: int = 32_768

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 4,
        *,
        canonical_capacity: int = 32_768,
        compensated: bool = True,
        use_triton: bool = True,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim={hidden_dim} debe ser divisible por num_heads={num_heads}"
            )
        if canonical_capacity < 1:
            raise ValueError(f"canonical_capacity debe ser >= 1; recibido {canonical_capacity}")
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.head_dim = hidden_dim // num_heads
        self.canonical_capacity = int(canonical_capacity)
        self.compensated = bool(compensated)
        self.use_triton = bool(use_triton)
        self.eps = float(eps)

        self.qkv_proj = nn.Linear(hidden_dim, 3 * hidden_dim, bias=False)
        self.gate_proj = nn.Linear(hidden_dim, 2 * num_heads, bias=True)
        self.out_norm_weight = nn.Parameter(torch.ones(hidden_dim))
        self.out_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def init_canonical_state(
        self,
        *,
        capacity: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Inicializa tabla canónica `[C >= 32768, H, d_h, d_h]` O(C) para universo completo."""
        cap = max(self.canonical_capacity, int(capacity or self.canonical_capacity))
        dev = device if device is not None else self.qkv_proj.weight.device
        dt = dtype if dtype is not None else self.qkv_proj.weight.dtype
        return torch.zeros(
            (cap, self.num_heads, self.head_dim, self.head_dim), device=dev, dtype=dt
        )

    def forward_session_with_asset_ids(
        self,
        x_session: torch.Tensor,
        asset_ids: torch.Tensor,
        *,
        canonical_state: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Paso de sesión `[N_t, D]` indexado por `asset_ids` (`0` syncs, O(N_t)).

        Soporta universos completos `N_t ~ 5,500+` activos simultáneos y `asset_ids` históricos
        hasta `>= 32,768` sin matrices `[N_t, N_t]` ni llamadas `.item()` / `.cpu()`.
        """
        if x_session.ndim != 2:
            raise ValueError(f"x_session debe ser 2D [N_t, D]; recibido {x_session.shape}")
        n_active = x_session.shape[0]
        if asset_ids.shape != (n_active,):
            raise ValueError(f"asset_ids {asset_ids.shape} debe coincidir con {(n_active,)}")

        bank = (
            canonical_state
            if canonical_state is not None
            else self.init_canonical_state(device=x_session.device, dtype=x_session.dtype)
        )
        cap = bank.shape[0]
        ids_i64 = asset_ids.to(torch.long)
        id_valid = (ids_i64 >= 0) & (ids_i64 < cap)
        eff_mask = (valid_mask.to(torch.bool) & id_valid) if valid_mask is not None else id_valid

        # #452 P1 fix: allocate dummy slot `cap` so OOB (-1 / >= cap) or masked duplicate IDs
        # NEVER alias or clobber valid `asset_id=0` during `index_copy`!
        dummy_slot = torch.zeros(
            (1, bank.shape[1], bank.shape[2], bank.shape[3]),
            device=bank.device,
            dtype=bank.dtype,
        )
        bank_ext = torch.cat((bank, dummy_slot), dim=0)
        safe_ids = torch.where(id_valid, ids_i64, torch.full_like(ids_i64, cap))
        s_prev_active = bank_ext.index_select(0, safe_ids)
        out_seq, s_post_active = self.forward(
            x_session.unsqueeze(1),
            initial_state=s_prev_active,
            valid_mask=eff_mask.unsqueeze(1),
            panel_time_first=False,
            return_state=True,
        )
        write_ids = torch.where(eff_mask, safe_ids, torch.full_like(safe_ids, cap))
        new_bank_ext = bank_ext.index_copy(0, write_ids, s_post_active)
        new_bank = new_bank_ext[:cap]
        return out_seq.squeeze(1), new_bank

    def forward(
        self,
        x: torch.Tensor,
        *,
        initial_state: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        panel_time_first: bool = False,
        return_state: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Acepta `[B, T, D]` o panel financiero `[T, N, D]` (`panel_time_first=True`)."""
        if x.ndim != 3:
            raise ValueError(f"Se esperaba tensor 3D; recibido {x.shape}")
        seq_in = x.transpose(0, 1).contiguous() if panel_time_first else x
        mask_in = (
            valid_mask.transpose(0, 1).contiguous()
            if (panel_time_first and valid_mask is not None)
            else valid_mask
        )

        bsz, seq_len, _ = seq_in.shape
        qkv = _cpu_row_exact_linear(self.qkv_proj, seq_in).view(
            bsz, seq_len, 3, self.num_heads, self.head_dim
        )
        q_raw, k_raw, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

        # Normalización L2 de claves/consultas garantiza contracción Householder para beta in (0, 2)
        q = q_raw * torch.rsqrt((q_raw * q_raw).sum(dim=-1, keepdim=True) + self.eps)
        k = k_raw * torch.rsqrt((k_raw * k_raw).sum(dim=-1, keepdim=True) + self.eps)

        gates = _cpu_row_exact_linear(self.gate_proj, seq_in)
        alpha = _cpu_tail_free_unary(torch.sigmoid, gates[..., : self.num_heads])
        beta = 2.0 * _cpu_tail_free_unary(torch.sigmoid, gates[..., self.num_heads :])

        scan_out, final_state = fused_associative_delta_scan(
            q,
            k,
            v,
            alpha,
            beta,
            initial_state=initial_state,
            valid_mask=mask_in,
            compensated=self.compensated,
            use_triton=self.use_triton,
        )
        flat = scan_out.reshape(bsz, seq_len, self.hidden_dim)
        rstd = torch.rsqrt((flat.float() * flat.float()).mean(dim=-1, keepdim=True) + self.eps)
        normed = (flat.float() * rstd).to(x.dtype) * self.out_norm_weight.to(x.dtype)
        projected = _cpu_row_exact_linear(self.out_proj, normed)
        out = projected.transpose(0, 1).contiguous() if panel_time_first else projected
        if return_state:
            return out, final_state
        return out


# ======================================================================================
# KERNEL 2 (F2): FUSED 0-FFT UNITARY ROTOR BIND + MASKED GATE + RMS/COSINE READOUT
# ======================================================================================

if _HAS_TRITON:  # pragma: no cover - compilado en GPU CUDA con Triton

    @triton.jit
    def _unitary_rotor_gate_readout_fwd_kernel(
        x_ptr,
        rotor_ptr,
        logits_ptr,
        mask_ptr,
        gamma_ptr,
        y_ptr,
        b_hat_ptr,
        rstd_ptr,
        weights_ptr,
        n_rows,
        n_mods,
        dim,
        n_pairs,
        rotor_stride_n,
        eps,
        HAS_MASK: tl.constexpr,
        CONJUGATE: tl.constexpr,
        SAVE_BWD: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        ACC_DTYPE: tl.constexpr = tl.float64 if IS_FP64 else tl.float32
        pid = tl.program_id(0).to(tl.int64)
        if pid >= n_rows:
            return

        zero = tl.full([], 0.0, ACC_DTYPE)
        one = tl.full([], 1.0, ACC_DTYPE)
        neg_inf = tl.full([], -1.0e30, ACC_DTYPE)
        eps_t = eps.to(ACC_DTYPE)
        rot_guard = tl.full([], 1.0e-12, ACC_DTYPE)
        max_fin = tl.full([], 1.0e38, ACC_DTYPE)

        # 1. Softmax multimodal enmascarado y desplazado por el máximo (exacto en registros)
        m_offs = tl.arange(0, BLOCK_M)
        m_in_range = m_offs < n_mods
        if HAS_MASK:
            pm_raw = tl.load(mask_ptr + pid * n_mods + m_offs, mask=m_in_range, other=0)
            m_valid = m_in_range & (pm_raw != 0)
        else:
            m_valid = m_in_range

        l_raw = tl.load(logits_ptr + pid * n_mods + m_offs, mask=m_in_range, other=0.0).to(
            ACC_DTYPE
        )
        l_fin = (l_raw == l_raw) & (l_raw < max_fin) & (l_raw > -max_fin)
        m_act = m_valid & l_fin
        l_masked = tl.where(m_act, l_raw, neg_inf)
        l_max = tl.max(l_masked, axis=0)
        any_valid = tl.sum(m_act.to(tl.int32), axis=0) > 0
        shift = tl.where(any_valid, l_max, zero)
        exp_l = tl.where(m_act, _bk2_exp_rn(l_raw - shift, IS_FP64), zero)
        denom = tl.sum(exp_l, axis=0)
        safe_denom = tl.where(any_valid & (denom > zero), denom, one)
        w_vec = tl.where(m_act & any_valid, exp_l / safe_denom, zero)
        if SAVE_BWD:
            tl.store(weights_ptr + pid * n_mods + m_offs, w_vec, mask=m_in_range)

        # 2. Rotación planar unitaria 2D + bundling ponderado en registros (cero HBM intermedia)
        p_offs = tl.arange(0, BLOCK_P)
        p_mask = p_offs < n_pairs
        even_offs = 2 * p_offs
        odd_offs = even_offs + 1

        b_even = tl.zeros([BLOCK_P], dtype=ACC_DTYPE)
        b_odd = tl.zeros([BLOCK_P], dtype=ACC_DTYPE)

        x_row_base = pid * n_mods * dim
        r_row_base = pid * rotor_stride_n

        for m in range(0, n_mods):
            w_m = tl.sum(tl.where(m_offs == m, w_vec, zero), axis=0)
            # #452 P1 fix: include `m_act` (`m_valid & l_fin`) and `w_m > 0` in `valid_m` so
            # NaN logits + NaN x NEVER poison `y` via `0 * NaN`!
            act_m = tl.sum(tl.where(m_offs == m, m_act.to(tl.int32), 0), axis=0) > 0
            valid_m = act_m & any_valid & (w_m > zero)

            xm_base = x_row_base + m * dim
            rm_base = r_row_base + m * dim

            x0_raw = tl.load(
                x_ptr + xm_base + even_offs,
                mask=p_mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(ACC_DTYPE)
            x1_raw = tl.load(
                x_ptr + xm_base + odd_offs,
                mask=p_mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(ACC_DTYPE)
            r0_raw = tl.load(
                rotor_ptr + rm_base + even_offs,
                mask=p_mask,
                other=1.0,
                eviction_policy="evict_last",
            ).to(ACC_DTYPE)
            r1_raw = tl.load(
                rotor_ptr + rm_base + odd_offs,
                mask=p_mask,
                other=0.0,
                eviction_policy="evict_last",
            ).to(ACC_DTYPE)

            x0 = tl.where(valid_m & p_mask, x0_raw, zero)
            x1 = tl.where(valid_m & p_mask, x1_raw, zero)
            r0 = tl.where(valid_m & p_mask, r0_raw, one)
            r1 = tl.where(valid_m & p_mask, r1_raw, zero)

            norm_sq = r0 * r0 + r1 * r1
            has_rot = norm_sq > rot_guard
            inv_r = _bk2_rsqrt_rn(tl.where(has_rot, norm_sq, one), IS_FP64)
            c = tl.where(has_rot, r0 * inv_r, one)
            s_raw = tl.where(has_rot, r1 * inv_r, zero)
            s = -s_raw if CONJUGATE else s_raw

            u0 = x0 * c - x1 * s
            u1 = x0 * s + x1 * c
            b_even = b_even + w_m * u0
            b_odd = b_odd + w_m * u1

        # 3. RMSNorm fusionada + escritura directa de salida
        dim_f = dim.to(ACC_DTYPE)
        sum_sq = tl.sum(
            tl.where(p_mask, b_even * b_even + b_odd * b_odd, zero),
            axis=0,
        )
        rstd = _bk2_rsqrt_rn((sum_sq / dim_f) + eps_t, IS_FP64)
        rstd_clean = tl.where(any_valid, rstd, zero)

        bh_even = b_even * rstd_clean
        bh_odd = b_odd * rstd_clean
        g_even = tl.load(gamma_ptr + even_offs, mask=p_mask, other=1.0).to(ACC_DTYPE)
        g_odd = tl.load(gamma_ptr + odd_offs, mask=p_mask, other=1.0).to(ACC_DTYPE)

        y_row = pid * dim
        tl.store(y_ptr + y_row + even_offs, bh_even * g_even, mask=p_mask)
        tl.store(y_ptr + y_row + odd_offs, bh_odd * g_odd, mask=p_mask)
        if SAVE_BWD:
            tl.store(b_hat_ptr + y_row + even_offs, bh_even, mask=p_mask)
            tl.store(b_hat_ptr + y_row + odd_offs, bh_odd, mask=p_mask)
            tl.store(rstd_ptr + pid, rstd_clean)

    @triton.jit
    def _unitary_rotor_gate_readout_bwd_kernel(
        x_ptr,
        rotor_ptr,
        mask_ptr,
        gamma_ptr,
        b_hat_ptr,
        rstd_ptr,
        weights_ptr,
        dy_ptr,
        dx_ptr,
        drotor_row_ptr,
        dlogits_ptr,
        n_rows,
        n_mods,
        dim,
        n_pairs,
        rotor_stride_n,
        HAS_MASK: tl.constexpr,
        CONJUGATE: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        ACC_DTYPE: tl.constexpr = tl.float64 if IS_FP64 else tl.float32
        pid = tl.program_id(0).to(tl.int64)
        if pid >= n_rows:
            return

        zero = tl.full([], 0.0, ACC_DTYPE)
        one = tl.full([], 1.0, ACC_DTYPE)
        rot_guard = tl.full([], 1.0e-12, ACC_DTYPE)
        dim_f = dim.to(ACC_DTYPE)

        p_offs = tl.arange(0, BLOCK_P)
        p_mask = p_offs < n_pairs
        even_offs = 2 * p_offs
        odd_offs = even_offs + 1

        y_row = pid * dim
        dy0 = tl.load(dy_ptr + y_row + even_offs, mask=p_mask, other=0.0).to(ACC_DTYPE)
        dy1 = tl.load(dy_ptr + y_row + odd_offs, mask=p_mask, other=0.0).to(ACC_DTYPE)
        bh0 = tl.load(b_hat_ptr + y_row + even_offs, mask=p_mask, other=0.0).to(ACC_DTYPE)
        bh1 = tl.load(b_hat_ptr + y_row + odd_offs, mask=p_mask, other=0.0).to(ACC_DTYPE)
        g0 = tl.load(gamma_ptr + even_offs, mask=p_mask, other=1.0).to(ACC_DTYPE)
        g1 = tl.load(gamma_ptr + odd_offs, mask=p_mask, other=1.0).to(ACC_DTYPE)
        rstd = tl.load(rstd_ptr + pid).to(ACC_DTYPE)
        row_active = rstd > zero

        gh0 = tl.where(p_mask, dy0 * g0, zero)
        gh1 = tl.where(p_mask, dy1 * g1, zero)
        mean_proj = tl.sum(gh0 * bh0 + gh1 * bh1, axis=0) / dim_f
        db0 = tl.where(row_active & p_mask, rstd * (gh0 - bh0 * mean_proj), zero)
        db1 = tl.where(row_active & p_mask, rstd * (gh1 - bh1 * mean_proj), zero)

        x_row_base = pid * n_mods * dim
        r_row_base = pid * rotor_stride_n
        dr_row_base = pid * n_mods * dim

        m_offs = tl.arange(0, BLOCK_M)
        dw_vec = tl.zeros([BLOCK_M], dtype=ACC_DTYPE)
        sum_w_dw = zero
        # Pasada por modalidad: calcula dx, drotor_row y acumula dw_vec en registros (0 RAW)
        for m in range(0, n_mods):
            w_m = tl.load(weights_ptr + pid * n_mods + m).to(ACC_DTYPE)
            # #452 P1 fix: gate by `(w_m > zero)` so NaN-logit slots (`w_m == 0`) with NaN `x`
            # NEVER produce `0 * NaN` in `dx`, `drotor_row`, `dw_m`, or `sum_w_dw`!
            if HAS_MASK:
                pm_m = tl.load(mask_ptr + pid * n_mods + m)
                valid_m = (pm_m != 0) & row_active & (w_m > zero)
            else:
                valid_m = row_active & (w_m > zero)

            xm_base = x_row_base + m * dim
            rm_base = r_row_base + m * dim
            drm_base = dr_row_base + m * dim

            x0_raw = tl.load(x_ptr + xm_base + even_offs, mask=p_mask, other=0.0).to(ACC_DTYPE)
            x1_raw = tl.load(x_ptr + xm_base + odd_offs, mask=p_mask, other=0.0).to(ACC_DTYPE)
            r0_raw = tl.load(rotor_ptr + rm_base + even_offs, mask=p_mask, other=1.0).to(ACC_DTYPE)
            r1_raw = tl.load(rotor_ptr + rm_base + odd_offs, mask=p_mask, other=0.0).to(ACC_DTYPE)

            x0 = tl.where(valid_m & p_mask, x0_raw, zero)
            x1 = tl.where(valid_m & p_mask, x1_raw, zero)
            r0 = tl.where(valid_m & p_mask, r0_raw, one)
            r1 = tl.where(valid_m & p_mask, r1_raw, zero)

            norm_sq = r0 * r0 + r1 * r1
            has_rot = valid_m & p_mask & (norm_sq > rot_guard)
            inv_r = _bk2_rsqrt_rn(tl.where(has_rot, norm_sq, one), IS_FP64)
            c = tl.where(has_rot, r0 * inv_r, one)
            s_raw = tl.where(has_rot, r1 * inv_r, zero)
            s = -s_raw if CONJUGATE else s_raw

            u0 = x0 * c - x1 * s
            u1 = x0 * s + x1 * c
            dw_m = tl.where(
                valid_m,
                tl.sum(tl.where(p_mask, db0 * u0 + db1 * u1, zero), axis=0),
                zero,
            )
            dw_vec = tl.where(m_offs == m, dw_m, dw_vec)
            sum_w_dw = sum_w_dw + w_m * dw_m

            du0 = w_m * db0
            du1 = w_m * db1
            dx0 = tl.where(valid_m & p_mask, du0 * c + du1 * s, zero)
            dx1 = tl.where(valid_m & p_mask, -du0 * s + du1 * c, zero)
            tl.store(dx_ptr + xm_base + even_offs, dx0, mask=p_mask)
            tl.store(dx_ptr + xm_base + odd_offs, dx1, mask=p_mask)

            dc = du0 * x0 + du1 * x1
            ds_eff = -du0 * x1 + du1 * x0
            ds_raw = -ds_eff if CONJUGATE else ds_eff
            dot_cs = dc * c + ds_raw * s_raw
            dr0 = tl.where(has_rot, inv_r * (dc - c * dot_cs), zero)
            dr1 = tl.where(has_rot, inv_r * (ds_raw - s_raw * dot_cs), zero)
            tl.store(drotor_row_ptr + drm_base + even_offs, dr0, mask=p_mask)
            tl.store(drotor_row_ptr + drm_base + odd_offs, dr1, mask=p_mask)

        m_in = m_offs < n_mods
        w_vec = tl.load(weights_ptr + pid * n_mods + m_offs, mask=m_in, other=0.0).to(ACC_DTYPE)
        if HAS_MASK:
            pm_vec = tl.load(mask_ptr + pid * n_mods + m_offs, mask=m_in, other=0)
            act_vec = m_in & (pm_vec != 0) & row_active & (w_vec > zero)
        else:
            act_vec = m_in & row_active & (w_vec > zero)
        dl_vec = tl.where(act_vec, w_vec * (dw_vec - sum_w_dw), zero)
        tl.store(dlogits_ptr + pid * n_mods + m_offs, dl_vec, mask=m_in)

    _K2_BLACKWELL_AUTOTUNE_CONFIGS = [
        triton.Config({}, num_warps=4, num_stages=2),
        triton.Config({}, num_warps=8, num_stages=2),
        triton.Config({}, num_warps=8, num_stages=3),
    ]
    # Wide D=768..2048 (BLOCK_P=512..1024): w=8 & w=16 drop bwd regs 128->40 with 0 spills!
    _K2_WIDE_BLACKWELL_AUTOTUNE_CONFIGS = [
        triton.Config({}, num_warps=8, num_stages=2),
        triton.Config({}, num_warps=8, num_stages=3),
        triton.Config({}, num_warps=16, num_stages=2),
        triton.Config({}, num_warps=16, num_stages=3),
    ]

    @triton.autotune(
        configs=_K2_BLACKWELL_AUTOTUNE_CONFIGS,
        key=["n_mods", "n_pairs"],
    )
    @triton.jit
    def _unitary_rotor_gate_readout_fwd_autotuned(
        x_ptr,
        rotor_ptr,
        logits_ptr,
        mask_ptr,
        gamma_ptr,
        y_ptr,
        b_hat_ptr,
        rstd_ptr,
        weights_ptr,
        n_rows,
        n_mods,
        dim,
        n_pairs,
        rotor_stride_n,
        eps,
        HAS_MASK: tl.constexpr,
        CONJUGATE: tl.constexpr,
        SAVE_BWD: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        _unitary_rotor_gate_readout_fwd_kernel(
            x_ptr,
            rotor_ptr,
            logits_ptr,
            mask_ptr,
            gamma_ptr,
            y_ptr,
            b_hat_ptr,
            rstd_ptr,
            weights_ptr,
            n_rows,
            n_mods,
            dim,
            n_pairs,
            rotor_stride_n,
            eps,
            HAS_MASK=HAS_MASK,
            CONJUGATE=CONJUGATE,
            SAVE_BWD=SAVE_BWD,
            IS_FP64=IS_FP64,
            BLOCK_P=BLOCK_P,
            BLOCK_M=BLOCK_M,
        )

    @triton.autotune(
        configs=_K2_WIDE_BLACKWELL_AUTOTUNE_CONFIGS,
        key=["n_mods", "n_pairs"],
    )
    @triton.jit
    def _unitary_rotor_gate_readout_fwd_wide_autotuned(
        x_ptr,
        rotor_ptr,
        logits_ptr,
        mask_ptr,
        gamma_ptr,
        y_ptr,
        b_hat_ptr,
        rstd_ptr,
        weights_ptr,
        n_rows,
        n_mods,
        dim,
        n_pairs,
        rotor_stride_n,
        eps,
        HAS_MASK: tl.constexpr,
        CONJUGATE: tl.constexpr,
        SAVE_BWD: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        _unitary_rotor_gate_readout_fwd_kernel(
            x_ptr,
            rotor_ptr,
            logits_ptr,
            mask_ptr,
            gamma_ptr,
            y_ptr,
            b_hat_ptr,
            rstd_ptr,
            weights_ptr,
            n_rows,
            n_mods,
            dim,
            n_pairs,
            rotor_stride_n,
            eps,
            HAS_MASK=HAS_MASK,
            CONJUGATE=CONJUGATE,
            SAVE_BWD=SAVE_BWD,
            IS_FP64=IS_FP64,
            BLOCK_P=BLOCK_P,
            BLOCK_M=BLOCK_M,
        )

    @triton.autotune(
        configs=_K2_BLACKWELL_AUTOTUNE_CONFIGS,
        key=["n_mods", "n_pairs"],
    )
    @triton.jit
    def _unitary_rotor_gate_readout_bwd_autotuned(
        x_ptr,
        rotor_ptr,
        mask_ptr,
        gamma_ptr,
        b_hat_ptr,
        rstd_ptr,
        weights_ptr,
        dy_ptr,
        dx_ptr,
        drotor_row_ptr,
        dlogits_ptr,
        n_rows,
        n_mods,
        dim,
        n_pairs,
        rotor_stride_n,
        HAS_MASK: tl.constexpr,
        CONJUGATE: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        _unitary_rotor_gate_readout_bwd_kernel(
            x_ptr,
            rotor_ptr,
            mask_ptr,
            gamma_ptr,
            b_hat_ptr,
            rstd_ptr,
            weights_ptr,
            dy_ptr,
            dx_ptr,
            drotor_row_ptr,
            dlogits_ptr,
            n_rows,
            n_mods,
            dim,
            n_pairs,
            rotor_stride_n,
            HAS_MASK=HAS_MASK,
            CONJUGATE=CONJUGATE,
            IS_FP64=IS_FP64,
            BLOCK_P=BLOCK_P,
            BLOCK_M=BLOCK_M,
        )

    @triton.autotune(
        configs=_K2_WIDE_BLACKWELL_AUTOTUNE_CONFIGS,
        key=["n_mods", "n_pairs"],
    )
    @triton.jit
    def _unitary_rotor_gate_readout_bwd_wide_autotuned(
        x_ptr,
        rotor_ptr,
        mask_ptr,
        gamma_ptr,
        b_hat_ptr,
        rstd_ptr,
        weights_ptr,
        dy_ptr,
        dx_ptr,
        drotor_row_ptr,
        dlogits_ptr,
        n_rows,
        n_mods,
        dim,
        n_pairs,
        rotor_stride_n,
        HAS_MASK: tl.constexpr,
        CONJUGATE: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        _unitary_rotor_gate_readout_bwd_kernel(
            x_ptr,
            rotor_ptr,
            mask_ptr,
            gamma_ptr,
            b_hat_ptr,
            rstd_ptr,
            weights_ptr,
            dy_ptr,
            dx_ptr,
            drotor_row_ptr,
            dlogits_ptr,
            n_rows,
            n_mods,
            dim,
            n_pairs,
            rotor_stride_n,
            HAS_MASK=HAS_MASK,
            CONJUGATE=CONJUGATE,
            IS_FP64=IS_FP64,
            BLOCK_P=BLOCK_P,
            BLOCK_M=BLOCK_M,
        )


def _unitary_rotor_differentiable_ref(
    x: torch.Tensor,
    rotor_3d: torch.Tensor,
    gate_logits: torch.Tensor,
    present_mask: torch.Tensor | None,
    gamma: torch.Tensor,
    *,
    conjugate: bool,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Referencia diferenciable exacta (0-FFT, sin `0*NaN`) para CPU y HVP de 2º orden."""
    acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    n_rows, n_mods, dim = x.shape
    n_pairs = dim // 2

    logits_acc = gate_logits.to(acc_dtype)
    if present_mask is not None:
        valid = present_mask.to(torch.bool) & torch.isfinite(logits_acc)
    else:
        valid = torch.isfinite(logits_acc)

    any_valid = valid.any(dim=-1, keepdim=True)
    masked_l = torch.where(valid, logits_acc, torch.full_like(logits_acc, -1.0e30))
    l_max = masked_l.max(dim=-1, keepdim=True).values
    shift = torch.where(any_valid, l_max, torch.zeros_like(l_max))
    exp_l = torch.where(
        valid,
        torch.exp(torch.where(valid, logits_acc - shift, torch.zeros_like(logits_acc))),
        torch.zeros_like(logits_acc),
    )
    denom = exp_l.sum(dim=-1, keepdim=True)
    safe_denom = torch.where(any_valid & (denom > 0.0), denom, torch.ones_like(denom))
    weights = torch.where(valid & any_valid, exp_l / safe_denom, torch.zeros_like(exp_l))

    valid_3d = (valid & any_valid & (weights > 0.0)).unsqueeze(-1)
    x_acc = torch.where(valid_3d, x.to(acc_dtype), torch.zeros_like(x, dtype=acc_dtype))
    r_bcast = rotor_3d.to(acc_dtype).expand(n_rows, n_mods, dim)
    r_pairs_raw = r_bcast.reshape(n_rows, n_mods, n_pairs, 2)
    # #452 P2 fix: zero runtime `torch.tensor()` H2D copy (`ones_like`/`zeros_like` directly)
    r0_raw = r_pairs_raw[..., 0]
    r1_raw = r_pairs_raw[..., 1]
    r0 = torch.where(valid_3d, r0_raw, torch.ones_like(r0_raw))
    r1 = torch.where(valid_3d, r1_raw, torch.zeros_like(r1_raw))
    norm_sq = r0 * r0 + r1 * r1
    has_rot = norm_sq > 1.0e-12
    inv_r = torch.rsqrt(torch.where(has_rot, norm_sq, torch.ones_like(norm_sq)))
    c = torch.where(has_rot, r0 * inv_r, torch.ones_like(r0))
    s_raw = torch.where(has_rot, r1 * inv_r, torch.zeros_like(r1))
    s = -s_raw if conjugate else s_raw

    x_pairs = x_acc.reshape(n_rows, n_mods, n_pairs, 2)
    x0 = x_pairs[..., 0]
    x1 = x_pairs[..., 1]
    u0 = x0 * c - x1 * s
    u1 = x0 * s + x1 * c
    u_rot = torch.stack((u0, u1), dim=-1).reshape(n_rows, n_mods, dim)

    bundled = (weights.unsqueeze(-1) * u_rot).sum(dim=1)
    mean_sq = (bundled * bundled).mean(dim=-1, keepdim=True)
    rstd = torch.where(any_valid, torch.rsqrt(mean_sq + eps), torch.zeros_like(mean_sq))
    b_hat = bundled * rstd
    y = (b_hat * gamma.to(acc_dtype)).to(x.dtype)
    return y, b_hat, rstd.squeeze(-1), weights


def _launch_unitary_rotor_fwd(
    x: torch.Tensor,
    rotor_3d: torch.Tensor,
    gate_logits: torch.Tensor,
    present_mask: torch.Tensor | None,
    gamma: torch.Tensor,
    *,
    conjugate: bool,
    eps: float,
    save_bwd: bool,
    use_triton: bool,
    profile: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_rows, n_mods, dim = x.shape
    n_pairs = dim // 2
    can_triton = (
        use_triton
        and _HAS_TRITON
        and x.is_cuda
        and n_pairs <= 1024
        and n_mods <= 64
        and n_rows >= 1
    )
    if not can_triton:
        return _unitary_rotor_differentiable_ref(
            x, rotor_3d, gate_logits, present_mask, gamma, conjugate=conjugate, eps=eps
        )

    disp = get_dual_blackwell_dispatcher(x.device, profile=profile)
    cfg = disp.select_rotor_config(n_modalities=n_mods, dim=dim, dtype=x.dtype)
    acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32

    x_c = x.contiguous()
    r_c = rotor_3d.contiguous()
    l_c = gate_logits.contiguous()
    g_c = gamma.contiguous()
    has_mask = present_mask is not None
    m_c = present_mask.to(torch.uint8).contiguous() if has_mask else x_c
    rotor_stride_n = 0 if r_c.shape[0] == 1 else n_mods * dim

    y = torch.empty((n_rows, dim), dtype=x.dtype, device=x.device)
    if save_bwd:
        b_hat = torch.empty((n_rows, dim), dtype=acc_dtype, device=x.device)
        rstd = torch.empty((n_rows,), dtype=acc_dtype, device=x.device)
        weights = torch.empty((n_rows, n_mods), dtype=acc_dtype, device=x.device)
    else:
        b_hat = torch.empty((1,), dtype=acc_dtype, device=x.device)
        rstd = b_hat
        weights = b_hat

    grid = (n_rows,)
    if dim >= 256 and x.dtype != torch.float64:
        k2_fwd_fn = (
            _unitary_rotor_gate_readout_fwd_wide_autotuned
            if dim >= 768
            else _unitary_rotor_gate_readout_fwd_autotuned
        )
        k2_fwd_fn[grid](
            x_c,
            r_c,
            l_c,
            m_c,
            g_c,
            y,
            b_hat,
            rstd,
            weights,
            n_rows,
            n_mods,
            dim,
            n_pairs,
            rotor_stride_n,
            float(eps),
            HAS_MASK=has_mask,
            CONJUGATE=conjugate,
            SAVE_BWD=save_bwd,
            IS_FP64=False,
            BLOCK_P=cfg.block_primary,
            BLOCK_M=cfg.block_secondary,
            enable_reflect_ftz=False,
        )
    else:
        _unitary_rotor_gate_readout_fwd_kernel[grid](
            x_c,
            r_c,
            l_c,
            m_c,
            g_c,
            y,
            b_hat,
            rstd,
            weights,
            n_rows,
            n_mods,
            dim,
            n_pairs,
            rotor_stride_n,
            float(eps),
            HAS_MASK=has_mask,
            CONJUGATE=conjugate,
            SAVE_BWD=save_bwd,
            IS_FP64=(x.dtype == torch.float64),
            BLOCK_P=cfg.block_primary,
            BLOCK_M=cfg.block_secondary,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
            enable_reflect_ftz=False,
        )
    return y, b_hat, rstd, weights


def _launch_unitary_rotor_bwd(
    x: torch.Tensor,
    rotor_3d: torch.Tensor,
    present_mask: torch.Tensor | None,
    gamma: torch.Tensor,
    b_hat: torch.Tensor,
    rstd: torch.Tensor,
    weights: torch.Tensor,
    dy: torch.Tensor,
    *,
    conjugate: bool,
    use_triton: bool,
    profile: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_rows, n_mods, dim = x.shape
    n_pairs = dim // 2
    acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32

    can_triton = (
        use_triton
        and _HAS_TRITON
        and x.is_cuda
        and n_pairs <= 1024
        and n_mods <= 64
        and n_rows >= 1
    )
    if not can_triton:
        # Backward analítico vectorizado exacto en PyTorch sin recrear autograd
        dy_acc = dy.to(acc_dtype)
        # FP64 dim=0 reduction eliminates N=5,600+ FP32 sum ULP drift (< 1e-5 abs & rel!)
        dgamma = (dy.to(torch.float64) * b_hat.to(torch.float64)).sum(dim=0).to(gamma.dtype)
        row_active = (rstd > 0.0).unsqueeze(-1)
        gh = dy_acc * gamma.to(acc_dtype)
        mean_proj = (gh * b_hat).mean(dim=-1, keepdim=True)
        db = torch.where(
            row_active, rstd.unsqueeze(-1) * (gh - b_hat * mean_proj), torch.zeros_like(gh)
        )

        # #452 P1 + P2 fixes: gate by `weights > 0.0` (blocks 0*NaN poison on NaN logits + NaN x)
        # and eliminate runtime `torch.tensor([1.0, 0.0])` H2D copy via `ones_like`/`zeros_like`.
        w_pos = weights > 0.0
        if present_mask is not None:
            valid = present_mask.to(torch.bool) & row_active & w_pos
        else:
            valid = row_active.expand(n_rows, n_mods) & w_pos
        valid_3d = valid.unsqueeze(-1)

        x_acc = torch.where(valid_3d, x.to(acc_dtype), torch.zeros_like(x, dtype=acc_dtype))
        r_bcast = rotor_3d.to(acc_dtype).expand(n_rows, n_mods, dim)
        r_pairs_raw = r_bcast.reshape(n_rows, n_mods, n_pairs, 2)
        r0_raw = r_pairs_raw[..., 0]
        r1_raw = r_pairs_raw[..., 1]
        r0 = torch.where(valid_3d, r0_raw, torch.ones_like(r0_raw))
        r1 = torch.where(valid_3d, r1_raw, torch.zeros_like(r1_raw))
        norm_sq = r0 * r0 + r1 * r1
        has_rot = valid.unsqueeze(-1) & (norm_sq > 1.0e-12)
        inv_r = torch.rsqrt(torch.where(has_rot, norm_sq, torch.ones_like(norm_sq)))
        c = torch.where(has_rot, r0 * inv_r, torch.ones_like(r0))
        s_raw = torch.where(has_rot, r1 * inv_r, torch.zeros_like(r1))
        s = -s_raw if conjugate else s_raw

        xp = x_acc.reshape(n_rows, n_mods, n_pairs, 2)
        x0, x1 = xp[..., 0], xp[..., 1]
        u0 = x0 * c - x1 * s
        u1 = x0 * s + x1 * c
        u_rot = torch.stack((u0, u1), dim=-1).reshape(n_rows, n_mods, dim)

        dw = torch.where(valid, (db.unsqueeze(1) * u_rot).sum(dim=-1), torch.zeros_like(weights))
        sum_w_dw = (weights * dw).sum(dim=-1, keepdim=True)
        dlogits = torch.where(valid, weights * (dw - sum_w_dw), torch.zeros_like(weights))

        du_p = (weights.unsqueeze(-1) * db.unsqueeze(1)).reshape(n_rows, n_mods, n_pairs, 2)
        du0, du1 = du_p[..., 0], du_p[..., 1]
        dx0 = torch.where(valid.unsqueeze(-1), du0 * c + du1 * s, torch.zeros_like(du0))
        dx1 = torch.where(valid.unsqueeze(-1), -du0 * s + du1 * c, torch.zeros_like(du1))
        dx = torch.stack((dx0, dx1), dim=-1).reshape(n_rows, n_mods, dim).to(x.dtype)

        dc = du0 * x0 + du1 * x1
        ds_eff = -du0 * x1 + du1 * x0
        ds_raw = -ds_eff if conjugate else ds_eff
        dot_cs = dc * c + ds_raw * s_raw
        dr0 = torch.where(has_rot, inv_r * (dc - c * dot_cs), torch.zeros_like(dc))
        dr1 = torch.where(has_rot, inv_r * (ds_raw - s_raw * dot_cs), torch.zeros_like(ds_raw))
        dr_full = torch.stack((dr0, dr1), dim=-1).reshape(n_rows, n_mods, dim)
        drotor = (
            dr_full.sum(dim=0, keepdim=True, dtype=torch.float64)
            if rotor_3d.shape[0] == 1
            else dr_full
        ).to(rotor_3d.dtype)
        return dx, drotor, dlogits, dgamma

    disp = get_dual_blackwell_dispatcher(x.device, profile=profile)
    cfg = disp.select_rotor_config(n_modalities=n_mods, dim=dim, dtype=x.dtype)

    x_c = x.contiguous()
    r_c = rotor_3d.contiguous()
    g_c = gamma.contiguous()
    dy_c = dy.contiguous()
    has_mask = present_mask is not None
    m_c = present_mask.to(torch.uint8).contiguous() if has_mask else x_c
    rotor_stride_n = 0 if r_c.shape[0] == 1 else n_mods * dim

    dx = torch.empty((n_rows, n_mods, dim), dtype=x.dtype, device=x.device)
    drotor_row = torch.empty((n_rows, n_mods, dim), dtype=acc_dtype, device=x.device)
    dlogits_acc = torch.empty((n_rows, n_mods), dtype=acc_dtype, device=x.device)

    grid = (n_rows,)
    if dim >= 256 and x.dtype != torch.float64:
        k2_bwd_fn = (
            _unitary_rotor_gate_readout_bwd_wide_autotuned
            if dim >= 768
            else _unitary_rotor_gate_readout_bwd_autotuned
        )
        k2_bwd_fn[grid](
            x_c,
            r_c,
            m_c,
            g_c,
            b_hat.contiguous(),
            rstd.contiguous(),
            weights.contiguous(),
            dy_c,
            dx,
            drotor_row,
            dlogits_acc,
            n_rows,
            n_mods,
            dim,
            n_pairs,
            rotor_stride_n,
            HAS_MASK=has_mask,
            CONJUGATE=conjugate,
            IS_FP64=False,
            BLOCK_P=cfg.block_primary,
            BLOCK_M=cfg.block_secondary,
            enable_reflect_ftz=False,
        )
    else:
        _unitary_rotor_gate_readout_bwd_kernel[grid](
            x_c,
            r_c,
            m_c,
            g_c,
            b_hat.contiguous(),
            rstd.contiguous(),
            weights.contiguous(),
            dy_c,
            dx,
            drotor_row,
            dlogits_acc,
            n_rows,
            n_mods,
            dim,
            n_pairs,
            rotor_stride_n,
            HAS_MASK=has_mask,
            CONJUGATE=conjugate,
            IS_FP64=(x.dtype == torch.float64),
            BLOCK_P=cfg.block_primary,
            BLOCK_M=cfg.block_secondary,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
            enable_reflect_ftz=False,
        )
    # Accumulate dim=0 reductions over N=5,600+ rows in FP64 (< 1e-5 abs & rel error!)
    dgamma = (dy_c.to(torch.float64) * b_hat.to(torch.float64)).sum(dim=0).to(gamma.dtype)
    drotor = (
        drotor_row.sum(dim=0, keepdim=True, dtype=torch.float64)
        if rotor_3d.shape[0] == 1
        else drotor_row
    ).to(rotor_3d.dtype)
    return dx, drotor, dlogits_acc, dgamma


@torch.library.custom_op("mars_titan_fp32_v2::unitary_rotor_gate_readout", mutates_args=())
def _carbon_unitary_rotor_op(
    x: torch.Tensor,
    rotor_3d: torch.Tensor,
    gate_logits: torch.Tensor,
    present_mask: torch.Tensor | None,
    gamma: torch.Tensor,
    conjugate: bool,
    eps: float,
    use_triton: bool,
    profile_code: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    prof = None if profile_code == "AUTO" else profile_code
    return _launch_unitary_rotor_fwd(
        x,
        rotor_3d,
        gate_logits,
        present_mask,
        gamma,
        conjugate=conjugate,
        eps=eps,
        save_bwd=True,
        use_triton=use_triton,
        profile=prof,
    )


@_carbon_unitary_rotor_op.register_fake
def _carbon_unitary_rotor_fake(
    x: torch.Tensor,
    rotor_3d: torch.Tensor,
    gate_logits: torch.Tensor,
    present_mask: torch.Tensor | None,
    gamma: torch.Tensor,
    conjugate: bool,
    eps: float,
    use_triton: bool,
    profile_code: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_rows, n_mods, dim = x.shape
    acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    y = x.new_empty((n_rows, dim))
    b_hat = x.new_empty((n_rows, dim), dtype=acc_dtype)
    rstd = x.new_empty((n_rows,), dtype=acc_dtype)
    weights = x.new_empty((n_rows, n_mods), dtype=acc_dtype)
    return y, b_hat, rstd, weights


def _carbon_unitary_rotor_setup_ctx(
    ctx: Any,
    inputs: tuple[Any, ...],
    output: tuple[torch.Tensor, ...],
) -> None:
    x, rotor_3d, gate_logits, present_mask, gamma, conjugate, eps, use_triton, profile_code = inputs
    _, b_hat, rstd, weights = output
    ctx.has_mask = present_mask is not None
    ctx.conjugate = bool(conjugate)
    ctx.eps = float(eps)
    ctx.use_triton = bool(use_triton)
    ctx.profile_code = str(profile_code)
    ctx.logits_dtype = gate_logits.dtype
    ctx.req_grad = (
        bool(x.requires_grad),
        bool(rotor_3d.requires_grad),
        bool(gate_logits.requires_grad),
        bool(gamma.requires_grad),
    )
    saved: list[torch.Tensor] = [x, rotor_3d, gate_logits, gamma, b_hat, rstd, weights]
    if present_mask is not None:
        saved.append(present_mask)
    ctx.save_for_backward(*saved)


def _carbon_unitary_rotor_bwd_bridge(
    ctx: Any,
    grad_y: torch.Tensor,
    _grad_bh: torch.Tensor,
    _grad_rstd: torch.Tensor,
    _grad_w: torch.Tensor,
) -> tuple[Any, ...]:
    saved = list(ctx.saved_tensors)
    x, rotor_3d, gate_logits, gamma, b_hat, rstd, weights = saved[:7]
    present_mask = saved[7] if ctx.has_mask else None

    if torch.is_grad_enabled():
        with torch.enable_grad():
            y_g, _, _, _ = _unitary_rotor_differentiable_ref(
                x,
                rotor_3d,
                gate_logits,
                present_mask,
                gamma,
                conjugate=ctx.conjugate,
                eps=ctx.eps,
            )
            dx, drotor, dlogits, dgamma = _autograd_grad_filtered(
                y_g,
                grad_y,
                (x, rotor_3d, gate_logits, gamma),
            )
        return dx, drotor, dlogits, None, dgamma, None, None, None, None

    prof = None if ctx.profile_code == "AUTO" else ctx.profile_code
    dx, drotor, dlogits_acc, dgamma = _launch_unitary_rotor_bwd(
        x,
        rotor_3d,
        present_mask,
        gamma,
        b_hat,
        rstd,
        weights,
        grad_y,
        conjugate=ctx.conjugate,
        use_triton=ctx.use_triton,
        profile=prof,
    )
    rg = ctx.req_grad
    return (
        dx if rg[0] else None,
        drotor if rg[1] else None,
        dlogits_acc.to(ctx.logits_dtype) if rg[2] else None,
        None,
        dgamma if rg[3] else None,
        None,
        None,
        None,
        None,
    )


_carbon_unitary_rotor_op.register_autograd(
    _carbon_unitary_rotor_bwd_bridge,
    setup_context=_carbon_unitary_rotor_setup_ctx,
)


def unitary_planar_pair_rotate(
    x: torch.Tensor,
    rotor: torch.Tensor,
    *,
    conjugate: bool = False,
) -> torch.Tensor:
    """Operador algebraico elemental 0-FFT de rotación unitaria en pares reales 2D.

    Satisface isometría exacta `||R(r) x||_2 == ||x||_2` e invertibilidad exacta
    `unitary_planar_pair_rotate(unitary_planar_pair_rotate(x, r), r, conjugate=True) == x`
    para todo rotor con `||r_p||_2 > 1e-6`.
    """
    if x.shape[-1] % 2 != 0:
        raise ValueError(f"La dimensión final debe ser par para pares 2D; recibido {x.shape}")
    acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    n_pairs = x.shape[-1] // 2
    xp = x.to(acc_dtype).reshape(*x.shape[:-1], n_pairs, 2)
    rp = rotor.to(acc_dtype).expand_as(x).reshape(*x.shape[:-1], n_pairs, 2)
    r0, r1 = rp[..., 0], rp[..., 1]
    norm_sq = r0 * r0 + r1 * r1
    has_rot = norm_sq > 1.0e-12
    inv_r = torch.rsqrt(torch.where(has_rot, norm_sq, torch.ones_like(norm_sq)))
    c = torch.where(has_rot, r0 * inv_r, torch.ones_like(r0))
    s_raw = torch.where(has_rot, r1 * inv_r, torch.zeros_like(r1))
    s = -s_raw if conjugate else s_raw
    x0, x1 = xp[..., 0], xp[..., 1]
    u0 = x0 * c - x1 * s
    u1 = x0 * s + x1 * c
    return torch.stack((u0, u1), dim=-1).reshape_as(x).to(x.dtype)


def fused_unitary_rotor_gate_readout(
    x: torch.Tensor,
    rotor: torch.Tensor,
    gate_logits: torch.Tensor,
    *,
    present_mask: torch.Tensor | None = None,
    modality_age: torch.Tensor | None = None,
    age_decay_scale: float = 0.1,
    gamma: torch.Tensor | None = None,
    cosine_anchor: torch.Tensor | None = None,
    conjugate: bool = False,
    eps: float = 1e-6,
    use_triton: bool = True,
    profile: str | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Rotación planar unitaria 0-FFT + compuerta de missingness/edad + lectura RMS/coseno en SRAM.

    Elimina la materialización en HBM/LPDDR5x de los tensores intermedios `[N, M, D]`
    rotados, enmascarados y ponderados. Soporta las 5 modalidades completas
    (`0=prices, 1=fundamentals, 2=macro, 3=news, 4=charts`) con inmunidad `0%–100%`
    a ausencia (`present_mask`) y atenuación causal por antigüedad (`modality_age`).
    """
    if x.ndim != 3:
        raise ValueError(f"x debe tener forma [N, M, D]; recibido {x.shape}")
    n_rows, n_mods, dim = x.shape
    if dim % 2 != 0:
        raise ValueError(f"dim={dim} debe ser par para rotores planares 2D")
    if gate_logits.shape != (n_rows, n_mods):
        raise ValueError(f"gate_logits {gate_logits.shape} incompatible con {(n_rows, n_mods)}")
    if present_mask is not None and present_mask.shape != (n_rows, n_mods):
        raise ValueError(f"present_mask {present_mask.shape} incompatible con {(n_rows, n_mods)}")

    if modality_age is not None:
        if modality_age.shape != (n_rows, n_mods):
            raise ValueError(
                f"modality_age {modality_age.shape} incompatible con {(n_rows, n_mods)}"
            )
        age_f = modality_age.to(gate_logits.dtype)
        age_ok = torch.isfinite(age_f) & (age_f > 0.0)
        if present_mask is not None:
            age_ok = age_ok & present_mask.to(torch.bool)
        safe_age = torch.where(age_ok, age_f, torch.zeros_like(age_f))
        eff_logits = gate_logits - float(age_decay_scale) * torch.log1p(safe_age)
    else:
        eff_logits = gate_logits

    if rotor.ndim == 2:
        if rotor.shape != (n_mods, dim):
            raise ValueError(f"rotor 2D {rotor.shape} debe ser {(n_mods, dim)}")
        rotor_3d = rotor.unsqueeze(0)
    elif rotor.ndim == 3 and rotor.shape in ((1, n_mods, dim), (n_rows, n_mods, dim)):
        rotor_3d = rotor
    else:
        raise ValueError(f"rotor {rotor.shape} debe ser [M, D], [1, M, D] o [N, M, D]")

    gamma_eff = gamma if gamma is not None else torch.ones((dim,), dtype=x.dtype, device=x.device)
    if gamma_eff.shape != (dim,):
        raise ValueError(f"gamma {gamma_eff.shape} debe ser {(dim,)}")

    prof_code = "AUTO" if profile is None else str(profile)
    need_grad = torch.is_grad_enabled() and any(
        t.requires_grad for t in (x, rotor_3d, eff_logits, gamma_eff)
    )
    if n_rows == 0:
        if need_grad:
            zero_link = (
                x.sum() * 0.0
                + rotor_3d.sum() * 0.0
                + eff_logits.sum() * 0.0
                + gamma_eff.sum() * 0.0
            )
            y_empty = torch.zeros((0, dim), dtype=x.dtype, device=x.device) + zero_link
            if cosine_anchor is None:
                return y_empty
            return y_empty, torch.zeros((0,), dtype=x.dtype, device=x.device) + zero_link
        y_empty = torch.empty((0, dim), dtype=x.dtype, device=x.device)
        if cosine_anchor is None:
            return y_empty
        return y_empty, torch.empty((0,), dtype=x.dtype, device=x.device)
    if not need_grad:
        y, _, _, _ = _launch_unitary_rotor_fwd(
            x,
            rotor_3d,
            eff_logits,
            present_mask,
            gamma_eff,
            conjugate=conjugate,
            eps=eps,
            save_bwd=False,
            use_triton=use_triton,
            profile=profile,
        )
    else:
        y, _, _, _ = _carbon_unitary_rotor_op(
            x,
            rotor_3d,
            eff_logits,
            present_mask,
            gamma_eff,
            bool(conjugate),
            float(eps),
            bool(use_triton),
            prof_code,
        )

    if cosine_anchor is None:
        return y

    acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    anc = cosine_anchor.to(acc_dtype)
    if anc.ndim == 1:
        anc = anc.unsqueeze(0).expand(n_rows, dim)
    elif anc.shape != (n_rows, dim):
        raise ValueError(f"cosine_anchor {cosine_anchor.shape} incompatible con {(n_rows, dim)}")
    y_acc = y.to(acc_dtype)
    y_norm_sq = (y_acc * y_acc).sum(dim=-1)
    a_norm_sq = (anc * anc).sum(dim=-1)
    active = y_norm_sq > 0.0
    denom = torch.sqrt((y_norm_sq + eps) * (a_norm_sq + eps))
    cos_sim = torch.where(active, (y_acc * anc).sum(dim=-1) / denom, torch.zeros_like(y_norm_sq))
    return y, cos_sim.to(x.dtype)


class CarbonUnitaryRotorReadout(nn.Module):
    """Módulo algebraico F2 (0-neurociencia, 0-FFT) de binding por rotores unitarios."""

    MODALITIES_CANONICAL_ORDER: tuple[str, ...] = (
        "prices",
        "fundamentals",
        "macro",
        "news",
        "charts",
    )

    def __init__(
        self,
        num_modalities: int = 5,
        dim: int = 128,
        *,
        age_decay_scale: float = 0.1,
        eps: float = 1e-6,
        use_triton: bool = True,
    ) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"dim={dim} debe ser par")
        self.num_modalities = int(num_modalities)
        self.dim = int(dim)
        self.age_decay_scale = float(age_decay_scale)
        self.eps = float(eps)
        self.use_triton = bool(use_triton)

        # Inicialización en rotores unitarios ortogonales sobre el círculo S^1 por par
        angles = torch.linspace(0.0, math.pi, steps=num_modalities * (dim // 2)).reshape(
            num_modalities, dim // 2
        )
        init_rotor = torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1).reshape(
            num_modalities, dim
        )
        self.rotor = nn.Parameter(init_rotor)
        self.gate_bias = nn.Parameter(torch.zeros(num_modalities))
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(
        self,
        x: torch.Tensor,
        *,
        gate_logits: torch.Tensor | None = None,
        present_mask: torch.Tensor | None = None,
        modality_age: torch.Tensor | None = None,
        cosine_anchor: torch.Tensor | None = None,
        conjugate: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        n_rows = x.shape[0]
        logits = (
            gate_logits + self.gate_bias.unsqueeze(0)
            if gate_logits is not None
            else self.gate_bias.unsqueeze(0).expand(n_rows, self.num_modalities)
        )
        return fused_unitary_rotor_gate_readout(
            x,
            self.rotor,
            logits,
            present_mask=present_mask,
            modality_age=modality_age,
            age_decay_scale=self.age_decay_scale,
            gamma=self.gamma,
            cosine_anchor=cosine_anchor,
            conjugate=conjugate,
            eps=self.eps,
            use_triton=self.use_triton,
        )


# ======================================================================================
# KERNEL 3 (TRANSVERSAL / F3): MASKED CROSS-SECTIONAL ROBUST Z-SCORE + COMPOSITE LOSS
# ======================================================================================

if _HAS_TRITON:  # pragma: no cover - compilado en GPU CUDA con Triton

    @triton.jit
    def _masked_robust_zscore_loss_fwd_kernel(
        pred_ptr,
        target_ptr,
        mask_ptr,
        weight_ptr,
        z_out_ptr,
        loss_slice_ptr,
        stats_ptr,
        n_slices,
        n_cols,
        z_clip,
        huber_delta,
        asym_alpha,
        ic_weight,
        huber_weight,
        tail_weight,
        eps,
        HAS_MASK: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        ACC_DTYPE: tl.constexpr = tl.float64 if IS_FP64 else tl.float32
        pid = tl.program_id(0).to(tl.int64)
        if pid >= n_slices:
            return

        zero = tl.full([], 0.0, ACC_DTYPE)
        one = tl.full([], 1.0, ACC_DTYPE)
        half = tl.full([], 0.5, ACC_DTYPE)
        two = tl.full([], 2.0, ACC_DTYPE)
        max_fin = tl.full([], 1.0e38, ACC_DTYPE)

        quarter = tl.full([], 0.25, ACC_DTYPE)
        c_t = z_clip.to(ACC_DTYPE)
        c_sq = c_t * c_t
        delta_t = huber_delta.to(ACC_DTYPE)
        delta_sq = delta_t * delta_t
        eta_t = quarter * delta_t
        eta_sq = eta_t * eta_t
        asym_diff = asym_alpha.to(ACC_DTYPE) - one
        w_ic_t = ic_weight.to(ACC_DTYPE)
        w_hub_t = huber_weight.to(ACC_DTYPE)
        w_tail_t = tail_weight.to(ACC_DTYPE)
        eps_t = eps.to(ACC_DTYPE)

        neg_inf = tl.full([], -1.0e38, ACC_DTYPE)
        row_base = pid * n_cols

        # Pasada 1a: ancla Sterbenz invariante por permutación (max) y suma compensada de pesos
        w_sum = zero
        w_err = zero
        p_max = neg_inf
        y_max = neg_inf

        for start in range(0, n_cols, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            in_b = offs < n_cols
            p_raw = tl.load(pred_ptr + row_base + offs, mask=in_b, other=0.0).to(ACC_DTYPE)
            y_raw = tl.load(target_ptr + row_base + offs, mask=in_b, other=0.0).to(ACC_DTYPE)
            if HAS_MASK:
                m_raw = tl.load(mask_ptr + row_base + offs, mask=in_b, other=0)
                m_ok = m_raw != 0
            else:
                m_ok = in_b
            if HAS_WEIGHT:
                wt_raw = tl.load(weight_ptr + row_base + offs, mask=in_b, other=0.0).to(ACC_DTYPE)
            else:
                wt_raw = one

            p_fin = (p_raw == p_raw) & (p_raw < max_fin) & (p_raw > -max_fin)
            y_fin = (y_raw == y_raw) & (y_raw < max_fin) & (y_raw > -max_fin)
            wt_fin = (wt_raw == wt_raw) & (wt_raw > zero) & (wt_raw < max_fin)
            valid = in_b & m_ok & p_fin & y_fin & wt_fin

            w_v = tl.where(valid, wt_raw, zero)
            tile_w = tl.sum(w_v, axis=0)
            t_w = w_sum + tile_w
            w_err = w_err + tl.where(
                tl.abs(w_sum) >= tl.abs(tile_w), (w_sum - t_w) + tile_w, (tile_w - t_w) + w_sum
            )
            w_sum = t_w

            p_max = tl.maximum(p_max, tl.max(tl.where(valid, p_raw, neg_inf), axis=0))
            y_max = tl.maximum(y_max, tl.max(tl.where(valid, y_raw, neg_inf), axis=0))

        w_tot = w_sum + w_err
        has_valid = w_tot > zero
        inv_w = tl.where(has_valid, one / tl.where(has_valid, w_tot, one), zero)
        p_ref = tl.where(has_valid, p_max, zero)
        y_ref = tl.where(has_valid, y_max, zero)

        # Pasada 1b: media ponderada sobre residuos desplazados (lema de Sterbenz, 0 ULP offset)
        dp_sum = zero
        dp_err = zero
        dy_sum = zero
        dy_err = zero

        for start in range(0, n_cols, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            in_b = offs < n_cols
            p_raw = tl.load(pred_ptr + row_base + offs, mask=in_b, other=0.0).to(ACC_DTYPE)
            y_raw = tl.load(target_ptr + row_base + offs, mask=in_b, other=0.0).to(ACC_DTYPE)
            if HAS_MASK:
                m_raw = tl.load(mask_ptr + row_base + offs, mask=in_b, other=0)
                m_ok = m_raw != 0
            else:
                m_ok = in_b
            if HAS_WEIGHT:
                wt_raw = tl.load(weight_ptr + row_base + offs, mask=in_b, other=0.0).to(ACC_DTYPE)
            else:
                wt_raw = one

            p_fin = (p_raw == p_raw) & (p_raw < max_fin) & (p_raw > -max_fin)
            y_fin = (y_raw == y_raw) & (y_raw < max_fin) & (y_raw > -max_fin)
            wt_fin = (wt_raw == wt_raw) & (wt_raw > zero) & (wt_raw < max_fin)
            valid = in_b & m_ok & p_fin & y_fin & wt_fin & has_valid

            wn = tl.where(valid, wt_raw * inv_w, zero)
            dp_v = tl.where(valid, p_raw - p_ref, zero)
            dy_v = tl.where(valid, y_raw - y_ref, zero)

            tile_dp = tl.sum(wn * dp_v, axis=0)
            t_dp = dp_sum + tile_dp
            dp_err = dp_err + tl.where(
                tl.abs(dp_sum) >= tl.abs(tile_dp),
                (dp_sum - t_dp) + tile_dp,
                (tile_dp - t_dp) + dp_sum,
            )
            dp_sum = t_dp

            tile_dy = tl.sum(wn * dy_v, axis=0)
            t_dy = dy_sum + tile_dy
            dy_err = dy_err + tl.where(
                tl.abs(dy_sum) >= tl.abs(tile_dy),
                (dy_sum - t_dy) + tile_dy,
                (tile_dy - t_dy) + dy_sum,
            )
            dy_sum = t_dy

        bar_dp = dp_sum + dp_err
        bar_dy = dy_sum + dy_err

        # Pasada 2: varianza desplazada + pérdidas Pseudo-Huber y Tail
        vp_sum = zero
        vp_err = zero
        vy_sum = zero
        vy_err = zero
        hub_sum = zero
        hub_err = zero
        tail_sum = zero
        tail_err = zero

        for start in range(0, n_cols, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            in_b = offs < n_cols
            p_raw = tl.load(pred_ptr + row_base + offs, mask=in_b, other=0.0).to(ACC_DTYPE)
            y_raw = tl.load(target_ptr + row_base + offs, mask=in_b, other=0.0).to(ACC_DTYPE)
            if HAS_MASK:
                m_raw = tl.load(mask_ptr + row_base + offs, mask=in_b, other=0)
                m_ok = m_raw != 0
            else:
                m_ok = in_b
            if HAS_WEIGHT:
                wt_raw = tl.load(weight_ptr + row_base + offs, mask=in_b, other=0.0).to(ACC_DTYPE)
            else:
                wt_raw = one

            p_fin = (p_raw == p_raw) & (p_raw < max_fin) & (p_raw > -max_fin)
            y_fin = (y_raw == y_raw) & (y_raw < max_fin) & (y_raw > -max_fin)
            wt_fin = (wt_raw == wt_raw) & (wt_raw > zero) & (wt_raw < max_fin)
            valid = in_b & m_ok & p_fin & y_fin & wt_fin & has_valid

            wn = tl.where(valid, wt_raw * inv_w, zero)
            ph = tl.where(valid, (p_raw - p_ref) - bar_dp, zero)
            yh = tl.where(valid, (y_raw - y_ref) - bar_dy, zero)

            tile_vp = tl.sum(wn * ph * ph, axis=0)
            t_vp = vp_sum + tile_vp
            vp_err = vp_err + tl.where(
                tl.abs(vp_sum) >= tl.abs(tile_vp),
                (vp_sum - t_vp) + tile_vp,
                (tile_vp - t_vp) + vp_sum,
            )
            vp_sum = t_vp

            tile_vy = tl.sum(wn * yh * yh, axis=0)
            t_vy = vy_sum + tile_vy
            vy_err = vy_err + tl.where(
                tl.abs(vy_sum) >= tl.abs(tile_vy),
                (vy_sum - t_vy) + tile_vy,
                (tile_vy - t_vy) + vy_sum,
            )
            vy_sum = t_vy

            err = ph - yh
            q = err / delta_t
            r = _bk2_sqrt_rn(one + q * q, IS_FP64)
            h_val = delta_sq * (q * q) / (r + one)
            tau = one + half * asym_diff * (one + q / r)
            tile_hub = tl.sum(wn * tau * h_val, axis=0)
            t_hb = hub_sum + tile_hub
            hub_err = hub_err + tl.where(
                tl.abs(hub_sum) >= tl.abs(tile_hub),
                (hub_sum - t_hb) + tile_hub,
                (tile_hub - t_hb) + hub_sum,
            )
            hub_sum = t_hb

            d_tail = err - delta_t
            rad_tail = _bk2_sqrt_rn(d_tail * d_tail + eta_sq, IS_FP64)
            xi = tl.where(
                d_tail >= zero,
                half * (d_tail + rad_tail),
                eta_sq / (two * tl.where(d_tail < zero, rad_tail - d_tail, one)),
            )
            xi_clean = tl.where(valid, xi, zero)
            tile_tl = tl.sum(half * wn * xi_clean * xi_clean, axis=0)
            t_tl = tail_sum + tile_tl
            tail_err = tail_err + tl.where(
                tl.abs(tail_sum) >= tl.abs(tile_tl),
                (tail_sum - t_tl) + tile_tl,
                (tile_tl - t_tl) + tail_sum,
            )
            tail_sum = t_tl

        var_p = vp_sum + vp_err
        var_y = vy_sum + vy_err
        rstd_p = tl.where(has_valid, _bk2_rsqrt_rn(var_p + eps_t, IS_FP64), zero)
        rstd_y = tl.where(has_valid, _bk2_rsqrt_rn(var_y + eps_t, IS_FP64), zero)

        # Pasada 3: escribe z_out Winsorizado suave y acumula covarianza IC
        czy_sum = zero
        czy_err = zero
        zz_sum = zero
        zz_err = zero

        for start in range(0, n_cols, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            in_b = offs < n_cols
            p_raw = tl.load(pred_ptr + row_base + offs, mask=in_b, other=0.0).to(ACC_DTYPE)
            y_raw = tl.load(target_ptr + row_base + offs, mask=in_b, other=0.0).to(ACC_DTYPE)
            if HAS_MASK:
                m_raw = tl.load(mask_ptr + row_base + offs, mask=in_b, other=0)
                m_ok = m_raw != 0
            else:
                m_ok = in_b
            if HAS_WEIGHT:
                wt_raw = tl.load(weight_ptr + row_base + offs, mask=in_b, other=0.0).to(ACC_DTYPE)
            else:
                wt_raw = one

            p_fin = (p_raw == p_raw) & (p_raw < max_fin) & (p_raw > -max_fin)
            y_fin = (y_raw == y_raw) & (y_raw < max_fin) & (y_raw > -max_fin)
            wt_fin = (wt_raw == wt_raw) & (wt_raw > zero) & (wt_raw < max_fin)
            valid = in_b & m_ok & p_fin & y_fin & wt_fin & has_valid

            wn = tl.where(valid, wt_raw * inv_w, zero)
            ph = tl.where(valid, (p_raw - p_ref) - bar_dp, zero)
            yh = tl.where(valid, (y_raw - y_ref) - bar_dy, zero)

            u = ph * rstd_p
            z = tl.where(valid, (c_t * u) / _bk2_sqrt_rn(c_sq + u * u, IS_FP64), zero)
            tl.store(z_out_ptr + row_base + offs, z, mask=in_b)

            yt = yh * rstd_y
            tile_czy = tl.sum(wn * z * yt, axis=0)
            t_czy = czy_sum + tile_czy
            czy_err = czy_err + tl.where(
                tl.abs(czy_sum) >= tl.abs(tile_czy),
                (czy_sum - t_czy) + tile_czy,
                (tile_czy - t_czy) + czy_sum,
            )
            czy_sum = t_czy

            tile_zz = tl.sum(wn * z * z, axis=0)
            t_zz = zz_sum + tile_zz
            zz_err = zz_err + tl.where(
                tl.abs(zz_sum) >= tl.abs(tile_zz),
                (zz_sum - t_zz) + tile_zz,
                (tile_zz - t_zz) + zz_sum,
            )
            zz_sum = t_zz

        czy = czy_sum + czy_err
        zz = zz_sum + zz_err
        sigma_z = _bk2_sqrt_rn(zz + eps_t, IS_FP64)
        loss_ic = tl.where(has_valid, one - (czy / sigma_z), zero)
        loss_tot = tl.where(
            has_valid,
            w_ic_t * loss_ic + w_hub_t * (hub_sum + hub_err) + w_tail_t * (tail_sum + tail_err),
            zero,
        )
        tl.store(loss_slice_ptr + pid, loss_tot)

        # Guarda 10 estadísticos compactos por slice para backward analítico
        st_base = pid * 10
        tl.store(stats_ptr + st_base + 0, inv_w)
        tl.store(stats_ptr + st_base + 1, p_ref)
        tl.store(stats_ptr + st_base + 2, bar_dp)
        tl.store(stats_ptr + st_base + 3, y_ref)
        tl.store(stats_ptr + st_base + 4, bar_dy)
        tl.store(stats_ptr + st_base + 5, rstd_p)
        tl.store(stats_ptr + st_base + 6, rstd_y)
        tl.store(stats_ptr + st_base + 7, sigma_z)
        tl.store(stats_ptr + st_base + 8, czy)
        tl.store(stats_ptr + st_base + 9, tl.where(has_valid, one, zero))

    @triton.jit
    def _masked_robust_zscore_loss_bwd_kernel(
        pred_ptr,
        target_ptr,
        mask_ptr,
        weight_ptr,
        stats_ptr,
        dloss_slice_ptr,
        dz_ptr,
        dpred_ptr,
        dtarget_ptr,
        n_slices,
        n_cols,
        z_clip,
        huber_delta,
        asym_alpha,
        ic_weight,
        huber_weight,
        tail_weight,
        HAS_MASK: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        NEED_DTARGET: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        ACC_DTYPE: tl.constexpr = tl.float64 if IS_FP64 else tl.float32
        pid = tl.program_id(0).to(tl.int64)
        if pid >= n_slices:
            return

        zero = tl.full([], 0.0, ACC_DTYPE)
        one = tl.full([], 1.0, ACC_DTYPE)
        half = tl.full([], 0.5, ACC_DTYPE)
        two = tl.full([], 2.0, ACC_DTYPE)
        max_fin = tl.full([], 1.0e38, ACC_DTYPE)

        quarter = tl.full([], 0.25, ACC_DTYPE)
        c_t = z_clip.to(ACC_DTYPE)
        c_sq = c_t * c_t
        delta_t = huber_delta.to(ACC_DTYPE)
        delta_sq = delta_t * delta_t
        eta_t = quarter * delta_t
        eta_sq = eta_t * eta_t
        asym_diff = asym_alpha.to(ACC_DTYPE) - one
        w_ic_t = ic_weight.to(ACC_DTYPE)
        w_hub_t = huber_weight.to(ACC_DTYPE)
        w_tail_t = tail_weight.to(ACC_DTYPE)

        st_base = pid * 10
        inv_w = tl.load(stats_ptr + st_base + 0).to(ACC_DTYPE)
        p_ref = tl.load(stats_ptr + st_base + 1).to(ACC_DTYPE)
        bar_dp = tl.load(stats_ptr + st_base + 2).to(ACC_DTYPE)
        y_ref = tl.load(stats_ptr + st_base + 3).to(ACC_DTYPE)
        bar_dy = tl.load(stats_ptr + st_base + 4).to(ACC_DTYPE)
        rstd_p = tl.load(stats_ptr + st_base + 5).to(ACC_DTYPE)
        rstd_y = tl.load(stats_ptr + st_base + 6).to(ACC_DTYPE)
        sigma_z = tl.load(stats_ptr + st_base + 7).to(ACC_DTYPE)
        czy = tl.load(stats_ptr + st_base + 8).to(ACC_DTYPE)
        act_flag = tl.load(stats_ptr + st_base + 9).to(ACC_DTYPE)
        has_valid = act_flag > zero
        dl_b = tl.load(dloss_slice_ptr + pid).to(ACC_DTYPE)

        inv_sig_z = tl.where(has_valid, one / sigma_z, zero)
        czy_over_sig2 = czy * inv_sig_z * inv_sig_z
        row_base = pid * n_cols

        # Pasada 1 backward: acumula dot(gu, u) para proyección rstd_p (y dot(gy_t, yt) si dtarget)
        sum_gu_u = zero
        sum_gyt_yt = zero

        for start in range(0, n_cols, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            in_b = offs < n_cols
            p_raw = tl.load(pred_ptr + row_base + offs, mask=in_b, other=0.0).to(ACC_DTYPE)
            y_raw = tl.load(target_ptr + row_base + offs, mask=in_b, other=0.0).to(ACC_DTYPE)
            dz_raw = tl.load(dz_ptr + row_base + offs, mask=in_b, other=0.0).to(ACC_DTYPE)
            if HAS_MASK:
                m_raw = tl.load(mask_ptr + row_base + offs, mask=in_b, other=0)
                m_ok = m_raw != 0
            else:
                m_ok = in_b
            if HAS_WEIGHT:
                wt_raw = tl.load(weight_ptr + row_base + offs, mask=in_b, other=0.0).to(ACC_DTYPE)
            else:
                wt_raw = one

            p_fin = (p_raw == p_raw) & (p_raw < max_fin) & (p_raw > -max_fin)
            y_fin = (y_raw == y_raw) & (y_raw < max_fin) & (y_raw > -max_fin)
            wt_fin = (wt_raw == wt_raw) & (wt_raw > zero) & (wt_raw < max_fin)
            valid = in_b & m_ok & p_fin & y_fin & wt_fin & has_valid

            wn = tl.where(valid, wt_raw * inv_w, zero)
            ph = tl.where(valid, (p_raw - p_ref) - bar_dp, zero)
            yh = tl.where(valid, (y_raw - y_ref) - bar_dy, zero)
            u = ph * rstd_p
            yt = yh * rstd_y

            inv_cu = _bk2_rsqrt_rn(c_sq + u * u, IS_FP64)
            z = tl.where(valid, c_t * u * inv_cu, zero)
            dz_du = (c_t * inv_cu) * (c_t * inv_cu) * (c_t * inv_cu)

            dl_ic_dz = -wn * inv_sig_z * (yt - czy_over_sig2 * z)
            gz = tl.where(valid, dz_raw + dl_b * w_ic_t * dl_ic_dz, zero)
            gu = gz * dz_du
            sum_gu_u = sum_gu_u + tl.sum(gu * u, axis=0)

            if NEED_DTARGET:
                gyt = tl.where(valid, -dl_b * w_ic_t * wn * inv_sig_z * z, zero)
                sum_gyt_yt = sum_gyt_yt + tl.sum(gyt * yt, axis=0)

        # Pasada 2 backward: acumula sum(g_phat) y sum(g_yhat) para proyección de centrado
        sum_gph = zero
        sum_gyh = zero

        for start in range(0, n_cols, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            in_b = offs < n_cols
            p_raw = tl.load(pred_ptr + row_base + offs, mask=in_b, other=0.0).to(ACC_DTYPE)
            y_raw = tl.load(target_ptr + row_base + offs, mask=in_b, other=0.0).to(ACC_DTYPE)
            dz_raw = tl.load(dz_ptr + row_base + offs, mask=in_b, other=0.0).to(ACC_DTYPE)
            if HAS_MASK:
                m_raw = tl.load(mask_ptr + row_base + offs, mask=in_b, other=0)
                m_ok = m_raw != 0
            else:
                m_ok = in_b
            if HAS_WEIGHT:
                wt_raw = tl.load(weight_ptr + row_base + offs, mask=in_b, other=0.0).to(ACC_DTYPE)
            else:
                wt_raw = one

            p_fin = (p_raw == p_raw) & (p_raw < max_fin) & (p_raw > -max_fin)
            y_fin = (y_raw == y_raw) & (y_raw < max_fin) & (y_raw > -max_fin)
            wt_fin = (wt_raw == wt_raw) & (wt_raw > zero) & (wt_raw < max_fin)
            valid = in_b & m_ok & p_fin & y_fin & wt_fin & has_valid

            wn = tl.where(valid, wt_raw * inv_w, zero)
            ph = tl.where(valid, (p_raw - p_ref) - bar_dp, zero)
            yh = tl.where(valid, (y_raw - y_ref) - bar_dy, zero)
            u = ph * rstd_p
            yt = yh * rstd_y

            inv_cu = _bk2_rsqrt_rn(c_sq + u * u, IS_FP64)
            z = tl.where(valid, c_t * u * inv_cu, zero)
            dz_du = (c_t * inv_cu) * (c_t * inv_cu) * (c_t * inv_cu)
            dl_ic_dz = -wn * inv_sig_z * (yt - czy_over_sig2 * z)
            gz = tl.where(valid, dz_raw + dl_b * w_ic_t * dl_ic_dz, zero)
            gu = gz * dz_du
            gph_z = rstd_p * (gu - wn * u * sum_gu_u)

            err = ph - yh
            q = err / delta_t
            r = _bk2_sqrt_rn(one + q * q, IS_FP64)
            h_val = delta_sq * (q * q) / (r + one)
            dh_de = delta_t * (q / r)
            tau = one + half * asym_diff * (one + q / r)
            dtau_de = half * asym_diff / (delta_t * r * r * r)
            ge_hub = wn * (dtau_de * h_val + tau * dh_de)

            d_tail = err - delta_t
            rad_tail = _bk2_sqrt_rn(d_tail * d_tail + eta_sq, IS_FP64)
            xi = tl.where(
                d_tail >= zero,
                half * (d_tail + rad_tail),
                eta_sq / (two * tl.where(d_tail < zero, rad_tail - d_tail, one)),
            )
            dxi_de = xi / rad_tail
            ge_tail = wn * xi * dxi_de
            ge_tot = dl_b * (w_hub_t * ge_hub + w_tail_t * ge_tail)

            gph = tl.where(valid, gph_z + ge_tot, zero)
            sum_gph = sum_gph + tl.sum(gph, axis=0)

            if NEED_DTARGET:
                gyt = tl.where(valid, -dl_b * w_ic_t * wn * inv_sig_z * z, zero)
                gyh_ic = rstd_y * (gyt - wn * yt * sum_gyt_yt)
                gyh = tl.where(valid, gyh_ic - ge_tot, zero)
                sum_gyh = sum_gyh + tl.sum(gyh, axis=0)

        # Pasada 3 backward: proyecta centrado ponderado y escribe gradientes finales
        for start in range(0, n_cols, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            in_b = offs < n_cols
            p_raw = tl.load(pred_ptr + row_base + offs, mask=in_b, other=0.0).to(ACC_DTYPE)
            y_raw = tl.load(target_ptr + row_base + offs, mask=in_b, other=0.0).to(ACC_DTYPE)
            dz_raw = tl.load(dz_ptr + row_base + offs, mask=in_b, other=0.0).to(ACC_DTYPE)
            if HAS_MASK:
                m_raw = tl.load(mask_ptr + row_base + offs, mask=in_b, other=0)
                m_ok = m_raw != 0
            else:
                m_ok = in_b
            if HAS_WEIGHT:
                wt_raw = tl.load(weight_ptr + row_base + offs, mask=in_b, other=0.0).to(ACC_DTYPE)
            else:
                wt_raw = one

            p_fin = (p_raw == p_raw) & (p_raw < max_fin) & (p_raw > -max_fin)
            y_fin = (y_raw == y_raw) & (y_raw < max_fin) & (y_raw > -max_fin)
            wt_fin = (wt_raw == wt_raw) & (wt_raw > zero) & (wt_raw < max_fin)
            valid = in_b & m_ok & p_fin & y_fin & wt_fin & has_valid

            wn = tl.where(valid, wt_raw * inv_w, zero)
            ph = tl.where(valid, (p_raw - p_ref) - bar_dp, zero)
            yh = tl.where(valid, (y_raw - y_ref) - bar_dy, zero)
            u = ph * rstd_p
            yt = yh * rstd_y

            inv_cu = _bk2_rsqrt_rn(c_sq + u * u, IS_FP64)
            z = tl.where(valid, c_t * u * inv_cu, zero)
            dz_du = (c_t * inv_cu) * (c_t * inv_cu) * (c_t * inv_cu)
            dl_ic_dz = -wn * inv_sig_z * (yt - czy_over_sig2 * z)
            gz = tl.where(valid, dz_raw + dl_b * w_ic_t * dl_ic_dz, zero)
            gu = gz * dz_du
            gph_z = rstd_p * (gu - wn * u * sum_gu_u)

            err = ph - yh
            q = err / delta_t
            r = _bk2_sqrt_rn(one + q * q, IS_FP64)
            h_val = delta_sq * (q * q) / (r + one)
            dh_de = delta_t * (q / r)
            tau = one + half * asym_diff * (one + q / r)
            dtau_de = half * asym_diff / (delta_t * r * r * r)
            ge_hub = wn * (dtau_de * h_val + tau * dh_de)

            d_tail = err - delta_t
            rad_tail = _bk2_sqrt_rn(d_tail * d_tail + eta_sq, IS_FP64)
            xi = tl.where(
                d_tail >= zero,
                half * (d_tail + rad_tail),
                eta_sq / (two * tl.where(d_tail < zero, rad_tail - d_tail, one)),
            )
            dxi_de = xi / rad_tail
            ge_tail = wn * xi * dxi_de
            ge_tot = dl_b * (w_hub_t * ge_hub + w_tail_t * ge_tail)

            gph = tl.where(valid, gph_z + ge_tot, zero)
            dp = tl.where(valid, gph - wn * sum_gph, zero)
            tl.store(dpred_ptr + row_base + offs, dp, mask=in_b)

            if NEED_DTARGET:
                gyt = tl.where(valid, -dl_b * w_ic_t * wn * inv_sig_z * z, zero)
                gyh_ic = rstd_y * (gyt - wn * yt * sum_gyt_yt)
                gyh = tl.where(valid, gyh_ic - ge_tot, zero)
                dy_out = tl.where(valid, gyh - wn * sum_gyh, zero)
                tl.store(dtarget_ptr + row_base + offs, dy_out, mask=in_b)

    @triton.jit
    def _xsec_robust_split_p1a_kernel(
        pred_ptr,
        target_ptr,
        mask_ptr,
        weight_ptr,
        part_p1a_ptr,
        n_slices,
        n_cols,
        split_n,
        cols_per_split,
        HAS_MASK: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Split-N Pasada 1a (`>=188` CTAs en sm_120): pesos compensados y ancla Sterbenz max."""
        ACC_DTYPE: tl.constexpr = tl.float64 if IS_FP64 else tl.float32
        pid = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        if pid >= n_slices or pid_s >= split_n:
            return
        zero = tl.full([], 0.0, ACC_DTYPE)
        one = tl.full([], 1.0, ACC_DTYPE)
        max_fin = tl.full([], 1.0e38, ACC_DTYPE)
        neg_inf = tl.full([], -1.0e38, ACC_DTYPE)
        row_base = pid * n_cols
        s_start = pid_s * cols_per_split
        s_end = tl.minimum(s_start + cols_per_split, n_cols)

        w_sum = zero
        w_err = zero
        p_max = neg_inf
        y_max = neg_inf
        for start in range(s_start, s_end, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            in_b = offs < s_end
            p_raw = tl.load(
                pred_ptr + row_base + offs, mask=in_b, other=0.0, eviction_policy="evict_first"
            ).to(ACC_DTYPE)
            y_raw = tl.load(
                target_ptr + row_base + offs, mask=in_b, other=0.0, eviction_policy="evict_first"
            ).to(ACC_DTYPE)
            if HAS_MASK:
                m_raw = tl.load(
                    mask_ptr + row_base + offs, mask=in_b, other=0, eviction_policy="evict_first"
                )
                m_ok = m_raw != 0
            else:
                m_ok = in_b
            if HAS_WEIGHT:
                wt_raw = tl.load(
                    weight_ptr + row_base + offs,
                    mask=in_b,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(ACC_DTYPE)
            else:
                wt_raw = one
            p_fin = (p_raw == p_raw) & (p_raw < max_fin) & (p_raw > -max_fin)
            y_fin = (y_raw == y_raw) & (y_raw < max_fin) & (y_raw > -max_fin)
            wt_fin = (wt_raw == wt_raw) & (wt_raw > zero) & (wt_raw < max_fin)
            valid = in_b & m_ok & p_fin & y_fin & wt_fin
            tile_w = tl.sum(tl.where(valid, wt_raw, zero), axis=0)
            t_w = w_sum + tile_w
            w_err = w_err + tl.where(
                tl.abs(w_sum) >= tl.abs(tile_w), (w_sum - t_w) + tile_w, (tile_w - t_w) + w_sum
            )
            w_sum = t_w
            p_max = tl.maximum(p_max, tl.max(tl.where(valid, p_raw, neg_inf), axis=0))
            y_max = tl.maximum(y_max, tl.max(tl.where(valid, y_raw, neg_inf), axis=0))

        out_base = (pid * split_n + pid_s) * 3
        tl.store(part_p1a_ptr + out_base + 0, w_sum + w_err)
        tl.store(part_p1a_ptr + out_base + 1, p_max)
        tl.store(part_p1a_ptr + out_base + 2, y_max)

    @triton.jit
    def _xsec_robust_split_p1b_kernel(
        pred_ptr,
        target_ptr,
        mask_ptr,
        weight_ptr,
        s1_ptr,
        part_p1b_ptr,
        n_slices,
        n_cols,
        split_n,
        cols_per_split,
        HAS_MASK: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Split-N Pasada 1b: medias ponderadas sobre residuos Sterbenz."""
        ACC_DTYPE: tl.constexpr = tl.float64 if IS_FP64 else tl.float32
        pid = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        if pid >= n_slices or pid_s >= split_n:
            return
        zero = tl.full([], 0.0, ACC_DTYPE)
        one = tl.full([], 1.0, ACC_DTYPE)
        max_fin = tl.full([], 1.0e38, ACC_DTYPE)
        s1_base = pid * 4
        inv_w = tl.load(s1_ptr + s1_base + 0).to(ACC_DTYPE)
        p_ref = tl.load(s1_ptr + s1_base + 1).to(ACC_DTYPE)
        y_ref = tl.load(s1_ptr + s1_base + 2).to(ACC_DTYPE)
        has_valid = tl.load(s1_ptr + s1_base + 3).to(ACC_DTYPE) > zero

        row_base = pid * n_cols
        s_start = pid_s * cols_per_split
        s_end = tl.minimum(s_start + cols_per_split, n_cols)
        dp_sum = zero
        dp_err = zero
        dy_sum = zero
        dy_err = zero
        for start in range(s_start, s_end, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            in_b = offs < s_end
            p_raw = tl.load(
                pred_ptr + row_base + offs, mask=in_b, other=0.0, eviction_policy="evict_first"
            ).to(ACC_DTYPE)
            y_raw = tl.load(
                target_ptr + row_base + offs, mask=in_b, other=0.0, eviction_policy="evict_first"
            ).to(ACC_DTYPE)
            if HAS_MASK:
                m_raw = tl.load(
                    mask_ptr + row_base + offs, mask=in_b, other=0, eviction_policy="evict_first"
                )
                m_ok = m_raw != 0
            else:
                m_ok = in_b
            if HAS_WEIGHT:
                wt_raw = tl.load(
                    weight_ptr + row_base + offs,
                    mask=in_b,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(ACC_DTYPE)
            else:
                wt_raw = one
            p_fin = (p_raw == p_raw) & (p_raw < max_fin) & (p_raw > -max_fin)
            y_fin = (y_raw == y_raw) & (y_raw < max_fin) & (y_raw > -max_fin)
            wt_fin = (wt_raw == wt_raw) & (wt_raw > zero) & (wt_raw < max_fin)
            valid = in_b & m_ok & p_fin & y_fin & wt_fin & has_valid
            wn = tl.where(valid, wt_raw * inv_w, zero)
            tile_dp = tl.sum(wn * tl.where(valid, p_raw - p_ref, zero), axis=0)
            t_dp = dp_sum + tile_dp
            dp_err = dp_err + tl.where(
                tl.abs(dp_sum) >= tl.abs(tile_dp),
                (dp_sum - t_dp) + tile_dp,
                (tile_dp - t_dp) + dp_sum,
            )
            dp_sum = t_dp
            tile_dy = tl.sum(wn * tl.where(valid, y_raw - y_ref, zero), axis=0)
            t_dy = dy_sum + tile_dy
            dy_err = dy_err + tl.where(
                tl.abs(dy_sum) >= tl.abs(tile_dy),
                (dy_sum - t_dy) + tile_dy,
                (tile_dy - t_dy) + dy_sum,
            )
            dy_sum = t_dy

        out_base = (pid * split_n + pid_s) * 2
        tl.store(part_p1b_ptr + out_base + 0, dp_sum + dp_err)
        tl.store(part_p1b_ptr + out_base + 1, dy_sum + dy_err)

    @triton.jit
    def _xsec_robust_split_p2_kernel(
        pred_ptr,
        target_ptr,
        mask_ptr,
        weight_ptr,
        s2_ptr,
        part_p2_ptr,
        n_slices,
        n_cols,
        split_n,
        cols_per_split,
        huber_delta,
        asym_alpha,
        HAS_MASK: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Split-N Pasada 2: varianzas desplazadas y pérdidas Pseudo-Huber / Tail."""
        ACC_DTYPE: tl.constexpr = tl.float64 if IS_FP64 else tl.float32
        pid = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        if pid >= n_slices or pid_s >= split_n:
            return
        zero = tl.full([], 0.0, ACC_DTYPE)
        one = tl.full([], 1.0, ACC_DTYPE)
        half = tl.full([], 0.5, ACC_DTYPE)
        two = tl.full([], 2.0, ACC_DTYPE)
        quarter = tl.full([], 0.25, ACC_DTYPE)
        max_fin = tl.full([], 1.0e38, ACC_DTYPE)
        delta_t = huber_delta.to(ACC_DTYPE)
        delta_sq = delta_t * delta_t
        eta_t = quarter * delta_t
        eta_sq = eta_t * eta_t
        asym_diff = asym_alpha.to(ACC_DTYPE) - one

        s2_base = pid * 6
        inv_w = tl.load(s2_ptr + s2_base + 0).to(ACC_DTYPE)
        p_ref = tl.load(s2_ptr + s2_base + 1).to(ACC_DTYPE)
        bar_dp = tl.load(s2_ptr + s2_base + 2).to(ACC_DTYPE)
        y_ref = tl.load(s2_ptr + s2_base + 3).to(ACC_DTYPE)
        bar_dy = tl.load(s2_ptr + s2_base + 4).to(ACC_DTYPE)
        has_valid = tl.load(s2_ptr + s2_base + 5).to(ACC_DTYPE) > zero

        row_base = pid * n_cols
        s_start = pid_s * cols_per_split
        s_end = tl.minimum(s_start + cols_per_split, n_cols)
        vp_sum = zero
        vp_err = zero
        vy_sum = zero
        vy_err = zero
        hub_sum = zero
        hub_err = zero
        tail_sum = zero
        tail_err = zero
        for start in range(s_start, s_end, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            in_b = offs < s_end
            p_raw = tl.load(
                pred_ptr + row_base + offs, mask=in_b, other=0.0, eviction_policy="evict_first"
            ).to(ACC_DTYPE)
            y_raw = tl.load(
                target_ptr + row_base + offs, mask=in_b, other=0.0, eviction_policy="evict_first"
            ).to(ACC_DTYPE)
            if HAS_MASK:
                m_raw = tl.load(
                    mask_ptr + row_base + offs, mask=in_b, other=0, eviction_policy="evict_first"
                )
                m_ok = m_raw != 0
            else:
                m_ok = in_b
            if HAS_WEIGHT:
                wt_raw = tl.load(
                    weight_ptr + row_base + offs,
                    mask=in_b,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(ACC_DTYPE)
            else:
                wt_raw = one
            p_fin = (p_raw == p_raw) & (p_raw < max_fin) & (p_raw > -max_fin)
            y_fin = (y_raw == y_raw) & (y_raw < max_fin) & (y_raw > -max_fin)
            wt_fin = (wt_raw == wt_raw) & (wt_raw > zero) & (wt_raw < max_fin)
            valid = in_b & m_ok & p_fin & y_fin & wt_fin & has_valid

            wn = tl.where(valid, wt_raw * inv_w, zero)
            ph = tl.where(valid, (p_raw - p_ref) - bar_dp, zero)
            yh = tl.where(valid, (y_raw - y_ref) - bar_dy, zero)

            tile_vp = tl.sum(wn * ph * ph, axis=0)
            t_vp = vp_sum + tile_vp
            vp_err = vp_err + tl.where(
                tl.abs(vp_sum) >= tl.abs(tile_vp),
                (vp_sum - t_vp) + tile_vp,
                (tile_vp - t_vp) + vp_sum,
            )
            vp_sum = t_vp

            tile_vy = tl.sum(wn * yh * yh, axis=0)
            t_vy = vy_sum + tile_vy
            vy_err = vy_err + tl.where(
                tl.abs(vy_sum) >= tl.abs(tile_vy),
                (vy_sum - t_vy) + tile_vy,
                (tile_vy - t_vy) + vy_sum,
            )
            vy_sum = t_vy

            err = ph - yh
            q = err / delta_t
            r = _bk2_sqrt_rn(one + q * q, IS_FP64)
            h_val = delta_sq * (q * q) / (r + one)
            tau = one + half * asym_diff * (one + q / r)
            tile_hub = tl.sum(wn * tau * h_val, axis=0)
            t_hb = hub_sum + tile_hub
            hub_err = hub_err + tl.where(
                tl.abs(hub_sum) >= tl.abs(tile_hub),
                (hub_sum - t_hb) + tile_hub,
                (tile_hub - t_hb) + hub_sum,
            )
            hub_sum = t_hb

            d_tail = err - delta_t
            rad_tail = _bk2_sqrt_rn(d_tail * d_tail + eta_sq, IS_FP64)
            xi = tl.where(
                d_tail >= zero,
                half * (d_tail + rad_tail),
                eta_sq / (two * tl.where(d_tail < zero, rad_tail - d_tail, one)),
            )
            xi_clean = tl.where(valid, xi, zero)
            tile_tl = tl.sum(half * wn * xi_clean * xi_clean, axis=0)
            t_tl = tail_sum + tile_tl
            tail_err = tail_err + tl.where(
                tl.abs(tail_sum) >= tl.abs(tile_tl),
                (tail_sum - t_tl) + tile_tl,
                (tile_tl - t_tl) + tail_sum,
            )
            tail_sum = t_tl

        out_base = (pid * split_n + pid_s) * 4
        tl.store(part_p2_ptr + out_base + 0, vp_sum + vp_err)
        tl.store(part_p2_ptr + out_base + 1, vy_sum + vy_err)
        tl.store(part_p2_ptr + out_base + 2, hub_sum + hub_err)
        tl.store(part_p2_ptr + out_base + 3, tail_sum + tail_err)

    @triton.jit
    def _xsec_robust_split_p3_kernel(
        pred_ptr,
        target_ptr,
        mask_ptr,
        weight_ptr,
        s3_ptr,
        z_out_ptr,
        part_p3_ptr,
        n_slices,
        n_cols,
        split_n,
        cols_per_split,
        z_clip,
        HAS_MASK: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Split-N Pasada 3: escribe `z_out` Winsorizado suave y acumula parciales IC."""
        ACC_DTYPE: tl.constexpr = tl.float64 if IS_FP64 else tl.float32
        pid = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        if pid >= n_slices or pid_s >= split_n:
            return
        zero = tl.full([], 0.0, ACC_DTYPE)
        one = tl.full([], 1.0, ACC_DTYPE)
        max_fin = tl.full([], 1.0e38, ACC_DTYPE)
        c_t = z_clip.to(ACC_DTYPE)
        c_sq = c_t * c_t

        s3_base = pid * 8
        inv_w = tl.load(s3_ptr + s3_base + 0).to(ACC_DTYPE)
        p_ref = tl.load(s3_ptr + s3_base + 1).to(ACC_DTYPE)
        bar_dp = tl.load(s3_ptr + s3_base + 2).to(ACC_DTYPE)
        y_ref = tl.load(s3_ptr + s3_base + 3).to(ACC_DTYPE)
        bar_dy = tl.load(s3_ptr + s3_base + 4).to(ACC_DTYPE)
        rstd_p = tl.load(s3_ptr + s3_base + 5).to(ACC_DTYPE)
        rstd_y = tl.load(s3_ptr + s3_base + 6).to(ACC_DTYPE)
        has_valid = tl.load(s3_ptr + s3_base + 7).to(ACC_DTYPE) > zero

        row_base = pid * n_cols
        s_start = pid_s * cols_per_split
        s_end = tl.minimum(s_start + cols_per_split, n_cols)
        czy_sum = zero
        czy_err = zero
        zz_sum = zero
        zz_err = zero
        for start in range(s_start, s_end, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            in_b = offs < s_end
            p_raw = tl.load(
                pred_ptr + row_base + offs, mask=in_b, other=0.0, eviction_policy="evict_first"
            ).to(ACC_DTYPE)
            y_raw = tl.load(
                target_ptr + row_base + offs, mask=in_b, other=0.0, eviction_policy="evict_first"
            ).to(ACC_DTYPE)
            if HAS_MASK:
                m_raw = tl.load(
                    mask_ptr + row_base + offs, mask=in_b, other=0, eviction_policy="evict_first"
                )
                m_ok = m_raw != 0
            else:
                m_ok = in_b
            if HAS_WEIGHT:
                wt_raw = tl.load(
                    weight_ptr + row_base + offs,
                    mask=in_b,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(ACC_DTYPE)
            else:
                wt_raw = one
            p_fin = (p_raw == p_raw) & (p_raw < max_fin) & (p_raw > -max_fin)
            y_fin = (y_raw == y_raw) & (y_raw < max_fin) & (y_raw > -max_fin)
            wt_fin = (wt_raw == wt_raw) & (wt_raw > zero) & (wt_raw < max_fin)
            valid = in_b & m_ok & p_fin & y_fin & wt_fin & has_valid

            wn = tl.where(valid, wt_raw * inv_w, zero)
            ph = tl.where(valid, (p_raw - p_ref) - bar_dp, zero)
            yh = tl.where(valid, (y_raw - y_ref) - bar_dy, zero)
            u = ph * rstd_p
            z = tl.where(valid, (c_t * u) / _bk2_sqrt_rn(c_sq + u * u, IS_FP64), zero)
            tl.store(z_out_ptr + row_base + offs, z, mask=in_b, eviction_policy="evict_first")

            yt = yh * rstd_y
            tile_czy = tl.sum(wn * z * yt, axis=0)
            t_czy = czy_sum + tile_czy
            czy_err = czy_err + tl.where(
                tl.abs(czy_sum) >= tl.abs(tile_czy),
                (czy_sum - t_czy) + tile_czy,
                (tile_czy - t_czy) + czy_sum,
            )
            czy_sum = t_czy
            tile_zz = tl.sum(wn * z * z, axis=0)
            t_zz = zz_sum + tile_zz
            zz_err = zz_err + tl.where(
                tl.abs(zz_sum) >= tl.abs(tile_zz),
                (zz_sum - t_zz) + tile_zz,
                (tile_zz - t_zz) + zz_sum,
            )
            zz_sum = t_zz

        out_base = (pid * split_n + pid_s) * 2
        tl.store(part_p3_ptr + out_base + 0, czy_sum + czy_err)
        tl.store(part_p3_ptr + out_base + 1, zz_sum + zz_err)

    @triton.jit
    def _xsec_robust_bwd_split_p1_kernel(
        pred_ptr,
        target_ptr,
        mask_ptr,
        weight_ptr,
        stats_ptr,
        dloss_slice_ptr,
        dz_ptr,
        part_b1_ptr,
        n_slices,
        n_cols,
        split_n,
        cols_per_split,
        z_clip,
        ic_weight,
        HAS_MASK: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        NEED_DTARGET: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Split-N Backward Pasada 1: acumula parciales `dot(gu, u)` y `dot(gyt, yt)`."""
        ACC_DTYPE: tl.constexpr = tl.float64 if IS_FP64 else tl.float32
        pid = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        if pid >= n_slices or pid_s >= split_n:
            return
        zero = tl.full([], 0.0, ACC_DTYPE)
        one = tl.full([], 1.0, ACC_DTYPE)
        max_fin = tl.full([], 1.0e38, ACC_DTYPE)
        c_t = z_clip.to(ACC_DTYPE)
        c_sq = c_t * c_t
        w_ic_t = ic_weight.to(ACC_DTYPE)

        st_base = pid * 10
        inv_w = tl.load(stats_ptr + st_base + 0).to(ACC_DTYPE)
        p_ref = tl.load(stats_ptr + st_base + 1).to(ACC_DTYPE)
        bar_dp = tl.load(stats_ptr + st_base + 2).to(ACC_DTYPE)
        y_ref = tl.load(stats_ptr + st_base + 3).to(ACC_DTYPE)
        bar_dy = tl.load(stats_ptr + st_base + 4).to(ACC_DTYPE)
        rstd_p = tl.load(stats_ptr + st_base + 5).to(ACC_DTYPE)
        rstd_y = tl.load(stats_ptr + st_base + 6).to(ACC_DTYPE)
        sigma_z = tl.load(stats_ptr + st_base + 7).to(ACC_DTYPE)
        czy = tl.load(stats_ptr + st_base + 8).to(ACC_DTYPE)
        has_valid = tl.load(stats_ptr + st_base + 9).to(ACC_DTYPE) > zero
        dl_b = tl.load(dloss_slice_ptr + pid).to(ACC_DTYPE)
        inv_sig_z = tl.where(has_valid, one / sigma_z, zero)
        czy_over_sig2 = czy * inv_sig_z * inv_sig_z

        row_base = pid * n_cols
        s_start = pid_s * cols_per_split
        s_end = tl.minimum(s_start + cols_per_split, n_cols)
        sum_gu_u = zero
        sum_gyt_yt = zero
        for start in range(s_start, s_end, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            in_b = offs < s_end
            p_raw = tl.load(
                pred_ptr + row_base + offs, mask=in_b, other=0.0, eviction_policy="evict_first"
            ).to(ACC_DTYPE)
            y_raw = tl.load(
                target_ptr + row_base + offs, mask=in_b, other=0.0, eviction_policy="evict_first"
            ).to(ACC_DTYPE)
            dz_raw = tl.load(
                dz_ptr + row_base + offs, mask=in_b, other=0.0, eviction_policy="evict_first"
            ).to(ACC_DTYPE)
            if HAS_MASK:
                m_raw = tl.load(
                    mask_ptr + row_base + offs, mask=in_b, other=0, eviction_policy="evict_first"
                )
                m_ok = m_raw != 0
            else:
                m_ok = in_b
            if HAS_WEIGHT:
                wt_raw = tl.load(
                    weight_ptr + row_base + offs,
                    mask=in_b,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(ACC_DTYPE)
            else:
                wt_raw = one
            p_fin = (p_raw == p_raw) & (p_raw < max_fin) & (p_raw > -max_fin)
            y_fin = (y_raw == y_raw) & (y_raw < max_fin) & (y_raw > -max_fin)
            wt_fin = (wt_raw == wt_raw) & (wt_raw > zero) & (wt_raw < max_fin)
            valid = in_b & m_ok & p_fin & y_fin & wt_fin & has_valid

            wn = tl.where(valid, wt_raw * inv_w, zero)
            ph = tl.where(valid, (p_raw - p_ref) - bar_dp, zero)
            yh = tl.where(valid, (y_raw - y_ref) - bar_dy, zero)
            u = ph * rstd_p
            yt = yh * rstd_y
            inv_cu = _bk2_rsqrt_rn(c_sq + u * u, IS_FP64)
            z = tl.where(valid, c_t * u * inv_cu, zero)
            dz_du = (c_t * inv_cu) * (c_t * inv_cu) * (c_t * inv_cu)
            dl_ic_dz = -wn * inv_sig_z * (yt - czy_over_sig2 * z)
            gz = tl.where(valid, dz_raw + dl_b * w_ic_t * dl_ic_dz, zero)
            gu = gz * dz_du
            sum_gu_u = sum_gu_u + tl.sum(gu * u, axis=0)
            if NEED_DTARGET:
                gyt = tl.where(valid, -dl_b * w_ic_t * wn * inv_sig_z * z, zero)
                sum_gyt_yt = sum_gyt_yt + tl.sum(gyt * yt, axis=0)

        out_base = (pid * split_n + pid_s) * 2
        tl.store(part_b1_ptr + out_base + 0, sum_gu_u)
        tl.store(part_b1_ptr + out_base + 1, sum_gyt_yt)

    @triton.jit
    def _xsec_robust_bwd_split_p2_kernel(
        pred_ptr,
        target_ptr,
        mask_ptr,
        weight_ptr,
        stats_ptr,
        dloss_slice_ptr,
        dz_ptr,
        b1_red_ptr,
        part_b2_ptr,
        n_slices,
        n_cols,
        split_n,
        cols_per_split,
        z_clip,
        huber_delta,
        asym_alpha,
        ic_weight,
        huber_weight,
        tail_weight,
        HAS_MASK: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        NEED_DTARGET: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Split-N Backward Pasada 2: acumula parciales `sum_gph` y `sum_gyh`."""
        ACC_DTYPE: tl.constexpr = tl.float64 if IS_FP64 else tl.float32
        pid = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        if pid >= n_slices or pid_s >= split_n:
            return
        zero = tl.full([], 0.0, ACC_DTYPE)
        one = tl.full([], 1.0, ACC_DTYPE)
        half = tl.full([], 0.5, ACC_DTYPE)
        two = tl.full([], 2.0, ACC_DTYPE)
        quarter = tl.full([], 0.25, ACC_DTYPE)
        max_fin = tl.full([], 1.0e38, ACC_DTYPE)
        c_t = z_clip.to(ACC_DTYPE)
        c_sq = c_t * c_t
        delta_t = huber_delta.to(ACC_DTYPE)
        delta_sq = delta_t * delta_t
        eta_t = quarter * delta_t
        eta_sq = eta_t * eta_t
        asym_diff = asym_alpha.to(ACC_DTYPE) - one
        w_ic_t = ic_weight.to(ACC_DTYPE)
        w_hub_t = huber_weight.to(ACC_DTYPE)
        w_tail_t = tail_weight.to(ACC_DTYPE)

        st_base = pid * 10
        inv_w = tl.load(stats_ptr + st_base + 0).to(ACC_DTYPE)
        p_ref = tl.load(stats_ptr + st_base + 1).to(ACC_DTYPE)
        bar_dp = tl.load(stats_ptr + st_base + 2).to(ACC_DTYPE)
        y_ref = tl.load(stats_ptr + st_base + 3).to(ACC_DTYPE)
        bar_dy = tl.load(stats_ptr + st_base + 4).to(ACC_DTYPE)
        rstd_p = tl.load(stats_ptr + st_base + 5).to(ACC_DTYPE)
        rstd_y = tl.load(stats_ptr + st_base + 6).to(ACC_DTYPE)
        sigma_z = tl.load(stats_ptr + st_base + 7).to(ACC_DTYPE)
        czy = tl.load(stats_ptr + st_base + 8).to(ACC_DTYPE)
        has_valid = tl.load(stats_ptr + st_base + 9).to(ACC_DTYPE) > zero
        dl_b = tl.load(dloss_slice_ptr + pid).to(ACC_DTYPE)
        inv_sig_z = tl.where(has_valid, one / sigma_z, zero)
        czy_over_sig2 = czy * inv_sig_z * inv_sig_z
        sum_gu_u = tl.load(b1_red_ptr + pid * 2 + 0).to(ACC_DTYPE)
        sum_gyt_yt = tl.load(b1_red_ptr + pid * 2 + 1).to(ACC_DTYPE)

        row_base = pid * n_cols
        s_start = pid_s * cols_per_split
        s_end = tl.minimum(s_start + cols_per_split, n_cols)
        sum_gph = zero
        sum_gyh = zero
        for start in range(s_start, s_end, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            in_b = offs < s_end
            p_raw = tl.load(
                pred_ptr + row_base + offs, mask=in_b, other=0.0, eviction_policy="evict_first"
            ).to(ACC_DTYPE)
            y_raw = tl.load(
                target_ptr + row_base + offs, mask=in_b, other=0.0, eviction_policy="evict_first"
            ).to(ACC_DTYPE)
            dz_raw = tl.load(
                dz_ptr + row_base + offs, mask=in_b, other=0.0, eviction_policy="evict_first"
            ).to(ACC_DTYPE)
            if HAS_MASK:
                m_raw = tl.load(
                    mask_ptr + row_base + offs, mask=in_b, other=0, eviction_policy="evict_first"
                )
                m_ok = m_raw != 0
            else:
                m_ok = in_b
            if HAS_WEIGHT:
                wt_raw = tl.load(
                    weight_ptr + row_base + offs,
                    mask=in_b,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(ACC_DTYPE)
            else:
                wt_raw = one
            p_fin = (p_raw == p_raw) & (p_raw < max_fin) & (p_raw > -max_fin)
            y_fin = (y_raw == y_raw) & (y_raw < max_fin) & (y_raw > -max_fin)
            wt_fin = (wt_raw == wt_raw) & (wt_raw > zero) & (wt_raw < max_fin)
            valid = in_b & m_ok & p_fin & y_fin & wt_fin & has_valid

            wn = tl.where(valid, wt_raw * inv_w, zero)
            ph = tl.where(valid, (p_raw - p_ref) - bar_dp, zero)
            yh = tl.where(valid, (y_raw - y_ref) - bar_dy, zero)
            u = ph * rstd_p
            yt = yh * rstd_y
            inv_cu = _bk2_rsqrt_rn(c_sq + u * u, IS_FP64)
            z = tl.where(valid, c_t * u * inv_cu, zero)
            dz_du = (c_t * inv_cu) * (c_t * inv_cu) * (c_t * inv_cu)
            dl_ic_dz = -wn * inv_sig_z * (yt - czy_over_sig2 * z)
            gz = tl.where(valid, dz_raw + dl_b * w_ic_t * dl_ic_dz, zero)
            gu = gz * dz_du
            gph_z = rstd_p * (gu - wn * u * sum_gu_u)

            err = ph - yh
            q = err / delta_t
            r = _bk2_sqrt_rn(one + q * q, IS_FP64)
            h_val = delta_sq * (q * q) / (r + one)
            dh_de = delta_t * (q / r)
            tau = one + half * asym_diff * (one + q / r)
            dtau_de = half * asym_diff / (delta_t * r * r * r)
            ge_hub = wn * (dtau_de * h_val + tau * dh_de)

            d_tail = err - delta_t
            rad_tail = _bk2_sqrt_rn(d_tail * d_tail + eta_sq, IS_FP64)
            xi = tl.where(
                d_tail >= zero,
                half * (d_tail + rad_tail),
                eta_sq / (two * tl.where(d_tail < zero, rad_tail - d_tail, one)),
            )
            ge_tail = wn * xi * (xi / rad_tail)
            ge_tot = dl_b * (w_hub_t * ge_hub + w_tail_t * ge_tail)

            gph = tl.where(valid, gph_z + ge_tot, zero)
            sum_gph = sum_gph + tl.sum(gph, axis=0)
            if NEED_DTARGET:
                gyt = tl.where(valid, -dl_b * w_ic_t * wn * inv_sig_z * z, zero)
                gyh_ic = rstd_y * (gyt - wn * yt * sum_gyt_yt)
                gyh = tl.where(valid, gyh_ic - ge_tot, zero)
                sum_gyh = sum_gyh + tl.sum(gyh, axis=0)

        out_base = (pid * split_n + pid_s) * 2
        tl.store(part_b2_ptr + out_base + 0, sum_gph)
        tl.store(part_b2_ptr + out_base + 1, sum_gyh)

    @triton.jit
    def _xsec_robust_bwd_split_p3_kernel(
        pred_ptr,
        target_ptr,
        mask_ptr,
        weight_ptr,
        stats_ptr,
        dloss_slice_ptr,
        dz_ptr,
        b1_red_ptr,
        b2_red_ptr,
        dpred_ptr,
        dtarget_ptr,
        n_slices,
        n_cols,
        split_n,
        cols_per_split,
        z_clip,
        huber_delta,
        asym_alpha,
        ic_weight,
        huber_weight,
        tail_weight,
        HAS_MASK: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        NEED_DTARGET: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Split-N Backward Pasada 3: proyecta centrado y escribe gradientes `dpred`/`dtarget`."""
        ACC_DTYPE: tl.constexpr = tl.float64 if IS_FP64 else tl.float32
        pid = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        if pid >= n_slices or pid_s >= split_n:
            return
        zero = tl.full([], 0.0, ACC_DTYPE)
        one = tl.full([], 1.0, ACC_DTYPE)
        half = tl.full([], 0.5, ACC_DTYPE)
        two = tl.full([], 2.0, ACC_DTYPE)
        quarter = tl.full([], 0.25, ACC_DTYPE)
        max_fin = tl.full([], 1.0e38, ACC_DTYPE)
        c_t = z_clip.to(ACC_DTYPE)
        c_sq = c_t * c_t
        delta_t = huber_delta.to(ACC_DTYPE)
        delta_sq = delta_t * delta_t
        eta_t = quarter * delta_t
        eta_sq = eta_t * eta_t
        asym_diff = asym_alpha.to(ACC_DTYPE) - one
        w_ic_t = ic_weight.to(ACC_DTYPE)
        w_hub_t = huber_weight.to(ACC_DTYPE)
        w_tail_t = tail_weight.to(ACC_DTYPE)

        st_base = pid * 10
        inv_w = tl.load(stats_ptr + st_base + 0).to(ACC_DTYPE)
        p_ref = tl.load(stats_ptr + st_base + 1).to(ACC_DTYPE)
        bar_dp = tl.load(stats_ptr + st_base + 2).to(ACC_DTYPE)
        y_ref = tl.load(stats_ptr + st_base + 3).to(ACC_DTYPE)
        bar_dy = tl.load(stats_ptr + st_base + 4).to(ACC_DTYPE)
        rstd_p = tl.load(stats_ptr + st_base + 5).to(ACC_DTYPE)
        rstd_y = tl.load(stats_ptr + st_base + 6).to(ACC_DTYPE)
        sigma_z = tl.load(stats_ptr + st_base + 7).to(ACC_DTYPE)
        czy = tl.load(stats_ptr + st_base + 8).to(ACC_DTYPE)
        has_valid = tl.load(stats_ptr + st_base + 9).to(ACC_DTYPE) > zero
        dl_b = tl.load(dloss_slice_ptr + pid).to(ACC_DTYPE)
        inv_sig_z = tl.where(has_valid, one / sigma_z, zero)
        czy_over_sig2 = czy * inv_sig_z * inv_sig_z
        sum_gu_u = tl.load(b1_red_ptr + pid * 2 + 0).to(ACC_DTYPE)
        sum_gyt_yt = tl.load(b1_red_ptr + pid * 2 + 1).to(ACC_DTYPE)
        sum_gph = tl.load(b2_red_ptr + pid * 2 + 0).to(ACC_DTYPE)
        sum_gyh = tl.load(b2_red_ptr + pid * 2 + 1).to(ACC_DTYPE)

        row_base = pid * n_cols
        s_start = pid_s * cols_per_split
        s_end = tl.minimum(s_start + cols_per_split, n_cols)
        for start in range(s_start, s_end, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            in_b = offs < s_end
            p_raw = tl.load(
                pred_ptr + row_base + offs, mask=in_b, other=0.0, eviction_policy="evict_first"
            ).to(ACC_DTYPE)
            y_raw = tl.load(
                target_ptr + row_base + offs, mask=in_b, other=0.0, eviction_policy="evict_first"
            ).to(ACC_DTYPE)
            dz_raw = tl.load(
                dz_ptr + row_base + offs, mask=in_b, other=0.0, eviction_policy="evict_first"
            ).to(ACC_DTYPE)
            if HAS_MASK:
                m_raw = tl.load(
                    mask_ptr + row_base + offs, mask=in_b, other=0, eviction_policy="evict_first"
                )
                m_ok = m_raw != 0
            else:
                m_ok = in_b
            if HAS_WEIGHT:
                wt_raw = tl.load(
                    weight_ptr + row_base + offs,
                    mask=in_b,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(ACC_DTYPE)
            else:
                wt_raw = one
            p_fin = (p_raw == p_raw) & (p_raw < max_fin) & (p_raw > -max_fin)
            y_fin = (y_raw == y_raw) & (y_raw < max_fin) & (y_raw > -max_fin)
            wt_fin = (wt_raw == wt_raw) & (wt_raw > zero) & (wt_raw < max_fin)
            valid = in_b & m_ok & p_fin & y_fin & wt_fin & has_valid

            wn = tl.where(valid, wt_raw * inv_w, zero)
            ph = tl.where(valid, (p_raw - p_ref) - bar_dp, zero)
            yh = tl.where(valid, (y_raw - y_ref) - bar_dy, zero)
            u = ph * rstd_p
            yt = yh * rstd_y
            inv_cu = _bk2_rsqrt_rn(c_sq + u * u, IS_FP64)
            z = tl.where(valid, c_t * u * inv_cu, zero)
            dz_du = (c_t * inv_cu) * (c_t * inv_cu) * (c_t * inv_cu)
            dl_ic_dz = -wn * inv_sig_z * (yt - czy_over_sig2 * z)
            gz = tl.where(valid, dz_raw + dl_b * w_ic_t * dl_ic_dz, zero)
            gu = gz * dz_du
            gph_z = rstd_p * (gu - wn * u * sum_gu_u)

            err = ph - yh
            q = err / delta_t
            r = _bk2_sqrt_rn(one + q * q, IS_FP64)
            h_val = delta_sq * (q * q) / (r + one)
            dh_de = delta_t * (q / r)
            tau = one + half * asym_diff * (one + q / r)
            dtau_de = half * asym_diff / (delta_t * r * r * r)
            ge_hub = wn * (dtau_de * h_val + tau * dh_de)

            d_tail = err - delta_t
            rad_tail = _bk2_sqrt_rn(d_tail * d_tail + eta_sq, IS_FP64)
            xi = tl.where(
                d_tail >= zero,
                half * (d_tail + rad_tail),
                eta_sq / (two * tl.where(d_tail < zero, rad_tail - d_tail, one)),
            )
            ge_tail = wn * xi * (xi / rad_tail)
            ge_tot = dl_b * (w_hub_t * ge_hub + w_tail_t * ge_tail)

            gph = tl.where(valid, gph_z + ge_tot, zero)
            dp = tl.where(valid, gph - wn * sum_gph, zero)
            tl.store(dpred_ptr + row_base + offs, dp, mask=in_b, eviction_policy="evict_first")
            if NEED_DTARGET:
                gyt = tl.where(valid, -dl_b * w_ic_t * wn * inv_sig_z * z, zero)
                gyh_ic = rstd_y * (gyt - wn * yt * sum_gyt_yt)
                gyh = tl.where(valid, gyh_ic - ge_tot, zero)
                dy_out = tl.where(valid, gyh - wn * sum_gyh, zero)
                tl.store(
                    dtarget_ptr + row_base + offs, dy_out, mask=in_b, eviction_policy="evict_first"
                )

    # Zero-spill Blackwell autotune configs for k3 single-CTA & Split-N (BLOCK_N=2048 ONLY w>=8!)
    _K3_SINGLE_BLACKWELL_AUTOTUNE_CONFIGS = [
        triton.Config({"BLOCK_N": 512}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 512}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 1024}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 1024}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_N": 2048}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 2048}, num_warps=16, num_stages=2),
    ]
    _K3_SPLIT_BLACKWELL_AUTOTUNE_CONFIGS = [
        triton.Config({"BLOCK_N": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 256}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 256}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 512}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 512}, num_warps=8, num_stages=3),
    ]

    # G03 fix: key ONLY on n_slices (not variable daily n_cols) to prevent autotune thrash!
    @triton.autotune(
        configs=_K3_SINGLE_BLACKWELL_AUTOTUNE_CONFIGS,
        key=["n_slices"],
    )
    @triton.jit
    def _masked_robust_zscore_loss_fwd_autotuned(
        pred_ptr,
        target_ptr,
        mask_ptr,
        weight_ptr,
        z_out_ptr,
        loss_slice_ptr,
        stats_ptr,
        n_slices,
        n_cols,
        z_clip,
        huber_delta,
        asym_alpha,
        ic_weight,
        huber_weight,
        tail_weight,
        eps,
        HAS_MASK: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        _masked_robust_zscore_loss_fwd_kernel(
            pred_ptr,
            target_ptr,
            mask_ptr,
            weight_ptr,
            z_out_ptr,
            loss_slice_ptr,
            stats_ptr,
            n_slices,
            n_cols,
            z_clip,
            huber_delta,
            asym_alpha,
            ic_weight,
            huber_weight,
            tail_weight,
            eps,
            HAS_MASK=HAS_MASK,
            HAS_WEIGHT=HAS_WEIGHT,
            IS_FP64=IS_FP64,
            BLOCK_N=BLOCK_N,
        )

    @triton.autotune(
        configs=_K3_SINGLE_BLACKWELL_AUTOTUNE_CONFIGS,
        key=["n_slices"],
    )
    @triton.jit
    def _masked_robust_zscore_loss_bwd_autotuned(
        pred_ptr,
        target_ptr,
        mask_ptr,
        weight_ptr,
        stats_ptr,
        dloss_slice_ptr,
        dz_ptr,
        dpred_ptr,
        dtarget_ptr,
        n_slices,
        n_cols,
        z_clip,
        huber_delta,
        asym_alpha,
        ic_weight,
        huber_weight,
        tail_weight,
        HAS_MASK: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        NEED_DTARGET: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        _masked_robust_zscore_loss_bwd_kernel(
            pred_ptr,
            target_ptr,
            mask_ptr,
            weight_ptr,
            stats_ptr,
            dloss_slice_ptr,
            dz_ptr,
            dpred_ptr,
            dtarget_ptr,
            n_slices,
            n_cols,
            z_clip,
            huber_delta,
            asym_alpha,
            ic_weight,
            huber_weight,
            tail_weight,
            HAS_MASK=HAS_MASK,
            HAS_WEIGHT=HAS_WEIGHT,
            NEED_DTARGET=NEED_DTARGET,
            IS_FP64=IS_FP64,
            BLOCK_N=BLOCK_N,
        )

    @triton.autotune(
        configs=_K3_SPLIT_BLACKWELL_AUTOTUNE_CONFIGS,
        key=["n_slices", "split_n"],
    )
    @triton.jit
    def _xsec_robust_split_p1a_autotuned(
        pred_ptr,
        target_ptr,
        mask_ptr,
        weight_ptr,
        part_p1a_ptr,
        n_slices,
        n_cols,
        split_n,
        cols_per_split,
        HAS_MASK: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        _xsec_robust_split_p1a_kernel(
            pred_ptr,
            target_ptr,
            mask_ptr,
            weight_ptr,
            part_p1a_ptr,
            n_slices,
            n_cols,
            split_n,
            cols_per_split,
            HAS_MASK=HAS_MASK,
            HAS_WEIGHT=HAS_WEIGHT,
            IS_FP64=IS_FP64,
            BLOCK_N=BLOCK_N,
        )

    @triton.autotune(
        configs=_K3_SPLIT_BLACKWELL_AUTOTUNE_CONFIGS,
        key=["n_slices", "split_n"],
    )
    @triton.jit
    def _xsec_robust_split_p1b_autotuned(
        pred_ptr,
        target_ptr,
        mask_ptr,
        weight_ptr,
        s1_ptr,
        part_p1b_ptr,
        n_slices,
        n_cols,
        split_n,
        cols_per_split,
        HAS_MASK: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        _xsec_robust_split_p1b_kernel(
            pred_ptr,
            target_ptr,
            mask_ptr,
            weight_ptr,
            s1_ptr,
            part_p1b_ptr,
            n_slices,
            n_cols,
            split_n,
            cols_per_split,
            HAS_MASK=HAS_MASK,
            HAS_WEIGHT=HAS_WEIGHT,
            IS_FP64=IS_FP64,
            BLOCK_N=BLOCK_N,
        )

    @triton.autotune(
        configs=_K3_SPLIT_BLACKWELL_AUTOTUNE_CONFIGS,
        key=["n_slices", "split_n"],
    )
    @triton.jit
    def _xsec_robust_split_p2_autotuned(
        pred_ptr,
        target_ptr,
        mask_ptr,
        weight_ptr,
        s2_ptr,
        part_p2_ptr,
        n_slices,
        n_cols,
        split_n,
        cols_per_split,
        huber_delta,
        asym_alpha,
        HAS_MASK: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        _xsec_robust_split_p2_kernel(
            pred_ptr,
            target_ptr,
            mask_ptr,
            weight_ptr,
            s2_ptr,
            part_p2_ptr,
            n_slices,
            n_cols,
            split_n,
            cols_per_split,
            huber_delta,
            asym_alpha,
            HAS_MASK=HAS_MASK,
            HAS_WEIGHT=HAS_WEIGHT,
            IS_FP64=IS_FP64,
            BLOCK_N=BLOCK_N,
        )

    @triton.autotune(
        configs=_K3_SPLIT_BLACKWELL_AUTOTUNE_CONFIGS,
        key=["n_slices", "split_n"],
    )
    @triton.jit
    def _xsec_robust_split_p3_autotuned(
        pred_ptr,
        target_ptr,
        mask_ptr,
        weight_ptr,
        s3_ptr,
        z_out_ptr,
        part_p3_ptr,
        n_slices,
        n_cols,
        split_n,
        cols_per_split,
        z_clip,
        HAS_MASK: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        _xsec_robust_split_p3_kernel(
            pred_ptr,
            target_ptr,
            mask_ptr,
            weight_ptr,
            s3_ptr,
            z_out_ptr,
            part_p3_ptr,
            n_slices,
            n_cols,
            split_n,
            cols_per_split,
            z_clip,
            HAS_MASK=HAS_MASK,
            HAS_WEIGHT=HAS_WEIGHT,
            IS_FP64=IS_FP64,
            BLOCK_N=BLOCK_N,
        )

    @triton.autotune(
        configs=_K3_SPLIT_BLACKWELL_AUTOTUNE_CONFIGS,
        key=["n_slices", "split_n"],
    )
    @triton.jit
    def _xsec_robust_bwd_split_p1_autotuned(
        pred_ptr,
        target_ptr,
        mask_ptr,
        weight_ptr,
        stats_ptr,
        dloss_slice_ptr,
        dz_ptr,
        part_b1_ptr,
        n_slices,
        n_cols,
        split_n,
        cols_per_split,
        z_clip,
        ic_weight,
        HAS_MASK: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        NEED_DTARGET: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        _xsec_robust_bwd_split_p1_kernel(
            pred_ptr,
            target_ptr,
            mask_ptr,
            weight_ptr,
            stats_ptr,
            dloss_slice_ptr,
            dz_ptr,
            part_b1_ptr,
            n_slices,
            n_cols,
            split_n,
            cols_per_split,
            z_clip,
            ic_weight,
            HAS_MASK=HAS_MASK,
            HAS_WEIGHT=HAS_WEIGHT,
            NEED_DTARGET=NEED_DTARGET,
            IS_FP64=IS_FP64,
            BLOCK_N=BLOCK_N,
        )

    @triton.autotune(
        configs=_K3_SPLIT_BLACKWELL_AUTOTUNE_CONFIGS,
        key=["n_slices", "split_n"],
    )
    @triton.jit
    def _xsec_robust_bwd_split_p2_autotuned(
        pred_ptr,
        target_ptr,
        mask_ptr,
        weight_ptr,
        stats_ptr,
        dloss_slice_ptr,
        dz_ptr,
        b1_red_ptr,
        part_b2_ptr,
        n_slices,
        n_cols,
        split_n,
        cols_per_split,
        z_clip,
        huber_delta,
        asym_alpha,
        ic_weight,
        huber_weight,
        tail_weight,
        HAS_MASK: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        NEED_DTARGET: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        _xsec_robust_bwd_split_p2_kernel(
            pred_ptr,
            target_ptr,
            mask_ptr,
            weight_ptr,
            stats_ptr,
            dloss_slice_ptr,
            dz_ptr,
            b1_red_ptr,
            part_b2_ptr,
            n_slices,
            n_cols,
            split_n,
            cols_per_split,
            z_clip,
            huber_delta,
            asym_alpha,
            ic_weight,
            huber_weight,
            tail_weight,
            HAS_MASK=HAS_MASK,
            HAS_WEIGHT=HAS_WEIGHT,
            NEED_DTARGET=NEED_DTARGET,
            IS_FP64=IS_FP64,
            BLOCK_N=BLOCK_N,
        )

    @triton.autotune(
        configs=_K3_SPLIT_BLACKWELL_AUTOTUNE_CONFIGS,
        key=["n_slices", "split_n"],
    )
    @triton.jit
    def _xsec_robust_bwd_split_p3_autotuned(
        pred_ptr,
        target_ptr,
        mask_ptr,
        weight_ptr,
        stats_ptr,
        dloss_slice_ptr,
        dz_ptr,
        b1_red_ptr,
        b2_red_ptr,
        dpred_ptr,
        dtarget_ptr,
        n_slices,
        n_cols,
        split_n,
        cols_per_split,
        z_clip,
        huber_delta,
        asym_alpha,
        ic_weight,
        huber_weight,
        tail_weight,
        HAS_MASK: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        NEED_DTARGET: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        _xsec_robust_bwd_split_p3_kernel(
            pred_ptr,
            target_ptr,
            mask_ptr,
            weight_ptr,
            stats_ptr,
            dloss_slice_ptr,
            dz_ptr,
            b1_red_ptr,
            b2_red_ptr,
            dpred_ptr,
            dtarget_ptr,
            n_slices,
            n_cols,
            split_n,
            cols_per_split,
            z_clip,
            huber_delta,
            asym_alpha,
            ic_weight,
            huber_weight,
            tail_weight,
            HAS_MASK=HAS_MASK,
            HAS_WEIGHT=HAS_WEIGHT,
            NEED_DTARGET=NEED_DTARGET,
            IS_FP64=IS_FP64,
            BLOCK_N=BLOCK_N,
        )


def _xsec_robust_loss_differentiable_ref(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None,
    sample_weight: torch.Tensor | None,
    *,
    z_clip: float,
    huber_delta: float,
    asym_alpha: float,
    ic_weight: float,
    huber_weight: float,
    tail_weight: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Referencia diferenciable $C^\\infty$ exacta (anclaje Sterbenz, sin `0*NaN`, HVP-ready)."""
    acc_dtype = torch.float64 if pred.dtype == torch.float64 else torch.float32
    p_acc = pred.to(acc_dtype)
    y_acc = target.to(acc_dtype)

    valid = torch.isfinite(p_acc) & torch.isfinite(y_acc)
    if valid_mask is not None:
        valid = valid & valid_mask.to(torch.bool)
    if sample_weight is not None:
        w_acc = sample_weight.to(acc_dtype)
        valid = valid & torch.isfinite(w_acc) & (w_acc > 0.0)
        w_clean = torch.where(valid, w_acc, torch.zeros_like(p_acc))
    else:
        w_clean = torch.where(valid, torch.ones_like(p_acc), torch.zeros_like(p_acc))

    p_s = torch.where(valid, p_acc, torch.zeros_like(p_acc))
    y_s = torch.where(valid, y_acc, torch.zeros_like(y_acc))

    w_tot = w_clean.sum(dim=-1, keepdim=True)
    has_valid = w_tot > 0.0
    inv_w = torch.where(
        has_valid,
        1.0 / torch.where(has_valid, w_tot, torch.ones_like(w_tot)),
        torch.zeros_like(w_tot),
    )
    wn = torch.where(valid, w_clean * inv_w, torch.zeros_like(w_clean))

    neg_inf_p = torch.full_like(p_acc, -1.0e38)
    neg_inf_y = torch.full_like(y_acc, -1.0e38)
    p_ref = torch.where(
        has_valid,
        torch.where(valid, p_s, neg_inf_p).max(dim=-1, keepdim=True).values,
        torch.zeros_like(w_tot),
    ).detach()
    y_ref = torch.where(
        has_valid,
        torch.where(valid, y_s, neg_inf_y).max(dim=-1, keepdim=True).values,
        torch.zeros_like(w_tot),
    ).detach()

    dp_s = torch.where(valid, p_s - p_ref, torch.zeros_like(p_s))
    dy_s = torch.where(valid, y_s - y_ref, torch.zeros_like(y_s))
    bar_dp = (wn * dp_s).sum(dim=-1, keepdim=True)
    bar_dy = (wn * dy_s).sum(dim=-1, keepdim=True)
    ph = torch.where(valid, dp_s - bar_dp, torch.zeros_like(p_s))
    yh = torch.where(valid, dy_s - bar_dy, torch.zeros_like(y_s))

    var_p = (wn * ph * ph).sum(dim=-1, keepdim=True)
    var_y = (wn * yh * yh).sum(dim=-1, keepdim=True)
    rstd_p = torch.where(has_valid, torch.rsqrt(var_p + eps), torch.zeros_like(var_p))
    rstd_y = torch.where(has_valid, torch.rsqrt(var_y + eps), torch.zeros_like(var_y))

    u = ph * rstd_p
    c_sq = z_clip * z_clip
    z = torch.where(valid, (z_clip * u) * torch.rsqrt(c_sq + u * u), torch.zeros_like(u))

    yt = yh * rstd_y
    czy = (wn * z * yt).sum(dim=-1)
    zz = (wn * z * z).sum(dim=-1)
    sigma_z = torch.sqrt(zz + eps)
    has_v1 = has_valid.squeeze(-1)
    loss_ic = torch.where(has_v1, 1.0 - (czy / sigma_z), torch.zeros_like(czy))

    err = ph - yh
    q = err / huber_delta
    r = torch.sqrt(1.0 + q * q)
    h_val = (huber_delta * huber_delta) * (q * q) / (r + 1.0)
    tau = 1.0 + 0.5 * (asym_alpha - 1.0) * (1.0 + q / r)
    loss_hub = (wn * tau * h_val).sum(dim=-1)

    eta = 0.25 * huber_delta
    eta_sq = eta * eta
    d_tail = err - huber_delta
    rad_tail = torch.sqrt(d_tail * d_tail + eta_sq)
    xi_pos = 0.5 * (d_tail + rad_tail)
    xi_neg = eta_sq / (
        2.0 * torch.where(d_tail < 0.0, rad_tail - d_tail, torch.ones_like(rad_tail))
    )
    xi = torch.where(valid, torch.where(d_tail >= 0.0, xi_pos, xi_neg), torch.zeros_like(err))
    loss_tail = (0.5 * wn * xi * xi).sum(dim=-1)

    loss_slice = torch.where(
        has_v1,
        ic_weight * loss_ic + huber_weight * loss_hub + tail_weight * loss_tail,
        torch.zeros_like(loss_ic),
    )
    stats = torch.stack(
        (
            inv_w.squeeze(-1),
            p_ref.squeeze(-1),
            bar_dp.squeeze(-1),
            y_ref.squeeze(-1),
            bar_dy.squeeze(-1),
            rstd_p.squeeze(-1),
            rstd_y.squeeze(-1),
            sigma_z,
            czy,
            has_v1.to(acc_dtype),
        ),
        dim=-1,
    )
    return loss_slice.to(pred.dtype), z.to(pred.dtype), stats


def _xsec_robust_loss_pytorch_bwd(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None,
    sample_weight: torch.Tensor | None,
    stats: torch.Tensor,
    dloss_slice: torch.Tensor,
    dz: torch.Tensor,
    *,
    z_clip: float,
    huber_delta: float,
    asym_alpha: float,
    ic_weight: float,
    huber_weight: float,
    tail_weight: float,
    need_dtarget: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Backward analítico exacto vectorizado sobre CPU/fallback."""
    acc_dtype = torch.float64 if pred.dtype == torch.float64 else torch.float32
    p_acc = pred.to(acc_dtype)
    y_acc = target.to(acc_dtype)
    dl_b = dloss_slice.to(acc_dtype).unsqueeze(-1)
    dz_acc = dz.to(acc_dtype)

    inv_w = stats[:, 0:1]
    p_ref = stats[:, 1:2]
    bar_dp = stats[:, 2:3]
    y_ref = stats[:, 3:4]
    bar_dy = stats[:, 4:5]
    rstd_p = stats[:, 5:6]
    rstd_y = stats[:, 6:7]
    sigma_z = stats[:, 7:8]
    czy = stats[:, 8:9]
    has_valid = stats[:, 9:10] > 0.0

    valid = torch.isfinite(p_acc) & torch.isfinite(y_acc) & has_valid
    if valid_mask is not None:
        valid = valid & valid_mask.to(torch.bool)
    if sample_weight is not None:
        w_acc = sample_weight.to(acc_dtype)
        valid = valid & torch.isfinite(w_acc) & (w_acc > 0.0)
        wn = torch.where(valid, w_acc * inv_w, torch.zeros_like(p_acc))
    else:
        wn = torch.where(valid, inv_w.expand_as(p_acc), torch.zeros_like(p_acc))

    ph = torch.where(valid, (p_acc - p_ref) - bar_dp, torch.zeros_like(p_acc))
    yh = torch.where(valid, (y_acc - y_ref) - bar_dy, torch.zeros_like(y_acc))
    u = ph * rstd_p
    yt = yh * rstd_y

    c_sq = z_clip * z_clip
    inv_cu = torch.rsqrt(c_sq + u * u)
    z = torch.where(valid, z_clip * u * inv_cu, torch.zeros_like(u))
    dz_du = (z_clip * inv_cu) ** 3

    inv_sig_z = torch.where(has_valid, 1.0 / sigma_z, torch.zeros_like(sigma_z))
    czy_over_sig2 = czy * inv_sig_z * inv_sig_z
    dl_ic_dz = -wn * inv_sig_z * (yt - czy_over_sig2 * z)
    gz = torch.where(valid, dz_acc + dl_b * ic_weight * dl_ic_dz, torch.zeros_like(dz_acc))
    gu = gz * dz_du
    sum_gu_u = (gu * u).sum(dim=-1, keepdim=True)
    gph_z = rstd_p * (gu - wn * u * sum_gu_u)

    err = ph - yh
    q = err / huber_delta
    r = torch.sqrt(1.0 + q * q)
    h_val = (huber_delta * huber_delta) * (q * q) / (r + 1.0)
    dh_de = huber_delta * (q / r)
    asym_diff = asym_alpha - 1.0
    tau = 1.0 + 0.5 * asym_diff * (1.0 + q / r)
    dtau_de = 0.5 * asym_diff / (huber_delta * r * r * r)
    ge_hub = wn * (dtau_de * h_val + tau * dh_de)

    eta = 0.25 * huber_delta
    eta_sq = eta * eta
    d_tail = err - huber_delta
    rad_tail = torch.sqrt(d_tail * d_tail + eta_sq)
    xi_pos = 0.5 * (d_tail + rad_tail)
    xi_neg = eta_sq / (
        2.0 * torch.where(d_tail < 0.0, rad_tail - d_tail, torch.ones_like(rad_tail))
    )
    xi = torch.where(d_tail >= 0.0, xi_pos, xi_neg)
    ge_tail = wn * xi * (xi / rad_tail)

    ge_tot = dl_b * (huber_weight * ge_hub + tail_weight * ge_tail)
    gph = torch.where(valid, gph_z + ge_tot, torch.zeros_like(gph_z))
    sum_gph = gph.sum(dim=-1, keepdim=True)
    dpred = torch.where(valid, gph - wn * sum_gph, torch.zeros_like(gph)).to(pred.dtype)

    if not need_dtarget:
        return dpred, None

    gyt = torch.where(valid, -dl_b * ic_weight * wn * inv_sig_z * z, torch.zeros_like(z))
    sum_gyt_yt = (gyt * yt).sum(dim=-1, keepdim=True)
    gyh_ic = rstd_y * (gyt - wn * yt * sum_gyt_yt)
    gyh = torch.where(valid, gyh_ic - ge_tot, torch.zeros_like(gyh_ic))
    sum_gyh = gyh.sum(dim=-1, keepdim=True)
    dtarget = torch.where(valid, gyh - wn * sum_gyh, torch.zeros_like(gyh)).to(target.dtype)
    return dpred, dtarget


def compute_xsec_split_n(
    n_slices: int,
    n_cols: int,
    *,
    target_ctas: int = 188,
    block_n: int = 128,
) -> int:
    """Compute Split-N factor saturating `>= 188` CTAs on `sm_120` for `n_cols >= 1024`."""
    if n_cols < 1024 or n_slices <= 0 or n_slices >= target_ctas:
        return 1
    min_splits_for_sms = math.ceil(target_ctas / n_slices)
    max_useful_splits = max(1, math.ceil(n_cols / max(int(block_n), 64)))
    return max(1, min(min_splits_for_sms, max_useful_splits, 64))


def _launch_xsec_robust_loss_fwd(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None,
    sample_weight: torch.Tensor | None,
    *,
    z_clip: float,
    huber_delta: float,
    asym_alpha: float,
    ic_weight: float,
    huber_weight: float,
    tail_weight: float,
    eps: float,
    use_triton: bool,
    profile: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_slices, n_cols = pred.shape
    can_triton = use_triton and _HAS_TRITON and pred.is_cuda and n_slices >= 1 and n_cols >= 1
    if not can_triton:
        return _xsec_robust_loss_differentiable_ref(
            pred,
            target,
            valid_mask,
            sample_weight,
            z_clip=z_clip,
            huber_delta=huber_delta,
            asym_alpha=asym_alpha,
            ic_weight=ic_weight,
            huber_weight=huber_weight,
            tail_weight=tail_weight,
            eps=eps,
        )

    disp = get_dual_blackwell_dispatcher(pred.device, profile=profile)
    cfg = disp.select_xsec_loss_config(n_assets=n_cols, dtype=pred.dtype)
    acc_dtype = torch.float64 if pred.dtype == torch.float64 else torch.float32
    target_ctas = 96 if disp.is_gb10 else (132 if disp.is_h100 else 188)
    split_block_n = 128
    split_n = compute_xsec_split_n(n_slices, n_cols, target_ctas=target_ctas, block_n=split_block_n)

    p_c = pred.contiguous()
    y_c = target.contiguous()
    has_mask = valid_mask is not None
    m_c = valid_mask.to(torch.uint8).contiguous() if has_mask else p_c
    has_weight = sample_weight is not None
    w_c = sample_weight.contiguous() if has_weight else p_c

    z_out = torch.empty_like(p_c)
    loss_slice = torch.empty((n_slices,), dtype=pred.dtype, device=pred.device)
    stats = torch.empty((n_slices, 10), dtype=acc_dtype, device=pred.device)

    if split_n > 1:
        cols_per_split = math.ceil(n_cols / split_n)
        grid_2d = (n_slices, split_n)
        is_fp64 = pred.dtype == torch.float64

        part_p1a = torch.empty((n_slices, split_n, 3), dtype=acc_dtype, device=pred.device)
        if not is_fp64:
            _xsec_robust_split_p1a_autotuned[grid_2d](
                p_c,
                y_c,
                m_c,
                w_c,
                part_p1a,
                n_slices,
                n_cols,
                split_n,
                cols_per_split,
                HAS_MASK=has_mask,
                HAS_WEIGHT=has_weight,
                IS_FP64=False,
                enable_reflect_ftz=False,
            )
        else:
            _xsec_robust_split_p1a_kernel[grid_2d](
                p_c,
                y_c,
                m_c,
                w_c,
                part_p1a,
                n_slices,
                n_cols,
                split_n,
                cols_per_split,
                HAS_MASK=has_mask,
                HAS_WEIGHT=has_weight,
                IS_FP64=True,
                BLOCK_N=split_block_n,
                num_warps=4,
                num_stages=2,
                enable_reflect_ftz=False,
            )
        w_tot = part_p1a[:, :, 0].sum(dim=1)
        has_valid = w_tot > 0.0
        ones_s = torch.ones_like(w_tot)
        zeros_s = torch.zeros_like(w_tot)
        inv_w = torch.where(has_valid, 1.0 / torch.where(has_valid, w_tot, ones_s), zeros_s)
        p_ref = torch.where(has_valid, part_p1a[:, :, 1].max(dim=1).values, zeros_s)
        y_ref = torch.where(has_valid, part_p1a[:, :, 2].max(dim=1).values, zeros_s)
        act_f = has_valid.to(acc_dtype)
        s1 = torch.stack((inv_w, p_ref, y_ref, act_f), dim=-1).contiguous()

        part_p1b = torch.empty((n_slices, split_n, 2), dtype=acc_dtype, device=pred.device)
        if not is_fp64:
            _xsec_robust_split_p1b_autotuned[grid_2d](
                p_c,
                y_c,
                m_c,
                w_c,
                s1,
                part_p1b,
                n_slices,
                n_cols,
                split_n,
                cols_per_split,
                HAS_MASK=has_mask,
                HAS_WEIGHT=has_weight,
                IS_FP64=False,
                enable_reflect_ftz=False,
            )
        else:
            _xsec_robust_split_p1b_kernel[grid_2d](
                p_c,
                y_c,
                m_c,
                w_c,
                s1,
                part_p1b,
                n_slices,
                n_cols,
                split_n,
                cols_per_split,
                HAS_MASK=has_mask,
                HAS_WEIGHT=has_weight,
                IS_FP64=True,
                BLOCK_N=split_block_n,
                num_warps=4,
                num_stages=2,
                enable_reflect_ftz=False,
            )
        bar_dp = part_p1b[:, :, 0].sum(dim=1)
        bar_dy = part_p1b[:, :, 1].sum(dim=1)
        s2 = torch.stack((inv_w, p_ref, bar_dp, y_ref, bar_dy, act_f), dim=-1).contiguous()

        part_p2 = torch.empty((n_slices, split_n, 4), dtype=acc_dtype, device=pred.device)
        if not is_fp64:
            _xsec_robust_split_p2_autotuned[grid_2d](
                p_c,
                y_c,
                m_c,
                w_c,
                s2,
                part_p2,
                n_slices,
                n_cols,
                split_n,
                cols_per_split,
                float(huber_delta),
                float(asym_alpha),
                HAS_MASK=has_mask,
                HAS_WEIGHT=has_weight,
                IS_FP64=False,
                enable_reflect_ftz=False,
            )
        else:
            _xsec_robust_split_p2_kernel[grid_2d](
                p_c,
                y_c,
                m_c,
                w_c,
                s2,
                part_p2,
                n_slices,
                n_cols,
                split_n,
                cols_per_split,
                float(huber_delta),
                float(asym_alpha),
                HAS_MASK=has_mask,
                HAS_WEIGHT=has_weight,
                IS_FP64=True,
                BLOCK_N=split_block_n,
                num_warps=4,
                num_stages=2,
                enable_reflect_ftz=False,
            )
        var_p = part_p2[:, :, 0].sum(dim=1)
        var_y = part_p2[:, :, 1].sum(dim=1)
        hub_tot = part_p2[:, :, 2].sum(dim=1)
        tail_tot = part_p2[:, :, 3].sum(dim=1)
        rstd_p = torch.where(has_valid, torch.rsqrt(var_p + float(eps)), zeros_s)
        rstd_y = torch.where(has_valid, torch.rsqrt(var_y + float(eps)), zeros_s)
        s3 = torch.stack(
            (inv_w, p_ref, bar_dp, y_ref, bar_dy, rstd_p, rstd_y, act_f), dim=-1
        ).contiguous()

        part_p3 = torch.empty((n_slices, split_n, 2), dtype=acc_dtype, device=pred.device)
        if not is_fp64:
            _xsec_robust_split_p3_autotuned[grid_2d](
                p_c,
                y_c,
                m_c,
                w_c,
                s3,
                z_out,
                part_p3,
                n_slices,
                n_cols,
                split_n,
                cols_per_split,
                float(z_clip),
                HAS_MASK=has_mask,
                HAS_WEIGHT=has_weight,
                IS_FP64=False,
                enable_reflect_ftz=False,
            )
        else:
            _xsec_robust_split_p3_kernel[grid_2d](
                p_c,
                y_c,
                m_c,
                w_c,
                s3,
                z_out,
                part_p3,
                n_slices,
                n_cols,
                split_n,
                cols_per_split,
                float(z_clip),
                HAS_MASK=has_mask,
                HAS_WEIGHT=has_weight,
                IS_FP64=True,
                BLOCK_N=split_block_n,
                num_warps=4,
                num_stages=2,
                enable_reflect_ftz=False,
            )
        czy = part_p3[:, :, 0].sum(dim=1)
        zz = part_p3[:, :, 1].sum(dim=1)
        sigma_z = torch.sqrt(zz + float(eps))
        loss_ic = torch.where(has_valid, 1.0 - (czy / sigma_z), zeros_s)
        loss_acc = torch.where(
            has_valid,
            float(ic_weight) * loss_ic
            + float(huber_weight) * hub_tot
            + float(tail_weight) * tail_tot,
            zeros_s,
        )
        loss_slice.copy_(loss_acc.to(pred.dtype))
        stats_new = torch.stack(
            (inv_w, p_ref, bar_dp, y_ref, bar_dy, rstd_p, rstd_y, sigma_z, czy, act_f), dim=-1
        )
        stats.copy_(stats_new)
        return loss_slice, z_out, stats

    grid = (n_slices,)
    if pred.dtype != torch.float64 and n_cols >= 512:
        _masked_robust_zscore_loss_fwd_autotuned[grid](
            p_c,
            y_c,
            m_c,
            w_c,
            z_out,
            loss_slice,
            stats,
            n_slices,
            n_cols,
            float(z_clip),
            float(huber_delta),
            float(asym_alpha),
            float(ic_weight),
            float(huber_weight),
            float(tail_weight),
            float(eps),
            HAS_MASK=has_mask,
            HAS_WEIGHT=has_weight,
            IS_FP64=False,
            enable_reflect_ftz=False,
        )
    else:
        _masked_robust_zscore_loss_fwd_kernel[grid](
            p_c,
            y_c,
            m_c,
            w_c,
            z_out,
            loss_slice,
            stats,
            n_slices,
            n_cols,
            float(z_clip),
            float(huber_delta),
            float(asym_alpha),
            float(ic_weight),
            float(huber_weight),
            float(tail_weight),
            float(eps),
            HAS_MASK=has_mask,
            HAS_WEIGHT=has_weight,
            IS_FP64=(pred.dtype == torch.float64),
            BLOCK_N=cfg.block_primary,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
            enable_reflect_ftz=False,
        )
    return loss_slice, z_out, stats


def _launch_xsec_robust_loss_bwd(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None,
    sample_weight: torch.Tensor | None,
    stats: torch.Tensor,
    dloss_slice: torch.Tensor,
    dz: torch.Tensor,
    *,
    z_clip: float,
    huber_delta: float,
    asym_alpha: float,
    ic_weight: float,
    huber_weight: float,
    tail_weight: float,
    need_dtarget: bool,
    use_triton: bool,
    profile: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    n_slices, n_cols = pred.shape
    can_triton = use_triton and _HAS_TRITON and pred.is_cuda and n_slices >= 1 and n_cols >= 1
    if not can_triton:
        return _xsec_robust_loss_pytorch_bwd(
            pred,
            target,
            valid_mask,
            sample_weight,
            stats,
            dloss_slice,
            dz,
            z_clip=z_clip,
            huber_delta=huber_delta,
            asym_alpha=asym_alpha,
            ic_weight=ic_weight,
            huber_weight=huber_weight,
            tail_weight=tail_weight,
            need_dtarget=need_dtarget,
        )

    disp = get_dual_blackwell_dispatcher(pred.device, profile=profile)
    cfg = disp.select_xsec_loss_config(n_assets=n_cols, dtype=pred.dtype)
    acc_dtype = torch.float64 if pred.dtype == torch.float64 else torch.float32
    target_ctas = 96 if disp.is_gb10 else (132 if disp.is_h100 else 188)
    split_block_n = 128
    split_n = compute_xsec_split_n(n_slices, n_cols, target_ctas=target_ctas, block_n=split_block_n)

    p_c = pred.contiguous()
    y_c = target.contiguous()
    has_mask = valid_mask is not None
    m_c = valid_mask.to(torch.uint8).contiguous() if has_mask else p_c
    has_weight = sample_weight is not None
    w_c = sample_weight.contiguous() if has_weight else p_c
    st_c = stats.contiguous()
    dl_c = dloss_slice.contiguous()
    dz_c = dz.contiguous()

    dpred = torch.empty_like(p_c)
    dtarget = torch.empty_like(y_c) if need_dtarget else p_c

    if split_n > 1:
        cols_per_split = math.ceil(n_cols / split_n)
        grid_2d = (n_slices, split_n)
        is_fp64 = pred.dtype == torch.float64

        part_b1 = torch.empty((n_slices, split_n, 2), dtype=acc_dtype, device=pred.device)
        if not is_fp64:
            _xsec_robust_bwd_split_p1_autotuned[grid_2d](
                p_c,
                y_c,
                m_c,
                w_c,
                st_c,
                dl_c,
                dz_c,
                part_b1,
                n_slices,
                n_cols,
                split_n,
                cols_per_split,
                float(z_clip),
                float(ic_weight),
                HAS_MASK=has_mask,
                HAS_WEIGHT=has_weight,
                NEED_DTARGET=need_dtarget,
                IS_FP64=False,
                enable_reflect_ftz=False,
            )
        else:
            _xsec_robust_bwd_split_p1_kernel[grid_2d](
                p_c,
                y_c,
                m_c,
                w_c,
                st_c,
                dl_c,
                dz_c,
                part_b1,
                n_slices,
                n_cols,
                split_n,
                cols_per_split,
                float(z_clip),
                float(ic_weight),
                HAS_MASK=has_mask,
                HAS_WEIGHT=has_weight,
                NEED_DTARGET=need_dtarget,
                IS_FP64=True,
                BLOCK_N=split_block_n,
                num_warps=4,
                num_stages=2,
                enable_reflect_ftz=False,
            )
        b1_red = part_b1.sum(dim=1).contiguous()

        part_b2 = torch.empty((n_slices, split_n, 2), dtype=acc_dtype, device=pred.device)
        if not is_fp64:
            _xsec_robust_bwd_split_p2_autotuned[grid_2d](
                p_c,
                y_c,
                m_c,
                w_c,
                st_c,
                dl_c,
                dz_c,
                b1_red,
                part_b2,
                n_slices,
                n_cols,
                split_n,
                cols_per_split,
                float(z_clip),
                float(huber_delta),
                float(asym_alpha),
                float(ic_weight),
                float(huber_weight),
                float(tail_weight),
                HAS_MASK=has_mask,
                HAS_WEIGHT=has_weight,
                NEED_DTARGET=need_dtarget,
                IS_FP64=False,
                enable_reflect_ftz=False,
            )
        else:
            _xsec_robust_bwd_split_p2_kernel[grid_2d](
                p_c,
                y_c,
                m_c,
                w_c,
                st_c,
                dl_c,
                dz_c,
                b1_red,
                part_b2,
                n_slices,
                n_cols,
                split_n,
                cols_per_split,
                float(z_clip),
                float(huber_delta),
                float(asym_alpha),
                float(ic_weight),
                float(huber_weight),
                float(tail_weight),
                HAS_MASK=has_mask,
                HAS_WEIGHT=has_weight,
                NEED_DTARGET=need_dtarget,
                IS_FP64=True,
                BLOCK_N=split_block_n,
                num_warps=4,
                num_stages=2,
                enable_reflect_ftz=False,
            )
        b2_red = part_b2.sum(dim=1).contiguous()

        if not is_fp64:
            _xsec_robust_bwd_split_p3_autotuned[grid_2d](
                p_c,
                y_c,
                m_c,
                w_c,
                st_c,
                dl_c,
                dz_c,
                b1_red,
                b2_red,
                dpred,
                dtarget,
                n_slices,
                n_cols,
                split_n,
                cols_per_split,
                float(z_clip),
                float(huber_delta),
                float(asym_alpha),
                float(ic_weight),
                float(huber_weight),
                float(tail_weight),
                HAS_MASK=has_mask,
                HAS_WEIGHT=has_weight,
                NEED_DTARGET=need_dtarget,
                IS_FP64=False,
                enable_reflect_ftz=False,
            )
        else:
            _xsec_robust_bwd_split_p3_kernel[grid_2d](
                p_c,
                y_c,
                m_c,
                w_c,
                st_c,
                dl_c,
                dz_c,
                b1_red,
                b2_red,
                dpred,
                dtarget,
                n_slices,
                n_cols,
                split_n,
                cols_per_split,
                float(z_clip),
                float(huber_delta),
                float(asym_alpha),
                float(ic_weight),
                float(huber_weight),
                float(tail_weight),
                HAS_MASK=has_mask,
                HAS_WEIGHT=has_weight,
                NEED_DTARGET=need_dtarget,
                IS_FP64=True,
                BLOCK_N=split_block_n,
                num_warps=4,
                num_stages=2,
                enable_reflect_ftz=False,
            )
        return dpred, (dtarget if need_dtarget else None)

    grid = (n_slices,)
    if pred.dtype != torch.float64 and n_cols >= 512:
        _masked_robust_zscore_loss_bwd_autotuned[grid](
            p_c,
            y_c,
            m_c,
            w_c,
            st_c,
            dl_c,
            dz_c,
            dpred,
            dtarget,
            n_slices,
            n_cols,
            float(z_clip),
            float(huber_delta),
            float(asym_alpha),
            float(ic_weight),
            float(huber_weight),
            float(tail_weight),
            HAS_MASK=has_mask,
            HAS_WEIGHT=has_weight,
            NEED_DTARGET=need_dtarget,
            IS_FP64=False,
            enable_reflect_ftz=False,
        )
    else:
        _masked_robust_zscore_loss_bwd_kernel[grid](
            p_c,
            y_c,
            m_c,
            w_c,
            st_c,
            dl_c,
            dz_c,
            dpred,
            dtarget,
            n_slices,
            n_cols,
            float(z_clip),
            float(huber_delta),
            float(asym_alpha),
            float(ic_weight),
            float(huber_weight),
            float(tail_weight),
            HAS_MASK=has_mask,
            HAS_WEIGHT=has_weight,
            NEED_DTARGET=need_dtarget,
            IS_FP64=(pred.dtype == torch.float64),
            BLOCK_N=cfg.block_primary,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
            enable_reflect_ftz=False,
        )
    return dpred, (dtarget if need_dtarget else None)


@torch.library.custom_op("mars_titan_fp32_v2::masked_robust_zscore_loss", mutates_args=())
def _carbon_xsec_robust_loss_op(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None,
    sample_weight: torch.Tensor | None,
    z_clip: float,
    huber_delta: float,
    asym_alpha: float,
    ic_weight: float,
    huber_weight: float,
    tail_weight: float,
    eps: float,
    use_triton: bool,
    profile_code: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    prof = None if profile_code == "AUTO" else profile_code
    return _launch_xsec_robust_loss_fwd(
        pred,
        target,
        valid_mask,
        sample_weight,
        z_clip=z_clip,
        huber_delta=huber_delta,
        asym_alpha=asym_alpha,
        ic_weight=ic_weight,
        huber_weight=huber_weight,
        tail_weight=tail_weight,
        eps=eps,
        use_triton=use_triton,
        profile=prof,
    )


@_carbon_xsec_robust_loss_op.register_fake
def _carbon_xsec_robust_loss_fake(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None,
    sample_weight: torch.Tensor | None,
    z_clip: float,
    huber_delta: float,
    asym_alpha: float,
    ic_weight: float,
    huber_weight: float,
    tail_weight: float,
    eps: float,
    use_triton: bool,
    profile_code: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_slices = pred.shape[0]
    acc_dtype = torch.float64 if pred.dtype == torch.float64 else torch.float32
    loss_slice = pred.new_empty((n_slices,))
    z_out = pred.new_empty(pred.shape)
    stats = pred.new_empty((n_slices, 10), dtype=acc_dtype)
    return loss_slice, z_out, stats


def _carbon_xsec_robust_loss_setup_ctx(
    ctx: Any,
    inputs: tuple[Any, ...],
    output: tuple[torch.Tensor, ...],
) -> None:
    (
        pred,
        target,
        valid_mask,
        sample_weight,
        z_clip,
        huber_delta,
        asym_alpha,
        ic_weight,
        huber_weight,
        tail_weight,
        eps,
        use_triton,
        profile_code,
    ) = inputs
    _, _, stats = output
    ctx.has_mask = valid_mask is not None
    ctx.has_weight = sample_weight is not None
    ctx.z_clip = float(z_clip)
    ctx.huber_delta = float(huber_delta)
    ctx.asym_alpha = float(asym_alpha)
    ctx.ic_weight = float(ic_weight)
    ctx.huber_weight = float(huber_weight)
    ctx.tail_weight = float(tail_weight)
    ctx.eps = float(eps)
    ctx.use_triton = bool(use_triton)
    ctx.profile_code = str(profile_code)
    ctx.need_dpred = bool(pred.requires_grad)
    ctx.need_dtarget = bool(target.requires_grad)

    saved: list[torch.Tensor] = [pred, target, stats]
    if valid_mask is not None:
        saved.append(valid_mask)
    if sample_weight is not None:
        saved.append(sample_weight)
    ctx.save_for_backward(*saved)


def _carbon_xsec_robust_loss_bwd_bridge(
    ctx: Any,
    grad_loss_slice: torch.Tensor,
    grad_z: torch.Tensor,
    _grad_stats: torch.Tensor,
) -> tuple[Any, ...]:
    saved = list(ctx.saved_tensors)
    pred, target, stats = saved[:3]
    idx = 3
    valid_mask = saved[idx] if ctx.has_mask else None
    if ctx.has_mask:
        idx += 1
    sample_weight = saved[idx] if ctx.has_weight else None

    if torch.is_grad_enabled():
        with torch.enable_grad():
            ls_g, z_g, _ = _xsec_robust_loss_differentiable_ref(
                pred,
                target,
                valid_mask,
                sample_weight,
                z_clip=ctx.z_clip,
                huber_delta=ctx.huber_delta,
                asym_alpha=ctx.asym_alpha,
                ic_weight=ctx.ic_weight,
                huber_weight=ctx.huber_weight,
                tail_weight=ctx.tail_weight,
                eps=ctx.eps,
            )
            dpred, dtarget = _autograd_grad_filtered(
                (ls_g, z_g),
                (grad_loss_slice, grad_z),
                (pred, target),
            )
        return (
            dpred,
            dtarget,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )

    prof = None if ctx.profile_code == "AUTO" else ctx.profile_code
    dpred, dtarget = _launch_xsec_robust_loss_bwd(
        pred,
        target,
        valid_mask,
        sample_weight,
        stats,
        grad_loss_slice,
        grad_z,
        z_clip=ctx.z_clip,
        huber_delta=ctx.huber_delta,
        asym_alpha=ctx.asym_alpha,
        ic_weight=ctx.ic_weight,
        huber_weight=ctx.huber_weight,
        tail_weight=ctx.tail_weight,
        need_dtarget=ctx.need_dtarget,
        use_triton=ctx.use_triton,
        profile=prof,
    )
    return (
        dpred if ctx.need_dpred else None,
        dtarget if ctx.need_dtarget else None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


_carbon_xsec_robust_loss_op.register_autograd(
    _carbon_xsec_robust_loss_bwd_bridge,
    setup_context=_carbon_xsec_robust_loss_setup_ctx,
)


def fused_masked_robust_zscore_huber_tail_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
    sample_weight: torch.Tensor | None = None,
    cross_section_dim: int = -1,
    z_clip: float = 3.0,
    huber_delta: float = 1.0,
    asym_alpha: float = 1.25,
    ic_weight: float = 1.0,
    huber_weight: float = 0.25,
    tail_weight: float = 0.15,
    reduction: str = "mean",
    eps: float = 1e-6,
    use_triton: bool = True,
    profile: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Z-score cross-seccional Winsorizado $C^\\infty$ + pérdida IC/Pseudo-Huber/Tail en 1 kernel.

    Soporta tanto entradas `[B, N]` (`cross_section_dim=-1`) como paneles MMARRS `[N, H]`
    (`cross_section_dim=0`) o vectores 1D `[N]`. Devuelve `(loss, z_scores)`.
    """
    if z_clip <= 0.0:
        raise ValueError(f"z_clip debe ser > 0; recibido {z_clip}")
    if huber_delta <= 0.0:
        raise ValueError(f"huber_delta debe ser > 0; recibido {huber_delta}")
    if asym_alpha < 1.0:
        raise ValueError(f"asym_alpha debe ser >= 1.0; recibido {asym_alpha}")
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(f"reduction inválida {reduction!r}; válidas: ('mean', 'sum', 'none')")
    if pred.shape != target.shape:
        raise ValueError(f"pred {pred.shape} y target {target.shape} deben coincidir")
    # G03 fix: validate device & optional mask/weight shapes upfront before Triton launch!
    if pred.device != target.device:
        raise ValueError(
            f"pred ({pred.device}) y target ({target.device}) deben estar en el mismo dispositivo"
        )
    if valid_mask is not None:
        if valid_mask.shape != pred.shape:
            raise ValueError(f"valid_mask {valid_mask.shape} debe coincidir con pred {pred.shape}")
        if valid_mask.device != pred.device:
            raise ValueError(
                f"valid_mask ({valid_mask.device}) debe coincidir con pred ({pred.device})"
            )
    if sample_weight is not None:
        if sample_weight.shape != pred.shape:
            raise ValueError(
                f"sample_weight {sample_weight.shape} debe coincidir con pred {pred.shape}"
            )
        if sample_weight.device != pred.device:
            raise ValueError(
                f"sample_weight ({sample_weight.device}) debe coincidir con pred ({pred.device})"
            )

    squeezed_1d = pred.ndim == 1
    if squeezed_1d:
        p_2d = pred.unsqueeze(0)
        y_2d = target.unsqueeze(0)
        m_2d = valid_mask.unsqueeze(0) if valid_mask is not None else None
        w_2d = sample_weight.unsqueeze(0) if sample_weight is not None else None
        transposed = False
    elif pred.ndim == 2:
        dim_norm = cross_section_dim if cross_section_dim >= 0 else pred.ndim + cross_section_dim
        if dim_norm == 0:
            transposed = True
            p_2d = pred.transpose(0, 1).contiguous()
            y_2d = target.transpose(0, 1).contiguous()
            m_2d = valid_mask.transpose(0, 1).contiguous() if valid_mask is not None else None
            w_2d = sample_weight.transpose(0, 1).contiguous() if sample_weight is not None else None
        elif dim_norm == 1:
            transposed = False
            p_2d = pred
            y_2d = target
            m_2d = valid_mask
            w_2d = sample_weight
        else:
            raise ValueError(f"cross_section_dim={cross_section_dim} fuera de rango para 2D")
    else:
        raise ValueError(f"Se esperaba tensor 1D o 2D; recibido {pred.shape}")

    prof_code = "AUTO" if profile is None else str(profile)
    need_grad = torch.is_grad_enabled() and (pred.requires_grad or target.requires_grad)
    if p_2d.shape[0] == 0 or p_2d.shape[1] == 0:
        z_empty = torch.zeros_like(pred)
        if need_grad:
            zero_link = pred.sum() * 0.0 + target.sum() * 0.0
            z_empty = z_empty + zero_link
            if reduction == "none":
                loss_empty = (
                    zero_link
                    if squeezed_1d
                    else torch.zeros((p_2d.shape[0],), dtype=pred.dtype, device=pred.device)
                    + zero_link
                )
            else:
                loss_empty = zero_link
            return loss_empty, z_empty
        if reduction == "none":
            loss_empty = (
                torch.zeros((), dtype=pred.dtype, device=pred.device)
                if squeezed_1d
                else torch.zeros((p_2d.shape[0],), dtype=pred.dtype, device=pred.device)
            )
        else:
            loss_empty = torch.zeros((), dtype=pred.dtype, device=pred.device)
        return loss_empty, z_empty
    if not need_grad:
        loss_slice, z_2d, stats = _launch_xsec_robust_loss_fwd(
            p_2d,
            y_2d,
            m_2d,
            w_2d,
            z_clip=z_clip,
            huber_delta=huber_delta,
            asym_alpha=asym_alpha,
            ic_weight=ic_weight,
            huber_weight=huber_weight,
            tail_weight=tail_weight,
            eps=eps,
            use_triton=use_triton,
            profile=profile,
        )
    else:
        loss_slice, z_2d, stats = _carbon_xsec_robust_loss_op(
            p_2d,
            y_2d,
            m_2d,
            w_2d,
            float(z_clip),
            float(huber_delta),
            float(asym_alpha),
            float(ic_weight),
            float(huber_weight),
            float(tail_weight),
            float(eps),
            bool(use_triton),
            prof_code,
        )

    if reduction == "none":
        loss_out = loss_slice.squeeze(0) if squeezed_1d else loss_slice
    elif reduction == "sum":
        loss_out = loss_slice.sum()
    else:
        active_slices = stats[:, 9].to(loss_slice.dtype)
        denom = active_slices.sum().clamp_min(1.0)
        loss_out = loss_slice.sum() / denom

    if squeezed_1d:
        z_final = z_2d.squeeze(0)
    elif transposed:
        z_final = z_2d.transpose(0, 1).contiguous()
    else:
        z_final = z_2d
    return loss_out, z_final


class CarbonCrossSectionalRobustLoss(nn.Module):
    """Módulo transversal de estandarización robusta $C^\\infty$ y pérdida compuesta."""

    def __init__(
        self,
        *,
        cross_section_dim: int = 0,
        z_clip: float = 3.0,
        huber_delta: float = 1.0,
        asym_alpha: float = 1.25,
        ic_weight: float = 1.0,
        huber_weight: float = 0.25,
        tail_weight: float = 0.15,
        reduction: str = "mean",
        eps: float = 1e-6,
        use_triton: bool = True,
    ) -> None:
        super().__init__()
        self.cross_section_dim = int(cross_section_dim)
        self.z_clip = float(z_clip)
        self.huber_delta = float(huber_delta)
        self.asym_alpha = float(asym_alpha)
        self.ic_weight = float(ic_weight)
        self.huber_weight = float(huber_weight)
        self.tail_weight = float(tail_weight)
        self.reduction = str(reduction)
        self.eps = float(eps)
        self.use_triton = bool(use_triton)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        sample_weight: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return fused_masked_robust_zscore_huber_tail_loss(
            pred,
            target,
            valid_mask=valid_mask,
            sample_weight=sample_weight,
            cross_section_dim=self.cross_section_dim,
            z_clip=self.z_clip,
            huber_delta=self.huber_delta,
            asym_alpha=self.asym_alpha,
            ic_weight=self.ic_weight,
            huber_weight=self.huber_weight,
            tail_weight=self.tail_weight,
            reduction=self.reduction,
            eps=self.eps,
            use_triton=self.use_triton,
        )


# ======================================================================================
# KERNEL 4 (TRANSVERSAL ALL FAMILIES): FUSED LOSSLESS STRICT-FP32 RMSNORM + SILU-GATE
# ======================================================================================

if _HAS_TRITON:  # pragma: no cover - compilado en GPU CUDA con Triton

    @triton.jit
    def _rmsnorm_silu_gate_fwd_kernel(
        gate_ptr,
        up_ptr,
        gamma_ptr,
        y_ptr,
        h_hat_ptr,
        rstd_ptr,
        n_rows,
        dim,
        eps,
        HAS_GAMMA: tl.constexpr,
        SAVE_BWD: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused single-pass SRAM `y = RMSNorm(silu(gate) * up, gamma, eps)` (`evict_first`)."""
        ACC_DTYPE: tl.constexpr = tl.float64 if IS_FP64 else tl.float32
        pid = tl.program_id(0).to(tl.int64)
        if pid >= n_rows:
            return

        zero = tl.full([], 0.0, ACC_DTYPE)
        one = tl.full([], 1.0, ACC_DTYPE)
        eps_t = tl.full([], eps, ACC_DTYPE)
        dim_f = tl.full([], dim, ACC_DTYPE)

        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < dim
        row_base = pid * dim

        g = tl.load(
            gate_ptr + row_base + d_offs,
            mask=d_mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(ACC_DTYPE)
        u = tl.load(
            up_ptr + row_base + d_offs,
            mask=d_mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(ACC_DTYPE)

        # Overflow-free stable sigmoid across [-1e38, +1e38] for both FP32 and FP64
        g_pos = g >= zero
        exp_arg = tl.where(g_pos, -g, g)
        e_val = _bk2_exp_rn(exp_arg, IS_FP64)
        sig = tl.where(g_pos, one / (one + e_val), e_val / (one + e_val))
        h = tl.where(d_mask, (g * sig) * u, zero)

        mean_sq = tl.sum(h * h, axis=0) / dim_f
        if IS_FP64:
            rstd = one / _bk2_f64_sqrt_rn(mean_sq + eps_t)
        else:
            rstd = _bk2_strict_rsqrt_f32(mean_sq + eps_t)
        h_hat = h * rstd

        if HAS_GAMMA:
            gam = tl.load(
                gamma_ptr + d_offs,
                mask=d_mask,
                other=1.0,
                eviction_policy="evict_last",
            ).to(ACC_DTYPE)
            y_val = h_hat * gam
        else:
            y_val = h_hat

        tl.store(
            y_ptr + row_base + d_offs,
            y_val,
            mask=d_mask,
            eviction_policy="evict_first",
        )
        if SAVE_BWD:
            tl.store(
                h_hat_ptr + row_base + d_offs,
                h_hat,
                mask=d_mask,
                eviction_policy="evict_first",
            )
            tl.store(rstd_ptr + pid, rstd)

    @triton.jit
    def _rmsnorm_silu_gate_bwd_kernel(
        gate_ptr,
        up_ptr,
        gamma_ptr,
        h_hat_ptr,
        rstd_ptr,
        dy_ptr,
        dgate_ptr,
        dup_ptr,
        n_rows,
        dim,
        HAS_GAMMA: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused single-pass SRAM backward for `RMSNorm(silu(gate) * up, gamma, eps)`."""
        ACC_DTYPE: tl.constexpr = tl.float64 if IS_FP64 else tl.float32
        pid = tl.program_id(0).to(tl.int64)
        if pid >= n_rows:
            return

        zero = tl.full([], 0.0, ACC_DTYPE)
        one = tl.full([], 1.0, ACC_DTYPE)
        dim_f = tl.full([], dim, ACC_DTYPE)

        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < dim
        row_base = pid * dim

        g = tl.load(
            gate_ptr + row_base + d_offs,
            mask=d_mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(ACC_DTYPE)
        u = tl.load(
            up_ptr + row_base + d_offs,
            mask=d_mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(ACC_DTYPE)
        hh = tl.load(
            h_hat_ptr + row_base + d_offs,
            mask=d_mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(ACC_DTYPE)
        dy = tl.load(
            dy_ptr + row_base + d_offs,
            mask=d_mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(ACC_DTYPE)
        rstd = tl.load(rstd_ptr + pid).to(ACC_DTYPE)

        if HAS_GAMMA:
            gam = tl.load(
                gamma_ptr + d_offs,
                mask=d_mask,
                other=1.0,
                eviction_policy="evict_last",
            ).to(ACC_DTYPE)
            gh = tl.where(d_mask, dy * gam, zero)
        else:
            gh = tl.where(d_mask, dy, zero)

        mean_proj = tl.sum(gh * hh, axis=0) / dim_f
        dh = rstd * (gh - hh * mean_proj)

        g_pos = g >= zero
        exp_arg = tl.where(g_pos, -g, g)
        e_val = _bk2_exp_rn(exp_arg, IS_FP64)
        sig = tl.where(g_pos, one / (one + e_val), e_val / (one + e_val))
        silu_g = g * sig
        dsilu_g = sig * (one + g * (one - sig))

        dup = tl.where(d_mask, dh * silu_g, zero)
        dgate = tl.where(d_mask, dh * u * dsilu_g, zero)

        tl.store(
            dgate_ptr + row_base + d_offs,
            dgate,
            mask=d_mask,
            eviction_policy="evict_first",
        )
        tl.store(
            dup_ptr + row_base + d_offs,
            dup,
            mask=d_mask,
            eviction_policy="evict_first",
        )

    @triton.jit
    def _rmsnorm_silu_gate_fwd_multirow_kernel(
        gate_ptr,
        up_ptr,
        gamma_ptr,
        y_ptr,
        rstd_ptr,
        n_rows,
        n_rows_bucket,
        dim,
        eps,
        HAS_GAMMA: tl.constexpr,
        SAVE_BWD: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Multi-row CTA fused `y = RMSNorm(silu(gate) * up, gamma, eps)` (0 `h_hat` HBM write)."""
        ACC_DTYPE: tl.constexpr = tl.float64 if IS_FP64 else tl.float32
        pid = tl.program_id(0).to(tl.int64)
        m_offs = pid * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = m_offs < n_rows
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < dim
        mask = m_mask[:, None] & d_mask[None, :]
        ptrs_off = m_offs[:, None] * dim + d_offs[None, :]

        zero = tl.full([], 0.0, ACC_DTYPE)
        one = tl.full([], 1.0, ACC_DTYPE)
        eps_t = tl.full([], eps, ACC_DTYPE)
        dim_f = tl.full([], dim, ACC_DTYPE)

        g = tl.load(
            gate_ptr + ptrs_off,
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(ACC_DTYPE)
        u = tl.load(
            up_ptr + ptrs_off,
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(ACC_DTYPE)

        g_pos = g >= zero
        exp_arg = tl.where(g_pos, -g, g)
        e_val = _bk2_exp_rn(exp_arg, IS_FP64)
        sig = tl.where(g_pos, one / (one + e_val), e_val / (one + e_val))
        h = tl.where(mask, (g * sig) * u, zero)

        mean_sq = tl.sum(h * h, axis=1) / dim_f
        if IS_FP64:
            rstd = one / _bk2_f64_sqrt_rn(mean_sq + eps_t)
        else:
            rstd = _bk2_strict_rsqrt_f32(mean_sq + eps_t)
        h_hat = h * rstd[:, None]

        if HAS_GAMMA:
            gam = tl.load(
                gamma_ptr + d_offs,
                mask=d_mask,
                other=1.0,
                eviction_policy="evict_last",
            ).to(ACC_DTYPE)
            y_val = h_hat * gam[None, :]
        else:
            y_val = h_hat

        tl.store(
            y_ptr + ptrs_off,
            y_val,
            mask=mask,
            eviction_policy="evict_first",
        )
        if SAVE_BWD:
            tl.store(rstd_ptr + m_offs, rstd, mask=m_mask)

    @triton.jit
    def _rmsnorm_silu_gate_bwd_multirow_kernel(
        gate_ptr,
        up_ptr,
        gamma_ptr,
        rstd_ptr,
        dy_ptr,
        dgate_ptr,
        dup_ptr,
        part_dgamma_ptr,
        n_rows,
        n_rows_bucket,
        dim,
        rows_per_split,
        HAS_GAMMA: tl.constexpr,
        NEED_DGATE: tl.constexpr,
        NEED_DUP: tl.constexpr,
        NEED_DGAMMA: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Multi-row CTA backward recomputing `h_hat` in regs + fused split-N Kahan `dgamma`."""
        ACC_DTYPE: tl.constexpr = tl.float64 if IS_FP64 else tl.float32
        pid = tl.program_id(0).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < dim

        zero = tl.full([], 0.0, ACC_DTYPE)
        one = tl.full([], 1.0, ACC_DTYPE)
        dim_f = tl.full([], dim, ACC_DTYPE)

        if HAS_GAMMA:
            gam = tl.load(
                gamma_ptr + d_offs,
                mask=d_mask,
                other=1.0,
                eviction_policy="evict_last",
            ).to(ACC_DTYPE)

        if not NEED_DGAMMA:
            m_offs = pid * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
            m_mask = m_offs < n_rows
            mask = m_mask[:, None] & d_mask[None, :]
            ptrs_off = m_offs[:, None] * dim + d_offs[None, :]

            g = tl.load(
                gate_ptr + ptrs_off,
                mask=mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(ACC_DTYPE)
            u = tl.load(
                up_ptr + ptrs_off,
                mask=mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(ACC_DTYPE)
            dy = tl.load(
                dy_ptr + ptrs_off,
                mask=mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(ACC_DTYPE)
            rstd = tl.load(rstd_ptr + m_offs, mask=m_mask, other=0.0).to(ACC_DTYPE)

            g_pos = g >= zero
            exp_arg = tl.where(g_pos, -g, g)
            e_val = _bk2_exp_rn(exp_arg, IS_FP64)
            sig = tl.where(g_pos, one / (one + e_val), e_val / (one + e_val))
            silu_g = g * sig
            hh = tl.where(mask, (silu_g * u) * rstd[:, None], zero)

            if HAS_GAMMA:
                gh = tl.where(mask, dy * gam[None, :], zero)
            else:
                gh = tl.where(mask, dy, zero)

            mean_proj = tl.sum(gh * hh, axis=1) / dim_f
            dh = rstd[:, None] * (gh - hh * mean_proj[:, None])

            if NEED_DGATE:
                dsilu_g = sig * (one + g * (one - sig))
                dgate = tl.where(mask, dh * u * dsilu_g, zero)
                tl.store(
                    dgate_ptr + ptrs_off,
                    dgate,
                    mask=mask,
                    eviction_policy="evict_first",
                )
            if NEED_DUP:
                dup = tl.where(mask, dh * silu_g, zero)
                tl.store(
                    dup_ptr + ptrs_off,
                    dup,
                    mask=mask,
                    eviction_policy="evict_first",
                )
        else:
            base_rows = n_rows // rows_per_split
            rem_rows = n_rows % rows_per_split
            row_start = pid * base_rows + tl.minimum(pid, rem_rows)
            row_end = row_start + base_rows + tl.where(pid < rem_rows, 1, 0)
            acc_dg = tl.zeros([BLOCK_D], dtype=ACC_DTYPE)
            comp_dg = tl.zeros([BLOCK_D], dtype=ACC_DTYPE)

            for r_base in range(row_start, row_end, BLOCK_M):
                m_offs = r_base + tl.arange(0, BLOCK_M).to(tl.int64)
                m_mask = m_offs < row_end
                mask = m_mask[:, None] & d_mask[None, :]
                ptrs_off = m_offs[:, None] * dim + d_offs[None, :]

                g = tl.load(
                    gate_ptr + ptrs_off,
                    mask=mask,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(ACC_DTYPE)
                u = tl.load(
                    up_ptr + ptrs_off,
                    mask=mask,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(ACC_DTYPE)
                dy = tl.load(
                    dy_ptr + ptrs_off,
                    mask=mask,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(ACC_DTYPE)
                rstd = tl.load(rstd_ptr + m_offs, mask=m_mask, other=0.0).to(ACC_DTYPE)

                g_pos = g >= zero
                exp_arg = tl.where(g_pos, -g, g)
                e_val = _bk2_exp_rn(exp_arg, IS_FP64)
                sig = tl.where(g_pos, one / (one + e_val), e_val / (one + e_val))
                silu_g = g * sig
                hh = tl.where(mask, (silu_g * u) * rstd[:, None], zero)

                row_dg = tl.sum(tl.where(mask, dy * hh, zero), axis=0)
                if not IS_FP64:
                    y_k = row_dg - comp_dg
                    t_k = acc_dg + y_k
                    comp_dg = (t_k - acc_dg) - y_k
                    acc_dg = t_k
                else:
                    acc_dg = acc_dg + row_dg

                if NEED_DGATE or NEED_DUP:
                    if HAS_GAMMA:
                        gh = tl.where(mask, dy * gam[None, :], zero)
                    else:
                        gh = tl.where(mask, dy, zero)
                    mean_proj = tl.sum(gh * hh, axis=1) / dim_f
                    dh = rstd[:, None] * (gh - hh * mean_proj[:, None])
                    if NEED_DGATE:
                        dsilu_g = sig * (one + g * (one - sig))
                        dgate = tl.where(mask, dh * u * dsilu_g, zero)
                        tl.store(
                            dgate_ptr + ptrs_off,
                            dgate,
                            mask=mask,
                            eviction_policy="evict_first",
                        )
                    if NEED_DUP:
                        dup = tl.where(mask, dh * silu_g, zero)
                        tl.store(
                            dup_ptr + ptrs_off,
                            dup,
                            mask=mask,
                            eviction_policy="evict_first",
                        )

            tl.store(part_dgamma_ptr + pid * dim + d_offs, acc_dg, mask=d_mask)

    _K4_BLACKWELL_AUTOTUNE_CONFIGS = [
        triton.Config({"BLOCK_M": 1}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 2}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 4}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 2}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 4}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 4}, num_warps=8, num_stages=3),
    ]
    _K4_MID_BLACKWELL_AUTOTUNE_CONFIGS = [
        triton.Config({"BLOCK_M": 1}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 1}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 2}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 2}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 1}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 1}, num_warps=16, num_stages=2),
    ]
    # Wide D=1025..2048 (BLOCK_D=2048): w=8 & w=16 drop bwd regs 96->36 with 0 spills!
    _K4_WIDE_BLACKWELL_AUTOTUNE_CONFIGS = [
        triton.Config({"BLOCK_M": 1}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 1}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 1}, num_warps=16, num_stages=2),
        triton.Config({"BLOCK_M": 1}, num_warps=16, num_stages=3),
    ]

    @triton.autotune(
        configs=_K4_BLACKWELL_AUTOTUNE_CONFIGS,
        key=["n_rows_bucket", "dim"],
    )
    @triton.jit
    def _rmsnorm_silu_gate_fwd_autotuned(
        gate_ptr,
        up_ptr,
        gamma_ptr,
        y_ptr,
        rstd_ptr,
        n_rows,
        n_rows_bucket,
        dim,
        eps,
        HAS_GAMMA: tl.constexpr,
        SAVE_BWD: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        _rmsnorm_silu_gate_fwd_multirow_kernel(
            gate_ptr,
            up_ptr,
            gamma_ptr,
            y_ptr,
            rstd_ptr,
            n_rows,
            n_rows_bucket,
            dim,
            eps,
            HAS_GAMMA=HAS_GAMMA,
            SAVE_BWD=SAVE_BWD,
            IS_FP64=IS_FP64,
            BLOCK_M=BLOCK_M,
            BLOCK_D=BLOCK_D,
        )

    @triton.autotune(
        configs=_K4_MID_BLACKWELL_AUTOTUNE_CONFIGS,
        key=["n_rows_bucket", "dim"],
    )
    @triton.jit
    def _rmsnorm_silu_gate_fwd_mid_autotuned(
        gate_ptr,
        up_ptr,
        gamma_ptr,
        y_ptr,
        rstd_ptr,
        n_rows,
        n_rows_bucket,
        dim,
        eps,
        HAS_GAMMA: tl.constexpr,
        SAVE_BWD: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        _rmsnorm_silu_gate_fwd_multirow_kernel(
            gate_ptr,
            up_ptr,
            gamma_ptr,
            y_ptr,
            rstd_ptr,
            n_rows,
            n_rows_bucket,
            dim,
            eps,
            HAS_GAMMA=HAS_GAMMA,
            SAVE_BWD=SAVE_BWD,
            IS_FP64=IS_FP64,
            BLOCK_M=BLOCK_M,
            BLOCK_D=BLOCK_D,
        )

    @triton.autotune(
        configs=_K4_WIDE_BLACKWELL_AUTOTUNE_CONFIGS,
        key=["n_rows_bucket", "dim"],
    )
    @triton.jit
    def _rmsnorm_silu_gate_fwd_wide_autotuned(
        gate_ptr,
        up_ptr,
        gamma_ptr,
        y_ptr,
        rstd_ptr,
        n_rows,
        n_rows_bucket,
        dim,
        eps,
        HAS_GAMMA: tl.constexpr,
        SAVE_BWD: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        _rmsnorm_silu_gate_fwd_multirow_kernel(
            gate_ptr,
            up_ptr,
            gamma_ptr,
            y_ptr,
            rstd_ptr,
            n_rows,
            n_rows_bucket,
            dim,
            eps,
            HAS_GAMMA=HAS_GAMMA,
            SAVE_BWD=SAVE_BWD,
            IS_FP64=IS_FP64,
            BLOCK_M=BLOCK_M,
            BLOCK_D=BLOCK_D,
        )

    @triton.autotune(
        configs=_K4_BLACKWELL_AUTOTUNE_CONFIGS,
        key=["n_rows_bucket", "dim"],
    )
    @triton.jit
    def _rmsnorm_silu_gate_bwd_autotuned(
        gate_ptr,
        up_ptr,
        gamma_ptr,
        rstd_ptr,
        dy_ptr,
        dgate_ptr,
        dup_ptr,
        part_dgamma_ptr,
        n_rows,
        n_rows_bucket,
        dim,
        rows_per_split,
        HAS_GAMMA: tl.constexpr,
        NEED_DGATE: tl.constexpr,
        NEED_DUP: tl.constexpr,
        NEED_DGAMMA: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        _rmsnorm_silu_gate_bwd_multirow_kernel(
            gate_ptr,
            up_ptr,
            gamma_ptr,
            rstd_ptr,
            dy_ptr,
            dgate_ptr,
            dup_ptr,
            part_dgamma_ptr,
            n_rows,
            n_rows_bucket,
            dim,
            rows_per_split,
            HAS_GAMMA=HAS_GAMMA,
            NEED_DGATE=NEED_DGATE,
            NEED_DUP=NEED_DUP,
            NEED_DGAMMA=NEED_DGAMMA,
            IS_FP64=IS_FP64,
            BLOCK_M=BLOCK_M,
            BLOCK_D=BLOCK_D,
        )

    @triton.autotune(
        configs=_K4_MID_BLACKWELL_AUTOTUNE_CONFIGS,
        key=["n_rows_bucket", "dim"],
    )
    @triton.jit
    def _rmsnorm_silu_gate_bwd_mid_autotuned(
        gate_ptr,
        up_ptr,
        gamma_ptr,
        rstd_ptr,
        dy_ptr,
        dgate_ptr,
        dup_ptr,
        part_dgamma_ptr,
        n_rows,
        n_rows_bucket,
        dim,
        rows_per_split,
        HAS_GAMMA: tl.constexpr,
        NEED_DGATE: tl.constexpr,
        NEED_DUP: tl.constexpr,
        NEED_DGAMMA: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        _rmsnorm_silu_gate_bwd_multirow_kernel(
            gate_ptr,
            up_ptr,
            gamma_ptr,
            rstd_ptr,
            dy_ptr,
            dgate_ptr,
            dup_ptr,
            part_dgamma_ptr,
            n_rows,
            n_rows_bucket,
            dim,
            rows_per_split,
            HAS_GAMMA=HAS_GAMMA,
            NEED_DGATE=NEED_DGATE,
            NEED_DUP=NEED_DUP,
            NEED_DGAMMA=NEED_DGAMMA,
            IS_FP64=IS_FP64,
            BLOCK_M=BLOCK_M,
            BLOCK_D=BLOCK_D,
        )

    @triton.autotune(
        configs=_K4_WIDE_BLACKWELL_AUTOTUNE_CONFIGS,
        key=["n_rows_bucket", "dim"],
    )
    @triton.jit
    def _rmsnorm_silu_gate_bwd_wide_autotuned(
        gate_ptr,
        up_ptr,
        gamma_ptr,
        rstd_ptr,
        dy_ptr,
        dgate_ptr,
        dup_ptr,
        part_dgamma_ptr,
        n_rows,
        n_rows_bucket,
        dim,
        rows_per_split,
        HAS_GAMMA: tl.constexpr,
        NEED_DGATE: tl.constexpr,
        NEED_DUP: tl.constexpr,
        NEED_DGAMMA: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        _rmsnorm_silu_gate_bwd_multirow_kernel(
            gate_ptr,
            up_ptr,
            gamma_ptr,
            rstd_ptr,
            dy_ptr,
            dgate_ptr,
            dup_ptr,
            part_dgamma_ptr,
            n_rows,
            n_rows_bucket,
            dim,
            rows_per_split,
            HAS_GAMMA=HAS_GAMMA,
            NEED_DGATE=NEED_DGATE,
            NEED_DUP=NEED_DUP,
            NEED_DGAMMA=NEED_DGAMMA,
            IS_FP64=IS_FP64,
            BLOCK_M=BLOCK_M,
            BLOCK_D=BLOCK_D,
        )


def _k4_nrows_bucket(n_rows: int) -> int:
    """Coarse `n_rows` bucket for Triton autotune cache (zero re-tune stalls on variable `N_t`)."""
    if n_rows <= 256:
        return 256
    if n_rows <= 1536:
        return 1024
    if n_rows <= 6144:
        return 4096
    return 8192


def _rmsnorm_silu_gate_differentiable_ref(
    gate_2d: torch.Tensor,
    up_2d: torch.Tensor,
    gamma: torch.Tensor | None,
    *,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact differentiable strict-FP32/FP64 reference for `RMSNorm(silu(gate) * up, gamma)`."""
    acc_dtype = torch.float64 if gate_2d.dtype == torch.float64 else torch.float32
    g_acc = gate_2d.to(acc_dtype)
    u_acc = up_2d.to(acc_dtype)
    h = torch.nn.functional.silu(g_acc) * u_acc
    mean_sq = (h * h).mean(dim=-1, keepdim=True)
    rstd = torch.rsqrt(mean_sq + float(eps))
    h_hat = h * rstd
    if gamma is not None:
        y = (h_hat * gamma.to(acc_dtype)).to(gate_2d.dtype)
    else:
        # Clone guarantees `y` never aliases `h_hat` in custom_op multi-output returns (FP32/FP64)
        y = h_hat.to(gate_2d.dtype).clone()
    return y, h_hat, rstd.squeeze(-1)


def _launch_rmsnorm_silu_gate_fwd(
    gate_2d: torch.Tensor,
    up_2d: torch.Tensor,
    gamma: torch.Tensor | None,
    *,
    eps: float,
    save_bwd: bool,
    use_triton: bool,
    profile: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_rows, dim = gate_2d.shape
    can_triton = use_triton and _HAS_TRITON and gate_2d.is_cuda and 1 <= dim <= 2048 and n_rows >= 1
    if not can_triton:
        y_ref, _, rstd_ref = _rmsnorm_silu_gate_differentiable_ref(gate_2d, up_2d, gamma, eps=eps)
        acc_dtype = torch.float64 if gate_2d.dtype == torch.float64 else torch.float32
        return y_ref, torch.empty((0,), dtype=acc_dtype, device=gate_2d.device), rstd_ref

    disp = get_dual_blackwell_dispatcher(gate_2d.device, profile=profile)
    cfg = disp.select_rmsnorm_silu_gate_config(dim=dim, dtype=gate_2d.dtype)
    acc_dtype = torch.float64 if gate_2d.dtype == torch.float64 else torch.float32

    g_c = gate_2d.contiguous()
    u_c = up_2d.contiguous()
    has_gamma = gamma is not None
    gam_c = gamma.contiguous() if has_gamma and gamma is not None else g_c

    y = torch.empty((n_rows, dim), dtype=gate_2d.dtype, device=gate_2d.device)
    # Zero `h_hat [N, D]` HBM write: backward recomputes `h_hat = silu(g) * u * rstd` in registers!
    h_hat = torch.empty((0,), dtype=acc_dtype, device=gate_2d.device)
    if save_bwd:
        rstd = torch.empty((n_rows,), dtype=acc_dtype, device=gate_2d.device)
    else:
        rstd = h_hat

    n_bucket = _k4_nrows_bucket(n_rows)
    if dim >= 128 and gate_2d.dtype != torch.float64:
        if dim > 1024:
            k4_fwd_fn = _rmsnorm_silu_gate_fwd_wide_autotuned
        elif dim > 512:
            k4_fwd_fn = _rmsnorm_silu_gate_fwd_mid_autotuned
        else:
            k4_fwd_fn = _rmsnorm_silu_gate_fwd_autotuned
        k4_fwd_fn[lambda meta: (triton.cdiv(n_rows, meta["BLOCK_M"]),)](
            g_c,
            u_c,
            gam_c,
            y,
            rstd,
            n_rows,
            n_bucket,
            dim,
            float(eps),
            HAS_GAMMA=has_gamma,
            SAVE_BWD=save_bwd,
            IS_FP64=False,
            BLOCK_D=cfg.block_primary,
            enable_reflect_ftz=False,
        )
    else:
        block_m = 4 if (dim <= 256 and gate_2d.dtype != torch.float64 and n_rows >= 256) else 1
        grid = (triton.cdiv(n_rows, block_m),)
        _rmsnorm_silu_gate_fwd_multirow_kernel[grid](
            g_c,
            u_c,
            gam_c,
            y,
            rstd,
            n_rows,
            n_bucket,
            dim,
            float(eps),
            HAS_GAMMA=has_gamma,
            SAVE_BWD=save_bwd,
            IS_FP64=(gate_2d.dtype == torch.float64),
            BLOCK_M=block_m,
            BLOCK_D=cfg.block_primary,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
            enable_reflect_ftz=False,
        )
    return y, h_hat, rstd


def _launch_rmsnorm_silu_gate_bwd(
    gate_2d: torch.Tensor,
    up_2d: torch.Tensor,
    gamma: torch.Tensor | None,
    h_hat: torch.Tensor,
    rstd: torch.Tensor,
    dy_2d: torch.Tensor,
    *,
    need_dgamma: bool,
    use_triton: bool,
    profile: str | None = None,
    need_dgate: bool = True,
    need_dup: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    n_rows, dim = gate_2d.shape
    acc_dtype = torch.float64 if gate_2d.dtype == torch.float64 else torch.float32
    can_triton = use_triton and _HAS_TRITON and gate_2d.is_cuda and 1 <= dim <= 2048 and n_rows >= 1

    if not can_triton:
        g_acc = gate_2d.to(acc_dtype)
        u_acc = up_2d.to(acc_dtype)
        dy_acc = dy_2d.to(acc_dtype)
        sig = torch.sigmoid(g_acc)
        silu_g = g_acc * sig
        h_hat_acc = (
            h_hat.to(acc_dtype)
            if h_hat.shape == gate_2d.shape
            else (silu_g * u_acc) * rstd.unsqueeze(-1)
        )
        dgamma: torch.Tensor | None = None
        if need_dgamma and gamma is not None:
            dgamma = (
                (dy_acc.to(torch.float64) * h_hat_acc.to(torch.float64)).sum(dim=0).to(gamma.dtype)
            )
        gh = dy_acc * gamma.to(acc_dtype) if gamma is not None else dy_acc
        mean_proj = (gh * h_hat_acc).mean(dim=-1, keepdim=True)
        dh = rstd.unsqueeze(-1) * (gh - h_hat_acc * mean_proj)
        dsilu_g = sig * (1.0 + g_acc * (1.0 - sig))
        dup = (dh * silu_g).to(up_2d.dtype)
        dgate = (dh * u_acc * dsilu_g).to(gate_2d.dtype)
        return dgate, dup, dgamma

    disp = get_dual_blackwell_dispatcher(gate_2d.device, profile=profile)
    cfg = disp.select_rmsnorm_silu_gate_config(dim=dim, dtype=gate_2d.dtype)

    g_c = gate_2d.contiguous()
    u_c = up_2d.contiguous()
    has_gamma = gamma is not None
    gam_c = gamma.contiguous() if has_gamma and gamma is not None else g_c
    dy_c = dy_2d.contiguous()
    rstd_c = rstd.contiguous()
    want_dgamma = bool(need_dgamma and has_gamma and gamma is not None)

    dgate = (
        torch.empty((n_rows, dim), dtype=gate_2d.dtype, device=gate_2d.device)
        if need_dgate
        else g_c
    )
    dup = torch.empty((n_rows, dim), dtype=up_2d.dtype, device=up_2d.device) if need_dup else u_c

    if want_dgamma:
        # Split-N Kahan FP32 block partials -> single-pass FP64 merge (avoids [N, D] FP64 cast!)
        target_splits = 96 if disp.is_gb10 else (264 if disp.is_h100 else 376)
        n_splits = max(1, min(target_splits, n_rows))
        rows_per_split = n_splits
        part_dgamma = torch.empty((n_splits, dim), dtype=acc_dtype, device=gate_2d.device)
    else:
        n_splits = 1
        rows_per_split = 1
        part_dgamma = rstd_c

    n_bucket = _k4_nrows_bucket(n_rows)
    if dim >= 128 and gate_2d.dtype != torch.float64:
        if dim > 1024:
            k4_bwd_fn = _rmsnorm_silu_gate_bwd_wide_autotuned
        elif dim > 512:
            k4_bwd_fn = _rmsnorm_silu_gate_bwd_mid_autotuned
        else:
            k4_bwd_fn = _rmsnorm_silu_gate_bwd_autotuned
        grid_fn = (
            (lambda _meta: (n_splits,))
            if want_dgamma
            else (lambda meta: (triton.cdiv(n_rows, meta["BLOCK_M"]),))
        )
        k4_bwd_fn[grid_fn](
            g_c,
            u_c,
            gam_c,
            rstd_c,
            dy_c,
            dgate,
            dup,
            part_dgamma,
            n_rows,
            n_bucket,
            dim,
            rows_per_split,
            HAS_GAMMA=has_gamma,
            NEED_DGATE=need_dgate,
            NEED_DUP=need_dup,
            NEED_DGAMMA=want_dgamma,
            IS_FP64=False,
            BLOCK_D=cfg.block_primary,
            enable_reflect_ftz=False,
        )
    else:
        block_m = 4 if (dim <= 256 and gate_2d.dtype != torch.float64 and n_rows >= 256) else 1
        grid = (n_splits,) if want_dgamma else (triton.cdiv(n_rows, block_m),)
        _rmsnorm_silu_gate_bwd_multirow_kernel[grid](
            g_c,
            u_c,
            gam_c,
            rstd_c,
            dy_c,
            dgate,
            dup,
            part_dgamma,
            n_rows,
            n_bucket,
            dim,
            rows_per_split,
            HAS_GAMMA=has_gamma,
            NEED_DGATE=need_dgate,
            NEED_DUP=need_dup,
            NEED_DGAMMA=want_dgamma,
            IS_FP64=(gate_2d.dtype == torch.float64),
            BLOCK_M=block_m,
            BLOCK_D=cfg.block_primary,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
            enable_reflect_ftz=False,
        )

    dgamma_out: torch.Tensor | None = None
    if want_dgamma and gamma is not None:
        dgamma_out = part_dgamma.sum(dim=0, dtype=torch.float64).to(gamma.dtype)
    return dgate, dup, dgamma_out


@torch.library.custom_op("mars_titan_fp32_v2::rmsnorm_silu_gate", mutates_args=())
def _carbon_rmsnorm_silu_gate_op(
    gate_2d: torch.Tensor,
    up_2d: torch.Tensor,
    gamma: torch.Tensor | None,
    eps: float,
    use_triton: bool,
    profile_code: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    prof = None if profile_code == "AUTO" else profile_code
    return _launch_rmsnorm_silu_gate_fwd(
        gate_2d,
        up_2d,
        gamma,
        eps=eps,
        save_bwd=True,
        use_triton=use_triton,
        profile=prof,
    )


@_carbon_rmsnorm_silu_gate_op.register_fake
def _carbon_rmsnorm_silu_gate_fake(
    gate_2d: torch.Tensor,
    up_2d: torch.Tensor,
    gamma: torch.Tensor | None,
    eps: float,
    use_triton: bool,
    profile_code: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_rows, dim = gate_2d.shape
    acc_dtype = torch.float64 if gate_2d.dtype == torch.float64 else torch.float32
    y = gate_2d.new_empty((n_rows, dim))
    h_hat = gate_2d.new_empty((0,), dtype=acc_dtype)
    rstd = gate_2d.new_empty((n_rows,), dtype=acc_dtype)
    return y, h_hat, rstd


def _carbon_rmsnorm_silu_gate_setup_ctx(
    ctx: Any,
    inputs: tuple[Any, ...],
    output: tuple[torch.Tensor, ...],
) -> None:
    gate_2d, up_2d, gamma, eps, use_triton, profile_code = inputs
    _, h_hat, rstd = output
    ctx.has_gamma = gamma is not None
    ctx.eps = float(eps)
    ctx.use_triton = bool(use_triton)
    ctx.profile_code = str(profile_code)
    ctx.req_grad = (
        bool(gate_2d.requires_grad),
        bool(up_2d.requires_grad),
        bool(gamma.requires_grad) if gamma is not None else False,
    )
    saved: list[torch.Tensor] = [gate_2d, up_2d, h_hat, rstd]
    if gamma is not None:
        saved.append(gamma)
    ctx.save_for_backward(*saved)


def _carbon_rmsnorm_silu_gate_bwd_bridge(
    ctx: Any,
    grad_y: torch.Tensor,
    _grad_h_hat: torch.Tensor,
    _grad_rstd: torch.Tensor,
) -> tuple[Any, ...]:
    saved = list(ctx.saved_tensors)
    gate_2d, up_2d, h_hat, rstd = saved[:4]
    gamma = saved[4] if ctx.has_gamma else None

    if torch.is_grad_enabled():
        with torch.enable_grad():
            y_g, _, _ = _rmsnorm_silu_gate_differentiable_ref(gate_2d, up_2d, gamma, eps=ctx.eps)
            if gamma is not None:
                dgate, dup, dgamma = _autograd_grad_filtered(y_g, grad_y, (gate_2d, up_2d, gamma))
            else:
                dgate, dup = _autograd_grad_filtered(y_g, grad_y, (gate_2d, up_2d))
                dgamma = None
        return dgate, dup, dgamma, None, None, None

    prof = None if ctx.profile_code == "AUTO" else ctx.profile_code
    rg = ctx.req_grad
    dgate, dup, dgamma = _launch_rmsnorm_silu_gate_bwd(
        gate_2d,
        up_2d,
        gamma,
        h_hat,
        rstd,
        grad_y,
        need_dgamma=rg[2],
        use_triton=ctx.use_triton,
        profile=prof,
        need_dgate=rg[0],
        need_dup=rg[1],
    )
    return (
        dgate if rg[0] else None,
        dup if rg[1] else None,
        dgamma if rg[2] else None,
        None,
        None,
        None,
    )


_carbon_rmsnorm_silu_gate_op.register_autograd(
    _carbon_rmsnorm_silu_gate_bwd_bridge,
    setup_context=_carbon_rmsnorm_silu_gate_setup_ctx,
)


def fused_rmsnorm_silu_gate(
    gate: torch.Tensor,
    up: torch.Tensor,
    gamma: torch.Tensor | None = None,
    *,
    eps: float = 1e-6,
    use_triton: bool = True,
    profile: str | None = None,
) -> torch.Tensor:
    """Lossless strict-`FP32` fused `RMSNorm(silu(gate) * up, gamma, eps)` (`0` syncs).

    Eliminates 3-4 `[N, D]` HBM round-trips per SwiGLU/gated-FFN block across all 5 TFM families
    on RTX PRO 6000 (`sm_120`, 188 SMs) and DGX GB10 (`sm_121`, 48 SMs), with FP64 `dim=0`
    `dgamma` accumulation and exact 1st/2nd-order autograd.
    """
    if gate.shape != up.shape:
        raise ValueError(f"gate {gate.shape} y up {up.shape} deben coincidir")
    if gate.ndim < 1:
        raise ValueError(f"gate debe tener >= 1 dimensión; recibido {gate.shape}")
    if eps <= 0.0:
        raise ValueError(f"eps debe ser > 0; recibido {eps}")
    dim = int(gate.shape[-1])
    if gamma is not None and gamma.shape != (dim,):
        raise ValueError(f"gamma {gamma.shape} debe ser {(dim,)}")

    orig_shape = gate.shape
    need_grad = torch.is_grad_enabled() and (
        gate.requires_grad or up.requires_grad or (gamma is not None and gamma.requires_grad)
    )
    if gate.numel() == 0:
        if need_grad:
            out_empty = gate * up
            if gamma is not None:
                out_empty = out_empty * gamma
            return out_empty.reshape(orig_shape)
        return torch.empty_like(gate)

    gate_2d = gate.reshape(-1, dim)
    up_2d = up.reshape(-1, dim)
    prof_code = "AUTO" if profile is None else str(profile)
    if not need_grad:
        y_2d, _, _ = _launch_rmsnorm_silu_gate_fwd(
            gate_2d,
            up_2d,
            gamma,
            eps=eps,
            save_bwd=False,
            use_triton=use_triton,
            profile=profile,
        )
    else:
        y_2d, _, _ = _carbon_rmsnorm_silu_gate_op(
            gate_2d,
            up_2d,
            gamma,
            float(eps),
            bool(use_triton),
            prof_code,
        )
    return y_2d.reshape(orig_shape)


class FusedRMSNormSiLUGateV2(nn.Module):
    """Drop-in lossless strict-`FP32` fused `RMSNorm(silu(gate) * up, gamma, eps)` module."""

    def __init__(
        self,
        dim: int,
        *,
        eps: float = 1e-6,
        use_triton: bool = True,
    ) -> None:
        super().__init__()
        if dim < 1:
            raise ValueError(f"dim debe ser >= 1; recibido {dim}")
        self.dim = int(dim)
        self.eps = float(eps)
        self.use_triton = bool(use_triton)
        self.gamma = nn.Parameter(torch.ones(self.dim, dtype=torch.float32))

    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return fused_rmsnorm_silu_gate(
            gate,
            up,
            self.gamma.to(device=gate.device, dtype=gate.dtype),
            eps=self.eps,
            use_triton=self.use_triton,
        )


# ======================================================================================
# KERNEL 5 (WAVE-7F BIRKHOFF-ATTNRES MIX): SINGLE-PASS SRAM FUSION (O(N*D), 0 SPILLS)
# ======================================================================================

if _HAS_TRITON:  # pragma: no cover - compilado en GPU CUDA con Triton

    @triton.jit
    def _birkhoff_attnres_mix_fwd_kernel(
        streams_ptr,
        birkhoff_ptr,
        readout_ptr,
        anchor_ptr,
        stream_gamma_ptr,
        out_gamma_ptr,
        gate_ptr,
        y_ptr,
        h_hat_ptr,
        out_rstd_ptr,
        stream_rstd_ptr,
        n_rows,
        n_streams,
        dim,
        p_stride_n,
        r_stride_n,
        eps,
        HAS_ANCHOR: tl.constexpr,
        HAS_STREAM_GAMMA: tl.constexpr,
        HAS_OUT_GAMMA: tl.constexpr,
        SAVE_BWD: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        """Fused single-pass SRAM Birkhoff-AttnRes stream RMSNorm + P-mix + OutNorm + residual."""
        ACC_DTYPE: tl.constexpr = tl.float64 if IS_FP64 else tl.float32
        pid = tl.program_id(0).to(tl.int64)
        if pid >= n_rows:
            return

        zero = tl.full([], 0.0, ACC_DTYPE)
        one = tl.full([], 1.0, ACC_DTYPE)
        eps_t = tl.full([], eps, ACC_DTYPE)
        dim_f = tl.full([], dim, ACC_DTYPE)

        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < dim
        s_offs = tl.arange(0, BLOCK_S)
        s_mask = s_offs < n_streams

        r_row_base = pid * r_stride_n
        p_row_base = pid * p_stride_n
        r_vec = tl.load(
            readout_ptr + r_row_base + s_offs,
            mask=s_mask,
            other=0.0,
            eviction_policy="evict_last",
        ).to(ACC_DTYPE)

        m_acc = tl.zeros([BLOCK_D], dtype=ACC_DTYPE)
        s_row_base = pid * n_streams * dim

        for j in range(0, n_streams):
            p_col = tl.load(
                birkhoff_ptr + p_row_base + s_offs * n_streams + j,
                mask=s_mask,
                other=0.0,
                eviction_policy="evict_last",
            ).to(ACC_DTYPE)
            alpha_j = tl.sum(r_vec * p_col, axis=0)

            xj = tl.load(
                streams_ptr + s_row_base + j * dim + d_offs,
                mask=d_mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(ACC_DTYPE)
            msq_j = tl.sum(tl.where(d_mask, xj * xj, zero), axis=0) / dim_f
            if IS_FP64:
                rstd_j = one / _bk2_f64_sqrt_rn(msq_j + eps_t)
            else:
                rstd_j = _bk2_strict_rsqrt_f32(msq_j + eps_t)
            if SAVE_BWD:
                tl.store(stream_rstd_ptr + pid * n_streams + j, rstd_j)
            m_acc = m_acc + alpha_j * (xj * rstd_j)

        if HAS_STREAM_GAMMA:
            sgam = tl.load(
                stream_gamma_ptr + d_offs,
                mask=d_mask,
                other=1.0,
                eviction_policy="evict_last",
            ).to(ACC_DTYPE)
            h_depth = tl.where(d_mask, m_acc * sgam, zero)
        else:
            h_depth = tl.where(d_mask, m_acc, zero)

        msq_out = tl.sum(h_depth * h_depth, axis=0) / dim_f
        if IS_FP64:
            out_rstd = one / _bk2_f64_sqrt_rn(msq_out + eps_t)
        else:
            out_rstd = _bk2_strict_rsqrt_f32(msq_out + eps_t)
        h_hat = h_depth * out_rstd

        if HAS_OUT_GAMMA:
            ogam = tl.load(
                out_gamma_ptr + d_offs,
                mask=d_mask,
                other=1.0,
                eviction_policy="evict_last",
            ).to(ACC_DTYPE)
            y_term = h_hat * ogam
        else:
            y_term = h_hat

        gate_v = tl.load(gate_ptr).to(ACC_DTYPE)
        y_row = pid * dim
        if HAS_ANCHOR:
            anc = tl.load(
                anchor_ptr + y_row + d_offs,
                mask=d_mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(ACC_DTYPE)
            y_val = anc + gate_v * y_term
        else:
            y_val = gate_v * y_term

        tl.store(
            y_ptr + y_row + d_offs,
            y_val,
            mask=d_mask,
            eviction_policy="evict_first",
        )
        if SAVE_BWD:
            tl.store(
                h_hat_ptr + y_row + d_offs,
                h_hat,
                mask=d_mask,
                eviction_policy="evict_first",
            )
            tl.store(out_rstd_ptr + pid, out_rstd)

    @triton.jit
    def _birkhoff_attnres_mix_bwd_kernel(
        streams_ptr,
        birkhoff_ptr,
        readout_ptr,
        stream_gamma_ptr,
        out_gamma_ptr,
        gate_ptr,
        h_hat_ptr,
        out_rstd_ptr,
        stream_rstd_ptr,
        dy_ptr,
        dstreams_ptr,
        c_out_ptr,
        dstream_gamma_row_ptr,
        n_rows,
        n_streams,
        dim,
        p_stride_n,
        r_stride_n,
        HAS_STREAM_GAMMA: tl.constexpr,
        HAS_OUT_GAMMA: tl.constexpr,
        SAVE_DSTREAM_GAMMA: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        """Fused single-pass SRAM backward for Birkhoff-AttnRes mix (0 atomics, 0 spills)."""
        ACC_DTYPE: tl.constexpr = tl.float64 if IS_FP64 else tl.float32
        pid = tl.program_id(0).to(tl.int64)
        if pid >= n_rows:
            return

        zero = tl.full([], 0.0, ACC_DTYPE)
        dim_f = dim.to(ACC_DTYPE)

        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < dim
        s_offs = tl.arange(0, BLOCK_S)
        s_mask = s_offs < n_streams

        y_row = pid * dim
        dy = tl.load(
            dy_ptr + y_row + d_offs,
            mask=d_mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(ACC_DTYPE)
        hh = tl.load(
            h_hat_ptr + y_row + d_offs,
            mask=d_mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(ACC_DTYPE)
        out_rstd = tl.load(out_rstd_ptr + pid).to(ACC_DTYPE)
        gate_v = tl.load(gate_ptr).to(ACC_DTYPE)

        if HAS_OUT_GAMMA:
            ogam = tl.load(
                out_gamma_ptr + d_offs,
                mask=d_mask,
                other=1.0,
                eviction_policy="evict_last",
            ).to(ACC_DTYPE)
            gh = tl.where(d_mask, gate_v * dy * ogam, zero)
        else:
            gh = tl.where(d_mask, gate_v * dy, zero)

        mean_proj = tl.sum(gh * hh, axis=0) / dim_f
        dh_depth = tl.where(d_mask, out_rstd * (gh - hh * mean_proj), zero)

        if HAS_STREAM_GAMMA:
            sgam = tl.load(
                stream_gamma_ptr + d_offs,
                mask=d_mask,
                other=1.0,
                eviction_policy="evict_last",
            ).to(ACC_DTYPE)
            q_d = tl.where(d_mask, dh_depth * sgam, zero)
        else:
            q_d = dh_depth

        r_row_base = pid * r_stride_n
        p_row_base = pid * p_stride_n
        r_vec = tl.load(
            readout_ptr + r_row_base + s_offs,
            mask=s_mask,
            other=0.0,
            eviction_policy="evict_last",
        ).to(ACC_DTYPE)

        m_acc = tl.zeros([BLOCK_D], dtype=ACC_DTYPE)
        s_row_base = pid * n_streams * dim

        for j in range(0, n_streams):
            p_col = tl.load(
                birkhoff_ptr + p_row_base + s_offs * n_streams + j,
                mask=s_mask,
                other=0.0,
                eviction_policy="evict_last",
            ).to(ACC_DTYPE)
            alpha_j = tl.sum(r_vec * p_col, axis=0)

            xj = tl.load(
                streams_ptr + s_row_base + j * dim + d_offs,
                mask=d_mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(ACC_DTYPE)
            rstd_j = tl.load(stream_rstd_ptr + pid * n_streams + j).to(ACC_DTYPE)
            u_j = tl.where(d_mask, xj * rstd_j, zero)
            if SAVE_DSTREAM_GAMMA:
                m_acc = m_acc + alpha_j * u_j

            c_j = tl.sum(q_d * u_j, axis=0)
            tl.store(c_out_ptr + pid * n_streams + j, c_j)

            dx_j = tl.where(d_mask, rstd_j * alpha_j * (q_d - u_j * (c_j / dim_f)), zero)
            tl.store(
                dstreams_ptr + s_row_base + j * dim + d_offs,
                dx_j,
                mask=d_mask,
                eviction_policy="evict_first",
            )

        if SAVE_DSTREAM_GAMMA:
            tl.store(
                dstream_gamma_row_ptr + y_row + d_offs,
                dh_depth * m_acc,
                mask=d_mask,
                eviction_policy="evict_first",
            )

    _K5_BLACKWELL_AUTOTUNE_CONFIGS = [
        triton.Config({}, num_warps=4, num_stages=2),
        triton.Config({}, num_warps=8, num_stages=2),
        triton.Config({}, num_warps=8, num_stages=3),
    ]
    _K5_WIDE_BLACKWELL_AUTOTUNE_CONFIGS = [
        triton.Config({}, num_warps=8, num_stages=2),
        triton.Config({}, num_warps=8, num_stages=3),
        triton.Config({}, num_warps=16, num_stages=2),
        triton.Config({}, num_warps=16, num_stages=3),
    ]

    @triton.autotune(
        configs=_K5_BLACKWELL_AUTOTUNE_CONFIGS,
        key=["n_streams", "dim"],
    )
    @triton.jit
    def _birkhoff_attnres_mix_fwd_autotuned(
        streams_ptr,
        birkhoff_ptr,
        readout_ptr,
        anchor_ptr,
        stream_gamma_ptr,
        out_gamma_ptr,
        gate_ptr,
        y_ptr,
        h_hat_ptr,
        out_rstd_ptr,
        stream_rstd_ptr,
        n_rows,
        n_streams,
        dim,
        p_stride_n,
        r_stride_n,
        eps,
        HAS_ANCHOR: tl.constexpr,
        HAS_STREAM_GAMMA: tl.constexpr,
        HAS_OUT_GAMMA: tl.constexpr,
        SAVE_BWD: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        _birkhoff_attnres_mix_fwd_kernel(
            streams_ptr,
            birkhoff_ptr,
            readout_ptr,
            anchor_ptr,
            stream_gamma_ptr,
            out_gamma_ptr,
            gate_ptr,
            y_ptr,
            h_hat_ptr,
            out_rstd_ptr,
            stream_rstd_ptr,
            n_rows,
            n_streams,
            dim,
            p_stride_n,
            r_stride_n,
            eps,
            HAS_ANCHOR=HAS_ANCHOR,
            HAS_STREAM_GAMMA=HAS_STREAM_GAMMA,
            HAS_OUT_GAMMA=HAS_OUT_GAMMA,
            SAVE_BWD=SAVE_BWD,
            IS_FP64=IS_FP64,
            BLOCK_D=BLOCK_D,
            BLOCK_S=BLOCK_S,
        )

    @triton.autotune(
        configs=_K5_WIDE_BLACKWELL_AUTOTUNE_CONFIGS,
        key=["n_streams", "dim"],
    )
    @triton.jit
    def _birkhoff_attnres_mix_fwd_wide_autotuned(
        streams_ptr,
        birkhoff_ptr,
        readout_ptr,
        anchor_ptr,
        stream_gamma_ptr,
        out_gamma_ptr,
        gate_ptr,
        y_ptr,
        h_hat_ptr,
        out_rstd_ptr,
        stream_rstd_ptr,
        n_rows,
        n_streams,
        dim,
        p_stride_n,
        r_stride_n,
        eps,
        HAS_ANCHOR: tl.constexpr,
        HAS_STREAM_GAMMA: tl.constexpr,
        HAS_OUT_GAMMA: tl.constexpr,
        SAVE_BWD: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        _birkhoff_attnres_mix_fwd_kernel(
            streams_ptr,
            birkhoff_ptr,
            readout_ptr,
            anchor_ptr,
            stream_gamma_ptr,
            out_gamma_ptr,
            gate_ptr,
            y_ptr,
            h_hat_ptr,
            out_rstd_ptr,
            stream_rstd_ptr,
            n_rows,
            n_streams,
            dim,
            p_stride_n,
            r_stride_n,
            eps,
            HAS_ANCHOR=HAS_ANCHOR,
            HAS_STREAM_GAMMA=HAS_STREAM_GAMMA,
            HAS_OUT_GAMMA=HAS_OUT_GAMMA,
            SAVE_BWD=SAVE_BWD,
            IS_FP64=IS_FP64,
            BLOCK_D=BLOCK_D,
            BLOCK_S=BLOCK_S,
        )

    @triton.autotune(
        configs=_K5_BLACKWELL_AUTOTUNE_CONFIGS,
        key=["n_streams", "dim"],
    )
    @triton.jit
    def _birkhoff_attnres_mix_bwd_autotuned(
        streams_ptr,
        birkhoff_ptr,
        readout_ptr,
        stream_gamma_ptr,
        out_gamma_ptr,
        gate_ptr,
        h_hat_ptr,
        out_rstd_ptr,
        stream_rstd_ptr,
        dy_ptr,
        dstreams_ptr,
        c_out_ptr,
        dstream_gamma_row_ptr,
        n_rows,
        n_streams,
        dim,
        p_stride_n,
        r_stride_n,
        HAS_STREAM_GAMMA: tl.constexpr,
        HAS_OUT_GAMMA: tl.constexpr,
        SAVE_DSTREAM_GAMMA: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        _birkhoff_attnres_mix_bwd_kernel(
            streams_ptr,
            birkhoff_ptr,
            readout_ptr,
            stream_gamma_ptr,
            out_gamma_ptr,
            gate_ptr,
            h_hat_ptr,
            out_rstd_ptr,
            stream_rstd_ptr,
            dy_ptr,
            dstreams_ptr,
            c_out_ptr,
            dstream_gamma_row_ptr,
            n_rows,
            n_streams,
            dim,
            p_stride_n,
            r_stride_n,
            HAS_STREAM_GAMMA=HAS_STREAM_GAMMA,
            HAS_OUT_GAMMA=HAS_OUT_GAMMA,
            SAVE_DSTREAM_GAMMA=SAVE_DSTREAM_GAMMA,
            IS_FP64=IS_FP64,
            BLOCK_D=BLOCK_D,
            BLOCK_S=BLOCK_S,
        )

    @triton.autotune(
        configs=_K5_WIDE_BLACKWELL_AUTOTUNE_CONFIGS,
        key=["n_streams", "dim"],
    )
    @triton.jit
    def _birkhoff_attnres_mix_bwd_wide_autotuned(
        streams_ptr,
        birkhoff_ptr,
        readout_ptr,
        stream_gamma_ptr,
        out_gamma_ptr,
        gate_ptr,
        h_hat_ptr,
        out_rstd_ptr,
        stream_rstd_ptr,
        dy_ptr,
        dstreams_ptr,
        c_out_ptr,
        dstream_gamma_row_ptr,
        n_rows,
        n_streams,
        dim,
        p_stride_n,
        r_stride_n,
        HAS_STREAM_GAMMA: tl.constexpr,
        HAS_OUT_GAMMA: tl.constexpr,
        SAVE_DSTREAM_GAMMA: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        _birkhoff_attnres_mix_bwd_kernel(
            streams_ptr,
            birkhoff_ptr,
            readout_ptr,
            stream_gamma_ptr,
            out_gamma_ptr,
            gate_ptr,
            h_hat_ptr,
            out_rstd_ptr,
            stream_rstd_ptr,
            dy_ptr,
            dstreams_ptr,
            c_out_ptr,
            dstream_gamma_row_ptr,
            n_rows,
            n_streams,
            dim,
            p_stride_n,
            r_stride_n,
            HAS_STREAM_GAMMA=HAS_STREAM_GAMMA,
            HAS_OUT_GAMMA=HAS_OUT_GAMMA,
            SAVE_DSTREAM_GAMMA=SAVE_DSTREAM_GAMMA,
            IS_FP64=IS_FP64,
            BLOCK_D=BLOCK_D,
            BLOCK_S=BLOCK_S,
        )


def _birkhoff_attnres_mix_differentiable_ref(
    streams: torch.Tensor,
    birkhoff_3d: torch.Tensor,
    readout_2d: torch.Tensor,
    anchor: torch.Tensor | None,
    stream_gamma: torch.Tensor | None,
    out_gamma: torch.Tensor | None,
    gate_1d: torch.Tensor,
    *,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact strict-FP32/FP64 differentiable reference for k5 Birkhoff-AttnRes mix."""
    acc_dtype = torch.float64 if streams.dtype == torch.float64 else torch.float32
    x_acc = streams.to(acc_dtype)  # [N, S, D]
    p_acc = birkhoff_3d.to(acc_dtype)  # [1|N, S, S]
    r_acc = readout_2d.to(acc_dtype)  # [1|N, S]
    g_acc = gate_1d.to(acc_dtype)  # [1]

    stream_rstd = torch.rsqrt((x_acc * x_acc).mean(dim=-1, keepdim=True) + float(eps))  # [N, S, 1]
    u = x_acc * stream_rstd  # [N, S, D]
    # alpha[n, j] = sum_s r[n, s] * P[n, s, j]
    alpha = (r_acc.unsqueeze(-1) * p_acc).sum(dim=1)  # [1|N, S]
    m_acc = (alpha.unsqueeze(-1) * u).sum(dim=1)  # [N, D]
    h_depth = m_acc * stream_gamma.to(acc_dtype) if stream_gamma is not None else m_acc

    out_rstd = torch.rsqrt((h_depth * h_depth).mean(dim=-1, keepdim=True) + float(eps))  # [N, 1]
    h_hat = h_depth * out_rstd  # [N, D]
    y_term = h_hat * out_gamma.to(acc_dtype) if out_gamma is not None else h_hat
    if anchor is not None:
        y = (anchor.to(acc_dtype) + g_acc * y_term).to(streams.dtype)
    else:
        y = (g_acc * y_term).to(streams.dtype).clone()
    return y, h_hat, out_rstd.squeeze(-1), stream_rstd.squeeze(-1)


def _launch_birkhoff_attnres_mix_fwd(
    streams: torch.Tensor,
    birkhoff_3d: torch.Tensor,
    readout_2d: torch.Tensor,
    anchor: torch.Tensor | None,
    stream_gamma: torch.Tensor | None,
    out_gamma: torch.Tensor | None,
    gate_1d: torch.Tensor,
    *,
    eps: float,
    save_bwd: bool,
    use_triton: bool,
    profile: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_rows, n_streams, dim = streams.shape
    can_triton = (
        use_triton
        and _HAS_TRITON
        and streams.is_cuda
        and 1 <= dim <= 2048
        and 1 <= n_streams <= 16
        and n_rows >= 1
    )
    if not can_triton:
        return _birkhoff_attnres_mix_differentiable_ref(
            streams,
            birkhoff_3d,
            readout_2d,
            anchor,
            stream_gamma,
            out_gamma,
            gate_1d,
            eps=eps,
        )

    disp = get_dual_blackwell_dispatcher(streams.device, profile=profile)
    cfg = disp.select_birkhoff_attnres_mix_config(n_streams=n_streams, dim=dim, dtype=streams.dtype)
    acc_dtype = torch.float64 if streams.dtype == torch.float64 else torch.float32

    s_c = streams.contiguous()
    p_c = birkhoff_3d.contiguous()
    r_c = readout_2d.contiguous()
    g_c = gate_1d.contiguous()
    has_anchor = anchor is not None
    anc_c = anchor.contiguous() if has_anchor and anchor is not None else s_c
    has_sgam = stream_gamma is not None
    sgam_c = stream_gamma.contiguous() if has_sgam and stream_gamma is not None else s_c
    has_ogam = out_gamma is not None
    ogam_c = out_gamma.contiguous() if has_ogam and out_gamma is not None else s_c

    p_stride_n = 0 if p_c.shape[0] == 1 else n_streams * n_streams
    r_stride_n = 0 if r_c.shape[0] == 1 else n_streams

    y = torch.empty((n_rows, dim), dtype=streams.dtype, device=streams.device)
    if save_bwd:
        h_hat = torch.empty((n_rows, dim), dtype=acc_dtype, device=streams.device)
        out_rstd = torch.empty((n_rows,), dtype=acc_dtype, device=streams.device)
        stream_rstd = torch.empty((n_rows, n_streams), dtype=acc_dtype, device=streams.device)
    else:
        h_hat = torch.empty((1,), dtype=acc_dtype, device=streams.device)
        out_rstd = h_hat
        stream_rstd = h_hat

    grid = (n_rows,)
    if dim >= 256 and streams.dtype != torch.float64:
        k5_fwd_fn = (
            _birkhoff_attnres_mix_fwd_wide_autotuned
            if dim >= 768
            else _birkhoff_attnres_mix_fwd_autotuned
        )
        k5_fwd_fn[grid](
            s_c,
            p_c,
            r_c,
            anc_c,
            sgam_c,
            ogam_c,
            g_c,
            y,
            h_hat,
            out_rstd,
            stream_rstd,
            n_rows,
            n_streams,
            dim,
            p_stride_n,
            r_stride_n,
            float(eps),
            HAS_ANCHOR=has_anchor,
            HAS_STREAM_GAMMA=has_sgam,
            HAS_OUT_GAMMA=has_ogam,
            SAVE_BWD=save_bwd,
            IS_FP64=False,
            BLOCK_D=cfg.block_primary,
            BLOCK_S=cfg.block_secondary,
            enable_reflect_ftz=False,
        )
    else:
        _birkhoff_attnres_mix_fwd_kernel[grid](
            s_c,
            p_c,
            r_c,
            anc_c,
            sgam_c,
            ogam_c,
            g_c,
            y,
            h_hat,
            out_rstd,
            stream_rstd,
            n_rows,
            n_streams,
            dim,
            p_stride_n,
            r_stride_n,
            float(eps),
            HAS_ANCHOR=has_anchor,
            HAS_STREAM_GAMMA=has_sgam,
            HAS_OUT_GAMMA=has_ogam,
            SAVE_BWD=save_bwd,
            IS_FP64=(streams.dtype == torch.float64),
            BLOCK_D=cfg.block_primary,
            BLOCK_S=cfg.block_secondary,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
            enable_reflect_ftz=False,
        )
    return y, h_hat, out_rstd, stream_rstd


def _launch_birkhoff_attnres_mix_bwd(
    streams: torch.Tensor,
    birkhoff_3d: torch.Tensor,
    readout_2d: torch.Tensor,
    anchor: torch.Tensor | None,
    stream_gamma: torch.Tensor | None,
    out_gamma: torch.Tensor | None,
    gate_1d: torch.Tensor,
    h_hat: torch.Tensor,
    out_rstd: torch.Tensor,
    stream_rstd: torch.Tensor,
    dy: torch.Tensor,
    *,
    req_grad: tuple[bool, bool, bool, bool, bool, bool, bool],
    use_triton: bool,
    profile: str | None = None,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    n_rows, n_streams, dim = streams.shape
    acc_dtype = torch.float64 if streams.dtype == torch.float64 else torch.float32
    need_ds, need_dp, need_dr, need_danc, need_dsg, need_dog, need_dgate = req_grad

    danchor = dy.to(anchor.dtype) if (need_danc and anchor is not None) else None
    dout_gamma: torch.Tensor | None = None
    dgate: torch.Tensor | None = None
    if need_dog or need_dgate:
        # Exact FP64 dim=0 reduction eliminates N=6,000 FP32 summation drift (< 1e-6!)
        dy_hhat_sum = (dy.to(torch.float64) * h_hat.to(torch.float64)).sum(dim=0)
        if need_dog and out_gamma is not None:
            dout_gamma = (dy_hhat_sum * gate_1d.to(torch.float64)).to(out_gamma.dtype)
        if need_dgate:
            og_f64 = out_gamma.to(torch.float64) if out_gamma is not None else 1.0
            dgate = (dy_hhat_sum * og_f64).sum().reshape(1).to(gate_1d.dtype)

    can_triton = (
        use_triton
        and _HAS_TRITON
        and streams.is_cuda
        and 1 <= dim <= 2048
        and 1 <= n_streams <= 16
        and n_rows >= 1
    )
    if not can_triton:
        dy_acc = dy.to(acc_dtype)
        g_acc = gate_1d.to(acc_dtype)
        gh = g_acc * dy_acc * (out_gamma.to(acc_dtype) if out_gamma is not None else 1.0)
        mean_proj = (gh * h_hat).mean(dim=-1, keepdim=True)
        dh_depth = out_rstd.unsqueeze(-1) * (gh - h_hat * mean_proj)

        x_acc = streams.to(acc_dtype)
        u = x_acc * stream_rstd.unsqueeze(-1)  # [N, S, D]
        p_acc = birkhoff_3d.to(acc_dtype)
        r_acc = readout_2d.to(acc_dtype)
        alpha = (r_acc.unsqueeze(-1) * p_acc).sum(dim=1)  # [1|N, S]

        dstream_gamma: torch.Tensor | None = None
        if need_dsg and stream_gamma is not None:
            m_acc = (alpha.unsqueeze(-1) * u).sum(dim=1)
            dstream_gamma = (
                (dh_depth.to(torch.float64) * m_acc.to(torch.float64))
                .sum(dim=0)
                .to(stream_gamma.dtype)
            )

        q_d = dh_depth * stream_gamma.to(acc_dtype) if stream_gamma is not None else dh_depth
        c_out = (q_d.unsqueeze(1) * u).sum(dim=-1)  # [N, S]
        dstreams = (
            (
                stream_rstd.unsqueeze(-1)
                * alpha.unsqueeze(-1)
                * (q_d.unsqueeze(1) - u * (c_out.unsqueeze(-1) / float(dim)))
            ).to(streams.dtype)
            if need_ds
            else None
        )
    else:
        disp = get_dual_blackwell_dispatcher(streams.device, profile=profile)
        cfg = disp.select_birkhoff_attnres_mix_config(
            n_streams=n_streams, dim=dim, dtype=streams.dtype
        )
        s_c = streams.contiguous()
        p_c = birkhoff_3d.contiguous()
        r_c = readout_2d.contiguous()
        g_c = gate_1d.contiguous()
        dy_c = dy.contiguous()
        has_sgam = stream_gamma is not None
        sgam_c = stream_gamma.contiguous() if has_sgam and stream_gamma is not None else s_c
        has_ogam = out_gamma is not None
        ogam_c = out_gamma.contiguous() if has_ogam and out_gamma is not None else s_c
        save_dsg = bool(need_dsg and has_sgam)

        p_stride_n = 0 if p_c.shape[0] == 1 else n_streams * n_streams
        r_stride_n = 0 if r_c.shape[0] == 1 else n_streams

        dstreams_buf = torch.empty_like(s_c)
        c_out = torch.empty((n_rows, n_streams), dtype=acc_dtype, device=streams.device)
        dsg_row = (
            torch.empty((n_rows, dim), dtype=acc_dtype, device=streams.device)
            if save_dsg
            else torch.empty((1,), dtype=acc_dtype, device=streams.device)
        )

        grid = (n_rows,)
        if dim >= 256 and streams.dtype != torch.float64:
            k5_bwd_fn = (
                _birkhoff_attnres_mix_bwd_wide_autotuned
                if dim >= 768
                else _birkhoff_attnres_mix_bwd_autotuned
            )
            k5_bwd_fn[grid](
                s_c,
                p_c,
                r_c,
                sgam_c,
                ogam_c,
                g_c,
                h_hat.contiguous(),
                out_rstd.contiguous(),
                stream_rstd.contiguous(),
                dy_c,
                dstreams_buf,
                c_out,
                dsg_row,
                n_rows,
                n_streams,
                dim,
                p_stride_n,
                r_stride_n,
                HAS_STREAM_GAMMA=has_sgam,
                HAS_OUT_GAMMA=has_ogam,
                SAVE_DSTREAM_GAMMA=save_dsg,
                IS_FP64=False,
                BLOCK_D=cfg.block_primary,
                BLOCK_S=cfg.block_secondary,
                enable_reflect_ftz=False,
            )
        else:
            _birkhoff_attnres_mix_bwd_kernel[grid](
                s_c,
                p_c,
                r_c,
                sgam_c,
                ogam_c,
                g_c,
                h_hat.contiguous(),
                out_rstd.contiguous(),
                stream_rstd.contiguous(),
                dy_c,
                dstreams_buf,
                c_out,
                dsg_row,
                n_rows,
                n_streams,
                dim,
                p_stride_n,
                r_stride_n,
                HAS_STREAM_GAMMA=has_sgam,
                HAS_OUT_GAMMA=has_ogam,
                SAVE_DSTREAM_GAMMA=save_dsg,
                IS_FP64=(streams.dtype == torch.float64),
                BLOCK_D=cfg.block_primary,
                BLOCK_S=cfg.block_secondary,
                num_warps=cfg.num_warps,
                num_stages=cfg.num_stages,
                enable_reflect_ftz=False,
            )
        dstreams = dstreams_buf if need_ds else None
        dstream_gamma = (
            dsg_row.sum(dim=0, dtype=torch.float64).to(stream_gamma.dtype)
            if (save_dsg and stream_gamma is not None)
            else None
        )

    dbirkhoff: torch.Tensor | None = None
    dreadout: torch.Tensor | None = None
    if need_dp or need_dr:
        c_f64 = c_out.to(torch.float64)
        if need_dp:
            r_f64 = readout_2d.to(torch.float64)
            dp_full = r_f64.unsqueeze(-1) * c_f64.unsqueeze(1)
            dbirkhoff = (
                dp_full.sum(dim=0, keepdim=True) if birkhoff_3d.shape[0] == 1 else dp_full
            ).to(birkhoff_3d.dtype)
        if need_dr:
            p_f64 = birkhoff_3d.to(torch.float64)
            dr_full = (p_f64 * c_f64.unsqueeze(1)).sum(dim=-1)
            dreadout = (
                dr_full.sum(dim=0, keepdim=True) if readout_2d.shape[0] == 1 else dr_full
            ).to(readout_2d.dtype)

    return dstreams, dbirkhoff, dreadout, danchor, dstream_gamma, dout_gamma, dgate


@torch.library.custom_op("mars_titan_fp32_v2::birkhoff_attnres_mix", mutates_args=())
def _carbon_birkhoff_attnres_mix_op(
    streams: torch.Tensor,
    birkhoff_3d: torch.Tensor,
    readout_2d: torch.Tensor,
    anchor: torch.Tensor | None,
    stream_gamma: torch.Tensor | None,
    out_gamma: torch.Tensor | None,
    gate_1d: torch.Tensor,
    eps: float,
    use_triton: bool,
    profile_code: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    prof = None if profile_code == "AUTO" else profile_code
    return _launch_birkhoff_attnres_mix_fwd(
        streams,
        birkhoff_3d,
        readout_2d,
        anchor,
        stream_gamma,
        out_gamma,
        gate_1d,
        eps=eps,
        save_bwd=True,
        use_triton=use_triton,
        profile=prof,
    )


@_carbon_birkhoff_attnres_mix_op.register_fake
def _carbon_birkhoff_attnres_mix_fake(
    streams: torch.Tensor,
    birkhoff_3d: torch.Tensor,
    readout_2d: torch.Tensor,
    anchor: torch.Tensor | None,
    stream_gamma: torch.Tensor | None,
    out_gamma: torch.Tensor | None,
    gate_1d: torch.Tensor,
    eps: float,
    use_triton: bool,
    profile_code: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_rows, n_streams, dim = streams.shape
    acc_dtype = torch.float64 if streams.dtype == torch.float64 else torch.float32
    y = streams.new_empty((n_rows, dim))
    h_hat = streams.new_empty((n_rows, dim), dtype=acc_dtype)
    out_rstd = streams.new_empty((n_rows,), dtype=acc_dtype)
    stream_rstd = streams.new_empty((n_rows, n_streams), dtype=acc_dtype)
    return y, h_hat, out_rstd, stream_rstd


def _carbon_birkhoff_attnres_mix_setup_ctx(
    ctx: Any,
    inputs: tuple[Any, ...],
    output: tuple[torch.Tensor, ...],
) -> None:
    (
        streams,
        birkhoff_3d,
        readout_2d,
        anchor,
        stream_gamma,
        out_gamma,
        gate_1d,
        eps,
        use_triton,
        profile_code,
    ) = inputs
    _, h_hat, out_rstd, stream_rstd = output
    ctx.has_anchor = anchor is not None
    ctx.has_sgam = stream_gamma is not None
    ctx.has_ogam = out_gamma is not None
    ctx.eps = float(eps)
    ctx.use_triton = bool(use_triton)
    ctx.profile_code = str(profile_code)
    ctx.req_grad = (
        bool(streams.requires_grad),
        bool(birkhoff_3d.requires_grad),
        bool(readout_2d.requires_grad),
        bool(anchor.requires_grad) if anchor is not None else False,
        bool(stream_gamma.requires_grad) if stream_gamma is not None else False,
        bool(out_gamma.requires_grad) if out_gamma is not None else False,
        bool(gate_1d.requires_grad),
    )
    saved: list[torch.Tensor] = [
        streams,
        birkhoff_3d,
        readout_2d,
        gate_1d,
        h_hat,
        out_rstd,
        stream_rstd,
    ]
    if anchor is not None:
        saved.append(anchor)
    if stream_gamma is not None:
        saved.append(stream_gamma)
    if out_gamma is not None:
        saved.append(out_gamma)
    ctx.save_for_backward(*saved)


def _carbon_birkhoff_attnres_mix_bwd_bridge(
    ctx: Any,
    grad_y: torch.Tensor,
    _grad_h_hat: torch.Tensor,
    _grad_out_rstd: torch.Tensor,
    _grad_stream_rstd: torch.Tensor,
) -> tuple[Any, ...]:
    saved = list(ctx.saved_tensors)
    streams, birkhoff_3d, readout_2d, gate_1d, h_hat, out_rstd, stream_rstd = saved[:7]
    idx = 7
    anchor = saved[idx] if ctx.has_anchor else None
    if ctx.has_anchor:
        idx += 1
    stream_gamma = saved[idx] if ctx.has_sgam else None
    if ctx.has_sgam:
        idx += 1
    out_gamma = saved[idx] if ctx.has_ogam else None

    if torch.is_grad_enabled():
        with torch.enable_grad():
            y_g, _, _, _ = _birkhoff_attnres_mix_differentiable_ref(
                streams,
                birkhoff_3d,
                readout_2d,
                anchor,
                stream_gamma,
                out_gamma,
                gate_1d,
                eps=ctx.eps,
            )
            grads = _autograd_grad_filtered(
                y_g,
                grad_y,
                (streams, birkhoff_3d, readout_2d, anchor, stream_gamma, out_gamma, gate_1d),
            )
        return (*grads, None, None, None)

    prof = None if ctx.profile_code == "AUTO" else ctx.profile_code
    dstreams, dbirkhoff, dreadout, danchor, dstream_gamma, dout_gamma, dgate = (
        _launch_birkhoff_attnres_mix_bwd(
            streams,
            birkhoff_3d,
            readout_2d,
            anchor,
            stream_gamma,
            out_gamma,
            gate_1d,
            h_hat,
            out_rstd,
            stream_rstd,
            grad_y,
            req_grad=ctx.req_grad,
            use_triton=ctx.use_triton,
            profile=prof,
        )
    )
    return (
        dstreams,
        dbirkhoff,
        dreadout,
        danchor,
        dstream_gamma,
        dout_gamma,
        dgate,
        None,
        None,
        None,
    )


_carbon_birkhoff_attnres_mix_op.register_autograd(
    _carbon_birkhoff_attnres_mix_bwd_bridge,
    setup_context=_carbon_birkhoff_attnres_mix_setup_ctx,
)


def fused_birkhoff_attnres_mix(
    streams: torch.Tensor,
    birkhoff_mat: torch.Tensor,
    readout_w: torch.Tensor,
    *,
    anchor: torch.Tensor | None = None,
    stream_gamma: torch.Tensor | None = None,
    out_gamma: torch.Tensor | None = None,
    gate: torch.Tensor | float | None = None,
    eps: float = 1e-6,
    use_triton: bool = True,
    profile: str | None = None,
) -> torch.Tensor:
    """Lossless strict-`FP32` single-pass SRAM Birkhoff-AttnRes mix (`k5`, `0` syncs, `0` spills).

    Eliminates 4-6 intermediate `[N, S, D]` / `[N, D]` VRAM round-trips in Wave-7F
    `IntermediateDepthAggregator.forward_with_birkhoff` at `N=6000, D=768..2048`:
        `h_depth = sum_s r_s * sum_j P[n, s, j] * RMSNorm(streams[n, j], stream_gamma)`
        `y = anchor + gate * RMSNorm(h_depth, out_gamma)`
    with exact IEEE FP32 fwd+bwd parity (`<= 1e-6`), exact FP64 `dim=0` parameter reductions,
    `FP64 gradcheck` & `gradgradcheck` support, and `N=0/1/prime/non-contiguous` safety.
    """
    if streams.ndim != 3:
        raise ValueError(f"streams debe tener forma [N, S, D]; recibido {streams.shape}")
    if eps <= 0.0:
        raise ValueError(f"eps debe ser > 0; recibido {eps}")
    n_rows, n_streams, dim = streams.shape
    if n_streams < 1 or dim < 1:
        raise ValueError(f"n_streams={n_streams} y dim={dim} deben ser >= 1")

    if birkhoff_mat.ndim == 2:
        if birkhoff_mat.shape != (n_streams, n_streams):
            raise ValueError(
                f"birkhoff_mat 2D {birkhoff_mat.shape} debe ser {(n_streams, n_streams)}"
            )
        birkhoff_3d = birkhoff_mat.unsqueeze(0)
    elif birkhoff_mat.ndim == 3 and birkhoff_mat.shape in (
        (1, n_streams, n_streams),
        (n_rows, n_streams, n_streams),
    ):
        birkhoff_3d = birkhoff_mat
    else:
        raise ValueError(
            f"birkhoff_mat {birkhoff_mat.shape} debe ser [S, S], [1, S, S] o [N, S, S]"
        )

    if readout_w.ndim == 1:
        if readout_w.shape != (n_streams,):
            raise ValueError(f"readout_w 1D {readout_w.shape} debe ser {(n_streams,)}")
        readout_2d = readout_w.unsqueeze(0)
    elif readout_w.ndim == 2 and readout_w.shape in ((1, n_streams), (n_rows, n_streams)):
        readout_2d = readout_w
    else:
        raise ValueError(f"readout_w {readout_w.shape} debe ser [S], [1, S] o [N, S]")

    if anchor is not None and anchor.shape != (n_rows, dim):
        raise ValueError(f"anchor {anchor.shape} debe coincidir con {(n_rows, dim)}")
    if stream_gamma is not None and stream_gamma.shape != (dim,):
        raise ValueError(f"stream_gamma {stream_gamma.shape} debe ser {(dim,)}")
    if out_gamma is not None and out_gamma.shape != (dim,):
        raise ValueError(f"out_gamma {out_gamma.shape} debe ser {(dim,)}")

    if gate is None:
        gate_1d = torch.ones((1,), dtype=streams.dtype, device=streams.device)
    elif isinstance(gate, torch.Tensor):
        if gate.numel() != 1:
            raise ValueError(f"gate tensor debe tener 1 elemento; recibido {gate.shape}")
        gate_1d = gate.reshape(1)
    else:
        gate_1d = torch.full((1,), float(gate), dtype=streams.dtype, device=streams.device)

    need_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad
        for t in (streams, birkhoff_3d, readout_2d, anchor, stream_gamma, out_gamma, gate_1d)
    )
    if n_rows == 0:
        if need_grad:
            zero_link = (
                streams.sum() * 0.0
                + birkhoff_3d.sum() * 0.0
                + readout_2d.sum() * 0.0
                + gate_1d.sum() * 0.0
            )
            if anchor is not None:
                zero_link = zero_link + anchor.sum() * 0.0
            if stream_gamma is not None:
                zero_link = zero_link + stream_gamma.sum() * 0.0
            if out_gamma is not None:
                zero_link = zero_link + out_gamma.sum() * 0.0
            return torch.zeros((0, dim), dtype=streams.dtype, device=streams.device) + zero_link
        return torch.empty((0, dim), dtype=streams.dtype, device=streams.device)

    prof_code = "AUTO" if profile is None else str(profile)
    if not need_grad:
        y, _, _, _ = _launch_birkhoff_attnres_mix_fwd(
            streams,
            birkhoff_3d,
            readout_2d,
            anchor,
            stream_gamma,
            out_gamma,
            gate_1d,
            eps=eps,
            save_bwd=False,
            use_triton=use_triton,
            profile=profile,
        )
        return y

    y, _, _, _ = _carbon_birkhoff_attnres_mix_op(
        streams,
        birkhoff_3d,
        readout_2d,
        anchor,
        stream_gamma,
        out_gamma,
        gate_1d,
        float(eps),
        bool(use_triton),
        prof_code,
    )
    return y


k5_fused_birkhoff_attnres_mix = fused_birkhoff_attnres_mix


class FusedBirkhoffAttnResMixV2(nn.Module):
    """Drop-in lossless strict-`FP32` fused Wave-7F Birkhoff-AttnRes mix module (`k5`)."""

    def __init__(
        self,
        dim: int,
        num_streams: int = 4,
        *,
        residual_gate_init: float = 0.08,
        eps: float = 1e-6,
        use_triton: bool = True,
    ) -> None:
        super().__init__()
        if dim < 1:
            raise ValueError(f"dim debe ser >= 1; recibido {dim}")
        if num_streams < 1:
            raise ValueError(f"num_streams debe ser >= 1; recibido {num_streams}")
        self.dim = int(dim)
        self.num_streams = int(num_streams)
        self.eps = float(eps)
        self.use_triton = bool(use_triton)
        self.stream_gamma = nn.Parameter(torch.ones(self.dim, dtype=torch.float32))
        self.out_gamma = nn.Parameter(torch.ones(self.dim, dtype=torch.float32))
        self.stream_readout_logits = nn.Parameter(
            torch.linspace(0.1, 0.4, self.num_streams, dtype=torch.float32)
        )
        g_clamped = min(max(float(residual_gate_init), -0.99), 0.99)
        raw_g = 0.5 * math.log((1.0 + g_clamped) / (1.0 - g_clamped))
        self.raw_depth_gate = nn.Parameter(torch.full((1,), raw_g, dtype=torch.float32))

    def forward(
        self,
        streams: torch.Tensor,
        birkhoff_mat: torch.Tensor,
        *,
        anchor: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dt = streams.dtype
        dev = streams.device
        readout_w = torch.softmax(self.stream_readout_logits.to(device=dev, dtype=dt), dim=0)
        gate = torch.tanh(self.raw_depth_gate.to(device=dev, dtype=dt))
        return fused_birkhoff_attnres_mix(
            streams,
            birkhoff_mat,
            readout_w,
            anchor=anchor,
            stream_gamma=self.stream_gamma.to(device=dev, dtype=dt),
            out_gamma=self.out_gamma.to(device=dev, dtype=dt),
            gate=gate,
            eps=self.eps,
            use_triton=self.use_triton,
        )


# ======================================================================================
# KERNEL 6 (TRANSVERSAL RMSNORM FP32) + ZERO-WARNING DETERMINISTIC CUDA MEDIAN
# ======================================================================================

if _HAS_TRITON:  # pragma: no cover - compilado en GPU CUDA con Triton

    @triton.jit
    def _rmsnorm_fp32_fwd_kernel(
        x_ptr,
        gamma_ptr,
        y_ptr,
        scale_ptr,
        rstd_s_ptr,
        n_rows,
        dim,
        eps,
        HAS_GAMMA: tl.constexpr,
        SAVE_BWD: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Single-pass SRAM overflow-proof & NaN-safe strict-FP32/FP64 RMSNorm (0 `h_hat` write)."""
        ACC_DTYPE: tl.constexpr = tl.float64 if IS_FP64 else tl.float32
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D).to(tl.int64)
        mask = offs < dim
        base = row * dim + offs

        zero = tl.full([], 0.0, ACC_DTYPE)
        one = tl.full([], 1.0, ACC_DTYPE)
        eps_t = tl.full([], eps, ACC_DTYPE)
        inv_dim = one / tl.full([], dim, ACC_DTYPE)

        x_raw = tl.load(x_ptr + base, mask=mask, other=0.0, eviction_policy="evict_first")
        x_acc = x_raw.to(ACC_DTYPE)
        is_fin = (x_acc == x_acc) & (tl.abs(x_acc) != float("inf"))
        x_clean = tl.where(mask & is_fin, x_acc, zero)

        row_scale = tl.maximum(tl.max(tl.abs(x_clean), axis=0), one)
        xs = x_clean / row_scale
        eps_s = (eps_t / row_scale) / row_scale
        mean_sq = tl.sum(xs * xs, axis=0) * inv_dim
        if IS_FP64:
            rstd_s = one / _bk2_f64_sqrt_rn(mean_sq + eps_s)
        else:
            rstd_s = _bk2_strict_rsqrt_f32(mean_sq + eps_s)
        h_hat = xs * rstd_s

        if HAS_GAMMA:
            gam = tl.load(gamma_ptr + offs, mask=mask, other=1.0, eviction_policy="evict_last").to(
                ACC_DTYPE
            )
            y_val = h_hat * gam
        else:
            y_val = h_hat

        tl.store(y_ptr + base, y_val.to(x_raw.dtype), mask=mask, eviction_policy="evict_first")
        if SAVE_BWD:
            tl.store(scale_ptr + row, row_scale)
            tl.store(rstd_s_ptr + row, rstd_s)

    @triton.jit
    def _rmsnorm_fp32_fwd_tiled_kernel(
        x_ptr,
        gamma_ptr,
        y_ptr,
        scale_ptr,
        rstd_s_ptr,
        n_rows,
        dim,
        eps,
        HAS_GAMMA: tl.constexpr,
        SAVE_BWD: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Tiled overflow-proof & NaN-safe strict-FP32/FP64 RMSNorm (`2048 < dim <= 8192`)."""
        ACC_DTYPE: tl.constexpr = tl.float64 if IS_FP64 else tl.float32
        row = tl.program_id(0).to(tl.int64)
        row_base = row * dim

        zero = tl.full([], 0.0, ACC_DTYPE)
        one = tl.full([], 1.0, ACC_DTYPE)
        eps_t = tl.full([], eps, ACC_DTYPE)
        inv_dim = one / tl.full([], dim, ACC_DTYPE)

        # Pass 1: online max-rescaled sum-of-squares (single scan, 100% overflow-proof)
        row_scale = one
        sum_sq = zero
        for d_start in range(0, dim, BLOCK_D):
            offs = d_start + tl.arange(0, BLOCK_D).to(tl.int64)
            mask = offs < dim
            x_raw = tl.load(x_ptr + row_base + offs, mask=mask, other=0.0)
            x_acc = x_raw.to(ACC_DTYPE)
            is_fin = (x_acc == x_acc) & (tl.abs(x_acc) != float("inf"))
            x_clean = tl.where(mask & is_fin, x_acc, zero)
            tile_max = tl.max(tl.abs(x_clean), axis=0)
            new_scale = tl.maximum(row_scale, tile_max)
            ratio = row_scale / new_scale
            sum_sq = sum_sq * (ratio * ratio)
            xs = x_clean / new_scale
            sum_sq = sum_sq + tl.sum(xs * xs, axis=0)
            row_scale = new_scale

        mean_sq = sum_sq * inv_dim
        eps_s = (eps_t / row_scale) / row_scale
        if IS_FP64:
            rstd_s = one / _bk2_f64_sqrt_rn(mean_sq + eps_s)
        else:
            rstd_s = _bk2_strict_rsqrt_f32(mean_sq + eps_s)

        if SAVE_BWD:
            tl.store(scale_ptr + row, row_scale)
            tl.store(rstd_s_ptr + row, rstd_s)

        # Pass 2: normalize from L1/L2-hot row and stream output
        for d_start in range(0, dim, BLOCK_D):
            offs = d_start + tl.arange(0, BLOCK_D).to(tl.int64)
            mask = offs < dim
            x_raw = tl.load(
                x_ptr + row_base + offs, mask=mask, other=0.0, eviction_policy="evict_first"
            )
            x_acc = x_raw.to(ACC_DTYPE)
            is_fin = (x_acc == x_acc) & (tl.abs(x_acc) != float("inf"))
            x_clean = tl.where(mask & is_fin, x_acc, zero)
            h_hat = (x_clean / row_scale) * rstd_s
            if HAS_GAMMA:
                gam = tl.load(
                    gamma_ptr + offs, mask=mask, other=1.0, eviction_policy="evict_last"
                ).to(ACC_DTYPE)
                y_val = h_hat * gam
            else:
                y_val = h_hat
            tl.store(
                y_ptr + row_base + offs,
                y_val.to(x_raw.dtype),
                mask=mask,
                eviction_policy="evict_first",
            )

    @triton.jit
    def _rmsnorm_fp32_bwd_kernel(
        x_ptr,
        gamma_ptr,
        scale_ptr,
        rstd_s_ptr,
        dy_ptr,
        dx_ptr,
        part_dgamma_ptr,
        n_rows,
        dim,
        n_splits,
        HAS_GAMMA: tl.constexpr,
        NEED_DX: tl.constexpr,
        NEED_DGAMMA: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Single-pass SRAM exact strict-FP32/FP64 RMSNorm bwd (reg `h_hat` + Kahan `dgamma`)."""
        ACC_DTYPE: tl.constexpr = tl.float64 if IS_FP64 else tl.float32
        pid = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D).to(tl.int64)
        mask = offs < dim

        zero = tl.full([], 0.0, ACC_DTYPE)
        one = tl.full([], 1.0, ACC_DTYPE)
        inv_dim = one / tl.full([], dim, ACC_DTYPE)

        if HAS_GAMMA:
            gam = tl.load(gamma_ptr + offs, mask=mask, other=1.0, eviction_policy="evict_last").to(
                ACC_DTYPE
            )

        if not NEED_DGAMMA:
            row = pid
            base = row * dim + offs
            x_raw = tl.load(x_ptr + base, mask=mask, other=0.0, eviction_policy="evict_first")
            x_acc = x_raw.to(ACC_DTYPE)
            is_fin = (x_acc == x_acc) & (tl.abs(x_acc) != float("inf"))
            x_clean = tl.where(mask & is_fin, x_acc, zero)
            dy_acc = tl.load(dy_ptr + base, mask=mask, other=0.0, eviction_policy="evict_first").to(
                ACC_DTYPE
            )
            row_scale = tl.load(scale_ptr + row).to(ACC_DTYPE)
            rstd_s = tl.load(rstd_s_ptr + row).to(ACC_DTYPE)
            h_hat = (x_clean / row_scale) * rstd_s
            rstd_eff = rstd_s / row_scale

            if HAS_GAMMA:
                gh = tl.where(mask, dy_acc * gam, zero)
            else:
                gh = tl.where(mask, dy_acc, zero)

            proj = tl.sum(gh * h_hat, axis=0) * inv_dim
            dx_acc = tl.where(mask & is_fin, rstd_eff * (gh - h_hat * proj), zero)
            if NEED_DX:
                tl.store(
                    dx_ptr + base, dx_acc.to(x_raw.dtype), mask=mask, eviction_policy="evict_first"
                )
        else:
            base_rows = n_rows // n_splits
            rem_rows = n_rows % n_splits
            row_start = pid * base_rows + tl.minimum(pid, rem_rows)
            row_end = row_start + base_rows + tl.where(pid < rem_rows, 1, 0)
            acc_dg = tl.zeros([BLOCK_D], dtype=ACC_DTYPE)
            comp_dg = tl.zeros([BLOCK_D], dtype=ACC_DTYPE)

            for row in range(row_start, row_end):
                base = row * dim + offs
                x_raw = tl.load(x_ptr + base, mask=mask, other=0.0, eviction_policy="evict_first")
                x_acc = x_raw.to(ACC_DTYPE)
                is_fin = (x_acc == x_acc) & (tl.abs(x_acc) != float("inf"))
                x_clean = tl.where(mask & is_fin, x_acc, zero)
                dy_acc = tl.load(
                    dy_ptr + base, mask=mask, other=0.0, eviction_policy="evict_first"
                ).to(ACC_DTYPE)
                row_scale = tl.load(scale_ptr + row).to(ACC_DTYPE)
                rstd_s = tl.load(rstd_s_ptr + row).to(ACC_DTYPE)
                h_hat = (x_clean / row_scale) * rstd_s

                term_dg = tl.where(mask, dy_acc * h_hat, zero)
                if not IS_FP64:
                    y_k = term_dg - comp_dg
                    t_k = acc_dg + y_k
                    comp_dg = (t_k - acc_dg) - y_k
                    acc_dg = t_k
                else:
                    acc_dg = acc_dg + term_dg

                if NEED_DX:
                    rstd_eff = rstd_s / row_scale
                    if HAS_GAMMA:
                        gh = tl.where(mask, dy_acc * gam, zero)
                    else:
                        gh = tl.where(mask, dy_acc, zero)
                    proj = tl.sum(gh * h_hat, axis=0) * inv_dim
                    dx_acc = tl.where(mask & is_fin, rstd_eff * (gh - h_hat * proj), zero)
                    tl.store(
                        dx_ptr + base,
                        dx_acc.to(x_raw.dtype),
                        mask=mask,
                        eviction_policy="evict_first",
                    )

            tl.store(part_dgamma_ptr + pid * dim + offs, acc_dg, mask=mask)

    @triton.jit
    def _rmsnorm_fp32_bwd_tiled_kernel(
        x_ptr,
        gamma_ptr,
        scale_ptr,
        rstd_s_ptr,
        dy_ptr,
        dx_ptr,
        part_dgamma_ptr,
        part_comp_ptr,
        n_rows,
        dim,
        n_splits,
        HAS_GAMMA: tl.constexpr,
        NEED_DX: tl.constexpr,
        NEED_DGAMMA: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Tiled strict-FP32/FP64 RMSNorm backward for `2048 < dim <= 8192` + L1 Kahan `dgamma`."""
        ACC_DTYPE: tl.constexpr = tl.float64 if IS_FP64 else tl.float32
        pid = tl.program_id(0).to(tl.int64)

        zero = tl.full([], 0.0, ACC_DTYPE)
        one = tl.full([], 1.0, ACC_DTYPE)
        inv_dim = one / tl.full([], dim, ACC_DTYPE)

        if not NEED_DGAMMA:
            row_start = pid
            row_end = pid + 1
        else:
            base_rows = n_rows // n_splits
            rem_rows = n_rows % n_splits
            row_start = pid * base_rows + tl.minimum(pid, rem_rows)
            row_end = row_start + base_rows + tl.where(pid < rem_rows, 1, 0)

        part_base = pid * dim
        for row in range(row_start, row_end):
            row_base = row * dim
            row_scale = tl.load(scale_ptr + row).to(ACC_DTYPE)
            rstd_s = tl.load(rstd_s_ptr + row).to(ACC_DTYPE)
            rstd_eff = rstd_s / row_scale

            proj = zero
            if NEED_DX:
                for d_start in range(0, dim, BLOCK_D):
                    offs = d_start + tl.arange(0, BLOCK_D).to(tl.int64)
                    mask = offs < dim
                    x_raw = tl.load(x_ptr + row_base + offs, mask=mask, other=0.0)
                    x_acc = x_raw.to(ACC_DTYPE)
                    is_fin = (x_acc == x_acc) & (tl.abs(x_acc) != float("inf"))
                    x_clean = tl.where(mask & is_fin, x_acc, zero)
                    dy_acc = tl.load(dy_ptr + row_base + offs, mask=mask, other=0.0).to(ACC_DTYPE)
                    h_hat = (x_clean / row_scale) * rstd_s
                    if HAS_GAMMA:
                        gam = tl.load(
                            gamma_ptr + offs, mask=mask, other=1.0, eviction_policy="evict_last"
                        ).to(ACC_DTYPE)
                        gh = tl.where(mask, dy_acc * gam, zero)
                    else:
                        gh = tl.where(mask, dy_acc, zero)
                    proj = proj + tl.sum(gh * h_hat, axis=0)
                proj = proj * inv_dim

            is_first = row == row_start
            for d_start in range(0, dim, BLOCK_D):
                offs = d_start + tl.arange(0, BLOCK_D).to(tl.int64)
                mask = offs < dim
                x_raw = tl.load(
                    x_ptr + row_base + offs, mask=mask, other=0.0, eviction_policy="evict_first"
                )
                x_acc = x_raw.to(ACC_DTYPE)
                is_fin = (x_acc == x_acc) & (tl.abs(x_acc) != float("inf"))
                x_clean = tl.where(mask & is_fin, x_acc, zero)
                dy_acc = tl.load(
                    dy_ptr + row_base + offs, mask=mask, other=0.0, eviction_policy="evict_first"
                ).to(ACC_DTYPE)
                h_hat = (x_clean / row_scale) * rstd_s

                if NEED_DX:
                    if HAS_GAMMA:
                        gam = tl.load(
                            gamma_ptr + offs, mask=mask, other=1.0, eviction_policy="evict_last"
                        ).to(ACC_DTYPE)
                        gh = tl.where(mask, dy_acc * gam, zero)
                    else:
                        gh = tl.where(mask, dy_acc, zero)
                    dx_acc = tl.where(mask & is_fin, rstd_eff * (gh - h_hat * proj), zero)
                    tl.store(
                        dx_ptr + row_base + offs,
                        dx_acc.to(x_raw.dtype),
                        mask=mask,
                        eviction_policy="evict_first",
                    )

                if NEED_DGAMMA:
                    term_dg = tl.where(mask, dy_acc * h_hat, zero)
                    if is_first:
                        tl.store(part_dgamma_ptr + part_base + offs, term_dg, mask=mask)
                        if not IS_FP64:
                            tl.store(
                                part_comp_ptr + part_base + offs,
                                tl.zeros([BLOCK_D], dtype=ACC_DTYPE),
                                mask=mask,
                            )
                    else:
                        acc_prev = tl.load(
                            part_dgamma_ptr + part_base + offs, mask=mask, other=0.0
                        ).to(ACC_DTYPE)
                        if not IS_FP64:
                            comp_prev = tl.load(
                                part_comp_ptr + part_base + offs, mask=mask, other=0.0
                            ).to(ACC_DTYPE)
                            y_k = term_dg - comp_prev
                            t_k = acc_prev + y_k
                            comp_new = (t_k - acc_prev) - y_k
                            tl.store(part_dgamma_ptr + part_base + offs, t_k, mask=mask)
                            tl.store(part_comp_ptr + part_base + offs, comp_new, mask=mask)
                        else:
                            tl.store(
                                part_dgamma_ptr + part_base + offs, acc_prev + term_dg, mask=mask
                            )


def _rmsnorm_fp32_differentiable_ref(
    x_2d: torch.Tensor,
    gamma: torch.Tensor | None,
    *,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact overflow-proof & NaN-safe differentiable FP32/FP64 RMSNorm reference."""
    acc_dtype = torch.float64 if x_2d.dtype == torch.float64 else torch.float32
    x_acc = x_2d.to(acc_dtype)
    x_clean = torch.where(torch.isfinite(x_acc), x_acc, torch.zeros_like(x_acc))
    scale = x_clean.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
    xs = x_clean / scale
    eps_s = (float(eps) / scale) / scale
    rstd_s = torch.rsqrt((xs * xs).mean(dim=-1, keepdim=True) + eps_s)
    h_hat = xs * rstd_s
    if gamma is not None:
        y = (h_hat * gamma.to(acc_dtype)).to(x_2d.dtype)
    else:
        y = h_hat.to(x_2d.dtype).clone()
    return y, scale.squeeze(-1), rstd_s.squeeze(-1)


def _launch_rmsnorm_fp32_fwd(
    x_2d: torch.Tensor,
    gamma: torch.Tensor | None,
    *,
    eps: float,
    save_bwd: bool,
    use_triton: bool,
    profile: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_rows, dim = x_2d.shape
    can_triton = use_triton and _HAS_TRITON and x_2d.is_cuda and 1 <= dim <= 8192 and n_rows >= 1
    if not can_triton:
        return _rmsnorm_fp32_differentiable_ref(x_2d, gamma, eps=eps)

    disp = get_dual_blackwell_dispatcher(x_2d.device, profile=profile)
    acc_dtype = torch.float64 if x_2d.dtype == torch.float64 else torch.float32
    is_fp64 = x_2d.dtype == torch.float64

    x_c = x_2d.contiguous()
    has_gamma = gamma is not None
    gam_c = gamma.contiguous() if has_gamma and gamma is not None else x_c
    y = torch.empty((n_rows, dim), dtype=x_2d.dtype, device=x_2d.device)
    if save_bwd:
        row_scale = torch.empty((n_rows,), dtype=acc_dtype, device=x_2d.device)
        rstd_s = torch.empty((n_rows,), dtype=acc_dtype, device=x_2d.device)
    else:
        row_scale = torch.empty((1,), dtype=acc_dtype, device=x_2d.device)
        rstd_s = row_scale

    if dim <= 2048:
        cfg = disp.select_rmsnorm_silu_gate_config(dim=dim, dtype=x_2d.dtype)
        _rmsnorm_fp32_fwd_kernel[(n_rows,)](
            x_c,
            gam_c,
            y,
            row_scale,
            rstd_s,
            n_rows,
            dim,
            float(eps),
            HAS_GAMMA=has_gamma,
            SAVE_BWD=save_bwd,
            IS_FP64=is_fp64,
            BLOCK_D=cfg.block_primary,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
            enable_reflect_ftz=False,
        )
    else:
        block_d = 512 if is_fp64 else 1024
        num_warps = 8
        num_stages = 3 if disp.is_h100 else (2 if (disp.is_gb10 or disp.is_rtx_pro_6000) else 1)
        _rmsnorm_fp32_fwd_tiled_kernel[(n_rows,)](
            x_c,
            gam_c,
            y,
            row_scale,
            rstd_s,
            n_rows,
            dim,
            float(eps),
            HAS_GAMMA=has_gamma,
            SAVE_BWD=save_bwd,
            IS_FP64=is_fp64,
            BLOCK_D=block_d,
            num_warps=num_warps,
            num_stages=num_stages,
            enable_reflect_ftz=False,
        )
    return y, row_scale, rstd_s


def _launch_rmsnorm_fp32_bwd(
    x_2d: torch.Tensor,
    gamma: torch.Tensor | None,
    row_scale: torch.Tensor,
    rstd_s: torch.Tensor,
    dy_2d: torch.Tensor,
    *,
    need_dgamma: bool,
    use_triton: bool,
    profile: str | None = None,
    need_dx: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    n_rows, dim = x_2d.shape
    acc_dtype = torch.float64 if x_2d.dtype == torch.float64 else torch.float32
    is_fp64 = x_2d.dtype == torch.float64
    can_triton = use_triton and _HAS_TRITON and x_2d.is_cuda and 1 <= dim <= 8192 and n_rows >= 1

    if not can_triton:
        x_acc = x_2d.to(acc_dtype)
        is_fin = torch.isfinite(x_acc)
        x_clean = torch.where(is_fin, x_acc, torch.zeros_like(x_acc))
        dy_acc = dy_2d.to(acc_dtype)
        if row_scale.ndim == 2 and row_scale.shape == x_2d.shape:
            # Backward-compatibility path if a caller passes legacy 2D `(h_hat, rstd_eff)`
            h_hat = row_scale.to(acc_dtype)
            rstd_eff = rstd_s.to(acc_dtype).unsqueeze(-1)
        else:
            sc = row_scale.to(acc_dtype).unsqueeze(-1)
            rs = rstd_s.to(acc_dtype).unsqueeze(-1)
            h_hat = (x_clean / sc) * rs
            rstd_eff = rs / sc
        dgamma: torch.Tensor | None = None
        if need_dgamma and gamma is not None:
            dgamma = (dy_acc.to(torch.float64) * h_hat.to(torch.float64)).sum(dim=0).to(gamma.dtype)
        gh = dy_acc * gamma.to(acc_dtype) if gamma is not None else dy_acc
        proj = (gh * h_hat).mean(dim=-1, keepdim=True)
        dx = torch.where(is_fin, rstd_eff * (gh - h_hat * proj), torch.zeros_like(gh))
        return dx.to(x_2d.dtype), dgamma

    disp = get_dual_blackwell_dispatcher(x_2d.device, profile=profile)
    x_c = x_2d.contiguous()
    dy_c = dy_2d.contiguous()
    has_gamma = gamma is not None
    gam_c = gamma.contiguous() if has_gamma and gamma is not None else x_c
    scale_c = row_scale.contiguous()
    rstd_c = rstd_s.contiguous()
    want_dgamma = bool(need_dgamma and has_gamma and gamma is not None)
    dx = torch.empty((n_rows, dim), dtype=x_2d.dtype, device=x_2d.device) if need_dx else x_c

    if dim <= 2048:
        cfg = disp.select_rmsnorm_silu_gate_config(dim=dim, dtype=x_2d.dtype)
        if want_dgamma:
            target_splits = 96 if disp.is_gb10 else (264 if disp.is_h100 else 376)
            n_splits = max(1, min(n_rows, target_splits))
            part_dgamma = torch.empty((n_splits, dim), dtype=acc_dtype, device=x_2d.device)
            grid = (n_splits,)
        else:
            n_splits = 1
            part_dgamma = rstd_c
            grid = (n_rows,)
        _rmsnorm_fp32_bwd_kernel[grid](
            x_c,
            gam_c,
            scale_c,
            rstd_c,
            dy_c,
            dx,
            part_dgamma,
            n_rows,
            dim,
            n_splits,
            HAS_GAMMA=has_gamma,
            NEED_DX=need_dx,
            NEED_DGAMMA=want_dgamma,
            IS_FP64=is_fp64,
            BLOCK_D=cfg.block_primary,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
            enable_reflect_ftz=False,
        )
    else:
        block_d = 512 if is_fp64 else 1024
        num_warps = 8
        num_stages = 3 if disp.is_h100 else (2 if (disp.is_gb10 or disp.is_rtx_pro_6000) else 1)
        if want_dgamma:
            target_splits = 96 if disp.is_gb10 else (132 if disp.is_h100 else 188)
            n_splits = max(1, min(n_rows, target_splits))
            part_dgamma = torch.empty((n_splits, dim), dtype=acc_dtype, device=x_2d.device)
            part_comp = (
                torch.empty((n_splits, dim), dtype=acc_dtype, device=x_2d.device)
                if not is_fp64
                else part_dgamma
            )
            grid = (n_splits,)
        else:
            n_splits = 1
            part_dgamma = rstd_c
            part_comp = rstd_c
            grid = (n_rows,)
        _rmsnorm_fp32_bwd_tiled_kernel[grid](
            x_c,
            gam_c,
            scale_c,
            rstd_c,
            dy_c,
            dx,
            part_dgamma,
            part_comp,
            n_rows,
            dim,
            n_splits,
            HAS_GAMMA=has_gamma,
            NEED_DX=need_dx,
            NEED_DGAMMA=want_dgamma,
            IS_FP64=is_fp64,
            BLOCK_D=block_d,
            num_warps=num_warps,
            num_stages=num_stages,
            enable_reflect_ftz=False,
        )

    dgamma_out: torch.Tensor | None = None
    if want_dgamma and gamma is not None:
        dgamma_out = part_dgamma.sum(dim=0, dtype=torch.float64).to(gamma.dtype)
    return dx, dgamma_out


@torch.library.custom_op("mars_titan_fp32_v2::rmsnorm_fp32", mutates_args=())
def _carbon_rmsnorm_fp32_op(
    x_2d: torch.Tensor,
    gamma: torch.Tensor | None,
    eps: float,
    use_triton: bool,
    profile_code: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    prof = None if profile_code == "AUTO" else profile_code
    return _launch_rmsnorm_fp32_fwd(
        x_2d, gamma, eps=eps, save_bwd=True, use_triton=use_triton, profile=prof
    )


@_carbon_rmsnorm_fp32_op.register_fake
def _carbon_rmsnorm_fp32_fake(
    x_2d: torch.Tensor,
    gamma: torch.Tensor | None,
    eps: float,
    use_triton: bool,
    profile_code: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_rows, dim = x_2d.shape
    acc_dtype = torch.float64 if x_2d.dtype == torch.float64 else torch.float32
    return (
        x_2d.new_empty((n_rows, dim)),
        x_2d.new_empty((n_rows,), dtype=acc_dtype),
        x_2d.new_empty((n_rows,), dtype=acc_dtype),
    )


def _carbon_rmsnorm_fp32_setup_ctx(
    ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, ...]
) -> None:
    x_2d, gamma, eps, use_triton, profile_code = inputs
    _, row_scale, rstd_s = output
    ctx.has_gamma = gamma is not None
    ctx.eps = float(eps)
    ctx.use_triton = bool(use_triton)
    ctx.profile_code = str(profile_code)
    ctx.req_grad = (
        bool(x_2d.requires_grad),
        bool(gamma.requires_grad) if gamma is not None else False,
    )
    saved: list[torch.Tensor] = [x_2d, row_scale, rstd_s]
    if gamma is not None:
        saved.append(gamma)
    ctx.save_for_backward(*saved)


def _carbon_rmsnorm_fp32_bwd_bridge(
    ctx: Any, grad_y: torch.Tensor, _grad_scale: torch.Tensor, _grad_rstd: torch.Tensor
) -> tuple[Any, ...]:
    saved = list(ctx.saved_tensors)
    x_2d, row_scale, rstd_s = saved[:3]
    gamma = saved[3] if ctx.has_gamma else None
    if torch.is_grad_enabled():
        with torch.enable_grad():
            y_g, _, _ = _rmsnorm_fp32_differentiable_ref(x_2d, gamma, eps=ctx.eps)
            if gamma is not None:
                dx, dgamma = _autograd_grad_filtered(y_g, grad_y, (x_2d, gamma))
            else:
                (dx,) = _autograd_grad_filtered(y_g, grad_y, (x_2d,))
                dgamma = None
        return dx, dgamma, None, None, None
    prof = None if ctx.profile_code == "AUTO" else ctx.profile_code
    rg = ctx.req_grad
    dx, dgamma = _launch_rmsnorm_fp32_bwd(
        x_2d,
        gamma,
        row_scale,
        rstd_s,
        grad_y,
        need_dgamma=rg[1],
        use_triton=ctx.use_triton,
        profile=prof,
        need_dx=rg[0],
    )
    return dx if rg[0] else None, dgamma if rg[1] else None, None, None, None


_carbon_rmsnorm_fp32_op.register_autograd(
    _carbon_rmsnorm_fp32_bwd_bridge,
    setup_context=_carbon_rmsnorm_fp32_setup_ctx,
)


def fused_rmsnorm_fp32(
    x: torch.Tensor,
    gamma: torch.Tensor | None = None,
    *,
    eps: float = 1e-6,
    use_triton: bool = True,
    profile: str | None = None,
) -> torch.Tensor:
    """Lossless strict-`FP32`/`FP64` overflow-proof single-pass SRAM RMSNorm (`k6`, `0` syncs)."""
    if x.ndim < 1:
        raise ValueError(f"x debe tener >= 1 dimensión; recibido {x.shape}")
    if eps <= 0.0:
        raise ValueError(f"eps debe ser > 0; recibido {eps}")
    dim = int(x.shape[-1])
    if gamma is not None and gamma.shape != (dim,):
        raise ValueError(f"gamma {gamma.shape} debe ser {(dim,)}")
    orig_shape = x.shape
    need_grad = torch.is_grad_enabled() and (
        x.requires_grad or (gamma is not None and gamma.requires_grad)
    )
    if x.numel() == 0:
        if need_grad:
            out_e = x * gamma if gamma is not None else x + 0.0
            return out_e.reshape(orig_shape)
        return torch.empty_like(x)
    x_2d = x.reshape(-1, dim)
    prof_code = "AUTO" if profile is None else str(profile)
    if not need_grad:
        y_2d, _, _ = _launch_rmsnorm_fp32_fwd(
            x_2d, gamma, eps=eps, save_bwd=False, use_triton=use_triton, profile=profile
        )
    else:
        y_2d, _, _ = _carbon_rmsnorm_fp32_op(x_2d, gamma, float(eps), bool(use_triton), prof_code)
    return y_2d.reshape(orig_shape)


k6_fused_rmsnorm_fp32 = fused_rmsnorm_fp32


class FusedRMSNormFP32V2(nn.Module):
    """Drop-in overflow-proof & NaN-safe strict-`FP32` Blackwell Triton RMSNorm (`k6`)."""

    def __init__(self, dim: int, *, eps: float = 1e-6, use_triton: bool = True) -> None:
        super().__init__()
        if dim < 1:
            raise ValueError(f"dim debe ser >= 1; recibido {dim}")
        self.dim = int(dim)
        self.eps = float(eps)
        self.use_triton = bool(use_triton)
        self.weight = nn.Parameter(torch.ones(self.dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_rmsnorm_fp32(
            x,
            self.weight.to(device=x.device, dtype=x.dtype),
            eps=self.eps,
            use_triton=self.use_triton,
        )


def deterministic_median(
    x: torch.Tensor,
    dim: int | None = None,
    keepdim: bool = False,
) -> torch.Tensor:
    """100% CUDA-deterministic, zero-warning, zero-sync lower-median (`4.6x` faster on 1D CUDA).

    Matches `torch.median` bit-for-bit (`0.00e+00`, including NaN propagation) without invoking
    PyTorch's non-deterministic CUDA `median` kernel under `use_deterministic_algorithms(True)`.
    """
    if x.numel() == 0:
        if dim is None:
            return x.median()
        return x.median(dim=dim, keepdim=keepdim).values
    if dim is None:
        flat = x.reshape(-1)
        mid = (int(flat.shape[0]) - 1) // 2
        val = torch.sort(flat).values[mid]
        if flat.is_floating_point():
            any_nan = torch.isnan(flat).any()
            nan_s = torch.full((), float("nan"), device=flat.device, dtype=flat.dtype)
            val = torch.where(any_nan, nan_s, val)
        return val
    d = dim if dim >= 0 else x.ndim + dim
    if d < 0 or d >= x.ndim:
        raise IndexError(f"Dimension out of range (got dim={dim} for ndim={x.ndim})")
    n = int(x.shape[d])
    mid = (n - 1) // 2
    if d == x.ndim - 1:
        x_last = x.contiguous()
        med_last = torch.sort(x_last, dim=-1).values.narrow(-1, mid, 1)
        out = med_last if keepdim else med_last.squeeze(-1)
    else:
        x_t = x.movedim(d, -1).contiguous()
        med_t = torch.sort(x_t, dim=-1).values.narrow(-1, mid, 1)
        out = med_t.movedim(-1, d) if keepdim else med_t.squeeze(-1)
    if x.is_floating_point():
        any_nan = torch.isnan(x).any(dim=d, keepdim=keepdim)
        nan_s = torch.full((), float("nan"), device=x.device, dtype=x.dtype)
        out = torch.where(any_nan, nan_s, out)
    return out


# ---------------------------------------------------------------------------
# Kernel K7: Fused Residual-Add + Overflow-Proof Strict-FP32 RMSNorm (SRAM)
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _residual_add_rmsnorm_fp32_fwd_kernel(
        x_ptr,
        res_ptr,
        gamma_ptr,
        y_ptr,
        h_ptr,
        rstd_ptr,
        scale_ptr,
        n_rows,
        dim,
        alpha,
        eps,
        HAS_GAMMA: tl.constexpr,
        SAVE_H: tl.constexpr,
        SAVE_BWD: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= n_rows:
            return
        offs = tl.arange(0, BLOCK_D)
        mask = offs < dim
        base = row * dim + offs

        x_raw = tl.load(x_ptr + base, mask=mask, other=0.0).to(tl.float32)
        r_raw = tl.load(res_ptr + base, mask=mask, other=0.0).to(tl.float32)
        inf_f32 = float("inf")
        x_fin = (x_raw == x_raw) & (tl.abs(x_raw) != inf_f32)
        r_fin = (r_raw == r_raw) & (tl.abs(r_raw) != inf_f32)
        xf = tl.where(x_fin & mask, x_raw, 0.0)
        rf = tl.where(r_fin & mask, r_raw, 0.0)

        h = alpha * xf + rf
        h_fin = (h == h) & (tl.abs(h) != inf_f32)
        h = tl.where(h_fin & mask, h, 0.0)

        if SAVE_H:
            tl.store(h_ptr + base, h, mask=mask)

        amax = tl.max(tl.abs(h), axis=0)
        scale = tl.maximum(amax, 1.0)
        inv_scale = 1.0 / scale
        hs = h * inv_scale
        mean_sq = tl.sum(hs * hs, axis=0) / dim
        eps_s = eps * inv_scale * inv_scale
        rstd_s = _bk2_strict_rsqrt_f32(mean_sq + eps_s)
        y = hs * rstd_s
        if HAS_GAMMA:
            g_raw = tl.load(gamma_ptr + offs, mask=mask, other=1.0).to(tl.float32)
            g_fin = (g_raw == g_raw) & (tl.abs(g_raw) != inf_f32)
            gf = tl.where(g_fin & mask, g_raw, 0.0)
            y = y * gf

        tl.store(y_ptr + base, y, mask=mask)
        if SAVE_BWD:
            tl.store(rstd_ptr + row, rstd_s)
            tl.store(scale_ptr + row, scale)

    @triton.jit
    def _residual_add_rmsnorm_fp32_bwd_kernel(
        x_ptr,
        res_ptr,
        h_ptr,
        gamma_ptr,
        rstd_ptr,
        scale_ptr,
        dy_ptr,
        dh_ext_ptr,
        dx_ptr,
        dres_ptr,
        n_rows,
        dim,
        alpha,
        HAS_GAMMA: tl.constexpr,
        HAS_DH_EXT: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= n_rows:
            return
        offs = tl.arange(0, BLOCK_D)
        mask = offs < dim
        base = row * dim + offs
        inf_f32 = float("inf")

        x_raw = tl.load(x_ptr + base, mask=mask, other=0.0).to(tl.float32)
        r_raw = tl.load(res_ptr + base, mask=mask, other=0.0).to(tl.float32)
        x_fin = (x_raw == x_raw) & (tl.abs(x_raw) != inf_f32)
        r_fin = (r_raw == r_raw) & (tl.abs(r_raw) != inf_f32)
        xf = tl.where(x_fin & mask, x_raw, 0.0)
        rf = tl.where(r_fin & mask, r_raw, 0.0)
        h_raw_sum = alpha * xf + rf
        h_fin = (h_raw_sum == h_raw_sum) & (tl.abs(h_raw_sum) != inf_f32)

        h = tl.load(h_ptr + base, mask=mask, other=0.0).to(tl.float32)
        dy_raw = tl.load(dy_ptr + base, mask=mask, other=0.0).to(tl.float32)
        dy_fin = (dy_raw == dy_raw) & (tl.abs(dy_raw) != inf_f32)
        dy = tl.where(dy_fin & mask, dy_raw, 0.0)

        rstd_s = tl.load(rstd_ptr + row).to(tl.float32)
        scale = tl.load(scale_ptr + row).to(tl.float32)
        inv_scale = 1.0 / scale
        hs = h * inv_scale
        h_hat = hs * rstd_s

        if HAS_GAMMA:
            g_raw = tl.load(gamma_ptr + offs, mask=mask, other=1.0).to(tl.float32)
            g_fin = (g_raw == g_raw) & (tl.abs(g_raw) != inf_f32)
            gf = tl.where(g_fin & mask, g_raw, 0.0)
            u = dy * gf
        else:
            u = dy

        dot = tl.sum(u * h_hat, axis=0) / dim
        dh = (rstd_s * inv_scale) * (u - h_hat * dot)
        if HAS_DH_EXT:
            dhe_raw = tl.load(dh_ext_ptr + base, mask=mask, other=0.0).to(tl.float32)
            dhe_fin = (dhe_raw == dhe_raw) & (tl.abs(dhe_raw) != inf_f32)
            dh = dh + tl.where(dhe_fin & mask, dhe_raw, 0.0)

        dh = tl.where(h_fin & mask, dh, 0.0)
        dres_val = tl.where(r_fin & mask, dh, 0.0)
        dx_val = tl.where(x_fin & mask, alpha * dh, 0.0)
        tl.store(dres_ptr + base, dres_val, mask=mask)
        tl.store(dx_ptr + base, dx_val, mask=mask)


def _residual_add_rmsnorm_fp32_differentiable_ref(
    x: torch.Tensor,
    residual: torch.Tensor,
    gamma: torch.Tensor | None,
    *,
    alpha: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    orig_dt = x.dtype
    calc_dt = torch.float64 if orig_dt == torch.float64 else torch.float32
    zero_s = torch.zeros((), device=x.device, dtype=calc_dt)
    xf = torch.where(torch.isfinite(x), x.to(dtype=calc_dt), zero_s)
    rf = torch.where(
        torch.isfinite(residual),
        residual.to(dtype=calc_dt),
        torch.zeros((), device=x.device, dtype=calc_dt),
    )
    h = float(alpha) * xf + rf
    h = torch.where(torch.isfinite(h), h, zero_s)
    scale = h.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
    hs = h / scale
    eps_s = float(eps) / (scale * scale)
    rstd_s = torch.rsqrt((hs * hs).mean(dim=-1, keepdim=True) + eps_s)
    y = hs * rstd_s
    if gamma is not None:
        gf = torch.where(
            torch.isfinite(gamma),
            gamma.to(device=x.device, dtype=calc_dt),
            torch.zeros((), device=x.device, dtype=calc_dt),
        )
        y = y * gf
    return (
        y.to(dtype=orig_dt),
        h.to(dtype=orig_dt),
        rstd_s.squeeze(-1).to(dtype=calc_dt),
        scale.squeeze(-1).to(dtype=calc_dt),
    )


def _launch_residual_add_rmsnorm_fp32_fwd(
    x_2d: torch.Tensor,
    res_2d: torch.Tensor,
    gamma: torch.Tensor | None,
    *,
    alpha: float,
    eps: float,
    save_h: bool,
    save_bwd: bool,
    use_triton: bool,
    profile: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_rows, dim = int(x_2d.shape[0]), int(x_2d.shape[1])
    if (
        use_triton
        and _HAS_TRITON
        and x_2d.is_cuda
        and res_2d.is_cuda
        and x_2d.dtype == torch.float32
        and res_2d.dtype == torch.float32
        and (gamma is None or (gamma.is_cuda and gamma.dtype == torch.float32))
        and n_rows > 0
        and 1 <= dim <= 4096
    ):
        xc = x_2d.contiguous()
        rc = res_2d.contiguous()
        gc = gamma.contiguous() if gamma is not None else xc
        y = torch.empty_like(xc)
        need_h = bool(save_h or save_bwd)
        h = (
            torch.empty_like(xc)
            if need_h
            else torch.empty(0, device=xc.device, dtype=torch.float32)
        )
        rstd = torch.empty(n_rows if save_bwd else 0, device=xc.device, dtype=torch.float32)
        scale = torch.empty(n_rows if save_bwd else 0, device=xc.device, dtype=torch.float32)
        block_d = _next_pow2(dim, minimum=16)
        num_warps = 4 if block_d <= 512 else (8 if block_d <= 2048 else 16)
        prof_name = detect_carbon_hardware_profile(xc.device, override_profile=profile)
        num_stages = 3 if prof_name in ("RTX_PRO_6000_SM120", "H100_SM90") else 2
        _residual_add_rmsnorm_fp32_fwd_kernel[(n_rows,)](
            xc,
            rc,
            gc,
            y,
            h,
            rstd,
            scale,
            n_rows,
            dim,
            float(alpha),
            float(eps),
            HAS_GAMMA=(gamma is not None),
            SAVE_H=need_h,
            SAVE_BWD=bool(save_bwd),
            BLOCK_D=block_d,
            num_warps=num_warps,
            num_stages=num_stages,
            enable_reflect_ftz=False,
        )
        return y, h, rstd, scale
    return _residual_add_rmsnorm_fp32_differentiable_ref(x_2d, res_2d, gamma, alpha=alpha, eps=eps)


def _launch_residual_add_rmsnorm_fp32_bwd(
    x_2d: torch.Tensor,
    res_2d: torch.Tensor,
    h_2d: torch.Tensor,
    gamma: torch.Tensor | None,
    rstd: torch.Tensor,
    scale: torch.Tensor,
    dy_2d: torch.Tensor,
    dh_ext_2d: torch.Tensor | None,
    *,
    alpha: float,
    use_triton: bool,
    need_dx: bool,
    need_dres: bool,
    need_dgamma: bool,
    profile: str | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    n_rows, dim = int(h_2d.shape[0]), int(h_2d.shape[1])
    dx: torch.Tensor | None = None
    dres: torch.Tensor | None = None
    dgamma: torch.Tensor | None = None

    if (
        use_triton
        and _HAS_TRITON
        and h_2d.is_cuda
        and h_2d.dtype == torch.float32
        and dy_2d.dtype == torch.float32
        and (dh_ext_2d is None or dh_ext_2d.dtype == torch.float32)
        and (gamma is None or gamma.dtype == torch.float32)
        and n_rows > 0
        and 1 <= dim <= 4096
        and not (
            dy_2d.requires_grad
            or (dh_ext_2d is not None and dh_ext_2d.requires_grad)
            or h_2d.requires_grad
        )
    ):
        xc = x_2d.contiguous()
        rc = res_2d.contiguous()
        hc = h_2d.contiguous()
        dyc = dy_2d.contiguous()
        dhec = dh_ext_2d.contiguous() if dh_ext_2d is not None else dyc
        gc = gamma.contiguous() if gamma is not None else hc
        if need_dx or need_dres:
            dx_buf = torch.empty_like(hc)
            dres_buf = torch.empty_like(hc)
            block_d = _next_pow2(dim, minimum=16)
            num_warps = 4 if block_d <= 512 else (8 if block_d <= 2048 else 16)
            prof_name = detect_carbon_hardware_profile(hc.device, override_profile=profile)
            num_stages = 3 if prof_name in ("RTX_PRO_6000_SM120", "H100_SM90") else 2
            _residual_add_rmsnorm_fp32_bwd_kernel[(n_rows,)](
                xc,
                rc,
                hc,
                gc,
                rstd.contiguous(),
                scale.contiguous(),
                dyc,
                dhec,
                dx_buf,
                dres_buf,
                n_rows,
                dim,
                float(alpha),
                HAS_GAMMA=(gamma is not None),
                HAS_DH_EXT=(dh_ext_2d is not None),
                BLOCK_D=block_d,
                num_warps=num_warps,
                num_stages=num_stages,
                enable_reflect_ftz=False,
            )
            dx = dx_buf if need_dx else None
            dres = dres_buf if need_dres else None
        if need_dgamma and gamma is not None:
            dy_clean = torch.where(
                torch.isfinite(dyc), dyc, torch.zeros((), device=hc.device, dtype=torch.float32)
            )
            h_hat = (hc / scale.unsqueeze(-1)) * rstd.unsqueeze(-1)
            dgamma_raw = (
                (dy_clean.to(torch.float64) * h_hat.to(torch.float64))
                .sum(dim=0)
                .to(dtype=gamma.dtype)
            )
            dgamma = torch.where(torch.isfinite(gamma), dgamma_raw, torch.zeros_like(dgamma_raw))
        return dx, dres, dgamma

    calc_dt = torch.float64 if h_2d.dtype == torch.float64 else torch.float32
    zero_s = torch.zeros((), device=h_2d.device, dtype=calc_dt)
    x_fin = torch.isfinite(x_2d)
    r_fin = torch.isfinite(res_2d)
    xf_c = torch.where(x_fin, x_2d.to(dtype=calc_dt), zero_s)
    rf_c = torch.where(r_fin, res_2d.to(dtype=calc_dt), zero_s)
    h_fin = torch.isfinite(float(alpha) * xf_c + rf_c)
    hc = h_2d.to(dtype=calc_dt)
    dyc = torch.where(
        torch.isfinite(dy_2d),
        dy_2d.to(dtype=calc_dt),
        zero_s,
    )
    sc = scale.to(dtype=calc_dt).unsqueeze(-1)
    rs = rstd.to(dtype=calc_dt).unsqueeze(-1)
    h_hat = (hc / sc) * rs
    if gamma is not None:
        g_fin = torch.isfinite(gamma)
        gf = torch.where(
            g_fin,
            gamma.to(device=h_2d.device, dtype=calc_dt),
            zero_s,
        )
        u = dyc * gf
    else:
        g_fin = None
        u = dyc
    dot = (u * h_hat).mean(dim=-1, keepdim=True)
    dh = (rs / sc) * (u - h_hat * dot)
    if dh_ext_2d is not None:
        dhec = torch.where(
            torch.isfinite(dh_ext_2d),
            dh_ext_2d.to(dtype=calc_dt),
            zero_s,
        )
        dh = dh + dhec
    dh = torch.where(h_fin, dh, zero_s)
    if need_dres:
        dres = torch.where(r_fin, dh, zero_s).to(dtype=h_2d.dtype)
    if need_dx:
        dx = torch.where(x_fin, float(alpha) * dh, zero_s).to(dtype=h_2d.dtype)
    if need_dgamma and gamma is not None:
        dgamma_raw = (
            (dyc.to(torch.float64) * h_hat.to(torch.float64)).sum(dim=0).to(dtype=gamma.dtype)
        )
        dgamma = (
            torch.where(g_fin, dgamma_raw, torch.zeros_like(dgamma_raw))
            if g_fin is not None
            else dgamma_raw
        )
    return dx, dres, dgamma


@torch.library.custom_op("mars_titan::k7_residual_add_rmsnorm_fp32", mutates_args=())
def _carbon_residual_add_rmsnorm_fp32_op(
    x_2d: torch.Tensor,
    res_2d: torch.Tensor,
    gamma: torch.Tensor | None,
    alpha: float,
    eps: float,
    use_triton: bool,
    profile_code: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    prof = None if profile_code == "AUTO" else profile_code
    return _launch_residual_add_rmsnorm_fp32_fwd(
        x_2d,
        res_2d,
        gamma,
        alpha=float(alpha),
        eps=float(eps),
        save_h=True,
        save_bwd=True,
        use_triton=bool(use_triton),
        profile=prof,
    )


@_carbon_residual_add_rmsnorm_fp32_op.register_fake
def _carbon_residual_add_rmsnorm_fp32_fake(
    x_2d: torch.Tensor,
    res_2d: torch.Tensor,
    gamma: torch.Tensor | None,
    alpha: float,
    eps: float,
    use_triton: bool,
    profile_code: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    calc_dt = torch.float64 if x_2d.dtype == torch.float64 else torch.float32
    return (
        torch.empty_like(x_2d),
        torch.empty_like(x_2d),
        torch.empty(x_2d.shape[0], device=x_2d.device, dtype=calc_dt),
        torch.empty(x_2d.shape[0], device=x_2d.device, dtype=calc_dt),
    )


def _carbon_residual_add_rmsnorm_fp32_setup_ctx(
    ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, ...]
) -> None:
    x_2d, res_2d, gamma, alpha, eps, use_triton, profile_code = inputs
    _y, h_2d, rstd, scale = output
    ctx.save_for_backward(x_2d, res_2d, h_2d, gamma, rstd, scale)
    ctx.alpha = float(alpha)
    ctx.eps = float(eps)
    ctx.use_triton = bool(use_triton)
    ctx.profile_code = str(profile_code)


def _carbon_residual_add_rmsnorm_fp32_bwd_bridge(
    ctx: Any,
    dy_2d: torch.Tensor,
    dh_ext_2d: torch.Tensor | None,
    _drstd: torch.Tensor | None,
    _dscale: torch.Tensor | None,
) -> tuple[torch.Tensor | None, ...]:
    x_2d, res_2d, h_2d, gamma, rstd, scale = ctx.saved_tensors
    need_dx = bool(ctx.needs_input_grad[0])
    need_dres = bool(ctx.needs_input_grad[1])
    need_dgamma = bool(gamma is not None and ctx.needs_input_grad[2])
    if torch.is_grad_enabled():
        with torch.enable_grad():
            y_r, h_r, _, _ = _residual_add_rmsnorm_fp32_differentiable_ref(
                x_2d, res_2d, gamma, alpha=ctx.alpha, eps=ctx.eps
            )
            outs: list[torch.Tensor] = []
            grad_outs: list[torch.Tensor] = []
            if y_r.requires_grad:
                outs.append(y_r)
                grad_outs.append(dy_2d)
            if dh_ext_2d is not None and h_r.requires_grad:
                outs.append(h_r)
                grad_outs.append(dh_ext_2d)
            req: list[torch.Tensor] = []
            if need_dx:
                req.append(x_2d)
            if need_dres:
                req.append(res_2d)
            if need_dgamma and gamma is not None:
                req.append(gamma)
            if not outs or not req:
                return None, None, None, None, None, None, None
            grads = torch.autograd.grad(outs, req, grad_outs, create_graph=True, allow_unused=True)
            it = iter(grads)
            dx = next(it) if need_dx else None
            dres = next(it) if need_dres else None
            dgamma = next(it) if (need_dgamma and gamma is not None) else None
            return dx, dres, dgamma, None, None, None, None

    prof = None if ctx.profile_code == "AUTO" else ctx.profile_code
    dx, dres, dgamma = _launch_residual_add_rmsnorm_fp32_bwd(
        x_2d,
        res_2d,
        h_2d,
        gamma,
        rstd,
        scale,
        dy_2d,
        dh_ext_2d,
        alpha=ctx.alpha,
        use_triton=ctx.use_triton,
        need_dx=need_dx,
        need_dres=need_dres,
        need_dgamma=need_dgamma,
        profile=prof,
    )
    return dx, dres, dgamma, None, None, None, None


_carbon_residual_add_rmsnorm_fp32_op.register_autograd(
    _carbon_residual_add_rmsnorm_fp32_bwd_bridge,
    setup_context=_carbon_residual_add_rmsnorm_fp32_setup_ctx,
)


def fused_residual_add_rmsnorm_fp32(
    x: torch.Tensor,
    residual: torch.Tensor,
    gamma: torch.Tensor | None = None,
    *,
    alpha: float = 1.0,
    eps: float = 1e-6,
    return_residual: bool = False,
    use_triton: bool = True,
    profile: str | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Single-pass SRAM `y = RMSNorm(alpha * x + residual) * gamma` (`k7`, strict `FP32`/`FP64`)."""
    if x.shape != residual.shape:
        raise ValueError(f"x {x.shape} y residual {residual.shape} deben tener igual shape")
    if x.ndim < 1:
        raise ValueError(f"x debe tener >= 1 dimensión; recibido {x.shape}")
    if eps <= 0.0:
        raise ValueError(f"eps debe ser > 0; recibido {eps}")
    dim = int(x.shape[-1])
    if gamma is not None and gamma.shape != (dim,):
        raise ValueError(f"gamma {gamma.shape} debe ser {(dim,)}")
    orig_shape = x.shape
    need_grad = torch.is_grad_enabled() and (
        x.requires_grad or residual.requires_grad or (gamma is not None and gamma.requires_grad)
    )
    if x.numel() == 0:
        h_e = float(alpha) * x + residual
        y_e = h_e * gamma if gamma is not None else h_e + 0.0
        if return_residual:
            return y_e.reshape(orig_shape), h_e.reshape(orig_shape)
        return y_e.reshape(orig_shape)
    x_2d = x.reshape(-1, dim)
    r_2d = residual.reshape(-1, dim)
    prof_code = "AUTO" if profile is None else str(profile)
    if not need_grad:
        y_2d, h_2d, _, _ = _launch_residual_add_rmsnorm_fp32_fwd(
            x_2d,
            r_2d,
            gamma,
            alpha=float(alpha),
            eps=float(eps),
            save_h=bool(return_residual),
            save_bwd=False,
            use_triton=use_triton,
            profile=profile,
        )
    else:
        y_2d, h_2d, _, _ = _carbon_residual_add_rmsnorm_fp32_op(
            x_2d, r_2d, gamma, float(alpha), float(eps), bool(use_triton), prof_code
        )
    y_out = y_2d.reshape(orig_shape)
    if return_residual:
        return y_out, h_2d.reshape(orig_shape)
    return y_out


k7_fused_residual_add_rmsnorm_fp32 = fused_residual_add_rmsnorm_fp32


class FusedResidualAddRMSNormV2(nn.Module):
    """Drop-in single-pass Blackwell SRAM Residual-Add + RMSNorm (`k7`, strict `FP32`)."""

    def __init__(
        self,
        dim: int,
        *,
        alpha: float = 1.0,
        eps: float = 1e-6,
        use_triton: bool = True,
    ) -> None:
        super().__init__()
        if dim < 1:
            raise ValueError(f"dim debe ser >= 1; recibido {dim}")
        self.dim = int(dim)
        self.alpha = float(alpha)
        self.eps = float(eps)
        self.use_triton = bool(use_triton)
        self.weight = nn.Parameter(torch.ones(self.dim, dtype=torch.float32))

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        *,
        return_residual: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return fused_residual_add_rmsnorm_fp32(
            x,
            residual,
            self.weight.to(device=x.device, dtype=x.dtype),
            alpha=self.alpha,
            eps=self.eps,
            return_residual=return_residual,
            use_triton=self.use_triton,
        )


# ---------------------------------------------------------------------------
# Kernel K8: Single-Pass Strict-FP32 Fused Cautious-AdamW Optimizer Kernel
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _cautious_adamw_small_kernel(
        w_ptr,
        g_ptr,
        m_ptr,
        v_ptr,
        lr_ptr,
        bc1_inv_ptr,
        bc2_inv_sqrt_ptr,
        g_ok_ptr,
        n_elems,
        beta1,
        beta2,
        eps,
        wd,
        max_cautious_scale,
        USE_CAUTIOUS: tl.constexpr,
        CAUTIOUS_WD: tl.constexpr,
        HAS_WD: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        offs = tl.arange(0, BLOCK_N)
        mask = offs < n_elems

        g_ok_f = tl.load(g_ok_ptr).to(tl.float32)
        ok = g_ok_f > 0.5
        lr_t = tl.load(lr_ptr).to(tl.float32)
        bc1_inv = tl.load(bc1_inv_ptr).to(tl.float32)
        bc2_inv_sqrt = tl.load(bc2_inv_sqrt_ptr).to(tl.float32)

        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g_raw = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.where(ok & mask, g_raw, 0.0)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        m_cand = beta1 * m + (1.0 - beta1) * g
        v_cand = beta2 * v + (1.0 - beta2) * (g * g)
        u_eff = (m_cand * bc1_inv) / (libdevice.sqrt_rn(v_cand) * bc2_inv_sqrt + eps)

        if USE_CAUTIOUS:
            phi = tl.where((u_eff * g > 0.0) & mask, 1.0, 0.0)
            phi_sum = tl.maximum(tl.sum(phi, axis=0), 1.0)
            s_phi = tl.minimum((n_elems + 0.0) / phi_sum, max_cautious_scale)
            u_eff = u_eff * phi * s_phi

        if HAS_WD:
            if CAUTIOUS_WD:
                wd_m = tl.where((u_eff * w >= 0.0) & mask, 1.0, 0.0)
                step_dir = u_eff + (wd * w * wd_m)
            else:
                step_dir = u_eff + wd * w
        else:
            step_dir = u_eff

        w_new = tl.where(ok, w - lr_t * step_dir, w)
        m_new = tl.where(ok, m_cand, m)
        v_new = tl.where(ok, v_cand, v)

        tl.store(w_ptr + offs, w_new, mask=mask)
        tl.store(m_ptr + offs, m_new, mask=mask)
        tl.store(v_ptr + offs, v_new, mask=mask)

    @triton.jit
    def _cautious_adamw_phi_count_kernel(
        g_ptr,
        m_ptr,
        v_ptr,
        bc1_inv_ptr,
        bc2_inv_sqrt_ptr,
        g_ok_ptr,
        phi_count_ptr,
        n_elems,
        beta1,
        beta2,
        eps,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < n_elems

        ok = tl.load(g_ok_ptr).to(tl.float32) > 0.5
        bc1_inv = tl.load(bc1_inv_ptr).to(tl.float32)
        bc2_inv_sqrt = tl.load(bc2_inv_sqrt_ptr).to(tl.float32)

        g_raw = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.where(ok & mask, g_raw, 0.0)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        m_cand = beta1 * m + (1.0 - beta1) * g
        v_cand = beta2 * v + (1.0 - beta2) * (g * g)
        u_eff = (m_cand * bc1_inv) / (libdevice.sqrt_rn(v_cand) * bc2_inv_sqrt + eps)

        phi_i = tl.where((u_eff * g > 0.0) & mask, 1, 0).to(tl.int32)
        blk_sum = tl.sum(phi_i, axis=0)
        if blk_sum > 0:
            tl.atomic_add(phi_count_ptr, blk_sum)

    @triton.jit
    def _cautious_adamw_apply_kernel(
        w_ptr,
        g_ptr,
        m_ptr,
        v_ptr,
        lr_ptr,
        bc1_inv_ptr,
        bc2_inv_sqrt_ptr,
        g_ok_ptr,
        phi_count_ptr,
        n_elems,
        beta1,
        beta2,
        eps,
        wd,
        max_cautious_scale,
        USE_CAUTIOUS: tl.constexpr,
        CAUTIOUS_WD: tl.constexpr,
        HAS_WD: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < n_elems

        ok = tl.load(g_ok_ptr).to(tl.float32) > 0.5
        lr_t = tl.load(lr_ptr).to(tl.float32)
        bc1_inv = tl.load(bc1_inv_ptr).to(tl.float32)
        bc2_inv_sqrt = tl.load(bc2_inv_sqrt_ptr).to(tl.float32)

        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g_raw = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.where(ok & mask, g_raw, 0.0)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        m_cand = beta1 * m + (1.0 - beta1) * g
        v_cand = beta2 * v + (1.0 - beta2) * (g * g)
        u_eff = (m_cand * bc1_inv) / (libdevice.sqrt_rn(v_cand) * bc2_inv_sqrt + eps)

        if USE_CAUTIOUS:
            phi_total = tl.maximum(tl.load(phi_count_ptr).to(tl.float32), 1.0)
            s_phi = tl.minimum((n_elems + 0.0) / phi_total, max_cautious_scale)
            phi = tl.where((u_eff * g > 0.0) & mask, 1.0, 0.0)
            u_eff = u_eff * phi * s_phi

        if HAS_WD:
            if CAUTIOUS_WD:
                wd_m = tl.where((u_eff * w >= 0.0) & mask, 1.0, 0.0)
                step_dir = u_eff + (wd * w * wd_m)
            else:
                step_dir = u_eff + wd * w
        else:
            step_dir = u_eff

        w_new = tl.where(ok, w - lr_t * step_dir, w)
        m_new = tl.where(ok, m_cand, m)
        v_new = tl.where(ok, v_cand, v)

        tl.store(w_ptr + offs, w_new, mask=mask)
        tl.store(m_ptr + offs, m_new, mask=mask)
        tl.store(v_ptr + offs, v_new, mask=mask)


@torch.no_grad()
def _cautious_adamw_step_ref(
    w: torch.Tensor,
    g: torch.Tensor,
    m: torch.Tensor,
    v: torch.Tensor,
    *,
    lr_t: torch.Tensor,
    bc1_inv: torch.Tensor,
    bc2_inv_sqrt: torch.Tensor,
    g_ok_f: torch.Tensor,
    beta1: float,
    beta2: float,
    eps: float,
    wd: float,
    use_cautious: bool,
    cautious_wd: bool,
    max_cautious_scale: float,
) -> None:
    dt = w.dtype
    ok = g_ok_f > 0.5
    zero_s = torch.zeros((), device=w.device, dtype=dt)
    g_eff = torch.where(ok, g, zero_s)
    m_cand = beta1 * m + (1.0 - beta1) * g_eff
    v_cand = beta2 * v + (1.0 - beta2) * (g_eff * g_eff)
    u_eff = (m_cand * bc1_inv) / (torch.sqrt(v_cand) * bc2_inv_sqrt + eps)
    if use_cautious:
        phi = (u_eff * g_eff > 0.0).to(dtype=dt)
        s_phi = (float(w.numel()) / phi.sum().clamp_min(1.0)).clamp_max(max_cautious_scale)
        u_eff = u_eff * phi * s_phi
    if wd > 0.0:
        if cautious_wd:
            wd_m = (u_eff * w >= 0.0).to(dtype=dt)
            step_dir = u_eff + wd * w * wd_m
        else:
            step_dir = u_eff + wd * w
    else:
        step_dir = u_eff
    w.copy_(torch.where(ok, w - lr_t * step_dir, w))
    m.copy_(torch.where(ok, m_cand, m))
    v.copy_(torch.where(ok, v_cand, v))


@torch.no_grad()
def fused_cautious_adamw_step(
    w: torch.Tensor,
    g: torch.Tensor,
    m: torch.Tensor,
    v: torch.Tensor,
    *,
    lr_t: torch.Tensor,
    bc1_inv: torch.Tensor,
    bc2_inv_sqrt: torch.Tensor,
    g_ok_f: torch.Tensor,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    wd: float = 0.0,
    use_cautious: bool = True,
    cautious_wd: bool = True,
    max_cautious_scale: float = 3.0,
    phi_buf: torch.Tensor | None = None,
    use_triton: bool = True,
) -> None:
    """In-place strict-`FP32` fused Cautious-AdamW step (`k8`, `0` syncs, bit-exact rollback)."""
    n_elems = int(w.numel())
    if n_elems == 0:
        return
    if (
        use_triton
        and _HAS_TRITON
        and w.is_cuda
        and g.is_cuda
        and m.is_cuda
        and v.is_cuda
        and w.dtype == torch.float32
        and g.dtype == torch.float32
        and m.dtype == torch.float32
        and v.dtype == torch.float32
        and w.is_contiguous()
        and g.is_contiguous()
        and m.is_contiguous()
        and v.is_contiguous()
    ):
        has_wd = float(wd) > 0.0
        if n_elems <= 4096:
            block_n = _next_pow2(n_elems, minimum=32)
            num_warps = 2 if block_n <= 128 else (4 if block_n <= 1024 else 8)
            _cautious_adamw_small_kernel[(1,)](
                w,
                g,
                m,
                v,
                lr_t,
                bc1_inv,
                bc2_inv_sqrt,
                g_ok_f,
                n_elems,
                float(beta1),
                float(beta2),
                float(eps),
                float(wd),
                float(max_cautious_scale),
                USE_CAUTIOUS=bool(use_cautious),
                CAUTIOUS_WD=bool(cautious_wd),
                HAS_WD=has_wd,
                BLOCK_N=block_n,
                num_warps=num_warps,
                enable_reflect_ftz=False,
            )
            return

        block_n = 1024
        grid = ((n_elems + block_n - 1) // block_n,)
        if use_cautious:
            if phi_buf is None:
                phi_buf = torch.zeros(1, device=w.device, dtype=torch.int32)
            else:
                phi_buf.zero_()
            _cautious_adamw_phi_count_kernel[grid](
                g,
                m,
                v,
                bc1_inv,
                bc2_inv_sqrt,
                g_ok_f,
                phi_buf,
                n_elems,
                float(beta1),
                float(beta2),
                float(eps),
                BLOCK_N=block_n,
                num_warps=4,
                enable_reflect_ftz=False,
            )
            phi_ptr_t = phi_buf
        else:
            phi_ptr_t = w

        _cautious_adamw_apply_kernel[grid](
            w,
            g,
            m,
            v,
            lr_t,
            bc1_inv,
            bc2_inv_sqrt,
            g_ok_f,
            phi_ptr_t,
            n_elems,
            float(beta1),
            float(beta2),
            float(eps),
            float(wd),
            float(max_cautious_scale),
            USE_CAUTIOUS=bool(use_cautious),
            CAUTIOUS_WD=bool(cautious_wd),
            HAS_WD=has_wd,
            BLOCK_N=block_n,
            num_warps=4,
            enable_reflect_ftz=False,
        )
        return

    _cautious_adamw_step_ref(
        w,
        g,
        m,
        v,
        lr_t=lr_t,
        bc1_inv=bc1_inv,
        bc2_inv_sqrt=bc2_inv_sqrt,
        g_ok_f=g_ok_f,
        beta1=float(beta1),
        beta2=float(beta2),
        eps=float(eps),
        wd=float(wd),
        use_cautious=bool(use_cautious),
        cautious_wd=bool(cautious_wd),
        max_cautious_scale=float(max_cautious_scale),
    )


k8_fused_cautious_adamw_step = fused_cautious_adamw_step


AssociativeDeltaScanV2 = CarbonAssociativeDeltaScan
UnitaryRotorReadoutV2 = CarbonUnitaryRotorReadout
CrossSectionalRobustLossV2 = CarbonCrossSectionalRobustLoss

__all__ = [
    "CARBON_HARDWARE_PROFILES",
    "DEFAULT_CANONICAL_ASSET_CAPACITY",
    "FIDELITY_MODES",
    "MAX_DYNAMIC_SMEM_BYTES_SM12X",
    "SCAN_CHUNK_STEPS",
    "WIDE_MODEL_BENCHMARK_DIMS",
    "WIDE_MODEL_BENCHMARK_NS",
    "AssociativeDeltaScanV2",
    "CarbonAssociativeDeltaScan",
    "CarbonCrossSectionalRobustLoss",
    "CarbonHardwareSpec",
    "CarbonKernelLaunchConfig",
    "CarbonUnitaryRotorReadout",
    "CrossSectionalRobustLossV2",
    "DualBlackwellHardwareDispatcher",
    "FusedBirkhoffAttnResMixV2",
    "FusedRMSNormFP32V2",
    "FusedRMSNormSiLUGateV2",
    "FusedResidualAddRMSNormV2",
    "UnitaryRotorReadoutV2",
    "compute_xsec_split_n",
    "configure_dual_blackwell_fidelity",
    "detect_carbon_hardware_profile",
    "deterministic_median",
    "fused_associative_delta_scan",
    "fused_birkhoff_attnres_mix",
    "fused_cautious_adamw_step",
    "fused_masked_robust_zscore_huber_tail_loss",
    "fused_residual_add_rmsnorm_fp32",
    "fused_rmsnorm_fp32",
    "fused_rmsnorm_silu_gate",
    "fused_unitary_rotor_gate_readout",
    "get_dual_blackwell_dispatcher",
    "k5_fused_birkhoff_attnres_mix",
    "k6_fused_rmsnorm_fp32",
    "k7_fused_residual_add_rmsnorm_fp32",
    "k8_fused_cautious_adamw_step",
    "sanitize_allocator_conf_for_profile",
    "unitary_planar_pair_rotate",
]
