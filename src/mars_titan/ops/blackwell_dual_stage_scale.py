"""Dual-Stage Blackwell Scale-Up Gate, Exact IEEE-754 FP32 VRAM Planner & Resume Sync Engine.

Unifies Stage-1 local validation (**RTX 5050 Laptop `sm_120`, 8 GiB WDDM2**) and Stage-2 cloud
production (**Google Colab G4 `1× RTX PRO 6000 sm_120` 96 GiB**, **GCP G4 `g4-standard-48` 1×
96 GiB**, **GCP G4 `g4-standard-96` 2× 192 GiB**, and contingency **GCP A4 `1× B200 sm_100`
180 GiB HBM3e**) under a single fail-closed contract:

1. **Strict Blackwell-Only Hardware Gate + Pre-Step-0 Zero-FTZ PTX Gate**:
   Accepts ONLY verified Blackwell targets (`sm_120_rtx5050`, `sm_120`, `sm_100`, plus archived
   `sm_121`). Hard-aborts on Hopper (`H100`/`H200`), Ada (`L4`/`L40`/`RTX 40xx`), Ampere
   (`A100`/`A10`/`A40`/`RTX 30xx`), Turing (`T4`), Volta (`V100`), unverified consumer `sm_120`
   SKUs (`RTX 5060..5090`), or silent CPU fallback. Enforces `test_strict_fp32_ptx_gate.py`
   before step 0.
2. **Exact Byte-for-Byte IEEE-754 FP32 VRAM Accounting (`500M` / `1B` / `4B+`, `F1..F5`)**:
   Computes exact `fractions.Fraction` byte budgets (trainable weights `4 B/p`, FP32 grads `4 B/p`,
   optimizer states `12–28 B/p`, BEMA DDR5 offload `8 B/p` + `64 MiB` pinned ring on discrete GPUs
   only, frozen/shadowed buffers `4 B/p`, checkpointed activations, allocator workspace, and
   3-mode profiler overhead) across WDDM2 RTX 5050 (`5.40 GiB`), `1×`/`2×` RTX PRO 6000
   (`84 GiB/GPU`), and `B200` (`160 GiB`), with automatic `100%` IEEE-754 FP32 sharding/offload.
3. **Deterministic FP32 `1×` vs `2×` RTX PRO 6000 DDP & Grad-Accumulation Parity**:
   Verifies `world_size * micro_batch * grad_accum` invariance across `1×` and `2×` GPUs and
   emits deterministic FP32 NCCL/cuBLAS runtime settings (`NVIDIA_TF32_OVERRIDE=0`,
   `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `NCCL_ALGO=Ring`, `TORCH_NCCL_BLOCKING_WAIT=1`).
4. **Zero-Loss V15 Capability Parity Matrix**:
   Guarantees ALL `5` families (`F1..F5`), BOTH datasets (`DS1 1926+` + `DS2 2000+`), ALL markets
   (`US`, `CN`, `CRYPTO`), ALL `12` horizons (`1m..1y + H_O2O`), ALL `5` modalities, `SSL+SFT+RL`,
   and the `3`-mode Extreme Profiler (`off` / `lightweight` / `extreme`) survive scale-up intact.
5. **Disconnect-Immune Resumable Checkpointing & Sealed `rclone`/GCS Sync**:
   Writes atomic `.sha256` sidecars + `resume_manifest.json` + `_SYNC_OK.json` and fail-closed
   excludes Mode B (`< 2024-01-01Z` seal) AND all credential/secret patterns on Drive (`rclone`)
   and GCS (`gcloud storage` / `gsutil`).
"""

from __future__ import annotations

import ast
import datetime as dt
import fnmatch
import hashlib
import json
import os
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, NoReturn

import torch

from mars_titan.ops.blackwell_async_concurrency import (
    BEMA_OFFLOAD_OPTIMIZER_MODES,
    BEMA_OFFLOAD_PINNED_RING_BYTES,
    OPTIMIZER_STATE_BYTES_PER_PARAM,
    V15_FULLSTACK_FAMILY_PARAM_SPECS,
    ShardingMode,
    exact_v15_fullstack_param_count,
)
from mars_titan.ops.blackwell_fp32_profile import (
    BLACKWELL_ONLY_HARDWARE_TARGETS,
    HardwareTarget,
    UnsupportedHardwareError,
    assert_blackwell_hardware_only,
    build_inductor_cache_key,
)
from mars_titan.v15.contracts.mode_a_allowlist import assert_mode_a_path_tokens_safe
from mars_titan.v15.contracts.types import SealViolationError

__all__ = [
    "CANONICAL_DATASETS",
    "CANONICAL_FAMILIES",
    "CANONICAL_HORIZONS",
    "CANONICAL_MARKETS",
    "CANONICAL_MODALITIES",
    "CANONICAL_PIPELINE_PHASES",
    "DUAL_STAGE_HARDWARE_TIERS",
    "FORBIDDEN_NON_BLACKWELL_PATTERNS",
    "MODE_B_FORBIDDEN_EXCLUDES",
    "PROFILER_OVERHEAD_BYTES",
    "SCALE_PRESET_TARGET_PARAMS",
    "SECRETS_FORBIDDEN_EXCLUDES",
    "VALID_PROFILER_MODES",
    "VALID_TRAINER_FLAG_FAMILIES",
    "DDPParityVerdict",
    "DualStageHardwareTier",
    "DualStageHardwareVerdict",
    "DualStageSyncFilter",
    "DualStageVRAMPlan",
    "JobResumeInspection",
    "ProfilerMode",
    "ResumeManifestVerification",
    "ScalePreset",
    "UnsupportedTrainerFlagError",
    "V15FullStackCapabilities",
    "ZeroFTZPreflightResult",
    "assert_zero_dropped_capabilities",
    "auto_select_dual_stage_fp32_plan",
    "build_deterministic_fp32_ddp_env",
    "build_gcs_sync_command",
    "build_rclone_sync_command",
    "build_resume_manifest",
    "build_zero_loss_trainer_flags",
    "can_safely_unassign_runtime",
    "compute_2x_equivalent_grad_accum",
    "inspect_job_resume_state",
    "inspect_trainer_supported_flags",
    "plan_dual_stage_fp32_vram",
    "resolve_dual_stage_tier",
    "run_zero_ftz_preflight_gate",
    "simulate_fp32_grad_accum_vs_ddp_parity",
    "solve_width_for_target_params",
    "validate_dual_stage_blackwell_hardware",
    "validate_trainer_flags_supported",
    "verify_ddp_effective_batch_parity",
    "verify_resume_manifest",
    "write_sync_ok_marker",
]

ProfilerMode = Literal["off", "lightweight", "extreme"]
ScalePreset = Literal["stage1_d128", "stage1_d256", "stage1_d512", "500m", "1b", "4b"]

_BYTES_PER_MIB: int = 1024**2
_BYTES_PER_GIB: int = 1024**3

CANONICAL_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")
VALID_TRAINER_FLAG_FAMILIES: tuple[str, ...] = (*CANONICAL_FAMILIES, "OMNI_5FAM")
CANONICAL_DATASETS: tuple[str, ...] = ("ds1", "ds2", "dual")
CANONICAL_MARKETS: tuple[str, ...] = ("US", "CN", "CRYPTO")
CANONICAL_HORIZONS: tuple[str, ...] = (
    "1m",
    "5m",
    "15m",
    "30m",
    "1h",
    "1d",
    "1w",
    "1mo",
    "3mo",
    "6mo",
    "1y",
    "H_O2O",
)
CANONICAL_MODALITIES: tuple[str, ...] = (
    "ohlcv_microstructure",
    "macro_pit_fundamentals",
    "cross_asset_graph",
    "news_sentiment",
    "intraday_trajectory",
)
CANONICAL_PIPELINE_PHASES: tuple[str, ...] = ("ssl_jepa", "sft_core", "posttrain_sft_rl")
VALID_PROFILER_MODES: tuple[ProfilerMode, ...] = ("off", "lightweight", "extreme")

PROFILER_OVERHEAD_BYTES: Mapping[ProfilerMode, int] = MappingProxyType(
    {
        "off": 0,
        "lightweight": 16 * _BYTES_PER_MIB,
        "extreme": 128 * _BYTES_PER_MIB,
    }
)

SCALE_PRESET_TARGET_PARAMS: Mapping[ScalePreset, int | None] = MappingProxyType(
    {
        "stage1_d128": None,
        "stage1_d256": None,
        "stage1_d512": None,
        "500m": 500_000_000,
        "1b": 1_000_000_000,
        "4b": 4_000_000_000,
    }
)

_FIXED_STAGE1_WIDTHS: Mapping[str, int] = MappingProxyType(
    {
        "stage1_d128": 128,
        "stage1_d256": 256,
        "stage1_d512": 512,
    }
)

FORBIDDEN_NON_BLACKWELL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bh100\b|\bh200\b|\bgh200\b|\bsm_90\b|\bhopper\b", re.IGNORECASE),
    re.compile(r"\ba100\b|\ba10g?\b|\ba30\b|\ba40\b|\bsm_80\b|\bsm_86\b|\bampere\b", re.IGNORECASE),
    re.compile(
        r"\bl4\b|\bl40s?\b|\bsm_89\b|\bada\b|\brtx[\s_-]*40\d{2}\b|\brtx[\s_-]*30\d{2}\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bt4\b|\bsm_75\b|\bturing\b|\bv100\b|\bp100\b|\bsm_70\b|\bvolta\b", re.IGNORECASE),
    re.compile(r"\brtx[\s_-]*50(?:60|70|80|90)\b|\b50(?:60|70|80|90)\b", re.IGNORECASE),
)

MODE_B_FORBIDDEN_EXCLUDES: tuple[str, ...] = (
    "*holdout_2024*",
    "*holdout*",
    "*modeB*",
    "*mode_b*",
    "*mode-b*",
    "*2024*",
    "*2025*",
    "*2026*",
)

SECRETS_FORBIDDEN_EXCLUDES: tuple[str, ...] = (
    ".env",
    ".env.*",
    "*.env",
    "*.key",
    "*.pem",
    "*.p12",
    "*.pfx",
    "*.p8",
    "*secret*",
    "*secrets*",
    "*token*",
    "*credentials*",
    "rclone.conf",
    "id_rsa*",
    "id_ed25519*",
    ".netrc",
    "*.netrc",
    "*service_account*.json",
    "*service-account*",
    "*api_key*",
    "*apikey*",
)


@dataclass(frozen=True, slots=True)
class DualStageHardwareTier:
    """Immutable physical & operational specification for each allowed Blackwell tier."""

    tier_id: str
    target: HardwareTarget
    display_name: str
    stage: str
    num_gpus: int
    phys_vram_gib_per_gpu: Fraction
    usable_vram_gib_per_gpu: Fraction
    native_linux_usable_vram_gib_per_gpu: Fraction
    usable_host_ram_gib: Fraction
    sms_per_gpu: int
    cuda_arch_list: str
    is_unified_memory: bool
    bema_cpu_offload_allowed: bool
    mps_allowed: bool
    max_parallel_workers: int
    is_archived_reference: bool = False

    @property
    def aggregate_phys_vram_gib(self) -> Fraction:
        return self.phys_vram_gib_per_gpu * self.num_gpus

    @property
    def aggregate_usable_vram_gib(self) -> Fraction:
        return self.usable_vram_gib_per_gpu * self.num_gpus


DUAL_STAGE_HARDWARE_TIERS: Mapping[str, DualStageHardwareTier] = MappingProxyType(
    {
        "rtx_5050_8gb_wddm2": DualStageHardwareTier(
            tier_id="rtx_5050_8gb_wddm2",
            target="sm_120_rtx5050",
            display_name="NVIDIA GeForce RTX 5050 Laptop GPU (8 GiB WDDM2/WSL2)",
            stage="stage1_local_validation",
            num_gpus=1,
            phys_vram_gib_per_gpu=Fraction(8, 1),
            # Empirical WSL2 WDDM2 headroom cap (~5.40 GiB; avoids silent 10-50x host paging).
            usable_vram_gib_per_gpu=Fraction(27, 5),
            native_linux_usable_vram_gib_per_gpu=Fraction(13, 2),
            usable_host_ram_gib=Fraction(24, 1),
            sms_per_gpu=20,
            cuda_arch_list="12.0",
            is_unified_memory=False,
            bema_cpu_offload_allowed=True,
            mps_allowed=False,
            max_parallel_workers=1,
        ),
        "colab_g4_1x_rtx_pro_6000_96gb": DualStageHardwareTier(
            tier_id="colab_g4_1x_rtx_pro_6000_96gb",
            target="sm_120",
            display_name="Google Colab G4 (1x NVIDIA RTX PRO 6000 Blackwell 96 GiB)",
            stage="stage2_colab_g4",
            num_gpus=1,
            phys_vram_gib_per_gpu=Fraction(96, 1),
            usable_vram_gib_per_gpu=Fraction(84, 1),
            native_linux_usable_vram_gib_per_gpu=Fraction(84, 1),
            usable_host_ram_gib=Fraction(160, 1),
            sms_per_gpu=188,
            cuda_arch_list="12.0",
            is_unified_memory=False,
            bema_cpu_offload_allowed=True,
            mps_allowed=True,
            max_parallel_workers=2,
        ),
        "gcp_g4_1x_rtx_pro_6000_96gb": DualStageHardwareTier(
            tier_id="gcp_g4_1x_rtx_pro_6000_96gb",
            target="sm_120",
            display_name="GCP g4-standard-48 (1x NVIDIA RTX PRO 6000 Blackwell 96 GiB)",
            stage="stage2_gcp_g4_48",
            num_gpus=1,
            phys_vram_gib_per_gpu=Fraction(96, 1),
            usable_vram_gib_per_gpu=Fraction(84, 1),
            native_linux_usable_vram_gib_per_gpu=Fraction(84, 1),
            usable_host_ram_gib=Fraction(160, 1),
            sms_per_gpu=188,
            cuda_arch_list="12.0",
            is_unified_memory=False,
            bema_cpu_offload_allowed=True,
            mps_allowed=True,
            max_parallel_workers=2,
        ),
        "gcp_g4_2x_rtx_pro_6000_192gb": DualStageHardwareTier(
            tier_id="gcp_g4_2x_rtx_pro_6000_192gb",
            target="sm_120",
            display_name="GCP g4-standard-96 (2x NVIDIA RTX PRO 6000 Blackwell 192 GiB)",
            stage="stage2_gcp_g4_96",
            num_gpus=2,
            phys_vram_gib_per_gpu=Fraction(96, 1),
            usable_vram_gib_per_gpu=Fraction(84, 1),
            native_linux_usable_vram_gib_per_gpu=Fraction(84, 1),
            usable_host_ram_gib=Fraction(320, 1),
            sms_per_gpu=188,
            cuda_arch_list="12.0",
            is_unified_memory=False,
            bema_cpu_offload_allowed=True,
            mps_allowed=True,
            max_parallel_workers=4,
        ),
        "gcp_a4_1x_b200_180gb": DualStageHardwareTier(
            tier_id="gcp_a4_1x_b200_180gb",
            target="sm_100",
            display_name="GCP A4 Contingency (1x NVIDIA B200 180 GiB HBM3e)",
            stage="stage2_gcp_a4_b200",
            num_gpus=1,
            phys_vram_gib_per_gpu=Fraction(180, 1),
            usable_vram_gib_per_gpu=Fraction(160, 1),
            native_linux_usable_vram_gib_per_gpu=Fraction(160, 1),
            usable_host_ram_gib=Fraction(320, 1),
            sms_per_gpu=148,
            cuda_arch_list="10.0",
            is_unified_memory=False,
            bema_cpu_offload_allowed=True,
            mps_allowed=True,
            max_parallel_workers=2,
        ),
        "dgx_gb10_unified_128gb": DualStageHardwareTier(
            tier_id="dgx_gb10_unified_128gb",
            target="sm_121",
            display_name="NVIDIA DGX Spark GB10 (121.69 GiB Unified LPDDR5X, Archived)",
            stage="archived_dgx_spark",
            num_gpus=1,
            phys_vram_gib_per_gpu=Fraction(12169, 100),
            usable_vram_gib_per_gpu=Fraction(54, 1),
            native_linux_usable_vram_gib_per_gpu=Fraction(54, 1),
            usable_host_ram_gib=Fraction(54, 1),
            sms_per_gpu=48,
            cuda_arch_list="12.1",
            is_unified_memory=True,
            bema_cpu_offload_allowed=False,
            mps_allowed=False,
            max_parallel_workers=1,
            is_archived_reference=True,
        ),
    }
)

_TIER_ALIASES: Mapping[str, str] = MappingProxyType(
    {
        "rtx_5050": "rtx_5050_8gb_wddm2",
        "rtx_5050_8gb": "rtx_5050_8gb_wddm2",
        "rtx_5050_8gb_wddm2": "rtx_5050_8gb_wddm2",
        "sm_120_rtx5050": "rtx_5050_8gb_wddm2",
        "colab_g4": "colab_g4_1x_rtx_pro_6000_96gb",
        "colab_g4_1x_rtx_pro_6000_96gb": "colab_g4_1x_rtx_pro_6000_96gb",
        "colab_rtx_pro_6000": "colab_g4_1x_rtx_pro_6000_96gb",
        "g4-standard-48": "gcp_g4_1x_rtx_pro_6000_96gb",
        "g4_standard_48": "gcp_g4_1x_rtx_pro_6000_96gb",
        "gcp_g4_1x_rtx_pro_6000_96gb": "gcp_g4_1x_rtx_pro_6000_96gb",
        "1x_rtx_pro_6000": "gcp_g4_1x_rtx_pro_6000_96gb",
        "1x_rtx_pro_6000_96g": "gcp_g4_1x_rtx_pro_6000_96gb",
        "rtx_pro_6000": "gcp_g4_1x_rtx_pro_6000_96gb",
        "g4-standard-96": "gcp_g4_2x_rtx_pro_6000_192gb",
        "g4_standard_96": "gcp_g4_2x_rtx_pro_6000_192gb",
        "gcp_g4_2x_rtx_pro_6000_192gb": "gcp_g4_2x_rtx_pro_6000_192gb",
        "2x_rtx_pro_6000": "gcp_g4_2x_rtx_pro_6000_192gb",
        "2x_rtx_pro_6000_192g": "gcp_g4_2x_rtx_pro_6000_192gb",
        "a4-highgpu": "gcp_a4_1x_b200_180gb",
        "a4_highgpu": "gcp_a4_1x_b200_180gb",
        "gcp_a4_1x_b200_180gb": "gcp_a4_1x_b200_180gb",
        "b200": "gcp_a4_1x_b200_180gb",
        "b200_a4": "gcp_a4_1x_b200_180gb",
        "sm_100": "gcp_a4_1x_b200_180gb",
        "dgx_gb10": "dgx_gb10_unified_128gb",
        "dgx_gb10_unified_128gb": "dgx_gb10_unified_128gb",
        "gb10": "dgx_gb10_unified_128gb",
        "sm_121": "dgx_gb10_unified_128gb",
    }
)


def resolve_dual_stage_tier(tier_or_alias: str) -> DualStageHardwareTier:
    """Resolve a canonical tier ID or CLI alias; fail closed on non-Blackwell tokens."""
    if not isinstance(tier_or_alias, str) or not tier_or_alias.strip():
        raise UnsupportedHardwareError("Hardware tier must be a non-empty string.")
    raw = tier_or_alias.strip()
    norm = raw.lower()
    if norm == "cpu":
        raise UnsupportedHardwareError(
            "CPU target is forbidden for Blackwell dual-stage training (no silent CPU fallback)."
        )
    for pat in FORBIDDEN_NON_BLACKWELL_PATTERNS:
        if pat.search(raw):
            raise UnsupportedHardwareError(
                f"PROHIBIDO: non-Blackwell or unverified GPU tier {raw!r}; "
                "ONLY verified RTX 5050 (sm_120), RTX PRO 6000 (sm_120 1x/2x), "
                "and B200 (sm_100) are permitted."
            )
    resolved_id = _TIER_ALIASES.get(norm)
    if resolved_id is None:
        raise UnsupportedHardwareError(
            f"Unknown hardware tier {raw!r}; allowed canonical tiers: "
            f"{tuple(DUAL_STAGE_HARDWARE_TIERS)}"
        )
    return DUAL_STAGE_HARDWARE_TIERS[resolved_id]


# ---------------------------------------------------------------------------
# 1. Hardware Pre-Flight Gate + Zero-FTZ PTX Pre-Flight Gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DualStageHardwareVerdict:
    """Verified Blackwell hardware admission record for Stage-1 or Stage-2 execution."""

    tier: DualStageHardwareTier
    hardware_target: HardwareTarget
    device_name: str
    compute_capability: tuple[int, int]
    vram_gb_per_gpu: float
    sm_count_per_gpu: int
    num_gpus: int
    cache_key: str
    inductor_cache_dir: str
    triton_cache_dir: str
    is_colab: bool
    is_wddm2: bool


def validate_dual_stage_blackwell_hardware(
    *,
    device_name: str | None = None,
    compute_capability: tuple[int, int] | None = None,
    vram_gb: float | None = None,
    sm_count: int | None = None,
    num_gpus: int = 1,
    is_colab: bool = False,
    is_wddm2: bool = False,
    allow_archived_gb10: bool = True,
    git_sha: str = "HEAD",
    hidden_dim: int = 512,
    cache_root: str | Path | None = None,
) -> DualStageHardwareVerdict:
    """Fail-closed Blackwell-only pre-flight gate for local RTX 5050 & cloud RTX PRO 6000 / B200."""
    if isinstance(num_gpus, bool) or not isinstance(num_gpus, int) or num_gpus < 1:
        raise UnsupportedHardwareError(f"num_gpus must be an integer >= 1, got {num_gpus!r}")

    if device_name is not None:
        for pat in FORBIDDEN_NON_BLACKWELL_PATTERNS:
            if pat.search(device_name):
                raise UnsupportedHardwareError(
                    f"PROHIBIDO: non-Blackwell or unverified GPU {device_name!r} rejected; "
                    "only RTX 5050 (sm_120), RTX PRO 6000 (sm_120), and B200 (sm_100) allowed."
                )

    target, info = assert_blackwell_hardware_only(
        allow_cpu=False,
        device_name=device_name,
        compute_capability=compute_capability,
        vram_gb=vram_gb,
        sm_count=sm_count,
        check_all_visible=(device_name is None and compute_capability is None),
    )
    if target not in BLACKWELL_ONLY_HARDWARE_TARGETS:
        raise UnsupportedHardwareError(f"Non-Blackwell target {target!r} rejected.")

    if target == "sm_120_rtx5050":
        if num_gpus != 1:
            raise UnsupportedHardwareError(
                f"RTX 5050 Laptop supports num_gpus=1 only, got num_gpus={num_gpus}."
            )
        tier = DUAL_STAGE_HARDWARE_TIERS["rtx_5050_8gb_wddm2"]
    elif target == "sm_120":
        if num_gpus == 1:
            tier_key = (
                "colab_g4_1x_rtx_pro_6000_96gb" if is_colab else "gcp_g4_1x_rtx_pro_6000_96gb"
            )
            tier = DUAL_STAGE_HARDWARE_TIERS[tier_key]
        elif num_gpus == 2:
            if is_colab:
                raise UnsupportedHardwareError(
                    "Google Colab G4 provisions 1x RTX PRO 6000 only; "
                    "use GCP g4-standard-96 for 2x."
                )
            tier = DUAL_STAGE_HARDWARE_TIERS["gcp_g4_2x_rtx_pro_6000_192gb"]
        else:
            raise UnsupportedHardwareError(
                f"RTX PRO 6000 G4 validated for 1x or 2x GPUs only, got num_gpus={num_gpus}."
            )
    elif target == "sm_100":
        if num_gpus != 1:
            raise UnsupportedHardwareError(
                f"B200 A4 contingency validated for 1x GPU in current contract, got {num_gpus}."
            )
        tier = DUAL_STAGE_HARDWARE_TIERS["gcp_a4_1x_b200_180gb"]
    elif target == "sm_121":
        if not allow_archived_gb10:
            raise UnsupportedHardwareError(
                "Archived DGX GB10 (sm_121) disabled by allow_archived_gb10=False."
            )
        tier = DUAL_STAGE_HARDWARE_TIERS["dgx_gb10_unified_128gb"]
    else:
        raise UnsupportedHardwareError(f"Unsupported Blackwell target {target!r}.")

    det_name = str(info["device_name"])
    det_cc = tuple(int(x) for x in info["compute_capability"])
    det_vram = float(info["vram_gb"])
    det_sms = int(info["sm_count"])

    cache_info = build_inductor_cache_key(
        git_sha=git_sha,
        sm_arch=target,
        hidden_dim=hidden_dim,
        device_name=det_name,
        sm_count=det_sms,
        vram_gb=det_vram,
        ftz_disabled=True,
        cache_root=cache_root,
    )
    return DualStageHardwareVerdict(
        tier=tier,
        hardware_target=target,
        device_name=det_name,
        compute_capability=(det_cc[0], det_cc[1]),
        vram_gb_per_gpu=det_vram,
        sm_count_per_gpu=det_sms,
        num_gpus=num_gpus,
        cache_key=str(cache_info["cache_key"]),
        inductor_cache_dir=str(cache_info["inductor_cache_dir"]),
        triton_cache_dir=str(cache_info["triton_cache_dir"]),
        is_colab=bool(is_colab),
        is_wddm2=bool(is_wddm2 or target == "sm_120_rtx5050"),
    )


@dataclass(frozen=True, slots=True)
class ZeroFTZPreflightResult:
    """Receipt from executing (or dry-run validating) `tests/v15/test_strict_fp32_ptx_gate.py`."""

    passed: bool
    dry_run: bool
    returncode: int
    gate_test_path: str
    command: tuple[str, ...]
    stdout_tail: str = ""
    stderr_tail: str = ""


def run_zero_ftz_preflight_gate(
    *,
    repo_root: str | Path | None = None,
    python_executable: str | None = None,
    dry_run: bool = False,
    timeout_s: int = 180,
) -> ZeroFTZPreflightResult:
    """Run `tests/v15/test_strict_fp32_ptx_gate.py` BEFORE step 0; fail closed on any `.ftz`."""
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[3]
    gate_path = root / "tests" / "v15" / "test_strict_fp32_ptx_gate.py"
    if not gate_path.is_file():
        raise FileNotFoundError(
            f"ZERO_FTZ_PREFLIGHT_MISSING: required gate file not found at {gate_path}"
        )
    py_bin = python_executable or sys.executable
    cmd = (py_bin, "-m", "pytest", "-q", str(gate_path))
    if dry_run:
        return ZeroFTZPreflightResult(
            passed=True,
            dry_run=True,
            returncode=0,
            gate_test_path=str(gate_path),
            command=cmd,
        )

    env = dict(os.environ)
    env["NVIDIA_TF32_OVERRIDE"] = "0"
    env["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    proc = subprocess.run(
        list(cmd),
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout_s,
    )
    out_tail = (proc.stdout or "")[-2000:]
    err_tail = (proc.stderr or "")[-2000:]
    if proc.returncode != 0:
        raise RuntimeError(
            f"ZERO_FTZ_PREFLIGHT_FAILED (rc={proc.returncode}): "
            f"{out_tail.strip()} | {err_tail.strip()}"
        )
    return ZeroFTZPreflightResult(
        passed=True,
        dry_run=False,
        returncode=0,
        gate_test_path=str(gate_path),
        command=cmd,
        stdout_tail=out_tail,
        stderr_tail=err_tail,
    )


# ---------------------------------------------------------------------------
# 2. Byte-Exact IEEE-754 FP32 VRAM Accounting & Auto-Planner
# ---------------------------------------------------------------------------


def solve_width_for_target_params(
    family_id: str,
    target_params: int,
    *,
    multimodal_tier: Literal["DS2", "DS1_MM3"] = "DS2",
    depth: int | None = None,
    width_step: int = 64,
) -> int:
    """Return the canonical width `D` (multiple of `width_step`) closest to `target_params`."""
    if family_id not in V15_FULLSTACK_FAMILY_PARAM_SPECS:
        raise ValueError(f"family_id must be one of {CANONICAL_FAMILIES}, got {family_id!r}")
    if target_params < 100_000:
        raise ValueError(f"target_params must be >= 100_000, got {target_params}")
    if width_step < 4 or width_step % 4 != 0:
        raise ValueError(f"width_step must be a positive multiple of 4, got {width_step}")

    best_d = width_step
    best_err = 1 << 62
    for d in range(width_step, 8192 + 1, width_step):
        est = exact_v15_fullstack_param_count(
            family_id,
            d,
            depth=depth,
            multimodal_tier=multimodal_tier,
        )
        err = abs(est.trainable_params - target_params)
        if err < best_err:
            best_err = err
            best_d = d
    return best_d


@dataclass(frozen=True, slots=True)
class DualStageVRAMPlan:
    """Exact byte-for-byte IEEE-754 FP32 VRAM + Host RAM budget for any Blackwell tier."""

    tier_id: str
    target: HardwareTarget
    num_gpus: int
    family_id: str
    scale_label: str
    width: int
    depth: int
    multimodal_tier: Literal["DS2", "DS1_MM3"]
    optimizer_mode: str
    sharding_mode: ShardingMode
    bema_cpu_offload: bool
    grad_ckpt: bool
    batch_rows: int
    profiler_mode: ProfilerMode
    trainable_params: int
    frozen_shadowed_params: int
    weights_bytes_per_gpu: Fraction
    grads_bytes_per_gpu: Fraction
    optimizer_state_vram_bytes_per_gpu: Fraction
    frozen_shadowed_bytes_per_gpu: Fraction
    bema_ring_bytes_per_gpu: Fraction
    activations_bytes_per_gpu: Fraction
    workspace_and_ctx_bytes_per_gpu: Fraction
    profiler_overhead_bytes_per_gpu: Fraction
    per_gpu_total_vram_bytes: Fraction
    per_gpu_usable_vram_bytes: Fraction
    host_offload_bytes_total: Fraction
    host_usable_ram_bytes: Fraction
    feasible: bool
    bottleneck_resource: Literal["none", "vram", "host_ram", "unified_memory"]
    remediations: tuple[str, ...]

    @property
    def per_gpu_total_vram_gib(self) -> float:
        return float(self.per_gpu_total_vram_bytes / _BYTES_PER_GIB)

    @property
    def per_gpu_usable_vram_gib(self) -> float:
        return float(self.per_gpu_usable_vram_bytes / _BYTES_PER_GIB)

    @property
    def host_offload_gib(self) -> float:
        return float(self.host_offload_bytes_total / _BYTES_PER_GIB)

    @property
    def vram_headroom_gib(self) -> float:
        return float(
            (self.per_gpu_usable_vram_bytes - self.per_gpu_total_vram_bytes) / _BYTES_PER_GIB
        )

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "tier_id": self.tier_id,
            "target": self.target,
            "num_gpus": self.num_gpus,
            "family_id": self.family_id,
            "scale_label": self.scale_label,
            "width": self.width,
            "depth": self.depth,
            "multimodal_tier": self.multimodal_tier,
            "optimizer_mode": self.optimizer_mode,
            "sharding_mode": self.sharding_mode,
            "bema_cpu_offload": self.bema_cpu_offload,
            "grad_ckpt": self.grad_ckpt,
            "batch_rows": self.batch_rows,
            "profiler_mode": self.profiler_mode,
            "trainable_params": self.trainable_params,
            "frozen_shadowed_params": self.frozen_shadowed_params,
            "per_gpu_total_vram_gib": round(self.per_gpu_total_vram_gib, 4),
            "per_gpu_usable_vram_gib": round(self.per_gpu_usable_vram_gib, 4),
            "vram_headroom_gib": round(self.vram_headroom_gib, 4),
            "host_offload_gib": round(self.host_offload_gib, 4),
            "feasible": self.feasible,
            "bottleneck_resource": self.bottleneck_resource,
            "remediations": list(self.remediations),
        }


def plan_dual_stage_fp32_vram(
    tier_or_alias: str,
    family_id: str,
    *,
    scale_preset: ScalePreset | None = None,
    width: int | None = None,
    depth: int | None = None,
    multimodal_tier: Literal["DS2", "DS1_MM3"] = "DS2",
    optimizer_mode: str = "sf_muon_wsd_bema_28b",
    sharding_mode: ShardingMode = "ddp",
    bema_cpu_offload: bool | None = None,
    grad_ckpt: bool = True,
    batch_rows: int = 256,
    profiler_mode: ProfilerMode = "off",
    use_native_linux_5050_cap: bool = False,
) -> DualStageVRAMPlan:
    """Compute exact rational IEEE-754 FP32 VRAM + Host RAM budgets across all Blackwell tiers."""
    tier = resolve_dual_stage_tier(tier_or_alias)
    if family_id not in CANONICAL_FAMILIES:
        raise ValueError(f"family_id must be one of {CANONICAL_FAMILIES}, got {family_id!r}")
    if optimizer_mode not in OPTIMIZER_STATE_BYTES_PER_PARAM:
        raise ValueError(
            f"optimizer_mode must be one of {tuple(OPTIMIZER_STATE_BYTES_PER_PARAM)}, "
            f"got {optimizer_mode!r}"
        )
    if sharding_mode not in ("ddp", "zero2", "fsdp"):
        raise ValueError(f"sharding_mode must be ddp/zero2/fsdp, got {sharding_mode!r}")
    if sharding_mode in ("zero2", "fsdp") and tier.num_gpus < 2:
        raise ValueError(
            f"SHARDING_REQUIRES_MULTI_GPU: sharding_mode={sharding_mode!r} requires num_gpus >= 2, "
            f"got num_gpus={tier.num_gpus} on tier={tier.tier_id!r}"
        )
    if profiler_mode not in VALID_PROFILER_MODES:
        raise ValueError(
            f"profiler_mode must be one of {VALID_PROFILER_MODES}, got {profiler_mode!r}"
        )
    if isinstance(batch_rows, bool) or not isinstance(batch_rows, int) or batch_rows < 1:
        raise ValueError(f"batch_rows must be an integer >= 1, got {batch_rows!r}")

    if scale_preset is not None and width is not None:
        raise ValueError("Specify either scale_preset or width, not both.")
    if scale_preset is not None:
        if scale_preset not in SCALE_PRESET_TARGET_PARAMS:
            raise ValueError(
                f"scale_preset must be one of {tuple(SCALE_PRESET_TARGET_PARAMS)}, "
                f"got {scale_preset!r}"
            )
        target_p = SCALE_PRESET_TARGET_PARAMS[scale_preset]
        if target_p is None:
            resolved_width = _FIXED_STAGE1_WIDTHS[scale_preset]
        else:
            resolved_width = solve_width_for_target_params(
                family_id, target_p, multimodal_tier=multimodal_tier, depth=depth
            )
        scale_label = scale_preset
    elif width is not None:
        resolved_width = int(width)
        scale_label = f"D{resolved_width}"
    else:
        resolved_width = 512
        scale_label = "D512"

    est = exact_v15_fullstack_param_count(
        family_id,
        resolved_width,
        depth=depth,
        multimodal_tier=multimodal_tier,
    )
    n_tr = est.trainable_params
    n_frz = est.frozen_shadowed_params
    g_cnt = tier.num_gpus

    vram_bpp_raw, host_bpp_raw = OPTIMIZER_STATE_BYTES_PER_PARAM[optimizer_mode]
    offload_from_mode = optimizer_mode in BEMA_OFFLOAD_OPTIMIZER_MODES
    if bema_cpu_offload is None:
        offload_req = offload_from_mode
    else:
        offload_req = bool(bema_cpu_offload)
        if offload_req and not offload_from_mode and vram_bpp_raw in (24, 28):
            vram_bpp_raw -= 8
            host_bpp_raw += 8
        elif (not offload_req) and offload_from_mode:
            vram_bpp_raw += 8
            host_bpp_raw -= 8

    # Breakdown of vram_bpp_raw: 4 B weights + 4 B grads + remaining B optimizer state.
    opt_vram_bpp_raw = max(0, vram_bpp_raw - 8)
    any_host_offload = offload_req or (host_bpp_raw > 0)
    bema_offload_active = any_host_offload and (host_bpp_raw > 0) and tier.bema_cpu_offload_allowed

    if tier.is_unified_memory:
        # Unified LPDDR5X: host offload saves 0 B and adds +64 MiB ring overhead.
        w_bytes = Fraction(4 * n_tr, 1)
        g_bytes = Fraction(4 * n_tr, 1)
        opt_bytes = Fraction((opt_vram_bpp_raw + host_bpp_raw) * n_tr, 1)
        frz_bytes = Fraction(4 * n_frz, 1)
        ring_bytes = Fraction(BEMA_OFFLOAD_PINNED_RING_BYTES if any_host_offload else 0, 1)
        host_offload_total = Fraction(0, 1)
    else:
        ring_bytes = Fraction(BEMA_OFFLOAD_PINNED_RING_BYTES if bema_offload_active else 0, 1)
        if sharding_mode == "ddp":
            w_bytes = Fraction(4 * n_tr, 1)
            g_bytes = Fraction(4 * n_tr, 1)
            opt_bytes = Fraction(opt_vram_bpp_raw * n_tr, 1)
            frz_bytes = Fraction(4 * n_frz, 1)
            host_copies = g_cnt
        elif sharding_mode == "zero2":
            # Weights & frozen buffers replicated; grads + optimizer states sharded by 1/G.
            w_bytes = Fraction(4 * n_tr, 1)
            g_bytes = Fraction(4 * n_tr, g_cnt)
            opt_bytes = Fraction(opt_vram_bpp_raw * n_tr, g_cnt)
            frz_bytes = Fraction(4 * n_frz, 1)
            host_copies = 1
        else:
            # FSDP / ZeRO-3: weights, frozen buffers, grads, and optimizer states sharded by 1/G.
            w_bytes = Fraction(4 * n_tr, g_cnt)
            g_bytes = Fraction(4 * n_tr, g_cnt)
            opt_bytes = Fraction(opt_vram_bpp_raw * n_tr, g_cnt)
            frz_bytes = Fraction(4 * n_frz, g_cnt)
            host_copies = 1

        if host_bpp_raw > 0:
            host_offload_total = Fraction(host_copies * host_bpp_raw * n_tr, 1) + g_cnt * ring_bytes
        else:
            host_offload_total = Fraction(0, 1)

    # Exact calibrated activation + workspace + CUDA context overhead (IEEE FP32).
    act_base = Fraction(
        batch_rows * est.width * (16 + 4 * est.depth) * 4 + batch_rows * est.phys_dim * 16 * 4, 1
    )
    act_bytes = act_base if grad_ckpt else act_base * 12

    if est.width <= 512:
        ws_gib = Fraction(3, 5)  # 0.60 GiB (fits Stage-1 RTX 5050 WDDM2 cleanly)
    elif est.width <= 1024:
        ws_gib = Fraction(6, 5)  # 1.20 GiB
    elif est.width <= 1920:
        ws_gib = Fraction(2, 1)  # 2.00 GiB
    elif est.width <= 2688:
        ws_gib = Fraction(57, 20)  # 2.85 GiB
    else:
        ws_gib = Fraction(47, 10)  # 4.70 GiB

    ws_bytes = ws_gib * _BYTES_PER_GIB
    # 1.15 allocator fragmentation multiplier on dynamic buffers + 20 MiB fixed overhead.
    dyn_scaled = (act_bytes + ws_bytes) * Fraction(23, 20) + Fraction(20 * _BYTES_PER_MIB, 1)
    ws_plus_frag_bytes = dyn_scaled - act_bytes
    prof_bytes = Fraction(PROFILER_OVERHEAD_BYTES[profiler_mode], 1)

    per_gpu_total = w_bytes + g_bytes + opt_bytes + frz_bytes + ring_bytes + dyn_scaled + prof_bytes

    usable_vram_gib = (
        tier.native_linux_usable_vram_gib_per_gpu
        if (use_native_linux_5050_cap and tier.tier_id == "rtx_5050_8gb_wddm2")
        else tier.usable_vram_gib_per_gpu
    )
    per_gpu_usable_bytes = usable_vram_gib * _BYTES_PER_GIB
    host_usable_bytes = tier.usable_host_ram_gib * _BYTES_PER_GIB

    recs: list[str] = []
    if tier.is_unified_memory:
        if any_host_offload:
            feasible = False
            bottleneck: Literal["none", "vram", "host_ram", "unified_memory"] = "unified_memory"
            recs.append(
                "BEMA_CPU_OFFLOAD_FORBIDDEN_UNIFIED_MEMORY: disable bema_cpu_offload on sm_121"
            )
        elif per_gpu_total <= per_gpu_usable_bytes:
            feasible = True
            bottleneck = "none"
        else:
            feasible = False
            bottleneck = "unified_memory"
            recs.append("Reduce width/depth or migrate to discrete RTX PRO 6000 / B200.")
    else:
        vram_ok = per_gpu_total <= per_gpu_usable_bytes
        host_ok = host_offload_total <= host_usable_bytes
        if vram_ok and host_ok:
            feasible = True
            bottleneck = "none"
        elif not vram_ok:
            feasible = False
            bottleneck = "vram"
            if tier.tier_id == "rtx_5050_8gb_wddm2":
                recs.append(
                    "Scale exceeds RTX 5050 WDDM2 5.40 GiB budget; run Stage-1 D=128..512 locally "
                    "and promote 500M/1B/4B to Colab G4 / GCP G4 RTX PRO 6000 or B200."
                )
            else:
                if not grad_ckpt:
                    recs.append("Enable selective activation checkpointing (grad_ckpt=True).")
                if not bema_offload_active and tier.bema_cpu_offload_allowed:
                    recs.append(
                        "Enable discrete DDR5 BEMA offload (sf_muon_bema_cpu_offload or "
                        "sf_muon_mom0_bema_cpu_offload)."
                    )
                if tier.num_gpus >= 2 and sharding_mode == "ddp":
                    recs.append("Switch 2x RTX PRO 6000 from replicated ddp to zero2 or fsdp.")
        else:
            feasible = False
            bottleneck = "host_ram"
            recs.append("Host DDR5 offload budget exceeded; use FSDP or higher-RAM VM.")

    return DualStageVRAMPlan(
        tier_id=tier.tier_id,
        target=tier.target,
        num_gpus=tier.num_gpus,
        family_id=family_id,
        scale_label=scale_label,
        width=est.width,
        depth=est.depth,
        multimodal_tier=multimodal_tier,
        optimizer_mode=optimizer_mode,
        sharding_mode=sharding_mode,
        bema_cpu_offload=bema_offload_active,
        grad_ckpt=bool(grad_ckpt),
        batch_rows=batch_rows,
        profiler_mode=profiler_mode,
        trainable_params=n_tr,
        frozen_shadowed_params=n_frz,
        weights_bytes_per_gpu=w_bytes,
        grads_bytes_per_gpu=g_bytes,
        optimizer_state_vram_bytes_per_gpu=opt_bytes,
        frozen_shadowed_bytes_per_gpu=frz_bytes,
        bema_ring_bytes_per_gpu=ring_bytes,
        activations_bytes_per_gpu=act_bytes,
        workspace_and_ctx_bytes_per_gpu=ws_plus_frag_bytes,
        profiler_overhead_bytes_per_gpu=prof_bytes,
        per_gpu_total_vram_bytes=per_gpu_total,
        per_gpu_usable_vram_bytes=per_gpu_usable_bytes,
        host_offload_bytes_total=host_offload_total,
        host_usable_ram_bytes=host_usable_bytes,
        feasible=feasible,
        bottleneck_resource=bottleneck,
        remediations=tuple(recs),
    )


def auto_select_dual_stage_fp32_plan(
    tier_or_alias: str,
    family_id: str,
    scale_preset: ScalePreset,
    *,
    multimodal_tier: Literal["DS2", "DS1_MM3"] = "DS2",
    batch_rows: int = 256,
    profiler_mode: ProfilerMode = "off",
) -> DualStageVRAMPlan:
    """Select the fastest strictly IEEE-754 FP32 execution strategy that fits VRAM + Host RAM."""
    tier = resolve_dual_stage_tier(tier_or_alias)
    candidates: list[tuple[ShardingMode, str, bool]] = []
    if tier.num_gpus >= 2:
        candidates.extend(
            [
                ("ddp", "sf_muon_wsd_bema_28b", False),
                ("zero2", "sf_muon_wsd_bema_28b", False),
                ("fsdp", "sf_muon_wsd_bema_28b", False),
                ("zero2", "sf_muon_bema_cpu_offload", True),
                ("fsdp", "sf_muon_bema_cpu_offload", True),
                ("fsdp", "sf_muon_mom0_bema_cpu_offload", True),
            ]
        )
    elif tier.bema_cpu_offload_allowed:
        candidates.extend(
            [
                ("ddp", "sf_muon_wsd_bema_28b", False),
                ("ddp", "sf_muon_bema_cpu_offload", True),
                ("ddp", "sf_muon_mom0_bema_cpu_offload", True),
                ("ddp", "muon_cpu_offload_8b", False),
            ]
        )
    else:
        candidates.extend(
            [
                ("ddp", "sf_muon_wsd_bema_28b", False),
                ("ddp", "sf_muon_mom0_wsd_bema_24b", False),
                ("ddp", "muon_12b", False),
            ]
        )

    last_plan: DualStageVRAMPlan | None = None
    for smode, opt_mode, offload in candidates:
        plan = plan_dual_stage_fp32_vram(
            tier.tier_id,
            family_id,
            scale_preset=scale_preset,
            multimodal_tier=multimodal_tier,
            optimizer_mode=opt_mode,
            sharding_mode=smode,
            bema_cpu_offload=offload if opt_mode in BEMA_OFFLOAD_OPTIMIZER_MODES else False,
            grad_ckpt=True,
            batch_rows=batch_rows,
            profiler_mode=profiler_mode,
        )
        if plan.feasible:
            return plan
        last_plan = plan
    # All candidates infeasible (e.g., 500M/1B/4B on RTX 5050 WDDM2): return primary verdict.
    if last_plan is None:
        raise RuntimeError("No candidate VRAM plan evaluated.")
    return plan_dual_stage_fp32_vram(
        tier.tier_id,
        family_id,
        scale_preset=scale_preset,
        multimodal_tier=multimodal_tier,
        optimizer_mode="sf_muon_wsd_bema_28b",
        sharding_mode="ddp",
        bema_cpu_offload=False,
        grad_ckpt=True,
        batch_rows=batch_rows,
        profiler_mode=profiler_mode,
    )


# ---------------------------------------------------------------------------
# 3. Deterministic FP32 1x vs 2x RTX PRO 6000 DDP & Grad-Accumulation Parity
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DDPParityVerdict:
    """Exact effective-batch equivalence proof between two GPU topologies (e.g., 1x vs 2x G4)."""

    world_size_a: int
    micro_batch_a: int
    grad_accum_a: int
    effective_batch_a: int
    world_size_b: int
    micro_batch_b: int
    grad_accum_b: int
    effective_batch_b: int
    parity_exact: bool
    reason: str


def compute_2x_equivalent_grad_accum(
    *,
    micro_batch_1x: int,
    grad_accum_1x: int,
    micro_batch_2x: int | None = None,
) -> tuple[int, int]:
    """Return `(micro_batch_2x, grad_accum_2x)` preserving exact effective batch across 1x -> 2x."""
    if micro_batch_1x < 1 or grad_accum_1x < 1:
        raise ValueError("micro_batch_1x and grad_accum_1x must be >= 1.")
    eff = micro_batch_1x * grad_accum_1x
    mb2 = micro_batch_1x if micro_batch_2x is None else int(micro_batch_2x)
    if mb2 < 1:
        raise ValueError(f"micro_batch_2x must be >= 1, got {mb2}")
    denom = 2 * mb2
    if eff % denom != 0:
        raise ValueError(
            f"EFFECTIVE_BATCH_INDIVISIBLE: 1x effective batch ({eff}) is not evenly divisible "
            f"by 2 * micro_batch_2x ({denom}); adjust grad_accum_1x to an even multiple."
        )
    return mb2, eff // denom


def verify_ddp_effective_batch_parity(
    *,
    world_size_a: int,
    micro_batch_a: int,
    grad_accum_a: int,
    world_size_b: int,
    micro_batch_b: int,
    grad_accum_b: int,
) -> DDPParityVerdict:
    """Verify `world_size * micro_batch * grad_accum` exact parity across 1x vs 2x GPUs."""
    for name, val in (
        ("world_size_a", world_size_a),
        ("micro_batch_a", micro_batch_a),
        ("grad_accum_a", grad_accum_a),
        ("world_size_b", world_size_b),
        ("micro_batch_b", micro_batch_b),
        ("grad_accum_b", grad_accum_b),
    ):
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise ValueError(f"{name} must be an integer >= 1, got {val!r}")

    eff_a = world_size_a * micro_batch_a * grad_accum_a
    eff_b = world_size_b * micro_batch_b * grad_accum_b
    exact = eff_a == eff_b
    reason = (
        f"Exact effective batch parity: {eff_a} == {eff_b}"
        if exact
        else f"EFFECTIVE_BATCH_MISMATCH: {eff_a} != {eff_b} "
        f"(A={world_size_a}x{micro_batch_a}x{grad_accum_a}, "
        f"B={world_size_b}x{micro_batch_b}x{grad_accum_b})"
    )
    return DDPParityVerdict(
        world_size_a=world_size_a,
        micro_batch_a=micro_batch_a,
        grad_accum_a=grad_accum_a,
        effective_batch_a=eff_a,
        world_size_b=world_size_b,
        micro_batch_b=micro_batch_b,
        grad_accum_b=grad_accum_b,
        effective_batch_b=eff_b,
        parity_exact=exact,
        reason=reason,
    )


def build_deterministic_fp32_ddp_env(
    *,
    world_size: int = 2,
    profiler_mode: ProfilerMode = "off",
    seed: int = 42,
) -> dict[str, str]:
    """Return strict IEEE-754 FP32 + deterministic Ring-AllReduce environment variables."""
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    if profiler_mode not in VALID_PROFILER_MODES:
        raise ValueError(
            f"profiler_mode must be one of {VALID_PROFILER_MODES}, got {profiler_mode!r}"
        )
    env = {
        "NVIDIA_TF32_OVERRIDE": "0",
        "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "0",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "PYTHONHASHSEED": str(int(seed)),
        "MARS_TITAN_PROFILER_MODE": profiler_mode,
        "MARS_TITAN_STRICT_FP32": "1",
    }
    if world_size >= 2:
        env.update(
            {
                "TORCH_NCCL_BLOCKING_WAIT": "1",
                "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
                "NCCL_ALGO": "Ring",
                "NCCL_DEBUG": "WARN",
            }
        )
    return env


def simulate_fp32_grad_accum_vs_ddp_parity(
    *,
    micro_batch: int = 4,
    grad_accum_1x: int = 4,
    in_dim: int = 16,
    hid_dim: int = 32,
    seed: int = 42,
) -> dict[str, float | int | bool]:
    """Deterministic CPU FP32 proof: 1x (`grad_accum=2k`) == 2x DDP (`grad_accum=k`) Ring avg."""
    mb2, ga2 = compute_2x_equivalent_grad_accum(
        micro_batch_1x=micro_batch,
        grad_accum_1x=grad_accum_1x,
        micro_batch_2x=micro_batch,
    )
    eff_batch = micro_batch * grad_accum_1x
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(eff_batch, in_dim, generator=gen, dtype=torch.float32)
    y = torch.randn(eff_batch, 1, generator=gen, dtype=torch.float32)

    def _make_model() -> torch.nn.Sequential:
        g_m = torch.Generator().manual_seed(seed + 101)
        m = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hid_dim),
            torch.nn.Tanh(),
            torch.nn.Linear(hid_dim, 1),
        ).to(dtype=torch.float32)
        with torch.no_grad():
            for p in m.parameters():
                p.copy_(torch.randn(p.shape, generator=g_m, dtype=torch.float32) * 0.1)
        return m

    # Path A: 1x GPU accumulating across grad_accum_1x micro-steps.
    m1 = _make_model()
    m1.zero_grad(set_to_none=True)
    for step in range(grad_accum_1x):
        s0, s1 = step * micro_batch, (step + 1) * micro_batch
        loss = torch.nn.functional.mse_loss(m1(x[s0:s1]), y[s0:s1]) / float(grad_accum_1x)
        loss.backward()
    grads_1x = [p.grad.detach().clone() for p in m1.parameters() if p.grad is not None]

    # Path B: 2x GPU DDP (rank 0 takes first half of micro-steps, rank 1 takes second half,
    # then deterministic FP32 Ring-AllReduce averages the two ranks).
    m_r0 = _make_model()
    m_r1 = _make_model()
    m_r0.zero_grad(set_to_none=True)
    m_r1.zero_grad(set_to_none=True)
    half = eff_batch // 2
    for step in range(ga2):
        a0, a1 = step * mb2, (step + 1) * mb2
        loss0 = torch.nn.functional.mse_loss(m_r0(x[a0:a1]), y[a0:a1]) / float(ga2)
        loss0.backward()
        b0, b1 = half + step * mb2, half + (step + 1) * mb2
        loss1 = torch.nn.functional.mse_loss(m_r1(x[b0:b1]), y[b0:b1]) / float(ga2)
        loss1.backward()

    max_abs_diff = 0.0
    all_fp32 = True
    all_finite = True
    for g1, p0, p1 in zip(grads_1x, m_r0.parameters(), m_r1.parameters(), strict=True):
        if p0.grad is None or p1.grad is None:
            raise RuntimeError("Missing gradient in DDP parity simulation.")
        g_ddp = 0.5 * (p0.grad.detach() + p1.grad.detach())
        if g1.dtype != torch.float32 or g_ddp.dtype != torch.float32:
            all_fp32 = False
        if not (bool(torch.isfinite(g1).all()) and bool(torch.isfinite(g_ddp).all())):
            all_finite = False
        diff = float((g1 - g_ddp).abs().max().item())
        if diff > max_abs_diff:
            max_abs_diff = diff

    return {
        "effective_batch": eff_batch,
        "grad_accum_1x": grad_accum_1x,
        "grad_accum_2x": ga2,
        "max_abs_grad_diff": max_abs_diff,
        "all_fp32": all_fp32,
        "all_finite": all_finite,
        "parity_ok": bool(all_fp32 and all_finite and max_abs_diff <= 1e-6),
    }


# ---------------------------------------------------------------------------
# 4. Zero-Loss V15 Capability Parity Matrix & Trainer Flag Builder
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class V15FullStackCapabilities:
    """Complete capability set that MUST NOT degrade when scaling RTX 5050 -> RTX PRO 6000."""

    families: tuple[str, ...] = CANONICAL_FAMILIES
    datasets: tuple[str, ...] = ("ds1", "ds2")
    markets: tuple[str, ...] = CANONICAL_MARKETS
    horizons: tuple[str, ...] = CANONICAL_HORIZONS
    modalities: tuple[str, ...] = CANONICAL_MODALITIES
    enable_v15_native: bool = True
    enable_denoise_v2: bool = True
    enable_wave3_arch: bool = True
    enable_frontier_all: bool = True
    enable_trace_observability: bool = True
    enable_ssl_jepa: bool = True
    enable_posttrain_sft_rl: bool = True
    posttrain_mode: Literal["off", "sft", "rl", "sft_rl"] = "sft_rl"
    enable_10tf_fusion: bool = True
    enable_obsessive_quant_toolkit: bool = True
    enable_etblom_f3_f5: bool = True
    optimizer_mode: Literal["legacy", "muon_fp32_cwd"] = "muon_fp32_cwd"
    loss_balancer_mode: Literal["static", "famo"] = "famo"
    profiler_mode: ProfilerMode = "lightweight"
    selective_activation_checkpointing: Literal["auto", "on", "off"] = "auto"


def assert_zero_dropped_capabilities(
    stage1: V15FullStackCapabilities,
    stage2: V15FullStackCapabilities,
) -> None:
    """Fail closed if ANY Stage-1 capability is silently dropped on Stage-2 cloud scale-up."""
    dropped: list[str] = []
    for label, s1_set, s2_set in (
        ("families", set(stage1.families), set(stage2.families)),
        ("datasets", set(stage1.datasets), set(stage2.datasets)),
        ("markets", set(stage1.markets), set(stage2.markets)),
        ("horizons", set(stage1.horizons), set(stage2.horizons)),
        ("modalities", set(stage1.modalities), set(stage2.modalities)),
    ):
        missing = sorted(s1_set - s2_set)
        if missing:
            dropped.append(f"{label} missing {missing}")

    for flag in (
        "enable_v15_native",
        "enable_denoise_v2",
        "enable_wave3_arch",
        "enable_frontier_all",
        "enable_trace_observability",
        "enable_ssl_jepa",
        "enable_posttrain_sft_rl",
        "enable_10tf_fusion",
        "enable_obsessive_quant_toolkit",
        "enable_etblom_f3_f5",
    ):
        if getattr(stage1, flag) and not getattr(stage2, flag):
            dropped.append(f"{flag} downgraded True -> False")

    if stage1.enable_posttrain_sft_rl and stage2.posttrain_mode == "off":
        dropped.append("posttrain_mode downgraded to 'off'")
    if stage1.optimizer_mode == "muon_fp32_cwd" and stage2.optimizer_mode != "muon_fp32_cwd":
        dropped.append(f"optimizer_mode downgraded to {stage2.optimizer_mode!r}")
    if stage1.loss_balancer_mode == "famo" and stage2.loss_balancer_mode != "famo":
        dropped.append(f"loss_balancer_mode downgraded to {stage2.loss_balancer_mode!r}")
    if stage2.profiler_mode not in VALID_PROFILER_MODES:
        dropped.append(f"invalid profiler_mode={stage2.profiler_mode!r}")

    if dropped:
        raise ValueError("CAPABILITY_REGRESSION_ON_SCALE_UP: " + "; ".join(dropped))


class UnsupportedTrainerFlagError(RuntimeError):
    """Raised fail-closed when a target trainer script lacks a requested CLI flag."""


def inspect_trainer_supported_flags(trainer_script: str | Path) -> frozenset[str]:
    """Parse `trainer_script` AST and return every `--*` flag passed to `add_argument`."""
    path = Path(trainer_script)
    if not path.is_file():
        raise FileNotFoundError(f"TRAINER_SCRIPT_MISSING: {path}")
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    supported: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Attribute) and func.attr == "add_argument"):
            continue
        for arg in node.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                if arg.value.startswith("--"):
                    supported.add(arg.value)
    return frozenset(supported)


def validate_trainer_flags_supported(
    trainer_script: str | Path,
    required_flags: Sequence[str],
) -> tuple[str, ...]:
    """Fail closed if `trainer_script` does not accept every requested `--*` CLI flag."""
    req = tuple(dict.fromkeys(str(f) for f in required_flags if str(f).startswith("--")))
    if not req:
        return ()
    supported = inspect_trainer_supported_flags(trainer_script)
    missing = [flag for flag in req if flag not in supported]
    if missing:
        raise UnsupportedTrainerFlagError(
            f"UNSUPPORTED_TRAINER_FLAG: {Path(trainer_script).name} does not accept "
            f"requested flag(s) {missing}; refusing to silently drop scaling/profiler knobs."
        )
    return req


def build_zero_loss_trainer_flags(
    family_id: str,
    caps: V15FullStackCapabilities,
) -> list[str]:
    """Emit exact `train_and_certify_5families_fp32.py` CLI flags keeping all V15 capabilities."""
    if family_id not in VALID_TRAINER_FLAG_FAMILIES:
        raise ValueError(
            f"family_id must be one of {VALID_TRAINER_FLAG_FAMILIES}, got {family_id!r}"
        )
    flags: list[str] = [
        "--selective-activation-checkpointing",
        caps.selective_activation_checkpointing,
        "--optimizer-mode",
        caps.optimizer_mode,
        "--loss-balancer-mode",
        caps.loss_balancer_mode,
    ]
    if caps.enable_v15_native:
        flags.append("--v15-native-mode")
    if caps.enable_denoise_v2:
        flags.append("--v15-denoise-v2")
    if caps.enable_wave3_arch:
        flags.append("--v15-wave3-arch")
    if caps.enable_frontier_all:
        flags.append("--v15-frontier-all")
    if caps.enable_trace_observability:
        flags.append("--v15-trace-observability")
    if caps.enable_ssl_jepa:
        flags.append("--v15-jepa-world-warmstart")
    if caps.enable_posttrain_sft_rl and caps.posttrain_mode != "off":
        flags.extend(["--v15-posttrain-sft-rl", "--v15-posttrain-mode", caps.posttrain_mode])
    if caps.enable_10tf_fusion:
        flags.append("--enable-10tf-fusion")
    if caps.enable_obsessive_quant_toolkit:
        flags.append("--enable-obsessive-quant-toolkit")
    if caps.enable_etblom_f3_f5 and family_id in ("F3", "F5", "OMNI_5FAM"):
        flags.append("--v15-expert-tied-loop")
    return flags


# ---------------------------------------------------------------------------
# 5. Disconnect-Immune Resumable Checkpointing & Sealed rclone/GCS Sync
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _reject_json_nonfinite(token: str) -> NoReturn:
    raise ValueError(f"Non-RFC-8259 JSON constant forbidden: {token!r}")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_CERT_PASSING_STATUSES: frozenset[str] = frozenset(
    {"ok", "pass", "passed", "certified", "completed", "success"}
)


def _read_sha256_sidecar(sidecar_path: Path) -> str | None:
    """Safely parse a `.sha256` sidecar into a 64-hex lowercase digest, or `None` if malformed."""
    if not sidecar_path.is_file() or sidecar_path.is_symlink():
        return None
    try:
        raw = sidecar_path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None
    if not raw:
        return None
    tokens = raw.split()
    if not tokens:
        return None
    digest = tokens[0].lower()
    if not _SHA256_HEX_RE.fullmatch(digest):
        return None
    return digest


def _cert_summary_payload_passed(payload: Any) -> bool:
    """Return True ONLY when `cert_summary.json` explicitly indicates a passing certification."""
    if not isinstance(payload, dict):
        return False
    passed_val = payload.get("passed")
    if passed_val is False:
        return False
    if passed_val is not None and not isinstance(passed_val, bool):
        return False
    status_raw = payload.get("status")
    if status_raw is not None:
        if not isinstance(status_raw, str):
            return False
        return status_raw.strip().lower() in _CERT_PASSING_STATUSES
    return passed_val is True


def _write_sha256_sidecar(path: Path) -> str:
    digest = _sha256_file(path)
    _atomic_write_text(Path(f"{path}.sha256"), f"{digest}  {path.name}\n")
    return digest


class DualStageSyncFilter:
    """Fail-closed sync filter blocking tmp files, Mode B (<2024 seal), and ALL secrets."""

    def __init__(
        self,
        *,
        mode_b_excludes: Sequence[str] = MODE_B_FORBIDDEN_EXCLUDES,
        secret_excludes: Sequence[str] = SECRETS_FORBIDDEN_EXCLUDES,
    ) -> None:
        self.mode_b_excludes: tuple[str, ...] = tuple(mode_b_excludes)
        self.secret_excludes: tuple[str, ...] = tuple(secret_excludes)

    @property
    def all_excludes(self) -> tuple[str, ...]:
        return ("*.tmp", *self.mode_b_excludes, *self.secret_excludes)

    def check_relpath(self, relpath: str) -> tuple[bool, str]:
        """Return `(allowed, reason)` for a POSIX-normalized relative path."""
        norm = relpath.replace("\\", "/")
        if not norm or norm.startswith("/") or ".." in Path(norm).parts:
            return False, f"PATH_TRAVERSAL({relpath!r})"
        parts = Path(norm).parts
        name = parts[-1]
        if name.endswith(".tmp"):
            return False, f"TRANSIENT_TMP({relpath!r})"

        # Mode B seal check via canonical allowlist helper + explicit glob tokens.
        try:
            assert_mode_a_path_tokens_safe(norm)
        except SealViolationError as exc:
            return False, f"MODE_B_SEAL_VIOLATION({exc})"
        lower_norm = norm.lower()
        for pat in self.mode_b_excludes:
            p_lo = pat.lower()
            if fnmatch.fnmatch(lower_norm, p_lo) or any(
                fnmatch.fnmatch(part.lower(), p_lo) for part in parts
            ):
                return False, f"MODE_B_EXCLUDE({pat})"

        # Secrets & credentials check (never sync keys, tokens, .env, rclone.conf, etc.).
        for pat in self.secret_excludes:
            p_lo = pat.lower()
            if fnmatch.fnmatch(lower_norm, p_lo) or any(
                fnmatch.fnmatch(part.lower(), p_lo) for part in parts
            ):
                return False, f"SECRET_EXCLUDE({pat})"

        return True, "ok"

    def build_gcs_exclude_regex(self) -> str:
        """Build a Python/GCS-compatible regex excluding tmp, Mode B, and secrets."""
        return (
            r"(?i)(^|/)("
            r".*\.tmp$|"
            r".*(holdout|mode[_-]?b|2024|2025|2026).*|"
            r"\.env(\..*)?$|.*\.env$|"
            r".*\.(key|pem|p12|pfx|p8|netrc)$|"
            r"\.netrc$|"
            r"rclone\.conf$|"
            r"id_(rsa|ed25519).*|"
            r".*(secret|token|credentials|service[_-]account|api[_-]?key).*"
            r")"
        )


def _expand_rclone_excludes(patterns: Sequence[str]) -> list[str]:
    """Expand basename exclude globs with `<pat>/**` so rclone blocks matching directories too."""
    expanded: list[str] = []
    seen: set[str] = set()
    for pat in patterns:
        if pat not in seen:
            expanded.append(pat)
            seen.add(pat)
        if "/" not in pat and not pat.startswith("*."):
            dir_pat = f"{pat}/**"
            if dir_pat not in seen:
                expanded.append(dir_pat)
                seen.add(dir_pat)
    return expanded


def build_rclone_sync_command(
    src_dir: str | Path,
    remote_dest: str,
    *,
    sync_filter: DualStageSyncFilter | None = None,
) -> list[str]:
    """Build a fail-closed `rclone copy` command excluding Mode B, tmp files, and secrets."""
    flt = sync_filter or DualStageSyncFilter()
    src_str = str(src_dir)
    assert_mode_a_path_tokens_safe(src_str)
    assert_mode_a_path_tokens_safe(remote_dest)
    cmd = ["rclone", "copy", src_str, remote_dest, "--checksum", "--retries", "3", "--ignore-case"]
    for pat in _expand_rclone_excludes(flt.all_excludes):
        cmd.extend(["--exclude", pat])
    return cmd


def build_gcs_sync_command(
    src_dir: str | Path,
    gcs_uri: str,
    *,
    cli: Literal["gcloud", "gsutil"] = "gcloud",
    sync_filter: DualStageSyncFilter | None = None,
) -> list[str]:
    """Build a fail-closed GCS rsync command (`gs://...`) excluding Mode B, tmp, and secrets."""
    if not isinstance(gcs_uri, str) or not gcs_uri.startswith("gs://"):
        raise ValueError(f"gcs_uri must start with 'gs://', got {gcs_uri!r}")
    flt = sync_filter or DualStageSyncFilter()
    src_str = str(src_dir)
    assert_mode_a_path_tokens_safe(src_str)
    assert_mode_a_path_tokens_safe(gcs_uri)
    excl_rx = flt.build_gcs_exclude_regex()
    if cli == "gcloud":
        return ["gcloud", "storage", "rsync", "-r", f"--exclude={excl_rx}", src_str, gcs_uri]
    if cli == "gsutil":
        return ["gsutil", "-m", "rsync", "-r", "-x", excl_rx, src_str, gcs_uri]
    raise ValueError(f"cli must be 'gcloud' or 'gsutil', got {cli!r}")


@dataclass(frozen=True, slots=True)
class JobResumeInspection:
    """Verified pre-launch state of a single `(market, family, seed)` job directory."""

    job_dir: str
    certified_complete: bool
    has_valid_last_checkpoint: bool
    corrupted_checkpoints: tuple[str, ...]
    cert_summary_path: str | None


def inspect_job_resume_state(job_dir: str | Path) -> JobResumeInspection:
    """Check whether a job has a verified `cert_summary.json` or intact `last_checkpoint.pt`."""
    root = Path(job_dir)
    if not root.exists():
        return JobResumeInspection(
            job_dir=str(root),
            certified_complete=False,
            has_valid_last_checkpoint=False,
            corrupted_checkpoints=(),
            cert_summary_path=None,
        )

    cert_summary = root / "cert" / "cert_summary.json"
    cert_ok = False
    if cert_summary.is_file() and not cert_summary.is_symlink():
        sidecar = Path(f"{cert_summary}.sha256")
        exp = _read_sha256_sidecar(sidecar)
        if exp is not None and _sha256_file(cert_summary) == exp:
            try:
                payload = json.loads(
                    cert_summary.read_text(encoding="utf-8"),
                    parse_constant=_reject_json_nonfinite,
                )
            except (OSError, UnicodeDecodeError, ValueError):
                payload = None
            cert_ok = _cert_summary_payload_passed(payload)

    corrupted: list[str] = []
    valid_ck = False
    for ck in sorted(root.rglob("last_checkpoint.pt")):
        if ck.is_symlink():
            corrupted.append(str(ck))
            continue
        sidecar = Path(f"{ck}.sha256")
        if sidecar.is_file() or sidecar.is_symlink():
            exp = _read_sha256_sidecar(sidecar)
            if exp is not None and _sha256_file(ck) == exp:
                valid_ck = True
            else:
                corrupted.append(str(ck))
        elif ck.stat().st_size > 0:
            valid_ck = True
        else:
            corrupted.append(str(ck))

    return JobResumeInspection(
        job_dir=str(root),
        certified_complete=cert_ok,
        has_valid_last_checkpoint=valid_ck and not corrupted,
        corrupted_checkpoints=tuple(corrupted),
        cert_summary_path=str(cert_summary) if cert_ok else None,
    )


def build_resume_manifest(
    run_dir: str | Path,
    *,
    tier_id: str,
    git_sha: str,
    completed_jobs: Sequence[str] = (),
    pending_jobs: Sequence[str] = (),
    sync_filter: DualStageSyncFilter | None = None,
) -> Path:
    """Create atomic `.sha256` sidecars + `resume_manifest.json` (+ `.sha256`), Mode-B safe."""
    root = Path(run_dir).resolve()
    assert_mode_a_path_tokens_safe(str(root))
    flt = sync_filter or DualStageSyncFilter()
    root.mkdir(parents=True, exist_ok=True)

    artifact_suffixes = (".pt", ".npz", ".json", ".jsonl.gz")
    files_map: dict[str, dict[str, Any]] = {}

    for fp in sorted(root.rglob("*")):
        if not fp.is_file():
            continue
        if fp.is_symlink():
            raise SealViolationError(f"MANIFEST_SYMLINK_FORBIDDEN: {fp}")
        rel = fp.relative_to(root).as_posix()
        if rel in (
            "resume_manifest.json",
            "resume_manifest.json.sha256",
            "_SYNC_OK.json",
            "_SYNC_OK.json.sha256",
        ):
            continue
        if rel.endswith(".sha256") or rel.endswith(".tmp"):
            continue
        ok, reason = flt.check_relpath(rel)
        if not ok:
            if reason.startswith("MODE_B") or reason.startswith("SECRET"):
                raise SealViolationError(f"FORBIDDEN_ARTIFACT_IN_RUN_DIR: {rel} ({reason})")
            continue
        if not any(rel.endswith(suf) for suf in artifact_suffixes):
            continue
        digest = _write_sha256_sidecar(fp)
        files_map[rel] = {"sha256": digest, "bytes": fp.stat().st_size}

    manifest_path = root / "resume_manifest.json"
    payload = {
        "schema_version": "dual_stage_resume_manifest/1.0",
        "created_utc": dt.datetime.now(dt.UTC).isoformat(),
        "tier_id": tier_id,
        "git_sha": git_sha,
        "mode_a_seal_verified": True,
        "secrets_excluded": True,
        "completed_jobs": sorted(set(completed_jobs)),
        "pending_jobs": sorted(set(pending_jobs)),
        "file_count": len(files_map),
        "files": files_map,
    }
    _atomic_write_json(manifest_path, payload)
    _write_sha256_sidecar(manifest_path)
    return manifest_path


@dataclass(frozen=True, slots=True)
class ResumeManifestVerification:
    """Verification report for a disconnect-immune `resume_manifest.json`."""

    valid: bool
    manifest_sha256: str
    verified_files: int
    corrupted_files: tuple[str, ...]
    missing_files: tuple[str, ...]
    forbidden_files: tuple[str, ...]
    completed_jobs: tuple[str, ...]
    pending_jobs: tuple[str, ...]
    errors: tuple[str, ...]


def verify_resume_manifest(
    run_dir: str | Path,
    *,
    sync_filter: DualStageSyncFilter | None = None,
) -> ResumeManifestVerification:
    """Verify root manifest SHA-256, per-file SHA-256s, containment, and Mode-B/secret seal."""
    root = Path(run_dir).resolve()
    flt = sync_filter or DualStageSyncFilter()
    manifest_path = root / "resume_manifest.json"
    root_sidecar = Path(f"{manifest_path}.sha256")
    errors: list[str] = []
    corrupted: list[str] = []
    missing: list[str] = []
    forbidden: list[str] = []

    if not manifest_path.is_file():
        return ResumeManifestVerification(
            valid=False,
            manifest_sha256="",
            verified_files=0,
            corrupted_files=(),
            missing_files=("resume_manifest.json",),
            forbidden_files=(),
            completed_jobs=(),
            pending_jobs=(),
            errors=("MISSING_RESUME_MANIFEST",),
        )
    if not root_sidecar.is_file():
        return ResumeManifestVerification(
            valid=False,
            manifest_sha256="",
            verified_files=0,
            corrupted_files=(),
            missing_files=("resume_manifest.json.sha256",),
            forbidden_files=(),
            completed_jobs=(),
            pending_jobs=(),
            errors=("MISSING_RESUME_MANIFEST_SHA256",),
        )

    actual_root = _sha256_file(manifest_path)
    expected_root = _read_sha256_sidecar(root_sidecar)
    if expected_root is None or actual_root != expected_root:
        return ResumeManifestVerification(
            valid=False,
            manifest_sha256=actual_root,
            verified_files=0,
            corrupted_files=("resume_manifest.json",),
            missing_files=(),
            forbidden_files=(),
            completed_jobs=(),
            pending_jobs=(),
            errors=("ROOT_MANIFEST_SHA256_MISMATCH",),
        )

    try:
        data = json.loads(
            manifest_path.read_text(encoding="utf-8"),
            parse_constant=_reject_json_nonfinite,
        )
    except (OSError, UnicodeDecodeError, ValueError):
        return ResumeManifestVerification(
            valid=False,
            manifest_sha256=actual_root,
            verified_files=0,
            corrupted_files=("resume_manifest.json",),
            missing_files=(),
            forbidden_files=(),
            completed_jobs=(),
            pending_jobs=(),
            errors=("ROOT_MANIFEST_JSON_CORRUPTED",),
        )
    if not isinstance(data, dict):
        return ResumeManifestVerification(
            valid=False,
            manifest_sha256=actual_root,
            verified_files=0,
            corrupted_files=("resume_manifest.json",),
            missing_files=(),
            forbidden_files=(),
            completed_jobs=(),
            pending_jobs=(),
            errors=("INVALID_MANIFEST_ROOT_SCHEMA",),
        )
    files_obj = data.get("files")
    if not isinstance(files_obj, dict):
        errors.append("INVALID_FILES_SCHEMA")
        files_obj = {}

    verified = 0
    for rel, meta in files_obj.items():
        if not isinstance(rel, str):
            errors.append(f"NON_STRING_RELPATH({rel!r})")
            continue
        ok, reason = flt.check_relpath(rel)
        if not ok:
            forbidden.append(rel)
            errors.append(f"FORBIDDEN_MANIFEST_ENTRY({rel}: {reason})")
            continue
        fp = root / rel
        if fp.is_symlink() or not fp.resolve(strict=False).is_relative_to(root):
            forbidden.append(rel)
            errors.append(f"PATH_ESCAPE_OR_SYMLINK({rel})")
            continue
        if not fp.is_file():
            missing.append(rel)
            errors.append(f"MISSING_FILE({rel})")
            continue
        exp_hash = str((meta or {}).get("sha256", ""))
        if _sha256_file(fp) != exp_hash:
            corrupted.append(rel)
            errors.append(f"SHA256_MISMATCH({rel})")
            continue
        verified += 1

    return ResumeManifestVerification(
        valid=not errors,
        manifest_sha256=actual_root,
        verified_files=verified,
        corrupted_files=tuple(corrupted),
        missing_files=tuple(missing),
        forbidden_files=tuple(forbidden),
        completed_jobs=tuple(str(x) for x in data.get("completed_jobs", ())),
        pending_jobs=tuple(str(x) for x in data.get("pending_jobs", ())),
        errors=tuple(errors),
    )


def write_sync_ok_marker(
    run_dir: str | Path,
    *,
    remote_dest: str,
    sync_backend: Literal["rclone", "gcloud_storage", "gsutil", "local_verified"],
) -> Path:
    """Write atomic `_SYNC_OK.json` + `.sha256` ONLY after verifying `resume_manifest.json`."""
    root = Path(run_dir).resolve()
    ver = verify_resume_manifest(root)
    if not ver.valid:
        raise RuntimeError(
            f"CANNOT_WRITE_SYNC_OK: resume_manifest verification failed: {ver.errors}"
        )
    assert_mode_a_path_tokens_safe(remote_dest)
    marker = root / "_SYNC_OK.json"
    payload = {
        "schema_version": "dual_stage_sync_ok/1.0",
        "synced_utc": dt.datetime.now(dt.UTC).isoformat(),
        "remote_dest": remote_dest,
        "sync_backend": sync_backend,
        "manifest_sha256": ver.manifest_sha256,
        "verified_files": ver.verified_files,
        "mode_a_seal_verified": True,
        "secrets_excluded": True,
    }
    _atomic_write_json(marker, payload)
    _write_sha256_sidecar(marker)
    return marker


def can_safely_unassign_runtime(run_dir: str | Path) -> tuple[bool, str]:
    """Fail-closed gate before Colab `runtime.unassign()` or GCP VM shutdown."""
    root = Path(run_dir).resolve()
    ver = verify_resume_manifest(root)
    if not ver.valid:
        return False, f"RESUME_MANIFEST_INVALID({ver.errors})"
    marker = root / "_SYNC_OK.json"
    sidecar = Path(f"{marker}.sha256")
    if not marker.is_file() or not sidecar.is_file():
        return False, "MISSING_SYNC_OK_MARKER"
    exp = _read_sha256_sidecar(sidecar)
    if exp is None or _sha256_file(marker) != exp:
        return False, "SYNC_OK_SHA256_MISMATCH"
    try:
        data = json.loads(
            marker.read_text(encoding="utf-8"),
            parse_constant=_reject_json_nonfinite,
        )
    except (OSError, UnicodeDecodeError, ValueError):
        return False, "SYNC_OK_JSON_CORRUPTED"
    if not isinstance(data, dict) or data.get("manifest_sha256") != ver.manifest_sha256:
        return False, "SYNC_OK_MANIFEST_STALE"
    return True, "ok"
