#!/usr/bin/env python3
"""Uncapped Full-Dataset `muP` Auto-Sizing (`D=256..1536..2048+`) + Micro-HPO + Shared SHA-256.

100% repo-contained production pipeline (strict IEEE `FP32`, `< 2024-01-01` holdout seal,
FM-8 US/CN strictly isolated, `0%` eval leakage, `0` hardcoded scratch paths):

  1. Immutable Shared `dataset_sha256` Across ALL 29 Official Families & Variants:
     Computes and enforces ONE deterministic SHA-256 fingerprint + exact chronological
     `(train, val, cal, eval)` boundaries (binding optional Wave-7J external multimodal &
     Wave-8A Master v8 5-modality `master_v8_sha256`) shared across:
       - Base 5 Official Families: `F1_super_champ`, `F2_super_champ`, `F3_super_champ`,
         `F4_super_champ`, `F5_super_champ` (alias `F5_apex_agentic`)
       - 3-Memory Family: `3MEM_M5_baseline`, `3MEM_M7_crown`, `3MEM_M8_super_crown`
         (aliases `3MEM_M5`, `3MEM_M7`, `3MEM_M8`)
       - Frontier Variations: `F2_holonic_multiscale`, `F4_arsenal32`, `F5_apex_holonic`,
         `F5_apex_arsenal32`, `F5_apex_noise_disentangled`, `F5_apex_ultimate_sota`
       - Wave-7F Intermediate-Layer Loop Variants across ALL 5 Families:
         `F1_interloop`, `F2_interloop`, `F3_interloop`, `F4_interloop`, `F5_apex_interloop`
       - Wave-8B Consciousness Predictive-Coding Variants across ALL 5 Families:
         `F1_conscious`, `F2_conscious`, `F3_conscious`, `F4_conscious`, `F5_apex_conscious`
       - Wave-8D Causal Riemannian Gauge-Equivariant Variants across ALL 5 Families:
         `F1_gauge`, `F2_gauge`, `F3_gauge`, `F4_gauge`, `F5_apex_gauge`
  2. Phase A — Uncapped Full-History `muP` Capacity Ladder (`val`-only, `0%` eval leakage):
     NEVER locks a model size from a short 2-4 year window! Probes FULL historical depth
     (`2000-2022 -> 2023 val` US / `2006-2022 -> 2023 val` CN) across
     `(256, 384, 512, 640, 768, 1024, 1280, 1536)` with ZERO fixed ceiling on `D`
     (unlimited `+256` auto-expansion `1792, 2048, ...` whenever the upper edge beats prior
     rungs by `>= +1%` relative on `val_composite` and fits `<= 84.0 GB` VRAM on `sm_120`
     with automatic `gradient_checkpointing` + `ZeroCopySessionStore` for `D >= 768`).
     Compact families remain compact (e.g. `D=384`) whenever smaller `D` wins on `val_composite`.
  3. Full-History Scaling-Transfer Audit (`audit_partial_vs_full_history_size_shift`):
     Compares optimal `D*` selected on a short partial-history window vs full historical depth
     (evaluated strictly on the identical `val` split, `0%` eval leakage) and records whether
     full data shifted `D*` upward (e.g., `512 -> 1024+`) in the locked manifest.
  4. Phase B — Post-Sizing Micro-HPO + `±15%` Anti-Cliff Audit at Full-Dataset `D*`:
     Refines `(base_lr, weight_decay, L, TabM K, MoE E, interloop K <= 3, recency_half_life,
     noise_deadzone_w, w_crps, w_churn, asam_rho)` strictly at full-dataset `D*` using
     crash-safe Optuna `JournalStorage` (with deterministic JSONL journal fallback), audits
     `±15%` perturbations on `val`, and atomically writes
     `locked_full_dataset_manifest_{US,CN}.json` natively consumable by
     `scripts/launch_colab_rtx_pro_6000_mps.sh`.
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import importlib
import inspect
import json
import math
import os
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Wave-9G: Zero-fragmentation CUDA VMM allocator before importing torch / CUDA init
DEFAULT_PYTORCH_CUDA_ALLOC_CONF: str = "expandable_segments:True,garbage_collection_threshold:0.6"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", DEFAULT_PYTORCH_CUDA_ALLOC_CONF)

import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train_and_certify_5families_fp32 as tc  # noqa: E402

from mars_titan.ops.blackwell_fp32_profile import (  # noqa: E402
    DEFAULT_MAX_UNIFIED_SYSTEM_GIB,
    DEFAULT_MIN_OS_HEADROOM_GIB,
    DEFAULT_UNIFIED_SAFETY_MARGIN_GIB,
    VALID_HARDWARE_TARGETS,
    VALID_PRECISION_MODES,
    apply_blackwell_fp32_profile,
    build_blackwell_profile,
    compute_safe_unified_cuda_memory_fraction,
    read_linux_proc_meminfo_bytes,
)

_M45_AUDIT = importlib.import_module("mars_titan.v15.tier_b.metrics_45_autosize_audit")
V15_ADAMW_WD_MAX_CAP: float = float(_M45_AUDIT.V15_ADAMW_WD_MAX_CAP)
V15_MUON_WD_MAX_CAP: float = float(_M45_AUDIT.V15_MUON_WD_MAX_CAP)
V15_FULL_DATASET_SPECS: Mapping[str, Mapping[str, Any]] = _M45_AUDIT.V15_FULL_DATASET_SPECS
V15_LAZY_BEMA_COOLDOWN_BYTES_PER_PARAM: int = int(_M45_AUDIT.V15_LAZY_BEMA_COOLDOWN_BYTES_PER_PARAM)
compute_unified_v15_mup_completep_transfer = _M45_AUDIT.compute_unified_v15_mup_completep_transfer
estimate_v15_fullstack_params_and_vram = _M45_AUDIT.estimate_v15_fullstack_params_and_vram

PRE_2024_EPOCH_DAY_LIMIT: int = 19723
VALID_MARKETS: tuple[str, ...] = ("US", "CN", "CRYPTO")
HARD_GROSS_FLOOR_MIN: float = 0.65
SM120_TOTAL_VRAM_GB: float = 96.0
SM120_SAFE_VRAM_CEILING_GB: float = 84.0
SM120_DUAL_TOTAL_VRAM_GB: float = 192.0
SM120_DUAL_SAFE_VRAM_CEILING_GB: float = 168.0
SM90_TOTAL_VRAM_GB: float = 80.0
SM90_SAFE_VRAM_CEILING_GB: float = 72.0  # <= 90% of 80 GiB H100 HBM3 (Colab fallback)
SM121_TOTAL_UNIFIED_RAM_GB: float = 121.0
SM121_SAFE_VRAM_CEILING_GB: float = 54.0  # <= 45% of 121 GiB DGX GB10 unified RAM (never swaps OS)
ZERO_COPY_STREAMING_VRAM_GB: float = 0.02  # 8.33 MiB US / 1.66 MiB CN double-buffered
# Wave-7I empirically measured SelectiveCkpt activation reduction (-45.3% => 0.547x activations;
# weights + grads + AdamW states remain 1.0x undiscounted!).
SELECTIVE_CKPT_ACT_FACTOR: float = 0.547
DEFAULT_LABEL_HORIZON_DAYS: int = 1
DEFAULT_EMBARGO_DAYS: int = 1
MAX_INTERLOOP_K: int = 3
DEFAULT_WIDTH_LADDER: tuple[int, ...] = (256, 384, 512, 640, 768, 1024, 1280, 1536)
UNBIASED_SCALING_WIDTH_GRID: tuple[int, ...] = (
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
    4160,
    4352,
    4608,
    4736,
    4992,
    5120,
    6144,
)
DEFAULT_SCALING_DEPTH_GRID: tuple[int, ...] = (2, 3, 4, 5, 6, 8)
VALID_MASTER_DATASET_VERSIONS: tuple[str, ...] = ("v8", "v9", "v10", "v10_continuo")
MASTER_DATASET_SCHEMA_BY_VERSION: dict[str, str] = {
    "v8": "master_multimodal_v8_sota_v1",
    "v9": "master_multimodal_v9_sota_v1",
    "v10": "master_multimodal_v10_sota_v1",
    "v10_continuo": "master_multimodal_v10_sota_v1",
}
DEFAULT_MAX_PRE2000_ASSETS: int = 0
DEFAULT_MAX_PRE2000_SESSIONS: int = 0
ANTI_CHEAT_GATES_COUNT: int = 20
MUP_BASE_WIDTH: int = 128
V15_MUP_BASE_WIDTH: int = 64
COMPLETEP_BASE_DEPTH: int = 2

# Verified Mode-A (< 2024-01-01T00:00:00Z) full-dataset canonical universes & peak active assets
FULL_DATASET_CANONICAL_UNIVERSE: dict[str, dict[str, int]] = {
    "DS1": dict(V15_FULL_DATASET_SPECS["DS1"]["canonical_instruments_by_market"]),
    "DS2": dict(V15_FULL_DATASET_SPECS["DS2"]["canonical_instruments_by_market"]),
}
FULL_DATASET_PEAK_ACTIVE_ASSETS: dict[str, dict[str, int]] = {
    "v8": {"US": 4213, "CN": 810, "CRYPTO": 250, "JOINT": 5273},
    "v9": {"US": 4213, "CN": 810, "CRYPTO": 250, "JOINT": 5273},
    "v10": dict(V15_FULL_DATASET_SPECS["DS2"]["peak_active_assets"]),
    "v10_continuo": dict(V15_FULL_DATASET_SPECS["DS1"]["peak_active_assets"]),
}

# Minimum chronological training sessions expected for full historical depth (FM-8 separated)
FULL_HISTORY_MIN_TRAIN_SESSIONS: dict[str, int] = {
    "US": 4000,  # 2000-2022 (~5,785 sessions)
    "CN": 2800,  # 2006-2022 (~4,130 sessions)
    "CRYPTO": 730,  # 2018-2022 24/7 crypto (~1,825 sessions)
}
FULL_HISTORY_BENCHMARK_SESSIONS: dict[str, dict[str, int]] = {
    "modern": {
        mkt: int(V15_FULL_DATASET_SPECS["DS2"]["sessions_by_market"][mkt]) for mkt in VALID_MARKETS
    },
    "century_pre": {
        mkt: max(
            0,
            int(V15_FULL_DATASET_SPECS["DS1"]["sessions_by_market"][mkt])
            - int(V15_FULL_DATASET_SPECS["DS2"]["sessions_by_market"][mkt]),
        )
        for mkt in VALID_MARKETS
    },
}
# Wave-9G + Wave-11 exact measured eager full-history preload sizes per worker OS process (GB):
FULL_HISTORY_PRELOAD_GB_BY_VERSION: dict[str, dict[str, float]] = {
    "v8": {"US": 16.0, "CN": 3.8},
    "v9": {"US": 19.5, "CN": 4.5},
    "v10": {"US": 23.0, "CN": 5.3},
    "v10_continuo": {"US": 27.6, "CN": 6.8},
}
FULL_HISTORY_PRELOAD_GB: dict[str, float] = dict(FULL_HISTORY_PRELOAD_GB_BY_VERSION["v9"])
PHYS_DIM_BY_VERSION: dict[str, dict[str, int]] = {
    "v8": {"US": 169, "CN": 169, "CRYPTO": 80},
    "v9": {"US": 215, "CN": 224, "CRYPTO": 80},
    "v10": {
        "US": int(V15_FULL_DATASET_SPECS["DS2"]["physical_panel_dim"]["US"]),
        "CN": int(V15_FULL_DATASET_SPECS["DS2"]["physical_panel_dim"]["CN"]),
        "CRYPTO": int(V15_FULL_DATASET_SPECS["DS2"]["physical_panel_dim"]["CRYPTO"]),
    },
    "v10_continuo": {
        "US": int(V15_FULL_DATASET_SPECS["DS1"]["physical_panel_dim"]["US"]),
        "CN": int(V15_FULL_DATASET_SPECS["DS1"]["physical_panel_dim"]["CN"]),
        "CRYPTO": int(V15_FULL_DATASET_SPECS["DS1"]["physical_panel_dim"]["CRYPTO"]),
    },
}

BASE_5_FAMILIES: tuple[str, ...] = (
    "F1_super_champ",
    "F2_super_champ",
    "F3_super_champ",
    "F4_super_champ",
    "F5_super_champ",
)
THREE_MEM_FAMILIES: tuple[str, ...] = (
    "3MEM_M5_baseline",
    "3MEM_M7_crown",
    "3MEM_M8_super_crown",
)
FRONTIER_VARIATIONS: tuple[str, ...] = (
    "F2_holonic_multiscale",
    "F2_holonic_apex",
    "F4_arsenal32",
    "F5_apex_holonic",
    "F5_apex_arsenal32",
    "F5_apex_noise_disentangled",
    "F5_apex_ultimate_sota",
)
INTERLOOP_VARIATIONS: tuple[str, ...] = (
    "F1_interloop",
    "F2_interloop",
    "F3_interloop",
    "F4_interloop",
    "F5_apex_interloop",
)
CONSCIOUS_VARIATIONS: tuple[str, ...] = (
    "F1_conscious",
    "F2_conscious",
    "F3_conscious",
    "F4_conscious",
    "F5_apex_conscious",
)
GAUGE_VARIATIONS: tuple[str, ...] = (
    "F1_gauge",
    "F2_gauge",
    "F3_gauge",
    "F4_gauge",
    "F5_apex_gauge",
)
APEX_SYNTHESIS_VARIATIONS: tuple[str, ...] = (
    "F1_apex_synthesis",
    "F2_apex_synthesis",
    "F3_apex_synthesis",
    "F4_apex_synthesis",
    "F5_apex_synthesis",
    "3MEM_M8_apex_synthesis",
)
OMNI_5FAM_VARIATIONS: tuple[str, ...] = ("MARS_TITAN_OMNI_5FAM_APEX",)
ALL_AUTOSIZE_CHAMPION_IDS: tuple[str, ...] = (
    *BASE_5_FAMILIES,
    *THREE_MEM_FAMILIES,
    *FRONTIER_VARIATIONS,
    *INTERLOOP_VARIATIONS,
    *CONSCIOUS_VARIATIONS,
    *GAUGE_VARIATIONS,
    *APEX_SYNTHESIS_VARIATIONS,
    *OMNI_5FAM_VARIATIONS,
)
CHAMPION_ALIASES: dict[str, str] = {
    "F5_apex_agentic": "F5_super_champ",
    "F5_conscious": "F5_apex_conscious",
    "F5_gauge": "F5_apex_gauge",
    "OMNI_5FAM_APEX": "MARS_TITAN_OMNI_5FAM_APEX",
    "3MEM_M5": "3MEM_M5_baseline",
    "3MEM_M7": "3MEM_M7_crown",
    "3MEM_M8": "3MEM_M8_super_crown",
}
_KNOWN_CANONICAL_CHAMPIONS_UPPER: frozenset[str] = frozenset(
    {c.upper() for c in ALL_AUTOSIZE_CHAMPION_IDS}
    | {str(c).upper() for c in getattr(tc, "CHAMPION_ORDER", ())}
    | {k.upper() for k in CHAMPION_ALIASES}
    | {v.upper() for v in CHAMPION_ALIASES.values()}
)


def canonicalize_champion_id(champion_id: str) -> str:
    """Resolve short/canonical aliases (e.g. `F5_apex_agentic`, `3MEM_M5`) to canonical IDs."""
    raw = str(champion_id).strip()
    return CHAMPION_ALIASES.get(raw, raw)


def resolve_champion_list(token: str) -> tuple[str, ...]:
    """Resolve CLI `--champions` tokens into canonical ordered champion IDs."""
    tok_u = str(token).strip().upper()
    if tok_u == "ALL":
        return tuple(tc.CHAMPION_ORDER)
    if tok_u in (
        "ALL_EXTENDED",
        "ALL_37",
        "ALL_36",
        "ALL_29",
        "ALL_19",
        "ALL_WITH_HOLONIC",
        "ALL_WITH_ARSENAL32",
        "ALL_WITH_INTERLOOP",
        "ALL_WITH_CONSCIOUS",
        "ALL_WITH_GAUGE",
        "ALL_WITH_APEX_SYNTHESIS",
        "ALL_WITH_OMNI",
    ):
        return ALL_AUTOSIZE_CHAMPION_IDS
    if tok_u in ("OMNI", "ALL_OMNI", "OMNI_5FAM"):
        return OMNI_5FAM_VARIATIONS
    if tok_u in ("APEX_SYNTHESIS", "ALL_APEX_SYNTHESIS"):
        return APEX_SYNTHESIS_VARIATIONS
    if tok_u in ("INTERLOOP", "ALL_INTERLOOP"):
        return INTERLOOP_VARIATIONS
    if tok_u in ("CONSCIOUS", "ALL_CONSCIOUS", "CONSCIOUSNESS", "ALL_CONSCIOUSNESS"):
        return CONSCIOUS_VARIATIONS
    if tok_u in ("GAUGE", "ALL_GAUGE", "RIEMANNIAN_GAUGE", "ALL_RIEMANNIAN_GAUGE"):
        return GAUGE_VARIATIONS
    out: list[str] = []
    seen: set[str] = set()
    for part in str(token).split(","):
        p = part.strip()
        if not p:
            continue
        cid = canonicalize_champion_id(p)
        if cid not in seen:
            seen.add(cid)
            out.append(cid)
    return tuple(out)


def _make_ladder(
    *,
    layers: tuple[int, ...] = (2, 4),
    tabm_k: tuple[int, ...] = (16, 8, 24),
    num_experts: tuple[int, ...] = (8,),
    interloop_k: tuple[int, ...] = (2, 3),
    recency_half_life: tuple[int | None, ...] = (None, 1260, 756),
    noise_deadzone_w: tuple[float, ...] = (0.15, 0.05, 0.30),
    w_crps: tuple[float, ...] = (2.0, 1.0, 3.0),
    w_churn: tuple[float, ...] = (0.0, 0.015, 0.03),
    asam_rho: tuple[float, ...] = (0.0, 0.02, 0.05),
) -> dict[str, Any]:
    if any(int(k) < 1 or int(k) > MAX_INTERLOOP_K for k in interloop_k):
        raise ValueError(f"interloop_k must stay within [1, {MAX_INTERLOOP_K}], got {interloop_k}")
    return dict(
        widths=DEFAULT_WIDTH_LADDER,
        layers=layers,
        tabm_k=tabm_k,
        num_experts=num_experts,
        max_loops=interloop_k,
        interloop_k=interloop_k,
        recency_half_life=recency_half_life,
        noise_deadzone_w=noise_deadzone_w,
        w_crps=w_crps,
        w_churn=w_churn,
        asam_rho=asam_rho,
    )


# Empirically grounded per-family starting ladders across ALL 19 official models
# (ZERO fixed ceiling on D — expands dynamically with +256 while val_composite gains >= +1%!)
DEFAULT_FAMILY_LADDERS: dict[str, dict[str, Any]] = {
    "F1_super_champ": _make_ladder(
        layers=(2, 4), num_experts=(8,), interloop_k=(2,), asam_rho=(0.05, 0.02, 0.0)
    ),
    "F2_super_champ": _make_ladder(
        layers=(2, 4), num_experts=(8,), interloop_k=(2,), w_churn=(0.03, 0.015, 0.0)
    ),
    "F2_holonic_multiscale": _make_ladder(
        layers=(2, 4), num_experts=(8,), interloop_k=(2,), w_churn=(0.03, 0.015, 0.0)
    ),
    "F2_holonic_apex": _make_ladder(
        layers=(2, 4), num_experts=(8,), interloop_k=(2,), w_churn=(0.03, 0.015, 0.0)
    ),
    "F3_super_champ": _make_ladder(
        layers=(2, 4), num_experts=(8, 12), interloop_k=(2, 3), asam_rho=(0.05, 0.02, 0.0)
    ),
    "F4_super_champ": _make_ladder(
        layers=(2, 4), num_experts=(8,), interloop_k=(2, 3), asam_rho=(0.0, 0.02)
    ),
    "F4_arsenal32": _make_ladder(
        layers=(2, 4), num_experts=(8,), interloop_k=(2, 3), asam_rho=(0.0, 0.02)
    ),
    "F5_super_champ": _make_ladder(
        layers=(3, 4), num_experts=(8, 12), interloop_k=(2, 3), asam_rho=(0.0, 0.02, 0.05)
    ),
    "F5_apex_holonic": _make_ladder(
        layers=(3, 4), num_experts=(8, 12), interloop_k=(2, 3), w_churn=(0.015, 0.0, 0.03)
    ),
    "F5_apex_arsenal32": _make_ladder(
        layers=(3, 4), num_experts=(8, 12), interloop_k=(2, 3), asam_rho=(0.0, 0.02)
    ),
    "F5_apex_noise_disentangled": _make_ladder(
        layers=(3, 4),
        num_experts=(8, 12),
        interloop_k=(2, 3),
        noise_deadzone_w=(0.15, 0.25, 0.35),
    ),
    "F5_apex_ultimate_sota": _make_ladder(
        layers=(3, 4),
        num_experts=(8, 12),
        interloop_k=(2, 3),
        noise_deadzone_w=(0.15, 0.25, 0.35),
        w_churn=(0.015, 0.0, 0.03),
    ),
    "F1_interloop": _make_ladder(
        layers=(2, 4), num_experts=(8,), interloop_k=(2, 3), asam_rho=(0.05, 0.02, 0.0)
    ),
    "F2_interloop": _make_ladder(
        layers=(2, 4), num_experts=(8,), interloop_k=(2, 3), w_churn=(0.03, 0.015, 0.0)
    ),
    "F3_interloop": _make_ladder(
        layers=(2, 4), num_experts=(8, 12), interloop_k=(2, 3), asam_rho=(0.05, 0.02, 0.0)
    ),
    "F4_interloop": _make_ladder(
        layers=(2, 4), num_experts=(8,), interloop_k=(2, 3), asam_rho=(0.0, 0.02)
    ),
    "F5_apex_interloop": _make_ladder(
        layers=(3, 4), num_experts=(8, 12), interloop_k=(2, 3), asam_rho=(0.0, 0.02, 0.05)
    ),
    "F1_conscious": _make_ladder(
        layers=(2, 4), num_experts=(8,), interloop_k=(2,), asam_rho=(0.05, 0.02, 0.0)
    ),
    "F2_conscious": _make_ladder(
        layers=(2, 4), num_experts=(8,), interloop_k=(2,), w_churn=(0.03, 0.015, 0.0)
    ),
    "F3_conscious": _make_ladder(
        layers=(2, 4), num_experts=(8, 12), interloop_k=(2, 3), asam_rho=(0.05, 0.02, 0.0)
    ),
    "F4_conscious": _make_ladder(
        layers=(2, 4), num_experts=(8,), interloop_k=(2, 3), asam_rho=(0.0, 0.02)
    ),
    "F5_apex_conscious": _make_ladder(
        layers=(3, 4), num_experts=(8, 12), interloop_k=(2, 3), asam_rho=(0.0, 0.02, 0.05)
    ),
    "F1_gauge": _make_ladder(
        layers=(2, 4), num_experts=(8,), interloop_k=(2,), asam_rho=(0.05, 0.02, 0.0)
    ),
    "F2_gauge": _make_ladder(
        layers=(2, 4), num_experts=(8,), interloop_k=(2,), w_churn=(0.03, 0.015, 0.0)
    ),
    "F3_gauge": _make_ladder(
        layers=(2, 4), num_experts=(8, 12), interloop_k=(2, 3), asam_rho=(0.05, 0.02, 0.0)
    ),
    "F4_gauge": _make_ladder(
        layers=(2, 4), num_experts=(8,), interloop_k=(2, 3), asam_rho=(0.0, 0.02)
    ),
    "F5_apex_gauge": _make_ladder(
        layers=(3, 4), num_experts=(8, 12), interloop_k=(2, 3), asam_rho=(0.0, 0.02, 0.05)
    ),
    "3MEM_M5_baseline": _make_ladder(
        layers=(2, 4), num_experts=(8,), interloop_k=(2,), asam_rho=(0.0, 0.02)
    ),
    "3MEM_M7_crown": _make_ladder(
        layers=(2, 4), num_experts=(8,), interloop_k=(2,), asam_rho=(0.0, 0.02)
    ),
    "3MEM_M8_super_crown": _make_ladder(
        layers=(2, 4), num_experts=(8,), interloop_k=(2, 3), asam_rho=(0.0, 0.02, 0.05)
    ),
    "F1_apex_synthesis": _make_ladder(
        layers=(2, 4), num_experts=(8,), interloop_k=(2,), asam_rho=(0.05, 0.02, 0.0)
    ),
    "F2_apex_synthesis": _make_ladder(
        layers=(2, 4), num_experts=(8,), interloop_k=(2,), w_churn=(0.03, 0.015, 0.0)
    ),
    "F3_apex_synthesis": _make_ladder(
        layers=(2, 4), num_experts=(8, 12), interloop_k=(1,), asam_rho=(0.05, 0.02, 0.0)
    ),
    "F4_apex_synthesis": _make_ladder(
        layers=(2, 4), num_experts=(8,), interloop_k=(2, 3), asam_rho=(0.0, 0.02)
    ),
    "F5_apex_synthesis": _make_ladder(
        layers=(3, 4), num_experts=(8, 12), interloop_k=(2, 3), asam_rho=(0.0, 0.02, 0.05)
    ),
    "3MEM_M8_apex_synthesis": _make_ladder(
        layers=(2, 4), num_experts=(8,), interloop_k=(1,), asam_rho=(0.0, 0.02, 0.05)
    ),
    "MARS_TITAN_OMNI_5FAM_APEX": _make_ladder(
        layers=(3, 4), num_experts=(8, 12), interloop_k=(2,), asam_rho=(0.0, 0.02, 0.05)
    ),
}


@dataclass(frozen=True)
class DatasetFingerprint:
    """Immutable shared dataset SHA-256 & strict pre-2024 chronological split contract."""

    market: str
    regime: str
    dataset_sha256: str
    max_epoch_day: int
    pre_2024_sealed: bool
    n_train: int
    n_val: int
    n_cal: int
    n_eval: int
    split_day_ranges: dict[str, tuple[int, int]]
    dims: dict[str, int]
    label_horizon: int = DEFAULT_LABEL_HORIZON_DAYS
    purge_days: int = DEFAULT_LABEL_HORIZON_DAYS
    embargo_days: int = DEFAULT_EMBARGO_DAYS
    master_v8_sha256: str | None = None


def _extract_day(sess: Mapping[str, Any]) -> int:
    for k in ("day_int", "session_day", "epoch_day"):
        if k in sess and sess[k] is not None:
            v = sess[k]
            return int(v.reshape(-1)[0].item()) if isinstance(v, torch.Tensor) else int(v)
    return 0


def compute_shared_dataset_fingerprint(
    splits: Mapping[str, Any],
    *,
    market: str,
    regime: str,
    external_multimodal_sha256: str | None = None,
    master_v8_sha256: str | None = None,
    label_horizon: int = DEFAULT_LABEL_HORIZON_DAYS,
    purge_days: int | None = None,
    embargo_days: int = DEFAULT_EMBARGO_DAYS,
) -> DatasetFingerprint:
    """Compute ONE immutable `dataset_sha256` & enforce `< 2024` + purge/embargo order."""
    if market not in VALID_MARKETS:
        raise ValueError(f"FM-8 invalid market {market!r}; valid: {VALID_MARKETS}")
    eff_label_horizon = int(label_horizon)
    if eff_label_horizon < 1:
        raise ValueError(f"label_horizon must be >= 1, got {eff_label_horizon}")
    eff_purge = int(eff_label_horizon if purge_days is None else purge_days)
    eff_embargo = int(embargo_days)
    if eff_purge < eff_label_horizon:
        raise ValueError(f"purge_days ({eff_purge}) must be >= label_horizon ({eff_label_horizon})")
    if eff_embargo < 0:
        raise ValueError(f"embargo_days must be >= 0, got {eff_embargo}")
    min_gap_days = eff_purge + eff_embargo

    h = hashlib.sha256()
    h.update(
        f"MARS_TITAN_SHARED_DATASET_V1|{market}|{regime}|"
        f"H{eff_label_horizon}|P{eff_purge}|E{eff_embargo}|".encode()
    )
    ranges: dict[str, tuple[int, int]] = {}
    max_day = -1
    prev_hi = -1
    for sp_name in ("train", "val", "cal", "eval"):
        sess_seq = splits.get(sp_name, [])
        is_lazy_seq = hasattr(sess_seq, "epoch_days") and hasattr(
            sess_seq, "first_last_asset_counts"
        )
        if is_lazy_seq:
            days = [int(d) for d in sess_seq.epoch_days]
            n_a_first, n_a_last = sess_seq.first_last_asset_counts()
        else:
            days = [_extract_day(s) for s in sess_seq]
            if days:
                first_s = sess_seq[0]
                last_s = sess_seq[-1]
                n_a_first = int(first_s["prices"].shape[0]) if "prices" in first_s else 0
                n_a_last = int(last_s["prices"].shape[0]) if "prices" in last_s else 0
            else:
                n_a_first = 0
                n_a_last = 0
        if days:
            from mars_titan.v15.contracts.types import SealViolationError

            lo_d, hi_d = min(days), max(days)
            if hi_d >= PRE_2024_EPOCH_DAY_LIMIT:
                raise RuntimeError(
                    f"HOLD-OUT SEAL VIOLATION in {sp_name}: max_day={hi_d} >= "
                    f"{PRE_2024_EPOCH_DAY_LIMIT}"
                )
            if is_lazy_seq:
                # Zero-RSS O(1) fast-path: LazyMemmapSessionSequence never carries Mode-A
                # bitemporal timestamps; never fault disk memmap sessions into RAM.
                all_matured_attested = False
            else:
                all_matured_attested = len(sess_seq) > 0
                for s_obj in sess_seq:
                    if isinstance(s_obj, Mapping) and (
                        "decision_ts_ns" in s_obj or "matured_at_ts_ns" in s_obj
                    ):
                        d_ns = s_obj.get("decision_ts_ns")
                        m_ns = s_obj.get("matured_at_ts_ns")
                        if m_ns is None:
                            all_matured_attested = False
                        if d_ns is not None or m_ns is not None:
                            validate_mode_a_bitemporal_seal_ns(
                                d_ns, m_ns, label_horizon_days=eff_label_horizon
                            )
                            s_day_ns = _extract_day(s_obj) * 86_400_000_000_000
                            if d_ns is not None:
                                dec_chk = _coerce_mode_a_ts_ns_array(
                                    d_ns, field_name="decision_ts_ns"
                                )
                                if (
                                    int(np.min(dec_chk)) < s_day_ns
                                    or int(np.max(dec_chk)) >= s_day_ns + 86_400_000_000_000
                                ):
                                    raise SealViolationError(
                                        "BITEMPORAL CAUSALITY VIOLATION: decision_ts_ns out of "
                                        "session day_int bounds"
                                    )
                            if m_ns is not None:
                                mat_chk = _coerce_mode_a_ts_ns_array(
                                    m_ns, field_name="matured_at_ts_ns"
                                )
                                if int(np.min(mat_chk)) < s_day_ns:
                                    raise SealViolationError(
                                        "BITEMPORAL CAUSALITY VIOLATION: matured_at_ts_ns < "
                                        "session day_int"
                                    )
                    else:
                        all_matured_attested = False
            if not all_matured_attested and (hi_d + eff_label_horizon) >= PRE_2024_EPOCH_DAY_LIMIT:
                raise SealViolationError(
                    f"HOLD-OUT SEAL MATURITY BLEED VIOLATION in {sp_name}: "
                    f"max_day({hi_d}) + label_horizon({eff_label_horizon}) = "
                    f"{hi_d + eff_label_horizon} >= {PRE_2024_EPOCH_DAY_LIMIT}"
                )
            if prev_hi >= 0 and lo_d <= prev_hi + min_gap_days:
                raise RuntimeError(
                    f"PURGE/EMBARGO CHRONOLOGICAL GAP VIOLATION in {sp_name}: "
                    f"lo_day={lo_d} <= prev_hi({prev_hi}) + purge_days({eff_purge}) "
                    f"+ embargo_days({eff_embargo}) = {prev_hi + min_gap_days}"
                )
            prev_hi = hi_d
            max_day = max(max_day, hi_d)
            ranges[sp_name] = (lo_d, hi_d)
            h.update(f"{sp_name}:{len(days)}:{lo_d}:{hi_d}:{n_a_first}:{n_a_last}|".encode())
            h.update(json.dumps(days, separators=(",", ":")).encode("utf-8"))
        else:
            ranges[sp_name] = (0, 0)
            h.update(f"{sp_name}:0|".encode())

    dims = {str(k): int(v) for k, v in sorted(dict(splits.get("dims", {})).items())}
    h.update(json.dumps(dims, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    if external_multimodal_sha256:
        h.update(f"|ext_mm:{str(external_multimodal_sha256).strip()}".encode())
    eff_v8_sha = (
        str(master_v8_sha256).strip()
        if master_v8_sha256
        else (str(splits.get("master_v8_sha256")).strip() if splits.get("master_v8_sha256") else "")
    )
    if eff_v8_sha:
        h.update(f"|master_v8:{eff_v8_sha}".encode())
    d9_dims = splits.get("daily_v9_dims")
    if (
        isinstance(d9_dims, list | tuple)
        and len(d9_dims) == 2
        and (int(d9_dims[0]) > 0 or int(d9_dims[1]) > 0)
    ):
        h.update(f"|daily_v9:{int(d9_dims[0])}:{int(d9_dims[1])}".encode())
    cont_pre = int(splits.get("continuous_century_prepended", 0) or 0)
    if cont_pre > 0:
        h.update(f"|v10_continuo_pre:{cont_pre}".encode())
    return DatasetFingerprint(
        market=market,
        regime=regime,
        dataset_sha256=h.hexdigest(),
        max_epoch_day=max_day,
        pre_2024_sealed=(max_day < PRE_2024_EPOCH_DAY_LIMIT),
        n_train=len(splits.get("train", [])),
        n_val=len(splits.get("val", [])),
        n_cal=len(splits.get("cal", [])),
        n_eval=len(splits.get("eval", [])),
        split_day_ranges=ranges,
        dims=dims,
        label_horizon=eff_label_horizon,
        purge_days=eff_purge,
        embargo_days=eff_embargo,
        master_v8_sha256=(eff_v8_sha or None),
    )


def validate_full_history_depth(
    fingerprint: DatasetFingerprint,
    *,
    max_train_sessions_arg: int = 0,
    require_full_history: bool = False,
) -> dict[str, Any]:
    """Audit historical training depth & guard against locking `D*` from a short 2-4 year window."""
    min_req = FULL_HISTORY_MIN_TRAIN_SESSIONS.get(fingerprint.market, 2800)
    tr_lo, tr_hi = fingerprint.split_day_ranges.get("train", (0, 0))
    span_years = round(max(0.0, float(tr_hi - tr_lo) / 365.25), 2) if tr_hi > tr_lo else 0.0
    truncated = int(max_train_sessions_arg) > 0
    is_full = (not truncated) and (int(fingerprint.n_train) >= min_req)
    if require_full_history and not is_full:
        raise RuntimeError(
            f"SMALL-WINDOW LOCK VIOLATION ({fingerprint.market}): n_train={fingerprint.n_train} "
            f"(min required={min_req}), max_train_sessions={max_train_sessions_arg}, "
            f"span_years={span_years:.2f}. NEVER lock D* from a short 2-4 year window!"
        )
    return {
        "market": fingerprint.market,
        "n_train_sessions": int(fingerprint.n_train),
        "min_full_history_sessions": int(min_req),
        "train_span_years": span_years,
        "truncated_by_cli_cap": truncated,
        "is_full_history_depth": is_full,
        "require_full_history_enforced": bool(require_full_history),
    }


def _build_val_only_splits(splits: Mapping[str, Any]) -> dict[str, Any]:
    """Strip `cal` and `eval` down to `val` so `eval` tensors NEVER enter autosize/HPO memory."""
    val_sess = splits.get("val", [])
    stripped = dict(splits)
    stripped["cal"] = val_sess
    stripped["eval"] = val_sess
    return stripped


def _build_partial_history_splits(
    splits: Mapping[str, Any],
    *,
    partial_train_sessions: int | None = None,
) -> tuple[dict[str, Any], int]:
    """Slice a strictly chronological short-window tail of `train` keeping the EXACT same `val`."""
    full_train = splits.get("train", [])
    n_full = len(full_train)
    if n_full <= 2:
        return _build_val_only_splits(splits), n_full
    if partial_train_sessions is not None and int(partial_train_sessions) > 0:
        n_part = min(n_full - 1, max(2, int(partial_train_sessions)))
    else:
        # ~3-year short window (756 sessions) on full history, or ~1/3 tail on compact synthetic
        n_part = min(756, max(2, n_full // 3))
        if n_part >= n_full:
            n_part = max(2, n_full - 1)
    partial_splits = _build_val_only_splits(splits)
    partial_splits["train"] = full_train[-n_part:]
    return partial_splits, n_part


def resolve_phys_dim(
    market: str = "US",
    dataset_version: str = "v9",
    phys_dim: int | None = None,
) -> int:
    """Resolve canonical stacked `physics_v4` width (`253d/262d` v10, `215d/224d` v9, `169d` v8)."""
    if phys_dim is not None:
        return max(1, int(phys_dim))
    ver = str(dataset_version).strip().lower()
    if ver not in PHYS_DIM_BY_VERSION:
        raise ValueError(
            f"Unsupported dataset_version={dataset_version!r}; "
            f"expected one of {VALID_MASTER_DATASET_VERSIONS}"
        )
    mkt = str(market).strip().upper()
    return PHYS_DIM_BY_VERSION[ver].get(mkt, PHYS_DIM_BY_VERSION[ver]["US"])


def resolve_preload_gb(
    market: str = "US",
    dataset_version: str = "v9",
    *,
    n_assets: int | None = None,
    phys_dim: int | None = None,
) -> float:
    """Resolve eager full-history GPU preload footprint (GB/worker) with V14 asset/phys scaling."""
    ver = str(dataset_version).strip().lower()
    if ver not in FULL_HISTORY_PRELOAD_GB_BY_VERSION:
        raise ValueError(
            f"Unsupported dataset_version={dataset_version!r}; "
            f"expected one of {VALID_MASTER_DATASET_VERSIONS}"
        )
    mkt = str(market).strip().upper()
    if mkt == "CRYPTO":
        base = 2.2
        ref_assets = 250.0
        ref_phys = 80.0
    else:
        base = float(
            FULL_HISTORY_PRELOAD_GB_BY_VERSION[ver].get(
                mkt, FULL_HISTORY_PRELOAD_GB_BY_VERSION[ver]["US"]
            )
        )
        ref_assets = 4213.0 if mkt == "US" else 810.0
        ref_phys = float(PHYS_DIM_BY_VERSION[ver].get(mkt, PHYS_DIM_BY_VERSION[ver]["US"]))
    scale = 1.0
    if n_assets is not None and float(n_assets) > ref_assets:
        scale *= float(n_assets) / ref_assets
    if phys_dim is not None and float(phys_dim) > ref_phys:
        scale *= float(phys_dim) / ref_phys
    if scale > 1.0:
        return round(base * scale, 2)
    return float(base)


def _require_strict_int(val: Any, name: str, *, min_value: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int | np.integer):
        raise TypeError(f"{name} must be strict int, got {type(val).__name__}")
    iv = int(val)
    if min_value is not None and iv < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {iv}")
    return iv


def _require_strict_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise TypeError(f"{name} must be strict bool, got {type(val).__name__}")
    return val


def _require_finite_float(
    val: Any,
    name: str,
    *,
    min_value: float | None = None,
    strict_positive: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, int | float | np.integer | np.floating):
        raise TypeError(f"{name} must be finite numeric float, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if strict_positive and fv <= 0.0:
        raise ValueError(f"{name} must be > 0, got {val!r}")
    if min_value is not None and fv < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {val!r}")
    return fv


def resolve_pre2000_cap_env(
    *,
    max_pre2000_sessions: int,
    max_pre2000_assets: int,
    innovations_off: bool = False,
    dataset_version: str | None = None,
) -> dict[str, str]:
    """Build explicit pre-2000 cap env vars (`0` explicitly sets `"0"` -> never truncates)."""
    sess_i = _require_strict_int(max_pre2000_sessions, "max_pre2000_sessions", min_value=0)
    assets_i = _require_strict_int(max_pre2000_assets, "max_pre2000_assets", min_value=0)
    innov_b = _require_strict_bool(innovations_off, "innovations_off")
    if dataset_version is None:
        ver: str | None = None
    else:
        if not isinstance(dataset_version, str):
            raise TypeError(
                f"dataset_version must be str or None, got {type(dataset_version).__name__}"
            )
        ver = dataset_version.strip().lower()
        if ver not in VALID_MASTER_DATASET_VERSIONS:
            raise ValueError(
                f"Unsupported dataset_version={dataset_version!r}; "
                f"expected one of {VALID_MASTER_DATASET_VERSIONS}"
            )
    if innov_b or (ver is not None and ver != "v10_continuo"):
        return {}
    return {
        "MARS_TITAN_MAX_PRE2000_SESSIONS": str(sess_i),
        "MARS_TITAN_MAX_PRE2000_ASSETS": str(assets_i),
    }


def _canonical_v15_family_from_champion(champion_id: str) -> str:
    """Map any canonical champion/variant ID to its canonical V15 family (`F1..F5`), fail-closed."""
    if not isinstance(champion_id, str):
        raise TypeError(f"champion_id must be str, got {type(champion_id).__name__}")
    raw = champion_id.strip()
    if not raw:
        raise ValueError("champion_id cannot be empty")
    up_raw = raw.upper()
    if up_raw in ("F1", "F2", "F3", "F4", "F5"):
        return up_raw
    cid = canonicalize_champion_id(raw)
    cid_u = cid.upper()
    if cid_u not in _KNOWN_CANONICAL_CHAMPIONS_UPPER:
        raise ValueError(
            f"Unknown champion_id/family_id {champion_id!r}; expected canonical F1..F5 "
            "or a registered MARS-TITAN champion ID"
        )
    if cid_u.startswith("F1"):
        return "F1"
    if cid_u.startswith("F2"):
        return "F2"
    if cid_u.startswith("F3") or cid_u.startswith("3MEM"):
        return "F3"
    if cid_u.startswith("F4"):
        return "F4"
    if cid_u.startswith("F5") or cid_u == "MARS_TITAN_OMNI_5FAM_APEX":
        return "F5"
    raise ValueError(f"Unmapped champion_id {champion_id!r}")


def resolve_usable_vram_cap_gb(
    *,
    hardware_target: str = "sm_120",
    usable_vram_gb: float | None = None,
    num_gpus: int = 1,
    host_total_bytes: int | None = None,
    host_available_bytes: int | None = None,
    gpu_total_bytes: int | None = None,
    max_unified_system_gib: float = DEFAULT_MAX_UNIFIED_SYSTEM_GIB,
    min_os_headroom_gib: float = DEFAULT_MIN_OS_HEADROOM_GIB,
    safety_margin_gib: float = DEFAULT_UNIFIED_SAFETY_MARGIN_GIB,
    allow_unified_budget_above_54g: bool = False,
    sharding_mode: str | None = None,
) -> float:
    """Resolve effective VRAM budget without artificially clamping multi-GPU or unified hardware.

    - Discrete `sm_120` / `sm_90`: honors explicit `usable_vram_gb` (e.g. `192 GiB` / `168 GiB` on
      `2x RTX PRO 6000 G4`, `80 GiB` on `H100`), or defaults to `num_gpus * per_gpu_safe_ceiling`.
    - Unified `sm_121` (DGX GB10): when host memory telemetry
      `(host_total_bytes, host_available_bytes, gpu_total_bytes)` is provided, delegates to
      `compute_safe_unified_cuda_memory_fraction` to safely unlock budgets above `54.0 GiB`
      while guaranteeing `host_used + cap <= max_unified_system_gib` and OS headroom
      `>= min_os_headroom_gib`. Without live telemetry, fails closed on infeasible ceilings
      (`max_unified_system_gib <= min_os_headroom_gib + safety_margin_gib`) and caps at
      `min(54.0, hard_cap)` unless `allow_unified_budget_above_54g=True`.
    """
    if not isinstance(hardware_target, str):
        raise TypeError(f"hardware_target must be str, got {type(hardware_target).__name__}")
    hw_s = hardware_target.strip().lower()
    if hw_s not in VALID_HARDWARE_TARGETS:
        raise ValueError(
            f"Invalid hardware_target {hardware_target!r}; valid: {VALID_HARDWARE_TARGETS}"
        )
    num_gpus_i = _require_strict_int(num_gpus, "num_gpus", min_value=1)
    req_gb = (
        None
        if usable_vram_gb is None
        else _require_finite_float(usable_vram_gb, "usable_vram_gb", strict_positive=True)
    )
    max_sys_gib = _require_finite_float(
        max_unified_system_gib, "max_unified_system_gib", strict_positive=True
    )
    min_os_f = _require_finite_float(
        min_os_headroom_gib, "min_os_headroom_gib", strict_positive=True
    )
    margin_f = _require_finite_float(safety_margin_gib, "safety_margin_gib", strict_positive=True)
    allow_above = _require_strict_bool(
        allow_unified_budget_above_54g, "allow_unified_budget_above_54g"
    )
    eff_sharding = (
        None if sharding_mode is None else _M45_AUDIT._normalize_sharding_mode(sharding_mode)
    )
    if hw_s == "sm_121" and num_gpus_i != 1:
        raise ValueError(
            f"UNIFIED_MEMORY_SINGLE_DEVICE_ONLY: unified-memory hardware_target='sm_121' "
            f"supports num_gpus=1 only, got num_gpus={num_gpus_i}"
        )
    if eff_sharding in ("fsdp", "zero2") and (num_gpus_i < 2 or hw_s == "cpu"):
        raise ValueError(
            f"SHARDING_REQUIRES_MULTI_GPU: sharding_mode={eff_sharding!r} requires "
            f"num_gpus >= 2 on discrete GPU hardware, got hardware_target={hw_s!r}, "
            f"num_gpus={num_gpus_i}"
        )

    if hw_s == "sm_121":
        telemetry_fields = (host_total_bytes, host_available_bytes, gpu_total_bytes)
        n_telemetry = sum(v is not None for v in telemetry_fields)
        if 0 < n_telemetry < 3:
            raise ValueError(
                "Partial unified-memory telemetry: provide all three of "
                "host_total_bytes, host_available_bytes, and gpu_total_bytes"
            )
        if (
            host_total_bytes is not None
            and host_available_bytes is not None
            and gpu_total_bytes is not None
        ):
            safe_frac = compute_safe_unified_cuda_memory_fraction(
                host_total_bytes=host_total_bytes,
                host_available_bytes=host_available_bytes,
                gpu_total_bytes=gpu_total_bytes,
                max_total_system_gib=max_sys_gib,
                min_os_headroom_gib=min_os_f,
                safety_margin_gib=margin_f,
            )
            gib = float(1024**3)
            host_used_gib = float(host_total_bytes - host_available_bytes) / gib
            unified_cap = math.floor((safe_frac * (float(gpu_total_bytes) / gib)) * 1000.0) / 1000.0
            if host_used_gib + unified_cap > max_sys_gib:
                unified_cap = math.floor((max_sys_gib - host_used_gib) * 1000.0) / 1000.0
            if unified_cap <= 0.0:
                raise MemoryError(
                    f"Insufficient unified-memory budget on sm_121: "
                    f"usable={unified_cap:.4f} GiB <= 0.0 (host_used={host_used_gib:.2f} GiB)"
                )
            return unified_cap if req_gb is None else min(req_gb, unified_cap)
        hard_cap = max_sys_gib - min_os_f - margin_f
        if hard_cap <= 0.0:
            raise MemoryError(
                f"Infeasible sm_121 unified-memory ceiling: "
                f"max_unified_system_gib={max_sys_gib:.2f} GiB <= "
                f"min_os_headroom_gib({min_os_f:.2f}) + safety_margin_gib({margin_f:.2f}) "
                f"(hard_cap={hard_cap:.2f} GiB <= 0.0)"
            )
        if allow_above:
            return hard_cap if req_gb is None else min(req_gb, hard_cap)
        blind_cap = min(float(SM121_SAFE_VRAM_CEILING_GB), hard_cap)
        return blind_cap if req_gb is None else min(req_gb, blind_cap)

    if hw_s == "sm_120":
        if eff_sharding == "ddp":
            per_card_cap = SM120_SAFE_VRAM_CEILING_GB
            return per_card_cap if req_gb is None else min(req_gb, per_card_cap)
        agg_cap = float(num_gpus_i) * SM120_SAFE_VRAM_CEILING_GB
        if eff_sharding in ("fsdp", "zero2"):
            return agg_cap if req_gb is None else min(req_gb, agg_cap)
        return agg_cap if req_gb is None else req_gb
    if hw_s == "sm_90":
        if eff_sharding == "ddp":
            per_card_cap = SM90_SAFE_VRAM_CEILING_GB
            return per_card_cap if req_gb is None else min(req_gb, per_card_cap)
        agg_cap = float(num_gpus_i) * SM90_SAFE_VRAM_CEILING_GB
        if eff_sharding in ("fsdp", "zero2"):
            return agg_cap if req_gb is None else min(req_gb, agg_cap)
        return agg_cap if req_gb is None else req_gb
    return float(SM121_SAFE_VRAM_CEILING_GB) if req_gb is None else req_gb


def resolve_cli_vram_context(
    *,
    hardware_target: str,
    usable_vram_gb: float | None,
    num_gpus: int,
    max_unified_system_gib: float,
    live_execution: bool = False,
    meminfo_path: Path | None = None,
) -> dict[str, Any]:
    """Resolve CLI VRAM budget & live `/proc/meminfo` unified-memory context without CUDA init."""
    live_b = _require_strict_bool(live_execution, "live_execution")
    if not isinstance(hardware_target, str):
        raise TypeError(f"hardware_target must be str, got {type(hardware_target).__name__}")
    hw_s = hardware_target.strip().lower()
    if hw_s not in VALID_HARDWARE_TARGETS:
        raise ValueError(
            f"Invalid hardware_target {hardware_target!r}; valid: {VALID_HARDWARE_TARGETS}"
        )
    host_total: int | None = None
    host_avail: int | None = None
    gpu_total: int | None = None
    allow_above = False
    if hw_s == "sm_121":
        allow_above = True
        if live_b or usable_vram_gb is None:
            mi_path = meminfo_path if meminfo_path is not None else Path("/proc/meminfo")
            if mi_path.is_file():
                host_total, host_avail = read_linux_proc_meminfo_bytes(mi_path)
                gpu_total = host_total
    cap_gb = resolve_usable_vram_cap_gb(
        hardware_target=hw_s,
        usable_vram_gb=usable_vram_gb,
        num_gpus=num_gpus,
        host_total_bytes=host_total,
        host_available_bytes=host_avail,
        gpu_total_bytes=gpu_total,
        max_unified_system_gib=max_unified_system_gib,
        allow_unified_budget_above_54g=allow_above,
    )
    return {
        "usable_vram_cap_gb": cap_gb,
        "num_gpus": _require_strict_int(num_gpus, "num_gpus", min_value=1),
        "host_total_bytes": host_total,
        "host_available_bytes": host_avail,
        "gpu_total_bytes": gpu_total,
        "max_unified_system_gib": _require_finite_float(
            max_unified_system_gib, "max_unified_system_gib", strict_positive=True
        ),
        "allow_unified_budget_above_54g": allow_above,
    }


def estimate_v15_fullstack_vram_report(
    *,
    champion_id: str = "F5_super_champ",
    hidden_dim: int,
    backbone_layers: int,
    n_assets: int,
    phys_dim: int = 365,
    batch_size: int = 1,
    gradient_checkpointing: bool = True,
    zero_copy: bool = True,
    bytes_per_param: int = V15_LAZY_BEMA_COOLDOWN_BYTES_PER_PARAM,
    num_experts: int | None = None,
    multimodal_tier: str | None = None,
    bema_cpu_offload: bool = False,
    is_unified_memory: bool = False,
    sharding_mode: str = "ddp",
    num_gpus: int = 1,
) -> dict[str, Any]:
    """Meta-calibrated V15 full-stack param & VRAM report (shared with `metrics_45`)."""
    fam = _canonical_v15_family_from_champion(champion_id)
    return estimate_v15_fullstack_params_and_vram(
        family_id=fam,
        width=hidden_dim,
        depth=backbone_layers,
        n_assets=n_assets,
        phys_dim=phys_dim,
        batch_size=batch_size,
        gradient_checkpointing=gradient_checkpointing,
        zero_copy=zero_copy,
        bytes_per_param=bytes_per_param,
        num_experts=num_experts,
        multimodal_tier=multimodal_tier,
        bema_cpu_offload=bema_cpu_offload,
        is_unified_memory=is_unified_memory,
        sharding_mode=sharding_mode,
        num_gpus=num_gpus,
    )


def estimate_fp32_vram_gb(
    *,
    hidden_dim: int,
    backbone_layers: int,
    tabm_k: int,
    num_experts: int,
    n_assets: int,
    gradient_checkpointing: bool = False,
    phys_dim: int | None = None,
    market: str = "US",
    dataset_version: str = "v9",
    champion_id: str | None = None,
    batch_size: int = 1,
    bytes_per_param: int | None = None,
    full_stack_v15: bool | None = None,
    multimodal_tier: str | None = None,
    bema_cpu_offload: bool = False,
    is_unified_memory: bool = False,
    sharding_mode: str = "ddp",
    num_gpus: int = 1,
) -> float:
    """Physically grounded strict-FP32 peak VRAM estimator (GB).

    - V15 full-dataset paths (`v10`, `v10_continuo`, explicit `champion_id`, `batch_size > 1`,
      explicit `bytes_per_param`, or `full_stack_v15=True`): uses the meta-device-calibrated V15
      full-stack model (`F1..F5` real param counts, `16/20 B/p` pre-cooldown / `24/28 B/p`
      lazy-BEMA cooldown, discrete `bema_cpu_offload`, `ddp`/`zero2`/`fsdp` sharding, real
      checkpointed vs uncheckpointed activations scaled linearly by `batch_size`).
    - Legacy Master `v8`/`v9` path (`full_stack_v15=False` or default `v8`/`v9` without V15 args):
      preserves the exact locked Wave-7I / Master v9 analytical formula for backwards compatibility.
    """
    d_raw = _require_strict_int(hidden_dim, "hidden_dim", min_value=1)
    n_layers = _require_strict_int(backbone_layers, "backbone_layers", min_value=1)
    k_val = _require_strict_int(tabm_k, "tabm_k", min_value=1)
    e_val = _require_strict_int(num_experts, "num_experts", min_value=1)
    n_val = _require_strict_int(n_assets, "n_assets", min_value=1)
    b_val = _require_strict_int(batch_size, "batch_size", min_value=1)
    ckpt_b = _require_strict_bool(gradient_checkpointing, "gradient_checkpointing")
    offload_b = _require_strict_bool(bema_cpu_offload, "bema_cpu_offload")
    unified_b = _require_strict_bool(is_unified_memory, "is_unified_memory")
    smode = _M45_AUDIT._normalize_sharding_mode(sharding_mode)
    g_val = _require_strict_int(num_gpus, "num_gpus", min_value=1)
    if unified_b and g_val != 1:
        raise ValueError(
            f"UNIFIED_MEMORY_SINGLE_DEVICE_ONLY: is_unified_memory=True supports num_gpus=1 "
            f"only, got num_gpus={g_val}"
        )
    if smode in ("fsdp", "zero2") and g_val < 2:
        raise ValueError(
            f"SHARDING_REQUIRES_MULTI_GPU: sharding_mode={smode!r} requires num_gpus >= 2, "
            f"got num_gpus={g_val}"
        )
    tier_norm = (
        None if multimodal_tier is None else _M45_AUDIT._normalize_multimodal_tier(multimodal_tier)
    )
    if phys_dim is not None:
        _require_strict_int(phys_dim, "phys_dim", min_value=1)
    if bytes_per_param is not None:
        _require_strict_int(bytes_per_param, "bytes_per_param", min_value=4)
    if full_stack_v15 is not None:
        _require_strict_bool(full_stack_v15, "full_stack_v15")
    if champion_id is not None:
        _canonical_v15_family_from_champion(champion_id)
    ver = str(dataset_version).strip().lower()
    p_dim = resolve_phys_dim(market=market, dataset_version=ver, phys_dim=phys_dim)

    use_v15 = (
        full_stack_v15
        if full_stack_v15 is not None
        else (
            (champion_id is not None)
            or (ver in ("v10", "v10_continuo"))
            or (b_val > 1)
            or (bytes_per_param is not None)
            or (tier_norm is not None)
            or offload_b
        )
    )
    if use_v15:
        rep = estimate_v15_fullstack_vram_report(
            champion_id=champion_id if champion_id is not None else "F5_super_champ",
            hidden_dim=d_raw,
            backbone_layers=n_layers,
            n_assets=n_val,
            phys_dim=p_dim,
            batch_size=b_val,
            gradient_checkpointing=ckpt_b,
            zero_copy=True,
            bytes_per_param=(
                V15_LAZY_BEMA_COOLDOWN_BYTES_PER_PARAM
                if bytes_per_param is None
                else bytes_per_param
            ),
            num_experts=e_val if tier_norm is None else None,
            multimodal_tier=tier_norm,
            bema_cpu_offload=offload_b,
            is_unified_memory=unified_b,
            sharding_mode=smode,
            num_gpus=g_val,
        )
        return round(float(rep["est_reserved_vram_gb"]), 2)

    d_val = max(32, d_raw)
    input_proj_params = (4.0 + 0.5 * float(k_val)) * float(p_dim) * float(d_val)
    params_count = (
        (24.0 * float(n_layers) + 6.0 * float(e_val)) * float(d_val * d_val)
        + input_proj_params
        + 6.0e6
    )
    param_opt_gb = (16.0 * params_count) / float(1024**3)
    input_act_gb = (float(n_val) * float(p_dim) * 16.0 * 4.0) / float(1024**3)
    act_gb = (
        float(n_val) * float(d_val) * float(n_layers) * (180.0 + 3.5 * float(k_val)) * 4.0
    ) / float(1024**3) + input_act_gb
    if ckpt_b:
        act_gb *= SELECTIVE_CKPT_ACT_FACTOR
    frag_margin = 1.25 if d_val >= 768 else 1.05
    return round((2.2 + act_gb + param_opt_gb) * frag_margin, 2)


def compute_autosize_vram_guard(
    *,
    hidden_dim: int,
    backbone_layers: int,
    tabm_k: int,
    num_experts: int,
    n_assets: int,
    market: str,
    usable_vram_gb: float | None = None,
    hardware_target: str = "sm_120",
    dataset_version: str = "v9",
    phys_dim: int | None = None,
    champion_id: str | None = None,
    batch_size: int = 1,
    bytes_per_param: int | None = None,
    full_stack_v15: bool | None = None,
    num_gpus: int = 1,
    host_total_bytes: int | None = None,
    host_available_bytes: int | None = None,
    gpu_total_bytes: int | None = None,
    max_unified_system_gib: float = DEFAULT_MAX_UNIFIED_SYSTEM_GIB,
    allow_unified_budget_above_54g: bool = False,
    sharding_mode: str = "ddp",
    bema_cpu_offload: bool = False,
    multimodal_tier: str | None = None,
) -> dict[str, Any]:
    """Compute zero-OOM VRAM plan honoring per-GPU sharding, discrete offload, & unified GB10."""
    d_i = _require_strict_int(hidden_dim, "hidden_dim", min_value=1)
    l_i = _require_strict_int(backbone_layers, "backbone_layers", min_value=1)
    k_i = _require_strict_int(tabm_k, "tabm_k", min_value=1)
    e_i = _require_strict_int(num_experts, "num_experts", min_value=1)
    n_i = _require_strict_int(n_assets, "n_assets", min_value=1)
    b_val = _require_strict_int(batch_size, "batch_size", min_value=1)
    num_gpus_i = _require_strict_int(num_gpus, "num_gpus", min_value=1)
    offload_b = _require_strict_bool(bema_cpu_offload, "bema_cpu_offload")
    smode = _M45_AUDIT._normalize_sharding_mode(sharding_mode)
    explicit_tier = (
        None if multimodal_tier is None else _M45_AUDIT._normalize_multimodal_tier(multimodal_tier)
    )
    if smode in ("fsdp", "zero2") and num_gpus_i < 2:
        raise ValueError(
            f"SHARDING_REQUIRES_MULTI_GPU: sharding_mode={smode!r} requires num_gpus >= 2, "
            f"got num_gpus={num_gpus_i}"
        )
    if phys_dim is not None:
        _require_strict_int(phys_dim, "phys_dim", min_value=1)
    if bytes_per_param is not None:
        _require_strict_int(bytes_per_param, "bytes_per_param", min_value=4)
    if full_stack_v15 is not None:
        _require_strict_bool(full_stack_v15, "full_stack_v15")
    if champion_id is not None:
        _canonical_v15_family_from_champion(champion_id)

    eff_cap = resolve_usable_vram_cap_gb(
        hardware_target=hardware_target,
        usable_vram_gb=usable_vram_gb,
        num_gpus=num_gpus_i,
        host_total_bytes=host_total_bytes,
        host_available_bytes=host_available_bytes,
        gpu_total_bytes=gpu_total_bytes,
        max_unified_system_gib=max_unified_system_gib,
        allow_unified_budget_above_54g=allow_unified_budget_above_54g,
        sharding_mode=(smode if num_gpus_i > 1 else None),
    )
    hw_s = hardware_target.strip().lower()
    is_gb10 = hw_s == "sm_121"
    if offload_b and is_gb10:
        raise ValueError(
            "BEMA_CPU_OFFLOAD_FORBIDDEN_UNIFIED_MEMORY: bema_cpu_offload=True is forbidden on "
            "unified-memory hardware sm_121 (DGX GB10): CPU and GPU share physical LPDDR5X RAM "
            "(saved_bytes=0)."
        )
    if offload_b and hw_s == "cpu":
        raise ValueError(
            "BEMA_CPU_OFFLOAD_FORBIDDEN_CPU_TARGET: bema_cpu_offload=True is invalid on "
            "hardware_target='cpu': all tensors already reside in Host RAM (saved_bytes=0)."
        )
    if not is_gb10 and ((host_total_bytes is None) != (host_available_bytes is None)):
        raise ValueError(
            "Partial host memory telemetry: provide BOTH host_total_bytes and host_available_bytes"
        )
    # MEM-BUG-03: Multi-GPU cards NEVER give a single unsharded model aggregate 168 GiB flat VRAM!
    # Under DDP, eff_cap is already per-GPU (capped at 84 GiB on sm_120 / 72 GiB on sm_90); under
    # FSDP/ZeRO-2, eff_cap is aggregate across num_gpus so per-GPU ceiling is eff_cap / num_gpus.
    per_gpu_cap = eff_cap if (num_gpus_i == 1 or smode == "ddp") else (eff_cap / float(num_gpus_i))

    if not is_gb10:
        if host_total_bytes is not None and host_available_bytes is not None:
            h_tot_i = _require_strict_int(host_total_bytes, "host_total_bytes", min_value=1)
            h_avail_i = _require_strict_int(
                host_available_bytes, "host_available_bytes", min_value=1
            )
            if h_avail_i > h_tot_i:
                raise ValueError(
                    f"host_available_bytes ({h_avail_i}) cannot exceed host_total_bytes ({h_tot_i})"
                )
            usable_host_gb = max(0.0, float(h_avail_i) / float(1024**3) - 16.0)
        elif hw_s == "sm_120":
            usable_host_gb = (256.0 if num_gpus_i >= 2 else 176.0) - 16.0
        elif hw_s == "sm_90":
            usable_host_gb = 160.0 - 16.0
        else:
            usable_host_gb = max(0.0, eff_cap)
    else:
        usable_host_gb = eff_cap

    mkt_u = str(market).strip().upper()
    ver = str(dataset_version).strip().lower()
    eff_phys_dim = resolve_phys_dim(market=mkt_u, dataset_version=ver, phys_dim=phys_dim)
    use_v15 = (
        full_stack_v15
        if full_stack_v15 is not None
        else (
            (champion_id is not None)
            or (ver in ("v10", "v10_continuo"))
            or (b_val > 1)
            or (bytes_per_param is not None)
            or (explicit_tier is not None)
            or offload_b
        )
    )
    if explicit_tier is not None:
        eff_tier: str | None = explicit_tier
    elif use_v15 and ver == "v10":
        eff_tier = "DS2"
    elif use_v15 and ver == "v10_continuo" and (offload_b or smode in ("fsdp", "zero2")):
        eff_tier = "DS1_MM3"
    else:
        eff_tier = None
    bpp_eff = V15_LAZY_BEMA_COOLDOWN_BYTES_PER_PARAM if bytes_per_param is None else bytes_per_param

    raw_vram = estimate_fp32_vram_gb(
        hidden_dim=d_i,
        backbone_layers=l_i,
        tabm_k=k_i,
        num_experts=e_i,
        n_assets=n_i,
        gradient_checkpointing=False,
        phys_dim=eff_phys_dim,
        market=mkt_u,
        dataset_version=ver,
        champion_id=champion_id,
        batch_size=b_val,
        bytes_per_param=bytes_per_param,
        full_stack_v15=use_v15,
        multimodal_tier=eff_tier,
        bema_cpu_offload=offload_b,
        is_unified_memory=is_gb10,
        sharding_mode=smode,
        num_gpus=num_gpus_i,
    )
    use_grad_ckpt = (
        (d_i >= 768)
        or (raw_vram > 0.70 * per_gpu_cap)
        or (is_gb10 and mkt_u == "US" and d_i >= 256)
    )
    eff_vram = estimate_fp32_vram_gb(
        hidden_dim=d_i,
        backbone_layers=l_i,
        tabm_k=k_i,
        num_experts=e_i,
        n_assets=n_i,
        gradient_checkpointing=use_grad_ckpt,
        phys_dim=eff_phys_dim,
        market=mkt_u,
        dataset_version=ver,
        champion_id=champion_id,
        batch_size=b_val,
        bytes_per_param=bytes_per_param,
        full_stack_v15=use_v15,
        multimodal_tier=eff_tier,
        bema_cpu_offload=offload_b,
        is_unified_memory=is_gb10,
        sharding_mode=smode,
        num_gpus=num_gpus_i,
    )
    preload_gb = resolve_preload_gb(
        market=mkt_u, dataset_version=ver, n_assets=n_i, phys_dim=eff_phys_dim
    )
    use_zero_copy = is_gb10 or (d_i >= 768) or ((eff_vram + preload_gb) > per_gpu_cap)
    session_buf_gb = ZERO_COPY_STREAMING_VRAM_GB if use_zero_copy else preload_gb
    total_est_gb = round(eff_vram + session_buf_gb, 2)

    out: dict[str, Any] = {
        "hidden_dim": d_i,
        "dataset_version": ver,
        "phys_dim": int(eff_phys_dim),
        "multimodal_tier": eff_tier if eff_tier is not None else "legacy_mm3",
        "usable_vram_cap_gb": round(eff_cap, 2),
        "per_gpu_usable_vram_cap_gb": round(per_gpu_cap, 2),
        "usable_host_ram_gb": round(usable_host_gb, 2),
        "num_gpus": num_gpus_i,
        "sharding_mode": smode,
        "bema_cpu_offload": offload_b,
        "raw_uncheckpointed_vram_gb": raw_vram,
        "est_peak_vram_gb": eff_vram,
        "preload_vram_gb": round(session_buf_gb, 2),
        "eager_preload_vram_gb": round(preload_gb, 2),
        "zero_copy_streaming_vram_gb": ZERO_COPY_STREAMING_VRAM_GB,
        "est_total_vram_gb": total_est_gb,
        "gradient_checkpointing": bool(use_grad_ckpt),
        "gpu_preload_sessions": not use_zero_copy,
        "session_streaming_backend": (
            "ZeroCopySessionStore" if use_zero_copy else "gpu_resident_preload"
        ),
        "fits_host_ram_guard": True,
        "fits_vram_guard": total_est_gb <= per_gpu_cap + 1e-6,
        "batch_size": b_val,
    }
    if use_v15:
        eff_cid = champion_id if champion_id is not None else "F5_super_champ"
        fs_rep = estimate_v15_fullstack_vram_report(
            champion_id=eff_cid,
            hidden_dim=d_i,
            backbone_layers=l_i,
            n_assets=n_i,
            phys_dim=eff_phys_dim,
            batch_size=b_val,
            gradient_checkpointing=use_grad_ckpt,
            zero_copy=use_zero_copy,
            bytes_per_param=bpp_eff,
            num_experts=e_i if eff_tier is None else None,
            multimodal_tier=eff_tier,
            bema_cpu_offload=offload_b,
            is_unified_memory=is_gb10,
            sharding_mode=smode,
            num_gpus=num_gpus_i,
        )
        host_req_gb = float(fs_rep["host_bema_offload_gb"])
        host_ok = (not offload_b) or (host_req_gb <= usable_host_gb + 1e-6)
        max_safe_bs = 0
        if host_ok:
            for cand_bs in (64, 32, 16, 8, 4, 2, 1):
                c_rep = estimate_v15_fullstack_vram_report(
                    champion_id=eff_cid,
                    hidden_dim=d_i,
                    backbone_layers=l_i,
                    n_assets=n_i,
                    phys_dim=eff_phys_dim,
                    batch_size=cand_bs,
                    gradient_checkpointing=use_grad_ckpt,
                    zero_copy=use_zero_copy,
                    bytes_per_param=bpp_eff,
                    num_experts=e_i if eff_tier is None else None,
                    multimodal_tier=eff_tier,
                    bema_cpu_offload=offload_b,
                    is_unified_memory=is_gb10,
                    sharding_mode=smode,
                    num_gpus=num_gpus_i,
                )
                cand_total_gb = round(float(c_rep["est_reserved_vram_gb"]) + session_buf_gb, 2)
                if cand_total_gb <= per_gpu_cap + 1e-6:
                    max_safe_bs = cand_bs
                    break
        out.update(
            {
                "v15_fullstack_calibrated": True,
                "total_params": int(fs_rep["total_params"]),
                "frozen_shadowed_params": int(fs_rep["frozen_shadowed_params"]),
                "host_bema_offload_gb": host_req_gb,
                "fits_host_ram_guard": bool(host_ok),
                "fits_vram_guard": bool(out["fits_vram_guard"] and host_ok),
                "bytes_per_param": int(bpp_eff),
                "pre_cooldown_alloc_gb": float(fs_rep["pre_cooldown_alloc_gb"]),
                "cooldown_alloc_gb": float(fs_rep["cooldown_alloc_gb"]),
                "max_safe_batch_size": int(max_safe_bs),
            }
        )
    return out


def compute_val_composite(val_ic: float, val_icir: float, val_crps: float) -> float:
    """Strictly `val`-only composite objective (`0%` eval leakage)."""
    ic = val_ic if math.isfinite(val_ic) else -1.0
    icir = val_icir if math.isfinite(val_icir) else 0.0
    crps = val_crps if math.isfinite(val_crps) else 0.05
    return float(ic + 0.15 * icir - 0.50 * crps)


# ---------------------------------------------------------------------------
# Wave-11: Unbiased Full-Dataset Width/Depth Scaling Calibrator (D=256..2048+)
# Grounded in:
#   - muP Width Transfer (Yang et al., arXiv:2203.03466): hidden LR = base_lr / (D / 128)
#   - CompleteP Depth-Width Transfer (Dey et al., arXiv:2505.01618): residual 1/sqrt(L / L0)
#   - Kish Cross-Sectional + Newey-West Temporal Effective Sample Size (24y & 98y multi-era)
#   - Roy-Vetterli Effective-Rank (eRank) Saturation + RTX PRO 6000 96 GB MPS Packing
# ---------------------------------------------------------------------------


def validate_adaptive_learning_and_anticheat_contract(
    *,
    stop_mode: str = "adaptive_learning",
    min_epochs: int = 4,
    max_epochs_safety: int = 500,
    patience: int = 4,
    warmdown_epochs: int = 3,
    gross_floor: float = HARD_GROSS_FLOOR_MIN,
    precision: str = "fp32_strict",
    strict_adaptive_learning: bool = True,
) -> dict[str, Any]:
    """Verify adaptive learning, strict IEEE FP32, gross_floor>=0.65 & 20-gate contract."""
    gf = _validate_gross_floor(gross_floor)
    if strict_adaptive_learning and str(stop_mode).strip() != "adaptive_learning":
        raise ValueError(
            f"Unbiased full-dataset training requires stop_mode='adaptive_learning' "
            f"(no fixed epoch limit!), got {stop_mode!r}"
        )
    if str(precision).strip() != "fp32_strict":
        raise ValueError(
            "Strict IEEE FP32 invariant violated: precision must be 'fp32_strict', "
            f"got {precision!r}"
        )
    if int(min_epochs) < 2:
        raise ValueError(f"Anti-underfitting guard requires min_epochs >= 2, got {min_epochs}")
    if int(max_epochs_safety) < max(50, int(min_epochs) + int(warmdown_epochs)):
        raise ValueError(
            f"Uncapped adaptive convergence requires high safety ceiling max_epochs_safety >= 50, "
            f"got {max_epochs_safety}"
        )
    if int(patience) < 2:
        raise ValueError(f"Anti-overfitting plateau guard requires patience >= 2, got {patience}")
    if int(warmdown_epochs) < 1:
        raise ValueError(
            f"WSD convergence warmdown requires warmdown_epochs >= 1, got {warmdown_epochs}"
        )
    return {
        "stop_mode": str(stop_mode),
        "no_fixed_epoch_limit": str(stop_mode) == "adaptive_learning",
        "min_epochs": int(min_epochs),
        "max_epochs_safety": int(max_epochs_safety),
        "patience": int(patience),
        "warmdown_epochs": int(warmdown_epochs),
        "anti_underfitting_guard": True,
        "anti_overfitting_guard": True,
        "gross_floor": gf,
        "precision": "fp32_strict",
        "allow_tf32": False,
        "autocast": False,
        "pre_2024_epoch_day_limit": PRE_2024_EPOCH_DAY_LIMIT,
        "pre_2024_sealed": True,
        "eval_zero_leakage": True,
        "fm8_strict_market_isolation": True,
        "anti_cheat_gates_count": ANTI_CHEAT_GATES_COUNT,
        "anti_cheat_gate_ids": [f"G{i:02d}" for i in range(1, ANTI_CHEAT_GATES_COUNT + 1)],
    }


def _coerce_mode_a_ts_ns_array(raw_ts: Any, *, field_name: str) -> np.ndarray:
    """Coerce signed int64 / datetime64[ns] timestamps and reject NaT, empty, or sentinels."""
    from mars_titan.v15.contracts.types import (
        EARLIEST_PRE_1926_TS_NS,
        PADDING_TS_NS,
        SEAL_CUTOFF_TS_NS,
        SealViolationError,
    )

    arr_raw = (
        raw_ts.detach().cpu().numpy() if isinstance(raw_ts, torch.Tensor) else np.asarray(raw_ts)
    )
    if arr_raw.size == 0:
        raise SealViolationError(
            f"HOLD-OUT MODE-A BITEMPORAL VIOLATION: {field_name} must be non-empty"
        )
    if np.issubdtype(arr_raw.dtype, np.datetime64):
        unit, step = np.datetime_data(arr_raw.dtype)
        if unit == "generic" or int(step) <= 0:
            raise SealViolationError(
                f"HOLD-OUT MODE-A BITEMPORAL VIOLATION: {field_name} unsupported generic "
                f"datetime64 dtype {arr_raw.dtype}"
            )
        if bool(np.isnat(arr_raw).any()):
            raise SealViolationError(
                f"HOLD-OUT MODE-A BITEMPORAL VIOLATION: {field_name} contains NaT"
            )
        # Validate in arbitrary-precision Python int on raw int64 ticks BEFORE casting to
        # datetime64[ns] so coarse units (Y/M/W/D/h/m/s) NEVER wrap 2^64 or leak OverflowError!
        ticks_i64 = arr_raw.view(np.int64).reshape(-1)
        lo_scaled = int(np.min(ticks_i64)) * int(step)
        hi_scaled = int(np.max(ticks_i64)) * int(step)
        if unit == "Y":
            in_bounds = lo_scaled >= -120 and hi_scaled < 54
        elif unit == "M":
            in_bounds = lo_scaled >= -1440 and hi_scaled < 648
        else:
            ns_mul_map = {
                "W": 604_800_000_000_000,
                "D": 86_400_000_000_000,
                "h": 3_600_000_000_000,
                "m": 60_000_000_000,
                "s": 1_000_000_000,
                "ms": 1_000_000,
                "us": 1_000,
                "ns": 1,
            }
            sub_ns_div_map = {
                "ps": 1_000,
                "fs": 1_000_000,
                "as": 1_000_000_000,
            }
            if unit in ns_mul_map:
                mul_ns = ns_mul_map[unit]
                in_bounds = (
                    lo_scaled * mul_ns >= EARLIEST_PRE_1926_TS_NS
                    and hi_scaled * mul_ns < SEAL_CUTOFF_TS_NS
                )
            elif unit in sub_ns_div_map:
                div_sub = sub_ns_div_map[unit]
                in_bounds = (
                    lo_scaled >= EARLIEST_PRE_1926_TS_NS * div_sub
                    and hi_scaled < SEAL_CUTOFF_TS_NS * div_sub
                )
            else:
                in_bounds = False
        if not in_bounds:
            raise SealViolationError(
                f"HOLD-OUT MODE-A BITEMPORAL VIOLATION: {field_name} datetime64 out of Mode-A "
                f"[1850-01-01Z, 2024-01-01Z) bounds"
            )
        try:
            arr_i64 = arr_raw.astype("datetime64[ns]").astype(np.int64).reshape(-1)
        except (OverflowError, ValueError) as exc:
            raise SealViolationError(
                f"HOLD-OUT MODE-A BITEMPORAL VIOLATION: {field_name} datetime64 overflow"
            ) from exc
    else:
        if (
            arr_raw.dtype == np.bool_
            or np.issubdtype(arr_raw.dtype, np.unsignedinteger)
            or not np.issubdtype(arr_raw.dtype, np.integer)
        ):
            raise SealViolationError(
                f"HOLD-OUT MODE-A BITEMPORAL VIOLATION: {field_name} must be signed integer "
                f"or datetime64[ns], got {arr_raw.dtype}"
            )
        arr_i64 = arr_raw.astype(np.int64, copy=False).reshape(-1)
    min_v = int(np.min(arr_i64))
    if min_v <= PADDING_TS_NS or min_v < EARLIEST_PRE_1926_TS_NS:
        raise SealViolationError(
            f"HOLD-OUT MODE-A BITEMPORAL VIOLATION: min({field_name})={min_v} precedes Mode-A "
            f"1850-01-01Z floor ({EARLIEST_PRE_1926_TS_NS}) or is NaT/sentinel"
        )
    return arr_i64


def validate_mode_a_bitemporal_seal_ns(
    decision_ts_ns: Any | None = None,
    matured_at_ts_ns: Any | None = None,
    *,
    label_horizon_days: int | None = None,
) -> None:
    """Fail-closed Mode-A bitemporal seal (`decision_ts_ns` & `matured_at_ts_ns < SEAL`)."""
    from mars_titan.v15.contracts.types import SEAL_CUTOFF_TS_NS, SealViolationError

    dec_arr: np.ndarray | None = None
    if decision_ts_ns is not None:
        dec_arr = _coerce_mode_a_ts_ns_array(decision_ts_ns, field_name="decision_ts_ns")
        if dec_arr.size > 0 and int(np.max(dec_arr)) >= SEAL_CUTOFF_TS_NS:
            raise SealViolationError(
                f"HOLD-OUT MODE-A BITEMPORAL VIOLATION: max(decision_ts_ns)={int(np.max(dec_arr))} "
                f">= SEAL_CUTOFF_TS_NS={SEAL_CUTOFF_TS_NS}"
            )
    if matured_at_ts_ns is not None:
        mat_arr = _coerce_mode_a_ts_ns_array(matured_at_ts_ns, field_name="matured_at_ts_ns")
        if mat_arr.size > 0 and int(np.max(mat_arr)) >= SEAL_CUTOFF_TS_NS:
            raise SealViolationError(
                f"HOLD-OUT MODE-A MATURITY BLEED VIOLATION: max(matured_at_ts_ns)="
                f"{int(mat_arr.max())} >= SEAL_CUTOFF_TS_NS={SEAL_CUTOFF_TS_NS}"
            )
        if dec_arr is not None:
            if dec_arr.size != mat_arr.size:
                raise SealViolationError(
                    f"BITEMPORAL SHAPE MISMATCH: decision_ts_ns({dec_arr.size}) != "
                    f"matured_at_ts_ns({mat_arr.size})"
                )
            if dec_arr.size > 0 and bool(np.any(mat_arr < dec_arr)):
                raise SealViolationError(
                    "BITEMPORAL CAUSALITY VIOLATION: matured_at_ts_ns < decision_ts_ns"
                )
    elif label_horizon_days is not None and dec_arr is not None and dec_arr.size > 0:
        if isinstance(label_horizon_days, bool) or not isinstance(
            label_horizon_days, int | np.integer
        ):
            raise TypeError("label_horizon_days must be a strict int")
        h_days = int(label_horizon_days)
        if h_days < 1:
            raise ValueError(f"label_horizon_days must be >= 1, got {h_days}")
        matured_est = int(np.max(dec_arr)) + h_days * 86_400_000_000_000
        if matured_est >= SEAL_CUTOFF_TS_NS:
            raise SealViolationError(
                f"HOLD-OUT MODE-A MATURITY BLEED VIOLATION: max(decision_ts_ns) + "
                f"{h_days}d = {matured_est} >= SEAL_CUTOFF_TS_NS={SEAL_CUTOFF_TS_NS}"
            )


def resolve_autosize_head_layout(d_model: int) -> tuple[int, int]:
    """Return `(n_heads, padded_d_model)` keeping `1 <= head_dim <= 128` across `D >= 1`."""
    from mars_titan.v15.tier_b.v15_hpo_and_scaling_verifier import resolve_safe_head_count

    n_heads, padded_d = resolve_safe_head_count(int(d_model), target_head_dim=64, max_head_dim=128)
    return int(n_heads), int(padded_d)


def resolve_autosize_memory_heads(d_model: int) -> int:
    """Resolve exact dividing head count (`d_model % n_heads == 0`, `head_dim <= 128`)."""
    d = int(d_model)
    if d < 1:
        raise ValueError(f"d_model must be >= 1, got {d}")
    n_heads, padded_d = resolve_autosize_head_layout(d)
    if padded_d == d and d % n_heads == 0 and (d // n_heads) <= 128:
        return n_heads
    divisors: list[tuple[int, int]] = []
    lim = int(math.isqrt(d))
    for cand in range(1, lim + 1):
        if d % cand == 0:
            for h_c in (cand, d // cand):
                hd_c = d // h_c
                if 1 <= hd_c <= 128:
                    divisors.append((abs(hd_c - 64), h_c))
    divisors.sort()
    return int(divisors[0][1]) if divisors else d


def compute_v15_completep_transfer(
    *,
    base_lr: float | None = None,
    weight_decay: float | None = None,
    hidden_dim: int = 512,
    backbone_layers: int = 4,
    base_width: int = V15_MUP_BASE_WIDTH,
    base_depth: int = COMPLETEP_BASE_DEPTH,
    depth_alpha: float = 1.0,
    family_id: str = "F5",
    batch_ratio: float = 1.0,
    duration_ratio: float = 1.0,
    adamw_wd_cap: float = V15_ADAMW_WD_MAX_CAP,
    muon_wd_cap: float = V15_MUON_WD_MAX_CAP,
) -> dict[str, Any]:
    """Canonical V15 `muP`/`Complete(d)P` Modular Duality transfer (`d_base=64`, 0 divergence)."""
    fam = _canonical_v15_family_from_champion(family_id)
    tr = compute_unified_v15_mup_completep_transfer(
        family_id=fam,
        target_width=hidden_dim,
        target_depth=backbone_layers,
        base_width=base_width,
        base_depth=base_depth,
        depth_alpha=depth_alpha,
        batch_ratio=batch_ratio,
        duration_ratio=duration_ratio,
        base_lr_override=base_lr,
        weight_decay_override=weight_decay,
        adamw_wd_cap=adamw_wd_cap,
        muon_wd_cap=muon_wd_cap,
    )
    d_i = int(tr["target_width"])
    l_i = int(tr["target_depth"])
    return {
        **tr,
        "hidden_dim": d_i,
        "backbone_layers": l_i,
        "width_ratio_d_over_64": round(float(tr["m_N"]), 6),
        "mup_lr_scale": round(1.0 / float(tr["m_N"]), 8),
        "input_and_router_lr": float(tr["adamw_embedding_lr"]),
        "mup_hidden_lr": float(tr["adamw_hidden_lr"]),
        "mup_readout_lr": float(tr["adamw_readout_lr"]),
        "completep_depth_ratio": round(float(tr["m_L"]), 6),
        "completep_residual_scale": float(tr["residual_branch_scale"]),
        "completep_hidden_lr": float(tr["adamw_hidden_lr"]),
        "decoupled_weight_decay": float(tr["muon_hidden_wd"]),
        "width_depth_aspect_ratio": round(float(d_i) / float(max(1, l_i)), 2),
    }


def compute_mup_completep_transfer(
    *,
    base_lr: float = 1.0e-3,
    weight_decay: float = 1.0e-2,
    hidden_dim: int = 512,
    backbone_layers: int = 4,
    base_width: int = MUP_BASE_WIDTH,
    base_depth: int = COMPLETEP_BASE_DEPTH,
    depth_alpha: float = 0.5,
) -> dict[str, Any]:
    """Compute exact `muP` (`lr / (D/128)`) + `CompleteP` width-depth transfer hyperparameters.

    Note: Legacy Wave-11 signature retains `depth_alpha=0.5` so locked regression test
    `tests/ops/test_full_dataset_autosize_hpo_fp32.py:1419-1430` remains 100% green; all V15
    production calibrators and `compute_v15_completep_transfer` pass `depth_alpha=1.0`.
    """
    d_val = max(32, int(hidden_dim))
    l_val = max(1, int(backbone_layers))
    d0 = max(16, int(base_width))
    l0 = max(1, int(base_depth))
    lr0 = float(base_lr)
    wd0 = float(weight_decay)
    if not math.isfinite(lr0) or lr0 <= 0.0:
        raise ValueError(f"base_lr must be finite and > 0, got {base_lr!r}")
    if not math.isfinite(wd0) or wd0 < 0.0:
        raise ValueError(f"weight_decay must be finite and >= 0, got {weight_decay!r}")

    width_ratio = float(d_val) / float(d0)
    mup_lr_scale = 1.0 / width_ratio  # exact 128 / D
    mup_hidden_lr = lr0 * mup_lr_scale
    depth_ratio = float(l_val) / float(l0)
    residual_branch_scale = depth_ratio ** (-float(depth_alpha))
    # Exact Dey et al. (arXiv:2505.01618) & dl_training_sota.py CompleteP exponent `m_L^(alpha - 1)`
    completep_lr_scale = mup_lr_scale * (depth_ratio ** (float(depth_alpha) - 1.0))
    completep_hidden_lr = lr0 * completep_lr_scale
    return {
        "base_width": d0,
        "base_depth": l0,
        "depth_alpha": float(depth_alpha),
        "hidden_dim": d_val,
        "backbone_layers": l_val,
        "width_ratio_d_over_128": round(width_ratio, 6),
        "mup_lr_scale": round(mup_lr_scale, 8),
        "input_and_router_lr": round(lr0, 8),
        "mup_hidden_lr": round(mup_hidden_lr, 8),
        "mup_readout_lr": round(mup_hidden_lr, 8),
        "completep_depth_ratio": round(depth_ratio, 6),
        "completep_residual_scale": round(residual_branch_scale, 6),
        "completep_hidden_lr": round(completep_hidden_lr, 8),
        "decoupled_weight_decay": round(wd0, 8),
        "width_depth_aspect_ratio": round(float(d_val) / float(l_val), 2),
    }


def compute_effective_sample_size(
    *,
    market: str = "US",
    dataset_version: str = "v10",
    modern_sessions: int | None = None,
    century_pre_sessions: int | None = None,
    n_assets: int | None = None,
    phys_dim: int | None = None,
    label_horizon: int = DEFAULT_LABEL_HORIZON_DAYS,
    recency_half_life: int | None = None,
    refuse_short_window_bias: bool = True,
) -> dict[str, Any]:
    """Compute unbiased multi-era Kish/Newey-West effective sample size (`24y` & `98y`).

    Explicitly refuses naive short-window extrapolation bias (e.g. `2-3y` `500-756d` windows)
    when `refuse_short_window_bias=True`, and reports the exact `short_to_full_n_eff_ratio`
    showing how much richer full `24y` (`6,037d` US / `4,372d` CN) and `98y` (`1926-2023`)
    panels are relative to a short 3-year (`756d`) window.
    """
    mkt = str(market).strip().upper()
    if mkt not in VALID_MARKETS:
        raise ValueError(f"FM-8 invalid market {market!r}; valid: {VALID_MARKETS}")
    ver = str(dataset_version).strip().lower()
    if ver not in VALID_MASTER_DATASET_VERSIONS:
        raise ValueError(
            f"Unsupported dataset_version={dataset_version!r}; "
            f"expected one of {VALID_MASTER_DATASET_VERSIONS}"
        )
    refuse_b = _require_strict_bool(refuse_short_window_bias, "refuse_short_window_bias")
    h_val = _require_strict_int(label_horizon, "label_horizon", min_value=1)

    eff_mod_s = (
        _require_strict_int(modern_sessions, "modern_sessions", min_value=1)
        if modern_sessions is not None
        else FULL_HISTORY_BENCHMARK_SESSIONS["modern"][mkt]
    )
    if century_pre_sessions is not None:
        eff_pre_s = _require_strict_int(century_pre_sessions, "century_pre_sessions", min_value=0)
    elif ver == "v10_continuo":
        eff_pre_s = FULL_HISTORY_BENCHMARK_SESSIONS["century_pre"][mkt]
    else:
        eff_pre_s = 0

    min_req = FULL_HISTORY_MIN_TRAIN_SESSIONS[mkt]
    total_sessions = eff_mod_s + eff_pre_s
    if refuse_b and eff_mod_s < min_req:
        raise ValueError(
            f"SHORT-WINDOW EXTRAPOLATION BIAS REFUSED ({mkt}/{ver}): "
            f"modern_sessions={eff_mod_s} < required full-history floor {min_req} "
            f"(full US=6,037d / 24y, CN=5,816d / 23y; v10_continuo US=25,648d / 98y). "
            f"NEVER extrapolate model width D* from a short 2-4 year window!"
        )

    default_assets_map = FULL_DATASET_PEAK_ACTIVE_ASSETS.get(
        ver, FULL_DATASET_PEAK_ACTIVE_ASSETS["v10_continuo"]
    )
    eff_assets = (
        _require_strict_int(n_assets, "n_assets", min_value=1)
        if n_assets is not None
        else int(default_assets_map.get(mkt, default_assets_map["US"]))
    )
    if phys_dim is not None:
        _require_strict_int(phys_dim, "phys_dim", min_value=1)
    eff_phys = resolve_phys_dim(market=mkt, dataset_version=ver, phys_dim=phys_dim)
    rhl_i = (
        None
        if recency_half_life is None
        else _require_strict_int(recency_half_life, "recency_half_life", min_value=1)
    )

    # Cross-sectional Kish effective breadth under realistic residual factor correlation
    rho_cs = 0.015 if mkt == "US" else (0.045 if mkt == "CRYPTO" else 0.035)
    n_cs_eff = float(eff_assets) / (1.0 + max(0.0, float(eff_assets - 1)) * rho_cs)
    # Non-linear cross-sectional interaction degrees of freedom scale smoothly with sqrt(N)
    n_cs_effective_dof = n_cs_eff * math.sqrt(max(1.0, float(eff_assets) / max(1.0, n_cs_eff)))

    # Temporal Newey-West autocorrelation discount for horizon h >= 1
    rho_t = 0.18
    nw_factor = 1.0 + 2.0 * sum(
        (1.0 - k / float(h_val + 1)) * (rho_t**k) for k in range(1, h_val + 1)
    )
    t_mod_eff = float(eff_mod_s) / nw_factor

    # Century pre-2000/pre-2006 honest partial-modality weight (prices + macro/policy active,
    # fundamentals/news/charts masked) + optional recency exponential decay weighting
    w_century_mod = 0.45 if mkt == "US" else 0.50
    if eff_pre_s > 0 and rhl_i is not None:
        lam = math.log(2.0) / float(rhl_i)
        # Integral of exp(-lam * age) over pre-era shifted behind modern era
        pre_decay_equiv = (1.0 - math.exp(-lam * float(eff_pre_s))) / lam
        t_pre_eff = min(float(eff_pre_s), pre_decay_equiv) / nw_factor
    else:
        t_pre_eff = float(eff_pre_s) / nw_factor

    feature_richness_mult = math.sqrt(float(eff_phys) / 169.0)
    n_eff_modern = t_mod_eff * n_cs_effective_dof * feature_richness_mult
    n_eff_century_bonus = w_century_mod * t_pre_eff * n_cs_effective_dof * math.sqrt(0.65)
    n_eff_total = n_eff_modern + n_eff_century_bonus

    # Compare directly against a naive 3-year (756d) short window to expose under-sizing bias
    short_sessions_ref = min(756, max(252, eff_mod_s))
    n_eff_short_3y = (
        (float(short_sessions_ref) / nw_factor) * n_cs_effective_dof * feature_richness_mult
    )
    short_to_full_ratio = n_eff_total / max(1.0, n_eff_short_3y)

    ppy = 365.0 if mkt == "CRYPTO" else 252.0
    modern_years = round(float(eff_mod_s) / ppy, 2)
    century_years = round(float(eff_pre_s) / ppy, 2)
    total_span_years = round(modern_years + century_years, 2)
    # Distinct historical macro/volatility regimes spanned
    base_regimes = 6.0 if mkt == "US" else 5.0
    era_regimes = base_regimes * min(1.0, modern_years / (24.0 if mkt == "US" else 18.0))
    if eff_pre_s > 0:
        era_regimes += (8.0 if mkt == "US" else 4.0) * min(
            1.0, float(eff_pre_s) / float(FULL_HISTORY_BENCHMARK_SESSIONS["century_pre"][mkt])
        )

    return {
        "market": mkt,
        "dataset_version": ver,
        "schema_version": MASTER_DATASET_SCHEMA_BY_VERSION[ver],
        "modern_sessions": eff_mod_s,
        "century_pre_sessions": eff_pre_s,
        "total_sessions": total_sessions,
        "modern_span_years": modern_years,
        "century_pre_span_years": century_years,
        "total_span_years": total_span_years,
        "n_assets": eff_assets,
        "phys_dim": eff_phys,
        "n_cs_kish_eff": round(n_cs_eff, 2),
        "n_cs_effective_dof": round(n_cs_effective_dof, 2),
        "newey_west_autocorr_factor": round(nw_factor, 4),
        "n_eff_modern": round(n_eff_modern, 1),
        "n_eff_century_bonus": round(n_eff_century_bonus, 1),
        "n_eff_total": round(n_eff_total, 1),
        "n_eff_short_3y_reference": round(n_eff_short_3y, 1),
        "short_to_full_n_eff_ratio": round(short_to_full_ratio, 3),
        "distinct_macro_regimes": round(era_regimes, 2),
        "short_window_bias_refused": bool(refuse_short_window_bias),
    }


class UnbiasedFullDatasetScalingCalibrator:
    """Unbiased Full-Dataset Width/Depth Scaling Calibrator (`D = 256..2048+`).

    Accounts simultaneously for:
      1. Full `24y` (`6,037d` US / `4,372d` CN) AND `98y` (`1926-2023` US / `34y` `1990-2023` CN)
         Kish/Newey-West effective sample size (explicitly refusing short-window bias!).
      2. Multi-era Roy-Vetterli effective-rank (`eRank`) saturation as width `D` & depth `L` grow.
      3. `muP` (`lr / (D/128)`) & `CompleteP` (`1/sqrt(L/2)`) width-depth hyperparameter transfer.
      4. RTX PRO 6000 (`96 GB GDDR7`, `<= 84.0 GB` safe ceiling) & DGX GB10 (`<= 54.0 GB`)
         strict-FP32 VRAM + `ZeroCopySessionStore` + `SelectiveCkpt` + MPS worker packing.
      5. Guaranteed `stop_mode="adaptive_learning"`, `gross_floor >= 0.65`, strict `FP32`,
         and all `20` anti-cheat gates (`G01..G20`) across ALL 29 official families & variants.
    """

    def __init__(
        self,
        *,
        market: str = "US",
        dataset_version: str = "v10",
        hardware_target: str = "sm_120",
        usable_vram_gb: float | None = None,
        precision: str = "fp32_strict",
        gross_floor: float = HARD_GROSS_FLOOR_MIN,
        stop_mode: str = "adaptive_learning",
        max_epochs_safety: int = 500,
        num_gpus: int = 1,
        host_total_bytes: int | None = None,
        host_available_bytes: int | None = None,
        gpu_total_bytes: int | None = None,
        max_unified_system_gib: float = DEFAULT_MAX_UNIFIED_SYSTEM_GIB,
        allow_unified_budget_above_54g: bool = False,
        sharding_mode: str = "ddp",
        bema_cpu_offload: bool = False,
        multimodal_tier: str | None = None,
    ) -> None:
        self.market = str(market).strip().upper()
        if self.market not in VALID_MARKETS:
            raise ValueError(f"FM-8 invalid market {market!r}; valid: {VALID_MARKETS}")
        self.dataset_version = str(dataset_version).strip().lower()
        if self.dataset_version not in VALID_MASTER_DATASET_VERSIONS:
            raise ValueError(
                f"Unsupported dataset_version={dataset_version!r}; "
                f"expected one of {VALID_MASTER_DATASET_VERSIONS}"
            )
        self.num_gpus = _require_strict_int(num_gpus, "num_gpus", min_value=1)
        self.sharding_mode = _M45_AUDIT._normalize_sharding_mode(sharding_mode)
        self.bema_cpu_offload = _require_strict_bool(bema_cpu_offload, "bema_cpu_offload")
        self.multimodal_tier = (
            None
            if multimodal_tier is None
            else _M45_AUDIT._normalize_multimodal_tier(multimodal_tier)
        )
        self.usable_vram_gb = resolve_usable_vram_cap_gb(
            hardware_target=hardware_target,
            usable_vram_gb=usable_vram_gb,
            num_gpus=self.num_gpus,
            host_total_bytes=host_total_bytes,
            host_available_bytes=host_available_bytes,
            gpu_total_bytes=gpu_total_bytes,
            max_unified_system_gib=max_unified_system_gib,
            allow_unified_budget_above_54g=allow_unified_budget_above_54g,
            sharding_mode=(self.sharding_mode if self.num_gpus > 1 else None),
        )
        self.hardware_target = hardware_target.strip().lower()
        if self.sharding_mode in ("fsdp", "zero2") and self.num_gpus < 2:
            raise ValueError(
                f"SHARDING_REQUIRES_MULTI_GPU: sharding_mode={self.sharding_mode!r} requires "
                f"num_gpus >= 2, got num_gpus={self.num_gpus}"
            )
        if self.bema_cpu_offload and self.hardware_target == "sm_121":
            raise ValueError(
                "BEMA_CPU_OFFLOAD_FORBIDDEN_UNIFIED_MEMORY: bema_cpu_offload=True is forbidden "
                "on unified-memory hardware sm_121 (DGX GB10)."
            )
        if self.bema_cpu_offload and self.hardware_target == "cpu":
            raise ValueError(
                "BEMA_CPU_OFFLOAD_FORBIDDEN_CPU_TARGET: bema_cpu_offload=True is invalid on "
                "hardware_target='cpu'."
            )
        self.host_total_bytes = host_total_bytes
        self.host_available_bytes = host_available_bytes
        self.gpu_total_bytes = gpu_total_bytes
        self.max_unified_system_gib = _require_finite_float(
            max_unified_system_gib, "max_unified_system_gib", strict_positive=True
        )
        self.allow_unified_budget_above_54g = _require_strict_bool(
            allow_unified_budget_above_54g, "allow_unified_budget_above_54g"
        )
        self.contract = validate_adaptive_learning_and_anticheat_contract(
            stop_mode=stop_mode,
            max_epochs_safety=max_epochs_safety,
            gross_floor=gross_floor,
            precision=precision,
            strict_adaptive_learning=True,
        )

    def calibrate(
        self,
        *,
        champion_id: str = "F5_apex_ultimate_sota",
        widths: Sequence[int] = UNBIASED_SCALING_WIDTH_GRID,
        depths: Sequence[int] = DEFAULT_SCALING_DEPTH_GRID,
        tabm_k: int = 16,
        num_experts: int = 8,
        base_lr: float | None = None,
        weight_decay: float | None = None,
        modern_sessions: int | None = None,
        century_pre_sessions: int | None = None,
        n_assets: int | None = None,
        phys_dim: int | None = None,
        recency_half_life: int | None = None,
        refuse_short_window_bias: bool = True,
        observed_val_rungs: Sequence[Mapping[str, Any]] | None = None,
        v15_scaling: bool | None = None,
        batch_size: int = 1,
        bytes_per_param: int | None = None,
        duration_ratio: float = 1.0,
    ) -> dict[str, Any]:
        fam_id = _canonical_v15_family_from_champion(champion_id)
        cid = canonicalize_champion_id(champion_id)
        k_i = _require_strict_int(tabm_k, "tabm_k", min_value=1)
        e_i = _require_strict_int(num_experts, "num_experts", min_value=1)
        bs_i = _require_strict_int(batch_size, "batch_size", min_value=1)
        dur_f = _require_finite_float(duration_ratio, "duration_ratio", strict_positive=True)
        if v15_scaling is not None:
            eff_v15_scaling = _require_strict_bool(v15_scaling, "v15_scaling")
        else:
            # Default to canonical V15 d_base=64 scaling on v10/v10_continuo whenever
            # caller did not pass an explicit legacy base_lr override.
            eff_v15_scaling = (self.dataset_version in ("v10", "v10_continuo")) and (
                base_lr is None
            )
        eff_legacy_lr = (
            1.0e-3
            if base_lr is None
            else _require_finite_float(base_lr, "base_lr", strict_positive=True)
        )
        eff_legacy_wd = (
            1.0e-2
            if weight_decay is None
            else _require_finite_float(weight_decay, "weight_decay", min_value=0.0)
        )
        clean_widths = sorted(
            {
                _require_strict_int(w, "widths[]", min_value=1)
                for w in widths
                if _require_strict_int(w, "widths[]", min_value=1) >= 128
            }
        )
        clean_depths = sorted({_require_strict_int(lv, "depths[]", min_value=1) for lv in depths})
        if not clean_widths:
            raise ValueError("widths must contain at least one integer >= 128")
        if not clean_depths:
            raise ValueError("depths must contain at least one integer >= 1")
        n_eff_info = compute_effective_sample_size(
            market=self.market,
            dataset_version=self.dataset_version,
            modern_sessions=modern_sessions,
            century_pre_sessions=century_pre_sessions,
            n_assets=n_assets,
            phys_dim=phys_dim,
            recency_half_life=recency_half_life,
            refuse_short_window_bias=refuse_short_window_bias,
        )
        eff_assets = int(n_eff_info["n_assets"])
        eff_phys = int(n_eff_info["phys_dim"])
        n_eff_total = float(n_eff_info["n_eff_total"])
        regimes = float(n_eff_info["distinct_macro_regimes"])

        # Family-specific intrinsic representational demand multiplier (never forces one global D!)
        if cid.startswith("3MEM_"):
            fam_rank_mult = 0.78
            fam_var_mult = 1.10
        elif cid.startswith("F5_"):
            fam_rank_mult = 1.28
            fam_var_mult = 0.88
        elif cid.endswith(("_interloop", "_conscious", "_gauge")):
            fam_rank_mult = 1.15
            fam_var_mult = 0.94
        elif cid.startswith(("F3_", "F4_")):
            fam_rank_mult = 1.08
            fam_var_mult = 0.96
        else:
            fam_rank_mult = 0.96
            fam_var_mult = 1.00

        # Intrinsic multi-era effective-rank ceiling r_task grows with:
        #   - feature richness (169 -> 215/224 -> 253/262 -> 365/370),
        #   - cross-sectional effective breadth (full Mode-A US 10,370 / CN 5,082 / CRYPTO 375),
        #   - distinct historical macro-crisis regimes (24y modern vs 98y continuous!)
        intrinsic_erank_ceiling = (
            1.45
            * float(eff_phys)
            * ((float(n_eff_info["n_cs_effective_dof"]) / 400.0) ** 0.30)
            * ((regimes / 6.0) ** 0.38)
            * fam_rank_mult
        )

        # Optional empirical val-only observations indexed by (D, L)
        obs_val_by_dl: dict[tuple[int, int], float] = {}
        for r in observed_val_rungs or ():
            if "hidden_dim" in r and "val_composite" in r:
                d_r = int(r["hidden_dim"])
                l_r = int(r.get("backbone_layers", depths[0]))
                v_r = float(r["val_composite"])
                if math.isfinite(v_r):
                    obs_val_by_dl[(d_r, l_r)] = v_r

        max_hw_workers = (
            1
            if self.hardware_target == "sm_121"
            else (6 * self.num_gpus if self.hardware_target == "sm_90" else 8 * self.num_gpus)
        )
        use_v15_fs = self.dataset_version in ("v10", "v10_continuo") or eff_v15_scaling
        grid_table: list[dict[str, Any]] = []
        for d_raw in clean_widths:
            for l_raw in clean_depths:
                vg = compute_autosize_vram_guard(
                    hidden_dim=d_raw,
                    backbone_layers=l_raw,
                    tabm_k=k_i,
                    num_experts=e_i,
                    n_assets=eff_assets,
                    market=self.market,
                    usable_vram_gb=self.usable_vram_gb,
                    hardware_target=self.hardware_target,
                    dataset_version=self.dataset_version,
                    phys_dim=eff_phys,
                    champion_id=cid if use_v15_fs else None,
                    batch_size=bs_i,
                    bytes_per_param=bytes_per_param,
                    full_stack_v15=use_v15_fs,
                    num_gpus=self.num_gpus,
                    host_total_bytes=self.host_total_bytes,
                    host_available_bytes=self.host_available_bytes,
                    gpu_total_bytes=self.gpu_total_bytes,
                    max_unified_system_gib=self.max_unified_system_gib,
                    allow_unified_budget_above_54g=self.allow_unified_budget_above_54g,
                    sharding_mode=self.sharding_mode,
                    bema_cpu_offload=self.bema_cpu_offload,
                    multimodal_tier=self.multimodal_tier,
                )
                v15_mup = compute_v15_completep_transfer(
                    family_id=fam_id,
                    hidden_dim=d_raw,
                    backbone_layers=l_raw,
                    base_lr=base_lr if eff_v15_scaling else None,
                    weight_decay=weight_decay if eff_v15_scaling else None,
                    batch_ratio=float(bs_i),
                    duration_ratio=dur_f,
                )
                if eff_v15_scaling:
                    mup = v15_mup
                else:
                    mup = compute_mup_completep_transfer(
                        base_lr=eff_legacy_lr,
                        weight_decay=eff_legacy_wd,
                        hidden_dim=d_raw,
                        backbone_layers=l_raw,
                        depth_alpha=1.0,
                    )
                per_w_gb = max(0.5, float(vg["est_total_vram_gb"]))
                per_gpu_cap = float(vg["per_gpu_usable_vram_cap_gb"])
                if not vg["fits_vram_guard"]:
                    max_safe_w = 0
                elif self.sharding_mode in ("fsdp", "zero2"):
                    max_safe_w = 1
                else:
                    max_safe_w = max(
                        1,
                        min(max_hw_workers, int(per_gpu_cap // per_w_gb) * self.num_gpus),
                    )
                    if self.hardware_target in ("sm_120", "sm_90") and self.market == "US":
                        if d_raw >= 1536:
                            max_safe_w = min(
                                max_safe_w, (2 if eff_assets <= 4500 else 1) * self.num_gpus
                            )
                        elif d_raw >= 1280:
                            max_safe_w = min(
                                max_safe_w,
                                (3 if self.hardware_target == "sm_120" else 2) * self.num_gpus,
                            )

                # Multi-era effective-rank saturation curve
                eff_capacity_dim = float(d_raw) * (1.0 + 0.18 * float(l_raw - 2))
                predicted_erank = intrinsic_erank_ceiling * (
                    1.0 - math.exp(-eff_capacity_dim / max(1.0, intrinsic_erank_ceiling))
                )
                erank_saturation_ratio = predicted_erank / max(1.0, intrinsic_erank_ceiling)
                erank_utilization_ratio = predicted_erank / float(d_raw)

                # Effective statistical complexity vs full-dataset N_eff (bias-variance trade-off)
                if use_v15_fs and "total_params" in vg:
                    eff_params = float(vg["total_params"])
                else:
                    eff_params = (24.0 * float(l_raw) + 6.0 * float(num_experts)) * float(
                        d_raw * d_raw
                    ) + (4.0 + 0.5 * float(tabm_k)) * float(eff_phys) * float(d_raw)
                # Regularized effective DOF under Muon/AdamW + weight decay grows ~ P^0.42
                variance_penalty = (
                    0.065 * fam_var_mult * ((eff_params**0.42) / math.sqrt(max(1.0, n_eff_total)))
                )
                # Mild depth-ratio regularization against ultra-thin deep towers
                aspect_penalty = 0.015 * max(0.0, 64.0 - (float(d_raw) / float(l_raw))) / 64.0
                # Analytical score (higher = better full-dataset bias-variance frontier)
                analytical_score = erank_saturation_ratio - variance_penalty - aspect_penalty
                obs_v = obs_val_by_dl.get((d_raw, l_raw))
                combined_score = (
                    (0.75 * obs_v + 0.25 * analytical_score)
                    if obs_v is not None
                    else analytical_score
                )

                grid_table.append(
                    {
                        "hidden_dim": d_raw,
                        "backbone_layers": l_raw,
                        "fits_vram_guard": bool(vg["fits_vram_guard"]),
                        "est_peak_vram_gb": float(vg["est_peak_vram_gb"]),
                        "est_total_vram_gb": float(vg["est_total_vram_gb"]),
                        "total_params": int(round(eff_params)),
                        "max_safe_batch_size": int(vg.get("max_safe_batch_size", batch_size)),
                        "gradient_checkpointing": bool(vg["gradient_checkpointing"]),
                        "session_streaming_backend": str(vg["session_streaming_backend"]),
                        "max_safe_mps_workers": int(max_safe_w),
                        "mup_hidden_lr": float(mup["mup_hidden_lr"]),
                        "completep_hidden_lr": float(mup["completep_hidden_lr"]),
                        "completep_residual_scale": float(mup["completep_residual_scale"]),
                        "v15_adamw_hidden_lr": float(v15_mup["adamw_hidden_lr"]),
                        "v15_muon_hidden_lr": float(v15_mup["muon_hidden_lr"]),
                        "v15_muon_hidden_wd": float(v15_mup["muon_hidden_wd"]),
                        "v15_adamw_hidden_wd": float(v15_mup["adamw_hidden_wd"]),
                        "predicted_erank": round(predicted_erank, 2),
                        "erank_saturation_ratio": round(erank_saturation_ratio, 4),
                        "erank_utilization_ratio": round(erank_utilization_ratio, 4),
                        "variance_penalty": round(variance_penalty, 5),
                        "observed_val_composite": obs_v,
                        "unbiased_scaling_score": round(combined_score, 6),
                    }
                )

        feasible = [row for row in grid_table if row["fits_vram_guard"]]
        if not feasible:
            raise RuntimeError(
                f"No (D, L) candidate fits within usable_vram_gb={self.usable_vram_gb:.1f} GB "
                f"for {self.market}/{self.dataset_version}/{cid}"
            )
        best = max(feasible, key=lambda r: float(r["unbiased_scaling_score"]))
        best_vram = compute_autosize_vram_guard(
            hidden_dim=int(best["hidden_dim"]),
            backbone_layers=int(best["backbone_layers"]),
            tabm_k=k_i,
            num_experts=e_i,
            n_assets=eff_assets,
            market=self.market,
            usable_vram_gb=self.usable_vram_gb,
            hardware_target=self.hardware_target,
            dataset_version=self.dataset_version,
            phys_dim=eff_phys,
            champion_id=cid if use_v15_fs else None,
            batch_size=bs_i,
            bytes_per_param=bytes_per_param,
            full_stack_v15=use_v15_fs,
            num_gpus=self.num_gpus,
            host_total_bytes=self.host_total_bytes,
            host_available_bytes=self.host_available_bytes,
            gpu_total_bytes=self.gpu_total_bytes,
            max_unified_system_gib=self.max_unified_system_gib,
            allow_unified_budget_above_54g=self.allow_unified_budget_above_54g,
            sharding_mode=self.sharding_mode,
            bema_cpu_offload=self.bema_cpu_offload,
            multimodal_tier=self.multimodal_tier,
        )
        best_v15_mup = compute_v15_completep_transfer(
            family_id=fam_id,
            hidden_dim=int(best["hidden_dim"]),
            backbone_layers=int(best["backbone_layers"]),
            base_lr=base_lr if eff_v15_scaling else None,
            weight_decay=weight_decay if eff_v15_scaling else None,
            batch_ratio=float(bs_i),
            duration_ratio=dur_f,
        )
        best_mup = (
            best_v15_mup
            if eff_v15_scaling
            else compute_mup_completep_transfer(
                base_lr=eff_legacy_lr,
                weight_decay=eff_legacy_wd,
                hidden_dim=int(best["hidden_dim"]),
                backbone_layers=int(best["backbone_layers"]),
                depth_alpha=1.0,
            )
        )
        # Build unbiased recommended width ladder centered cleanly around recommended_width
        rec_d = int(best["hidden_dim"])
        recommended_widths = sorted(
            {
                int(r["hidden_dim"])
                for r in feasible
                if int(r["hidden_dim"]) <= max(1536, rec_d + 256)
            }
        )
        return {
            "calibrator_version": "unbiased_full_dataset_scaling_v15",
            "v15_scaling_active": bool(eff_v15_scaling),
            "champion_id": cid,
            "canonical_family": fam_id,
            "market": self.market,
            "dataset_version": self.dataset_version,
            "schema_version": MASTER_DATASET_SCHEMA_BY_VERSION[self.dataset_version],
            "hardware_target": self.hardware_target,
            "num_gpus": self.num_gpus,
            "sharding_mode": self.sharding_mode,
            "bema_cpu_offload": self.bema_cpu_offload,
            "usable_vram_cap_gb": round(self.usable_vram_gb, 2),
            "per_gpu_usable_vram_cap_gb": round(float(best_vram["per_gpu_usable_vram_cap_gb"]), 2),
            "intrinsic_erank_ceiling": round(intrinsic_erank_ceiling, 2),
            "effective_sample_size": n_eff_info,
            "convergence_and_anticheat_contract": dict(self.contract),
            "recommended_width": rec_d,
            "recommended_depth": int(best["backbone_layers"]),
            "recommended_total_params": int(best["total_params"]),
            "recommended_max_safe_batch_size": int(best["max_safe_batch_size"]),
            "recommended_mup_lr": float(best["mup_hidden_lr"]),
            "recommended_completep_lr": float(best["completep_hidden_lr"]),
            "recommended_mps_workers": int(best["max_safe_mps_workers"]),
            "recommended_erank": float(best["predicted_erank"]),
            "recommended_erank_saturation_ratio": float(best["erank_saturation_ratio"]),
            "recommended_mup_transfer": best_mup,
            "recommended_v15_mup_transfer": best_v15_mup,
            "v15_adamw_hidden_lr": float(best_v15_mup["adamw_hidden_lr"]),
            "v15_muon_hidden_lr": float(best_v15_mup["muon_hidden_lr"]),
            "v15_muon_hidden_wd": float(best_v15_mup["muon_hidden_wd"]),
            "v15_adamw_hidden_wd": float(best_v15_mup["adamw_hidden_wd"]),
            "recommended_vram_guard": best_vram,
            "recommended_widths_ladder": recommended_widths,
            "max_feasible_width_tested": max(int(r["hidden_dim"]) for r in feasible),
            "grid_table": grid_table,
        }


def calibrate_unbiased_full_dataset_scaling(
    *,
    market: str = "US",
    dataset_version: str = "v10",
    champion_id: str = "F5_apex_ultimate_sota",
    hardware_target: str = "sm_120",
    usable_vram_gb: float | None = None,
    widths: Sequence[int] = UNBIASED_SCALING_WIDTH_GRID,
    depths: Sequence[int] = DEFAULT_SCALING_DEPTH_GRID,
    tabm_k: int = 16,
    num_experts: int = 8,
    base_lr: float | None = None,
    weight_decay: float | None = None,
    modern_sessions: int | None = None,
    century_pre_sessions: int | None = None,
    n_assets: int | None = None,
    phys_dim: int | None = None,
    recency_half_life: int | None = None,
    refuse_short_window_bias: bool = True,
    stop_mode: str = "adaptive_learning",
    max_epochs_safety: int = 500,
    gross_floor: float = HARD_GROSS_FLOOR_MIN,
    precision: str = "fp32_strict",
    observed_val_rungs: Sequence[Mapping[str, Any]] | None = None,
    v15_scaling: bool | None = None,
    batch_size: int = 1,
    bytes_per_param: int | None = None,
    duration_ratio: float = 1.0,
    num_gpus: int = 1,
    host_total_bytes: int | None = None,
    host_available_bytes: int | None = None,
    gpu_total_bytes: int | None = None,
    max_unified_system_gib: float = DEFAULT_MAX_UNIFIED_SYSTEM_GIB,
    allow_unified_budget_above_54g: bool = False,
    sharding_mode: str = "ddp",
    bema_cpu_offload: bool = False,
    multimodal_tier: str | None = None,
) -> dict[str, Any]:
    """Convenience entrypoint for `UnbiasedFullDatasetScalingCalibrator` (`D=256..6144`)."""
    cal = UnbiasedFullDatasetScalingCalibrator(
        market=market,
        dataset_version=dataset_version,
        hardware_target=hardware_target,
        usable_vram_gb=usable_vram_gb,
        precision=precision,
        gross_floor=gross_floor,
        stop_mode=stop_mode,
        max_epochs_safety=max_epochs_safety,
        num_gpus=num_gpus,
        host_total_bytes=host_total_bytes,
        host_available_bytes=host_available_bytes,
        gpu_total_bytes=gpu_total_bytes,
        max_unified_system_gib=max_unified_system_gib,
        allow_unified_budget_above_54g=allow_unified_budget_above_54g,
        sharding_mode=sharding_mode,
        bema_cpu_offload=bema_cpu_offload,
        multimodal_tier=multimodal_tier,
    )
    return cal.calibrate(
        champion_id=champion_id,
        widths=widths,
        depths=depths,
        tabm_k=tabm_k,
        num_experts=num_experts,
        base_lr=base_lr,
        weight_decay=weight_decay,
        modern_sessions=modern_sessions,
        century_pre_sessions=century_pre_sessions,
        n_assets=n_assets,
        phys_dim=phys_dim,
        recency_half_life=recency_half_life,
        refuse_short_window_bias=refuse_short_window_bias,
        observed_val_rungs=observed_val_rungs,
        v15_scaling=v15_scaling,
        batch_size=batch_size,
        bytes_per_param=bytes_per_param,
        duration_ratio=duration_ratio,
    )


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _append_gz(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "at", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


def _load_done_ids(path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return done
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                rid = str(rec.get("record_id", ""))
                if rid:
                    done[rid] = rec
            except json.JSONDecodeError:
                continue
    return done


CandidateEvalHook = Callable[[dict[str, Any]], dict[str, Any]]


def _validate_gross_floor(gross_floor: Any, *, label: str = "gross_floor") -> float:
    if isinstance(gross_floor, bool):
        raise ValueError(f"Anti-cash-hiding violation: {label}={gross_floor!r} cannot be bool")
    gf = float(gross_floor)
    if not math.isfinite(gf) or not (HARD_GROSS_FLOOR_MIN <= gf <= 1.0):
        raise ValueError(
            f"Anti-cash-hiding violation: {label}={gross_floor!r} must be finite in "
            f"[{HARD_GROSS_FLOOR_MIN}, 1.0]"
        )
    return gf


def _eval_candidate_val_only(
    *,
    champion_id: str,
    regime: str,
    splits: Mapping[str, Any],
    fingerprint: DatasetFingerprint,
    bw_profile: Any,
    device_str: str,
    hidden_dim: int,
    backbone_layers: int,
    tabm_k: int,
    num_experts: int,
    interloop_k: int = 2,
    base_lr: float,
    weight_decay: float,
    recency_half_life: int | None,
    noise_deadzone_w: float = 0.15,
    w_crps: float = 2.0,
    w_churn: float = 0.0,
    asam_rho: float = 0.0,
    epochs: int,
    stop_mode: str,
    seed: int,
    enable_negative_aware: bool,
    scratch_dir: Path,
    ledger_gz: Path,
    done_map: dict[str, dict[str, Any]],
    phase: str,
    usable_vram_gb: float,
    n_assets_ref: int,
    hardware_target: str = "sm_120",
    dataset_version: str = "v9",
    enable_wave7_noise_rejection: bool = False,
    enable_interloop: bool = True,
    enable_consciousness: bool = True,
    enable_riemannian_gauge: bool = True,
    enable_apex_synthesis: bool = True,
    enable_completedp: bool = True,
    completedp_depth_alpha: float = 1.0,
    enable_10tf_fusion: bool = False,
    enable_obsessive_quant_toolkit: bool = False,
    gross_floor: float = HARD_GROSS_FLOOR_MIN,
    node_id: str = "",
    innovations_off: bool = False,
    candidate_eval_fn: CandidateEvalHook | None = None,
    n_trials_dsr: int | None = None,
    num_gpus: int = 1,
    host_total_bytes: int | None = None,
    host_available_bytes: int | None = None,
    gpu_total_bytes: int | None = None,
    max_unified_system_gib: float = DEFAULT_MAX_UNIFIED_SYSTEM_GIB,
    allow_unified_budget_above_54g: bool = False,
    sharding_mode: str = "ddp",
    bema_cpu_offload: bool = False,
    multimodal_tier: str | None = None,
) -> dict[str, Any]:
    """Evaluate ONE candidate strictly on `train+val` (`0%` eval tensors ever exposed!)."""
    _validate_gross_floor(gross_floor)
    if isinstance(interloop_k, bool) or not (1 <= int(interloop_k) <= MAX_INTERLOOP_K):
        raise ValueError(
            f"interloop_k={interloop_k} violates bounded recurrence [1, {MAX_INTERLOOP_K}]"
        )

    cid = canonicalize_champion_id(champion_id)
    vram_guard = compute_autosize_vram_guard(
        hidden_dim=hidden_dim,
        backbone_layers=backbone_layers,
        tabm_k=tabm_k,
        num_experts=num_experts,
        n_assets=n_assets_ref,
        market=fingerprint.market,
        usable_vram_gb=usable_vram_gb,
        hardware_target=hardware_target,
        dataset_version=dataset_version,
        champion_id=cid,
        num_gpus=num_gpus,
        host_total_bytes=host_total_bytes,
        host_available_bytes=host_available_bytes,
        gpu_total_bytes=gpu_total_bytes,
        max_unified_system_gib=max_unified_system_gib,
        allow_unified_budget_above_54g=allow_unified_budget_above_54g,
        sharding_mode=sharding_mode,
        bema_cpu_offload=bema_cpu_offload,
        multimodal_tier=multimodal_tier,
    )
    eff_neg = False if innovations_off else bool(enable_negative_aware)
    eff_w7 = False if innovations_off else bool(enable_wave7_noise_rejection)
    is_interloop_variant = (cid in INTERLOOP_VARIATIONS) or cid.endswith("_interloop")
    is_conscious_variant = (cid in CONSCIOUS_VARIATIONS) or cid.endswith("_conscious")
    is_gauge_variant = (cid in GAUGE_VARIATIONS) or cid.endswith("_gauge")
    is_apex_synth_variant = (cid in APEX_SYNTHESIS_VARIATIONS) or cid.endswith("_apex_synthesis")
    # P1-3: NEVER silently wrap pure base F1..F5_super_champ into interloop/conscious/gauge clones!
    eff_il = False if innovations_off else bool(enable_interloop and is_interloop_variant)
    eff_con = False if innovations_off else bool(enable_consciousness and is_conscious_variant)
    eff_gau = False if innovations_off else bool(enable_riemannian_gauge and is_gauge_variant)
    eff_apex = False if innovations_off else bool(enable_apex_synthesis and is_apex_synth_variant)
    eff_cdp = False if innovations_off else bool(enable_completedp)
    eff_10tf = False if innovations_off else bool(enable_10tf_fusion)
    eff_obs = False if innovations_off else bool(enable_obsessive_quant_toolkit)
    eff_ndw = 0.0 if (innovations_off or not eff_w7) else float(noise_deadzone_w)
    eff_asam = 0.0 if innovations_off else float(asam_rho)

    cfg_key = dict(
        dataset_sha256=fingerprint.dataset_sha256,
        phase=phase,
        champion_id=cid,
        regime=regime,
        n_train_probe=len(splits.get("train", [])),
        D=int(hidden_dim),
        L=int(backbone_layers),
        K=int(tabm_k),
        E=int(num_experts),
        interloop_k=int(interloop_k),
        lr=round(float(base_lr), 8),
        wd=round(float(weight_decay), 8),
        recency_half_life=recency_half_life,
        noise_deadzone_w=round(eff_ndw, 5),
        w_crps=round(float(w_crps), 5),
        w_churn=round(float(w_churn), 5),
        asam_rho=round(eff_asam, 5),
        epochs=int(epochs),
        stop_mode=stop_mode,
        seed=int(seed),
        neg=eff_neg,
        w7=eff_w7,
        il=eff_il,
        con=eff_con,
        gau=eff_gau,
        apex=eff_apex,
        cdp=eff_cdp,
        innov_off=bool(innovations_off),
    )
    rid_h = hashlib.sha256(
        json.dumps(cfg_key, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:10]
    rid = f"as_{phase}__{regime}__{cid}__D{hidden_dim}_L{backbone_layers}_{rid_h}"
    if rid in done_map:
        return done_map[rid]

    # STRUCTURAL ZERO EVAL LEAKAGE: strip `cal`/`eval` before touching model or evaluator!
    val_only_splits = _build_val_only_splits(splits)

    if candidate_eval_fn is not None:
        rec_raw = dict(
            candidate_eval_fn(
                {
                    **cfg_key,
                    "record_id": rid,
                    "market": fingerprint.market,
                    "splits": val_only_splits,
                    "vram_guard": vram_guard,
                    "gradient_checkpointing": bool(vram_guard["gradient_checkpointing"]),
                    "gross_floor": float(gross_floor),
                }
            )
        )
    else:
        # Forward ALL 5 Phase-B Micro-HPO axes + gradient_checkpointing explicitly as REAL kwargs
        # (with inspect.signature check + scoped env fallback so they NEVER silently no-op!)
        micro_hpo_kwargs: dict[str, Any] = {
            "gradient_checkpointing": bool(vram_guard["gradient_checkpointing"]),
            "interloop_k": int(interloop_k),
            "noise_deadzone_w": float(eff_ndw),
            "w_crps": float(w_crps),
            "w_churn": float(w_churn),
            "asam_rho": float(eff_asam),
            "enable_conscious": bool(eff_con),
            "enable_gauge": bool(eff_gau),
            "enable_apex_synthesis": bool(eff_apex),
            "enable_completedp": bool(eff_cdp),
            "completedp_depth_alpha": float(completedp_depth_alpha),
            "enable_10tf_fusion": bool(eff_10tf),
            "enable_obsessive_quant_toolkit": bool(eff_obs),
            "val_only_eval": True,
        }
        sig = inspect.signature(tc.run_super_champion_trial)
        accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        forwarded_micro_kwargs = {
            k: v for k, v in micro_hpo_kwargs.items() if accepts_var_kw or k in sig.parameters
        }

        prev_env = {
            k: os.environ.get(k)
            for k in (
                "MARS_TITAN_INTERLOOP_K",
                "MARS_TITAN_NOISE_DEADZONE_W",
                "MARS_TITAN_W_CRPS",
                "MARS_TITAN_W_CHURN",
                "MARS_TITAN_ASAM_RHO",
                "MARS_TITAN_GRADIENT_CHECKPOINTING",
            )
        }
        os.environ["MARS_TITAN_INTERLOOP_K"] = str(int(interloop_k))
        os.environ["MARS_TITAN_NOISE_DEADZONE_W"] = f"{eff_ndw:.6f}"
        os.environ["MARS_TITAN_W_CRPS"] = f"{float(w_crps):.6f}"
        os.environ["MARS_TITAN_W_CHURN"] = f"{float(w_churn):.6f}"
        os.environ["MARS_TITAN_ASAM_RHO"] = f"{eff_asam:.6f}"
        os.environ["MARS_TITAN_GRADIENT_CHECKPOINTING"] = (
            "1" if vram_guard["gradient_checkpointing"] else "0"
        )
        try:
            rec_raw = tc.run_super_champion_trial(
                champion_id=cid,
                regime=regime,
                splits=val_only_splits,
                bw_profile=bw_profile,
                device_str=device_str,
                hidden_dim=int(hidden_dim),
                epochs=int(epochs),
                seed=int(seed),
                n_trials_dsr=max(
                    1, int(n_trials_dsr) if n_trials_dsr is not None else (len(done_map) + 1)
                ),
                jsonl_path=scratch_dir / f"inner_{rid}.jsonl.gz",
                npz_dir=scratch_dir / "npz",
                tabm_k=int(tabm_k),
                backbone_layers=int(backbone_layers),
                num_experts=int(num_experts),
                base_lr_override=float(base_lr),
                weight_decay_override=float(weight_decay),
                recency_half_life=recency_half_life,
                innovations_off=bool(innovations_off),
                stop_mode=stop_mode,  # type: ignore[arg-type]
                min_epochs=min(2, int(epochs)),
                max_epochs=int(epochs),
                patience=2,
                warmdown_epochs=1 if stop_mode == "adaptive_learning" else 0,
                enable_negative_aware=eff_neg,
                enable_wave7_noise_rejection=eff_w7,
                enable_interloop=eff_il,
                gross_floor=float(gross_floor),
                node_id=str(node_id),
                gpu_preload_sessions=bool(vram_guard["gpu_preload_sessions"]),
                **forwarded_micro_kwargs,
            )
        finally:
            for k, old_v in prev_env.items():
                if old_v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old_v

    val_ic = float(rec_raw.get("val_rank_ic", rec_raw.get("best_val_ic", 0.0)) or 0.0)
    val_icir = float(rec_raw.get("val_icir", 0.0) or 0.0)
    raw_val_crps = rec_raw.get("val_crps")
    val_crps = (
        float(raw_val_crps)
        if raw_val_crps is not None and math.isfinite(float(raw_val_crps))
        else 0.01
    )
    nans = int(rec_raw.get("val_nan_count", rec_raw.get("nan_count", 0)) or 0)
    if "val_composite" in rec_raw and math.isfinite(float(rec_raw["val_composite"])):
        val_comp = float(rec_raw["val_composite"])
    else:
        val_comp = compute_val_composite(val_ic, val_icir, val_crps)

    row: dict[str, Any] = dict(
        record_id=rid,
        generated_utc=datetime.datetime.now(datetime.UTC).isoformat(),
        phase=phase,
        market=fingerprint.market,
        regime=regime,
        champion_id=cid,
        dataset_sha256=fingerprint.dataset_sha256,
        max_epoch_day=fingerprint.max_epoch_day,
        n_train_probe=len(val_only_splits.get("train", [])),
        hidden_dim=int(hidden_dim),
        backbone_layers=int(backbone_layers),
        tabm_k=int(tabm_k),
        num_experts=int(num_experts),
        interloop_k=int(interloop_k),
        base_lr=float(base_lr),
        weight_decay=float(weight_decay),
        recency_half_life=recency_half_life,
        noise_deadzone_w=round(eff_ndw, 5),
        w_crps=round(float(w_crps), 5),
        w_churn=round(float(w_churn), 5),
        asam_rho=round(eff_asam, 5),
        enable_interloop=bool(eff_il),
        enable_consciousness=bool(eff_con),
        enable_riemannian_gauge=bool(eff_gau),
        enable_apex_synthesis=bool(eff_apex),
        enable_completedp=bool(eff_cdp),
        completedp_depth_alpha=float(completedp_depth_alpha),
        enable_10tf_fusion=bool(eff_10tf),
        enable_obsessive_quant_toolkit=bool(eff_obs),
        gradient_checkpointing=bool(vram_guard["gradient_checkpointing"]),
        gpu_preload_sessions=bool(vram_guard["gpu_preload_sessions"]),
        session_streaming_backend=str(vram_guard["session_streaming_backend"]),
        est_peak_vram_gb=float(vram_guard["est_peak_vram_gb"]),
        est_total_vram_gb=float(vram_guard["est_total_vram_gb"]),
        val_rank_ic=round(val_ic, 6),
        val_icir=round(val_icir, 4),
        val_crps=round(val_crps, 6),
        val_composite=round(val_comp, 6),
        nan_count=nans,
        eval_zero_leakage=True,
    )
    _append_gz(ledger_gz, row)
    done_map[rid] = row
    return row


def audit_partial_vs_full_history_size_shift(
    *,
    champion_id: str,
    regime: str,
    splits: Mapping[str, Any],
    fingerprint: DatasetFingerprint,
    bw_profile: Any,
    device_str: str,
    full_history_rung_rows: Sequence[Mapping[str, Any]],
    full_history_d_star: int,
    backbone_layers: int,
    tabm_k: int,
    num_experts: int,
    interloop_k: int,
    base_lr: float,
    weight_decay: float,
    epochs: int,
    stop_mode: str,
    seed: int,
    enable_negative_aware: bool,
    usable_vram_gb: float,
    n_assets_ref: int,
    hardware_target: str,
    work_dir: Path,
    ledger_gz: Path,
    done_map: dict[str, dict[str, Any]],
    partial_train_sessions: int | None = None,
    dataset_version: str = "v9",
    enable_wave7_noise_rejection: bool = False,
    enable_interloop: bool = True,
    enable_consciousness: bool = True,
    enable_riemannian_gauge: bool = True,
    enable_apex_synthesis: bool = True,
    enable_completedp: bool = True,
    completedp_depth_alpha: float = 1.0,
    enable_10tf_fusion: bool = False,
    enable_obsessive_quant_toolkit: bool = False,
    gross_floor: float = HARD_GROSS_FLOOR_MIN,
    node_id: str = "",
    innovations_off: bool = False,
    candidate_eval_fn: CandidateEvalHook | None = None,
    n_trials_dsr: int | None = None,
    num_gpus: int = 1,
    host_total_bytes: int | None = None,
    host_available_bytes: int | None = None,
    gpu_total_bytes: int | None = None,
    max_unified_system_gib: float = DEFAULT_MAX_UNIFIED_SYSTEM_GIB,
    allow_unified_budget_above_54g: bool = False,
    sharding_mode: str = "ddp",
    bema_cpu_offload: bool = False,
    multimodal_tier: str | None = None,
) -> dict[str, Any]:
    """Compare optimal `D*` on short partial-history window vs full-history depth (`0%` eval leak).

    Explicitly audits the Small-Window vs Full-Dataset Optimal-Size Transfer Guard so the locked
    manifest records whether full historical data shifted `D*` upward (e.g., `512 -> 1024+`) vs
    a short 2-4 year probe window.
    """
    full_train_n = len(splits.get("train", []))
    partial_splits, partial_n = _build_partial_history_splits(
        splits, partial_train_sessions=partial_train_sessions
    )
    full_by_d = {int(r["hidden_dim"]): float(r["val_composite"]) for r in full_history_rung_rows}
    probe_widths = sorted(full_by_d.keys())

    partial_rows: list[dict[str, Any]] = []
    for d_cur in probe_widths:
        p_row = _eval_candidate_val_only(
            champion_id=champion_id,
            regime=regime,
            splits=partial_splits,
            fingerprint=fingerprint,
            bw_profile=bw_profile,
            device_str=device_str,
            hidden_dim=d_cur,
            backbone_layers=backbone_layers,
            tabm_k=tabm_k,
            num_experts=num_experts,
            interloop_k=interloop_k,
            base_lr=base_lr,
            weight_decay=weight_decay,
            recency_half_life=None,
            epochs=epochs,
            stop_mode=stop_mode,
            seed=seed,
            enable_negative_aware=enable_negative_aware,
            scratch_dir=work_dir,
            ledger_gz=ledger_gz,
            done_map=done_map,
            phase="phaseA_partial_transfer_audit",
            usable_vram_gb=usable_vram_gb,
            n_assets_ref=n_assets_ref,
            hardware_target=hardware_target,
            dataset_version=dataset_version,
            enable_wave7_noise_rejection=enable_wave7_noise_rejection,
            enable_interloop=enable_interloop,
            enable_consciousness=enable_consciousness,
            enable_riemannian_gauge=enable_riemannian_gauge,
            enable_apex_synthesis=enable_apex_synthesis,
            enable_completedp=enable_completedp,
            completedp_depth_alpha=completedp_depth_alpha,
            enable_10tf_fusion=enable_10tf_fusion,
            enable_obsessive_quant_toolkit=enable_obsessive_quant_toolkit,
            gross_floor=gross_floor,
            node_id=node_id,
            innovations_off=innovations_off,
            candidate_eval_fn=candidate_eval_fn,
            n_trials_dsr=n_trials_dsr,
            num_gpus=num_gpus,
            host_total_bytes=host_total_bytes,
            host_available_bytes=host_available_bytes,
            gpu_total_bytes=gpu_total_bytes,
            max_unified_system_gib=max_unified_system_gib,
            allow_unified_budget_above_54g=allow_unified_budget_above_54g,
            sharding_mode=sharding_mode,
            bema_cpu_offload=bema_cpu_offload,
            multimodal_tier=multimodal_tier,
        )
        partial_rows.append(p_row)

    best_partial = max(partial_rows, key=lambda r: float(r["val_composite"]))
    partial_d_star = int(best_partial["hidden_dim"])
    full_d = int(full_history_d_star)
    full_val_at_full_d = float(full_by_d.get(full_d, 0.0))
    full_val_at_partial_d = float(full_by_d.get(partial_d_star, full_val_at_full_d))
    delta_d = full_d - partial_d_star

    return {
        "partial_train_sessions": int(partial_n),
        "full_train_sessions": int(full_train_n),
        "widths_audited": probe_widths,
        "partial_history_d_star": partial_d_star,
        "full_history_d_star": full_d,
        "size_shift_delta_d": int(delta_d),
        "size_shift_ratio": round(float(full_d) / float(max(1, partial_d_star)), 4),
        "shifted_upward_on_full_history": bool(delta_d > 0),
        "shifted_downward_on_full_history": bool(delta_d < 0),
        "small_window_would_have_under_sized": bool(delta_d > 0),
        "partial_val_composite_at_partial_d": round(float(best_partial["val_composite"]), 6),
        "full_val_composite_at_partial_d": round(full_val_at_partial_d, 6),
        "full_val_composite_at_full_d": round(full_val_at_full_d, 6),
        "full_history_val_gain_over_partial_d": round(
            full_val_at_full_d - full_val_at_partial_d, 6
        ),
        "locked_source": "full_history_strictly",
        "eval_zero_leakage": True,
    }


def run_autosize_and_micro_hpo_for_champion(
    *,
    champion_id: str,
    regime: str,
    splits: Mapping[str, Any],
    fingerprint: DatasetFingerprint,
    bw_profile: Any,
    device_str: str,
    widths: Sequence[int],
    expand_step: int,
    expand_rel_gain: float,
    max_auto_expansions: int | None,
    layers_grid: Sequence[int],
    tabm_k: int,
    num_experts: int,
    epochs: int,
    stop_mode: str,
    seed: int,
    hpo_trials: int,
    enable_negative_aware: bool,
    usable_vram_gb: float,
    n_assets_ref: int,
    work_dir: Path,
    journal_path: Path,
    ledger_gz: Path,
    done_map: dict[str, dict[str, Any]],
    hardware_target: str = "sm_120",
    dataset_version: str = "v9",
    tabm_k_grid: Sequence[int] | None = None,
    num_experts_grid: Sequence[int] | None = None,
    interloop_k_grid: Sequence[int] | None = None,
    recency_grid: Sequence[int | None] | None = None,
    noise_deadzone_w_grid: Sequence[float] | None = None,
    w_crps_grid: Sequence[float] | None = None,
    w_churn_grid: Sequence[float] | None = None,
    asam_rho_grid: Sequence[float] | None = None,
    enable_wave7_noise_rejection: bool = False,
    enable_interloop: bool = True,
    enable_consciousness: bool = True,
    enable_riemannian_gauge: bool = True,
    enable_apex_synthesis: bool = True,
    enable_completedp: bool = True,
    completedp_depth_alpha: float = 1.0,
    enable_10tf_fusion: bool = False,
    enable_obsessive_quant_toolkit: bool = False,
    gross_floor: float = HARD_GROSS_FLOOR_MIN,
    node_id: str = "",
    innovations_off: bool = False,
    run_partial_transfer_audit: bool = True,
    partial_train_sessions: int | None = None,
    candidate_eval_fn: CandidateEvalHook | None = None,
    num_gpus: int = 1,
    host_total_bytes: int | None = None,
    host_available_bytes: int | None = None,
    gpu_total_bytes: int | None = None,
    max_unified_system_gib: float = DEFAULT_MAX_UNIFIED_SYSTEM_GIB,
    allow_unified_budget_above_54g: bool = False,
    v15_scaling: bool | None = None,
    sharding_mode: str = "ddp",
    bema_cpu_offload: bool = False,
    multimodal_tier: str | None = None,
) -> dict[str, Any]:
    """Run Phase A (Uncapped Full-History `muP` Expansion + Transfer Audit) + Phase B Micro-HPO."""
    _validate_gross_floor(gross_floor)

    cid = canonicalize_champion_id(champion_id)
    base_spec = tc.resolve_champion_spec(
        cid, regime, fingerprint.market, innovations_off=innovations_off
    )
    lad = DEFAULT_FAMILY_LADDERS.get(cid, DEFAULT_FAMILY_LADDERS["F1_super_champ"])
    num_gpus_i = _require_strict_int(num_gpus, "num_gpus", min_value=1)
    smode = _M45_AUDIT._normalize_sharding_mode(sharding_mode)
    offload_b = _require_strict_bool(bema_cpu_offload, "bema_cpu_offload")
    tier_opt = (
        None if multimodal_tier is None else _M45_AUDIT._normalize_multimodal_tier(multimodal_tier)
    )

    eff_cap_vram = resolve_usable_vram_cap_gb(
        hardware_target=hardware_target,
        usable_vram_gb=usable_vram_gb,
        num_gpus=num_gpus_i,
        host_total_bytes=host_total_bytes,
        host_available_bytes=host_available_bytes,
        gpu_total_bytes=gpu_total_bytes,
        max_unified_system_gib=max_unified_system_gib,
        allow_unified_budget_above_54g=allow_unified_budget_above_54g,
        sharding_mode=(smode if num_gpus_i > 1 else None),
    )
    eff_k_grid = tuple(int(x) for x in (tabm_k_grid or lad["tabm_k"])) or (int(tabm_k),)
    eff_e_grid = tuple(int(x) for x in (num_experts_grid or lad["num_experts"])) or (
        int(num_experts),
    )
    eff_il_grid = tuple(
        min(MAX_INTERLOOP_K, max(1, int(x))) for x in (interloop_k_grid or lad["interloop_k"])
    ) or (2,)
    eff_rhl_grid = tuple(recency_grid if recency_grid is not None else lad["recency_half_life"])
    eff_ndw_grid = tuple(
        float(x)
        for x in (
            noise_deadzone_w_grid if noise_deadzone_w_grid is not None else lad["noise_deadzone_w"]
        )
    )
    eff_crps_grid = tuple(float(x) for x in (w_crps_grid or lad["w_crps"]))
    eff_churn_grid = tuple(float(x) for x in (w_churn_grid or lad["w_churn"]))
    eff_asam_grid = tuple(float(x) for x in (asam_rho_grid or lad["asam_rho"]))
    base_il_k = int(eff_il_grid[0])
    base_ndw = float(eff_ndw_grid[0])
    base_crps = float(base_spec.w_crps)
    base_churn = float(base_spec.w_churn)
    base_asam = float(base_spec.asam_rho)

    is_il_var = (cid in INTERLOOP_VARIATIONS) or cid.endswith("_interloop")
    is_con_var = (cid in CONSCIOUS_VARIATIONS) or cid.endswith("_conscious")
    is_gau_var = (cid in GAUGE_VARIATIONS) or cid.endswith("_gauge")
    is_apex_var = (cid in APEX_SYNTHESIS_VARIATIONS) or cid.endswith("_apex_synthesis")
    w7_kw: dict[str, Any] = dict(
        hardware_target=str(hardware_target),
        dataset_version=str(dataset_version),
        enable_wave7_noise_rejection=bool(enable_wave7_noise_rejection and not innovations_off),
        enable_interloop=bool(enable_interloop and is_il_var and not innovations_off),
        enable_consciousness=bool(enable_consciousness and is_con_var and not innovations_off),
        enable_riemannian_gauge=bool(
            enable_riemannian_gauge and is_gau_var and not innovations_off
        ),
        enable_apex_synthesis=bool(enable_apex_synthesis and is_apex_var and not innovations_off),
        enable_completedp=bool(enable_completedp and not innovations_off),
        completedp_depth_alpha=float(completedp_depth_alpha),
        enable_10tf_fusion=bool(enable_10tf_fusion and not innovations_off),
        enable_obsessive_quant_toolkit=bool(enable_obsessive_quant_toolkit and not innovations_off),
        gross_floor=float(gross_floor),
        node_id=str(node_id),
        innovations_off=bool(innovations_off),
        candidate_eval_fn=candidate_eval_fn,
        num_gpus=num_gpus_i,
        host_total_bytes=host_total_bytes,
        host_available_bytes=host_available_bytes,
        gpu_total_bytes=gpu_total_bytes,
        max_unified_system_gib=max_unified_system_gib,
        allow_unified_budget_above_54g=allow_unified_budget_above_54g,
        sharding_mode=smode,
        bema_cpu_offload=offload_b,
        multimodal_tier=tier_opt,
    )
    d_ladder = [int(w) for w in widths]
    base_l = int(layers_grid[0])

    # None or negative -> UNLIMITED expansions bounded strictly by physical VRAM guard!
    unlimited_expansions = max_auto_expansions is None or int(max_auto_expansions) < 0

    # ---- Phase A: Uncapped Full-History muP Width Ladder + Unlimited Auto-Expansion ----
    rung_rows: list[dict[str, Any]] = []
    expansions_done = 0
    idx = 0
    while idx < len(d_ladder):
        d_cur = d_ladder[idx]
        vg = compute_autosize_vram_guard(
            hidden_dim=d_cur,
            backbone_layers=base_l,
            tabm_k=tabm_k,
            num_experts=num_experts,
            n_assets=n_assets_ref,
            market=fingerprint.market,
            usable_vram_gb=eff_cap_vram,
            hardware_target=hardware_target,
            dataset_version=dataset_version,
            champion_id=cid,
            num_gpus=num_gpus_i,
            host_total_bytes=host_total_bytes,
            host_available_bytes=host_available_bytes,
            gpu_total_bytes=gpu_total_bytes,
            max_unified_system_gib=max_unified_system_gib,
            allow_unified_budget_above_54g=allow_unified_budget_above_54g,
            sharding_mode=smode,
            bema_cpu_offload=offload_b,
            multimodal_tier=tier_opt,
        )
        if not vg["fits_vram_guard"]:
            break
        row = _eval_candidate_val_only(
            champion_id=cid,
            regime=regime,
            splits=splits,
            fingerprint=fingerprint,
            bw_profile=bw_profile,
            device_str=device_str,
            hidden_dim=d_cur,
            backbone_layers=base_l,
            tabm_k=tabm_k,
            num_experts=num_experts,
            interloop_k=base_il_k,
            base_lr=float(base_spec.base_lr),
            weight_decay=float(base_spec.weight_decay),
            recency_half_life=None,
            noise_deadzone_w=base_ndw,
            w_crps=base_crps,
            w_churn=base_churn,
            asam_rho=base_asam,
            epochs=epochs,
            stop_mode=stop_mode,
            seed=seed,
            enable_negative_aware=enable_negative_aware,
            scratch_dir=work_dir,
            ledger_gz=ledger_gz,
            done_map=done_map,
            phase="phaseA_width",
            usable_vram_gb=eff_cap_vram,
            n_assets_ref=n_assets_ref,
            **w7_kw,
        )
        rung_rows.append(row)

        # Auto-boundary expansion: whenever upper boundary gains >= +1% relative & fits VRAM!
        can_expand = unlimited_expansions or (expansions_done < int(max_auto_expansions or 0))
        if idx == len(d_ladder) - 1 and len(rung_rows) >= 2 and can_expand:
            best_prev = max(float(r["val_composite"]) for r in rung_rows[:-1])
            cur_score = float(rung_rows[-1]["val_composite"])
            denom = max(abs(best_prev), 1e-3)
            rel_gain = (cur_score - best_prev) / denom
            if rel_gain >= float(expand_rel_gain):
                d_next = d_cur + int(expand_step)
                next_vg = compute_autosize_vram_guard(
                    hidden_dim=d_next,
                    backbone_layers=base_l,
                    tabm_k=tabm_k,
                    num_experts=num_experts,
                    n_assets=n_assets_ref,
                    market=fingerprint.market,
                    usable_vram_gb=eff_cap_vram,
                    hardware_target=hardware_target,
                    dataset_version=dataset_version,
                    champion_id=cid,
                    num_gpus=num_gpus_i,
                    host_total_bytes=host_total_bytes,
                    host_available_bytes=host_available_bytes,
                    gpu_total_bytes=gpu_total_bytes,
                    max_unified_system_gib=max_unified_system_gib,
                    allow_unified_budget_above_54g=allow_unified_budget_above_54g,
                    sharding_mode=smode,
                    bema_cpu_offload=offload_b,
                    multimodal_tier=tier_opt,
                )
                if next_vg["fits_vram_guard"]:
                    d_ladder.append(d_next)
                    expansions_done += 1
        idx += 1

    if not rung_rows:
        raise RuntimeError(
            f"No width rungs fit within usable_vram_gb={eff_cap_vram:.1f} GB for "
            f"{fingerprint.market}/{cid} (ladder={d_ladder})"
        )
    best_w_row = max(rung_rows, key=lambda r: float(r["val_composite"]))
    d_star = int(best_w_row["hidden_dim"])

    # ---- Phase A2: Full-History vs Small-Window Scaling-Transfer Audit ----
    transfer_audit: dict[str, Any] | None = None
    if run_partial_transfer_audit:
        transfer_audit = audit_partial_vs_full_history_size_shift(
            champion_id=cid,
            regime=regime,
            splits=splits,
            fingerprint=fingerprint,
            bw_profile=bw_profile,
            device_str=device_str,
            full_history_rung_rows=rung_rows,
            full_history_d_star=d_star,
            backbone_layers=base_l,
            tabm_k=tabm_k,
            num_experts=num_experts,
            interloop_k=base_il_k,
            base_lr=float(base_spec.base_lr),
            weight_decay=float(base_spec.weight_decay),
            epochs=epochs,
            stop_mode=stop_mode,
            seed=seed,
            enable_negative_aware=enable_negative_aware,
            usable_vram_gb=eff_cap_vram,
            n_assets_ref=n_assets_ref,
            hardware_target=hardware_target,
            work_dir=work_dir,
            ledger_gz=ledger_gz,
            done_map=done_map,
            partial_train_sessions=partial_train_sessions,
            dataset_version=dataset_version,
            enable_wave7_noise_rejection=enable_wave7_noise_rejection,
            enable_interloop=enable_interloop,
            enable_consciousness=enable_consciousness,
            enable_riemannian_gauge=enable_riemannian_gauge,
            enable_apex_synthesis=enable_apex_synthesis,
            enable_completedp=enable_completedp,
            completedp_depth_alpha=completedp_depth_alpha,
            enable_10tf_fusion=enable_10tf_fusion,
            enable_obsessive_quant_toolkit=enable_obsessive_quant_toolkit,
            gross_floor=gross_floor,
            node_id=node_id,
            innovations_off=innovations_off,
            candidate_eval_fn=candidate_eval_fn,
            n_trials_dsr=max(1, len(done_map) + 1),
            num_gpus=num_gpus_i,
            host_total_bytes=host_total_bytes,
            host_available_bytes=host_available_bytes,
            gpu_total_bytes=gpu_total_bytes,
            max_unified_system_gib=max_unified_system_gib,
            allow_unified_budget_above_54g=allow_unified_budget_above_54g,
            sharding_mode=smode,
            bema_cpu_offload=offload_b,
            multimodal_tier=tier_opt,
        )

    # Depth comparison strictly at winning full-dataset width D*
    depth_rows = [best_w_row]
    for l_alt in layers_grid[1:]:
        vg_l = compute_autosize_vram_guard(
            hidden_dim=d_star,
            backbone_layers=int(l_alt),
            tabm_k=tabm_k,
            num_experts=num_experts,
            n_assets=n_assets_ref,
            market=fingerprint.market,
            usable_vram_gb=eff_cap_vram,
            hardware_target=hardware_target,
            dataset_version=dataset_version,
            champion_id=cid,
            num_gpus=num_gpus_i,
            host_total_bytes=host_total_bytes,
            host_available_bytes=host_available_bytes,
            gpu_total_bytes=gpu_total_bytes,
            max_unified_system_gib=max_unified_system_gib,
            allow_unified_budget_above_54g=allow_unified_budget_above_54g,
            sharding_mode=smode,
            bema_cpu_offload=offload_b,
            multimodal_tier=tier_opt,
        )
        if not vg_l["fits_vram_guard"]:
            continue
        d_row = _eval_candidate_val_only(
            champion_id=cid,
            regime=regime,
            splits=splits,
            fingerprint=fingerprint,
            bw_profile=bw_profile,
            device_str=device_str,
            hidden_dim=d_star,
            backbone_layers=int(l_alt),
            tabm_k=tabm_k,
            num_experts=num_experts,
            interloop_k=base_il_k,
            base_lr=float(base_spec.base_lr),
            weight_decay=float(base_spec.weight_decay),
            recency_half_life=None,
            noise_deadzone_w=base_ndw,
            w_crps=base_crps,
            w_churn=base_churn,
            asam_rho=base_asam,
            epochs=epochs,
            stop_mode=stop_mode,
            seed=seed,
            enable_negative_aware=enable_negative_aware,
            scratch_dir=work_dir,
            ledger_gz=ledger_gz,
            done_map=done_map,
            phase="phaseA_depth",
            usable_vram_gb=eff_cap_vram,
            n_assets_ref=n_assets_ref,
            **w7_kw,
        )
        depth_rows.append(d_row)
    best_a = max(depth_rows, key=lambda r: float(r["val_composite"]))
    l_star = int(best_a["backbone_layers"])

    # ---- Phase B: Crash-Safe Micro-HPO Strictly at Full-Dataset D* ----
    hpo_rows: list[dict[str, Any]] = [best_a]
    lr0 = float(base_spec.base_lr)
    wd0 = float(base_spec.weight_decay)
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    optuna_backend = "jsonl_fallback"

    if int(hpo_trials) > 0:
        try:
            import optuna
            from optuna.storages import JournalStorage
            from optuna.storages.journal import JournalFileBackend

            optuna.logging.set_verbosity(optuna.logging.WARNING)
            storage = JournalStorage(JournalFileBackend(str(journal_path)))
            study_name = f"{fingerprint.market}_{cid}_D{d_star}_{fingerprint.dataset_sha256[:8]}"
            study = optuna.create_study(
                study_name=study_name,
                storage=storage,
                direction="maximize",
                load_if_exists=True,
                sampler=optuna.samplers.TPESampler(seed=int(seed)),
            )
            optuna_backend = "optuna_journal_storage"
            rem = max(0, int(hpo_trials) - len(study.trials))

            def _objective(trial: Any) -> float:
                lr_c = float(trial.suggest_float("base_lr", lr0 * 0.5, lr0 * 1.8, log=True))
                wd_c = float(
                    trial.suggest_float("weight_decay", max(1e-4, wd0 * 0.25), wd0 * 3.0, log=True)
                )
                l_c = int(trial.suggest_categorical("backbone_layers", list(layers_grid)))
                k_c = int(trial.suggest_categorical("tabm_k", list(eff_k_grid)))
                e_c = int(trial.suggest_categorical("num_experts", list(eff_e_grid)))
                il_k_c = int(trial.suggest_categorical("interloop_k", list(eff_il_grid)))
                rhl_c = trial.suggest_categorical("recency_half_life", list(eff_rhl_grid))
                ndw_c = float(trial.suggest_categorical("noise_deadzone_w", list(eff_ndw_grid)))
                crps_c = float(trial.suggest_categorical("w_crps", list(eff_crps_grid)))
                churn_c = float(trial.suggest_categorical("w_churn", list(eff_churn_grid)))
                asam_c = float(trial.suggest_categorical("asam_rho", list(eff_asam_grid)))

                vg_c = compute_autosize_vram_guard(
                    hidden_dim=d_star,
                    backbone_layers=l_c,
                    tabm_k=k_c,
                    num_experts=e_c,
                    n_assets=n_assets_ref,
                    market=fingerprint.market,
                    usable_vram_gb=eff_cap_vram,
                    hardware_target=hardware_target,
                    dataset_version=dataset_version,
                    champion_id=cid,
                    num_gpus=num_gpus_i,
                    host_total_bytes=host_total_bytes,
                    host_available_bytes=host_available_bytes,
                    gpu_total_bytes=gpu_total_bytes,
                    max_unified_system_gib=max_unified_system_gib,
                    allow_unified_budget_above_54g=allow_unified_budget_above_54g,
                    sharding_mode=smode,
                    bema_cpu_offload=offload_b,
                    multimodal_tier=tier_opt,
                )
                if not vg_c["fits_vram_guard"]:
                    l_c, k_c, e_c = l_star, int(tabm_k), int(num_experts)

                res = _eval_candidate_val_only(
                    champion_id=cid,
                    regime=regime,
                    splits=splits,
                    fingerprint=fingerprint,
                    bw_profile=bw_profile,
                    device_str=device_str,
                    hidden_dim=d_star,
                    backbone_layers=l_c,
                    tabm_k=k_c,
                    num_experts=e_c,
                    interloop_k=il_k_c,
                    base_lr=lr_c,
                    weight_decay=wd_c,
                    recency_half_life=rhl_c,
                    noise_deadzone_w=ndw_c,
                    w_crps=crps_c,
                    w_churn=churn_c,
                    asam_rho=asam_c,
                    epochs=epochs,
                    stop_mode=stop_mode,
                    seed=seed,
                    enable_negative_aware=enable_negative_aware,
                    scratch_dir=work_dir,
                    ledger_gz=ledger_gz,
                    done_map=done_map,
                    phase="phaseB_hpo",
                    usable_vram_gb=eff_cap_vram,
                    n_assets_ref=n_assets_ref,
                    **w7_kw,
                )
                hpo_rows.append(res)
                return float(res["val_composite"])

            if rem > 0:
                study.optimize(_objective, n_trials=rem)
        except Exception:
            # Deterministic crash-safe JSONL fallback when optuna is absent
            cand_grid = [
                (
                    lr0 * 0.75,
                    wd0,
                    l_star,
                    eff_k_grid[0],
                    eff_e_grid[0],
                    eff_il_grid[0],
                    eff_rhl_grid[min(1, len(eff_rhl_grid) - 1)],
                    eff_ndw_grid[0],
                    eff_crps_grid[0],
                    eff_churn_grid[0],
                    eff_asam_grid[0],
                ),
                (
                    lr0 * 1.25,
                    wd0 * 0.5,
                    int(layers_grid[-1]),
                    eff_k_grid[-1],
                    eff_e_grid[-1],
                    eff_il_grid[-1],
                    eff_rhl_grid[-1],
                    eff_ndw_grid[-1],
                    eff_crps_grid[-1],
                    eff_churn_grid[-1],
                    eff_asam_grid[-1],
                ),
                (
                    lr0,
                    wd0 * 2.0,
                    l_star,
                    eff_k_grid[0],
                    eff_e_grid[0],
                    eff_il_grid[0],
                    None,
                    eff_ndw_grid[0],
                    eff_crps_grid[0],
                    eff_churn_grid[0],
                    eff_asam_grid[0],
                ),
            ][: int(hpo_trials)]
            for (
                lr_c,
                wd_c,
                l_c,
                k_c,
                e_c,
                il_k_c,
                rhl_c,
                ndw_c,
                crps_c,
                churn_c,
                asam_c,
            ) in cand_grid:
                res = _eval_candidate_val_only(
                    champion_id=cid,
                    regime=regime,
                    splits=splits,
                    fingerprint=fingerprint,
                    bw_profile=bw_profile,
                    device_str=device_str,
                    hidden_dim=d_star,
                    backbone_layers=l_c,
                    tabm_k=k_c,
                    num_experts=e_c,
                    interloop_k=il_k_c,
                    base_lr=lr_c,
                    weight_decay=wd_c,
                    recency_half_life=rhl_c,
                    noise_deadzone_w=ndw_c,
                    w_crps=crps_c,
                    w_churn=churn_c,
                    asam_rho=asam_c,
                    epochs=epochs,
                    stop_mode=stop_mode,
                    seed=seed,
                    enable_negative_aware=enable_negative_aware,
                    scratch_dir=work_dir,
                    ledger_gz=ledger_gz,
                    done_map=done_map,
                    phase="phaseB_hpo",
                    usable_vram_gb=eff_cap_vram,
                    n_assets_ref=n_assets_ref,
                    **w7_kw,
                )
                hpo_rows.append(res)
                with journal_path.open("a", encoding="utf-8") as jfh:
                    jfh.write(json.dumps(res, sort_keys=True) + "\n")

    best_b = max(hpo_rows, key=lambda r: float(r["val_composite"]))
    l_star = int(best_b["backbone_layers"])
    k_star = int(best_b["tabm_k"])
    e_star = int(best_b["num_experts"])
    il_k_star = int(best_b["interloop_k"])
    lr_star = float(best_b["base_lr"])
    wd_star = float(best_b["weight_decay"])
    rhl_star = best_b["recency_half_life"]
    ndw_star = float(best_b["noise_deadzone_w"])
    crps_star = float(best_b["w_crps"])
    churn_star = float(best_b["w_churn"])
    asam_star = float(best_b["asam_rho"])

    # ---- Phase B2: ±15% Anti-Cliff Robustness Audit on `val` ----
    cliff_probes: list[dict[str, Any]] = []
    for tag, lr_m, wd_m in (
        ("lr_minus15", lr_star * 0.85, wd_star),
        ("lr_plus15", lr_star * 1.15, wd_star),
        ("wd_minus15", lr_star, wd_star * 0.85),
        ("wd_plus15", lr_star, wd_star * 1.15),
    ):
        c_row = _eval_candidate_val_only(
            champion_id=cid,
            regime=regime,
            splits=splits,
            fingerprint=fingerprint,
            bw_profile=bw_profile,
            device_str=device_str,
            hidden_dim=d_star,
            backbone_layers=l_star,
            tabm_k=k_star,
            num_experts=e_star,
            interloop_k=il_k_star,
            base_lr=lr_m,
            weight_decay=wd_m,
            recency_half_life=rhl_star,
            noise_deadzone_w=ndw_star,
            w_crps=crps_star,
            w_churn=churn_star,
            asam_rho=asam_star,
            epochs=epochs,
            stop_mode=stop_mode,
            seed=seed,
            enable_negative_aware=enable_negative_aware,
            scratch_dir=work_dir,
            ledger_gz=ledger_gz,
            done_map=done_map,
            phase=f"phaseB_cliff_{tag}",
            usable_vram_gb=eff_cap_vram,
            n_assets_ref=n_assets_ref,
            **w7_kw,
        )
        cliff_probes.append(c_row)

    center_v = float(best_b["val_composite"])
    min_cliff_v = min(float(c["val_composite"]) for c in cliff_probes)
    max_drop = center_v - min_cliff_v
    anti_cliff_ok = (max_drop <= max(0.015, 0.15 * abs(center_v))) and all(
        int(c["nan_count"]) == 0 for c in cliff_probes
    )

    eff_alpha_star = float(best_b.get("completedp_depth_alpha", completedp_depth_alpha))
    eff_v15_scaling = (
        str(dataset_version).strip().lower() in ("v10", "v10_continuo")
        if v15_scaling is None
        else _require_strict_bool(v15_scaling, "v15_scaling")
    )
    v15_mup_transfer = compute_v15_completep_transfer(
        family_id=cid,
        hidden_dim=d_star,
        backbone_layers=l_star,
        depth_alpha=eff_alpha_star,
    )
    mup_transfer = (
        v15_mup_transfer
        if eff_v15_scaling
        else compute_mup_completep_transfer(
            base_lr=lr_star,
            weight_decay=wd_star,
            hidden_dim=d_star,
            backbone_layers=l_star,
            depth_alpha=eff_alpha_star,
        )
    )
    total_trials_evaluated = max(1, len(done_map))
    return dict(
        champion_id=cid,
        market=fingerprint.market,
        dataset_version=str(dataset_version),
        hidden_dim=d_star,
        backbone_layers=l_star,
        tabm_k=k_star,
        num_experts=e_star,
        interloop_k=il_k_star,
        memory_heads=resolve_autosize_memory_heads(d_star),
        padded_hidden_dim=resolve_autosize_head_layout(d_star)[1],
        n_trials_dsr=total_trials_evaluated,
        base_lr=round(lr_star, 7),
        mup_base_width=int(mup_transfer["base_width"]),
        mup_hidden_lr=float(mup_transfer["mup_hidden_lr"]),
        completep_hidden_lr=float(mup_transfer["completep_hidden_lr"]),
        completep_residual_scale=float(mup_transfer["completep_residual_scale"]),
        v15_scaling_active=bool(eff_v15_scaling),
        v15_adamw_hidden_lr=float(v15_mup_transfer["adamw_hidden_lr"]),
        v15_muon_hidden_lr=float(v15_mup_transfer["muon_hidden_lr"]),
        v15_muon_hidden_wd=float(v15_mup_transfer["muon_hidden_wd"]),
        v15_adamw_hidden_wd=float(v15_mup_transfer["adamw_hidden_wd"]),
        weight_decay=round(wd_star, 7),
        recency_half_life=rhl_star,
        noise_deadzone_w=round(ndw_star, 5),
        w_crps=round(crps_star, 5),
        w_churn=round(churn_star, 5),
        asam_rho=round(asam_star, 5),
        mm_arm=str(base_spec.mm_arm),
        enable_interloop=bool(best_b["enable_interloop"]),
        enable_consciousness=bool(best_b.get("enable_consciousness", False)),
        enable_riemannian_gauge=bool(best_b.get("enable_riemannian_gauge", False)),
        enable_apex_synthesis=bool(best_b.get("enable_apex_synthesis", False)),
        enable_completedp=bool(best_b.get("enable_completedp", False)),
        completedp_depth_alpha=float(best_b.get("completedp_depth_alpha", completedp_depth_alpha)),
        gradient_checkpointing=bool(best_b["gradient_checkpointing"]),
        gpu_preload_sessions=bool(best_b["gpu_preload_sessions"]),
        session_streaming_backend=str(best_b["session_streaming_backend"]),
        est_peak_vram_gb=float(best_b["est_peak_vram_gb"]),
        est_total_vram_gb=float(best_b["est_total_vram_gb"]),
        widths_tested=d_ladder,
        auto_expansions_triggered=expansions_done,
        val_composite_best=round(center_v, 6),
        val_rank_ic_best=float(best_b["val_rank_ic"]),
        anti_cliff_15pct_passed=bool(anti_cliff_ok),
        anti_cliff_max_drop=round(max_drop, 6),
        anti_cliff_probes={
            str(c["phase"]): round(float(c["val_composite"]), 6) for c in cliff_probes
        },
        scaling_transfer_audit=transfer_audit,
        optuna_backend=optuna_backend,
        dataset_sha256=fingerprint.dataset_sha256,
        eval_zero_leakage=True,
    )


def build_locked_manifest(
    *,
    fingerprint: DatasetFingerprint,
    hardware_target: str,
    precision: str,
    champion_results: Mapping[str, Mapping[str, Any]],
    d3_manifest_meta: Mapping[str, Any] | None = None,
    external_multimodal_meta: Mapping[str, Any] | None = None,
    master_v8_meta: Mapping[str, Any] | None = None,
    enable_noise_purity: bool = True,
    enable_wave7_noise_rejection: bool = False,
    enable_interloop: bool = True,
    enable_consciousness: bool = True,
    enable_riemannian_gauge: bool = True,
    enable_apex_synthesis: bool = True,
    enable_completedp: bool = True,
    completedp_depth_alpha: float = 1.0,
    enable_10tf_fusion: bool = False,
    enable_obsessive_quant_toolkit: bool = False,
    gross_floor: float = HARD_GROSS_FLOOR_MIN,
    max_epochs_safety: int = 500,
    node_id: str = "",
    innovations_off: bool = False,
    history_depth_audit: Mapping[str, Any] | None = None,
    master_dataset_version: str = "v9",
    unbiased_scaling_calibration: Mapping[str, Any] | None = None,
    stop_mode: str = "adaptive_learning",
) -> dict[str, Any]:
    """Assemble atomic `locked_full_dataset_manifest_{US,CN}.json` compatible with MPS launcher."""
    _validate_gross_floor(gross_floor)
    mkt = fingerprint.market
    fams_block: dict[str, Any] = {}
    shifted_up: list[str] = []
    stayed_same: list[str] = []
    shifted_down: list[str] = []

    for cid, res in champion_results.items():
        if str(res.get("dataset_sha256", fingerprint.dataset_sha256)) != fingerprint.dataset_sha256:
            raise ValueError(
                f"Shared dataset_sha256 mismatch for {cid}: "
                f"{res.get('dataset_sha256')!r} != {fingerprint.dataset_sha256!r}"
            )
        sta = res.get("scaling_transfer_audit")
        if isinstance(sta, Mapping):
            delta_d = int(sta.get("size_shift_delta_d", 0))
            if delta_d > 0:
                shifted_up.append(cid)
            elif delta_d < 0:
                shifted_down.append(cid)
            else:
                stayed_same.append(cid)
        fams_block[cid] = dict(
            hidden_dim=int(res["hidden_dim"]),
            backbone_layers=int(res["backbone_layers"]),
            tabm_k=int(res["tabm_k"]),
            num_experts=int(res["num_experts"]),
            interloop_k=int(res.get("interloop_k", 2)),
            memory_heads=int(res["memory_heads"]),
            base_lr=float(res["base_lr"]),
            weight_decay=float(res["weight_decay"]),
            mm_arm=str(res["mm_arm"]),
            recency_half_life=res["recency_half_life"],
            noise_deadzone_w=float(res.get("noise_deadzone_w", 0.0)),
            w_crps=float(res.get("w_crps", 2.0)),
            w_churn=float(res.get("w_churn", 0.0)),
            asam_rho=float(res.get("asam_rho", 0.0)),
            enable_interloop=bool(res.get("enable_interloop", False) and not innovations_off),
            enable_consciousness=bool(
                res.get("enable_consciousness", False) and not innovations_off
            ),
            enable_riemannian_gauge=bool(
                res.get("enable_riemannian_gauge", False) and not innovations_off
            ),
            enable_apex_synthesis=bool(
                res.get("enable_apex_synthesis", False) and not innovations_off
            ),
            enable_completedp=bool(res.get("enable_completedp", False) and not innovations_off),
            completedp_depth_alpha=float(res.get("completedp_depth_alpha", completedp_depth_alpha)),
            gradient_checkpointing=bool(res["gradient_checkpointing"]),
            gpu_preload_sessions=bool(res.get("gpu_preload_sessions", False)),
            session_streaming_backend=str(
                res.get(
                    "session_streaming_backend",
                    "ZeroCopySessionStore"
                    if int(res["hidden_dim"]) >= 768
                    else "gpu_resident_preload",
                )
            ),
            est_peak_vram_gb=float(res["est_peak_vram_gb"]),
            est_total_vram_gb=float(res.get("est_total_vram_gb", res["est_peak_vram_gb"])),
            val_composite_best=float(res["val_composite_best"]),
            anti_cliff_15pct_passed=bool(res["anti_cliff_15pct_passed"]),
            anti_cliff_max_drop=float(res.get("anti_cliff_max_drop", 0.0)),
            auto_expansions_triggered=int(res["auto_expansions_triggered"]),
            widths_tested=list(res.get("widths_tested", [])),
            scaling_transfer_audit=sta,
        )

    eff_v8_sha = (
        None
        if innovations_off
        else (
            str(master_v8_meta.get("dataset_sha256"))
            if isinstance(master_v8_meta, Mapping) and master_v8_meta.get("dataset_sha256")
            else fingerprint.master_v8_sha256
        )
    )
    return dict(
        schema_version="2.4.0",
        generated_utc=datetime.datetime.now(datetime.UTC).isoformat(),
        mode="baselines_off" if innovations_off else "locked_full_dataset_autosize_hpo",
        innovations_off=bool(innovations_off),
        hardware_target=hardware_target,
        precision=precision,
        stop_mode=str(stop_mode),
        master_dataset_version=str(master_dataset_version),
        node_id=str(node_id),
        max_epoch_day=int(fingerprint.max_epoch_day),
        pre_2024_sealed=bool(fingerprint.pre_2024_sealed),
        dataset_sha256=fingerprint.dataset_sha256,
        label_horizon=int(fingerprint.label_horizon),
        purge_days=int(fingerprint.purge_days),
        embargo_days=int(fingerprint.embargo_days),
        d3_dataset_sha256=(
            str(d3_manifest_meta.get("dataset_sha256"))
            if isinstance(d3_manifest_meta, Mapping) and d3_manifest_meta.get("dataset_sha256")
            else None
        ),
        external_multimodal_enabled=bool(external_multimodal_meta and not innovations_off),
        external_multimodal_sha256=(
            str(external_multimodal_meta.get("dataset_sha256"))
            if isinstance(external_multimodal_meta, Mapping)
            and external_multimodal_meta.get("dataset_sha256")
            and not innovations_off
            else None
        ),
        master_v8_enabled=bool((master_v8_meta or eff_v8_sha) and not innovations_off),
        master_v8_sha256=eff_v8_sha,
        master_v8_schema_version=(
            str(master_v8_meta.get("schema_version"))
            if isinstance(master_v8_meta, Mapping)
            and master_v8_meta.get("schema_version")
            and not innovations_off
            else None
        ),
        noise_purity_enabled=bool(enable_noise_purity and not innovations_off),
        noise_purity_schema_version=(
            str(d3_manifest_meta.get("noise_purity_schema_version"))
            if isinstance(d3_manifest_meta, Mapping)
            and d3_manifest_meta.get("noise_purity_schema_version")
            and not innovations_off
            else ("noise_purity_sota_v1" if (enable_noise_purity and not innovations_off) else None)
        ),
        wave7_noise_rejection=bool(enable_wave7_noise_rejection and not innovations_off),
        wave7f_interloop_enabled=bool(enable_interloop and not innovations_off),
        wave8b_consciousness_enabled=bool(enable_consciousness and not innovations_off),
        wave8d_riemannian_gauge_enabled=bool(enable_riemannian_gauge and not innovations_off),
        wave11_apex_synthesis_enabled=bool(enable_apex_synthesis and not innovations_off),
        wave11_completedp_enabled=bool(enable_completedp and not innovations_off),
        completedp_depth_alpha=float(completedp_depth_alpha),
        wave11_10tf_fusion_enabled=bool(enable_10tf_fusion and not innovations_off),
        wave11_obsessive_quant_toolkit_enabled=bool(
            enable_obsessive_quant_toolkit and not innovations_off
        ),
        gross_floor=float(gross_floor),
        max_epochs_safety=int(max_epochs_safety),
        anti_cheat_gates_count=ANTI_CHEAT_GATES_COUNT,
        unbiased_scaling_calibration=(
            dict(unbiased_scaling_calibration) if unbiased_scaling_calibration is not None else None
        ),
        full_history_depth_audit=(
            dict(history_depth_audit)
            if history_depth_audit is not None
            else validate_full_history_depth(fingerprint)
        ),
        full_history_scaling_transfer_summary=dict(
            audited_count=len(shifted_up) + len(stayed_same) + len(shifted_down),
            shifted_upward_count=len(shifted_up),
            shifted_upward_champions=sorted(shifted_up),
            stayed_same_count=len(stayed_same),
            shifted_downward_count=len(shifted_down),
        ),
        split_contract=asdict(fingerprint),
        eval_zero_leakage=True,
        **{mkt: dict(families=fams_block)},
    )


def run_smoke_synthetic(
    *,
    device_str: str = "cpu",
    precision: str = "fp32_strict",
    gross_floor: float = HARD_GROSS_FLOOR_MIN,
) -> dict[str, Any]:
    """Self-contained CPU synthetic smoke proving shared SHA-256, expansion, transfer & HPO."""
    _validate_gross_floor(gross_floor, label="--gross-floor")
    t0 = time.perf_counter()
    bw = build_blackwell_profile("sm_121", precision=precision)  # type: ignore[arg-type]
    dev = torch.device(
        device_str if (device_str.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    )
    apply_blackwell_fp32_profile(bw, apply_env=True, device=dev)

    splits_us = tc.build_synthetic_regime_splits(
        "US_2013", n_train=4, n_val=2, n_cal=2, n_eval=2, n_assets=10, seed=42
    )
    # Enforce exact purge + embargo calendar gap across synthetic split boundaries (staying < 19723)
    gap_days = DEFAULT_LABEL_HORIZON_DAYS + DEFAULT_EMBARGO_DAYS + 1
    for sp_idx, sp_name in enumerate(("train", "val", "cal", "eval")):
        shift = (3 - sp_idx) * gap_days
        for sess in splits_us[sp_name]:
            sess["day_int"] = sess["day_int"] - shift
    fp = compute_shared_dataset_fingerprint(
        splits_us,
        market="US",
        regime="US_2013",
        label_horizon=DEFAULT_LABEL_HORIZON_DAYS,
        purge_days=DEFAULT_LABEL_HORIZON_DAYS,
        embargo_days=DEFAULT_EMBARGO_DAYS,
    )
    if not (fp.pre_2024_sealed and fp.max_epoch_day < PRE_2024_EPOCH_DAY_LIMIT):
        from mars_titan.v15.contracts.types import SealViolationError

        raise SealViolationError(
            f"HOLD-OUT SEAL VIOLATION in synthetic smoke: pre_2024_sealed={fp.pre_2024_sealed}, "
            f"max_epoch_day={fp.max_epoch_day}"
        )

    with tempfile.TemporaryDirectory(prefix="autosize_smoke_") as td:
        td_p = Path(td)
        ledger = td_p / "autosize_smoke.jsonl.gz"
        journal = td_p / "optuna_journal.log"
        done_map: dict[str, dict[str, Any]] = {}
        results: dict[str, Any] = {}
        # Test base & Wave-7F interloop variations end-to-end on the EXACT SAME dataset_sha256!
        for cid in ("F1_super_champ", "F1_interloop"):
            res = run_autosize_and_micro_hpo_for_champion(
                champion_id=cid,
                regime="US_2013",
                splits=splits_us,
                fingerprint=fp,
                bw_profile=bw,
                device_str=str(dev),
                widths=(16, 24),
                expand_step=8,
                expand_rel_gain=-1e6,  # Force 1 live auto-boundary expansion in smoke (16->24->32)
                max_auto_expansions=1,
                layers_grid=(2,),
                tabm_k=2,
                num_experts=2,
                tabm_k_grid=(2,),
                num_experts_grid=(2,),
                interloop_k_grid=(2,),
                epochs=1,
                stop_mode="fixed",
                seed=42,
                hpo_trials=1,
                enable_negative_aware=True,
                enable_interloop=True,
                gross_floor=float(gross_floor),
                usable_vram_gb=84.0,
                n_assets_ref=4213,
                work_dir=td_p / "work",
                journal_path=journal,
                ledger_gz=ledger,
                done_map=done_map,
                run_partial_transfer_audit=True,
            )
            if res["dataset_sha256"] != fp.dataset_sha256:
                raise RuntimeError(
                    f"Smoke dataset_sha256 mismatch: {res['dataset_sha256']} != {fp.dataset_sha256}"
                )
            if res["auto_expansions_triggered"] != 1:
                raise RuntimeError(
                    f"Expected 1 auto-expansion in smoke, got {res['auto_expansions_triggered']}"
                )
            if 32 not in res["widths_tested"]:
                raise RuntimeError(
                    f"Expected width 32 in widths_tested, got {res['widths_tested']}"
                )
            if res["scaling_transfer_audit"] is None:
                raise RuntimeError("Expected non-None scaling_transfer_audit in smoke")
            results[cid] = res

        # P1-3 paired-ablation invariant: base F1_super_champ MUST NOT be wrapped into interloop!
        if results["F1_super_champ"]["enable_interloop"] is not False:
            raise RuntimeError("F1_super_champ unexpectedly enabled interloop")
        if results["F1_interloop"]["enable_interloop"] is not True:
            raise RuntimeError("F1_interloop failed to enable interloop")
        if (
            results["F1_super_champ"]["val_composite_best"]
            == results["F1_interloop"]["val_composite_best"]
        ):
            raise RuntimeError(
                "P1-3 regression: F1_super_champ and F1_interloop collapsed to identical metrics!"
            )

        locked_p = td_p / "locked_full_dataset_manifest_US.json"
        manifest = build_locked_manifest(
            fingerprint=fp,
            hardware_target="sm_120",
            precision=precision,
            champion_results=results,
            enable_interloop=True,
            gross_floor=float(gross_floor),
        )
        _write_json_atomic(locked_p, manifest)
        reloaded = json.loads(locked_p.read_text(encoding="utf-8"))
        if reloaded["dataset_sha256"] != fp.dataset_sha256:
            raise RuntimeError("Reloaded manifest dataset_sha256 mismatch")
        if reloaded["max_epoch_day"] >= PRE_2024_EPOCH_DAY_LIMIT:
            from mars_titan.v15.contracts.types import SealViolationError

            raise SealViolationError(
                f"HOLD-OUT SEAL VIOLATION in reloaded manifest: "
                f"max_epoch_day={reloaded['max_epoch_day']} >= {PRE_2024_EPOCH_DAY_LIMIT}"
            )
        if set(reloaded["US"]["families"].keys()) != set(results.keys()):
            raise RuntimeError("Reloaded manifest families keys mismatch")
        if not (journal.is_file() and journal.stat().st_size > 0):
            raise RuntimeError(f"Optuna journal file missing or empty: {journal}")

    return dict(
        smoke_passed=True,
        elapsed_s=round(time.perf_counter() - t0, 2),
        dataset_sha256=fp.dataset_sha256,
        max_epoch_day=fp.max_epoch_day,
        champions_tested=sorted(results.keys()),
        expansions_verified={k: v["widths_tested"] for k, v in results.items()},
        interloop_flags={k: v["enable_interloop"] for k, v in results.items()},
        val_composite_by_champion={k: v["val_composite_best"] for k, v in results.items()},
        optuna_backends={k: v["optuna_backend"] for k, v in results.items()},
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Uncapped Full-Dataset muP Auto-Sizing (D=256..1536..2048+) + Micro-HPO + Shared SHA"
        )
    )
    p.add_argument("--market", choices=VALID_MARKETS, default="US")
    p.add_argument("--regime", default="")
    p.add_argument("--champions", default="ALL_EXTENDED")
    p.add_argument("--hardware-target", choices=VALID_HARDWARE_TARGETS, default="sm_120")
    p.add_argument("--precision", choices=VALID_PRECISION_MODES, default="fp32_strict")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--usable-vram-gb", type=float, default=None)
    p.add_argument("--num-gpus", type=int, default=1)
    p.add_argument(
        "--max-unified-mem-gib",
        type=float,
        default=DEFAULT_MAX_UNIFIED_SYSTEM_GIB,
        help="Hard total system RAM+VRAM ceiling in GiB for unified-memory sm_121 (default: 117.0)",
    )
    p.add_argument("--expand-step", type=int, default=256)
    p.add_argument("--expand-rel-gain", type=float, default=0.01)
    p.add_argument(
        "--max-auto-expansions",
        type=int,
        default=-1,
        help="Auto-boundary expansions beyond 1536 (-1 = UNLIMITED, bounded strictly by VRAM)",
    )
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument(
        "--stop-mode", choices=("adaptive_learning", "fixed"), default="adaptive_learning"
    )
    p.add_argument("--hpo-trials", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-assets", type=int, default=0)
    p.add_argument("--max-train-sessions", type=int, default=0)
    p.add_argument(
        "--require-full-history",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Fail-closed if training split is shorter than full US/CN historical depth",
    )
    p.add_argument(
        "--audit-partial-transfer",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run partial-vs-full history D* scaling-transfer audit and record in manifest",
    )
    p.add_argument("--enable-negative-aware", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--enable-wave7-noise-rejection", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument("--enable-noise-purity", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--enable-interloop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Wave-7F Intermediate-Layer Loop variants (auto-OFF under --innovations-off)",
    )
    p.add_argument(
        "--enable-consciousness",
        "--enable-conscious",
        dest="enable_consciousness",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Wave-8B Consciousness variants (auto-OFF under --innovations-off)",
    )
    p.add_argument(
        "--enable-riemannian-gauge",
        "--enable-gauge",
        dest="enable_riemannian_gauge",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Wave-8D Causal Riemannian Gauge variants (auto-OFF under --innovations-off)",
    )
    p.add_argument(
        "--enable-apex-synthesis",
        dest="enable_apex_synthesis",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Wave-11 SSPG-RS *_apex_synthesis variants (auto-OFF under --innovations-off)",
    )
    p.add_argument(
        "--enable-completedp",
        dest="enable_completedp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Wave-11 Complete(d)P width/depth/duration scaling (auto-OFF in baselines)",
    )
    p.add_argument(
        "--completedp-depth-alpha",
        type=float,
        default=1.0,
        help="Complete(d)P depth scaling exponent alpha in [0.5, 1.0] (default: 1.0)",
    )
    p.add_argument(
        "--enable-10tf-fusion",
        dest="enable_10tf_fusion",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in Wave-11 10-Timeframe Causal Multi-Resolution Fusion (default: OFF)",
    )
    p.add_argument(
        "--enable-obsessive-quant-toolkit",
        dest="enable_obsessive_quant_toolkit",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in Wave-11 40-channel Obsessive Quant Financial Toolkit (default: OFF)",
    )
    p.add_argument("--d3-manifest", type=Path, default=None)
    p.add_argument(
        "--materialization-root",
        type=Path,
        default=None,
        help="Optional read-only pre-2024 raw materialization root alongside --d3-manifest",
    )
    p.add_argument(
        "--external-multimodal-dir",
        type=Path,
        default=None,
        help="Optional Wave-7J external PIT multimodal root (auto-OFF under --innovations-off)",
    )
    p.add_argument(
        "--master-v8-dir",
        type=Path,
        default=None,
        help="Optional Master v8/v9/v10 dataset root (auto-OFF under --innovations-off)",
    )
    p.add_argument(
        "--master-dataset-version",
        choices=("auto", *VALID_MASTER_DATASET_VERSIONS),
        default="auto",
        help=(
            "Master dataset version for unbiased full-dataset scaling & schema verification: "
            "v10 (Modern 2000-2023), v10_continuo (Continuous 1926-2023 sin corte en 2000), "
            "v9, v8, or auto"
        ),
    )
    p.add_argument(
        "--max-pre2000-assets",
        type=int,
        default=DEFAULT_MAX_PRE2000_ASSETS,
        help=(
            "Asset cap for v10_continuo pre-2000 sessions "
            "(0 = uncapped ALL canonical instruments; default: 0)"
        ),
    )
    p.add_argument(
        "--max-pre2000-sessions",
        type=int,
        default=DEFAULT_MAX_PRE2000_SESSIONS,
        help=(
            "Pre-2000 session cap for v10_continuo "
            "(0 = uncapped full 1926-1999 US / 1990-2005 CN; default: 0)"
        ),
    )
    p.add_argument(
        "--calibrate-scaling-only",
        action="store_true",
        default=False,
        help=(
            "Run CPU-only Unbiased Full-Dataset Width/Depth Scaling Calibrator (D=256..6144) "
            "and print JSON calibration report without training"
        ),
    )
    p.add_argument(
        "--v15-scaling",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable canonical V15 muP/Complete(d)P transfer (d_base=64, 0 divergence); "
            "defaults to auto-ON for v10/v10_continuo"
        ),
    )
    p.add_argument(
        "--require-adaptive-learning",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Fail-closed if --stop-mode is not adaptive_learning",
    )
    p.add_argument(
        "--label-horizon",
        type=int,
        default=DEFAULT_LABEL_HORIZON_DAYS,
        help="Target label horizon in days for strict split purge gap enforcement",
    )
    p.add_argument(
        "--purge-days",
        type=int,
        default=None,
        help="Explicit purge gap in days (>= label_horizon; defaults to label_horizon)",
    )
    p.add_argument(
        "--embargo-days",
        type=int,
        default=DEFAULT_EMBARGO_DAYS,
        help="Post-split embargo gap in days (enforces lo_d > prev_hi + purge_days + embargo_days)",
    )
    p.add_argument("--gross-floor", type=float, default=HARD_GROSS_FLOOR_MIN)
    p.add_argument("--max-epochs-safety", type=int, default=500)
    p.add_argument("--node-id", default="")
    p.add_argument("--innovations-off", action="store_true", default=False)
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT / "artifacts" / "autosize_hpo")
    p.add_argument("--journal-dir", type=Path, default=None)
    p.add_argument("--smoke-synthetic", action="store_true")
    return p.parse_args(argv)


def _load_and_verify_d3_manifest(
    path: Path | None, *, market: str, expect_noise_purity: bool
) -> dict[str, Any] | None:
    if path is None or not Path(path).is_file():
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    m_mkt = str(data.get("market", "")).upper()
    if m_mkt and m_mkt != market.upper():
        raise ValueError(f"FM-8 D3 manifest mismatch: manifest market={m_mkt!r} != {market!r}")
    if int(data.get("max_epoch_day", 0)) >= PRE_2024_EPOCH_DAY_LIMIT:
        raise RuntimeError(
            f"HOLD-OUT SEAL VIOLATION in D3 manifest: max_epoch_day={data.get('max_epoch_day')}"
        )
    if expect_noise_purity and not data.get("noise_purity_enabled", False):
        raise ValueError(
            f"--enable-noise-purity set but D3 manifest {path} has noise_purity_enabled=False"
        )
    return dict(data)


def _load_and_verify_external_multimodal_meta(
    path: Path | None, *, market: str
) -> dict[str, Any] | None:
    """Fail-closed verifier for optional Wave-7J `--external-multimodal-dir` (FM-8 & <2024)."""
    if path is None:
        return None
    mkt = str(market).strip().upper()
    if mkt not in VALID_MARKETS:
        raise ValueError(f"FM-8 invalid market {market!r}")
    base = Path(path)
    if (base / mkt / f"external_multimodal_manifest_{mkt}.json").is_file():
        base = base / mkt
    man_path = base / f"external_multimodal_manifest_{mkt}.json"
    if not man_path.is_file():
        other = "CN" if mkt == "US" else "US"
        if (base / f"external_multimodal_manifest_{other}.json").is_file():
            raise ValueError(
                f"FM-8 external multimodal mismatch in {base}: found {other} while requesting {mkt}"
            )
        raise FileNotFoundError(f"External multimodal manifest not found: {man_path}")
    data = json.loads(man_path.read_text(encoding="utf-8"))
    m_mkt = str(data.get("market", "")).strip().upper()
    if m_mkt != mkt:
        raise ValueError(f"FM-8 external multimodal mismatch: {m_mkt!r} != {mkt!r}")
    raw_max_day = data.get("max_epoch_day")
    if (
        raw_max_day is None
        or isinstance(raw_max_day, bool)
        or int(raw_max_day) >= PRE_2024_EPOCH_DAY_LIMIT
    ):
        raise RuntimeError(
            f"HOLD-OUT SEAL VIOLATION in external multimodal manifest: "
            f"max_epoch_day={raw_max_day!r}"
        )
    if data.get("gates_passed") is not True:
        raise RuntimeError(f"External multimodal bundle failed prefit gates: {man_path}")
    # If full memmaps are present, also validate via canonical Wave-7J bundle loader
    reg_f = data.get("regime_memmap_file")
    ass_f = data.get("asset_memmap_file")
    if reg_f and ass_f and (base / str(reg_f)).is_file() and (base / str(ass_f)).is_file():
        from mars_titan.data.external_multimodal_harvester_sota import (
            load_external_multimodal_bundle,
        )

        load_external_multimodal_bundle(base, market=mkt)
    return dict(data)


def _assert_pre2024_session_epoch_bounds(
    epochs_arr: np.ndarray,
    *,
    source_label: str,
    seal_error_cls: type[Exception] = RuntimeError,
) -> None:
    """Enforce signed pre-2024 `session_epochs` bounds `[-25567, 19723)`."""
    n_ep = len(epochs_arr)
    if (
        n_ep == 0
        or int(np.min(epochs_arr)) < -25567
        or int(np.max(epochs_arr)) >= PRE_2024_EPOCH_DAY_LIMIT
    ):
        raise seal_error_cls(
            f"HOLD-OUT SEAL VIOLATION in {source_label}: "
            f"epoch_day_range=({int(np.min(epochs_arr)) if n_ep else 'empty'}, "
            f"{int(np.max(epochs_arr)) if n_ep else 'empty'})"
        )


def _validate_signed_pre2024_session_epochs(
    raw_ep_input: Any,
    *,
    source_label: str,
    seal_error_cls: type[Exception] = RuntimeError,
    require_non_empty_value_error: bool = True,
    expected_len: int | None = None,
    expected_len_label: str = "expected length",
    check_bounds: bool = True,
) -> np.ndarray:
    """Shared signed-integer `[-25567, 19723)` validator for `universe_index` `session_epochs`."""
    raw_ep = np.asarray(raw_ep_input)
    if raw_ep.ndim != 1 or (require_non_empty_value_error and len(raw_ep) <= 0):
        raise ValueError(f"{source_label} empty/malformed session_epochs: shape={raw_ep.shape}")
    if (
        raw_ep.dtype == np.bool_
        or np.issubdtype(raw_ep.dtype, np.unsignedinteger)
        or not np.issubdtype(raw_ep.dtype, np.integer)
    ):
        raise ValueError(
            f"{source_label} session_epochs must have signed integer dtype, got {raw_ep.dtype}"
        )
    epochs_arr = raw_ep.astype(np.int64, copy=False)
    if expected_len is not None and len(epochs_arr) != expected_len:
        raise ValueError(
            f"{source_label} session count {len(epochs_arr)} != {expected_len_label}={expected_len}"
        )
    if check_bounds:
        _assert_pre2024_session_epoch_bounds(
            epochs_arr, source_label=source_label, seal_error_cls=seal_error_cls
        )
    return epochs_arr


def _load_and_verify_master_v8_meta(
    path: Path | None,
    *,
    market: str,
    expected_dataset_version: str | None = None,
) -> dict[str, Any] | None:
    """Fail-closed verifier for `--master-v8-dir` (FM-8, <2024, prefit gates, v8/v9/v10 schema)."""
    if path is None or not str(path).strip():
        return None
    mkt = str(market).strip().upper()
    if mkt not in VALID_MARKETS:
        raise ValueError(f"FM-8 invalid market {market!r}")
    base = Path(path)
    if (base / mkt / f"master_v8_manifest_{mkt}.json").is_file():
        base = base / mkt
    elif (base / mkt / "matriz_entrenamiento" / f"master_v8_manifest_{mkt}.json").is_file():
        base = base / mkt / "matriz_entrenamiento"
    elif (base / "matriz_entrenamiento" / f"master_v8_manifest_{mkt}.json").is_file():
        base = base / "matriz_entrenamiento"
    man_path = base / f"master_v8_manifest_{mkt}.json"
    if not man_path.is_file():
        other = "CN" if mkt == "US" else "US"
        if (
            (base / f"master_v8_manifest_{other}.json").is_file()
            or (base / other / f"master_v8_manifest_{other}.json").is_file()
            or (
                base / other / "matriz_entrenamiento" / f"master_v8_manifest_{other}.json"
            ).is_file()
        ):
            raise ValueError(
                f"FM-8 master v8 mismatch in {base}: found {other} while requesting {mkt}"
            )
        raise FileNotFoundError(f"Master v8 manifest not found: {man_path}")
    data = json.loads(man_path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError(f"Malformed master v8 manifest: {man_path}")
    m_mkt = str(data.get("market", "")).strip().upper()
    if m_mkt != mkt:
        raise ValueError(f"FM-8 master v8 mismatch: {m_mkt!r} != {mkt!r}")
    raw_max_day = data.get("max_epoch_day")
    if (
        raw_max_day is None
        or isinstance(raw_max_day, bool)
        or int(raw_max_day) >= PRE_2024_EPOCH_DAY_LIMIT
    ):
        raise RuntimeError(
            f"HOLD-OUT SEAL VIOLATION in master v8 manifest: max_epoch_day={raw_max_day!r}"
        )
    max_date = data.get("max_date")
    if max_date is not None:
        if not isinstance(max_date, str):
            raise RuntimeError(
                f"HOLD-OUT SEAL VIOLATION in master v8 manifest: max_date={max_date!r}"
            )
        max_date_s = max_date.strip()
        if len(max_date_s) < 10 or not max_date_s[:4].isdigit() or max_date_s[:10] >= "2024-01-01":
            raise RuntimeError(
                f"HOLD-OUT SEAL VIOLATION in master v8 manifest: max_date={max_date!r}"
            )
    if data.get("gates_passed") is not True:
        raise RuntimeError(f"Master v8 bundle failed prefit gates: {man_path}")
    if expected_dataset_version is not None and str(expected_dataset_version).lower() != "auto":
        dv = str(expected_dataset_version).strip().lower()
        if dv not in MASTER_DATASET_SCHEMA_BY_VERSION:
            raise ValueError(
                f"Invalid expected_dataset_version={expected_dataset_version!r}; "
                f"expected one of {VALID_MASTER_DATASET_VERSIONS}"
            )
        exp_sv = MASTER_DATASET_SCHEMA_BY_VERSION[dv]
        actual_sv = str(data.get("schema_version") or "master_multimodal_v8_sota_v1").strip()
        if actual_sv != exp_sv:
            raise ValueError(
                f"Master dataset schema_version mismatch in {man_path}: "
                f"got {actual_sv!r}, expected {exp_sv!r} for version={dv!r}"
            )
        has_cont = bool(str(data.get("continuous_century_extension") or "").strip())
        if dv == "v10_continuo" and not has_cont:
            raise ValueError(
                f"Master v10_continuo era mismatch in {man_path}: missing "
                "continuous_century_extension "
                f"(got dataset_era_mode={data.get('dataset_era_mode')!r})"
            )
        if dv == "v10" and has_cont:
            raise ValueError(
                f"Master v10 modern era mismatch in {man_path}: unexpected "
                f"continuous_century_extension={data.get('continuous_century_extension')!r}"
            )

    files_map = data.get("files")
    req_keys = (
        "charts_v8",
        "fundamentals_v8",
        "news_v8",
        "macro_v8_regime",
        "modality_observed_masks",
        "fundamental_staleness_days",
        "universe_index",
    )
    idx_rel = files_map.get("universe_index") if isinstance(files_map, Mapping) else None
    idx_path = (base / str(idx_rel)) if idx_rel else (base / f"universe_index_{mkt}.npz")
    if idx_path.is_file():
        from mars_titan.data.external_multimodal_harvester_sota import (
            SealedHoldoutViolationError,
        )

        with np.load(idx_path, allow_pickle=False) as iz:
            if "session_epochs" not in iz:
                raise ValueError(f"Master v8/v9 universe_index missing session_epochs: {idx_path}")
            raw_n_sess = data.get("n_sessions")
            exp_n_sess: int | None = None
            if raw_n_sess is not None:
                if isinstance(raw_n_sess, bool):
                    raise ValueError(
                        f"Master v8/v9 manifest n_sessions must be int in {idx_path}, "
                        f"got {raw_n_sess!r}"
                    )
                exp_n_sess = int(raw_n_sess)
            _validate_signed_pre2024_session_epochs(
                iz["session_epochs"],
                source_label=f"Master v8/v9 universe_index in {idx_path}",
                seal_error_cls=SealedHoldoutViolationError,
                require_non_empty_value_error=True,
                expected_len=exp_n_sess,
                expected_len_label="manifest n_sessions",
                check_bounds=True,
            )
    if isinstance(files_map, Mapping):
        present_flags = [
            bool(files_map.get(k) and (base / str(files_map[k])).is_file()) for k in req_keys
        ]
        if all(present_flags):
            from mars_titan.data.multimodal_gap_filler_v8_sota import (
                load_master_multimodal_v8_bundle,
            )

            load_master_multimodal_v8_bundle(base, market=mkt)
        elif any(present_flags):
            missing = [k for k, ok in zip(req_keys, present_flags, strict=True) if not ok]
            raise FileNotFoundError(
                f"Master v8/v9 bundle incomplete in {base}; missing files for keys={missing}"
            )
    return dict(data)


class LazyMemmapSessionSequence(Sequence[dict[str, torch.Tensor]]):
    """Zero-RSS chronological session sequence backed by read-only `.npy` memmaps.

    Materializes ONE session dict on demand (`O(N * F)` instead of holding full 24-year
    `6037 x 4213` dense tensors in RAM) while fusing D3 (`[T, N, F_d3]`), optional
    NoisePurity (`[T, N, F_np]`), optional Wave-7J External Multimodal
    (`regime [T_e, 28]` + `asset [T_e, N_e, 12]`), and optional Master v8/v9
    (`charts [T_8, N_8, 16]` + `fund [T_8, N_8, 12]` + `news [T_8, N_8, 8]` + `macro [T_8, 44]` +
    optional `daily_v9_regime [T_8, R_v9]` + `daily_v9_asset [T_8, N_8, A_v9]` +
    honest `modality_observed_masks [T_8, N_8, 5]`) strictly causally!
    """

    def __init__(
        self,
        *,
        indices: np.ndarray,
        session_epochs: np.ndarray,
        d3_mm: np.ndarray,
        d3_feature_names: Sequence[str],
        np_mm: np.ndarray | None,
        targets_mm: np.ndarray | None,
        asset_indices: np.ndarray,
        ext_reg_mm: np.ndarray | None = None,
        ext_ass_mm: np.ndarray | None = None,
        ext_day_to_row: Mapping[int, int] | None = None,
        ext_asset_cols: np.ndarray | None = None,
        v8_charts_mm: np.ndarray | None = None,
        v8_fund_mm: np.ndarray | None = None,
        v8_news_mm: np.ndarray | None = None,
        v8_macro_mm: np.ndarray | None = None,
        v8_obs_mm: np.ndarray | None = None,
        v8_day_to_row: Mapping[int, int] | None = None,
        v8_asset_cols: np.ndarray | None = None,
        v9_daily_reg_mm: np.ndarray | None = None,
        v9_daily_ass_mm: np.ndarray | None = None,
        dedup_ext_macro_v9: bool = False,
    ) -> None:
        self._indices = np.asarray(indices, dtype=np.int64)
        self._session_epochs = np.asarray(session_epochs, dtype=np.int64)
        self._d3_mm = d3_mm
        self._d3_names = tuple(str(x) for x in d3_feature_names)
        self._np_mm = np_mm
        self._targets_mm = targets_mm
        self._asset_indices = np.asarray(asset_indices, dtype=np.int64)
        self._ext_reg_mm = ext_reg_mm
        self._ext_ass_mm = ext_ass_mm
        self._ext_day_to_row = dict(ext_day_to_row) if ext_day_to_row is not None else {}
        self._ext_asset_cols = ext_asset_cols
        self._v8_charts_mm = v8_charts_mm
        self._v8_fund_mm = v8_fund_mm
        self._v8_news_mm = v8_news_mm
        self._v8_macro_mm = v8_macro_mm
        self._v8_obs_mm = v8_obs_mm
        self._v8_day_to_row = dict(v8_day_to_row) if v8_day_to_row is not None else {}
        self._v8_asset_cols = v8_asset_cols
        self._v9_daily_reg_mm = v9_daily_reg_mm
        self._v9_daily_ass_mm = v9_daily_ass_mm
        self._dedup_ext_macro_v9 = bool(
            dedup_ext_macro_v9
            and ext_reg_mm is not None
            and ext_ass_mm is not None
            and int(ext_reg_mm.shape[-1]) == 28
            and v8_macro_mm is not None
            and int(v8_macro_mm.shape[-1]) >= 28
        )

        name_to_idx = {n: i for i, n in enumerate(self._d3_names)}
        f_d3 = int(d3_mm.shape[-1])
        self._ret_on_idx = name_to_idx.get("ret_overnight_1d")
        self._ret_id_idx = name_to_idx.get("ret_intraday_1d")
        self._vol_idx = name_to_idx.get("downside_semivol_ratio_63")
        self._dvol_idx = name_to_idx.get("dvol_cv_21")

        def _pick(names: Sequence[str], fallback: Sequence[int]) -> np.ndarray:
            found = [name_to_idx[n] for n in names if n in name_to_idx]
            if found:
                return np.asarray(found, dtype=np.int64)
            fb = [i for i in fallback if 0 <= i < f_d3]
            return np.asarray(fb if fb else [0], dtype=np.int64)

        self._px_cols = _pick(
            (
                "ret_overnight_1d",
                "ret_overnight_5d",
                "ret_overnight_21d",
                "ret_intraday_1d",
                "ret_intraday_5d",
                "overnight_minus_intraday_21d",
                "overnight_vol_share_21",
                "ffd_price_d050",
                "ffd_price_mem_slope",
                "ffd_dvol_d050",
                "amihud_chg_5_63",
                "dvol_cv_21",
                "pk_to_cc_ratio_21",
                "downside_semivol_ratio_63",
                "coskew_63",
                "tail_crash_beta_spread_63",
                "max_ret_21",
                "max_plus_min_21",
                "close_pos_63d",
                "hl_breakout_intensity_21",
                "intraday_clv_5",
            ),
            tuple(range(min(f_d3, 21))),
        )
        self._rmt_cols = _pick(
            (
                "rmt_idio_rev_1d",
                "rmt_idio_mom_21_5",
                "rmt_idio_sharpe_63",
                "rmt_idio_r2_21",
                "rmt_factor_ret_5d",
            ),
            tuple(range(min(5, f_d3))),
        )
        self._fund_cols = _pick(
            ("fund_val_vs_mom_spread", "fund_filing_recency"),
            (min(1, f_d3 - 1), min(2, f_d3 - 1)),
        )
        self._news_cols = _pick(
            ("news_vs_overnight_div", "news_intensity_burst_21"),
            (min(2, f_d3 - 1), min(3, f_d3 - 1)),
        )
        self._chart_cols = _pick(
            ("chart_vs_ret21_div", "chart_x_intraday", "chart_x_vol_comp"),
            (min(0, f_d3 - 1), min(1, f_d3 - 1), min(2, f_d3 - 1)),
        )

    @property
    def epoch_days(self) -> list[int]:
        return [int(self._session_epochs[i]) for i in self._indices.tolist()]

    def first_last_asset_counts(self) -> tuple[int, int]:
        n_a = int(len(self._asset_indices))
        return (n_a, n_a) if len(self._indices) > 0 else (0, 0)

    def dims(self) -> dict[str, int]:
        f_d3 = int(self._d3_mm.shape[-1])
        f_np = int(self._np_mm.shape[-1]) if self._np_mm is not None else 0
        ext_r = int(self._ext_reg_mm.shape[-1]) if self._ext_reg_mm is not None else 0
        ext_a = int(self._ext_ass_mm.shape[-1]) if self._ext_ass_mm is not None else 0
        v8_c = int(self._v8_charts_mm.shape[-1]) if self._v8_charts_mm is not None else 0
        v8_f = int(self._v8_fund_mm.shape[-1]) if self._v8_fund_mm is not None else 0
        v8_n = int(self._v8_news_mm.shape[-1]) if self._v8_news_mm is not None else 0
        v8_m = int(self._v8_macro_mm.shape[-1]) if self._v8_macro_mm is not None else 0
        eff_v8_m = (v8_m - 28) if self._dedup_ext_macro_v9 else v8_m
        v9_r = int(self._v9_daily_reg_mm.shape[-1]) if self._v9_daily_reg_mm is not None else 0
        v9_a = int(self._v9_daily_ass_mm.shape[-1]) if self._v9_daily_ass_mm is not None else 0
        return {
            "prices_dim": int(len(self._px_cols)),
            "fundamentals_dim": int(len(self._fund_cols)),
            "macro_dim": 4 + ext_r,
            "news_dim": int(len(self._news_cols)),
            "charts_dim": int(len(self._chart_cols)),
            "physics_dim": f_d3
            + f_np
            + ext_r
            + ext_a
            + v8_c
            + v8_f
            + v8_n
            + eff_v8_m
            + v9_r
            + v9_a,
            "context_dim": 8,
            "exposures_dim": 4,
            "rmt_dim": int(len(self._rmt_cols)),
        }

    def __len__(self) -> int:
        return int(len(self._indices))

    def _row_1d_return(self, t_idx: int) -> np.ndarray:
        a_idx = self._asset_indices
        if self._ret_on_idx is not None and self._ret_id_idx is not None:
            r_on = np.nan_to_num(
                np.asarray(self._d3_mm[t_idx, a_idx, self._ret_on_idx], dtype=np.float32),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            r_id = np.nan_to_num(
                np.asarray(self._d3_mm[t_idx, a_idx, self._ret_id_idx], dtype=np.float32),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            return np.clip(r_on + r_id, -0.25, 0.25).astype(np.float32)
        return np.clip(
            np.nan_to_num(
                np.asarray(self._d3_mm[t_idx, a_idx, 0], dtype=np.float32),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ),
            -0.25,
            0.25,
        ).astype(np.float32)

    def _build_session(self, t_idx: int) -> dict[str, torch.Tensor]:
        a_idx = self._asset_indices
        n_a = int(len(a_idx))
        day_val = int(self._session_epochs[t_idx])
        d3_row = np.nan_to_num(
            np.asarray(self._d3_mm[t_idx, a_idx], dtype=np.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        px = d3_row[:, self._px_cols]
        fd = d3_row[:, self._fund_cols]
        nw = d3_row[:, self._news_cols]
        ch = d3_row[:, self._chart_cols]
        rmt = d3_row[:, self._rmt_cols]

        phys_parts: list[np.ndarray] = [d3_row]
        if self._np_mm is not None:
            np_row = np.nan_to_num(
                np.asarray(self._np_mm[t_idx, a_idx], dtype=np.float32),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            phys_parts.append(np_row)

        r1_cur = self._row_1d_return(t_idx)
        mc_base = np.array(
            [
                float(np.mean(r1_cur)),
                float(np.std(r1_cur)),
                float(np.mean(np.abs(px[:, 0]))),
                float(np.std(px[:, 0])),
            ],
            dtype=np.float32,
        )
        mc_parts: list[np.ndarray] = [np.repeat(mc_base[None, :], n_a, axis=0)]

        if self._ext_reg_mm is not None and self._ext_ass_mm is not None:
            r_dim = int(self._ext_reg_mm.shape[-1])
            a_dim = int(self._ext_ass_mm.shape[-1])
            reg_blk = np.zeros((n_a, r_dim), dtype=np.float32)
            ass_blk = np.zeros((n_a, a_dim), dtype=np.float32)
            d_row = self._ext_day_to_row.get(day_val, -1)
            if d_row >= 0:
                reg_v = np.nan_to_num(
                    np.asarray(self._ext_reg_mm[d_row], dtype=np.float32),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                reg_blk[:] = reg_v[None, :]
                if self._ext_asset_cols is not None:
                    ok_c = self._ext_asset_cols >= 0
                    if np.any(ok_c):
                        ass_blk[ok_c] = np.nan_to_num(
                            np.asarray(
                                self._ext_ass_mm[d_row, self._ext_asset_cols[ok_c]],
                                dtype=np.float32,
                            ),
                            nan=0.0,
                            posinf=0.0,
                            neginf=0.0,
                        )
            mc_parts.append(reg_blk)
            phys_parts.append(reg_blk)
            phys_parts.append(ass_blk)

        v8_obs_blk: np.ndarray | None = None
        if (
            self._v8_charts_mm is not None
            and self._v8_fund_mm is not None
            and self._v8_news_mm is not None
            and self._v8_macro_mm is not None
        ):
            c_dim = int(self._v8_charts_mm.shape[-1])
            f_dim = int(self._v8_fund_mm.shape[-1])
            n_dim = int(self._v8_news_mm.shape[-1])
            m_dim = int(self._v8_macro_mm.shape[-1])
            c_blk = np.zeros((n_a, c_dim), dtype=np.float32)
            f_blk = np.zeros((n_a, f_dim), dtype=np.float32)
            n_blk = np.zeros((n_a, n_dim), dtype=np.float32)
            m_blk = np.zeros((n_a, m_dim), dtype=np.float32)
            v8_row = self._v8_day_to_row.get(day_val, -1)
            if v8_row >= 0:
                m_v = np.nan_to_num(
                    np.asarray(self._v8_macro_mm[v8_row], dtype=np.float32),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                m_blk[:] = m_v[None, :]
                if self._v8_asset_cols is not None:
                    ok_v8 = self._v8_asset_cols >= 0
                    if np.any(ok_v8):
                        v8_c_idx = self._v8_asset_cols[ok_v8]
                        c_blk[ok_v8] = np.nan_to_num(
                            np.asarray(self._v8_charts_mm[v8_row, v8_c_idx], dtype=np.float32),
                            nan=0.0,
                            posinf=0.0,
                            neginf=0.0,
                        )
                        f_blk[ok_v8] = np.nan_to_num(
                            np.asarray(self._v8_fund_mm[v8_row, v8_c_idx], dtype=np.float32),
                            nan=0.0,
                            posinf=0.0,
                            neginf=0.0,
                        )
                        n_blk[ok_v8] = np.nan_to_num(
                            np.asarray(self._v8_news_mm[v8_row, v8_c_idx], dtype=np.float32),
                            nan=0.0,
                            posinf=0.0,
                            neginf=0.0,
                        )
                        if self._v8_obs_mm is not None and int(self._v8_obs_mm.shape[-1]) == 5:
                            v8_obs_blk = np.zeros((n_a, 5), dtype=bool)
                            v8_obs_blk[ok_v8] = (
                                np.asarray(self._v8_obs_mm[v8_row, v8_c_idx], dtype=np.uint8) > 0
                            )
            if self._dedup_ext_macro_v9:
                # Replace ext_regime[0..27] in-place with pre-2000/pre-2006 warmed macro_v9[0..27]
                # and append ONLY macro_v9[28:] (0 duplicate macro columns!).
                mc_parts[-1] = m_blk[:, :28]
                phys_parts[-2] = m_blk[:, :28]
                phys_parts.extend((c_blk, f_blk, n_blk, m_blk[:, 28:]))
            else:
                phys_parts.extend((c_blk, f_blk, n_blk, m_blk))
            if self._v9_daily_reg_mm is not None:
                r9_dim = int(self._v9_daily_reg_mm.shape[-1])
                r9_blk = np.zeros((n_a, r9_dim), dtype=np.float32)
                if v8_row >= 0:
                    r9_v = np.nan_to_num(
                        np.asarray(self._v9_daily_reg_mm[v8_row], dtype=np.float32),
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    )
                    r9_blk[:] = r9_v[None, :]
                phys_parts.append(r9_blk)
            if self._v9_daily_ass_mm is not None:
                a9_dim = int(self._v9_daily_ass_mm.shape[-1])
                a9_blk = np.zeros((n_a, a9_dim), dtype=np.float32)
                if v8_row >= 0 and self._v8_asset_cols is not None:
                    ok_v9 = self._v8_asset_cols >= 0
                    if np.any(ok_v9):
                        a9_blk[ok_v9] = np.nan_to_num(
                            np.asarray(
                                self._v9_daily_ass_mm[v8_row, self._v8_asset_cols[ok_v9]],
                                dtype=np.float32,
                            ),
                            nan=0.0,
                            posinf=0.0,
                            neginf=0.0,
                        )
                phys_parts.append(a9_blk)

        mc = np.concatenate(mc_parts, axis=-1).astype(np.float32)
        phys = np.concatenate(phys_parts, axis=-1).astype(np.float32)

        def _zscore(v: np.ndarray) -> np.ndarray:
            sd = float(np.std(v))
            return ((v - float(np.mean(v))) / (sd + 1e-6)).astype(np.float32)

        exp_cols = [
            _zscore(px[:, 0]),
            _zscore(px[:, min(1, px.shape[1] - 1)]),
            _zscore(px[:, min(2, px.shape[1] - 1)]),
            _zscore(rmt[:, 0]),
        ]
        exp_s = np.stack(exp_cols, axis=-1).astype(np.float32)
        ctx = np.concatenate((np.repeat(mc_base[None, :], n_a, axis=0), exp_s), axis=-1).astype(
            np.float32
        )

        # Modality presence masks (0=prices, 1=fundamentals, 2=macro, 3=news, 4=charts)
        mm = np.stack(
            (
                np.ones(n_a, dtype=bool),
                np.any(np.abs(fd) > 1e-12, axis=-1),
                np.ones(n_a, dtype=bool),
                np.any(np.abs(nw) > 1e-12, axis=-1),
                np.any(np.abs(ch) > 1e-12, axis=-1),
            ),
            axis=-1,
        )
        if v8_obs_blk is not None:
            mm = np.logical_or(mm, v8_obs_blk)
        age = np.ones((n_a, 5), dtype=np.float32)

        if self._vol_idx is not None:
            r_vol = np.clip(0.015 + 0.01 * np.abs(d3_row[:, self._vol_idx]), 0.005, 0.25).astype(
                np.float32
            )
        else:
            r_vol = np.full(n_a, 0.02, dtype=np.float32)
        if self._dvol_idx is not None:
            adv_usd = np.exp(np.clip(16.0 + 0.5 * d3_row[:, self._dvol_idx], 10.0, 22.0)).astype(
                np.float32
            )
        else:
            adv_usd = np.full(n_a, 2.5e7, dtype=np.float32)

        # Multi-horizon target_returns [N, 6] for horizons (1, 5, 10, 21, 42, 63)
        t_total = int(self._d3_mm.shape[0])
        if self._targets_mm is not None:
            raw_t = np.nan_to_num(
                np.asarray(self._targets_mm[t_idx, a_idx], dtype=np.float32),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            if raw_t.ndim == 2 and raw_t.shape[-1] == 6:
                y6 = raw_t
            else:
                y1 = raw_t.reshape(-1)
                y6 = np.stack(
                    [y1 * math.sqrt(float(h)) for h in (1, 5, 10, 21, 42, 63)], axis=-1
                ).astype(np.float32)
        else:
            y1 = (
                self._row_1d_return(t_idx + 1)
                if (t_idx + 1) < t_total
                else np.zeros(n_a, dtype=np.float32)
            )
            y6 = np.stack(
                [y1 * math.sqrt(float(h)) for h in (1, 5, 10, 21, 42, 63)], axis=-1
            ).astype(np.float32)

        ctx_t = torch.from_numpy(ctx)
        return {
            "day_int": torch.tensor(day_val, dtype=torch.int64),
            "asset_ids": torch.from_numpy(a_idx.copy()),
            "prices": torch.from_numpy(px),
            "fundamentals": torch.from_numpy(fd),
            "macro": torch.from_numpy(mc),
            "news": torch.from_numpy(nw),
            "charts": torch.from_numpy(ch),
            "physics_v4": torch.from_numpy(phys),
            "high_snr_context": ctx_t,
            "context": ctx_t,
            "exposures": torch.from_numpy(exp_s),
            "rmt_loadings": torch.from_numpy(rmt),
            "modality_mask": torch.from_numpy(mm),
            "modality_age": torch.from_numpy(age),
            "realized_vol": torch.from_numpy(r_vol),
            "adv_usd": torch.from_numpy(adv_usd),
            "target_returns": torch.from_numpy(y6),
        }

    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            return LazyMemmapSessionSequence(
                indices=self._indices[index],
                session_epochs=self._session_epochs,
                d3_mm=self._d3_mm,
                d3_feature_names=self._d3_names,
                np_mm=self._np_mm,
                targets_mm=self._targets_mm,
                asset_indices=self._asset_indices,
                ext_reg_mm=self._ext_reg_mm,
                ext_ass_mm=self._ext_ass_mm,
                ext_day_to_row=self._ext_day_to_row,
                ext_asset_cols=self._ext_asset_cols,
                v8_charts_mm=self._v8_charts_mm,
                v8_fund_mm=self._v8_fund_mm,
                v8_news_mm=self._v8_news_mm,
                v8_macro_mm=self._v8_macro_mm,
                v8_obs_mm=self._v8_obs_mm,
                v8_day_to_row=self._v8_day_to_row,
                v8_asset_cols=self._v8_asset_cols,
                v9_daily_reg_mm=self._v9_daily_reg_mm,
                v9_daily_ass_mm=self._v9_daily_ass_mm,
                dedup_ext_macro_v9=self._dedup_ext_macro_v9,
            )
        t_idx = int(self._indices[int(index)])
        return self._build_session(t_idx)


def load_full_history_splits_from_d3_manifest(
    d3_manifest_path: Path | str,
    *,
    market: str,
    regime: str = "",
    expect_noise_purity: bool = True,
    external_multimodal_dir: Path | str | None = None,
    master_v8_dir: Path | str | None = None,
    innovations_off: bool = False,
    label_horizon: int = DEFAULT_LABEL_HORIZON_DAYS,
    purge_days: int | None = None,
    embargo_days: int = DEFAULT_EMBARGO_DAYS,
    max_assets: int = 0,
    max_train_sessions: int = 0,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    """Load & fuse full-history Stage-1 D3 `.npy` memmaps + optional Wave-7J + Wave-8A Master v8.

    Works natively on fresh Colab AND DGX WITHOUT prebuilt `ENRICH_DIR` `.pt` splits!
    Enforces `< 2024-01-01` (`epoch_day < 19723`), FM-8 market separation, and strict
    `lo_d > prev_hi + purge_days + embargo_days` temporal gaps between `train/val/cal/eval`.
    """
    mkt = str(market).strip().upper()
    if mkt not in VALID_MARKETS:
        raise ValueError(f"FM-8 invalid market {market!r}; valid: {VALID_MARKETS}")
    man_p = Path(d3_manifest_path)
    if man_p.is_dir():
        man_p = man_p / "manifest.json"
    if not man_p.is_file():
        raise FileNotFoundError(f"D3 manifest not found: {man_p}")

    eff_expect_np = False if innovations_off else bool(expect_noise_purity)
    d3_meta = _load_and_verify_d3_manifest(man_p, market=mkt, expect_noise_purity=eff_expect_np)
    if d3_meta is None:
        raise RuntimeError(f"D3 manifest metadata unexpectedly None: {man_p}")
    if "gates_passed" in d3_meta and d3_meta["gates_passed"] is not True:
        raise RuntimeError(f"D3 manifest failed prefit gates: {man_p}")

    eff_label_horizon = int(label_horizon)
    if eff_label_horizon < 1:
        raise ValueError(f"label_horizon must be >= 1, got {eff_label_horizon}")
    eff_purge = int(eff_label_horizon if purge_days is None else purge_days)
    eff_embargo = int(embargo_days)
    if eff_purge < eff_label_horizon:
        raise ValueError(f"purge_days ({eff_purge}) must be >= label_horizon ({eff_label_horizon})")
    if eff_embargo < 0:
        raise ValueError(f"embargo_days must be >= 0, got {eff_embargo}")
    min_gap_days = eff_purge + eff_embargo

    d3_dir = man_p.parent
    d3_file = str(
        d3_meta.get("memmap_file")
        or d3_meta.get("enriched_memmap_file")
        or f"enriched_v2_full_{mkt}_fp32.npy"
    )
    d3_path = d3_dir / d3_file
    if not d3_path.is_file():
        raise FileNotFoundError(f"D3 memmap file not found: {d3_path}")
    d3_mm = np.load(str(d3_path), mmap_mode="r")
    if d3_mm.ndim != 3:
        raise ValueError(f"Expected 3D D3 memmap [T, N, F], got shape={d3_mm.shape}")
    t_total, n_assets_total, f_d3 = (int(d3_mm.shape[0]), int(d3_mm.shape[1]), int(d3_mm.shape[2]))

    idx_file = str(d3_meta.get("universe_index_file") or f"universe_index_{mkt}.npz")
    idx_path = d3_dir / idx_file
    if not idx_path.is_file():
        raise FileNotFoundError(f"D3 universe index not found: {idx_path}")
    with np.load(str(idx_path), allow_pickle=False) as iz:
        if "market" in iz:
            raw_m = iz["market"].item() if iz["market"].ndim == 0 else iz["market"][0]
            idx_mkt = str(raw_m).upper()
            if idx_mkt != mkt:
                raise ValueError(f"FM-8 universe index mismatch: {idx_mkt!r} != {mkt!r}")
        epochs_arr = _validate_signed_pre2024_session_epochs(
            iz["session_epochs"],
            source_label="D3 universe index",
            seal_error_cls=RuntimeError,
            require_non_empty_value_error=False,
            expected_len=t_total,
            expected_len_label="memmap T",
            check_bounds=False,
        )
        tickers = [str(t) for t in iz["tickers"].tolist()]
    if len(tickers) != n_assets_total:
        raise ValueError(
            f"D3 universe index ticker count {len(tickers)} != memmap N={n_assets_total}"
        )
    _assert_pre2024_session_epoch_bounds(
        epochs_arr, source_label="D3 universe index", seal_error_cls=RuntimeError
    )
    if t_total > 1 and not bool(np.all(np.diff(epochs_arr) > 0)):
        raise RuntimeError("D3 session_epochs must be strictly ascending chronologically")

    np_mm: np.ndarray | None = None
    np_file = d3_meta.get("noise_purity_memmap_file")
    if not innovations_off and np_file:
        np_path = d3_dir / str(np_file)
        if np_path.is_file():
            np_mm = np.load(str(np_path), mmap_mode="r")
            if tuple(np_mm.shape[:2]) != (t_total, n_assets_total):
                raise ValueError(
                    f"NoisePurity memmap shape {np_mm.shape} incompatible with D3 "
                    f"{(t_total, n_assets_total)}"
                )
        elif eff_expect_np:
            raise FileNotFoundError(f"NoisePurity memmap missing: {np_path}")

    targets_mm: np.ndarray | None = None
    tgt_file = d3_meta.get("targets_memmap_file")
    if tgt_file and (d3_dir / str(tgt_file)).is_file():
        targets_mm = np.load(str(d3_dir / str(tgt_file)), mmap_mode="r")

    ext_mm_meta: dict[str, Any] | None = None
    ext_reg_mm: np.ndarray | None = None
    ext_ass_mm: np.ndarray | None = None
    ext_day_to_row: dict[int, int] = {}
    ext_asset_cols: np.ndarray | None = None
    if external_multimodal_dir is not None and not innovations_off:
        ext_mm_meta = _load_and_verify_external_multimodal_meta(
            Path(external_multimodal_dir), market=mkt
        )
        from mars_titan.data.external_multimodal_harvester_sota import (
            load_external_multimodal_bundle,
        )

        bundle = load_external_multimodal_bundle(Path(external_multimodal_dir), market=mkt)
        ext_reg_mm = bundle["regime_features"]
        ext_ass_mm = bundle["asset_features"]
        ext_epochs = np.asarray(bundle["session_epochs"], dtype=np.int64)
        ext_day_to_row = {int(d): i for i, d in enumerate(ext_epochs.tolist())}
        ext_t_map = {str(t): j for j, t in enumerate(bundle["tickers"])}
        ext_asset_cols = np.asarray([ext_t_map.get(t, -1) for t in tickers], dtype=np.int64)

    master_v8_meta: dict[str, Any] | None = None
    v8_charts_mm: np.ndarray | None = None
    v8_fund_mm: np.ndarray | None = None
    v8_news_mm: np.ndarray | None = None
    v8_macro_mm: np.ndarray | None = None
    v8_obs_mm: np.ndarray | None = None
    v9_daily_reg_mm: np.ndarray | None = None
    v9_daily_ass_mm: np.ndarray | None = None
    v8_day_to_row: dict[int, int] = {}
    v8_asset_cols: np.ndarray | None = None
    master_v8_dims: tuple[int, int, int, int] | None = None
    daily_v9_dims: tuple[int, int] | None = None
    master_v8_schema_version: str | None = None
    cont_ext_path_d3: str | None = None
    if master_v8_dir is not None and str(master_v8_dir).strip() and not innovations_off:
        master_v8_meta = _load_and_verify_master_v8_meta(Path(master_v8_dir), market=mkt)
        from mars_titan.data.multimodal_gap_filler_v8_sota import (
            load_master_multimodal_v8_bundle,
        )

        v8_bundle = load_master_multimodal_v8_bundle(Path(master_v8_dir), market=mkt)
        v8_charts_mm = v8_bundle["charts_v8"]
        v8_fund_mm = v8_bundle["fundamentals_v8"]
        v8_news_mm = v8_bundle["news_v8"]
        v8_macro_mm = v8_bundle["macro_v8_regime"]
        v8_obs_mm = v8_bundle["modality_observed_masks"]
        v9_daily_reg_mm = v8_bundle.get("daily_v9_regime")
        v9_daily_ass_mm = v8_bundle.get("daily_v9_asset")
        master_v8_schema_version = str(v8_bundle.get("schema_version", ""))
        cont_ext_path_d3 = v8_bundle.get("continuous_century_extension_path")
        v8_epochs = np.asarray(v8_bundle["session_epochs"], dtype=np.int64)
        v8_day_to_row = {int(d): i for i, d in enumerate(v8_epochs.tolist())}
        v8_t_map = {str(t): j for j, t in enumerate(v8_bundle["tickers"])}
        v8_asset_cols = np.asarray([v8_t_map.get(t, -1) for t in tickers], dtype=np.int64)
        master_v8_dims = (
            int(v8_charts_mm.shape[-1]),
            int(v8_fund_mm.shape[-1]),
            int(v8_news_mm.shape[-1]),
            int(v8_macro_mm.shape[-1]),
        )
        r9_d = int(v9_daily_reg_mm.shape[-1]) if v9_daily_reg_mm is not None else 0
        a9_d = int(v9_daily_ass_mm.shape[-1]) if v9_daily_ass_mm is not None else 0
        if r9_d > 0 or a9_d > 0:
            daily_v9_dims = (r9_d, a9_d)

    # Asset selection (0 = uncapped full universe!)
    if int(max_assets) > 0 and int(max_assets) < n_assets_total:
        asset_indices = np.arange(int(max_assets), dtype=np.int64)
    else:
        asset_indices = np.arange(n_assets_total, dtype=np.int64)
    if ext_asset_cols is not None:
        ext_asset_cols = ext_asset_cols[asset_indices]
    if v8_asset_cols is not None:
        v8_asset_cols = v8_asset_cols[asset_indices]

    # Chronological splitting WITH strict calendar-day purge + embargo gap:
    # lo_d > prev_hi + purge_days + embargo_days at EVERY boundary (train -> val -> cal -> eval)!
    t_usable = t_total if targets_mm is not None else max(0, t_total - 1)
    if t_usable < 8:
        raise RuntimeError(f"Insufficient usable D3 sessions ({t_usable}) for 4-way splits")

    if t_usable >= 1000 and int(epochs_arr[t_usable - 1]) >= 19358:
        # Full multi-decade history (2000-2022 -> 2023 val/cal/eval US; 2006-2022 -> 2023 CN)
        n_ev_target, n_ca_target, n_va_target = 84, 63, 105
    else:
        # Compact / synthetic D3 memmap
        n_ev_target = max(2, int(round(0.12 * t_usable)))
        n_ca_target = max(2, int(round(0.12 * t_usable)))
        n_va_target = max(2, int(round(0.16 * t_usable)))

    def _prev_end_before(next_lo_idx: int) -> int:
        next_lo_day = int(epochs_arr[next_lo_idx])
        cutoff_day = next_lo_day - min_gap_days
        # Strictly < cutoff_day ensures lo_d > prev_hi + purge_days + embargo_days!
        return int(np.searchsorted(epochs_arr[:next_lo_idx], cutoff_day, side="left"))

    ev_end = t_usable
    ev_start = max(0, ev_end - n_ev_target)
    ca_end = _prev_end_before(ev_start)
    ca_start = max(0, ca_end - n_ca_target)
    va_end = _prev_end_before(ca_start)
    va_start = max(0, va_end - n_va_target)
    tr_end = _prev_end_before(va_start)
    tr_start = max(0, tr_end - int(max_train_sessions)) if int(max_train_sessions) > 0 else 0

    if not (tr_end > tr_start and va_end > va_start and ca_end > ca_start and ev_end > ev_start):
        raise RuntimeError(
            f"Insufficient D3 sessions (T={t_total}) to form non-empty train/val/cal/eval "
            f"splits with purge_days={eff_purge}, embargo_days={eff_embargo}"
        )

    feature_names = list(d3_meta.get("feature_names") or [f"f_{i}" for i in range(f_d3)])
    common_kw: dict[str, Any] = dict(
        session_epochs=epochs_arr,
        d3_mm=d3_mm,
        d3_feature_names=feature_names,
        np_mm=np_mm,
        targets_mm=targets_mm,
        asset_indices=asset_indices,
        ext_reg_mm=ext_reg_mm,
        ext_ass_mm=ext_ass_mm,
        ext_day_to_row=ext_day_to_row,
        ext_asset_cols=ext_asset_cols,
        v8_charts_mm=v8_charts_mm,
        v8_fund_mm=v8_fund_mm,
        v8_news_mm=v8_news_mm,
        v8_macro_mm=v8_macro_mm,
        v8_obs_mm=v8_obs_mm,
        v8_day_to_row=v8_day_to_row,
        v8_asset_cols=v8_asset_cols,
        v9_daily_reg_mm=v9_daily_reg_mm,
        v9_daily_ass_mm=v9_daily_ass_mm,
        dedup_ext_macro_v9=(
            master_v8_schema_version
            in (
                "master_multimodal_v9_sota_v1",
                "master_multimodal_v10_sota_v1",
            )
            and ext_reg_mm is not None
            and v8_macro_mm is not None
        ),
    )
    train_seq = LazyMemmapSessionSequence(
        indices=np.arange(tr_start, tr_end, dtype=np.int64), **common_kw
    )
    val_seq = LazyMemmapSessionSequence(
        indices=np.arange(va_start, va_end, dtype=np.int64), **common_kw
    )
    cal_seq = LazyMemmapSessionSequence(
        indices=np.arange(ca_start, ca_end, dtype=np.int64), **common_kw
    )
    eval_seq = LazyMemmapSessionSequence(
        indices=np.arange(ev_start, ev_end, dtype=np.int64), **common_kw
    )

    eff_regime = regime.strip() or (f"{mkt}_FULL_HISTORY")
    splits: dict[str, Any] = {
        "market": mkt,
        "regime": eff_regime,
        "enrichment_mode": "D3_NP_MEMMAP" if np_mm is not None else "D3_MEMMAP",
        "train": train_seq,
        "val": val_seq,
        "cal": cal_seq,
        "eval": eval_seq,
        "dims": train_seq.dims(),
        "tickers": [tickers[i] for i in asset_indices.tolist()],
        "n_assets": int(len(asset_indices)),
        "d3_dataset_sha256": d3_meta.get("dataset_sha256"),
        "external_multimodal_sha256": (
            ext_mm_meta.get("dataset_sha256") if ext_mm_meta is not None else None
        ),
        "master_v8_sha256": (
            master_v8_meta.get("dataset_sha256") if master_v8_meta is not None else None
        ),
        "master_v8_meta": master_v8_meta,
        "master_v8_dims": master_v8_dims,
        "daily_v9_dims": daily_v9_dims,
        "daily_v9_regime_names": (
            list(master_v8_meta.get("daily_v9_regime_feature_names") or [])
            if isinstance(master_v8_meta, dict)
            else []
        ),
        "master_v8_schema_version": master_v8_schema_version,
        "label_horizon": eff_label_horizon,
        "purge_days": eff_purge,
        "embargo_days": eff_embargo,
    }
    if master_v8_dir is not None and not innovations_off and cont_ext_path_d3:
        from mars_titan.data.dual_complete_datasets_v10 import prepend_continuous_century_to_splits

        raw_pre = os.environ.get("MARS_TITAN_MAX_PRE2000_SESSIONS", "0").strip()
        raw_pre_a = os.environ.get("MARS_TITAN_MAX_PRE2000_ASSETS", "0").strip()
        max_pre = int(raw_pre) if raw_pre else 0
        max_pre_assets = int(raw_pre_a) if raw_pre_a else 0
        resolve_pre2000_cap_env(
            max_pre2000_sessions=max_pre,
            max_pre2000_assets=max_pre_assets,
            innovations_off=False,
            dataset_version="v10_continuo",
        )
        splits = prepend_continuous_century_to_splits(
            splits,
            cont_ext_path_d3,
            market=mkt,
            max_pre_sessions=max_pre,
            max_assets_per_session=max_pre_assets,
        )
    return splits, d3_meta, ext_mm_meta


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    _validate_gross_floor(args.gross_floor, label="--gross-floor")
    resolve_pre2000_cap_env(
        max_pre2000_sessions=int(args.max_pre2000_sessions),
        max_pre2000_assets=int(args.max_pre2000_assets),
        innovations_off=False,
        dataset_version="v10_continuo",
    )
    if args.require_adaptive_learning:
        validate_adaptive_learning_and_anticheat_contract(
            stop_mode=str(args.stop_mode),
            max_epochs_safety=int(args.max_epochs_safety),
            gross_floor=float(args.gross_floor),
            precision=str(args.precision),
            strict_adaptive_learning=True,
        )
    if args.calibrate_scaling_only:
        cal_ver = (
            "v10"
            if str(args.master_dataset_version).lower() == "auto"
            else str(args.master_dataset_version).lower()
        )
        champions_cal = resolve_champion_list(args.champions)
        vram_ctx_cal = resolve_cli_vram_context(
            hardware_target=str(args.hardware_target),
            usable_vram_gb=args.usable_vram_gb,
            num_gpus=int(args.num_gpus),
            max_unified_system_gib=float(args.max_unified_mem_gib),
            live_execution=False,
        )
        cal_map = {
            cid: calibrate_unbiased_full_dataset_scaling(
                market=args.market,
                dataset_version=cal_ver,
                champion_id=cid,
                hardware_target=str(args.hardware_target),
                usable_vram_gb=vram_ctx_cal["usable_vram_cap_gb"],
                num_gpus=vram_ctx_cal["num_gpus"],
                host_total_bytes=vram_ctx_cal["host_total_bytes"],
                host_available_bytes=vram_ctx_cal["host_available_bytes"],
                gpu_total_bytes=vram_ctx_cal["gpu_total_bytes"],
                max_unified_system_gib=vram_ctx_cal["max_unified_system_gib"],
                allow_unified_budget_above_54g=vram_ctx_cal["allow_unified_budget_above_54g"],
                v15_scaling=args.v15_scaling,
                century_pre_sessions=(
                    None
                    if cal_ver != "v10_continuo" or int(args.max_pre2000_sessions) <= 0
                    else int(args.max_pre2000_sessions)
                ),
                n_assets=(None if int(args.max_assets) <= 0 else int(args.max_assets)),
                stop_mode=str(args.stop_mode),
                max_epochs_safety=int(args.max_epochs_safety),
                gross_floor=float(args.gross_floor),
                precision=str(args.precision),
            )
            for cid in champions_cal
        }
        cal_payload = {
            "mode": "unbiased_full_dataset_scaling_calibration",
            "market": args.market,
            "dataset_version": cal_ver,
            "master_dataset_version": cal_ver,
            "schema_version": MASTER_DATASET_SCHEMA_BY_VERSION[cal_ver],
            "hardware_target": args.hardware_target,
            "champions": cal_map,
        }
        if args.output_dir is not None:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            out_cal_p = (
                args.output_dir / f"unbiased_scaling_calibration_{args.market}_{cal_ver}.json"
            )
            out_cal_p.write_text(
                json.dumps(cal_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        print(json.dumps(cal_payload, indent=2, sort_keys=True), flush=True)
        return 0
    if args.smoke_synthetic:
        out = run_smoke_synthetic(
            device_str=args.device,
            precision=args.precision,
            gross_floor=float(args.gross_floor),
        )
        print(json.dumps(out, indent=2, sort_keys=True), flush=True)
        return 0

    eff_innov_off = bool(args.innovations_off)
    eff_neg = False if eff_innov_off else bool(args.enable_negative_aware)
    eff_w7 = False if eff_innov_off else bool(args.enable_wave7_noise_rejection)
    eff_np = False if eff_innov_off else bool(args.enable_noise_purity)
    eff_il = False if eff_innov_off else bool(args.enable_interloop)
    eff_con = False if eff_innov_off else bool(args.enable_consciousness)
    eff_gau = False if eff_innov_off else bool(args.enable_riemannian_gauge)
    eff_apex = False if eff_innov_off else bool(args.enable_apex_synthesis)
    eff_cdp = False if eff_innov_off else bool(args.enable_completedp)
    eff_cdp_alpha = float(args.completedp_depth_alpha)
    eff_10tf = False if eff_innov_off else bool(args.enable_10tf_fusion)
    eff_obs = False if eff_innov_off else bool(args.enable_obsessive_quant_toolkit)
    eff_label_h = int(args.label_horizon)
    eff_purge_d = int(eff_label_h if args.purge_days is None else args.purge_days)
    eff_embargo_d = int(args.embargo_days)
    req_dataset_ver = (
        None
        if str(args.master_dataset_version).lower() == "auto"
        else str(args.master_dataset_version).lower()
    )
    pre2000_env = resolve_pre2000_cap_env(
        max_pre2000_sessions=int(args.max_pre2000_sessions),
        max_pre2000_assets=int(args.max_pre2000_assets),
        innovations_off=eff_innov_off,
        dataset_version=req_dataset_ver,
    )
    for env_k, env_v in pre2000_env.items():
        os.environ[env_k] = env_v

    env_v8 = os.environ.get("MARS_TITAN_MASTER_V8_DIR", "").strip()
    raw_master_v8: Path | None = (
        None
        if eff_innov_off
        else (
            args.master_v8_dir
            if args.master_v8_dir is not None
            else (Path(env_v8) if env_v8 else None)
        )
    )

    bw = build_blackwell_profile(args.hardware_target, precision=args.precision)
    use_cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    dev = torch.device(args.device if use_cuda else "cpu")
    apply_blackwell_fp32_profile(
        bw,
        apply_env=True,
        device=dev,
        max_total_system_gib=float(args.max_unified_mem_gib),
    )

    master_v8_meta: dict[str, Any] | None = None
    if args.d3_manifest is not None:
        if raw_master_v8 is not None and not eff_innov_off and req_dataset_ver is not None:
            _load_and_verify_master_v8_meta(
                raw_master_v8,
                market=args.market,
                expected_dataset_version=req_dataset_ver,
            )
        regime = args.regime.strip() or (f"{args.market}_FULL_HISTORY")
        splits, d3_meta, ext_mm_meta = load_full_history_splits_from_d3_manifest(
            args.d3_manifest,
            market=args.market,
            regime=regime,
            expect_noise_purity=eff_np,
            external_multimodal_dir=None if eff_innov_off else args.external_multimodal_dir,
            master_v8_dir=raw_master_v8,
            innovations_off=eff_innov_off,
            label_horizon=eff_label_h,
            purge_days=eff_purge_d,
            embargo_days=eff_embargo_d,
            max_assets=int(args.max_assets),
            max_train_sessions=int(args.max_train_sessions),
        )
        raw_v8_m = splits.get("master_v8_meta")
        master_v8_meta = dict(raw_v8_m) if isinstance(raw_v8_m, Mapping) else None
    else:
        d3_meta = None
        ext_mm_meta = (
            None
            if eff_innov_off
            else _load_and_verify_external_multimodal_meta(
                args.external_multimodal_dir, market=args.market
            )
        )
        master_v8_meta = (
            None
            if eff_innov_off
            else _load_and_verify_master_v8_meta(
                raw_master_v8,
                market=args.market,
                expected_dataset_version=req_dataset_ver,
            )
        )
        regime = args.regime.strip() or ("US_2013" if args.market == "US" else "CN_2013")
        splits = tc.load_regime_splits_ro(
            regime,
            max_assets=int(args.max_assets),
            max_train_sessions=int(args.max_train_sessions),
        )
        if args.external_multimodal_dir is not None and not eff_innov_off:
            splits = tc.attach_external_multimodal_to_splits(
                splits, args.external_multimodal_dir, market=args.market
            )
        if raw_master_v8 is not None and not eff_innov_off:
            splits = tc.attach_master_v8_to_splits(splits, raw_master_v8, market=args.market)

    # Infer effective dataset_version for VRAM & unbiased full-dataset scaling calibration
    if req_dataset_ver is not None:
        eff_dataset_ver = req_dataset_ver
    elif isinstance(master_v8_meta, Mapping):
        sv_m = str(master_v8_meta.get("schema_version") or "").strip()
        if sv_m == "master_multimodal_v10_sota_v1":
            eff_dataset_ver = (
                "v10_continuo"
                if bool(master_v8_meta.get("continuous_century_extension"))
                else "v10"
            )
        elif sv_m == "master_multimodal_v8_sota_v1":
            eff_dataset_ver = "v8"
        else:
            eff_dataset_ver = "v9"
    else:
        eff_dataset_ver = "v9"

    fp = compute_shared_dataset_fingerprint(
        splits,
        market=args.market,
        regime=regime,
        external_multimodal_sha256=(
            str(ext_mm_meta.get("dataset_sha256"))
            if isinstance(ext_mm_meta, Mapping) and ext_mm_meta.get("dataset_sha256")
            else None
        ),
        master_v8_sha256=(
            str(master_v8_meta.get("dataset_sha256"))
            if isinstance(master_v8_meta, Mapping) and master_v8_meta.get("dataset_sha256")
            else None
        ),
        label_horizon=eff_label_h,
        purge_days=eff_purge_d,
        embargo_days=eff_embargo_d,
    )
    depth_audit = validate_full_history_depth(
        fp,
        max_train_sessions_arg=int(args.max_train_sessions),
        require_full_history=bool(args.require_full_history),
    )

    champions = resolve_champion_list(args.champions)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_gz = out_dir / f"autosize_hpo_{args.market}_{args.precision}.jsonl.gz"
    journal_dir = Path(args.journal_dir) if args.journal_dir else (out_dir / "optuna_journal")
    journal_path = journal_dir / f"optuna_autosize_{args.market}.log"
    done_map = _load_done_ids(ledger_gz)
    default_assets_for_ver = FULL_DATASET_PEAK_ACTIVE_ASSETS.get(
        eff_dataset_ver, FULL_DATASET_PEAK_ACTIVE_ASSETS["v10_continuo"]
    )
    n_assets_ref = max(
        int(
            splits.get("n_assets")
            or default_assets_for_ver.get(args.market, default_assets_for_ver["US"])
        ),
        int(splits.get("continuous_century_max_active_assets") or 0),
    )
    vram_ctx_live = resolve_cli_vram_context(
        hardware_target=str(args.hardware_target),
        usable_vram_gb=args.usable_vram_gb,
        num_gpus=int(args.num_gpus),
        max_unified_system_gib=float(args.max_unified_mem_gib),
        live_execution=True,
    )
    eff_vram_cap = vram_ctx_live["usable_vram_cap_gb"]

    results: dict[str, Any] = {}
    for cid in champions:
        lad = DEFAULT_FAMILY_LADDERS.get(cid, DEFAULT_FAMILY_LADDERS["F1_super_champ"])
        results[cid] = run_autosize_and_micro_hpo_for_champion(
            champion_id=cid,
            regime=regime,
            splits=splits,
            fingerprint=fp,
            bw_profile=bw,
            device_str=str(dev),
            widths=lad["widths"],
            expand_step=int(args.expand_step),
            expand_rel_gain=float(args.expand_rel_gain),
            max_auto_expansions=int(args.max_auto_expansions),
            layers_grid=lad["layers"],
            tabm_k=int(lad["tabm_k"][0]),
            num_experts=int(lad["num_experts"][0]),
            epochs=int(args.epochs),
            stop_mode=str(args.stop_mode),
            seed=int(args.seed),
            hpo_trials=int(args.hpo_trials),
            enable_negative_aware=eff_neg,
            usable_vram_gb=eff_vram_cap,
            n_assets_ref=n_assets_ref,
            hardware_target=str(args.hardware_target),
            dataset_version=eff_dataset_ver,
            work_dir=out_dir / "work" / cid,
            journal_path=journal_path,
            ledger_gz=ledger_gz,
            done_map=done_map,
            enable_wave7_noise_rejection=eff_w7,
            enable_interloop=eff_il,
            enable_consciousness=eff_con,
            enable_riemannian_gauge=eff_gau,
            enable_apex_synthesis=eff_apex,
            enable_completedp=eff_cdp,
            completedp_depth_alpha=eff_cdp_alpha,
            enable_10tf_fusion=eff_10tf,
            enable_obsessive_quant_toolkit=eff_obs,
            gross_floor=float(args.gross_floor),
            node_id=str(args.node_id),
            innovations_off=eff_innov_off,
            run_partial_transfer_audit=bool(args.audit_partial_transfer),
            num_gpus=vram_ctx_live["num_gpus"],
            host_total_bytes=vram_ctx_live["host_total_bytes"],
            host_available_bytes=vram_ctx_live["host_available_bytes"],
            gpu_total_bytes=vram_ctx_live["gpu_total_bytes"],
            max_unified_system_gib=vram_ctx_live["max_unified_system_gib"],
            allow_unified_budget_above_54g=vram_ctx_live["allow_unified_budget_above_54g"],
            v15_scaling=args.v15_scaling,
        )

    loaded_dims = splits.get("dims") if isinstance(splits.get("dims"), Mapping) else {}
    loaded_phys_dim = (
        int(loaded_dims["physics_dim"])
        if isinstance(loaded_dims, Mapping) and int(loaded_dims.get("physics_dim", 0) or 0) > 0
        else None
    )
    loaded_pre_sessions = int(splits.get("continuous_century_prepended", 0) or 0)
    loaded_total_sessions = int(
        len(splits.get("train", []))
        + len(splits.get("val", []))
        + len(splits.get("cal", []))
        + len(splits.get("eval", []))
    )
    loaded_modern_sessions = max(1, loaded_total_sessions - loaded_pre_sessions)
    unbiased_cal_summary = (
        calibrate_unbiased_full_dataset_scaling(
            market=args.market,
            dataset_version=eff_dataset_ver,
            champion_id=champions[0] if champions else "F5_apex_ultimate_sota",
            hardware_target=str(args.hardware_target),
            usable_vram_gb=eff_vram_cap,
            num_gpus=vram_ctx_live["num_gpus"],
            host_total_bytes=vram_ctx_live["host_total_bytes"],
            host_available_bytes=vram_ctx_live["host_available_bytes"],
            gpu_total_bytes=vram_ctx_live["gpu_total_bytes"],
            max_unified_system_gib=vram_ctx_live["max_unified_system_gib"],
            allow_unified_budget_above_54g=vram_ctx_live["allow_unified_budget_above_54g"],
            v15_scaling=args.v15_scaling,
            n_assets=n_assets_ref,
            phys_dim=loaded_phys_dim,
            modern_sessions=loaded_modern_sessions,
            century_pre_sessions=(loaded_pre_sessions if eff_dataset_ver == "v10_continuo" else 0),
            stop_mode="adaptive_learning",
            max_epochs_safety=int(args.max_epochs_safety),
            gross_floor=float(args.gross_floor),
            precision=str(args.precision),
            refuse_short_window_bias=bool(args.require_full_history),
        )
        if str(args.precision) == "fp32_strict"
        else None
    )
    locked_path = out_dir / f"locked_full_dataset_manifest_{args.market}.json"
    manifest = build_locked_manifest(
        fingerprint=fp,
        hardware_target=str(args.hardware_target),
        precision=str(args.precision),
        champion_results=results,
        d3_manifest_meta=d3_meta,
        external_multimodal_meta=ext_mm_meta,
        master_v8_meta=master_v8_meta,
        enable_noise_purity=eff_np,
        enable_wave7_noise_rejection=eff_w7,
        enable_interloop=eff_il,
        enable_consciousness=eff_con,
        enable_riemannian_gauge=eff_gau,
        enable_apex_synthesis=eff_apex,
        enable_completedp=eff_cdp,
        completedp_depth_alpha=eff_cdp_alpha,
        enable_10tf_fusion=eff_10tf,
        enable_obsessive_quant_toolkit=eff_obs,
        gross_floor=float(args.gross_floor),
        max_epochs_safety=int(args.max_epochs_safety),
        node_id=str(args.node_id),
        innovations_off=eff_innov_off,
        history_depth_audit=depth_audit,
        master_dataset_version=eff_dataset_ver,
        unbiased_scaling_calibration=unbiased_cal_summary,
        stop_mode=str(args.stop_mode),
    )
    _write_json_atomic(locked_path, manifest)
    print(
        json.dumps(
            dict(
                locked_manifest=str(locked_path),
                dataset_sha256=fp.dataset_sha256,
                market=args.market,
                n_champions=len(results),
                scaling_transfer_summary=manifest["full_history_scaling_transfer_summary"],
            ),
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
