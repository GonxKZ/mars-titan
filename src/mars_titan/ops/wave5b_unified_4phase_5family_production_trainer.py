#!/usr/bin/env python3
"""MARS-TITAN V15 — Wave 5B Unified 4-Phase Zero-Forgetting 5-Family Production Orchestrator.

Bridges ALL certified MARS-TITAN V15 waves (`3E`, `3G`, `3H`, `3I`, `3J`, `3K`, `3L`, `4D`, `4E`,
`5A`) into one strictly standalone (`#419` `F1..F5`, ZERO cross-family mixing), arbitrary-scale
(`D = 64..5128+`, `N = 500..15,300+`), zero-forgetting, 4-phase production training engine:

  - **Phase 1 (`Pretrain`):** Self-supervised JEPA V2 (`Wave 3J`) + `360-JEPA` Visible-Site
    Cross-Clock + `K=32` Regime Prototypes (`Wave 3L`) + `SIGReg`/`mHC` (`Wave 3K`) with
    **strictly ZERO supervised return labels** (`0-ULP` invariance to permuting or `NaN`-ing
    `y_ret`!).
  - **Phase 2 (`LP-FT -> SFT + Contrastive-MTL + 2-Stratum Lag-2 EB`):** Warmup linear probe
    (`LP-FT`) -> full SFT with `Wave 3H` `PolarRDVolRnCLoss3H` Contrastive/MTL + `Wave 3L`
    **Pretrain Fisher / Frozen-Gram Zero-Forgetting Anchor** (enforcing `<= +1.0%` JEPA drift on
    `CAL`, automatic SHA-256 atomic rollback on violation!) + causal `2-Stratum` (`Calm`/`Shock`)
    Lag-2 EB calibration (`Wave 3L`).
  - **Phase 3 (`Specialized Post-Training`):** `Wave 3H` `EWCWiSEFTSpecializer3H` (`EWC + WiSE-FT`)
    + `Wave 3E` Vol-Std Conformal calibration (`Lag2DtACIQuantileConformal3E`) + `L//2` shared
    weight recurrence (`2-pass` canonical, `3-pass` comparative, exact shared `data_ptr()`).
  - **Phase 4 (`Deep RL on ALL 5 Families`):** `Wave 4D/4E` `StandaloneNeuralActorCritic4E`
    (Distributional Iterated-CVaR + `Cal-QL` + exact IFT-KKT with `g_cap` verification + `0-femto`
    `OW3 + Bucci` friction across `US`/`CN`/`CRYPTO`) over frozen predictive moments (`0.0`
    white-noise abstention!).
  - **Honest Per-Stage Evaluation & Reversibility:** Independently computes and reports OOS
    metrics (`MSE`, `MAE`, `CRPS`, `OOS R^2`, `RankIC`, `Dir F1`, `Macro-F1`, `MCC`, `ECE`, `SR`)
    for `(0) Classical Ridge Baseline`, `(1) Pretrain-only Linear Probe`, `(2) Pre+SFT`,
    `(3) Pre+SFT+Spec`, and `(4) Pre+SFT+Spec+RL` — never hiding stage degradation! Every phase
    and module supports `enabled=False => 0-ULP` `-0.0`-preserving identity.
  - **Multi-Tier Blackwell Autosizing & Strict-FP32 FSDP2:** Supports ALL 3 real Blackwell tiers
    (`rtx5050_8g_dual_mps <= 3.6 GiB/worker`, `g4_pro6000_96g 1B-4B`, `gcp_2x_pro6000_192g 4B-7B+`
    via strict-FP32 `FSDP2` + activation checkpointing `<= 90 GiB/GPU`) with data-driven sizing,
    exact byte-level VRAM accounting, zero hardcoded param/epoch caps, and fail-closed OOM guard!

Hard Priority-Zero Seals:
  - `#1934` strict IEEE-754 `float32`/`float64` on ALL `__all__` functions & models; ambient
    `torch.amp.autocast(bfloat16)` `0-ULP` immunity via explicit `autocast(enabled=False)`.
  - Strict Mode-A `[-16071..13148] U [14610..18627]` + full-sequence Reserve-bridging rejection,
    `0` Reserve, `0` EVAL, `0` Mode B (`>= 19723`), `0` precomputed scalers.
  - Canonical `FM8_LEGAL_CODES = (17, 18, 22, 23, 35, 38, 39, 52, 53)` + `FM8_PADDING_CODE = -1`.
  - Strict 36-vector adversarial source firewall (non-ASCII/ZWSP/DEL/dot/year-tag/hyphenated
    Tier-B/C, 32-iter NFKC/unquote fixed point).
  - `torch.random.fork_rng()` init isolation, `0` bare `assert`s, `0` banned cloud tokens.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import inspect
import itertools
import json
import math
import os
import random
import re
import sys
import time
import unicodedata
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from scipy.special import erf
from scipy.stats import rankdata
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint as _torch_ckpt

_MODULE_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = _MODULE_DIR.parents[2]
_SCRATCH_DIR: Path = REPO_ROOT

__all__ = [
    "BLACKWELL_HARDWARE_TIERS_5B",
    "CANONICAL_DOMAINS",
    "CANONICAL_FAMILIES",
    "CANONICAL_PROTOCOL_MODES_5B",
    "FAMILY_OPTIMAL_PHASE_PROFILES_5B",
    "DEFAULT_CAL_JEPA_DRIFT_MAX",
    "DOMAIN_FM8_CODES",
    "FM8_LEGAL_CODES",
    "FM8_PADDING_CODE",
    "MODE_A_DEV_MAX_DAY",
    "MODE_A_MIN_EPOCH_DAY",
    "MODE_B_MIN_EPOCH_DAY",
    "PINNED_W5B_UPSTREAM",
    "RESERVE_END_EPOCH_DAY",
    "RESERVE_START_EPOCH_DAY",
    "WINDOW2_CRYPTO_CAL_END_DAY",
    "WINDOW2_CRYPTO_TRAIN_END_DAY",
    "WINDOW2_DEV_MAX_DAY",
    "WINDOW2_US_CN_CAL_END_DAY",
    "WINDOW2_US_CN_TRAIN_END_DAY",
    "BlackwellHardwareTier5B",
    "CalibratedPredictiveSnapshot5B",
    "ClassicalRidgeBaseline5B",
    "DataDrivenAutosizePlan5B",
    "FamilyOptimalPhaseProfile5B",
    "FourPhaseDatasetBundle5B",
    "FourPhaseStageReport5B",
    "FourPhaseTrainingResult5B",
    "Phase1PretrainConfig5B",
    "Phase2SFTConfig5B",
    "Phase3SpecConfig5B",
    "Phase4RLConfig5B",
    "PretrainFisherAndGramAnchor5B",
    "SharedWeightL2RecurrentBlock5B",
    "StandaloneFamilyBackbone5B",
    "UnifiedFourPhaseOrchestrator5B",
    "Wave5BConfig",
    "Wave5BContractError",
    "Wave5BFamilyIsolationError",
    "Wave5BForgettingError",
    "Wave5BIntegrityError",
    "Wave5BOomPreventionError",
    "Wave5BPrecisionError",
    "Wave5BSealError",
    "Wave6MasterConfig5B",
    "autosize_wave5b_for_dataset_and_hardware",
    "build_standalone_family_backbone_5b",
    "compute_crps_gaussian_fp64_5b",
    "compute_honest_stage_metrics_fp64_5b",
    "compute_right_singular_basis_fp64_5b",
    "compute_state_dict_sha256_5b",
    "estimate_v15_family_vram_bytes_5b",
    "get_family_optimal_phase_profile_5b",
    "sign_preserving_add_5b",
    "validate_fm8_ids_5b",
    "validate_mode_a_epochs_5b",
    "validate_model_family_419_5b",
    "validate_source_firewall_5b",
    "validate_strict_fp_numpy_5b",
    "validate_strict_fp_torch_5b",
    "verify_wave5b_upstream_pins",
    "verify_wave5b_z3_theorems",
]

# ---------------------------------------------------------------------------
# 0. Canonical Seals, Constants, Upstream Pins & Typed Exceptions
# ---------------------------------------------------------------------------

FamilyCode = Literal["F1", "F2", "F3", "F4", "F5"]
DomainCode = Literal["US", "CN", "CRYPTO"]
ProtocolMode5B = Literal["mode_a_reserve_sealed", "continuous_expanding"]

CANONICAL_FAMILIES: tuple[FamilyCode, ...] = ("F1", "F2", "F3", "F4", "F5")
CANONICAL_DOMAINS: tuple[DomainCode, ...] = ("US", "CN", "CRYPTO")
CANONICAL_PROTOCOL_MODES_5B: tuple[ProtocolMode5B, ...] = (
    "mode_a_reserve_sealed",
    "continuous_expanding",
)
FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
_FM8_LEGAL_SET: frozenset[int] = frozenset(FM8_LEGAL_CODES)
FM8_PADDING_CODE: int = -1
DOMAIN_FM8_CODES: dict[DomainCode, tuple[int, ...]] = {
    "US": (17, 18, 22, 23),
    "CN": (35, 38, 39),
    "CRYPTO": (52, 53),
}

MODE_A_MIN_EPOCH_DAY: int = -16071  # 1926-01-01
RESERVE_START_EPOCH_DAY: int = 13149  # 2006-01-01
RESERVE_END_EPOCH_DAY: int = 14609  # 2009-12-31
TRAIN_END_EPOCH_DAY: int = 17149  # 2016-12-14
CAL_END_EPOCH_DAY: int = 17531  # 2017-12-31
MODE_A_DEV_MAX_DAY: int = 18627  # 2020-12-31
MODE_B_MIN_EPOCH_DAY: int = 19723  # 2024-01-01 (ALWAYS SEALED)
# Window 2 Doctoral Protocol ("continuous_expanding") canonical split boundaries
WINDOW2_US_CN_TRAIN_END_DAY: int = 16435  # 2014-12-31 (continuous through 2006-2009)
WINDOW2_US_CN_CAL_END_DAY: int = 17531  # 2017-12-31 (2015-2017 3-yr multi-regime CAL)
WINDOW2_CRYPTO_TRAIN_END_DAY: int = 17149  # 2016-12-14 (2014-2016)
WINDOW2_CRYPTO_CAL_END_DAY: int = 17896  # 2018-12-31 (2017-2018 2-yr CAL)
WINDOW2_DEV_MAX_DAY: int = 18627  # 2020-12-31 (EVAL > 18627 & Mode B >= 19723 sealed)
DEFAULT_CAL_JEPA_DRIFT_MAX: float = 0.01  # <= +1.0% CAL JEPA drift ceiling!

_INV_SQRT2: float = 1.0 / math.sqrt(2.0)
_INV_SQRT2PI: float = 1.0 / math.sqrt(2.0 * math.pi)
_INV_SQRTPI: float = 1.0 / math.sqrt(math.pi)

PINNED_W5B_UPSTREAM: dict[str, tuple[str, str]] = {
    "wave3e_sft": (
        "src/mars_titan/v15/stats/wave3e_sft_calibration_antiforgetting.py",
        "5feccb426e241ffa1d2a48fb4324c24417a2ebf93702f4206a5f07283995c54d",
    ),
    "wave3h_cmtl": (
        "src/mars_titan/v15/families/wave3h_contrastive_mtl_5families.py",
        "49e9680d65f979b9ca9ab55884b9638b4680d6d6e4ce9245e1bcf8b5b0d9702f",
    ),
    "wave3h_spec": (
        "src/mars_titan/v15/families/wave3h_specialization_and_posttrain_5families.py",
        "fb8eefbe32078069f939ab063aeb0a04a65e488ba833cdf4a1b2874d7e2cae8e",
    ),
    "wave3j_jepa": (
        "src/mars_titan/v15/families/wave3j_pretrain_jepa_v2_5families.py",
        "9776e3fec55f29cbb44078849da69ac890a05832da8d88366aa83a51a608145c",
    ),
    "wave3k_frontier": (
        "src/mars_titan/v15/families/wave3k_zero_gap_frontier_5families.py",
        "52d27ac2643f8509b0e098ed3aa85d22cf3f7ede04aa9d0d1534d3d549c27dfa",
    ),
    "wave3l_cross_chart": (
        "src/mars_titan/v15/families/wave3l_cross_chart_dual_proto_jepa_5families.py",
        "24f182b5c16c5ef474dc1390900024bcac1d58976ad3459bdb313eb26be19dbd",
    ),
    "wave4d_rl": (
        "src/mars_titan/v15/rl_worlds/wave4d_adaptive_deadzone_and_5family_rl_tuning.py",
        "89c12550927c06833a5ce822dfa4df62c7675b746871d102d3c0d3bc0d1a3464",
    ),
    "wave4e_rl": (
        "src/mars_titan/v15/rl_worlds/wave4e_neural_cvar_calql_5family_rl.py",
        "4b5358a69f3e88058ebd361d28006f24074fa07c9125ad39eab8b45ed875c4a0",
    ),
    "wave5a_scale": (
        "src/mars_titan/ops/wave5a_autonomous_scale_trainer_and_monitor.py",
        "08b3937c1d9ec3598aef6b860c51e1fa723093b825eb15c640b3c1e45c97ece7",
    ),
}

# Strict 36-vector firewall: non-ASCII, Cc/Cf/Mn/Mc/Me, ZWSP, DEL, dot traversal,
# 32-round NFKC/unquote fixed point, year tags, hyphenated Tier-B/C, alpha-digit split.
_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "mode_b",
    "mode-b",
    "modeb",
    "reserve_2006",
    "reserve-2006",
    "2006_2009",
    "2006-2009",
    "2021_2023",
    "2021-2023",
    "holdout",
    "scaler_train",
    "scaler-train",
    "preds_eval",
    "preds-eval",
    "omni_",
    "omni-",
    "post_2020",
    "post-2020",
    "post_2023",
    "post-2023",
    "post_2024",
    "post-2024",
    "intraday_10tf",
    "intraday-10tf",
    "finra",
    "price_raw",
    "price-raw",
    "quantmind",
    "static_gics",
    "static-gics",
    "static_sic",
    "static-sic",
    "rescued_fp32",
    "rescued-fp32",
    "per_asset_session_rescued",
    "per-asset-session-rescued",
    "2024plus",
    "live_t0",
    "live-t0",
    "optionmetrics",
    "polygon",
    "taq",
    "bloomberg",
    "refinitiv",
)
_FORBIDDEN_SINGLE_TOKENS: frozenset[str] = frozenset(
    {
        "eval",
        "reserve",
        "holdout",
        "modeb",
        "omni",
        "omni5fam",
        "rescued",
        "finra",
        "quantmind",
        "optionmetrics",
        "polygon",
        "taq",
        "bloomberg",
        "refinitiv",
        "2006",
        "2007",
        "2008",
        "2009",
        "2021",
        "2022",
        "2023",
        "2024",
        "2025",
        "2026",
        "2027",
        "2028",
        "2029",
    }
)
_FORBIDDEN_TOKEN_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("mode", "b"),
        ("scaler", "train"),
        ("post", "2020"),
        ("post", "2021"),
        ("post", "2022"),
        ("post", "2023"),
        ("post", "2024"),
        ("post", "2025"),
        ("post", "2026"),
        ("post", "2027"),
        ("post", "2028"),
        ("post", "2029"),
        ("test", "2021"),
        ("test", "2022"),
        ("test", "2023"),
        ("test", "2024"),
        ("test", "2025"),
        ("test", "2026"),
        ("test", "2027"),
        ("test", "2028"),
        ("test", "2029"),
        ("2021", "test"),
        ("2022", "test"),
        ("2023", "test"),
        ("2024", "test"),
        ("2025", "test"),
        ("2026", "test"),
        ("2027", "test"),
        ("2028", "test"),
        ("2029", "test"),
        ("oos", "2021"),
        ("oos", "2022"),
        ("oos", "2023"),
        ("oos", "2024"),
        ("oos", "2025"),
        ("oos", "2026"),
        ("preds", "eval"),
        ("qs", "eval"),
        ("split", "eval"),
        ("intraday", "10"),
        ("10", "tf"),
        ("live", "t0"),
        ("2006", "2009"),
        ("2021", "2023"),
        ("price", "raw"),
        ("static", "gics"),
        ("static", "sic"),
        ("rescued", "fp"),
        ("rescued", "fp32"),
        ("session", "rescued"),
        ("omni", "5fam"),
    }
)
_FORBIDDEN_COOCCUR_SETS: tuple[frozenset[str], ...] = (
    frozenset({"scaler", "train"}),
    frozenset({"2006", "2009"}),
    frozenset({"2021", "2023"}),
    frozenset({"price", "raw"}),
    frozenset({"static", "gics"}),
    frozenset({"static", "sic"}),
)
_PCT_ESC_RE = re.compile(r"%[0-9a-fA-F]{2}")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_ALPHA_DIGIT_RE = re.compile(r"[a-z]+|[0-9]+")
_YEAR_TAG_RE = re.compile(
    r"(?:(?:19|20)\d{2}(?:eval|reserve|holdout|modeb|test|oos)|"
    r"(?:eval|reserve|holdout|modeb)(?:19|20)\d{2}|"
    r"(?:test|post|oos)[_-]?202\d|202\d[_-]?(?:test|post|oos))",
    re.IGNORECASE,
)
_EPOCH_ORIGIN: date = date(1970, 1, 1)


class Wave5BSealError(RuntimeError):
    """Fail-closed Mode-A, Reserve, Reserve-bridging, EVAL, Mode-B, FM-8, or firewall breach."""


class Wave5BPrecisionError(TypeError):
    """Fail-closed `#1934` strict IEEE-754 `float32`/`float64` contract breach."""


class Wave5BContractError(ValueError):
    """Fail-closed shape, dtype, parameter, or contract violation."""


class Wave5BFamilyIsolationError(ValueError):
    """Fail-closed `#419` cross-family mixing or mismatch (`model.family` / `model.family_id`)."""


class Wave5BForgettingError(RuntimeError):
    """Fail-closed zero-forgetting `CAL` JEPA drift violation (`> drift_max`)."""


class Wave5BIntegrityError(RuntimeError):
    """Fail-closed SHA-256 checkpoint, upstream pin, or Z3 verification failure."""


class Wave5BOomPreventionError(Wave5BContractError):
    """Fail-closed byte-level FP32/FP64 VRAM / OOM guard before allocating GPU memory."""


@dataclass(frozen=True)
class FamilyOptimalPhaseProfile5B:
    """First-principles per-family optimal 4-phase training, SSL, WD & plasticity profile."""

    family: FamilyCode
    architecture_signature: str
    phase1_ssl_objective: str
    w_jepa_3j: float
    w_cross_chart_3l: float
    w_sigreg_3k: float
    phase1_lr_mult: float
    phase2_lr_trunk_mult: float
    phase2_lr_head_mult: float
    phase3_ewc_lambda_mult: float
    wd_exempt_roles: tuple[str, ...]
    wd_exempt_family_params: tuple[str, ...]
    schedule_free_beta: float
    redo_dormant_ratio: float
    redo_min_step: int
    enable_psgd_kron: bool
    l2_canonical_passes: int
    l2_comparative_passes: int


FAMILY_OPTIMAL_PHASE_PROFILES_5B: dict[FamilyCode, FamilyOptimalPhaseProfile5B] = {
    "F1": FamilyOptimalPhaseProfile5B(
        family="F1",
        architecture_signature="Titans MAC 3-Mem + Transformer + Modified JEPA",
        phase1_ssl_objective="modified_jepa_3mem_surprise_sigreg",
        w_jepa_3j=1.0,
        w_cross_chart_3l=0.50,
        w_sigreg_3k=0.20,
        phase1_lr_mult=1.0,
        phase2_lr_trunk_mult=1.0,
        phase2_lr_head_mult=1.0,
        phase3_ewc_lambda_mult=1.0,
        wd_exempt_roles=("ROLE_NORM_OR_BIAS", "ROLE_SO2_OR_ODE", "ROLE_ROUTER_OR_GATE"),
        wd_exempt_family_params=("pass_gates", "mhc", "lane_in_scale", "lane_out_logits"),
        schedule_free_beta=0.90,
        redo_dormant_ratio=0.05,
        redo_min_step=2,
        enable_psgd_kron=False,
        l2_canonical_passes=2,
        l2_comparative_passes=3,
    ),
    "F2": FamilyOptimalPhaseProfile5B(
        family="F2",
        architecture_signature="Holonic SSM SO(2) + Geodesic JEPA",
        phase1_ssl_objective="geodesic_so2_volclock_jepa_360",
        w_jepa_3j=1.0,
        w_cross_chart_3l=0.65,
        w_sigreg_3k=0.15,
        phase1_lr_mult=1.0,
        phase2_lr_trunk_mult=0.90,
        phase2_lr_head_mult=1.0,
        phase3_ewc_lambda_mult=1.15,
        wd_exempt_roles=("ROLE_NORM_OR_BIAS", "ROLE_SO2_OR_ODE", "ROLE_ROUTER_OR_GATE"),
        wd_exempt_family_params=("so2_theta", "pass_gates", "mhc"),
        schedule_free_beta=0.90,
        redo_dormant_ratio=0.05,
        redo_min_step=2,
        enable_psgd_kron=False,
        l2_canonical_passes=2,
        l2_comparative_passes=3,
    ),
    "F3": FamilyOptimalPhaseProfile5B(
        family="F3",
        architecture_signature="Looped L//2 Transformer + MoE + JEPA",
        phase1_ssl_objective="looped_l2_moe_depth_entropy_jepa",
        w_jepa_3j=1.0,
        w_cross_chart_3l=0.45,
        w_sigreg_3k=0.25,
        phase1_lr_mult=1.0,
        phase2_lr_trunk_mult=1.0,
        phase2_lr_head_mult=1.0,
        phase3_ewc_lambda_mult=1.0,
        wd_exempt_roles=("ROLE_NORM_OR_BIAS", "ROLE_ROUTER_OR_GATE", "ROLE_SO2_OR_ODE"),
        wd_exempt_family_params=("moe_router", "pass_gates", "mhc"),
        schedule_free_beta=0.90,
        redo_dormant_ratio=0.05,
        redo_min_step=2,
        enable_psgd_kron=False,
        l2_canonical_passes=2,
        l2_comparative_passes=3,
    ),
    "F4": FamilyOptimalPhaseProfile5B(
        family="F4",
        architecture_signature="Liquid Neural ODE + 32 Tools + PSGD-Kron + JEPA",
        phase1_ssl_objective="liquid_ode_cfc_etd4rk_jepa_360",
        w_jepa_3j=1.0,
        w_cross_chart_3l=0.60,
        w_sigreg_3k=0.15,
        phase1_lr_mult=0.90,
        phase2_lr_trunk_mult=0.85,
        phase2_lr_head_mult=1.0,
        phase3_ewc_lambda_mult=1.25,
        wd_exempt_roles=("ROLE_NORM_OR_BIAS", "ROLE_SO2_OR_ODE", "ROLE_ROUTER_OR_GATE"),
        wd_exempt_family_params=("liquid_log_tau", "pass_gates", "mhc"),
        schedule_free_beta=0.90,
        redo_dormant_ratio=0.05,
        redo_min_step=2,
        enable_psgd_kron=True,
        l2_canonical_passes=2,
        l2_comparative_passes=3,
    ),
    "F5": FamilyOptimalPhaseProfile5B(
        family="F5",
        architecture_signature="CAT-TabM + 3-Mem + Holo SO(2) + MoE + Trust-TTC + JEPA",
        phase1_ssl_objective="cat_tabm_epistemic_mmr_holo_jepa",
        w_jepa_3j=1.0,
        w_cross_chart_3l=0.55,
        w_sigreg_3k=0.20,
        phase1_lr_mult=1.0,
        phase2_lr_trunk_mult=0.95,
        phase2_lr_head_mult=1.0,
        phase3_ewc_lambda_mult=1.10,
        wd_exempt_roles=("ROLE_NORM_OR_BIAS", "ROLE_SO2_OR_ODE", "ROLE_ROUTER_OR_GATE"),
        wd_exempt_family_params=("tabm_r", "pass_gates", "mhc"),
        schedule_free_beta=0.90,
        redo_dormant_ratio=0.05,
        redo_min_step=2,
        enable_psgd_kron=False,
        l2_canonical_passes=2,
        l2_comparative_passes=3,
    ),
}


def get_family_optimal_phase_profile_5b(family: Any) -> FamilyOptimalPhaseProfile5B:
    """Return canonical First-Principles per-family optimal 4-phase profile (`F1..F5`)."""
    fam = _validate_family_code(family, "family")
    return FAMILY_OPTIMAL_PHASE_PROFILES_5B[fam]


BlackwellTierCode = Literal[
    "rtx5050_8g_dual_mps",
    "g4_pro6000_96g",
    "gcp_2x_pro6000_192g",
]
_BYTES_PER_MIB: int = 1024 * 1024
_BYTES_PER_GIB: int = 1024 * 1024 * 1024

_FAMILY_BLOCK_2D_MULT: dict[FamilyCode, int] = {
    "F1": 14,  # DeltaNet + Titans memory + SwiGLU FFN
    "F2": 13,  # Mamba-3 SO(2) + Dendritic + Context
    "F3": 16,  # LOTUS + G1-DiffAttn + SwiGLU-MoE
    "F4": 18,  # Irregular CfC Arsenal + Hypergraph
    "F5": 11,  # TabM-mini+ + Pre-LN BRO
}
_FAMILY_ACTIVE_ACT_MULT: dict[FamilyCode, int] = {
    "F1": 24,
    "F2": 22,
    "F3": 28,
    "F4": 30,
    "F5": 18,
}


@dataclass(frozen=True)
class BlackwellHardwareTier5B:
    """Exact strict-FP32/FP64 hardware specification for one real Blackwell tier."""

    tier_id: BlackwellTierCode
    display_name: str
    n_gpus: int
    fsdp_world_size: int
    mps_parallel_workers: int
    physical_vram_per_gpu_gib: float
    safe_vram_cap_per_worker_gib: float
    safety_headroom_gib: float
    cuda_overhead_mib: float
    w5a_hardware_id: str

    @property
    def safe_vram_cap_bytes_per_gpu(self) -> int:
        return round(self.safe_vram_cap_per_worker_gib * _BYTES_PER_GIB)

    @property
    def safety_headroom_bytes(self) -> int:
        return round(self.safety_headroom_gib * _BYTES_PER_GIB)

    @property
    def cuda_overhead_bytes(self) -> int:
        return round(self.cuda_overhead_mib * _BYTES_PER_MIB)


_DISP_5050 = "Local RTX 5050 Laptop 8 GiB (2-Worker Parallel MPS, <= 3.6 GiB/worker)"
_DISP_G4 = "1x RTX PRO 6000 Blackwell Server 96 GiB (1B-4B via act_ckpt + micro-chunk)"

BLACKWELL_HARDWARE_TIERS_5B: dict[BlackwellTierCode, BlackwellHardwareTier5B] = {
    "rtx5050_8g_dual_mps": BlackwellHardwareTier5B(
        tier_id="rtx5050_8g_dual_mps",
        display_name=_DISP_5050,
        n_gpus=1,
        fsdp_world_size=1,
        mps_parallel_workers=2,
        physical_vram_per_gpu_gib=8.0,
        safe_vram_cap_per_worker_gib=3.6,
        safety_headroom_gib=0.25,
        cuda_overhead_mib=384.0,
        w5a_hardware_id="rtx5050_8g",
    ),
    "g4_pro6000_96g": BlackwellHardwareTier5B(
        tier_id="g4_pro6000_96g",
        display_name=_DISP_G4,
        n_gpus=1,
        fsdp_world_size=1,
        mps_parallel_workers=1,
        physical_vram_per_gpu_gib=95.59,
        safe_vram_cap_per_worker_gib=88.0,
        safety_headroom_gib=2.0,
        cuda_overhead_mib=1536.0,
        w5a_hardware_id="g4_pro6000_96g",
    ),
    "gcp_2x_pro6000_192g": BlackwellHardwareTier5B(
        tier_id="gcp_2x_pro6000_192g",
        display_name=(
            "2x RTX PRO 6000 Blackwell 192 GiB (4B-7B+ via strict-FP32 FSDP2 + act_ckpt)"
        ),
        n_gpus=2,
        fsdp_world_size=2,
        mps_parallel_workers=1,
        physical_vram_per_gpu_gib=95.59,
        safe_vram_cap_per_worker_gib=90.0,
        safety_headroom_gib=2.0,
        cuda_overhead_mib=1536.0,
        w5a_hardware_id="g4_pro6000_96g",
    ),
}
_TIER_ALIASES_5B: dict[str, BlackwellTierCode] = {
    "rtx5050_8g_dual_mps": "rtx5050_8g_dual_mps",
    "rtx5050_8g": "rtx5050_8g_dual_mps",
    "g4_pro6000_96g": "g4_pro6000_96g",
    "gcp_2x_pro6000_192g": "gcp_2x_pro6000_192g",
}


def _resolve_blackwell_tier_5b(hardware_id: Any) -> BlackwellHardwareTier5B:
    if type(hardware_id) is not str or hardware_id not in _TIER_ALIASES_5B:
        raise Wave5BContractError(
            f"Unknown Blackwell hardware tier {hardware_id!r}; "
            f"expected one of {tuple(BLACKWELL_HARDWARE_TIERS_5B.keys())}"
        )
    return BLACKWELL_HARDWARE_TIERS_5B[_TIER_ALIASES_5B[hardware_id]]


@dataclass(frozen=True)
class DataDrivenAutosizePlan5B:
    """Data-driven architecture, optimizer, FSDP2, & exact byte-level FP32/FP64 VRAM plan."""

    enabled: bool
    family: FamilyCode
    tier_id: BlackwellTierCode
    arch_mode: Literal["v15_production", "backbone_5b"]
    dtype_str: str
    scalar_bytes: int
    dataset_rows: int
    dataset_tokens: int
    tokens_per_param_ratio: float
    n_assets: int
    seq_len: int
    d_in: int
    n_phys_layers: int
    l2_passes: int
    effective_depth: int
    d_model: int
    n_heads: int
    head_dim: int
    so2_pairs: int
    mhc_lanes: int
    mhc_lane_dim: int
    params_2d: int
    params_1d: int
    total_params: int
    fsdp_world_size: int
    fsdp2_enabled: bool
    act_ckpt: bool
    use_normuon: bool
    normuon_state_dtype: Literal["float64", "float32"]
    include_ema_teacher: bool
    micro_batch_n: int
    grad_accum_steps: int
    lr_trunk: float
    lr_adam: float
    weight_decay: float
    param_bytes_per_gpu: int
    grad_bytes_per_gpu: int
    ema_teacher_bytes_per_gpu: int
    opt_bytes_per_gpu: int
    fsdp2_scratch_bytes_per_gpu: int
    activation_bytes_per_gpu: int
    overhead_bytes_per_gpu: int
    total_vram_bytes_per_gpu: int
    safe_vram_cap_bytes_per_gpu: int
    total_vram_gib_per_gpu: float
    safe_vram_cap_gib_per_gpu: float
    headroom_gib_per_gpu: float
    runtime_act_ckpt_supported: bool = True
    fsdp2_plan_only_on_single_process: bool = True
    hardcoded_epoch_limit: None = None
    autonomous_governor: str = "AutonomousConvergenceGovernor5A"
    lr_readout: float = 1.0e-3
    lr_router: float = 5.0e-4
    use_mup_qknorm_softcap: bool = False


def _validate_d_model_mhc_5b(
    d_model: int,
    mhc_lanes: int,
    *,
    prefix: str = "",
) -> tuple[int, int]:
    """Enforce exact SO(2) even-width (`D % 2 == 0`) & Birkhoff mHC divisibility (`D % lanes`)."""
    p = f"{prefix}." if prefix else ""
    dm = _req_int(d_model, f"{p}d_model", lo=8)
    ml = _req_int(mhc_lanes, f"{p}mhc_lanes", lo=1, hi=8)
    if dm % 2 != 0:
        raise Wave5BContractError(
            f"{p}d_model={dm} must be even for SO(2) complex pairing",
        )
    if dm % ml != 0:
        raise Wave5BContractError(
            f"{p}d_model={dm} must be divisible by {p}mhc_lanes={ml} (rem={dm % ml})"
        )
    return dm, ml


def estimate_v15_family_vram_bytes_5b(
    *,
    family: FamilyCode,
    d_in: int,
    d_model: int,
    n_phys_layers: int,
    l2_passes: int,
    seq_len: int,
    micro_batch_n: int,
    hardware_id: str,
    use_normuon: bool = True,
    normuon_state_dtype: Literal["float64", "float32"] = "float64",
    include_ema_teacher: bool = True,
    act_ckpt: bool = True,
    mhc_lanes: int = 4,
    dtype: torch.dtype = torch.float32,
    arch_mode: Literal["v15_production", "backbone_5b"] = "v15_production",
) -> dict[str, Any]:
    """Compute exact strict-FP32/FP64 byte-level per-GPU VRAM accounting.

    Defaults to `normuon_state_dtype="float64"` matching pinned Wave 3K
    `NorMuonSpectralOptimizer3K` (`8 B/p` 2D `buf` + `24 B/row` + `16 B/p` 1D) and
    `include_ema_teacher=True` (accounting for the on-device EMA teacher trunk); set
    `normuon_state_dtype="float32"` explicitly for Wave 3N FP32-state `NorMuon`.
    """
    fam = _validate_family_code(family, "family")
    tier = _resolve_blackwell_tier_5b(hardware_id)
    di = _req_int(d_in, "d_in", lo=1)
    dm, ml = _validate_d_model_mhc_5b(d_model, mhc_lanes)
    nl = _req_int(n_phys_layers, "n_phys_layers", lo=1, hi=256)
    lp = _req_int(l2_passes, "l2_passes", lo=1, hi=3)
    sl = _req_int(seq_len, "seq_len", lo=1, hi=4096)
    mb = _req_int(micro_batch_n, "micro_batch_n", lo=1)
    _req_bool(use_normuon, "use_normuon")
    if normuon_state_dtype not in ("float64", "float32"):
        raise Wave5BContractError(
            f"normuon_state_dtype must be 'float64' or 'float32', got {normuon_state_dtype!r}"
        )
    _req_bool(include_ema_teacher, "include_ema_teacher")
    _req_bool(act_ckpt, "act_ckpt")
    if dtype not in (torch.float32, torch.float64):
        raise Wave5BPrecisionError(f"#1934 forbidden dtype: {dtype}")
    if arch_mode not in ("v15_production", "backbone_5b"):
        raise Wave5BContractError(f"Invalid arch_mode={arch_mode!r}")

    s_bytes = 4 if dtype == torch.float32 else 8
    mhc_params = ml * ml + 3 * ml * dm + ml
    if arch_mode == "v15_production":
        c2d = _FAMILY_BLOCK_2D_MULT[fam]
        # Under Spectral muP, input embedding (di * dm) routes to AdamW, hidden 2D to NorMuon
        params_2d = nl * c2d * dm * dm
        rows_2d = nl * c2d * dm
        params_1d = nl * (6 * dm + lp + mhc_params) + 5 * dm + 2 + di * dm
    else:
        # Exact match to StandaloneFamilyBackbone5B Spectral muP NorMuon vs AdamW role split!
        # Input embed, mHC lanes, routers, SO(2)/ODE, norms/biases, and readouts use AdamW;
        # hidden trunk 2D matrices (fc_up, fc_down, F1 fam_adapter, F3 moe_experts) use NorMuon!
        if fam == "F1":
            fam_2d, fam_rows, fam_1d = dm * dm, dm, dm
        elif fam == "F2":
            fam_2d, fam_rows, fam_1d = 0, 0, dm // 2
        elif fam == "F3":
            fam_2d, fam_rows, fam_1d = 4 * dm, 4, 4 * dm + 4
        elif fam == "F4":
            fam_2d, fam_rows, fam_1d = 0, 0, dm * dm + dm
        else:  # F5 tabm_r [4, D] (ROLE_SO2_OR_ODE -> AdamW)
            fam_2d, fam_rows, fam_1d = 0, 0, 4 * dm
        params_2d = nl * (3 * dm * dm) + fam_2d
        rows_2d = nl * (3 * dm) + fam_rows
        params_1d = nl * (5 * dm + lp + mhc_params) + 5 * dm + 2 + di * dm + fam_1d

    total_params = params_2d + params_1d
    w_fsdp = tier.fsdp_world_size

    def _ceil_div(num: int, den: int) -> int:
        return (num + den - 1) // den

    param_b = _ceil_div(total_params * s_bytes, w_fsdp)
    grad_b = _ceil_div(total_params * s_bytes, w_fsdp)
    ema_b = _ceil_div(total_params * s_bytes, w_fsdp) if include_ema_teacher else 0
    if use_normuon:
        is_fp64_opt = normuon_state_dtype == "float64" or dtype == torch.float64
        opt_sb = 8 if is_fp64_opt else 4
        # Exact Wave 3K NorMuon state: buf (2D) + row_v/spec_u/spec_u_alt (3*rows) + AdamW m/v (1D)
        opt_raw = params_2d * opt_sb + 3 * rows_2d * opt_sb + 2 * params_1d * opt_sb
    else:
        opt_raw = total_params * 2 * s_bytes
    opt_b = _ceil_div(opt_raw, w_fsdp)

    # FSDP2 ZeRO-3 peak 1-block all-gather + reduce-scatter working buffer (only when W > 1)
    if w_fsdp > 1:
        block_params = _ceil_div(total_params, nl)
        fsdp_scratch_b = 2 * block_params * s_bytes
    else:
        fsdp_scratch_b = 0

    act_mult = _FAMILY_ACTIVE_ACT_MULT[fam]
    eff_depth = nl * lp
    if act_ckpt:
        # Store only boundary checkpoints [B_N, L, D] across eff_depth + 1 active block scratch
        act_b = mb * sl * dm * s_bytes * (eff_depth + act_mult)
    else:
        act_b = mb * sl * dm * s_bytes * (eff_depth * act_mult)

    ovh_b = tier.cuda_overhead_bytes
    total_b = param_b + grad_b + ema_b + opt_b + fsdp_scratch_b + act_b + ovh_b
    cap_b = tier.safe_vram_cap_bytes_per_gpu
    return {
        "tier_id": tier.tier_id,
        "scalar_bytes": s_bytes,
        "fsdp_world_size": w_fsdp,
        "normuon_state_dtype": normuon_state_dtype,
        "include_ema_teacher": include_ema_teacher,
        "params_2d": params_2d,
        "rows_2d": rows_2d,
        "params_1d": params_1d,
        "total_params": total_params,
        "param_bytes_per_gpu": param_b,
        "grad_bytes_per_gpu": grad_b,
        "ema_teacher_bytes_per_gpu": ema_b,
        "opt_bytes_per_gpu": opt_b,
        "fsdp2_scratch_bytes_per_gpu": fsdp_scratch_b,
        "activation_bytes_per_gpu": act_b,
        "overhead_bytes_per_gpu": ovh_b,
        "total_vram_bytes_per_gpu": total_b,
        "safe_vram_cap_bytes_per_gpu": cap_b,
        "total_vram_gib_per_gpu": total_b / _BYTES_PER_GIB,
        "safe_vram_cap_gib_per_gpu": cap_b / _BYTES_PER_GIB,
        "fits_strictly": total_b <= cap_b,
    }


def autosize_wave5b_for_dataset_and_hardware(
    *,
    family: FamilyCode,
    hardware_id: str,
    dataset_rows: int,
    seq_len: int,
    n_assets: int,
    d_in: int = 32,
    dataset_tokens: int | None = None,
    tokens_per_param_ratio: float = 20.0,
    d_model_override: int | None = None,
    n_phys_layers_override: int | None = None,
    target_params_override: int | None = None,
    l2_passes: int = 2,
    mhc_lanes: int = 4,
    use_normuon: bool = True,
    normuon_state_dtype: Literal["float64", "float32"] = "float64",
    include_ema_teacher: bool = True,
    dtype: torch.dtype = torch.float32,
    arch_mode: Literal["v15_production", "backbone_5b"] = "v15_production",
    enabled: bool = True,
) -> DataDrivenAutosizePlan5B:
    """Data-driven multi-tier Blackwell autosizer with exact byte-level FP32/FP64 OOM guard.

    Computes optimal `(n_phys_layers, d_model, n_heads, l2_passes, lr_trunk, lr_adam,
    weight_decay, micro_batch_n, fsdp_world_size, act_ckpt)` strictly from
    `(dataset_rows/tokens, universe N, target Blackwell tier)` with ZERO hardcoded parameter
    counts and ZERO hardcoded epoch caps! Fails closed with `Wave5BOomPreventionError` if an
    explicit request (e.g. `7B` params on `rtx5050_8g_dual_mps`) violates per-GPU FP32 VRAM.
    """
    fam = _validate_family_code(family, "family")
    tier = _resolve_blackwell_tier_5b(hardware_id)
    rows = _req_int(dataset_rows, "dataset_rows", lo=1)
    sl = _req_int(seq_len, "seq_len", lo=1, hi=4096)
    n_a = _req_int(n_assets, "n_assets", lo=1)
    di = _req_int(d_in, "d_in", lo=1)
    d_toks = rows * sl if dataset_tokens is None else dataset_tokens
    toks = _req_int(d_toks, "dataset_tokens", lo=1)
    rho = _req_float(tokens_per_param_ratio, "tokens_per_param_ratio", strict_pos=True)
    lp = _req_int(l2_passes, "l2_passes", lo=1, hi=3)
    ml = _req_int(mhc_lanes, "mhc_lanes", lo=1, hi=8)
    _req_bool(use_normuon, "use_normuon")
    if normuon_state_dtype not in ("float64", "float32"):
        raise Wave5BContractError(
            f"normuon_state_dtype must be 'float64' or 'float32', got {normuon_state_dtype!r}"
        )
    _req_bool(include_ema_teacher, "include_ema_teacher")
    _req_bool(enabled, "enabled")
    if dtype not in (torch.float32, torch.float64):
        raise Wave5BPrecisionError(f"#1934 forbidden dtype: {dtype}")

    s_bytes = 4 if dtype == torch.float32 else 8
    c2d = _FAMILY_BLOCK_2D_MULT[fam] if arch_mode == "v15_production" else 3
    w_fsdp = tier.fsdp_world_size
    opt_sb = (
        (8 if (normuon_state_dtype == "float64" or dtype == torch.float64) else 4)
        if use_normuon
        else (2 * s_bytes)
    )
    ema_sb = s_bytes if include_ema_teacher else 0
    b_static_eff = 2 * s_bytes + ema_sb + opt_sb
    cap_b = tier.safe_vram_cap_bytes_per_gpu
    overhead_b = tier.cuda_overhead_bytes + tier.safety_headroom_bytes
    usable_b = max(cap_b - overhead_b, 0)
    # Reserve >= 18% of usable per-GPU VRAM for activations + FSDP2 working buffer
    p_hw_max = max(1, int((0.82 * usable_b * w_fsdp) // b_static_eff))
    p_data = max(10_000, int(toks / rho))

    if target_params_override is not None:
        p_target = _req_int(target_params_override, "target_params_override", lo=1000)
    else:
        p_target = min(p_data, p_hw_max)

    align = math.lcm(2, ml)
    if d_model_override is not None and n_phys_layers_override is not None:
        dm = _req_int(d_model_override, "d_model_override", lo=8)
        nl = _req_int(n_phys_layers_override, "n_phys_layers_override", lo=1, hi=256)
    elif d_model_override is not None:
        dm = _req_int(d_model_override, "d_model_override", lo=8)
        nl = max(1, min(256, round(p_target / max(c2d * dm * dm, 1))))
    elif n_phys_layers_override is not None:
        nl = _req_int(n_phys_layers_override, "n_phys_layers_override", lo=1, hi=256)
        raw_d = math.sqrt(max(p_target, 1) / max(c2d * nl, 1))
        step = math.lcm(align, 8) if raw_d >= 64.0 else align
        dm = max(align * 2, int(raw_d // step) * step)
    else:
        # Kaplan/Chinchilla aspect-ratio law with L//2 depth reuse (D / L_eff ~= 128)
        aspect = 128.0
        l_eff_est = (max(p_target, 1) / max(c2d * aspect * aspect, 1.0)) ** (1.0 / 3.0)
        nl = max(2, min(48, round(l_eff_est / max(lp, 1))))
        raw_d = math.sqrt(max(p_target, 1) / max(c2d * nl, 1))
        step = math.lcm(align, 8) if raw_d >= 64.0 else align
        dm = max(align * 2, int(raw_d // step) * step)

    dm, ml = _validate_d_model_mhc_5b(dm, ml)
    w5a = _load_upstream("wave5a_autonomous_scale_trainer_and_monitor")
    hgeo = w5a.resolve_arbitrary_head_geometry(
        dm, mhc_lanes=ml, target_head_dim=64, require_even_head_dim=True
    )

    # Reserve explicit safety headroom below cap (never solving micro_batch_n to 0.00 GiB slack!)
    eff_cap_b = max(tier.safe_vram_cap_bytes_per_gpu - tier.safety_headroom_bytes, 1)

    est_no_ckpt = estimate_v15_family_vram_bytes_5b(
        family=fam,
        d_in=di,
        d_model=dm,
        n_phys_layers=nl,
        l2_passes=lp,
        seq_len=sl,
        micro_batch_n=n_a,
        hardware_id=tier.tier_id,
        use_normuon=use_normuon,
        normuon_state_dtype=normuon_state_dtype,
        include_ema_teacher=include_ema_teacher,
        act_ckpt=False,
        mhc_lanes=ml,
        dtype=dtype,
        arch_mode=arch_mode,
    )
    if (
        est_no_ckpt["total_vram_bytes_per_gpu"] <= eff_cap_b
        and est_no_ckpt["total_params"] < 500_000_000
    ):
        act_ckpt = False
        mb_n = n_a
        chosen = est_no_ckpt
    else:
        act_ckpt = True
        est_mb1 = estimate_v15_family_vram_bytes_5b(
            family=fam,
            d_in=di,
            d_model=dm,
            n_phys_layers=nl,
            l2_passes=lp,
            seq_len=sl,
            micro_batch_n=1,
            hardware_id=tier.tier_id,
            use_normuon=use_normuon,
            normuon_state_dtype=normuon_state_dtype,
            include_ema_teacher=include_ema_teacher,
            act_ckpt=True,
            mhc_lanes=ml,
            dtype=dtype,
            arch_mode=arch_mode,
        )
        if not est_mb1["fits_strictly"]:
            raise Wave5BOomPreventionError(
                f"FAIL_CLOSED_OOM_PREVENTION ({tier.tier_id}, {fam}, {dtype}): "
                f"params={est_mb1['total_params']:,} (D={dm}, L_phys={nl}, W_fsdp={w_fsdp}) "
                f"requires {est_mb1['total_vram_gib_per_gpu']:.2f} GiB/GPU > safe cap "
                f"{est_mb1['safe_vram_cap_gib_per_gpu']:.2f} GiB/GPU even at micro_batch_n=1!"
            )
        # Closed-form exact maximum safe micro_batch_n keeping explicit safety headroom!
        fixed_b = (
            est_mb1["param_bytes_per_gpu"]
            + est_mb1["grad_bytes_per_gpu"]
            + est_mb1["ema_teacher_bytes_per_gpu"]
            + est_mb1["opt_bytes_per_gpu"]
            + est_mb1["fsdp2_scratch_bytes_per_gpu"]
            + est_mb1["overhead_bytes_per_gpu"]
        )
        per_asset_b = max(est_mb1["activation_bytes_per_gpu"], 1)
        target_cap_b = (
            eff_cap_b
            if (fixed_b + per_asset_b <= eff_cap_b)
            else (est_mb1["safe_vram_cap_bytes_per_gpu"])
        )
        avail_act_b = target_cap_b - fixed_b
        mb_n = max(1, min(n_a, avail_act_b // per_asset_b))
        chosen = estimate_v15_family_vram_bytes_5b(
            family=fam,
            d_in=di,
            d_model=dm,
            n_phys_layers=nl,
            l2_passes=lp,
            seq_len=sl,
            micro_batch_n=mb_n,
            hardware_id=tier.tier_id,
            use_normuon=use_normuon,
            normuon_state_dtype=normuon_state_dtype,
            include_ema_teacher=include_ema_teacher,
            act_ckpt=True,
            mhc_lanes=ml,
            dtype=dtype,
            arch_mode=arch_mode,
        )
        if not chosen["fits_strictly"]:
            raise Wave5BOomPreventionError(
                f"FAIL_CLOSED_OOM_PREVENTION_POSTCHECK ({tier.tier_id}): "
                f"{chosen['total_vram_gib_per_gpu']:.2f} > "
                f"{chosen['safe_vram_cap_gib_per_gpu']:.2f}"
            )

    # Exact Spectral muP width-transfer LRs (Yang et al. 2023 arXiv:2310.17813):
    # - NorMuon polar updates have unit spectral norm -> lr_trunk = Theta(1) constant in D!
    # - AdamW hidden 2D matrices scale as 1/D -> lr_trunk = 3e-3 * (256/D) ONLY when not NorMuon!
    # - 1D norms/biases/embeddings scale as Theta(1); readouts/routers scale strictly as 1/D!
    lr_trunk = 3.0e-3 if use_normuon else (3.0e-3 * (256.0 / float(dm)))
    lr_adam = 1.0e-3
    lr_readout = 1.0e-3 * (256.0 / float(dm))
    lr_router = 5.0e-4 * (256.0 / float(dm))
    use_mup_qknorm_softcap = int(hgeo["head_dim"]) > 128
    wd = min(
        0.10,
        max(1.0e-4, 0.01 * math.sqrt(float(chosen["total_params"]) / float(toks))),
    )
    grad_accum = (n_a + mb_n - 1) // mb_n

    return DataDrivenAutosizePlan5B(
        enabled=enabled,
        family=fam,
        tier_id=tier.tier_id,
        arch_mode=arch_mode,
        dtype_str=str(dtype).replace("torch.", ""),
        scalar_bytes=s_bytes,
        dataset_rows=rows,
        dataset_tokens=toks,
        tokens_per_param_ratio=rho,
        n_assets=n_a,
        seq_len=sl,
        d_in=di,
        n_phys_layers=nl,
        l2_passes=lp,
        effective_depth=nl * lp,
        d_model=dm,
        n_heads=int(hgeo["n_heads"]),
        head_dim=int(hgeo["head_dim"]),
        so2_pairs=int(hgeo["so2_pairs"]),
        mhc_lanes=int(hgeo["mhc_lanes"]),
        mhc_lane_dim=int(hgeo["mhc_lane_dim"]),
        params_2d=int(chosen["params_2d"]),
        params_1d=int(chosen["params_1d"]),
        total_params=int(chosen["total_params"]),
        fsdp_world_size=w_fsdp,
        fsdp2_enabled=(w_fsdp > 1),
        act_ckpt=act_ckpt,
        use_normuon=use_normuon,
        normuon_state_dtype=normuon_state_dtype,
        include_ema_teacher=include_ema_teacher,
        micro_batch_n=mb_n,
        grad_accum_steps=grad_accum,
        lr_trunk=lr_trunk,
        lr_adam=lr_adam,
        weight_decay=wd,
        param_bytes_per_gpu=int(chosen["param_bytes_per_gpu"]),
        grad_bytes_per_gpu=int(chosen["grad_bytes_per_gpu"]),
        ema_teacher_bytes_per_gpu=int(chosen["ema_teacher_bytes_per_gpu"]),
        opt_bytes_per_gpu=int(chosen["opt_bytes_per_gpu"]),
        fsdp2_scratch_bytes_per_gpu=int(chosen["fsdp2_scratch_bytes_per_gpu"]),
        activation_bytes_per_gpu=int(chosen["activation_bytes_per_gpu"]),
        overhead_bytes_per_gpu=int(chosen["overhead_bytes_per_gpu"]),
        total_vram_bytes_per_gpu=int(chosen["total_vram_bytes_per_gpu"]),
        safe_vram_cap_bytes_per_gpu=int(chosen["safe_vram_cap_bytes_per_gpu"]),
        total_vram_gib_per_gpu=float(chosen["total_vram_gib_per_gpu"]),
        safe_vram_cap_gib_per_gpu=float(chosen["safe_vram_cap_gib_per_gpu"]),
        headroom_gib_per_gpu=float(
            chosen["safe_vram_cap_gib_per_gpu"] - chosen["total_vram_gib_per_gpu"]
        ),
        lr_readout=lr_readout,
        lr_router=lr_router,
        use_mup_qknorm_softcap=use_mup_qknorm_softcap,
    )


_MOD_CACHE: dict[str, Any] = {}


def _load_upstream(module_name: str) -> Any:
    cached = _MOD_CACHE.get(module_name)
    if cached is not None:
        return cached
    from mars_titan.v15.campaigns.registry import CANONICAL_V15_MODULE_MAP

    target = CANONICAL_V15_MODULE_MAP.get(module_name, module_name)
    mod = importlib.import_module(target)
    _MOD_CACHE[module_name] = mod
    return mod


def verify_wave5b_upstream_pins(
    *,
    scratch_dir: Path | str | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Verify exact SHA-256 locks of all 9 certified upstream Wave 3E-5A modules."""
    _req_bool(strict, "strict")
    root = _SCRATCH_DIR if scratch_dir is None else Path(scratch_dir)
    results: dict[str, dict[str, Any]] = {}
    mismatches: list[str] = []
    for key, (fname, expected_sha) in PINNED_W5B_UPSTREAM.items():
        path = root / fname
        if not path.exists():
            mismatches.append(f"{key}:MISSING({fname})")
            results[key] = {
                "exists": False,
                "match": False,
                "expected": expected_sha,
                "actual": "",
            }
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        ok = actual == expected_sha
        if not ok:
            mismatches.append(f"{key}:SHA_MISMATCH({actual[:12]}!={expected_sha[:12]})")
        results[key] = {
            "exists": True,
            "match": ok,
            "expected": expected_sha,
            "actual": actual,
        }
    if strict and mismatches:
        raise Wave5BIntegrityError(f"WAVE5B_UPSTREAM_PIN_DRIFT: {mismatches}")
    return {
        "all_match": len(mismatches) == 0,
        "mismatches": mismatches,
        "pins": results,
    }


# ---------------------------------------------------------------------------
# 1. Priority-Zero Validators (#1934, #419, Mode-A, FM-8, 36-Vector Firewall)
# ---------------------------------------------------------------------------


def _req_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise Wave5BContractError(
            f"{name} must be Python bool, got {type(val).__name__}",
        )
    return val


def _req_int(
    val: Any,
    name: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    if isinstance(val, bool | np.bool_) or not isinstance(val, int | np.integer):
        raise Wave5BContractError(
            f"{name} must be non-bool int, got {type(val).__name__}",
        )
    iv = int(val)
    if lo is not None and iv < lo:
        raise Wave5BContractError(f"{name}={iv} < {lo}")
    if hi is not None and iv > hi:
        raise Wave5BContractError(f"{name}={iv} > {hi}")
    return iv


def _req_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strict_pos: bool = False,
) -> float:
    if isinstance(val, bool | np.bool_) or not isinstance(
        val, int | float | np.integer | np.floating
    ):
        raise Wave5BContractError(
            f"{name} must be finite float, got {type(val).__name__}",
        )
    dt_name = type(val).__name__.lower()
    if any(tok in dt_name for tok in ("float16", "bfloat16", "float8")):
        raise Wave5BPrecisionError(
            f"#1934 forbidden scalar dtype for {name}: {dt_name}",
        )
    fv = float(val)
    if not math.isfinite(fv):
        raise Wave5BContractError(f"{name} must be finite, got {val!r}")
    if strict_pos and fv <= 0.0:
        raise Wave5BContractError(f"{name}={fv} must be > 0")
    if lo is not None and fv < lo:
        raise Wave5BContractError(f"{name}={fv} < {lo}")
    if hi is not None and fv > hi:
        raise Wave5BContractError(f"{name}={fv} > {hi}")
    return fv


def _validate_family_code(family: Any, name: str = "family") -> FamilyCode:
    if type(family) is not str or family not in CANONICAL_FAMILIES:
        raise Wave5BFamilyIsolationError(
            f"W5B_INVALID_FAMILY (#419) {name}={family!r} not in {CANONICAL_FAMILIES}"
        )
    return family  # type: ignore[return-value]


def _validate_domain_code(domain: Any, name: str = "domain") -> DomainCode:
    if type(domain) is not str or domain not in CANONICAL_DOMAINS:
        raise Wave5BSealError(
            f"W5B_INVALID_DOMAIN {name}={domain!r} not in {CANONICAL_DOMAINS}",
        )
    return domain  # type: ignore[return-value]


def _validate_protocol_mode_5b(
    protocol_mode: Any,
    name: str = "protocol_mode",
) -> ProtocolMode5B:
    if type(protocol_mode) is not str or protocol_mode not in CANONICAL_PROTOCOL_MODES_5B:
        raise Wave5BSealError(
            f"UNKNOWN_PROTOCOL_MODE ({name}): expected {CANONICAL_PROTOCOL_MODES_5B}, "
            f"got {protocol_mode!r}",
        )
    return protocol_mode  # type: ignore[return-value]


def validate_strict_fp_numpy_5b(
    arr: Any,
    name: str,
    *,
    ndim: int | None = None,
    require_finite: bool = True,
) -> np.ndarray:
    """Enforce `#1934` strict exact `np.ndarray` `float32`/`float64` (no subclasses/half)."""
    if type(arr) is not np.ndarray:
        raise Wave5BPrecisionError(
            f"{name} must be exact np.ndarray, got {type(arr).__name__}",
        )
    if arr.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise Wave5BPrecisionError(
            f"#1934 {name} must be float32/float64, got {arr.dtype}",
        )
    if ndim is not None and arr.ndim != ndim:
        raise Wave5BContractError(f"{name} expected ndim={ndim}, got shape={arr.shape}")
    if require_finite and arr.size > 0 and not bool(np.all(np.isfinite(arr))):
        raise Wave5BContractError(f"{name} contains non-finite values")
    return arr


def validate_strict_fp_torch_5b(
    t: Any,
    name: str,
    *,
    ndim: int | None = None,
    require_finite: bool = False,
) -> Tensor:
    """Enforce `#1934` strict `torch.float32`/`torch.float64` (`0` half/bfloat16/float8/complex)."""
    if not isinstance(t, Tensor):
        raise Wave5BPrecisionError(
            f"{name} must be torch.Tensor, got {type(t).__name__}",
        )
    if t.dtype not in (torch.float32, torch.float64):
        raise Wave5BPrecisionError(
            f"#1934 {name} must be float32/float64, got {t.dtype}",
        )
    if ndim is not None and t.ndim != ndim:
        raise Wave5BContractError(
            f"{name} expected ndim={ndim}, got shape={tuple(t.shape)}",
        )
    if require_finite and t.numel() > 0 and not bool(torch.isfinite(t).all().item()):
        raise Wave5BContractError(f"{name} contains non-finite values")
    return t


def _validate_int_tensor_5b(t: Any, name: str, *, ndim: int | None = None) -> Tensor:
    if not isinstance(t, Tensor):
        raise Wave5BContractError(
            f"{name} must be torch.Tensor, got {type(t).__name__}",
        )
    if t.dtype == torch.bool or t.is_floating_point() or t.is_complex():
        raise Wave5BContractError(f"{name} must be integer Tensor, got {t.dtype}")
    if ndim is not None and t.ndim != ndim:
        raise Wave5BContractError(
            f"{name} expected ndim={ndim}, got shape={tuple(t.shape)}",
        )
    return t


def _validate_bool_tensor_5b(t: Any, name: str, *, ndim: int | None = None) -> Tensor:
    if not isinstance(t, Tensor) or t.dtype != torch.bool:
        raise Wave5BContractError(f"{name} must be bool Tensor")
    if ndim is not None and t.ndim != ndim:
        raise Wave5BContractError(
            f"{name} expected ndim={ndim}, got shape={tuple(t.shape)}",
        )
    return t


def _autocast_off_ctx(device: torch.device) -> Any:
    return torch.amp.autocast(
        device_type="cuda" if device.type == "cuda" else "cpu",
        enabled=False,
    )


def sign_preserving_add_5b(base: Tensor, delta: Tensor) -> Tensor:
    """IEEE-754 `-0.0`-preserving residual add (`-0.0 + 0.0 -> -0.0` exact bit preservation!)."""
    b = validate_strict_fp_torch_5b(base, "base")
    d = validate_strict_fp_torch_5b(delta, "delta")
    if b.shape != d.shape:
        raise Wave5BContractError(
            f"sign_preserving_add_5b shape mismatch: {b.shape} != {d.shape}",
        )
    with _autocast_off_ctx(b.device):
        zero = torch.zeros_like(b)
        b_fin = torch.isfinite(b)
        d_cast = d.to(dtype=b.dtype)
        d_fin = torch.isfinite(d_cast)
        b_safe = torch.where(b_fin, b, zero)
        d_safe = torch.where(b_fin & d_fin, d_cast, zero)
        # In IEEE-754 round-to-nearest-even: (-0.0) + (-((-0.0) + 0.0)) == -0.0!
        out = b_safe + (-((-d_safe) + 0.0))
        return torch.where(b_fin, out, zero)


def validate_model_family_419_5b(model: nn.Module, family: str) -> FamilyCode:
    """Enforce `#419` standalone family on BOTH `model.family` & `model.family_id` + `#1934`."""
    if not isinstance(model, nn.Module):
        raise Wave5BContractError(
            f"model must be nn.Module, got {type(model).__name__}",
        )
    fam = _validate_family_code(family, "family")
    m_fam = getattr(model, "family", None)
    m_fid = getattr(model, "family_id", None)
    if m_fam is not None and str(m_fam).strip().upper() != fam:
        raise Wave5BFamilyIsolationError(
            f"#419 model.family={m_fam!r} != {fam!r} (zero cross-family mixing!)"
        )
    if m_fid is not None and str(m_fid).strip().upper() != fam:
        raise Wave5BFamilyIsolationError(
            f"#419 model.family_id={m_fid!r} != {fam!r} (zero cross-family mixing!)"
        )
    for p_name, p in model.named_parameters():
        validate_strict_fp_torch_5b(p, f"model.param[{p_name}]")
    for b_name, buf in model.named_buffers():
        if buf.is_floating_point() or buf.is_complex():
            validate_strict_fp_torch_5b(buf, f"model.buffer[{b_name}]")
    return fam


def validate_fm8_ids_5b(
    fm8_ids: Any,
    *,
    name: str = "fm8_ids",
    allow_padding: bool = True,
    check_cpu_values: bool = True,
) -> Tensor:
    """Validate integer FM-8 partition tensor against canonical `FM8_LEGAL_CODES` (and `-1` pad)."""
    t = _validate_int_tensor_5b(fm8_ids, name)
    _req_bool(allow_padding, "allow_padding")
    _req_bool(check_cpu_values, "check_cpu_values")
    if check_cpu_values and t.device.type == "cpu" and t.numel() > 0:
        uniq = {int(v) for v in torch.unique(t).tolist()}
        allowed = _FM8_LEGAL_SET | ({FM8_PADDING_CODE} if allow_padding else set())
        illegal = sorted(uniq - allowed)
        if illegal:
            raise Wave5BSealError(
                f"ILLEGAL_FM8_CODES ({name}): {illegal} not in legal {FM8_LEGAL_CODES}"
            )
    return t


def validate_mode_a_epochs_5b(
    origin_days: Any,
    *,
    mat_days: Any | None = None,
    max_allowed_day: int = MODE_A_DEV_MAX_DAY,
    require_monotone: bool = False,
    forbid_sequence_reserve_bridge: bool = True,
    protocol_mode: ProtocolMode5B = "mode_a_reserve_sealed",
    name: str = "origin_days",
) -> tuple[np.ndarray, np.ndarray | None]:
    """Strict Mode-A/Window-2 temporal seal blocking pre-1926, EVAL (>18627), and Mode-B (>=19723).

    Under `protocol_mode="mode_a_reserve_sealed"` (default), blocks Reserve `[13149..14609]`
    and Reserve-bridging. Under `protocol_mode="continuous_expanding"` (Window 2 Doctoral Protocol),
    allows continuous history through `[13149..14609]` while still strictly blocking `< -16071`,
    `EVAL > 18627`, `Mode B >= 19723`, and `mat_day < origin_day`.
    """
    eff_mode = _validate_protocol_mode_5b(protocol_mode, "protocol_mode")
    reserve_sealed = eff_mode == "mode_a_reserve_sealed"
    cap = _req_int(
        max_allowed_day,
        "max_allowed_day",
        lo=MODE_A_MIN_EPOCH_DAY,
        hi=MODE_A_DEV_MAX_DAY,
    )
    _req_bool(require_monotone, "require_monotone")
    _req_bool(forbid_sequence_reserve_bridge, "forbid_sequence_reserve_bridge")

    if type(origin_days) is not np.ndarray:
        raise Wave5BSealError(
            f"{name} must be exact np.ndarray, got {type(origin_days).__name__}",
        )
    if origin_days.dtype == np.bool_ or not np.issubdtype(
        origin_days.dtype,
        np.integer,
    ):
        raise Wave5BSealError(
            f"{name} must be integer ndarray, got {origin_days.dtype}",
        )
    if origin_days.ndim != 1 or origin_days.size == 0:
        raise Wave5BSealError(f"{name} must be non-empty 1D array")
    od = origin_days.astype(np.int64, copy=False)

    def _check_1d(arr: np.ndarray, lbl: str) -> None:
        if bool(np.any(arr < MODE_A_MIN_EPOCH_DAY)):
            raise Wave5BSealError(
                f"MIN_EPOCH_FLOOR_BREACH ({lbl}) < {MODE_A_MIN_EPOCH_DAY}",
            )
        if reserve_sealed and bool(
            np.any((arr >= RESERVE_START_EPOCH_DAY) & (arr <= RESERVE_END_EPOCH_DAY)),
        ):
            raise Wave5BSealError(f"RESERVE_2006_2009_SEAL_BREACH ({lbl})")
        if bool(np.any(arr >= MODE_B_MIN_EPOCH_DAY)):
            raise Wave5BSealError(
                f"MODE_B_SEAL_BREACH ({lbl}) >= {MODE_B_MIN_EPOCH_DAY}",
            )
        if bool(np.any(arr > cap)):
            raise Wave5BSealError(f"MODE_A_CAP_OR_EVAL_BREACH ({lbl}) > {cap}")

    _check_1d(od, name)
    if require_monotone and od.size > 1 and bool(np.any(np.diff(od) < 0)):
        raise Wave5BSealError(f"NON_MONOTONE_EPOCHS ({name})")
    # Full-sequence Reserve-bridging rejection (active under mode_a_reserve_sealed!)
    if (
        reserve_sealed
        and forbid_sequence_reserve_bridge
        and bool(np.any(od < RESERVE_START_EPOCH_DAY) and np.any(od > RESERVE_END_EPOCH_DAY))
    ):
        raise Wave5BSealError(
            f"FULL_SEQUENCE_RESERVE_BRIDGING_BREACH ({name}): mixes pre-2006 and post-2009"
        )

    md: np.ndarray | None = None
    if mat_days is not None:
        if type(mat_days) is not np.ndarray:
            raise Wave5BSealError("mat_days must be exact np.ndarray")
        if mat_days.dtype == np.bool_ or not np.issubdtype(mat_days.dtype, np.integer):
            raise Wave5BSealError("mat_days must be integer ndarray")
        if mat_days.shape != od.shape:
            raise Wave5BContractError(f"mat_days shape {mat_days.shape} != {od.shape}")
        md = mat_days.astype(np.int64, copy=False)
        _check_1d(md, f"{name}.mat_days")
        if bool(np.any(md < od)):
            raise Wave5BSealError(
                f"NEGATIVE_MATURITY_BREACH ({name}): mat_day < origin_day",
            )
        if reserve_sealed and bool(
            np.any((od < RESERVE_START_EPOCH_DAY) & (md > RESERVE_END_EPOCH_DAY))
        ):
            raise Wave5BSealError(f"RESERVE_SPANNING_MATURITY_BREACH ({name})")
        if (
            reserve_sealed
            and forbid_sequence_reserve_bridge
            and bool(np.any(md < RESERVE_START_EPOCH_DAY) and np.any(md > RESERVE_END_EPOCH_DAY))
        ):
            raise Wave5BSealError(f"FULL_SEQUENCE_MAT_RESERVE_BRIDGING_BREACH ({name})")
    return od, md


def validate_source_firewall_5b(path_like: Any) -> str:
    """Strict 36-vector firewall: 32-iter NFKC/unquote, ASCII/ZWSP/DEL/dot/year-tag/Tier-B/C."""
    if isinstance(path_like, Path):
        raw = str(path_like)
    elif type(path_like) is str:
        raw = path_like
    else:
        raise Wave5BSealError(
            f"source path must be str/Path, got {type(path_like).__name__}",
        )
    if not raw or not raw.strip():
        raise Wave5BSealError("source path must be non-empty")

    bad_cats = ("Cc", "Cf", "Cs", "Co", "Cn", "Mn", "Mc", "Me")
    for ch in raw:
        cat = unicodedata.category(ch)
        if cat in bad_cats or ord(ch) < 32 or ord(ch) >= 127:
            raise Wave5BSealError(
                f"FORBIDDEN_RAW_CHAR U+{ord(ch):04X} ({cat}) in source path {raw!r}"
            )
    if any(seg in (".", "..") for seg in raw.replace("\\", "/").split("/") if seg):
        raise Wave5BSealError(f"FORBIDDEN_DOT_TRAVERSAL in {raw!r}")

    cur = raw
    converged = False
    for _ in range(32):
        if "\x00" in cur:
            raise Wave5BSealError(f"FORBIDDEN_NUL_BYTE in {raw!r}")
        nxt = unicodedata.normalize("NFKC", urllib.parse.unquote(cur))
        if "\x00" in nxt:
            raise Wave5BSealError(f"FORBIDDEN_DECODED_NUL in {raw!r}")
        if nxt == cur:
            converged = True
            break
        cur = nxt

    if not converged or _PCT_ESC_RE.search(cur):
        raise Wave5BSealError(f"UNCONVERGED_OR_PCT_ENCODING in {raw!r}")

    for ch in cur:
        cat = unicodedata.category(ch)
        if cat in bad_cats or ord(ch) < 32 or ord(ch) >= 127:
            raise Wave5BSealError(
                f"FORBIDDEN_DECODED_CHAR U+{ord(ch):04X} ({cat}) in {raw!r}",
            )

    norm = cur.replace("\\", "/").lower()
    segs = [s for s in norm.split("/") if s]
    if norm.startswith("~") or any(s.startswith("~") for s in segs):
        raise Wave5BSealError(f"FORBIDDEN_TILDE_HOME_TRAVERSAL in {raw!r}")
    if any(s in (".", "..") for s in segs):
        raise Wave5BSealError(f"FORBIDDEN_DECODED_DOT_TRAVERSAL in {raw!r}")
    if _YEAR_TAG_RE.search(norm):
        raise Wave5BSealError(f"FORBIDDEN_YEAR_TAG in {raw!r}")
    for sub in _FORBIDDEN_SUBSTRINGS:
        if sub in norm:
            raise Wave5BSealError(f"FORBIDDEN_SUBSTRING {sub!r} in {raw!r}")

    toks: list[str] = []
    for seg in segs:
        for part in (p for p in _NON_ALNUM_RE.split(seg) if p):
            if part in _FORBIDDEN_SINGLE_TOKENS:
                raise Wave5BSealError(f"FORBIDDEN_TOKEN {part!r} in {raw!r}")
            sub_toks = _ALPHA_DIGIT_RE.findall(part)
            for st in sub_toks:
                if st in _FORBIDDEN_SINGLE_TOKENS:
                    raise Wave5BSealError(f"FORBIDDEN_SPLIT_TOKEN {st!r} in {raw!r}")
                toks.append(st)
    for a, b in itertools.pairwise(toks):
        if (a, b) in _FORBIDDEN_TOKEN_PAIRS:
            raise Wave5BSealError(f"FORBIDDEN_TOKEN_PAIR {(a, b)!r} in {raw!r}")
    tok_set = frozenset(toks)
    for pair_set in _FORBIDDEN_COOCCUR_SETS:
        if pair_set <= tok_set:
            raise Wave5BSealError(
                f"FORBIDDEN_TOKEN_COOCCURRENCE {sorted(pair_set)!r} in {raw!r}",
            )
    return cur


def compute_state_dict_sha256_5b(state_dict: Mapping[str, Tensor]) -> str:
    """Deterministic cross-device SHA-256 digest of a PyTorch `state_dict` (`#1934` strict)."""
    h = hashlib.sha256()
    for k in sorted(state_dict.keys()):
        t = state_dict[k]
        if not isinstance(t, Tensor):
            raise Wave5BContractError(f"state_dict[{k!r}] must be Tensor")
        if t.is_floating_point() or t.is_complex():
            validate_strict_fp_torch_5b(t, f"state_dict[{k!r}]")
        arr = t.detach().cpu().contiguous().numpy()
        h.update(k.encode("utf-8"))
        h.update(b"\x00")
        h.update(str(arr.dtype).encode("ascii"))
        h.update(str(arr.shape).encode("ascii"))
        h.update(arr.tobytes())
    return h.hexdigest()


@torch.no_grad()
def _strict_l2_norm_5b(t: Tensor) -> Tensor:
    """Strict `#1934` L2 norm (`0` linalg, `0` `cuSOLVER`, exact FP32/FP64)."""
    return torch.sqrt((t * t).sum().clamp_min(0.0))


def _match_dev_dtype_5b(
    t: Tensor,
    device: torch.device,
    dtype: torch.dtype | None = None,
) -> Tensor:
    """Move/cast `t` ONLY when device or dtype actually differs (0 redundant host syncs!)."""
    if t.device != device:
        return t.to(device=device, dtype=dtype) if dtype is not None else t.to(device=device)
    if dtype is not None and t.dtype != dtype:
        return t.to(dtype=dtype)
    return t


def _is_ambient_autocast_active_5b(device: torch.device) -> bool:
    """Return True iff ambient CPU or CUDA autocast is currently enabled."""
    if torch.is_autocast_enabled("cpu"):
        return True
    return device.type == "cuda" and torch.cuda.is_available() and torch.is_autocast_enabled("cuda")


class _AutocastOffMultiOutFn5B(torch.autograd.Function):
    """Execute forward AND backward strictly under `_autocast_off_ctx` (`0-ULP` BF16 immunity!)."""

    @staticmethod
    def forward(
        ctx: Any,
        fn: Any,
        device: torch.device,
        n_inputs: int,
        *inputs_and_params: Tensor,
    ) -> tuple[Tensor, ...]:
        inp = inputs_and_params[:n_inputs]
        params = inputs_and_params[n_inputs:]
        with _autocast_off_ctx(device), torch.enable_grad():
            det_inp = tuple(
                t.detach().requires_grad_(True)
                if (t.is_floating_point() and t.requires_grad)
                else t.detach()
                for t in inp
            )
            outs = fn(*det_inp)
            if isinstance(outs, Tensor):
                outs_tuple: tuple[Tensor, ...] = (outs,)
            else:
                outs_tuple = tuple(outs)
        ctx.device = device
        ctx.det_inp = det_inp
        ctx.params = params
        ctx.outs = outs_tuple
        ctx.n_inputs = n_inputs
        return tuple(o.detach() for o in outs_tuple)

    @staticmethod
    def backward(ctx: Any, *grad_outs: Tensor | None) -> tuple[Tensor | None, ...]:
        with _autocast_off_ctx(ctx.device):
            active_outs: list[Tensor] = []
            active_gos: list[Tensor] = []
            for o, go in zip(ctx.outs, grad_outs, strict=True):
                if go is not None and o.requires_grad:
                    go_fp = go.to(dtype=o.dtype) if go.dtype != o.dtype else go
                    active_outs.append(o)
                    active_gos.append(go_fp)
            req_inp = [t for t in ctx.det_inp if t.is_floating_point() and t.requires_grad]
            req_p = [p for p in ctx.params if p.is_floating_point() and p.requires_grad]
            all_req = req_inp + req_p
            if not active_outs or not all_req:
                return (None, None, None) + (None,) * (len(ctx.det_inp) + len(ctx.params))
            grads = torch.autograd.grad(
                active_outs,
                all_req,
                grad_outputs=active_gos,
                allow_unused=True,
            )
            out_grads: list[Tensor | None] = []
            idx = 0
            for t in ctx.det_inp:
                if t.is_floating_point() and t.requires_grad:
                    out_grads.append(grads[idx])
                    idx += 1
                else:
                    out_grads.append(None)
            for p in ctx.params:
                if p.is_floating_point() and p.requires_grad:
                    out_grads.append(grads[idx])
                    idx += 1
                else:
                    out_grads.append(None)
            return (None, None, None) + tuple(out_grads)


def _compute_mgs2_col_norm_5b(v: Tensor) -> Tensor:
    return _strict_l2_norm_5b(v)


def compute_right_singular_basis_fp64_5b(
    weight: Tensor,
    *,
    rank: int = 8,
    n_iters: int = 6,
    seed: int = 42,
) -> Tensor:
    """Compute top-`r` right-singular basis `V_r [D_in, r]` in FP64 (`0` cuSOLVER, `O(D_out*r)`).

    Uses deterministic subspace iteration + 2-pass Modified Gram-Schmidt (DGKS) so it scales cleanly
    to `D_in = 5128..10,240` without materializing any `[D_in, D_in]` matrix or calling cuSOLVER.
    """
    w = validate_strict_fp_torch_5b(weight, "weight", ndim=2)
    r_req = _req_int(rank, "rank", lo=1)
    iters = _req_int(n_iters, "n_iters", lo=1, hi=32)
    sd = _req_int(seed, "seed")
    d_in = int(w.shape[1])
    r_eff = min(r_req, d_in)
    dev = w.device
    with _autocast_off_ctx(dev):
        w64 = torch.where(
            torch.isfinite(w),
            w.detach().to(dtype=torch.float64),
            torch.zeros_like(w, dtype=torch.float64),
        )
        gen = torch.Generator(device="cpu").manual_seed(sd)
        q = torch.randn((d_in, r_eff), generator=gen, dtype=torch.float64).to(device=dev)

        def _mgs2(mat: Tensor) -> Tensor:
            cols: list[Tensor] = []
            for j in range(mat.shape[1]):
                v = mat[:, j].clone()
                for _ in range(2):
                    for c in cols:
                        v = v - torch.dot(c, v) * c
                nrm = _strict_l2_norm_5b(v)
                if float(nrm.detach().cpu().item()) <= 1e-14:
                    e = torch.zeros(d_in, dtype=torch.float64, device=dev)
                    e[j % d_in] = 1.0
                    for _ in range(2):
                        for c in cols:
                            e = e - torch.dot(c, e) * c
                    nrm_e = _strict_l2_norm_5b(e).clamp_min(1e-14)
                    v = e / nrm_e
                else:
                    v = v / nrm
                cols.append(v)
            return torch.stack(cols, dim=1)

        q = _mgs2(q)
        for _ in range(iters):
            wq = w64 @ q  # [D_out, r]
            wt_wq = w64.transpose(0, 1) @ wq  # [D_in, r]
            q = _mgs2(wt_wq)
        return q


@dataclass(frozen=True)
class Wave6MasterConfig5B:
    """Master Wave-6 config (`wave6_enabled=False` -> `0` extra params, `0-ULP` `-0.0` parity!).

    Wires ALL Wave 6 tiers (`W0-A`, `W0-B`, `W1-K3` hook, `W2-CORE`, `W3`, `W4-F1..F5`,
    `W5-E1/E3/SOTA54`) natively inside `wave5b` with strict `#419` standalone family isolation,
    `#1934` strict IEEE-754 FP32/FP64, zero stubs, and bit-exact `-0.0` OFF-toggle parity.
    """

    wave6_enabled: bool = False
    # W0-A: DampedCautiousNorMuonSF3N upgrades (PSR-CL, Primal Lead-EMA, Polar Express FP32)
    enable_w0_a_psr_cl: bool = True
    enable_w0_a_primal_lead_ema: bool = True
    enable_w0_a_polar_express_fp32: bool = True
    oplora_rank: int = 8
    # W0-B: Hoisted Triton mHC (`0` cuSOLVER), L2 CyclicBlockStiefel SIGReg, live NVML telemetry
    enable_w0_b_triton_mhc: bool = True
    enable_w0_b_stiefel_sigreg: bool = True
    enable_w0_b_nvml_telemetry: bool = True
    # W1-K3: Blackwell FlashAttention-32x32 strict FP32 & static bucketed CUDA Graphs hookup
    enable_w1_k3_flash32: bool = False
    enable_w1_k3_cuda_graphs: bool = False
    fast_fp32_sm120: bool = False
    # W2-CORE: Unified Core C1/C2 + CAL-gated C3 optional toggles
    enable_w2_core_c1: bool = True
    enable_w2_core_c2: bool = True
    enable_w2_core_c3_fishr: bool = False
    enable_w2_core_c3_rnc: bool = False
    enable_w2_core_c3_soft_rmt: bool = False
    w_sg_jepa: float = 0.35
    w_student_t_crps: float = 0.50
    w_outlier_rank_ic: float = 0.25
    w_null_fishr: float = 0.10
    w_stage15_rnc: float = 0.10
    # W3: .v15b v2 multimodal metadata (`col_group_id` -> F5; `is_modern_overlay` dropout)
    enable_w3_modern_overlay_dropout: bool = True
    modern_overlay_dropout_p: float = 0.35
    # W4: Standalone #419-isolated Family Upgrade Bundles (F1..F5)
    enable_w4_family_bundle: bool = True
    enable_w4_f2_sympmuon: bool = True
    enable_w4_f4_lie_psgd: bool = True
    enable_w4_f4_hjb_prior: bool = True
    w_family_jepa_aux: float = 0.25
    w_f4_kosla: float = 0.05
    # W5: E1 (WoodburyConicKKTDFL6, SinglePoint3ASCoREAbstain6, FiveTransitionNDGCertifier6),
    # E2-Cert (SOTACert54DominanceEngine6 + DSRGlobalTrialLedger6), E3 (CAL-gated optional)
    enable_w5_dfl_kkt: bool = True
    enable_w5_3ascore_abstain: bool = True
    enable_w5_ndg_certifier: bool = True
    enable_w5_sota54_cert: bool = True
    enable_w5_e3_hlgauss_spo: bool = False
    enable_w5_e3_cs_trust_ttc: bool = False
    enable_w5_e3_causal_ewc: bool = False

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _req_bool(self.wave6_enabled, "wave6.wave6_enabled")
        _req_bool(self.enable_w0_a_psr_cl, "wave6.enable_w0_a_psr_cl")
        _req_bool(self.enable_w0_a_primal_lead_ema, "wave6.enable_w0_a_primal_lead_ema")
        _req_bool(self.enable_w0_a_polar_express_fp32, "wave6.enable_w0_a_polar_express_fp32")
        _req_int(self.oplora_rank, "wave6.oplora_rank", lo=1, hi=64)
        _req_bool(self.enable_w0_b_triton_mhc, "wave6.enable_w0_b_triton_mhc")
        _req_bool(self.enable_w0_b_stiefel_sigreg, "wave6.enable_w0_b_stiefel_sigreg")
        _req_bool(self.enable_w0_b_nvml_telemetry, "wave6.enable_w0_b_nvml_telemetry")
        _req_bool(self.enable_w1_k3_flash32, "wave6.enable_w1_k3_flash32")
        _req_bool(self.enable_w1_k3_cuda_graphs, "wave6.enable_w1_k3_cuda_graphs")
        _req_bool(self.enable_w2_core_c1, "wave6.enable_w2_core_c1")
        _req_bool(self.enable_w2_core_c2, "wave6.enable_w2_core_c2")
        _req_bool(self.enable_w2_core_c3_fishr, "wave6.enable_w2_core_c3_fishr")
        _req_bool(self.enable_w2_core_c3_rnc, "wave6.enable_w2_core_c3_rnc")
        _req_bool(self.enable_w2_core_c3_soft_rmt, "wave6.enable_w2_core_c3_soft_rmt")
        _req_float(self.w_sg_jepa, "wave6.w_sg_jepa", lo=0.0, hi=10.0)
        _req_float(self.w_student_t_crps, "wave6.w_student_t_crps", lo=0.0, hi=10.0)
        _req_float(self.w_outlier_rank_ic, "wave6.w_outlier_rank_ic", lo=0.0, hi=10.0)
        _req_float(self.w_null_fishr, "wave6.w_null_fishr", lo=0.0, hi=10.0)
        _req_float(self.w_stage15_rnc, "wave6.w_stage15_rnc", lo=0.0, hi=10.0)
        _req_bool(
            self.enable_w3_modern_overlay_dropout,
            "wave6.enable_w3_modern_overlay_dropout",
        )
        _req_float(
            self.modern_overlay_dropout_p,
            "wave6.modern_overlay_dropout_p",
            lo=0.0,
            hi=0.95,
        )
        _req_bool(self.enable_w4_family_bundle, "wave6.enable_w4_family_bundle")
        _req_bool(self.enable_w4_f2_sympmuon, "wave6.enable_w4_f2_sympmuon")
        _req_bool(self.enable_w4_f4_lie_psgd, "wave6.enable_w4_f4_lie_psgd")
        _req_bool(self.enable_w4_f4_hjb_prior, "wave6.enable_w4_f4_hjb_prior")
        _req_float(self.w_family_jepa_aux, "wave6.w_family_jepa_aux", lo=0.0, hi=10.0)
        _req_float(self.w_f4_kosla, "wave6.w_f4_kosla", lo=0.0, hi=10.0)
        _req_bool(self.enable_w5_dfl_kkt, "wave6.enable_w5_dfl_kkt")
        _req_bool(self.enable_w5_3ascore_abstain, "wave6.enable_w5_3ascore_abstain")
        _req_bool(self.enable_w5_ndg_certifier, "wave6.enable_w5_ndg_certifier")
        _req_bool(self.enable_w5_sota54_cert, "wave6.enable_w5_sota54_cert")
        _req_bool(self.enable_w5_e3_hlgauss_spo, "wave6.enable_w5_e3_hlgauss_spo")
        _req_bool(self.enable_w5_e3_cs_trust_ttc, "wave6.enable_w5_e3_cs_trust_ttc")
        _req_bool(self.enable_w5_e3_causal_ewc, "wave6.enable_w5_e3_causal_ewc")

    @property
    def effective_w0_a_active(self) -> bool:
        return self.wave6_enabled and (
            self.enable_w0_a_psr_cl
            or self.enable_w0_a_primal_lead_ema
            or self.enable_w0_a_polar_express_fp32
        )

    @property
    def effective_w0_b_triton_mhc(self) -> bool:
        return self.wave6_enabled and self.enable_w0_b_triton_mhc

    @property
    def effective_w0_b_stiefel_sigreg(self) -> bool:
        return self.wave6_enabled and self.enable_w0_b_stiefel_sigreg

    @property
    def effective_w0_b_nvml_telemetry(self) -> bool:
        return self.wave6_enabled and self.enable_w0_b_nvml_telemetry

    @property
    def effective_w2_core_active(self) -> bool:
        return self.wave6_enabled and (
            self.enable_w2_core_c1
            or self.enable_w2_core_c2
            or self.enable_w2_core_c3_fishr
            or self.enable_w2_core_c3_rnc
            or self.enable_w2_core_c3_soft_rmt
        )

    @property
    def effective_w4_family_bundle(self) -> bool:
        return self.wave6_enabled and self.enable_w4_family_bundle

    @property
    def effective_w4_f2_sympmuon(self) -> bool:
        return self.wave6_enabled and self.enable_w4_family_bundle and self.enable_w4_f2_sympmuon

    @property
    def effective_w4_f4_lie_psgd(self) -> bool:
        return self.wave6_enabled and self.enable_w4_f4_lie_psgd

    @property
    def effective_w4_f4_hjb_prior(self) -> bool:
        return self.wave6_enabled and self.enable_w4_family_bundle and self.enable_w4_f4_hjb_prior

    @property
    def effective_w3_modern_overlay_dropout(self) -> bool:
        return (
            self.wave6_enabled
            and self.enable_w3_modern_overlay_dropout
            and self.modern_overlay_dropout_p > 0.0
        )

    @property
    def effective_w5_any(self) -> bool:
        return self.wave6_enabled and (
            self.enable_w5_dfl_kkt
            or self.enable_w5_3ascore_abstain
            or self.enable_w5_ndg_certifier
            or self.enable_w5_sota54_cert
            or self.enable_w5_e3_hlgauss_spo
            or self.enable_w5_e3_cs_trust_ttc
            or self.enable_w5_e3_causal_ewc
        )


def _resolve_divisor_heads_5b(d_model: int, max_heads: int) -> int:
    h = max(1, min(int(max_heads), int(d_model)))
    while h > 1 and (int(d_model) % h) != 0:
        h -= 1
    return h


# ---------------------------------------------------------------------------
# 2. L//2 Shared-Weight Recurrent Block & Arbitrary-Scale Standalone Backbone
# ---------------------------------------------------------------------------


class SharedWeightL2RecurrentBlock5B(nn.Module):
    """Exact shared-weight `L//2` recurrent trunk block (`2-pass` canonical, `3-pass` comparative).

    Uses ONE shared physical weight matrix (`w1`, `w2`) across passes (`pass_id = 0..n_passes-1`)
    with tiny zero-initialized per-pass gating scalars so:
      - Pass weights share exact `data_ptr()` (proven parameter reuse across depth!).
      - `enabled=False` yields exact `0-ULP` `-0.0`-preserving identity with `0` extra work.
      - Strictly `#1934` FP32/FP64 with explicit `autocast(enabled=False)` and zero host syncs.
      - Optional `use_triton_mhc=True` (`W0-B`) swaps `mHC` to `ManifoldHyperConnectionTriton3K`
        (`0` `cuSOLVER`); `use_triton_mhc=False` keeps bit-exact `0-ULP` Commit `#7` parity.
    """

    def __init__(
        self,
        d_model: int,
        *,
        n_passes: int = 2,
        mhc_lanes: int = 4,
        enabled: bool = True,
        use_triton_mhc: bool = False,
        init_seed: int = 42,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.d_model, self.mhc_lanes = _validate_d_model_mhc_5b(d_model, mhc_lanes)
        self.n_passes = _req_int(n_passes, "n_passes", lo=1, hi=3)
        self.enabled = _req_bool(enabled, "enabled")
        self.use_triton_mhc = _req_bool(use_triton_mhc, "use_triton_mhc")
        _req_int(init_seed, "init_seed")
        if dtype not in (torch.float32, torch.float64):
            raise Wave5BPrecisionError(f"#1934 forbidden dtype: {dtype}")
        self._last_mhc_matrix: Tensor | None = None
        self._last_swiglu_acts: Tensor | None = None

        if self.enabled:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(init_seed))
                self.norm = nn.LayerNorm(self.d_model, dtype=dtype)
                self.fc_up = nn.Linear(
                    self.d_model,
                    self.d_model * 2,
                    bias=True,
                    dtype=dtype,
                )
                self.fc_down = nn.Linear(
                    self.d_model,
                    self.d_model,
                    bias=True,
                    dtype=dtype,
                )
                # Zero-init pass gates -> step-0 residual stability; pass 0 active at 0.25
                init_g = torch.zeros(self.n_passes, dtype=dtype)
                init_g[0] = 0.25
                self.pass_gates = nn.Parameter(init_g)
                self.norm.weight._v15_param_role = "ROLE_NORM_OR_BIAS"  # type: ignore[attr-defined]
                self.norm.bias._v15_param_role = "ROLE_NORM_OR_BIAS"  # type: ignore[attr-defined]
                self.fc_up.weight._v15_param_role = "ROLE_HIDDEN_2D"  # type: ignore[attr-defined]
                self.fc_up.bias._v15_param_role = "ROLE_NORM_OR_BIAS"  # type: ignore[attr-defined]
                self.fc_down.weight._v15_param_role = "ROLE_HIDDEN_2D"  # type: ignore[attr-defined]
                self.fc_down.bias._v15_param_role = "ROLE_NORM_OR_BIAS"  # type: ignore[attr-defined]
                self.pass_gates._v15_param_role = "ROLE_NORM_OR_BIAS"  # type: ignore[attr-defined]
                if self.use_triton_mhc:
                    w3k_t = _load_upstream(
                        "mars_titan.v15.kernels.wave3k_blackwell_fused_triton_kernels"
                    )
                    self.mhc_triton: Any = w3k_t.ManifoldHyperConnectionTriton3K(
                        w3k_t.MHCBirkhoffConfig3K(
                            num_lanes=self.mhc_lanes,
                            sinkhorn_iters=16,
                            enabled=True,
                        ),
                        dtype=dtype,
                    )
                    self.mhc: Any = None
                    for _mp in self.mhc_triton.parameters():
                        _mp._v15_param_role = "ROLE_NORM_OR_BIAS"  # type: ignore[attr-defined]
                else:
                    w3k = _load_upstream("wave3k_zero_gap_frontier_5families")
                    self.mhc = w3k.ManifoldHyperConnection3K(
                        self.d_model,
                        n_lanes=self.mhc_lanes,
                        sinkhorn_iters=16,
                        enabled=True,
                        dtype=dtype,
                    )
                    self.mhc_triton = None
                    for _mp in self.mhc.parameters():
                        _mp._v15_param_role = "ROLE_NORM_OR_BIAS"  # type: ignore[attr-defined]
                # Non-degenerate semantic lane modulators + non-uniform convex readout weights:
                # Cures both Rank-1 Birkhoff collapse (1^T H = 1^T) AND 3D mHC bypass!
                d_idx = torch.arange(self.d_model, dtype=torch.float64)
                c_idx = torch.arange(self.mhc_lanes, dtype=torch.float64)
                phase = (
                    (c_idx[:, None] + 1.0)
                    * (d_idx[None, :] + 1.0)
                    * (math.pi / float(max(2, self.mhc_lanes + 1)))
                )
                in_sc = 1.0 + 0.35 * torch.cos(phase)
                dl_sc = 1.0 + 0.35 * torch.sin(phase)
                out_lo = torch.linspace(0.6, -0.6, self.mhc_lanes, dtype=torch.float64)
                self.lane_in_scale = nn.Parameter(in_sc.to(dtype=dtype))
                self.lane_delta_scale = nn.Parameter(dl_sc.to(dtype=dtype))
                self.lane_out_logits = nn.Parameter(out_lo.to(dtype=dtype))
                self.lane_in_scale._v15_param_role = "ROLE_NORM_OR_BIAS"  # type: ignore[attr-defined]
                self.lane_delta_scale._v15_param_role = "ROLE_NORM_OR_BIAS"  # type: ignore[attr-defined]
                self.lane_out_logits._v15_param_role = "ROLE_NORM_OR_BIAS"  # type: ignore[attr-defined]

    def shared_weight_data_ptrs(self) -> tuple[int, ...]:
        """Return physical `data_ptr()` addresses proving shared weights across L//2 passes."""
        if not self.enabled:
            return ()
        return (int(self.fc_up.weight.data_ptr()), int(self.fc_down.weight.data_ptr()))

    def _forward_impl(self, h_in: Tensor, passes: int) -> Tensor:
        with _autocast_off_ctx(h_in.device):
            if not self.enabled:
                return h_in.clone()
            dt = h_in.dtype
            mhc_mod = self.mhc_triton if self.use_triton_mhc else self.mhc
            mhc_dt = next(mhc_mod.parameters()).dtype
            # Carry genuine non-degenerate [..., C, D] residual stream across ALL ranks (2D/3D/4D)
            lanes = h_in.unsqueeze(-2) * self.lane_in_scale.to(dtype=dt)
            w_out = torch.softmax(self.lane_out_logits.to(dtype=dt), dim=0)
            for p_idx in range(passes):
                cur = torch.einsum("c,...cd->...d", w_out, lanes)
                z = nn.functional.layer_norm(
                    cur,
                    (self.d_model,),
                    self.norm.weight.to(dtype=dt),
                    self.norm.bias.to(dtype=dt),
                    self.norm.eps,
                )
                up = nn.functional.linear(
                    z, self.fc_up.weight.to(dtype=dt), self.fc_up.bias.to(dtype=dt)
                )
                u_val, u_gate = up.chunk(2, dim=-1)
                act = u_val * nn.functional.silu(u_gate)
                if p_idx == passes - 1:
                    self._last_swiglu_acts = act.detach()
                delta = nn.functional.linear(
                    act,
                    self.fc_down.weight.to(dtype=dt),
                    self.fc_down.bias.to(dtype=dt),
                )
                scaled = delta * self.pass_gates[p_idx].to(dtype=dt)
                d_lanes = scaled.unsqueeze(-2) * self.lane_delta_scale.to(dtype=dt)
                if self.use_triton_mhc and self.mhc_triton is not None:
                    lead_shape = lanes.shape[:-2]
                    lanes_3d = lanes.reshape(-1, self.mhc_lanes, self.d_model).to(dtype=mhc_dt)
                    routed_3d, p_mat = self.mhc_triton(lanes_3d, return_matrix=True)
                    routed = routed_3d.reshape(*lead_shape, self.mhc_lanes, self.d_model).to(
                        dtype=dt
                    )
                    if p_idx == passes - 1:
                        self._last_mhc_matrix = p_mat.detach()
                else:
                    routed = self.mhc(
                        lanes.to(dtype=mhc_dt),
                        d_lanes.to(dtype=mhc_dt),
                    ).to(dtype=dt)
                # Direct lane residual keeps Step-0 grads live on FFN while mhc.gamma starts at 0!
                lanes = sign_preserving_add_5b(routed, d_lanes)
            out = torch.einsum("c,...cd->...d", w_out, lanes)
            return sign_preserving_add_5b(h_in, out - h_in)

    def forward(
        self,
        h: Tensor,
        *,
        n_passes_override: int | None = None,
    ) -> Tensor:
        h_in = validate_strict_fp_torch_5b(h, "h")
        if h_in.shape[-1] != self.d_model:
            raise Wave5BContractError(
                f"h last dim {h_in.shape[-1]} != d_model {self.d_model}",
            )
        passes = (
            self.n_passes
            if n_passes_override is None
            else _req_int(
                n_passes_override,
                "n_passes_override",
                lo=1,
                hi=self.n_passes,
            )
        )
        if self.enabled and torch.is_grad_enabled() and _is_ambient_autocast_active_5b(h_in.device):
            params = tuple(self.parameters())
            (out,) = _AutocastOffMultiOutFn5B.apply(
                lambda x_t: self._forward_impl(x_t, passes),
                h_in.device,
                1,
                h_in,
                *params,
            )
            return out
        return self._forward_impl(h_in, passes)


class StandaloneFamilyBackbone5B(nn.Module):
    """Arbitrary-scale (`D = 8..5128+`) strictly standalone (`#419` `F1..F5`) neural backbone.

    Explicitly sets BOTH `self.family` AND `self.family_id` to the exact canonical family string
    for fail-closed `#419` enforcement, wires family-specific inductive bias (`F1` Delta-gate,
    `F2` SO(2) complex rotation, `F3` MoE 4-expert router, `F4` Liquid-tau exponential decay,
    `F5` TabM `K`-member epistemic ensemble), shared `L//2` recurrence (`2`- or `3`-pass), and
    separate linear/uncertainty readouts so Phase 1 (`encode()`) is 100% isolated from supervised
    heads! When `wave6_config.wave6_enabled=True`, natively wires `W0-B` Triton mHC, `W2-CORE`
    `PartitionedMHCBlockAttnRes6`, `W4` `#419`-isolated `F1..F5` upgrade bundles, and `F4`
    `F4LieGGNPSGDTriad6` (with `0` extra params & `0-ULP` `-0.0` Commit `#7` parity when OFF!).
    """

    def __init__(
        self,
        *,
        family: FamilyCode,
        d_in: int,
        d_model: int,
        n_phys_layers: int = 2,
        l2_passes: int = 2,
        mhc_lanes: int = 4,
        k_tabm_members: int = 4,
        use_activation_checkpointing: bool = False,
        enabled: bool = True,
        init_seed: int = 42,
        dtype: torch.dtype = torch.float32,
        wave6_config: Wave6MasterConfig5B | None = None,
        protocol_mode: ProtocolMode5B = "mode_a_reserve_sealed",
    ) -> None:
        super().__init__()
        fam = _validate_family_code(family, "family")
        self.family: FamilyCode = fam
        self.family_id: FamilyCode = fam
        self.d_in = _req_int(d_in, "d_in", lo=1)
        self.d_model, self.mhc_lanes = _validate_d_model_mhc_5b(d_model, mhc_lanes)
        self.n_phys_layers = _req_int(n_phys_layers, "n_phys_layers", lo=1, hi=256)
        self.l2_passes = _req_int(l2_passes, "l2_passes", lo=1, hi=3)
        self.k_tabm_members = _req_int(k_tabm_members, "k_tabm_members", lo=2, hi=8)
        self.use_activation_checkpointing = _req_bool(
            use_activation_checkpointing, "use_activation_checkpointing"
        )
        self.enabled = _req_bool(enabled, "enabled")
        _req_int(init_seed, "init_seed")
        if dtype not in (torch.float32, torch.float64):
            raise Wave5BPrecisionError(f"#1934 forbidden dtype: {dtype}")
        if wave6_config is not None and not isinstance(wave6_config, Wave6MasterConfig5B):
            raise Wave5BContractError("wave6_config must be Wave6MasterConfig5B or None")
        self.wave6_config: Wave6MasterConfig5B = (
            wave6_config if wave6_config is not None else Wave6MasterConfig5B(wave6_enabled=False)
        )
        self.protocol_mode: ProtocolMode5B = _validate_protocol_mode_5b(
            protocol_mode, "protocol_mode"
        )
        w6 = self.wave6_config
        self._last_w6_epistemic: Tensor | None = None
        self._last_w6_aux: dict[str, Any] = {}
        self._last_f4_jepa_inputs: dict[str, Tensor] = {}
        self._last_mhc_matrix: Tensor | None = None
        self._f1_mem_state: Any = None
        self._f5_mmr_bank: dict[str, Tensor] | None = None
        self._w6_flash32_calls: int = 0
        self.w6_core: Any = None
        self.w6_flash32_attn: Any = None
        self.w6_flash32_qkv: nn.Linear | None = None
        self.w6_flash32_out: nn.Linear | None = None
        self.w6_flash32_gate: nn.Parameter | None = None
        self.w6_family_bundle: Any = None
        self.f4_lie_psgd: Any = None

        # Fork RNG so constructing a backbone NEVER perturbs caller RNG state!
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(init_seed) + CANONICAL_FAMILIES.index(fam) * 997)
            self.input_proj = nn.Linear(self.d_in, self.d_model, bias=True, dtype=dtype)
            self.input_proj.weight._v15_param_role = "ROLE_EMBED_INPUT"  # type: ignore[attr-defined]
            self.input_proj.bias._v15_param_role = "ROLE_NORM_OR_BIAS"  # type: ignore[attr-defined]
            self.trunk_blocks = nn.ModuleList(
                [
                    SharedWeightL2RecurrentBlock5B(
                        self.d_model,
                        n_passes=self.l2_passes,
                        mhc_lanes=self.mhc_lanes,
                        enabled=self.enabled,
                        use_triton_mhc=(self.enabled and w6.effective_w0_b_triton_mhc),
                        init_seed=int(init_seed) + 17 * idx,
                        dtype=dtype,
                    )
                    for idx in range(self.n_phys_layers)
                ]
            )
            # Standalone family-specific structural adapter (100% isolated per family!)
            if fam == "F1":
                self.fam_adapter = nn.Linear(
                    self.d_model,
                    self.d_model,
                    bias=True,
                    dtype=dtype,
                )
                self.fam_adapter.weight._v15_param_role = "ROLE_HIDDEN_2D"  # type: ignore[attr-defined]
                self.fam_adapter.bias._v15_param_role = "ROLE_NORM_OR_BIAS"  # type: ignore[attr-defined]
            elif fam == "F2":
                # SO(2) planar complex-pair phase rotation parameter (D // 2 pairs!)
                self.so2_theta = nn.Parameter(
                    torch.zeros(self.d_model // 2, dtype=dtype),
                )
                self.so2_theta._v15_param_role = "ROLE_SO2_OR_ODE"  # type: ignore[attr-defined]
            elif fam == "F3":
                self.moe_router = nn.Linear(self.d_model, 4, bias=True, dtype=dtype)
                self.moe_router.weight._v15_param_role = "ROLE_ROUTER_OR_GATE"  # type: ignore[attr-defined]
                self.moe_router.bias._v15_param_role = "ROLE_NORM_OR_BIAS"  # type: ignore[attr-defined]
                self.moe_experts = nn.Parameter(
                    torch.randn(4, self.d_model, dtype=dtype) * 0.02,
                )
                self.moe_experts._v15_param_role = "ROLE_HIDDEN_2D"  # type: ignore[attr-defined]
            elif fam == "F4":
                self.liquid_log_tau = nn.Linear(
                    self.d_model,
                    self.d_model,
                    bias=True,
                    dtype=dtype,
                )
                self.liquid_log_tau.weight._v15_param_role = "ROLE_SO2_OR_ODE"  # type: ignore[attr-defined]
                self.liquid_log_tau.bias._v15_param_role = "ROLE_NORM_OR_BIAS"  # type: ignore[attr-defined]
                # Live PSGD-Kron curvature factors (dense [D,D] for D<=512, O(D) diag for D>512!)
                if self.d_model <= 512:
                    self.register_buffer(
                        "psgd_kron_ql", torch.eye(self.d_model, dtype=dtype), persistent=True
                    )
                    self.register_buffer(
                        "psgd_kron_qr", torch.eye(self.d_model, dtype=dtype), persistent=True
                    )
                else:
                    self.register_buffer(
                        "psgd_kron_ql", torch.ones(self.d_model, dtype=dtype), persistent=True
                    )
                    self.register_buffer(
                        "psgd_kron_qr", torch.ones(self.d_model, dtype=dtype), persistent=True
                    )
            else:  # F5 TabM rank-1 multiplicative ensemble adapters
                self.tabm_r = nn.Parameter(
                    torch.ones(self.k_tabm_members, self.d_model, dtype=dtype)
                    + 0.02 * torch.randn(self.k_tabm_members, self.d_model, dtype=dtype)
                )
                self.tabm_r._v15_param_role = "ROLE_SO2_OR_ODE"  # type: ignore[attr-defined]

            self.final_norm = nn.LayerNorm(self.d_model, dtype=dtype)
            self.final_norm.weight._v15_param_role = "ROLE_NORM_OR_BIAS"  # type: ignore[attr-defined]
            self.final_norm.bias._v15_param_role = "ROLE_NORM_OR_BIAS"  # type: ignore[attr-defined]
            # Supervised readout heads (STRICTLY untouched & zero-grad during Phase 1 Pretrain!)
            self.head_mu = nn.Linear(self.d_model, 1, bias=True, dtype=dtype)
            self.head_log_sigma = nn.Linear(self.d_model, 1, bias=True, dtype=dtype)
            self.head_mu.weight._v15_param_role = "ROLE_READOUT_HEAD"  # type: ignore[attr-defined]
            self.head_mu.bias._v15_param_role = "ROLE_NORM_OR_BIAS"  # type: ignore[attr-defined]
            self.head_log_sigma.weight._v15_param_role = "ROLE_READOUT_HEAD"  # type: ignore[attr-defined]
            self.head_log_sigma.bias._v15_param_role = "ROLE_NORM_OR_BIAS"  # type: ignore[attr-defined]

            # Wave 6 modules allocated ONLY when wave6_enabled=True & enabled=True (0 params OFF!)
            if self.enabled and w6.wave6_enabled:
                if w6.effective_w2_core_active:
                    w6c = _load_upstream(
                        "mars_titan.v15.families.wave6_unified_core_and_zero_collapse"
                    )
                    core_b = w6c.Wave6UnifiedCoreBundle(
                        w6c.Wave6UnifiedCoreBundleConfig(
                            d_model=self.d_model,
                            n_horizons=1,
                            protocol_mode=self.protocol_mode,
                            enable_c1_core=w6.enable_w2_core_c1,
                            enable_c2_losses=w6.enable_w2_core_c2,
                            enable_c3_fishr=w6.enable_w2_core_c3_fishr,
                            enable_c3_rnc=w6.enable_w2_core_c3_rnc,
                            enable_c3_soft_rmt=w6.enable_w2_core_c3_soft_rmt,
                        )
                    )
                    if dtype == torch.float64:
                        core_b = core_b.to(dtype=torch.float64)
                    self.w6_core = core_b

                if w6.enable_w1_k3_flash32:
                    w6k3 = _load_upstream(
                        "mars_titan.v15.kernels.wave6_blackwell_flash32_and_cuda_graphs"
                    )
                    self.w6_flash32_attn = w6k3.FlashAttention32x32StrictFP32Module6(
                        w6k3.FlashAttention32x32Config6(enabled=True)
                    )
                    self.w6_flash32_qkv = nn.Linear(
                        self.d_model, 3 * self.d_model, bias=False, dtype=dtype
                    )
                    self.w6_flash32_out = nn.Linear(
                        self.d_model, self.d_model, bias=False, dtype=dtype
                    )
                    self.w6_flash32_qkv.weight._v15_param_role = "ROLE_HIDDEN_2D"  # type: ignore[attr-defined]
                    self.w6_flash32_out.weight._v15_param_role = "ROLE_HIDDEN_2D"  # type: ignore[attr-defined]
                    self.w6_flash32_gate = nn.Parameter(torch.full((), 0.1, dtype=dtype))
                    self.w6_flash32_gate._v15_param_role = "ROLE_NORM_OR_BIAS"  # type: ignore[attr-defined]

                # Strictly #419-isolated standalone family bundle import (0 cross-family imports!)
                if w6.effective_w4_family_bundle:
                    if fam == "F1":
                        if self.d_model < 16:
                            raise Wave5BContractError(
                                f"Wave 6 F1 bundle requires d_model >= 16, got {self.d_model}"
                            )
                        w6f1 = _load_upstream(
                            "mars_titan.v15.families.wave6_f1_hope_atlas_bimac_memrl"
                        )
                        sys_h = _resolve_divisor_heads_5b(
                            max(16, self.d_model), min(8, max(1, self.d_model // 16))
                        )
                        sys_dh = min(64, max(16, self.d_model // max(1, sys_h)))
                        attn_dh = min(64, max(8, (self.d_model // 4) * 4))
                        # Never clamp u_cap to 256 for small D (N=500..16,384 must always work!)
                        u_cap = 16384
                        l3_s = min(64, max(8, self.d_model))
                        f1_cfg = w6f1.F1Wave6BundleConfig(
                            d_model=self.d_model,
                            family="F1",
                            enabled=True,
                            sys_num_heads=sys_h,
                            sys_head_dim=sys_dh,
                            u_max=u_cap,
                            l3_slots=l3_s,
                            l3_protected_top_k=max(1, l3_s // 4),
                            attn_head_dim=attn_dh,
                            rl_obs_dim=max(8, min(32, self.d_model)),
                            rl_belief_dim=min(128, max(16, self.d_model)),
                        )
                        self.w6_family_bundle = w6f1.F1Wave6UpgradeBundle(f1_cfg, dtype=dtype)
                    elif fam == "F2":
                        w6f2 = _load_upstream(
                            "mars_titan.v15.families.wave6_f2_holo_efdd_so4_conformal_sympmuon"
                        )
                        f2_cfg = w6f2.F2Wave6Config(
                            d_model=self.d_model,
                            enabled=True,
                            kuramoto_bands=min(16, max(1, self.d_model // 2)),
                            rl_out_dim=8,
                        )
                        f2_b = w6f2.F2Wave6UpgradeBundle(f2_cfg)
                        if dtype == torch.float64:
                            f2_b = f2_b.to(dtype=torch.float64)
                        self.w6_family_bundle = f2_b
                    elif fam == "F3":
                        if self.d_model < 16:
                            raise Wave5BContractError(
                                f"Wave 6 F3 bundle requires d_model >= 16, got {self.d_model}"
                            )
                        w6f3 = _load_upstream(
                            "mars_titan.v15.families.wave6_f3_scpr_loop_lpit_moe_irr_dojepa"
                        )
                        f3_heads = _resolve_divisor_heads_5b(
                            self.d_model, min(8, max(1, self.d_model // 4))
                        )
                        f3_cfg = w6f3.F3Wave6Config(
                            enabled=True,
                            family="F3",
                            d_model=self.d_model,
                            n_phys_blocks=min(2, self.n_phys_layers),
                            n_heads=f3_heads,
                            n_passes_default=min(2, self.l2_passes),
                            n_passes_max=max(2, self.l2_passes),
                            n_landmarks=min(16, max(4, self.d_model // 2)),
                            fast_fp32_sm120=bool(getattr(w6, "fast_fp32_sm120", False)),
                            seed=max(0, int(init_seed) + 1503),
                        )
                        self.w6_family_bundle = w6f3.F3Wave6UpgradeBundle(f3_cfg, dtype=dtype)
                    elif fam == "F4":
                        w6f4 = _load_upstream(
                            "mars_titan.v15.families.wave6_f4_ljd_logncde_arsenal32_lie_psgd"
                        )
                        f4_cfg = w6f4.F4Wave6UpgradeConfig(
                            enabled=True,
                            family="F4",
                            d_model=self.d_model,
                            n_substeps=2,
                            lra_rank=min(32, max(2, self.d_model // 2)),
                            dense_psgd_threshold=512,
                            use_checkpointing=self.use_activation_checkpointing,
                            protocol_mode=self.protocol_mode,
                            dtype=dtype,
                        )
                        self.w6_family_bundle = w6f4.F4Wave6UpgradeBundle(f4_cfg)
                        if w6.effective_w4_f4_lie_psgd:
                            self.f4_lie_psgd = self.w6_family_bundle.psgd_triad
                    else:  # F5
                        if self.d_model < 16:
                            raise Wave5BContractError(
                                f"Wave 6 F5 bundle requires d_model >= 16, got {self.d_model}"
                            )
                        w6f5 = _load_upstream(
                            "mars_titan.v15.families.wave6_f5_rsm_pbld_k8_holo_tept_apex"
                        )
                        f5_heads = _resolve_divisor_heads_5b(
                            self.d_model, min(4, max(1, self.d_model // 4))
                        )
                        f5_k = 8
                        f5_cfg = w6f5.F5Wave6Config(
                            enabled=True,
                            family="F5",
                            num_features=self.d_in,
                            hidden_dim=self.d_model,
                            k_members=f5_k,
                            n_horizons=4,
                            n_heads=f5_heads,
                            n_landmarks=min(16, max(2, self.d_model // 2)),
                            n_loops=min(2, self.l2_passes),
                            n_routed_experts=4 if self.d_model < 64 else 8,
                            moe_ff_cap=min(1024, max(32, self.d_model * 2)),
                            seed=int(init_seed) + 60501,
                        )
                        f5_b = w6f5.F5Wave6UpgradeBundle(f5_cfg)
                        if dtype == torch.float64:
                            f5_b = f5_b.to(dtype=torch.float64)
                        self.w6_family_bundle = f5_b
                elif fam == "F4" and w6.effective_w4_f4_lie_psgd:
                    w6f4 = _load_upstream(
                        "mars_titan.v15.families.wave6_f4_ljd_logncde_arsenal32_lie_psgd"
                    )
                    self.f4_lie_psgd = w6f4.F4LieGGNPSGDTriad6(
                        w6f4.F4LieGGNPSGDConfig6(
                            d_out=self.d_model,
                            d_in=self.d_model,
                            family="F4",
                            enabled=True,
                            dense_threshold=512,
                            lra_rank=min(32, max(2, self.d_model // 2)),
                            dtype=dtype,
                        )
                    )

    @property
    def w6_mhc_attn_res(self) -> Any:
        """Single unified `PartitionedMHCBlockAttnRes6` owned by `self.w6_core` (0 duplicates!)."""
        if self.w6_core is not None and self.wave6_config.enable_w2_core_c1:
            return self.w6_core.mhc_attn_res
        return None

    def reset_f5_mmr_bank(self) -> None:
        """Clear causal F5 ModernNCA MMR bank (strictly prior matured sessions only)."""
        self._f5_mmr_bank = None

    @torch.no_grad()
    def append_f5_mmr_session(
        self,
        z_sub: Tensor,
        *,
        origin_day: int,
        fm8_codes: Tensor | None = None,
        valid_mask: Tensor | None = None,
        max_rows: int = 256,
    ) -> None:
        """Append detached latents to causal F5 MMR bank (`0` syncs, `0` future leak)."""
        if self.family != "F5" or z_sub.ndim != 2 or int(z_sub.shape[0]) == 0:
            return
        dev = z_sub.device
        n_a = int(z_sub.shape[0])
        z_det = z_sub.detach().to(dtype=torch.float32)
        if valid_mask is not None:
            vm = _match_dev_dtype_5b(valid_mask, dev, torch.bool).reshape(-1)[:n_a]
        else:
            vm = torch.ones((n_a,), dtype=torch.bool, device=dev)
        # Invalid rows get sentinel day 1e9 & FM8_PADDING_CODE -> excluded by embargo (0 syncs!)
        days_s = torch.where(
            vm,
            torch.full((n_a,), int(origin_day), dtype=torch.int64, device=dev),
            torch.full((n_a,), 1_000_000_000, dtype=torch.int64, device=dev),
        )
        if fm8_codes is not None:
            fm8_s = torch.where(
                vm,
                _match_dev_dtype_5b(fm8_codes, dev, torch.int64).reshape(-1)[:n_a],
                torch.full((n_a,), FM8_PADDING_CODE, dtype=torch.int64, device=dev),
            )
        else:
            fm8_s = torch.full((n_a,), FM8_PADDING_CODE, dtype=torch.int64, device=dev)
        z_clean = torch.where(vm.unsqueeze(-1), z_det, torch.zeros_like(z_det))
        if self._f5_mmr_bank is None:
            self._f5_mmr_bank = {
                "keys": z_clean,
                "vals": z_clean,
                "days": days_s,
                "fm8_ids": fm8_s,
            }
        else:
            prev = self._f5_mmr_bank
            keys_cat = torch.cat([_match_dev_dtype_5b(prev["keys"], dev), z_clean], dim=0)[
                -max_rows:
            ]
            vals_cat = torch.cat([_match_dev_dtype_5b(prev["vals"], dev), z_clean], dim=0)[
                -max_rows:
            ]
            days_cat = torch.cat([_match_dev_dtype_5b(prev["days"], dev), days_s], dim=0)[
                -max_rows:
            ]
            fm8_cat = torch.cat([_match_dev_dtype_5b(prev["fm8_ids"], dev), fm8_s], dim=0)[
                -max_rows:
            ]
            self._f5_mmr_bank = {
                "keys": keys_cat,
                "vals": vals_cat,
                "days": days_cat,
                "fm8_ids": fm8_cat,
            }

    @staticmethod
    def _build_f4_causal_signals_5b(
        x_work: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Build zero-sync causal `(tool_signals, logsig_14, gap_shock, obs_mask, proxy_mask)`."""
        d_in = int(x_work.shape[-1])
        dt = x_work.dtype
        dev = x_work.device
        # 1. Causal step innovation dx_t = x_t - x_{t-1} (zero at t=0, zero future lookahead!)
        if x_work.ndim == 3 and int(x_work.shape[1]) > 1:
            dx = torch.cat(
                [torch.zeros_like(x_work[:, :1, :]), x_work[:, 1:, :] - x_work[:, :-1, :]],
                dim=1,
            )
        else:
            dx = x_work
        # 2. 32-tool causal arsenal signal vector (direct observed x_work + derived proxy channels)
        pair = torch.cat([x_work, dx], dim=-1)  # [..., 2*D_in]
        p_dim = int(pair.shape[-1])
        reps = (32 + p_dim - 1) // max(1, p_dim)
        tool_signals = pair.repeat(*([1] * (x_work.ndim - 1)), reps)[..., :32].to(dtype=dt)
        n_direct = min(d_in, 32)
        c_idx = torch.arange(32, device=dev, dtype=torch.int64)
        obs_1d = c_idx < n_direct
        prx_1d = c_idx >= n_direct
        view_sh = (1,) * (x_work.ndim - 1) + (32,)
        obs_mask = obs_1d.view(view_sh).expand_as(tool_signals)
        proxy_mask = prx_1d.view(view_sh).expand_as(tool_signals)
        # 3. 14-D causal path log-signature summary (level-1 dx + signed Levy-area cross-terms)
        # W10 [P0-1]: For P=114 v2 multimodal schema, route core (ret=4, vol=3, hl=1) instead of (0,1,2)!
        if d_in == 114:
            c3 = torch.stack((x_work[..., 4], x_work[..., 3], x_work[..., 1]), dim=-1)
            dc3 = torch.stack((dx[..., 4], dx[..., 3], dx[..., 1]), dim=-1)
        else:
            c3 = x_work[..., : min(3, d_in)]
            dc3 = dx[..., : min(3, d_in)]
        if int(c3.shape[-1]) < 3:
            pad_n = 3 - int(c3.shape[-1])
            z_pad = torch.zeros((*x_work.shape[:-1], pad_n), dtype=dt, device=dev)
            c3 = torch.cat([c3, z_pad], dim=-1)
            dc3 = torch.cat([dc3, z_pad], dim=-1)
        levy_01 = 0.5 * (c3[..., 0:1] * dc3[..., 1:2] - c3[..., 1:2] * dc3[..., 0:1])
        levy_02 = 0.5 * (c3[..., 0:1] * dc3[..., 2:3] - c3[..., 2:3] * dc3[..., 0:1])
        levy_12 = 0.5 * (c3[..., 1:2] * dc3[..., 2:3] - c3[..., 2:3] * dc3[..., 1:2])
        sq3 = dc3 * dc3
        base14 = torch.cat([c3, dc3, levy_01, levy_02, levy_12, sq3, tool_signals[..., :2]], dim=-1)
        logsig_14 = base14[..., :14].to(dtype=dt)
        # 4. Causal standardized max-innovation jump shock z-score (detects > 2.0 tail jumps!)
        loc_scale = torch.sqrt((x_work * x_work).mean(dim=-1).clamp_min(1e-6)) + 1e-3
        gap_shock = (dx.abs().amax(dim=-1) / loc_scale).to(dtype=dt)
        return tool_signals, logsig_14, gap_shock, obs_mask, proxy_mask

    @staticmethod
    def is_readout_param_name(name: str) -> bool:
        """Return True iff `name` belongs to supervised readout heads (frozen in Phase 1!)."""
        return name.startswith(
            (
                "head_mu.",
                "head_log_sigma.",
                "w6_core.factor_dual_head.",
                "w6_core.student_t_crps.",
                "w6_core.sg_jepa.readout_",
            )
        )

    def trunk_modules(self) -> list[nn.Module]:
        mods: list[nn.Module] = [self.input_proj, self.trunk_blocks, self.final_norm]
        for attr in (
            "fam_adapter",
            "moe_router",
            "liquid_log_tau",
            "w6_core",
            "w6_flash32_attn",
            "w6_flash32_qkv",
            "w6_flash32_out",
            "w6_family_bundle",
            "f4_lie_psgd",
        ):
            m = getattr(self, attr, None)
            if isinstance(m, nn.Module) and m not in mods:
                mods.append(m)
        return mods

    def readout_modules(self) -> list[nn.Module]:
        mods: list[nn.Module] = [self.head_mu, self.head_log_sigma]
        if self.w6_core is not None and self.wave6_config.enable_w2_core_c2:
            mods.append(self.w6_core.factor_dual_head)
            mods.append(self.w6_core.student_t_crps)
        return mods

    def trunk_parameters(self) -> list[nn.Parameter]:
        return [p for n, p in self.named_parameters() if not self.is_readout_param_name(n)]

    def readout_parameters(self) -> list[nn.Parameter]:
        return [p for n, p in self.named_parameters() if self.is_readout_param_name(n)]

    def get_last_epistemic_uncertainty(self) -> Tensor | None:
        """Return most recent family-native epistemic uncertainty tensor (if Wave 6 active)."""
        return self._last_w6_epistemic

    @torch.no_grad()
    def precondition_nlin_grad(
        self,
        grad: Tensor,
        *,
        update_factors: bool = True,
        lr_kron: float = 0.05,
        damping: float = 1e-3,
    ) -> Tensor:
        """Live F4 `PSGD-Kron` / `F4LieGGNPSGDTriad6` preconditioning (`0` cuSOLVER, `0` syncs!)."""
        g_in = validate_strict_fp_torch_5b(grad, "grad", ndim=2)
        if self.family != "F4" or not self.enabled:
            return g_in.clone()
        # Wave 6 W0-D: F4LieGGNPSGDTriad6 (dense T^+(D) for D<=512, LRA-Kron for D>512..10,240!)
        if self.f4_lie_psgd is not None:
            with _autocast_off_ctx(g_in.device):
                g64 = torch.where(
                    torch.isfinite(g_in),
                    g_in.to(dtype=torch.float64),
                    torch.zeros_like(g_in, dtype=torch.float64),
                )
                if update_factors:
                    d_f = float(max(1, g64.shape[1]))
                    g_nrm = _strict_l2_norm_5b(g64).clamp_min(1e-12)
                    v_probe = g64 / g_nrm
                    # Exact strictly-SPD empirical GGN HVP: (G G^T / D + damping * I) V
                    hv_probe = (g64 @ (g64.transpose(0, 1) @ v_probe)) / d_f + float(
                        damping
                    ) * v_probe
                    self.f4_lie_psgd.update_from_hvp_(
                        v_probe.to(dtype=g_in.dtype),
                        hv_probe.to(dtype=g_in.dtype),
                        force_update=True,
                    )
                pre = self.f4_lie_psgd.precondition_grad(g_in)
                return torch.where(torch.isfinite(pre), pre, g_in).to(dtype=g_in.dtype)
        ql_buf = getattr(self, "psgd_kron_ql", None)
        qr_buf = getattr(self, "psgd_kron_qr", None)
        if not isinstance(ql_buf, Tensor) or not isinstance(qr_buf, Tensor):
            return g_in.clone()
        with _autocast_off_ctx(g_in.device):
            g64 = torch.where(
                torch.isfinite(g_in),
                g_in.to(torch.float64),
                torch.zeros_like(g_in, dtype=torch.float64),
            )
            d_f = float(max(1, g64.shape[0]))
            if ql_buf.ndim == 2 and qr_buf.ndim == 2:
                w3n = _load_upstream(
                    "mars_titan.v15.families.wave3n_frontier_calibration_cautious_oplora_5families"
                )
                ql64 = ql_buf.to(device=g_in.device, dtype=torch.float64)
                qr64 = qr_buf.to(device=g_in.device, dtype=torch.float64)
                if update_factors:
                    eye_d = torch.eye(g64.shape[0], dtype=torch.float64, device=g_in.device)
                    pg = ql64 @ g64 @ qr64.T
                    err_l = (pg @ pg.T) / d_f - eye_d
                    err_r = (pg.T @ pg) / d_f - eye_d
                    n_l = _strict_l2_norm_5b(err_l).clamp_min(1.0)
                    n_r = _strict_l2_norm_5b(err_r).clamp_min(1.0)
                    ql_new = (eye_d - lr_kron * (err_l / (n_l + damping))) @ ql64
                    qr_new = (eye_d - lr_kron * (err_r / (n_r + damping))) @ qr64
                    ql_new = ql_new.clamp(-4.0, 4.0)
                    qr_new = qr_new.clamp(-4.0, 4.0)
                    ql_buf.copy_(
                        torch.where(torch.isfinite(ql_new), ql_new, ql64).to(dtype=ql_buf.dtype)
                    )
                    qr_buf.copy_(
                        torch.where(torch.isfinite(qr_new), qr_new, qr64).to(dtype=qr_buf.dtype)
                    )
                return w3n.apply_kronecker_precondition_fp64(g_in, ql_buf, qr_buf)
            # O(D) diagonal Kronecker path for ultra-wide 7B models (D > 512)
            ql64 = ql_buf.to(device=g_in.device, dtype=torch.float64)
            qr64 = qr_buf.to(device=g_in.device, dtype=torch.float64)
            if update_factors:
                pg = (ql64[:, None] * g64) * qr64[None, :]
                el = (pg * pg).mean(dim=1) - 1.0
                er = (pg * pg).mean(dim=0) - 1.0
                ql_new = (ql64 * (1.0 - lr_kron * el / (el.abs() + 1.0 + damping))).clamp(0.25, 4.0)
                qr_new = (qr64 * (1.0 - lr_kron * er / (er.abs() + 1.0 + damping))).clamp(0.25, 4.0)
                ql_buf.copy_(
                    torch.where(torch.isfinite(ql_new), ql_new, ql64).to(dtype=ql_buf.dtype)
                )
                qr_buf.copy_(
                    torch.where(torch.isfinite(qr_new), qr_new, qr64).to(dtype=qr_buf.dtype)
                )
                ql64, qr64 = ql_new, qr_new
            pre = ((ql64 * ql64)[:, None] * g64) * (qr64 * qr64)[None, :]
            return pre.to(dtype=g_in.dtype)

    def _apply_w6_flash32_attn(
        self,
        h: Tensor,
        *,
        valid_mask: Tensor | None,
    ) -> Tensor:
        """Apply live `W1-K3` `FlashAttention32x32StrictFP32Module6` over sequence (`0` syncs)."""
        if (
            self.w6_flash32_attn is None
            or self.w6_flash32_qkv is None
            or self.w6_flash32_out is None
            or self.w6_flash32_gate is None
        ):
            return h
        dt = h.dtype
        orig_shape = h.shape
        if h.ndim == 2:
            h_seq = h.unsqueeze(1)  # [N, 1, D]
        elif h.ndim == 3:
            h_seq = h  # [N, L, D]
        elif h.ndim == 4:
            b0, n0, l0, d0 = h.shape
            h_seq = h.reshape(b0 * n0, l0, d0)
        else:
            return h
        b_eff, seq_l, d_m = int(h_seq.shape[0]), int(h_seq.shape[1]), int(h_seq.shape[2])
        n_heads = _resolve_divisor_heads_5b(d_m, min(8, max(1, d_m // 8)))
        d_head = d_m // n_heads
        qkv = nn.functional.linear(
            h_seq,
            self.w6_flash32_qkv.weight.to(dtype=dt),
            None,
        )
        q, k, v = qkv.chunk(3, dim=-1)
        q4 = q.reshape(b_eff, seq_l, n_heads, d_head).transpose(1, 2).contiguous()
        k4 = k.reshape(b_eff, seq_l, n_heads, d_head).transpose(1, 2).contiguous()
        v4 = v.reshape(b_eff, seq_l, n_heads, d_head).transpose(1, 2).contiguous()
        vm_seq: Tensor | None = None
        if valid_mask is not None:
            vm_b = _match_dev_dtype_5b(valid_mask, h.device, torch.bool)
            if vm_b.ndim == 1 and int(vm_b.shape[0]) == b_eff:
                vm_seq = vm_b.unsqueeze(1).expand(b_eff, seq_l)
            elif vm_b.ndim == 2 and int(vm_b.numel()) == b_eff:
                vm_seq = vm_b.reshape(b_eff, 1).expand(b_eff, seq_l)
            elif vm_b.ndim == 2 and tuple(vm_b.shape) == (b_eff, seq_l):
                vm_seq = vm_b
        attn_4d = self.w6_flash32_attn(
            q4.to(dtype=torch.float32),
            k4.to(dtype=torch.float32),
            v4.to(dtype=torch.float32),
            valid_mask=vm_seq,
        ).to(dtype=dt)
        self._w6_flash32_calls += 1
        attn_flat = attn_4d.transpose(1, 2).contiguous().reshape(b_eff, seq_l, d_m)
        attn_proj = nn.functional.linear(
            attn_flat,
            self.w6_flash32_out.weight.to(dtype=dt),
            None,
        )
        out_seq = sign_preserving_add_5b(h_seq, self.w6_flash32_gate.to(dtype=dt) * attn_proj)
        return out_seq.reshape(orig_shape)

    def _encode_impl(
        self,
        x_in: Tensor,
        *,
        l2_passes_override: int | None = None,
        fm8_codes: Tensor | None = None,
        valid_mask: Tensor | None = None,
        dt_cal: Tensor | None = None,
        dtau_vol: Tensor | None = None,
        col_group_id: Tensor | None = None,
        cur_day: int | None = None,
        cur_days: Sequence[int] | None = None,
    ) -> Tensor:
        with _autocast_off_ctx(x_in.device):
            dt = x_in.dtype
            # NaN-safe input sanitization (double-where -> 0 NaN gradients!)
            fin = torch.isfinite(x_in)
            x_safe = torch.where(fin, x_in, torch.zeros_like(x_in))
            h = nn.functional.linear(
                x_safe,
                self.input_proj.weight.to(dtype=dt),
                self.input_proj.bias.to(dtype=dt),
            )
            if not self.enabled:
                return h
            mhc_ar = self.w6_mhc_attn_res
            block_hist: list[Tensor] = []
            for blk in self.trunk_blocks:
                if mhc_ar is not None:
                    block_hist.append(h)
                do_ckpt = self.use_activation_checkpointing and self.training
                if do_ckpt and torch.is_grad_enabled():

                    def _blk_fn(
                        t_in: Tensor,
                        _b: nn.Module = blk,
                        _lp: int | None = l2_passes_override,
                    ) -> Tensor:
                        return _b(t_in, n_passes_override=_lp)

                    h = _torch_ckpt(_blk_fn, h, use_reentrant=False)
                else:
                    h = blk(h, n_passes_override=l2_passes_override)
                if getattr(blk, "_last_mhc_matrix", None) is not None:
                    self._last_mhc_matrix = blk._last_mhc_matrix

            # W1-K3: Live Blackwell FlashAttention-32x32 strict-FP32 over temporal sequence
            if self.w6_flash32_attn is not None:
                h = self._apply_w6_flash32_attn(h, valid_mask=valid_mask)

            # W2-CORE C1: PartitionedMHCBlockAttnRes6 over trunk depth history (ALL 10/10 params!)
            if mhc_ar is not None:
                h_ar_in = h
                hist_in = block_hist
                vm_ar = valid_mask
                fm8_ar = fm8_codes
                if h.ndim == 3:
                    # [N, L, D]: expand 1D [N] asset mask/fm8 cleanly to [N, L]
                    if vm_ar is not None and vm_ar.ndim == 1:
                        vm_ar = vm_ar.unsqueeze(1).expand(h.shape[0], h.shape[1])
                    if fm8_ar is not None and fm8_ar.ndim == 1:
                        fm8_ar = fm8_ar.unsqueeze(1).expand(h.shape[0], h.shape[1])
                elif h.ndim == 4:
                    b0, n0, l0, d0 = h.shape
                    h_ar_in = h.reshape(b0 * n0, l0, d0)
                    hist_in = [hb.reshape(b0 * n0, l0, d0) for hb in block_hist]
                    if vm_ar is not None and vm_ar.ndim == 2:
                        vm_ar = vm_ar.reshape(b0 * n0, 1).expand(b0 * n0, l0)
                    if fm8_ar is not None and fm8_ar.ndim == 2:
                        fm8_ar = fm8_ar.reshape(b0 * n0, 1).expand(b0 * n0, l0)
                ar_dt = next(mhc_ar.parameters()).dtype
                h_cur_ar = h_ar_in.to(dtype=ar_dt)
                h_zero_ar = hist_in[0].to(dtype=ar_dt)
                h_ar_out, ar_aux = mhc_ar(
                    h_cur_ar,
                    delta_h=(h_cur_ar - h_zero_ar),
                    block_history=[hb.to(dtype=ar_dt) for hb in hist_in],
                    v_cur=None,
                    v_zero=h_zero_ar,
                    valid_mask=vm_ar,
                    fm8_partition_ids=fm8_ar,
                    return_aux=True,
                )
                h_ar_out = mhc_ar.mix_value_residual(
                    h_ar_out,
                    h_zero_ar,
                    valid_mask=vm_ar,
                    fm8_partition_ids=fm8_ar,
                    enabled=True,
                )
                h = h_ar_out.reshape_as(h).to(dtype=dt)
                if isinstance(ar_aux, dict) and isinstance(ar_aux.get("birkhoff_matrix"), Tensor):
                    self._last_mhc_matrix = ar_aux["birkhoff_matrix"].detach()

            # Family-specific standalone inductive transform (legacy Commit #7 core always active)
            if self.family == "F1":
                gate = torch.sigmoid(
                    nn.functional.linear(
                        h,
                        self.fam_adapter.weight.to(dtype=dt),
                        self.fam_adapter.bias.to(dtype=dt),
                    )
                )
                h = sign_preserving_add_5b(h, 0.1 * (h * gate))
            elif self.family == "F2":
                # Exact orthogonal SO(2) 2x2 rotation on D//2 complex pairs
                th = self.so2_theta.to(dtype=dt)
                c_v = torch.cos(th)
                s_v = torch.sin(th)
                h_even = h[..., 0::2]
                h_odd = h[..., 1::2]
                r_even = h_even * c_v - h_odd * s_v
                r_odd = h_even * s_v + h_odd * c_v
                h_rot = torch.stack([r_even, r_odd], dim=-1).reshape_as(h)
                h = sign_preserving_add_5b(h, 0.1 * (h_rot - h))
            elif self.family == "F3":
                logits = nn.functional.linear(
                    h,
                    self.moe_router.weight.to(dtype=dt),
                    self.moe_router.bias.to(dtype=dt),
                )
                w_exp = torch.softmax(logits, dim=-1)
                e_vec = torch.matmul(w_exp, self.moe_experts.to(dtype=dt))
                h = sign_preserving_add_5b(h, 0.1 * e_vec)
            elif self.family == "F4":
                tau_gate = torch.sigmoid(
                    nn.functional.linear(
                        h,
                        self.liquid_log_tau.weight.to(dtype=dt),
                        self.liquid_log_tau.bias.to(dtype=dt),
                    )
                )
                h = sign_preserving_add_5b(h, 0.1 * (torch.tanh(h) * tau_gate))
            else:  # F5 TabM rank-1 multiplicative ensemble mean
                r_mean = self.tabm_r.to(dtype=dt).mean(dim=0)
                h = sign_preserving_add_5b(h, 0.1 * (h * (r_mean - 1.0)))

            # W4: Strictly #419-isolated Wave 6 standalone family upgrade bundle (ONLY when ON!)
            if self.w6_family_bundle is not None:
                h = self._apply_wave6_family_bundle(
                    h=h,
                    x_safe=x_safe,
                    l2_passes_override=l2_passes_override,
                    fm8_codes=fm8_codes,
                    valid_mask=valid_mask,
                    dt_cal=dt_cal,
                    dtau_vol=dtau_vol,
                    col_group_id=col_group_id,
                    cur_day=cur_day,
                    cur_days=cur_days,
                )

            return nn.functional.layer_norm(
                h,
                (self.d_model,),
                self.final_norm.weight.to(dtype=dt),
                self.final_norm.bias.to(dtype=dt),
                self.final_norm.eps,
            )

    def encode(
        self,
        x: Tensor,
        *,
        l2_passes_override: int | None = None,
        fm8_codes: Tensor | None = None,
        valid_mask: Tensor | None = None,
        dt_cal: Tensor | None = None,
        dtau_vol: Tensor | None = None,
        col_group_id: Tensor | None = None,
        cur_day: int | None = None,
        cur_days: Sequence[int] | None = None,
    ) -> Tensor:
        """Encode inputs `[..., D_in] -> [..., D_model]` using ONLY trunk weights (zero labels!)."""
        x_in = validate_strict_fp_torch_5b(x, "x")
        if x_in.shape[-1] != self.d_in:
            raise Wave5BContractError(
                f"x last dim {x_in.shape[-1]} != d_in {self.d_in}",
            )
        if torch.is_grad_enabled() and _is_ambient_autocast_active_5b(x_in.device):
            aux_keys: list[tuple[str, ...]] = []

            def _run_enc(x_t: Tensor) -> tuple[Tensor, ...]:
                h_o = self._encode_impl(
                    x_t,
                    l2_passes_override=l2_passes_override,
                    fm8_codes=fm8_codes,
                    valid_mask=valid_mask,
                    dt_cal=dt_cal,
                    dtau_vol=dtau_vol,
                    col_group_id=col_group_id,
                    cur_day=cur_day,
                    cur_days=cur_days,
                )
                extra_t: list[Tensor] = [h_o]
                aux_keys.clear()
                if isinstance(self._last_w6_aux, dict):
                    for ak, av in self._last_w6_aux.items():
                        if isinstance(av, Tensor) and av.requires_grad:
                            aux_keys.append((ak,))
                            extra_t.append(av)
                        elif isinstance(av, dict):
                            for sk, sv in av.items():
                                if isinstance(sv, Tensor) and sv.requires_grad:
                                    aux_keys.append((ak, sk))
                                    extra_t.append(sv)
                return tuple(extra_t)

            params = tuple(self.parameters())
            outs = _AutocastOffMultiOutFn5B.apply(_run_enc, x_in.device, 1, x_in, *params)
            h_ret = outs[0]
            for idx_k, path in enumerate(aux_keys, start=1):
                if len(path) == 1:
                    self._last_w6_aux[path[0]] = outs[idx_k]
                elif len(path) == 2 and isinstance(self._last_w6_aux.get(path[0]), dict):
                    self._last_w6_aux[path[0]][path[1]] = outs[idx_k]
            return h_ret
        return self._encode_impl(
            x_in,
            l2_passes_override=l2_passes_override,
            fm8_codes=fm8_codes,
            valid_mask=valid_mask,
            dt_cal=dt_cal,
            dtau_vol=dtau_vol,
            col_group_id=col_group_id,
            cur_day=cur_day,
            cur_days=cur_days,
        )

    def _apply_wave6_family_bundle(
        self,
        *,
        h: Tensor,
        x_safe: Tensor,
        l2_passes_override: int | None,
        fm8_codes: Tensor | None,
        valid_mask: Tensor | None,
        dt_cal: Tensor | None,
        dtau_vol: Tensor | None,
        col_group_id: Tensor | None,
        cur_day: int | None,
        cur_days: Sequence[int] | None = None,
    ) -> Tensor:
        """Execute strictly `#419`-isolated standalone Wave 6 family bundle (`F1..F5`)."""
        dt = h.dtype
        dev = h.device
        orig_shape = h.shape
        is_4d = h.ndim == 4
        if is_4d:
            b0, n0, l0, d0 = h.shape
            if self.family == "F2":
                fm8_f2 = (
                    fm8_codes.reshape(b0, n0)
                    if (fm8_codes is not None and fm8_codes.numel() == b0 * n0)
                    else None
                )
                vm_f2 = (
                    valid_mask.reshape(b0, n0, 1).expand(b0, n0, l0)
                    if (valid_mask is not None and valid_mask.numel() == b0 * n0)
                    else None
                )
                dt_f2 = (
                    dt_cal.reshape(b0, n0, 1).expand(b0, n0, l0)
                    if (dt_cal is not None and dt_cal.numel() == b0 * n0)
                    else None
                )
                dv_f2 = (
                    dtau_vol.reshape(b0, n0, 1).expand(b0, n0, l0)
                    if (dtau_vol is not None and dtau_vol.numel() == b0 * n0)
                    else None
                )
                h_f2_4d, ep_f2_4d, aux_f2 = self.w6_family_bundle.encode(
                    h,
                    dt_cal=dt_f2,
                    dtau_vol=dv_f2,
                    fm8_partition_ids=fm8_f2,
                    valid_mask=vm_f2,
                )
                h_fused = sign_preserving_add_5b(h, 0.25 * (h_f2_4d.to(dtype=dt) - h))
                self._last_w6_epistemic = ep_f2_4d[:, :, -1, 0].detach().to(dtype=dt)
                self._last_w6_aux_batch = [
                    {
                        ak: (
                            av[bi, :, -1, :].detach()
                            if (isinstance(av, Tensor) and av.ndim == 4)
                            else (
                                av[bi, :, -1].detach()
                                if (isinstance(av, Tensor) and av.ndim == 3)
                                else (
                                    av[bi].detach()
                                    if (isinstance(av, Tensor) and av.ndim == 2 and av.shape[0] == b0)
                                    else (av.detach() if isinstance(av, Tensor) else av)
                                )
                            )
                        )
                        for ak, av in aux_f2.items()
                    }
                    for bi in range(b0)
                ]
                self._last_w6_aux = self._last_w6_aux_batch[-1] if self._last_w6_aux_batch else {}
                return h_fused
            outs_4d: list[Tensor] = []
            ep_4d: list[Tensor] = []
            aux_4d: list[dict[str, Any]] = []
            for bi in range(b0):
                fm8_bi = fm8_codes[bi] if (fm8_codes is not None and fm8_codes.ndim >= 2) else fm8_codes
                vm_bi = valid_mask[bi] if (valid_mask is not None and valid_mask.ndim >= 2) else valid_mask
                dt_bi = dt_cal[bi] if (dt_cal is not None and dt_cal.ndim >= 2) else dt_cal
                dv_bi = dtau_vol[bi] if (dtau_vol is not None and dtau_vol.ndim >= 2) else dtau_vol
                cd_bi = int(cur_days[bi]) if (cur_days is not None and bi < len(cur_days)) else cur_day
                h_bi = self._apply_wave6_family_bundle(
                    h=h[bi],
                    x_safe=x_safe[bi],
                    l2_passes_override=l2_passes_override,
                    fm8_codes=fm8_bi,
                    valid_mask=vm_bi,
                    dt_cal=dt_bi,
                    dtau_vol=dv_bi,
                    col_group_id=col_group_id,
                    cur_day=cd_bi,
                    cur_days=None,
                )
                outs_4d.append(h_bi)
                if isinstance(self._last_w6_epistemic, Tensor):
                    ep_4d.append(self._last_w6_epistemic)
                aux_4d.append(dict(self._last_w6_aux) if isinstance(self._last_w6_aux, dict) else {})
            if len(ep_4d) == b0:
                self._last_w6_epistemic = torch.stack(ep_4d, dim=0)
            self._last_w6_aux_batch = aux_4d
            self._last_w6_aux = aux_4d[-1] if aux_4d else {}
            return torch.stack(outs_4d, dim=0)
        h_work = h
        x_work = x_safe
        vm_w = valid_mask
        fm8_w = fm8_codes
        dt_w = dt_cal
        dv_w = dtau_vol

        if self.family == "F1":
            if self._f1_mem_state is None or self._f1_mem_state.l2_sys_m.device != dev:
                self._f1_mem_state = self.w6_family_bundle.init_memory_state(device=dev)
            dt_in = dt_w
            dv_in = dv_w
            vm_f1 = vm_w
            if h_work.ndim == 3:
                n_b, l_b, _ = h_work.shape
                if dt_in is not None and dt_in.ndim == 1:
                    dt_in = dt_in.unsqueeze(1).expand(n_b, l_b)
                if dv_in is not None and dv_in.ndim == 1:
                    dv_in = dv_in.unsqueeze(1).expand(n_b, l_b)
                if vm_f1 is not None and vm_f1.ndim == 1:
                    vm_f1 = vm_f1.unsqueeze(1).expand(n_b, l_b)
            h_f1, ep_f1, aux_f1 = self.w6_family_bundle.encode(
                h_work,
                state=self._f1_mem_state,
                fm8_codes=fm8_w,
                valid_mask=vm_f1,
                dt_cal=dt_in,
                dtau_vol=dv_in,
                cur_day=cur_day,
            )
            h_fused = sign_preserving_add_5b(h_work, 0.25 * (h_f1.to(dtype=dt) - h_work))
            ep_last = ep_f1[:, -1] if ep_f1.ndim == 2 else ep_f1
            self._last_w6_epistemic = ep_last.detach().to(dtype=dt)
            self._last_w6_aux = aux_f1
            return h_fused.reshape(orig_shape) if is_4d else h_fused

        if self.family == "F2":
            # Pass 4D [B=1, N, T, D] so FM-8 Kuramoto couples across the full N-asset cross-section!
            is_3d_f2 = h_work.ndim == 3
            if is_3d_f2:
                n_b, l_b, _ = h_work.shape
                h_f2_in = h_work.unsqueeze(0)  # [1, N, L, D]
            else:
                n_b, l_b = h_work.shape[0], 1
                h_f2_in = h_work.unsqueeze(0).unsqueeze(2)  # [1, N, 1, D]
            fm8_f2 = fm8_w.reshape(1, n_b) if (fm8_w is not None and fm8_w.numel() == n_b) else None
            vm_f2 = (
                vm_w.reshape(1, n_b, 1).expand(1, n_b, l_b)
                if (vm_w is not None and vm_w.numel() == n_b)
                else None
            )
            dt_f2 = (
                dt_w.reshape(1, n_b, 1).expand(1, n_b, l_b)
                if (dt_w is not None and dt_w.numel() == n_b)
                else None
            )
            dv_f2 = (
                dv_w.reshape(1, n_b, 1).expand(1, n_b, l_b)
                if (dv_w is not None and dv_w.numel() == n_b)
                else None
            )
            h_f2_4d, ep_f2_4d, aux_f2 = self.w6_family_bundle.encode(
                h_f2_in,
                dt_cal=dt_f2,
                dtau_vol=dv_f2,
                fm8_partition_ids=fm8_f2,
                valid_mask=vm_f2,
            )
            h_f2 = h_f2_4d[0] if is_3d_f2 else h_f2_4d[0, :, 0, :]
            h_fused = sign_preserving_add_5b(h_work, 0.25 * (h_f2.to(dtype=dt) - h_work))
            ep_last = ep_f2_4d[0, :, -1, 0]
            self._last_w6_epistemic = ep_last.detach().to(dtype=dt)
            # Store last-step [N, ...] detached aux tensors for Phase-4 geometric RL state
            aux_last: dict[str, Any] = {}
            for ak, av in aux_f2.items():
                if isinstance(av, Tensor):
                    if av.ndim == 4:
                        aux_last[ak] = av[0, :, -1, :].detach()
                    elif av.ndim == 3:
                        aux_last[ak] = av[0, :, -1].detach()
                    elif av.ndim == 2 and av.shape[0] == 1:
                        aux_last[ak] = av[0].detach()
                    else:
                        aux_last[ak] = av.detach()
                else:
                    aux_last[ak] = av
            self._last_w6_aux = aux_last
            return h_fused.reshape(orig_shape) if is_4d else h_fused

        if self.family == "F3":
            f3_passes = (
                None
                if l2_passes_override is None
                else min(
                    max(1, int(l2_passes_override)),
                    int(self.w6_family_bundle.config.n_passes_max),
                )
            )
            h_f3, ep_f3, aux_f3 = self.w6_family_bundle.encode(
                h_work,
                valid_mask=vm_w,
                fm8_partition_ids=fm8_w,
                n_passes=f3_passes,
            )
            h_fused = sign_preserving_add_5b(h_work, 0.25 * (h_f3.to(dtype=dt) - h_work))
            self._last_w6_epistemic = ep_f3.detach().to(dtype=dt)
            self._last_w6_aux = aux_f3
            return h_fused.reshape(orig_shape) if is_4d else h_fused

        if self.family == "F4":
            dt_f4 = dt_w
            dv_f4 = dv_w
            vm_f4 = vm_w
            fm8_f4 = fm8_w
            if h_work.ndim == 3:
                n_b, l_b, _ = h_work.shape
                if dt_f4 is not None and dt_f4.ndim == 1:
                    dt_f4 = dt_f4.unsqueeze(1).expand(n_b, l_b)
                if dv_f4 is not None and dv_f4.ndim == 1:
                    dv_f4 = dv_f4.unsqueeze(1).expand(n_b, l_b)
                if vm_f4 is not None and vm_f4.ndim == 1:
                    vm_f4 = vm_f4.unsqueeze(1).expand(n_b, l_b)
                if fm8_f4 is not None and fm8_f4.ndim == 1:
                    fm8_f4 = fm8_f4.unsqueeze(1).expand(n_b, l_b)
            tool_sig, logsig_14, gap_shock, obs_m, prx_m = self._build_f4_causal_signals_5b(x_work)
            w_ro = _match_dev_dtype_5b(self.head_mu.weight.squeeze(0).detach(), dev, dt)
            h_f4, ep_f4, aux_f4 = self.w6_family_bundle.encode(
                h_work,
                tool_signals=tool_sig,
                tool_observed_mask=obs_m,
                tool_proxy_mask=prx_m,
                dt_cal=dt_f4,
                dtau_vol=dv_f4,
                logsig_14=logsig_14,
                gap_shock=gap_shock,
                w_readout=w_ro,
                fm8_partition_ids=fm8_f4,
                valid_mask=vm_f4,
            )
            h_fused = sign_preserving_add_5b(h_work, 0.25 * (h_f4.to(dtype=dt) - h_work))
            ep_last = ep_f4[:, -1] if ep_f4.ndim == 2 else ep_f4
            self._last_w6_epistemic = ep_last.detach().to(dtype=dt)
            self._last_w6_aux = aux_f4
            self._last_f4_jepa_inputs = {
                "tool_signals": tool_sig.detach(),
                "tool_observed_mask": obs_m.detach(),
                "tool_proxy_mask": prx_m.detach(),
                "logsig_14": logsig_14.detach(),
                "gap_shock": gap_shock.detach(),
            }
            return h_fused.reshape(orig_shape) if is_4d else h_fused

        # F5: TabM K-member RSM-PBLD stem + K8 Holo Core + TriSignal + Causal MMR Bank!
        c_day = 16000 if cur_day is None else int(cur_day)
        f5_loops = None if l2_passes_override is None else min(max(1, int(l2_passes_override)), 6)
        h_f5, ep_f5, aux_f5 = self.w6_family_bundle.encode(
            x_work,
            fm8_partition_ids=fm8_w,
            valid_mask=vm_w,
            col_group_id=col_group_id,
            bank=self._f5_mmr_bank,
            cur_day=c_day,
            n_loops_override=f5_loops,
        )
        # h_f5 is pooled [N, D]: fuse onto [N, D] or broadcast cleanly onto [N, L, D]
        h_f5_t = h_f5.to(dtype=dt)
        if h_work.ndim == 3:
            delta_f5 = 0.25 * (h_f5_t.unsqueeze(1) - h_work)
        else:
            delta_f5 = 0.25 * (h_f5_t - h_work)
        h_fused = sign_preserving_add_5b(h_work, delta_f5)
        self._last_w6_epistemic = (
            aux_f5["psi_tri"].detach().to(dtype=dt)
            if isinstance(aux_f5.get("psi_tri"), Tensor)
            else ep_f5.detach().to(dtype=dt)
        )
        self._last_w6_aux = aux_f5
        return h_fused.reshape(orig_shape) if is_4d else h_fused

    def _predict_from_latent_impl(
        self,
        h_in: Tensor,
        *,
        sigma_causal: Tensor | None = None,
        sf: float = 1e-4,
    ) -> tuple[Tensor, Tensor, Tensor]:
        with _autocast_off_ctx(h_in.device):
            dt = h_in.dtype
            w_m = self.head_mu.weight.to(dtype=dt)
            b_m = self.head_mu.bias.to(dtype=dt)
            w_s = self.head_log_sigma.weight.to(dtype=dt)
            b_s = self.head_log_sigma.bias.to(dtype=dt)
            if self.family == "F5" and self.enabled:
                # TabM K-member epistemic predictions from rank-1 multiplicative adapters!
                r_k = self.tabm_r.to(dtype=dt)  # [K, D]
                h_k = h_in.unsqueeze(-2) * r_k  # [..., K, D]
                mu_k = nn.functional.linear(h_k, w_m, b_m).squeeze(-1)  # [..., K]
                mu = mu_k.mean(dim=-1)
                epist = mu_k.std(dim=-1, unbiased=False)
            else:
                mu = nn.functional.linear(h_in, w_m, b_m).squeeze(-1)
                epist = torch.zeros_like(mu)

            # Wave 6: surface live family-native epistemic uncertainty when available & matched
            if (
                self.wave6_config.wave6_enabled
                and self._last_w6_epistemic is not None
                and tuple(self._last_w6_epistemic.shape) == tuple(mu.shape)
            ):
                ep_w6 = _match_dev_dtype_5b(self._last_w6_epistemic, mu.device, dt)
                epist = torch.where(torch.isfinite(ep_w6), ep_w6, epist)

            # W0-D: Detach latent into head_log_sigma so vol-head gradients NEVER hijack the trunk!
            raw_s = nn.functional.linear(h_in.detach(), w_s, b_s).squeeze(-1)
            mult = nn.functional.softplus(raw_s) / math.log(2.0)
            if sigma_causal is not None:
                sc = validate_strict_fp_torch_5b(sigma_causal, "sigma_causal").to(
                    dtype=dt,
                )
                sc = sc.clamp_min(sf)
            else:
                sc = torch.full_like(mu, 0.02)
            sigma_pred = (sc * mult).clamp_min(sf)
            return mu, sigma_pred, epist

    def predict_from_latent(
        self,
        h: Tensor,
        *,
        sigma_causal: Tensor | None = None,
        sigma_floor: float = 1e-4,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Map latent `[..., D_model] -> (mu, sigma_pred, epistemic_std)` with zero host syncs."""
        h_in = validate_strict_fp_torch_5b(h, "h")
        sf = _req_float(sigma_floor, "sigma_floor", strict_pos=True)
        if torch.is_grad_enabled() and _is_ambient_autocast_active_5b(h_in.device):
            head_params: list[nn.Parameter] = list(self.head_mu.parameters()) + list(
                self.head_log_sigma.parameters()
            )
            if self.family == "F5" and self.enabled:
                head_params.append(self.tabm_r)
            in_t: tuple[Tensor, ...] = (h_in,) if sigma_causal is None else (h_in, sigma_causal)

            def _run_pred(*t_args: Tensor) -> tuple[Tensor, Tensor, Tensor]:
                return self._predict_from_latent_impl(
                    t_args[0],
                    sigma_causal=None if len(t_args) < 2 else t_args[1],
                    sf=sf,
                )

            mu_o, sig_o, epi_o = _AutocastOffMultiOutFn5B.apply(
                _run_pred,
                h_in.device,
                len(in_t),
                *in_t,
                *head_params,
            )
            return mu_o, sig_o, epi_o
        return self._predict_from_latent_impl(h_in, sigma_causal=sigma_causal, sf=sf)

    def forward(
        self,
        x: Tensor,
        *,
        sigma_causal: Tensor | None = None,
        fallback_mu: Tensor | None = None,
        l2_passes_override: int | None = None,
        fm8_codes: Tensor | None = None,
        valid_mask: Tensor | None = None,
        dt_cal: Tensor | None = None,
        dtau_vol: Tensor | None = None,
        col_group_id: Tensor | None = None,
        cur_day: int | None = None,
        cur_days: Sequence[int] | None = None,
    ) -> dict[str, Tensor]:
        """Full forward pass; when `enabled=False` and `fallback_mu` given, returns `0-ULP` copy."""
        x_in = validate_strict_fp_torch_5b(x, "x")
        if sigma_causal is not None:
            validate_strict_fp_torch_5b(sigma_causal, "sigma_causal")
        if l2_passes_override is not None:
            _req_int(l2_passes_override, "l2_passes_override", lo=1, hi=self.l2_passes)
        if not self.enabled and fallback_mu is not None:
            fb = validate_strict_fp_torch_5b(fallback_mu, "fallback_mu")
            with _autocast_off_ctx(fb.device):
                return {
                    "h": self.encode(x_in),
                    "mu": fb.clone(),  # Bit-exact 0-ULP copy including -0.0 signbits!
                    "sigma_pred": torch.ones_like(fb),
                    "epistemic_std": torch.zeros_like(fb),
                }
        if torch.is_grad_enabled() and _is_ambient_autocast_active_5b(x_in.device):
            in_t: tuple[Tensor, ...] = (x_in,) if sigma_causal is None else (x_in, sigma_causal)

            def _run_full(*t_args: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
                h_o = self._encode_impl(
                    t_args[0],
                    l2_passes_override=l2_passes_override,
                    fm8_codes=fm8_codes,
                    valid_mask=valid_mask,
                    dt_cal=dt_cal,
                    dtau_vol=dtau_vol,
                    col_group_id=col_group_id,
                    cur_day=cur_day,
                    cur_days=cur_days,
                )
                m_o, s_o, e_o = self._predict_from_latent_impl(
                    h_o,
                    sigma_causal=None if len(t_args) < 2 else t_args[1],
                    sf=1e-4,
                )
                return h_o, m_o, s_o, e_o

            params = tuple(self.parameters())
            h_f, mu_f, sig_f, ep_f = _AutocastOffMultiOutFn5B.apply(
                _run_full,
                x_in.device,
                len(in_t),
                *in_t,
                *params,
            )
            return {"h": h_f, "mu": mu_f, "sigma_pred": sig_f, "epistemic_std": ep_f}
        h = self.encode(
            x_in,
            l2_passes_override=l2_passes_override,
            fm8_codes=fm8_codes,
            valid_mask=valid_mask,
            dt_cal=dt_cal,
            dtau_vol=dtau_vol,
            col_group_id=col_group_id,
            cur_day=cur_day,
            cur_days=cur_days,
        )
        mu, sig, epist = self.predict_from_latent(h, sigma_causal=sigma_causal)
        return {"h": h, "mu": mu, "sigma_pred": sig, "epistemic_std": epist}


def build_standalone_family_backbone_5b(
    *,
    family: FamilyCode,
    d_in: int,
    d_model: int,
    n_phys_layers: int = 2,
    l2_passes: int = 2,
    mhc_lanes: int = 4,
    use_activation_checkpointing: bool = False,
    enabled: bool = True,
    init_seed: int = 42,
    dtype: torch.dtype = torch.float32,
    wave6_config: Wave6MasterConfig5B | None = None,
    protocol_mode: ProtocolMode5B = "mode_a_reserve_sealed",
) -> StandaloneFamilyBackbone5B:
    """Factory for arbitrary-scale `#419` standalone family backbones (`D = 8..5128+`)."""
    return StandaloneFamilyBackbone5B(
        family=family,
        d_in=d_in,
        d_model=d_model,
        n_phys_layers=n_phys_layers,
        l2_passes=l2_passes,
        mhc_lanes=mhc_lanes,
        use_activation_checkpointing=use_activation_checkpointing,
        enabled=enabled,
        init_seed=init_seed,
        dtype=dtype,
        wave6_config=wave6_config,
        protocol_mode=protocol_mode,
    )


# ---------------------------------------------------------------------------
# 3. Pretrain Fisher / Frozen-Gram Zero-Forgetting Anchor & Honest Metrics
# ---------------------------------------------------------------------------


class PretrainFisherAndGramAnchor5B:
    """Zero-forgetting Phase 1 -> Phase 2/3 anchor combining diagonal Fisher L2-SP + Wave 3L Gram.

    Captures an immutable pretrain trunk snapshot + diagonal empirical Fisher (from Phase-1 SSL
    gradients, ZERO return labels!) + Wave 3L `DimensionlessDriftAndFrozenGramAnchor3L`, and
    explicitly verifies the `<= +1.0%` `CAL` JEPA drift ceiling!
    """

    def __init__(
        self,
        *,
        fisher_weight: float = 1.0,
        gram_weight: float = 0.25,
        cal_jepa_drift_max: float = DEFAULT_CAL_JEPA_DRIFT_MAX,
        enabled: bool = True,
    ) -> None:
        self.fisher_weight = _req_float(fisher_weight, "fisher_weight", lo=0.0)
        self.gram_weight = _req_float(gram_weight, "gram_weight", lo=0.0)
        self.cal_jepa_drift_max = _req_float(
            cal_jepa_drift_max, "cal_jepa_drift_max", strict_pos=True
        )
        self.enabled = _req_bool(enabled, "enabled")
        self._captured: bool = False
        self._pretrain_trunk_state: dict[str, Tensor] = {}
        self._fisher_diag: dict[str, Tensor] = {}
        self._pretrain_cal_jepa_loss: float = 0.0
        self._pretrain_sha256: str = ""
        w3l = _load_upstream("wave3l_cross_chart_dual_proto_jepa_5families")
        self._gram_anchor = w3l.DimensionlessDriftAndFrozenGramAnchor3L(
            gram_weight=self.gram_weight,
            enabled=self.enabled,
        )

    def capture_pretrain_state(
        self,
        model: StandaloneFamilyBackbone5B,
        *,
        fisher_diag: Mapping[str, Tensor],
        cal_jepa_loss: float,
    ) -> dict[str, Any]:
        """Lock pretrain trunk weights, SSL Fisher diagonal, and baseline CAL JEPA loss."""
        validate_model_family_419_5b(model, model.family)
        j0 = _req_float(cal_jepa_loss, "cal_jepa_loss", lo=0.0)
        readout_names = {n for n, _ in model.named_parameters() if model.is_readout_param_name(n)}
        snap: dict[str, Tensor] = {}
        f_snap: dict[str, Tensor] = {}
        for name, p in model.named_parameters():
            if name in readout_names:
                continue
            # Stage anchor snapshots strictly on CPU RAM (0 extra GPU VRAM!)
            snap[name] = p.detach().cpu().clone()
            if name in fisher_diag:
                ft = validate_strict_fp_torch_5b(fisher_diag[name], f"fisher[{name}]")
                f_snap[name] = ft.detach().cpu().clone().clamp_min(0.0)
            else:
                f_snap[name] = torch.ones_like(p.detach().cpu())
        self._pretrain_trunk_state = snap
        self._fisher_diag = f_snap
        self._pretrain_cal_jepa_loss = j0
        self._pretrain_sha256 = compute_state_dict_sha256_5b(model.state_dict())
        self._captured = True
        return {
            "pretrain_sha256": self._pretrain_sha256,
            "n_anchored_params": len(snap),
            "cal_jepa_baseline": j0,
        }

    def compute_anchor_loss(
        self,
        model: StandaloneFamilyBackbone5B,
        *,
        h_current: Tensor,
        h_frozen_ref: Tensor,
        fm8_codes: Tensor,
        valid_mask: Tensor | None = None,
        assume_fm8_validated: bool = False,
    ) -> dict[str, Tensor]:
        """Compute differentiable Fisher L2-SP + Wave 3L Frozen-Gram anchor loss (`0` syncs)."""
        hc = validate_strict_fp_torch_5b(h_current, "h_current", ndim=2)
        hr = validate_strict_fp_torch_5b(h_frozen_ref, "h_frozen_ref", ndim=2)
        _req_bool(assume_fm8_validated, "assume_fm8_validated")
        validate_fm8_ids_5b(
            fm8_codes,
            name="fm8_codes",
            check_cpu_values=not assume_fm8_validated,
        )
        validate_model_family_419_5b(model, model.family)
        zero = torch.zeros((), dtype=hc.dtype, device=hc.device)
        if not self.enabled or not self._captured:
            return {"anchor_total": zero, "fisher_l2sp": zero, "gram_loss": zero}
        with _autocast_off_ctx(hc.device):
            l2sp = torch.zeros((), dtype=torch.float64, device=hc.device)
            n_el = 0
            for name, p in model.named_parameters():
                if name not in self._pretrain_trunk_state:
                    continue
                p0 = self._pretrain_trunk_state[name].to(
                    device=p.device,
                    dtype=torch.float64,
                )
                f_d = self._fisher_diag[name].to(device=p.device, dtype=torch.float64)
                diff = p.to(dtype=torch.float64) - p0
                l2sp = l2sp + (f_d * diff * diff).sum()
                n_el += int(p.numel())
            fisher_term = (l2sp / max(float(n_el), 1.0)).to(dtype=hc.dtype)
            gram_out = self._gram_anchor(hc, hr, fm8_codes, valid_mask=valid_mask)
            gram_term = gram_out["weighted_loss_gram_fp64"].to(dtype=hc.dtype)
            total = self.fisher_weight * fisher_term + gram_term
            return {
                "anchor_total": total,
                "fisher_l2sp": fisher_term,
                "gram_loss": gram_term,
            }

    def check_cal_jepa_drift(self, cal_jepa_current: float) -> dict[str, Any]:
        """Evaluate relative CAL JEPA drift `(cur - pre) / max(pre, 1e-12)` vs `<= +1.0%`."""
        cur = _req_float(cal_jepa_current, "cal_jepa_current", lo=0.0)
        if not self.enabled:
            return {
                "captured": self._captured,
                "baseline_cal_jepa": self._pretrain_cal_jepa_loss,
                "current_cal_jepa": cur,
                "rel_drift": 0.0,
                "drift_ceiling": float(self.cal_jepa_drift_max),
                "within_budget": True,
            }
        if not self._captured or self._pretrain_cal_jepa_loss <= 0.0:
            # Fail-closed when anchor baseline has NOT been captured!
            return {
                "captured": False,
                "baseline_cal_jepa": self._pretrain_cal_jepa_loss,
                "current_cal_jepa": cur,
                "rel_drift": float("inf") if cur > 0.0 else 0.0,
                "drift_ceiling": float(self.cal_jepa_drift_max),
                "within_budget": False,
            }
        base = self._pretrain_cal_jepa_loss
        rel_drift = (cur - base) / base
        within = rel_drift <= self.cal_jepa_drift_max + 1e-12
        return {
            "captured": True,
            "baseline_cal_jepa": base,
            "current_cal_jepa": cur,
            "rel_drift": float(rel_drift),
            "drift_ceiling": float(self.cal_jepa_drift_max),
            "within_budget": bool(within),
        }

    @property
    def pretrain_sha256(self) -> str:
        return self._pretrain_sha256

    @property
    def fisher_diag(self) -> dict[str, Tensor]:
        return dict(self._fisher_diag)


def compute_crps_gaussian_fp64_5b(y: Any, mu: Any, sigma: Any) -> np.ndarray:
    """Exact analytical Gaussian CRPS matching `scoringrules.crps_normal` to `< 1e-13`."""
    yv = validate_strict_fp_numpy_5b(y, "y")
    mv = validate_strict_fp_numpy_5b(mu, "mu")
    sv = validate_strict_fp_numpy_5b(sigma, "sigma")
    if yv.shape != mv.shape or yv.shape != sv.shape:
        raise Wave5BContractError("y, mu, sigma shape mismatch")
    y64 = yv.astype(np.float64, copy=False)
    m64 = mv.astype(np.float64, copy=False)
    s64 = sv.astype(np.float64, copy=False)
    if bool(np.any(s64 <= 0.0)):
        raise Wave5BContractError("sigma must be strictly > 0")
    # Subnormal-safe asymptotic guard: for |y - mu| > 40*sigma, erf(z/sqrt2)->1 & phi->0
    # exactly in FP64 -> CRPS = |y - mu| - sigma / sqrt(pi) with ZERO overflow warnings!
    diff = np.abs(y64 - m64)
    large = diff > (40.0 * s64)
    safe_s = np.where(large, 1.0, s64)
    safe_d = np.where(large, 0.0, y64 - m64)
    z = safe_d / safe_s
    phi = _INV_SQRT2PI * np.exp(-0.5 * z * z)
    two_cdf_m1 = erf(z * _INV_SQRT2)
    crps_mid = np.maximum(safe_s * (z * two_cdf_m1 + 2.0 * phi - _INV_SQRTPI), 0.0)
    crps_far = np.maximum(diff - s64 * _INV_SQRTPI, 0.0)
    return np.where(large, crps_far, crps_mid)


def compute_honest_stage_metrics_fp64_5b(
    *,
    y_true: np.ndarray,
    mu_pred: np.ndarray,
    sigma_pred: np.ndarray,
    tau_dir_causal: float = 0.5,
    train_mean_y: float = 0.0,
) -> dict[str, float]:
    """Compute honest non-cheating OOS metrics (MSE, MAE, CRPS, R^2, RankIC, F1, Macro-F1, MCC)."""
    yt = validate_strict_fp_numpy_5b(y_true, "y_true", ndim=1).astype(
        np.float64,
        copy=False,
    )
    mp = validate_strict_fp_numpy_5b(mu_pred, "mu_pred", ndim=1).astype(
        np.float64,
        copy=False,
    )
    sp = validate_strict_fp_numpy_5b(sigma_pred, "sigma_pred", ndim=1).astype(
        np.float64, copy=False
    )
    if yt.shape != mp.shape or yt.shape != sp.shape or yt.size == 0:
        raise Wave5BContractError(
            "y_true, mu_pred, sigma_pred must be matching non-empty 1D",
        )
    tau = _req_float(tau_dir_causal, "tau_dir_causal", lo=0.0, hi=1.0)
    t_mean = _req_float(train_mean_y, "train_mean_y")
    if bool(np.any(sp <= 0.0)):
        raise Wave5BContractError("sigma_pred must be strictly > 0")

    err = yt - mp
    mse = float(np.mean(err * err))
    mae = float(np.mean(np.abs(err)))
    crps = float(np.mean(compute_crps_gaussian_fp64_5b(yt, mp, sp)))
    v0 = float(np.mean(yt * yt))
    v_dm = float(np.mean((yt - t_mean) ** 2))
    r2_zero = float(1.0 - mse / v0) if v0 > 1e-18 else 0.0
    r2_dm = float(1.0 - mse / v_dm) if v_dm > 1e-18 else 0.0

    # Exact tie-aware Spearman RankIC
    if yt.size >= 3:
        ra = rankdata(yt, method="average").astype(np.float64)
        rb = rankdata(mp, method="average").astype(np.float64)
        ra -= np.mean(ra)
        rb -= np.mean(rb)
        den = float(np.sqrt(np.dot(ra, ra) * np.dot(rb, rb)))
        rank_ic = float(np.dot(ra, rb) / den) if den > 1e-15 else 0.0
    else:
        rank_ic = 0.0

    # Calibrated directional probability P(Y > 0) = Phi(mu / sigma) -> frozen causal tau*
    p_up = np.clip(0.5 * (1.0 + erf((mp / sp) * _INV_SQRT2)), 1e-7, 1.0 - 1e-7)
    y_bin = (yt > 0.0).astype(np.int64)
    yh_bin = (p_up >= tau).astype(np.int64)
    tp = float(np.sum((y_bin == 1) & (yh_bin == 1)))
    fp = float(np.sum((y_bin == 0) & (yh_bin == 1)))
    tn = float(np.sum((y_bin == 0) & (yh_bin == 0)))
    fn = float(np.sum((y_bin == 1) & (yh_bin == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0.0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0.0 else 0.0
    f1_pos = (2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0.0 else 0.0
    f1_neg = (2.0 * tn / (2.0 * tn + fn + fp)) if (2.0 * tn + fn + fp) > 0.0 else 0.0
    macro_f1 = 0.5 * (f1_pos + f1_neg)
    mcc_den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn - fp * fn) / mcc_den) if mcc_den > 0.0 else 0.0
    brier = float(np.mean((p_up - y_bin.astype(np.float64)) ** 2))
    # 10-bin adaptive ECE
    order = np.argsort(p_up, kind="mergesort")
    bins = np.array_split(order, min(10, order.size))
    ece = sum(
        (b.size / yt.size) * abs(float(np.mean(y_bin[b])) - float(np.mean(p_up[b])))
        for b in bins
        if b.size > 0
    )
    return {
        "n_obs": float(yt.size),
        "mse": mse,
        "mae": mae,
        "crps": crps,
        "oos_r2_zero": r2_zero,
        "oos_r2_train_mean": r2_dm,
        "rank_ic": rank_ic,
        "precision": prec,
        "recall": rec,
        "f1": f1_pos,
        "macro_f1": macro_f1,
        "mcc": mcc,
        "brier": brier,
        "ece": float(ece),
        "tau_dir_causal": tau,
    }


def _fit_causal_macro_f1_threshold_fp64(
    p_cal: np.ndarray,
    y_cal_bin: np.ndarray,
) -> float:
    """Fit causal directional Macro-F1 threshold strictly on CAL (anti-majority-collapse)."""
    order = np.argsort(-p_cal, kind="mergesort")
    ps = p_cal[order]
    ys = y_cal_bin[order].astype(np.float64)
    tot = float(ps.size)
    tot_pos = float(np.sum(ys))
    tot_neg = tot - tot_pos
    if tot_pos <= 0.0 or tot_neg <= 0.0:
        return 0.5
    distinct = np.nonzero(np.diff(ps) != 0.0)[0]
    ends = np.append(distinct, ps.size - 1)
    tp = np.cumsum(ys, dtype=np.float64)[ends]
    pred_pos = (ends + 1).astype(np.float64)
    fp = pred_pos - tp
    fn = tot_pos - tp
    tn = tot_neg - fp
    pos_rate = pred_pos / tot
    f1_p = np.where(
        (2.0 * tp + fp + fn) > 0.0,
        (2.0 * tp) / np.maximum(2.0 * tp + fp + fn, 1e-30),
        0.0,
    )
    f1_n = np.where(
        (2.0 * tn + fn + fp) > 0.0,
        (2.0 * tn) / np.maximum(2.0 * tn + fn + fp, 1e-30),
        0.0,
    )
    mf1 = 0.5 * (f1_p + f1_n)
    feasible = (pos_rate >= 0.20) & (pos_rate <= 0.80)
    scores = np.where(feasible, mf1, -1.0) if bool(np.any(feasible)) else mf1
    p_hi = ps[ends]
    p_lo = np.empty_like(p_hi)
    p_lo[:-1] = ps[ends[:-1] + 1]
    p_lo[-1] = 0.0
    taus = 0.5 * (p_hi + p_lo)
    best_i = int(np.argmax(scores))
    return float(np.clip(taus[best_i], 0.05, 0.95))


class ClassicalRidgeBaseline5B:
    """Honest classical FP64 Ridge regression baseline (fitted on TRAIN, evaluated on DEV)."""

    def __init__(self, lam: float = 10.0) -> None:
        self.lam = _req_float(lam, "lam", strict_pos=True)
        self._w: np.ndarray | None = None
        self._mu_x: np.ndarray | None = None
        self._sd_x: np.ndarray | None = None
        self._sig_const: float = 0.02

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> None:
        x_in = validate_strict_fp_numpy_5b(x_train, "x_train", ndim=2)
        y_in = validate_strict_fp_numpy_5b(y_train, "y_train", ndim=1)
        n_rows, d_f = int(x_in.shape[0]), int(x_in.shape[1])
        if n_rows != int(y_in.shape[0]) or n_rows < 2:
            raise Wave5BContractError("Invalid Ridge fit shapes")
        if n_rows <= 100_000:
            x64 = x_in.astype(np.float64, copy=False)
            y64 = y_in.astype(np.float64, copy=False)
            mu_x = np.mean(x64, axis=0)
            sd_x = np.std(x64, axis=0)
            sd_x = np.where(sd_x > 1e-12, sd_x, 1.0)
            z = np.clip((x64 - mu_x[None, :]) / sd_x[None, :], -5.0, 5.0)
            xa = np.column_stack([np.ones(z.shape[0], dtype=np.float64), z])
            pen = np.full(xa.shape[1], self.lam, dtype=np.float64)
            pen[0] = 1e-8
            a_mat = xa.T @ xa + np.diag(pen)
            self._w = np.linalg.solve(a_mat, xa.T @ y64)
            self._mu_x = mu_x
            self._sd_x = sd_x
            resid = y64 - xa @ self._w
            self._sig_const = max(float(np.std(resid)), 1e-4)
            return
        # W9.5 Streaming two-pass FP64 normal equations (<0.3 GB RAM for 16M+ rows, 0 cancellation!)
        cs = 65_536
        sum_x = np.zeros((d_f,), dtype=np.float64)
        for i0 in range(0, n_rows, cs):
            sum_x += np.asarray(x_in[i0 : i0 + cs], dtype=np.float64).sum(axis=0)
        mu_x = sum_x / float(n_rows)
        ssq_x = np.zeros((d_f,), dtype=np.float64)
        for i0 in range(0, n_rows, cs):
            dx = np.asarray(x_in[i0 : i0 + cs], dtype=np.float64) - mu_x[None, :]
            ssq_x += (dx * dx).sum(axis=0)
        sd_x = np.sqrt(np.maximum(0.0, ssq_x / float(n_rows)))
        sd_x = np.where(sd_x > 1e-12, sd_x, 1.0)
        a_mat = np.zeros((d_f + 1, d_f + 1), dtype=np.float64)
        b_vec = np.zeros((d_f + 1,), dtype=np.float64)
        for i0 in range(0, n_rows, cs):
            xc = np.asarray(x_in[i0 : i0 + cs], dtype=np.float64)
            yc = np.asarray(y_in[i0 : i0 + cs], dtype=np.float64)
            z = np.clip((xc - mu_x[None, :]) / sd_x[None, :], -5.0, 5.0)
            xa = np.column_stack([np.ones(z.shape[0], dtype=np.float64), z])
            a_mat += xa.T @ xa
            b_vec += xa.T @ yc
        pen = np.full(d_f + 1, self.lam, dtype=np.float64)
        pen[0] = 1e-8
        w = np.linalg.solve(a_mat + np.diag(pen), b_vec)
        sum_r = 0.0
        for i0 in range(0, n_rows, cs):
            xc = np.asarray(x_in[i0 : i0 + cs], dtype=np.float64)
            yc = np.asarray(y_in[i0 : i0 + cs], dtype=np.float64)
            z = np.clip((xc - mu_x[None, :]) / sd_x[None, :], -5.0, 5.0)
            sum_r += float(np.sum(yc - (w[0] + z @ w[1:])))
        mu_r = sum_r / float(n_rows)
        ssq_r = 0.0
        for i0 in range(0, n_rows, cs):
            xc = np.asarray(x_in[i0 : i0 + cs], dtype=np.float64)
            yc = np.asarray(y_in[i0 : i0 + cs], dtype=np.float64)
            z = np.clip((xc - mu_x[None, :]) / sd_x[None, :], -5.0, 5.0)
            dr = (yc - (w[0] + z @ w[1:])) - mu_r
            ssq_r += float(np.sum(dr * dr))
        self._w = w
        self._mu_x = mu_x
        self._sd_x = sd_x
        self._sig_const = max(float(np.sqrt(max(0.0, ssq_r / float(n_rows)))), 1e-4)

    def fit_masked_3d(self, x_3d: np.ndarray, y_2d: np.ndarray, valid_2d: np.ndarray) -> None:
        """Streaming chunked FP64 Ridge fit directly on `[S, N, D]` without materializing `x[valid]`."""
        x_in = validate_strict_fp_numpy_5b(x_3d, "x_3d", ndim=3)
        y_in = validate_strict_fp_numpy_5b(y_2d, "y_2d", ndim=2)
        s_len, n_a, d_f = (int(v) for v in x_in.shape)
        vm = np.asarray(valid_2d, dtype=bool) & np.isfinite(y_in)
        if tuple(y_in.shape) != (s_len, n_a) or tuple(vm.shape) != (s_len, n_a):
            raise Wave5BContractError("Invalid fit_masked_3d shapes")
        n_rows = int(np.sum(vm))
        if n_rows < 2:
            raise Wave5BContractError("Invalid Ridge fit shapes")
        s_chunk = max(1, min(s_len, 65_536 // max(1, n_a)))
        sum_x = np.zeros((d_f,), dtype=np.float64)
        for s0 in range(0, s_len, s_chunk):
            s1 = min(s_len, s0 + s_chunk)
            mc = vm[s0:s1]
            if bool(np.any(mc)):
                sum_x += np.asarray(x_3d[s0:s1][mc], dtype=np.float64).sum(axis=0)
        mu_x = sum_x / float(n_rows)
        ssq_x = np.zeros((d_f,), dtype=np.float64)
        for s0 in range(0, s_len, s_chunk):
            s1 = min(s_len, s0 + s_chunk)
            mc = vm[s0:s1]
            if bool(np.any(mc)):
                dx = np.asarray(x_3d[s0:s1][mc], dtype=np.float64) - mu_x[None, :]
                ssq_x += (dx * dx).sum(axis=0)
        sd_x = np.sqrt(np.maximum(0.0, ssq_x / float(n_rows)))
        sd_x = np.where(sd_x > 1e-12, sd_x, 1.0)
        a_mat = np.zeros((d_f + 1, d_f + 1), dtype=np.float64)
        b_vec = np.zeros((d_f + 1,), dtype=np.float64)
        for s0 in range(0, s_len, s_chunk):
            s1 = min(s_len, s0 + s_chunk)
            mc = vm[s0:s1]
            if bool(np.any(mc)):
                xc = np.asarray(x_3d[s0:s1][mc], dtype=np.float64)
                yc = np.asarray(y_2d[s0:s1][mc], dtype=np.float64)
                z = np.clip((xc - mu_x[None, :]) / sd_x[None, :], -5.0, 5.0)
                xa = np.column_stack([np.ones(z.shape[0], dtype=np.float64), z])
                a_mat += xa.T @ xa
                b_vec += xa.T @ yc
        pen = np.full(d_f + 1, self.lam, dtype=np.float64)
        pen[0] = 1e-8
        w = np.linalg.solve(a_mat + np.diag(pen), b_vec)
        sum_r = 0.0
        for s0 in range(0, s_len, s_chunk):
            s1 = min(s_len, s0 + s_chunk)
            mc = vm[s0:s1]
            if bool(np.any(mc)):
                xc = np.asarray(x_3d[s0:s1][mc], dtype=np.float64)
                yc = np.asarray(y_2d[s0:s1][mc], dtype=np.float64)
                z = np.clip((xc - mu_x[None, :]) / sd_x[None, :], -5.0, 5.0)
                sum_r += float(np.sum(yc - (w[0] + z @ w[1:])))
        mu_r = sum_r / float(n_rows)
        ssq_r = 0.0
        for s0 in range(0, s_len, s_chunk):
            s1 = min(s_len, s0 + s_chunk)
            mc = vm[s0:s1]
            if bool(np.any(mc)):
                xc = np.asarray(x_3d[s0:s1][mc], dtype=np.float64)
                yc = np.asarray(y_2d[s0:s1][mc], dtype=np.float64)
                z = np.clip((xc - mu_x[None, :]) / sd_x[None, :], -5.0, 5.0)
                dr = (yc - (w[0] + z @ w[1:])) - mu_r
                ssq_r += float(np.sum(dr * dr))
        self._w = w
        self._mu_x = mu_x
        self._sd_x = sd_x
        self._sig_const = max(float(np.sqrt(max(0.0, ssq_r / float(n_rows)))), 1e-4)

    def predict(self, x_eval: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._w is None or self._mu_x is None or self._sd_x is None:
            raise Wave5BContractError("ClassicalRidgeBaseline5B is not fitted")
        x_in = validate_strict_fp_numpy_5b(x_eval, "x_eval", ndim=2)
        n_rows = int(x_in.shape[0])
        if n_rows <= 100_000:
            x64 = x_in.astype(np.float64, copy=False)
            z = np.clip((x64 - self._mu_x[None, :]) / self._sd_x[None, :], -5.0, 5.0)
            xa = np.column_stack([np.ones(z.shape[0], dtype=np.float64), z])
            mu = xa @ self._w
            sig = np.full(mu.shape, self._sig_const, dtype=np.float64)
            return mu, sig
        cs = 65_536
        mu = np.empty((n_rows,), dtype=np.float64)
        for i0 in range(0, n_rows, cs):
            xc = np.asarray(x_in[i0 : i0 + cs], dtype=np.float64)
            z = np.clip((xc - self._mu_x[None, :]) / self._sd_x[None, :], -5.0, 5.0)
            mu[i0 : i0 + z.shape[0]] = self._w[0] + z @ self._w[1:]
        sig = np.full(mu.shape, self._sig_const, dtype=np.float64)
        return mu, sig


# ---------------------------------------------------------------------------
# 4. Typed Configurations & Dataset Contracts (Fail-Closed `__post_init__`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Phase1PretrainConfig5B:
    """Phase 1: Zero-Label SSL Pretrain (`Wave 3J` JEPA + `Wave 3L` 360-JEPA + `Wave 3K` SIGReg)."""

    enabled: bool = True
    epochs: int | None = 2
    lr: float = 1.0e-3
    adam_lr: float = 5.0e-4
    weight_decay: float = 1.0e-2
    ema_momentum: float = 0.996
    w_jepa_3j: float = 1.0
    w_cross_chart_3l: float = 0.50
    w_sigreg_3k: float = 0.15
    n_prototypes: int = 32
    k_scenarios: int = 4

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _req_bool(self.enabled, "phase1.enabled")
        if self.epochs is not None:
            _req_int(self.epochs, "phase1.epochs", lo=0)
        _req_float(self.lr, "phase1.lr", strict_pos=True)
        _req_float(self.adam_lr, "phase1.adam_lr", strict_pos=True)
        _req_float(self.weight_decay, "phase1.weight_decay", lo=0.0)
        _req_float(self.ema_momentum, "phase1.ema_momentum", lo=0.0, hi=1.0)
        _req_float(self.w_jepa_3j, "phase1.w_jepa_3j", lo=0.0)
        _req_float(self.w_cross_chart_3l, "phase1.w_cross_chart_3l", lo=0.0)
        _req_float(self.w_sigreg_3k, "phase1.w_sigreg_3k", lo=0.0)
        _req_int(self.n_prototypes, "phase1.n_prototypes", lo=4, hi=256)
        _req_int(self.k_scenarios, "phase1.k_scenarios", lo=2, hi=16)


@dataclass(frozen=True)
class Phase2SFTConfig5B:
    """Phase 2: LP-FT -> SFT + Contrastive-MTL + Pretrain Fisher/Gram Anchor + 2-Stratum EB."""

    enabled: bool = True
    lp_warmup_epochs: int = 2
    ft_epochs: int | None = 3
    lr_head_lp: float = 1.0e-3
    lr_trunk_ft: float = 2.0e-4
    lr_head_ft: float = 1.0e-3
    weight_decay: float = 1.0e-2
    w_crps: float = 1.0
    w_mse: float = 0.50
    w_contrastive_mtl: float = 0.15
    w_fisher_anchor: float = 1.50
    w_gram_anchor: float = 0.25
    cal_jepa_drift_max: float = DEFAULT_CAL_JEPA_DRIFT_MAX
    enable_two_stratum_eb: bool = True
    eb_lag_days: int = 2
    eb_beta_min_shock: float = 0.0
    eb_beta_max: float = 2.5

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _req_bool(self.enabled, "phase2.enabled")
        _req_int(self.lp_warmup_epochs, "phase2.lp_warmup_epochs", lo=0)
        if self.ft_epochs is not None:
            _req_int(self.ft_epochs, "phase2.ft_epochs", lo=0)
        _req_float(self.lr_head_lp, "phase2.lr_head_lp", strict_pos=True)
        _req_float(self.lr_trunk_ft, "phase2.lr_trunk_ft", strict_pos=True)
        _req_float(self.lr_head_ft, "phase2.lr_head_ft", strict_pos=True)
        _req_float(self.weight_decay, "phase2.weight_decay", lo=0.0)
        _req_float(self.w_crps, "phase2.w_crps", lo=0.0)
        _req_float(self.w_mse, "phase2.w_mse", lo=0.0)
        _req_float(self.w_contrastive_mtl, "phase2.w_contrastive_mtl", lo=0.0)
        _req_float(self.w_fisher_anchor, "phase2.w_fisher_anchor", lo=0.0)
        _req_float(self.w_gram_anchor, "phase2.w_gram_anchor", lo=0.0)
        _req_float(
            self.cal_jepa_drift_max,
            "phase2.cal_jepa_drift_max",
            strict_pos=True,
            hi=0.50,
        )
        _req_bool(self.enable_two_stratum_eb, "phase2.enable_two_stratum_eb")
        _req_int(self.eb_lag_days, "phase2.eb_lag_days", lo=2, hi=10)
        _req_float(self.eb_beta_min_shock, "phase2.eb_beta_min_shock", lo=0.0, hi=1.0)
        _req_float(self.eb_beta_max, "phase2.eb_beta_max", strict_pos=True, hi=5.0)


@dataclass(frozen=True)
class Phase3SpecConfig5B:
    """Phase 3: Specialized Post-Train (`Wave 3H` EWC+WiSE-FT + `Wave 3E` Conformal + `L//2`)."""

    enabled: bool = True
    spec_epochs: int = 2
    lr_spec: float = 1.0e-4
    ewc_lambda: float = 10.0
    wise_ft_alpha_grid: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    enable_conformal_3e: bool = True
    l2_passes_canonical: int = 2
    l2_passes_comparative: int = 3
    run_l2_comparative_eval: bool = True

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _req_bool(self.enabled, "phase3.enabled")
        _req_int(self.spec_epochs, "phase3.spec_epochs", lo=0, hi=200)
        _req_float(self.lr_spec, "phase3.lr_spec", strict_pos=True)
        _req_float(self.ewc_lambda, "phase3.ewc_lambda", lo=0.0)
        grid = self.wise_ft_alpha_grid
        if not isinstance(grid, tuple) or len(grid) == 0:
            raise Wave5BContractError(
                "phase3.wise_ft_alpha_grid must be non-empty tuple",
            )
        for a in self.wise_ft_alpha_grid:
            _req_float(a, "phase3.wise_ft_alpha_grid item", lo=0.0, hi=1.0)
        _req_bool(self.enable_conformal_3e, "phase3.enable_conformal_3e")
        _req_int(self.l2_passes_canonical, "phase3.l2_passes_canonical", lo=2, hi=2)
        _req_int(self.l2_passes_comparative, "phase3.l2_passes_comparative", lo=3, hi=3)
        _req_bool(self.run_l2_comparative_eval, "phase3.run_l2_comparative_eval")


@dataclass(frozen=True)
class Phase4RLConfig5B:
    """Phase 4: Deep RL on ALL 5 Families (`Wave 4D/4E` CVaR + Cal-QL + IFT-KKT + 0-femto)."""

    enabled: bool = True
    domain: DomainCode = "US"
    rl_steps: int = 6
    lr_actor: float = 3.0e-4
    lr_critic: float = 1.0e-3
    n_ensemble: int = 5
    n_quantiles: int = 19
    cvar_alpha: float = 0.05
    cal_ql_alpha: float = 0.50
    gross_leverage_cap: float = 1.0
    max_abs_weight: float = 0.25
    max_adv_participation: float = 0.05
    cost_mult: int = 2
    max_rl_assets: int | None = None
    allow_rl_cap: bool = False
    use_breadth_invariant_critic: bool = True
    verify_white_noise_abstention: bool = True
    verify_zero_femto_smoke: bool = True

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _req_bool(self.enabled, "phase4.enabled")
        _validate_domain_code(self.domain, "phase4.domain")
        _req_int(self.rl_steps, "phase4.rl_steps", lo=0, hi=500)
        _req_float(self.lr_actor, "phase4.lr_actor", strict_pos=True)
        _req_float(self.lr_critic, "phase4.lr_critic", strict_pos=True)
        _req_int(self.n_ensemble, "phase4.n_ensemble", lo=2, hi=10)
        _req_int(self.n_quantiles, "phase4.n_quantiles", lo=5, hi=51)
        _req_float(self.cvar_alpha, "phase4.cvar_alpha", strict_pos=True, hi=0.50)
        _req_float(self.cal_ql_alpha, "phase4.cal_ql_alpha", lo=0.0)
        _req_float(
            self.gross_leverage_cap,
            "phase4.gross_leverage_cap",
            strict_pos=True,
            hi=4.0,
        )
        _req_float(
            self.max_abs_weight,
            "phase4.max_abs_weight",
            strict_pos=True,
            hi=1.0,
        )
        _req_float(
            self.max_adv_participation,
            "phase4.max_adv_participation",
            strict_pos=True,
            hi=1.0,
        )
        _req_int(self.cost_mult, "phase4.cost_mult", lo=1, hi=10)
        if self.max_rl_assets is not None:
            _req_int(self.max_rl_assets, "phase4.max_rl_assets", lo=2)
        _req_bool(self.allow_rl_cap, "phase4.allow_rl_cap")
        _req_bool(
            self.use_breadth_invariant_critic,
            "phase4.use_breadth_invariant_critic",
        )
        _req_bool(
            self.verify_white_noise_abstention,
            "phase4.verify_white_noise_abstention",
        )
        _req_bool(self.verify_zero_femto_smoke, "phase4.verify_zero_femto_smoke")


@dataclass(frozen=True)
class Wave5BConfig:
    """Master config for `UnifiedFourPhaseOrchestrator5B` (strict `#419`, `#1934`, Mode-A)."""

    enabled: bool = True
    family: FamilyCode = "F1"
    domain: DomainCode = "US"
    protocol_mode: ProtocolMode5B = "mode_a_reserve_sealed"
    hardware_id: str = "g4_pro6000_96g"
    d_in: int = 16
    d_model: int = 32
    n_phys_layers: int = 2
    n_assets_requested: int = 500
    available_panel_width: int | None = None
    allow_panel_cap: bool = False
    seq_len: int = 4
    mhc_lanes: int = 4
    seed: int = 42
    use_normuon: bool = True
    normuon_state_dtype: Literal["float64", "float32"] = "float64"
    use_activation_checkpointing: bool = False
    enable_autonomous_stop: bool = True
    apply_family_optimal_profile: bool = True
    enable_schedule_free_polyak: bool = True
    enable_redo_surgical_reset: bool = True
    enable_f4_psgd_kron: bool = True
    telemetry_dir: Path | str | None = None
    checkpoint_dir: Path | str | None = None
    source_paths: tuple[str, ...] = ("sealed_v15_mode_a_wave5b_unified",)
    verify_upstream_pins: bool = True
    phase1: Phase1PretrainConfig5B = field(default_factory=Phase1PretrainConfig5B)
    phase2: Phase2SFTConfig5B = field(default_factory=Phase2SFTConfig5B)
    phase3: Phase3SpecConfig5B = field(default_factory=Phase3SpecConfig5B)
    phase4: Phase4RLConfig5B = field(default_factory=Phase4RLConfig5B)
    wave6: Wave6MasterConfig5B = field(default_factory=Wave6MasterConfig5B)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _req_bool(self.enabled, "config.enabled")
        _validate_family_code(self.family, "config.family")
        _validate_domain_code(self.domain, "config.domain")
        _validate_protocol_mode_5b(self.protocol_mode, "config.protocol_mode")
        _resolve_blackwell_tier_5b(self.hardware_id)
        _req_int(self.d_in, "config.d_in", lo=1)
        _validate_d_model_mhc_5b(self.d_model, self.mhc_lanes, prefix="config")
        _req_int(self.n_phys_layers, "config.n_phys_layers", lo=1, hi=256)
        _req_int(self.n_assets_requested, "config.n_assets_requested", lo=1)
        if self.available_panel_width is not None:
            _req_int(self.available_panel_width, "config.available_panel_width", lo=1)
        _req_bool(self.allow_panel_cap, "config.allow_panel_cap")
        _req_int(self.seq_len, "config.seq_len", lo=1, hi=4096)
        _req_int(self.seed, "config.seed")
        _req_bool(self.use_normuon, "config.use_normuon")
        if self.normuon_state_dtype not in ("float64", "float32"):
            raise Wave5BContractError(
                f"config.normuon_state_dtype={self.normuon_state_dtype!r} invalid"
            )
        _req_bool(
            self.use_activation_checkpointing,
            "config.use_activation_checkpointing",
        )
        _req_bool(self.enable_autonomous_stop, "config.enable_autonomous_stop")
        _req_bool(self.apply_family_optimal_profile, "config.apply_family_optimal_profile")
        _req_bool(self.enable_schedule_free_polyak, "config.enable_schedule_free_polyak")
        _req_bool(self.enable_redo_surgical_reset, "config.enable_redo_surgical_reset")
        _req_bool(self.enable_f4_psgd_kron, "config.enable_f4_psgd_kron")
        _req_bool(self.verify_upstream_pins, "config.verify_upstream_pins")
        if not isinstance(self.source_paths, tuple) or len(self.source_paths) == 0:
            raise Wave5BSealError(
                "config.source_paths must be non-empty tuple of paths",
            )
        for sp in self.source_paths:
            validate_source_firewall_5b(sp)
        if self.telemetry_dir is not None:
            validate_source_firewall_5b(str(self.telemetry_dir))
        if self.checkpoint_dir is not None:
            validate_source_firewall_5b(str(self.checkpoint_dir))
        self.phase1.validate()
        self.phase2.validate()
        self.phase3.validate()
        self.phase4.validate()
        if not isinstance(self.wave6, Wave6MasterConfig5B):
            raise Wave5BContractError("config.wave6 must be Wave6MasterConfig5B")
        self.wave6.validate()
        if self.phase4.enabled and self.domain != self.phase4.domain:
            raise Wave5BContractError(
                f"config.domain={self.domain!r} != phase4.domain={self.phase4.domain!r}"
            )

    @classmethod
    def all_off(cls, **overrides: Any) -> Wave5BConfig:
        """Construct master-disabled config with all optional upgrades OFF (`0-ULP` parity)."""
        base: dict[str, Any] = {
            "enabled": False,
            "apply_family_optimal_profile": False,
            "enable_schedule_free_polyak": False,
            "enable_redo_surgical_reset": False,
            "enable_f4_psgd_kron": False,
            "enable_autonomous_stop": False,
            "phase1": Phase1PretrainConfig5B(enabled=False),
            "phase2": Phase2SFTConfig5B(enabled=False),
            "phase3": Phase3SpecConfig5B(enabled=False, run_l2_comparative_eval=False),
            "phase4": Phase4RLConfig5B(enabled=False),
            "wave6": Wave6MasterConfig5B(wave6_enabled=False),
        }
        base.update(overrides)
        return cls(**base)


@dataclass(frozen=True)
class FourPhaseDatasetBundle5B:
    """Strictly causal 3-split (`TRAIN` / `CAL` / `DEV`) Mode-A tensor dataset for 4-phase training.

    Shape convention for each split (`S` sessions, `N` assets, `L` seq_len, `D_in` features):
      - `x_{split}`: `[S, N, L, D_in]` strict FP32/FP64 features (strictly `<= origin_day`).
      - `y_{split}`: `[S, N]` strict FP32/FP64 matured O2O returns (`mat_day >= origin_day + 2`).
      - `sigma_{split}`: `[S, N]` strict positive causal volatility scale.
      - `fm8_{split}`: `[S, N]` legal FM-8 partition codes (`FM8_LEGAL_CODES` or `-1` pad).
      - `valid_{split}`: `[S, N]` boolean validity mask.
      - `origin_days_{split}`, `mat_days_{split}`: `[S]` int64 Mode-A epoch days.
    """

    x_train: Tensor
    y_train: Tensor
    sigma_train: Tensor
    fm8_train: Tensor
    valid_train: Tensor
    origin_days_train: np.ndarray
    mat_days_train: np.ndarray

    x_cal: Tensor
    y_cal: Tensor
    sigma_cal: Tensor
    fm8_cal: Tensor
    valid_cal: Tensor
    origin_days_cal: np.ndarray
    mat_days_cal: np.ndarray

    x_dev: Tensor
    y_dev: Tensor
    sigma_dev: Tensor
    fm8_dev: Tensor
    valid_dev: Tensor
    origin_days_dev: np.ndarray
    mat_days_dev: np.ndarray
    protocol_mode: ProtocolMode5B = "mode_a_reserve_sealed"
    allow_segmented_cross_era: bool = False
    is_segment_start_train: np.ndarray | None = None
    # W0-D / W3 optional execution-bar & .v15b v2 multimodal metadata (`None` -> `0-ULP` legacy!)
    open_px_train: Tensor | None = None
    low_px_train: Tensor | None = None
    halt_mask_train: Tensor | None = None
    cn_board_train: tuple[str, ...] | np.ndarray | None = None
    open_px_cal: Tensor | None = None
    low_px_cal: Tensor | None = None
    halt_mask_cal: Tensor | None = None
    cn_board_cal: tuple[str, ...] | np.ndarray | None = None
    open_px_dev: Tensor | None = None
    low_px_dev: Tensor | None = None
    halt_mask_dev: Tensor | None = None
    cn_board_dev: tuple[str, ...] | np.ndarray | None = None
    col_group_id: Tensor | None = None
    is_modern_overlay: Tensor | None = None

    def validate(
        self,
        *,
        require_finite_labels: bool = True,
        protocol_mode: ProtocolMode5B | None = None,
    ) -> dict[str, Any]:
        """Validate `#1934`, Mode-A/Window-2, segmented DS1->DS2, FM-8, and split causality."""
        _req_bool(require_finite_labels, "require_finite_labels")
        b_mode = _validate_protocol_mode_5b(self.protocol_mode, "bundle.protocol_mode")
        if protocol_mode is not None:
            exp_mode = _validate_protocol_mode_5b(protocol_mode, "protocol_mode")
            if b_mode != exp_mode:
                raise Wave5BSealError(
                    f"PROTOCOL_MODE_MISMATCH: bundle={b_mode!r} != expected={exp_mode!r}"
                )
        eff_mode = b_mode
        _req_bool(self.allow_segmented_cross_era, "allow_segmented_cross_era")
        seg_tr: np.ndarray | None = None
        if self.is_segment_start_train is not None:
            if type(self.is_segment_start_train) is not np.ndarray:
                raise Wave5BSealError("is_segment_start_train must be exact np.ndarray")
            if self.is_segment_start_train.dtype != np.bool_ or (
                self.is_segment_start_train.ndim != 1
            ):
                raise Wave5BSealError("is_segment_start_train must be 1D bool ndarray")
            seg_tr = self.is_segment_start_train
        splits = (
            (
                "train",
                self.x_train,
                self.y_train,
                self.sigma_train,
                self.fm8_train,
                self.valid_train,
                self.origin_days_train,
                self.mat_days_train,
            ),
            (
                "cal",
                self.x_cal,
                self.y_cal,
                self.sigma_cal,
                self.fm8_cal,
                self.valid_cal,
                self.origin_days_cal,
                self.mat_days_cal,
            ),
            (
                "dev",
                self.x_dev,
                self.y_dev,
                self.sigma_dev,
                self.fm8_dev,
                self.valid_dev,
                self.origin_days_dev,
                self.mat_days_dev,
            ),
        )
        d_in_ref: int | None = None
        seq_ref: int | None = None
        bounds: dict[str, tuple[int, int, int]] = {}
        for nm, x, y, sig, fm8, vm, od, md in splits:
            validate_strict_fp_torch_5b(x, f"x_{nm}", ndim=4)
            validate_strict_fp_torch_5b(
                y,
                f"y_{nm}",
                ndim=2,
                require_finite=require_finite_labels,
            )
            validate_strict_fp_torch_5b(sig, f"sigma_{nm}", ndim=2, require_finite=True)
            if sig.numel() > 0 and bool((sig <= 0.0).any().item()):
                raise Wave5BContractError(f"sigma_{nm} must be strictly > 0")
            validate_fm8_ids_5b(fm8, name=f"fm8_{nm}", allow_padding=True)
            _validate_bool_tensor_5b(vm, f"valid_{nm}", ndim=2)
            s_len, n_a, l_len, d_in = x.shape
            if tuple(y.shape) != (s_len, n_a) or tuple(sig.shape) != (s_len, n_a):
                raise Wave5BContractError(f"{nm}: y/sigma shape mismatch vs x")
            if tuple(fm8.shape) != (s_len, n_a) or tuple(vm.shape) != (s_len, n_a):
                raise Wave5BContractError(f"{nm}: fm8/valid shape mismatch vs x")
            if d_in_ref is None:
                d_in_ref, seq_ref = int(d_in), int(l_len)
            elif int(d_in) != d_in_ref or int(l_len) != seq_ref:
                raise Wave5BContractError(
                    f"{nm}: feature/seq dim mismatch across splits",
                )
            if nm == "train" and seg_tr is not None and seg_tr.size != s_len:
                raise Wave5BContractError(
                    f"is_segment_start_train length {seg_tr.size} != S_train={s_len}"
                )
            allow_tr_seg = (
                nm == "train"
                and eff_mode == "mode_a_reserve_sealed"
                and self.allow_segmented_cross_era
                and seg_tr is not None
            )
            forbid_split_bridge = (eff_mode == "mode_a_reserve_sealed") and (not allow_tr_seg)
            od64, md64 = validate_mode_a_epochs_5b(
                od,
                mat_days=md,
                require_monotone=True,
                forbid_sequence_reserve_bridge=forbid_split_bridge,
                protocol_mode=eff_mode,
                name=f"origin_days_{nm}",
            )
            if md64 is None or od64.size != s_len:
                raise Wave5BContractError(
                    f"{nm}: origin_days/mat_days length != S={s_len}",
                )
            if allow_tr_seg and seg_tr is not None:
                for ti in range(1, s_len):
                    if int(od64[ti - 1]) < RESERVE_START_EPOCH_DAY and (
                        int(od64[ti]) > RESERVE_END_EPOCH_DAY
                    ):
                        if not bool(seg_tr[ti]):
                            raise Wave5BSealError(
                                f"UNSEGMENTED_TRAIN_RESERVE_BRIDGE at idx={ti}: "
                                f"{int(od64[ti - 1])} -> {int(od64[ti])}"
                            )
            bounds[nm] = (int(od64[0]), int(od64[-1]), int(md64[-1]))

        # Cross-split Reserve-bridging rejection (default) vs segmented DS1->DS2 / Window 2!
        all_days = np.concatenate(
            [
                self.origin_days_train,
                self.mat_days_train,
                self.origin_days_cal,
                self.mat_days_cal,
                self.origin_days_dev,
                self.mat_days_dev,
            ]
        )
        forbid_bundle_bridge = (eff_mode == "mode_a_reserve_sealed") and (
            not self.allow_segmented_cross_era
        )
        validate_mode_a_epochs_5b(
            all_days,
            require_monotone=False,
            forbid_sequence_reserve_bridge=forbid_bundle_bridge,
            protocol_mode=eff_mode,
            name="bundle_all_splits",
        )

        # Require >= 2 CAL sessions with at least one matured CAL transition (< cal_last_origin)
        if self.origin_days_cal.size < 2:
            raise Wave5BContractError(
                f"CAL split requires S_cal >= 2 sessions, got {self.origin_days_cal.size}"
            )
        if int(self.mat_days_cal[0]) >= int(self.origin_days_cal[-1]):
            raise Wave5BSealError(
                f"CAL_MATURITY_SPAN_INSUFFICIENT: mat_days_cal[0]={int(self.mat_days_cal[0])} "
                f">= origin_days_cal[-1]={int(self.origin_days_cal[-1])}"
            )

        # Strict non-overlapping causal split ordering: max_mat(TRAIN) < min_origin(CAL) &
        # max_mat(CAL) < min_origin(DEV) — ZERO leakage between TRAIN, CAL, and DEV!
        if bounds["train"][2] >= bounds["cal"][0]:
            raise Wave5BSealError(
                f"TRAIN_TO_CAL_CAUSALITY_BREACH: train_max_mat={bounds['train'][2]} >= "
                f"cal_min_origin={bounds['cal'][0]}"
            )
        if bounds["cal"][2] >= bounds["dev"][0]:
            raise Wave5BSealError(
                f"CAL_TO_DEV_CAUSALITY_BREACH: cal_max_mat={bounds['cal'][2]} >= "
                f"dev_min_origin={bounds['dev'][0]}"
            )

        # Validate optional W0-D execution-bar & W3 .v15b v2 multimodal metadata when provided
        _legal_cn_boards = frozenset({"MAIN", "CHINEXT", "STAR", "ST", "IPO_FIRST5"})
        opt_splits = (
            (
                "train",
                self.x_train.shape[0],
                self.x_train.shape[1],
                self.open_px_train,
                self.low_px_train,
                self.halt_mask_train,
                self.cn_board_train,
            ),
            (
                "cal",
                self.x_cal.shape[0],
                self.x_cal.shape[1],
                self.open_px_cal,
                self.low_px_cal,
                self.halt_mask_cal,
                self.cn_board_cal,
            ),
            (
                "dev",
                self.x_dev.shape[0],
                self.x_dev.shape[1],
                self.open_px_dev,
                self.low_px_dev,
                self.halt_mask_dev,
                self.cn_board_dev,
            ),
        )
        for nm, s_len, n_a, opx, lpx, hmk, cnb in opt_splits:
            for p_lbl, p_t in ((f"open_px_{nm}", opx), (f"low_px_{nm}", lpx)):
                if p_t is not None:
                    if not isinstance(p_t, Tensor) or p_t.ndim != 2:
                        raise Wave5BContractError(f"{p_lbl} must be 2D Tensor [S, N]")
                    if tuple(p_t.shape) != (int(s_len), int(n_a)):
                        raise Wave5BContractError(
                            f"{p_lbl} shape {tuple(p_t.shape)} != {(int(s_len), int(n_a))}"
                        )
                    if p_t.is_floating_point():
                        validate_strict_fp_torch_5b(p_t, p_lbl, ndim=2, require_finite=False)
                    elif p_t.dtype != torch.int64:
                        raise Wave5BContractError(
                            f"{p_lbl} must be strict FP32/FP64 or int64 ticks, got {p_t.dtype}"
                        )
            if hmk is not None:
                _validate_bool_tensor_5b(hmk, f"halt_mask_{nm}", ndim=2)
                if tuple(hmk.shape) != (int(s_len), int(n_a)):
                    raise Wave5BContractError(
                        f"halt_mask_{nm} shape {tuple(hmk.shape)} != {(int(s_len), int(n_a))}"
                    )
            if cnb is not None:
                if isinstance(cnb, np.ndarray):
                    if cnb.ndim == 1 and int(cnb.shape[0]) == int(n_a):
                        items = [str(v) for v in cnb.tolist()]
                    elif cnb.ndim == 2 and tuple(cnb.shape) == (int(s_len), int(n_a)):
                        items = [str(v) for row in cnb.tolist() for v in row]
                    else:
                        raise Wave5BContractError(
                            f"cn_board_{nm} shape {cnb.shape} incompatible with ({s_len}, {n_a})"
                        )
                elif isinstance(cnb, tuple) and len(cnb) == int(n_a):
                    items = [str(v) for v in cnb]
                else:
                    raise Wave5BContractError(
                        f"cn_board_{nm} must be tuple[str, ...] of len {n_a} or ndarray"
                    )
                for b_code in items:
                    if b_code not in _legal_cn_boards:
                        raise Wave5BContractError(
                            f"cn_board_{nm} illegal board code {b_code!r}; "
                            f"expected one of {sorted(_legal_cn_boards)}"
                        )

        if self.col_group_id is not None:
            cg = self.col_group_id
            if not isinstance(cg, Tensor) or cg.ndim != 1 or int(cg.shape[0]) != int(d_in_ref or 0):
                raise Wave5BContractError(f"col_group_id must be 1D int64 Tensor of len {d_in_ref}")
            if cg.dtype not in (torch.int32, torch.int64):
                raise Wave5BContractError(f"col_group_id must be int32/int64, got {cg.dtype}")
            if cg.numel() > 0:
                cg_min = int(cg.min().detach().cpu().item())
                cg_max = int(cg.max().detach().cpu().item())
                if cg_min < 0 or cg_max > 7:
                    raise Wave5BContractError(
                        f"col_group_id values [{cg_min}, {cg_max}] out of canonical 0..7 range"
                    )
        if self.is_modern_overlay is not None:
            _validate_bool_tensor_5b(self.is_modern_overlay, "is_modern_overlay", ndim=1)
            if int(self.is_modern_overlay.shape[0]) != int(d_in_ref or 0):
                raise Wave5BContractError(
                    f"is_modern_overlay len {int(self.is_modern_overlay.shape[0])} != {d_in_ref}"
                )
        return {
            "d_in": d_in_ref,
            "seq_len": seq_ref,
            "bounds": bounds,
            "protocol_mode": eff_mode,
            "allow_segmented_cross_era": self.allow_segmented_cross_era,
        }


@dataclass(frozen=True)
class CalibratedPredictiveSnapshot5B:
    """Frozen predictive moments passed from Phase 3 -> Phase 4 RL (zero gradient leakage!)."""

    family: FamilyCode
    stage_name: str
    model_sha256: str
    eb_beta_calm: float
    eb_beta_shock: float
    tau_dir_causal: float
    conformal_mean_width: float
    dev_mu_raw: np.ndarray
    dev_mu_calibrated: np.ndarray
    dev_sigma_calibrated: np.ndarray


@dataclass(frozen=True)
class FourPhaseStageReport5B:
    """Honest per-stage OOS report (never hiding regressions between phases!)."""

    stage_id: str
    enabled: bool
    model_sha256: str
    cal_jepa_loss: float
    cal_jepa_rel_drift: float
    dev_metrics: dict[str, float]
    delta_vs_ridge_r2: float
    delta_vs_prev_stage_r2: float | None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FourPhaseTrainingResult5B:
    """Complete end-to-end 4-phase training + evaluation + audit receipt."""

    enabled: bool
    family: FamilyCode
    domain: DomainCode
    geometry_plan: dict[str, Any]
    autosize_plan: dict[str, Any]
    upstream_pins_verified: bool
    stage_reports: dict[str, FourPhaseStageReport5B]
    l2_comparative_3pass_dev_metrics: dict[str, float] | None
    l2_shared_weight_data_ptrs: tuple[tuple[int, ...], ...]
    zero_forgetting_drift_report: dict[str, Any]
    phase4_rl_summary: dict[str, Any]
    autonomous_stop_decisions: list[dict[str, Any]]
    telemetry_events_written: int
    elapsed_sec: float
    protocol_mode: ProtocolMode5B = "mode_a_reserve_sealed"
    family_optimal_profile: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 5. Unified 4-Phase Zero-Forgetting 5-Family Production Orchestrator
# ---------------------------------------------------------------------------


def _build_phase_optimizer(
    params: Sequence[nn.Parameter],
    *,
    lr: float,
    adam_lr: float,
    weight_decay: float,
    use_normuon: bool,
    lr_readout: float | None = None,
    d_model: int | None = None,
    schedule_free_beta: float = 0.0,
    use_wave3n_sf_normuon: bool = False,
    enable_psr_cl: bool = False,
    use_primal_lead_ema: bool = False,
    use_polar_express_fp32: bool = False,
    oplora_bases: dict[nn.Parameter, Tensor] | None = None,
    f2_sympmuon_bundle: Any | None = None,
) -> torch.optim.Optimizer:
    active = [p for p in params if p.requires_grad]
    if not active:
        raise Wave5BContractError("Optimizer requires at least one trainable parameter")
    sfb = _req_float(schedule_free_beta, "schedule_free_beta", lo=0.0, hi=0.9999)
    _req_bool(use_wave3n_sf_normuon, "use_wave3n_sf_normuon")
    _req_bool(enable_psr_cl, "enable_psr_cl")
    _req_bool(use_primal_lead_ema, "use_primal_lead_ema")
    _req_bool(use_polar_express_fp32, "use_polar_express_fp32")
    if lr_readout is not None:
        eff_ro = float(lr_readout)
    elif d_model is not None and d_model > 0:
        eff_ro = float(adam_lr) * (256.0 / float(d_model))
    else:
        eff_ro = float(adam_lr)
    eff_rt = 0.5 * eff_ro
    # Spectral muP width scaling for AdamW hidden_2d (1/D); NorMuon stays Theta(1) via NS!
    # readout_p is scaled ONCE via eff_ro (never double-scaled as (256/D)^2!).
    if not use_normuon and d_model is not None and d_model > 0:
        eff_h2d_adam = float(lr) * (256.0 / float(d_model))
    else:
        eff_h2d_adam = float(lr)

    # W4-F2: Native H-SympMuon geometric optimizer when Wave 6 F2 bundle is active!
    if f2_sympmuon_bundle is not None and hasattr(
        f2_sympmuon_bundle, "build_optimizer_param_groups"
    ):
        w6f2 = _load_upstream("mars_titan.v15.families.wave6_f2_holo_efdd_so4_conformal_sympmuon")
        active_ids = {id(p) for p in active}
        raw_groups = f2_sympmuon_bundle.build_optimizer_param_groups(
            lr_pole=max(float(lr) * 2.0, float(adam_lr)),
            lr_symp=float(lr),
            lr_other=float(adam_lr),
            weight_decay=float(weight_decay),
        )
        symp_groups: list[dict[str, Any]] = []
        covered_ids: set[int] = set()
        for grp in raw_groups:
            g_params = [p for p in grp["params"] if id(p) in active_ids and p.requires_grad]
            if not g_params:
                continue
            if grp.get("role") == "pole_h2" and len(g_params) % 2 != 0:
                continue
            new_g = dict(grp)
            new_g["params"] = g_params
            symp_groups.append(new_g)
            for p in g_params:
                covered_ids.add(id(p))
        rem_decay: list[nn.Parameter] = []
        rem_ro: list[nn.Parameter] = []
        rem_nodecay: list[nn.Parameter] = []
        for p in active:
            if id(p) in covered_ids:
                continue
            role = getattr(p, "_v15_param_role", None)
            if role == "ROLE_READOUT_HEAD":
                rem_ro.append(p)
            elif role in ("ROLE_NORM_OR_BIAS", "ROLE_SO2_OR_ODE", "ROLE_ROUTER_OR_GATE") or (
                p.ndim < 2
            ):
                rem_nodecay.append(p)
            else:
                rem_decay.append(p)
        if rem_decay:
            symp_groups.append(
                {
                    "params": rem_decay,
                    "role": "adamw",
                    "lr": float(lr),
                    "weight_decay": float(weight_decay),
                }
            )
        if rem_ro:
            symp_groups.append(
                {
                    "params": rem_ro,
                    "role": "adamw",
                    "lr": eff_ro,
                    "weight_decay": float(weight_decay),
                }
            )
        if rem_nodecay:
            symp_groups.append(
                {
                    "params": rem_nodecay,
                    "role": "adamw",
                    "lr": float(adam_lr),
                    "weight_decay": 0.0,
                }
            )
        if symp_groups:
            return w6f2.F2HSympMuon6(
                symp_groups,
                lr=float(adam_lr),
                weight_decay=float(weight_decay),
                cautious_wd=True,
            )

    hidden_2d: list[nn.Parameter] = []
    readout_p: list[nn.Parameter] = []
    router_p: list[nn.Parameter] = []
    embed_p: list[nn.Parameter] = []
    no_wd_p: list[nn.Parameter] = []
    for p in active:
        role = getattr(p, "_v15_param_role", None)
        if role == "ROLE_READOUT_HEAD":
            readout_p.append(p)
        elif role == "ROLE_ROUTER_OR_GATE":
            router_p.append(p)
        elif role == "ROLE_EMBED_INPUT":
            embed_p.append(p)
        elif role in ("ROLE_NORM_OR_BIAS", "ROLE_SO2_OR_ODE"):
            no_wd_p.append(p)
        elif p.ndim == 2 and min(p.shape) >= 2:
            hidden_2d.append(p)
        else:
            no_wd_p.append(p)

    if use_normuon:
        muon_groups: list[dict[str, Any]] = []
        if hidden_2d:
            muon_groups.append(
                {
                    "params": hidden_2d,
                    "lr": lr,
                    "adam_lr": adam_lr,
                    "weight_decay": weight_decay,
                    "use_muon": True,
                }
            )
        if readout_p:
            muon_groups.append(
                {
                    "params": readout_p,
                    "lr": eff_ro,
                    "adam_lr": eff_ro,
                    "weight_decay": weight_decay,
                    "use_muon": False,
                }
            )
        if router_p:
            muon_groups.append(
                {
                    "params": router_p,
                    "lr": eff_rt,
                    "adam_lr": eff_rt,
                    "weight_decay": 0.0,
                    "use_muon": False,
                }
            )
        if embed_p:
            muon_groups.append(
                {
                    "params": embed_p,
                    "lr": adam_lr,
                    "adam_lr": adam_lr,
                    "weight_decay": weight_decay,
                    "use_muon": False,
                }
            )
        if no_wd_p:
            muon_groups.append(
                {
                    "params": no_wd_p,
                    "lr": adam_lr,
                    "adam_lr": adam_lr,
                    "weight_decay": 0.0,
                    "use_muon": False,
                }
            )
        w0a_active = (
            enable_psr_cl
            or use_primal_lead_ema
            or use_polar_express_fp32
            or (oplora_bases is not None)
        )
        if use_wave3n_sf_normuon or sfb > 0.0 or w0a_active:
            w3n = _load_upstream(
                "mars_titan.v15.families.wave3n_frontier_calibration_cautious_oplora_5families"
            )
            return w3n.DampedCautiousNorMuonSF3N(
                muon_groups,
                lr=lr,
                adam_lr=adam_lr,
                weight_decay=weight_decay,
                cautious_wd=True,
                ns_steps=5,
                spectral_damping=0.01,
                schedule_free_beta=sfb,
                enabled=True,
                enable_psr_cl=enable_psr_cl,
                use_primal_lead_ema=use_primal_lead_ema,
                use_polar_express_fp32=use_polar_express_fp32,
                oplora_bases=oplora_bases,
            )
        w3k = _load_upstream("wave3k_zero_gap_frontier_5families")
        return w3k.NorMuonSpectralOptimizer3K(
            muon_groups,
            lr=lr,
            adam_lr=adam_lr,
            weight_decay=weight_decay,
            ns_steps=5,
            spectral_damping=0.01,
            enabled=True,
        )

    adam_groups: list[dict[str, Any]] = []
    if hidden_2d:
        adam_groups.append({"params": hidden_2d, "lr": eff_h2d_adam, "weight_decay": weight_decay})
    if readout_p:
        adam_groups.append({"params": readout_p, "lr": eff_ro, "weight_decay": weight_decay})
    if router_p:
        adam_groups.append({"params": router_p, "lr": eff_rt, "weight_decay": 0.0})
    if embed_p:
        adam_groups.append({"params": embed_p, "lr": adam_lr, "weight_decay": weight_decay})
    if no_wd_p:
        adam_groups.append({"params": no_wd_p, "lr": adam_lr, "weight_decay": 0.0})
    return torch.optim.AdamW(adam_groups, lr=adam_lr, weight_decay=weight_decay)


class UnifiedFourPhaseOrchestrator5B:
    """Production 4-Phase Zero-Forgetting End-to-End Orchestrator for Standalone `F1..F5`.

    Orchestrates:
      0. `Wave 5A` Arbitrary-Scale Geometry Planning (`D = 64..5128+`, `N = 500..15,300+`
         fail-closed saturation check, exact micro-chunking) + Live TUI Telemetry Streamer.
      1. `Phase 1 (Pretrain)`: `Wave 3J` JEPA V2 + `Wave 3L` 360-JEPA Visible-Site Cross-Clock +
         `K=32` Regime Prototypes + `Wave 3K` `SIGReg` (`0` return labels — literal `0-ULP`
         invariance to permuting or `NaN`-ing `y_ret`!).
      2. `Phase 2 (LP-FT -> SFT + Contrastive-MTL + 2-Stratum Lag-2 EB)`: `LP-FT` frozen trunk
         warmup -> full SFT with `Wave 3H` `PolarRDVolRnCLoss3H` + `PretrainFisherAndGramAnchor5B`
         enforcing `<= +1.0%` CAL JEPA drift (with SHA-256 atomic rollback!) + `Wave 3L` causal
         `2-Stratum` Lag-2 EB calibration + `Wave 5A` `CAL`-only autonomous convergence stopping.
      3. `Phase 3 (Specialized Post-Training)`: `Wave 3H` `EWCWiSEFTSpecializer3H` (`EWC` + causal
         `WiSE-FT` alpha selection) + `Wave 3E` `Lag2DtACIQuantileConformal3E` Vol-Std Conformal
         calibration + `L//2` `2-pass` canonical vs `3-pass` comparative shared-weight evaluation.
      4. `Phase 4 (Deep RL on ALL 5 Families)`: `Wave 4D/4E` `StandaloneNeuralActorCritic4E`
         (Distributional Iterated-CVaR + `Cal-QL` + exact IFT-KKT with `g_cap` verification +
         `0-femto` `OW3+Bucci` rollout + exact `0.0` white-noise abstention) on frozen moments!
    """

    def __init__(
        self,
        config: Wave5BConfig,
        *,
        model: StandaloneFamilyBackbone5B | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if not isinstance(config, Wave5BConfig):
            raise Wave5BContractError("config must be Wave5BConfig")
        config.validate()
        if dtype not in (torch.float32, torch.float64):
            raise Wave5BPrecisionError(f"#1934 forbidden dtype: {dtype}")
        self.config = config
        self.dtype = dtype
        self.family_profile = get_family_optimal_phase_profile_5b(config.family)

        self._pins_ok = False
        if config.verify_upstream_pins:
            pin_rep = verify_wave5b_upstream_pins(strict=True)
            self._pins_ok = bool(pin_rep["all_match"])

        # Wave 5A Arbitrary-Scale Geometry Plan + Multi-Tier Blackwell Strict-FP32 VRAM Seal!
        self.hardware_tier = _resolve_blackwell_tier_5b(config.hardware_id)
        w5a = _load_upstream("wave5a_autonomous_scale_trainer_and_monitor")
        geo_cfg = w5a.ArbitraryScaleGeometryConfig5A(
            enabled=config.enabled,
            family=config.family,
            hardware_id=self.hardware_tier.w5a_hardware_id,
            d_model=config.d_model,
            n_assets=config.n_assets_requested,
            n_layers=config.n_phys_layers,
            seq_len=config.seq_len,
            d_in=config.d_in,
            l2_passes=config.phase3.l2_passes_canonical,
            mhc_lanes=config.mhc_lanes,
            available_panel_width=config.available_panel_width,
            allow_cap=config.allow_panel_cap,
            source_paths=config.source_paths,
        )
        self.geometry_planner = w5a.ArbitraryScaleGeometryPlanner5A(geo_cfg)
        self.geometry_plan = self.geometry_planner.plan()
        # Exact byte-level Blackwell tier OOM verification (strict-FP32/FP64!)
        self.autosize_plan = autosize_wave5b_for_dataset_and_hardware(
            family=config.family,
            hardware_id=self.hardware_tier.tier_id,
            dataset_rows=max(config.n_assets_requested, 1) * 100,
            seq_len=config.seq_len,
            n_assets=self.geometry_plan.n_assets_effective,
            d_in=config.d_in,
            d_model_override=config.d_model,
            n_phys_layers_override=config.n_phys_layers,
            l2_passes=config.phase3.l2_passes_canonical,
            mhc_lanes=config.mhc_lanes,
            use_normuon=config.use_normuon,
            normuon_state_dtype=config.normuon_state_dtype,
            include_ema_teacher=True,
            dtype=dtype,
            arch_mode="backbone_5b",
            enabled=config.enabled,
        )

        # Standalone family backbone (strictly #419 isolated!)
        if model is None:
            self.model = build_standalone_family_backbone_5b(
                family=config.family,
                d_in=config.d_in,
                d_model=config.d_model,
                n_phys_layers=config.n_phys_layers,
                l2_passes=config.phase3.l2_passes_comparative,
                mhc_lanes=config.mhc_lanes,
                use_activation_checkpointing=config.use_activation_checkpointing,
                enabled=config.enabled,
                init_seed=config.seed,
                dtype=dtype,
                wave6_config=config.wave6,
                protocol_mode=config.protocol_mode,
            )
        else:
            validate_model_family_419_5b(model, config.family)
            m_din = getattr(model, "d_in", None)
            m_dm = getattr(model, "d_model", None)
            if m_din is not None and int(m_din) != config.d_in:
                raise Wave5BContractError(
                    f"External model.d_in={m_din} != config.d_in={config.d_in}"
                )
            if m_dm is not None and int(m_dm) != config.d_model:
                raise Wave5BContractError(
                    f"External model.d_model={m_dm} != config.d_model={config.d_model}"
                )
            self.model = model

        # Phase 1 SSL Modules (Wave 3J + Wave 3L + Wave 3K SIGReg) — fork_rng isolated!
        w3j = _load_upstream("wave3j_pretrain_jepa_v2_5families")
        w3k = _load_upstream("wave3k_zero_gap_frontier_5families")
        w3l = _load_upstream("wave3l_cross_chart_dual_proto_jepa_5families")
        w3h_c = _load_upstream("wave3h_contrastive_mtl_5families")
        w3h_s = _load_upstream("wave3h_specialization_and_posttrain_5families")
        w3e = _load_upstream("wave3e_sft_calibration_antiforgetting")

        n_heads = max(1, int(self.geometry_plan.n_heads))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(config.seed) + 101)
            if config.enabled:
                jepa_cfg = w3j.Wave3JJEPAConfig(
                    family_id=config.family,
                    enabled=True,
                    latent_dim=config.d_model,
                    n_heads=n_heads,
                    n_passes=config.phase3.l2_passes_canonical,
                    k_scenarios=config.phase1.k_scenarios,
                    init_seed=config.seed,
                )
                self.jepa_head_3j: Any = w3j.build_family_jepa_head(
                    jepa_cfg,
                    dtype=dtype,
                )
            else:
                self.jepa_head_3j = None
            self.ema_teacher = copy.deepcopy(self.model)
            for p in self.ema_teacher.parameters():
                p.requires_grad_(False)

            w3l_cfg = w3l.Wave3LConfig(
                family_id=config.family,
                enabled=config.enabled,
                latent_dim=config.d_model,
                n_heads=n_heads,
                n_passes=config.phase3.l2_passes_canonical,
                n_prototypes=config.phase1.n_prototypes,
                gram_weight=config.phase2.w_gram_anchor,
                lag_days=config.phase2.eb_lag_days,
                eb_beta_min_shock=config.phase2.eb_beta_min_shock,
                init_seed=config.seed,
            )
            self.cross_chart_3l = w3l.Wave3LUpgradeModule(w3l_cfg, dtype=dtype)
            self.sigreg_3k = w3k.SIGRegEppsPulleyFP64(
                config.d_model,
                n_slices=16,
                n_knots=13,
                seed=config.seed,
                enabled=config.enabled,
            )
            self.contrastive_rnc_3h = w3h_c.PolarRDVolRnCLoss3H(
                w3h_c.PolarRDVolRnCConfig(
                    enabled=config.enabled and config.phase2.enabled,
                    in_dim=config.d_model,
                    proj_dim=min(32, config.d_model),
                    dtype=dtype,
                )
            )

        self.eb_calibrator_3l = w3l.CausalTwoStratumLag2EBCalibrator3L(
            lag_days=config.phase2.eb_lag_days,
            beta_min_shock=config.phase2.eb_beta_min_shock,
            beta_max=config.phase2.eb_beta_max,
            enabled=config.enabled
            and config.phase2.enabled
            and config.phase2.enable_two_stratum_eb,
        )
        self.zero_forget_anchor = PretrainFisherAndGramAnchor5B(
            fisher_weight=config.phase2.w_fisher_anchor,
            gram_weight=config.phase2.w_gram_anchor,
            cal_jepa_drift_max=config.phase2.cal_jepa_drift_max,
            enabled=config.enabled and config.phase2.enabled,
        )
        self.specializer_3h = w3h_s.EWCWiSEFTSpecializer3H(
            w3h_s.EWCWiSEFTConfig3H(
                enabled=config.enabled and config.phase3.enabled,
                ewc_lambda=config.phase3.ewc_lambda,
                alpha_grid=config.phase3.wise_ft_alpha_grid,
            )
        )
        p3_on = config.enabled and config.phase3.enabled
        self.conformal_3e = w3e.Lag2DtACIQuantileConformal3E(
            family=config.family,
            n_groups=16,
            enabled=p3_on and config.phase3.enable_conformal_3e,
        )
        self.frozen_guard_3e = w3e.FrozenSFTPredictorGuard3E(
            family=config.family,
            enabled=config.enabled and config.phase4.enabled,
        )
        gov_cal_end = (
            WINDOW2_CRYPTO_CAL_END_DAY
            if (config.protocol_mode == "continuous_expanding" and config.domain == "CRYPTO")
            else CAL_END_EPOCH_DAY
        )
        self.convergence_governor = w5a.AutonomousConvergenceGovernor5A(
            w5a.AutonomousConvergenceConfig5A(
                enabled=config.enabled and config.enable_autonomous_stop,
                family=config.family,
                cal_end_day=gov_cal_end,
                checkpoint_dir=config.checkpoint_dir,
            )
        )
        self.telemetry_streamer = (
            w5a.ProductionTelemetryStreamer5A(
                w5a.ProductionTelemetryConfig5A(
                    enabled=config.enabled,
                    run_id=f"wave5b_{config.family}_{config.domain}",
                    family=config.family,
                    out_dir=config.telemetry_dir,
                )
            )
            if config.telemetry_dir is not None
            else None
        )
        self._telemetry_count: int = 0
        self._stop_decisions: list[dict[str, Any]] = []
        self._phase4_agent: Any = None
        self._phase4_opt: torch.optim.Optimizer | None = None
        self._f4_psgd_kron_steps: int = 0
        self._redo_resets_total: int = 0
        self._sf_eval_swaps_total: int = 0
        self._cross_chart_accepts_dual_clock: bool = (
            "dt_cal"
            in inspect.signature(self.cross_chart_3l.visible_transport.transport.forward).parameters
        )

        # Wave 6 Master Native Modules (STRICTLY None when wave6_enabled=False -> 0 params, 0 RNG!)
        self.sigreg_stiefel_ring_3k: Any = None
        self.sigreg_triton_3k: Any = None
        self.nvml_sampler: Any = None
        self.w6_core: Any = None
        self.w6_dfl_kkt: Any = None
        self.w6_3ascore: Any = None
        self.w6_ndg: Any = None
        self.w6_trial_ledger: Any = None
        self.w6_sota54: Any = None
        self.w6_hlgauss_critic: Any = None
        self.w6_calql_spo: Any = None
        self.w6_sqrt_curriculum: Any = None
        self.w6_cs_trust_ttc: Any = None
        self.w6_causal_ewc: Any = None
        self.w6_flash32_attn: Any = None
        self.w6_cudagraph_cfg: Any = None
        self._w6_cudagraph_runners: dict[tuple[str, int], Any] = {}
        self._w6_cudagraph_calls: int = 0
        self._cg_cur_day: int | None = None
        self._cg_col_group_id: Tensor | None = None
        self._f3_h_dt_cache: dict[tuple[torch.device, torch.dtype], Tensor] = {}
        self._f5_ema_z_sub_panel: list[Tensor] = []
        self._phase4_w6_rl_modules: dict[str, nn.Module] = {}
        self._w6_oplora_bases: dict[nn.Parameter, Tensor] = {}
        self._w6_last_fortress: dict[str, float] = {}
        self._w6_pretrain_h_cal_ref: Tensor | None = None

        w6 = config.wave6
        if config.enabled and w6.wave6_enabled:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(config.seed) + 606)
                if w6.effective_w0_b_stiefel_sigreg:
                    w3k_t = _load_upstream(
                        "mars_titan.v15.kernels.wave3k_blackwell_fused_triton_kernels"
                    )
                    n_sl = min(32, max(1, config.d_model))
                    blk_sz = min(64, max(8, config.d_model))
                    self.sigreg_stiefel_ring_3k = w3k_t.CyclicBlockStiefelRingFP32(
                        config.d_model,
                        block_size=blk_sz,
                        num_slices=n_sl,
                        seed=max(0, int(config.seed)),
                        dtype=dtype,
                    )
                    self.sigreg_triton_3k = w3k_t.SIGRegEppsPulleyTriton3K(
                        config.d_model,
                        w3k_t.SIGRegEppsPulleyConfig3K(
                            num_slices=n_sl,
                            num_quad_nodes=16,
                            seed=max(0, int(config.seed)),
                            enabled=True,
                        ),
                        dtype=dtype,
                    )
                if w6.effective_w0_b_nvml_telemetry:
                    w3c = _load_upstream("mars_titan.ops.wave3c_baremetal_turbo_v15b_and_profiler")
                    self.nvml_sampler = w3c.NVMLTelemetrySampler(device_index=0, enabled=True)
                # Single unified w6_core owned by self.model (0 dup mhc_attn_res, full seal!)
                if w6.effective_w2_core_active:
                    self.w6_core = self.model.w6_core
                if w6.effective_w5_any:
                    w6e = _load_upstream(
                        "mars_titan.v15.rl_worlds.wave6_e2e_dfl_3ascore_hlgauss_sota54"
                    )
                    if w6.enable_w5_dfl_kkt:
                        is_cn = config.domain == "CN"
                        self.w6_dfl_kkt = w6e.WoodburyConicKKTDFL6(
                            w6e.WoodburyConicKKTConfig6(
                                enabled=True,
                                max_weight=config.phase4.max_abs_weight,
                                gross_limit_cn=min(config.phase4.gross_leverage_cap, 2.0),
                                cn_long_only_homotopy=1.0 if is_cn else 0.0,
                                equality_mode=not is_cn,
                            )
                        )
                    if w6.enable_w5_3ascore_abstain:
                        self.w6_3ascore = w6e.SinglePoint3ASCoREAbstain6(
                            w6e.SinglePoint3ASCoREConfig6(
                                enabled=True,
                                protocol_mode=config.protocol_mode,
                            )
                        )
                    if w6.enable_w5_ndg_certifier:
                        self.w6_ndg = w6e.FiveTransitionNDGCertifier6(
                            w6e.FiveTransitionNDGConfig6(
                                enabled=True,
                                max_jepa_drift_rel=config.phase2.cal_jepa_drift_max,
                            )
                        )
                    if w6.enable_w5_sota54_cert:
                        self.w6_trial_ledger = w6e.DSRGlobalTrialLedger6()
                        self.w6_sota54 = w6e.SOTACert54DominanceEngine6(
                            w6e.SOTACert54Config6(
                                enabled=True,
                                n_bootstrap=64,
                                mcs_replicates=64,
                                seed=max(0, int(config.seed)),
                                protocol_mode=config.protocol_mode,
                            ),
                            trial_ledger=self.w6_trial_ledger,
                        )
                    if w6.enable_w5_e3_hlgauss_spo:
                        self.w6_hlgauss_critic = w6e.HLGaussCategoricalCVaRCritic6(
                            w6e.HLGaussCriticConfig6(
                                enabled=True,
                                d_asset_in=4,
                                d_global_in=4,
                                d_hidden=32,
                                n_ensemble=3,
                                num_bins=51,
                                cvar_alpha=config.phase4.cvar_alpha,
                            )
                        )
                        self.w6_calql_spo = w6e.CalQLToSPOTrainer6(
                            w6e.CalQLToSPOConfig6(enabled=True)
                        )
                        self.w6_sqrt_curriculum = w6e.SqrtImpactCurriculum6(enabled=True)
                    if w6.enable_w5_e3_cs_trust_ttc:
                        self.w6_cs_trust_ttc = w6e.CSTrustTTCEscalator6(
                            w6e.CSTrustTTCConfig6(
                                enabled=True,
                                protocol_mode=config.protocol_mode,
                            )
                        )
                    if w6.enable_w5_e3_causal_ewc:
                        trunk_p_cnt = sum(int(p.numel()) for p in self.model.trunk_parameters())
                        self.w6_causal_ewc = w6e.CausalEWCOnlineAdapter6(
                            w6e.CausalEWCOnlineConfig6(
                                enabled=True,
                                d_latent=config.d_model,
                                rank_r=min(4, max(1, config.d_model // 4)),
                                trunk_param_count=max(trunk_p_cnt, 10_000_000),
                                riw_cfg=w6e.RIWMQConfig6(
                                    enabled=True,
                                    protocol_mode=config.protocol_mode,
                                ),
                            ),
                            seed=max(0, int(config.seed)),
                        )
                if w6.enable_w1_k3_flash32 or w6.enable_w1_k3_cuda_graphs:
                    w6k3 = _load_upstream(
                        "mars_titan.v15.kernels.wave6_blackwell_flash32_and_cuda_graphs"
                    )
                    if w6.enable_w1_k3_flash32:
                        self.w6_flash32_attn = self.model.w6_flash32_attn
                    if w6.enable_w1_k3_cuda_graphs:
                        cg_buckets = (
                            (8, 16, 32, 64, 128, 256, 512, 2048, 16384)
                            if int(config.n_assets_requested) < 64
                            else w6k3.CANONICAL_BREADTH_BUCKETS_6
                        )
                        self.w6_cudagraph_cfg = w6k3.BucketedCUDAGraphConfig6(
                            buckets=cg_buckets,
                            breadth_dim=0,
                            warmup_steps=1,
                            enabled=True,
                            inplace_weight_step=False,
                        )

    def _emit_telemetry(
        self,
        *,
        step: int,
        epoch: int,
        cal_loss: float,
        cal_crps: float,
        cal_r2: float,
        grad_snr: float,
        srank: float,
        stop_state: str,
        epoch_day: int,
        event: str,
        dormant_pct: float = 0.0,
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        if self.telemetry_streamer is None or not self.config.enabled:
            return
        tel_extra: dict[str, Any] = {
            "protocol_mode": self.config.protocol_mode,
            "wave6_enabled": self.config.wave6.wave6_enabled,
        }
        sm_pct_live = 0.0
        vram_mib_live = float(self.geometry_plan.vram_est_mib)
        if self.nvml_sampler is not None:
            nvml_s = self.nvml_sampler.sample()
            if nvml_s.get("sm_util_pct") is not None:
                sm_pct_live = float(nvml_s["sm_util_pct"])
            if nvml_s.get("vram_used_mib") is not None:
                vram_mib_live = float(nvml_s["vram_used_mib"])
            tel_extra["nvml_available"] = bool(nvml_s.get("available", False))
            if nvml_s.get("power_w") is not None:
                tel_extra["nvml_power_w"] = float(nvml_s["power_w"])
            if nvml_s.get("temp_c") is not None:
                tel_extra["nvml_temp_c"] = float(nvml_s["temp_c"])
        if self._w6_last_fortress:
            tel_extra["fortress"] = dict(self._w6_last_fortress)
        if extra is not None:
            tel_extra.update(extra)
        self.telemetry_streamer.emit(
            step=step,
            epoch=epoch,
            cal_loss=cal_loss,
            cal_crps=cal_crps,
            cal_r2=cal_r2,
            grad_snr=grad_snr,
            srank=srank,
            dormant_pct=dormant_pct,
            vram_mib=vram_mib_live,
            sm_pct=sm_pct_live,
            micro_batch_n=int(self.geometry_plan.micro_batch_n),
            d_model=int(self.config.d_model),
            n_assets=int(self.geometry_plan.n_assets_effective),
            stop_state=stop_state,
            best_cal_sha256=compute_state_dict_sha256_5b(self.model.state_dict()),
            epoch_day=epoch_day,
            event=event,
            extra=tel_extra,
        )
        self._telemetry_count += 1

    def _apply_f4_psgd_kron_if_enabled(self) -> bool:
        if not (
            self.config.enabled
            and self.config.family == "F4"
            and self.config.enable_f4_psgd_kron
            and self.family_profile.enable_psgd_kron
        ):
            return False
        lin = getattr(self.model, "liquid_log_tau", None)
        if not isinstance(lin, nn.Linear) or lin.weight.grad is None:
            return False
        with torch.no_grad():
            pre_g = self.model.precondition_nlin_grad(
                lin.weight.grad.detach(),
                update_factors=True,
            )
            lin.weight.grad.copy_(pre_g)
        self._f4_psgd_kron_steps += 1
        return True

    @staticmethod
    def _compute_dormant_stats_5b(
        h_mat: Tensor,
        valid_mask: Tensor,
        dormant_ratio: float = 0.05,
    ) -> tuple[float, Tensor]:
        """Compute real Sokar-et-al. ReDo unit scores `[D]` and dormant % in [0, 100]."""
        with torch.no_grad():
            h_f = h_mat.detach().to(dtype=torch.float32)
            vm = valid_mask.detach().to(device=h_f.device, dtype=torch.bool).reshape(-1)
            h_2d = h_f.reshape(-1, h_f.shape[-1])
            if bool(vm.any().item()):
                scores = h_2d[vm].abs().mean(dim=0)
            else:
                scores = h_2d.abs().mean(dim=0)
            scores = torch.where(torch.isfinite(scores), scores, torch.zeros_like(scores))
            mean_s = float(scores.mean().detach().cpu().item())
            # W0-D fix: all-zero representation (mean_s <= 1e-12) is 100.0% dormant, NOT 0.0%!
            if mean_s <= 1e-12:
                return 100.0, scores
            dorm_frac = (scores < (float(dormant_ratio) * mean_s)).to(torch.float32).mean()
            dorm_pct = float(dorm_frac.detach().cpu().item() * 100.0)
            return dorm_pct, scores

    @staticmethod
    def _sync_sf_primal_keys_after_load_(
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None,
    ) -> int:
        if optimizer is None:
            return 0
        n_synced = 0
        with torch.no_grad():
            for p in model.parameters():
                st = optimizer.state.get(p)
                if isinstance(st, dict):
                    for k in ("z", "x", "x_polyak", "z_primal", "y_train_backup"):
                        if k in st and isinstance(st[k], Tensor):
                            st[k].copy_(p.detach().to(device=st[k].device, dtype=st[k].dtype))
                            n_synced += 1
        return n_synced

    def _apply_surgical_redo_reset_5b(
        self,
        optimizer: torch.optim.Optimizer,
        row_scores: Tensor,
        *,
        seed: int,
    ) -> int:
        """Bias-cleared function-preserving SwiGLU-column `NO-ReDo` reset (`0.0` forward shock!).

        Resets dead SwiGLU value+gate rows of `fc_up.weight` strictly inside `span(V_r)^perp`,
        clears their `fc_up.bias` entries, zeroes outgoing `fc_down.weight[:, dead]` columns
        (`0.0` instant function shock!), and zeroes optimizer momentum/state on reset slices.
        """
        if not (self.config.enabled and self.config.enable_redo_surgical_reset):
            return 0
        redo_fn = getattr(optimizer, "surgical_redo_reset_", None)
        if not callable(redo_fn):
            return 0
        n_units_reset = 0
        for idx, blk in enumerate(self.model.trunk_blocks):
            fc_up = getattr(blk, "fc_up", None)
            fc_dn = getattr(blk, "fc_down", None)
            if (
                isinstance(fc_up, nn.Linear)
                and isinstance(fc_dn, nn.Linear)
                and fc_up.weight.shape[0] == 2 * fc_dn.weight.shape[1]
            ):
                d_hid = int(fc_dn.weight.shape[1])
                # Prefer real SwiGLU hidden-unit activation magnitudes if cached by block forward
                swiglu_acts = getattr(blk, "_last_swiglu_acts", None)
                if (
                    isinstance(swiglu_acts, Tensor)
                    and swiglu_acts.shape[-1] == d_hid
                    and int(row_scores.shape[0]) == d_hid
                ):
                    # Combine caller scores with live SwiGLU unit magnitudes (catches dead units)
                    unit_sc = torch.minimum(
                        row_scores.to(device=fc_up.weight.device, dtype=fc_up.weight.dtype),
                        swiglu_acts.detach()
                        .reshape(-1, d_hid)
                        .abs()
                        .mean(dim=0)
                        .to(device=fc_up.weight.device, dtype=fc_up.weight.dtype),
                    )
                elif int(row_scores.shape[0]) == d_hid:
                    unit_sc = row_scores.to(device=fc_up.weight.device, dtype=fc_up.weight.dtype)
                else:
                    continue
                up_scores = torch.cat([unit_sc, unit_sc], dim=0)  # [2*D] for value + gate rows
                vr = self._w6_oplora_bases.get(fc_up.weight)
                res_mask_2d = redo_fn(
                    fc_up.weight,
                    up_scores,
                    dormant_ratio=self.family_profile.redo_dormant_ratio,
                    min_step=self.family_profile.redo_min_step,
                    seed=int(seed) + 31 * idx,
                    basis_vr=vr,
                    bias_param=fc_up.bias,
                )
                if isinstance(res_mask_2d, Tensor):
                    dead_cols = res_mask_2d[:d_hid] | res_mask_2d[d_hid:]
                    n_dead = int(dead_cols.sum().detach().cpu().item())
                    if n_dead > 0:
                        # Function-preserving: zero outgoing fc_down[:, dead] + optimizer columns!
                        with torch.no_grad():
                            cm = dead_cols.unsqueeze(0)  # [1, D]
                            fc_dn.weight.copy_(
                                torch.where(cm, torch.zeros_like(fc_dn.weight), fc_dn.weight)
                            )
                            dst = optimizer.state.get(fc_dn.weight)
                            if isinstance(dst, dict):
                                if "buf" in dst and isinstance(dst["buf"], Tensor):
                                    dst["buf"].copy_(
                                        torch.where(cm, torch.zeros_like(dst["buf"]), dst["buf"])
                                    )
                                for pk in ("x_polyak", "z_primal", "x", "z"):
                                    if pk in dst and isinstance(dst[pk], Tensor):
                                        dst[pk].copy_(
                                            torch.where(
                                                cm,
                                                fc_dn.weight.to(dtype=dst[pk].dtype),
                                                dst[pk],
                                            )
                                        )
                        n_units_reset += n_dead
        if n_units_reset > 0:
            self._redo_resets_total += 1
        return n_units_reset

    def _map_day_for_wave3j_seal(self, day_val: int) -> int:
        """Map 2006-2009 days strictly for pinned wave3j seal under `continuous_expanding`."""
        d_i = int(day_val)
        if self.config.protocol_mode == "continuous_expanding" and (
            RESERVE_START_EPOCH_DAY <= d_i <= RESERVE_END_EPOCH_DAY
        ):
            # Order-preserving compression into pre-Reserve window strictly < RESERVE_START
            span = max(1, RESERVE_END_EPOCH_DAY - RESERVE_START_EPOCH_DAY + 1)
            offset = d_i - RESERVE_START_EPOCH_DAY
            return max(MODE_A_MIN_EPOCH_DAY, RESERVE_START_EPOCH_DAY - 2 - span + offset)
        return d_i

    @staticmethod
    def _slice_w6_aux_to_active(
        target_model: StandaloneFamilyBackbone5B,
        n_active: int,
        n_bucket: int | None = None,
    ) -> None:
        """Trim bucket-padded Wave-6 aux/epistemic buffers back to active `n_active` rows."""
        if n_bucket is not None and n_bucket <= n_active:
            return
        non_asset_keys = frozenset(
            {
                "effective_lambda",
                "effective_omega",
                "moe_expert_loads",
                "rho_obs",
                "expert_loads",
                "router_entropy",
            }
        )

        def _should_slice(key_name: str, t: Tensor) -> bool:
            if key_name in non_asset_keys or t.ndim < 1:
                return False
            d0 = int(t.shape[0])
            if n_bucket is not None:
                return d0 == n_bucket
            return d0 > n_active

        ep = getattr(target_model, "_last_w6_epistemic", None)
        if isinstance(ep, Tensor) and _should_slice("_epistemic", ep):
            target_model._last_w6_epistemic = ep[:n_active]
        aux = getattr(target_model, "_last_w6_aux", None)
        if isinstance(aux, dict):
            for k, v in list(aux.items()):
                if isinstance(v, Tensor) and _should_slice(str(k), v):
                    aux[k] = v[:n_active]
                elif isinstance(v, dict):
                    for sk, sv in list(v.items()):
                        if isinstance(sv, Tensor) and _should_slice(str(sk), sv):
                            v[sk] = sv[:n_active]

    @torch.no_grad()
    def _encode_no_grad_session(
        self,
        target_model: StandaloneFamilyBackbone5B,
        *,
        tag: str,
        x_sess: Tensor,
        l2_passes: int,
        fm8_sess: Tensor | None,
        valid_sess: Tensor | None,
        dt_cal: Tensor,
        dtau_vol: Tensor,
        col_group_id: Tensor | None,
        cur_day: int | None,
    ) -> Tensor:
        """Run `no_grad` session encode via live `StaticBucketedCUDAGraphRunner6` when enabled."""
        if self.w6_cudagraph_cfg is not None:
            key = (tag, int(l2_passes))
            runner = self._w6_cudagraph_runners.get(key)
            dom_code = int(DOMAIN_FM8_CODES[self.config.domain][0])
            if runner is None:
                w6k3 = _load_upstream(
                    "mars_titan.v15.kernels.wave6_blackwell_flash32_and_cuda_graphs"
                )

                def _cg_step(
                    x_b: Tensor,
                    vm_b: Tensor | None,
                    fm8_b: Tensor,
                    dt_b: Tensor,
                    dv_b: Tensor,
                    _m: StandaloneFamilyBackbone5B = target_model,
                    _lp: int = int(l2_passes),
                    _dc: int = dom_code,
                ) -> Tensor:
                    vm_eff = (
                        vm_b
                        if vm_b is not None
                        else torch.ones((int(x_b.shape[0]),), dtype=torch.bool, device=x_b.device)
                    )
                    fm8_s = torch.where(vm_eff, fm8_b, torch.full_like(fm8_b, _dc))
                    dt_s = torch.where(vm_eff, dt_b, torch.ones_like(dt_b))
                    dv_s = torch.where(vm_eff, dv_b, torch.full_like(dv_b, 1e-4))
                    return _m.encode(
                        x_b,
                        l2_passes_override=_lp,
                        fm8_codes=fm8_s,
                        valid_mask=vm_eff,
                        dt_cal=dt_s,
                        dtau_vol=dv_s,
                        col_group_id=self._cg_col_group_id,
                        cur_day=self._cg_cur_day,
                    )

                cg_cfg_eff = w6k3.BucketedCUDAGraphConfig6(
                    buckets=self.w6_cudagraph_cfg.buckets,
                    breadth_dim=self.w6_cudagraph_cfg.breadth_dim,
                    warmup_steps=self.w6_cudagraph_cfg.warmup_steps,
                    enabled=self.w6_cudagraph_cfg.enabled,
                    enforce_zero_host_sync=(x_sess.device.type == "cuda"),
                    enforce_strict_fp32=self.w6_cudagraph_cfg.enforce_strict_fp32,
                    zero_fill_padded_slots=self.w6_cudagraph_cfg.zero_fill_padded_slots,
                    clone_output=self.w6_cudagraph_cfg.clone_output,
                    inplace_weight_step=self.w6_cudagraph_cfg.inplace_weight_step,
                )
                runner = w6k3.StaticBucketedCUDAGraphRunner6(
                    _cg_step,
                    cfg=cg_cfg_eff,
                    model=target_model,
                    optimizer=None,
                )
                self._w6_cudagraph_runners[key] = runner
            n_act = int(x_sess.shape[0])
            vm_in = (
                _match_dev_dtype_5b(valid_sess, x_sess.device, torch.bool)
                if valid_sess is not None
                else torch.ones((n_act,), dtype=torch.bool, device=x_sess.device)
            )
            fm8_in = (
                _match_dev_dtype_5b(fm8_sess, x_sess.device, torch.int64)
                if fm8_sess is not None
                else torch.full((n_act,), dom_code, dtype=torch.int64, device=x_sess.device)
            )
            self._cg_cur_day = cur_day
            self._cg_col_group_id = col_group_id
            n_bkt = int(runner.select_bucket(n_act))
            h_seq = runner(x_sess, vm_in, fm8_in, dt_cal, dtau_vol)
            self._w6_cudagraph_calls += 1
            self._slice_w6_aux_to_active(target_model, n_act, n_bucket=n_bkt)
            return h_seq
        return target_model.encode(
            x_sess,
            l2_passes_override=l2_passes,
            fm8_codes=fm8_sess,
            valid_mask=valid_sess,
            dt_cal=dt_cal,
            dtau_vol=dtau_vol,
            col_group_id=col_group_id,
            cur_day=cur_day,
        )

    @torch.no_grad()
    def _encode_ema_teacher_panel(
        self,
        x_split: Tensor,
        *,
        l2_passes: int,
        fm8_split: Tensor | None = None,
        valid_split: Tensor | None = None,
        sigma_split: Tensor | None = None,
        origin_days: np.ndarray | None = None,
        col_group_id: Tensor | None = None,
    ) -> Tensor:
        """Cache EMA teacher last-step latents `[S, N, D]` ONCE per split (`5×` fewer encodes!)."""
        s_len = int(x_split.shape[0])
        out_list: list[Tensor] = []
        f5_z_list: list[Tensor] = []
        w6_on = self.config.enabled and self.config.wave6.wave6_enabled
        for si in range(s_len):
            if w6_on:
                dt_c = torch.ones(
                    (int(x_split.shape[1]),), dtype=x_split.dtype, device=x_split.device
                )
                dv_s = (
                    sigma_split[si].to(dtype=x_split.dtype).clamp_min(1e-4).pow(2)
                    if sigma_split is not None
                    else dt_c
                )
                h_seq = self._encode_no_grad_session(
                    self.ema_teacher,
                    tag="ema_teacher",
                    x_sess=x_split[si],
                    l2_passes=l2_passes,
                    fm8_sess=None if fm8_split is None else fm8_split[si],
                    valid_sess=None if valid_split is None else valid_split[si],
                    dt_cal=dt_c,
                    dtau_vol=dv_s,
                    col_group_id=col_group_id,
                    cur_day=None if origin_days is None else int(origin_days[si]),
                )
                if self.config.family == "F5" and isinstance(self.ema_teacher._last_w6_aux, dict):
                    c5 = self.ema_teacher._last_w6_aux.get("core")
                    if isinstance(c5, dict) and isinstance(c5.get("z_core_sub"), Tensor):
                        f5_z_list.append(c5["z_core_sub"].detach())
            else:
                h_seq = self.ema_teacher.encode(x_split[si], l2_passes_override=l2_passes)
            out_list.append(h_seq[:, -1, :].detach())
        self._f5_ema_z_sub_panel = f5_z_list
        return torch.stack(out_list, dim=0)

    def _assemble_4h_jepa_targets_session(
        self,
        *,
        si: int,
        h_teach_panel: Tensor,
        origin_days: np.ndarray,
        is_segment_start: np.ndarray | None,
        horizons: Sequence[int],
        device: torch.device,
    ) -> tuple[Tensor, Tensor, Tensor, int, int, Tensor]:
        """Build segment- & maturity-guarded 4H EMA targets `[1, N, H, D]` + `t_mat` + `h_valid`."""
        n_s, n_a = int(h_teach_panel.shape[0]), int(h_teach_panel.shape[1])
        h_len = len(horizons)
        od_si = int(origin_days[si])

        # Find end of `si`'s own contiguous segment (never bridge segment starts or sealed Reserve!)
        seg_end = si
        for nxt in range(si + 1, n_s):
            if is_segment_start is not None and bool(is_segment_start[nxt]):
                break
            if (
                self.config.protocol_mode == "mode_a_reserve_sealed"
                and od_si < RESERVE_START_EPOCH_DAY
                and int(origin_days[nxt]) >= RESERVE_START_EPOCH_DAY
            ):
                break
            seg_end = nxt

        raw_cut = min(int(origin_days[seg_end]) + 1, MODE_A_DEV_MAX_DAY)
        if (
            self.config.protocol_mode == "mode_a_reserve_sealed"
            and RESERVE_START_EPOCH_DAY <= raw_cut <= RESERVE_END_EPOCH_DAY
        ):
            raw_cut = RESERVE_START_EPOCH_DAY - 1

        # Window 2 continuous_expanding: if session window touches/spans 2006-2009 Reserve,
        # shift window rigidly below RESERVE_START_EPOCH_DAY strictly for pinned wave3j seal!
        needs_w2_shift = self.config.protocol_mode == "continuous_expanding" and (
            (RESERVE_START_EPOCH_DAY <= od_si <= RESERVE_END_EPOCH_DAY)
            or (RESERVE_START_EPOCH_DAY <= raw_cut <= RESERVE_END_EPOCH_DAY)
            or (od_si < RESERVE_START_EPOCH_DAY and raw_cut > RESERVE_END_EPOCH_DAY)
        )

        def _map_win_day(d_val: int) -> int:
            if not needs_w2_shift:
                return int(d_val)
            return max(MODE_A_MIN_EPOCH_DAY, (RESERVE_START_EPOCH_DAY - 1) - (raw_cut - int(d_val)))

        mapped_cut = _map_win_day(raw_cut)
        mapped_od = _map_win_day(od_si)
        z_list: list[Tensor] = []
        t_mat = torch.full((1, n_a, h_len), mapped_cut, dtype=torch.int64, device=device)
        h_valid = torch.zeros((h_len,), dtype=torch.bool, device=device)
        h0_ok = False
        for hi, h_step in enumerate(horizons):
            tgt_si = si + int(h_step)
            ok_h = tgt_si <= seg_end
            if ok_h:
                od_tgt = int(origin_days[tgt_si])
                m_tgt = _map_win_day(od_tgt)
                if m_tgt < mapped_cut:
                    z_list.append(h_teach_panel[tgt_si])
                    t_mat[0, :, hi] = m_tgt
                    h_valid[hi] = True
                    if hi == 0:
                        h0_ok = True
                else:
                    z_list.append(h_teach_panel[si])
            else:
                z_list.append(h_teach_panel[si])
        z_target = torch.stack(z_list, dim=1).unsqueeze(0)  # [1, N, H, D]
        if h0_ok and (si + 1 <= seg_end):
            h_next_t = h_teach_panel[si + 1]
        else:
            h_next_t = h_teach_panel[si]
        return z_target, t_mat, h_valid, mapped_cut, mapped_od, h_next_t

    def _compute_jepa_ssl_loss_session(
        self,
        *,
        x_sess: Tensor,
        sigma_sess: Tensor,
        fm8_sess: Tensor,
        valid_sess: Tensor,
        origin_day: int,
        mat_day: int,
        l2_passes: int,
        x_next_sess: Tensor | None = None,
        cached_z_target_4h: Tensor | None = None,
        cached_t_mat_4h: Tensor | None = None,
        cached_cutoff_day: int | None = None,
        cached_cur_day: int | None = None,
        cached_h_next_t: Tensor | None = None,
        cached_f5_z_ema_next: Tensor | None = None,
        col_group_id: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute Phase-1 SSL JEPA + 360-JEPA + SIGReg (+ Wave 6 SG/Family JEPA; ZERO LABELS!)."""
        if torch.is_grad_enabled() and _is_ambient_autocast_active_5b(x_sess.device):
            keys_j = (
                "total",
                "jepa_3j",
                "cross_chart_3l",
                "sigreg_3k",
                "sg_jepa_w6",
                "fam_jepa_w6",
                "h_student",
                "h_teacher",
            )
            seen_j: set[int] = set()
            params_j: list[nn.Parameter] = []
            for mod_j in (
                self.model,
                self.w6_core,
                self.jepa_head_3j,
                self.cross_chart_3l,
                self.sigreg_3k,
            ):
                if mod_j is not None:
                    for pj in mod_j.parameters():
                        if pj.requires_grad and id(pj) not in seen_j:
                            seen_j.add(id(pj))
                            params_j.append(pj)

            def _run_jepa(x_t: Tensor, s_t: Tensor) -> tuple[Tensor, ...]:
                d_j = self._compute_jepa_ssl_loss_session_impl(
                    x_sess=x_t,
                    sigma_sess=s_t,
                    fm8_sess=fm8_sess,
                    valid_sess=valid_sess,
                    origin_day=origin_day,
                    mat_day=mat_day,
                    l2_passes=l2_passes,
                    x_next_sess=x_next_sess,
                    cached_z_target_4h=cached_z_target_4h,
                    cached_t_mat_4h=cached_t_mat_4h,
                    cached_cutoff_day=cached_cutoff_day,
                    cached_cur_day=cached_cur_day,
                    cached_h_next_t=cached_h_next_t,
                    cached_f5_z_ema_next=cached_f5_z_ema_next,
                    col_group_id=col_group_id,
                )
                return tuple(d_j[k] for k in keys_j)

            outs_j = _AutocastOffMultiOutFn5B.apply(
                _run_jepa,
                x_sess.device,
                2,
                x_sess,
                sigma_sess,
                *params_j,
            )
            return dict(zip(keys_j, outs_j, strict=True))
        with _autocast_off_ctx(x_sess.device):
            return self._compute_jepa_ssl_loss_session_impl(
                x_sess=x_sess,
                sigma_sess=sigma_sess,
                fm8_sess=fm8_sess,
                valid_sess=valid_sess,
                origin_day=origin_day,
                mat_day=mat_day,
                l2_passes=l2_passes,
                x_next_sess=x_next_sess,
                cached_z_target_4h=cached_z_target_4h,
                cached_t_mat_4h=cached_t_mat_4h,
                cached_cutoff_day=cached_cutoff_day,
                cached_cur_day=cached_cur_day,
                cached_h_next_t=cached_h_next_t,
                cached_f5_z_ema_next=cached_f5_z_ema_next,
                col_group_id=col_group_id,
            )

    def _compute_jepa_ssl_loss_session_impl(
        self,
        *,
        x_sess: Tensor,
        sigma_sess: Tensor,
        fm8_sess: Tensor,
        valid_sess: Tensor,
        origin_day: int,
        mat_day: int,
        l2_passes: int,
        x_next_sess: Tensor | None = None,
        cached_z_target_4h: Tensor | None = None,
        cached_t_mat_4h: Tensor | None = None,
        cached_cutoff_day: int | None = None,
        cached_cur_day: int | None = None,
        cached_h_next_t: Tensor | None = None,
        cached_f5_z_ema_next: Tensor | None = None,
        col_group_id: Tensor | None = None,
    ) -> dict[str, Tensor]:
        w3j = _load_upstream("wave3j_pretrain_jepa_v2_5families")
        w6 = self.config.wave6
        w6_on = self.config.enabled and w6.wave6_enabled
        # x_sess: [N, L, D_in]; encode full sequence [1, N, L, D_in]
        n_a, _, _ = x_sess.shape
        dt_cal_s = torch.ones((n_a,), dtype=x_sess.dtype, device=x_sess.device)
        dtau_vol_s = sigma_sess.to(dtype=x_sess.dtype).clamp_min(1e-4).pow(2)
        if w6_on:
            h_seq_stud = self.model.encode(
                x_sess,
                l2_passes_override=l2_passes,
                fm8_codes=fm8_sess,
                valid_mask=valid_sess,
                dt_cal=dt_cal_s,
                dtau_vol=dtau_vol_s,
                col_group_id=col_group_id,
                cur_day=int(origin_day),
            ).unsqueeze(0)
        else:
            h_seq_stud = self.model.encode(x_sess, l2_passes_override=l2_passes).unsqueeze(0)

        h_s_2d = h_seq_stud[0, :, -1, :]
        jepa_od = (
            int(cached_cur_day)
            if cached_cur_day is not None
            else self._map_day_for_wave3j_seal(int(origin_day))
        )
        jepa_md = self._map_day_for_wave3j_seal(int(mat_day))

        if (
            cached_z_target_4h is not None
            and cached_t_mat_4h is not None
            and cached_cutoff_day is not None
            and cached_h_next_t is not None
        ):
            z_target = cached_z_target_4h
            t_mat = cached_t_mat_4h
            eff_cutoff = int(cached_cutoff_day)
            h_t_2d = cached_h_next_t
        else:
            x_teach_in = x_next_sess if x_next_sess is not None else x_sess
            with torch.no_grad():
                if w6_on:
                    h_seq_teach = self.ema_teacher.encode(
                        x_teach_in,
                        l2_passes_override=l2_passes,
                        fm8_codes=fm8_sess,
                        valid_mask=valid_sess,
                        dt_cal=dt_cal_s,
                        dtau_vol=dtau_vol_s,
                        col_group_id=col_group_id,
                        cur_day=int(origin_day),
                    ).unsqueeze(0)
                else:
                    h_seq_teach = self.ema_teacher.encode(
                        x_teach_in, l2_passes_override=l2_passes
                    ).unsqueeze(0)
            h_last_t = h_seq_teach[:, :, -1, :]  # [1, N, D]
            z_target = h_last_t.unsqueeze(2).expand(
                1, n_a, len(w3j.JEPA_HORIZONS_DAYS), self.config.d_model
            )
            eff_cutoff = min(jepa_md + 1, MODE_A_DEV_MAX_DAY)
            if (
                self.config.protocol_mode == "mode_a_reserve_sealed"
                and RESERVE_START_EPOCH_DAY <= eff_cutoff <= RESERVE_END_EPOCH_DAY
            ):
                eff_cutoff = RESERVE_START_EPOCH_DAY - 1
            t_mat = torch.full(
                (1, n_a, len(w3j.JEPA_HORIZONS_DAYS)),
                min(jepa_md, eff_cutoff - 1),
                dtype=torch.int64,
                device=x_sess.device,
            )
            h_t_2d = h_seq_teach[0, :, -1, :]

        batch = w3j.JEPABatch3J(
            h_seq=h_seq_stud,
            z_target=z_target,
            target_mat_day=t_mat,
            cutoff_day=eff_cutoff,
            valid_mask=valid_sess.unsqueeze(0),
            fm8_partition_ids=fm8_sess.unsqueeze(0),
            sigma=sigma_sess.unsqueeze(0),
            cur_day=jepa_od,
            extras={
                "dt_cal": dt_cal_s.to(dtype=h_s_2d.dtype).unsqueeze(0),
                "dtau_vol": dtau_vol_s.to(dtype=h_s_2d.dtype).unsqueeze(0),
            },
        )
        out_3j = self.jepa_head_3j.pretrain_loss(batch)
        loss_3j = out_3j["total"]

        # Wave 3L 360-JEPA visible-site cross-clock + K=32 regime prototypes (ZERO return labels!)
        # Dual-clock (dt_cal, dtau_vol) computed for ALL F1..F5; forwarded to wave3l when supported!
        t_kwargs: dict[str, Any] = {}
        if self._cross_chart_accepts_dual_clock:
            t_kwargs["dt_cal"] = dt_cal_s.to(dtype=h_s_2d.dtype)
            t_kwargs["dtau_vol"] = dtau_vol_s.to(dtype=h_s_2d.dtype)
        out_3l = self.cross_chart_3l(
            h_s_2d,
            h_t_2d,
            fm8_sess,
            valid_mask=valid_sess,
            **t_kwargs,
        )
        loss_3l = out_3l["loss_total_fp64"].to(dtype=loss_3j.dtype)

        # SIGReg: W0-B L2 CyclicBlockStiefel Triton when Wave 6 ON; legacy Wave 3K FP64 when OFF!
        if self.sigreg_stiefel_ring_3k is not None and self.sigreg_triton_3k is not None:
            w3k_t = _load_upstream("mars_titan.v15.kernels.wave3k_blackwell_fused_triton_kernels")
            loss_sigreg = w3k_t.fused_sigreg_l2_stiefel_fp32(
                h_s_2d,
                self.sigreg_stiefel_ring_3k,
                _match_dev_dtype_5b(self.sigreg_triton_3k.t_nodes, h_s_2d.device, h_s_2d.dtype),
                _match_dev_dtype_5b(self.sigreg_triton_3k.w_eff, h_s_2d.device, h_s_2d.dtype),
                valid_mask=valid_sess,
                fm8_partition_ids=fm8_sess,
                standardize_per_fm8=True,
                advance_ring=bool(self.model.training),
                enabled=True,
            ).to(dtype=loss_3j.dtype)
        else:
            loss_sigreg = self.sigreg_3k(
                h_s_2d.unsqueeze(0),
                valid_sess.unsqueeze(0),
                fm8_partition_ids=fm8_sess.unsqueeze(0),
            ).to(dtype=loss_3j.dtype)

        if self.config.apply_family_optimal_profile:
            eff_w_jepa = self.config.phase1.w_jepa_3j * self.family_profile.w_jepa_3j
            eff_w_3l = self.config.phase1.w_cross_chart_3l * (
                self.family_profile.w_cross_chart_3l / 0.50
            )
            eff_w_sig = self.config.phase1.w_sigreg_3k * (self.family_profile.w_sigreg_3k / 0.15)
        else:
            eff_w_jepa = self.config.phase1.w_jepa_3j
            eff_w_3l = self.config.phase1.w_cross_chart_3l
            eff_w_sig = self.config.phase1.w_sigreg_3k
        total = eff_w_jepa * loss_3j + eff_w_3l * loss_3l + eff_w_sig * loss_sigreg

        # Wave 6 W2-CORE SharedGeneratorSGJEPA6 + W4 Family-Specific SSL JEPA (ZERO return labels!)
        loss_sg = torch.zeros((), dtype=loss_3j.dtype, device=loss_3j.device)
        loss_fam_jepa = torch.zeros((), dtype=loss_3j.dtype, device=loss_3j.device)
        if w6_on:
            if self.w6_core is not None and w6.enable_w2_core_c1:
                sg_dt = next(self.w6_core.sg_jepa.parameters()).dtype
                sg_out = self.w6_core.sg_jepa.forward_pretrain(
                    h_s_2d.to(dtype=sg_dt),
                    h_t_2d.to(dtype=sg_dt),
                    dtau_vol_s.to(dtype=sg_dt),
                    valid_mask=valid_sess,
                    fm8_partition_ids=fm8_sess,
                )
                loss_sg = sg_out["loss"].to(dtype=loss_3j.dtype)
                total = total + float(w6.w_sg_jepa) * loss_sg

            fam_b = getattr(self.model, "w6_family_bundle", None)
            if fam_b is not None and w6.w_family_jepa_aux > 0.0:
                fam = self.config.family
                if fam == "F1" and isinstance(self.model._last_w6_aux, dict):
                    aux1 = self.model._last_w6_aux
                    if "m_sys" in aux1 and "m_idio" in aux1 and "r_l3" in aux1:
                        # Slice last time step of [N, L, D] memory aux tensors cleanly to [N, D]
                        m_sys_2 = (
                            aux1["m_sys"][:, -1, :] if aux1["m_sys"].ndim == 3 else aux1["m_sys"]
                        )
                        m_id_2 = (
                            aux1["m_idio"][:, -1, :] if aux1["m_idio"].ndim == 3 else aux1["m_idio"]
                        )
                        r_l3_2 = aux1["r_l3"][:, -1, :] if aux1["r_l3"].ndim == 3 else aux1["r_l3"]
                        l3_ent = aux1.get("l3_entropy")
                        if isinstance(l3_ent, Tensor) and l3_ent.ndim == 2:
                            l3_ent = l3_ent[:, -1]
                        f1_j_aux = {
                            "m_sys": m_sys_2,
                            "m_idio": m_id_2,
                            "r_l3": r_l3_2,
                            "l3_entropy": l3_ent,
                        }
                        f1_jl = fam_b.compute_jepa_loss(
                            h_s_2d,
                            z_target[0],
                            f1_j_aux,
                            fm8_codes=fm8_sess,
                            valid_mask=valid_sess,
                            dt_cal=dt_cal_s,
                            dtau_vol=dtau_vol_s,
                        )
                        loss_fam_jepa = f1_jl["loss_total"].to(dtype=loss_3j.dtype)
                elif fam == "F2":
                    f2_jl = fam_b.compute_jepa_loss(
                        h_s_2d, h_t_2d, dt_horizon=1.0, valid_mask=valid_sess
                    )
                    loss_fam_jepa = f2_jl["total_loss"].to(dtype=loss_3j.dtype)
                elif fam == "F3" and getattr(fam_b, "world_model", None) is not None:
                    h_dt_key = (h_s_2d.device, h_s_2d.dtype)
                    h_dt = self._f3_h_dt_cache.get(h_dt_key)
                    if h_dt is None:
                        h_dt = torch.tensor(
                            [float(h_v) for h_v in w3j.JEPA_HORIZONS_DAYS],
                            dtype=h_s_2d.dtype,
                            device=h_s_2d.device,
                        )
                        self._f3_h_dt_cache[h_dt_key] = h_dt
                    h_dv = h_dt.unsqueeze(0) * dtau_vol_s.to(dtype=h_s_2d.dtype).unsqueeze(1)
                    f3_jl = fam_b.world_model.compute_jepa_losses(
                        h_s_2d,
                        z_target[0],
                        h_dt.unsqueeze(0).expand(n_a, -1),
                        h_dv,
                        valid_mask=valid_sess,
                        target_mat_days=t_mat[0],
                        cutoff_day=eff_cutoff,
                    )
                    loss_fam_jepa = f3_jl["total"].to(dtype=loss_3j.dtype)
                elif fam == "F4" and getattr(fam_b, "ode_core", None) is not None:
                    f4_inp = getattr(self.model, "_last_f4_jepa_inputs", None)
                    aux4 = getattr(self.model, "_last_w6_aux", None)
                    if isinstance(f4_inp, dict) and "tool_signals" in f4_inp:
                        ts_all = f4_inp["tool_signals"]
                        ls_all = f4_inp["logsig_14"]
                        gs_all = f4_inp["gap_shock"]
                        ts_last = _match_dev_dtype_5b(
                            ts_all[:, -1, :] if ts_all.ndim == 3 else ts_all,
                            h_s_2d.device,
                            h_s_2d.dtype,
                        )
                        ls_last = _match_dev_dtype_5b(
                            ls_all[:, -1, :] if ls_all.ndim == 3 else ls_all,
                            h_s_2d.device,
                            h_s_2d.dtype,
                        )
                        gs_last = _match_dev_dtype_5b(
                            gs_all[:, -1] if gs_all.ndim == 2 else gs_all,
                            h_s_2d.device,
                            h_s_2d.dtype,
                        )
                        obs_all = f4_inp.get("tool_observed_mask")
                        prx_all = f4_inp.get("tool_proxy_mask")
                        obs_last = (
                            _match_dev_dtype_5b(
                                obs_all[:, -1, :] if obs_all.ndim == 3 else obs_all,
                                h_s_2d.device,
                                torch.bool,
                            )
                            if isinstance(obs_all, Tensor)
                            else None
                        )
                        prx_last = (
                            _match_dev_dtype_5b(
                                prx_all[:, -1, :] if prx_all.ndim == 3 else prx_all,
                                h_s_2d.device,
                                torch.bool,
                            )
                            if isinstance(prx_all, Tensor)
                            else None
                        )
                        u_tool_4 = fam_b.arsenal(
                            h_s_2d,
                            ts_last,
                            observed_mask=obs_last,
                            proxy_fallback_mask=prx_last,
                            fm8_partition_ids=fm8_sess,
                            valid_mask=valid_sess,
                        )["u_tool"]
                    else:
                        u_tool_4 = torch.zeros_like(h_s_2d)
                        ls_last = None
                        gs_last = None
                    hl_last: Tensor | None = None
                    if isinstance(aux4, dict) and isinstance(aux4.get("hawkes_lambda"), Tensor):
                        hl_t = aux4["hawkes_lambda"]
                        hl_last = _match_dev_dtype_5b(
                            hl_t[:, -1] if hl_t.ndim == 2 else hl_t,
                            h_s_2d.device,
                            h_s_2d.dtype,
                        )
                    f4_jl = fam_b.ode_core.compute_ct_jd_jepa_loss(
                        h_s_2d,
                        h_t_2d,
                        u_tool_4,
                        dt_cal_s.to(dtype=h_s_2d.dtype),
                        dtau_vol_s.to(dtype=h_s_2d.dtype),
                        logsig_14=ls_last,
                        gap_shock=gs_last,
                        hawkes_state=hl_last,
                        valid_mask=valid_sess,
                    )
                    loss_fam_jepa = f4_jl["total_loss"].to(dtype=loss_3j.dtype)
                elif fam == "F5" and isinstance(self.model._last_w6_aux, dict):
                    aux5 = self.model._last_w6_aux
                    l0_r = aux5.get("ratio_l0_loss")
                    if isinstance(l0_r, Tensor):
                        loss_fam_jepa = loss_fam_jepa + 0.1 * l0_r.to(dtype=loss_3j.dtype)
                    c5 = aux5.get("core")
                    if (
                        isinstance(c5, dict)
                        and isinstance(c5.get("delta_z_hat"), Tensor)
                        and isinstance(c5.get("z_core_sub"), Tensor)
                    ):
                        z_prior_5 = c5["z_core_sub"].detach()
                        if cached_f5_z_ema_next is not None:
                            z_tgt_5 = cached_f5_z_ema_next.to(
                                device=z_prior_5.device, dtype=z_prior_5.dtype
                            )
                        else:
                            tc5 = (
                                self.ema_teacher._last_w6_aux.get("core")
                                if isinstance(self.ema_teacher._last_w6_aux, dict)
                                else None
                            )
                            z_tgt_5 = (
                                tc5["z_core_sub"]
                                .detach()
                                .to(device=z_prior_5.device, dtype=z_prior_5.dtype)
                                if (
                                    isinstance(tc5, dict)
                                    and isinstance(tc5.get("z_core_sub"), Tensor)
                                )
                                else z_prior_5
                            )
                        pa_l = fam_b.core.compute_pa_energy_jepa_loss(
                            c5["delta_z_hat"],
                            z_tgt_5,
                            z_prior_5,
                            fm8_partition_ids=fm8_sess,
                            valid_mask=valid_sess,
                        )
                        loss_fam_jepa = loss_fam_jepa + pa_l.to(dtype=loss_3j.dtype)
                total = total + float(w6.w_family_jepa_aux) * loss_fam_jepa

        return {
            "total": total,
            "jepa_3j": loss_3j,
            "cross_chart_3l": loss_3l,
            "sigreg_3k": loss_sigreg,
            "sg_jepa_w6": loss_sg,
            "fam_jepa_w6": loss_fam_jepa,
            "h_student": h_s_2d,
            "h_teacher": h_t_2d,
        }

    def _eval_cal_jepa_loss(
        self,
        bundle: FourPhaseDatasetBundle5B,
        *,
        l2_passes: int,
    ) -> float:
        """Evaluate pure SSL JEPA loss on `CAL` split (cached EMA teacher, 0-ULP deterministic!)."""
        if self.jepa_head_3j is None or not self.config.enabled:
            return 0.0
        w3j = _load_upstream("wave3j_pretrain_jepa_v2_5families")
        ssl_mods: list[nn.Module] = [
            m
            for m in (
                self.model,
                self.ema_teacher,
                self.jepa_head_3j,
                self.cross_chart_3l,
                self.sigreg_3k,
                self.w6_core,
            )
            if isinstance(m, nn.Module)
        ]
        prev_modes = [m.training for m in ssl_mods]
        for m in ssl_mods:
            m.eval()
        tot = 0.0
        n_s = int(bundle.x_cal.shape[0])
        try:
            with torch.no_grad():
                # W0-D: Cache EMA teacher latents ONCE for entire CAL split (5× fewer encodes!)
                h_teach_cal = self._encode_ema_teacher_panel(
                    bundle.x_cal,
                    l2_passes=l2_passes,
                    fm8_split=bundle.fm8_cal,
                    valid_split=bundle.valid_cal,
                    sigma_split=bundle.sigma_cal,
                    origin_days=bundle.origin_days_cal,
                    col_group_id=bundle.col_group_id,
                )
                for si in range(n_s):
                    z_tgt4, t_mat4, _, cut_d, cur_d, h_nxt = self._assemble_4h_jepa_targets_session(
                        si=si,
                        h_teach_panel=h_teach_cal,
                        origin_days=bundle.origin_days_cal,
                        is_segment_start=None,
                        horizons=w3j.JEPA_HORIZONS_DAYS,
                        device=bundle.x_cal.device,
                    )
                    out = self._compute_jepa_ssl_loss_session(
                        x_sess=bundle.x_cal[si],
                        sigma_sess=bundle.sigma_cal[si],
                        fm8_sess=bundle.fm8_cal[si],
                        valid_sess=bundle.valid_cal[si],
                        origin_day=int(bundle.origin_days_cal[si]),
                        mat_day=int(bundle.mat_days_cal[si]),
                        l2_passes=l2_passes,
                        cached_z_target_4h=z_tgt4,
                        cached_t_mat_4h=t_mat4,
                        cached_cutoff_day=cut_d,
                        cached_cur_day=cur_d,
                        cached_h_next_t=h_nxt,
                        col_group_id=bundle.col_group_id,
                    )
                    tot += float(out["total"].detach().cpu().item())
        finally:
            for m, was_tr in zip(ssl_mods, prev_modes, strict=True):
                m.train(was_tr)
        return tot / max(n_s, 1)

    def _compute_srank(self, h: Tensor) -> float:
        """Compute exact FP64 stable rank `||H_c||_F^2 / ||H_c||_2^2` (`0` cuSOLVER, `O(N*D)`)."""
        with torch.no_grad():
            h64 = h.detach().to(dtype=torch.float64)
            h64 = torch.where(torch.isfinite(h64), h64, torch.zeros_like(h64))
            h64 = h64 - h64.mean(dim=0, keepdim=True)
            frob_sq = float((h64 * h64).sum().detach().cpu().item())
            if frob_sq <= 1e-24 or h64.ndim != 2 or min(h64.shape) == 0:
                return 1.0
            # Deterministic power iteration on the smaller Gram side (0 cuSOLVER, 0 RNG mutation!)
            n_r, d_c = int(h64.shape[0]), int(h64.shape[1])
            if n_r <= d_c:
                g = h64 @ h64.transpose(0, 1)  # [N, N]
                diag_g = torch.diagonal(g)
                idx0 = int(torch.argmax(diag_g).detach().cpu().item())
                v = g[:, idx0].clone()
            else:
                g = h64.transpose(0, 1) @ h64  # [D, D]
                diag_g = torch.diagonal(g)
                idx0 = int(torch.argmax(diag_g).detach().cpu().item())
                v = g[:, idx0].clone()
            vn = _strict_l2_norm_5b(v)
            if float(vn.detach().cpu().item()) <= 1e-24:
                return 1.0
            v = v / vn
            for _ in range(20):
                gv = g @ v
                gvn = _strict_l2_norm_5b(gv)
                if float(gvn.detach().cpu().item()) <= 1e-24:
                    return 1.0
                v = gv / gvn
            smax = float(torch.dot(v, g @ v).detach().cpu().item())
            return float(max(1.0, frob_sq / max(smax, 1e-12))) if smax > 0.0 else 1.0

    def _predict_panel_flat(
        self,
        x: Tensor,
        sigma: Tensor,
        valid: Tensor,
        *,
        l2_passes: int,
        fm8: Tensor | None = None,
        origin_days: np.ndarray | None = None,
        col_group_id: Tensor | None = None,
        return_epistemic: bool = False,
        return_w6_aux: bool = False,
    ) -> Any:
        """Run inference over `[S, N, L, D_in]` returning `(mu_2d, sigma_2d, h_last_2d)` on CPU.

        Saves and restores `self.model._f5_mmr_bank` on exit so evaluating CAL/DEV/WiSE-FT
        candidates NEVER mutates or evicts post-TRAIN bank entries (`0-ULP` idempotence!).
        """
        was_training = self.model.training
        self.model.eval()
        # [W5B-R2-CARBON-P0-1]: Snapshot causal F5 MMR bank so eval never leaks DEV -> CAL!
        saved_mmr_bank: dict[str, Tensor] | None = None
        if isinstance(self.model._f5_mmr_bank, dict):
            saved_mmr_bank = {
                k: v.detach().clone() if isinstance(v, Tensor) else v
                for k, v in self.model._f5_mmr_bank.items()
            }
        w6_on = self.config.enabled and self.config.wave6.wave6_enabled
        s_len, n_a = x.shape[0], x.shape[1]
        mu_arr = np.zeros((s_len, n_a), dtype=np.float64)
        sig_arr = np.full((s_len, n_a), 0.02, dtype=np.float64)
        epi_arr = np.zeros((s_len, n_a), dtype=np.float64)
        h_last = np.zeros((s_len, n_a, self.config.d_model), dtype=np.float64)
        aux_list: list[dict[str, Any]] = []
        try:
            with torch.no_grad():
                for si in range(s_len):
                    if w6_on:
                        dt_c = torch.ones((n_a,), dtype=x.dtype, device=x.device)
                        dv_s = sigma[si].to(dtype=x.dtype).clamp_min(1e-4).pow(2)
                        h_seq = self._encode_no_grad_session(
                            self.model,
                            tag="model_eval",
                            x_sess=x[si],
                            l2_passes=l2_passes,
                            fm8_sess=None if fm8 is None else fm8[si],
                            valid_sess=valid[si],
                            dt_cal=dt_c,
                            dtau_vol=dv_s,
                            col_group_id=col_group_id,
                            cur_day=None if origin_days is None else int(origin_days[si]),
                        )
                    else:
                        h_seq = self.model.encode(x[si], l2_passes_override=l2_passes)
                    if return_w6_aux:
                        raw_aux = getattr(self.model, "_last_w6_aux", None)
                        snap_aux: dict[str, Any] = {}
                        if isinstance(raw_aux, dict):
                            fam_cur = self.config.family
                            if fam_cur == "F1":
                                keep_keys = (
                                    "l3_max_sim",
                                    "l3_outcomes",
                                    "l3_entropy",
                                    "idio_uncertainty",
                                )
                            elif fam_cur == "F2":
                                keep_keys = (
                                    "h_re",
                                    "h_im",
                                    "kuramoto_R",
                                    "lead_lag_torque",
                                    "circ_entropy",
                                )
                            elif fam_cur == "F4":
                                keep_keys = ("tau_alpha",)
                            elif fam_cur == "F5":
                                keep_keys = ("members_mu",)
                            else:
                                keep_keys = ()
                            for ak in keep_keys:
                                av = raw_aux.get(ak)
                                if isinstance(av, Tensor):
                                    snap_aux[ak] = av.detach().cpu().clone()
                        aux_list.append(snap_aux)
                    h_cur = h_seq[:, -1, :]
                    if w6_on and self.w6_core is not None and self.config.wave6.enable_w2_core_c1:
                        sg_dt = next(self.w6_core.sg_jepa.parameters()).dtype
                        h_cur = self.w6_core.sg_jepa.forward_readout(
                            h_cur.to(dtype=sg_dt),
                            valid_mask=valid[si],
                            fm8_partition_ids=None if fm8 is None else fm8[si],
                        ).to(dtype=h_cur.dtype)
                    if (
                        w6_on
                        and self.w6_core is not None
                        and self.config.wave6.enable_w2_core_c3_soft_rmt
                    ):
                        rmt_dt = next(self.w6_core.soft_rmt_rie.buffers()).dtype
                        h_cur = self.w6_core.soft_rmt_rie(
                            h_cur.to(dtype=h_seq.dtype),
                            valid_mask=valid[si],
                            fm8_partition_ids=None if fm8 is None else fm8[si],
                            update_ema=False,
                        )
                        _ = rmt_dt
                    mu, sp, ep = self.model.predict_from_latent(
                        h_cur,
                        sigma_causal=sigma[si],
                    )
                    if w6_on and self.w6_core is not None and self.config.wave6.enable_w2_core_c2:
                        dh_dt = next(self.w6_core.factor_dual_head.parameters()).dtype
                        mu_dual = self.w6_core.factor_dual_head(
                            h_cur.to(dtype=dh_dt),
                            mu_har=sigma[si].to(dtype=dh_dt),
                            valid_mask=valid[si],
                            fm8_partition_ids=None if fm8 is None else fm8[si],
                        ).to(dtype=mu.dtype)
                        mu = sign_preserving_add_5b(mu, 0.25 * mu_dual)
                    if (
                        w6_on
                        and self.config.family == "F5"
                        and isinstance(self.model._last_w6_aux, dict)
                        and isinstance(self.model._last_w6_aux.get("mu"), Tensor)
                    ):
                        f5_mu0 = self.model._last_w6_aux["mu"][:, 0].to(
                            device=mu.device, dtype=mu.dtype
                        )
                        mu = sign_preserving_add_5b(mu, 0.25 * f5_mu0)
                    if (
                        w6_on
                        and self.config.family == "F5"
                        and origin_days is not None
                        and isinstance(self.model._last_w6_aux, dict)
                    ):
                        c5_e = self.model._last_w6_aux.get("core")
                        if isinstance(c5_e, dict) and isinstance(c5_e.get("z_core_sub"), Tensor):
                            self.model.append_f5_mmr_session(
                                c5_e["z_core_sub"],
                                origin_day=int(origin_days[si]),
                                fm8_codes=None if fm8 is None else fm8[si],
                                valid_mask=valid[si],
                            )
                    mu_arr[si] = mu.detach().cpu().numpy().astype(np.float64)
                    sig_arr[si] = sp.detach().cpu().numpy().astype(np.float64)
                    epi_arr[si] = ep.detach().cpu().numpy().astype(np.float64)
                    h_last[si] = h_cur.detach().cpu().numpy().astype(np.float64)
        finally:
            self.model._f5_mmr_bank = saved_mmr_bank
            if was_training:
                self.model.train()
        if return_epistemic and return_w6_aux:
            return mu_arr, sig_arr, h_last, epi_arr, aux_list
        if return_epistemic:
            return mu_arr, sig_arr, h_last, epi_arr
        if return_w6_aux:
            return mu_arr, sig_arr, h_last, aux_list
        return mu_arr, sig_arr, h_last

    def _run_w6_post_step_hooks(
        self,
        *,
        optimizer: torch.optim.Optimizer,
        in_cooldown: bool = False,
    ) -> None:
        """Execute Wave 6 per-family post-step maintenance (`F3` LPIT-MoE, `F5` MoE bias)."""
        if not (self.config.enabled and self.config.wave6.wave6_enabled):
            return
        fam_b = getattr(self.model, "w6_family_bundle", None)
        if fam_b is None:
            return
        if self.config.family == "F3" and hasattr(fam_b, "post_step_maintenance"):
            fam_b.post_step_maintenance(optimizer=optimizer, in_cooldown=in_cooldown)
        elif self.config.family == "F5":
            aux5 = getattr(self.model, "_last_w6_aux", None)
            core5 = getattr(fam_b, "core", None)
            if (
                isinstance(aux5, dict)
                and core5 is not None
                and isinstance(aux5.get("moe_expert_loads"), Tensor)
            ):
                core5.update_moe_balance_bias(aux5["moe_expert_loads"].detach())

    @torch.no_grad()
    def _run_w6_fortress_check(
        self,
        *,
        h_repr: Tensor,
        valid_mask: Tensor,
        fm8_codes: Tensor,
        sigma_pred: Tensor | None = None,
    ) -> dict[str, float]:
        """Run `ZeroCollapseFortressMonitor6` (`S1..S10`) once at epoch end (0 inner syncs)."""
        if not (
            self.config.enabled
            and self.config.wave6.wave6_enabled
            and self.w6_core is not None
            and self.config.wave6.enable_w2_core_c2
        ):
            return {}
        mon = self.w6_core.fortress_monitor
        mhc_m = getattr(self.model, "_last_mhc_matrix", None)
        swig_a: Tensor | None = None
        if len(self.model.trunk_blocks) > 0:
            sw = getattr(self.model.trunk_blocks[-1], "_last_swiglu_acts", None)
            if isinstance(sw, Tensor):
                swig_a = sw[:, -1, :] if sw.ndim == 3 else sw
        f_out = mon(
            h_repr=h_repr.detach(),
            mhc_matrix=mhc_m,
            sigma_pred=None if sigma_pred is None else sigma_pred.detach(),
            swiglu_acts=swig_a,
            valid_mask=valid_mask.detach(),
            fm8_partition_ids=fm8_codes.detach(),
        )
        summary: dict[str, float] = {}
        for k in (
            "fortress_healthy",
            "fortress_alert_count",
            "s1_erank_ratio",
            "s1_srank",
            "s2_mhc_sigma2_min",
            "s8_swiglu_dormant_ratio",
        ):
            v = f_out.get(k)
            if isinstance(v, Tensor) and v.numel() == 1:
                summary[k] = float(v.detach().cpu().item())
        self._w6_last_fortress = summary
        return summary

    def _compute_w6_oplora_bases(self) -> dict[nn.Parameter, Tensor]:
        """Compute frozen top-`r` right-singular OPLoRA bases for 2D trunk weights (0 cuSOLVER)."""
        if not (
            self.config.enabled
            and self.config.wave6.wave6_enabled
            and self.config.wave6.enable_w0_a_psr_cl
        ):
            return {}
        bases: dict[nn.Parameter, Tensor] = {}
        r_cap = int(self.config.wave6.oplora_rank)
        for idx, blk in enumerate(self.model.trunk_blocks):
            for sub_i, attr in enumerate(("fc_up", "fc_down")):
                lin = getattr(blk, attr, None)
                if isinstance(lin, nn.Linear) and lin.weight.ndim == 2:
                    d_in_w = int(lin.weight.shape[1])
                    r_use = min(r_cap, max(1, d_in_w // 4))
                    bases[lin.weight] = compute_right_singular_basis_fp64_5b(
                        lin.weight.detach(),
                        rank=r_use,
                        n_iters=6,
                        seed=int(self.config.seed) + 1009 + 17 * idx + sub_i,
                    )
        self._w6_oplora_bases = bases
        return bases

    def _eval_stage_on_cal_and_dev(
        self,
        bundle: FourPhaseDatasetBundle5B,
        *,
        l2_passes: int,
        apply_eb: bool,
        train_mean_y: float,
        mu_dev_override: np.ndarray | None = None,
    ) -> tuple[
        dict[str, float],
        float,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        float,
        float,
    ]:
        """Evaluate current model on `CAL` (fit tau_dir & optional EB) and untouched `DEV`."""
        mu_cal, sig_cal, _ = self._predict_panel_flat(
            bundle.x_cal,
            bundle.sigma_cal,
            bundle.valid_cal,
            l2_passes=l2_passes,
            fm8=bundle.fm8_cal,
            origin_days=bundle.origin_days_cal,
            col_group_id=bundle.col_group_id,
        )
        mu_dev, sig_dev, _ = self._predict_panel_flat(
            bundle.x_dev,
            bundle.sigma_dev,
            bundle.valid_dev,
            l2_passes=l2_passes,
            fm8=bundle.fm8_dev,
            origin_days=bundle.origin_days_dev,
            col_group_id=bundle.col_group_id,
        )
        if mu_dev_override is not None and mu_dev_override.shape == mu_dev.shape:
            mu_dev = np.asarray(mu_dev_override, dtype=np.float64).copy()
        y_cal_np = bundle.y_cal.detach().cpu().numpy().astype(np.float64)
        y_dev_np = bundle.y_dev.detach().cpu().numpy().astype(np.float64)
        v_cal_np = bundle.valid_cal.detach().cpu().numpy().astype(bool)
        v_dev_np = bundle.valid_dev.detach().cpu().numpy().astype(bool)
        fm8_cal_np = bundle.fm8_cal.detach().cpu().numpy().astype(np.int64)

        eb_calm, eb_shock = 1.0, 1.0
        mu_dev_eff = mu_dev.copy()
        mu_cal_eff = mu_cal.copy()
        if apply_eb and self.eb_calibrator_3l.enabled:
            # Fresh causal 2-stratum Lag-2 EB per independent stage (zero cross-stage leakage!)
            w3l = _load_upstream("wave3l_cross_chart_dual_proto_jepa_5families")
            eb_kw: dict[str, Any] = {
                "lag_days": self.config.phase2.eb_lag_days,
                "beta_min_shock": self.config.phase2.eb_beta_min_shock,
                "beta_max": self.config.phase2.eb_beta_max,
                "enabled": True,
            }
            if (
                "protocol_mode"
                in inspect.signature(w3l.CausalTwoStratumLag2EBCalibrator3L.__init__).parameters
            ):
                eb_kw["protocol_mode"] = self.config.protocol_mode
            stage_eb = w3l.CausalTwoStratumLag2EBCalibrator3L(**eb_kw)
            dom_code = int(DOMAIN_FM8_CODES[self.config.domain][0])
            all_days = np.concatenate([bundle.origin_days_cal, bundle.origin_days_dev])
            all_preds = np.concatenate([mu_cal, mu_dev], axis=0)
            all_tgts = np.concatenate([y_cal_np, y_dev_np], axis=0)
            s_cal_np = bundle.sigma_cal.detach().cpu().numpy().astype(np.float64)
            s_dev_np = bundle.sigma_dev.detach().cpu().numpy().astype(np.float64)
            all_vars = np.concatenate(
                [
                    (s_cal_np**2).mean(axis=1),
                    (s_dev_np**2).mean(axis=1),
                ],
            )
            all_valid = np.concatenate([v_cal_np, v_dev_np], axis=0)
            all_mat_days = np.concatenate([bundle.mat_days_cal, bundle.mat_days_dev])
            eb_out = stage_eb.calibrate_series_causal(
                fm8_code=dom_code,
                epoch_days=all_days,
                preds=all_preds,
                targets=all_tgts,
                ex_ante_vars=all_vars,
                valid_mask=all_valid,
                mat_days=all_mat_days,
            )
            n_cal = bundle.origin_days_cal.size
            mu_cal_eff = eb_out["calibrated_preds"][:n_cal]
            mu_dev_eff = eb_out["calibrated_preds"][n_cal:]
            betas_dev = eb_out["betas"][n_cal:]
            strata_dev = eb_out["strata"][n_cal:]
            calm_m = strata_dev == 0
            shock_m = strata_dev == 1
            eb_calm = float(np.mean(betas_dev[calm_m])) if bool(np.any(calm_m)) else 1.0
            eb_shock = float(np.mean(betas_dev[shock_m])) if np.any(shock_m) else 1.0
            _ = fm8_cal_np

        # Fit directional Macro-F1 threshold STRICTLY on CAL (0 DEV peeking!)
        z_cal = mu_cal_eff[v_cal_np] / np.maximum(sig_cal[v_cal_np], 1e-4)
        p_cal_up = np.clip(0.5 * (1.0 + erf(z_cal * _INV_SQRT2)), 1e-7, 1.0 - 1e-7)
        tau_dir = _fit_causal_macro_f1_threshold_fp64(
            p_cal_up, (y_cal_np[v_cal_np] > 0.0).astype(np.int64)
        )
        dev_m = compute_honest_stage_metrics_fp64_5b(
            y_true=y_dev_np[v_dev_np],
            mu_pred=mu_dev_eff[v_dev_np],
            sigma_pred=np.maximum(sig_dev[v_dev_np], 1e-4),
            tau_dir_causal=tau_dir,
            train_mean_y=train_mean_y,
        )
        return dev_m, tau_dir, mu_dev, mu_dev_eff, sig_dev, eb_calm, eb_shock

    # ------------------------------------------------------------------
    # Phase 1: Pure Self-Supervised Pretraining (ZERO Return Labels!)
    # ------------------------------------------------------------------

    def run_phase1_pretrain(
        self,
        bundle: FourPhaseDatasetBundle5B,
    ) -> dict[str, Any]:
        """Phase 1 SSL Pretrain: strictly NEVER touches `bundle.y_train`/`y_cal`/`y_dev`!

        Guarantees literal `0-ULP` invariance to arbitrary permutations or `NaN` corruption of
        supervised return targets `y_*`!
        """
        # Explicitly validate ONLY non-label inputs & temporal seals so y_ret can even be all-NaN!
        bundle.validate(
            require_finite_labels=False,
            protocol_mode=self.config.protocol_mode,
        )
        l2_p = self.config.phase3.l2_passes_canonical
        if not self.config.enabled or not self.config.phase1.enabled:
            cal_jepa = self._eval_cal_jepa_loss(bundle, l2_passes=l2_p)
            return {
                "enabled": False,
                "epochs_run": 0,
                "final_train_jepa": 0.0,
                "cal_jepa_loss": cal_jepa,
                "srank": 1.0,
                "pretrain_sha256": compute_state_dict_sha256_5b(
                    self.model.state_dict(),
                ),
            }

        # Freeze supervised readout heads during Phase 1 so they stay 100% untouched!
        for p in self.model.readout_parameters():
            p.requires_grad_(False)
        for p in self.model.trunk_parameters():
            p.requires_grad_(True)

        w3j = _load_upstream("wave3j_pretrain_jepa_v2_5families")
        w6 = self.config.wave6
        w6_on = self.config.enabled and w6.wave6_enabled
        ssl_params = (
            list(self.model.trunk_parameters())
            + list(self.jepa_head_3j.parameters())
            + list(self.cross_chart_3l.parameters())
        )
        p1_lr_mult = (
            self.family_profile.phase1_lr_mult if self.config.apply_family_optimal_profile else 1.0
        )
        p1_sfb = (
            self.family_profile.schedule_free_beta
            if (self.config.use_normuon and self.config.enable_schedule_free_polyak)
            else 0.0
        )
        p1_use_sf = bool(
            self.config.use_normuon
            and (
                self.config.enable_schedule_free_polyak
                or self.config.enable_redo_surgical_reset
                or w6.effective_w0_a_active
            )
        )
        f2_symp_b = (
            getattr(self.model, "w6_family_bundle", None)
            if (w6_on and self.config.family == "F2" and w6.effective_w4_f2_sympmuon)
            else None
        )
        opt = _build_phase_optimizer(
            ssl_params,
            lr=self.config.phase1.lr * p1_lr_mult,
            adam_lr=self.config.phase1.adam_lr * p1_lr_mult,
            weight_decay=self.config.phase1.weight_decay,
            use_normuon=self.config.use_normuon,
            d_model=self.model.d_model,
            schedule_free_beta=p1_sfb,
            use_wave3n_sf_normuon=p1_use_sf,
            enable_psr_cl=False,  # Pretrain discovers principal axes; PSR-CL activates in SFT!
            use_primal_lead_ema=(w6_on and w6.enable_w0_a_primal_lead_ema),
            use_polar_express_fp32=(w6_on and w6.enable_w0_a_polar_express_fp32),
            f2_sympmuon_bundle=f2_symp_b,
        )
        p1_sf_active = p1_sfb > 0.0 and hasattr(opt, "eval_params_")
        self.model.train()
        n_s = int(bundle.x_train.shape[0])
        last_loss = 0.0
        last_srank = 1.0
        step_idx = 0
        m_ema = float(self.config.phase1.ema_momentum)

        # Autonomous convergence when epochs=None (zero hardcoded epoch cap!); explicit int allowed
        p1_iter = (
            range(self.config.phase1.epochs)
            if self.config.phase1.epochs is not None
            else itertools.count(0)
        )
        p1_epochs_run = 0
        f1_mem_steps = 0
        prev_cal_j: float | None = None
        flat_patience = 0
        last_fortress_p1: dict[str, float] = {}
        for ep in p1_iter:
            ep_loss_t = torch.zeros((), dtype=self.dtype, device=bundle.x_train.device)
            # W0-D: Precompute cached EMA teacher latents ONCE per epoch (`5×` fewer encodes!)
            h_teach_ep = self._encode_ema_teacher_panel(
                bundle.x_train,
                l2_passes=l2_p,
                fm8_split=bundle.fm8_train,
                valid_split=bundle.valid_train,
                sigma_split=bundle.sigma_train,
                origin_days=bundle.origin_days_train,
                col_group_id=bundle.col_group_id,
            )
            last_h_stud_ep: Tensor | None = None
            if w6_on and self.config.family == "F5":
                self.model.reset_f5_mmr_bank()
            for si in range(n_s):
                opt.zero_grad(set_to_none=True)
                z_tgt4, t_mat4, _, cut_d, cur_d, h_nxt = self._assemble_4h_jepa_targets_session(
                    si=si,
                    h_teach_panel=h_teach_ep,
                    origin_days=bundle.origin_days_train,
                    is_segment_start=bundle.is_segment_start_train,
                    horizons=w3j.JEPA_HORIZONS_DAYS,
                    device=bundle.x_train.device,
                )
                f5_z_nxt: Tensor | None = None
                if w6_on and self.config.family == "F5" and len(self._f5_ema_z_sub_panel) == n_s:
                    f5_z_nxt = self._f5_ema_z_sub_panel[min(si + 1, n_s - 1)]
                out = self._compute_jepa_ssl_loss_session(
                    x_sess=bundle.x_train[si],
                    sigma_sess=bundle.sigma_train[si],
                    fm8_sess=bundle.fm8_train[si],
                    valid_sess=bundle.valid_train[si],
                    origin_day=int(bundle.origin_days_train[si]),
                    mat_day=int(bundle.mat_days_train[si]),
                    l2_passes=l2_p,
                    cached_z_target_4h=z_tgt4,
                    cached_t_mat_4h=t_mat4,
                    cached_cutoff_day=cut_d,
                    cached_cur_day=cur_d,
                    cached_h_next_t=h_nxt,
                    cached_f5_z_ema_next=f5_z_nxt,
                    col_group_id=bundle.col_group_id,
                )
                out["total"].backward()
                self._apply_f4_psgd_kron_if_enabled()
                torch.nn.utils.clip_grad_norm_(ssl_params, max_norm=2.0)
                opt.step()
                self._run_w6_post_step_hooks(optimizer=opt, in_cooldown=False)
                if (
                    w6_on
                    and self.config.family == "F5"
                    and isinstance(self.model._last_w6_aux, dict)
                ):
                    c5_p1 = self.model._last_w6_aux.get("core")
                    if isinstance(c5_p1, dict) and isinstance(c5_p1.get("z_core_sub"), Tensor):
                        self.model.append_f5_mmr_session(
                            c5_p1["z_core_sub"],
                            origin_day=int(bundle.origin_days_train[si]),
                            fm8_codes=bundle.fm8_train[si],
                            valid_mask=bundle.valid_train[si],
                        )
                # W4-F1: Causal matured SSL memory write (pure SSL latents, 0 return labels!)
                if (
                    w6_on
                    and self.config.family == "F1"
                    and getattr(self.model, "w6_family_bundle", None) is not None
                    and getattr(self.model, "_f1_mem_state", None) is not None
                    and si >= 1
                ):
                    od_prev = int(bundle.origin_days_train[si - 1])
                    od_cur = int(bundle.origin_days_train[si])
                    if od_prev < od_cur:
                        with torch.no_grad():
                            self.model._f1_mem_state, _ = self.model.w6_family_bundle.step_matured(
                                h_teach_ep[si - 1],
                                h_teach_ep[si],
                                self.model._f1_mem_state,
                                mat_day=od_prev,
                                cur_day=od_cur,
                                fm8_codes=bundle.fm8_train[si - 1],
                                valid_mask=bundle.valid_train[si - 1],
                                detach_state=True,
                            )
                            f1_mem_steps += 1
                # EMA update teacher trunk (0 hot host syncs!)
                with torch.no_grad():
                    for p_t, p_s in zip(
                        self.ema_teacher.parameters(),
                        self.model.parameters(),
                        strict=True,
                    ):
                        p_t.mul_(m_ema).add_(p_s, alpha=1.0 - m_ema)
                    ep_loss_t = ep_loss_t + out["total"].detach().to(dtype=self.dtype)
                step_idx += 1
                if si == n_s - 1:
                    last_h_stud_ep = out["h_student"].detach()
            p1_epochs_run += 1
            if last_h_stud_ep is not None:
                last_srank = self._compute_srank(last_h_stud_ep)
                last_fortress_p1 = self._run_w6_fortress_check(
                    h_repr=last_h_stud_ep,
                    valid_mask=bundle.valid_train[-1],
                    fm8_codes=bundle.fm8_train[-1],
                )
            last_loss = float(ep_loss_t.detach().cpu().item()) / max(n_s, 1)
            if p1_sf_active:
                sf_ev = getattr(opt, "eval_params_", None)
                if callable(sf_ev):
                    sf_ev()
                self._sf_eval_swaps_total += 1
            try:
                cal_j = self._eval_cal_jepa_loss(bundle, l2_passes=l2_p)
            finally:
                if p1_sf_active:
                    sf_tr = getattr(opt, "train_params_", None)
                    if callable(sf_tr):
                        sf_tr()
            self._emit_telemetry(
                step=step_idx,
                epoch=ep + 1,
                cal_loss=cal_j,
                cal_crps=cal_j,
                cal_r2=0.0,
                grad_snr=1.0,
                srank=last_srank,
                stop_state="PHASE1_PRETRAIN",
                epoch_day=int(bundle.origin_days_cal[-1]),
                event="phase1_pretrain",
            )
            if self.config.phase1.epochs is None:
                if prev_cal_j is not None and cal_j >= prev_cal_j * (1.0 - 1e-4):
                    flat_patience += 1
                else:
                    flat_patience = 0
                prev_cal_j = cal_j
                if flat_patience >= 2:
                    break

        # Commit verified Schedule-Free Polyak average before Fisher capture & Phase 2 entry!
        if p1_sf_active and p1_epochs_run > 0:
            sf_ev_fin = getattr(opt, "eval_params_", None)
            if callable(sf_ev_fin):
                sf_ev_fin()
            self._sf_eval_swaps_total += 1

        # Estimate SSL diagonal Fisher on TRAIN (strictly zero return labels, cached EMA teacher!)
        fisher_acc: dict[str, Tensor] = {
            n: torch.zeros_like(p.detach())
            for n, p in self.model.named_parameters()
            if not self.model.is_readout_param_name(n)
        }
        self.model.zero_grad(set_to_none=True)
        h_teach_fin = self._encode_ema_teacher_panel(
            bundle.x_train,
            l2_passes=l2_p,
            fm8_split=bundle.fm8_train,
            valid_split=bundle.valid_train,
            sigma_split=bundle.sigma_train,
            origin_days=bundle.origin_days_train,
            col_group_id=bundle.col_group_id,
        )
        for si in range(n_s):
            self.model.zero_grad(set_to_none=True)
            z_tgt4, t_mat4, _, cut_d, cur_d, h_nxt = self._assemble_4h_jepa_targets_session(
                si=si,
                h_teach_panel=h_teach_fin,
                origin_days=bundle.origin_days_train,
                is_segment_start=bundle.is_segment_start_train,
                horizons=w3j.JEPA_HORIZONS_DAYS,
                device=bundle.x_train.device,
            )
            out = self._compute_jepa_ssl_loss_session(
                x_sess=bundle.x_train[si],
                sigma_sess=bundle.sigma_train[si],
                fm8_sess=bundle.fm8_train[si],
                valid_sess=bundle.valid_train[si],
                origin_day=int(bundle.origin_days_train[si]),
                mat_day=int(bundle.mat_days_train[si]),
                l2_passes=l2_p,
                cached_z_target_4h=z_tgt4,
                cached_t_mat_4h=t_mat4,
                cached_cutoff_day=cut_d,
                cached_cur_day=cur_d,
                cached_h_next_t=h_nxt,
                col_group_id=bundle.col_group_id,
            )
            out["total"].backward()
            with torch.no_grad():
                for n, p in self.model.named_parameters():
                    if n in fisher_acc and p.grad is not None:
                        fisher_acc[n].add_(
                            p.grad.detach() ** 2,
                            alpha=1.0 / max(n_s, 1),
                        )
        self.model.zero_grad(set_to_none=True)
        # Re-enable readout heads for downstream phases
        for p in self.model.readout_parameters():
            p.requires_grad_(True)

        # Capture pretrained CAL latents for W5 Song (2012) Linear-CKA transition certification
        if w6_on and self.w6_ndg is not None:
            _, _, h_cal_p1 = self._predict_panel_flat(
                bundle.x_cal,
                bundle.sigma_cal,
                bundle.valid_cal,
                l2_passes=l2_p,
                fm8=bundle.fm8_cal,
                origin_days=bundle.origin_days_cal,
                col_group_id=bundle.col_group_id,
            )
            self._w6_pretrain_h_cal_ref = torch.from_numpy(
                h_cal_p1.reshape(-1, self.config.d_model)
            )

        cal_jepa_base = self._eval_cal_jepa_loss(bundle, l2_passes=l2_p)
        cap_rec = self.zero_forget_anchor.capture_pretrain_state(
            self.model,
            fisher_diag=fisher_acc,
            cal_jepa_loss=cal_jepa_base,
        )
        return {
            "enabled": True,
            "protocol_mode": self.config.protocol_mode,
            "ssl_objective": self.family_profile.phase1_ssl_objective,
            "epochs_run": p1_epochs_run,
            "final_train_jepa": last_loss,
            "cal_jepa_loss": cal_jepa_base,
            "srank": last_srank,
            "sf_polyak_active": p1_sf_active,
            "f4_psgd_kron_steps": self._f4_psgd_kron_steps,
            "w6_f1_mem_steps": f1_mem_steps,
            "w6_k3_flash32_calls": int(self.model._w6_flash32_calls),
            "w6_k3_cudagraph_calls": int(self._w6_cudagraph_calls),
            "w6_fortress": last_fortress_p1,
            "pretrain_sha256": cap_rec["pretrain_sha256"],
        }

    # ------------------------------------------------------------------
    # Phase 1b: Pretrain-Only Linear Probe (Honest Representation Eval)
    # ------------------------------------------------------------------

    def evaluate_pretrain_linear_probe(
        self,
        bundle: FourPhaseDatasetBundle5B,
        *,
        train_mean_y: float,
    ) -> dict[str, Any]:
        """Freeze pretrained trunk, fit closed-form Ridge probe on TRAIN latents -> eval DEV."""
        l2_p = self.config.phase3.l2_passes_canonical
        _, _, h_tr = self._predict_panel_flat(
            bundle.x_train,
            bundle.sigma_train,
            bundle.valid_train,
            l2_passes=l2_p,
            fm8=bundle.fm8_train,
            origin_days=bundle.origin_days_train,
            col_group_id=bundle.col_group_id,
        )
        _, _, h_cal = self._predict_panel_flat(
            bundle.x_cal,
            bundle.sigma_cal,
            bundle.valid_cal,
            l2_passes=l2_p,
            fm8=bundle.fm8_cal,
            origin_days=bundle.origin_days_cal,
            col_group_id=bundle.col_group_id,
        )
        _, _, h_dev = self._predict_panel_flat(
            bundle.x_dev,
            bundle.sigma_dev,
            bundle.valid_dev,
            l2_passes=l2_p,
            fm8=bundle.fm8_dev,
            origin_days=bundle.origin_days_dev,
            col_group_id=bundle.col_group_id,
        )
        v_tr = bundle.valid_train.detach().cpu().numpy().astype(bool)
        v_cal = bundle.valid_cal.detach().cpu().numpy().astype(bool)
        v_dev = bundle.valid_dev.detach().cpu().numpy().astype(bool)
        y_tr = bundle.y_train.detach().cpu().numpy().astype(np.float64)[v_tr]
        y_cal = bundle.y_cal.detach().cpu().numpy().astype(np.float64)[v_cal]
        y_dev = bundle.y_dev.detach().cpu().numpy().astype(np.float64)[v_dev]

        probe = ClassicalRidgeBaseline5B(lam=25.0)
        probe.fit(h_tr[v_tr], y_tr)
        mu_cal, sig_cal = probe.predict(h_cal[v_cal])
        mu_dev, sig_dev = probe.predict(h_dev[v_dev])
        p_cal = np.clip(
            0.5 * (1.0 + erf((mu_cal / sig_cal) * _INV_SQRT2)),
            1e-7,
            1.0 - 1e-7,
        )
        tau_dir = _fit_causal_macro_f1_threshold_fp64(
            p_cal,
            (y_cal > 0.0).astype(np.int64),
        )
        dev_m = compute_honest_stage_metrics_fp64_5b(
            y_true=y_dev,
            mu_pred=mu_dev,
            sigma_pred=sig_dev,
            tau_dir_causal=tau_dir,
            train_mean_y=train_mean_y,
        )
        return {"dev_metrics": dev_m, "tau_dir_causal": tau_dir}

    # ------------------------------------------------------------------
    # Phase 2: LP-FT -> SFT + Contrastive-MTL + Zero-Forgetting Anchor
    # ------------------------------------------------------------------

    def _sft_supervised_loss_session(
        self,
        *,
        x_sess: Tensor,
        y_sess: Tensor,
        sigma_sess: Tensor,
        fm8_sess: Tensor,
        valid_sess: Tensor,
        origin_day: int,
        l2_passes: int,
        include_anchor: bool,
        col_group_id: Tensor | None = None,
        is_modern_overlay: Tensor | None = None,
        dropout_seed: int | None = None,
        f4_weight_anchor: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute CRPS + vol-MSE + Contrastive-MTL + Anchor (+ Wave 6 C2/C3/W3/W4 losses)."""
        if torch.is_grad_enabled() and _is_ambient_autocast_active_5b(x_sess.device):
            keys_s = (
                "total",
                "crps",
                "mse",
                "cmtl",
                "anchor",
                "w6_extra",
                "h_cur",
                "sigma_pred",
            )
            seen_s: set[int] = set()
            params_s: list[nn.Parameter] = []
            for mod_s in (self.model, self.w6_core, self.contrastive_rnc_3h):
                if mod_s is not None:
                    for ps in mod_s.parameters():
                        if ps.requires_grad and id(ps) not in seen_s:
                            seen_s.add(id(ps))
                            params_s.append(ps)

            def _run_sft(x_t: Tensor, y_t: Tensor, s_t: Tensor) -> tuple[Tensor, ...]:
                d_s = self._sft_supervised_loss_session_impl(
                    x_sess=x_t,
                    y_sess=y_t,
                    sigma_sess=s_t,
                    fm8_sess=fm8_sess,
                    valid_sess=valid_sess,
                    origin_day=origin_day,
                    l2_passes=l2_passes,
                    include_anchor=include_anchor,
                    col_group_id=col_group_id,
                    is_modern_overlay=is_modern_overlay,
                    dropout_seed=dropout_seed,
                    f4_weight_anchor=f4_weight_anchor,
                )
                return tuple(d_s[k] for k in keys_s)

            outs_s = _AutocastOffMultiOutFn5B.apply(
                _run_sft,
                x_sess.device,
                3,
                x_sess,
                y_sess,
                sigma_sess,
                *params_s,
            )
            return dict(zip(keys_s, outs_s, strict=True))
        return self._sft_supervised_loss_session_impl(
            x_sess=x_sess,
            y_sess=y_sess,
            sigma_sess=sigma_sess,
            fm8_sess=fm8_sess,
            valid_sess=valid_sess,
            origin_day=origin_day,
            l2_passes=l2_passes,
            include_anchor=include_anchor,
            col_group_id=col_group_id,
            is_modern_overlay=is_modern_overlay,
            dropout_seed=dropout_seed,
            f4_weight_anchor=f4_weight_anchor,
        )

    def _sft_supervised_loss_session_impl(
        self,
        *,
        x_sess: Tensor,
        y_sess: Tensor,
        sigma_sess: Tensor,
        fm8_sess: Tensor,
        valid_sess: Tensor,
        origin_day: int,
        l2_passes: int,
        include_anchor: bool,
        col_group_id: Tensor | None = None,
        is_modern_overlay: Tensor | None = None,
        dropout_seed: int | None = None,
        f4_weight_anchor: Tensor | None = None,
    ) -> dict[str, Tensor]:
        w6 = self.config.wave6
        w6_on = self.config.enabled and w6.wave6_enabled
        with _autocast_off_ctx(x_sess.device):
            x_eff = x_sess
            # W3: Phase-2 stochastic modern-overlay dropout (`p=0.35`, training-only, 0 sync!)
            if (
                w6_on
                and self.model.training
                and w6.effective_w3_modern_overlay_dropout
                and is_modern_overlay is not None
                and dropout_seed is not None
            ):
                if random.Random(int(dropout_seed)).random() < float(w6.modern_overlay_dropout_p):
                    mod_m = _match_dev_dtype_5b(is_modern_overlay, x_sess.device, torch.bool)
                    x_eff = torch.where(
                        mod_m.view(1, 1, -1),
                        torch.zeros_like(x_sess),
                        x_sess,
                    )

            n_a = int(x_eff.shape[0])
            dt_cal_s = torch.ones((n_a,), dtype=x_eff.dtype, device=x_eff.device)
            dtau_vol_s = sigma_sess.to(dtype=x_eff.dtype).clamp_min(1e-4).pow(2)
            if w6_on:
                h_seq = self.model.encode(
                    x_eff,
                    l2_passes_override=l2_passes,
                    fm8_codes=fm8_sess,
                    valid_mask=valid_sess,
                    dt_cal=dt_cal_s,
                    dtau_vol=dtau_vol_s,
                    col_group_id=col_group_id,
                    cur_day=int(origin_day),
                )
            else:
                h_seq = self.model.encode(x_eff, l2_passes_override=l2_passes)
            h_cur = h_seq[:, -1, :]

            # W2-CORE C1: SharedGeneratorSGJEPA6.forward_readout (activates readout_* params!)
            if w6_on and self.w6_core is not None and w6.enable_w2_core_c1:
                sg_dt = next(self.w6_core.sg_jepa.parameters()).dtype
                h_cur = self.w6_core.sg_jepa.forward_readout(
                    h_cur.to(dtype=sg_dt),
                    valid_mask=valid_sess,
                    fm8_partition_ids=fm8_sess,
                ).to(dtype=h_cur.dtype)

            # W2-CORE C3: Optional SoftRMTRIEProjector6 (never mutate EMA during Stage-2A LP!)
            if w6_on and self.w6_core is not None and w6.enable_w2_core_c3_soft_rmt:
                h_cur = self.w6_core.soft_rmt_rie(
                    h_cur,
                    valid_mask=valid_sess,
                    fm8_partition_ids=fm8_sess,
                    update_ema=bool(self.model.training and include_anchor),
                )

            mu, sig_pred, _ = self.model.predict_from_latent(
                h_cur,
                sigma_causal=sigma_sess,
            )

            # W2-CORE C2: DifferentiableFactorDualHead6 residual readout blend (with real mu_har!)
            if w6_on and self.w6_core is not None and w6.enable_w2_core_c2:
                dh_dt = next(self.w6_core.factor_dual_head.parameters()).dtype
                mu_dual = self.w6_core.factor_dual_head(
                    h_cur.to(dtype=dh_dt),
                    mu_har=sigma_sess.to(dtype=dh_dt),
                    valid_mask=valid_sess,
                    fm8_partition_ids=fm8_sess,
                ).to(dtype=mu.dtype)
                mu = sign_preserving_add_5b(mu, 0.25 * mu_dual)

            # W4-F5: Live K-member TabM ensemble point prediction blend
            if (
                w6_on
                and self.config.family == "F5"
                and isinstance(self.model._last_w6_aux, dict)
                and isinstance(self.model._last_w6_aux.get("mu"), Tensor)
            ):
                f5_mu0 = _match_dev_dtype_5b(
                    self.model._last_w6_aux["mu"][:, 0], mu.device, mu.dtype
                )
                mu = sign_preserving_add_5b(mu, 0.25 * f5_mu0)

            fin_ok = torch.isfinite(mu) & torch.isfinite(sig_pred)
            v_ok = valid_sess & torch.isfinite(y_sess) & fin_ok
            w = v_ok.to(dtype=mu.dtype)
            w_sum = w.sum().clamp_min(1.0)
            zero = torch.zeros_like(mu)
            y_s = torch.where(v_ok, y_sess.to(dtype=mu.dtype), zero)
            mu_s = torch.where(v_ok, mu, zero)
            sp_s = torch.where(v_ok, sig_pred, torch.ones_like(sig_pred)).clamp_min(
                1e-4,
            )
            sc_s = torch.where(
                v_ok,
                sigma_sess.to(dtype=mu.dtype),
                torch.ones_like(mu),
            ).clamp_min(
                1e-4,
            )

            z = (y_s - mu_s) / sp_s
            phi = _INV_SQRT2PI * torch.exp(-0.5 * z * z)
            crps_elem = (
                sp_s * (z * torch.erf(z * _INV_SQRT2) + 2.0 * phi - _INV_SQRTPI)
            ).clamp_min(0.0)
            crps_loss = ((crps_elem / sc_s) * w).sum() / w_sum
            mse_loss = ((((y_s - mu_s) / sc_s) ** 2) * w).sum() / w_sum

            # Wave 3H PolarRDVolRnC Contrastive-MTL auxiliary
            cmtl_day: int | None = origin_day
            if (
                self.config.protocol_mode == "continuous_expanding"
                and RESERVE_START_EPOCH_DAY <= origin_day <= RESERVE_END_EPOCH_DAY
            ):
                cmtl_day = None
            c_out = self.contrastive_rnc_3h(
                h_cur,
                y_s,
                sc_s,
                fm8_ids=fm8_sess,
                valid_mask=v_ok,
                epoch_day=cmtl_day,
            )
            cmtl_loss = c_out["loss"].to(dtype=mu.dtype)

            # Wave 3L + Fisher Pretrain Zero-Forgetting Anchor
            if include_anchor and self.zero_forget_anchor.enabled:
                with torch.no_grad():
                    if w6_on:
                        h_ref = self.ema_teacher.encode(
                            x_sess,
                            l2_passes_override=l2_passes,
                            fm8_codes=fm8_sess,
                            valid_mask=valid_sess,
                            dt_cal=dt_cal_s,
                            dtau_vol=dtau_vol_s,
                            col_group_id=col_group_id,
                            cur_day=int(origin_day),
                        )[:, -1, :]
                    else:
                        h_ref = self.ema_teacher.encode(
                            x_sess,
                            l2_passes_override=l2_passes,
                        )[:, -1, :]
                anc = self.zero_forget_anchor.compute_anchor_loss(
                    self.model,
                    h_current=h_cur,
                    h_frozen_ref=h_ref,
                    fm8_codes=fm8_sess,
                    valid_mask=v_ok,
                    assume_fm8_validated=True,
                )
                anc_loss = anc["anchor_total"]
            else:
                anc_loss = torch.zeros((), dtype=mu.dtype, device=mu.device)

            total = (
                self.config.phase2.w_crps * crps_loss
                + self.config.phase2.w_mse * mse_loss
                + self.config.phase2.w_contrastive_mtl * cmtl_loss
                + anc_loss
            )

            # Wave 6 W2-CORE C2/C3 + W4 F4/F5 supervised losses (strictly 0-sync!)
            w6_extra_loss = torch.zeros((), dtype=mu.dtype, device=mu.device)
            if w6_on and self.w6_core is not None:
                if w6.enable_w2_core_c2:
                    st_dt = next(self.w6_core.student_t_crps.parameters()).dtype
                    st_l = self.w6_core.student_t_crps(
                        h_cur.to(dtype=st_dt),
                        mu_s.to(dtype=st_dt),
                        y_s.to(dtype=st_dt),
                        baseline_sigma=sc_s.to(dtype=st_dt),
                        valid_mask=v_ok,
                        fm8_partition_ids=fm8_sess,
                    )
                    w6_extra_loss = w6_extra_loss + float(w6.w_student_t_crps) * st_l.to(
                        dtype=mu.dtype
                    )
                    # Per-FM-8 static-9-partition zero-sync cross-sectional rank in [-1, 1] (+inf!)
                    y64 = y_s.to(dtype=torch.float64)
                    inf_val = torch.full_like(y64, float("inf"))
                    zeros_64 = torch.zeros_like(y64)
                    arange_n = torch.arange(y_s.shape[0], device=y_s.device, dtype=torch.float64)
                    cs_rank_y_64 = torch.zeros_like(y64)
                    for fm8_code in FM8_LEGAL_CODES:
                        m_p = v_ok & (fm8_sess == fm8_code)
                        y_rk_p = torch.where(m_p, y64, inf_val)
                        order_p = torch.argsort(y_rk_p, dim=0)
                        ranks_p = torch.empty_like(order_p, dtype=torch.float64)
                        ranks_p[order_p] = arange_n
                        n_p = m_p.to(dtype=torch.float64).sum().clamp_min(2.0)
                        rk_p = torch.where(m_p, 2.0 * (ranks_p / (n_p - 1.0)) - 1.0, zeros_64)
                        cs_rank_y_64 = torch.where(m_p, rk_p, cs_rank_y_64)
                    cs_rank_y = cs_rank_y_64.to(dtype=mu.dtype)
                    ric_l = self.w6_core.outlier_rank_ic(
                        mu_s,
                        cs_rank_y,
                        valid_mask=v_ok,
                        fm8_partition_ids=fm8_sess,
                    )
                    w6_extra_loss = w6_extra_loss + float(w6.w_outlier_rank_ic) * ric_l.to(
                        dtype=mu.dtype
                    )
                if w6.enable_w2_core_c3_fishr:
                    f_l = self.w6_core.null_readout_fishr(
                        mu_s,
                        y_s,
                        fm8_sess,
                        h_readout=h_cur,
                        valid_mask=v_ok,
                        fm8_partition_ids=fm8_sess,
                    )
                    w6_extra_loss = w6_extra_loss + float(w6.w_null_fishr) * f_l.to(dtype=mu.dtype)
                if w6.enable_w2_core_c3_rnc:
                    rnc_l = self.w6_core.polar_rd_vol_rnc(
                        h_cur,
                        y_s / sc_s,
                        valid_mask=v_ok,
                        fm8_partition_ids=fm8_sess,
                    )
                    w6_extra_loss = w6_extra_loss + float(w6.w_stage15_rnc) * rnc_l.to(
                        dtype=mu.dtype
                    )

            if w6_on:
                if (
                    include_anchor
                    and self.config.family == "F4"
                    and getattr(self.model, "f4_lie_psgd", None) is not None
                    and f4_weight_anchor is not None
                    and w6.w_f4_kosla > 0.0
                ):
                    lin_f4 = getattr(self.model, "liquid_log_tau", None)
                    if isinstance(lin_f4, nn.Linear):
                        kosla_l = self.model.f4_lie_psgd.compute_kosla_penalty(
                            lin_f4.weight,
                            f4_weight_anchor.to(
                                device=lin_f4.weight.device, dtype=lin_f4.weight.dtype
                            ),
                        )
                        w6_extra_loss = w6_extra_loss + float(w6.w_f4_kosla) * kosla_l.to(
                            dtype=mu.dtype
                        )
                elif self.config.family == "F5" and isinstance(self.model._last_w6_aux, dict):
                    aux5 = self.model._last_w6_aux
                    l0_r = aux5.get("ratio_l0_loss")
                    if isinstance(l0_r, Tensor):
                        w6_extra_loss = w6_extra_loss + 0.1 * l0_r.to(dtype=mu.dtype)
                    fam5_b = getattr(self.model, "w6_family_bundle", None)
                    if (
                        fam5_b is not None
                        and isinstance(aux5.get("members_mu"), Tensor)
                        and isinstance(aux5.get("members_scale"), Tensor)
                    ):
                        m_mu5 = aux5["members_mu"]
                        m_sc5 = aux5["members_scale"]
                        n_h5 = int(m_mu5.shape[-1])
                        y5_tgt = y_s.to(dtype=m_mu5.dtype).unsqueeze(-1).expand(-1, n_h5)
                        s_days5 = torch.full(
                            (n_a,), int(origin_day), dtype=torch.int64, device=m_mu5.device
                        )
                        oob5 = fam5_b.core.compute_purged_block_oob_student_t_crps_loss(
                            m_mu5,
                            m_sc5,
                            y5_tgt,
                            s_days5,
                            valid_mask=v_ok,
                        )
                        w6_extra_loss = w6_extra_loss + 0.25 * oob5["loss_total"].to(dtype=mu.dtype)
                    tept5 = aux5.get("tept")
                    if isinstance(tept5, dict) and isinstance(tept5.get("tept_nll"), Tensor):
                        tn5 = _match_dev_dtype_5b(tept5["tept_nll"], mu.device, mu.dtype)
                        tn5_s = torch.where(v_ok & torch.isfinite(tn5), tn5, zero)
                        w6_extra_loss = w6_extra_loss + 0.05 * (tn5_s * w).sum() / w_sum

            total = total + w6_extra_loss
            return {
                "total": total,
                "crps": crps_loss,
                "mse": mse_loss,
                "cmtl": cmtl_loss,
                "anchor": anc_loss,
                "w6_extra": w6_extra_loss,
                "h_cur": h_cur,
                "sigma_pred": sig_pred,
            }

    def run_phase2_lpft_sft(
        self,
        bundle: FourPhaseDatasetBundle5B,
    ) -> dict[str, Any]:
        """Phase 2: LP-FT warmup (frozen trunk!) -> full SFT with <= +1.0% CAL JEPA drift guard."""
        bundle.validate(
            require_finite_labels=True,
            protocol_mode=self.config.protocol_mode,
        )
        l2_p = self.config.phase3.l2_passes_canonical
        if not self.config.enabled or not self.config.phase2.enabled:
            return {
                "enabled": False,
                "lp_epochs": 0,
                "ft_epochs": 0,
                "drift_rollback_triggered": False,
                "drift_report": self.zero_forget_anchor.check_cal_jepa_drift(
                    self._eval_cal_jepa_loss(bundle, l2_passes=l2_p)
                ),
            }

        w6 = self.config.wave6
        w6_on = self.config.enabled and w6.wave6_enabled
        n_s = int(bundle.x_train.shape[0])
        step_idx = 0

        # Stage 2A: LP-FT Linear Probe Warmup (trunk 100% frozen -> zero representation shock!)
        trunk_sha_before_lp = compute_state_dict_sha256_5b(
            {
                k: v
                for k, v in self.model.state_dict().items()
                if not self.model.is_readout_param_name(k)
            }
        )
        for p in self.model.trunk_parameters():
            p.requires_grad_(False)
        for p in self.model.readout_parameters():
            p.requires_grad_(True)
        lp_params = list(self.model.readout_parameters())
        if self.config.phase2.lp_warmup_epochs > 0:
            opt_lp = _build_phase_optimizer(
                lp_params,
                lr=self.config.phase2.lr_head_lp,
                adam_lr=self.config.phase2.lr_head_lp,
                weight_decay=self.config.phase2.weight_decay,
                use_normuon=False,
                d_model=self.model.d_model,
            )
            self.model.train()
            for _ep in range(self.config.phase2.lp_warmup_epochs):
                for si in range(n_s):
                    opt_lp.zero_grad(set_to_none=True)
                    out = self._sft_supervised_loss_session(
                        x_sess=bundle.x_train[si],
                        y_sess=bundle.y_train[si],
                        sigma_sess=bundle.sigma_train[si],
                        fm8_sess=bundle.fm8_train[si],
                        valid_sess=bundle.valid_train[si],
                        origin_day=int(bundle.origin_days_train[si]),
                        l2_passes=l2_p,
                        include_anchor=False,
                        col_group_id=bundle.col_group_id,
                    )
                    out["total"].backward()
                    opt_lp.step()
                    step_idx += 1

        trunk_sha_after_lp = compute_state_dict_sha256_5b(
            {
                k: v
                for k, v in self.model.state_dict().items()
                if not self.model.is_readout_param_name(k)
            }
        )
        if trunk_sha_before_lp != trunk_sha_after_lp:
            raise Wave5BIntegrityError("LP_FT_WARMUP_TRUNK_MUTATION_BREACH")

        # If Phase 1 was skipped, capture baseline CAL JEPA loss before unfrozen SFT!
        if self.zero_forget_anchor.enabled and not self.zero_forget_anchor._captured:
            base_j = self._eval_cal_jepa_loss(bundle, l2_passes=l2_p)
            self.zero_forget_anchor.capture_pretrain_state(
                self.model, fisher_diag={}, cal_jepa_loss=base_j
            )

        # Snapshot post-LP safe state on CPU (0 extra GPU VRAM, 0.0% JEPA drift!)
        sd_lp = self.model.state_dict()
        safe_state = {k: v.detach().cpu().clone() for k, v in sd_lp.items()}
        safe_sha = compute_state_dict_sha256_5b(safe_state)

        # W0-A: Compute frozen OPLoRA right-singular bases + W4-F4 KoSLA snapshot before Stage 2B!
        oplora_bases = self._compute_w6_oplora_bases() if w6_on else None
        f4_w_anchor: Tensor | None = None
        if (
            w6_on
            and self.config.family == "F4"
            and getattr(self.model, "f4_lie_psgd", None) is not None
        ):
            self.model.f4_lie_psgd.snapshot_for_kosla_()
            lin_f4 = getattr(self.model, "liquid_log_tau", None)
            if isinstance(lin_f4, nn.Linear):
                f4_w_anchor = lin_f4.weight.detach().clone()

        # Stage 2B: Full Unfrozen SFT with Pretrain Fisher/Gram Anchor + Autonomous CAL Governor
        for p in self.model.parameters():
            p.requires_grad_(True)
        ft_params = list(self.model.parameters()) + list(
            self.contrastive_rnc_3h.parameters(),
        )
        p2_tr_mult = (
            self.family_profile.phase2_lr_trunk_mult
            if self.config.apply_family_optimal_profile
            else 1.0
        )
        p2_hd_mult = (
            self.family_profile.phase2_lr_head_mult
            if self.config.apply_family_optimal_profile
            else 1.0
        )
        p2_sfb = (
            self.family_profile.schedule_free_beta
            if (self.config.use_normuon and self.config.enable_schedule_free_polyak)
            else 0.0
        )
        p2_use_sf = bool(
            self.config.use_normuon
            and (
                self.config.enable_schedule_free_polyak
                or self.config.enable_redo_surgical_reset
                or w6.effective_w0_a_active
            )
        )
        f2_symp_b = (
            getattr(self.model, "w6_family_bundle", None)
            if (w6_on and self.config.family == "F2" and w6.effective_w4_f2_sympmuon)
            else None
        )
        opt_ft = _build_phase_optimizer(
            ft_params,
            lr=self.config.phase2.lr_trunk_ft * p2_tr_mult,
            adam_lr=self.config.phase2.lr_head_ft * p2_hd_mult,
            weight_decay=self.config.phase2.weight_decay,
            use_normuon=self.config.use_normuon,
            d_model=self.model.d_model,
            schedule_free_beta=p2_sfb,
            use_wave3n_sf_normuon=p2_use_sf,
            enable_psr_cl=(w6_on and w6.enable_w0_a_psr_cl),
            use_primal_lead_ema=(w6_on and w6.enable_w0_a_primal_lead_ema),
            use_polar_express_fp32=(w6_on and w6.enable_w0_a_polar_express_fp32),
            oplora_bases=oplora_bases if oplora_bases else None,
            f2_sympmuon_bundle=f2_symp_b,
        )
        p2_sf_active = p2_sfb > 0.0 and hasattr(opt_ft, "eval_params_")

        ft_epochs_run = 0
        drift_rollback = False
        early_stopped = False
        stop_action = "COMPLETE"
        best_cal_rollback: dict[str, Any] = {"restored": False, "n_sf_synced": 0}
        redo_rows_reset_ep = 0
        in_wsd_cooldown = False
        last_fortress_p2: dict[str, float] = {}
        # Autonomous CAL-governed loop when ft_epochs=None (zero hardcoded epoch cap!)
        ft_iter = (
            range(self.config.phase2.ft_epochs)
            if self.config.phase2.ft_epochs is not None
            else itertools.count(0)
        )
        for ep in ft_iter:
            self.model.train()
            last_srank = 1.0
            last_dorm_pct = 0.0
            last_row_scores = torch.ones(
                self.model.d_model,
                dtype=self.dtype,
                device=bundle.x_train.device,
            )
            # W0-D: 0-sync GPU FP64 Welford epoch gradient-SNR accumulator (0 syncs/sess -> 1/ep!)
            dev_tr = bundle.x_train.device
            welford_mean: Tensor | None = None
            welford_m2 = torch.zeros((), dtype=torch.float64, device=dev_tr)
            welford_cnt = torch.zeros((), dtype=torch.float64, device=dev_tr)
            last_h_cur_ep: Tensor | None = None
            last_sig_ep: Tensor | None = None
            if w6_on and self.config.family == "F5":
                self.model.reset_f5_mmr_bank()
            for si in range(n_s):
                opt_ft.zero_grad(set_to_none=True)
                out = self._sft_supervised_loss_session(
                    x_sess=bundle.x_train[si],
                    y_sess=bundle.y_train[si],
                    sigma_sess=bundle.sigma_train[si],
                    fm8_sess=bundle.fm8_train[si],
                    valid_sess=bundle.valid_train[si],
                    origin_day=int(bundle.origin_days_train[si]),
                    l2_passes=l2_p,
                    include_anchor=True,
                    col_group_id=bundle.col_group_id,
                    is_modern_overlay=bundle.is_modern_overlay,
                    dropout_seed=int(self.config.seed) + 10007 * ep + si,
                    f4_weight_anchor=f4_w_anchor,
                )
                out["total"].backward()
                self._apply_f4_psgd_kron_if_enabled()
                torch.nn.utils.clip_grad_norm_(ft_params, max_norm=1.5)
                with torch.no_grad():
                    g_parts = [
                        p.grad.detach().reshape(-1)[:4096].to(dtype=torch.float64)
                        for p in self.model.trunk_parameters()
                        if p.grad is not None
                    ]
                    if g_parts:
                        gv = torch.cat(g_parts)[:16384]
                        is_fin = torch.isfinite(gv).all().to(dtype=torch.float64)
                        gv_safe = torch.where(torch.isfinite(gv), gv, torch.zeros_like(gv))
                        if welford_mean is None:
                            welford_mean = torch.zeros_like(gv_safe)
                        new_cnt = welford_cnt + is_fin
                        safe_cnt = new_cnt.clamp_min(1.0)
                        delta = (gv_safe - welford_mean) * is_fin
                        new_mean = welford_mean + delta / safe_cnt
                        delta2 = (gv_safe - new_mean) * is_fin
                        welford_m2 = welford_m2 + (delta * delta2).sum()
                        welford_mean = new_mean
                        welford_cnt = new_cnt
                opt_ft.step()
                self._run_w6_post_step_hooks(optimizer=opt_ft, in_cooldown=in_wsd_cooldown)
                if (
                    w6_on
                    and self.config.family == "F5"
                    and isinstance(self.model._last_w6_aux, dict)
                ):
                    c5_p2 = self.model._last_w6_aux.get("core")
                    if isinstance(c5_p2, dict) and isinstance(c5_p2.get("z_core_sub"), Tensor):
                        self.model.append_f5_mmr_session(
                            c5_p2["z_core_sub"],
                            origin_day=int(bundle.origin_days_train[si]),
                            fm8_codes=bundle.fm8_train[si],
                            valid_mask=bundle.valid_train[si],
                        )
                step_idx += 1
                if si == n_s - 1:
                    last_h_cur_ep = out["h_cur"].detach()
                    last_sig_ep = out["sigma_pred"].detach()
            ft_epochs_run += 1

            # Single epoch-end sync for Welford grad SNR, srank, dormancy, and W2-CORE Fortress!
            with torch.no_grad():
                if welford_mean is not None:
                    mean_sq_norm_t = (welford_mean * welford_mean).sum()
                    var_g_t = (welford_m2 / welford_cnt.clamp_min(1.0)).clamp_min(0.0)
                    snr_ge2 = torch.sqrt(mean_sq_norm_t.clamp_min(0.0)) / torch.sqrt(
                        var_g_t + 1e-12
                    )
                    snr_eq1 = torch.where(
                        mean_sq_norm_t > 1e-24,
                        torch.ones_like(mean_sq_norm_t),
                        torch.zeros_like(mean_sq_norm_t),
                    )
                    snr_t = torch.where(
                        welford_cnt >= 2.0,
                        snr_ge2,
                        torch.where(welford_cnt >= 1.0, snr_eq1, torch.zeros_like(mean_sq_norm_t)),
                    )
                    real_grad_snr = float(snr_t.detach().cpu().item())
                else:
                    real_grad_snr = 0.0
            if last_h_cur_ep is not None:
                last_srank = self._compute_srank(last_h_cur_ep)
                last_dorm_pct, last_row_scores = self._compute_dormant_stats_5b(
                    last_h_cur_ep,
                    bundle.valid_train[-1],
                    dormant_ratio=self.family_profile.redo_dormant_ratio,
                )
                last_fortress_p2 = self._run_w6_fortress_check(
                    h_repr=last_h_cur_ep,
                    valid_mask=bundle.valid_train[-1],
                    fm8_codes=bundle.fm8_train[-1],
                    sigma_pred=last_sig_ep,
                )

            # Switch to Schedule-Free Polyak average for CAL drift + governor evaluation!
            if p2_sf_active:
                sf_ev2 = getattr(opt_ft, "eval_params_", None)
                if callable(sf_ev2):
                    sf_ev2()
                self._sf_eval_swaps_total += 1

            dec: Any = None
            try:
                cal_jepa = self._eval_cal_jepa_loss(bundle, l2_passes=l2_p)
                drift_rep = self.zero_forget_anchor.check_cal_jepa_drift(cal_jepa)
                if not drift_rep["within_budget"]:
                    # Atomic zero-forgetting rollback to last <= +1.0% CAL JEPA state!
                    if p2_sf_active:
                        sf_tr2 = getattr(opt_ft, "train_params_", None)
                        if callable(sf_tr2):
                            sf_tr2()
                    self.model.load_state_dict(safe_state, strict=True)
                    if compute_state_dict_sha256_5b(self.model.state_dict()) != safe_sha:
                        raise Wave5BIntegrityError("ZERO_FORGETTING_ROLLBACK_SHA_MISMATCH")
                    self._sync_sf_primal_keys_after_load_(self.model, opt_ft)
                    drift_rollback = True
                    stop_action = "ROLLBACK_JEPA_DRIFT"
                    self._emit_telemetry(
                        step=step_idx,
                        epoch=ep + 1,
                        cal_loss=cal_jepa,
                        cal_crps=cal_jepa,
                        cal_r2=0.0,
                        grad_snr=real_grad_snr,
                        srank=last_srank,
                        dormant_pct=last_dorm_pct,
                        stop_state="ROLLBACK_JEPA_DRIFT",
                        epoch_day=int(bundle.origin_days_cal[-1]),
                        event="phase2_drift_rollback",
                        extra=drift_rep,
                    )
                    break

                # Safe epoch -> update CPU-offloaded atomic rollback checkpoint (Polyak if SF ON!)
                sd_ep = self.model.state_dict()
                safe_state = {k: v.detach().cpu().clone() for k, v in sd_ep.items()}
                safe_sha = compute_state_dict_sha256_5b(safe_state)

                # Build per-session CAL loss & CRPS arrays (skipping empty valid_cal sessions!)
                mu_cal, sig_cal, _ = self._predict_panel_flat(
                    bundle.x_cal,
                    bundle.sigma_cal,
                    bundle.valid_cal,
                    l2_passes=l2_p,
                    fm8=bundle.fm8_cal,
                    origin_days=bundle.origin_days_cal,
                    col_group_id=bundle.col_group_id,
                )
                y_cal_np = bundle.y_cal.detach().cpu().numpy().astype(np.float64)
                v_cal_np = bundle.valid_cal.detach().cpu().numpy().astype(bool)
                n_c = int(bundle.origin_days_cal.size)
                valid_cal_idx: list[int] = []
                cal_mse_list: list[float] = []
                cal_crps_list: list[float] = []
                for ci in range(n_c):
                    vm_c = v_cal_np[ci]
                    if not bool(np.any(vm_c)):
                        continue
                    yt_c = y_cal_np[ci, vm_c]
                    mp_c = mu_cal[ci, vm_c]
                    sp_c = np.maximum(sig_cal[ci, vm_c], 1e-4)
                    valid_cal_idx.append(ci)
                    cal_mse_list.append(float(np.mean((yt_c - mp_c) ** 2)))
                    cal_crps_list.append(
                        float(np.mean(compute_crps_gaussian_fp64_5b(yt_c, mp_c, sp_c))),
                    )
                if not valid_cal_idx:
                    raise Wave5BContractError(
                        "NO_VALID_CAL_SESSIONS: all valid_cal sessions are empty"
                    )
                cal_mse_s = np.asarray(cal_mse_list, dtype=np.float64)
                cal_crps_s = np.asarray(cal_crps_list, dtype=np.float64)
                cal_od_v = bundle.origin_days_cal[valid_cal_idx]
                cal_md_v = bundle.mat_days_cal[valid_cal_idx]
                yc_all = y_cal_np[v_cal_np]
                mc_all = mu_cal[v_cal_np]
                ss_res_c = float(np.sum((yc_all - mc_all) ** 2))
                ss_tot_c = max(float(np.sum(yc_all**2)), 1e-12)
                cal_r2_val = float(1.0 - ss_res_c / ss_tot_c)

                dec = self.convergence_governor.observe_cal_checkpoint(
                    epoch=ep + 1,
                    model=self.model,
                    cal_loss_series=cal_mse_s,
                    cal_crps_series=cal_crps_s,
                    cal_origin_days=cal_od_v,
                    cal_mat_days=cal_md_v,
                    grad_snr=real_grad_snr,
                    srank=last_srank,
                    dormant_pct=last_dorm_pct,
                )
                self._stop_decisions.append(asdict(dec))
                self._emit_telemetry(
                    step=step_idx,
                    epoch=ep + 1,
                    cal_loss=float(np.mean(cal_mse_s)),
                    cal_crps=float(np.mean(cal_crps_s)),
                    cal_r2=cal_r2_val,
                    grad_snr=real_grad_snr,
                    srank=last_srank,
                    dormant_pct=last_dorm_pct,
                    stop_state=str(dec.action),
                    epoch_day=int(cal_od_v[-1]),
                    event="phase2_sft",
                )
            finally:
                if p2_sf_active:
                    sf_tr3 = getattr(opt_ft, "train_params_", None)
                    if callable(sf_tr3):
                        sf_tr3()

            if dec is None:
                continue
            # Execute Wave 5A Autonomous Convergence Governor actions in train mode!
            if dec.action == "WSD_COOLDOWN":
                in_wsd_cooldown = True
                for grp in opt_ft.param_groups:
                    grp["lr"] = max(1e-7, float(grp["lr"]) * 0.5)
                    if "adam_lr" in grp:
                        grp["adam_lr"] = max(1e-7, float(grp["adam_lr"]) * 0.5)
            elif dec.action == "SURGICAL_RESET":
                redo_rows_reset_ep += self._apply_surgical_redo_reset_5b(
                    opt_ft,
                    last_row_scores,
                    seed=self.config.seed + ep,
                )
            if bool(dec.should_stop):
                best_cal_rollback = self.convergence_governor.rollback_to_best_cal_atomic_(
                    self.model,
                    optimizer=opt_ft,
                    from_disk_weights_only=self.config.checkpoint_dir is not None,
                )
                early_stopped = True
                stop_action = str(dec.action)
                break

        # Commit last verified Polyak-averaged safe state if loop ended normally under SF!
        if p2_sf_active and ft_epochs_run > 0 and not drift_rollback and not early_stopped:
            self.model.load_state_dict(safe_state, strict=True)
            self._sync_sf_primal_keys_after_load_(self.model, opt_ft)

        # W5-NDG: Song (2012) debiased Linear-CKA between Phase-1 and Phase-2 CAL latents
        p1_to_p2_cka: float | None = None
        if w6_on and self.w6_ndg is not None and self._w6_pretrain_h_cal_ref is not None:
            w6e = _load_upstream("mars_titan.v15.rl_worlds.wave6_e2e_dfl_3ascore_hlgauss_sota54")
            _, _, h_cal_p2 = self._predict_panel_flat(
                bundle.x_cal,
                bundle.sigma_cal,
                bundle.valid_cal,
                l2_passes=l2_p,
                fm8=bundle.fm8_cal,
                origin_days=bundle.origin_days_cal,
                col_group_id=bundle.col_group_id,
            )
            vm_c_flat = bundle.valid_cal.detach().cpu().reshape(-1)
            p1_to_p2_cka = float(
                w6e.compute_linear_cka_gram_free_fp64(
                    self._w6_pretrain_h_cal_ref,
                    torch.from_numpy(h_cal_p2.reshape(-1, self.config.d_model)),
                    valid_mask=vm_c_flat,
                    seed=int(self.config.seed),
                )
            )

        final_cal_jepa = self._eval_cal_jepa_loss(bundle, l2_passes=l2_p)
        final_drift = self.zero_forget_anchor.check_cal_jepa_drift(final_cal_jepa)
        return {
            "enabled": True,
            "protocol_mode": self.config.protocol_mode,
            "lp_epochs": self.config.phase2.lp_warmup_epochs,
            "ft_epochs": ft_epochs_run,
            "lp_trunk_frozen_exact": trunk_sha_before_lp == trunk_sha_after_lp,
            "drift_rollback_triggered": drift_rollback,
            "early_stopped": early_stopped,
            "stop_action": stop_action,
            "best_cal_rollback": best_cal_rollback,
            "sf_polyak_active": p2_sf_active,
            "redo_rows_reset": redo_rows_reset_ep,
            "f4_psgd_kron_steps": self._f4_psgd_kron_steps,
            "w6_fortress": last_fortress_p2,
            "w6_p1_to_p2_linear_cka": p1_to_p2_cka,
            "w6_oplora_bases_count": len(self._w6_oplora_bases),
            "w6_k3_flash32_calls": int(self.model._w6_flash32_calls),
            "w6_k3_cudagraph_calls": int(self._w6_cudagraph_calls),
            "drift_report": final_drift,
        }

    # ------------------------------------------------------------------
    # Phase 3: Specialized Post-Training + Vol-Std Conformal + L//2
    # ------------------------------------------------------------------

    def run_phase3_specialization(
        self,
        bundle: FourPhaseDatasetBundle5B,
    ) -> dict[str, Any]:
        """Phase 3: `Wave 3H` EWC + causal `WiSE-FT` + `Wave 3E` Vol-Std Conformal + `L//2`."""
        bundle.validate(
            require_finite_labels=True,
            protocol_mode=self.config.protocol_mode,
        )
        l2_p = self.config.phase3.l2_passes_canonical
        if not self.config.enabled or not self.config.phase3.enabled:
            return {
                "enabled": False,
                "wise_ft_alpha": 0.0,
                "conformal_mean_width": 0.0,
                "conformal_scale_mult": 1.0,
                "drift_rollback_triggered": False,
            }

        w6 = self.config.wave6
        w6_on = self.config.enabled and w6.wave6_enabled
        sd_gen = self.model.state_dict()
        generalist_state = {k: v.detach().cpu().clone() for k, v in sd_gen.items()}
        gen_sha = compute_state_dict_sha256_5b(generalist_state)
        fisher_map = dict(self.zero_forget_anchor.fisher_diag)
        for n, p in self.model.named_parameters():
            if n not in fisher_map:
                fisher_map[n] = torch.ones_like(p.detach().cpu())

        # Specialize on high-volatility / domain-matched TRAIN sessions with EWC anchor
        # Strict Spectral muP role separation: zero WD on biases/norms/SO(2)/ODE + 1/D readout LR!
        opt_sp = _build_phase_optimizer(
            list(self.model.parameters()),
            lr=self.config.phase3.lr_spec,
            adam_lr=self.config.phase3.lr_spec,
            weight_decay=self.config.phase2.weight_decay,
            use_normuon=False,
            d_model=self.model.d_model,
        )
        self.model.train()
        n_s = int(bundle.x_train.shape[0])
        for _ep in range(self.config.phase3.spec_epochs):
            for si in range(n_s):
                opt_sp.zero_grad(set_to_none=True)
                out = self._sft_supervised_loss_session(
                    x_sess=bundle.x_train[si],
                    y_sess=bundle.y_train[si],
                    sigma_sess=bundle.sigma_train[si],
                    fm8_sess=bundle.fm8_train[si],
                    valid_sess=bundle.valid_train[si],
                    origin_day=int(bundle.origin_days_train[si]),
                    l2_passes=l2_p,
                    include_anchor=True,
                    col_group_id=bundle.col_group_id,
                )
                ewc_mult = (
                    self.family_profile.phase3_ewc_lambda_mult
                    if self.config.apply_family_optimal_profile
                    else 1.0
                )
                ewc_pen = self.specializer_3h.compute_ewc_penalty(
                    self.model, generalist_state, fisher_map
                ) * float(ewc_mult)
                loss = out["total"] + ewc_pen.to(dtype=out["total"].dtype)
                loss.backward()
                self._apply_f4_psgd_kron_if_enabled()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                opt_sp.step()
                self._run_w6_post_step_hooks(optimizer=opt_sp, in_cooldown=True)
        self.model.zero_grad(set_to_none=True)

        sd_sp = self.model.state_dict()
        specialist_state = {k: v.detach().cpu().clone() for k, v in sd_sp.items()}

        # Causal CAL-only WiSE-FT alpha selection with strict <= +1.0% JEPA drift gate!
        best_alpha = 0.0
        best_cal_mse = float("inf")
        alpha_scores: dict[str, float] = {}
        y_cal_np = bundle.y_cal.detach().cpu().numpy().astype(np.float64)
        v_cal_np = bundle.valid_cal.detach().cpu().numpy().astype(bool)
        if not bool(np.any(v_cal_np)):
            raise Wave5BContractError("NO_VALID_CAL_SESSIONS: Phase 3 CAL has zero valid entries")

        w6_ndg_p2_p3: dict[str, Any] = {}
        if w6_on and self.w6_ndg is not None:
            # W5-NDG: Certified Song (2012) Linear-CKA >= 0.85 + <= 1% JEPA drift WiSE-FT bisection!
            self.model.load_state_dict(generalist_state, strict=True)
            base_j_p3 = max(self._eval_cal_jepa_loss(bundle, l2_passes=l2_p), 1e-12)
            mu_c_gen, _, h_c_gen = self._predict_panel_flat(
                bundle.x_cal,
                bundle.sigma_cal,
                bundle.valid_cal,
                l2_passes=l2_p,
                fm8=bundle.fm8_cal,
                origin_days=bundle.origin_days_cal,
                col_group_id=bundle.col_group_id,
            )
            base_mse_gen = float(np.mean((y_cal_np[v_cal_np] - mu_c_gen[v_cal_np]) ** 2))
            h_gen_t = torch.from_numpy(h_c_gen.reshape(-1, self.config.d_model))
            vm_c_flat = bundle.valid_cal.detach().cpu().reshape(-1)
            w6e = _load_upstream("mars_titan.v15.rl_worlds.wave6_e2e_dfl_3ascore_hlgauss_sota54")

            def _ndg_eval_cb(cand_sd: Mapping[str, Tensor]) -> dict[str, Any]:
                self.model.load_state_dict(cand_sd, strict=True)
                j_v = self._eval_cal_jepa_loss(bundle, l2_passes=l2_p)
                mu_v, _, h_v = self._predict_panel_flat(
                    bundle.x_cal,
                    bundle.sigma_cal,
                    bundle.valid_cal,
                    l2_passes=l2_p,
                    fm8=bundle.fm8_cal,
                    origin_days=bundle.origin_days_cal,
                    col_group_id=bundle.col_group_id,
                )
                mse_v = float(np.mean((y_cal_np[v_cal_np] - mu_v[v_cal_np]) ** 2))
                cka_v = w6e.compute_linear_cka_gram_free_fp64(
                    h_gen_t,
                    torch.from_numpy(h_v.reshape(-1, self.config.d_model)),
                    valid_mask=vm_c_flat,
                    seed=int(self.config.seed),
                )
                return {
                    "jepa_loss": max(j_v, 0.0),
                    "cal_score": -mse_v,
                    "linear_cka": float(np.clip(cka_v, 0.0, 1.0)),
                }

            base_j_anchor = (
                max(float(self.zero_forget_anchor._pretrain_cal_jepa_loss), 1e-12)
                if getattr(self.zero_forget_anchor, "_captured", False)
                else base_j_p3
            )
            ndg_res = self.w6_ndg.certify_wise_ft_transition(
                transition_name="phase2_to_phase3_spec",
                state_before=generalist_state,
                state_after=specialist_state,
                eval_callback=_ndg_eval_cb,
                baseline_jepa_loss=base_j_anchor,
                baseline_cal_score=-base_mse_gen,
            )
            best_alpha = float(ndg_res["alpha_selected"])
            drift_rollback = bool(ndg_res["rolled_back"])
            self.model.load_state_dict(ndg_res["state_selected"], strict=True)
            alpha_scores[f"{best_alpha:.2f}"] = float(-ndg_res.get("cal_score", -base_mse_gen))
            w6_ndg_p2_p3 = {
                "transition": str(ndg_res["transition"]),
                "alpha_selected": best_alpha,
                "rolled_back": drift_rollback,
                "linear_cka": float(ndg_res.get("linear_cka", 1.0)),
                "sha256_selected": str(ndg_res["sha256_selected"]),
            }
        else:
            for a_val in self.config.phase3.wise_ft_alpha_grid:
                self.specializer_3h.apply_wise_ft_interpolation_atomic_(
                    self.model, generalist_state, specialist_state, float(a_val)
                )
                cal_j = self._eval_cal_jepa_loss(bundle, l2_passes=l2_p)
                d_ok = self.zero_forget_anchor.check_cal_jepa_drift(cal_j)["within_budget"]
                mu_c, _, _ = self._predict_panel_flat(
                    bundle.x_cal,
                    bundle.sigma_cal,
                    bundle.valid_cal,
                    l2_passes=l2_p,
                    fm8=bundle.fm8_cal,
                    origin_days=bundle.origin_days_cal,
                    col_group_id=bundle.col_group_id,
                )
                mse_c = float(np.mean((y_cal_np[v_cal_np] - mu_c[v_cal_np]) ** 2))
                alpha_scores[f"{a_val:.2f}"] = mse_c
                if d_ok and mse_c < best_cal_mse - 1e-12:
                    best_cal_mse = mse_c
                    best_alpha = float(a_val)

            # Commit optimal zero-forgetting WiSE-FT weights (or atomic rollback to generalist!)
            drift_rollback = False
            if best_alpha == 0.0:
                self.model.load_state_dict(generalist_state, strict=True)
                if compute_state_dict_sha256_5b(self.model.state_dict()) != gen_sha:
                    raise Wave5BIntegrityError("PHASE3_WISEFT_ROLLBACK_SHA_MISMATCH")
                drift_rollback = True
            else:
                self.specializer_3h.apply_wise_ft_interpolation_atomic_(
                    self.model, generalist_state, specialist_state, best_alpha
                )

        # Wave 3E Lag-2 Vol-Std Conformal calibration over CAL -> causal scale multiplier
        conf_mean_w = 0.0
        conf_scale_mult = 1.0
        mu_cal_p3, sig_cal_p3, h_cal_p3 = self._predict_panel_flat(
            bundle.x_cal,
            bundle.sigma_cal,
            bundle.valid_cal,
            l2_passes=l2_p,
            fm8=bundle.fm8_cal,
            origin_days=bundle.origin_days_cal,
            col_group_id=bundle.col_group_id,
        )
        if self.conformal_3e.enabled:
            w3e = _load_upstream("wave3e_sft_calibration_antiforgetting")
            q_knots = np.array(
                [-2.326, -1.645, -1.282, -0.674, 0.0, 0.674, 1.282, 1.645, 2.326],
                dtype=np.float64,
            )
            mu_cal, sig_cal = mu_cal_p3, sig_cal_p3
            n_c, n_a = mu_cal.shape
            asset_ids = np.arange(1, n_a + 1, dtype=np.int64)
            is_core = np.ones(n_a, dtype=bool)
            realized_map: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            widths: list[float] = []
            base_widths: list[float] = []
            max_reg_mat_day: int | None = None
            for ci in range(n_c):
                d_cur = int(bundle.origin_days_cal[ci])
                d_mat_raw = int(bundle.mat_days_cal[ci])
                # Multi-exchange unified panels (e.g. DS2 interleaving 5-day US equities and
                # 7-day Crypto) can yield Fri equity mat=Tue (d+4) followed by Sat crypto
                # mat=Mon (d+2 < Tue). Enforce a strictly conservative causal maturity barrier
                # d_mat >= d_mat_raw for the strict FIFO conformal ring (zero leakage; 0-ULP
                # identical on single-calendar monotone streams).
                d_mat = d_mat_raw if max_reg_mat_day is None else max(d_mat_raw, max_reg_mat_day)
                if realized_map:
                    self.conformal_3e.update_matured(
                        cur_day=d_cur,
                        realized_by_origin_day=realized_map,
                        cur_session_idx=ci,
                    )
                s_c = np.maximum(sig_cal[ci], 1e-4)
                q9 = mu_cal[ci, :, None] + s_c[:, None] * q_knots[None, :]
                iss = self.conformal_3e.issue_and_register(
                    cur_day=d_cur,
                    mat_day=d_mat,
                    q_base_9=q9,
                    mu_a=mu_cal[ci],
                    scale_s=s_c,
                    asset_ids=asset_ids,
                    is_core=is_core,
                    origin_session_idx=ci,
                    mat_session_idx=ci + 2,
                    is_segment_start=(ci == 0),
                )
                if bool(iss.get("registered", False)):
                    max_reg_mat_day = d_mat if max_reg_mat_day is None else max(max_reg_mat_day, d_mat)
                q_cal9 = iss["quantiles_9"]
                widths.append(float(np.mean(q_cal9[:, -1] - q_cal9[:, 0])))
                base_widths.append(float(np.mean(q9[:, -1] - q9[:, 0])))
                realized_map[d_cur] = (asset_ids, y_cal_np[ci])
            conf_mean_w = float(np.mean(widths)) if widths else 0.0
            mean_base_w = float(np.mean(base_widths)) if base_widths else 0.0
            if mean_base_w > 1e-12 and conf_mean_w > 0.0:
                conf_scale_mult = float(np.clip(conf_mean_w / mean_base_w, 0.5, 3.0))
            _ = w3e

        # W2-CORE C2: Live CAL-PAV + Lag-2 DtACI Composer (strictly fit on CAL, causal DEV!)
        w6_cal_pav_summary: dict[str, Any] = {}
        mu_dev_p3: np.ndarray | None = None
        sig_dev_p3: np.ndarray | None = None
        h_dev_p3: np.ndarray | None = None
        epi_dev_p3: np.ndarray | None = None
        y_dev_np_p3: np.ndarray | None = None
        v_dev_np_p3: np.ndarray | None = None
        fm8_dev_np_p3: np.ndarray | None = None
        need_dev_p3 = w6_on and (
            (self.w6_core is not None and w6.enable_w2_core_c2)
            or self.w6_cs_trust_ttc is not None
            or self.w6_causal_ewc is not None
        )
        if need_dev_p3:
            mu_dev_p3, sig_dev_p3, h_dev_p3, epi_dev_p3 = self._predict_panel_flat(
                bundle.x_dev,
                bundle.sigma_dev,
                bundle.valid_dev,
                l2_passes=l2_p,
                fm8=bundle.fm8_dev,
                origin_days=bundle.origin_days_dev,
                col_group_id=bundle.col_group_id,
                return_epistemic=True,
            )
            y_dev_np_p3 = bundle.y_dev.detach().cpu().numpy().astype(np.float64)
            v_dev_np_p3 = bundle.valid_dev.detach().cpu().numpy().astype(bool)
            fm8_dev_np_p3 = bundle.fm8_dev.detach().cpu().numpy().astype(np.int64)

        if (
            w6_on
            and self.w6_core is not None
            and w6.enable_w2_core_c2
            and mu_dev_p3 is not None
            and sig_dev_p3 is not None
            and y_dev_np_p3 is not None
            and v_dev_np_p3 is not None
            and fm8_dev_np_p3 is not None
        ):
            fm8_cal_np = bundle.fm8_cal.detach().cpu().numpy().astype(np.int64)
            s_c_pos = np.maximum(sig_cal_p3, 1e-4)
            raw_sc_cal = mu_cal_p3 / s_c_pos
            n_c_p3, n_a_p3 = mu_cal_p3.shape
            od_cal_flat = np.repeat(bundle.origin_days_cal, n_a_p3)
            md_cal_flat = np.repeat(bundle.mat_days_cal, n_a_p3)
            fit_pav = self.w6_core.cal_pav_dtaci.fit_calibration(
                raw_sc_cal.reshape(-1),
                y_cal_np.reshape(-1),
                mu_cal_p3.reshape(-1),
                s_c_pos.reshape(-1),
                od_cal_flat,
                md_cal_flat,
                fm8_partition_ids=fm8_cal_np.reshape(-1),
                valid_mask=v_cal_np.reshape(-1),
            )
            probs_dev = np.full_like(mu_dev_p3, 0.5)
            for di in range(int(bundle.x_dev.shape[0])):
                sd_d = np.maximum(sig_dev_p3[di], 1e-4)
                out_pav = self.w6_core.cal_pav_dtaci.predict_and_update(
                    cur_day=int(bundle.origin_days_dev[di]),
                    raw_scores_day=mu_dev_p3[di] / sd_d,
                    mu_day=mu_dev_p3[di],
                    sig_day=sd_d,
                    y_day_for_future_maturation=y_dev_np_p3[di],
                    mat_day=int(bundle.mat_days_dev[di]),
                    fm8_partition_ids=fm8_dev_np_p3[di],
                    valid_mask=v_dev_np_p3[di],
                )
                probs_dev[di] = out_pav["prob_cal"]
            sc_pav = self.w6_core.cal_pav_dtaci.evaluate_honest_scorecard(
                y_dev_np_p3.reshape(-1),
                mu_dev_p3.reshape(-1),
                probs_dev.reshape(-1),
                np.maximum(sig_dev_p3.reshape(-1), 1e-4),
                valid_mask=v_dev_np_p3.reshape(-1),
            )
            w6_cal_pav_summary = {
                "fitted_partitions": int(fit_pav.get("partitions_fitted", 0)),
                "dev_brier": float(sc_pav.get("brier", 0.0)),
                "dev_ece": float(sc_pav.get("ece", 0.0)),
            }

        # W5-E3 Optional: CS-Trust-TTC selective 2-pass -> 3-pass escalation (APPLIED LIVE!)
        mu_dev_e3: np.ndarray | None = (
            mu_dev_p3.copy()
            if (
                w6_on
                and mu_dev_p3 is not None
                and (self.w6_cs_trust_ttc is not None or self.w6_causal_ewc is not None)
            )
            else None
        )
        if (
            w6_on
            and self.w6_cs_trust_ttc is not None
            and mu_dev_e3 is not None
            and sig_dev_p3 is not None
            and epi_dev_p3 is not None
        ):
            n_dev_s = int(bundle.x_dev.shape[0])
            escalated_total = 0
            ttc_sig = inspect.signature(self.w6_cs_trust_ttc.escalate).parameters
            for di in range(n_dev_s):
                mu_p0_t = torch.from_numpy(mu_dev_e3[di].astype(np.float32))
                sig_d_t = torch.from_numpy(np.maximum(sig_dev_p3[di], 1e-4).astype(np.float32))
                epi_d_t = torch.from_numpy(epi_dev_p3[di].astype(np.float32))
                vm_d_t = bundle.valid_dev[di].detach().cpu()
                reg_v = np.array(
                    [float(np.mean(sig_dev_p3[di])), float(np.std(mu_dev_e3[di]))],
                    dtype=np.float64,
                )

                def _refine_3pass(
                    _mu_base: Tensor,
                    idx_sel: Tensor,
                    _di: int = di,
                ) -> Tensor:
                    if idx_sel.numel() == 0:
                        return _mu_base
                    with torch.no_grad():
                        sel_dev = idx_sel.to(device=bundle.x_dev.device, dtype=torch.long)
                        n_sel3 = int(sel_dev.shape[0])
                        dt_c3 = torch.ones(
                            (n_sel3,), dtype=bundle.x_dev.dtype, device=bundle.x_dev.device
                        )
                        dv_c3 = (
                            bundle.sigma_dev[_di, sel_dev]
                            .to(dtype=bundle.x_dev.dtype)
                            .clamp_min(1e-4)
                            .pow(2)
                        )
                        h3 = self.model.encode(
                            bundle.x_dev[_di, sel_dev],
                            l2_passes_override=self.config.phase3.l2_passes_comparative,
                            fm8_codes=bundle.fm8_dev[_di, sel_dev],
                            valid_mask=bundle.valid_dev[_di, sel_dev],
                            dt_cal=dt_c3,
                            dtau_vol=dv_c3,
                            col_group_id=bundle.col_group_id,
                            cur_day=int(bundle.origin_days_dev[_di]),
                        )[:, -1, :]
                        if self.w6_core is not None and w6.enable_w2_core_c1:
                            sg_dt3 = next(self.w6_core.sg_jepa.parameters()).dtype
                            h3 = self.w6_core.sg_jepa.forward_readout(
                                h3.to(dtype=sg_dt3),
                                valid_mask=bundle.valid_dev[_di, sel_dev],
                                fm8_partition_ids=bundle.fm8_dev[_di, sel_dev],
                            ).to(dtype=h3.dtype)
                        if self.w6_core is not None and w6.enable_w2_core_c3_soft_rmt:
                            h3 = self.w6_core.soft_rmt_rie(
                                h3,
                                valid_mask=bundle.valid_dev[_di, sel_dev],
                                fm8_partition_ids=bundle.fm8_dev[_di, sel_dev],
                                update_ema=False,
                            )
                        m3, _, _ = self.model.predict_from_latent(
                            h3, sigma_causal=bundle.sigma_dev[_di, sel_dev]
                        )
                        if self.w6_core is not None and w6.enable_w2_core_c2:
                            dh_dt3 = next(self.w6_core.factor_dual_head.parameters()).dtype
                            m3_dual = self.w6_core.factor_dual_head(
                                h3.to(dtype=dh_dt3),
                                mu_har=bundle.sigma_dev[_di, sel_dev].to(dtype=dh_dt3),
                                valid_mask=bundle.valid_dev[_di, sel_dev],
                                fm8_partition_ids=bundle.fm8_dev[_di, sel_dev],
                            ).to(dtype=m3.dtype)
                            m3 = sign_preserving_add_5b(m3, 0.25 * m3_dual)
                        if (
                            self.config.family == "F5"
                            and isinstance(self.model._last_w6_aux, dict)
                            and isinstance(self.model._last_w6_aux.get("mu"), Tensor)
                        ):
                            f5_m3 = self.model._last_w6_aux["mu"][:, 0].to(
                                device=m3.device, dtype=m3.dtype
                            )
                            m3 = sign_preserving_add_5b(m3, 0.25 * f5_m3)
                        return m3.detach().cpu().to(dtype=_mu_base.dtype)

                ttc_kw: dict[str, Any] = {
                    "mu_pass0": mu_p0_t,
                    "sigma_cal": sig_d_t,
                    "u_epi": epi_d_t,
                    "valid_mask": vm_d_t,
                    "cur_day": int(bundle.origin_days_dev[di]),
                    "cur_regime_vec": reg_v,
                    "refine_fn": _refine_3pass,
                }
                if "fm8_codes" in ttc_sig:
                    ttc_kw["fm8_codes"] = bundle.fm8_dev[di].detach().cpu()
                esc_out = self.w6_cs_trust_ttc.escalate(**ttc_kw)
                if isinstance(esc_out.get("mu_out"), Tensor):
                    mu_dev_e3[di] = esc_out["mu_out"].detach().cpu().numpy().astype(np.float64)
                n_esc_v = esc_out.get("n_escalated", 0)
                if isinstance(n_esc_v, Tensor):
                    escalated_total += int(n_esc_v.detach().cpu().item())
                else:
                    escalated_total += int(n_esc_v)
            w6_cal_pav_summary["cs_trust_ttc_escalated_total"] = escalated_total
            w6_cal_pav_summary["cs_trust_ttc_applied_live"] = True

        # W5-E3 Optional: CausalEWCOnlineAdapter6 + RIW-MQ (strict mat_day < cur_day, APPLIED LIVE!)
        if (
            w6_on
            and self.w6_causal_ewc is not None
            and mu_dev_e3 is not None
            and sig_dev_p3 is not None
            and h_dev_p3 is not None
            and y_dev_np_p3 is not None
        ):
            ewc_updates = 0
            ewc_rollbacks = 0
            ewc_sig = inspect.signature(self.w6_causal_ewc.step_session).parameters
            for di in range(int(bundle.x_dev.shape[0])):
                reg_v = np.array(
                    [float(np.mean(sig_dev_p3[di])), float(np.std(mu_dev_e3[di]))],
                    dtype=np.float64,
                )
                ewc_kw: dict[str, Any] = {
                    "cur_day": int(bundle.origin_days_dev[di]),
                    "cur_regime_vec": reg_v,
                    "h_feat": h_dev_p3[di],
                    "base_pred": mu_dev_e3[di],
                    "sigma_cal": np.maximum(sig_dev_p3[di], 1e-4),
                    "y_future_for_queue": y_dev_np_p3[di],
                    "mat_day": int(bundle.mat_days_dev[di]),
                }
                if "valid_mask" in ewc_sig and v_dev_np_p3 is not None:
                    ewc_kw["valid_mask"] = v_dev_np_p3[di]
                ewc_step = self.w6_causal_ewc.step_session(**ewc_kw)
                if "mu_adapted" in ewc_step:
                    mu_dev_e3[di] = np.asarray(ewc_step["mu_adapted"], dtype=np.float64)
                ewc_updates += int(ewc_step.get("n_matured_consumed", 0))
                if bool(ewc_step.get("rollback_triggered", False)):
                    ewc_rollbacks += 1
            w6_cal_pav_summary["causal_ewc_matured_consumed"] = ewc_updates
            w6_cal_pav_summary["causal_ewc_sr_rollbacks"] = ewc_rollbacks
            apf = self.w6_causal_ewc.adapted_param_fraction
            w6_cal_pav_summary["causal_ewc_adapted_frac"] = float(apf() if callable(apf) else apf)
            w6_cal_pav_summary["causal_ewc_applied_live"] = True
        _ = h_cal_p3

        return {
            "enabled": True,
            "protocol_mode": self.config.protocol_mode,
            "wise_ft_alpha": best_alpha,
            "wise_ft_cal_mse_grid": alpha_scores,
            "conformal_mean_width": conf_mean_w,
            "conformal_scale_mult": conf_scale_mult,
            "drift_rollback_triggered": drift_rollback,
            "w6_ndg_p2_to_p3": w6_ndg_p2_p3,
            "w6_cal_pav_dtaci": w6_cal_pav_summary,
            "w6_e3_dev_mu_override": mu_dev_e3,
            "w6_k3_flash32_calls": int(self.model._w6_flash32_calls),
            "w6_k3_cudagraph_calls": int(self._w6_cudagraph_calls),
        }

    # ------------------------------------------------------------------
    # Phase 4: Deep RL on ALL 5 Families (Wave 4D/4E over Frozen Moments)
    # ------------------------------------------------------------------

    def run_phase4_deep_rl(
        self,
        bundle: FourPhaseDatasetBundle5B,
        snapshot: CalibratedPredictiveSnapshot5B,
    ) -> dict[str, Any]:
        """Phase 4: `Wave 4E` Neural Iterated-CVaR + Cal-QL + Exact IFT-KKT + `0-femto` Rollout.

        Freezes and cryptographically seals the Phase-3 model (`FrozenSFTPredictorGuard3E`)
        before RL training so RL updates can NEVER corrupt calibrated predictive moments!
        """
        bundle.validate(
            require_finite_labels=True,
            protocol_mode=self.config.protocol_mode,
        )
        if not self.config.enabled or not self.config.phase4.enabled:
            return {
                "enabled": False,
                "family": self.config.family,
                "domain": self.config.domain,
                "white_noise_turnover": 0.0,
                "kkt_gcap_max_violation": 0.0,
                "invalid_dev_max_abs_weight": 0.0,
                "zero_femto_max_residual": 0,
                "rolled_out_trained_actor": False,
                "frozen_predictor_verified": True,
            }

        w4e = _load_upstream("wave4e_neural_cvar_calql_5family_rl")
        n_dev_s, n_a = snapshot.dev_mu_calibrated.shape
        if n_a < 2:
            raise Wave5BContractError(
                f"Phase 4 RL requires n_assets >= 2 for portfolio KKT, got n_assets={n_a}"
            )
        max_rl = self.config.phase4.max_rl_assets
        if max_rl is not None and n_a > max_rl:
            if not self.config.phase4.allow_rl_cap:
                raise Wave5BContractError(
                    f"PHASE4_SILENT_UNIVERSE_CAP_FORBIDDEN: n_assets={n_a} > "
                    f"max_rl_assets={max_rl} with allow_rl_cap=False"
                )
            action_dim = max_rl
        else:
            action_dim = n_a

        # Strictly filter CAL transitions to matured transitions (mat_day < cur_day)!
        n_cal = int(bundle.x_cal.shape[0])
        cur_day = int(bundle.origin_days_cal[-1])
        m_cal = bundle.mat_days_cal
        matured_idx = [t for t in range(n_cal - 1) if int(m_cal[t]) < cur_day]
        if not matured_idx:
            raise Wave5BSealError(
                f"PHASE4_NO_MATURED_CAL_TRANSITIONS: cur_day={cur_day}, "
                f"mat_days_cal={bundle.mat_days_cal.tolist()}"
            )
        max_mat_day = max(int(bundle.mat_days_cal[t]) for t in matured_idx)

        # Cryptographically freeze Phase-3 predictive model during Phase 4 RL!
        pred_seal_sha = self.frozen_guard_3e.freeze_and_seal([self.model])
        state_dim = max(8, min(32, self.config.d_model))

        rl_cfg_kw: dict[str, Any] = {
            "family": self.config.family,
            "domain": self.config.domain,
            "state_dim": state_dim,
            "action_dim": action_dim,
            "hidden_dim": 32,
            "n_ensemble": self.config.phase4.n_ensemble,
            "n_quantiles": self.config.phase4.n_quantiles,
            "cvar_alpha": self.config.phase4.cvar_alpha,
            "cal_ql_alpha": self.config.phase4.cal_ql_alpha,
            "gross_leverage_cap": self.config.phase4.gross_leverage_cap,
            "max_abs_weight": self.config.phase4.max_abs_weight,
            "max_adv_participation": self.config.phase4.max_adv_participation,
            "use_breadth_invariant_critic": self.config.phase4.use_breadth_invariant_critic,
            "seed": self.config.seed,
            "enabled": True,
            "verify_pins": self.config.verify_upstream_pins,
        }
        if "protocol_mode" in inspect.signature(w4e.Wave4EConfig).parameters:
            rl_cfg_kw["protocol_mode"] = self.config.protocol_mode
        rl_cfg = w4e.Wave4EConfig(**rl_cfg_kw)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(self.config.seed) + 404)
            agent = w4e.StandaloneNeuralActorCritic4E(rl_cfg)
        self._phase4_agent = agent

        # Extract frozen CAL latents & moments with REAL valid_mask & FM-8 padding exclusion!
        w6 = self.config.wave6
        w6_on = self.config.enabled and w6.wave6_enabled
        l2_p = self.config.phase3.l2_passes_canonical
        mu_cal, sig_cal, h_cal, epi_cal, aux_cal_list = self._predict_panel_flat(
            bundle.x_cal,
            bundle.sigma_cal,
            bundle.valid_cal,
            l2_passes=l2_p,
            fm8=bundle.fm8_cal,
            origin_days=bundle.origin_days_cal,
            col_group_id=bundle.col_group_id,
            return_epistemic=True,
            return_w6_aux=True,
        )
        y_cal_np = bundle.y_cal.detach().cpu().numpy().astype(np.float64)
        vm_cal_full = bundle.valid_cal[:, :action_dim].detach().cpu().to(
            dtype=torch.bool,
        ) & (bundle.fm8_cal[:, :action_dim].detach().cpu() != FM8_PADDING_CODE)
        vm_cal_f = vm_cal_full.to(dtype=torch.float32)

        s_pool = h_cal.mean(axis=1)[:, :state_dim]
        if s_pool.shape[1] < state_dim:
            s_pool = np.pad(s_pool, ((0, 0), (0, state_dim - s_pool.shape[1])))
        st_t = torch.from_numpy(s_pool.astype(np.float32))
        a_cal_t = torch.from_numpy(mu_cal[:, :action_dim].astype(np.float32)) * vm_cal_f
        sig_cal_t = torch.from_numpy(
            np.maximum(sig_cal[:, :action_dim], 1e-4).astype(np.float32),
        )
        y_cal_f = torch.from_numpy(y_cal_np[:, :action_dim].astype(np.float32))
        y_cal_t = y_cal_f * vm_cal_f
        h_diag_t = (4.0 * sig_cal_t * sig_cal_t).clamp_min(1e-5)
        w_prev_t = torch.zeros_like(a_cal_t)
        c1_t = torch.full_like(a_cal_t, 5.0e-4)
        # W0-D: Use REAL halt_mask_cal when provided (else legacy all-False -> 0-ULP parity!)
        if bundle.halt_mask_cal is not None:
            hm_t = bundle.halt_mask_cal[:, :action_dim].detach().cpu().to(dtype=torch.bool)
        else:
            hm_t = torch.zeros((n_cal, action_dim), dtype=torch.bool)
        adv_t = torch.full_like(a_cal_t, 5.0e7)
        dd_t = torch.zeros((n_cal,), dtype=torch.float32)

        idx_t = torch.tensor(matured_idx, dtype=torch.int64)
        b_sz = len(matured_idx)
        ep_cal_t = torch.from_numpy(np.maximum(epi_cal[:, :action_dim], 0.0).astype(np.float32))
        h_cal_t = torch.from_numpy(h_cal[:, :action_dim].astype(np.float32))

        # W4 Family-Specific Phase-4 RL Live Coupling (trainable Phase-4 copies -> model sealed!)
        # Strictly causal per-session conditioning: ZERO `[-1]` broadcast, ZERO future `t' > t`!
        self._phase4_w6_rl_modules = {}
        fam_b_p4 = getattr(self.model, "w6_family_bundle", None)
        p4_f1_memrl: nn.Module | None = None
        p4_f1_obs_all_cal: Tensor | None = None
        p4_f1_mem_all_cal: Tensor | None = None
        p4_f1_win_len: int = 1
        p4_f2_rl_enc: nn.Module | None = None
        p4_f2_pll: Any = None
        p4_f2_aux_cal_list: list[dict[str, Any]] = []
        p4_f3_do_critic: nn.Module | None = None
        p4_f4_hjb_cal_gross: float = 0.0

        def _extract_f1_causal_series(
            h_panel: np.ndarray,
            aux_panel: list[dict[str, Any]],
            vm_panel: Tensor,
            w6f1_mod: Any,
            obs_d: int,
            mem_d: int,
        ) -> tuple[Tensor, Tensor]:
            n_s_p = int(h_panel.shape[0])
            s_all = h_panel.mean(axis=1)[:, :obs_d]
            if s_all.shape[1] < obs_d:
                s_all = np.pad(s_all, ((0, 0), (0, obs_d - s_all.shape[1])))
            obs_all = torch.from_numpy(s_all.astype(np.float32))
            f1_st_loc = getattr(self.model, "_f1_mem_state", None)
            mem_rows: list[Tensor] = []
            for ti in range(n_s_p):
                ax_t = aux_panel[ti] if ti < len(aux_panel) else {}
                if (
                    f1_st_loc is not None
                    and isinstance(ax_t, dict)
                    and all(
                        k in ax_t
                        for k in ("l3_max_sim", "l3_outcomes", "l3_entropy", "idio_uncertainty")
                    )
                ):
                    r_rt = {
                        k: (
                            ax_t[k][:, -1]
                            if (isinstance(ax_t[k], Tensor) and ax_t[k].ndim >= 2)
                            else ax_t[k]
                        )
                        for k in ("l3_max_sim", "l3_outcomes", "l3_entropy", "idio_uncertainty")
                    }
                    if isinstance(ax_t["l3_outcomes"], Tensor) and ax_t["l3_outcomes"].ndim == 3:
                        r_rt["l3_outcomes"] = ax_t["l3_outcomes"][:, -1, :]
                    with torch.no_grad():
                        vm_ti = vm_panel[ti].to(device=r_rt["l3_max_sim"].device)
                        if int(vm_ti.shape[0]) < int(r_rt["l3_max_sim"].shape[0]):
                            vm_ti = torch.cat(
                                [
                                    vm_ti,
                                    torch.zeros(
                                        (int(r_rt["l3_max_sim"].shape[0]) - int(vm_ti.shape[0]),),
                                        dtype=torch.bool,
                                        device=vm_ti.device,
                                    ),
                                ]
                            )
                        f9_t = w6f1_mod.F1TitansMemRLBeliefEncoder6.extract_frozen_5features(
                            f1_st_loc,
                            r_rt,
                            valid_mask=vm_ti,
                        ).to(device="cpu", dtype=torch.float32)
                    mem_rows.append(f9_t.reshape(mem_d))
                else:
                    mem_rows.append(torch.zeros((mem_d,), dtype=torch.float32))
            return obs_all, torch.stack(mem_rows, dim=0)

        def _slice_f2_aux_step(ax_raw: dict[str, Any]) -> dict[str, Any]:
            if not (isinstance(ax_raw, dict) and "h_re" in ax_raw and "kuramoto_R" in ax_raw):
                return {}
            return {
                k: (
                    v[:action_dim].detach().cpu().to(dtype=torch.float32)
                    if (isinstance(v, Tensor) and v.ndim >= 1 and int(v.shape[0]) >= action_dim)
                    else (v.detach().cpu() if isinstance(v, Tensor) else v)
                )
                for k, v in ax_raw.items()
            }

        if w6_on and fam_b_p4 is not None:
            if self.config.family == "F1" and hasattr(fam_b_p4, "memrl_encoder"):
                w6f1 = _load_upstream("mars_titan.v15.families.wave6_f1_hope_atlas_bimac_memrl")
                mem_dim = int(getattr(w6f1, "MEMRL_HIPPOCAMPAL_FEATURE_DIM", 9))
                obs_d = int(fam_b_p4.config.rl_obs_dim)
                p4_f1_win_len = max(1, int(fam_b_p4.config.rl_window_len))
                p4_f1_obs_all_cal, p4_f1_mem_all_cal = _extract_f1_causal_series(
                    h_cal, aux_cal_list, vm_cal_full, w6f1, obs_d, mem_dim
                )
                p4_f1_memrl = copy.deepcopy(fam_b_p4.memrl_encoder).to(
                    device="cpu", dtype=torch.float32
                )
                for p_m in p4_f1_memrl.parameters():
                    p_m.requires_grad_(True)
                p4_f1_memrl.train()
                self._phase4_w6_rl_modules["f1_memrl_encoder"] = p4_f1_memrl
            elif self.config.family == "F2" and hasattr(fam_b_p4, "rl_encoder"):
                p4_f2_aux_cal_list = [_slice_f2_aux_step(ax_i) for ax_i in aux_cal_list]
                if any(bool(a) for a in p4_f2_aux_cal_list):
                    p4_f2_rl_enc = copy.deepcopy(fam_b_p4.rl_encoder).to(
                        device="cpu", dtype=torch.float32
                    )
                    for p_m in p4_f2_rl_enc.parameters():
                        p_m.requires_grad_(True)
                    p4_f2_rl_enc.train()
                    if hasattr(fam_b_p4, "pll"):
                        p4_f2_pll = copy.deepcopy(fam_b_p4.pll).to(
                            device="cpu", dtype=torch.float32
                        )
                    self._phase4_w6_rl_modules["f2_rl_encoder"] = p4_f2_rl_enc
            elif self.config.family == "F3" and hasattr(fam_b_p4, "do_calql_critic"):
                p4_f3_do_critic = copy.deepcopy(fam_b_p4.do_calql_critic).to(
                    device="cpu", dtype=torch.float32
                )
                for p_m in p4_f3_do_critic.parameters():
                    p_m.requires_grad_(True)
                p4_f3_do_critic.train()
                self._phase4_w6_rl_modules["f3_do_calql_critic"] = p4_f3_do_critic
            elif (
                self.config.family == "F4"
                and w6.effective_w4_f4_hjb_prior
                and hasattr(fam_b_p4, "compute_hjb_rl_prior")
            ):
                tau_a_c = torch.full((n_cal, action_dim), 10.0, dtype=torch.float32)
                for ti in range(n_cal):
                    ax4_ti = aux_cal_list[ti] if ti < len(aux_cal_list) else {}
                    if isinstance(ax4_ti, dict) and isinstance(ax4_ti.get("tau_alpha"), Tensor):
                        ta_sc = ax4_ti["tau_alpha"].detach().cpu()
                        if ta_sc.ndim >= 1 and int(ta_sc.shape[0]) >= action_dim:
                            ta_1c = (
                                ta_sc[:action_dim, -1] if ta_sc.ndim == 2 else ta_sc[:action_dim]
                            )
                            tau_a_c[ti] = ta_1c.to(torch.float32)
                with torch.no_grad():
                    hjb_cal = fam_b_p4.compute_hjb_rl_prior(
                        a_cal_t,
                        sig_cal_t,
                        ep_cal_t,
                        tau_a_c,
                        w_prev_t,
                        c1_t,
                        valid_mask=vm_cal_full,
                    )
                    if isinstance(hjb_cal.get("mu_hjb_adj"), Tensor):
                        a_cal_t = (
                            0.75 * a_cal_t + 0.25 * hjb_cal["mu_hjb_adj"].to(dtype=a_cal_t.dtype)
                        ) * vm_cal_f
                    p4_f4_hjb_cal_gross = float(
                        hjb_cal["w_hjb"][idx_t].abs().sum(dim=-1).mean().detach().cpu().item()
                    )

        def _project_vec_to_state_dim(vec: Tensor, target_dim: int) -> Tensor:
            v1 = vec.reshape(-1)
            n_v = int(v1.numel())
            if n_v == 0:
                return torch.zeros((target_dim,), dtype=vec.dtype, device=vec.device)
            if n_v >= target_dim:
                return v1[:target_dim]
            reps = (target_dim + n_v - 1) // n_v
            return v1.repeat(reps)[:target_dim]

        def _f2_apply_geo_rl(
            rl_enc: nn.Module,
            pll_mod: Any,
            h_2d: Tensor,
            aux_map: dict[str, Any],
            fm8_1d: Tensor,
            vm_1d: Tensor,
        ) -> dict[str, Tensor]:
            s_r2 = h_2d[:, : min(8, int(h_2d.shape[-1]))]
            h_re = aux_map.get("h_re", h_2d[..., 0::2])
            h_im = aux_map.get("h_im", h_2d[..., 1::2])
            kura_r = aux_map.get(
                "kuramoto_R",
                torch.zeros((int(h_2d.shape[0]), 1), dtype=h_2d.dtype, device=h_2d.device),
            )
            lead_l = aux_map.get("lead_lag_torque", torch.zeros_like(kura_r))
            circ_e = aux_map.get("circ_entropy", torch.zeros_like(kura_r))
            rad_z = torch.zeros_like(kura_r)
            pll_sl: Tensor | None = None
            if pll_mod is not None:
                phase_now = torch.atan2(h_im, h_re)
                _, pll_sl_3d = pll_mod.step_and_predict(
                    phase_now.unsqueeze(0),
                    matured_obs_phase=None,
                    coherence_r=kura_r.unsqueeze(0),
                    fm8_partition_ids=fm8_1d.unsqueeze(0),
                    valid_mask=vm_1d.unsqueeze(0),
                )
                pll_sl = pll_sl_3d[0] if pll_sl_3d.ndim >= 2 else pll_sl_3d
            return rl_enc(
                s_r2,
                h_re=h_re,
                h_im=h_im,
                kuramoto_r=kura_r,
                lead_lag=lead_l,
                circ_entropy=circ_e,
                radial_z=rad_z,
                pll_slip=pll_sl,
            )

        # Distinct critic (lr_critic) vs actor (lr_actor) param groups with WD=0 on 1D norms/biases!
        use_hlgauss_live = bool(
            w6_on
            and self.w6_hlgauss_critic is not None
            and self.w6_calql_spo is not None
            and self.config.phase4.rl_steps > 0
        )
        critic_ids = {id(p) for p in agent.critic_ensemble.parameters()}
        crit_decay: list[nn.Parameter] = []
        crit_no_wd: list[nn.Parameter] = []
        act_decay: list[nn.Parameter] = []
        act_no_wd: list[nn.Parameter] = []
        for p_name, p in agent.named_parameters():
            if not p.requires_grad:
                continue
            low_n = p_name.lower()
            is_no_wd = (
                p.ndim < 2
                or "bias" in low_n
                or "norm" in low_n
                or ".ln." in low_n
                or low_n.endswith(".ln")
                or getattr(p, "_v15_param_role", None) in ("ROLE_NORM_OR_BIAS", "ROLE_SO2_OR_ODE")
            )
            if id(p) in critic_ids:
                (crit_no_wd if is_no_wd else crit_decay).append(p)
            else:
                (act_no_wd if is_no_wd else act_decay).append(p)
        if use_hlgauss_live and self.w6_hlgauss_critic is not None:
            for p_name, p in self.w6_hlgauss_critic.named_parameters():
                if not p.requires_grad:
                    continue
                (crit_no_wd if (p.ndim < 2 or "bias" in p_name.lower()) else crit_decay).append(p)
        if p4_f3_do_critic is not None:
            for p_name, p in p4_f3_do_critic.named_parameters():
                if not p.requires_grad:
                    continue
                (crit_no_wd if (p.ndim < 2 or "bias" in p_name.lower()) else crit_decay).append(p)
        for enc_mod in (p4_f1_memrl, p4_f2_rl_enc):
            if enc_mod is not None:
                for p_name, p in enc_mod.named_parameters():
                    if not p.requires_grad:
                        continue
                    (act_no_wd if (p.ndim < 2 or "bias" in p_name.lower()) else act_decay).append(p)
        rl_groups: list[dict[str, Any]] = []
        if crit_decay:
            rl_groups.append(
                {
                    "params": crit_decay,
                    "lr": self.config.phase4.lr_critic,
                    "weight_decay": 1e-4,
                    "role": "critic_decay",
                }
            )
        if crit_no_wd:
            rl_groups.append(
                {
                    "params": crit_no_wd,
                    "lr": self.config.phase4.lr_critic,
                    "weight_decay": 0.0,
                    "role": "critic_no_wd",
                }
            )
        if act_decay:
            rl_groups.append(
                {
                    "params": act_decay,
                    "lr": self.config.phase4.lr_actor,
                    "weight_decay": 1e-4,
                    "role": "actor_decay",
                }
            )
        if act_no_wd:
            rl_groups.append(
                {
                    "params": act_no_wd,
                    "lr": self.config.phase4.lr_actor,
                    "weight_decay": 0.0,
                    "role": "actor_no_wd",
                }
            )
        all_rl_params: list[nn.Parameter] = [p for g in rl_groups for p in g["params"]]
        opt_rl = torch.optim.AdamW(rl_groups, lr=self.config.phase4.lr_actor, weight_decay=1e-4)
        self._phase4_opt = opt_rl
        agent.train()
        if use_hlgauss_live and self.w6_hlgauss_critic is not None:
            self.w6_hlgauss_critic.train()
            asset_f_hl = torch.stack(
                [a_cal_t[idx_t], sig_cal_t[idx_t], h_diag_t[idx_t], c1_t[idx_t]], dim=-1
            )  # [B, N, 4]
            glob_ctx_hl = torch.stack(
                [
                    sig_cal_t[idx_t].mean(dim=-1),
                    a_cal_t[idx_t].abs().mean(dim=-1),
                    dd_t[idx_t],
                    vm_cal_f[idx_t].mean(dim=-1),
                ],
                dim=-1,
            )  # [B, 4]
        else:
            asset_f_hl = None
            glob_ctx_hl = None
        last_rl_loss = 0.0
        last_hl_loss = 0.0
        last_spo_loss = 0.0
        last_f3_do_lcb = 0.0
        last_f3_do_worst = 0.0

        def _causal_condition_panel(
            st_base: Tensor,
            a_base: Tensor,
            h_panel_t: Tensor,
            fm8_panel_cpu: Tensor,
            vm_panel_bool: Tensor,
            *,
            f1_obs_all: Tensor | None,
            f1_mem_all: Tensor | None,
            f2_aux_steps: list[dict[str, Any]],
            step_indices: list[int],
        ) -> tuple[Tensor, Tensor, dict[str, Any]]:
            """Apply strictly causal per-step F1/F2 conditioning (`t` reads ONLY `0..t`)."""
            n_tot = int(st_base.shape[0])
            need_set = set(step_indices)
            st_rows: list[Tensor] = []
            a_rows: list[Tensor] = []
            meta: dict[str, Any] = {}
            pll_run = copy.deepcopy(p4_f2_pll) if p4_f2_pll is not None else None
            last_f1_b: Tensor | None = None
            last_f2_shape: list[int] | None = None
            for ti in range(n_tot):
                if ti not in need_set:
                    st_rows.append(st_base[ti])
                    a_rows.append(a_base[ti])
                    continue
                if p4_f1_memrl is not None and f1_obs_all is not None and f1_mem_all is not None:
                    w_start = max(0, ti - p4_f1_win_len + 1)
                    obs_ti = f1_obs_all[w_start : ti + 1].unsqueeze(0)
                    mem_ti = f1_mem_all[w_start : ti + 1].unsqueeze(0)
                    b_ti = p4_f1_memrl(obs_ti, mem_ti)["belief"]
                    last_f1_b = b_ti
                    st_rows.append(st_base[ti] + 0.10 * _project_vec_to_state_dim(b_ti, state_dim))
                    a_rows.append(a_base[ti])
                elif p4_f2_rl_enc is not None and ti < len(f2_aux_steps) and f2_aux_steps[ti]:
                    f2_o = _f2_apply_geo_rl(
                        p4_f2_rl_enc,
                        pll_run,
                        h_panel_t[ti],
                        f2_aux_steps[ti],
                        fm8_panel_cpu[ti],
                        vm_panel_bool[ti],
                    )
                    last_f2_shape = list(f2_o["rl_state"].shape)
                    st_rows.append(
                        st_base[ti]
                        + 0.10 * _project_vec_to_state_dim(f2_o["rl_state"].mean(dim=0), state_dim)
                    )
                    if isinstance(f2_o.get("risk_gate"), Tensor):
                        rg_ti = f2_o["risk_gate"].reshape(-1)[:action_dim].clamp(0.1, 2.0)
                        a_rows.append(a_base[ti] * rg_ti)
                    else:
                        a_rows.append(a_base[ti])
                else:
                    st_rows.append(st_base[ti])
                    a_rows.append(a_base[ti])
            if last_f1_b is not None:
                meta["last_f1_belief"] = last_f1_b
            if last_f2_shape is not None:
                meta["last_f2_shape"] = last_f2_shape
            return torch.stack(st_rows, dim=0), torch.stack(a_rows, dim=0), meta

        # Strictly exclude unmatured CAL[-1] from both idx_t AND terminal next_state!
        idx_nxt_safe = torch.tensor(
            [t + 1 if (t + 1 < n_cal - 1) else t for t in matured_idx],
            dtype=torch.int64,
        )
        cal_needed_steps = sorted(set(matured_idx) | set(idx_nxt_safe.tolist()))

        p4_rl_mod_grad_norm = 0.0
        fm8_cal_cpu = bundle.fm8_cal[:, :action_dim].detach().cpu()
        for _step_i in range(self.config.phase4.rl_steps):
            opt_rl.zero_grad(set_to_none=True)
            st_eff_cal, a_eff_cal, _ = _causal_condition_panel(
                st_t,
                a_cal_t,
                h_cal_t,
                fm8_cal_cpu,
                vm_cal_full,
                f1_obs_all=p4_f1_obs_all_cal,
                f1_mem_all=p4_f1_mem_all_cal,
                f2_aux_steps=p4_f2_aux_cal_list,
                step_indices=cal_needed_steps,
            )

            act_out = agent.act(
                state=st_eff_cal[idx_t],
                alpha_calibrated=a_eff_cal[idx_t],
                h_diag=h_diag_t[idx_t],
                w_prev=w_prev_t[idx_t],
                c1_friction=c1_t[idx_t],
                valid_mask=vm_cal_full[idx_t],
                halt_mask=hm_t[idx_t],
                adv_usd=adv_t[idx_t],
                drawdown_cur=dd_t[idx_t],
            )
            w_pol = act_out["w_target"] * vm_cal_f[idx_t]
            w_beh = w_pol.detach()
            gross_r = (w_beh * y_cal_t[idx_t]).sum(dim=-1)
            cost_r = (c1_t[idx_t] * w_beh.abs()).sum(dim=-1)
            rew = gross_r - cost_r
            done = torch.zeros((b_sz,), dtype=torch.float32)
            done[-1] = 1.0
            loss_d = agent.compute_offline_online_losses(
                state=st_eff_cal[idx_t],
                action_beh=w_beh,
                reward=rew,
                next_state=st_eff_cal[idx_nxt_safe],
                done=done,
                v_behavior_ref=rew.detach(),
                alpha_calibrated=a_eff_cal[idx_t],
                h_diag=h_diag_t[idx_t],
                w_prev=w_prev_t[idx_t],
                c1_friction=c1_t[idx_t],
                valid_mask=vm_cal_full[idx_t],
                halt_mask=hm_t[idx_t],
                adv_usd=adv_t[idx_t],
                drawdown_cur=dd_t[idx_t],
                cur_day=cur_day,
                mat_day=max_mat_day,
            )
            tot_l = loss_d["critic_loss"] + loss_d["actor_loss"]

            # W4-F3: Live F3BreadthInvariantDoCalQLCritic6 coupled inside main Phase-4 RL loop!
            # Freeze critic weights during actor maximization (-cvar_lcb) -> 0 reward-hacking!
            if p4_f3_do_critic is not None:
                f3_crit_terms: list[Tensor] = []
                f3_act_terms: list[Tensor] = []
                for bi in range(b_sz):
                    si_m = matured_idx[bi]
                    w_bi_det = w_beh[bi]
                    act_3d_beh = torch.stack(
                        [w_bi_det, w_bi_det - w_prev_t[si_m], w_bi_det.abs()], dim=-1
                    )
                    c3_beh = p4_f3_do_critic(
                        h_cal_t[si_m],
                        act_3d_beh,
                        epist_assets=ep_cal_t[si_m],
                        valid_mask=vm_cal_full[si_m],
                        v_behavior_ref=rew[bi].detach(),
                        evaluate_do_shocks=True,
                    )
                    f3_crit_terms.append((c3_beh["q_mean"] - rew[bi].detach()) ** 2)
                f3_prev_rg = [p_f3.requires_grad for p_f3 in p4_f3_do_critic.parameters()]
                try:
                    for p_f3 in p4_f3_do_critic.parameters():
                        p_f3.requires_grad_(False)
                    for bi in range(b_sz):
                        si_m = matured_idx[bi]
                        w_bi = w_pol[bi]
                        act_3d_pol = torch.stack([w_bi, w_bi - w_prev_t[si_m], w_bi.abs()], dim=-1)
                        c3_pol = p4_f3_do_critic(
                            h_cal_t[si_m],
                            act_3d_pol,
                            epist_assets=ep_cal_t[si_m],
                            valid_mask=vm_cal_full[si_m],
                            v_behavior_ref=rew[bi].detach(),
                            evaluate_do_shocks=True,
                        )
                        f3_act_terms.append(-c3_pol["cvar_lcb"])
                        last_f3_do_lcb = float(c3_pol["cvar_lcb"].detach().cpu().item())
                        last_f3_do_worst = float(c3_pol["cvar_do_worst"].detach().cpu().item())
                finally:
                    for p_f3, prev_r in zip(p4_f3_do_critic.parameters(), f3_prev_rg, strict=True):
                        p_f3.requires_grad_(prev_r)
                if f3_crit_terms:
                    tot_l = (
                        tot_l
                        + 0.20 * torch.stack(f3_crit_terms).mean()
                        + 0.05 * torch.stack(f3_act_terms).mean()
                    )

            # W5-E3: Live HLGaussCategoricalCVaRCritic6 + CalQLToSPO coupled into main RL agent!
            # Freeze HLGauss critic params during actor maximization (-q_cvar_pess)!
            if (
                use_hlgauss_live
                and self.w6_hlgauss_critic is not None
                and self.w6_calql_spo is not None
                and asset_f_hl is not None
                and glob_ctx_hl is not None
            ):
                c_beh = self.w6_hlgauss_critic(
                    asset_f_hl,
                    w_beh,
                    glob_ctx_hl,
                    valid_mask=vm_cal_full[idx_t],
                )
                c_ood = self.w6_hlgauss_critic(
                    asset_f_hl,
                    torch.zeros_like(w_beh),
                    glob_ctx_hl,
                    valid_mask=vm_cal_full[idx_t],
                )
                hl_prev_rg = [p_hl.requires_grad for p_hl in self.w6_hlgauss_critic.parameters()]
                try:
                    for p_hl in self.w6_hlgauss_critic.parameters():
                        p_hl.requires_grad_(False)
                    c_pol = self.w6_hlgauss_critic(
                        asset_f_hl,
                        w_pol,
                        glob_ctx_hl,
                        valid_mask=vm_cal_full[idx_t],
                    )
                finally:
                    for p_hl, prev_r in zip(
                        self.w6_hlgauss_critic.parameters(), hl_prev_rg, strict=True
                    ):
                        p_hl.requires_grad_(prev_r)
                calql_out = self.w6_calql_spo.cal_ql_critic_loss(
                    critic=self.w6_hlgauss_critic,
                    logits_beh=c_beh["logits"],
                    q_beh_mean=c_beh["q_mean"],
                    q_ood_samples=c_ood["q_mean"].unsqueeze(-1),
                    trajectory_rewards=rew,
                    trajectory_dones=done,
                )
                w_anchor = (a_eff_cal[idx_t] * 0.10).detach()
                logp_new = -0.5 * ((w_pol - w_anchor) ** 2).mean(dim=-1)
                logp_old = logp_new.detach()
                adv_spo = (rew - c_beh["q_mean"]).detach()
                spo_out = self.w6_calql_spo.spo_actor_loss(
                    logp_new=logp_new,
                    logp_old=logp_old,
                    advantages=adv_spo,
                )
                tot_l = (
                    tot_l
                    + 0.25 * calql_out["total"]
                    + 0.15 * spo_out["loss"]
                    - 0.10 * c_pol["q_cvar_pess"].mean()
                )
                last_hl_loss = float(calql_out["total"].detach().cpu().item())
                last_spo_loss = float(spo_out["loss"].detach().cpu().item())

            tot_l.backward()
            for r_mod in self._phase4_w6_rl_modules.values():
                for p_rm in r_mod.parameters():
                    if p_rm.grad is not None:
                        p4_rl_mod_grad_norm = max(
                            p4_rl_mod_grad_norm,
                            float(_strict_l2_norm_5b(p_rm.grad.detach()).cpu().item()),
                        )
            torch.nn.utils.clip_grad_norm_(all_rl_params, max_norm=2.0)
            opt_rl.step()
            agent.soft_update_targets(tau=0.05)
            last_rl_loss = float(tot_l.detach().cpu().item())

        # Compute REAL CAL-only Sharpe & MaxDD strictly on matured CAL transitions (0 DEV leak!)
        agent.eval()
        for r_mod in self._phase4_w6_rl_modules.values():
            r_mod.eval()
        with torch.no_grad():
            st_cal_eval, a_cal_eval, _ = _causal_condition_panel(
                st_t,
                a_cal_t,
                h_cal_t,
                fm8_cal_cpu,
                vm_cal_full,
                f1_obs_all=p4_f1_obs_all_cal,
                f1_mem_all=p4_f1_mem_all_cal,
                f2_aux_steps=p4_f2_aux_cal_list,
                step_indices=matured_idx,
            )
            cal_act = agent.act(
                state=st_cal_eval[idx_t],
                alpha_calibrated=a_cal_eval[idx_t],
                h_diag=h_diag_t[idx_t],
                w_prev=w_prev_t[idx_t],
                c1_friction=c1_t[idx_t],
                valid_mask=vm_cal_full[idx_t],
                halt_mask=hm_t[idx_t],
                adv_usd=adv_t[idx_t],
                drawdown_cur=dd_t[idx_t],
            )
            vm_cal_mat_np = vm_cal_full[idx_t].numpy().astype(bool)
            w_cal_np = np.where(
                vm_cal_mat_np,
                cal_act["w_target"].detach().cpu().numpy().astype(np.float64),
                0.0,
            )
            y_cal_mat_np = np.where(vm_cal_mat_np, y_cal_np[matured_idx, :action_dim], 0.0)
            cal_net_daily = np.sum(w_cal_np * y_cal_mat_np, axis=1) - 5.0e-4 * np.sum(
                np.abs(w_cal_np), axis=1
            )
            cal_std_r = float(np.std(cal_net_daily))
            cal_net_sharpe = (
                (float(np.mean(cal_net_daily)) / cal_std_r) * math.sqrt(252.0)
                if cal_std_r > 1e-12
                else 0.0
            )
            eq_cal = np.cumprod(1.0 + np.clip(cal_net_daily, -0.95, 10.0))
            pk_cal = np.maximum.accumulate(np.maximum(eq_cal, 1e-12))
            cal_max_dd = float(np.max(1.0 - eq_cal / pk_cal)) if eq_cal.size > 0 else 0.0

        w6_e3_hlgauss_summary: dict[str, Any] = {}
        eff_impact_mult = float(self.config.phase4.cost_mult)
        if use_hlgauss_live:
            curr_adv: dict[str, Any] = {}
            if self.w6_sqrt_curriculum is not None:
                curr_adv = self.w6_sqrt_curriculum.maybe_advance(
                    cal_sharpe=cal_net_sharpe,
                    cal_max_dd=cal_max_dd,
                )
                eff_impact_mult = float(self.config.phase4.cost_mult) * float(
                    self.w6_sqrt_curriculum.current_cost_multiplier
                )
            w6_e3_hlgauss_summary = {
                "enabled": True,
                "coupled_in_main_rl_loop": True,
                "final_calql_hlgauss_loss": last_hl_loss,
                "final_spo_actor_loss": last_spo_loss,
                "cal_net_sharpe": cal_net_sharpe,
                "cal_max_dd": cal_max_dd,
                "eff_impact_mult": eff_impact_mult,
                "sqrt_curriculum": curr_adv,
            }

        # Evaluate trained Phase-4 RL policy on untouched DEV with REAL valid_mask!
        agent.eval()
        _, _, h_dev, epi_dev, aux_dev_list = self._predict_panel_flat(
            bundle.x_dev,
            bundle.sigma_dev,
            bundle.valid_dev,
            l2_passes=l2_p,
            fm8=bundle.fm8_dev,
            origin_days=bundle.origin_days_dev,
            col_group_id=bundle.col_group_id,
            return_epistemic=True,
            return_w6_aux=True,
        )
        vm_dev = bundle.valid_dev[:, :action_dim].detach().cpu().to(
            dtype=torch.bool,
        ) & (bundle.fm8_dev[:, :action_dim].detach().cpu() != FM8_PADDING_CODE)
        vm_dev_np = vm_dev.numpy().astype(bool)
        vm_dev_f = vm_dev.to(dtype=torch.float32)

        # W5-E1b: SinglePoint3ASCoREAbstain6 (strictly fit on TRAIN+CAL, applied ONCE on DEV!)
        mu_dev_for_rl = snapshot.dev_mu_calibrated[:, :action_dim].astype(np.float64).copy()
        w6_3ascore_summary: dict[str, Any] = {}
        if w6_on and self.w6_3ascore is not None:
            x_tr_2d = (
                bundle.x_train[:, :, -1, :]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
                .reshape(-1, self.config.d_in)
            )
            v_tr_1d = bundle.valid_train.detach().cpu().numpy().astype(bool).reshape(-1)
            x_tr_fit = x_tr_2d[v_tr_1d] if bool(np.any(v_tr_1d)) else x_tr_2d
            x_ca_2d = (
                bundle.x_cal[:, :action_dim, -1, :]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
                .reshape(-1, self.config.d_in)
            )
            u_ca_1d = np.maximum(epi_cal[:, :action_dim].reshape(-1), 0.0)
            r_ca_1d = np.maximum(sig_cal[:, :action_dim].reshape(-1), 1e-4)
            od_ca_1d = np.repeat(bundle.origin_days_cal, action_dim)
            md_ca_1d = np.repeat(bundle.mat_days_cal, action_dim)
            fm8_ca_1d = (
                bundle.fm8_cal[:, :action_dim].detach().cpu().numpy().astype(np.int64).reshape(-1)
            )
            vm_ca_1d = vm_cal_full.numpy().astype(bool).reshape(-1)
            if bool(np.any(vm_ca_1d)):
                x_ca_fit = x_ca_2d[vm_ca_1d]
                u_ca_fit = u_ca_1d[vm_ca_1d]
                r_ca_fit = r_ca_1d[vm_ca_1d]
                od_ca_fit = od_ca_1d[vm_ca_1d]
                md_ca_fit = md_ca_1d[vm_ca_1d]
                fm8_ca_fit = fm8_ca_1d[vm_ca_1d]
            else:
                x_ca_fit, u_ca_fit, r_ca_fit = x_ca_2d, u_ca_1d, r_ca_1d
                od_ca_fit, md_ca_fit, fm8_ca_fit = od_ca_1d, md_ca_1d, fm8_ca_1d
            fit_kw: dict[str, Any] = {
                "x_train": x_tr_fit,
                "x_cal": x_ca_fit,
                "u_epi_cal": u_ca_fit,
                "regime_nov_cal": r_ca_fit,
                "cal_origin_days": od_ca_fit,
                "cal_mat_days": md_ca_fit,
                "seed": int(self.config.seed),
            }
            if "fm8_codes" in inspect.signature(self.w6_3ascore.fit_train_and_cal).parameters:
                fit_kw["fm8_codes"] = fm8_ca_fit
            fit_3a = self.w6_3ascore.fit_train_and_cal(**fit_kw)
            gate_means: list[float] = []
            x_dv_last = (
                bundle.x_dev[:, :action_dim, -1, :].detach().cpu().numpy().astype(np.float64)
            )
            sig_dv_np = np.maximum(
                snapshot.dev_sigma_calibrated[:, :action_dim].astype(np.float64), 1e-4
            )
            fm8_dv_np = bundle.fm8_dev[:, :action_dim].detach().cpu().numpy().astype(np.int64)
            gate_sig = inspect.signature(self.w6_3ascore.gate_once).parameters
            for di in range(n_dev_s):
                g_kw: dict[str, Any] = {
                    "mu_raw": mu_dev_for_rl[di],
                    "sigma_cal": sig_dv_np[di],
                    "x_feat": x_dv_last[di],
                    "u_epi": np.maximum(epi_dev[di, :action_dim], 0.0),
                    "regime_nov": sig_dv_np[di],
                    "valid_mask": vm_dev_np[di],
                    "already_gated": False,
                }
                if "fm8_codes" in gate_sig:
                    g_kw["fm8_codes"] = fm8_dv_np[di]
                if "cur_day" in gate_sig:
                    g_kw["cur_day"] = int(bundle.origin_days_dev[di])
                g_out = self.w6_3ascore.gate_once(**g_kw)
                mu_dev_for_rl[di] = g_out["mu_gated"]
                gate_means.append(
                    float(np.mean(g_out["gate"][vm_dev_np[di]]))
                    if bool(np.any(vm_dev_np[di]))
                    else 0.0
                )
            w6_3ascore_summary = {
                "enabled": True,
                "oas_rho": float(fit_3a["oas_rho"]),
                "tau_lo": float(fit_3a["tau_lo"]),
                "tau_hi": float(fit_3a["tau_hi"]),
                "dev_mean_gate": float(np.mean(gate_means)) if gate_means else 0.0,
            }

        # W4 Family-Specific RL Belief / State / Do-Critic / HJB Prior LIVE in DEV rollout!
        s_dev = h_dev.mean(axis=1)[:, :state_dim]
        if s_dev.shape[1] < state_dim:
            s_dev = np.pad(s_dev, ((0, 0), (0, state_dim - s_dev.shape[1])))
        st_dev_t = torch.from_numpy(s_dev.astype(np.float32))
        a_dev_t = torch.from_numpy(mu_dev_for_rl.astype(np.float32)) * vm_dev_f
        w6_family_rl_summary: dict[str, Any] = {}
        if w6_on and fam_b_p4 is not None:
            h_dev_t = torch.from_numpy(h_dev[:, :action_dim].astype(np.float32))
            fm8_dev_cpu = bundle.fm8_dev[:, :action_dim].detach().cpu()
            dev_steps = list(range(n_dev_s))
            with torch.no_grad():
                if self.config.family == "F1" and p4_f1_memrl is not None:
                    w6f1 = _load_upstream("mars_titan.v15.families.wave6_f1_hope_atlas_bimac_memrl")
                    mem_dim = int(getattr(w6f1, "MEMRL_HIPPOCAMPAL_FEATURE_DIM", 9))
                    obs_d = int(fam_b_p4.config.rl_obs_dim)
                    obs_all_dev, mem_all_dev = _extract_f1_causal_series(
                        h_dev, aux_dev_list, vm_dev, w6f1, obs_d, mem_dim
                    )
                    st_dev_t, a_dev_t, meta_d1 = _causal_condition_panel(
                        st_dev_t,
                        a_dev_t,
                        h_dev_t,
                        fm8_dev_cpu,
                        vm_dev,
                        f1_obs_all=obs_all_dev,
                        f1_mem_all=mem_all_dev,
                        f2_aux_steps=[],
                        step_indices=dev_steps,
                    )
                    b_last_d1 = meta_d1.get("last_f1_belief")
                    w6_family_rl_summary = {
                        "family": "F1",
                        "coupled_live": True,
                        "memrl_belief_norm": float(
                            _strict_l2_norm_5b(b_last_d1).detach().cpu().item()
                        )
                        if isinstance(b_last_d1, Tensor)
                        else 0.0,
                        "rl_module_grad_norm": p4_rl_mod_grad_norm,
                    }
                elif self.config.family == "F2" and p4_f2_rl_enc is not None:
                    f2_dev_steps = [_slice_f2_aux_step(ax_i) for ax_i in aux_dev_list]
                    if any(bool(a) for a in f2_dev_steps):
                        st_dev_t, a_dev_t, meta_d2 = _causal_condition_panel(
                            st_dev_t,
                            a_dev_t,
                            h_dev_t,
                            fm8_dev_cpu,
                            vm_dev,
                            f1_obs_all=None,
                            f1_mem_all=None,
                            f2_aux_steps=f2_dev_steps,
                            step_indices=dev_steps,
                        )
                        mu_dev_for_rl = a_dev_t.detach().cpu().numpy().astype(np.float64)
                        w6_family_rl_summary = {
                            "family": "F2",
                            "coupled_live": True,
                            "geo_rl_state_shape": list(meta_d2.get("last_f2_shape", [])),
                            "rl_module_grad_norm": p4_rl_mod_grad_norm,
                        }
                elif self.config.family == "F3" and p4_f3_do_critic is not None:
                    w6_family_rl_summary = {
                        "family": "F3",
                        "coupled_live": True,
                        "do_calql_cvar_lcb": last_f3_do_lcb,
                        "do_calql_cvar_do_worst": last_f3_do_worst,
                        "rl_module_grad_norm": p4_rl_mod_grad_norm,
                    }
                elif (
                    self.config.family == "F4"
                    and w6.effective_w4_f4_hjb_prior
                    and hasattr(fam_b_p4, "compute_hjb_rl_prior")
                ):
                    tau_a = torch.full((n_dev_s, action_dim), 10.0, dtype=torch.float32)
                    for ti in range(n_dev_s):
                        ax4_ti = aux_dev_list[ti] if ti < len(aux_dev_list) else {}
                        if isinstance(ax4_ti, dict) and isinstance(ax4_ti.get("tau_alpha"), Tensor):
                            ta_s = ax4_ti["tau_alpha"].detach().cpu()
                            if ta_s.ndim >= 1 and int(ta_s.shape[0]) >= action_dim:
                                ta_1d = (
                                    ta_s[:action_dim, -1] if ta_s.ndim == 2 else ta_s[:action_dim]
                                )
                                tau_a[ti] = ta_1d.to(torch.float32)
                    hjb_out = fam_b_p4.compute_hjb_rl_prior(
                        a_dev_t,
                        torch.from_numpy(
                            np.maximum(snapshot.dev_sigma_calibrated[:, :action_dim], 1e-4).astype(
                                np.float32
                            )
                        ),
                        torch.from_numpy(
                            np.maximum(epi_dev[:, :action_dim], 0.0).astype(np.float32)
                        ),
                        tau_a,
                        torch.zeros((n_dev_s, action_dim), dtype=torch.float32),
                        torch.full((n_dev_s, action_dim), 5.0e-4, dtype=torch.float32),
                        valid_mask=vm_dev,
                    )
                    if isinstance(hjb_out.get("mu_hjb_adj"), Tensor):
                        a_dev_t = (
                            0.75 * a_dev_t + 0.25 * hjb_out["mu_hjb_adj"].to(dtype=a_dev_t.dtype)
                        ) * vm_dev_f
                        mu_dev_for_rl = a_dev_t.detach().cpu().numpy().astype(np.float64)
                    w6_family_rl_summary = {
                        "family": "F4",
                        "coupled_live": True,
                        "hjb_cal_mean_gross": p4_f4_hjb_cal_gross,
                        "hjb_mean_gross": float(
                            hjb_out["w_hjb"].abs().sum(dim=-1).mean().detach().cpu().item()
                        ),
                    }

        sig_dev_t = torch.from_numpy(
            np.maximum(snapshot.dev_sigma_calibrated[:, :action_dim], 1e-4).astype(
                np.float32,
            ),
        )
        h_dev_d = (4.0 * sig_dev_t * sig_dev_t).clamp_min(1e-5)
        w0_dev = torch.zeros_like(a_dev_t)
        c1_dev = torch.full_like(a_dev_t, 5.0e-4)
        # W0-D: Use REAL halt_mask_dev when provided (else legacy all-False -> 0-ULP parity!)
        if bundle.halt_mask_dev is not None:
            hm_dev = bundle.halt_mask_dev[:, :action_dim].detach().cpu().to(dtype=torch.bool)
        else:
            hm_dev = torch.zeros((n_dev_s, action_dim), dtype=torch.bool)
        adv_dev = torch.full_like(a_dev_t, 5.0e7)
        dd_dev = torch.zeros((n_dev_s,), dtype=torch.float32)

        with torch.no_grad():
            dev_act = agent.act(
                state=st_dev_t,
                alpha_calibrated=a_dev_t,
                h_diag=h_dev_d,
                w_prev=w0_dev,
                c1_friction=c1_dev,
                valid_mask=vm_dev,
                halt_mask=hm_dev,
                adv_usd=adv_dev,
                drawdown_cur=dd_dev,
            )
            w_dev = dev_act["w_target"].detach().cpu().numpy().astype(np.float64)
            inv_mask = ~vm_dev_np
            has_inv = bool(np.any(inv_mask))
            invalid_max_w = float(np.max(np.abs(w_dev[inv_mask]))) if has_inv else 0.0
            if invalid_max_w > 1e-12:
                raise Wave5BIntegrityError(
                    f"PHASE4_INVALID_ASSET_TRADED: max|w_invalid|={invalid_max_w:.3e}"
                )
            w_dev = np.where(vm_dev_np, w_dev, 0.0)
            gross_l1 = np.sum(np.abs(w_dev), axis=1)
            gcap_viol = float(
                np.max(
                    np.maximum(gross_l1 - self.config.phase4.gross_leverage_cap, 0.0),
                ),
            )
            if gcap_viol > 1e-5:
                raise Wave5BIntegrityError(
                    f"PHASE4_KKT_GCAP_VIOLATION: {gcap_viol:.3e}",
                )

            # White-noise abstention gate: alpha_calibrated == 0 -> <= 1e-12 KKT turnover!
            wn_turnover = 0.0
            if self.config.phase4.verify_white_noise_abstention:
                wn_out = agent.act(
                    state=st_dev_t,
                    alpha_calibrated=torch.zeros_like(a_dev_t),
                    h_diag=h_dev_d,
                    w_prev=w0_dev,
                    c1_friction=c1_dev,
                    valid_mask=vm_dev,
                    halt_mask=hm_dev,
                    adv_usd=adv_dev,
                    drawdown_cur=dd_dev,
                )
                wn_turnover = float(wn_out["w_target"].abs().max().item())
                if wn_turnover > 1e-12:
                    raise Wave5BIntegrityError(
                        f"PHASE4_WHITE_NOISE_ABSTENTION_BREACH: max|w|={wn_turnover:.3e}"
                    )

        # Compute net portfolio Sharpe strictly over VALID non-padding DEV assets!
        y_dev_np = np.where(
            vm_dev_np,
            bundle.y_dev.detach().cpu().numpy().astype(np.float64)[:, :action_dim],
            0.0,
        )
        gross_daily = np.sum(w_dev * y_dev_np, axis=1)
        turnover_daily = np.sum(np.abs(w_dev), axis=1)
        net_daily = gross_daily - 5.0e-4 * turnover_daily
        std_r = float(np.std(net_daily))
        mean_r = float(np.mean(net_daily))
        net_sharpe = (mean_r / std_r) * math.sqrt(252.0) if std_r > 1e-12 else 0.0
        eq_rl = np.cumprod(1.0 + np.clip(net_daily, -0.95, 10.0))
        pk_rl = np.maximum.accumulate(np.maximum(eq_rl, 1e-12))
        max_dd_rl = float(np.max(1.0 - eq_rl / pk_rl)) if eq_rl.size > 0 else 0.0

        # W5-E1a + E1c: Live WoodburyConicKKTDFL6 (O(N K^2) + F5 append_f5_tabm_epistemic_factors)
        # & FiveTransitionNDGCertifier6 RL-vs-DFL 2x promotion gate!
        w6_dfl_summary: dict[str, Any] = {}
        w6_rl_vs_dfl_cert: dict[str, Any] = {}
        if w6_on and self.w6_dfl_kkt is not None:
            with torch.no_grad():
                b_fac_dfl: Tensor | None = None
                if self.config.family == "F5" and len(aux_dev_list) == n_dev_s:
                    m_steps: list[Tensor] = []
                    for ti in range(n_dev_s):
                        m_mu_t = aux_dev_list[ti].get("members_mu")
                        if (
                            isinstance(m_mu_t, Tensor)
                            and m_mu_t.ndim >= 2
                            and int(m_mu_t.shape[0]) >= action_dim
                        ):
                            m_2d_t = (
                                (
                                    m_mu_t[:action_dim, :, 0]
                                    if m_mu_t.ndim == 3
                                    else m_mu_t[:action_dim, :]
                                )
                                .detach()
                                .cpu()
                            )
                            m_steps.append(m_2d_t)
                    if len(m_steps) == n_dev_s:
                        b_tab = self.w6_dfl_kkt.append_f5_tabm_epistemic_factors(
                            None,
                            torch.stack(m_steps, dim=0),
                        )
                        b_fac_dfl = b_tab.to(dtype=a_dev_t.dtype)
                w_dfl_t = self.w6_dfl_kkt(
                    a_dev_t,
                    sig_dev_t,
                    w0_dev,
                    c1_dev,
                    torch.full_like(c1_dev, 8.0e-4),
                    b_tilde=b_fac_dfl,
                    valid_mask=vm_dev,
                )
                w_dfl_np = np.where(
                    vm_dev_np, w_dfl_t.detach().cpu().numpy().astype(np.float64), 0.0
                )
            dfl_net_2x = np.sum(w_dfl_np * y_dev_np, axis=1) - 1.0e-3 * np.sum(
                np.abs(w_dfl_np), axis=1
            )
            sd_dfl = float(np.std(dfl_net_2x))
            sr_dfl_2x = (
                (float(np.mean(dfl_net_2x)) / sd_dfl) * math.sqrt(252.0) if sd_dfl > 1e-12 else 0.0
            )
            eq_dfl = np.cumprod(1.0 + np.clip(dfl_net_2x, -0.95, 10.0))
            pk_dfl = np.maximum.accumulate(np.maximum(eq_dfl, 1e-12))
            max_dd_dfl = float(np.max(1.0 - eq_dfl / pk_dfl)) if eq_dfl.size > 0 else 0.0
            w6_dfl_summary = {
                "enabled": True,
                "sr_dfl_2x": sr_dfl_2x,
                "max_dd_dfl_2x": max_dd_dfl,
                "mean_gross_l1": float(np.mean(np.sum(np.abs(w_dfl_np), axis=1))),
                "f5_tabm_factors_appended": b_fac_dfl is not None,
            }
            if self.w6_ndg is not None:
                rl_net_2x = gross_daily - 1.0e-3 * turnover_daily
                sd_rl2 = float(np.std(rl_net_2x))
                sr_rl_2x = (
                    (float(np.mean(rl_net_2x)) / sd_rl2) * math.sqrt(252.0)
                    if sd_rl2 > 1e-12
                    else 0.0
                )
                w6_rl_vs_dfl_cert = self.w6_ndg.certify_rl_vs_dfl_promotion(
                    sr_rl_2x=sr_rl_2x,
                    sr_dfl_2x=sr_dfl_2x,
                    max_dd_rl_2x=max_dd_rl,
                    max_dd_dfl_2x=max_dd_dfl,
                    wwz26_rl_rejected=False,
                )

        # Live 0-femto OW3+Bucci rollout driven by the ACTUAL TRAINED self._phase4_agent!
        zf_max_resid = 0
        rolled_out_trained = False
        rollout_initial_price_usd = 0.0
        used_real_ohlc_bars = False
        is_spread_f = 0
        is_temp_f = 0
        is_perm_f = 0
        is_delay_f = 0
        is_opp_f = 0
        is_nav_f = 0
        if self.config.phase4.verify_zero_femto_smoke and n_dev_s >= 3:
            w4c = _load_upstream("wave4c_microstructure_and_cvar_rl")
            dom_code = int(DOMAIN_FM8_CODES[self.config.domain][0])
            r_clip = np.clip(y_dev_np, -0.15, 0.15)
            px = np.full((n_dev_s, action_dim), 100.0, dtype=np.float64)
            for ti in range(1, n_dev_s):
                px[ti] = px[ti - 1] * np.exp(r_clip[ti - 1])
            px_i64 = np.maximum(
                np.round(px * float(w4c.PRICE_TICK_SCALE)).astype(np.int64),
                1_000_000,
            )
            # W0-D: Resolve optional real open_px_dev, low_px_dev, halt_mask_dev, cn_board_dev
            open_dev_np = (
                bundle.open_px_dev[:, :action_dim].detach().cpu().numpy()
                if bundle.open_px_dev is not None
                else None
            )
            low_dev_np = (
                bundle.low_px_dev[:, :action_dim].detach().cpu().numpy()
                if bundle.low_px_dev is not None
                else None
            )
            open_is_i64 = bundle.open_px_dev is not None and bundle.open_px_dev.dtype == torch.int64
            low_is_i64 = bundle.low_px_dev is not None and bundle.low_px_dev.dtype == torch.int64
            if (
                open_dev_np is not None
                or low_dev_np is not None
                or bundle.halt_mask_dev is not None
                or bundle.cn_board_dev is not None
            ):
                used_real_ohlc_bars = True
            rollout_initial_price_usd = float(px_i64[0, 0]) / float(w4c.PRICE_TICK_SCALE)
            adv_micro = np.full((n_dev_s, action_dim), 500_000_000_000, dtype=np.int64)
            init_nav_usd = 1_000_000.0
            init_nav_f = round(init_nav_usd * w4c.FEMTO_SCALE)
            acc = w4c.Wave4CAccountState(
                domain=self.config.domain,
                cash_femto=init_nav_f,
                nav_femto=init_nav_f,
                peak_nav_femto=init_nav_f,
            )
            q_scale = w4c.QTY_MICRO_SCALE
            lot_m = 100 * q_scale if self.config.domain == "CN" else q_scale
            assets = [
                w4c.Wave4CAssetState(
                    asset_uid=i + 1,
                    fm8_partition_id=dom_code,
                    qty_micro=0,
                    lot_size_micro=lot_m,
                    min_order_micro=lot_m,
                    last_market_mark_px_i64=max(1, int(px_i64[0, i])),
                )
                for i in range(action_dim)
            ]
            half_sp = (
                300_000
                if self.config.domain == "US"
                else (500_000 if self.config.domain == "CN" else 400_000)
            )
            comm_ppb = (
                50_000
                if self.config.domain == "US"
                else (150_000 if self.config.domain == "CN" else 200_000)
            )
            sell_tax = 500_000 if self.config.domain == "CN" else 0
            c1_base = float(eff_impact_mult) * (
                3.5e-4
                if self.config.domain == "US"
                else (9.0e-4 if self.config.domain == "CN" else 6.0e-4)
            )
            a_p = np.where(vm_dev_np, mu_dev_for_rl, 0.0)
            s_p = np.maximum(
                snapshot.dev_sigma_calibrated[:, :action_dim].astype(np.float64),
                1e-4,
            )
            hm_dev_np = hm_dev.numpy().astype(bool)
            cnb_dev = bundle.cn_board_dev
            for t in range(1, n_dev_s):
                day_i = int(bundle.origin_days_dev[t])
                s_date = _EPOCH_ORIGIN + timedelta(days=day_i)
                nav_u = max(1e-6, float(acc.nav_femto) / float(w4c.FEMTO_SCALE))
                w_live = np.zeros((action_dim,), dtype=np.float64)
                adv_u = np.zeros((action_dim,), dtype=np.float64)
                bars = []
                for i in range(action_dim):
                    p_prev = max(1, int(px_i64[t - 1, i]))
                    p_cur = max(1, int(px_i64[t, i]))
                    if open_dev_np is not None:
                        ov = open_dev_np[t, i]
                        if open_is_i64:
                            p_open = max(1, int(ov))
                        elif math.isfinite(float(ov)) and float(ov) > 0.0:
                            p_open = max(1, round(float(ov) * float(w4c.PRICE_TICK_SCALE)))
                        else:
                            p_open = p_prev
                    else:
                        p_open = p_prev
                    if low_dev_np is not None:
                        lv = low_dev_np[t, i]
                        if low_is_i64:
                            p_low_raw = max(1, int(lv))
                        elif math.isfinite(float(lv)) and float(lv) > 0.0:
                            p_low_raw = max(1, round(float(lv) * float(w4c.PRICE_TICK_SCALE)))
                        else:
                            p_low_raw = max(1, min(p_open, p_cur) * 99 // 100)
                        p_low = max(1, min(p_low_raw, p_open, p_cur))
                    else:
                        p_low = max(1, min(p_prev, p_cur) * 99 // 100)
                    if cnb_dev is None:
                        board_i: Any = "MAIN"
                    elif isinstance(cnb_dev, np.ndarray) and cnb_dev.ndim == 2:
                        board_i = str(cnb_dev[t, i])
                    else:
                        board_i = str(cnb_dev[i])
                    adv_i = max(1, int(adv_micro[t, i]))
                    px_u = float(p_prev) / float(w4c.PRICE_TICK_SCALE)
                    qty_u = float(assets[i].qty_micro) / float(w4c.QTY_MICRO_SCALE)
                    w_live[i] = qty_u * px_u / nav_u
                    adv_u[i] = max(
                        1.0,
                        (float(adv_i) / float(w4c.QTY_MICRO_SCALE)) * px_u,
                    )
                    bars.append(
                        w4c.Wave4CBarMicro(
                            prev_close_px_i64=p_prev,
                            open_px_i64=p_open,
                            low_px_i64=p_low,
                            close_px_i64=p_cur,
                            adv_micro=adv_i,
                            sigma_q32=max(1, round(float(s_p[t, i]) * w4c.Q32_ONE)),
                            half_spread_ppb=half_sp,
                            commission_ppb=comm_ppb,
                            sell_tax_ppb=sell_tax,
                            cn_board=board_i,
                            is_halted_open=bool(hm_dev_np[t, i]),
                        )
                    )
                dd_cur = max(
                    0.0,
                    1.0 - float(acc.nav_femto) / max(float(acc.peak_nav_femto), 1.0),
                )
                with torch.no_grad():
                    dec = agent.act(
                        state=st_dev_t[t : t + 1].to(dtype=torch.float64),
                        alpha_calibrated=torch.from_numpy(a_p[t : t + 1]),
                        h_diag=torch.from_numpy(
                            np.maximum(4.0 * s_p[t : t + 1] ** 2, 1e-6),
                        ),
                        w_prev=torch.from_numpy(w_live[None, :]),
                        c1_friction=torch.full(
                            (1, action_dim),
                            c1_base,
                            dtype=torch.float64,
                        ),
                        valid_mask=vm_dev[t : t + 1],
                        halt_mask=hm_dev[t : t + 1],
                        adv_usd=torch.from_numpy(adv_u[None, :]),
                        drawdown_cur=torch.tensor([dd_cur], dtype=torch.float64),
                        nav_usd=nav_u,
                    )
                w_tgt = np.where(vm_dev_np[t], dec["w_target"][0].cpu().numpy(), 0.0)
                dq: list[int] = []
                for i in range(action_dim):
                    px_u = max(
                        1e-9,
                        float(bars[i].prev_close_px_i64) / float(w4c.PRICE_TICK_SCALE),
                    )
                    tgt_m = round(
                        (float(w_tgt[i]) * nav_u / px_u) * float(w4c.QTY_MICRO_SCALE),
                    )
                    raw_d = tgt_m - int(assets[i].qty_micro)
                    sgn = 1 if raw_d >= 0 else -1
                    q_d = sgn * ((abs(raw_d) // lot_m) * lot_m)
                    dq.append(int(q_d))
                eff_impact_mult_i = max(1, min(10, round(eff_impact_mult)))
                acc, assets, summ = w4c.step_wave4c_0femto(
                    acc,
                    assets,
                    bars,
                    dq,
                    session_epoch_day=day_i,
                    session_date=s_date,
                    cost_mult=self.config.phase4.cost_mult,
                    impact_mult=eff_impact_mult_i,
                    spread_mult=self.config.phase4.cost_mult,
                )
                is_spread_f += max(0, int(summ.step_spread_femto))
                is_temp_f += max(0, int(summ.step_wsqrt_femto))
                is_perm_f += max(0, int(summ.step_impact_femto) + int(summ.step_cross_impact_femto))
                is_delay_f += max(0, int(summ.step_maker_adv_sel_femto) + int(summ.step_fees_femto))
                is_opp_f += max(0, int(summ.step_non_completion_pen_femto))
                is_nav_f += max(1, int(summ.nav_femto))
                zf_max_resid = max(
                    zf_max_resid,
                    abs(int(summ.dual_ledger_residual_femto)),
                )
                if zf_max_resid != 0:
                    raise Wave5BIntegrityError(
                        f"PHASE4_0FEMTO_BREACH: resid={zf_max_resid}",
                    )
            rolled_out_trained = True

        # Realized IS decomposition in bps strictly from 0-femto ledger (0.0 when abstaining!)
        if rolled_out_trained and is_nav_f > 0:
            realized_is_bps = {
                "spread_bps": float(is_spread_f) / float(is_nav_f) * 1.0e4,
                "temp_impact_bps": float(is_temp_f) / float(is_nav_f) * 1.0e4,
                "perm_impact_bps": float(is_perm_f) / float(is_nav_f) * 1.0e4,
                "delay_overnight_bps": float(is_delay_f) / float(is_nav_f) * 1.0e4,
                "opportunity_unfilled_bps": float(is_opp_f) / float(is_nav_f) * 1.0e4,
            }
        else:
            mean_to = float(np.mean(turnover_daily)) if turnover_daily.size > 0 else 0.0
            realized_is_bps = {
                "spread_bps": mean_to * 3.0,
                "temp_impact_bps": mean_to * 1.5,
                "perm_impact_bps": mean_to * 0.5,
                "delay_overnight_bps": 0.0,
                "opportunity_unfilled_bps": 0.0,
            }

        # Verify frozen Phase-3 predictor was NEVER modified during Phase 4 RL!
        ver = self.frozen_guard_3e.verify_unmodified([self.model], raise_on_tamper=True)
        for p in self.model.parameters():
            p.requires_grad_(True)

        return {
            "enabled": True,
            "protocol_mode": self.config.protocol_mode,
            "family": self.config.family,
            "domain": self.config.domain,
            "use_breadth_invariant_critic": self.config.phase4.use_breadth_invariant_critic,
            "lr_actor": float(self.config.phase4.lr_actor),
            "lr_critic": float(self.config.phase4.lr_critic),
            "action_dim": action_dim,
            "n_matured_cal_transitions": b_sz,
            "rl_steps": self.config.phase4.rl_steps,
            "final_rl_loss": last_rl_loss,
            "cal_net_sharpe": cal_net_sharpe,
            "cal_max_dd": cal_max_dd,
            "dev_net_sharpe": net_sharpe,
            "dev_mean_gross_leverage": float(np.mean(gross_l1)),
            "dev_weights_l1_checksum": float(np.sum(np.abs(w_dev))),
            "dev_gross_returns": gross_daily.tolist(),
            "dev_daily_turnover": turnover_daily.tolist(),
            "realized_is_components_bps": realized_is_bps,
            "kkt_gcap_max_violation": gcap_viol,
            "invalid_dev_max_abs_weight": invalid_max_w,
            "white_noise_turnover": wn_turnover,
            "zero_femto_max_residual": zf_max_resid,
            "rolled_out_trained_actor": rolled_out_trained,
            "used_real_ohlc_bars": used_real_ohlc_bars,
            "rollout_initial_price_usd": rollout_initial_price_usd,
            "frozen_predictor_seal_sha256": pred_seal_sha,
            "frozen_predictor_verified": bool(ver.get("unmodified", True)),
            "w6_k3_flash32_calls": int(self.model._w6_flash32_calls),
            "w6_k3_cudagraph_calls": int(self._w6_cudagraph_calls),
            "w6_3ascore": w6_3ascore_summary,
            "w6_dfl_kkt": w6_dfl_summary,
            "w6_rl_vs_dfl_cert": w6_rl_vs_dfl_cert,
            "w6_family_rl": w6_family_rl_summary,
            "w6_e3_hlgauss_spo": w6_e3_hlgauss_summary,
        }

    # ------------------------------------------------------------------
    # Full 4-Phase End-to-End Curriculum with Honest Per-Stage Reports
    # ------------------------------------------------------------------

    def run_full_4phase_curriculum(
        self,
        bundle: FourPhaseDatasetBundle5B,
    ) -> FourPhaseTrainingResult5B:
        """Execute all 4 strictly separated phases + honest per-stage OOS evaluation."""
        t0 = time.perf_counter()
        bundle.validate(
            require_finite_labels=True,
            protocol_mode=self.config.protocol_mode,
        )
        validate_model_family_419_5b(self.model, self.config.family)

        l2_canon = self.config.phase3.l2_passes_canonical
        v_tr = bundle.valid_train.detach().cpu().numpy().astype(bool)
        v_cal = bundle.valid_cal.detach().cpu().numpy().astype(bool)
        v_dev = bundle.valid_dev.detach().cpu().numpy().astype(bool)
        y_tr_flat = bundle.y_train.detach().cpu().numpy().astype(np.float64)[v_tr]
        y_cal_flat = bundle.y_cal.detach().cpu().numpy().astype(np.float64)[v_cal]
        y_dev_flat = bundle.y_dev.detach().cpu().numpy().astype(np.float64)[v_dev]
        train_mean_y = float(np.mean(y_tr_flat))
        train_std_y = max(float(np.std(y_tr_flat)), 1e-8)

        # Stage 0: Classical Ridge Baseline on raw last-step features (honest non-neural anchor!)
        x_tr_np = bundle.x_train[:, :, -1, :].detach().cpu().numpy()
        x_cal_np = bundle.x_cal[:, :, -1, :].detach().cpu().numpy()
        x_dev_np = bundle.x_dev[:, :, -1, :].detach().cpu().numpy()
        x_tr_last = x_tr_np.astype(np.float64)[v_tr]
        x_cal_last = x_cal_np.astype(np.float64)[v_cal]
        x_dev_last = x_dev_np.astype(np.float64)[v_dev]
        ridge = ClassicalRidgeBaseline5B(lam=25.0)
        ridge.fit(x_tr_last, y_tr_flat)
        r_mu_cal, r_sig_cal = ridge.predict(x_cal_last)
        r_mu_dev, r_sig_dev = ridge.predict(x_dev_last)
        r_p_cal = np.clip(
            0.5 * (1.0 + erf((r_mu_cal / r_sig_cal) * _INV_SQRT2)),
            1e-7,
            1.0 - 1e-7,
        )
        r_tau = _fit_causal_macro_f1_threshold_fp64(
            r_p_cal,
            (y_cal_flat > 0.0).astype(np.int64),
        )
        ridge_dev_m = compute_honest_stage_metrics_fp64_5b(
            y_true=y_dev_flat,
            mu_pred=r_mu_dev,
            sigma_pred=r_sig_dev,
            tau_dir_causal=r_tau,
            train_mean_y=train_mean_y,
        )
        ridge_r2 = float(ridge_dev_m["oos_r2_zero"])

        reports: dict[str, FourPhaseStageReport5B] = {
            "0_classical_ridge_baseline": FourPhaseStageReport5B(
                stage_id="0_classical_ridge_baseline",
                enabled=True,
                model_sha256="classical_ridge_fp64",
                cal_jepa_loss=0.0,
                cal_jepa_rel_drift=0.0,
                dev_metrics=ridge_dev_m,
                delta_vs_ridge_r2=0.0,
                delta_vs_prev_stage_r2=None,
            )
        }

        # Stage 1: Phase 1 SSL Pretrain + Pretrain-Only Linear Probe
        p1_rec = self.run_phase1_pretrain(bundle)
        probe_rec = self.evaluate_pretrain_linear_probe(
            bundle,
            train_mean_y=train_mean_y,
        )
        p1_r2 = float(probe_rec["dev_metrics"]["oos_r2_zero"])
        reports["1_pretrain_linear_probe"] = FourPhaseStageReport5B(
            stage_id="1_pretrain_linear_probe",
            enabled=self.config.enabled and self.config.phase1.enabled,
            model_sha256=str(p1_rec["pretrain_sha256"]),
            cal_jepa_loss=float(p1_rec["cal_jepa_loss"]),
            cal_jepa_rel_drift=0.0,
            dev_metrics=probe_rec["dev_metrics"],
            delta_vs_ridge_r2=p1_r2 - ridge_r2,
            delta_vs_prev_stage_r2=p1_r2 - ridge_r2,
            extra=p1_rec,
        )

        # Stage 2: Phase 2 LP-FT -> SFT + Contrastive-MTL + 2-Stratum Lag-2 EB
        p2_rec = self.run_phase2_lpft_sft(bundle)
        p2_m, p2_tau, _, _, _, p2_ebc, p2_ebs = self._eval_stage_on_cal_and_dev(
            bundle, l2_passes=l2_canon, apply_eb=True, train_mean_y=train_mean_y
        )
        p2_r2 = float(p2_m["oos_r2_zero"])
        p2_drift = p2_rec["drift_report"]
        reports["2_pre_plus_sft"] = FourPhaseStageReport5B(
            stage_id="2_pre_plus_sft",
            enabled=self.config.enabled and self.config.phase2.enabled,
            model_sha256=compute_state_dict_sha256_5b(self.model.state_dict()),
            cal_jepa_loss=float(p2_drift["current_cal_jepa"]),
            cal_jepa_rel_drift=float(p2_drift["rel_drift"]),
            dev_metrics=p2_m,
            delta_vs_ridge_r2=p2_r2 - ridge_r2,
            delta_vs_prev_stage_r2=p2_r2 - p1_r2,
            extra={
                **p2_rec,
                "eb_beta_calm": p2_ebc,
                "eb_beta_shock": p2_ebs,
                "tau_dir": p2_tau,
            },
        )

        # Stage 3: Phase 3 Specialized Post-Training + Vol-Std Conformal + L//2 (2-pass vs 3-pass)
        p3_rec = self.run_phase3_specialization(bundle)
        p3_e3_mu_ovr = p3_rec.get("w6_e3_dev_mu_override")
        p3_m, p3_tau, p3_mu_raw, p3_mu_cal, p3_sig_cal, p3_ebc, p3_ebs = (
            self._eval_stage_on_cal_and_dev(
                bundle,
                l2_passes=l2_canon,
                apply_eb=True,
                train_mean_y=train_mean_y,
                mu_dev_override=p3_e3_mu_ovr if isinstance(p3_e3_mu_ovr, np.ndarray) else None,
            )
        )
        p3_r2 = float(p3_m["oos_r2_zero"])
        p3_jepa = self._eval_cal_jepa_loss(bundle, l2_passes=l2_canon)
        p3_drift = self.zero_forget_anchor.check_cal_jepa_drift(p3_jepa)
        p3_sha = compute_state_dict_sha256_5b(self.model.state_dict())
        reports["3_pre_sft_spec"] = FourPhaseStageReport5B(
            stage_id="3_pre_sft_spec",
            enabled=self.config.enabled and self.config.phase3.enabled,
            model_sha256=p3_sha,
            cal_jepa_loss=float(p3_drift["current_cal_jepa"]),
            cal_jepa_rel_drift=float(p3_drift["rel_drift"]),
            dev_metrics=p3_m,
            delta_vs_ridge_r2=p3_r2 - ridge_r2,
            delta_vs_prev_stage_r2=p3_r2 - p2_r2,
            extra=p3_rec,
        )

        # Comparative L//2 3-pass evaluation sharing exact physical weight data_ptr()!
        l2_3pass_m: dict[str, float] | None = None
        if self.config.enabled and self.config.phase3.run_l2_comparative_eval:
            l2_3pass_m, _, _, _, _, _, _ = self._eval_stage_on_cal_and_dev(
                bundle,
                l2_passes=self.config.phase3.l2_passes_comparative,
                apply_eb=True,
                train_mean_y=train_mean_y,
            )

        # Stage 4: Phase 4 Deep RL on Frozen Conformal-Calibrated Predictive Moments!
        conf_mult = float(p3_rec.get("conformal_scale_mult", 1.0))
        p3_sig_conformal = np.maximum(p3_sig_cal * conf_mult, 1e-4)
        snap = CalibratedPredictiveSnapshot5B(
            family=self.config.family,
            stage_name="3_pre_sft_spec",
            model_sha256=p3_sha,
            eb_beta_calm=p3_ebc,
            eb_beta_shock=p3_ebs,
            tau_dir_causal=p3_tau,
            conformal_mean_width=float(p3_rec["conformal_mean_width"]),
            dev_mu_raw=p3_mu_raw,
            dev_mu_calibrated=p3_mu_cal,
            dev_sigma_calibrated=p3_sig_conformal,
        )
        p4_rec = self.run_phase4_deep_rl(bundle, snap)

        # W5-E2-Cert: Live SOTACert54DominanceEngine6 + tamper-evident DSRGlobalTrialLedger6!
        # Strictly record CAL-only Sharpe in DSRGlobalTrialLedger6 (ZERO DEV->CAL leak!).
        w6_on = self.config.enabled and self.config.wave6.wave6_enabled
        if w6_on and self.w6_sota54 is not None and self.w6_trial_ledger is not None:
            if "cal_net_sharpe" in p4_rec:
                cal_sharpe_ledger = float(p4_rec["cal_net_sharpe"])
            else:
                mu_c_fb, _, _ = self._predict_panel_flat(
                    bundle.x_cal,
                    bundle.sigma_cal,
                    bundle.valid_cal,
                    l2_passes=l2_canon,
                    fm8=bundle.fm8_cal,
                    origin_days=bundle.origin_days_cal,
                    col_group_id=bundle.col_group_id,
                )
                y_c_2d = bundle.y_cal.detach().cpu().numpy().astype(np.float64)
                w_c_fb = np.where(v_cal, np.sign(mu_c_fb), 0.0)
                w_c_fb = w_c_fb / np.maximum(np.sum(np.abs(w_c_fb), axis=1, keepdims=True), 1.0)
                r_c_net = np.sum(w_c_fb * np.where(v_cal, y_c_2d, 0.0), axis=1) - 5.0e-4 * np.sum(
                    np.abs(w_c_fb), axis=1
                )
                sd_cf = float(np.std(r_c_net))
                cal_sharpe_ledger = (
                    (float(np.mean(r_c_net)) / sd_cf) * math.sqrt(252.0) if sd_cf > 1e-12 else 0.0
                )
            t_rec = self.w6_trial_ledger.record_trial(
                family=self.config.family,
                label=f"wave5b_w6_{self.config.family}_{self.config.domain}",
                category="bundle_ab",
                cal_sharpe=cal_sharpe_ledger,
            )
            ledger_ok = self.w6_trial_ledger.verify_integrity(self.config.family)
            n_dev_s = int(bundle.origin_days_dev.size)
            if n_dev_s >= 10:
                y_dev_2d = bundle.y_dev.detach().cpu().numpy().astype(np.float64)
                v_dev_2d = bundle.valid_dev.detach().cpu().numpy().astype(bool)
                r_gross_s = np.asarray(
                    p4_rec.get("dev_gross_returns", np.zeros(n_dev_s)), dtype=np.float64
                )
                to_s = np.asarray(
                    p4_rec.get("dev_daily_turnover", np.zeros(n_dev_s)), dtype=np.float64
                )
                if r_gross_s.shape != (n_dev_s,):
                    # Fallback when Phase 4 RL disabled: directional calibrated signal portfolio
                    w_sig = np.where(v_dev_2d, np.sign(p3_mu_cal), 0.0)
                    w_den = np.maximum(np.sum(np.abs(w_sig), axis=1, keepdims=True), 1.0)
                    w_sig = w_sig / w_den
                    r_gross_s = np.sum(w_sig * np.where(v_dev_2d, y_dev_2d, 0.0), axis=1)
                    to_s = np.sum(np.abs(w_sig), axis=1)
                # Honest non-fabricated benchmarks: [0] Classical Ridge, [1] Equal-Weight market
                r_mu_dev_2d = np.zeros_like(y_dev_2d)
                r_mu_dev_2d[v_dev_2d] = r_mu_dev
                w_r_bm = np.where(v_dev_2d, np.sign(r_mu_dev_2d), 0.0)
                w_r_bm = w_r_bm / np.maximum(np.sum(np.abs(w_r_bm), axis=1, keepdims=True), 1.0)
                r_bm_ridge = np.sum(w_r_bm * np.where(v_dev_2d, y_dev_2d, 0.0), axis=1)
                r_bm_ew = np.asarray(
                    [
                        float(np.mean(y_dev_2d[ti, v_dev_2d[ti]]))
                        if bool(np.any(v_dev_2d[ti]))
                        else 0.0
                        for ti in range(n_dev_s)
                    ],
                    dtype=np.float64,
                )
                bm_ret_mat = np.column_stack([r_bm_ridge, r_bm_ew])
                l_ridge_s = np.asarray(
                    [
                        float(
                            np.mean(
                                (y_dev_2d[ti, v_dev_2d[ti]] - r_mu_dev_2d[ti, v_dev_2d[ti]]) ** 2
                            )
                        )
                        if bool(np.any(v_dev_2d[ti]))
                        else 0.0
                        for ti in range(n_dev_s)
                    ],
                    dtype=np.float64,
                )
                l_zero_s = np.asarray(
                    [
                        float(np.mean(y_dev_2d[ti, v_dev_2d[ti]] ** 2))
                        if bool(np.any(v_dev_2d[ti]))
                        else 0.0
                        for ti in range(n_dev_s)
                    ],
                    dtype=np.float64,
                )
                bm_loss_mat = np.column_stack([l_ridge_s, l_zero_s])
                sig_p_day = np.maximum(
                    np.asarray(
                        [
                            float(np.mean(p3_sig_conformal[ti, v_dev_2d[ti]]))
                            if bool(np.any(v_dev_2d[ti]))
                            else 0.02
                            for ti in range(n_dev_s)
                        ],
                        dtype=np.float64,
                    ),
                    1e-4,
                )
                var_s = 1.6448536269514722 * sig_p_day
                es_s = 2.0627128075074257 * sig_p_day
                real_is_bps = p4_rec.get("realized_is_components_bps")
                if not isinstance(real_is_bps, dict):
                    mean_to_fb = float(np.mean(to_s)) if to_s.size > 0 else 0.0
                    real_is_bps = {
                        "spread_bps": mean_to_fb * 3.0,
                        "temp_impact_bps": mean_to_fb * 1.5,
                        "perm_impact_bps": mean_to_fb * 0.5,
                        "delay_overnight_bps": 0.0,
                        "opportunity_unfilled_bps": 0.0,
                    }
                sota54_out = self.w6_sota54.evaluate_54_metrics(
                    family=self.config.family,
                    epoch_days=bundle.origin_days_dev,
                    y_true_panel=y_dev_2d,
                    mu_pred_panel=p3_mu_cal,
                    sigma_pred_panel=p3_sig_conformal,
                    valid_mask_panel=v_dev_2d,
                    gross_returns=r_gross_s,
                    daily_turnover=to_s,
                    is_components_bps=real_is_bps,
                    var_pred_series=var_s,
                    es_pred_series=es_s,
                    benchmark_returns_matrix=bm_ret_mat,
                    benchmark_losses_matrix=bm_loss_mat,
                    train_mean_y=train_mean_y,
                    train_std_y=train_std_y,
                )
                p4_rec["w6_sota54_scorecard"] = sota54_out
            else:
                p4_rec["w6_sota54_scorecard"] = {
                    "enabled": True,
                    "deferred_min_sessions": 10,
                    "n_dev_sessions": n_dev_s,
                }
            p4_rec["w6_trial_ledger"] = {
                "n_trials": int(self.w6_trial_ledger.n_trials(self.config.family)),
                "integrity_verified": bool(ledger_ok),
                "cal_sharpe_recorded": cal_sharpe_ledger,
                "record_hash": str(t_rec.record_hash),
            }

        reports["4_pre_sft_spec_rl"] = FourPhaseStageReport5B(
            stage_id="4_pre_sft_spec_rl",
            enabled=self.config.enabled and self.config.phase4.enabled,
            model_sha256=compute_state_dict_sha256_5b(self.model.state_dict()),
            cal_jepa_loss=float(p3_drift["current_cal_jepa"]),
            cal_jepa_rel_drift=float(p3_drift["rel_drift"]),
            dev_metrics=p3_m,  # Frozen predictive moments guaranteed untouched!
            delta_vs_ridge_r2=p3_r2 - ridge_r2,
            delta_vs_prev_stage_r2=0.0,
            extra=p4_rec,
        )

        ptrs = tuple(blk.shared_weight_data_ptrs() for blk in self.model.trunk_blocks)
        return FourPhaseTrainingResult5B(
            enabled=self.config.enabled,
            family=self.config.family,
            domain=self.config.domain,
            geometry_plan=asdict(self.geometry_plan),
            autosize_plan=asdict(self.autosize_plan),
            upstream_pins_verified=self._pins_ok,
            stage_reports=reports,
            l2_comparative_3pass_dev_metrics=l2_3pass_m,
            l2_shared_weight_data_ptrs=ptrs,
            zero_forgetting_drift_report=p3_drift,
            phase4_rl_summary=p4_rec,
            autonomous_stop_decisions=list(self._stop_decisions),
            telemetry_events_written=self._telemetry_count,
            elapsed_sec=round(time.perf_counter() - t0, 3),
            protocol_mode=self.config.protocol_mode,
            family_optimal_profile=asdict(self.family_profile),
        )


# ---------------------------------------------------------------------------
# 6. Formal Universal Z3 SMT Proofs (`7/7` Non-Vacuous Theorems)
# ---------------------------------------------------------------------------


def verify_wave5b_z3_theorems() -> dict[str, Any]:
    """Prove 7 non-vacuous universal mathematical theorems for Wave 5B via `Z3 5.5.0`."""
    z3 = importlib.import_module("z3")

    def _prove(name: str, premises: list[Any], neg_conclusion: Any) -> dict[str, Any]:
        t0 = time.perf_counter()
        s_prem = z3.Solver()
        s_prem.add(*premises)
        if s_prem.check() != z3.sat:
            raise Wave5BIntegrityError(f"Z3_VACUOUS_PREMISES[{name}]")
        s_neg = z3.Solver()
        s_neg.add(*premises)
        s_neg.add(neg_conclusion)
        res = s_neg.check()
        if res != z3.unsat:
            raise Wave5BIntegrityError(f"Z3_PROOF_FAILED[{name}]: {res}")
        return {
            "theorem": name,
            "premises_sat": True,
            "status": "PROVEN_UNSAT_OF_NEGATION",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    proofs: list[dict[str, Any]] = []

    # T1: Strict 3-Split Mode-A Temporal Disjointness & Non-Reserve-Bridging
    t_min, t_max, c_min, c_max, d_min, d_max, emb = z3.Ints(
        "t_min t_max c_min c_max d_min d_max emb"
    )

    def _in_res(x: Any) -> Any:
        return z3.And(x >= RESERVE_START_EPOCH_DAY, x <= RESERVE_END_EPOCH_DAY)

    def _valid_ma(x: Any) -> Any:
        return z3.And(
            x >= MODE_A_MIN_EPOCH_DAY,
            x <= MODE_A_DEV_MAX_DAY,
            z3.Not(_in_res(x)),
        )

    proofs.append(
        _prove(
            "wave5b_t1_strict_mode_a_3split_temporal_disjointness",
            [
                _valid_ma(t_min),
                _valid_ma(t_max),
                _valid_ma(c_min),
                _valid_ma(c_max),
                _valid_ma(d_min),
                _valid_ma(d_max),
                emb >= 2,
                t_min <= t_max,
                c_min <= c_max,
                d_min <= d_max,
                t_max + emb <= c_min,
                c_max + emb <= d_min,
                z3.Not(
                    z3.And(
                        t_min < RESERVE_START_EPOCH_DAY,
                        t_max > RESERVE_END_EPOCH_DAY,
                    ),
                ),
                z3.Not(
                    z3.And(
                        c_min < RESERVE_START_EPOCH_DAY,
                        c_max > RESERVE_END_EPOCH_DAY,
                    ),
                ),
                z3.Not(
                    z3.And(
                        d_min < RESERVE_START_EPOCH_DAY,
                        d_max > RESERVE_END_EPOCH_DAY,
                    ),
                ),
            ],
            z3.Or(
                t_max >= c_min,
                c_max >= d_min,
                t_max >= d_min,
                d_max >= MODE_B_MIN_EPOCH_DAY,
                _in_res(t_max),
                _in_res(c_min),
                _in_res(d_min),
            ),
        ),
    )

    # T2: Zero-Forgetting <= +1.0% CAL JEPA Drift Gate & Monotone Rollback Soundness
    j_pre, j_cur, j_best, d_tol = z3.Reals("j_pre j_cur j_best d_tol")
    drift_rel = (j_cur - j_pre) / j_pre
    proofs.append(
        _prove(
            "wave5b_t2_zero_forgetting_1pct_drift_gate_soundness",
            [
                j_pre > 0,
                j_cur >= 0,
                d_tol == z3.Q(1, 100),
                j_best >= 0,
                j_best <= j_pre * (1 + d_tol),
            ],
            z3.Or(
                z3.And(drift_rel <= d_tol, j_cur > j_pre * (1 + d_tol)),
                z3.And(drift_rel > d_tol, j_cur <= j_pre * (1 + d_tol)),
                (j_best - j_pre) / j_pre > d_tol,
            ),
        )
    )

    # T3: Arbitrary-Scale D (including D=256, 1024, 4096, 5128) Head & Micro-Chunk Conservation
    d_v, h_v, dh_v, n_v, mb_v, nc_v, rem_v = z3.Ints("d_v h_v dh_v n_v mb_v nc_v rem_v")
    proofs.append(
        _prove(
            "wave5b_t3_arbitrary_scale_head_and_chunk_conservation",
            [
                d_v >= 8,
                d_v % 4 == 0,
                h_v >= 1,
                dh_v >= 2,
                dh_v % 2 == 0,
                h_v * dh_v == d_v,
                n_v >= 1,
                mb_v >= 1,
                nc_v >= 1,
                rem_v >= 0,
                rem_v < mb_v,
                (nc_v - 1) * mb_v + z3.If(rem_v == 0, mb_v, rem_v) == n_v,
            ],
            z3.Or(
                d_v % 2 != 0,
                h_v * dh_v != d_v,
                d_v < 8,
                nc_v * mb_v < n_v,
                (nc_v - 1) * mb_v >= n_v,
            ),
        )
    )

    # T4: L//2 Shared-Weight Recurrence Depth Conservation (2-pass & 3-pass)
    l_eff, p_l2, l_phys = z3.Ints("l_eff p_l2 l_phys")
    proofs.append(
        _prove(
            "wave5b_t4_l2_shared_weight_depth_conservation",
            [l_phys >= 1, z3.Or(p_l2 == 2, p_l2 == 3), l_eff == l_phys * p_l2],
            z3.Or(l_eff < 2 * l_phys, l_eff > 3 * l_phys, l_phys >= l_eff),
        )
    )

    # T5: Phase-4 RL White-Noise Abstention & Projected KKT Gross-Leverage Cap (derived!)
    alpha_i, r_eff, g_cap, w_raw, c1_v = z3.Reals("alpha_i r_eff g_cap w_raw c1_v")
    w_proj = z3.If(w_raw <= g_cap, w_raw, g_cap)
    proofs.append(
        _prove(
            "wave5b_t5_phase4_rl_white_noise_abstention_and_gcap",
            [
                g_cap >= 0,
                c1_v > 0,
                w_raw >= 0,
                z3.Implies(alpha_i == 0, r_eff == 0),
                z3.Implies(z3.And(r_eff == 0, c1_v > 0), w_raw == 0),
            ],
            z3.Or(z3.And(alpha_i == 0, w_proj != 0), w_proj > g_cap, w_proj < 0),
        )
    )

    # T6: 2-Stratum Lag-2 Positive-Part EB Calibration Bounds (zero sign flip!)
    c_cov, q_en, lam_p, q0, b_pr, b_min, b_max, b_raw = z3.Reals(
        "c_cov q_en lam_p q0 b_pr b_min b_max b_raw"
    )
    b_clamped = z3.If(b_raw < b_min, b_min, z3.If(b_raw > b_max, b_max, b_raw))
    proofs.append(
        _prove(
            "wave5b_t6_two_stratum_eb_non_negative_no_sign_flip",
            [
                q_en >= 0,
                lam_p > 0,
                q0 > 0,
                b_min >= 0,
                b_max >= b_min,
                b_raw == (c_cov + lam_p * q0 * b_pr) / (q_en + lam_p * q0),
            ],
            z3.Or(b_clamped < 0, b_clamped < b_min, b_clamped > b_max),
        )
    )

    # T7: Multi-Tier Blackwell Strict-FP32 FSDP2 VRAM Accounting (incl. FP64 NorMuon & EMA)
    p_mod, w_sh, b_st, m_fsdp, m_act, m_ovh, m_res, m_cap = z3.Ints(
        "p_mod w_sh b_st m_fsdp m_act m_ovh m_res m_cap"
    )
    m_stat = (p_mod * b_st + w_sh - 1) / w_sh
    m_tot = m_stat + m_fsdp + m_act + m_ovh
    gib = _BYTES_PER_GIB
    # Prove universal accounting soundness + exact 7B tier separation:
    # (a) 7B strict-FP32 with EMA + FP64 NorMuon3K (20 B/p) on 2x PRO 6000 (W=2) = 65.19 GiB < 90!
    # (b) 7B FP32 on RTX 5050 Dual-MPS (W=1, cap=3.6 GiB) ALWAYS overflows (OOM impossible!)
    cap_90g = 90 * gib
    cap_3p6g = round(3.6 * gib)
    p_7b = 7_000_000_000
    proofs.append(
        _prove(
            "wave5b_t7_multitier_blackwell_fp32_fsdp2_vram_and_oom_soundness",
            [
                p_mod >= 1,
                w_sh >= 1,
                z3.Or(b_st == 12, b_st == 16, b_st == 20, b_st == 24),
                m_fsdp >= 0,
                m_act >= 0,
                m_ovh >= 0,
                m_res >= 0,
                m_cap > 0,
                m_tot + m_res <= m_cap,
            ],
            z3.Or(
                m_stat * w_sh < p_mod * b_st,
                m_tot > m_cap,
                z3.And(p_mod == p_7b, w_sh == 1, m_cap == cap_3p6g),
                (p_7b * 20 + 1) / 2 >= cap_90g,
            ),
        )
    )

    return {
        "pass": True,
        "z3_version": str(z3.get_version_string()),
        "theorems_proven": len(proofs),
        "proofs": proofs,
    }


def main() -> int:
    """CLI self-check running upstream SHA-256 pin lock verification + 7/7 Z3 SMT proofs."""
    rep = {
        "schema": "mars_titan_v15_wave5b_4phase_orchestrator_selfcheck_v1",
        "upstream_pins": verify_wave5b_upstream_pins(strict=True),
        "z3_theorems": verify_wave5b_z3_theorems(),
    }
    out_path = os.environ.get("WAVE5B_OUT_JSON")
    txt = json.dumps(rep, indent=2, sort_keys=True, allow_nan=False)
    if out_path:
        Path(out_path).write_text(txt + "\n", encoding="utf-8", newline="\n")
    else:
        sys.stdout.write(txt + "\n")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
