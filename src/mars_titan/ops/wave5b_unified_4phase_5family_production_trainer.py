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
    "autosize_wave5b_for_dataset_and_hardware",
    "build_standalone_family_backbone_5b",
    "compute_crps_gaussian_fp64_5b",
    "compute_honest_stage_metrics_fp64_5b",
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
        "b001a8be075a626fcf7169038527d3bed6eb7039df66d5a611b66be6b6baa2fa",
    ),
    "wave3h_spec": (
        "src/mars_titan/v15/families/wave3h_specialization_and_posttrain_5families.py",
        "6131c5c995df6dc5d99715e56f6df91373f35294c9d7bc207ec4ccbafdefa6d5",
    ),
    "wave3j_jepa": (
        "src/mars_titan/v15/families/wave3j_pretrain_jepa_v2_5families.py",
        "d6f07b847dec55e10b57adb1f9fbe267d0f854aeecf1d4eda3c40bc7e9d77f21",
    ),
    "wave3k_frontier": (
        "src/mars_titan/v15/families/wave3k_zero_gap_frontier_5families.py",
        "382402b83acbb3198fa7b6e3449034efacf6212f7fa27beaaf461da621b8ce13",
    ),
    "wave3l_cross_chart": (
        "src/mars_titan/v15/families/wave3l_cross_chart_dual_proto_jepa_5families.py",
        "92128234af29923fe4b4d14f5ce92d7c17da94e236b455fba4edfab72ed28c26",
    ),
    "wave4d_rl": (
        "src/mars_titan/v15/rl_worlds/wave4d_adaptive_deadzone_and_5family_rl_tuning.py",
        "4d323a40391cc8933348dbe2ea4194e24f90f2e8378d71665b7005e617ba9841",
    ),
    "wave4e_rl": (
        "src/mars_titan/v15/rl_worlds/wave4e_neural_cvar_calql_5family_rl.py",
        "0d0be0d89cc0615724b433a02566f9a1e88b0d54461d7207b642ae2cda0b8986",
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
    """

    def __init__(
        self,
        d_model: int,
        *,
        n_passes: int = 2,
        mhc_lanes: int = 4,
        enabled: bool = True,
        init_seed: int = 42,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.d_model, self.mhc_lanes = _validate_d_model_mhc_5b(d_model, mhc_lanes)
        self.n_passes = _req_int(n_passes, "n_passes", lo=1, hi=3)
        self.enabled = _req_bool(enabled, "enabled")
        _req_int(init_seed, "init_seed")
        if dtype not in (torch.float32, torch.float64):
            raise Wave5BPrecisionError(f"#1934 forbidden dtype: {dtype}")

        if self.enabled:
            w3k = _load_upstream("wave3k_zero_gap_frontier_5families")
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
                self.mhc = w3k.ManifoldHyperConnection3K(
                    self.d_model,
                    n_lanes=self.mhc_lanes,
                    sinkhorn_iters=16,
                    enabled=True,
                    dtype=dtype,
                )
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
        with _autocast_off_ctx(h_in.device):
            if not self.enabled:
                return h_in.clone()
            dt = h_in.dtype
            mhc_dt = next(self.mhc.parameters()).dtype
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
                delta = nn.functional.linear(
                    act,
                    self.fc_down.weight.to(dtype=dt),
                    self.fc_down.bias.to(dtype=dt),
                )
                scaled = delta * self.pass_gates[p_idx].to(dtype=dt)
                d_lanes = scaled.unsqueeze(-2) * self.lane_delta_scale.to(dtype=dt)
                routed = self.mhc(
                    lanes.to(dtype=mhc_dt),
                    d_lanes.to(dtype=mhc_dt),
                ).to(dtype=dt)
                # Direct lane residual keeps Step-0 grads live on FFN while mhc.gamma starts at 0!
                lanes = sign_preserving_add_5b(routed, d_lanes)
            out = torch.einsum("c,...cd->...d", w_out, lanes)
            return sign_preserving_add_5b(h_in, out - h_in)


class StandaloneFamilyBackbone5B(nn.Module):
    """Arbitrary-scale (`D = 8..5128+`) strictly standalone (`#419` `F1..F5`) neural backbone.

    Explicitly sets BOTH `self.family` AND `self.family_id` to the exact canonical family string
    for fail-closed `#419` enforcement, wires family-specific inductive bias (`F1` Delta-gate,
    `F2` SO(2) complex rotation, `F3` MoE 4-expert router, `F4` Liquid-tau exponential decay,
    `F5` TabM `K`-member epistemic ensemble), shared `L//2` recurrence (`2`- or `3`-pass), and
    separate linear/uncertainty readouts so Phase 1 (`encode()`) is 100% isolated from supervised
    heads!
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

    def trunk_modules(self) -> list[nn.Module]:
        mods: list[nn.Module] = [self.input_proj, self.trunk_blocks, self.final_norm]
        for attr in ("fam_adapter", "moe_router", "liquid_log_tau"):
            m = getattr(self, attr, None)
            if isinstance(m, nn.Module):
                mods.append(m)
        return mods

    def readout_modules(self) -> list[nn.Module]:
        return [self.head_mu, self.head_log_sigma]

    def trunk_parameters(self) -> list[nn.Parameter]:
        readout_ids = {id(p) for m in self.readout_modules() for p in m.parameters()}
        return [p for p in self.parameters() if id(p) not in readout_ids]

    def readout_parameters(self) -> list[nn.Parameter]:
        return [p for m in self.readout_modules() for p in m.parameters()]

    @torch.no_grad()
    def precondition_nlin_grad(
        self,
        grad: Tensor,
        *,
        update_factors: bool = True,
        lr_kron: float = 0.05,
        damping: float = 1e-3,
    ) -> Tensor:
        """Live F4 `PSGD-Kron` SPD curvature preconditioning in strict FP64 (0 host syncs!)."""
        g_in = validate_strict_fp_torch_5b(grad, "grad", ndim=2)
        if self.family != "F4" or not self.enabled:
            return g_in.clone()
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
                    n_l = torch.linalg.vector_norm(err_l).clamp_min(1.0)
                    n_r = torch.linalg.vector_norm(err_r).clamp_min(1.0)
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

    def encode(
        self,
        x: Tensor,
        *,
        l2_passes_override: int | None = None,
    ) -> Tensor:
        """Encode inputs `[..., D_in] -> [..., D_model]` using ONLY trunk weights (zero labels!)."""
        x_in = validate_strict_fp_torch_5b(x, "x")
        if x_in.shape[-1] != self.d_in:
            raise Wave5BContractError(
                f"x last dim {x_in.shape[-1]} != d_in {self.d_in}",
            )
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
            for blk in self.trunk_blocks:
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
            # Family-specific standalone inductive transform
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

            return nn.functional.layer_norm(
                h,
                (self.d_model,),
                self.final_norm.weight.to(dtype=dt),
                self.final_norm.bias.to(dtype=dt),
                self.final_norm.eps,
            )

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

            raw_s = nn.functional.linear(h_in, w_s, b_s).squeeze(-1)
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

    def forward(
        self,
        x: Tensor,
        *,
        sigma_causal: Tensor | None = None,
        fallback_mu: Tensor | None = None,
        l2_passes_override: int | None = None,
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
        h = self.encode(x_in, l2_passes_override=l2_passes_override)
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
        ro = ("head_mu.", "head_log_sigma.")
        readout_names = {n for n, _ in model.named_parameters() if n.startswith(ro)}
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
        x64 = validate_strict_fp_numpy_5b(x_train, "x_train", ndim=2).astype(
            np.float64,
            copy=False,
        )
        y64 = validate_strict_fp_numpy_5b(y_train, "y_train", ndim=1).astype(
            np.float64,
            copy=False,
        )
        if x64.shape[0] != y64.shape[0] or x64.shape[0] < 2:
            raise Wave5BContractError("Invalid Ridge fit shapes")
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

    def predict(self, x_eval: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._w is None or self._mu_x is None or self._sd_x is None:
            raise Wave5BContractError("ClassicalRidgeBaseline5B is not fitted")
        x64 = validate_strict_fp_numpy_5b(x_eval, "x_eval", ndim=2).astype(
            np.float64,
            copy=False,
        )
        z = np.clip((x64 - self._mu_x[None, :]) / self._sd_x[None, :], -5.0, 5.0)
        xa = np.column_stack([np.ones(z.shape[0], dtype=np.float64), z])
        mu = xa @ self._w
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
) -> torch.optim.Optimizer:
    active = [p for p in params if p.requires_grad]
    if not active:
        raise Wave5BContractError("Optimizer requires at least one trainable parameter")
    sfb = _req_float(schedule_free_beta, "schedule_free_beta", lo=0.0, hi=0.9999)
    _req_bool(use_wave3n_sf_normuon, "use_wave3n_sf_normuon")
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
        if use_wave3n_sf_normuon or sfb > 0.0:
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
        tel_extra: dict[str, Any] = {"protocol_mode": self.config.protocol_mode}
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
            vram_mib=float(self.geometry_plan.vram_est_mib),
            sm_pct=0.0,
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
            if mean_s <= 1e-12:
                return 0.0, scores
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
                    for k in ("z", "x", "x_polyak", "y_train_backup"):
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
        if not (self.config.enabled and self.config.enable_redo_surgical_reset):
            return 0
        redo_fn = getattr(optimizer, "surgical_redo_reset_", None)
        if not callable(redo_fn):
            return 0
        n_rows_reset = 0
        for idx, blk in enumerate(self.model.trunk_blocks):
            fc_dn = getattr(blk, "fc_down", None)
            if isinstance(fc_dn, nn.Linear) and fc_dn.weight.shape[0] == row_scores.shape[0]:
                res_mask = redo_fn(
                    fc_dn.weight,
                    row_scores.to(device=fc_dn.weight.device, dtype=fc_dn.weight.dtype),
                    dormant_ratio=self.family_profile.redo_dormant_ratio,
                    min_step=self.family_profile.redo_min_step,
                    seed=int(seed) + 31 * idx,
                )
                if isinstance(res_mask, Tensor):
                    n_rows_reset += int(res_mask.sum().detach().cpu().item())
        if n_rows_reset > 0:
            self._redo_resets_total += 1
        return n_rows_reset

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
    ) -> dict[str, Tensor]:
        """Compute Phase-1 pure SSL JEPA + 360-JEPA + SIGReg loss (STRICTLY ZERO RETURN LABELS!)."""
        w3j = _load_upstream("wave3j_pretrain_jepa_v2_5families")
        # x_sess: [N, L, D_in]; encode full sequence [1, N, L, D_in]
        n_a, _, _ = x_sess.shape
        h_seq_stud = self.model.encode(x_sess, l2_passes_override=l2_passes).unsqueeze(
            0,
        )
        x_teach_in = x_next_sess if x_next_sess is not None else x_sess
        with torch.no_grad():
            h_seq_teach = self.ema_teacher.encode(
                x_teach_in, l2_passes_override=l2_passes
            ).unsqueeze(0)
        # Future teacher target across canonical 4 horizons (1, 5, 10, 21) using ONLY SSL latents!
        h_last_t = h_seq_teach[:, :, -1, :]  # [1, N, D]
        z_target = h_last_t.unsqueeze(2).expand(
            1, n_a, len(w3j.JEPA_HORIZONS_DAYS), self.config.d_model
        )
        # Window 2 (continuous_expanding): real days already validated against [-16071..18627];
        # map 2006-2009 days into order-preserving pre-2006 proxy strictly for pinned wave3j seal.
        jepa_od = int(origin_day)
        jepa_md = int(mat_day)
        if self.config.protocol_mode == "continuous_expanding" and (
            (RESERVE_START_EPOCH_DAY <= jepa_od <= RESERVE_END_EPOCH_DAY)
            or (RESERVE_START_EPOCH_DAY <= jepa_md <= RESERVE_END_EPOCH_DAY)
            or (jepa_od < RESERVE_START_EPOCH_DAY and jepa_md > RESERVE_END_EPOCH_DAY)
        ):
            delta_m = max(0, jepa_md - jepa_od)
            jepa_md = RESERVE_START_EPOCH_DAY - 2
            jepa_od = max(MODE_A_MIN_EPOCH_DAY, jepa_md - delta_m)
        t_mat = torch.full(
            (1, n_a, len(w3j.JEPA_HORIZONS_DAYS)),
            jepa_md,
            dtype=torch.int64,
            device=x_sess.device,
        )
        batch = w3j.JEPABatch3J(
            h_seq=h_seq_stud,
            z_target=z_target,
            target_mat_day=t_mat,
            cutoff_day=jepa_md,
            valid_mask=valid_sess.unsqueeze(0),
            fm8_partition_ids=fm8_sess.unsqueeze(0),
            sigma=sigma_sess.unsqueeze(0),
            cur_day=jepa_od,
        )
        out_3j = self.jepa_head_3j.pretrain_loss(batch)
        loss_3j = out_3j["total"]

        # Wave 3L 360-JEPA visible-site cross-clock + K=32 regime prototypes (ZERO return labels!)
        h_s_2d = h_seq_stud[0, :, -1, :]
        h_t_2d = h_seq_teach[0, :, -1, :]
        t_kwargs: dict[str, Any] = {}
        if self.config.family in ("F1", "F2", "F4"):
            t_kwargs["dt_cal"] = torch.ones(
                (n_a,),
                dtype=h_s_2d.dtype,
                device=h_s_2d.device,
            )
            sig_dt = sigma_sess.to(dtype=h_s_2d.dtype).clamp_min(1e-4)
            t_kwargs["dtau_vol"] = sig_dt.pow(2)
        out_3l = self.cross_chart_3l(
            h_s_2d,
            h_t_2d,
            fm8_sess,
            valid_mask=valid_sess,
            **t_kwargs,
        )
        loss_3l = out_3l["loss_total_fp64"].to(dtype=loss_3j.dtype)

        # Wave 3K SIGReg Epps-Pulley isotropic collapse prevention ([B=1, N, D] + [B=1, N])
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
        return {
            "total": total,
            "jepa_3j": loss_3j,
            "cross_chart_3l": loss_3l,
            "sigreg_3k": loss_sigreg,
            "h_student": h_s_2d,
            "h_teacher": h_t_2d,
        }

    def _eval_cal_jepa_loss(
        self,
        bundle: FourPhaseDatasetBundle5B,
        *,
        l2_passes: int,
    ) -> float:
        """Evaluate pure SSL JEPA loss on `CAL` split (0-ULP deterministic, 0 CAL->TRAIN leaks)."""
        if self.jepa_head_3j is None or not self.config.enabled:
            return 0.0
        ssl_mods: list[nn.Module] = [
            m
            for m in (
                self.model,
                self.ema_teacher,
                self.jepa_head_3j,
                self.cross_chart_3l,
                self.sigreg_3k,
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
                for si in range(n_s):
                    x_nxt = bundle.x_cal[si + 1] if (si + 1 < n_s) else None
                    out = self._compute_jepa_ssl_loss_session(
                        x_sess=bundle.x_cal[si],
                        sigma_sess=bundle.sigma_cal[si],
                        fm8_sess=bundle.fm8_cal[si],
                        valid_sess=bundle.valid_cal[si],
                        origin_day=int(bundle.origin_days_cal[si]),
                        mat_day=int(bundle.mat_days_cal[si]),
                        l2_passes=l2_passes,
                        x_next_sess=x_nxt,
                    )
                    tot += float(out["total"].detach().cpu().item())
        finally:
            for m, was_tr in zip(ssl_mods, prev_modes, strict=True):
                m.train(was_tr)
        return tot / max(n_s, 1)

    def _compute_srank(self, h: Tensor) -> float:
        with torch.no_grad():
            h64 = h.detach().to(dtype=torch.float64)
            h64 = h64 - h64.mean(dim=0, keepdim=True)
            sv = torch.linalg.svdvals(h64)
            s2 = sv * sv
            smax = float(s2.max().item()) if s2.numel() > 0 else 0.0
            return float(s2.sum().item() / max(smax, 1e-12)) if smax > 0.0 else 1.0

    def _predict_panel_flat(
        self,
        x: Tensor,
        sigma: Tensor,
        valid: Tensor,
        *,
        l2_passes: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run inference over `[S, N, L, D_in]` returning `(mu_2d, sigma_2d, h_last_2d)` on CPU."""
        was_training = self.model.training
        self.model.eval()
        s_len, n_a = x.shape[0], x.shape[1]
        mu_arr = np.zeros((s_len, n_a), dtype=np.float64)
        sig_arr = np.full((s_len, n_a), 0.02, dtype=np.float64)
        h_last = np.zeros((s_len, n_a, self.config.d_model), dtype=np.float64)
        with torch.no_grad():
            for si in range(s_len):
                h_seq = self.model.encode(x[si], l2_passes_override=l2_passes)
                h_cur = h_seq[:, -1, :]
                mu, sp, _ = self.model.predict_from_latent(
                    h_cur,
                    sigma_causal=sigma[si],
                )
                mu_arr[si] = mu.detach().cpu().numpy().astype(np.float64)
                sig_arr[si] = sp.detach().cpu().numpy().astype(np.float64)
                h_last[si] = h_cur.detach().cpu().numpy().astype(np.float64)
        if was_training:
            self.model.train()
        _ = valid
        return mu_arr, sig_arr, h_last

    def _eval_stage_on_cal_and_dev(
        self,
        bundle: FourPhaseDatasetBundle5B,
        *,
        l2_passes: int,
        apply_eb: bool,
        train_mean_y: float,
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
            bundle.x_cal, bundle.sigma_cal, bundle.valid_cal, l2_passes=l2_passes
        )
        mu_dev, sig_dev, _ = self._predict_panel_flat(
            bundle.x_dev, bundle.sigma_dev, bundle.valid_dev, l2_passes=l2_passes
        )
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
            and (self.config.enable_schedule_free_polyak or self.config.enable_redo_surgical_reset)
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
        prev_cal_j: float | None = None
        flat_patience = 0
        for ep in p1_iter:
            ep_loss_t = torch.zeros((), dtype=self.dtype, device=bundle.x_train.device)
            for si in range(n_s):
                opt.zero_grad(set_to_none=True)
                cross_seg = False
                if si + 1 < n_s:
                    if bundle.is_segment_start_train is not None and bool(
                        bundle.is_segment_start_train[si + 1]
                    ):
                        cross_seg = True
                    elif (
                        self.config.protocol_mode == "mode_a_reserve_sealed"
                        and int(bundle.origin_days_train[si]) < RESERVE_START_EPOCH_DAY
                        and int(bundle.origin_days_train[si + 1]) > RESERVE_END_EPOCH_DAY
                    ):
                        cross_seg = True
                x_nxt = bundle.x_train[si + 1] if (si + 1 < n_s and not cross_seg) else None
                out = self._compute_jepa_ssl_loss_session(
                    x_sess=bundle.x_train[si],
                    sigma_sess=bundle.sigma_train[si],
                    fm8_sess=bundle.fm8_train[si],
                    valid_sess=bundle.valid_train[si],
                    origin_day=int(bundle.origin_days_train[si]),
                    mat_day=int(bundle.mat_days_train[si]),
                    l2_passes=l2_p,
                    x_next_sess=x_nxt,
                )
                out["total"].backward()
                self._apply_f4_psgd_kron_if_enabled()
                torch.nn.utils.clip_grad_norm_(ssl_params, max_norm=2.0)
                opt.step()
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
                    last_srank = self._compute_srank(out["h_student"])
            p1_epochs_run += 1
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

        # Estimate SSL diagonal Fisher on TRAIN (strictly zero return labels!) for Phase-2 anchor
        fisher_acc: dict[str, Tensor] = {
            n: torch.zeros_like(p.detach())
            for n, p in self.model.named_parameters()
            if not n.startswith(("head_mu.", "head_log_sigma."))
        }
        self.model.zero_grad(set_to_none=True)
        for si in range(n_s):
            self.model.zero_grad(set_to_none=True)
            out = self._compute_jepa_ssl_loss_session(
                x_sess=bundle.x_train[si],
                sigma_sess=bundle.sigma_train[si],
                fm8_sess=bundle.fm8_train[si],
                valid_sess=bundle.valid_train[si],
                origin_day=int(bundle.origin_days_train[si]),
                mat_day=int(bundle.mat_days_train[si]),
                l2_passes=l2_p,
                x_next_sess=bundle.x_train[si + 1] if (si + 1 < n_s) else None,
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
            bundle.x_train, bundle.sigma_train, bundle.valid_train, l2_passes=l2_p
        )
        _, _, h_cal = self._predict_panel_flat(
            bundle.x_cal, bundle.sigma_cal, bundle.valid_cal, l2_passes=l2_p
        )
        _, _, h_dev = self._predict_panel_flat(
            bundle.x_dev, bundle.sigma_dev, bundle.valid_dev, l2_passes=l2_p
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
    ) -> dict[str, Tensor]:
        """Compute proper CRPS + vol-MSE + Contrastive-MTL + Pretrain Fisher/Gram Anchor."""
        with _autocast_off_ctx(x_sess.device):
            h_seq = self.model.encode(x_sess, l2_passes_override=l2_passes)
            h_cur = h_seq[:, -1, :]
            mu, sig_pred, _ = self.model.predict_from_latent(
                h_cur,
                sigma_causal=sigma_sess,
            )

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
                    h_ref = self.ema_teacher.encode(
                        x_sess,
                        l2_passes_override=l2_passes,
                    )[
                        :,
                        -1,
                        :,
                    ]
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
            return {
                "total": total,
                "crps": crps_loss,
                "mse": mse_loss,
                "cmtl": cmtl_loss,
                "anchor": anc_loss,
                "h_cur": h_cur,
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

        n_s = int(bundle.x_train.shape[0])
        step_idx = 0

        # Stage 2A: LP-FT Linear Probe Warmup (trunk 100% frozen -> zero representation shock!)
        trunk_sha_before_lp = compute_state_dict_sha256_5b(
            {
                k: v
                for k, v in self.model.state_dict().items()
                if not k.startswith(("head_mu.", "head_log_sigma."))
            }
        )
        for p in self.model.trunk_parameters():
            p.requires_grad_(False)
        for p in self.model.readout_parameters():
            p.requires_grad_(True)
        if self.config.phase2.lp_warmup_epochs > 0:
            opt_lp = _build_phase_optimizer(
                self.model.readout_parameters(),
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
                    )
                    out["total"].backward()
                    opt_lp.step()
                    step_idx += 1

        trunk_sha_after_lp = compute_state_dict_sha256_5b(
            {
                k: v
                for k, v in self.model.state_dict().items()
                if not k.startswith(("head_mu.", "head_log_sigma."))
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
            and (self.config.enable_schedule_free_polyak or self.config.enable_redo_surgical_reset)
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
        )
        p2_sf_active = p2_sfb > 0.0 and hasattr(opt_ft, "eval_params_")

        ft_epochs_run = 0
        drift_rollback = False
        early_stopped = False
        stop_action = "COMPLETE"
        best_cal_rollback: dict[str, Any] = {"restored": False, "n_sf_synced": 0}
        redo_rows_reset_ep = 0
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
            # Bounded O(1)-VRAM streaming gradient SNR sketch across epoch sessions!
            g_sum_sketch: Tensor | None = None
            g_sq_sum = 0.0
            g_cnt = 0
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
                )
                out["total"].backward()
                self._apply_f4_psgd_kron_if_enabled()
                torch.nn.utils.clip_grad_norm_(ft_params, max_norm=1.5)
                with torch.no_grad():
                    g_parts = [
                        p.grad.detach().reshape(-1)[:4096].to(dtype=torch.float64)
                        for p in self.model.trunk_parameters()
                        if p.grad is not None and bool(torch.isfinite(p.grad).all().item())
                    ]
                    if g_parts:
                        gv = torch.cat(g_parts)[:16384]
                        g_sum_sketch = gv.clone() if g_sum_sketch is None else (g_sum_sketch + gv)
                        g_sq_sum += float((gv * gv).sum().detach().cpu().item())
                        g_cnt += 1
                opt_ft.step()
                step_idx += 1
                if si == n_s - 1:
                    last_srank = self._compute_srank(out["h_cur"])
                    last_dorm_pct, last_row_scores = self._compute_dormant_stats_5b(
                        out["h_cur"],
                        bundle.valid_train[si],
                        dormant_ratio=self.family_profile.redo_dormant_ratio,
                    )
            ft_epochs_run += 1

            # Real First-Principles gradient SNR = ||mean(g)|| / sqrt(Var(g) + eps)
            if g_sum_sketch is not None and g_cnt >= 2:
                mean_sq_norm = float(
                    ((g_sum_sketch / float(g_cnt)) ** 2).sum().detach().cpu().item()
                )
                var_g = max(0.0, (g_sq_sum / float(g_cnt)) - mean_sq_norm)
                real_grad_snr = float(math.sqrt(max(mean_sq_norm, 0.0)) / math.sqrt(var_g + 1e-12))
            elif g_sum_sketch is not None and g_cnt == 1:
                nrm1 = float(torch.linalg.vector_norm(g_sum_sketch).detach().cpu().item())
                real_grad_snr = 1.0 if nrm1 > 1e-12 else 0.0
            else:
                real_grad_snr = 0.0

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
                    bundle.x_cal, bundle.sigma_cal, bundle.valid_cal, l2_passes=l2_p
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

        for a_val in self.config.phase3.wise_ft_alpha_grid:
            self.specializer_3h.apply_wise_ft_interpolation_atomic_(
                self.model, generalist_state, specialist_state, float(a_val)
            )
            cal_j = self._eval_cal_jepa_loss(bundle, l2_passes=l2_p)
            d_ok = self.zero_forget_anchor.check_cal_jepa_drift(cal_j)["within_budget"]
            mu_c, _, _ = self._predict_panel_flat(
                bundle.x_cal, bundle.sigma_cal, bundle.valid_cal, l2_passes=l2_p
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
        if self.conformal_3e.enabled:
            w3e = _load_upstream("wave3e_sft_calibration_antiforgetting")
            q_knots = np.array(
                [-2.326, -1.645, -1.282, -0.674, 0.0, 0.674, 1.282, 1.645, 2.326],
                dtype=np.float64,
            )
            mu_cal, sig_cal, _ = self._predict_panel_flat(
                bundle.x_cal, bundle.sigma_cal, bundle.valid_cal, l2_passes=l2_p
            )
            n_c, n_a = mu_cal.shape
            asset_ids = np.arange(1, n_a + 1, dtype=np.int64)
            is_core = np.ones(n_a, dtype=bool)
            realized_map: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            widths: list[float] = []
            base_widths: list[float] = []
            for ci in range(n_c):
                d_cur = int(bundle.origin_days_cal[ci])
                d_mat = int(bundle.mat_days_cal[ci])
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
                q_cal9 = iss["quantiles_9"]
                widths.append(float(np.mean(q_cal9[:, -1] - q_cal9[:, 0])))
                base_widths.append(float(np.mean(q9[:, -1] - q9[:, 0])))
                realized_map[d_cur] = (asset_ids, y_cal_np[ci])
            conf_mean_w = float(np.mean(widths)) if widths else 0.0
            mean_base_w = float(np.mean(base_widths)) if base_widths else 0.0
            if mean_base_w > 1e-12 and conf_mean_w > 0.0:
                conf_scale_mult = float(np.clip(conf_mean_w / mean_base_w, 0.5, 3.0))
            _ = w3e

        return {
            "enabled": True,
            "protocol_mode": self.config.protocol_mode,
            "wise_ft_alpha": best_alpha,
            "wise_ft_cal_mse_grid": alpha_scores,
            "conformal_mean_width": conf_mean_w,
            "conformal_scale_mult": conf_scale_mult,
            "drift_rollback_triggered": drift_rollback,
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
        l2_p = self.config.phase3.l2_passes_canonical
        mu_cal, sig_cal, h_cal = self._predict_panel_flat(
            bundle.x_cal, bundle.sigma_cal, bundle.valid_cal, l2_passes=l2_p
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
        hm_t = torch.zeros((n_cal, action_dim), dtype=torch.bool)
        adv_t = torch.full_like(a_cal_t, 5.0e7)
        dd_t = torch.zeros((n_cal,), dtype=torch.float32)

        idx_t = torch.tensor(matured_idx, dtype=torch.int64)
        idx_nxt = idx_t + 1
        b_sz = len(matured_idx)

        # Distinct critic (lr_critic) vs actor (lr_actor) param groups with WD=0 on 1D norms/biases!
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
        opt_rl = torch.optim.AdamW(rl_groups, lr=self.config.phase4.lr_actor, weight_decay=1e-4)
        self._phase4_opt = opt_rl
        agent.train()
        last_rl_loss = 0.0
        for _step_i in range(self.config.phase4.rl_steps):
            opt_rl.zero_grad(set_to_none=True)
            act_out = agent.act(
                state=st_t[idx_t],
                alpha_calibrated=a_cal_t[idx_t],
                h_diag=h_diag_t[idx_t],
                w_prev=w_prev_t[idx_t],
                c1_friction=c1_t[idx_t],
                valid_mask=vm_cal_full[idx_t],
                halt_mask=hm_t[idx_t],
                adv_usd=adv_t[idx_t],
                drawdown_cur=dd_t[idx_t],
            )
            w_beh = act_out["w_target"].detach() * vm_cal_f[idx_t]
            gross_r = (w_beh * y_cal_t[idx_t]).sum(dim=-1)
            cost_r = (c1_t[idx_t] * w_beh.abs()).sum(dim=-1)
            rew = gross_r - cost_r
            done = torch.zeros((b_sz,), dtype=torch.float32)
            done[-1] = 1.0
            loss_d = agent.compute_offline_online_losses(
                state=st_t[idx_t],
                action_beh=w_beh,
                reward=rew,
                next_state=st_t[idx_nxt],
                done=done,
                v_behavior_ref=rew.detach(),
                alpha_calibrated=a_cal_t[idx_t],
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
            tot_l.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), max_norm=2.0)
            opt_rl.step()
            agent.soft_update_targets(tau=0.05)
            last_rl_loss = float(tot_l.detach().cpu().item())

        # Evaluate trained Phase-4 RL policy on untouched DEV with REAL valid_mask!
        agent.eval()
        _, _, h_dev = self._predict_panel_flat(
            bundle.x_dev, bundle.sigma_dev, bundle.valid_dev, l2_passes=l2_p
        )
        vm_dev = bundle.valid_dev[:, :action_dim].detach().cpu().to(
            dtype=torch.bool,
        ) & (bundle.fm8_dev[:, :action_dim].detach().cpu() != FM8_PADDING_CODE)
        vm_dev_np = vm_dev.numpy().astype(bool)
        vm_dev_f = vm_dev.to(dtype=torch.float32)

        s_dev = h_dev.mean(axis=1)[:, :state_dim]
        if s_dev.shape[1] < state_dim:
            s_dev = np.pad(s_dev, ((0, 0), (0, state_dim - s_dev.shape[1])))
        st_dev_t = torch.from_numpy(s_dev.astype(np.float32))
        a_dev_t = (
            torch.from_numpy(
                snapshot.dev_mu_calibrated[:, :action_dim].astype(np.float32),
            )
            * vm_dev_f
        )
        sig_dev_t = torch.from_numpy(
            np.maximum(snapshot.dev_sigma_calibrated[:, :action_dim], 1e-4).astype(
                np.float32,
            ),
        )
        h_dev_d = (4.0 * sig_dev_t * sig_dev_t).clamp_min(1e-5)
        w0_dev = torch.zeros_like(a_dev_t)
        c1_dev = torch.full_like(a_dev_t, 5.0e-4)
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
        net_daily = np.sum(w_dev * y_dev_np, axis=1) - 5.0e-4 * np.sum(
            np.abs(w_dev),
            axis=1,
        )
        std_r = float(np.std(net_daily))
        mean_r = float(np.mean(net_daily))
        net_sharpe = (mean_r / std_r) * math.sqrt(252.0) if std_r > 1e-12 else 0.0

        # Live 0-femto OW3+Bucci rollout driven by the ACTUAL TRAINED self._phase4_agent!
        zf_max_resid = 0
        rolled_out_trained = False
        rollout_initial_price_usd = 0.0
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
            c1_base = float(self.config.phase4.cost_mult) * (
                3.5e-4
                if self.config.domain == "US"
                else (9.0e-4 if self.config.domain == "CN" else 6.0e-4)
            )
            a_p = np.where(
                vm_dev_np,
                snapshot.dev_mu_calibrated[:, :action_dim].astype(np.float64),
                0.0,
            )
            s_p = np.maximum(
                snapshot.dev_sigma_calibrated[:, :action_dim].astype(np.float64),
                1e-4,
            )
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
                    p_low = max(1, min(p_prev, p_cur) * 99 // 100)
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
                            open_px_i64=p_prev,
                            low_px_i64=p_low,
                            close_px_i64=p_cur,
                            adv_micro=adv_i,
                            sigma_q32=max(1, round(float(s_p[t, i]) * w4c.Q32_ONE)),
                            half_spread_ppb=half_sp,
                            commission_ppb=comm_ppb,
                            sell_tax_ppb=sell_tax,
                            cn_board="MAIN",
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
                        halt_mask=torch.zeros((1, action_dim), dtype=torch.bool),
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
                acc, assets, summ = w4c.step_wave4c_0femto(
                    acc,
                    assets,
                    bars,
                    dq,
                    session_epoch_day=day_i,
                    session_date=s_date,
                    cost_mult=self.config.phase4.cost_mult,
                    impact_mult=self.config.phase4.cost_mult,
                    spread_mult=self.config.phase4.cost_mult,
                )
                zf_max_resid = max(
                    zf_max_resid,
                    abs(int(summ.dual_ledger_residual_femto)),
                )
                if zf_max_resid != 0:
                    raise Wave5BIntegrityError(
                        f"PHASE4_0FEMTO_BREACH: resid={zf_max_resid}",
                    )
            rolled_out_trained = True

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
            "dev_net_sharpe": net_sharpe,
            "dev_mean_gross_leverage": float(np.mean(gross_l1)),
            "kkt_gcap_max_violation": gcap_viol,
            "invalid_dev_max_abs_weight": invalid_max_w,
            "white_noise_turnover": wn_turnover,
            "zero_femto_max_residual": zf_max_resid,
            "rolled_out_trained_actor": rolled_out_trained,
            "rollout_initial_price_usd": rollout_initial_price_usd,
            "frozen_predictor_seal_sha256": pred_seal_sha,
            "frozen_predictor_verified": bool(ver.get("unmodified", True)),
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
        p3_m, p3_tau, p3_mu_raw, p3_mu_cal, p3_sig_cal, p3_ebc, p3_ebs = (
            self._eval_stage_on_cal_and_dev(
                bundle, l2_passes=l2_canon, apply_eb=True, train_mean_y=train_mean_y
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
