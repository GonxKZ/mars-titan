#!/usr/bin/env python3
"""AutoSize-V15.5: Dataset-Adaptive Architecture, Optimization, Plasticity & Blackwell sm_120 Sizer.

Pure-Python + NumPy (ZERO ``torch`` import) deterministic First-Principles solver implementing
``scratch/autosize_v15_5_first_principles_spec.md`` for MARS-TITAN V15.5 strictly standalone
families (``F1..F5``, ``#419``) under strict IEEE-754 FP32/FP64 (``#1934``) and Mode-A Discovery
seals (``epoch_day in [-16071, 18627]``, zero Reserve ``13149..14609``, zero EVAL ``> 18627``,
zero Mode B ``>= 19723``, zero ``scaler_train.json``).

Guarantees:
  - ``enabled=False`` delegates ``0-ULP`` identically to certified ``AutoSize-V15``
    (``wave3c_dataset_adaptive_autosizer.py``, SHA-256 ``a23cc3ee...``) AFTER running all
    fail-closed Mode-A seal, path-firewall, type, and precision checks.
  - Exact rational ``Fraction`` capacity selection, EMA burn-in ``ReDo`` ordering, and ``90%``
    Blackwell ``sm_120`` VRAM admission (``RTX5050_8G``, ``G4_96G``, ``2xG4_192G``).
  - Topkis-monotone warm-memory ``B_SSL*`` interleaving aligned to ``grad_accum``.
  - Marchenko-Pastur BBP ``tikhonov`` / ``gavish_donoho`` SVHT selector + exact ``AS6-08``
    weight-decay bijection (``rel_err <= 1e-14``) + hard-locked ``use_wsd_bema_tail=False``
    (``20 B/param`` static Schedule-Free Polyak state).
  - Wave 3H 5-shell context gates (``Shell 4 >= 400``, ``Shell 5 >= 1200``) proving
    ``r_ctx * p_active / T_eff <= 0.040`` universally (``Z3-AS155-T4``).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
import sys
import unicodedata
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# 0. Canonical Constants, Hard Seals & Upstream Certified Pin
# ---------------------------------------------------------------------------
AUTOSIZE_V15_5_VERSION = "15.5.0"
STRICT_FP32_POLICY = "strict_ieee_fp32_fp64"
STATIC_BYTES_PER_PARAM_V155 = 20  # 4B W + 4B grad + 12B SF-Polyak Muon (NO 8B BEMA!)

CERTIFIED_V15_FILENAME = "wave3c_dataset_adaptive_autosizer.py"
CERTIFIED_V15_SHA256 = "a23cc3eee5cf8e3722cfbbe2c72031c5998c3b6c115353953b450e8e923c0b52"

MIN_MODE_A_EPOCH_DAY = -16_071  # 1926-01-01
DS1_MAX_EPOCH_DAY = 10_956  # 1999-12-31
RESERVE_2006_START_DAY = 13_149  # 2006-01-01 (SEALED)
RESERVE_2009_END_DAY = 14_609  # 2009-12-31 (SEALED)
DISCOVERY_MAX_EPOCH_DAY = 18_627  # 2020-12-31 (Mode-A Discovery hard ceiling)
MODE_B_EPOCH_DAY = 19_723  # 2024-01-01 (Mode-B hard forbidden)

GIB_BYTES = 1024**3
MIB_BYTES = 1024**2
F2_LI_RMT_HARD_CAP_MIB = 54
F2_LI_RMT_HARD_CAP_BYTES = F2_LI_RMT_HARD_CAP_MIB * MIB_BYTES

GPU_BYTES_PER_ASSET_V155 = 948 + 33 * 4 + 19 * 4  # 1,156 B/asset (W3C + W3F + W3H)
GPU_SCALAR_PER_SESS_V155 = 60 + 24 * 4  # 156 B/session
DEFAULT_D_IN_V155 = 169 + 33 + 19  # 221 effective features
FEATURE_PCA_RANK_RATIO = 0.42
PHI_MTL_V155 = 1.45
GAMMA_DRIFT_SSL_DEFAULT = 0.030

SHELL4_T_EFF_MIN = 400.0
SHELL5_T_EFF_MIN = 1200.0  # Z3-AS155-T4 universal IB<=0.040 exact boundary
SHELL4_DIM = 6
SHELL5_DIM = 18
MACRO_IB_RATIO_CAP = 0.040

STANDALONE_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")
VALID_STAGES: tuple[str, ...] = (
    "pretrain_ssl",
    "sft_supervised",
    "posttrain_cal",
    "rl_counterfactual",
)

WIDTH_DEPTH_LADDER: tuple[tuple[int, int], ...] = (
    (64, 2),
    (128, 2),
    (192, 2),
    (256, 2),
    (256, 3),
    (384, 2),
    (384, 3),
    (512, 2),
    (512, 3),
    (768, 3),
    (1024, 3),
)

_FORBIDDEN_PATH_SUBSTRINGS: tuple[str, ...] = (
    "mode_b",
    "mode-b",
    "modeb",
    "scaler_train",
    "scaler-train",
    "intraday_10tf_v2",
    "reserve_2006",
    "reserve2006",
    "eval_2021",
    "post_2020",
    "holdout",
    "preds_eval",
    "omni_",
)
_FORBIDDEN_PATH_TOKENS: frozenset[str] = frozenset({"eval", "holdout", "reserve", "modeb", "omni"})
_FORBIDDEN_TOKEN_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("mode", "b"),
        ("scaler", "train"),
        ("post", "2020"),
        ("preds", "eval"),
        ("intraday", "10tf"),
    }
)
_PERCENT_ENC_RE = re.compile(r"%[0-9a-fA-F]{2}")
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+|(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])")
_ALLOWED_PRECISION_POLICIES: frozenset[str] = frozenset(
    {STRICT_FP32_POLICY, "strict_ieee_fp32", "strict_fp32"}
)

_V15_MODULE_CACHE: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# 1. Explicit Fail-Closed Exception Hierarchy (Zero Bare Asserts)
# ---------------------------------------------------------------------------
class AutoSizeV155Error(ValueError):
    """Base fail-closed error for AutoSize-V15.5."""


class AutoSizeV155SealError(AutoSizeV155Error):
    """Raised on any Mode-A Discovery / Reserve / EVAL / Mode-B / path / pin breach."""


class CrossFamilyMixingError(AutoSizeV155Error):
    """Raised on any attempt to mix or hybridize standalone families F1..F5 (#419)."""


class PrecisionPolicyViolationError(AutoSizeV155Error):
    """Raised on any non-IEEE-754 FP32/FP64 precision request (#1934)."""


class VRAMAdmissionError(AutoSizeV155Error):
    """Raised when exact rational VRAM admission exceeds 90% hard cap."""


class InvariantViolationError(AutoSizeV155Error):
    """Raised when any AS155-K01..K12 falsification invariant is violated."""


# ---------------------------------------------------------------------------
# 2. Immutable Silicon, Market, Family & Config Specifications
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HardwareSpecV155:
    """Verified Blackwell sm_120 hardware ceiling specification."""

    hardware_id: str
    display_name: str
    num_gpus: int
    phys_vram_gib: float
    ecc_usable_gib: float
    hard_cap_per_gpu_mib: int
    sms_per_gpu: int
    l2_mib: int
    smem_cta_bytes: int
    fp32_tflops_per_gpu: float
    hbm_bw_gbs_per_gpu: float
    cuda_ctx_mib: float
    supports_mps: bool
    max_mps_workers_per_gpu: int
    max_lanes_total: int

    @property
    def hard_cap_per_gpu_gib_exact(self) -> Fraction:
        return Fraction(self.hard_cap_per_gpu_mib, 1024)

    @property
    def admission_ceiling_per_gpu_gib_exact(self) -> Fraction:
        return self.hard_cap_per_gpu_gib_exact * Fraction(9, 10)

    @property
    def roofline_ridge_flop_per_byte(self) -> float:
        return (self.fp32_tflops_per_gpu * 1000.0) / self.hbm_bw_gbs_per_gpu


HARDWARE_SPECS_V155: Mapping[str, HardwareSpecV155] = MappingProxyType(
    {
        "RTX5050_8G": HardwareSpecV155(
            hardware_id="RTX5050_8G",
            display_name="RTX 5050 Laptop (GB207 sm_120, WSL2 WDDM2)",
            num_gpus=1,
            phys_vram_gib=8.0,
            ecc_usable_gib=5400.0 / 1024.0,
            hard_cap_per_gpu_mib=5400,
            sms_per_gpu=20,
            l2_mib=32,
            smem_cta_bytes=98_304,
            fp32_tflops_per_gpu=13.63,
            hbm_bw_gbs_per_gpu=384.0,
            cuda_ctx_mib=416.0,
            supports_mps=False,
            max_mps_workers_per_gpu=1,
            max_lanes_total=3,
        ),
        "G4_96G": HardwareSpecV155(
            hardware_id="G4_96G",
            display_name="1x RTX PRO 6000 Blackwell Server (GB202 sm_120, Linux ECC)",
            num_gpus=1,
            phys_vram_gib=96.0,
            ecc_usable_gib=94.97,
            hard_cap_per_gpu_mib=86_016,  # 84.0 GiB exact
            sms_per_gpu=188,
            l2_mib=128,
            smem_cta_bytes=98_304,
            fp32_tflops_per_gpu=75.26,
            hbm_bw_gbs_per_gpu=1453.7,
            cuda_ctx_mib=580.0,
            supports_mps=True,
            max_mps_workers_per_gpu=8,
            max_lanes_total=8,
        ),
        "2xG4_192G": HardwareSpecV155(
            hardware_id="2xG4_192G",
            display_name="2x RTX PRO 6000 Blackwell Server (GCP g4-standard-96, sm_120)",
            num_gpus=2,
            phys_vram_gib=192.0,
            ecc_usable_gib=189.94,
            hard_cap_per_gpu_mib=86_016,  # 84.0 GiB/GPU -> 168.0 GiB agg
            sms_per_gpu=188,
            l2_mib=128,
            smem_cta_bytes=98_304,
            fp32_tflops_per_gpu=75.26,
            hbm_bw_gbs_per_gpu=1453.7,
            cuda_ctx_mib=580.0,
            supports_mps=True,
            max_mps_workers_per_gpu=8,
            max_lanes_total=16,
        ),
    }
)

_HARDWARE_ALIASES: Mapping[str, str] = MappingProxyType(
    {
        "rtx5050_8g": "RTX5050_8G",
        "rtx5050": "RTX5050_8G",
        "rtx_5050": "RTX5050_8G",
        "rtx_5050_8g": "RTX5050_8G",
        "rtx_5050_sm120": "RTX5050_8G",
        "rtx5050_5400mib": "RTX5050_8G",
        "g4_96g": "G4_96G",
        "1x_g4_96g": "G4_96G",
        "1xg4_96g": "G4_96G",
        "1x_rtx_pro_6000": "G4_96G",
        "1x_rtx_pro_6000_96g": "G4_96G",
        "rtx_pro_6000": "G4_96G",
        "rtx_pro_6000_96gb": "G4_96G",
        "rtx_pro_6000_sm120": "G4_96G",
        "mars-g4-1": "G4_96G",
        "g4_pro6000_96g": "G4_96G",
        "2xg4_192g": "2xG4_192G",
        "2x_g4_192g": "2xG4_192G",
        "2x_rtx_pro_6000": "2xG4_192G",
        "2x_rtx_pro_6000_192g": "2xG4_192G",
        "dual_rtx_pro_6000": "2xG4_192G",
        "g4_standard_96": "2xG4_192G",
        "g4_2x_pro6000_192g": "2xG4_192G",
    }
)


@dataclass(frozen=True)
class MarketPriorV155:
    """Market equicorrelation and Newey-West temporal autocorrelation priors."""

    market: str
    rho: float
    rho_idio: float
    g_nw: float


MARKET_PRIORS_V155: Mapping[str, MarketPriorV155] = MappingProxyType(
    {
        "US": MarketPriorV155(
            market="US",
            rho=1.0 / 32.0,
            rho_idio=0.020,
            g_nw=1.0 + 2.0 * ((2.0 / 3.0) * 0.04 + (1.0 / 3.0) * 0.02),
        ),
        "CN": MarketPriorV155(
            market="CN",
            rho=0.080,
            rho_idio=0.040,
            g_nw=1.0 + 2.0 * ((2.0 / 3.0) * 0.05 + (1.0 / 3.0) * 0.025),
        ),
        "CRYPTO": MarketPriorV155(
            market="CRYPTO",
            rho=0.280,
            rho_idio=0.120,
            g_nw=1.0 + 2.0 * ((2.0 / 3.0) * 0.06 + (1.0 / 3.0) * 0.03),
        ),
    }
)


@dataclass(frozen=True)
class FamilyPriorV155:
    """Strictly standalone family-native architectural and plasticity priors (#419)."""

    family: str
    architecture_name: str
    base_d2: float
    per_layer_d2: float
    linear_d: float
    mem_banks: int
    act_slope_h128: float
    tau_mem_days: float
    base_lr: float
    base_wd: float
    d_min: int
    d_max: int
    w3g_per_pass_linear_d: float
    redo_beta: str  # Exact decimal string for Fraction(1) - Fraction(redo_beta)
    redo_base_tau: float
    redo_target: str


FAMILY_PRIORS_V155: Mapping[str, FamilyPriorV155] = MappingProxyType(
    {
        "F1": FamilyPriorV155(
            family="F1",
            architecture_name="Titans / CS-SSA / DeltaProduct2",
            base_d2=74.0,
            per_layer_d2=10.0,
            linear_d=2200.0,
            mem_banks=6,
            act_slope_h128=0.34,
            tau_mem_days=20.0,
            base_lr=3.0e-4,
            base_wd=1.2e-2,
            d_min=2,
            d_max=4,
            w3g_per_pass_linear_d=14.0,
            redo_beta="0.90",
            redo_base_tau=0.025,
            redo_target="peri_ffn_1_2_swiglu",
        ),
        "F2": FamilyPriorV155(
            family="F2",
            architecture_name="Loom / Predictive Coding + Cayley SO(2) + Dendritic",
            base_d2=108.0,
            per_layer_d2=12.0,
            linear_d=2400.0,
            mem_banks=2,
            act_slope_h128=1.16,
            tau_mem_days=63.0,
            base_lr=2.0e-4,
            base_wd=1.0e-2,
            d_min=2,
            d_max=4,
            w3g_per_pass_linear_d=16.0,
            redo_beta="0.90",
            redo_base_tau=0.025,
            redo_target="dendritic_branches_and_so2_poles",
        ),
        "F3": FamilyPriorV155(
            family="F3",
            architecture_name="MoE-V3 / G1-DiffAttn / KM-FPR / RLS",
            base_d2=148.0,
            per_layer_d2=14.0,
            linear_d=2600.0,
            mem_banks=4,
            act_slope_h128=1.46,
            tau_mem_days=40.0,
            base_lr=3.2e-4,
            base_wd=1.5e-2,
            d_min=2,
            d_max=4,
            w3g_per_pass_linear_d=22.0,
            redo_beta="0.95",
            redo_base_tau=0.050,
            redo_target="moe_dead_experts_and_swiglu",
        ),
        "F4": FamilyPriorV155(
            family="F4",
            architecture_name="ETD-Liquid / 32-Tool Arsenal",
            base_d2=162.0,
            per_layer_d2=12.0,
            linear_d=2800.0,
            mem_banks=4,
            act_slope_h128=3.14,
            tau_mem_days=25.0,
            base_lr=2.5e-4,
            base_wd=1.4e-2,
            d_min=2,
            d_max=4,
            w3g_per_pass_linear_d=18.0,
            redo_beta="0.95",
            redo_base_tau=0.050,
            redo_target="eligible_32_tools_zero_era_absent",
        ),
        "F5": FamilyPriorV155(
            family="F5",
            architecture_name="TabM-K / PLE-Q / BRO Pre-LN Critic / MoE",
            base_d2=176.0,
            per_layer_d2=14.0,
            linear_d=2600.0,
            mem_banks=6,
            act_slope_h128=0.96,
            tau_mem_days=20.0,
            base_lr=2.2e-4,
            base_wd=1.4e-2,
            d_min=2,
            d_max=4,
            w3g_per_pass_linear_d=16.0,
            redo_beta="0.95",
            redo_base_tau=0.050,
            redo_target="tabm_h1_and_bro_preln_critic",
        ),
    }
)


@dataclass(frozen=True)
class AutoSizeV155Config:
    """Validated immutable configuration for AutoSize-V15.5."""

    phi_mtl: float = PHI_MTL_V155
    gamma_drift_ssl: float = GAMMA_DRIFT_SSL_DEFAULT
    precision_policy: str = STRICT_FP32_POLICY
    allow_tf32: bool = False
    autocast_enabled: bool = False
    use_bf16_ns: bool = False

    def __post_init__(self) -> None:
        _require_strict_float(self.phi_mtl, "phi_mtl", min_closed=1.0, max_closed=3.0)
        _require_strict_float(self.gamma_drift_ssl, "gamma_drift_ssl", min_open=0.0, max_closed=1.0)
        _validate_precision_contract(
            precision_policy=self.precision_policy,
            allow_tf32=self.allow_tf32,
            autocast_enabled=self.autocast_enabled,
            use_bf16_ns=self.use_bf16_ns,
        )


# ---------------------------------------------------------------------------
# 3. Strict Fail-Closed Validators (Zero Type Confusion, Path & Seal Firewall)
# ---------------------------------------------------------------------------
def assert_zero_torch_loaded() -> None:
    """Fail-closed check ensuring zero ``torch`` modules were loaded."""
    if "torch" in sys.modules:
        raise InvariantViolationError("AS155-K11_ZERO_TORCH_VIOLATION: torch found in sys.modules")


def _require_strict_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise TypeError(f"{name} must be exact Python bool, got {type(val).__name__}")
    return val


def _require_strict_int(
    val: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} rejects bool/np.bool_, got {type(val).__name__}")
    if not isinstance(val, (int, np.integer)):
        raise TypeError(f"{name} must be strict integer, got {type(val).__name__}")
    iv = int(val)
    if min_value is not None and iv < min_value:
        raise AutoSizeV155Error(f"{name}={iv} < min_value={min_value}")
    if max_value is not None and iv > max_value:
        raise AutoSizeV155Error(f"{name}={iv} > max_value={max_value}")
    return iv


def _require_strict_float(
    val: Any,
    name: str,
    *,
    min_closed: float | None = None,
    min_open: float | None = None,
    max_closed: float | None = None,
    max_open: float | None = None,
) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} rejects bool/np.bool_, got {type(val).__name__}")
    if isinstance(val, np.float16):
        raise PrecisionPolicyViolationError(f"{name} rejects float16 (#1934)")
    if not isinstance(val, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be finite real number, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise AutoSizeV155Error(f"{name} must be finite, got {val!r}")
    if min_closed is not None and fv < min_closed:
        raise AutoSizeV155Error(f"{name}={fv} < {min_closed}")
    if min_open is not None and fv <= min_open:
        raise AutoSizeV155Error(f"{name}={fv} <= {min_open}")
    if max_closed is not None and fv > max_closed:
        raise AutoSizeV155Error(f"{name}={fv} > {max_closed}")
    if max_open is not None and fv >= max_open:
        raise AutoSizeV155Error(f"{name}={fv} >= {max_open}")
    return fv


def _validate_precision_contract(
    *,
    precision_policy: str,
    allow_tf32: bool,
    autocast_enabled: bool,
    use_bf16_ns: bool,
) -> None:
    if type(precision_policy) is not str:
        raise PrecisionPolicyViolationError(
            f"precision_policy must be str, got {type(precision_policy).__name__}"
        )
    if precision_policy not in _ALLOWED_PRECISION_POLICIES:
        raise PrecisionPolicyViolationError(
            f"STRICT_IEEE_FP32_FP64_VIOLATION (#1934): unsupported policy {precision_policy!r}"
        )
    if _require_strict_bool(allow_tf32, "allow_tf32"):
        raise PrecisionPolicyViolationError("TF32 forbidden under strict IEEE-754 policy (#1934)")
    if _require_strict_bool(autocast_enabled, "autocast_enabled"):
        raise PrecisionPolicyViolationError(
            "autocast forbidden under strict IEEE-754 policy (#1934)"
        )
    if _require_strict_bool(use_bf16_ns, "use_bf16_ns"):
        raise PrecisionPolicyViolationError(
            "BF16 Newton-Schulz forbidden under strict IEEE-754 policy (#1934)"
        )


def _as_strict_int64_1d(values: Sequence[int] | np.ndarray, name: str) -> np.ndarray:
    """Validate and copy a 1D strict signed integer vector into read-only ``int64``."""
    if isinstance(values, (str, bytes, bytearray, memoryview, Mapping, set, frozenset)):
        raise TypeError(f"{name} rejects {type(values).__name__}")
    if isinstance(values, np.ma.MaskedArray):
        raise TypeError(f"{name} rejects MaskedArray")
    if isinstance(values, np.ndarray):
        if type(values) is not np.ndarray:
            raise TypeError(f"{name} rejects ndarray subclass {type(values).__name__}")
        if values.ndim != 1:
            raise AutoSizeV155Error(f"{name} must be 1D, got ndim={values.ndim}")
        if values.dtype not in (
            np.dtype(np.int64),
            np.dtype(np.int32),
            np.dtype(np.int16),
            np.dtype(np.int8),
        ):
            raise TypeError(f"{name} requires signed integer dtype, got {values.dtype}")
        out = np.array(values, dtype=np.int64, copy=True, order="C")
    elif isinstance(values, Sequence):
        buf: list[int] = []
        lo, hi = -(1 << 63), (1 << 63) - 1
        for idx, item in enumerate(values):
            iv = _require_strict_int(item, f"{name}[{idx}]", min_value=lo, max_value=hi)
            buf.append(iv)
        out = np.array(buf, dtype=np.int64)
    else:
        raise TypeError(
            f"{name} must be 1D int ndarray or Sequence[int], got {type(values).__name__}"
        )
    out.setflags(write=False)
    return out


def _as_strict_fp64_2d(matrix: np.ndarray, name: str) -> np.ndarray:
    """Validate a strict finite IEEE-754 FP32/FP64 2D NumPy matrix (#1934)."""
    if isinstance(matrix, (np.ma.MaskedArray, memoryview)):
        raise TypeError(f"{name} rejects {type(matrix).__name__}")
    if type(matrix) is not np.ndarray:
        raise TypeError(f"{name} must be exact numpy.ndarray, got {type(matrix).__name__}")
    if matrix.ndim != 2:
        raise AutoSizeV155Error(f"{name} must be 2D, got ndim={matrix.ndim}")
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise AutoSizeV155Error(f"{name} must be non-empty, got shape={matrix.shape}")
    if matrix.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise PrecisionPolicyViolationError(
            f"{name} requires strict float32/float64 (#1934), got {matrix.dtype}"
        )
    arr64 = np.array(matrix, dtype=np.float64, copy=True, order="C")
    if not bool(np.all(np.isfinite(arr64))):
        raise AutoSizeV155Error(f"{name} contains non-finite values (NaN/Inf)")
    return arr64


def validate_mode_a_artifact_path(path: str | Path) -> str:
    """Fail-closed adversarial path firewall blocking Mode B, Reserve, EVAL, holdout & NUL."""
    if not isinstance(path, (str, Path)):
        raise TypeError(f"artifact path must be str or Path, got {type(path).__name__}")
    raw = str(path)
    if not raw or not raw.strip():
        raise AutoSizeV155SealError("EMPTY_ARTIFACT_PATH_REJECTED")
    if "\x00" in raw:
        raise AutoSizeV155SealError("NUL_BYTE_PATH_REJECTED")

    cur = raw
    converged = False
    for _ in range(16):
        nfkc = unicodedata.normalize("NFKC", cur)
        unq = urllib.parse.unquote(nfkc)
        if unq == cur:
            converged = True
            break
        cur = unq

    if not converged or _PERCENT_ENC_RE.search(cur) is not None:
        raise AutoSizeV155SealError(f"UNCONVERGED_PERCENT_ENCODING_REJECTED: {raw!r}")
    if "\x00" in cur:
        raise AutoSizeV155SealError("ENCODED_NUL_BYTE_PATH_REJECTED")

    norm = cur.replace("\\", "/").lower()
    for tok in _FORBIDDEN_PATH_SUBSTRINGS:
        if tok in norm:
            raise AutoSizeV155SealError(f"FORBIDDEN_SEALED_ARTIFACT_TOKEN: {tok!r} in {raw!r}")

    segments = [seg for seg in re.split(r"[/]+", norm) if seg]
    for seg in segments:
        if seg == "..":
            raise AutoSizeV155SealError(f"PATH_TRAVERSAL_SEGMENT_REJECTED: {raw!r}")
        tokens = [t for t in _TOKEN_SPLIT_RE.split(seg) if t]
        for tok in tokens:
            if tok in _FORBIDDEN_PATH_TOKENS:
                raise AutoSizeV155SealError(f"FORBIDDEN_SEALED_PATH_TOKEN: {tok!r} in {raw!r}")
        for idx in range(len(tokens) - 1):
            pair = (tokens[idx], tokens[idx + 1])
            if pair in _FORBIDDEN_TOKEN_PAIRS:
                raise AutoSizeV155SealError(f"FORBIDDEN_SEALED_TOKEN_PAIR: {pair!r} in {raw!r}")
    return raw


def validate_mode_a_epoch_days(
    epoch_days: Sequence[int] | np.ndarray,
    *,
    train_end_day: int | None = None,
) -> np.ndarray:
    """Validate strictly increasing Mode-A Discovery epoch days ([-16071, 18627], !Reserve)."""
    days = _as_strict_int64_1d(epoch_days, "epoch_days")
    if days.size == 0:
        raise AutoSizeV155Error("T=0 rejected: epoch_days must be non-empty")

    if train_end_day is not None:
        end_i = _require_strict_int(train_end_day, "train_end_day")
        if end_i < MIN_MODE_A_EPOCH_DAY:
            raise AutoSizeV155SealError(
                f"EPOCH_DAY_BELOW_MODE_A_FLOOR: train_end_day={end_i} < {MIN_MODE_A_EPOCH_DAY}"
            )
        if end_i >= MODE_B_EPOCH_DAY:
            raise AutoSizeV155SealError(f"MODE_B_SEAL_VIOLATION: train_end_day={end_i}")
        if end_i > DISCOVERY_MAX_EPOCH_DAY:
            raise AutoSizeV155SealError(f"EVAL_DISCOVERY_SEAL_VIOLATION: train_end_day={end_i}")
        if RESERVE_2006_START_DAY <= end_i <= RESERVE_2009_END_DAY:
            raise AutoSizeV155SealError(f"RESERVE_2006_2009_SEAL_VIOLATION: train_end_day={end_i}")
    else:
        end_i = None

    min_d = int(np.min(days))
    max_d = int(np.max(days))
    if min_d < MIN_MODE_A_EPOCH_DAY:
        raise AutoSizeV155SealError(
            f"EPOCH_DAY_BELOW_MODE_A_FLOOR: {min_d} < {MIN_MODE_A_EPOCH_DAY}"
        )
    if max_d >= MODE_B_EPOCH_DAY:
        raise AutoSizeV155SealError(
            f"MODE_B_SEAL_VIOLATION: epoch_day={max_d} >= {MODE_B_EPOCH_DAY}"
        )
    if max_d > DISCOVERY_MAX_EPOCH_DAY:
        raise AutoSizeV155SealError(
            f"EVAL_DISCOVERY_SEAL_VIOLATION: epoch_day={max_d} > {DISCOVERY_MAX_EPOCH_DAY}"
        )
    reserve_hits = int(np.sum((days >= RESERVE_2006_START_DAY) & (days <= RESERVE_2009_END_DAY)))
    if reserve_hits > 0:
        raise AutoSizeV155SealError(
            f"RESERVE_2006_2009_SEAL_VIOLATION: {reserve_hits} day(s) in [13149..14609]"
        )
    if days.size > 1 and bool(np.any(np.diff(days) <= 0)):
        raise AutoSizeV155Error("epoch_days must be strictly increasing with zero duplicates")
    if end_i is not None and max_d > end_i:
        raise AutoSizeV155SealError(
            f"CAUSAL_TRAIN_END_PEEK: max_day={max_d} > train_end_day={end_i}"
        )
    return days


def validate_standalone_family(family: str) -> str:
    """Enforce strictly standalone F1..F5 (#419); reject any mixed/hybrid family."""
    if type(family) is not str:
        raise CrossFamilyMixingError(f"family must be str, got {type(family).__name__}")
    fam = family.strip().upper()
    if fam not in FAMILY_PRIORS_V155:
        raise CrossFamilyMixingError(
            f"CROSS_FAMILY_OR_UNKNOWN_FAMILY_REJECTED (#419): "
            f"{family!r} not in {STANDALONE_FAMILIES}"
        )
    return fam


def get_hardware_spec_v155(hardware_id: str | HardwareSpecV155) -> HardwareSpecV155:
    """Resolve canonical Blackwell sm_120 hardware specification."""
    if isinstance(hardware_id, HardwareSpecV155):
        if hardware_id.hardware_id not in HARDWARE_SPECS_V155:
            raise AutoSizeV155Error(f"Unknown HardwareSpecV155 id {hardware_id.hardware_id!r}")
        if hardware_id != HARDWARE_SPECS_V155[hardware_id.hardware_id]:
            raise AutoSizeV155Error("Mutated or non-canonical HardwareSpecV155 rejected")
        return hardware_id
    if type(hardware_id) is not str:
        raise TypeError(
            f"hardware_id must be str or HardwareSpecV155, got {type(hardware_id).__name__}"
        )
    key = hardware_id.strip()
    if key in HARDWARE_SPECS_V155:
        return HARDWARE_SPECS_V155[key]
    low = key.lower()
    if low in _HARDWARE_ALIASES:
        return HARDWARE_SPECS_V155[_HARDWARE_ALIASES[low]]
    raise AutoSizeV155Error(
        f"Unknown hardware_id={hardware_id!r}; expected one of {tuple(HARDWARE_SPECS_V155)}"
    )


def validate_market(market: str) -> str:
    if type(market) is not str:
        raise TypeError(f"market must be str, got {type(market).__name__}")
    mkt = market.strip().upper()
    if mkt not in MARKET_PRIORS_V155:
        raise AutoSizeV155Error(f"Unknown market={market!r}; expected {tuple(MARKET_PRIORS_V155)}")
    return mkt


def validate_stage(stage: str) -> str:
    if type(stage) is not str:
        raise TypeError(f"stage must be str, got {type(stage).__name__}")
    stg = stage.strip()
    if stg not in VALID_STAGES:
        raise AutoSizeV155Error(f"Unknown stage={stage!r}; expected {VALID_STAGES}")
    return stg


# ---------------------------------------------------------------------------
# 4. Upstream Certified AutoSize-V15 Pin & Lazy Zero-Torch Loader
# ---------------------------------------------------------------------------
def verify_wave3c_upstream_pin(v15_path: str | Path | None = None) -> tuple[Path, str]:
    """Verify bit-exact SHA-256 of certified upstream ``wave3c_dataset_adaptive_autosizer.py``."""
    target = (
        Path(__file__).resolve().parent / CERTIFIED_V15_FILENAME
        if v15_path is None
        else Path(v15_path)
    )
    if not target.is_file():
        raise AutoSizeV155SealError(f"MISSING_CERTIFIED_V15_MODULE: {target}")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if digest != CERTIFIED_V15_SHA256:
        raise AutoSizeV155SealError(
            f"CERTIFIED_V15_SHA256_MISMATCH: expected {CERTIFIED_V15_SHA256}, got {digest}"
        )
    return target, digest


def _load_certified_v15_module(v15_path: str | Path | None = None) -> Any:
    """Lazily load certified ``AutoSize-V15`` AFTER SHA-256 pin check (zero ``torch`` import)."""
    target, digest = verify_wave3c_upstream_pin(v15_path)
    cache_key = f"{target}:{digest}"
    if cache_key in _V15_MODULE_CACHE:
        return _V15_MODULE_CACHE[cache_key]
    spec = importlib.util.spec_from_file_location("_certified_wave3c_autosize_v15", str(target))
    if spec is None or spec.loader is None:
        raise AutoSizeV155SealError(f"UNABLE_TO_LOAD_V15_SPEC: {target}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _V15_MODULE_CACHE[cache_key] = mod
    return mod


# ---------------------------------------------------------------------------
# 5. Core Mathematical Primitives (Exact Rational, Topkis B_SSL, MP SVD)
# ---------------------------------------------------------------------------
def head_count_for_width(width_d: int) -> int:
    """Power-of-2 Blackwell warp-aligned head count satisfying 16 <= D/H <= 128."""
    d = _require_strict_int(width_d, "width_d", min_value=64, max_value=1024)
    if d == 64:
        return 2
    if d <= 256:
        return 4
    if d <= 512:
        return 8
    return 16


def ssl_warm_efficiency(
    block_len: int,
    tau_mem_days: float,
    grad_accum: int,
    gamma_drift: float = GAMMA_DRIFT_SSL_DEFAULT,
) -> tuple[float, float, float]:
    """Warm-memory signal-to-drift efficiency E(B) = (1 - L_cold) / (1 + 0.5*gamma*(B/A)^2)."""
    b = _require_strict_int(block_len, "block_len", min_value=1, max_value=10_000)
    tau = _require_strict_float(tau_mem_days, "tau_mem_days", min_open=0.0, max_closed=10_000.0)
    acc = _require_strict_int(grad_accum, "grad_accum", min_value=1, max_value=1024)
    gam = _require_strict_float(gamma_drift, "gamma_drift", min_open=0.0, max_closed=1.0)
    x = float(b) / tau
    l_cold = (1.0 - math.exp(-x)) / x
    warm_frac = 1.0 - l_cold
    drift_pen = 0.5 * gam * ((float(b) / float(acc)) ** 2)
    eff = warm_frac / (1.0 + drift_pen)
    return eff, l_cold, drift_pen


def solve_optimal_b_ssl(
    tau_mem_days: float,
    grad_accum: int,
    ds1_sessions: int,
    ds2_sessions: int,
    *,
    gamma_drift: float = GAMMA_DRIFT_SSL_DEFAULT,
) -> tuple[int, float, float, float]:
    """Topkis-monotone exact discrete maximizer over integer multiples of ``grad_accum``."""
    tau = _require_strict_float(tau_mem_days, "tau_mem_days", min_open=0.0, max_closed=10_000.0)
    acc = _require_strict_int(grad_accum, "grad_accum", min_value=1, max_value=1024)
    n_ds1 = _require_strict_int(ds1_sessions, "ds1_sessions", min_value=0)
    n_ds2 = _require_strict_int(ds2_sessions, "ds2_sessions", min_value=0)
    gam = _require_strict_float(gamma_drift, "gamma_drift", min_open=0.0, max_closed=1.0)

    if n_ds1 == 0 or n_ds2 == 0:
        return acc, 0.0, 0.0, 0.0
    max_mult = (min(n_ds1, n_ds2) // 4 // acc) * acc
    b_hi = max(acc, min(64, max_mult))
    best: tuple[float, int, float, float] | None = None
    for b_try in range(acc, b_hi + 1, acc):
        eff, l_cold, drift_pen = ssl_warm_efficiency(b_try, tau, acc, gamma_drift=gam)
        if best is None or eff > best[0] + 1e-12:
            best = (eff, b_try, l_cold, drift_pen)
    if best is None:
        return acc, 0.0, 0.0, 0.0
    eff_s, b_star, l_cold_s, drift_s = best
    return b_star, eff_s, l_cold_s, drift_s


def gavish_donoho_omega(beta: float) -> float:
    """Gavish-Donoho (2014) exact cubic aspect-ratio SVHT constant omega(beta), beta in (0, 1]."""
    b = _require_strict_float(beta, "beta", min_open=0.0, max_closed=1.0)
    return 0.56 * (b**3) - 0.95 * (b**2) + 1.82 * b + 1.43


def apply_damped_polar_fp64(
    matrix: np.ndarray,
    *,
    spectral_mode: str = "tikhonov",
    tau_mult: float = 1.5,
) -> np.ndarray:
    """Strict IEEE-754 FP64 SVD Marchenko-Pastur spectral-damped polar operator."""
    if spectral_mode not in ("tikhonov", "gavish_donoho"):
        raise AutoSizeV155Error(
            f"spectral_mode must be 'tikhonov' or 'gavish_donoho', got {spectral_mode!r}"
        )
    tm = _require_strict_float(tau_mult, "tau_mult", min_open=0.0, max_closed=10.0)
    arr64 = _as_strict_fp64_2d(matrix, "matrix")
    u_mat, s_vals, vt_mat = np.linalg.svd(arr64, full_matrices=False)
    s_max = float(s_vals[0])
    if s_max <= 0.0:
        return np.zeros_like(arr64, dtype=np.float64)
    # Normalize singular values to [0, 1] for exact scale invariance across 1e+-200
    s_unit = s_vals / s_max
    noise_floor = 1e-12
    med_u = float(np.median(s_unit))
    if med_u <= noise_floor:
        # Exact zero-noise-bulk limit (tau -> 0+): compact polar factor above FP64 rounding dust
        s_damped = np.where(s_unit > noise_floor, 1.0, 0.0)
        return (u_mat * s_damped) @ vt_mat
    if spectral_mode == "tikhonov":
        tau_u = tm * med_u
        s_damped = np.where(
            s_unit > noise_floor,
            s_unit / np.hypot(s_unit, tau_u),
            0.0,
        )
    else:
        m_dim, n_dim = arr64.shape
        beta = float(min(m_dim, n_dim)) / float(max(m_dim, n_dim))
        tau_gd_u = gavish_donoho_omega(beta) * med_u
        s_damped = np.where(
            s_unit > max(tau_gd_u, noise_floor),
            s_unit / np.hypot(s_unit, 0.5 * tau_gd_u),
            0.0,
        )
    return (u_mat * s_damped) @ vt_mat


# ---------------------------------------------------------------------------
# 6. Immutable Profile, Plan & Wave-Schedule Dataclasses
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DatasetProfileV155:
    """Causal Mode-A train-only dataset statistics for AutoSize-V15.5."""

    market: str
    t_train: int
    ds1_sessions: int
    ds2_sessions: int
    ds1_frac: float
    has_pre06: bool
    has_post09: bool
    n_assets_peak: int
    n_assets_p50: float
    d_in: int
    min_epoch_day: int
    max_epoch_day: int
    reserve_days_count: int
    eval_or_mode_b_days_count: int
    cs_eff: float
    cs_idio: float
    cs_pr: float
    n_blend: float
    t_eff: float
    n_eff_total: float
    feature_rank_eff: float
    epoch_days_digest: str
    _epoch_days_ro: np.ndarray
    _active_counts_ro: np.ndarray


@dataclass(frozen=True)
class FamilyStructuralPlanV155:
    """Strictly standalone family-native structural configuration (#419)."""

    family: str
    width_d: int
    depth_l_phys: int
    depth_l_eff: int
    enable_l2_two_pass: bool
    single_zero_pass2_gate: bool
    complete_dp_branch_scale: float
    num_heads: int
    head_dim: int
    mem_table_cap: int
    total_params: int
    active_params: int
    target_active_params: int
    per_pass_adapter_params: int
    per_pass_adapter_frac: float
    # Family-native optional fields (strictly populated only for owning family)
    landmarks: int | None = None
    d_mem: int | None = None
    mem_rank: int | None = None
    dendritic_branches: int | None = None
    k_rmt: int | None = None
    li_rmt_bytes: int | None = None
    li_rmt_mib: float | None = None
    pc_k_steps: int | None = None
    moe_experts: int | None = None
    moe_top_k: int | None = None
    rls_rank: int | None = None
    rls_ridge: float | None = None
    arsenal_active_tools: int | None = None
    era_absent_tools: int | None = None
    tool_k_routed: int | None = None
    tool_rank: int | None = None
    use_triton: bool | None = None
    k_loops: int | None = None
    c_tau: float | None = None
    tabm_k: int | None = None
    tabm_hidden: int | None = None
    tabm_dropout: float | None = None
    w2_init_scale: float | None = None
    ple_q_bins: int | None = None


@dataclass(frozen=True)
class OptimizerSpectralPlanV155:
    """Wave3GDampedCautiousMuon + AS6-08 WD bijection + Theorem 1.2 exemptions."""

    use_wsd_bema_tail: bool
    schedule_free_polyak: bool
    static_bytes_per_param: int
    adamw_lr: float
    muon_lr: float
    muon_lr_scale: float
    adamw_wd: float
    muon_wd: float
    as608_rel_err: float
    s_sde: float
    snr_bbp: float
    spectral_mode: str
    tau_mult: float
    mp_noise_atten: float
    readout_l2_init: float
    readout_parseval_enabled: bool
    router_lr_scale: float
    tabm_w1_optimizer: str | None
    tabm_w1_lr: float | None
    tabm_w1_wd: float | None


@dataclass(frozen=True)
class ReDoPlasticityPlanV155:
    """Exact rational EMA burn-in ReDo maturity, cadence, FWER threshold & cooldown."""

    redo_target: str
    redo_beta: float
    m_mature: int
    redo_cadence: int
    tau_dorm: float
    cooldown_epochs: int


@dataclass(frozen=True)
class Wave3HContextPlanV155:
    """5-concentric-shell context gates and Z3-verified Macro Information Bottleneck."""

    shell1_to_3_on: bool
    shell4_on: bool
    shell5_on: bool
    p_macro_active: int
    r_ctx: int
    ib_var_ratio: float
    zero_init_native_hook: bool


@dataclass(frozen=True)
class VRAMBudgetV155:
    """Exact rational Fraction Blackwell sm_120 VRAM admission & mitigation budget."""

    hardware_id: str
    single_worker_bytes: int
    packed_peak_bytes_per_gpu: int
    single_worker_gib: float
    packed_peak_gib_per_gpu: float
    admission_ceiling_per_gpu_gib_exact: Fraction
    admission_ceiling_per_gpu_gib: float
    admitted: bool
    mitigation_tag: str
    use_zero_copy: bool
    use_activation_checkpointing: bool
    asset_chunk_size: int
    mps_workers_per_gpu: int
    total_lanes: int
    waves_single_worker: float
    sm_occupancy_packed: float


@dataclass(frozen=True)
class FamilyAutoSizePlanV155:
    """Complete verified immutable AutoSize-V15.5 plan for ONE standalone family."""

    version: str
    precision_policy: str
    family: str
    market: str
    stage: str
    hardware_id: str
    profile: DatasetProfileV155
    structural: FamilyStructuralPlanV155
    optimizer: OptimizerSpectralPlanV155
    redo: ReDoPlasticityPlanV155
    context: Wave3HContextPlanV155
    vram: VRAMBudgetV155
    epochs: int
    grad_accum: int
    b_ssl: int
    ssl_reset_rate_pct: float
    ssl_warm_efficiency: float
    ssl_cold_loss_pct: float
    plan_sha256: str


@dataclass(frozen=True)
class WaveGPUSlotV155:
    """One GPU's assigned standalone families within a single heterogeneous wave."""

    gpu_index: int
    families: tuple[str, ...]
    packed_bytes: int
    packed_gib: float
    ceiling_gib_exact: Fraction


@dataclass(frozen=True)
class HeterogeneousWaveScheduleV155:
    """Exact Fraction multi-GPU wave packing across standalone F1..F5 plans."""

    hardware_id: str
    num_gpus: int
    ceiling_per_gpu_gib_exact: Fraction
    total_single_worker_gib: float
    num_waves: int
    waves: tuple[tuple[WaveGPUSlotV155, ...], ...]


@dataclass(frozen=True)
class Z3ProofReceiptV155:
    """Machine-verified Z3 5.5.0 SMT proof receipt (non-vacuity + universal UNSAT)."""

    theorem_id: str
    description: str
    z3_version: str
    premises_sat: str
    negation_check: str
    proved: bool


# ---------------------------------------------------------------------------
# 7. Dataset Profile Inspection (Mode-A Sealed, Pure NumPy, Reversible OFF)
# ---------------------------------------------------------------------------
def inspect_dataset_profile_v15_5(
    *,
    market: str,
    epoch_days: Sequence[int] | np.ndarray,
    active_counts_by_day: Sequence[int] | np.ndarray,
    d_in: int = DEFAULT_D_IN_V155,
    train_end_day: int | None = None,
    artifact_paths: Sequence[str | Path] = (),
    enabled: bool = True,
    v15_module_path: str | Path | None = None,
) -> DatasetProfileV155 | Any:
    """Compute causal Mode-A train-only dataset statistics.

    ALL hard seals, path firewall rules, and strict type checks execute UNCONDITIONALLY
    BEFORE branching on ``enabled=False``.
    """
    en_b = _require_strict_bool(enabled, "enabled")
    mkt = validate_market(market)
    d_in_i = _require_strict_int(d_in, "d_in", min_value=1, max_value=16_384)
    if isinstance(artifact_paths, (str, Path)):
        raise TypeError("artifact_paths must be a sequence of paths, not a single str/Path")
    for p in artifact_paths:
        validate_mode_a_artifact_path(p)

    days = validate_mode_a_epoch_days(epoch_days, train_end_day=train_end_day)
    counts = _as_strict_int64_1d(active_counts_by_day, "active_counts_by_day")
    if counts.size != days.size:
        raise AutoSizeV155Error(
            f"Length mismatch: len(active_counts_by_day)={counts.size} "
            f"!= len(epoch_days)={days.size}"
        )
    if int(np.min(counts)) <= 0:
        raise AutoSizeV155Error(
            f"active_counts_by_day must be strictly positive, got min={int(np.min(counts))}"
        )
    if int(np.max(counts)) > 100_000:
        raise AutoSizeV155Error(
            f"active_counts_by_day exceeds sanity cap 100,000, got max={int(np.max(counts))}"
        )

    if not en_b:
        v15_mod = _load_certified_v15_module(v15_module_path)
        return v15_mod.inspect_dataset_profile(
            epoch_days=days,
            active_counts_by_day=counts,
            d_in=d_in_i,
            market=mkt,
            train_end_day=train_end_day,
            source_names=tuple(str(p) for p in artifact_paths) if artifact_paths else None,
        )

    mp = MARKET_PRIORS_V155[mkt]
    t_train = int(days.size)
    ds1_sess = int(np.sum(days <= DS1_MAX_EPOCH_DAY))
    ds2_sess = t_train - ds1_sess
    ds1_frac = ds1_sess / float(t_train)
    has_pre06 = bool(np.any((days > DS1_MAX_EPOCH_DAY) & (days < RESERVE_2006_START_DAY)))
    has_post09 = bool(np.any(days > RESERVE_2009_END_DAY))

    n_peak = int(np.max(counts))
    n_p50 = max(1.0, float(np.median(counts)))

    cs_eff = n_p50 / (1.0 + max(0.0, n_p50 - 1.0) * mp.rho)
    cs_idio = n_p50 / (1.0 + max(0.0, n_p50 - 1.0) * mp.rho_idio)
    cs_pr = n_p50 / (1.0 + max(0.0, n_p50 - 1.0) * (mp.rho**2))
    n_blend = math.sqrt(cs_eff * cs_idio)

    t_weighted = ds2_sess + 0.50 * ds1_sess
    t_eff = max(1.0, min(float(t_train), t_weighted / mp.g_nw))
    n_eff_total = min(n_p50 * float(t_train), t_eff * cs_eff)
    feat_rank = min(float(d_in_i), FEATURE_PCA_RANK_RATIO * float(d_in_i))

    h = hashlib.sha256()
    h.update(days.tobytes())
    h.update(counts.tobytes())
    digest = h.hexdigest()

    return DatasetProfileV155(
        market=mkt,
        t_train=t_train,
        ds1_sessions=ds1_sess,
        ds2_sessions=ds2_sess,
        ds1_frac=ds1_frac,
        has_pre06=has_pre06,
        has_post09=has_post09,
        n_assets_peak=n_peak,
        n_assets_p50=n_p50,
        d_in=d_in_i,
        min_epoch_day=int(days[0]),
        max_epoch_day=int(days[-1]),
        reserve_days_count=0,
        eval_or_mode_b_days_count=0,
        cs_eff=cs_eff,
        cs_idio=cs_idio,
        cs_pr=cs_pr,
        n_blend=n_blend,
        t_eff=t_eff,
        n_eff_total=n_eff_total,
        feature_rank_eff=feat_rank,
        epoch_days_digest=digest,
        _epoch_days_ro=days,
        _active_counts_ro=counts,
    )


def _is_finite_float_close(actual: Any, expected: float, rel_tol: float = 1e-12) -> bool:
    if isinstance(actual, (bool, np.bool_)) or not isinstance(actual, (int, float, np.floating)):
        return False
    av = float(actual)
    if not (math.isfinite(av) and math.isfinite(expected)):
        return False
    return abs(av - expected) <= rel_tol * max(1.0, abs(expected))


def _revalidate_profile_integrity(profile: DatasetProfileV155) -> DatasetProfileV155:
    """Recompute and verify EVERY Mode-A seal and derived field against tampered profiles."""
    if not isinstance(profile, DatasetProfileV155):
        raise TypeError(f"profile must be DatasetProfileV155, got {type(profile).__name__}")
    mkt = validate_market(profile.market)
    d_in_i = _require_strict_int(profile.d_in, "profile.d_in", min_value=1, max_value=16_384)
    days = validate_mode_a_epoch_days(profile._epoch_days_ro)
    counts = _as_strict_int64_1d(profile._active_counts_ro, "profile._active_counts_ro")
    if days.size != profile.t_train or counts.size != profile.t_train:
        raise AutoSizeV155SealError("TAMPERED_PROFILE_LENGTH_MISMATCH")
    if int(np.min(counts)) <= 0 or int(np.max(counts)) > 100_000:
        raise AutoSizeV155SealError("TAMPERED_PROFILE_COUNTS_BOUNDS")
    if profile.reserve_days_count != 0 or profile.eval_or_mode_b_days_count != 0:
        raise AutoSizeV155SealError("TAMPERED_PROFILE_SEAL_COUNTERS")

    mp = MARKET_PRIORS_V155[mkt]
    t_train = int(days.size)
    ds1_sess = int(np.sum(days <= DS1_MAX_EPOCH_DAY))
    ds2_sess = t_train - ds1_sess
    ds1_frac = ds1_sess / float(t_train)
    has_pre06 = bool(np.any((days > DS1_MAX_EPOCH_DAY) & (days < RESERVE_2006_START_DAY)))
    has_post09 = bool(np.any(days > RESERVE_2009_END_DAY))
    n_peak = int(np.max(counts))
    n_p50 = max(1.0, float(np.median(counts)))
    cs_eff = n_p50 / (1.0 + max(0.0, n_p50 - 1.0) * mp.rho)
    cs_idio = n_p50 / (1.0 + max(0.0, n_p50 - 1.0) * mp.rho_idio)
    cs_pr = n_p50 / (1.0 + max(0.0, n_p50 - 1.0) * (mp.rho**2))
    n_blend = math.sqrt(cs_eff * cs_idio)
    t_weighted = ds2_sess + 0.50 * ds1_sess
    t_eff = max(1.0, min(float(t_train), t_weighted / mp.g_nw))
    n_eff_total = min(n_p50 * float(t_train), t_eff * cs_eff)
    feat_rank = min(float(d_in_i), FEATURE_PCA_RANK_RATIO * float(d_in_i))

    if (
        profile.ds1_sessions != ds1_sess
        or profile.ds2_sessions != ds2_sess
        or profile.has_pre06 is not has_pre06
        or profile.has_post09 is not has_post09
        or profile.n_assets_peak != n_peak
        or profile.min_epoch_day != int(days[0])
        or profile.max_epoch_day != int(days[-1])
    ):
        raise AutoSizeV155SealError("TAMPERED_PROFILE_SCALAR_FIELD_MISMATCH")

    float_checks = (
        (profile.ds1_frac, ds1_frac),
        (profile.n_assets_p50, n_p50),
        (profile.cs_eff, cs_eff),
        (profile.cs_idio, cs_idio),
        (profile.cs_pr, cs_pr),
        (profile.n_blend, n_blend),
        (profile.t_eff, t_eff),
        (profile.n_eff_total, n_eff_total),
        (profile.feature_rank_eff, feat_rank),
    )
    for actual, expected in float_checks:
        if not _is_finite_float_close(actual, expected):
            raise AutoSizeV155SealError("TAMPERED_PROFILE_DERIVED_FLOAT_MISMATCH")

    h = hashlib.sha256()
    h.update(days.tobytes())
    h.update(counts.tobytes())
    if h.hexdigest() != profile.epoch_days_digest:
        raise AutoSizeV155SealError("TAMPERED_PROFILE_DIGEST_MISMATCH")
    return profile


def _json_canonical_sanitize(obj: Any) -> Any:
    """Convert nested dataclasses/Fractions into strict finite JSON-serializable structures."""
    if isinstance(obj, Fraction):
        return ["Fraction", obj.numerator, obj.denominator]
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise InvariantViolationError(f"NON_FINITE_PLAN_FIELD_REJECTED: {obj!r}")
        return obj
    if isinstance(obj, dict):
        return {str(k): _json_canonical_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_canonical_sanitize(v) for v in obj]
    return obj


def _compute_plan_sha256_from_parts(
    *,
    version: str,
    precision_policy: str,
    family: str,
    market: str,
    stage: str,
    hardware_id: str,
    profile: DatasetProfileV155,
    structural: FamilyStructuralPlanV155,
    optimizer: OptimizerSpectralPlanV155,
    redo: ReDoPlasticityPlanV155,
    context: Wave3HContextPlanV155,
    vram: VRAMBudgetV155,
    epochs: int,
    grad_accum: int,
    b_ssl: int,
    ssl_reset_rate_pct: float,
    ssl_warm_efficiency: float,
    ssl_cold_loss_pct: float,
) -> str:
    """Compute complete canonical SHA-256 covering EVERY field of FamilyAutoSizePlanV155."""
    prof_public = {
        "market": profile.market,
        "t_train": profile.t_train,
        "ds1_sessions": profile.ds1_sessions,
        "ds2_sessions": profile.ds2_sessions,
        "ds1_frac": profile.ds1_frac,
        "has_pre06": profile.has_pre06,
        "has_post09": profile.has_post09,
        "n_assets_peak": profile.n_assets_peak,
        "n_assets_p50": profile.n_assets_p50,
        "d_in": profile.d_in,
        "min_epoch_day": profile.min_epoch_day,
        "max_epoch_day": profile.max_epoch_day,
        "reserve_days_count": profile.reserve_days_count,
        "eval_or_mode_b_days_count": profile.eval_or_mode_b_days_count,
        "cs_eff": profile.cs_eff,
        "cs_idio": profile.cs_idio,
        "cs_pr": profile.cs_pr,
        "n_blend": profile.n_blend,
        "t_eff": profile.t_eff,
        "n_eff_total": profile.n_eff_total,
        "feature_rank_eff": profile.feature_rank_eff,
        "epoch_days_digest": profile.epoch_days_digest,
    }
    payload = _json_canonical_sanitize(
        {
            "version": version,
            "precision_policy": precision_policy,
            "family": family,
            "market": market,
            "stage": stage,
            "hardware_id": hardware_id,
            "profile": prof_public,
            "structural": asdict(structural),
            "optimizer": asdict(optimizer),
            "redo": asdict(redo),
            "context": asdict(context),
            "vram": asdict(vram),
            "epochs": epochs,
            "grad_accum": grad_accum,
            "b_ssl": b_ssl,
            "ssl_reset_rate_pct": ssl_reset_rate_pct,
            "ssl_warm_efficiency": ssl_warm_efficiency,
            "ssl_cold_loss_pct": ssl_cold_loss_pct,
        }
    )
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 8. Standalone Per-Family Struct, Parameter, VRAM & Full Plan Solver
# ---------------------------------------------------------------------------
def _build_family_structural_fields(
    *,
    family: str,
    width_d: int,
    l_phys: int,
    n_assets_peak: int,
    t_train: int,
    t_eff: float,
    n_eff_total: float,
    d_in: int,
    r_ctx: int,
    tight_vram: bool,
) -> tuple[dict[str, Any], int, int, int]:
    """Compute family-native structural parameters and exact total/active/adapter param counts."""
    fp = FAMILY_PRIORS_V155[family]
    heads = head_count_for_width(width_d)
    head_dim = width_d // heads
    mem_cap = max(n_assets_peak, min(4 * n_assets_peak, 15_300))

    if family == "F4":
        l2_two_pass = (t_eff >= 1200.0) and (width_d >= 128) and (not tight_vram)
    else:
        l2_two_pass = (t_eff >= 800.0) and (width_d >= 128)
    l_eff = 2 * l_phys if l2_two_pass else l_phys

    fields: dict[str, Any] = {
        "family": family,
        "width_d": width_d,
        "depth_l_phys": l_phys,
        "depth_l_eff": l_eff,
        "enable_l2_two_pass": l2_two_pass,
        "single_zero_pass2_gate": True,
        "complete_dp_branch_scale": 1.0 / float(l_eff),
        "num_heads": heads,
        "head_dim": head_dim,
        "mem_table_cap": mem_cap,
    }

    if family == "F1":
        fields["landmarks"] = min(
            32, max(8, round(4.0 * math.log2(max(8.0, float(n_assets_peak)))))
        )
        fields["d_mem"] = min(width_d, 256) if tight_vram else width_d
        fields["mem_rank"] = min(32, max(8, width_d // 8))
    elif family == "F2":
        fields["dendritic_branches"] = 8 if (width_d >= 256 and not tight_vram) else 4
        bytes_per_k = 108 * width_d + 12 * n_assets_peak
        max_k = F2_LI_RMT_HARD_CAP_BYTES // max(1, bytes_per_k)
        des_k = (
            24
            if (n_assets_peak >= 2000 and width_d >= 256)
            else (16 if n_assets_peak >= 256 else 8)
        )
        k_rmt = min(des_k, max_k)
        if k_rmt < 4 or (k_rmt * bytes_per_k) > F2_LI_RMT_HARD_CAP_BYTES:
            raise VRAMAdmissionError(
                f"F2_LI_RMT_INFEASIBLE: D={width_d}, N={n_assets_peak}, k_rmt={k_rmt}"
            )
        fields["k_rmt"] = k_rmt
        fields["li_rmt_bytes"] = k_rmt * bytes_per_k
        fields["li_rmt_mib"] = round((k_rmt * bytes_per_k) / float(MIB_BYTES), 3)
        fields["pc_k_steps"] = 4 if (t_eff >= 2000.0 and not tight_vram) else 2
    elif family == "F3":
        fields["moe_experts"] = (
            4 if n_assets_peak <= 96 else (8 if (n_assets_peak <= 2048 or tight_vram) else 12)
        )
        fields["moe_top_k"] = 2
        fields["rls_rank"] = min(32, max(16, width_d // 4))
        fields["rls_ridge"] = 8.0
        fields["landmarks"] = min(
            32, max(16, round(4.0 * math.log2(max(16.0, float(n_assets_peak)))))
        )
    elif family == "F4":
        fields["arsenal_active_tools"] = 26
        fields["era_absent_tools"] = 6
        fields["tool_k_routed"] = 6
        fields["tool_rank"] = 16 if width_d <= 256 else 24
        fields["use_triton"] = True
        fields["k_loops"] = 1
        fields["c_tau"] = 3.0
    else:  # F5
        fields["tabm_k"] = (
            4
            if n_assets_peak < 32
            else (
                16 if (n_assets_peak >= 2500 and n_eff_total >= 80_000.0 and not tight_vram) else 8
            )
        )
        fields["tabm_hidden"] = 64 if width_d <= 256 else 96
        fields["tabm_dropout"] = 0.20 if t_eff < 3000.0 else 0.15
        fields["w2_init_scale"] = 0.05
        fields["moe_experts"] = (
            4 if n_assets_peak <= 96 else (8 if (n_assets_peak <= 4000 or tight_vram) else 12)
        )
        fields["moe_top_k"] = 2
        fields["ple_q_bins"] = (
            4 if t_train < 500 else (8 if t_train < 3000 else (12 if t_train < 10_000 else 16))
        )

    # Exact total / active / per-pass adapter parameter counts
    d2 = float(width_d * width_d)
    base_d2 = fp.base_d2 + fp.per_layer_d2 * float(l_phys)
    extra_d2, dorm_d2 = 0.0, 0.0
    if family == "F3":
        e_cnt, tk = int(fields["moe_experts"]), int(fields["moe_top_k"])
        extra_d2 = max(0.0, 3.0 * (e_cnt - 4))
        dorm_d2 = max(0.0, 3.0 * max(0, e_cnt - tk))
    elif family == "F5":
        e_cnt, tk = int(fields["moe_experts"]), int(fields["moe_top_k"])
        extra_d2 = max(0.0, 3.0 * 0.75 * (e_cnt - 4))
        dorm_d2 = max(0.0, 3.0 * 0.75 * max(0, e_cnt - tk))

    lin = (fp.linear_d + 4.0 * float(d_in)) * float(width_d)
    adapter_params = round(fp.w3g_per_pass_linear_d * float(l_phys * width_d)) if l2_two_pass else 0
    lin += float(adapter_params)
    w3h_params = round((2 * 4 + 6) * width_d + 2 * r_ctx * (24 + width_d))
    if family == "F5":
        lin += (
            float(fields["tabm_k"]) * (4.0 * width_d + float(d_in))
            + float(fields["ple_q_bins"]) * float(d_in) * 4.0
        )

    tot_p = max(100_000, round((base_d2 + extra_d2) * d2 + lin) + w3h_params)
    act_p = min(tot_p, max(100_000, round((base_d2 + extra_d2 - dorm_d2) * d2 + lin) + w3h_params))
    return fields, tot_p, act_p, adapter_params


def _eval_vram_exact(
    *,
    family: str,
    hw: HardwareSpecV155,
    width_d: int,
    l_phys: int,
    struct_fields: Mapping[str, Any],
    total_params: int,
    n_assets_peak: int,
    t_train: int,
    use_ckpt: bool,
    use_zero_copy: bool,
    chunk_n: int,
    mps_workers: int,
    lanes: int,
) -> tuple[bool, int, int, float, float]:
    """Exact rational Fraction Blackwell sm_120 VRAM evaluation (20 B/p strict FP32)."""
    fp = FAMILY_PRIORS_V155[family]
    static_b = float(STATIC_BYTES_PER_PARAM_V155 * total_params)
    svd_fp64_b = 3.0 * float(max(width_d, 256) ** 2) * 8.0 * 4.0
    mem_dim = int(struct_fields.get("d_mem", width_d))
    fam_mem_b = 2.0 * float(struct_fields["mem_table_cap"]) * float(fp.mem_banks * mem_dim * 4 + 24)

    eff_chunk = min(n_assets_peak, chunk_n)
    pass_act_mult = 1.85 if bool(struct_fields["enable_l2_two_pass"]) else 1.0
    act_slope = fp.act_slope_h128 * (width_d / 128.0) * (l_phys / 2.0) * pass_act_mult
    ckpt_m = 0.547 if use_ckpt else 1.0
    chunk_ov = 1.15 if eff_chunk < n_assets_peak else 1.0
    act_mib = 1.06 * (
        0.15 * n_assets_peak * act_slope * ckpt_m + 0.85 * eff_chunk * act_slope * ckpt_m * chunk_ov
    )
    if family == "F2":
        act_mib += float(struct_fields["li_rmt_mib"]) * (0.5 if use_ckpt else 1.0)
    act_b = act_mib * float(MIB_BYTES)

    sess_b = float(n_assets_peak * GPU_BYTES_PER_ASSET_V155 + GPU_SCALAR_PER_SESS_V155)
    if use_zero_copy:
        panel_b = 2.0 * sess_b
    else:
        csr_r = 0.35 if n_assets_peak >= 10_000 else (0.72 if n_assets_peak >= 4000 else 1.0)
        panel_b = float(t_train) * sess_b * csr_r

    triton_b = max(0.014, 0.982 * min(1.0, n_assets_peak / 15_000.0)) * float(MIB_BYTES)
    cg_ws_b = 32.0 * float(MIB_BYTES) + sess_b + 0.12 * act_b + svd_fp64_b
    ctx_b = hw.cuda_ctx_mib * float(MIB_BYTES)
    frag_b = 0.12 * (act_b + cg_ws_b)

    sw_non_panel = static_b + fam_mem_b + act_b + cg_ws_b + triton_b + ctx_b + frag_b
    sw_tot = sw_non_panel + panel_b

    if mps_workers > 1:
        if use_zero_copy or panel_b > 2.0 * float(GIB_BYTES):
            packed_gpu = panel_b + mps_workers * (sw_non_panel + 2.0 * sess_b)
        else:
            packed_gpu = mps_workers * sw_tot
    elif lanes > 1:
        shared = ctx_b + panel_b
        packed_gpu = shared + lanes * max(0.0, sw_tot - shared)
    else:
        packed_gpu = sw_tot

    sw_bytes = math.ceil(sw_tot)
    pk_bytes = math.ceil(packed_gpu)
    exact_per_gpu = Fraction(pk_bytes, GIB_BYTES)
    admitted = exact_per_gpu <= hw.admission_ceiling_per_gpu_gib_exact
    sw_gib = math.ceil((sw_bytes / float(GIB_BYTES)) * 10_000.0) / 10_000.0
    pk_gib = math.ceil((pk_bytes / float(GIB_BYTES)) * 10_000.0) / 10_000.0
    return admitted, sw_bytes, pk_bytes, sw_gib, pk_gib


def solve_family_autosize_v15_5(
    profile: DatasetProfileV155 | Any,
    family: str,
    hardware_id: str | HardwareSpecV155,
    *,
    config: AutoSizeV155Config | None = None,
    stage: str = "sft_supervised",
    enabled: bool = True,
    v15_module_path: str | Path | None = None,
) -> FamilyAutoSizePlanV155 | Any:
    """Solve deterministic First-Principles AutoSize-V15.5 plan for ONE standalone family.

    When ``enabled=False``, validates all precision, family, hardware, and Mode-A seal
    invariants FIRST, verifies the certified upstream V15 SHA-256 pin (``a23cc3ee...``),
    and delegates ``0-ULP`` identically to ``wave3c_dataset_adaptive_autosizer``.
    """
    cfg = AutoSizeV155Config() if config is None else config
    if not isinstance(cfg, AutoSizeV155Config):
        raise TypeError(f"config must be AutoSizeV155Config, got {type(cfg).__name__}")
    _validate_precision_contract(
        precision_policy=cfg.precision_policy,
        allow_tf32=cfg.allow_tf32,
        autocast_enabled=cfg.autocast_enabled,
        use_bf16_ns=cfg.use_bf16_ns,
    )
    en_b = _require_strict_bool(enabled, "enabled")
    fam = validate_standalone_family(family)
    stg = validate_stage(stage)
    hw = get_hardware_spec_v155(hardware_id)

    if not en_b:
        v15_mod = _load_certified_v15_module(v15_module_path)
        if isinstance(profile, DatasetProfileV155):
            prof_checked = _revalidate_profile_integrity(profile)
            v15_prof = v15_mod.inspect_dataset_profile(
                epoch_days=prof_checked._epoch_days_ro,
                active_counts_by_day=prof_checked._active_counts_ro,
                d_in=prof_checked.d_in,
                market=prof_checked.market,
            )
        else:
            v15_prof = profile
            t_start = getattr(v15_prof, "train_start_day", None)
            t_end = getattr(v15_prof, "train_end_day", None)
            if t_start is not None:
                s_i = _require_strict_int(t_start, "v15_prof.train_start_day")
                if s_i < MIN_MODE_A_EPOCH_DAY:
                    raise AutoSizeV155SealError(
                        f"EPOCH_DAY_BELOW_MODE_A_FLOOR: "
                        f"train_start_day={s_i} < {MIN_MODE_A_EPOCH_DAY}"
                    )
            if t_end is not None:
                e_i = _require_strict_int(t_end, "v15_prof.train_end_day")
                if e_i >= MODE_B_EPOCH_DAY:
                    raise AutoSizeV155SealError(f"MODE_B_SEAL_VIOLATION: train_end_day={e_i}")
                if e_i > DISCOVERY_MAX_EPOCH_DAY:
                    raise AutoSizeV155SealError(
                        f"EVAL_DISCOVERY_SEAL_VIOLATION: train_end_day={e_i}"
                    )
                if RESERVE_2006_START_DAY <= e_i <= RESERVE_2009_END_DAY:
                    raise AutoSizeV155SealError(
                        f"RESERVE_2006_2009_SEAL_VIOLATION: train_end_day={e_i}"
                    )
        v15_pol = (
            v15_mod.STRICT_FP32_POLICY
            if cfg.precision_policy in _ALLOWED_PRECISION_POLICIES
            else cfg.precision_policy
        )
        try:
            return v15_mod.solve_family_autosize_plan(
                v15_prof,
                fam,
                hw.hardware_id,
                stage=stg,
                precision_policy=v15_pol,
                allow_tf32=cfg.allow_tf32,
                autocast_enabled=cfg.autocast_enabled,
                use_bf16_ns=cfg.use_bf16_ns,
            )
        except v15_mod.AutoSizeSealViolationError as exc:
            raise AutoSizeV155SealError(str(exc)) from exc
        except v15_mod.PrecisionPolicyViolationError as exc:
            raise PrecisionPolicyViolationError(str(exc)) from exc

    prof = _revalidate_profile_integrity(profile)
    fp = FAMILY_PRIORS_V155[fam]
    us_prior = MARKET_PRIORS_V155["US"]

    # 1. Wave 3H 5-Shell Context IB Gate (Z3-AS155-T4 universal IB<=0.040 via exact Fraction(1, 25))
    shell4_on = prof.t_eff >= SHELL4_T_EFF_MIN
    shell5_on = prof.t_eff >= SHELL5_T_EFF_MIN
    p_macro_active = (SHELL4_DIM if shell4_on else 0) + (SHELL5_DIM if shell5_on else 0)
    if p_macro_active == 0:
        r_ctx = 0
        ib_var_ratio = 0.0
    else:
        t_eff_frac = Fraction(prof.t_eff).limit_denominator(10**9)
        r_raw = math.floor(t_eff_frac * Fraction(1, 25) / Fraction(p_macro_active, 1))
        r_ctx = max(2, min(16, r_raw))
        ib_var_ratio = (float(r_ctx) * float(p_macro_active)) / prof.t_eff
    ctx_plan = Wave3HContextPlanV155(
        shell1_to_3_on=True,
        shell4_on=shell4_on,
        shell5_on=shell5_on,
        p_macro_active=p_macro_active,
        r_ctx=r_ctx,
        ib_var_ratio=ib_var_ratio,
        zero_init_native_hook=True,
    )

    # 2. Low-SNR Information Tokens & Exact Rational Cross-Multiplication Capacity Selection
    breadth_log_gain = 1.0 + 0.35 * math.log2(max(1.0, prof.n_assets_p50 / 64.0))
    era_bonus = 1.0 + 0.25 * prof.ds1_frac + (0.15 if (prof.has_pre06 and prof.has_post09) else 0.0)
    mtl_gain = cfg.phi_mtl**0.35
    info_tokens = (
        prof.t_eff
        * prof.n_blend
        * math.sqrt(prof.feature_rank_eff)
        * breadth_log_gain
        * era_bonus
        * mtl_gain
    )

    t_eff_ref = 1008.0 / us_prior.g_nw
    n_blend_ref = math.sqrt(
        (64.0 / (1.0 + 63.0 * us_prior.rho)) * (64.0 / (1.0 + 63.0 * us_prior.rho_idio))
    )
    info_ref = t_eff_ref * n_blend_ref * math.sqrt(FEATURE_PCA_RANK_RATIO * 169.0)
    info_ratio = max(1e-9, info_tokens / info_ref)
    cap_mult = info_ratio**0.46

    _, _, p0_act, _ = _build_family_structural_fields(
        family=fam,
        width_d=128,
        l_phys=fp.d_min,
        n_assets_peak=prof.n_assets_peak,
        t_train=prof.t_train,
        t_eff=prof.t_eff,
        n_eff_total=prof.n_eff_total,
        d_in=prof.d_in,
        r_ctx=r_ctx,
        tight_vram=False,
    )
    cap_frac = Fraction(cap_mult).limit_denominator(10**9)
    target_act = (p0_act * cap_frac.numerator) // cap_frac.denominator

    w_ideal, l_ideal = WIDTH_DEPTH_LADDER[0]
    for cw, cl in WIDTH_DEPTH_LADDER:
        _, _, act_c, _ = _build_family_structural_fields(
            family=fam,
            width_d=cw,
            l_phys=cl,
            n_assets_peak=prof.n_assets_peak,
            t_train=prof.t_train,
            t_eff=prof.t_eff,
            n_eff_total=prof.n_eff_total,
            d_in=prof.d_in,
            r_ctx=r_ctx,
            tight_vram=False,
        )
        if act_c * cap_frac.denominator <= p0_act * cap_frac.numerator:
            w_ideal, l_ideal = cw, cl
        else:
            break

    # 3. Fail-Closed Blackwell sm_120 Mitigation Ladder (Zero OOM, Exact Fraction Admission)
    cands: list[tuple[int, int]] = [(w_ideal, l_ideal)]
    for cw in (1024, 768, 512, 384, 256, 192, 128, 64):
        if cw < w_ideal:
            cands.append((cw, 2))
    if cands[-1] != (64, 1):
        cands.append((64, 1))

    sel: tuple[Any, ...] | None = None
    for idx_c, (cw, cl) in enumerate(cands):
        tight = (idx_c > 0) or (
            float(hw.hard_cap_per_gpu_gib_exact) <= 8.0 and prof.n_assets_peak >= 1024
        )
        st_fields, tot_p, act_p, ad_p = _build_family_structural_fields(
            family=fam,
            width_d=cw,
            l_phys=cl,
            n_assets_peak=prof.n_assets_peak,
            t_train=prof.t_train,
            t_eff=prof.t_eff,
            n_eff_total=prof.n_eff_total,
            d_in=prof.d_in,
            r_ctx=r_ctx,
            tight_vram=tight,
        )
        def_zc = (prof.n_assets_peak >= 1024) or (cw >= 768)
        def_ckpt = cw >= 768
        mit_steps: list[tuple[bool, bool, int, str]] = [
            (def_zc, def_ckpt, prof.n_assets_peak, "baseline"),
            (True, def_ckpt, prof.n_assets_peak, "zero_copy"),
            (True, True, prof.n_assets_peak, "ckpt"),
        ]
        for ch in (2048, 1024, 512, 256, 128):
            if ch < prof.n_assets_peak:
                mit_steps.append((True, True, ch, f"chunk_{ch}"))
        for zc_t, ck_t, ch_t, tag in mit_steps:
            ok, sw_b, pk_b, sw_g, pk_g = _eval_vram_exact(
                family=fam,
                hw=hw,
                width_d=cw,
                l_phys=cl,
                struct_fields=st_fields,
                total_params=tot_p,
                n_assets_peak=prof.n_assets_peak,
                t_train=prof.t_train,
                use_ckpt=ck_t,
                use_zero_copy=zc_t,
                chunk_n=ch_t,
                mps_workers=1,
                lanes=1,
            )
            if ok:
                sel = (
                    cw,
                    cl,
                    st_fields,
                    tot_p,
                    act_p,
                    ad_p,
                    ck_t,
                    zc_t,
                    ch_t,
                    tag,
                    sw_b,
                    pk_b,
                    sw_g,
                    pk_g,
                )
                break
        if sel is not None:
            break

    if sel is None:
        raise VRAMAdmissionError(
            f"INFEASIBLE_VRAM_BUDGET: {fam} N={prof.n_assets_peak} "
            f"T={prof.t_train} {hw.hardware_id}"
        )

    (
        sel_w,
        sel_l,
        sel_fields,
        tot_p,
        act_p,
        ad_p,
        sel_ckpt,
        sel_zc,
        sel_chunk,
        mit_tag,
        sw_bytes,
        pk_bytes,
        sw_gib,
        pk_gib,
    ) = sel

    # 4. MPS / Multi-Lane Occupancy Scaling within Exact 90% Ceiling
    if hw.supports_mps:
        mps_w = 1
        for w_try in range(hw.max_mps_workers_per_gpu, 0, -1):
            ok_m, _, pk_bm, _, pk_gm = _eval_vram_exact(
                family=fam,
                hw=hw,
                width_d=sel_w,
                l_phys=sel_l,
                struct_fields=sel_fields,
                total_params=tot_p,
                n_assets_peak=prof.n_assets_peak,
                t_train=prof.t_train,
                use_ckpt=sel_ckpt,
                use_zero_copy=sel_zc,
                chunk_n=sel_chunk,
                mps_workers=w_try,
                lanes=1,
            )
            if ok_m:
                mps_w, pk_bytes, pk_gib = w_try, pk_bm, pk_gm
                break
        if mps_w >= 5 and prof.n_assets_peak > 256:
            ok_5, _, pk_b5, _, pk_g5 = _eval_vram_exact(
                family=fam,
                hw=hw,
                width_d=sel_w,
                l_phys=sel_l,
                struct_fields=sel_fields,
                total_params=tot_p,
                n_assets_peak=prof.n_assets_peak,
                t_train=prof.t_train,
                use_ckpt=sel_ckpt,
                use_zero_copy=sel_zc,
                chunk_n=sel_chunk,
                mps_workers=5,
                lanes=1,
            )
            if ok_5:
                mps_w, pk_bytes, pk_gib = 5, pk_b5, pk_g5
        lanes = mps_w * hw.num_gpus
    else:
        mps_w = 1
        lanes = 1
        for l_try in range(hw.max_lanes_total, 0, -1):
            ok_l, _, pk_bl, _, pk_gl = _eval_vram_exact(
                family=fam,
                hw=hw,
                width_d=sel_w,
                l_phys=sel_l,
                struct_fields=sel_fields,
                total_params=tot_p,
                n_assets_peak=prof.n_assets_peak,
                t_train=prof.t_train,
                use_ckpt=sel_ckpt,
                use_zero_copy=sel_zc,
                chunk_n=sel_chunk,
                mps_workers=1,
                lanes=l_try,
            )
            if ok_l:
                lanes, pk_bytes, pk_gib = l_try, pk_bl, pk_gl
                break

    n_tiles_1w = math.ceil(prof.n_assets_peak / 64.0) * math.ceil(sel_w / 64.0)
    waves_1w = round(n_tiles_1w / float(hw.sms_per_gpu), 3)
    occ_packed = round(
        min(1.0, (n_tiles_1w * max(mps_w, lanes)) / float(2 * hw.sms_per_gpu * hw.num_gpus)), 3
    )

    vram_plan = VRAMBudgetV155(
        hardware_id=hw.hardware_id,
        single_worker_bytes=sw_bytes,
        packed_peak_bytes_per_gpu=pk_bytes,
        single_worker_gib=sw_gib,
        packed_peak_gib_per_gpu=pk_gib,
        admission_ceiling_per_gpu_gib_exact=hw.admission_ceiling_per_gpu_gib_exact,
        admission_ceiling_per_gpu_gib=float(hw.admission_ceiling_per_gpu_gib_exact),
        admitted=Fraction(pk_bytes, GIB_BYTES) <= hw.admission_ceiling_per_gpu_gib_exact,
        mitigation_tag=mit_tag,
        use_zero_copy=sel_zc,
        use_activation_checkpointing=sel_ckpt,
        asset_chunk_size=sel_chunk,
        mps_workers_per_gpu=mps_w,
        total_lanes=lanes,
        waves_single_worker=waves_1w,
        sm_occupancy_packed=occ_packed,
    )

    # 5. Epochs, Grad-Accum & Topkis-Monotone Block-Coherent B_SSL*
    epochs = (
        18
        if prof.t_train < 1200
        else (16 if prof.t_train < 3000 else (14 if prof.t_train < 10_000 else 10))
    )
    grad_accum = 8 if prof.t_train >= 500 else 4
    b_ssl, ssl_eff, ssl_cold, _ = solve_optimal_b_ssl(
        fp.tau_mem_days,
        grad_accum,
        prof.ds1_sessions,
        prof.ds2_sessions,
        gamma_drift=cfg.gamma_drift_ssl,
    )
    ssl_reset_pct = round(
        (100.0 / float(b_ssl)) if (prof.ds1_sessions > 0 and prof.ds2_sessions > 0) else 0.0, 2
    )

    # 6. Marchenko-Pastur BBP Spectral-Damped Cautious Muon + Exact AS6-08 WD Bijection
    m_n = sel_w / 128.0
    n_eff_ref = 64.0 / (1.0 + 63.0 * us_prior.rho)
    s_b = min(2.25, math.sqrt(max(1e-9, prof.cs_eff / n_eff_ref)))
    m_b_fin = (grad_accum / 8.0) * (s_b**2)
    m_d_dur = (prof.t_eff * epochs) / (t_eff_ref * 8.0)
    s_sde = max(0.35, min(2.0, math.sqrt(max(1e-9, m_b_fin / max(1e-9, m_d_dur)))))

    muon_lr_scale = round(max(1.25, min(2.50, 1.50 * (s_b**0.35))), 4)
    b_eff_grad = float(grad_accum) * math.sqrt(prof.cs_eff * prof.cs_pr)
    snr_bbp = math.sqrt(b_eff_grad / float(sel_w))
    tau_mult = round(max(0.80, min(2.20, 1.85 / (max(0.40, snr_bbp) ** 0.45))), 4)
    spectral_mode = (
        "gavish_donoho"
        if (sel_w >= 192 and prof.t_eff >= 2000.0 and snr_bbp >= 1.80)
        else "tikhonov"
    )
    mp_atten = round(1.0 / math.sqrt(1.0 + tau_mult * tau_mult), 4)

    adamw_lr = (fp.base_lr / m_n) * s_sde
    muon_lr = muon_lr_scale * adamw_lr
    adamw_wd = min(0.10, fp.base_wd * m_n * s_sde)
    muon_wd = adamw_wd / muon_lr_scale
    as608_rel_err = abs(muon_lr * muon_wd - adamw_lr * adamw_wd) / max(1e-30, adamw_lr * adamw_wd)

    opt_plan = OptimizerSpectralPlanV155(
        use_wsd_bema_tail=False,
        schedule_free_polyak=True,
        static_bytes_per_param=STATIC_BYTES_PER_PARAM_V155,
        adamw_lr=adamw_lr,
        muon_lr=muon_lr,
        muon_lr_scale=muon_lr_scale,
        adamw_wd=adamw_wd,
        muon_wd=muon_wd,
        as608_rel_err=as608_rel_err,
        s_sde=round(s_sde, 4),
        snr_bbp=round(snr_bbp, 4),
        spectral_mode=spectral_mode,
        tau_mult=tau_mult,
        mp_noise_atten=mp_atten,
        readout_l2_init=0.0,
        readout_parseval_enabled=False,
        router_lr_scale=0.50 if fam == "F4" else 1.0,
        tabm_w1_optimizer="adamw" if fam == "F5" else None,
        tabm_w1_lr=adamw_lr if fam == "F5" else None,
        tabm_w1_wd=0.03 if fam == "F5" else None,
    )

    # 7. Exact Rational EMA Burn-In ReDo Maturity, Cadence & FWER Threshold
    steps_per_ep = max(1, math.ceil(prof.t_train / float(grad_accum)))
    beta_frac = Fraction(fp.redo_beta)
    one_minus_beta = Fraction(1, 1) - beta_frac
    m_mature_floor = max(16, math.ceil(Fraction(2, 1) / one_minus_beta))
    m_mature_ceil = min(64, math.ceil(Fraction(9, 2) / one_minus_beta))
    if beta_frac <= Fraction(9, 10):
        m_mature_ceil = min(48, m_mature_ceil)
    m_mature = max(m_mature_floor, min(m_mature_ceil, round(0.20 * steps_per_ep)))
    redo_cadence = max(m_mature, min(128, max(m_mature, steps_per_ep // 2)))
    tau_dorm = round(
        max(
            0.015,
            min(
                0.060,
                fp.redo_base_tau
                * ((128.0 / float(sel_w)) ** 0.15)
                * ((1000.0 / max(250.0, prof.n_eff_total / 100.0)) ** 0.05),
            ),
        ),
        4,
    )
    cooldown_ep = 2 if epochs >= 10 else 1

    redo_plan = ReDoPlasticityPlanV155(
        redo_target=fp.redo_target,
        redo_beta=float(beta_frac),
        m_mature=m_mature,
        redo_cadence=redo_cadence,
        tau_dorm=tau_dorm,
        cooldown_epochs=cooldown_ep,
    )

    struct_plan = FamilyStructuralPlanV155(
        total_params=tot_p,
        active_params=act_p,
        target_active_params=target_act,
        per_pass_adapter_params=ad_p,
        per_pass_adapter_frac=float(ad_p) / float(tot_p),
        **sel_fields,
    )

    # 8. Complete Canonical SHA-256 Plan Digest & Mandatory Fail-Closed Certification
    ssl_warm_eff_r = round(ssl_eff, 4)
    ssl_cold_r = round(ssl_cold * 100.0, 2)
    plan_sha = _compute_plan_sha256_from_parts(
        version=AUTOSIZE_V15_5_VERSION,
        precision_policy=cfg.precision_policy,
        family=fam,
        market=prof.market,
        stage=stg,
        hardware_id=hw.hardware_id,
        profile=prof,
        structural=struct_plan,
        optimizer=opt_plan,
        redo=redo_plan,
        context=ctx_plan,
        vram=vram_plan,
        epochs=epochs,
        grad_accum=grad_accum,
        b_ssl=b_ssl,
        ssl_reset_rate_pct=ssl_reset_pct,
        ssl_warm_efficiency=ssl_warm_eff_r,
        ssl_cold_loss_pct=ssl_cold_r,
    )

    plan = FamilyAutoSizePlanV155(
        version=AUTOSIZE_V15_5_VERSION,
        precision_policy=cfg.precision_policy,
        family=fam,
        market=prof.market,
        stage=stg,
        hardware_id=hw.hardware_id,
        profile=prof,
        structural=struct_plan,
        optimizer=opt_plan,
        redo=redo_plan,
        context=ctx_plan,
        vram=vram_plan,
        epochs=epochs,
        grad_accum=grad_accum,
        b_ssl=b_ssl,
        ssl_reset_rate_pct=ssl_reset_pct,
        ssl_warm_efficiency=ssl_warm_eff_r,
        ssl_cold_loss_pct=ssl_cold_r,
        plan_sha256=plan_sha,
    )
    verify_autosize_v15_5_plan_invariants(plan)
    return plan


# ---------------------------------------------------------------------------
# 9. Exact Rational Heterogeneous 5-Family Multi-GPU Wave Packing
# ---------------------------------------------------------------------------
def pack_five_family_wave_schedule_v15_5(
    plans: Sequence[FamilyAutoSizePlanV155],
    hardware_id: str | HardwareSpecV155,
) -> HeterogeneousWaveScheduleV155:
    """Deterministic exact-Fraction FFD/least-loaded multi-GPU bin-packing (<= 90% cap)."""
    hw = get_hardware_spec_v155(hardware_id)
    if not isinstance(plans, Sequence) or isinstance(plans, (str, bytes)) or len(plans) == 0:
        raise AutoSizeV155Error("plans must be a non-empty sequence of FamilyAutoSizePlanV155")

    seen_fams: set[str] = set()
    items: list[tuple[str, int]] = []
    ceil_bytes_exact = hw.admission_ceiling_per_gpu_gib_exact * GIB_BYTES

    for p in plans:
        if not isinstance(p, FamilyAutoSizePlanV155):
            raise TypeError(f"Expected FamilyAutoSizePlanV155, got {type(p).__name__}")
        verify_autosize_v15_5_plan_invariants(p)
        if p.hardware_id != hw.hardware_id:
            raise AutoSizeV155Error(
                f"Hardware mismatch: plan {p.family} targets {p.hardware_id}, "
                f"expected {hw.hardware_id}"
            )
        if p.family in seen_fams:
            raise AutoSizeV155Error(f"Duplicate family {p.family!r} in wave schedule")
        seen_fams.add(p.family)
        if Fraction(p.vram.single_worker_bytes, 1) > ceil_bytes_exact:
            raise VRAMAdmissionError(
                f"Single-worker plan {p.family} exceeds 90% GPU ceiling "
                f"({p.vram.single_worker_gib} GiB)"
            )
        items.append((p.family, p.vram.single_worker_bytes))

    rem = sorted(items, key=lambda kv: (-kv[1], kv[0]))
    waves_out: list[tuple[WaveGPUSlotV155, ...]] = []
    while rem:
        gpu_fams: list[list[str]] = [[] for _ in range(hw.num_gpus)]
        gpu_loads: list[int] = [0 for _ in range(hw.num_gpus)]
        nxt: list[tuple[str, int]] = []
        for fid, sw_b in rem:
            best_g = -1
            best_load: int | None = None
            for gi in range(hw.num_gpus):
                if Fraction(gpu_loads[gi] + sw_b, 1) <= ceil_bytes_exact and (
                    best_load is None or gpu_loads[gi] < best_load
                ):
                    best_load = gpu_loads[gi]
                    best_g = gi
            if best_g >= 0:
                gpu_fams[best_g].append(fid)
                gpu_loads[best_g] += sw_b
            else:
                nxt.append((fid, sw_b))
        if len(nxt) == len(rem):
            raise VRAMAdmissionError("WAVE_PACKING_STALLED: item cannot fit in empty GPU")
        slots = tuple(
            WaveGPUSlotV155(
                gpu_index=gi,
                families=tuple(gpu_fams[gi]),
                packed_bytes=gpu_loads[gi],
                packed_gib=round(gpu_loads[gi] / float(GIB_BYTES), 4),
                ceiling_gib_exact=hw.admission_ceiling_per_gpu_gib_exact,
            )
            for gi in range(hw.num_gpus)
            if gpu_fams[gi]
        )
        waves_out.append(slots)
        rem = nxt

    total_sw_bytes = sum(b for _, b in items)
    return HeterogeneousWaveScheduleV155(
        hardware_id=hw.hardware_id,
        num_gpus=hw.num_gpus,
        ceiling_per_gpu_gib_exact=hw.admission_ceiling_per_gpu_gib_exact,
        total_single_worker_gib=round(total_sw_bytes / float(GIB_BYTES), 4),
        num_waves=len(waves_out),
        waves=tuple(waves_out),
    )


# ---------------------------------------------------------------------------
# 10. Mandatory AS155-K01..K12 Plan Invariant Certifier
# ---------------------------------------------------------------------------
def verify_autosize_v15_5_plan_invariants(
    plan: FamilyAutoSizePlanV155,
    *,
    require_zero_torch: bool = False,
) -> dict[str, bool]:
    """Fail-closed programmatic verifier for ALL 12 AutoSize-V15.5 falsification gates."""
    if not isinstance(plan, FamilyAutoSizePlanV155):
        raise TypeError(f"Expected FamilyAutoSizePlanV155, got {type(plan).__name__}")
    req_zero_torch = _require_strict_bool(require_zero_torch, "require_zero_torch")

    # K01: Mode-A Discovery seal & full profile integrity re-derivation
    prof = _revalidate_profile_integrity(plan.profile)
    if prof.min_epoch_day < MIN_MODE_A_EPOCH_DAY or prof.max_epoch_day > DISCOVERY_MAX_EPOCH_DAY:
        raise InvariantViolationError("AS155-K01_MODE_A_BOUNDS_FAILED")
    if plan.market != prof.market:
        raise InvariantViolationError("AS155-K01_MARKET_MISMATCH")
    validate_stage(plan.stage)

    # K02: Exact rational 90% VRAM admission + ceiling & worker/chunk bounds
    hw = get_hardware_spec_v155(plan.hardware_id)
    vram = plan.vram
    if vram.hardware_id != hw.hardware_id:
        raise InvariantViolationError("AS155-K02_VRAM_HW_MISMATCH")
    if vram.admission_ceiling_per_gpu_gib_exact != hw.admission_ceiling_per_gpu_gib_exact:
        raise InvariantViolationError("AS155-K02_TAMPERED_CEILING_FRACTION")
    if (
        vram.single_worker_bytes <= 0
        or vram.packed_peak_bytes_per_gpu < vram.single_worker_bytes
        or not (1 <= vram.asset_chunk_size <= prof.n_assets_peak)
        or not (1 <= vram.mps_workers_per_gpu <= hw.max_mps_workers_per_gpu)
        or not (1 <= vram.total_lanes <= hw.max_lanes_total)
        or type(vram.use_zero_copy) is not bool
        or type(vram.use_activation_checkpointing) is not bool
    ):
        raise InvariantViolationError("AS155-K02_VRAM_BOUNDS_FAILED")
    exact_pk = Fraction(vram.packed_peak_bytes_per_gpu, GIB_BYTES)
    if (not vram.admitted) or exact_pk > hw.admission_ceiling_per_gpu_gib_exact:
        raise InvariantViolationError(
            f"AS155-K02_VRAM_ADMISSION_FAILED: "
            f"{float(exact_pk):.4f} > {float(hw.admission_ceiling_per_gpu_gib_exact):.4f}"
        )

    # K03: AS6-08 WD bijection + Schedule-Free 20 B/p + finite positive LR/WD bounds
    opt = plan.optimizer
    if opt.use_wsd_bema_tail or (not opt.schedule_free_polyak) or opt.static_bytes_per_param != 20:
        raise InvariantViolationError("AS155-K03_SCHEDULE_FREE_20BP_LOCK_FAILED")
    opt_floats = (
        opt.adamw_lr,
        opt.muon_lr,
        opt.muon_lr_scale,
        opt.adamw_wd,
        opt.muon_wd,
        opt.as608_rel_err,
        opt.s_sde,
        opt.snr_bbp,
        opt.tau_mult,
        opt.mp_noise_atten,
        opt.readout_l2_init,
        opt.router_lr_scale,
    )
    if not all(math.isfinite(float(v)) for v in opt_floats):
        raise InvariantViolationError("AS155-K03_NON_FINITE_OPTIMIZER_FIELD")
    if not (1.25 <= opt.muon_lr_scale <= 2.50):
        raise InvariantViolationError(f"AS155-K03_MUON_SCALE_OUT_OF_RANGE: {opt.muon_lr_scale}")
    if opt.adamw_lr <= 0.0 or opt.muon_lr <= 0.0 or opt.adamw_wd < 0.0 or opt.muon_wd < 0.0:
        raise InvariantViolationError("AS155-K03_INVALID_LR_OR_WD_SIGN")
    exp_muon_lr = opt.muon_lr_scale * opt.adamw_lr
    if not (abs(opt.muon_lr - exp_muon_lr) <= 1e-14 * max(1e-30, exp_muon_lr)):
        raise InvariantViolationError("AS155-K03_MUON_LR_SCALE_MISMATCH")
    if not (0.35 <= opt.s_sde <= 2.0 and opt.snr_bbp > 0.0 and 0.0 < opt.mp_noise_atten <= 1.0):
        raise InvariantViolationError("AS155-K03_SDE_OR_MP_BOUNDS_FAILED")
    recomp_err = abs(opt.muon_lr * opt.muon_wd - opt.adamw_lr * opt.adamw_wd) / max(
        1e-30, opt.adamw_lr * opt.adamw_wd
    )
    if not (math.isfinite(recomp_err) and recomp_err <= 1e-14 and opt.as608_rel_err <= 1e-14):
        raise InvariantViolationError(f"AS155-K03_AS608_BIJECTION_FAILED: {recomp_err:.3e}")

    # K04: BBP spectral switching consistency
    st = plan.structural
    if plan.epochs < 1 or plan.grad_accum < 1:
        raise InvariantViolationError("AS155-K04_INVALID_EPOCHS_OR_ACCUM")
    if (
        st.width_d < 64
        or st.depth_l_phys < 1
        or st.total_params < st.active_params
        or st.active_params <= 0
    ):
        raise InvariantViolationError("AS155-K04_STRUCTURAL_BOUNDS_FAILED")
    raw_snr_bbp = math.sqrt(
        (float(plan.grad_accum) * math.sqrt(prof.cs_eff * prof.cs_pr)) / float(st.width_d)
    )
    exp_mode_exact = (
        "gavish_donoho"
        if (st.width_d >= 192 and prof.t_eff >= 2000.0 and raw_snr_bbp >= 1.80)
        else "tikhonov"
    )
    if opt.spectral_mode != exp_mode_exact or not (0.80 <= opt.tau_mult <= 2.20):
        raise InvariantViolationError(
            f"AS155-K04_SPECTRAL_MODE_FAILED: got={opt.spectral_mode}, exp={exp_mode_exact}"
        )

    # K05: Standalone F1..F5 (#419) & Theorem 1.2 exemptions
    validate_standalone_family(plan.family)
    if st.family != plan.family:
        raise InvariantViolationError("AS155-K05_STRUCTURAL_FAMILY_MISMATCH")
    if opt.readout_l2_init != 0.0 or opt.readout_parseval_enabled:
        raise InvariantViolationError("AS155-K05_THEOREM_1_2_READOUT_EXEMPTION_FAILED")
    if plan.family == "F5" and (opt.tabm_w1_optimizer != "adamw" or opt.tabm_w1_wd != 0.03):
        raise InvariantViolationError("AS155-K05_F5_TABM_W1_ADAMW_EXEMPTION_FAILED")
    if plan.family == "F4" and (opt.router_lr_scale != 0.50 or st.era_absent_tools != 6):
        raise InvariantViolationError("AS155-K05_F4_ROUTER_AND_ERA_ABSENT_FAILED")

    # K06: F2 hard LI-RMT <= 54.0 MiB
    if plan.family == "F2" and (
        st.li_rmt_bytes is None
        or st.k_rmt is None
        or st.k_rmt < 4
        or st.li_rmt_bytes > F2_LI_RMT_HARD_CAP_BYTES
    ):
        raise InvariantViolationError(f"AS155-K06_F2_LI_RMT_CAP_FAILED: {st.li_rmt_bytes}")

    # K07: L//2 2-pass parameter sharing & Complete(d)P scaling (NaN-safe)
    exp_leff = 2 * st.depth_l_phys if st.enable_l2_two_pass else st.depth_l_phys
    if (
        st.depth_l_eff != exp_leff
        or (not st.single_zero_pass2_gate)
        or not (math.isfinite(st.per_pass_adapter_frac) and 0.0 <= st.per_pass_adapter_frac < 0.01)
    ):
        raise InvariantViolationError("AS155-K07_L2_TWO_PASS_INVARIANT_FAILED")
    exp_scale = 1.0 / float(st.depth_l_eff)
    if not (
        math.isfinite(st.complete_dp_branch_scale)
        and abs(st.complete_dp_branch_scale - exp_scale) <= 1e-15
    ):
        raise InvariantViolationError("AS155-K07_COMPLETE_DP_SCALE_FAILED")

    # K08: Block-coherent B_SSL* exact grad_accum alignment & SSL bounds
    if plan.b_ssl < plan.grad_accum or (plan.b_ssl % plan.grad_accum) != 0:
        raise InvariantViolationError(
            f"AS155-K08_B_SSL_ALIGNMENT_FAILED: {plan.b_ssl} % {plan.grad_accum}"
        )
    if not (
        math.isfinite(plan.ssl_reset_rate_pct)
        and 0.0 <= plan.ssl_reset_rate_pct <= 100.0
        and math.isfinite(plan.ssl_warm_efficiency)
        and 0.0 <= plan.ssl_warm_efficiency <= 1.0
        and math.isfinite(plan.ssl_cold_loss_pct)
        and 0.0 <= plan.ssl_cold_loss_pct <= 100.0
    ):
        raise InvariantViolationError("AS155-K08_SSL_DIAGNOSTIC_BOUNDS_FAILED")

    # K09: Exact rational ReDo ordering (NaN-safe)
    rd = plan.redo
    if not (16 <= rd.m_mature <= 64 and rd.m_mature <= rd.redo_cadence <= 128):
        raise InvariantViolationError(
            f"AS155-K09_REDO_ORDERING_FAILED: {rd.m_mature}/{rd.redo_cadence}"
        )
    if not (
        math.isfinite(rd.tau_dorm)
        and 0.015 <= rd.tau_dorm <= 0.060
        and rd.cooldown_epochs in (1, 2)
    ):
        raise InvariantViolationError("AS155-K09_REDO_BOUNDS_FAILED")

    # K10: Wave 3H Macro IB <= 0.040 universal gate (Shell 5 >= 1200, NaN-safe)
    cx = plan.context
    exp_s4 = prof.t_eff >= SHELL4_T_EFF_MIN
    exp_s5 = prof.t_eff >= SHELL5_T_EFF_MIN
    exp_p_macro = (SHELL4_DIM if exp_s4 else 0) + (SHELL5_DIM if exp_s5 else 0)
    if (
        (not cx.shell1_to_3_on)
        or (not cx.zero_init_native_hook)
        or cx.shell4_on != exp_s4
        or cx.shell5_on != exp_s5
        or cx.p_macro_active != exp_p_macro
    ):
        raise InvariantViolationError("AS155-K10_SHELL_GATE_MISMATCH")
    exp_ib = 0.0 if exp_p_macro == 0 else (float(cx.r_ctx) * float(exp_p_macro)) / prof.t_eff
    if not (
        math.isfinite(cx.ib_var_ratio)
        and abs(cx.ib_var_ratio - exp_ib) <= 1e-12
        and cx.ib_var_ratio <= MACRO_IB_RATIO_CAP + 1e-12
    ):
        raise InvariantViolationError(f"AS155-K10_IB_CAP_EXCEEDED: {cx.ib_var_ratio}")

    # K11: Zero-torch diagnostic check (opt-in so live PyTorch runners never crash!)
    if req_zero_torch:
        assert_zero_torch_loaded()

    # K12: Strict FP32/FP64, head geometry & complete canonical digest integrity
    if plan.precision_policy not in _ALLOWED_PRECISION_POLICIES:
        raise InvariantViolationError("AS155-K12_PRECISION_POLICY_FAILED")
    if st.num_heads <= 0 or (st.num_heads & (st.num_heads - 1)) != 0:
        raise InvariantViolationError("AS155-K12_HEADS_NOT_POWER_OF_2")
    if st.width_d % st.num_heads != 0 or st.head_dim != st.width_d // st.num_heads:
        raise InvariantViolationError("AS155-K12_HEAD_DIM_MISMATCH")
    if not (16 <= st.head_dim <= 128) or st.mem_table_cap < prof.n_assets_peak:
        raise InvariantViolationError("AS155-K12_HEAD_OR_MEM_BOUNDS_FAILED")
    expected_sha = _compute_plan_sha256_from_parts(
        version=plan.version,
        precision_policy=plan.precision_policy,
        family=plan.family,
        market=plan.market,
        stage=plan.stage,
        hardware_id=plan.hardware_id,
        profile=prof,
        structural=st,
        optimizer=opt,
        redo=rd,
        context=cx,
        vram=vram,
        epochs=plan.epochs,
        grad_accum=plan.grad_accum,
        b_ssl=plan.b_ssl,
        ssl_reset_rate_pct=plan.ssl_reset_rate_pct,
        ssl_warm_efficiency=plan.ssl_warm_efficiency,
        ssl_cold_loss_pct=plan.ssl_cold_loss_pct,
    )
    if plan.plan_sha256 != expected_sha:
        raise InvariantViolationError("AS155-K12_PLAN_SHA256_TAMPERED")

    return {f"AS155-K{i:02d}": True for i in range(1, 13)}


# ---------------------------------------------------------------------------
# 11. Active Tier-1 Tooling: Live Z3 5.5.0 Universal SMT Formal Proofs
# ---------------------------------------------------------------------------
def run_z3_universal_proofs_v15_5() -> tuple[Z3ProofReceiptV155, ...]:
    """Run all 5 universal AutoSize-V15.5 SMT proofs via Z3 (non-vacuity + UNSAT)."""
    import z3  # Lazy Tier-1 import so base module stays pure stdlib + NumPy

    ver = str(z3.get_version_string())
    receipts: list[Z3ProofReceiptV155] = []

    def _prove(tid: str, desc: str, premises: list[Any], bad_event: Any) -> None:
        s_prem = z3.Solver()
        s_prem.add(*premises)
        prem_res = str(s_prem.check())
        s_neg = z3.Solver()
        s_neg.add(*premises)
        s_neg.add(bad_event)
        neg_res = str(s_neg.check())
        ok = prem_res == "sat" and neg_res == "unsat"
        receipts.append(
            Z3ProofReceiptV155(
                theorem_id=tid,
                description=desc,
                z3_version=ver,
                premises_sat=prem_res,
                negation_check=neg_res,
                proved=ok,
            )
        )
        if not ok:
            raise InvariantViolationError(
                f"{tid}_Z3_PROOF_FAILED: premises={prem_res}, negation={neg_res}"
            )

    # T1: Universal Driscoll-Kraay & AS6-03 Participation Ratio Bounds
    n_r, rho_r = z3.Reals("N rho")
    m_dk = n_r / (1 + (n_r - 1) * rho_r)
    pr_r = n_r / (1 + (n_r - 1) * rho_r * rho_r)
    _prove(
        "Z3-AS155-T1",
        "Universal Driscoll-Kraay M(N)<=1/rho, PR(N)<=1/rho^2, M(N)<=PR(N)<=N",
        [n_r >= 1, rho_r > 0, rho_r <= 1],
        z3.Or(m_dk > 1 / rho_r, pr_r > 1 / (rho_r * rho_r), m_dk > pr_r, pr_r > n_r),
    )

    # T2: Universal AS6-08 WD Bijection & s_mu <= 3.0
    eta_a, wd_a, s_mu = z3.Reals("eta_A wd_A s_mu")
    eta_m = s_mu * eta_a
    wd_m = wd_a / s_mu
    _prove(
        "Z3-AS155-T2",
        "Universal AS6-08 eta_mu*wd_mu == eta_A*wd_A & s_mu <= 3.0",
        [eta_a > 0, wd_a > 0, s_mu >= z3.Q(5, 4), s_mu <= z3.Q(5, 2)],
        z3.Or(eta_m * wd_m != eta_a * wd_a, s_mu > 3),
    )

    # T3: Universal Rational ReDo Ordering (16 <= m_mature <= 64, m_mature <= K_cad <= 128)
    s_ep, r_raw, m_min, m_max = z3.Ints("S_ep r_raw m_min m_max")
    m_cl = z3.If(r_raw < m_min, m_min, z3.If(r_raw > m_max, m_max, r_raw))
    half_s = s_ep / 2
    k_hi = z3.If(half_s > 128, 128, half_s)
    k_cad = z3.If(k_hi < m_cl, m_cl, k_hi)
    _prove(
        "Z3-AS155-T3",
        "Universal Rational ReDo Ordering 16<=m_mature<=64 & m_mature<=K_cad<=128",
        [
            s_ep >= 1,
            r_raw >= 0,
            z3.Or(z3.And(m_min == 20, m_max == 45), z3.And(m_min == 40, m_max == 64)),
        ],
        z3.Or(m_cl < 16, m_cl > 64, k_cad < m_cl, k_cad > 128),
    )

    # T4: Universal Wave 3H Macro IB Cap <= 0.040 (Shell 4 >= 400, Shell 5 >= 1200)
    t_eff_r = z3.Real("T_eff")
    r_fl = z3.Int("r_fl")
    p_act = z3.If(
        t_eff_r >= 1200, z3.RealVal(24), z3.If(t_eff_r >= 400, z3.RealVal(6), z3.RealVal(0))
    )
    r_ctx_z = z3.If(r_fl < 2, 2, z3.If(r_fl > 16, 16, r_fl))
    _prove(
        "Z3-AS155-T4",
        "Universal Wave 3H Macro IB r_ctx*p_active/T_eff <= 0.040 (Shell 4>=400, Shell 5>=1200)",
        [
            t_eff_r >= 400,
            z3.ToReal(r_fl) <= z3.Q(1, 25) * t_eff_r / p_act,
            z3.ToReal(r_fl + 1) > z3.Q(1, 25) * t_eff_r / p_act,
        ],
        z3.Or(r_ctx_z < 2, r_ctx_z > 16, z3.ToReal(r_ctx_z) * p_act > z3.Q(1, 25) * t_eff_r),
    )

    # T5: Universal F2 Hard LI-RMT <= 54 MiB & k_rmt >= 4
    n_i, d_i, k_max, k_des = z3.Ints("Ni Di k_max k_des")
    bpk = 108 * d_i + 12 * n_i
    k_rmt_z = z3.If(k_des <= k_max, k_des, k_max)
    _prove(
        "Z3-AS155-T5",
        "Universal F2 LI-RMT <= 54 MiB & k_rmt >= 4 for N in [1,15300], D in [64,1024]",
        [
            n_i >= 1,
            n_i <= 15_300,
            d_i >= 64,
            d_i <= 1024,
            k_des >= 4,
            k_des <= 24,
            k_max * bpk <= F2_LI_RMT_HARD_CAP_BYTES,
            (k_max + 1) * bpk > F2_LI_RMT_HARD_CAP_BYTES,
        ],
        z3.Or(k_rmt_z < 4, k_rmt_z * bpk > F2_LI_RMT_HARD_CAP_BYTES),
    )

    return tuple(receipts)


__all__ = [
    "AUTOSIZE_V15_5_VERSION",
    "CERTIFIED_V15_FILENAME",
    "CERTIFIED_V15_SHA256",
    "DEFAULT_D_IN_V155",
    "DISCOVERY_MAX_EPOCH_DAY",
    "DS1_MAX_EPOCH_DAY",
    "F2_LI_RMT_HARD_CAP_BYTES",
    "F2_LI_RMT_HARD_CAP_MIB",
    "FAMILY_PRIORS_V155",
    "GAMMA_DRIFT_SSL_DEFAULT",
    "GIB_BYTES",
    "GPU_BYTES_PER_ASSET_V155",
    "GPU_SCALAR_PER_SESS_V155",
    "HARDWARE_SPECS_V155",
    "MACRO_IB_RATIO_CAP",
    "MARKET_PRIORS_V155",
    "MIB_BYTES",
    "MIN_MODE_A_EPOCH_DAY",
    "MODE_B_EPOCH_DAY",
    "PHI_MTL_V155",
    "RESERVE_2006_START_DAY",
    "RESERVE_2009_END_DAY",
    "SHELL4_DIM",
    "SHELL4_T_EFF_MIN",
    "SHELL5_DIM",
    "SHELL5_T_EFF_MIN",
    "STANDALONE_FAMILIES",
    "STATIC_BYTES_PER_PARAM_V155",
    "STRICT_FP32_POLICY",
    "VALID_STAGES",
    "WIDTH_DEPTH_LADDER",
    "AutoSizeV155Config",
    "AutoSizeV155Error",
    "AutoSizeV155SealError",
    "CrossFamilyMixingError",
    "DatasetProfileV155",
    "FamilyAutoSizePlanV155",
    "FamilyPriorV155",
    "FamilyStructuralPlanV155",
    "HardwareSpecV155",
    "HeterogeneousWaveScheduleV155",
    "InvariantViolationError",
    "MarketPriorV155",
    "OptimizerSpectralPlanV155",
    "PrecisionPolicyViolationError",
    "ReDoPlasticityPlanV155",
    "VRAMAdmissionError",
    "VRAMBudgetV155",
    "Wave3HContextPlanV155",
    "WaveGPUSlotV155",
    "Z3ProofReceiptV155",
    "apply_damped_polar_fp64",
    "assert_zero_torch_loaded",
    "gavish_donoho_omega",
    "get_hardware_spec_v155",
    "head_count_for_width",
    "inspect_dataset_profile_v15_5",
    "pack_five_family_wave_schedule_v15_5",
    "run_z3_universal_proofs_v15_5",
    "solve_family_autosize_v15_5",
    "solve_optimal_b_ssl",
    "ssl_warm_efficiency",
    "validate_market",
    "validate_mode_a_artifact_path",
    "validate_mode_a_epoch_days",
    "validate_stage",
    "validate_standalone_family",
    "verify_autosize_v15_5_plan_invariants",
    "verify_wave3c_upstream_pin",
]
