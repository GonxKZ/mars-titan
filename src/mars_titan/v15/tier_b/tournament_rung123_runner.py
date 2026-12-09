"""V15 Tier B Add-On: Executable 3-Rung Rival-Distinctions Tournament Runner & ZeroCopySessionStore.

Clean-room, fail-closed execution framework grounded directly in
``docs/research/v15_carbon_rival_distinctions_tournament.md`` implementing:

1. ``RivalDistinctionSpec``, ``CanonicalTournamentRegistry``, and ``TrialLedger``:
   Pre-registers ALL ``K = 44`` rival distinction arms across Brackets ``0..5`` strictly over
   the 5 canonical families (``F1``, ``F2``, ``F3``, ``F4``, ``F5`` ONLY — rejecting any 6th
   family fail-closed!) plus Bracket 0 tabular floor controls (``B1-Arm A``, ``B1-Arm B``), with
   immutable SHA-256 ``registry_digest`` and an append-only anti-p-hacking trial ledger that
   forbids silent unlogged trials and post-hoc ``K`` shrinkage.
2. ``ZeroCopySessionStore`` (+ ``DualDatasetZeroCopyContainer``):
   Pure IEEE-754 ``FP32`` bounded-RAM streaming session store supporting
   ``DATASET_1926_UNIFIED`` and ``DATASET_2000_UNIFIED`` (+ optional ``B9`` high-density public
   sources) with strict ``FM-8`` partition isolation (``0.000e+00`` cross-market bleed),
   ``ERA_ABSENT (-1)`` mask honesty, strict Mode A (``< 2024-01-01T00:00:00Z``) seal enforcement,
   2-slot double-buffered chunk iteration, and exact per-slot / dual-slot VRAM accounting proving
   ``<= 32.0 GiB`` target / ``<= 42.0 GiB`` hard cap per slot for dual-parallel
   ``RTX PRO 6000 Blackwell sm_120`` (``max_parallel <= 2``) training.
3. ``ThreeRungCampaignOrchestrator``, ``UserApprovalGate``, and ``ModeBOneShotRevealGate``:
   - **Rung 1 (GB10, 1-year ~252 sessions Mode A):** Runs all 12 deterministic binary engineering
     checks (pure IEEE FP32 ``#1934``, zero NaN/Inf, strict Mode A seal, ``0.000e+00`` prefix
     causality, ``0.000e+00`` FM-8 isolation, Single-Zero ``W_out=0``, ``enabled=False == 0.0``,
     5-family closure, ``ERA_ABSENT=-1`` honesty, all 45 B7 metrics, all 9 robustness protocols,
     bit-exact checkpoint round-trip) and stamps ``scientific_selection_permitted=False``.
   - **Rung 2 (GB10, Multi-Regime Mode A Tournament, ``T >= 1000`` sessions):** Evaluates
     competing arms via B7 ``V15Canonical45MetricsEngine`` + 9 robustness protocols, computes exact
     ``K``-adjusted ``DSR >= 0.95``, embargoed ``CSCV PBO < 0.25``, Hansen ``SPA`` & Romano-Wolf
     ``StepM`` ``p < 0.05`` against ``B1`` floor, and Hansen-Lunde-Nason ``MCS``, executes
     automatic zero-ego kill criteria (locking losing arms' ``W_out=0`` shut), and emits an
     immutable ``Rung2SelectionVerdict`` + SHA-256 digest.
   - **Hard Stop ``UserApprovalGate``:** Programmatically blocks Rung 3 until caller supplies an
     explicit cryptographically signed ``UserApprovalReceipt`` (alias ``UserApprovalToken``)
     binding the exact ``rung2_verdict_sha256``, ``registry_digest``, ``approved_by``, and
     ``max_parallel_slots <= 2``.
   - **Rung 3 (RTX PRO 6000 ``sm_120``, 96 GB ECC, Pure ``FP32``, ``max_parallel <= 2``):**
     Builds a deterministic wave schedule over BOTH unified datasets using B7's
     ``V15EffectiveInfoAutoSizer``, strictly enforcing ``max_parallel <= 2``,
     ``<= 42.0 GiB/slot``, ``<= 84.0 GiB`` total, ``<= 94 SMs/slot``, pure IEEE ``FP32``, and a
     single-shot Mode B (``>= 2024-01-01T00:00:00Z``) reveal gate requiring a certified B7
     ``Stage5GateReceipt``.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import io
import itertools
import json
import math
import secrets
import shutil
import tempfile
import threading
import warnings
import weakref
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import torch
from scipy import stats
from torch import Tensor, nn

from mars_titan.evaluation.predictive_ability import model_confidence_set
from mars_titan.ops.blackwell_async_concurrency import (
    StrictFP32ViolationError,
    assert_strict_ieee_fp32_runtime_policy,
    enforce_strict_ieee_fp32_knobs,
)
from mars_titan.ops.blackwell_fp32_profile import HARDWARE_SPECS, BlackwellProfile
from mars_titan.v15.contracts.types import (
    EARLIEST_VALID_TS_NS,
    ERA_ABSENT,
    INT64_MAX,
    INT64_MIN,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    InstrumentType,
    MarketId,
    SealViolationError,
)
from mars_titan.v15.stats.certification_v15 import (
    DependentDSRResult,
    DSRLSResult,
    RomanoWolfResult,
    SPAResult,
    dsr_dependent_bootstrap,
    dsr_ls,
    effective_trials_from_correlation,
    hansen_spa_test,
    lo_2002_sharpe,
    romano_wolf_stepm,
    sharpe_hac_se,
)
from mars_titan.v15.tier_b.gbdt_neural_residual import (
    DifferentiableObliviousTreeBranch,
    ObliviousTreeBranchConfig,
    TabularNeuralResidualModel,
)
from mars_titan.v15.tier_b.intra_family_deep_coupling import (
    CANONICAL_FIVE_FAMILIES,
    FM8_INSTRUMENT_STRIDE,
    LEGAL_FM8_PARTITION_IDS,
)
from mars_titan.v15.tier_b.metrics_45_autosize_audit import (
    CANONICAL_45_METRIC_NAMES,
    EffectiveInfoBreakdown,
    EffectiveInfoInputs,
    FamilyAutoSizePlan,
    HardwareProfileRecord,
    MetricEvaluationRecord,
    Stage5CalibrationCellReceipt,
    Stage5GateReceipt,
    V15Canonical45MetricsEngine,
    V15EffectiveInfoAutoSizer,
    compute_calendar_block_power,
    get_hardware_profile,
)
from mars_titan.v15.tier_b.unified_2dataset_tape import (
    UNIFIED_DATASET_SPECS,
    UnifiedDatasetId,
    UnifiedMarketBatch,
    as_checked_int64_1d,
    as_checked_int64_nd,
    as_checked_tristate_i8,
    coerce_data_mode,
    coerce_market_id,
    compute_fm8_partition_codes,
    enforce_mode_a_timestamps,
    parse_unified_dataset_id,
)

__all__ = [
    "CANONICAL_FIVE_FAMILIES",
    "CANONICAL_K_TRIALS",
    "CANONICAL_NINE_ROBUSTNESS_PROTOCOLS",
    "CANONICAL_RUNG1_CHECK_IDS",
    "GB10_MAX_PARALLEL_SLOTS",
    "GB10_USABLE_VRAM_GIB",
    "RTX_PRO_6000_L2_PER_SLOT_MB",
    "RTX_PRO_6000_MAX_PARALLEL_SLOTS",
    "RTX_PRO_6000_MAX_SMS_PER_SLOT",
    "RTX_PRO_6000_MAX_VRAM_PER_SLOT_GIB",
    "RTX_PRO_6000_PHYSICAL_VRAM_GIB",
    "RTX_PRO_6000_TARGET_SLOT_VRAM_GIB",
    "RTX_PRO_6000_TOTAL_SMS",
    "RTX_PRO_6000_TOTAL_USABLE_VRAM_GIB",
    "RTX_PRO_6000_VRAM_FRACTION_PER_SLOT",
    "SCHEMA_VERSION",
    "STRICT_FP32_PRECISION_POLICY",
    "TABULAR_CONTROL_FAMILY",
    "ArmEvaluationRecord",
    "ArmKillAction",
    "ArmTournamentInput",
    "CSCVPBOResult",
    "CanonicalTournamentRegistry",
    "DualDatasetZeroCopyContainer",
    "HardwareSchedulerViolationError",
    "ModeBOneShotRevealGate",
    "ModeBRevealSealError",
    "ModeBRevealToken",
    "NineRobustnessReport",
    "PrecisionPolicyViolationError",
    "RivalDistinctionSpec",
    "Rung1EngineeringCheckResult",
    "Rung1PowerCeiling",
    "Rung1Report",
    "Rung1ScientificSelectionBlockedError",
    "Rung2SelectionVerdict",
    "Rung2StatisticalConfig",
    "Rung3ExecutionSchedule",
    "Rung3SlotAssignment",
    "Rung3WaveSpec",
    "SessionChunkBatch",
    "SlotMemoryBudget",
    "ThreeRungCampaignOrchestrator",
    "TrialLedger",
    "TrialLedgerEntry",
    "TrialLedgerViolationError",
    "UserApprovalGate",
    "UserApprovalGateError",
    "UserApprovalReceipt",
    "UserApprovalToken",
    "ZeroCopySessionStore",
    "assert_canonical_family_or_b1_control",
    "assert_pure_ieee_fp32_policy",
    "assert_tensor_or_array_fp32_or_fp64",
    "compute_cscv_pbo_fp64",
    "enforce_pure_ieee_fp32_runtime",
    "enforce_w_out_zero_lock",
    "evaluate_nine_robustness_protocols",
]

SCHEMA_VERSION: str = "v15.tier_b.tournament_rung123_runner.1"
STRICT_FP32_PRECISION_POLICY: Literal["strict_ieee_fp32"] = "strict_ieee_fp32"
TABULAR_CONTROL_FAMILY: Literal["B1"] = "B1"
CANONICAL_K_TRIALS: int = 44

_EPOCH_DATE: dt.date = dt.date(1970, 1, 1)
_EARLIEST_EPOCH_DAY: int = (dt.date(1926, 1, 1) - _EPOCH_DATE).days  # -16071 (1926-01-01Z)
_SEAL_EPOCH_DAY: int = 19723  # 2024-01-01 UTC epoch day
_NS_PER_DAY: int = 86_400 * 1_000_000_000
_BYTES_PER_GIB: float = float(1024**3)
_FORBIDDEN_PRECISION_TOKENS: frozenset[str] = frozenset(
    {
        "bf16",
        "bfloat16",
        "fp16",
        "float16",
        "half",
        "fp8",
        "float8",
        "fp8_e4m3fn",
        "fp8_e5m2",
        "tf32",
        "amp",
        "autocast",
        "mixed",
        "mixed_precision",
    }
)
_ALLOWED_FP32_TOKENS: frozenset[str] = frozenset(
    {"strict_ieee_fp32", "fp32_strict", "pure_fp32", "ieee_fp32"}
)

# Hardware constants reconciled directly with HARDWARE_SPECS in blackwell_fp32_profile.py
# and docs/research/v15_carbon_rival_distinctions_tournament.md §3.3.
GB10_MAX_PARALLEL_SLOTS: int = 1
GB10_USABLE_VRAM_GIB: float = 54.0

RTX_PRO_6000_MAX_PARALLEL_SLOTS: int = 2
RTX_PRO_6000_PHYSICAL_VRAM_GIB: float = 96.0
RTX_PRO_6000_TOTAL_USABLE_VRAM_GIB: float = 84.0
RTX_PRO_6000_MAX_VRAM_PER_SLOT_GIB: float = 42.0
RTX_PRO_6000_TARGET_SLOT_VRAM_GIB: float = 32.0
RTX_PRO_6000_TOTAL_SMS: int = 188
RTX_PRO_6000_MAX_SMS_PER_SLOT: int = 94
RTX_PRO_6000_L2_PER_SLOT_MB: int = 64
RTX_PRO_6000_VRAM_FRACTION_PER_SLOT: float = 0.4375

CANONICAL_RUNG1_CHECK_IDS: tuple[str, ...] = (
    "CHK_01_PURE_IEEE_FP32_SEAL",
    "CHK_02_ZERO_NAN_INF",
    "CHK_03_MODE_A_SEAL_STRICT",
    "CHK_04_ZERO_FUTURE_LEAK_PREFIX",
    "CHK_05_ZERO_FM8_BLEED",
    "CHK_06_SINGLE_ZERO_W_OUT_IDENTITY",
    "CHK_07_ENABLED_FALSE_EXACT_ZERO",
    "CHK_08_FIVE_FAMILY_CLOSURE",
    "CHK_09_ERA_ABSENT_MASK_HONESTY",
    "CHK_10_45_METRICS_CLEAN_EXECUTION",
    "CHK_11_9_ROBUSTNESS_PROTOCOLS_CLEAN",
    "CHK_12_CHECKPOINT_ROUNDTRIP_BIT_EXACT",
)

CANONICAL_NINE_ROBUSTNESS_PROTOCOLS: tuple[str, ...] = (
    "P1_WALK_FORWARD_QUARTERS",
    "P2_OOS_45_METRICS_HAC_DM",
    "P3_CROSS_MARKET_FM8_GENERALIZATION",
    "P4_REGIME_ROBUSTNESS",
    "P5_STRESS_CRASH_VOLSHOCK",
    "P6_COST_SENSITIVITY_BREAKEVEN",
    "P7_ABLATION_VS_CONTROL",
    "P8_MULTI_SEED_STABILITY",
    "P9_DATA_PERTURBATION_NOISE_DROPOUT",
)

# Note on bracket numbering (P2-4 explicit documentation):
# The mission specification and executable registry assign Bracket 4 = POSTTRAINING_RL (4 arms)
# and Bracket 5 = OPTIMIZER_PLASTICITY_SOUP (10 arms), yielding the canonical 2+14+10+4+4+10=44
# arm partition. In `docs/research/v15_carbon_rival_distinctions_tournament.md` §3.2 Table, the two
# summary rows appear in display order OPT (10) then RL (4); both denote the identical 44-arm set.
_BRACKET_NAMES: Mapping[int, str] = MappingProxyType(
    {
        0: "TABULAR_FLOOR",
        1: "FAMILY_ARCHITECTURE",
        2: "PRETRAINING",
        3: "SFT_DISTRIBUTIONAL",
        4: "POSTTRAINING_RL",
        5: "OPTIMIZER_PLASTICITY_SOUP",
    }
)
_CANONICAL_BRACKET_COUNTS: Mapping[int, int] = MappingProxyType(
    {0: 2, 1: 14, 2: 10, 3: 4, 4: 4, 5: 10}
)


# ---------------------------------------------------------------------------
# Fail-Closed Exceptions
# ---------------------------------------------------------------------------


class PrecisionPolicyViolationError(ValueError):
    """Raised fail-closed on any reduced-precision (BF16/FP16/FP8/TF32) or active autocast."""


class TrialLedgerViolationError(ValueError):
    """Raised fail-closed on unlogged trials, unregistered arms, or post-hoc K shrinkage."""


class UserApprovalGateError(PermissionError):
    """Raised fail-closed when Rung 3 lacks a valid signed UserApprovalReceipt for Rung 2."""


class ModeBRevealSealError(SealViolationError):
    """Raised fail-closed on Mode B access during training or double-opening 1-shot reveal."""


class Rung1ScientificSelectionBlockedError(RuntimeError):
    """Raised fail-closed if caller attempts model promotion/selection from 1-year Rung 1."""


class HardwareSchedulerViolationError(ValueError):
    """Raised fail-closed on max_parallel > 2, per-slot VRAM > 42 GiB, or SM cap breaches."""


# ---------------------------------------------------------------------------
# Strict Validation, Canonical Hashing & Pure IEEE FP32 Guards (#1934)
# ---------------------------------------------------------------------------


def _require_strict_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise TypeError(f"{name} must be strict bool, got {type(val).__name__}")
    return val


def _safe_int_repr(val: int) -> str:
    if val.bit_length() > 128:
        sign = "-" if val < 0 else "+"
        return f"<int sign={sign} bit_length={val.bit_length()}>"
    return str(val)


def _require_strict_int(
    val: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if type(val) is int:
        iv = val
    elif (
        isinstance(val, np.signedinteger)
        and not isinstance(val, (np.timedelta64, np.datetime64, np.bool_))
        and val.dtype.kind == "i"
    ):
        iv = int(val)
    else:
        raise TypeError(f"{name} must be strict int (signed), got {type(val).__name__}")
    if iv.bit_length() > 2048:
        raise ValueError(
            f"INTEGER_MAGNITUDE_EXCEEDED: {name} exceeds 2048-bit limit ({_safe_int_repr(iv)})"
        )
    if min_value is not None and iv < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {_safe_int_repr(iv)}")
    if max_value is not None and iv > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {_safe_int_repr(iv)}")
    return iv


def _require_finite_float(
    val: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    if type(val) is float:
        fv = val
    elif type(val) is int:
        if val.bit_length() > 1024:
            raise ValueError(f"{name} overflows IEEE FP64 ({_safe_int_repr(val)})")
        try:
            fv = float(val)
        except OverflowError as exc:
            raise ValueError(f"{name} overflows IEEE FP64 ({_safe_int_repr(val)})") from exc
    elif (
        isinstance(val, np.signedinteger)
        and not isinstance(val, (np.timedelta64, np.datetime64, np.bool_))
        and val.dtype.kind == "i"
    ):
        fv = float(val)
    elif isinstance(val, np.floating):
        if val.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise PrecisionPolicyViolationError(
                f"PRECISION_POLICY_VIOLATION: {name} uses forbidden float dtype {val.dtype}"
            )
        fv = float(val)
    else:
        raise TypeError(f"{name} must be finite float, got {type(val).__name__}")
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {fv!r}")
    if min_value is not None and fv < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {fv}")
    if max_value is not None and fv > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {fv}")
    return fv


def _require_nonempty_str(val: Any, name: str) -> str:
    if type(val) is not str:
        raise TypeError(f"{name} must be str, got {type(val).__name__}")
    if val != val.strip():
        raise ValueError(f"{name} must not have leading or trailing whitespace, got {val!r}")
    if not val:
        raise ValueError(f"{name} must be non-empty")
    return val


def _require_sha256_hex(val: Any, name: str) -> str:
    s = _require_nonempty_str(val, name)
    if len(s) != 64 or any(c not in "0123456789abcdef" for c in s):
        raise ValueError(f"{name} must be lowercase 64-hex SHA-256 digest, got {val!r}")
    return s


def _require_utc_iso_timestamp(val: Any, name: str) -> str:
    """Validate a strict ISO-8601 UTC timestamp string (rejecting malformed or non-UTC values)."""
    s = _require_nonempty_str(val, name)
    if "T" not in s:
        raise ValueError(f"{name} must be an ISO-8601 UTC datetime with 'T', got {val!r}")
    iso_norm = f"{s[:-1]}+00:00" if s.endswith("Z") else s
    try:
        parsed = dt.datetime.fromisoformat(iso_norm)
    except ValueError as exc:
        raise ValueError(f"{name} is not a valid ISO-8601 UTC timestamp: {val!r}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != dt.timedelta(0):
        raise ValueError(f"{name} must be timezone-aware UTC (Z or +00:00), got {val!r}")
    return s


def _canonical_sha256(payload: Mapping[str, Any] | Sequence[Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(raw).hexdigest()


def assert_canonical_family_or_b1_control(family_id: Any, *, allow_b1: bool = False) -> str:
    """Enforce strictly 5 canonical families (`F1`-`F5`) ONLY (+ optional `B1` tabular control).

    Rejects any 6th family (`F6`, `OMNI`, etc.) and any whitespace-padded identifier fail-closed.
    """
    if type(family_id) is not str:
        raise ValueError(
            f"INVALID_FAMILY_ID: expected canonical str in {CANONICAL_FIVE_FAMILIES}, "
            f"got {type(family_id).__name__}"
        )
    if family_id != family_id.strip():
        raise ValueError(
            f"INVALID_FAMILY_ID: leading/trailing whitespace forbidden in {family_id!r}"
        )
    if family_id in CANONICAL_FIVE_FAMILIES:
        return family_id
    if allow_b1 and family_id == TABULAR_CONTROL_FAMILY:
        return family_id
    allowed = (
        (*CANONICAL_FIVE_FAMILIES, TABULAR_CONTROL_FAMILY)
        if allow_b1
        else (CANONICAL_FIVE_FAMILIES)
    )
    raise ValueError(
        f"FORBIDDEN_FAMILY_ID: {family_id!r} rejected fail-closed; strictly allowed: {allowed} "
        "(ZERO 6th neural family permitted!)"
    )


def assert_pure_ieee_fp32_policy(
    precision_policy: Any = STRICT_FP32_PRECISION_POLICY,
    *,
    allow_tf32: bool = False,
    autocast_enabled: bool = False,
    check_torch_runtime: bool = True,
) -> Literal["strict_ieee_fp32"]:
    """Enforce `#1934` mandatory pure IEEE-754 `FP32` / upward `FP64` policy fail-closed."""
    allow_tf32_b = _require_strict_bool(allow_tf32, "allow_tf32")
    autocast_b = _require_strict_bool(autocast_enabled, "autocast_enabled")
    if allow_tf32_b:
        raise PrecisionPolicyViolationError(
            "PRECISION_POLICY_VIOLATION (#1934): allow_tf32=True is strictly forbidden!"
        )
    if autocast_b:
        raise PrecisionPolicyViolationError(
            "PRECISION_POLICY_VIOLATION (#1934): autocast_enabled=True is strictly forbidden!"
        )
    if type(precision_policy) is not str:
        raise PrecisionPolicyViolationError(
            "PRECISION_POLICY_VIOLATION (#1934): precision_policy must be str, "
            f"got {type(precision_policy).__name__}"
        )
    if precision_policy != precision_policy.strip():
        raise PrecisionPolicyViolationError(
            f"PRECISION_POLICY_VIOLATION (#1934): whitespace-padded policy {precision_policy!r}"
        )
    norm = precision_policy.lower()
    if norm in _FORBIDDEN_PRECISION_TOKENS or norm not in _ALLOWED_FP32_TOKENS:
        raise PrecisionPolicyViolationError(
            f"PRECISION_POLICY_VIOLATION (#1934): forbidden precision_policy={precision_policy!r}; "
            "ONLY strict IEEE-754 FP32 ('strict_ieee_fp32') / upward FP64 is allowed!"
        )
    if check_torch_runtime:
        try:
            assert_strict_ieee_fp32_runtime_policy(require_explicit_ieee=False)
        except StrictFP32ViolationError as exc:
            raise PrecisionPolicyViolationError(
                f"PRECISION_POLICY_VIOLATION (#1934): {exc}"
            ) from exc
    return STRICT_FP32_PRECISION_POLICY


def assert_tensor_or_array_fp32_or_fp64(obj: Any, name: str = "array") -> None:
    """Reject any sub-FP32 / extended / complex32 floating tensor or array fail-closed."""
    if isinstance(obj, np.ma.MaskedArray):
        raise TypeError(f"{name} must not be a numpy MaskedArray")
    if isinstance(obj, Tensor):
        _c32 = getattr(torch, "complex32", None)
        if _c32 is not None and obj.dtype == _c32:
            raise PrecisionPolicyViolationError(
                f"PRECISION_POLICY_VIOLATION (#1934): {name} has forbidden dtype {obj.dtype}; "
                "must be torch.float32 or torch.float64"
            )
        if obj.is_floating_point() and obj.dtype not in (torch.float32, torch.float64):
            raise PrecisionPolicyViolationError(
                f"PRECISION_POLICY_VIOLATION (#1934): {name} has forbidden dtype {obj.dtype}; "
                "must be torch.float32 or torch.float64"
            )
        return
    if isinstance(obj, np.ndarray):
        if type(obj) is not np.ndarray:
            raise TypeError(
                f"{name} must be exact numpy.ndarray (subclasses rejected), "
                f"got {type(obj).__name__}"
            )
        if obj.dtype.kind == "f" and obj.dtype not in (
            np.dtype(np.float32),
            np.dtype(np.float64),
        ):
            raise PrecisionPolicyViolationError(
                f"PRECISION_POLICY_VIOLATION (#1934): {name} has forbidden dtype {obj.dtype}; "
                "must be float32 or float64"
            )
        return
    if isinstance(obj, np.floating) and obj.dtype not in (
        np.dtype(np.float32),
        np.dtype(np.float64),
    ):
        raise PrecisionPolicyViolationError(
            f"PRECISION_POLICY_VIOLATION (#1934): {name} has forbidden scalar dtype {obj.dtype}"
        )


def enforce_pure_ieee_fp32_runtime() -> dict[str, Any]:
    """Enforce all 9 PyTorch 2.14+ pure IEEE ``FP32`` knobs and verify zero active autocast."""
    if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
        raise PrecisionPolicyViolationError(
            "PRECISION_POLICY_VIOLATION (#1934): cannot enforce FP32 inside active autocast!"
        )
    knobs = enforce_strict_ieee_fp32_knobs()
    assert_pure_ieee_fp32_policy(STRICT_FP32_PRECISION_POLICY, check_torch_runtime=True)
    return {
        "precision_policy": STRICT_FP32_PRECISION_POLICY,
        "allow_tf32": False,
        "autocast_enabled": False,
        "matmul_precision": "highest",
        "cpu_autocast_active": bool(torch.is_autocast_enabled("cpu")),
        "cuda_autocast_active": bool(torch.is_autocast_enabled("cuda")),
        "fp32_precision_knobs": knobs,
    }


def _assert_module_pure_fp32(module: nn.Module, name: str = "module") -> None:
    """Verify every floating-point parameter and buffer in `module` is strictly `torch.float32`."""
    for p_name, p in module.named_parameters():
        if p.is_floating_point() and p.dtype != torch.float32:
            raise PrecisionPolicyViolationError(
                f"PRECISION_POLICY_VIOLATION (#1934): {name}.{p_name} has dtype {p.dtype}, "
                "expected torch.float32"
            )
    for b_name, b in module.named_buffers():
        if b.is_floating_point() and b.dtype not in (torch.float32, torch.float64):
            raise PrecisionPolicyViolationError(
                f"PRECISION_POLICY_VIOLATION (#1934): {name}.{b_name} has dtype {b.dtype}, "
                "expected torch.float32 or torch.float64"
            )


def _assert_mode_a_epoch_days(days: np.ndarray, *, data_mode: DataMode, name: str = "day") -> None:
    d_arr = as_checked_int64_1d(days, name)
    if d_arr.size > 0:
        min_d = int(np.min(d_arr))
        if min_d < _EARLIEST_EPOCH_DAY:
            raise ValueError(
                f"INVALID_EPOCH_DAY: {name} contains epoch day {min_d} "
                f"< {_EARLIEST_EPOCH_DAY} (1926-01-01Z earliest valid century boundary!)"
            )
        if data_mode == DataMode.MODE_A_PRE2024:
            max_d = int(np.max(d_arr))
            if max_d >= _SEAL_EPOCH_DAY:
                raise SealViolationError(
                    f"MODE_A_PRE2024_SEAL_VIOLATION: {name} contains epoch day {max_d} "
                    f">= {_SEAL_EPOCH_DAY} (2024-01-01Z is strictly sealed!)"
                )


def _check_nested_no_cycle_seq(obj: Any, name: str, seen: set[int] | None = None) -> None:
    if seen is None:
        seen = set()
    oid = id(obj)
    if oid in seen:
        raise ValueError(f"{name} contains a cyclic container reference")
    seen.add(oid)
    try:
        for item in obj:
            if type(item) in (list, tuple):
                _check_nested_no_cycle_seq(item, name, seen)
            elif isinstance(item, np.ma.MaskedArray):
                raise TypeError(f"{name} must not contain numpy MaskedArray")
            elif isinstance(item, np.ndarray) and type(item) is not np.ndarray:
                raise TypeError(f"{name} must not contain ndarray subclass {type(item).__name__}")
            elif isinstance(item, (bool, np.bool_, np.timedelta64, np.datetime64)):
                raise TypeError(f"{name} contains forbidden scalar type {type(item).__name__}")
            elif isinstance(item, np.floating) and item.dtype not in (
                np.dtype(np.float32),
                np.dtype(np.float64),
            ):
                raise PrecisionPolicyViolationError(
                    f"PRECISION_POLICY_VIOLATION (#1934): {name} contains forbidden dtype "
                    f"{item.dtype}"
                )
            elif not isinstance(item, (int, float, np.integer, np.floating, np.ndarray)):
                raise TypeError(f"{name} contains unsupported element type {type(item).__name__}")
    finally:
        seen.remove(oid)


def _validate_module_dtype_and_array(arr: Any, name: str, *, ndim: int | None = None) -> np.ndarray:
    if isinstance(arr, np.ma.MaskedArray):
        raise TypeError(f"{name} must not be a numpy MaskedArray")
    assert_tensor_or_array_fp32_or_fp64(arr, name)
    if isinstance(arr, Tensor):
        arr_np = arr.detach().cpu().numpy()
    elif type(arr) is np.ndarray:
        arr_np = arr
    elif type(arr) in (list, tuple):
        _check_nested_no_cycle_seq(arr, name)
        arr_np = np.asarray(arr)
    else:
        raise TypeError(
            f"{name} must be torch.Tensor, exact numpy.ndarray, list, or tuple; "
            f"got {type(arr).__name__}"
        )
    assert_tensor_or_array_fp32_or_fp64(arr_np, name)
    if arr_np.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError(f"{name} must be floating-point FP32/FP64 array, got dtype {arr_np.dtype}")
    if ndim is not None and arr_np.ndim != ndim:
        raise ValueError(f"{name} must have ndim={ndim}, got shape {arr_np.shape}")
    return arr_np


# ---------------------------------------------------------------------------
# 1. RivalDistinctionSpec, CanonicalTournamentRegistry (K=44) & TrialLedger
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RivalDistinctionSpec:
    """Pre-registered rival distinction arm grounded in the Carbon Tournament specification."""

    arm_id: str
    bracket_id: int
    bracket_name: str
    axis_label: str
    family_id: str
    control_reference_arm_id: str | None
    repo_class_anchor: str
    philosophy_summary: str
    pretrain_arm: Literal["PT-Arm A", "PT-Arm B", "PT-Arm C"]
    sft_arm: Literal["SFT-Arm A", "SFT-Arm B", "SFT-Arm C"]
    rl_arm: Literal["RL-Arm A", "RL-Arm B", "RL-Arm C"]
    opt_arm: Literal["OPT-Arm A", "OPT-Arm B", "OPT-Arm C"]
    nominal_params_d256: int
    preserve_phase_norm: bool
    agc_mode: Literal["standard", "exclude_f4"]
    is_zero_neural_trunk: bool
    is_stage4_rl_arm: bool
    kill_criterion: str
    precision_policy: Literal["strict_ieee_fp32"] = STRICT_FP32_PRECISION_POLICY
    allow_tf32: Literal[False] = False

    def __post_init__(self) -> None:
        _require_nonempty_str(self.arm_id, "arm_id")
        b_id = _require_strict_int(self.bracket_id, "bracket_id", min_value=0, max_value=5)
        expected_bname = _BRACKET_NAMES[b_id]
        if self.bracket_name != expected_bname:
            raise ValueError(
                f"bracket_name {self.bracket_name!r} != expected {expected_bname!r} "
                f"for bracket_id={b_id}"
            )
        _require_nonempty_str(self.axis_label, "axis_label")
        assert_canonical_family_or_b1_control(self.family_id, allow_b1=(b_id == 0))
        if b_id == 0 and self.family_id != TABULAR_CONTROL_FAMILY:
            raise ValueError(
                f"Bracket 0 (TABULAR_FLOOR) requires family_id='B1', got {self.family_id!r}"
            )
        if self.control_reference_arm_id is not None:
            _require_nonempty_str(self.control_reference_arm_id, "control_reference_arm_id")
        _require_nonempty_str(self.repo_class_anchor, "repo_class_anchor")
        _require_nonempty_str(self.philosophy_summary, "philosophy_summary")
        if self.pretrain_arm not in ("PT-Arm A", "PT-Arm B", "PT-Arm C"):
            raise ValueError(f"Invalid pretrain_arm={self.pretrain_arm!r}")
        if self.sft_arm not in ("SFT-Arm A", "SFT-Arm B", "SFT-Arm C"):
            raise ValueError(f"Invalid sft_arm={self.sft_arm!r}")
        if self.rl_arm not in ("RL-Arm A", "RL-Arm B", "RL-Arm C"):
            raise ValueError(f"Invalid rl_arm={self.rl_arm!r}")
        if self.opt_arm not in ("OPT-Arm A", "OPT-Arm B", "OPT-Arm C"):
            raise ValueError(f"Invalid opt_arm={self.opt_arm!r}")
        _require_strict_int(self.nominal_params_d256, "nominal_params_d256", min_value=0)
        _require_strict_bool(self.preserve_phase_norm, "preserve_phase_norm")
        if self.agc_mode not in ("standard", "exclude_f4"):
            raise ValueError(f"Invalid agc_mode={self.agc_mode!r}")
        _require_strict_bool(self.is_zero_neural_trunk, "is_zero_neural_trunk")
        _require_strict_bool(self.is_stage4_rl_arm, "is_stage4_rl_arm")
        if self.is_stage4_rl_arm and self.family_id != "F5":
            raise ValueError(
                f"STAGE4_RL_SCOPE_VIOLATION: Stage-4 RL is strictly scoped to 'F5', "
                f"rejected for family_id={self.family_id!r}"
            )
        if self.is_stage4_rl_arm and self.rl_arm == "RL-Arm A":
            raise ValueError("RL-Arm A is Zero-RL Stage-3 DFL control, not a Stage-4 RL arm")
        _require_nonempty_str(self.kill_criterion, "kill_criterion")
        assert_pure_ieee_fp32_policy(
            self.precision_policy,
            allow_tf32=self.allow_tf32,
            autocast_enabled=False,
            check_torch_runtime=False,
        )

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "bracket_id": self.bracket_id,
            "bracket_name": self.bracket_name,
            "axis_label": self.axis_label,
            "family_id": self.family_id,
            "control_reference_arm_id": self.control_reference_arm_id,
            "repo_class_anchor": self.repo_class_anchor,
            "philosophy_summary": self.philosophy_summary,
            "pretrain_arm": self.pretrain_arm,
            "sft_arm": self.sft_arm,
            "rl_arm": self.rl_arm,
            "opt_arm": self.opt_arm,
            "nominal_params_d256": self.nominal_params_d256,
            "preserve_phase_norm": self.preserve_phase_norm,
            "agc_mode": self.agc_mode,
            "is_zero_neural_trunk": self.is_zero_neural_trunk,
            "is_stage4_rl_arm": self.is_stage4_rl_arm,
            "kill_criterion": self.kill_criterion,
            "precision_policy": self.precision_policy,
            "allow_tf32": self.allow_tf32,
        }


def _build_canonical_44_arms() -> tuple[RivalDistinctionSpec, ...]:
    """Build exact K=44 pre-registered arms across Brackets 0..5 per Carbon Tournament doc."""
    arms: list[RivalDistinctionSpec] = []

    # ------------------------------------------------------------------
    # Bracket 0: Non-Neural & Static Tabular Floor (2 arms)
    # ------------------------------------------------------------------
    arms.append(
        RivalDistinctionSpec(
            arm_id="B1_ARM_A",
            bracket_id=0,
            bracket_name="TABULAR_FLOOR",
            axis_label="B1-Arm A",
            family_id="B1",
            control_reference_arm_id=None,
            repo_class_anchor=(
                "gbdt_neural_residual.PurgedGBDTResidualTeacher + "
                "sota_decision_models.SmoothProximalFactorNeutralDFLLayer"
            ),
            philosophy_summary=(
                "Pure non-neural purged/embargoed per-FM-8 GBDT + Stage-3 KKT DFL (0 neural params)"
            ),
            pretrain_arm="PT-Arm A",
            sft_arm="SFT-Arm A",
            rl_arm="RL-Arm A",
            opt_arm="OPT-Arm B",
            nominal_params_d256=0,
            preserve_phase_norm=False,
            agc_mode="standard",
            is_zero_neural_trunk=True,
            is_stage4_rl_arm=False,
            kill_criterion="Zero-neural floor benchmark (never killed; neural arms must beat it)",
        )
    )
    arms.append(
        RivalDistinctionSpec(
            arm_id="B1_ARM_B",
            bracket_id=0,
            bracket_name="TABULAR_FLOOR",
            axis_label="B1-Arm B",
            family_id="B1",
            control_reference_arm_id="B1_ARM_A",
            repo_class_anchor=(
                "gbdt_neural_residual.PurgedGBDTResidualTeacher + "
                "gbdt_neural_residual.TabularNeuralResidualModel"
            ),
            philosophy_summary=(
                "Frozen B1-Arm A OOF anchor + static T=1 DifferentiableObliviousTreeBranch "
                "(1.5-entmax NODE + RealMLP smooth clip + TabM K=8, Single-Zero w_out=0)"
            ),
            pretrain_arm="PT-Arm A",
            sft_arm="SFT-Arm A",
            rl_arm="RL-Arm A",
            opt_arm="OPT-Arm B",
            nominal_params_d256=98_500,
            preserve_phase_norm=False,
            agc_mode="standard",
            is_zero_neural_trunk=False,
            is_stage4_rl_arm=False,
            kill_criterion="Static tabular hurdle: F1-F5 must beat max(B1-Arm A, B1-Arm B)",
        )
    )

    # ------------------------------------------------------------------
    # Bracket 1: Per-Family Rival Arms (F1:3, F2:3, F3:3, F4:2, F5:3 = 14 arms)
    # ------------------------------------------------------------------
    # F1 (3 arms)
    arms.extend(
        [
            RivalDistinctionSpec(
                arm_id="F1_ARM_A",
                bracket_id=1,
                bracket_name="FAMILY_ARCHITECTURE",
                axis_label="F1-Arm A",
                family_id="F1",
                control_reference_arm_id="B1_ARM_B",
                repo_class_anchor=(
                    "mmarrs.model.MMARRSTitan + mmarrs.neuromod_memory.DualAxisTitansMemory + "
                    "intra_family_deep_coupling.modulate_ttt_write"
                ),
                philosophy_summary=(
                    "Dual-Axis Lyapunov matrix memory with Benna-Fusi cascade, CSOS, Tukey "
                    "biweight, and WWZ26 KillSwitch write freeze"
                ),
                pretrain_arm="PT-Arm B",
                sft_arm="SFT-Arm A",
                rl_arm="RL-Arm A",
                opt_arm="OPT-Arm B",
                nominal_params_d256=1_810_000,
                preserve_phase_norm=False,
                agc_mode="standard",
                is_zero_neural_trunk=False,
                is_stage4_rl_arm=False,
                kill_criterion=(
                    "Must beat B1 floor on sharpe_2x/CRPS_mix and beat frozen-memory control "
                    "by >= +0.0015 rank_ic (DM p < 0.05)"
                ),
            ),
            RivalDistinctionSpec(
                arm_id="F1_ARM_B",
                bracket_id=1,
                bracket_name="FAMILY_ARCHITECTURE",
                axis_label="F1-Arm B",
                family_id="F1",
                control_reference_arm_id="F1_ARM_A",
                repo_class_anchor=(
                    "mmarrs.mars_titan_3mem_sota.MarsTitanThreeMemoryV3 + "
                    "CausalThreeMemoryBank + intra_family_deep_coupling._MirasYaadClipFn"
                ),
                philosophy_summary=(
                    "3-timescale Gated-DeltaNet continuum memory with targeted Householder "
                    "erasure and MIRAS-Yaad Huber-L1 outlier clipping"
                ),
                pretrain_arm="PT-Arm B",
                sft_arm="SFT-Arm A",
                rl_arm="RL-Arm A",
                opt_arm="OPT-Arm B",
                nominal_params_d256=1_300_000,
                preserve_phase_norm=False,
                agc_mode="standard",
                is_zero_neural_trunk=False,
                is_stage4_rl_arm=False,
                kill_criterion=(
                    "Beats F1-Arm A iff post-shock recovery CRPS_mix improves >= 0.8% (p<0.05) "
                    "and sharpe_2x >= F1-Arm A"
                ),
            ),
            RivalDistinctionSpec(
                arm_id="F1_ARM_C",
                bracket_id=1,
                bracket_name="FAMILY_ARCHITECTURE",
                axis_label="F1-Arm C",
                family_id="F1",
                control_reference_arm_id="F1_ARM_A",
                repo_class_anchor="titans.mac.TitansMAC + titans.neural_memory.NeuralMemory",
                philosophy_summary=(
                    "Chunked TitansMAC depth-2 nonlinear MLP fast-weight bank with persistent "
                    "tokens and local causal window attention"
                ),
                pretrain_arm="PT-Arm B",
                sft_arm="SFT-Arm A",
                rl_arm="RL-Arm A",
                opt_arm="OPT-Arm B",
                nominal_params_d256=660_000,
                preserve_phase_norm=False,
                agc_mode="standard",
                is_zero_neural_trunk=False,
                is_stage4_rl_arm=False,
                kill_criterion=(
                    "Eliminated unless beating BOTH F1-Arm A and F1-Arm B on CRPS_mix and "
                    "sharpe_2x (SPA p < 0.05)"
                ),
            ),
        ]
    )

    # F2 (3 arms)
    arms.extend(
        [
            RivalDistinctionSpec(
                arm_id="F2_ARM_A",
                bracket_id=1,
                bracket_name="FAMILY_ARCHITECTURE",
                axis_label="F2-Arm A",
                family_id="F2",
                control_reference_arm_id="B1_ARM_B",
                repo_class_anchor=(
                    "mmarrs.holonic_multiscale_holographic_sota.MultiScaleHolonicPhaseTower + "
                    "mmarrs.neuro_brain_sota.StandaloneHolographicBrainModel"
                ),
                philosophy_summary=(
                    "4-scale unitary complex holonic phase tower on U(1)^(D/2) with Kuramoto "
                    "order parameter gating and FP64 scale-invariant sphere retraction"
                ),
                pretrain_arm="PT-Arm B",
                sft_arm="SFT-Arm A",
                rl_arm="RL-Arm A",
                opt_arm="OPT-Arm B",
                nominal_params_d256=2_580_000,
                preserve_phase_norm=True,
                agc_mode="standard",
                is_zero_neural_trunk=False,
                is_stage4_rl_arm=False,
                kill_criterion=(
                    "Must beat B1-Arm B on neutralized_ic and Protocol 5 crash CRPS_mix/sharpe_2x"
                ),
            ),
            RivalDistinctionSpec(
                arm_id="F2_ARM_B",
                bracket_id=1,
                bracket_name="FAMILY_ARCHITECTURE",
                axis_label="F2-Arm B",
                family_id="F2",
                control_reference_arm_id="F2_ARM_A",
                repo_class_anchor=(
                    "baselines.master_cross_stock_sota.PatchTSTSOTA + "
                    "v15.families.dual_ssa_bridge.DualSSABridge"
                ),
                philosophy_summary=(
                    "Channel-independent causal PatchTST with block-sparse temporal T-SSA "
                    "(zero cross-asset correlation noise bleed)"
                ),
                pretrain_arm="PT-Arm B",
                sft_arm="SFT-Arm A",
                rl_arm="RL-Arm A",
                opt_arm="OPT-Arm B",
                nominal_params_d256=1_460_000,
                preserve_phase_norm=True,
                agc_mode="standard",
                is_zero_neural_trunk=False,
                is_stage4_rl_arm=False,
                kill_criterion=(
                    "Head-to-head vs F2-Arm C; survives alongside F2-Arm A iff intraday CRPS_mix "
                    "beats F2-Arm A by >= 0.5% with residual corr < 0.70"
                ),
            ),
            RivalDistinctionSpec(
                arm_id="F2_ARM_C",
                bracket_id=1,
                bracket_name="FAMILY_ARCHITECTURE",
                axis_label="F2-Arm C",
                family_id="F2",
                control_reference_arm_id="F2_ARM_B",
                repo_class_anchor="baselines.master_cross_stock_sota.MambaStockSOTA + CausalWiener",
                philosophy_summary=(
                    "Selective continuous-time state-space MambaStock pre-filtered by strictly "
                    "lower-triangular causal Toeplitz Wiener magnitude filter + 3sigma jump bypass"
                ),
                pretrain_arm="PT-Arm B",
                sft_arm="SFT-Arm A",
                rl_arm="RL-Arm A",
                opt_arm="OPT-Arm B",
                nominal_params_d256=1_390_000,
                preserve_phase_norm=True,
                agc_mode="standard",
                is_zero_neural_trunk=False,
                is_stage4_rl_arm=False,
                kill_criterion=(
                    "Must beat F2-Arm B on sharpe_2x and cut H_O2O turnover >= 5% at lower CRPS_mix"
                ),
            ),
        ]
    )

    # F3 (3 arms)
    arms.extend(
        [
            RivalDistinctionSpec(
                arm_id="F3_ARM_A",
                bracket_id=1,
                bracket_name="FAMILY_ARCHITECTURE",
                axis_label="F3-Arm A",
                family_id="F3",
                control_reference_arm_id="B1_ARM_B",
                repo_class_anchor=(
                    "mmarrs.model.MMARRSTitan + mmarrs.mor_loom_pc.LoopedCrossAssetTransformer"
                ),
                philosophy_summary=(
                    "Fixed K=2 weight-tied cross-asset landmark equilibrium with FM-8-isolated "
                    "SigmoidLossFreeFactorMoE and 6-step Sinkhorn Birkhoff mHC"
                ),
                pretrain_arm="PT-Arm B",
                sft_arm="SFT-Arm A",
                rl_arm="RL-Arm A",
                opt_arm="OPT-Arm B",
                nominal_params_d256=6_500_000,
                preserve_phase_norm=False,
                agc_mode="standard",
                is_zero_neural_trunk=False,
                is_stage4_rl_arm=False,
                kill_criterion=(
                    "Must beat B1-Arm B and uniform-MoE placebo on neutralized_ic & sharpe_2x"
                ),
            ),
            RivalDistinctionSpec(
                arm_id="F3_ARM_B",
                bracket_id=1,
                bracket_name="FAMILY_ARCHITECTURE",
                axis_label="F3-Arm B",
                family_id="F3",
                control_reference_arm_id="F3_ARM_A",
                repo_class_anchor=(
                    "mmarrs.dual_path_orthogonal_symplectic_v12_6.OrthogonalDualPathSymplecticNet"
                ),
                philosophy_summary=(
                    "Pythagorean exact per-session Gram-Schmidt linear-orthogonal Symplectic "
                    "Leapfrog Sparse MoE (CompleteP 1/sqrt(2LK))"
                ),
                pretrain_arm="PT-Arm B",
                sft_arm="SFT-Arm A",
                rl_arm="RL-Arm A",
                opt_arm="OPT-Arm B",
                nominal_params_d256=11_020_000,
                preserve_phase_norm=False,
                agc_mode="standard",
                is_zero_neural_trunk=False,
                is_stage4_rl_arm=False,
                kill_criterion=(
                    "Survives iff nonlinear orthogonal path adds >= +0.0012 neutralized_ic and "
                    "beats F3-Arm A on sharpe_2x (or lifts ensemble >= +0.05 at rho < 0.75)"
                ),
            ),
            RivalDistinctionSpec(
                arm_id="F3_ARM_C",
                bracket_id=1,
                bracket_name="FAMILY_ARCHITECTURE",
                axis_label="F3-Arm C",
                family_id="F3",
                control_reference_arm_id="F3_ARM_A",
                repo_class_anchor=(
                    "mmarrs.mor_loom_pc.PCTRMRecursiveLoop + "
                    "intra_family_deep_coupling.apply_moe_regime_coupling"
                ),
                philosophy_summary=(
                    "Martingale free-energy adaptive latent depth (k in 1..6, E[k] <= 2.2) "
                    "anchored by B4 crisis alert with zero extra parameters vs F3-Arm A"
                ),
                pretrain_arm="PT-Arm B",
                sft_arm="SFT-Arm A",
                rl_arm="RL-Arm A",
                opt_arm="OPT-Arm B",
                nominal_params_d256=6_500_000,
                preserve_phase_norm=False,
                agc_mode="standard",
                is_zero_neural_trunk=False,
                is_stage4_rl_arm=False,
                kill_criterion=(
                    "Killed back to Fixed K=2 (F3-Arm A) unless E[k] <= 2.3 and beating F3-Arm A "
                    "on Protocol 5 crisis CRPS_mix and overall sharpe_2x"
                ),
            ),
        ]
    )

    # F4 (STRICTLY 2 arms — zero filler!)
    arms.extend(
        [
            RivalDistinctionSpec(
                arm_id="F4_ARM_A",
                bracket_id=1,
                bracket_name="FAMILY_ARCHITECTURE",
                axis_label="F4-Arm A",
                family_id="F4",
                control_reference_arm_id="B1_ARM_B",
                repo_class_anchor=(
                    "mmarrs.cognitive_core.TitansCognitiveCore + "
                    "intra_family_deep_coupling.apply_graph_narrative_attention_coupling"
                ),
                philosophy_summary=(
                    "Compact 14-tool spectral-norm contractive analytic core (Lip<1, K<=3) "
                    "with Hook 5 DynamicEconomicGraphV15 and Dr. GRPO-LOTO credit assignment"
                ),
                pretrain_arm="PT-Arm B",
                sft_arm="SFT-Arm A",
                rl_arm="RL-Arm A",
                opt_arm="OPT-Arm B",
                nominal_params_d256=3_080_000,
                preserve_phase_norm=False,
                agc_mode="exclude_f4",
                is_zero_neural_trunk=False,
                is_stage4_rl_arm=False,
                kill_criterion=(
                    "Must beat B1-Arm B and uniform-tool control on rank_ic, CRPS_mix, sharpe_2x"
                ),
            ),
            RivalDistinctionSpec(
                arm_id="F4_ARM_B",
                bracket_id=1,
                bracket_name="FAMILY_ARCHITECTURE",
                axis_label="F4-Arm B",
                family_id="F4",
                control_reference_arm_id="F4_ARM_A",
                repo_class_anchor=(
                    "mmarrs.cognitive_core.TitansCognitiveCore + "
                    "mmarrs.massive_tool_arsenal_32_sota.MassiveQuantToolArsenal32"
                ),
                philosophy_summary=(
                    "Hierarchical 8x4=32-tool sparse top_k=8 casuistry arsenal with FM-8-isolated "
                    "domain_balance_bias and inverse-variance Bayesian tool consensus"
                ),
                pretrain_arm="PT-Arm B",
                sft_arm="SFT-Arm A",
                rl_arm="RL-Arm A",
                opt_arm="OPT-Arm B",
                nominal_params_d256=3_130_000,
                preserve_phase_norm=False,
                agc_mode="exclude_f4",
                is_zero_neural_trunk=False,
                is_stage4_rl_arm=False,
                kill_criterion=(
                    "Replaces F4-Arm A per FM-8 market only if strictly beating F4-Arm A on "
                    "sharpe_2x & CRPS_mix (DM p < 0.05) with tool entropy >= 1.5 nats"
                ),
            ),
        ]
    )

    # F5 (3 arms incl. Zero-Trunk Game-Theoretic OOF Control)
    arms.extend(
        [
            RivalDistinctionSpec(
                arm_id="F5_ARM_A",
                bracket_id=1,
                bracket_name="FAMILY_ARCHITECTURE",
                axis_label="F5-Arm A",
                family_id="F5",
                control_reference_arm_id="F5_ARM_C",
                repo_class_anchor=(
                    "mmarrs.mars_titan_f5_apex_agentic.MarsTitanF5ApexAgentic + "
                    "v15.families.unified_horizon_head.UnifiedHorizonHead"
                ),
                philosophy_summary=(
                    "Deep sequential 5-pillar agentic world-model (F5_apex_ultimate_sota) with "
                    "BestOfSTTC S=5 counterfactual stress trajectories and liquidity damper"
                ),
                pretrain_arm="PT-Arm B",
                sft_arm="SFT-Arm A",
                rl_arm="RL-Arm A",
                opt_arm="OPT-Arm B",
                nominal_params_d256=6_970_000,
                preserve_phase_norm=False,
                agc_mode="exclude_f4",
                is_zero_neural_trunk=False,
                is_stage4_rl_arm=False,
                kill_criterion=(
                    "Advances only if beating F5-Arm C (Zero-Trunk OOF AdaHedge+PDCFR+) on "
                    "sharpe_2x and CRPS_mix (SPA p < 0.05)"
                ),
            ),
            RivalDistinctionSpec(
                arm_id="F5_ARM_B",
                bracket_id=1,
                bracket_name="FAMILY_ARCHITECTURE",
                axis_label="F5-Arm B",
                family_id="F5",
                control_reference_arm_id="F5_ARM_C",
                repo_class_anchor=(
                    "mmarrs.omni_5family_grand_synthesis_sota.MarsTitanOmni5FamilyApex + "
                    "v15.families.unified_horizon_head.UnifiedHorizonHead"
                ),
                philosophy_summary=(
                    "4.26x leaner parallel 4-branch manifold-preserving synthesis (OMNI_5FAM) "
                    "via Sinkhorn Birkhoff mHC protecting F2 complex torus geometry"
                ),
                pretrain_arm="PT-Arm B",
                sft_arm="SFT-Arm A",
                rl_arm="RL-Arm A",
                opt_arm="OPT-Arm B",
                nominal_params_d256=1_640_000,
                preserve_phase_norm=True,
                agc_mode="exclude_f4",
                is_zero_neural_trunk=False,
                is_stage4_rl_arm=False,
                kill_criterion=(
                    "Beats F5-Arm A via parsimony when sharpe_2x >= F5-Arm A - 0.02; must beat "
                    "F5-Arm C (SPA p < 0.05) to justify neural F5 trunk"
                ),
            ),
            RivalDistinctionSpec(
                arm_id="F5_ARM_C",
                bracket_id=1,
                bracket_name="FAMILY_ARCHITECTURE",
                axis_label="F5-Arm C",
                family_id="F5",
                control_reference_arm_id="B1_ARM_B",
                repo_class_anchor=(
                    "sota_decision_models.CausalAdaHedgeFixedShareAggregator + "
                    "sota_decision_models.PDCFRPlusPSROMetaSolver"
                ),
                philosophy_summary=(
                    "Zero-Trunk Game-Theoretic OOF Control: parameter-free AdaHedge + Fixed-Share "
                    "+ PDCFR+ epsilon-Nash directly on frozen (B1, F1..F4) 20-atom Z_OOF shards"
                ),
                pretrain_arm="PT-Arm A",
                sft_arm="SFT-Arm A",
                rl_arm="RL-Arm A",
                opt_arm="OPT-Arm B",
                nominal_params_d256=0,
                preserve_phase_norm=False,
                agc_mode="exclude_f4",
                is_zero_neural_trunk=True,
                is_stage4_rl_arm=False,
                kill_criterion=(
                    "Default F5 survivor if neither F5-Arm A nor F5-Arm B beats it (SPA p < 0.05)"
                ),
            ),
        ]
    )

    # Family incumbent lookup for Brackets 2, 3, 4, 5
    fam_ref_arm: Mapping[str, str] = {
        "F1": "F1_ARM_A",
        "F2": "F2_ARM_A",
        "F3": "F3_ARM_A",
        "F4": "F4_ARM_A",
        "F5": "F5_ARM_A",
    }
    fam_params: Mapping[str, int] = {
        "F1": 1_810_000,
        "F2": 2_580_000,
        "F3": 6_500_000,
        "F4": 3_080_000,
        "F5": 6_970_000,
    }

    # ------------------------------------------------------------------
    # Bracket 2: Pre-Training Distinctions (5 families x 2 new arms = 10 arms;
    # compared against Bracket-1 PT-Arm B MarketPhysicsJEPA baseline)
    # ------------------------------------------------------------------
    for fid in CANONICAL_FIVE_FAMILIES:
        p_norm = fid == "F2"
        agc = "exclude_f4" if fid in ("F4", "F5") else "standard"
        arms.append(
            RivalDistinctionSpec(
                arm_id=f"PT_ARM_A__{fid}",
                bracket_id=2,
                bracket_name="PRETRAINING",
                axis_label="PT-Arm A",
                family_id=fid,
                control_reference_arm_id=fam_ref_arm[fid],
                repo_class_anchor=(
                    "v15.families.unified_horizon_head.UnifiedHorizonHead (Cold-Trunk)"
                ),
                philosophy_summary=(
                    f"{fid} Cold-Trunk Zero-SSL direct supervised 20-atom CRPS_mix + FZ0 "
                    "residual over frozen B1 PurgedGBDT OOF anchor (Single-Zero W_out=0)"
                ),
                pretrain_arm="PT-Arm A",
                sft_arm="SFT-Arm A",
                rl_arm="RL-Arm A",
                opt_arm="OPT-Arm B",
                nominal_params_d256=fam_params[fid],
                preserve_phase_norm=p_norm,
                agc_mode=agc,
                is_zero_neural_trunk=False,
                is_stage4_rl_arm=False,
                kill_criterion=(
                    "Stands as zero-SSL winner unless PT-Arm B or PT-Arm C improves CRPS_mix "
                    ">= 0.4% (DM p < 0.05) AND strictly lifts sharpe_2x"
                ),
            )
        )
        arms.append(
            RivalDistinctionSpec(
                arm_id=f"PT_ARM_C__{fid}",
                bracket_id=2,
                bracket_name="PRETRAINING",
                axis_label="PT-Arm C",
                family_id=fid,
                control_reference_arm_id=f"PT_ARM_A__{fid}",
                repo_class_anchor=(
                    "v15.families.dataset_era_adapter.DatasetEraAdapter + "
                    "ExcessTeacherRiskVREx (1926->2023)"
                ),
                philosophy_summary=(
                    f"{fid} Multi-Era 1926->2023 prior-Mahalanobis turbulence curriculum with "
                    "ERA_ABSENT=-1 masks and scale-free excess-GBDT-risk V-REx"
                ),
                pretrain_arm="PT-Arm C",
                sft_arm="SFT-Arm A",
                rl_arm="RL-Arm A",
                opt_arm="OPT-Arm B",
                nominal_params_d256=fam_params[fid],
                preserve_phase_norm=p_norm,
                agc_mode=agc,
                is_zero_neural_trunk=False,
                is_stage4_rl_arm=False,
                kill_criterion=(
                    "Killed back to PT-Arm A/B unless relative CRPS_mix improves >= 0.4% "
                    "(DM p < 0.05) AND sharpe_2x strictly improves"
                ),
            )
        )

    # ------------------------------------------------------------------
    # Bracket 3: SFT / Distributional Distinctions (2 hosts x 2 new arms = 4 arms;
    # compared against SFT-Arm A Frozen-Belief 20-Atom CRPS+FZ0 -> St.3 KKT baseline)
    # ------------------------------------------------------------------
    for host_tag, host_fid, host_ref in (
        ("TOP_SINGLE", "F3", "F3_ARM_A"),
        ("ENSEMBLE_F5", "F5", "F5_ARM_A"),
    ):
        agc = "exclude_f4" if host_fid in ("F4", "F5") else "standard"
        arms.append(
            RivalDistinctionSpec(
                arm_id=f"SFT_ARM_B__{host_tag}",
                bracket_id=3,
                bracket_name="SFT_DISTRIBUTIONAL",
                axis_label="SFT-Arm B",
                family_id=host_fid,
                control_reference_arm_id=host_ref,
                repo_class_anchor=(
                    "intra_family_deep_coupling.compute_end_to_end_decision_head + CAGrad(c=0.15)"
                ),
                philosophy_summary=(
                    f"{host_fid} Conflict-Averse Joint CRPS_mix+FZ0 + Hook-6 KKT DFL via CAGrad "
                    "(c=0.15 trust ball anchored to CRPS gradient inside D_tr_pred before freeze)"
                ),
                pretrain_arm="PT-Arm B",
                sft_arm="SFT-Arm B",
                rl_arm="RL-Arm A",
                opt_arm="OPT-Arm B",
                nominal_params_d256=fam_params[host_fid],
                preserve_phase_norm=False,
                agc_mode=agc,
                is_zero_neural_trunk=False,
                is_stage4_rl_arm=False,
                kill_criterion=(
                    "Killed if CRPS_mix degrades > +0.75% vs SFT-Arm A, var05_cc_p < 0.05, "
                    "or delta_sharpe_2x < +0.05 (SPA p >= 0.05)"
                ),
            )
        )
        arms.append(
            RivalDistinctionSpec(
                arm_id=f"SFT_ARM_C__{host_tag}",
                bracket_id=3,
                bracket_name="SFT_DISTRIBUTIONAL",
                axis_label="SFT-Arm C",
                family_id=host_fid,
                control_reference_arm_id=host_ref,
                repo_class_anchor=(
                    "v15.stats.selective_conformal.LTTCalibrator + CausalSplitConfTrCRC"
                ),
                philosophy_summary=(
                    f"{host_fid} Causal-Split ConfTr/CRC tail-calibrated SFT inside D_tr_pred "
                    "(embargo >= L_h, Stage-5 D_cal untouched, 0.10 Winkler-CRC sharpness)"
                ),
                pretrain_arm="PT-Arm B",
                sft_arm="SFT-Arm C",
                rl_arm="RL-Arm A",
                opt_arm="OPT-Arm B",
                nominal_params_d256=fam_params[host_fid],
                preserve_phase_norm=False,
                agc_mode=agc,
                is_zero_neural_trunk=False,
                is_stage4_rl_arm=False,
                kill_criterion=(
                    "Survives iff mpiw_90 tightens >= 3.0% at valid coverage [0.88, 0.92] "
                    "AND Protocol 5 cvar_95 & sharpe_2x beat SFT-Arm A"
                ),
            )
        )

    # ------------------------------------------------------------------
    # Bracket 4: Post-Training / RL Distinctions (2 F5 hosts x 2 RL arms = 4 arms;
    # compared against RL-Arm A Zero-RL Stage-3 Smooth-Proximal KKT + OW DFL control)
    # ------------------------------------------------------------------
    for host_arm_id, host_params, p_norm in (
        ("F5_ARM_A", 6_970_000, False),
        ("F5_ARM_B", 1_640_000, True),
    ):
        arms.append(
            RivalDistinctionSpec(
                arm_id=f"RL_ARM_B__{host_arm_id}",
                bracket_id=4,
                bracket_name="POSTTRAINING_RL",
                axis_label="RL-Arm B",
                family_id="F5",
                control_reference_arm_id=host_arm_id,
                repo_class_anchor="v15.rl_worlds.world_stepper_v3.WorldStepperV3 + CVaRDrGRPOExec",
                philosophy_summary=(
                    f"{host_arm_id} frozen Z_OOF + 6D execution overlay trained by critic-free "
                    "CVaR-DrGRPO-Exec (G=8, adv_std_floor=0.005, KL-to-pi_DFL) on D_tr_dec2"
                ),
                pretrain_arm="PT-Arm B",
                sft_arm="SFT-Arm A",
                rl_arm="RL-Arm B",
                opt_arm="OPT-Arm B",
                nominal_params_d256=host_params + 16_000,
                preserve_phase_norm=p_norm,
                agc_mode="exclude_f4",
                is_zero_neural_trunk=False,
                is_stage4_rl_arm=True,
                kill_criterion=(
                    "Killed back to STAGE_3_FROZEN_DFL if ANY of 6 gates fails on ANY seed "
                    "{42,43,44} vs RL-Arm A"
                ),
            )
        )
        arms.append(
            RivalDistinctionSpec(
                arm_id=f"RL_ARM_C__{host_arm_id}",
                bracket_id=4,
                bracket_name="POSTTRAINING_RL",
                axis_label="RL-Arm C",
                family_id="F5",
                control_reference_arm_id=host_arm_id,
                repo_class_anchor="v15.rl_worlds.world_stepper_v3.WorldStepperV3 + OfflineIQLCalQL",
                philosophy_summary=(
                    f"{host_arm_id} frozen Z_OOF + 6D execution overlay trained by Offline-IQL "
                    "(tau=0.60) + Cal-QL lower bound Q >= V^DFL + KL-to-pi_DFL on D_tr_dec2"
                ),
                pretrain_arm="PT-Arm B",
                sft_arm="SFT-Arm A",
                rl_arm="RL-Arm C",
                opt_arm="OPT-Arm B",
                nominal_params_d256=host_params + 16_000,
                preserve_phase_norm=p_norm,
                agc_mode="exclude_f4",
                is_zero_neural_trunk=False,
                is_stage4_rl_arm=True,
                kill_criterion=(
                    "Killed back to STAGE_3_FROZEN_DFL if ANY of 6 gates fails on ANY seed "
                    "{42,43,44} vs RL-Arm A"
                ),
            )
        )

    # ------------------------------------------------------------------
    # Bracket 5: Optimizer / Plasticity / Soup Distinctions (5 families x 2 new arms = 10 arms;
    # compared against OPT-Arm B AnchoredAdamW+CautiousOrthoGrad+F2 SO(2) Retraction baseline)
    # ------------------------------------------------------------------
    for fid in CANONICAL_FIVE_FAMILIES:
        p_norm = fid == "F2"
        agc = "exclude_f4" if fid in ("F4", "F5") else "standard"
        arms.append(
            RivalDistinctionSpec(
                arm_id=f"OPT_ARM_A__{fid}",
                bracket_id=5,
                bracket_name="OPTIMIZER_PLASTICITY_SOUP",
                axis_label="OPT-Arm A",
                family_id=fid,
                control_reference_arm_id=fam_ref_arm[fid],
                repo_class_anchor=(
                    "mmarrs.autotuner_sota.MuonHybridOptimizer(use_bf16_ns=False) + "
                    "training.anchored_decay.AnchoredAdamW"
                ),
                philosophy_summary=(
                    f"{fid} Pure-FP32 Anchored-Muon (NS5 with FP64 pre-norm on 2D Euclidean "
                    "trunks) + AnchoredAdamW on 1D norms, Single-Zero bridges, F2 rotors, F4/F5 "
                    "routers"
                ),
                pretrain_arm="PT-Arm B",
                sft_arm="SFT-Arm A",
                rl_arm="RL-Arm A",
                opt_arm="OPT-Arm A",
                nominal_params_d256=fam_params[fid],
                preserve_phase_norm=p_norm,
                agc_mode=agc,
                is_zero_neural_trunk=False,
                is_stage4_rl_arm=False,
                kill_criterion=(
                    "Killed back to OPT-Arm B unless beating OPT-Arm B on CRPS_mix & sharpe_2x "
                    "with max router logit <= 30.0 and F2 norm in [0.70, 1.42]"
                ),
            )
        )
        arms.append(
            RivalDistinctionSpec(
                arm_id=f"OPT_ARM_C__{fid}",
                bracket_id=5,
                bracket_name="OPTIMIZER_PLASTICITY_SOUP",
                axis_label="OPT-Arm C",
                family_id=fid,
                control_reference_arm_id=fam_ref_arm[fid],
                repo_class_anchor=(
                    "training.anchored_decay.AnchoredAdamW + training.shrink_perturb.ShrinkPerturb "
                    "+ mmarrs.dl_lifecycle_masterpiece_sota.CausalWeightEMA(dual_regime)"
                ),
                philosophy_summary=(
                    f"{fid} Regime-Split Dual-EMA (calm/turbulent gated by causal B4 state) + "
                    "manifold-safe rollover ShrinkPerturb (tangent angular step on F2 SO(2), "
                    "banned on Single-Zero W_out=0)"
                ),
                pretrain_arm="PT-Arm B",
                sft_arm="SFT-Arm A",
                rl_arm="RL-Arm A",
                opt_arm="OPT-Arm C",
                nominal_params_d256=fam_params[fid],
                preserve_phase_norm=p_norm,
                agc_mode=agc,
                is_zero_neural_trunk=False,
                is_stage4_rl_arm=False,
                kill_criterion=(
                    "Killed back to OPT-Arm B unless reducing dormant_pct and improving "
                    "Protocol 4 HighVol/Bear & overall sharpe_2x (SPA p < 0.05)"
                ),
            )
        )

    return tuple(arms)


class CanonicalTournamentRegistry:
    """Immutable pre-registered registry of all ``K = 44`` rival distinction arms."""

    def __init__(
        self,
        arms: Sequence[RivalDistinctionSpec] | None = None,
        *,
        enforce_canonical_k44: bool = True,
    ) -> None:
        enforce_k44_b = _require_strict_bool(enforce_canonical_k44, "enforce_canonical_k44")
        raw_arms = _build_canonical_44_arms() if arms is None else tuple(arms)
        if not raw_arms:
            raise ValueError("CanonicalTournamentRegistry requires >= 1 RivalDistinctionSpec")
        if enforce_k44_b and len(raw_arms) != CANONICAL_K_TRIALS:
            raise ValueError(
                f"CANONICAL_K_MISMATCH: expected exact K={CANONICAL_K_TRIALS} arms, "
                f"got {len(raw_arms)}"
            )

        by_id: dict[str, RivalDistinctionSpec] = {}
        for spec in raw_arms:
            if not isinstance(spec, RivalDistinctionSpec):
                raise TypeError(f"Expected RivalDistinctionSpec, got {type(spec).__name__}")
            if spec.arm_id in by_id:
                raise ValueError(f"Duplicate arm_id={spec.arm_id!r} in tournament registry")
            by_id[spec.arm_id] = spec

        # Validate every control reference points to a pre-registered arm
        for spec in raw_arms:
            if (
                spec.control_reference_arm_id is not None
                and spec.control_reference_arm_id not in by_id
            ):
                raise ValueError(
                    f"Arm {spec.arm_id!r} references unknown control arm "
                    f"{spec.control_reference_arm_id!r}"
                )

        if enforce_k44_b:
            bracket_counts: dict[int, int] = {b: 0 for b in range(6)}
            b1_counts: dict[str, int] = {fid: 0 for fid in CANONICAL_FIVE_FAMILIES}
            for spec in raw_arms:
                bracket_counts[spec.bracket_id] += 1
                if spec.bracket_id == 1:
                    b1_counts[spec.family_id] += 1
            expected_brackets = dict(_CANONICAL_BRACKET_COUNTS)
            if bracket_counts != expected_brackets:
                raise ValueError(
                    f"CANONICAL_BRACKET_COUNT_MISMATCH: expected {expected_brackets}, "
                    f"got {bracket_counts}"
                )
            expected_b1 = {"F1": 3, "F2": 3, "F3": 3, "F4": 2, "F5": 3}
            if b1_counts != expected_b1:
                raise ValueError(
                    f"BRACKET1_FAMILY_COUNT_MISMATCH: expected {expected_b1}, got {b1_counts}"
                )
            for req_ctrl in ("B1_ARM_A", "B1_ARM_B", "F5_ARM_C"):
                if req_ctrl not in by_id:
                    raise ValueError(
                        f"MISSING_REQUIRED_CONTROL_ARM: canonical K=44 registry must include "
                        f"{req_ctrl!r}"
                    )
            if by_id["B1_ARM_A"].bracket_id != 0 or by_id["B1_ARM_B"].bracket_id != 0:
                raise ValueError("B1_ARM_A and B1_ARM_B must reside in Bracket 0 (TABULAR_FLOOR)")
            if (
                by_id["F5_ARM_C"].bracket_id != 1
                or by_id["F5_ARM_C"].family_id != "F5"
                or not by_id["F5_ARM_C"].is_zero_neural_trunk
            ):
                raise ValueError(
                    "F5_ARM_C must reside in Bracket 1 for F5 with is_zero_neural_trunk=True"
                )

        self._arms: tuple[RivalDistinctionSpec, ...] = raw_arms
        self._by_id: Mapping[str, RivalDistinctionSpec] = MappingProxyType(by_id)
        self._registry_digest: str = _canonical_sha256(
            {
                "schema_version": SCHEMA_VERSION,
                "k_trials": len(raw_arms),
                "arms": [a.to_canonical_dict() for a in raw_arms],
            }
        )

    @classmethod
    def build_canonical(cls) -> CanonicalTournamentRegistry:
        """Build the certified ``K = 44`` Carbon Rival-Distinctions Registry."""
        return cls(arms=None, enforce_canonical_k44=True)

    @property
    def arms(self) -> tuple[RivalDistinctionSpec, ...]:
        return self._arms

    @property
    def arm_ids(self) -> tuple[str, ...]:
        return tuple(a.arm_id for a in self._arms)

    @property
    def k_trials(self) -> int:
        return len(self._arms)

    @property
    def registry_digest(self) -> str:
        return self._registry_digest

    def get(self, arm_id: str) -> RivalDistinctionSpec:
        if arm_id not in self._by_id:
            raise TrialLedgerViolationError(
                f"UNREGISTERED_ARM_FORBIDDEN: arm_id={arm_id!r} is NOT in the pre-registered "
                f"K={self.k_trials} registry (digest={self._registry_digest[:16]}...)"
            )
        return self._by_id[arm_id]

    def arms_in_bracket(self, bracket_id: int) -> tuple[RivalDistinctionSpec, ...]:
        b_id = _require_strict_int(bracket_id, "bracket_id", min_value=0, max_value=5)
        return tuple(a for a in self._arms if a.bracket_id == b_id)

    def arms_for_family(
        self, family_id: str, *, bracket_id: int | None = None
    ) -> tuple[RivalDistinctionSpec, ...]:
        b_id: int | None = (
            None
            if bracket_id is None
            else _require_strict_int(bracket_id, "bracket_id", min_value=0, max_value=5)
        )
        fid = assert_canonical_family_or_b1_control(family_id, allow_b1=(b_id is None or b_id == 0))
        return tuple(
            a for a in self._arms if a.family_id == fid and (b_id is None or a.bracket_id == b_id)
        )

    def bracket_counts(self) -> dict[int, int]:
        counts = {b: 0 for b in range(6)}
        for a in self._arms:
            counts[a.bracket_id] += 1
        return counts


@dataclass(frozen=True, slots=True)
class TrialLedgerEntry:
    """Append-only cryptographic record of ONE evaluated tournament arm."""

    arm_id: str
    family_id: str
    bracket_id: int
    seeds: tuple[int, ...]
    n_sessions: int
    net_returns_1x_sha256: str
    net_returns_2x_sha256: str
    status: Literal["EVALUATED", "KILLED", "FAILED_ENGINEERING"]
    note: str = ""


class TrialLedger:
    """Append-only ``K``-trial ledger forbidding unlogged trials and post-hoc ``K`` shrinkage."""

    def __init__(self, registry: CanonicalTournamentRegistry) -> None:
        if not isinstance(registry, CanonicalTournamentRegistry):
            raise TypeError("registry must be CanonicalTournamentRegistry")
        self._registry = registry
        self._entries: dict[str, TrialLedgerEntry] = {}
        self._killed_reasons: dict[str, tuple[str, ...]] = {}
        self._order: list[str] = []

    @property
    def registry_digest(self) -> str:
        return self._registry.registry_digest

    @property
    def preregistered_k(self) -> int:
        return self._registry.k_trials

    @property
    def logged_k(self) -> int:
        return len(self._entries)

    @property
    def effective_k_denominator(self) -> int:
        """Denominator passed to DSR/multiple-testing tests: NEVER smaller than preregistered K!"""
        return max(self.preregistered_k, self.logged_k)

    def assert_honest_k_denominator(self, reported_k: int) -> int:
        """Fail closed if caller attempts post-hoc K shrinkage below pre-registered/logged K."""
        k_val = _require_strict_int(reported_k, "reported_k", min_value=1)
        min_honest = self.effective_k_denominator
        if k_val < min_honest:
            raise TrialLedgerViolationError(
                f"POST_HOC_K_SHRINKAGE_FORBIDDEN: reported_k={k_val} < honest K={min_honest} "
                f"(preregistered={self.preregistered_k}, logged={self.logged_k})!"
            )
        return k_val

    def record_trial(
        self,
        *,
        arm_id: str,
        seeds: Sequence[int],
        net_returns_1x: np.ndarray,
        net_returns_2x: np.ndarray,
        status: Literal["EVALUATED", "KILLED", "FAILED_ENGINEERING"] = "EVALUATED",
        note: str = "",
    ) -> TrialLedgerEntry:
        spec = self._registry.get(arm_id)
        if arm_id in self._entries:
            raise TrialLedgerViolationError(
                f"DUPLICATE_TRIAL_ENTRY_FORBIDDEN: arm_id={arm_id!r} already logged in ledger"
            )
        if status not in ("EVALUATED", "KILLED", "FAILED_ENGINEERING"):
            raise ValueError(f"Invalid trial status={status!r}")
        r1 = _validate_module_dtype_and_array(net_returns_1x, f"{arm_id}.net_returns_1x", ndim=1)
        r2 = _validate_module_dtype_and_array(net_returns_2x, f"{arm_id}.net_returns_2x", ndim=1)
        if r1.shape[0] != r2.shape[0] or r1.shape[0] < 1:
            raise ValueError(f"Return length mismatch for {arm_id}: {r1.shape} vs {r2.shape}")
        if not (np.all(np.isfinite(r1)) and np.all(np.isfinite(r2))):
            raise ValueError(f"Non-finite return series rejected for {arm_id}")
        seed_tuple = tuple(_require_strict_int(s, "seed") for s in seeds)
        if not seed_tuple:
            raise ValueError(f"At least one seed required for {arm_id}")
        r1_canon = np.ascontiguousarray(r1, dtype=np.float64)
        r2_canon = np.ascontiguousarray(r2, dtype=np.float64)
        # Canonicalize IEEE -0.0 -> +0.0 before SHA-256 hashing so equal values hash identically
        r1_canon = np.ascontiguousarray(np.where(r1_canon == 0.0, 0.0, r1_canon), dtype=np.float64)
        r2_canon = np.ascontiguousarray(np.where(r2_canon == 0.0, 0.0, r2_canon), dtype=np.float64)
        r1_hash = hashlib.sha256(r1_canon.tobytes()).hexdigest()
        r2_hash = hashlib.sha256(r2_canon.tobytes()).hexdigest()
        entry = TrialLedgerEntry(
            arm_id=arm_id,
            family_id=spec.family_id,
            bracket_id=spec.bracket_id,
            seeds=seed_tuple,
            n_sessions=int(r1.shape[0]),
            net_returns_1x_sha256=r1_hash,
            net_returns_2x_sha256=r2_hash,
            status=status,
            note=str(note),
        )
        self._entries[arm_id] = entry
        self._order.append(arm_id)
        return entry

    def mark_killed(self, arm_id: str, reasons: Sequence[str]) -> None:
        """Record arm elimination WITHOUT deleting it from the K-trial denominator."""
        if arm_id not in self._entries:
            raise TrialLedgerViolationError(
                f"Cannot kill unlogged arm_id={arm_id!r}; all trials must be logged first"
            )
        old = self._entries[arm_id]
        reason_t = tuple(_require_nonempty_str(r, "kill_reason") for r in reasons)
        if not reason_t:
            raise ValueError("kill reasons must be non-empty")
        self._killed_reasons[arm_id] = reason_t
        self._entries[arm_id] = TrialLedgerEntry(
            arm_id=old.arm_id,
            family_id=old.family_id,
            bracket_id=old.bracket_id,
            seeds=old.seeds,
            n_sessions=old.n_sessions,
            net_returns_1x_sha256=old.net_returns_1x_sha256,
            net_returns_2x_sha256=old.net_returns_2x_sha256,
            status="KILLED",
            note="; ".join(reason_t),
        )

    def remove_trial(self, arm_id: str) -> None:
        """Permanently forbidden: eliminating an arm NEVER removes it from the trial ledger."""
        raise TrialLedgerViolationError(
            f"TRIAL_DELETION_FORBIDDEN: cannot remove {arm_id!r} from append-only K-trial ledger "
            "(all losers must remain in DSR/SPA/RW/MCS denominator!)"
        )

    def killed_reasons(self, arm_id: str) -> tuple[str, ...]:
        """Return immutable kill reasons recorded for ``arm_id`` (empty tuple if not killed)."""
        return self._killed_reasons.get(arm_id, ())

    def all_killed_reasons(self) -> Mapping[str, tuple[str, ...]]:
        """Return read-only mapping of every killed arm to its recorded elimination reasons."""
        return MappingProxyType(dict(self._killed_reasons))

    def entries(self) -> tuple[TrialLedgerEntry, ...]:
        return tuple(self._entries[aid] for aid in self._order)

    def ledger_digest(self) -> str:
        return _canonical_sha256(
            {
                "registry_digest": self.registry_digest,
                "preregistered_k": self.preregistered_k,
                "logged_k": self.logged_k,
                "entries": [
                    {
                        "arm_id": e.arm_id,
                        "family_id": e.family_id,
                        "bracket_id": e.bracket_id,
                        "seeds": list(e.seeds),
                        "n_sessions": e.n_sessions,
                        "net_returns_1x_sha256": e.net_returns_1x_sha256,
                        "net_returns_2x_sha256": e.net_returns_2x_sha256,
                        "status": e.status,
                        "note": e.note,
                    }
                    for e in self.entries()
                ],
            }
        )


# ---------------------------------------------------------------------------
# 2. Mode B Single-Shot Reveal Token (Forward Declaration for Store Seal)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ModeBRevealToken:
    """Single-shot immutable reveal authorization for sealed Mode B (`>= 2024-01-01Z`)."""

    stage5_lock_digest: str
    rung3_schedule_sha256: str
    preopen_ledger_merkle_root: str
    winner_family_id: str
    winner_model_hash: str
    reveal_operator: str
    revealed_at_utc_iso: str
    min_reveal_ts_ns: int
    weight_updates_permitted: Literal[False]
    hyperparam_edits_permitted: Literal[False]
    reveal_digest: str
    reveal_signature_hmac_sha256: str

    def __post_init__(self) -> None:
        _require_sha256_hex(self.stage5_lock_digest, "stage5_lock_digest")
        _require_sha256_hex(self.rung3_schedule_sha256, "rung3_schedule_sha256")
        _require_sha256_hex(self.preopen_ledger_merkle_root, "preopen_ledger_merkle_root")
        assert_canonical_family_or_b1_control(self.winner_family_id, allow_b1=False)
        _require_nonempty_str(self.winner_model_hash, "winner_model_hash")
        _require_nonempty_str(self.reveal_operator, "reveal_operator")
        _require_utc_iso_timestamp(self.revealed_at_utc_iso, "revealed_at_utc_iso")
        min_ts = _require_strict_int(self.min_reveal_ts_ns, "min_reveal_ts_ns")
        if min_ts < SEAL_CUTOFF_TS_NS:
            raise ModeBRevealSealError(
                f"ModeBRevealToken min_reveal_ts_ns={min_ts} < SEAL_CUTOFF_TS_NS"
            )
        if _require_strict_bool(self.weight_updates_permitted, "weight_updates_permitted"):
            raise ModeBRevealSealError("weight_updates_permitted MUST be False in Mode B reveal")
        if _require_strict_bool(self.hyperparam_edits_permitted, "hyperparam_edits_permitted"):
            raise ModeBRevealSealError("hyperparam_edits_permitted MUST be False in Mode B reveal")
        _require_sha256_hex(self.reveal_digest, "reveal_digest")
        _require_sha256_hex(self.reveal_signature_hmac_sha256, "reveal_signature_hmac_sha256")
        expected_digest = _canonical_sha256(
            {
                "stage5_lock_digest": self.stage5_lock_digest,
                "rung3_schedule_sha256": self.rung3_schedule_sha256,
                "preopen_ledger_merkle_root": self.preopen_ledger_merkle_root,
                "winner_family_id": self.winner_family_id,
                "winner_model_hash": self.winner_model_hash,
                "reveal_operator": self.reveal_operator,
                "revealed_at_utc_iso": self.revealed_at_utc_iso,
                "min_reveal_ts_ns": min_ts,
            }
        )
        if not hmac.compare_digest(expected_digest, self.reveal_digest):
            raise ModeBRevealSealError(
                "FORGED_MODE_B_REVEAL_DIGEST: ModeBRevealToken reveal_digest does not match "
                "canonical payload SHA-256!"
            )


# ---------------------------------------------------------------------------
# 3. ZeroCopySessionStore (Pure FP32 Bounded-RAM Streaming Session Store)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _StoredSessionSlab:
    """Immutable read-only pure-FP32 slab inside ``ZeroCopySessionStore``."""

    features_fp32: np.ndarray  # [N, F] float32
    context_fp32: np.ndarray  # [N, C] float32
    law_fp32: np.ndarray  # [N, L] float32
    b9_features_fp32: np.ndarray | None  # [N, B] float32 | None
    b9_presence_i8: np.ndarray | None  # [N, B] int8 | None
    targets_fp32: np.ndarray | None  # [N] or [N, H] float32 | None
    asset_uid: np.ndarray  # [N] int64
    market_id: np.ndarray  # [N] int64
    instrument_type: np.ndarray  # [N] int64
    session_id: np.ndarray  # [N] int64
    decision_ts_ns: np.ndarray  # [N] int64
    label_avail_ts_ns: np.ndarray | None  # [N] or [N, H] int64 | None
    fm8_partition_id: np.ndarray  # [N] int64
    feature_presence_i8: np.ndarray  # [N, F] int8
    active_mask: np.ndarray  # [N] bool
    slab_bytes: int


@dataclass(frozen=True, slots=True)
class SessionChunkBatch:
    """Pure-FP32 double-buffered chunk yielded by ``ZeroCopySessionStore``."""

    chunk_index: int
    staging_slot_id: int
    dataset_id: UnifiedDatasetId
    data_mode: DataMode
    features_fp32: Tensor  # [M, F] torch.float32
    context_fp32: Tensor  # [M, C] torch.float32
    law_fp32: Tensor  # [M, L] torch.float32
    b9_features_fp32: Tensor | None  # [M, B] torch.float32 | None
    b9_presence_i8: Tensor | None  # [M, B] torch.int8 | None
    targets_fp32: Tensor | None  # [M] or [M, H] torch.float32 | None
    asset_uid: Tensor  # [M] torch.int64
    market_id: Tensor  # [M] torch.int64
    instrument_type: Tensor  # [M] torch.int64
    session_id: Tensor  # [M] torch.int64
    decision_ts_ns: Tensor  # [M] torch.int64
    fm8_partition_id: Tensor  # [M] torch.int64
    feature_presence_i8: Tensor  # [M, F] torch.int8
    active_mask: Tensor  # [M] torch.bool
    chunk_bytes: int
    double_buffer_ring_bytes: int
    pinned_actual: bool
    precision_policy: Literal["strict_ieee_fp32"] = STRICT_FP32_PRECISION_POLICY


@dataclass(frozen=True, slots=True)
class SlotMemoryBudget:
    """Exact pure-FP32 per-slot & dual-slot VRAM/RAM budget proof for RTX PRO 6000."""

    hardware_target: str
    family_id: str
    width: int
    depth: int
    param_count: int
    chunk_sessions: int
    max_assets_per_session: int
    feature_dim: int
    weights_grads_opt_ema_gib: float
    activations_and_loss_gib: float
    h2d_double_buffer_ring_gib: float
    cuda_context_and_allocator_gib: float
    slot_peak_vram_gib: float
    dual_slot_total_vram_gib: float
    host_resident_gib: float
    max_slot_vram_cap_gib: float
    target_slot_vram_gib: float
    total_usable_vram_cap_gib: float
    within_target_32gib: bool
    within_hard_cap_42gib: bool
    within_dual_84gib: bool
    precision_policy: Literal["strict_ieee_fp32"] = STRICT_FP32_PRECISION_POLICY


def _freeze_copy(arr: np.ndarray, *, dtype: Any) -> np.ndarray:
    out = np.array(arr, dtype=dtype, copy=True, order="C")
    out.flags.writeable = False
    return out


def _slab_nbytes(*arrays: np.ndarray | None) -> int:
    return int(sum(int(a.nbytes) for a in arrays if a is not None))


class ZeroCopySessionStore:
    """Pure IEEE-754 ``FP32`` bounded-RAM streaming store with FM-8 & Mode A isolation.

    Avoids duplicating ``33.07 GiB`` full-dataset static VRAM preloads across dual parallel
    ``RTX PRO 6000`` workers by storing immutable pure-``FP32`` host slabs (or read-only OS-paged
    ``np.memmap`` slabs in ``mmap_zero_copy`` mode) under a hard RAM ceiling and streaming
    fixed-size double-buffered ``torch.float32`` chunks with ``O(chunk)`` working memory.
    """

    def __init__(
        self,
        dataset_id: UnifiedDatasetId | str,
        *,
        data_mode: DataMode | str | int = DataMode.MODE_A_PRE2024,
        max_host_ram_bytes: int = 32 * (1024**3),
        store_mode: Literal["pinned_h2d", "mmap_zero_copy"] = "pinned_h2d",
        precision_policy: str = STRICT_FP32_PRECISION_POLICY,
        mode_b_reveal_token: ModeBRevealToken | None = None,
        mode_b_gate: ModeBOneShotRevealGate | None = None,
    ) -> None:
        assert_pure_ieee_fp32_policy(precision_policy, check_torch_runtime=True)
        parsed_ds = parse_unified_dataset_id(dataset_id)
        coerced_mode = coerce_data_mode(data_mode)
        if coerced_mode == DataMode.MODE_B_LIVE_T0:
            if (
                type(mode_b_reveal_token) is not ModeBRevealToken
                or type(mode_b_gate) is not ModeBOneShotRevealGate
                or not mode_b_gate.verify_token(mode_b_reveal_token)
            ):
                raise ModeBRevealSealError(
                    "MODE_B_SEALED_IN_STORE: constructing a MODE_B_LIVE_T0 ZeroCopySessionStore "
                    "requires an authentic Stage-5 one-shot ModeBRevealToken verified by its "
                    "issuing ModeBOneShotRevealGate!"
                )
        max_ram = _require_strict_int(max_host_ram_bytes, "max_host_ram_bytes", min_value=1024)
        if store_mode not in ("pinned_h2d", "mmap_zero_copy"):
            raise ValueError(f"Unsupported store_mode={store_mode!r}")

        # Private read-only configuration attributes (prevents post-construction seal/RAM mutation)
        self._dataset_id: UnifiedDatasetId = parsed_ds
        self._spec = UNIFIED_DATASET_SPECS[parsed_ds]
        self._data_mode: DataMode = coerced_mode
        self._mode_b_reveal_token: ModeBRevealToken | None = mode_b_reveal_token
        self._mode_b_gate: ModeBOneShotRevealGate | None = mode_b_gate
        self._max_host_ram_bytes: int = max_ram
        self._store_mode: Literal["pinned_h2d", "mmap_zero_copy"] = store_mode
        self._precision_policy: Literal["strict_ieee_fp32"] = STRICT_FP32_PRECISION_POLICY

        self._mmap_dir: str | None = None
        self._mmap_finalizer: weakref.finalize | None = None
        if store_mode == "mmap_zero_copy":
            self._mmap_dir = tempfile.mkdtemp(prefix="v15_zc_mmap_")
            self._mmap_finalizer = weakref.finalize(
                self, shutil.rmtree, self._mmap_dir, ignore_errors=True
            )

        self._slabs: list[_StoredSessionSlab] = []
        self._slab_tensor_cache: list[dict[str, Tensor]] = []
        self._sorted_index_cache: dict[
            tuple[int | None, int | None, bool],
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        ] = {}
        self._resident_bytes: int = 0
        self._total_rows: int = 0
        self._feature_dim: int | None = None
        self._context_dim: int | None = None
        self._law_dim: int | None = None
        self._b9_dim: int | None = None
        self._has_b9: bool | None = None
        self._has_targets: bool | None = None
        self._target_tail_shape: tuple[int, ...] | None = None

    @property
    def dataset_id(self) -> UnifiedDatasetId:
        return self._dataset_id

    @property
    def spec(self) -> Any:
        return self._spec

    @property
    def data_mode(self) -> DataMode:
        return self._data_mode

    @property
    def mode_b_reveal_token(self) -> ModeBRevealToken | None:
        return self._mode_b_reveal_token

    @property
    def max_host_ram_bytes(self) -> int:
        return self._max_host_ram_bytes

    @property
    def store_mode(self) -> Literal["pinned_h2d", "mmap_zero_copy"]:
        return self._store_mode

    @property
    def precision_policy(self) -> Literal["strict_ieee_fp32"]:
        return self._precision_policy

    @property
    def mmap_backing_dir(self) -> str | None:
        return self._mmap_dir

    def close(self) -> None:
        """Release any temporary ``mmap_zero_copy`` backing directory cleanly."""
        self._slabs.clear()
        self._slab_tensor_cache.clear()
        self._sorted_index_cache.clear()
        self._resident_bytes = 0
        self._total_rows = 0
        if self._mmap_finalizer is not None and self._mmap_finalizer.alive:
            self._mmap_finalizer()
        self._mmap_dir = None

    def __enter__(self) -> ZeroCopySessionStore:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _persist_slab_array(
        self,
        arr: np.ndarray,
        *,
        dtype: Any,
        slab_idx: int,
        tag: str,
        already_owned: bool = False,
    ) -> np.ndarray:
        """Store an array as immutable host buffer (`pinned_h2d`) or read-only `np.memmap`."""
        target_dtype = np.dtype(dtype)
        if self._store_mode == "pinned_h2d":
            if (
                already_owned
                and arr.dtype == target_dtype
                and arr.flags.c_contiguous
                and not arr.flags.writeable
            ):
                return arr
            return _freeze_copy(arr, dtype=target_dtype)
        if self._mmap_dir is None:
            raise RuntimeError("ZeroCopySessionStore mmap_zero_copy backing directory is closed")
        c_arr = (
            arr
            if (arr.dtype == target_dtype and arr.flags.c_contiguous)
            else np.ascontiguousarray(arr, dtype=target_dtype)
        )
        path = Path(self._mmap_dir) / f"slab{slab_idx:06d}_{tag}.bin"
        c_arr.tofile(path)
        mm = np.memmap(path, dtype=c_arr.dtype, mode="r", shape=c_arr.shape)
        return mm

    @property
    def resident_bytes(self) -> int:
        return self._resident_bytes

    @property
    def resident_gib(self) -> float:
        return float(self._resident_bytes) / _BYTES_PER_GIB

    @property
    def total_rows(self) -> int:
        return self._total_rows

    @property
    def n_slabs(self) -> int:
        return len(self._slabs)

    @property
    def feature_dim(self) -> int:
        return 0 if self._feature_dim is None else self._feature_dim

    @property
    def b9_feature_dim(self) -> int:
        return 0 if self._b9_dim is None else self._b9_dim

    def fm8_partitions_present(self) -> tuple[int, ...]:
        parts: set[int] = set()
        for slab in self._slabs:
            for c in np.unique(slab.fm8_partition_id).tolist():
                if int(c) >= 0:
                    parts.add(int(c))
        return tuple(sorted(parts))

    def append_unified_batch(
        self,
        batch: UnifiedMarketBatch,
        *,
        targets_fp32: np.ndarray | Tensor | None = None,
    ) -> int:
        """Ingest a certified ``UnifiedMarketBatch`` from frozen ``Unified2DatasetTape``."""
        if not isinstance(batch, UnifiedMarketBatch):
            raise TypeError(f"Expected UnifiedMarketBatch, got {type(batch).__name__}")
        if batch.dataset_id != self.dataset_id:
            raise ValueError(
                f"CROSS_DATASET_MIXING_FORBIDDEN: batch dataset_id={batch.dataset_id.value!r} "
                f"!= store dataset_id={self.dataset_id.value!r}"
            )
        if batch.data_mode != self.data_mode:
            raise SealViolationError(
                f"DATA_MODE_MISMATCH: batch data_mode={batch.data_mode.name} != "
                f"store data_mode={self.data_mode.name}"
            )
        feats_src = (
            batch.scaled_features if batch.scaled_features is not None else batch.raw_features
        )
        return self.append_session_arrays(
            features=feats_src,
            asset_uid=batch.asset_uid,
            market_id=batch.market_id,
            instrument_type=batch.instrument_type,
            session_id=batch.session_id,
            decision_ts_ns=batch.decision_ts_ns,
            feature_presence_i8=batch.feature_presence_i8,
            active_mask=batch.active_mask,
            cross_market_context=batch.cross_market_context,
            institutional_law_features=batch.institutional_law_features,
            b9_features=batch.high_density_features_fp32,
            b9_presence_i8=batch.high_density_presence_i8,
            label_avail_ts_ns=batch.label_avail_ts_ns,
            public_avail_ts_ns=batch.public_avail_ts_ns,
            targets=targets_fp32,
        )

    def append_session_arrays(
        self,
        *,
        features: np.ndarray | Tensor,
        asset_uid: np.ndarray | Sequence[int],
        market_id: np.ndarray | Sequence[int],
        instrument_type: np.ndarray | Sequence[int],
        session_id: np.ndarray | Sequence[int],
        decision_ts_ns: np.ndarray | Sequence[int],
        feature_presence_i8: np.ndarray | None = None,
        active_mask: np.ndarray | None = None,
        cross_market_context: np.ndarray | Tensor | None = None,
        institutional_law_features: np.ndarray | Tensor | None = None,
        b9_features: np.ndarray | Tensor | None = None,
        b9_presence_i8: np.ndarray | None = None,
        label_avail_ts_ns: np.ndarray | None = None,
        public_avail_ts_ns: np.ndarray | None = None,
        targets: np.ndarray | Tensor | None = None,
    ) -> int:
        """Validate and append one immutable pure-FP32 session slab under hard RAM/seal bounds."""
        assert_pure_ieee_fp32_policy(self.precision_policy, check_torch_runtime=True)

        f_raw = _validate_module_dtype_and_array(features, "features", ndim=2)
        n_rows, n_feat = int(f_raw.shape[0]), int(f_raw.shape[1])
        if n_rows < 1 or n_feat < 1:
            raise ValueError(f"features must be non-empty 2D [N>=1, F>=1], got {f_raw.shape}")

        uid = as_checked_int64_1d(asset_uid, "asset_uid", expected_len=n_rows)
        mkt = as_checked_int64_1d(market_id, "market_id", expected_len=n_rows)
        inst = as_checked_int64_1d(instrument_type, "instrument_type", expected_len=n_rows)
        sess = as_checked_int64_1d(session_id, "session_id", expected_len=n_rows)
        dec = as_checked_int64_1d(
            decision_ts_ns,
            "decision_ts_ns",
            expected_len=n_rows,
            min_val=EARLIEST_VALID_TS_NS,
            max_val=INT64_MAX - 1,
        )
        pub: np.ndarray | None = None
        if public_avail_ts_ns is not None:
            pub = as_checked_int64_1d(
                public_avail_ts_ns,
                "public_avail_ts_ns",
                expected_len=n_rows,
                min_val=EARLIEST_VALID_TS_NS,
                max_val=INT64_MAX - 1,
            )
        lbl: np.ndarray | None = None
        if label_avail_ts_ns is not None:
            lbl = as_checked_int64_nd(
                label_avail_ts_ns,
                "label_avail_ts_ns",
                allowed_ndims=(1, 2),
                expected_len0=n_rows,
            )

        # Enforce strict Mode A (< 2024-01-01T00:00:00Z) across ALL clocks using frozen B1 helper!
        enforce_mode_a_timestamps(
            self.data_mode,
            decision_ts_ns=dec,
            public_avail_ts_ns=pub,
            label_avail_ts_ns=lbl,
            earliest_ts_ns=self.spec.earliest_ts_ns,
            forbid_zero_sentinel=False,
        )
        if pub is not None and bool(np.any(pub > dec)):
            raise ValueError("CAUSAL_PUBLIC_AVAIL_VIOLATION: public_avail_ts_ns > decision_ts_ns")

        if feature_presence_i8 is None:
            f_pres = np.ones((n_rows, n_feat), dtype=np.int8)
        else:
            f_pres = as_checked_tristate_i8(feature_presence_i8, "feature_presence_i8")
            if f_pres.shape != (n_rows, n_feat):
                raise ValueError(
                    f"feature_presence_i8 shape {f_pres.shape} != features shape {(n_rows, n_feat)}"
                )

        if active_mask is None:
            act = (uid >= 0) & np.any(f_pres >= 0, axis=1)
        else:
            act_arr = np.asarray(active_mask)
            if act_arr.dtype != np.dtype(np.bool_) or act_arr.shape != (n_rows,):
                raise ValueError(
                    f"active_mask must be bool[N], got dtype={act_arr.dtype} shape={act_arr.shape}"
                )
            act = act_arr.copy()

        # Verify exact FM-8 codes & dataset-allowed instruments via frozen B1 helper!
        fm8_raw = compute_fm8_partition_codes(
            mkt, inst, valid_mask=act, allowed_instruments=self.spec.allowed_instruments
        )
        fm8 = np.ascontiguousarray(np.where(act, fm8_raw, np.int64(-1)), dtype=np.int64)
        for code in np.unique(fm8[act]).tolist():
            if int(code) not in LEGAL_FM8_PARTITION_IDS:
                raise ValueError(f"ILLEGAL_FM8_CODE: {code}")
        fm8.setflags(write=False)

        # Enforce ERA_ABSENT (-1) zero-value honesty & finite active features without
        # redundant FP64 / double-copy temporary buffers on the native FP32 path (P2-B).
        if f_raw.dtype == np.dtype(np.float32):
            f_buf = np.array(f_raw, dtype=np.float32, copy=True, order="C")
            if bool(np.any(np.isinf(f_buf))):
                raise ValueError("NON_FINITE_INF_FEATURE: ±Inf rejected by ZeroCopySessionStore")
            if bool(np.any(np.isnan(f_buf))):
                if bool(np.any(np.isnan(f_buf) & (f_pres >= 0))):
                    raise ValueError("NON_FINITE_NAN_FEATURE: NaN on active feature cell rejected")
            absent_cells = f_pres < 0
            if bool(np.any(absent_cells)):
                if bool(np.any(absent_cells & np.isfinite(f_buf) & (f_buf != 0.0))):
                    raise ValueError(
                        "ERA_ABSENT_NONZERO_VIOLATION: cells with feature_presence_i8 == -1 "
                        "(ERA_ABSENT) MUST have literal 0.0 value!"
                    )
                f_buf[absent_cells] = np.float32(0.0)
            del absent_cells
            f_buf.setflags(write=False)
            f_fp32 = f_buf
        else:
            f_f64 = (
                f_raw
                if f_raw.dtype == np.dtype(np.float64)
                else np.asarray(f_raw, dtype=np.float64)
            )
            if bool(np.any(np.isinf(f_f64))):
                raise ValueError("NON_FINITE_INF_FEATURE: ±Inf rejected by ZeroCopySessionStore")
            if bool(np.any(np.isnan(f_f64))):
                if bool(np.any(np.isnan(f_f64) & (f_pres >= 0))):
                    raise ValueError("NON_FINITE_NAN_FEATURE: NaN on active feature cell rejected")
            absent_cells = f_pres < 0
            has_absent = bool(np.any(absent_cells))
            if has_absent and bool(np.any(absent_cells & np.isfinite(f_f64) & (f_f64 != 0.0))):
                raise ValueError(
                    "ERA_ABSENT_NONZERO_VIOLATION: cells with feature_presence_i8 == -1 "
                    "(ERA_ABSENT) MUST have literal 0.0 value!"
                )
            with np.errstate(over="ignore"):
                f_buf = np.array(f_f64, dtype=np.float32, copy=True, order="C")
            if has_absent:
                f_buf[absent_cells] = np.float32(0.0)
            del absent_cells
            if not bool(np.all(np.isfinite(f_buf))):
                raise ValueError("FP32_OVERFLOW_ON_CAST: feature exceeds IEEE FP32 finite range")
            f_buf.setflags(write=False)
            f_fp32 = f_buf

        if cross_market_context is None:
            ctx_fp32 = np.zeros((n_rows, 24), dtype=np.float32)
            ctx_fp32.setflags(write=False)
        else:
            ctx_raw = _validate_module_dtype_and_array(
                cross_market_context, "cross_market_context", ndim=2
            )
            if ctx_raw.shape[0] != n_rows:
                raise ValueError("cross_market_context row count mismatch")
            if not bool(np.all(np.isfinite(ctx_raw))):
                raise ValueError("cross_market_context contains non-finite values")
            with np.errstate(over="ignore"):
                ctx_fp32 = _freeze_copy(ctx_raw, dtype=np.float32)
            if not bool(np.all(np.isfinite(ctx_fp32))):
                raise ValueError("cross_market_context overflows IEEE FP32")

        if institutional_law_features is None:
            law_fp32 = np.zeros((n_rows, 6), dtype=np.float32)
            law_fp32.setflags(write=False)
        else:
            law_raw = _validate_module_dtype_and_array(
                institutional_law_features, "institutional_law_features", ndim=2
            )
            if law_raw.shape[0] != n_rows:
                raise ValueError("institutional_law_features row count mismatch")
            if not bool(np.all(np.isfinite(law_raw))):
                raise ValueError("institutional_law_features contains non-finite values")
            with np.errstate(over="ignore"):
                law_fp32 = _freeze_copy(law_raw, dtype=np.float32)
            if not bool(np.all(np.isfinite(law_fp32))):
                raise ValueError("institutional_law_features overflows IEEE FP32")

        b9_fp32: np.ndarray | None = None
        b9_pres_out: np.ndarray | None = None
        if b9_features is not None:
            b9_raw = _validate_module_dtype_and_array(b9_features, "b9_features", ndim=2)
            if b9_raw.shape[0] != n_rows or b9_raw.shape[1] < 1:
                raise ValueError(f"Invalid b9_features shape {b9_raw.shape} for N={n_rows}")
            if not bool(np.all(np.isfinite(b9_raw))):
                raise ValueError("b9_features contains non-finite values")
            if b9_presence_i8 is not None:
                b9_p = as_checked_tristate_i8(b9_presence_i8, "b9_presence_i8")
                if b9_p.shape != b9_raw.shape:
                    raise ValueError(
                        f"b9_presence_i8 shape {b9_p.shape} != b9_features shape {b9_raw.shape}"
                    )
                b9_abs = b9_p < 0
                if bool(np.any(b9_abs)) and bool(np.any(b9_raw[b9_abs] != 0.0)):
                    raise ValueError("ERA_ABSENT_NONZERO_VIOLATION in b9_features")
                b9_pres_out = _freeze_copy(b9_p, dtype=np.int8)
            else:
                b9_pres_out = np.ones(b9_raw.shape, dtype=np.int8)
                b9_pres_out.setflags(write=False)
            with np.errstate(over="ignore"):
                b9_fp32 = _freeze_copy(b9_raw, dtype=np.float32)
            if not bool(np.all(np.isfinite(b9_fp32))):
                raise ValueError("b9_features overflows IEEE FP32")

        tgt_fp32: np.ndarray | None = None
        if targets is not None:
            t_raw = _validate_module_dtype_and_array(targets, "targets")
            if t_raw.ndim not in (1, 2) or t_raw.shape[0] != n_rows:
                raise ValueError(f"targets must be [N] or [N, H] for N={n_rows}, got {t_raw.shape}")
            if not bool(np.all(np.isfinite(t_raw))):
                raise ValueError("targets contains non-finite values")
            with np.errstate(over="ignore"):
                tgt_fp32 = _freeze_copy(t_raw, dtype=np.float32)
            if not bool(np.all(np.isfinite(tgt_fp32))):
                raise ValueError("targets overflows IEEE FP32")

        # Validate schema compatibility against existing slabs BEFORE mutating store state!
        cur_has_b9 = b9_fp32 is not None
        cur_b9_dim = 0 if b9_fp32 is None else int(b9_fp32.shape[1])
        cur_has_tgt = tgt_fp32 is not None
        cur_tgt_tail = None if tgt_fp32 is None else tuple(int(d) for d in tgt_fp32.shape[1:])
        if self._feature_dim is not None:
            if (
                n_feat != self._feature_dim
                or int(ctx_fp32.shape[1]) != self._context_dim
                or int(law_fp32.shape[1]) != self._law_dim
                or cur_has_b9 != self._has_b9
                or cur_b9_dim != self._b9_dim
                or cur_has_tgt != self._has_targets
                or cur_tgt_tail != self._target_tail_shape
            ):
                raise ValueError("SLAB_SCHEMA_MISMATCH: appended slab dimensions differ from store")

        # Compute exact slab_bytes and enforce RAM ceiling BEFORE persisting or mutating schema!
        lbl_bytes = 0 if lbl is None else int(lbl.size * np.dtype(np.int64).itemsize)
        slab_bytes = (
            _slab_nbytes(f_fp32, ctx_fp32, law_fp32, b9_fp32, b9_pres_out, tgt_fp32)
            + int(n_rows * (6 * 8 + n_feat * 1 + 1))
            + lbl_bytes
        )
        if self._resident_bytes + slab_bytes > self._max_host_ram_bytes:
            raise MemoryError(
                f"ZERO_COPY_STORE_RAM_CAP_EXCEEDED: adding {slab_bytes} bytes to "
                f"{self._resident_bytes} bytes exceeds max_host_ram_bytes="
                f"{self._max_host_ram_bytes}"
            )

        slab_idx = len(self._slabs)
        f_store = self._persist_slab_array(
            f_fp32, dtype=np.float32, slab_idx=slab_idx, tag="feat", already_owned=True
        )
        del f_fp32
        ctx_store = self._persist_slab_array(
            ctx_fp32, dtype=np.float32, slab_idx=slab_idx, tag="ctx", already_owned=True
        )
        del ctx_fp32
        law_store = self._persist_slab_array(
            law_fp32, dtype=np.float32, slab_idx=slab_idx, tag="law", already_owned=True
        )
        del law_fp32
        b9_store = (
            None
            if b9_fp32 is None
            else self._persist_slab_array(
                b9_fp32, dtype=np.float32, slab_idx=slab_idx, tag="b9", already_owned=True
            )
        )
        del b9_fp32
        b9_p_store = (
            None
            if b9_pres_out is None
            else self._persist_slab_array(
                b9_pres_out, dtype=np.int8, slab_idx=slab_idx, tag="b9p", already_owned=True
            )
        )
        del b9_pres_out
        tgt_store = (
            None
            if tgt_fp32 is None
            else self._persist_slab_array(
                tgt_fp32, dtype=np.float32, slab_idx=slab_idx, tag="tgt", already_owned=True
            )
        )
        del tgt_fp32
        uid_c = self._persist_slab_array(uid, dtype=np.int64, slab_idx=slab_idx, tag="uid")
        mkt_c = self._persist_slab_array(mkt, dtype=np.int64, slab_idx=slab_idx, tag="mkt")
        inst_c = self._persist_slab_array(inst, dtype=np.int64, slab_idx=slab_idx, tag="inst")
        sess_c = self._persist_slab_array(sess, dtype=np.int64, slab_idx=slab_idx, tag="sess")
        dec_c = self._persist_slab_array(dec, dtype=np.int64, slab_idx=slab_idx, tag="dec")
        lbl_c = (
            None
            if lbl is None
            else self._persist_slab_array(lbl, dtype=np.int64, slab_idx=slab_idx, tag="lbl")
        )
        fm8_c = self._persist_slab_array(
            fm8, dtype=np.int64, slab_idx=slab_idx, tag="fm8", already_owned=True
        )
        del fm8
        f_pres_c = self._persist_slab_array(f_pres, dtype=np.int8, slab_idx=slab_idx, tag="fpres")
        act_c = self._persist_slab_array(act, dtype=np.bool_, slab_idx=slab_idx, tag="act")

        exact_slab_bytes = _slab_nbytes(
            f_store,
            ctx_store,
            law_store,
            b9_store,
            b9_p_store,
            tgt_store,
            uid_c,
            mkt_c,
            inst_c,
            sess_c,
            dec_c,
            lbl_c,
            fm8_c,
            f_pres_c,
            act_c,
        )

        # Commit schema & slab atomically only after ALL checks and allocations succeed
        if self._feature_dim is None:
            self._feature_dim = n_feat
            self._context_dim = int(ctx_store.shape[1])
            self._law_dim = int(law_store.shape[1])
            self._has_b9 = cur_has_b9
            self._b9_dim = cur_b9_dim
            self._has_targets = cur_has_tgt
            self._target_tail_shape = cur_tgt_tail

        self._slabs.append(
            _StoredSessionSlab(
                features_fp32=f_store,
                context_fp32=ctx_store,
                law_fp32=law_store,
                b9_features_fp32=b9_store,
                b9_presence_i8=b9_p_store,
                targets_fp32=tgt_store,
                asset_uid=uid_c,
                market_id=mkt_c,
                instrument_type=inst_c,
                session_id=sess_c,
                decision_ts_ns=dec_c,
                label_avail_ts_ns=lbl_c,
                fm8_partition_id=fm8_c,
                feature_presence_i8=f_pres_c,
                active_mask=act_c,
                slab_bytes=exact_slab_bytes,
            )
        )
        self._slab_tensor_cache.append({})
        self._sorted_index_cache.clear()
        self._resident_bytes += exact_slab_bytes
        self._total_rows += n_rows
        return exact_slab_bytes

    def _validate_filter_args(
        self,
        *,
        fm8_code: int | None,
        max_decision_ts_ns: int | None,
        require_matured_labels: bool,
    ) -> tuple[int | None, int | None, bool]:
        if not self._slabs:
            raise RuntimeError("ZeroCopySessionStore is empty")
        fm8_filter: int | None = None
        if fm8_code is not None:
            fm8_filter = _require_strict_int(fm8_code, "fm8_code", min_value=0)
            if fm8_filter not in LEGAL_FM8_PARTITION_IDS:
                raise ValueError(f"Illegal fm8_code={fm8_filter}")
        max_ts: int | None = None
        if max_decision_ts_ns is not None:
            max_ts = _require_strict_int(
                max_decision_ts_ns,
                "max_decision_ts_ns",
                min_value=INT64_MIN + 1,
                max_value=INT64_MAX - 1,
            )
            if self._data_mode == DataMode.MODE_A_PRE2024 and max_ts >= SEAL_CUTOFF_TS_NS:
                raise SealViolationError(
                    f"MODE_A_SEAL_VIOLATION: max_decision_ts_ns={max_ts} >= SEAL_CUTOFF_TS_NS"
                )
        req_mat = _require_strict_bool(require_matured_labels, "require_matured_labels")
        return fm8_filter, max_ts, req_mat

    @staticmethod
    def _build_slab_mask(
        slab: _StoredSessionSlab,
        *,
        fm8_filter: int | None,
        max_ts: int | None,
        req_mat: bool,
    ) -> np.ndarray:
        """Compute strict causal & FM-8 mask for one slab (ZERO pre-1970 ts==0 exemption!)."""
        mask = np.ones(slab.features_fp32.shape[0], dtype=np.bool_)
        if fm8_filter is not None:
            mask &= slab.fm8_partition_id == fm8_filter
        if req_mat and slab.targets_fp32 is not None and slab.label_avail_ts_ns is None:
            raise ValueError(
                "MATURITY_TIMESTAMPS_REQUIRED_FOR_TARGETS: require_matured_labels=True cannot "
                "serve targets without explicit label_avail_ts_ns maturity timestamps!"
            )
        if max_ts is not None:
            mask &= slab.decision_ts_ns <= max_ts
            if req_mat and slab.label_avail_ts_ns is not None:
                # Strictly require label_avail_ts_ns <= max_ts (ts == 0 is 1970-01-01Z, NOT absent!)
                if slab.label_avail_ts_ns.ndim == 1:
                    mask &= slab.label_avail_ts_ns <= max_ts
                else:
                    mask &= np.all(slab.label_avail_ts_ns <= max_ts, axis=1)
        return mask

    def _build_sorted_row_index(
        self,
        *,
        fm8_code: int | None = None,
        max_decision_ts_ns: int | None = None,
        require_matured_labels: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build lightweight sorted `(slab_idx, local_row, decision_ts_ns, session_id)` index.

        Uses only tiny 1D key arrays (zero concatenation/copying of feature matrices!), keeping
        working host RAM strictly bounded by O(chunk) during streaming and hashing.
        """
        fm8_filter, max_ts, req_mat = self._validate_filter_args(
            fm8_code=fm8_code,
            max_decision_ts_ns=max_decision_ts_ns,
            require_matured_labels=require_matured_labels,
        )
        cache_key = (fm8_filter, max_ts, req_mat)
        cached = self._sorted_index_cache.get(cache_key)
        if cached is not None:
            return cached

        slab_id_parts: list[np.ndarray] = []
        row_id_parts: list[np.ndarray] = []
        dec_parts: list[np.ndarray] = []
        sess_parts: list[np.ndarray] = []
        fm8_parts: list[np.ndarray] = []
        uid_parts: list[np.ndarray] = []

        for s_idx, slab in enumerate(self._slabs):
            mask = self._build_slab_mask(
                slab, fm8_filter=fm8_filter, max_ts=max_ts, req_mat=req_mat
            )
            n_slab = int(slab.decision_ts_ns.shape[0])
            if bool(np.all(mask)):
                rows = np.arange(n_slab, dtype=np.int64)
                slab_id_parts.append(np.full(n_slab, s_idx, dtype=np.int32))
                row_id_parts.append(rows)
                dec_parts.append(slab.decision_ts_ns)
                sess_parts.append(slab.session_id)
                fm8_parts.append(slab.fm8_partition_id)
                uid_parts.append(slab.asset_uid)
                continue
            rows_nz = np.nonzero(mask)[0]
            if rows_nz.size == 0:
                continue
            rows_i64 = rows_nz.astype(np.int64, copy=False)
            slab_id_parts.append(np.full(rows_i64.size, s_idx, dtype=np.int32))
            row_id_parts.append(rows_i64)
            dec_parts.append(slab.decision_ts_ns[rows_i64])
            sess_parts.append(slab.session_id[rows_i64])
            fm8_parts.append(slab.fm8_partition_id[rows_i64])
            uid_parts.append(slab.asset_uid[rows_i64])

        if not row_id_parts:
            empty_i32 = np.empty(0, dtype=np.int32)
            empty_i64 = np.empty(0, dtype=np.int64)
            empty_i32.setflags(write=False)
            empty_i64.setflags(write=False)
            res_empty = (empty_i32, empty_i64, empty_i64, empty_i64)
            if len(self._sorted_index_cache) >= 16:
                self._sorted_index_cache.pop(next(iter(self._sorted_index_cache)))
            self._sorted_index_cache[cache_key] = res_empty
            return res_empty

        if len(row_id_parts) == 1:
            slab_ids = slab_id_parts[0]
            local_rows = row_id_parts[0]
            dec_k = dec_parts[0]
            sess_k = sess_parts[0]
            fm8_k = fm8_parts[0]
            uid_k = uid_parts[0]
        else:
            slab_ids = np.concatenate(slab_id_parts, axis=0)
            local_rows = np.concatenate(row_id_parts, axis=0)
            dec_k = np.concatenate(dec_parts, axis=0)
            sess_k = np.concatenate(sess_parts, axis=0)
            fm8_k = np.concatenate(fm8_parts, axis=0)
            uid_k = np.concatenate(uid_parts, axis=0)

        already_sorted = dec_k.size <= 1
        if not already_sorted:
            d_lt = dec_k[:-1] < dec_k[1:]
            d_eq = dec_k[:-1] == dec_k[1:]
            s_lt = sess_k[:-1] < sess_k[1:]
            s_eq = sess_k[:-1] == sess_k[1:]
            f_lt = fm8_k[:-1] < fm8_k[1:]
            f_eq = fm8_k[:-1] == fm8_k[1:]
            u_le = uid_k[:-1] <= uid_k[1:]
            already_sorted = bool(np.all(d_lt | (d_eq & (s_lt | (s_eq & (f_lt | (f_eq & u_le)))))))
        if already_sorted:
            s_out, r_out, d_out, se_out = slab_ids, local_rows, dec_k, sess_k
        else:
            order = np.lexsort((uid_k, fm8_k, sess_k, dec_k))
            s_out, r_out, d_out, se_out = (
                slab_ids[order],
                local_rows[order],
                dec_k[order],
                sess_k[order],
            )
        # C2-P1-1: Freeze cached sorted index arrays read-only so callers can never corrupt cache!
        for _arr in (s_out, r_out, d_out, se_out):
            if _arr.flags.writeable:
                _arr.setflags(write=False)
        res = (s_out, r_out, d_out, se_out)
        if len(self._sorted_index_cache) >= 16:
            self._sorted_index_cache.pop(next(iter(self._sorted_index_cache)))
        self._sorted_index_cache[cache_key] = res
        return res

    @staticmethod
    def _as_contiguous_slab_span(
        slab_ids: np.ndarray, local_rows: np.ndarray
    ) -> tuple[int, int, int] | None:
        m = int(local_rows.size)
        if m == 0:
            return None
        s0 = int(slab_ids[0])
        if s0 != int(slab_ids[-1]) or (m > 2 and not bool(np.all(slab_ids == s0))):
            return None
        r0 = int(local_rows[0])
        if int(local_rows[-1]) - r0 != m - 1:
            return None
        if m > 2 and not bool(np.all(np.diff(local_rows) == 1)):
            return None
        return s0, r0, m

    def _get_slab_tensor(self, slab_idx: int, field_name: str) -> Tensor | None:
        tcache = self._slab_tensor_cache[slab_idx]
        cached = tcache.get(field_name)
        if cached is not None:
            return cached
        arr = getattr(self._slabs[slab_idx], field_name)
        if arr is None:
            return None
        c_arr = arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="The given NumPy array is not writable",
                category=UserWarning,
            )
            t = torch.from_numpy(c_arr)
        tcache[field_name] = t
        return t

    @staticmethod
    def _wrap_numpy_readonly_safe(arr: np.ndarray) -> Tensor:
        c_arr = arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="The given NumPy array is not writable",
                category=UserWarning,
            )
            return torch.from_numpy(c_arr)

    def _gather_field_block(
        self, field_name: str, slab_ids: np.ndarray, local_rows: np.ndarray
    ) -> np.ndarray | None:
        """Gather a chunk/micro-block for ``field_name`` directly from slabs (O(chunk) RAM)."""
        first_arr = getattr(self._slabs[0], field_name)
        if first_arr is None:
            return None
        m = int(local_rows.size)
        if m == 0:
            return np.empty((0, *first_arr.shape[1:]), dtype=first_arr.dtype)
        span = self._as_contiguous_slab_span(slab_ids, local_rows)
        if span is not None:
            s0, r0, m_len = span
            src = getattr(self._slabs[s0], field_name)
            view = src[r0 : r0 + m_len]
            return view if view.flags.c_contiguous else np.ascontiguousarray(view)
        s0 = int(slab_ids[0])
        if bool(np.all(slab_ids == s0)):
            src = getattr(self._slabs[s0], field_name)
            return np.ascontiguousarray(src[local_rows])
        out = np.empty((m, *first_arr.shape[1:]), dtype=first_arr.dtype)
        for s_idx in np.unique(slab_ids).tolist():
            pos = np.nonzero(slab_ids == s_idx)[0]
            src = getattr(self._slabs[int(s_idx)], field_name)
            out[pos] = src[local_rows[pos]]
        return out

    def partition_content_sha256(
        self,
        *,
        fm8_code: int | None = None,
        max_decision_ts_ns: int | None = None,
        require_matured_labels: bool = False,
    ) -> str:
        """Exact streaming content SHA-256 of a filtered partition/prefix slice (O(block) RAM)."""
        slab_ids, local_rows, _, _ = self._build_sorted_row_index(
            fm8_code=fm8_code,
            max_decision_ts_ns=max_decision_ts_ns,
            require_matured_labels=require_matured_labels,
        )
        field_keys = (
            "active_mask",
            "asset_uid",
            "b9_features_fp32",
            "b9_presence_i8",
            "context_fp32",
            "decision_ts_ns",
            "feature_presence_i8",
            "features_fp32",
            "fm8_partition_id",
            "instrument_type",
            "law_fp32",
            "market_id",
            "session_id",
            "targets_fp32",
        )
        n_total = int(local_rows.size)
        h = hashlib.sha256()
        h.update(self._dataset_id.value.encode("utf-8"))
        block_rows = 2048
        for k in field_keys:
            h.update(f"|{k}:".encode())
            if n_total == 0:
                h.update(b"NONE")
                continue
            sample_arr = getattr(self._slabs[0], k)
            if sample_arr is None:
                h.update(b"NONE")
                continue
            full_shape = (n_total, *sample_arr.shape[1:])
            h.update(f"{full_shape}:{sample_arr.dtype}:".encode())
            for pos0 in range(0, n_total, block_rows):
                pos1 = min(pos0 + block_rows, n_total)
                blk = self._gather_field_block(k, slab_ids[pos0:pos1], local_rows[pos0:pos1])
                if blk is None:
                    raise RuntimeError(f"ZeroCopySessionStore missing required field block {k!r}")
                h.update(np.ascontiguousarray(blk).tobytes())
        return h.hexdigest()

    @staticmethod
    def _should_pin_host_memory(
        pin_requested: bool,
        *,
        cuda_available: bool | None = None,
        device_capability: tuple[int, int] | None = None,
    ) -> bool:
        """Return True iff host page-locking is safe and beneficial (`C4-SYS-P1-5`).

        NEVER pins unified LPDDR5X host RAM on DGX Spark GB10 (`sm_121`, cc `(12, 1)`),
        while permitting pinned async H2D staging on discrete GPUs (e.g. `sm_120` GDDR7).
        """
        if not pin_requested:
            return False
        has_cuda = torch.cuda.is_available() if cuda_available is None else bool(cuda_available)
        if not has_cuda:
            return False
        cap = (
            tuple(int(x) for x in torch.cuda.get_device_capability())
            if device_capability is None
            else (int(device_capability[0]), int(device_capability[1]))
        )
        # sm_121 (GB10) uses unified LPDDR5X shared with OS/mmap slabs: never pin by default!
        return cap != (12, 1)

    @staticmethod
    def _materialize_chunk_tensor(
        slot_view: Tensor,
        *,
        copy_out: bool,
        preserve_pinned: bool,
    ) -> Tensor:
        """Clone a staging slice while PRESERVING `pin_memory` when `preserve_pinned=True`.

        PyTorch's `.clone()` silently strips `pin_memory` (`is_pinned() -> False`), degrading
        discrete-GPU async H2D transfers into synchronous pageable copies (`C4-SYS-P1-5`).
        """
        if not copy_out:
            return slot_view
        if preserve_pinned and slot_view.is_pinned():
            out = torch.empty(slot_view.shape, dtype=slot_view.dtype, pin_memory=True)
            out.copy_(slot_view)
            return out
        return slot_view.clone()

    def iter_double_buffered_chunks(
        self,
        *,
        chunk_sessions: int = 32,
        fm8_code: int | None = None,
        max_decision_ts_ns: int | None = None,
        require_matured_labels: bool = False,
        pin_memory: bool = True,
        copy_out: bool = True,
        consumer_stream: torch.cuda.Stream | None = None,
    ) -> Iterator[SessionChunkBatch]:
        """Yield pure-``FP32`` chunks via a strict 2-slot double-buffered ring (O(chunk) RAM).

        Groups chronologically by ``(decision_ts_ns, session_id)`` run-length boundaries in
        ``O(N)`` time so cross-market slabs sharing ``session_id=0`` across different eras
        (e.g., 1926 US vs 2020 Crypto) are NEVER mixed into the same chunk! Pass
        ``consumer_stream`` when staging ``copy_out=False`` views onto a non-default async
        CUDA H2D stream so slot-reuse events fence the actual DMA stream.
        """
        assert_pure_ieee_fp32_policy(self._precision_policy, check_torch_runtime=True)
        c_sess = _require_strict_int(chunk_sessions, "chunk_sessions", min_value=1)
        pin_b = _require_strict_bool(pin_memory, "pin_memory")
        copy_b = _require_strict_bool(copy_out, "copy_out")
        if consumer_stream is not None and not isinstance(consumer_stream, torch.cuda.Stream):
            raise TypeError(
                "consumer_stream must be a torch.cuda.Stream or None, "
                f"got {type(consumer_stream).__name__}"
            )

        slab_ids, local_rows, dec_s, sess_s = self._build_sorted_row_index(
            fm8_code=fm8_code,
            max_decision_ts_ns=max_decision_ts_ns,
            require_matured_labels=require_matured_labels,
        )
        n_sel = int(local_rows.size)
        if n_sel == 0:
            return

        # O(N) chronological group boundaries on sorted (decision_ts_ns, session_id)
        is_new_group = np.empty(n_sel, dtype=np.bool_)
        is_new_group[0] = True
        if n_sel > 1:
            is_new_group[1:] = (dec_s[1:] != dec_s[:-1]) | (sess_s[1:] != sess_s[:-1])
        group_starts = np.nonzero(is_new_group)[0]
        n_groups = int(group_starts.size)

        chunk_bounds: list[tuple[int, int]] = []
        for g0 in range(0, n_groups, c_sess):
            row_start = int(group_starts[g0])
            row_end = int(group_starts[g0 + c_sess]) if (g0 + c_sess) < n_groups else n_sel
            if row_end > row_start:
                chunk_bounds.append((row_start, row_end))
        if not chunk_bounds:
            return

        max_rows = max(hi - lo for lo, hi in chunk_bounds)
        if self._feature_dim is None or self._context_dim is None or self._law_dim is None:
            raise RuntimeError(
                "ZeroCopySessionStore metadata incomplete: "
                "feature_dim/context_dim/law_dim must be initialized before chunk iteration"
            )
        n_feat = self._feature_dim
        ctx_dim = self._context_dim
        law_dim = self._law_dim
        has_b9 = bool(self._has_b9)
        b9_dim = 0 if self._b9_dim is None else self._b9_dim

        can_pin = self._should_pin_host_memory(pin_b)
        slot_events: list[Any] = [None, None]
        chunk_spans = [
            self._as_contiguous_slab_span(slab_ids[lo:hi], local_rows[lo:hi])
            for lo, hi in chunk_bounds
        ]
        # C2-P1-1: ALWAYS stage core tensors into the writable 2-slot double-buffered ring and
        # clone identity/timestamp/mask/target slices so callers can NEVER mutate immutable
        # writeable=False MODE_A slabs or SIGSEGV PROT_READ mmap_zero_copy mappings even when
        # copy_out=False and can_pin=False (CPU & unified GB10 sm_121), while keeping the fast
        # cached contiguous-slab slice copy_ path (zero intermediate NumPy gather allocations!).
        ring_feats = [
            torch.empty((max_rows, n_feat), dtype=torch.float32, pin_memory=can_pin)
            for _ in range(2)
        ]
        ring_ctx = [
            torch.empty((max_rows, ctx_dim), dtype=torch.float32, pin_memory=can_pin)
            for _ in range(2)
        ]
        ring_law = [
            torch.empty((max_rows, law_dim), dtype=torch.float32, pin_memory=can_pin)
            for _ in range(2)
        ]
        ring_b9 = (
            [
                torch.empty((max_rows, b9_dim), dtype=torch.float32, pin_memory=can_pin)
                for _ in range(2)
            ]
            if has_b9 and b9_dim > 0
            else None
        )
        ring_bytes = sum(
            t.numel() * t.element_size() for t in (*ring_feats, *ring_ctx, *ring_law)
        ) + (0 if ring_b9 is None else sum(t.numel() * t.element_size() for t in ring_b9))

        cuda_avail = torch.cuda.is_available()
        for c_idx, (lo, hi) in enumerate(chunk_bounds):
            slot = c_idx % 2
            m = hi - lo
            # When yielding zero-copy slot views (`copy_out=False`) on CUDA, fence reuse against
            # the previous yield's stream event so async H2D/unified reads never race overwrites.
            if (not copy_b) and slot_events[slot] is not None:
                slot_events[slot].synchronize()
                slot_events[slot] = None

            span = chunk_spans[c_idx]
            if span is not None:
                s0, r0, m_len = span
                r1 = r0 + m_len
                f_slab = self._get_slab_tensor(s0, "features_fp32")
                c_slab = self._get_slab_tensor(s0, "context_fp32")
                l_slab = self._get_slab_tensor(s0, "law_fp32")
                uid_slab = self._get_slab_tensor(s0, "asset_uid")
                mkt_slab = self._get_slab_tensor(s0, "market_id")
                inst_slab = self._get_slab_tensor(s0, "instrument_type")
                sess_slab = self._get_slab_tensor(s0, "session_id")
                dec_slab = self._get_slab_tensor(s0, "decision_ts_ns")
                fm8_slab = self._get_slab_tensor(s0, "fm8_partition_id")
                fpres_slab = self._get_slab_tensor(s0, "feature_presence_i8")
                act_slab = self._get_slab_tensor(s0, "active_mask")
                if (
                    f_slab is None
                    or c_slab is None
                    or l_slab is None
                    or uid_slab is None
                    or mkt_slab is None
                    or inst_slab is None
                    or sess_slab is None
                    or dec_slab is None
                    or fm8_slab is None
                    or fpres_slab is None
                    or act_slab is None
                ):
                    raise RuntimeError(
                        "ZeroCopySessionStore missing required core/identity slab tensor"
                    )
                ring_feats[slot][:m].copy_(f_slab[r0:r1])
                ring_ctx[slot][:m].copy_(c_slab[r0:r1])
                ring_law[slot][:m].copy_(l_slab[r0:r1])
                f_out = self._materialize_chunk_tensor(
                    ring_feats[slot][:m], copy_out=copy_b, preserve_pinned=can_pin
                )
                c_out = self._materialize_chunk_tensor(
                    ring_ctx[slot][:m], copy_out=copy_b, preserve_pinned=can_pin
                )
                l_out = self._materialize_chunk_tensor(
                    ring_law[slot][:m], copy_out=copy_b, preserve_pinned=can_pin
                )
                if ring_b9 is not None:
                    b9_slab = self._get_slab_tensor(s0, "b9_features_fp32")
                    b9p_slab = self._get_slab_tensor(s0, "b9_presence_i8")
                    if b9_slab is None or b9p_slab is None:
                        raise RuntimeError(
                            "ZeroCopySessionStore missing required b9 field block "
                            "(b9_features_fp32/b9_presence_i8)"
                        )
                    ring_b9[slot][:m].copy_(b9_slab[r0:r1])
                    b9_out: Tensor | None = self._materialize_chunk_tensor(
                        ring_b9[slot][:m], copy_out=copy_b, preserve_pinned=can_pin
                    )
                    b9_p_out: Tensor | None = b9p_slab[r0:r1].clone()
                else:
                    b9_out = None
                    b9_p_out = None
                tgt_slab = self._get_slab_tensor(s0, "targets_fp32")
                tgt_out: Tensor | None = None if tgt_slab is None else tgt_slab[r0:r1].clone()
                uid_t = uid_slab[r0:r1].clone()
                mkt_t = mkt_slab[r0:r1].clone()
                inst_t = inst_slab[r0:r1].clone()
                sess_t = sess_slab[r0:r1].clone()
                dec_t = dec_slab[r0:r1].clone()
                fm8_t = fm8_slab[r0:r1].clone()
                f_pres_t = fpres_slab[r0:r1].clone()
                act_t = act_slab[r0:r1].clone()
            else:
                s_blk = slab_ids[lo:hi]
                r_blk = local_rows[lo:hi]

                f_blk = self._gather_field_block("features_fp32", s_blk, r_blk)
                c_blk = self._gather_field_block("context_fp32", s_blk, r_blk)
                l_blk = self._gather_field_block("law_fp32", s_blk, r_blk)
                if f_blk is None or c_blk is None or l_blk is None:
                    raise RuntimeError(
                        "ZeroCopySessionStore missing required core field block "
                        "(features_fp32/context_fp32/law_fp32)"
                    )
                ring_feats[slot][:m].copy_(self._wrap_numpy_readonly_safe(f_blk))
                ring_ctx[slot][:m].copy_(self._wrap_numpy_readonly_safe(c_blk))
                ring_law[slot][:m].copy_(self._wrap_numpy_readonly_safe(l_blk))

                f_out = self._materialize_chunk_tensor(
                    ring_feats[slot][:m], copy_out=copy_b, preserve_pinned=can_pin
                )
                c_out = self._materialize_chunk_tensor(
                    ring_ctx[slot][:m], copy_out=copy_b, preserve_pinned=can_pin
                )
                l_out = self._materialize_chunk_tensor(
                    ring_law[slot][:m], copy_out=copy_b, preserve_pinned=can_pin
                )

                b9_out = None
                b9_p_out = None
                if ring_b9 is not None:
                    b9_blk = self._gather_field_block("b9_features_fp32", s_blk, r_blk)
                    b9p_blk = self._gather_field_block("b9_presence_i8", s_blk, r_blk)
                    if b9_blk is None or b9p_blk is None:
                        raise RuntimeError(
                            "ZeroCopySessionStore missing required b9 field block "
                            "(b9_features_fp32/b9_presence_i8)"
                        )
                    ring_b9[slot][:m].copy_(self._wrap_numpy_readonly_safe(b9_blk))
                    b9_out = self._materialize_chunk_tensor(
                        ring_b9[slot][:m], copy_out=copy_b, preserve_pinned=can_pin
                    )
                    b9_p_out = self._wrap_numpy_readonly_safe(b9p_blk).clone()

                tgt_blk = self._gather_field_block("targets_fp32", s_blk, r_blk)
                tgt_out = (
                    None if tgt_blk is None else self._wrap_numpy_readonly_safe(tgt_blk).clone()
                )
                uid_blk = self._gather_field_block("asset_uid", s_blk, r_blk)
                mkt_blk = self._gather_field_block("market_id", s_blk, r_blk)
                inst_blk = self._gather_field_block("instrument_type", s_blk, r_blk)
                fm8_blk = self._gather_field_block("fm8_partition_id", s_blk, r_blk)
                fpres_blk = self._gather_field_block("feature_presence_i8", s_blk, r_blk)
                act_blk = self._gather_field_block("active_mask", s_blk, r_blk)
                if (
                    uid_blk is None
                    or mkt_blk is None
                    or inst_blk is None
                    or fm8_blk is None
                    or fpres_blk is None
                    or act_blk is None
                ):
                    raise RuntimeError(
                        "ZeroCopySessionStore missing required identity/mask field block"
                    )

                uid_t = self._wrap_numpy_readonly_safe(uid_blk).clone()
                mkt_t = self._wrap_numpy_readonly_safe(mkt_blk).clone()
                inst_t = self._wrap_numpy_readonly_safe(inst_blk).clone()
                sess_t = self._wrap_numpy_readonly_safe(sess_s[lo:hi]).clone()
                dec_t = self._wrap_numpy_readonly_safe(dec_s[lo:hi]).clone()
                fm8_t = self._wrap_numpy_readonly_safe(fm8_blk).clone()
                f_pres_t = self._wrap_numpy_readonly_safe(fpres_blk).clone()
                act_t = self._wrap_numpy_readonly_safe(act_blk).clone()

            tensors_for_size: tuple[Tensor | None, ...] = (
                f_out,
                c_out,
                l_out,
                b9_out,
                b9_p_out,
                tgt_out,
                uid_t,
                mkt_t,
                inst_t,
                sess_t,
                dec_t,
                fm8_t,
                f_pres_t,
                act_t,
            )
            chunk_bytes = int(
                sum(t.numel() * t.element_size() for t in tensors_for_size if t is not None)
            )
            core_staged = (f_out, c_out, l_out) + ((b9_out,) if b9_out is not None else ())
            pinned_actual = bool(can_pin and all(t.is_pinned() for t in core_staged))
            yield SessionChunkBatch(
                chunk_index=c_idx,
                staging_slot_id=slot,
                dataset_id=self._dataset_id,
                data_mode=self._data_mode,
                features_fp32=f_out,
                context_fp32=c_out,
                law_fp32=l_out,
                b9_features_fp32=b9_out,
                b9_presence_i8=b9_p_out,
                targets_fp32=tgt_out,
                asset_uid=uid_t,
                market_id=mkt_t,
                instrument_type=inst_t,
                session_id=sess_t,
                decision_ts_ns=dec_t,
                fm8_partition_id=fm8_t,
                feature_presence_i8=f_pres_t,
                active_mask=act_t,
                chunk_bytes=chunk_bytes,
                double_buffer_ring_bytes=int(ring_bytes),
                pinned_actual=pinned_actual,
            )
            # CX-W2-02: ALWAYS record slot event on CUDA when copy_out=False — including unified
            # memory GB10 (sm_121, can_pin=False) with default consumer_stream=None!
            if (not copy_b) and cuda_avail:
                ev = torch.cuda.Event()
                target_stream = (
                    consumer_stream if consumer_stream is not None else torch.cuda.current_stream()
                )
                ev.record(target_stream)
                slot_events[slot] = ev

    def estimate_slot_memory_budget(
        self,
        *,
        family_id: str,
        width: int,
        depth: int,
        param_count: int,
        chunk_sessions: int = 32,
        max_assets_per_session: int = 5300,
        feature_dim: int | None = None,
        gradient_checkpointing: bool = True,
        hardware_target: str = "rtx_pro_6000_sm120",
    ) -> SlotMemoryBudget:
        """Exact pure-FP32 per-slot & dual-slot VRAM accounting (zero magic dampening factors!)."""
        fid = assert_canonical_family_or_b1_control(family_id, allow_b1=False)
        w_i = _require_strict_int(width, "width", min_value=32)
        d_i = _require_strict_int(depth, "depth", min_value=1)
        p_i = _require_strict_int(param_count, "param_count", min_value=0)
        c_sess = _require_strict_int(chunk_sessions, "chunk_sessions", min_value=1)
        n_assets = _require_strict_int(
            max_assets_per_session, "max_assets_per_session", min_value=1
        )
        f_dim = (
            _require_strict_int(feature_dim, "feature_dim", min_value=1)
            if feature_dim is not None
            else max(self.feature_dim + self.b9_feature_dim, 256)
        )
        grad_ckpt_b = _require_strict_bool(gradient_checkpointing, "gradient_checkpointing")
        hw_target_clean = _require_nonempty_str(hardware_target, "hardware_target")
        # Allowlist hardware_target via frozen B7 get_hardware_profile (rejects unknown GPUs!)
        hw_prof = get_hardware_profile(hw_target_clean)

        # Pure IEEE FP32: 4B weight + 4B grad + 8B AdamW (m,v) + 4B L2-SP anchor + 4B EMA = 24 B/p
        weights_opt_gib = (float(p_i) * 24.0) / _BYTES_PER_GIB
        # Double-buffered H2D slab ring: 2 slots * (chunk_sessions * max_assets * (F + 30) * 4B)
        slab_bytes_single = float(c_sess * n_assets * (f_dim + 30) * 4)
        ring_gib = (2.0 * slab_bytes_single) / _BYTES_PER_GIB
        # Honest pure-FP32 activation tensor bytes (ZERO artificial dampening factors!):
        # Each layer stores ~4.5 FP32 activation tensors [chunk_sessions, max_assets, width]
        # (residual, norm/QKV, attn/recurrence output, MLP gate/up), scaled by Wave-7I measured
        # selective gradient checkpointing factor 0.547 when gradient_checkpointing=True,
        # PLUS exact 12H x 20 FP64 quantile/loss scratch!
        saved_tensors_per_layer = 4.5
        ckpt_mult = 0.547 if grad_ckpt_b else 1.0
        act_bytes = (
            float(c_sess)
            * float(n_assets)
            * float(w_i)
            * float(d_i)
            * 4.0
            * saved_tensors_per_layer
            * ckpt_mult
            + float(c_sess) * float(n_assets) * 12.0 * 20.0 * 8.0
        )
        act_gib = act_bytes / _BYTES_PER_GIB
        ctx_gib = 1.5

        slot_peak = round(weights_opt_gib + act_gib + ring_gib + ctx_gib, 4)
        dual_peak = round(2.0 * slot_peak, 4)
        if hw_prof.arch == "sm_120":
            max_slot_cap = RTX_PRO_6000_MAX_VRAM_PER_SLOT_GIB
            total_cap = RTX_PRO_6000_TOTAL_USABLE_VRAM_GIB
        else:
            total_cap = float(hw_prof.usable_vram_gb)
            max_slot_cap = float(hw_prof.usable_vram_gb) / float(max(hw_prof.max_workers, 1))
        return SlotMemoryBudget(
            hardware_target=hw_prof.profile_id,
            family_id=fid,
            width=w_i,
            depth=d_i,
            param_count=p_i,
            chunk_sessions=c_sess,
            max_assets_per_session=n_assets,
            feature_dim=f_dim,
            weights_grads_opt_ema_gib=round(weights_opt_gib, 4),
            activations_and_loss_gib=round(act_gib, 4),
            h2d_double_buffer_ring_gib=round(ring_gib, 4),
            cuda_context_and_allocator_gib=ctx_gib,
            slot_peak_vram_gib=slot_peak,
            dual_slot_total_vram_gib=dual_peak,
            host_resident_gib=round(self.resident_gib, 6),
            max_slot_vram_cap_gib=max_slot_cap,
            target_slot_vram_gib=RTX_PRO_6000_TARGET_SLOT_VRAM_GIB,
            total_usable_vram_cap_gib=total_cap,
            within_target_32gib=bool(slot_peak <= RTX_PRO_6000_TARGET_SLOT_VRAM_GIB),
            within_hard_cap_42gib=bool(slot_peak <= max_slot_cap),
            within_dual_84gib=bool(dual_peak <= total_cap),
        )


class DualDatasetZeroCopyContainer:
    """Strictly isolated container holding separate DS1 (`1926`) & DS2 (`2000`) zero-copy stores."""

    def __init__(
        self,
        *,
        ds1_store: ZeroCopySessionStore,
        ds2_store: ZeroCopySessionStore,
    ) -> None:
        if type(ds1_store) is not ZeroCopySessionStore:
            raise TypeError(
                f"ds1_store must be exact ZeroCopySessionStore, got {type(ds1_store).__name__}"
            )
        if type(ds2_store) is not ZeroCopySessionStore:
            raise TypeError(
                f"ds2_store must be exact ZeroCopySessionStore, got {type(ds2_store).__name__}"
            )
        if ds1_store.dataset_id != UnifiedDatasetId.DATASET_1926_UNIFIED:
            raise ValueError(
                f"ds1_store must bind DATASET_1926_UNIFIED, got {ds1_store.dataset_id.value!r}"
            )
        if ds2_store.dataset_id != UnifiedDatasetId.DATASET_2000_UNIFIED:
            raise ValueError(
                f"ds2_store must bind DATASET_2000_UNIFIED, got {ds2_store.dataset_id.value!r}"
            )
        if ds1_store.data_mode != ds2_store.data_mode:
            raise SealViolationError(
                f"Dual-dataset mode mismatch: DS1={ds1_store.data_mode.name}, "
                f"DS2={ds2_store.data_mode.name}"
            )
        self._ds1_store = ds1_store
        self._ds2_store = ds2_store

    @property
    def ds1_store(self) -> ZeroCopySessionStore:
        """Read-only accessor for the isolated `DATASET_1926_UNIFIED` session store."""
        return self._ds1_store

    @property
    def ds2_store(self) -> ZeroCopySessionStore:
        """Read-only accessor for the isolated `DATASET_2000_UNIFIED` session store."""
        return self._ds2_store

    @property
    def combined_resident_bytes(self) -> int:
        return self._ds1_store.resident_bytes + self._ds2_store.resident_bytes

    @property
    def combined_resident_gib(self) -> float:
        return float(self.combined_resident_bytes) / _BYTES_PER_GIB


# ---------------------------------------------------------------------------
# 4. Exact CSCV PBO & 9 Robustness Protocols Evaluator (FP64)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CSCVPBOResult:
    """Exact Bailey et al. (JCF 2017) Combinatorically Symmetric Cross-Validation PBO."""

    pbo: float
    n_splits: int
    n_blocks: int
    embargo_sessions: int
    n_models: int
    n_sessions: int
    median_logit: float
    n_overfit_splits: int


def _safe_dyadic_mean_std_1d_fp64(col: np.ndarray, *, ddof: int = 1) -> tuple[float, float, int]:
    """Return ``(mean_unscaled_f64, std_unscaled_f64, exp)`` safely via dyadic shift.

    Computes exact Shewchuk ``math.fsum`` mean and anchor-shifted rescaled std without
    overflowing at ``1e308``, underflowing at ``1e-310``, or losing digits on ``1e15 + [-1,0,1]``.
    """
    n_obs = int(col.size)
    if n_obs == 0:
        return 0.0, 0.0, 0
    mx = float(np.max(np.abs(col)))
    if not math.isfinite(mx) or mx == 0.0:
        return 0.0, 0.0, 0
    _, exp_x = math.frexp(mx)
    x_sc = np.ldexp(col, -exp_x)
    mu_sc = math.fsum(x_sc.tolist()) / float(n_obs)
    if n_obs <= ddof:
        return math.ldexp(mu_sc, exp_x), 0.0, exp_x
    anchor = float(x_sc[0])
    d0 = x_sc - anchor
    d0_mu = math.fsum(d0.tolist()) / float(n_obs)
    dev = d0 - d0_mu
    mx_d = float(np.max(np.abs(dev)))
    if not math.isfinite(mx_d) or mx_d == 0.0:
        return math.ldexp(mu_sc, exp_x), 0.0, exp_x
    _, exp_d = math.frexp(mx_d)
    dev_s = np.ldexp(dev, -exp_d)
    ss = math.fsum((dev_s * dev_s).tolist())
    sd_s = math.sqrt(ss / float(n_obs - ddof))
    return math.ldexp(mu_sc, exp_x), math.ldexp(sd_s, exp_x + exp_d), exp_x


def _sharpe_1d_fp64(col: np.ndarray) -> float:
    """Exact dyadic-prescaled, anchor-shifted, compensated-sum per-period Sharpe (CX-W2-09)."""
    n_obs = int(col.size)
    if n_obs < 2:
        return 0.0
    mx = float(np.max(np.abs(col)))
    if not math.isfinite(mx) or mx == 0.0:
        return 0.0
    _, exp_x = math.frexp(mx)
    x_sc = np.ldexp(col, -exp_x)
    mu_sc = math.fsum(x_sc.tolist()) / float(n_obs)
    anchor = float(x_sc[0])
    d0 = x_sc - anchor
    d0_mu = math.fsum(d0.tolist()) / float(n_obs)
    dev = d0 - d0_mu
    mx_d = float(np.max(np.abs(dev)))
    if not math.isfinite(mx_d) or mx_d == 0.0:
        return 0.0
    _, exp_d = math.frexp(mx_d)
    dev_s = np.ldexp(dev, -exp_d)
    ss = math.fsum((dev_s * dev_s).tolist())
    if ss <= 0.0 or not math.isfinite(ss):
        return 0.0
    sd_s = math.sqrt(ss / float(n_obs - 1))
    if sd_s == 0.0:
        return 0.0
    try:
        sr = math.ldexp(mu_sc / sd_s, -exp_d)
    except OverflowError:
        return math.copysign(float("inf"), mu_sc)
    return float(sr) if math.isfinite(sr) else 0.0


def _scale_safe_corrcoef_fp64(mat: np.ndarray) -> np.ndarray:
    """Scale/shift-safe FP64 correlation matrix across ``[1e-300, 1e300]`` (fixes P1-8)."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim == 1:
        return np.ones((1, 1), dtype=np.float64)
    n_obs, n_cols = int(arr.shape[0]), int(arr.shape[1])
    if n_cols == 0:
        return np.empty((0, 0), dtype=np.float64)
    if n_obs < 2:
        return np.eye(n_cols, dtype=np.float64)
    z = np.zeros((n_obs, n_cols), dtype=np.float64)
    for j in range(n_cols):
        col = arr[:, j]
        if not bool(np.all(np.isfinite(col))):
            continue
        mx = float(np.max(np.abs(col)))
        if mx == 0.0:
            continue
        _, exp_x = math.frexp(mx)
        x_sc = np.ldexp(col, -exp_x)
        d0 = x_sc - float(x_sc[0])
        dev = d0 - math.fsum(d0.tolist()) / float(n_obs)
        mx_d = float(np.max(np.abs(dev)))
        if mx_d == 0.0:
            continue
        _, exp_d = math.frexp(mx_d)
        dev_s = np.ldexp(dev, -exp_d)
        nrm = math.sqrt(math.fsum((dev_s * dev_s).tolist()))
        if nrm > 0.0 and math.isfinite(nrm):
            z[:, j] = dev_s / nrm
    corr = np.clip(z.T @ z, -1.0, 1.0)
    corr = np.where(np.isfinite(corr), corr, 0.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def _sharpe_col_fp64(mat: np.ndarray) -> np.ndarray:
    """Per-period Sharpe ratio per column with dyadic shift & compensated-sum accuracy."""
    arr = np.asarray(mat, dtype=np.float64)
    n_obs = int(arr.shape[0])
    n_cols = int(arr.shape[1])
    if n_obs < 2:
        return np.zeros(n_cols, dtype=np.float64)
    out = np.empty(n_cols, dtype=np.float64)
    for j in range(n_cols):
        out[j] = _sharpe_1d_fp64(arr[:, j])
    return out


def compute_cscv_pbo_fp64(
    returns_matrix: np.ndarray,
    *,
    n_blocks: int = 10,
    embargo_sessions: int = 5,
    min_block_sessions: int = 10,
) -> CSCVPBOResult:
    """Compute exact embargoed CSCV Probability of Backtest Overfitting (PBO).

    Partitions ``returns_matrix`` (shape ``[T, M]``) into ``S = n_blocks`` chronological
    sub-matrices (default ``S = 10`` => ``C(10, 5) = 252`` splits). At every IS/OOS block
    transition boundary, ``embargo_sessions`` (>= 5) edge sessions are purged from the OOS
    evaluation side to prevent serial/overlap leakage across adjacent chronological blocks.
    """
    arr = _validate_module_dtype_and_array(returns_matrix, "returns_matrix", ndim=2)
    mat = np.asarray(arr, dtype=np.float64)
    if not bool(np.all(np.isfinite(mat))):
        raise ValueError("returns_matrix contains non-finite values")
    n_obs, n_models = int(mat.shape[0]), int(mat.shape[1])
    if n_models < 2:
        raise ValueError(f"CSCV PBO requires >= 2 models, got {n_models}")
    s_blocks = _require_strict_int(n_blocks, "n_blocks", min_value=4)
    if s_blocks % 2 != 0:
        raise ValueError(f"n_blocks must be even for symmetric IS/OOS splits, got {s_blocks}")
    emb = _require_strict_int(embargo_sessions, "embargo_sessions", min_value=5)
    min_b = _require_strict_int(min_block_sessions, "min_block_sessions", min_value=2)
    # Interior OOS blocks flanked by IS blocks on BOTH sides trim (trim_left + trim_right) = 2*emb!
    min_required_t = s_blocks * (min_b + 2 * emb)
    if n_obs < min_required_t:
        raise ValueError(
            f"CSCV_INSUFFICIENT_SESSIONS: T={n_obs} < required {min_required_t} "
            f"for n_blocks={s_blocks}, two-sided embargo=2*{emb}, min_block_sessions={min_b}"
        )

    # Split [0..T-1] into S equal chronological blocks
    block_indices = np.array_split(np.arange(n_obs, dtype=np.int64), s_blocks)
    half = s_blocks // 2
    all_blocks = set(range(s_blocks))
    logits: list[float] = []
    n_overfit = 0

    for is_combo in itertools.combinations(range(s_blocks), half):
        is_set = set(is_combo)
        oos_combo = tuple(sorted(all_blocks - is_set))

        is_idx_parts = [block_indices[b] for b in is_combo]
        oos_idx_parts: list[np.ndarray] = []
        for b in oos_combo:
            b_idx = block_indices[b]
            trim_left = emb if (b - 1) in is_set else 0
            trim_right = emb if (b + 1) in is_set else 0
            hi = int(b_idx.size) - trim_right
            if hi - trim_left < min_b:
                raise ValueError(
                    f"CSCV_OOS_BLOCK_EMBARGO_EXHAUSTION: OOS block {b} retained only "
                    f"{max(0, hi - trim_left)} < min_block_sessions={min_b} rows after embargo"
                )
            oos_idx_parts.append(b_idx[trim_left:hi])

        is_rows = np.concatenate(is_idx_parts)
        oos_rows = np.concatenate(oos_idx_parts)
        sr_is = _sharpe_col_fp64(mat[is_rows])
        sr_oos = _sharpe_col_fp64(mat[oos_rows])

        best_is = int(np.argmax(sr_is))
        # Relative OOS rank in (0, 1) with average-rank tie handling (1..M) / (M + 1)
        ranks_oos = stats.rankdata(sr_oos, method="average")
        omega_c = float(ranks_oos[best_is]) / float(n_models + 1)
        omega_c = min(max(omega_c, 1e-12), 1.0 - 1e-12)
        lam_c = math.log(omega_c / (1.0 - omega_c))
        logits.append(lam_c)
        if lam_c <= 0.0:
            n_overfit += 1

    n_splits = len(logits)
    pbo = float(n_overfit) / float(n_splits)
    med_logit = float(np.median(np.asarray(logits, dtype=np.float64)))
    return CSCVPBOResult(
        pbo=pbo,
        n_splits=n_splits,
        n_blocks=s_blocks,
        embargo_sessions=emb,
        n_models=n_models,
        n_sessions=n_obs,
        median_logit=med_logit,
        n_overfit_splits=n_overfit,
    )


@dataclass(frozen=True, slots=True)
class NineRobustnessReport:
    """Structured result across all 9 canonical MARS-TITAN robustness protocols."""

    protocols_executed: tuple[str, ...]
    all_protocols_clean: bool
    walk_forward_positive_quarters: int
    walk_forward_min_quarter_sharpe_1x: float
    oos_45_metrics_finite_or_explained: bool
    cross_market_fm8_partitions: tuple[int, ...]
    regime_sharpe_1x: Mapping[str, float]
    stress_worst5pct_crash_sharpe_1x: float
    stress_worst5pct_crash_crps: float | None
    stress_top5pct_volshock_sharpe_1x: float
    cost_curve_sharpe: Mapping[str, float]
    breakeven_cost_multiplier: float
    ablation_delta_sharpe_2x_vs_control: float
    seed_sharpe_1x_mean: float
    seed_sharpe_1x_cv: float
    perturbation_gauss5pct_sharpe_retention: float
    perturbation_dropout10pct_sharpe_retention: float


def _metric_float_or_none(records: Mapping[str, MetricEvaluationRecord], key: str) -> float | None:
    rec = records.get(key)
    if rec is None or rec.value is None:
        return None
    val = float(rec.value)
    return val if math.isfinite(val) else None


def evaluate_nine_robustness_protocols(
    *,
    engine: V15Canonical45MetricsEngine,
    pred: np.ndarray,
    y: np.ndarray,
    bounds: Sequence[tuple[int, int]],
    aid: np.ndarray,
    market: MarketId | str,
    day: np.ndarray,
    vol: np.ndarray | None = None,
    adv: np.ndarray | None = None,
    exp: np.ndarray | None = None,
    q: np.ndarray | None = None,
    quantile_levels: Sequence[float] | np.ndarray | None = None,
    fm8_partitions: Sequence[int] = (
        int(MarketId.US_EQ) * FM8_INSTRUMENT_STRIDE + int(InstrumentType.SINGLE_STOCK_US),
    ),
    control_sharpe_2x: float = 0.0,
    seed_sharpes_1x: Sequence[float] | None = None,
    data_mode: DataMode = DataMode.MODE_A_PRE2024,
    perturbation_seed: int = 42,
) -> tuple[dict[str, MetricEvaluationRecord], NineRobustnessReport]:
    """Execute B7 45 canonical metrics + ALL 9 robustness protocols deterministically in FP64."""
    assert_pure_ieee_fp32_policy(STRICT_FP32_PRECISION_POLICY, check_torch_runtime=True)
    _assert_mode_a_epoch_days(day, data_mode=data_mode, name="day")
    mkt = coerce_market_id(market)
    ppy = 365.0 if mkt == MarketId.CRYPTO_24X7 else 252.0

    # Protocol 2: Full OOS 45 canonical metrics via certified B7 engine
    metrics_45 = engine.evaluate_panel(
        pred=pred,
        y=y,
        bounds=bounds,
        aid=aid,
        market=mkt,
        vol=vol,
        adv=adv,
        exp=exp,
        q=q,
        quantile_levels=quantile_levels,
        day=day,
        data_mode=data_mode,
    )
    all_45_ok = len(metrics_45) == len(CANONICAL_45_METRIC_NAMES) and all(
        (m.value is not None and math.isfinite(float(m.value))) or (m.na_reason is not None)
        for m in metrics_45.values()
    )

    n_sess = len(bounds)
    if n_sess < 8:
        raise ValueError(f"9 robustness protocols require >= 8 sessions, got {n_sess}")

    # Compute deterministic per-session gross/net portfolio series via B7 engine internals
    # using strictly public-contract inputs (same cost & risk profiles).
    pred_a = np.asarray(pred, dtype=np.float64)
    y_a = np.asarray(y, dtype=np.float64)
    vol_a = np.full_like(y_a, 0.02) if vol is None else np.asarray(vol, dtype=np.float64)
    aid_a = np.asarray(aid, dtype=np.int64)

    # Per-session market return, market vol, and long-short net returns (1x & 2x friction)
    mkt_ret = np.empty(n_sess, dtype=np.float64)
    mkt_vol = np.empty(n_sess, dtype=np.float64)
    gross_ret = np.empty(n_sess, dtype=np.float64)
    cost_1x = np.empty(n_sess, dtype=np.float64)
    prev_w: dict[int, float] = {}
    base_cost_rate = 0.0010 if mkt == MarketId.CN_A else 0.0005

    for s_i, (lo, hi) in enumerate(bounds):
        p_s = pred_a[lo:hi]
        y_s = y_a[lo:hi]
        v_s = np.maximum(vol_a[lo:hi], 1e-4)
        a_s = aid_a[lo:hi]
        mkt_ret[s_i] = float(np.mean(y_s)) if y_s.size > 0 else 0.0
        mkt_vol[s_i] = float(np.mean(v_s)) if v_s.size > 0 else 0.02
        if p_s.size >= 2:
            raw_w = (p_s - float(np.mean(p_s))) / v_s
            l1 = float(np.sum(np.abs(raw_w)))
            w_s = raw_w / l1 if l1 > 1e-12 else np.zeros_like(raw_w)
        else:
            w_s = np.zeros_like(p_s)
        gross_ret[s_i] = float(np.dot(w_s, y_s))
        cur_w = {int(a_s[k]): float(w_s[k]) for k in range(int(a_s.size))}
        all_keys = set(prev_w) | set(cur_w)
        turnover = sum(abs(cur_w.get(k, 0.0) - prev_w.get(k, 0.0)) for k in all_keys)
        cost_1x[s_i] = base_cost_rate * turnover
        prev_w = cur_w

    net_1x = gross_ret - cost_1x
    net_2x = gross_ret - 2.0 * cost_1x

    def _ann_sr(r: np.ndarray) -> float:
        if r.size < 2:
            return 0.0
        sr = _sharpe_1d_fp64(r)
        if not math.isfinite(sr):
            return 0.0
        val = sr * math.sqrt(ppy)
        return float(val) if math.isfinite(val) else 0.0

    # Protocol 1: Walk-Forward Analysis (Q1..Q4)
    q_splits = np.array_split(np.arange(n_sess, dtype=np.int64), 4)
    q_srs = [_ann_sr(net_1x[idx]) for idx in q_splits if idx.size >= 2]
    wf_pos = int(sum(1 for s in q_srs if s > 0.0))
    wf_min_sr = float(min(q_srs)) if q_srs else 0.0

    # Protocol 3: Cross-Market / FM-8 Partition Coverage
    fm8_tuple = tuple(sorted({int(c) for c in fm8_partitions if int(c) >= 0}))

    # Protocol 4: Regime Robustness (Bull / Bear / HighVol / LowVol)
    med_v = float(np.median(mkt_vol))
    regime_sr: dict[str, float] = {}
    for r_name, r_mask in (
        ("Bull", mkt_ret > 0.0),
        ("Bear", mkt_ret <= 0.0),
        ("HighVol", mkt_vol > med_v),
        ("LowVol", mkt_vol <= med_v),
    ):
        idx = np.nonzero(r_mask)[0]
        regime_sr[r_name] = round(_ann_sr(net_1x[idx]), 6) if idx.size >= 2 else 0.0

    # Protocol 5: Stress Testing (Worst-5% Crash Days & Top-5% Vol-Shock Days)
    k_stress = max(4, int(math.ceil(0.05 * n_sess)))
    crash_idx = np.sort(np.argsort(mkt_ret)[:k_stress])
    volshock_idx = np.sort(np.argsort(mkt_vol)[-k_stress:])
    crash_sr = _ann_sr(net_1x[crash_idx])
    volshock_sr = _ann_sr(net_1x[volshock_idx])
    crash_crps: float | None = None
    if q is not None and quantile_levels is not None:
        q_a = np.asarray(q, dtype=np.float64)
        taus = np.asarray(quantile_levels, dtype=np.float64)
        c_rows = np.concatenate([np.arange(bounds[i][0], bounds[i][1]) for i in crash_idx])
        if c_rows.size > 0:
            diff = y_a[c_rows, None] - q_a[c_rows]
            pinball = np.maximum(taus[None, :] * diff, (taus[None, :] - 1.0) * diff)
            crash_crps = float(2.0 * np.mean(pinball))

    # Protocol 6: Cost Sensitivity (0.5x..5.0x) + Breakeven Cost Multiplier
    cost_curve: dict[str, float] = {}
    for mult in (0.5, 1.0, 1.5, 2.0, 3.0, 5.0):
        cost_curve[f"{mult:.1f}x"] = round(_ann_sr(gross_ret - mult * cost_1x), 6)
    mean_gross = float(np.mean(gross_ret))
    mean_c1 = float(np.mean(cost_1x))
    be_mult = (mean_gross / mean_c1) if mean_c1 > 1e-12 else 0.0

    # Protocol 7: Ablation Delta vs Control
    sr_2x_panel = _metric_float_or_none(metrics_45, "sharpe_2x")
    eff_sr_2x = _ann_sr(net_2x) if sr_2x_panel is None else sr_2x_panel
    ablation_delta = eff_sr_2x - float(control_sharpe_2x)

    # Protocol 8: Multi-Seed Stability ({42, 43, 44})
    base_sr_1x = _metric_float_or_none(metrics_45, "sharpe_1x")
    eff_sr_1x = _ann_sr(net_1x) if base_sr_1x is None else base_sr_1x
    if seed_sharpes_1x is not None and len(seed_sharpes_1x) >= 2:
        ss = np.asarray([float(v) for v in seed_sharpes_1x], dtype=np.float64)
        seed_mean, seed_std, _ = _safe_dyadic_mean_std_1d_fp64(ss, ddof=1)
        seed_cv = float(seed_std / max(abs(seed_mean), 1e-6))
    else:
        seed_mean = eff_sr_1x
        seed_cv = 0.0

    # Protocol 9: Data Perturbation (O(T) Chan/Welford expanding SD + 5% Gauss noise & 10% drop)
    rng = np.random.default_rng(int(perturbation_seed))
    p_noisy = pred_a.copy()
    run_cnt = 0
    run_mean = 0.0
    run_m2 = 0.0
    for lo, hi in bounds:
        seg = pred_a[lo:hi]
        k_seg = int(seg.size)
        if k_seg > 0:
            m_b = float(np.mean(seg))
            m2_b = float(np.sum((seg - m_b) ** 2))
            if run_cnt == 0:
                run_cnt = k_seg
                run_mean = m_b
                run_m2 = m2_b
            else:
                new_cnt = run_cnt + k_seg
                delta = m_b - run_mean
                run_mean = run_mean + delta * (float(k_seg) / float(new_cnt))
                run_m2 = (
                    run_m2
                    + m2_b
                    + (delta * delta) * (float(run_cnt) * float(k_seg) / float(new_cnt))
                )
                run_cnt = new_cnt
        causal_sd = (
            max(math.sqrt(max(run_m2 / float(run_cnt), 0.0)), 1e-6) if run_cnt >= 2 else 1e-6
        )
        p_noisy[lo:hi] = seg + rng.normal(0.0, 0.05 * causal_sd, size=k_seg)
    p_drop = np.where(rng.random(size=pred_a.shape) < 0.10, 0.0, pred_a)

    def _quick_net1x_sr(p_vec: np.ndarray) -> float:
        r_vec = np.empty(n_sess, dtype=np.float64)
        pw: dict[int, float] = {}
        for s_i, (lo, hi) in enumerate(bounds):
            ps = p_vec[lo:hi]
            ys = y_a[lo:hi]
            vs = np.maximum(vol_a[lo:hi], 1e-4)
            as_ = aid_a[lo:hi]
            if ps.size >= 2:
                rw = (ps - float(np.mean(ps))) / vs
                l1 = float(np.sum(np.abs(rw)))
                ws = rw / l1 if l1 > 1e-12 else np.zeros_like(rw)
            else:
                ws = np.zeros_like(ps)
            cw = {int(as_[k]): float(ws[k]) for k in range(int(as_.size))}
            to = sum(abs(cw.get(k, 0.0) - pw.get(k, 0.0)) for k in set(pw) | set(cw))
            r_vec[s_i] = float(np.dot(ws, ys)) - base_cost_rate * to
            pw = cw
        return _ann_sr(r_vec)

    base_local_sr = _ann_sr(net_1x)
    denom_sr = max(abs(base_local_sr), 1e-6)
    sr_noise5 = _quick_net1x_sr(p_noisy)
    sr_drop10 = _quick_net1x_sr(p_drop)
    ret_noise5 = float(sr_noise5 / denom_sr) if base_local_sr > 0.0 else 0.0
    ret_drop10 = float(sr_drop10 / denom_sr) if base_local_sr > 0.0 else 0.0

    report = NineRobustnessReport(
        protocols_executed=CANONICAL_NINE_ROBUSTNESS_PROTOCOLS,
        all_protocols_clean=bool(
            all_45_ok
            and math.isfinite(wf_min_sr)
            and math.isfinite(crash_sr)
            and math.isfinite(volshock_sr)
            and math.isfinite(be_mult)
            and math.isfinite(ret_noise5)
            and math.isfinite(ret_drop10)
        ),
        walk_forward_positive_quarters=wf_pos,
        walk_forward_min_quarter_sharpe_1x=round(wf_min_sr, 6),
        oos_45_metrics_finite_or_explained=all_45_ok,
        cross_market_fm8_partitions=fm8_tuple,
        regime_sharpe_1x=MappingProxyType(regime_sr),
        stress_worst5pct_crash_sharpe_1x=round(crash_sr, 6),
        stress_worst5pct_crash_crps=None if crash_crps is None else round(crash_crps, 6),
        stress_top5pct_volshock_sharpe_1x=round(volshock_sr, 6),
        cost_curve_sharpe=MappingProxyType(cost_curve),
        breakeven_cost_multiplier=round(be_mult, 6),
        ablation_delta_sharpe_2x_vs_control=round(ablation_delta, 6),
        seed_sharpe_1x_mean=round(seed_mean, 6),
        seed_sharpe_1x_cv=round(seed_cv, 6),
        perturbation_gauss5pct_sharpe_retention=round(ret_noise5, 6),
        perturbation_dropout10pct_sharpe_retention=round(ret_drop10, 6),
    )
    return metrics_45, report


# ---------------------------------------------------------------------------
# 5. Rung 1, Rung 2, Hard Stop UserApprovalGate, Rung 3 & Single-Shot Mode B
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Rung1EngineeringCheckResult:
    """Single deterministic binary engineering gate inside Rung 1."""

    check_id: str
    passed: bool
    metric_value: float
    detail: str


@dataclass(frozen=True, slots=True)
class Rung1PowerCeiling:
    """Exact statistical power proof why 1-year (~252 sess) Rung 1 CANNOT select models."""

    n_sessions: int
    assumed_skew: float
    assumed_kurtosis: float
    annualized_sharpe_se_at_sr1: float
    required_sr_ann_for_psr_95: float
    required_sr_ann_for_dsr_95_at_k44: float
    ltt_blocks_available: int
    ltt_blocks_required: int
    ltt_sessions_needed_min: int
    ltt_daily_certifiable: bool
    reason: str


@dataclass(frozen=True, slots=True)
class Rung1Report:
    """Immutable Rung 1 (GB10, 1-year Mode A) plumbing & invariant certification report."""

    hardware_target: str
    data_mode: str
    n_sessions: int
    checks: tuple[Rung1EngineeringCheckResult, ...]
    n_checks_passed: int
    n_checks_total: int
    rung1_passed: bool
    power_ceiling: Rung1PowerCeiling
    metrics_45_count: int
    robustness_9_clean: bool
    scientific_selection_permitted: Literal[False]
    mode_b_sealed: Literal[True]
    precision_policy: Literal["strict_ieee_fp32"]
    rung1_digest: str


@dataclass(frozen=True, slots=True)
class Rung2StatisticalConfig:
    """Statistical thresholds for Rung-2 Multi-Regime Mode A Tournament elimination."""

    min_sessions: int = 1000
    min_required_seeds: int = 3
    dsr_1x_min: float = 0.95
    dsr_2x_min: float = 0.85
    sharpe_2x_min: float = 0.65
    breakeven_cost_mult_min: float = 3.0
    pbo_max: float = 0.25
    cscv_blocks: int = 10
    cscv_embargo_sessions: int = 5
    spa_alpha: float = 0.05
    rw_alpha: float = 0.05
    mcs_alpha: float = 0.10
    n_bootstrap: int = 1000
    block_length: float = 5.0
    seed: int = 42
    parsimony_sharpe_tie_eps: float = 0.02
    rl_max_turnover_ratio: float = 1.10
    rl_max_drawdown_slack: float = 0.015
    rl_max_crps_drift_pct: float = 1.0
    rl_max_sim_shortfall_ratio: float = 1.15
    sft_max_crps_drift_pct: float = 0.75
    sft_min_sharpe_2x_gain: float = 0.05
    sft_c_min_mpiw_tighten_pct: float = 3.0
    pt_min_crps_improve_pct: float = 0.40
    seed_cv_max: float = 0.15
    perturbation_retention_min: float = 0.80
    neutralized_ic_retention_min: float = 0.70
    picp_90_min: float = 0.87
    picp_90_max: float = 0.93
    var05_cc_p_min: float = 0.05

    def __post_init__(self) -> None:
        _require_strict_int(self.min_sessions, "min_sessions", min_value=1000)
        _require_strict_int(self.min_required_seeds, "min_required_seeds", min_value=2)
        _require_finite_float(self.dsr_1x_min, "dsr_1x_min", min_value=0.5, max_value=0.9999)
        _require_finite_float(self.dsr_2x_min, "dsr_2x_min", min_value=0.5, max_value=0.9999)
        _require_finite_float(self.sharpe_2x_min, "sharpe_2x_min", min_value=0.0)
        _require_finite_float(
            self.breakeven_cost_mult_min, "breakeven_cost_mult_min", min_value=0.0
        )
        _require_finite_float(self.pbo_max, "pbo_max", min_value=0.01, max_value=0.5)
        n_blk = _require_strict_int(self.cscv_blocks, "cscv_blocks", min_value=4)
        if n_blk % 2 != 0:
            raise ValueError(f"cscv_blocks must be even for symmetric IS/OOS splits, got {n_blk}")
        _require_strict_int(self.cscv_embargo_sessions, "cscv_embargo_sessions", min_value=5)
        _require_finite_float(self.spa_alpha, "spa_alpha", min_value=1e-4, max_value=0.25)
        _require_finite_float(self.rw_alpha, "rw_alpha", min_value=1e-4, max_value=0.25)
        _require_finite_float(self.mcs_alpha, "mcs_alpha", min_value=1e-3, max_value=0.5)
        _require_strict_int(self.n_bootstrap, "n_bootstrap", min_value=50)
        _require_finite_float(self.block_length, "block_length", min_value=1.0)
        _require_strict_int(self.seed, "seed")
        _require_finite_float(
            self.parsimony_sharpe_tie_eps, "parsimony_sharpe_tie_eps", min_value=0.0
        )
        _require_finite_float(self.rl_max_turnover_ratio, "rl_max_turnover_ratio", min_value=0.1)
        _require_finite_float(self.rl_max_drawdown_slack, "rl_max_drawdown_slack", min_value=0.0)
        _require_finite_float(self.rl_max_crps_drift_pct, "rl_max_crps_drift_pct", min_value=0.0)
        _require_finite_float(
            self.rl_max_sim_shortfall_ratio, "rl_max_sim_shortfall_ratio", min_value=0.1
        )
        _require_finite_float(self.sft_max_crps_drift_pct, "sft_max_crps_drift_pct", min_value=0.0)
        _require_finite_float(self.sft_min_sharpe_2x_gain, "sft_min_sharpe_2x_gain", min_value=0.0)
        _require_finite_float(
            self.sft_c_min_mpiw_tighten_pct, "sft_c_min_mpiw_tighten_pct", min_value=0.0
        )
        _require_finite_float(
            self.pt_min_crps_improve_pct, "pt_min_crps_improve_pct", min_value=0.0
        )
        _require_finite_float(self.seed_cv_max, "seed_cv_max", min_value=0.0)
        _require_finite_float(
            self.perturbation_retention_min,
            "perturbation_retention_min",
            min_value=0.0,
            max_value=1.0,
        )
        _require_finite_float(
            self.neutralized_ic_retention_min,
            "neutralized_ic_retention_min",
            min_value=0.0,
            max_value=1.0,
        )
        p_lo = _require_finite_float(self.picp_90_min, "picp_90_min", min_value=0.0, max_value=1.0)
        p_hi = _require_finite_float(self.picp_90_max, "picp_90_max", min_value=0.0, max_value=1.0)
        if p_lo >= p_hi:
            raise ValueError(f"picp_90_min ({p_lo}) must be < picp_90_max ({p_hi})")
        _require_finite_float(self.var05_cc_p_min, "var05_cc_p_min", min_value=0.0, max_value=1.0)


@dataclass(frozen=True, slots=True)
class ArmTournamentInput:
    """Real evaluation payload for one pre-registered arm in Rung 2."""

    arm_id: str
    market: MarketId | str
    pred: np.ndarray  # [N_rows]
    y: np.ndarray  # [N_rows]
    bounds: Sequence[tuple[int, int]]  # length T >= 1000
    aid: np.ndarray  # [N_rows] int64
    day: np.ndarray  # [N_rows] int64 (< 19723)
    net_returns_1x_by_seed: Mapping[int, np.ndarray]  # seed -> [T] FP64/FP32
    net_returns_2x_by_seed: Mapping[int, np.ndarray]  # seed -> [T] FP64/FP32
    vol: np.ndarray | None = None
    adv: np.ndarray | None = None
    exp: np.ndarray | None = None
    q: np.ndarray | None = None
    quantile_levels: Sequence[float] | np.ndarray | None = None
    crps_by_session: np.ndarray | None = None  # [T] optional per-session CRPS_mix
    mpiw_90: float | None = None
    turnover_mean: float = 0.15
    max_drawdown: float = 0.08
    sim_shortfall_bps: float = 2.0
    fm8_partitions: tuple[int, ...] = (
        int(MarketId.US_EQ) * FM8_INSTRUMENT_STRIDE + int(InstrumentType.SINGLE_STOCK_US),
    )
    origin_cutoff_ts_ns: int | None = None
    min_eval_decision_ts_ns: int | None = None
    max_eval_decision_ts_ns: int | None = None
    max_label_avail_ts_ns: int | None = None
    max_public_avail_ts_ns: int | None = None

    def __post_init__(self) -> None:
        _require_finite_float(self.turnover_mean, "turnover_mean", min_value=0.0)
        _require_finite_float(self.max_drawdown, "max_drawdown", min_value=0.0)
        _require_finite_float(self.sim_shortfall_bps, "sim_shortfall_bps", min_value=0.0)
        if self.mpiw_90 is not None:
            _require_finite_float(self.mpiw_90, "mpiw_90", min_value=0.0)


@dataclass(frozen=True, slots=True)
class ArmEvaluationRecord:
    """Complete Rung-2 evaluation scorecard for one pre-registered arm."""

    arm_id: str
    family_id: str
    bracket_id: int
    axis_label: str
    nominal_params_d256: int
    n_sessions: int
    sharpe_1x_lo_ann: float
    sharpe_2x_lo_ann: float
    crps_mix: float
    rank_ic: float
    neutralized_ic: float
    breakeven_cost_multiplier: float
    dsr_1x_ls: float
    dsr_1x_blp: float
    dsr_2x_ls: float
    spa_p_vs_b1: float
    rw_adj_p_vs_b1: float
    in_mcs_90: bool
    mcs_pvalue: float
    seed_sharpe_cv: float
    perturbation_retention_5pct: float
    metrics_45_evaluated: int
    robustness_9_clean: bool
    survived: bool
    kill_reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ArmKillAction:
    """Zero-ego automatic elimination receipt locking losing arm's ``W_out = 0``."""

    arm_id: str
    family_id: str
    bracket_id: int
    w_out_locked_zero: Literal[True]
    rung3_gpu_hours_allocated: Literal[0.0]
    kill_reasons: tuple[str, ...]
    fallback_arm_id: str


@dataclass(frozen=True, slots=True)
class Rung2SelectionVerdict:
    """Immutable Rung-2 Multi-Regime Mode A Tournament elimination verdict + SHA-256 digest."""

    registry_digest: str
    ledger_digest: str
    rung1_digest: str
    data_mode: Literal["MODE_A_PRE2024"]
    mode_b_sealed: Literal[True]
    n_sessions: int
    k_trials_preregistered: int
    k_trials_logged: int
    k_eff: float
    cscv_pbo: CSCVPBOResult
    dsr_dependent_1x: DependentDSRResult
    spa_vs_b1_2x: SPAResult
    rw_vs_b1_2x: RomanoWolfResult
    b1_floor_arm_id: str
    b1_floor_sharpe_2x: float
    b1_floor_crps_mix: float
    arm_records: tuple[ArmEvaluationRecord, ...]
    surviving_winners_by_family: Mapping[str, str]
    winning_stage_arms: Mapping[str, str]
    stage4_rl_promoted: bool
    deployed_stage: Literal["STAGE_4_F5_OVERLAY", "STAGE_3_FROZEN_DFL"]
    killed_arms: tuple[ArmKillAction, ...]
    precision_policy: Literal["strict_ieee_fp32"]
    verdict_sha256: str


def enforce_w_out_zero_lock(module: nn.Module, *, arm_kill: ArmKillAction) -> tuple[str, ...]:
    """Physically zero, detach, freeze, and forward-guard ``W_out`` / readout on a killed arm."""
    if type(arm_kill) is not ArmKillAction or arm_kill.w_out_locked_zero is not True:
        raise ValueError("arm_kill must be a verified ArmKillAction with w_out_locked_zero=True")
    locked_pairs: list[tuple[str, nn.Parameter]] = []
    for name, param in module.named_parameters():
        lname = name.lower()
        if any(tok in lname for tok in ("w_out", "readout", "out_proj", "head")):
            locked_pairs.append((name, param))
    if not locked_pairs:
        # Fail closed by locking ALL parameters (weight + bias) of the final parameterized leaf!
        leaf_entries: list[tuple[str, nn.Module]] = [
            (m_name, sub)
            for m_name, sub in module.named_modules()
            if len(list(sub.children())) == 0 and any(True for _ in sub.parameters(recurse=False))
        ]
        if leaf_entries:
            leaf_prefix, leaf_mod = leaf_entries[-1]
            for p_name, param in leaf_mod.named_parameters(recurse=False):
                full_name = f"{leaf_prefix}.{p_name}" if leaf_prefix else p_name
                locked_pairs.append((full_name, param))
        else:
            params = list(module.named_parameters())
            if params:
                locked_pairs.extend(params)

    locked_params: tuple[nn.Parameter, ...] = tuple(p for _, p in locked_pairs)
    with torch.no_grad():
        for param in locked_params:
            param.zero_()
            param.requires_grad_(False)
            param.grad = None

    # Register an idempotent forward pre-hook preventing optimizer momentum/weight-decay revival!
    old_handle = getattr(module, "_v15_w_out_zero_lock_handle", None)
    if old_handle is not None:
        old_handle.remove()

    def _zero_lock_pre_hook(_mod: nn.Module, _inputs: tuple[Any, ...]) -> None:
        with torch.no_grad():
            for p in locked_params:
                p.zero_()
                p.requires_grad_(False)
                p.grad = None

    handle = module.register_forward_pre_hook(_zero_lock_pre_hook)
    module._v15_w_out_zero_lock_handle = handle  # type: ignore[attr-defined]
    return tuple(n for n, _ in locked_pairs)


@dataclass(frozen=True, slots=True)
class UserApprovalReceipt:
    """Explicit cryptographically signed approval unlocking Rung 3 after Rung 2 HARD STOP."""

    rung2_verdict_sha256: str
    registry_digest: str
    approved_by: str
    max_parallel_slots: int
    approved_at_utc_iso: str
    approval_nonce: str
    approval_signature_sha256: str
    allow_mode_b_during_rung3_training: Literal[False] = False

    def __post_init__(self) -> None:
        _require_sha256_hex(self.rung2_verdict_sha256, "rung2_verdict_sha256")
        _require_sha256_hex(self.registry_digest, "registry_digest")
        _require_nonempty_str(self.approved_by, "approved_by")
        slots = _require_strict_int(self.max_parallel_slots, "max_parallel_slots")
        if slots < 1 or slots > RTX_PRO_6000_MAX_PARALLEL_SLOTS:
            raise HardwareSchedulerViolationError(
                f"HARD_MAX_PARALLEL_CAP_VIOLATION: max_parallel_slots={slots} outside "
                f"[1, {RTX_PRO_6000_MAX_PARALLEL_SLOTS}] for RTX PRO 6000 Blackwell!"
            )
        _require_utc_iso_timestamp(self.approved_at_utc_iso, "approved_at_utc_iso")
        _require_nonempty_str(self.approval_nonce, "approval_nonce")
        _require_sha256_hex(self.approval_signature_sha256, "approval_signature_sha256")
        if _require_strict_bool(
            self.allow_mode_b_during_rung3_training, "allow_mode_b_during_rung3_training"
        ):
            raise ModeBRevealSealError(
                "MODE_B_FORBIDDEN_IN_RUNG3_TRAINING: allow_mode_b_during_rung3_training MUST be "
                "False!"
            )


UserApprovalToken = UserApprovalReceipt


class UserApprovalGate:
    """Cryptographic HARD STOP gate between Rung 2 (`GB10`) and Rung 3 (`RTX PRO 6000`)."""

    def __init__(self, *, signing_secret: str | bytes | None = None) -> None:
        if signing_secret is None:
            # Generate an unguessable 256-bit per-instance CSPRNG key (ZERO hardcoded secrets!)
            self._secret = secrets.token_bytes(32)
        elif isinstance(signing_secret, bytes):
            if len(signing_secret) < 12:
                raise ValueError("signing_secret bytes must have length >= 12")
            self._secret = bytes(signing_secret)
        else:
            s_val = _require_nonempty_str(signing_secret, "signing_secret")
            if len(s_val) < 12:
                raise ValueError("signing_secret str must have length >= 12")
            self._secret = s_val.encode("utf-8")
        self._lock = threading.Lock()
        self._consumed_nonces: set[tuple[str, str]] = set()

    def _compute_signature(
        self,
        *,
        rung2_verdict_sha256: str,
        registry_digest: str,
        approved_by: str,
        max_parallel_slots: int,
        approved_at_utc_iso: str,
        approval_nonce: str,
    ) -> str:
        msg = json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "rung2_verdict_sha256": rung2_verdict_sha256,
                "registry_digest": registry_digest,
                "approved_by": approved_by,
                "max_parallel_slots": max_parallel_slots,
                "approved_at_utc_iso": approved_at_utc_iso,
                "approval_nonce": approval_nonce,
                "allow_mode_b_during_rung3_training": False,
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return hmac.new(self._secret, msg, hashlib.sha256).hexdigest()

    def sign_approval(
        self,
        verdict: Rung2SelectionVerdict,
        *,
        approved_by: str,
        max_parallel_slots: int = RTX_PRO_6000_MAX_PARALLEL_SLOTS,
        approval_nonce: str | None = None,
        approved_at_utc_iso: str | None = None,
    ) -> UserApprovalReceipt:
        """Issue an authentic HMAC-SHA256 signed ``UserApprovalReceipt`` for an exact verdict."""
        if type(verdict) is not Rung2SelectionVerdict:
            raise TypeError("verdict must be exact Rung2SelectionVerdict")
        approver = _require_nonempty_str(approved_by, "approved_by")
        slots = _require_strict_int(max_parallel_slots, "max_parallel_slots")
        if slots < 1 or slots > RTX_PRO_6000_MAX_PARALLEL_SLOTS:
            raise HardwareSchedulerViolationError(
                f"HARD_MAX_PARALLEL_CAP_VIOLATION: max_parallel_slots={slots} > "
                f"{RTX_PRO_6000_MAX_PARALLEL_SLOTS}"
            )
        nonce = (
            f"r2-r3-{secrets.token_hex(12)}"
            if approval_nonce is None
            else _require_nonempty_str(approval_nonce, "approval_nonce")
        )
        ts_iso = (
            dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            if approved_at_utc_iso is None
            else _require_utc_iso_timestamp(approved_at_utc_iso, "approved_at_utc_iso")
        )
        sig = self._compute_signature(
            rung2_verdict_sha256=verdict.verdict_sha256,
            registry_digest=verdict.registry_digest,
            approved_by=approver,
            max_parallel_slots=slots,
            approved_at_utc_iso=ts_iso,
            approval_nonce=nonce,
        )
        return UserApprovalReceipt(
            rung2_verdict_sha256=verdict.verdict_sha256,
            registry_digest=verdict.registry_digest,
            approved_by=approver,
            max_parallel_slots=slots,
            approved_at_utc_iso=ts_iso,
            approval_nonce=nonce,
            approval_signature_sha256=sig,
            allow_mode_b_during_rung3_training=False,
        )

    def verify_or_raise(
        self,
        verdict: Rung2SelectionVerdict,
        receipt: UserApprovalReceipt | None,
        *,
        expected_registry_digest: str,
        requested_parallel_slots: int | None = None,
        consume_nonce: bool = True,
    ) -> UserApprovalReceipt:
        """Fail closed unless ``receipt`` is authentic, fresh (non-replayed), and matches Rung 2."""
        if type(verdict) is not Rung2SelectionVerdict:
            raise UserApprovalGateError("RUNG3_BLOCKED_INVALID_VERDICT_TYPE")
        if receipt is None:
            raise UserApprovalGateError(
                "RUNG3_BLOCKED_MISSING_USER_APPROVAL: Rung 3 on RTX PRO 6000 CANNOT launch "
                "without an explicit signed UserApprovalReceipt matching Rung-2 verdict digest!"
            )
        if type(receipt) is not UserApprovalReceipt:
            raise UserApprovalGateError(
                f"RUNG3_BLOCKED_INVALID_RECEIPT_TYPE: expected UserApprovalReceipt, "
                f"got {type(receipt).__name__}"
            )
        if receipt.registry_digest != expected_registry_digest:
            raise UserApprovalGateError(
                "RUNG3_BLOCKED_REGISTRY_DIGEST_MISMATCH: approval receipt binds a different "
                "tournament registry!"
            )
        if receipt.rung2_verdict_sha256 != verdict.verdict_sha256:
            raise UserApprovalGateError(
                f"RUNG3_BLOCKED_VERDICT_DIGEST_MISMATCH: receipt digest "
                f"{receipt.rung2_verdict_sha256[:16]}... != Rung-2 verdict "
                f"{verdict.verdict_sha256[:16]}..."
            )
        expected_sig = self._compute_signature(
            rung2_verdict_sha256=receipt.rung2_verdict_sha256,
            registry_digest=receipt.registry_digest,
            approved_by=receipt.approved_by,
            max_parallel_slots=receipt.max_parallel_slots,
            approved_at_utc_iso=receipt.approved_at_utc_iso,
            approval_nonce=receipt.approval_nonce,
        )
        if not hmac.compare_digest(expected_sig, receipt.approval_signature_sha256):
            raise UserApprovalGateError(
                "RUNG3_BLOCKED_FORGED_APPROVAL_SIGNATURE: cryptographic signature check failed!"
            )
        if requested_parallel_slots is not None:
            req_par = _require_strict_int(
                requested_parallel_slots, "requested_parallel_slots", min_value=1
            )
            if req_par > receipt.max_parallel_slots:
                raise HardwareSchedulerViolationError(
                    f"RUNG3_PARALLEL_EXCEEDS_APPROVAL: requested max_parallel_trainings="
                    f"{req_par} > approved max_parallel_slots={receipt.max_parallel_slots}"
                )
        consume_b = _require_strict_bool(consume_nonce, "consume_nonce")
        nonce_key = (receipt.rung2_verdict_sha256, receipt.approval_nonce)
        with self._lock:
            if nonce_key in self._consumed_nonces:
                raise UserApprovalGateError(
                    "RUNG3_BLOCKED_APPROVAL_NONCE_REPLAY: "
                    f"approval_nonce={receipt.approval_nonce!r} was already consumed; issue a "
                    "fresh signed approval receipt for any new run!"
                )
            if consume_b:
                self._consumed_nonces.add(nonce_key)
        return receipt


class ModeBOneShotRevealGate:
    """Thread-safe gate keeping Mode B (`>= 2024-01-01Z`) sealed until 1-shot reveal."""

    def __init__(self, *, signing_secret: bytes | str | None = None) -> None:
        if signing_secret is None:
            self._secret: bytes = secrets.token_bytes(32)
        elif isinstance(signing_secret, bytes):
            if len(signing_secret) < 16:
                raise ValueError("ModeBOneShotRevealGate signing_secret bytes must have len >= 16")
            self._secret = bytes(signing_secret)
        else:
            s_val = _require_nonempty_str(signing_secret, "signing_secret")
            if len(s_val) < 16:
                raise ValueError("ModeBOneShotRevealGate signing_secret str must have len >= 16")
            self._secret = s_val.encode("utf-8")
        self._lock = threading.Lock()
        self._revealed: bool = False
        self._token: ModeBRevealToken | None = None

    @property
    def is_sealed(self) -> bool:
        with self._lock:
            return not self._revealed

    @property
    def is_revealed(self) -> bool:
        with self._lock:
            return self._revealed

    @property
    def reveal_token(self) -> ModeBRevealToken | None:
        with self._lock:
            return self._token

    def _sign_reveal_digest(self, reveal_digest: str) -> str:
        return hmac.new(
            self._secret,
            f"v15-mode-b-oneshot-reveal:{reveal_digest}".encode(),
            hashlib.sha256,
        ).hexdigest()

    def verify_token(self, token: ModeBRevealToken) -> bool:
        """Verify ``token`` was genuinely issued and HMAC-signed by this exact gate instance."""
        if type(token) is not ModeBRevealToken:
            return False
        with self._lock:
            if not self._revealed or self._token is None:
                return False
            expected_hmac = self._sign_reveal_digest(token.reveal_digest)
            return (
                hmac.compare_digest(self._token.reveal_digest, token.reveal_digest)
                and hmac.compare_digest(
                    self._token.reveal_signature_hmac_sha256, token.reveal_signature_hmac_sha256
                )
                and hmac.compare_digest(expected_hmac, token.reveal_signature_hmac_sha256)
            )

    def assert_training_allowed(self, phase_name: str) -> None:
        with self._lock:
            if self._revealed:
                raise ModeBRevealSealError(
                    f"POST_MODE_B_RETRAINING_FORBIDDEN: cannot execute {phase_name} after "
                    "single-shot Mode B reveal has been opened!"
                )

    def unlock_single_shot_reveal(
        self,
        *,
        stage5_receipt: Stage5GateReceipt,
        rung3_schedule: Rung3ExecutionSchedule,
        preopen_ledger_merkle_root: str,
        reveal_operator: str,
        revealed_at_utc_iso: str | None = None,
    ) -> ModeBRevealToken:
        """Unlock Mode B (`>= 2024-01-01Z`) EXACTLY ONCE after certified Stage-5 & Rung-3 lock."""
        # Strict exact-type & field authenticity checks (blocks subclass/bool/unsealed spoofing!)
        if type(stage5_receipt) is not Stage5GateReceipt:
            raise ModeBRevealSealError(
                f"STAGE5_RECEIPT_REQUIRED: expected exact Stage5GateReceipt, got "
                f"{type(stage5_receipt).__name__}"
            )
        if type(stage5_receipt.d_ev_opened_once) is not bool or not stage5_receipt.d_ev_opened_once:
            raise ModeBRevealSealError(
                "STAGE5_D_EV_NOT_COMPLETED: d_ev_opened_once must be strict bool True!"
            )
        if type(stage5_receipt.mode_b_sealed) is not bool or not stage5_receipt.mode_b_sealed:
            raise ModeBRevealSealError(
                "STAGE5_MODE_B_NOT_SEALED: Stage-5 receipt must confirm mode_b_sealed=True prior "
                "to single-shot reveal!"
            )
        try:
            n_cert = _require_strict_int(
                stage5_receipt.n_certified_cells, "n_certified_cells", min_value=1
            )
        except (TypeError, ValueError) as exc:
            raise ModeBRevealSealError(
                "STAGE5_ZERO_CERTIFIED_CELLS: invalid "
                f"n_certified_cells={stage5_receipt.n_certified_cells!r}"
            ) from exc
        cal_cells = stage5_receipt.calibration_cells
        if not isinstance(cal_cells, tuple) or len(cal_cells) < n_cert:
            raise ModeBRevealSealError(
                "STAGE5_CERTIFIED_CELL_COUNT_MISMATCH: calibration_cells missing certified entries"
            )
        try:
            n_uncert = _require_strict_int(
                stage5_receipt.n_uncertified_abstain_cells,
                "n_uncertified_abstain_cells",
                min_value=0,
            )
        except (TypeError, ValueError) as exc:
            raise ModeBRevealSealError(
                "STAGE5_CERTIFIED_CELL_COUNT_MISMATCH: invalid "
                f"n_uncertified_abstain_cells={stage5_receipt.n_uncertified_abstain_cells!r}"
            ) from exc
        if n_cert + n_uncert != len(cal_cells):
            raise ModeBRevealSealError(
                f"STAGE5_CERTIFIED_CELL_COUNT_MISMATCH: n_certified_cells ({n_cert}) + "
                f"n_uncertified_abstain_cells ({n_uncert}) != len(calibration_cells) "
                f"({len(cal_cells)})"
            )
        try:
            _require_strict_int(
                stage5_receipt.cal_gap_sessions_after_prior_exit,
                "cal_gap_sessions_after_prior_exit",
                min_value=5,
            )
            _require_strict_int(
                stage5_receipt.ev_gap_sessions_after_cal_exit,
                "ev_gap_sessions_after_cal_exit",
                min_value=5,
            )
        except (TypeError, ValueError) as exc:
            raise ModeBRevealSealError(
                "STAGE5_GAP_VIOLATION: Stage-5 receipt requires "
                "cal_gap_sessions_after_prior_exit >= 5 and "
                "ev_gap_sessions_after_cal_exit >= 5, got "
                f"cal_gap={stage5_receipt.cal_gap_sessions_after_prior_exit!r}, "
                f"ev_gap={stage5_receipt.ev_gap_sessions_after_cal_exit!r}"
            ) from exc
        actual_cert = 0
        for idx_c, c in enumerate(cal_cells):
            if type(c) is not Stage5CalibrationCellReceipt:
                raise ModeBRevealSealError(
                    f"STAGE5_INVALID_CALIBRATION_CELL: calibration_cells[{idx_c}] must be exact "
                    f"Stage5CalibrationCellReceipt, got {type(c).__name__}"
                )
            if type(c.certified) is not bool:
                raise ModeBRevealSealError(
                    f"STAGE5_INVALID_CALIBRATION_CELL: calibration_cells[{idx_c}].certified "
                    "must be strict bool"
                )
            try:
                b_avail = _require_strict_int(c.blocks_available, "blocks_available", min_value=0)
                b_req = _require_strict_int(c.blocks_required, "blocks_required", min_value=1)
            except (TypeError, ValueError) as exc:
                raise ModeBRevealSealError(
                    f"STAGE5_INVALID_CALIBRATION_CELL: calibration_cells[{idx_c}] has invalid "
                    "block counts"
                ) from exc
            if c.certified:
                if c.certification_status != "CERTIFIED_PASS" or b_avail < b_req:
                    raise ModeBRevealSealError(
                        f"STAGE5_CELL_CERTIFICATION_MISMATCH: calibration_cells[{idx_c}] claims "
                        f"certified=True with status={c.certification_status!r}, "
                        f"blocks_available={b_avail}, blocks_required={b_req}"
                    )
                actual_cert += 1
            elif c.certification_status != "UNCERTIFIED_ABSTAIN":
                raise ModeBRevealSealError(
                    f"STAGE5_CELL_CERTIFICATION_MISMATCH: calibration_cells[{idx_c}] has "
                    f"certified=False with status={c.certification_status!r}"
                )
        if actual_cert != n_cert:
            raise ModeBRevealSealError(
                f"STAGE5_CERTIFIED_CELL_COUNT_MISMATCH: n_certified_cells={n_cert} != "
                f"certified calibration_cells count={actual_cert}"
            )
        if type(rung3_schedule) is not Rung3ExecutionSchedule:
            raise ModeBRevealSealError(
                f"RUNG3_SCHEDULE_REQUIRED: expected exact Rung3ExecutionSchedule, got "
                f"{type(rung3_schedule).__name__}"
            )
        bp = rung3_schedule.blackwell_profile
        if (
            type(bp) is not BlackwellProfile
            or bp.precision != "fp32_strict"
            or bp.allow_tf32
            or bp.autocast_enabled
            or bp.matmul_precision != "highest"
        ):
            raise PrecisionPolicyViolationError(
                "PRECISION_POLICY_VIOLATION (#1934): rung3_schedule.blackwell_profile must be "
                "pure IEEE FP32 ('fp32_strict', allow_tf32=False, autocast_enabled=False)"
            )
        winner_fid = assert_canonical_family_or_b1_control(
            stage5_receipt.winner_family_id, allow_b1=False
        )
        if winner_fid not in rung3_schedule.autosize_ds1_by_family:
            raise ModeBRevealSealError(
                f"STAGE5_WINNER_NOT_IN_RUNG3_SCHEDULE: {winner_fid!r} not in schedule"
            )
        # Verify winner_fid was actually scheduled in Rung-3 waves with a NON-KILLED arm!
        # (B1_ARM_A / B1_ARM_B fallbacks mean the family was killed; F5_ARM_C is lawful for F5.)
        winner_scheduled_arm: str | None = None
        for wave in rung3_schedule.waves:
            for slot in wave.slots:
                if winner_fid in slot.families_or_stages:
                    fam_idx = slot.families_or_stages.index(winner_fid)
                    if fam_idx >= len(slot.winning_arms):
                        raise ModeBRevealSealError(
                            f"STAGE5_WINNER_SLOT_MALFORMED: {winner_fid!r} index {fam_idx} "
                            f"out of bounds for winning_arms={slot.winning_arms!r}"
                        )
                    cand_arm = slot.winning_arms[fam_idx]
                    if cand_arm in ("B1_ARM_A", "B1_ARM_B"):
                        raise ModeBRevealSealError(
                            f"STAGE5_WINNER_KILLED_IN_RUNG3_SCHEDULE: {winner_fid!r} was killed "
                            f"to tabular fallback {cand_arm!r} (0.0 GiB) and cannot unlock Mode B!"
                        )
                    if not cand_arm.startswith(f"{winner_fid}_ARM_"):
                        raise ModeBRevealSealError(
                            f"STAGE5_WINNER_ARM_MISMATCH: slot assigned {cand_arm!r} for "
                            f"{winner_fid!r}"
                        )
                    if cand_arm != "F5_ARM_C" and (
                        slot.est_peak_vram_gib <= 0.0 or slot.allocated_sms <= 0
                    ):
                        raise ModeBRevealSealError(
                            f"STAGE5_WINNER_KILLED_IN_RUNG3_SCHEDULE: neural arm {cand_arm!r} "
                            f"for {winner_fid!r} has zero GPU allocation "
                            f"(vram={slot.est_peak_vram_gib}, sms={slot.allocated_sms})"
                        )
                    winner_scheduled_arm = cand_arm
                    break
            if winner_scheduled_arm is not None:
                break
        if winner_scheduled_arm is None:
            raise ModeBRevealSealError(
                f"STAGE5_WINNER_NOT_SCHEDULED_IN_WAVES: {winner_fid!r} is absent from all "
                "rung3_schedule.waves slots"
            )
        s5_lock_hex = _require_sha256_hex(
            stage5_receipt.curriculum_lock_digest, "stage5_receipt.curriculum_lock_digest"
        )
        winner_hash = _require_nonempty_str(
            stage5_receipt.winner_model_hash, "stage5_receipt.winner_model_hash"
        )
        merkle_hex = _require_sha256_hex(preopen_ledger_merkle_root, "preopen_ledger_merkle_root")
        op = _require_nonempty_str(reveal_operator, "reveal_operator")
        ts_iso = (
            dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            if revealed_at_utc_iso is None
            else _require_utc_iso_timestamp(revealed_at_utc_iso, "revealed_at_utc_iso")
        )
        reveal_digest = _canonical_sha256(
            {
                "stage5_lock_digest": s5_lock_hex,
                "rung3_schedule_sha256": rung3_schedule.schedule_sha256,
                "preopen_ledger_merkle_root": merkle_hex,
                "winner_family_id": winner_fid,
                "winner_model_hash": winner_hash,
                "reveal_operator": op,
                "revealed_at_utc_iso": ts_iso,
                "min_reveal_ts_ns": SEAL_CUTOFF_TS_NS,
            }
        )
        sig_hmac = self._sign_reveal_digest(reveal_digest)
        token = ModeBRevealToken(
            stage5_lock_digest=s5_lock_hex,
            rung3_schedule_sha256=rung3_schedule.schedule_sha256,
            preopen_ledger_merkle_root=merkle_hex,
            winner_family_id=winner_fid,
            winner_model_hash=winner_hash,
            reveal_operator=op,
            revealed_at_utc_iso=ts_iso,
            min_reveal_ts_ns=SEAL_CUTOFF_TS_NS,
            weight_updates_permitted=False,
            hyperparam_edits_permitted=False,
            reveal_digest=reveal_digest,
            reveal_signature_hmac_sha256=sig_hmac,
        )
        with self._lock:
            if self._revealed:
                raise ModeBRevealSealError(
                    "MODE_B_ALREADY_REVEALED_ONE_SHOT: Mode B prospective holdout (2024->HOY) "
                    "can ONLY be revealed ONCE — second open is strictly forbidden!"
                )
            self._revealed = True
            self._token = token
        return token


@dataclass(frozen=True, slots=True)
class Rung3SlotAssignment:
    """One isolated GPU worker slot inside a Rung-3 parallel wave (`max_parallel <= 2`)."""

    slot_id: int
    work_dir: str
    datasets: tuple[str, ...]
    families_or_stages: tuple[str, ...]
    winning_arms: tuple[str, ...]
    seeds: tuple[int, ...]
    allocated_sms: int
    allocated_l2_mb: int
    vram_cap_gib: float
    est_peak_vram_gib: float
    autosize_plans: Mapping[str, FamilyAutoSizePlan]
    mps_active_thread_pct: int
    vram_fraction: float
    session_store_mode: Literal["pinned_h2d"]
    b9_enabled: bool
    data_mode: Literal["MODE_A_PRE2024"]
    precision_policy: Literal["strict_ieee_fp32"] = STRICT_FP32_PRECISION_POLICY
    allow_tf32: Literal[False] = False
    autocast_enabled: Literal[False] = False

    def __post_init__(self) -> None:
        _require_strict_int(
            self.slot_id, "slot_id", min_value=0, max_value=RTX_PRO_6000_MAX_PARALLEL_SLOTS - 1
        )
        _require_nonempty_str(self.work_dir, "work_dir")
        if not isinstance(self.datasets, tuple) or not self.datasets:
            raise ValueError("Rung3SlotAssignment.datasets must be non-empty tuple[str, ...]")
        for ds in self.datasets:
            _require_nonempty_str(ds, "dataset")
        if not isinstance(self.families_or_stages, tuple) or not self.families_or_stages:
            raise ValueError("Rung3SlotAssignment.families_or_stages must be non-empty tuple")
        for fs in self.families_or_stages:
            _require_nonempty_str(fs, "family_or_stage")
        if not isinstance(self.winning_arms, tuple) or not self.winning_arms:
            raise ValueError("Rung3SlotAssignment.winning_arms must be non-empty tuple")
        for wa in self.winning_arms:
            _require_nonempty_str(wa, "winning_arm")
        if not isinstance(self.seeds, tuple) or not self.seeds:
            raise ValueError("Rung3SlotAssignment.seeds must be non-empty tuple[int, ...]")
        for s in self.seeds:
            _require_strict_int(s, "seed")
        sms_v = _require_strict_int(self.allocated_sms, "allocated_sms", min_value=0)
        if sms_v > RTX_PRO_6000_MAX_SMS_PER_SLOT:
            raise HardwareSchedulerViolationError(
                f"SLOT_SM_VIOLATION: allocated_sms={sms_v} > {RTX_PRO_6000_MAX_SMS_PER_SLOT}"
            )
        _require_strict_int(self.allocated_l2_mb, "allocated_l2_mb", min_value=0, max_value=128)
        cap_v = _require_finite_float(self.vram_cap_gib, "vram_cap_gib", min_value=0.0)
        if cap_v > RTX_PRO_6000_MAX_VRAM_PER_SLOT_GIB:
            raise HardwareSchedulerViolationError(
                f"SLOT_VRAM_CAP_VIOLATION: vram_cap_gib={cap_v} > "
                f"{RTX_PRO_6000_MAX_VRAM_PER_SLOT_GIB}"
            )
        est_v = _require_finite_float(self.est_peak_vram_gib, "est_peak_vram_gib", min_value=0.0)
        if est_v > RTX_PRO_6000_MAX_VRAM_PER_SLOT_GIB or est_v > cap_v:
            raise HardwareSchedulerViolationError(
                f"SLOT_VRAM_VIOLATION: est_peak_vram_gib={est_v} > cap={cap_v}"
            )
        _require_strict_int(
            self.mps_active_thread_pct, "mps_active_thread_pct", min_value=1, max_value=100
        )
        _require_finite_float(
            self.vram_fraction,
            "vram_fraction",
            min_value=0.0,
            max_value=RTX_PRO_6000_VRAM_FRACTION_PER_SLOT,
        )
        if not isinstance(self.autosize_plans, Mapping):
            raise TypeError(
                f"autosize_plans must be Mapping[str, FamilyAutoSizePlan], got "
                f"{type(self.autosize_plans).__name__}"
            )
        plans_snap = dict(self.autosize_plans)
        for plan_key, plan_val in plans_snap.items():
            _require_nonempty_str(plan_key, "autosize_plans key")
            if type(plan_val) is not FamilyAutoSizePlan:
                raise TypeError(
                    f"autosize_plans[{plan_key!r}] must be exact FamilyAutoSizePlan, got "
                    f"{type(plan_val).__name__}"
                )
            assert_pure_ieee_fp32_policy(
                plan_val.precision_policy,
                allow_tf32=plan_val.allow_tf32,
                autocast_enabled=plan_val.autocast_enabled,
                check_torch_runtime=False,
            )
            if plan_val.matmul_precision != "highest":
                raise PrecisionPolicyViolationError(
                    "PRECISION_POLICY_VIOLATION (#1934): autosize plan "
                    f"{plan_key!r} matmul_precision={plan_val.matmul_precision!r} != 'highest'"
                )
        object.__setattr__(self, "autosize_plans", MappingProxyType(plans_snap))
        if self.session_store_mode != "pinned_h2d":
            raise ValueError(
                f"Rung 3 mandates session_store_mode='pinned_h2d', got {self.session_store_mode!r}"
            )
        _require_strict_bool(self.b9_enabled, "b9_enabled")
        if self.data_mode != "MODE_A_PRE2024":
            raise ModeBRevealSealError(
                f"MODE_B_FORBIDDEN_IN_RUNG3_SLOT: data_mode={self.data_mode!r} != 'MODE_A_PRE2024'"
            )
        assert_pure_ieee_fp32_policy(
            self.precision_policy,
            allow_tf32=self.allow_tf32,
            autocast_enabled=self.autocast_enabled,
            check_torch_runtime=False,
        )


@dataclass(frozen=True, slots=True)
class Rung3WaveSpec:
    """One synchronized Rung-3 execution wave with strictly <= 2 concurrent worker slots."""

    wave_id: str
    description: str
    slots: tuple[Rung3SlotAssignment, ...]
    combined_peak_vram_gib: float
    combined_allocated_sms: int
    data_mode: Literal["MODE_A_PRE2024"]
    mode_b_sealed: Literal[True]

    def __post_init__(self) -> None:
        _require_nonempty_str(self.wave_id, "wave_id")
        _require_nonempty_str(self.description, "description")
        if not isinstance(self.slots, tuple):
            raise TypeError("Rung3WaveSpec.slots must be tuple[Rung3SlotAssignment, ...]")
        if len(self.slots) < 1 or len(self.slots) > RTX_PRO_6000_MAX_PARALLEL_SLOTS:
            raise HardwareSchedulerViolationError(
                f"WAVE_PARALLELISM_VIOLATION: wave {self.wave_id!r} has {len(self.slots)} slots "
                f"> hard cap {RTX_PRO_6000_MAX_PARALLEL_SLOTS}"
            )
        seen_slot_ids: set[int] = set()
        for sl in self.slots:
            if type(sl) is not Rung3SlotAssignment:
                raise TypeError(f"Wave slot must be exact Rung3SlotAssignment, got {type(sl)}")
            if sl.slot_id in seen_slot_ids:
                raise HardwareSchedulerViolationError(
                    f"WAVE_DUPLICATE_SLOT_ID: slot_id={sl.slot_id} duplicated in {self.wave_id!r}"
                )
            seen_slot_ids.add(sl.slot_id)
        comb_vram = _require_finite_float(
            self.combined_peak_vram_gib, "combined_peak_vram_gib", min_value=0.0
        )
        if comb_vram > RTX_PRO_6000_TOTAL_USABLE_VRAM_GIB:
            raise HardwareSchedulerViolationError(
                f"WAVE_VRAM_VIOLATION: wave {self.wave_id!r} peak {comb_vram} "
                f"GiB > {RTX_PRO_6000_TOTAL_USABLE_VRAM_GIB} GiB"
            )
        expected_vram = sum(s.est_peak_vram_gib for s in self.slots)
        if abs(comb_vram - expected_vram) > 1e-3:
            raise HardwareSchedulerViolationError(
                f"WAVE_VRAM_SUM_MISMATCH: combined_peak_vram_gib={comb_vram} != "
                f"sum(slots)={expected_vram:.4f}"
            )
        comb_sms = _require_strict_int(
            self.combined_allocated_sms, "combined_allocated_sms", min_value=0
        )
        if comb_sms > RTX_PRO_6000_TOTAL_SMS:
            raise HardwareSchedulerViolationError(
                f"WAVE_SM_VIOLATION: wave {self.wave_id!r} SMs {comb_sms} "
                f"> {RTX_PRO_6000_TOTAL_SMS}"
            )
        expected_sms = sum(s.allocated_sms for s in self.slots)
        if comb_sms != expected_sms:
            raise HardwareSchedulerViolationError(
                f"WAVE_SM_SUM_MISMATCH: combined_allocated_sms={comb_sms} != "
                f"sum(slots)={expected_sms}"
            )
        if self.data_mode != "MODE_A_PRE2024":
            raise ModeBRevealSealError(
                f"MODE_B_FORBIDDEN_IN_RUNG3_WAVE: data_mode={self.data_mode!r} != 'MODE_A_PRE2024'"
            )
        if not _require_strict_bool(self.mode_b_sealed, "mode_b_sealed"):
            raise ModeBRevealSealError("Rung3WaveSpec.mode_b_sealed MUST be True!")


@dataclass(frozen=True, slots=True)
class Rung3ExecutionSchedule:
    """Certified Rung-3 ``RTX PRO 6000 Blackwell sm_120`` wave schedule (``max_parallel <= 2``)."""

    hardware_profile: HardwareProfileRecord
    blackwell_profile: BlackwellProfile
    max_parallel_trainings: int
    max_vram_per_slot_gib: float
    total_usable_vram_gib: float
    max_sms_per_slot: int
    datasets_scheduled: tuple[str, ...]
    b9_high_density_enabled: bool
    rung2_verdict_sha256: str
    approval_signature_sha256: str
    approved_by: str
    autosize_ds1_by_family: Mapping[str, FamilyAutoSizePlan]
    autosize_ds2_by_family: Mapping[str, FamilyAutoSizePlan]
    slot_memory_budgets: Mapping[str, SlotMemoryBudget]
    waves: tuple[Rung3WaveSpec, ...]
    mode_b_sealed_during_training: Literal[True]
    precision_policy: Literal["strict_ieee_fp32"]
    allow_tf32: Literal[False]
    autocast_enabled: Literal[False]
    schedule_sha256: str

    def __post_init__(self) -> None:
        if type(self.hardware_profile) is not HardwareProfileRecord:
            raise TypeError(
                f"hardware_profile must be exact HardwareProfileRecord, got "
                f"{type(self.hardware_profile).__name__}"
            )
        if type(self.blackwell_profile) is not BlackwellProfile:
            raise TypeError(
                f"blackwell_profile must be exact BlackwellProfile, got "
                f"{type(self.blackwell_profile).__name__}"
            )
        if (
            self.blackwell_profile.precision != "fp32_strict"
            or self.blackwell_profile.allow_tf32
            or self.blackwell_profile.autocast_enabled
            or self.blackwell_profile.matmul_precision != "highest"
        ):
            raise PrecisionPolicyViolationError(
                "PRECISION_POLICY_VIOLATION (#1934): blackwell_profile must be pure IEEE FP32 "
                "(precision='fp32_strict', allow_tf32=False, autocast_enabled=False, "
                "matmul_precision='highest'), got "
                f"precision={self.blackwell_profile.precision!r}, "
                f"allow_tf32={self.blackwell_profile.allow_tf32!r}, "
                f"autocast_enabled={self.blackwell_profile.autocast_enabled!r}"
            )
        mp = _require_strict_int(self.max_parallel_trainings, "max_parallel_trainings")
        if mp < 1 or mp > RTX_PRO_6000_MAX_PARALLEL_SLOTS:
            raise HardwareSchedulerViolationError(
                f"HARD_MAX_PARALLEL_CAP_VIOLATION: max_parallel_trainings={mp} outside "
                f"[1, {RTX_PRO_6000_MAX_PARALLEL_SLOTS}]"
            )
        max_sv = _require_finite_float(
            self.max_vram_per_slot_gib, "max_vram_per_slot_gib", min_value=0.0
        )
        if max_sv > RTX_PRO_6000_MAX_VRAM_PER_SLOT_GIB:
            raise HardwareSchedulerViolationError(
                f"max_vram_per_slot_gib={max_sv} > {RTX_PRO_6000_MAX_VRAM_PER_SLOT_GIB}"
            )
        tot_v = _require_finite_float(
            self.total_usable_vram_gib, "total_usable_vram_gib", min_value=0.0
        )
        if tot_v > RTX_PRO_6000_TOTAL_USABLE_VRAM_GIB:
            raise HardwareSchedulerViolationError(
                f"total_usable_vram_gib={tot_v} > {RTX_PRO_6000_TOTAL_USABLE_VRAM_GIB}"
            )
        max_sm = _require_strict_int(self.max_sms_per_slot, "max_sms_per_slot", min_value=1)
        if max_sm > RTX_PRO_6000_MAX_SMS_PER_SLOT:
            raise HardwareSchedulerViolationError(
                f"max_sms_per_slot={max_sm} > {RTX_PRO_6000_MAX_SMS_PER_SLOT}"
            )
        if not isinstance(self.datasets_scheduled, tuple) or not self.datasets_scheduled:
            raise ValueError("datasets_scheduled must be non-empty tuple[str, ...]")
        for ds in self.datasets_scheduled:
            _require_nonempty_str(ds, "dataset_scheduled")
        _require_strict_bool(self.b9_high_density_enabled, "b9_high_density_enabled")
        _require_sha256_hex(self.rung2_verdict_sha256, "rung2_verdict_sha256")
        _require_sha256_hex(self.approval_signature_sha256, "approval_signature_sha256")
        _require_nonempty_str(self.approved_by, "approved_by")
        _require_sha256_hex(self.schedule_sha256, "schedule_sha256")
        plan_snaps: dict[str, dict[str, FamilyAutoSizePlan]] = {}
        for map_name, plan_map in (
            ("autosize_ds1_by_family", self.autosize_ds1_by_family),
            ("autosize_ds2_by_family", self.autosize_ds2_by_family),
        ):
            if not isinstance(plan_map, Mapping) or not plan_map:
                raise ValueError(f"{map_name} must be a non-empty Mapping[str, FamilyAutoSizePlan]")
            snap = dict(plan_map)
            for fam_key, plan_val in snap.items():
                fam_canon = assert_canonical_family_or_b1_control(fam_key, allow_b1=False)
                if fam_key != fam_canon:
                    raise ValueError(f"{map_name} key {fam_key!r} must be exact canonical ID")
                if type(plan_val) is not FamilyAutoSizePlan:
                    raise TypeError(
                        f"{map_name}[{fam_key!r}] must be exact FamilyAutoSizePlan, got "
                        f"{type(plan_val).__name__}"
                    )
                if plan_val.family_id != fam_canon:
                    raise ValueError(
                        f"{map_name}[{fam_key!r}].family_id={plan_val.family_id!r} != {fam_canon!r}"
                    )
                assert_pure_ieee_fp32_policy(
                    plan_val.precision_policy,
                    allow_tf32=plan_val.allow_tf32,
                    autocast_enabled=plan_val.autocast_enabled,
                    check_torch_runtime=False,
                )
                if plan_val.matmul_precision != "highest":
                    raise PrecisionPolicyViolationError(
                        "PRECISION_POLICY_VIOLATION (#1934): "
                        f"{map_name}[{fam_key!r}].matmul_precision="
                        f"{plan_val.matmul_precision!r} != 'highest'"
                    )
            plan_snaps[map_name] = snap
        if set(plan_snaps["autosize_ds1_by_family"]) != set(plan_snaps["autosize_ds2_by_family"]):
            raise ValueError(
                "autosize_ds1_by_family and autosize_ds2_by_family must cover identical "
                "canonical family keys"
            )
        if not isinstance(self.slot_memory_budgets, Mapping) or not self.slot_memory_budgets:
            raise ValueError(
                "slot_memory_budgets must be a non-empty Mapping[str, SlotMemoryBudget]"
            )
        budgets_snap = dict(self.slot_memory_budgets)
        for fam_key, bud_val in budgets_snap.items():
            fam_canon = assert_canonical_family_or_b1_control(fam_key, allow_b1=False)
            if fam_key != fam_canon:
                raise ValueError(f"slot_memory_budgets key {fam_key!r} must be exact canonical ID")
            if type(bud_val) is not SlotMemoryBudget:
                raise TypeError(
                    f"slot_memory_budgets[{fam_key!r}] must be exact SlotMemoryBudget, got "
                    f"{type(bud_val).__name__}"
                )
            if bud_val.family_id != fam_canon:
                raise ValueError(
                    f"slot_memory_budgets[{fam_key!r}].family_id={bud_val.family_id!r} != "
                    f"{fam_canon!r}"
                )
            if bud_val.precision_policy != STRICT_FP32_PRECISION_POLICY:
                raise PrecisionPolicyViolationError(
                    f"PRECISION_POLICY_VIOLATION (#1934): slot_memory_budgets[{fam_key!r}] "
                    f"precision_policy={bud_val.precision_policy!r}"
                )
            if not bud_val.within_hard_cap_42gib or not bud_val.within_dual_84gib:
                raise HardwareSchedulerViolationError(
                    f"SLOT_VRAM_CAP_BREACHED: slot_memory_budgets[{fam_key!r}] exceeds hard cap "
                    f"({bud_val.slot_peak_vram_gib} GiB)"
                )
        missing_budgets = set(plan_snaps["autosize_ds1_by_family"]) - set(budgets_snap)
        if missing_budgets:
            raise ValueError(
                f"slot_memory_budgets missing canonical family entries: {sorted(missing_budgets)}"
            )
        object.__setattr__(
            self, "autosize_ds1_by_family", MappingProxyType(plan_snaps["autosize_ds1_by_family"])
        )
        object.__setattr__(
            self, "autosize_ds2_by_family", MappingProxyType(plan_snaps["autosize_ds2_by_family"])
        )
        object.__setattr__(self, "slot_memory_budgets", MappingProxyType(budgets_snap))
        if not isinstance(self.waves, tuple) or not self.waves:
            raise ValueError("Rung3ExecutionSchedule.waves must be non-empty tuple[Rung3WaveSpec]")
        for w in self.waves:
            if type(w) is not Rung3WaveSpec:
                raise TypeError(f"Expected exact Rung3WaveSpec, got {type(w).__name__}")
            if len(w.slots) > mp:
                raise HardwareSchedulerViolationError(
                    f"WAVE_EXCEEDS_SCHEDULE_PARALLELISM: wave {w.wave_id!r} has {len(w.slots)} "
                    f"slots > max_parallel_trainings={mp}"
                )
        if not _require_strict_bool(
            self.mode_b_sealed_during_training, "mode_b_sealed_during_training"
        ):
            raise ModeBRevealSealError("mode_b_sealed_during_training MUST be True!")
        assert_pure_ieee_fp32_policy(
            self.precision_policy,
            allow_tf32=self.allow_tf32,
            autocast_enabled=self.autocast_enabled,
            check_torch_runtime=False,
        )


# ---------------------------------------------------------------------------
# 6. ThreeRungCampaignOrchestrator (Rung 1 -> Rung 2 -> HARD STOP -> Rung 3)
# ---------------------------------------------------------------------------


_MCS_CONSTANT_EPS: float = 64.0 * float(np.finfo(np.float64).eps)


def _mcs_diff_is_constant(diff: np.ndarray) -> bool:
    """Exact relative mirror of ``predictive_ability._varies`` (``ptp <= 64*eps*max(|diff|)``)."""
    max_abs = float(np.max(np.abs(diff)))
    if max_abs == 0.0:
        return True
    return float(np.ptp(diff)) <= _MCS_CONSTANT_EPS * max_abs


def _run_exact_mcs(
    losses_mat: np.ndarray,
    *,
    alpha: float,
    block_length: float,
    replicates: int,
    seed: int,
) -> tuple[set[int], dict[int, float]]:
    """Run exact Hansen-Lunde-Nason MCS with constant-differential equivalence deduplication.

    Prunes columns via greedy mean-ascending representative selection under
    ``_mcs_diff_is_constant`` (exact relative tolerance ``64 * eps * max(|diff|)`` matching
    ``predictive_ability._varies``, zero unscaled floor, pairwise
    ``tie_tol = 64 * eps * max(|mu_r|, |mu_m|)`` so extreme finite outliers never bridge
    independent series or poison ties). Strictly dominated constant-offset copies receive
    ``p = 0.0`` (excluded), tied optima share one representative column passed into genuine
    ``model_confidence_set``, and returned MCS p-values are mapped back faithfully to tied
    duplicates (ZERO unit-mismatch heuristic!).
    """
    losses_arr = np.asarray(losses_mat, dtype=np.float64)
    if losses_arr.ndim != 2:
        raise ValueError(f"MCS_INVALID_SHAPE: expected 2D losses_mat, got shape {losses_arr.shape}")
    if not bool(np.all(np.isfinite(losses_arr))):
        raise ValueError("MCS_NON_FINITE_LOSSES: losses_mat contains NaN or Inf")
    n_models = int(losses_arr.shape[1])
    if n_models < 1:
        return set(), {}
    if n_models == 1:
        return {0}, {0: 1.0}

    mean_losses = np.mean(losses_arr, axis=0)
    # Greedy mean-ascending representative pruning (P2-3A): avoids union-find transitive bridging
    # across extreme dominated outliers AND guarantees every pair passed to model_confidence_set
    # satisfies predictive_ability._varies, with strictly pairwise tie tolerance.
    order_asc = sorted(range(n_models), key=lambda m: (float(mean_losses[m]), m))
    rep_indices: list[int] = []
    rep_tied_members: dict[int, list[int]] = {}
    mcs_pvals: dict[int, float] = {}

    for m in order_asc:
        col_m = losses_arr[:, m]
        mu_m = float(mean_losses[m])
        matched_rep: int | None = None
        for r in rep_indices:
            if _mcs_diff_is_constant(col_m - losses_arr[:, r]):
                matched_rep = r
                break
        if matched_rep is None:
            rep_indices.append(m)
            rep_tied_members[m] = [m]
        else:
            mu_r = float(mean_losses[matched_rep])
            tie_tol = _MCS_CONSTANT_EPS * max(abs(mu_r), abs(mu_m))
            if mu_m - mu_r <= tie_tol:
                rep_tied_members[matched_rep].append(m)
            else:
                mcs_pvals[m] = 0.0

    if len(rep_indices) == 1:
        only_rep = rep_indices[0]
        included_set = set(rep_tied_members[only_rep])
        for m in included_set:
            mcs_pvals[m] = 1.0
        return included_set, mcs_pvals

    dedup_losses = np.ascontiguousarray(losses_arr[:, rep_indices], dtype=np.float64)
    mcs_raw = model_confidence_set(
        dedup_losses,
        size=alpha,
        method="max",
        block_length=max(2, int(round(block_length))),
        replicates=min(replicates, 500),
        seed=seed,
    )
    if "included" not in mcs_raw:
        raise RuntimeError(
            f"MCS_DEGENERACY_UNRESOLVED: model_confidence_set returned {mcs_raw!r} "
            f"after equivalence-class deduplication over {len(rep_indices)} classes"
        )
    raw_inc = {int(k) for k in mcs_raw["included"]}
    raw_p = {int(k): float(v) for k, v in mcs_raw["pvalues"].items()}
    included_out: set[int] = set()
    for dedup_pos, rep in enumerate(rep_indices):
        p_val = min(max(raw_p.get(dedup_pos, 0.0), 0.0), 1.0)
        is_inc = dedup_pos in raw_inc
        for m in rep_tied_members[rep]:
            mcs_pvals[m] = p_val
            if is_inc:
                included_out.add(m)
    return included_out, mcs_pvals


def _compute_mpiw_90_from_quantiles(
    q: np.ndarray | None, quantile_levels: Sequence[float] | np.ndarray | None
) -> float | None:
    """Compute exact 90% Mean Prediction Interval Width (q95 - q05) if available."""
    if q is None or quantile_levels is None:
        return None
    q_a = np.asarray(q, dtype=np.float64)
    taus = np.asarray(quantile_levels, dtype=np.float64)
    if q_a.ndim != 2 or taus.ndim != 1 or q_a.shape[1] != taus.shape[0]:
        return None
    idx_05 = np.nonzero(np.isclose(taus, 0.05, atol=1e-6))[0]
    idx_95 = np.nonzero(np.isclose(taus, 0.95, atol=1e-6))[0]
    if idx_05.size == 0 or idx_95.size == 0:
        return None
    widths = q_a[:, int(idx_95[0])] - q_a[:, int(idx_05[0])]
    fin = widths[np.isfinite(widths)]
    return float(np.mean(fin)) if fin.size > 0 else None


class ThreeRungCampaignOrchestrator:
    """Executable 3-Rung Tournament Orchestrator (GB10 Rung 1/2 -> Approval -> RTX PRO 6000 R3)."""

    def __init__(
        self,
        *,
        registry: CanonicalTournamentRegistry | None = None,
        approval_gate: UserApprovalGate | None = None,
        mode_b_gate: ModeBOneShotRevealGate | None = None,
        precision_policy: str = STRICT_FP32_PRECISION_POLICY,
        seeds: Sequence[int] = (42, 43, 44),
    ) -> None:
        assert_pure_ieee_fp32_policy(precision_policy, check_torch_runtime=True)
        self.precision_policy: Literal["strict_ieee_fp32"] = STRICT_FP32_PRECISION_POLICY
        self.registry: CanonicalTournamentRegistry = (
            CanonicalTournamentRegistry.build_canonical() if registry is None else registry
        )
        self.ledger: TrialLedger = TrialLedger(self.registry)
        self.approval_gate: UserApprovalGate = (
            UserApprovalGate() if approval_gate is None else approval_gate
        )
        self.mode_b_gate: ModeBOneShotRevealGate = (
            ModeBOneShotRevealGate() if mode_b_gate is None else mode_b_gate
        )
        self.seeds: tuple[int, ...] = tuple(_require_strict_int(s, "seed") for s in seeds)
        if len(self.seeds) < 1 or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be a non-empty sequence of distinct strict ints")
        self.metrics_engine = V15Canonical45MetricsEngine(
            enforce_mode_a_seal=True,
        )
        self.autosizer = V15EffectiveInfoAutoSizer(
            chinchilla_fin_tokens_per_param=4.0,
            precision_policy=STRICT_FP32_PRECISION_POLICY,
        )
        self._rung1_report: Rung1Report | None = None
        self._rung2_verdict: Rung2SelectionVerdict | None = None
        self._rung3_schedule: Rung3ExecutionSchedule | None = None

    @property
    def rung1_report(self) -> Rung1Report | None:
        return self._rung1_report

    @property
    def rung2_verdict(self) -> Rung2SelectionVerdict | None:
        return self._rung2_verdict

    @property
    def rung3_schedule(self) -> Rung3ExecutionSchedule | None:
        return self._rung3_schedule

    @staticmethod
    def select_winner_from_rung1(*_args: Any, **_kwargs: Any) -> Any:
        """Permanently forbidden: 1-year Rung 1 can NEVER select or promote a model!"""
        raise Rung1ScientificSelectionBlockedError(
            "RUNG1_SCIENTIFIC_SELECTION_FORBIDDEN: 1-year (~252 session) Rung 1 has SE(SR) > 1.0 "
            "and lacks LTT block power (needs >= 347 sessions); Rung 1 is strictly a binary "
            "engineering plumbing gate (`scientific_selection_permitted=False`)!"
        )

    def run_rung1_engineering_gate(
        self,
        *,
        store: ZeroCopySessionStore,
        panel_pred: np.ndarray,
        panel_y: np.ndarray,
        panel_bounds: Sequence[tuple[int, int]],
        panel_aid: np.ndarray,
        panel_day: np.ndarray,
        panel_market: MarketId | str = MarketId.US_EQ,
        panel_vol: np.ndarray | None = None,
        panel_adv: np.ndarray | None = None,
        panel_exp: np.ndarray | None = None,
        panel_q: np.ndarray | None = None,
        panel_quantile_levels: Sequence[float] | np.ndarray | None = None,
        panel_label_avail_ts_ns: np.ndarray | None = None,
        panel_public_avail_ts_ns: np.ndarray | None = None,
        hardware_target: str = "gb10_sm121",
    ) -> Rung1Report:
        """Execute ALL 12 deterministic binary engineering checks on 1-year Mode A panel."""
        self.mode_b_gate.assert_training_allowed("Rung 1 engineering gate")
        # Assert #1934 pure IEEE FP32 policy BEFORE enforcing runtime flags (never hide TF32!)
        assert_pure_ieee_fp32_policy(self.precision_policy, check_torch_runtime=True)
        enforce_pure_ieee_fp32_runtime()
        hw_clean = get_hardware_profile(_require_nonempty_str(hardware_target, "hardware_target"))

        if store.data_mode != DataMode.MODE_A_PRE2024:
            raise SealViolationError("Rung 1 MUST operate strictly in MODE_A_PRE2024")
        if store.total_rows < 1:
            raise ValueError("Rung 1 requires a non-empty ZeroCopySessionStore")
        n_sess = len(panel_bounds)
        if n_sess < 8:
            raise ValueError(f"Rung 1 requires >= 8 sessions for 9 protocols, got {n_sess}")
        _assert_mode_a_epoch_days(panel_day, data_mode=DataMode.MODE_A_PRE2024, name="panel_day")
        if panel_label_avail_ts_ns is not None or panel_public_avail_ts_ns is not None:
            panel_dec_ts = np.asarray(panel_day, dtype=np.int64) * _NS_PER_DAY
            enforce_mode_a_timestamps(
                DataMode.MODE_A_PRE2024,
                decision_ts_ns=panel_dec_ts,
                public_avail_ts_ns=panel_public_avail_ts_ns,
                label_avail_ts_ns=panel_label_avail_ts_ns,
            )

        checks: list[Rung1EngineeringCheckResult] = []

        # CHK_01: Pure IEEE FP32 Seal (#1934)
        fp32_ok = False
        fp32_detail = ""
        try:
            assert_pure_ieee_fp32_policy(self.precision_policy, check_torch_runtime=True)
            assert_tensor_or_array_fp32_or_fp64(panel_pred, "panel_pred")
            assert_tensor_or_array_fp32_or_fp64(panel_y, "panel_y")
            # Negative self-probe: verify bf16/fp16/autocast fail closed!
            rejected_bf16 = False
            try:
                assert_pure_ieee_fp32_policy("bf16", check_torch_runtime=False)
            except PrecisionPolicyViolationError:
                rejected_bf16 = True
            fp32_ok = rejected_bf16
            fp32_detail = "strict_ieee_fp32 verified; allow_tf32=False; bf16 probe rejected"
        except Exception as exc:
            fp32_detail = f"FAILED: {exc}"
        checks.append(
            Rung1EngineeringCheckResult(
                check_id="CHK_01_PURE_IEEE_FP32_SEAL",
                passed=fp32_ok,
                metric_value=1.0 if fp32_ok else 0.0,
                detail=fp32_detail,
            )
        )

        # CHK_02: Zero NaN / Inf across panel & store chunks
        pred_a = _validate_module_dtype_and_array(panel_pred, "panel_pred", ndim=1).astype(
            np.float64, copy=False
        )
        y_a = _validate_module_dtype_and_array(panel_y, "panel_y", ndim=1).astype(
            np.float64, copy=False
        )
        chunk_finite = True
        chunk_count = 0
        for ch in store.iter_double_buffered_chunks(chunk_sessions=16, pin_memory=False):
            chunk_count += 1
            if ch.features_fp32.dtype != torch.float32:
                chunk_finite = False
                break
            if not bool(torch.isfinite(ch.features_fp32).all()):
                chunk_finite = False
                break
            if ch.b9_features_fp32 is not None and (
                ch.b9_features_fp32.dtype != torch.float32
                or not bool(torch.isfinite(ch.b9_features_fp32).all())
            ):
                chunk_finite = False
                break
        opt_nonfinite: list[str] = []
        for opt_name, opt_val, opt_ndim in (
            ("panel_vol", panel_vol, 1),
            ("panel_adv", panel_adv, 1),
            ("panel_exp", panel_exp, None),
            ("panel_q", panel_q, 2),
            ("panel_quantile_levels", panel_quantile_levels, 1),
        ):
            if opt_val is not None:
                opt_raw = (
                    opt_val
                    if isinstance(opt_val, (np.ndarray, Tensor))
                    else np.asarray(opt_val, dtype=np.float64)
                )
                opt_arr = _validate_module_dtype_and_array(opt_raw, opt_name, ndim=opt_ndim)
                if not bool(np.all(np.isfinite(opt_arr))):
                    opt_nonfinite.append(opt_name)
        fin_ok = bool(
            chunk_count > 0
            and chunk_finite
            and np.all(np.isfinite(pred_a))
            and np.all(np.isfinite(y_a))
            and not opt_nonfinite
        )
        opt_note = (
            "" if not opt_nonfinite else f"; non-finite optional arrays={','.join(opt_nonfinite)}"
        )
        checks.append(
            Rung1EngineeringCheckResult(
                check_id="CHK_02_ZERO_NAN_INF",
                passed=fin_ok,
                metric_value=float(chunk_count),
                detail=(
                    f"all finite across {chunk_count} FP32 chunks and {pred_a.size} panel rows"
                    f"{opt_note}"
                ),
            )
        )

        # CHK_03: Strict Mode A (< 2024-01-01Z) Seal + Negative Mode B Probe
        mode_a_probe_rejected = False
        try:
            enforce_mode_a_timestamps(
                DataMode.MODE_A_PRE2024,
                decision_ts_ns=np.array([SEAL_CUTOFF_TS_NS], dtype=np.int64),
            )
        except SealViolationError:
            mode_a_probe_rejected = True
        max_day_ok = int(np.max(panel_day)) < _SEAL_EPOCH_DAY
        chk3_ok = bool(mode_a_probe_rejected and max_day_ok)
        checks.append(
            Rung1EngineeringCheckResult(
                check_id="CHK_03_MODE_A_SEAL_STRICT",
                passed=chk3_ok,
                metric_value=float(int(np.max(panel_day))),
                detail="all timestamps < 2024-01-01Z and Mode B probe rejected with SealViolation",
            )
        )

        # CHK_04: Zero Future Leak (Gate A 0.000e+00 prefix invariance via slab-streaming clone)
        uniq_ts = np.unique(np.concatenate([sl.decision_ts_ns for sl in store._slabs]))
        if uniq_ts.size < 2:
            raise ValueError(
                "Rung 1 ZeroCopySessionStore requires >= 2 distinct decision timestamps "
                "to execute non-vacuous prefix causality proof"
            )
        cut_ts = int(uniq_ts[max(0, (int(uniq_ts.size) // 2) - 1)])
        h_full_base = store.partition_content_sha256()
        h_prefix_base = store.partition_content_sha256(max_decision_ts_ns=cut_ts)
        # Clone store slab-by-slab with 100x shock strictly on future rows (> cut_ts)
        store_fut = ZeroCopySessionStore(
            store.dataset_id,
            data_mode=store.data_mode,
            max_host_ram_bytes=store.max_host_ram_bytes,
        )
        any_fut_shocked = False
        for sl in store._slabs:
            fut_mask = (sl.decision_ts_ns > cut_ts)[:, None] & (sl.feature_presence_i8 >= 0)
            if bool(np.any(fut_mask)):
                any_fut_shocked = True
            f_shocked = np.where(
                fut_mask,
                sl.features_fp32.astype(np.float32) * np.float32(100.0) + np.float32(7.5),
                sl.features_fp32,
            )
            store_fut.append_session_arrays(
                features=f_shocked,
                asset_uid=sl.asset_uid,
                market_id=sl.market_id,
                instrument_type=sl.instrument_type,
                session_id=sl.session_id,
                decision_ts_ns=sl.decision_ts_ns,
                feature_presence_i8=sl.feature_presence_i8,
                active_mask=sl.active_mask,
                cross_market_context=sl.context_fp32,
                institutional_law_features=sl.law_fp32,
                b9_features=sl.b9_features_fp32,
                b9_presence_i8=sl.b9_presence_i8,
                label_avail_ts_ns=sl.label_avail_ts_ns,
                targets=sl.targets_fp32,
            )
        if not any_fut_shocked:
            raise ValueError("Rung 1 store has zero active future cells past cut_ts (vacuous)")
        h_full_shocked = store_fut.partition_content_sha256()
        h_prefix_shocked = store_fut.partition_content_sha256(max_decision_ts_ns=cut_ts)
        non_vacuous_fut = h_full_base != h_full_shocked
        prefix_drift = 0.0 if (non_vacuous_fut and h_prefix_base == h_prefix_shocked) else 1.0
        checks.append(
            Rung1EngineeringCheckResult(
                check_id="CHK_04_ZERO_FUTURE_LEAK_PREFIX",
                passed=(prefix_drift == 0.0),
                metric_value=prefix_drift,
                detail=f"prefix SHA-256 invariance drift={prefix_drift:.3e} at cut_ts={cut_ts}",
            )
        )

        # CHK_05: Zero FM-8 Cross-Market Bleed (0.000e+00) via slab-streaming clone
        parts_present = store.fm8_partitions_present()
        target_part = parts_present[0]
        h_part_base = store.partition_content_sha256(fm8_code=target_part)
        store_fm8 = ZeroCopySessionStore(
            store.dataset_id,
            data_mode=store.data_mode,
            max_host_ram_bytes=max(store.max_host_ram_bytes, store.resident_bytes + 65_536),
        )
        latest_ts_for = int(uniq_ts[-1])
        latest_sess_for = max(int(np.max(sl.session_id)) for sl in store._slabs)
        for sl in store._slabs:
            other_mask = (sl.fm8_partition_id != target_part)[:, None] & (
                sl.feature_presence_i8 >= 0
            )
            f_fm8_shock = np.where(
                other_mask,
                sl.features_fp32.astype(np.float32) * np.float32(100.0) + np.float32(3.0),
                sl.features_fp32,
            )
            store_fm8.append_session_arrays(
                features=f_fm8_shock,
                asset_uid=sl.asset_uid,
                market_id=sl.market_id,
                instrument_type=sl.instrument_type,
                session_id=sl.session_id,
                decision_ts_ns=sl.decision_ts_ns,
                feature_presence_i8=sl.feature_presence_i8,
                active_mask=sl.active_mask,
                cross_market_context=sl.context_fp32,
                institutional_law_features=sl.law_fp32,
                b9_features=sl.b9_features_fp32,
                b9_presence_i8=sl.b9_presence_i8,
                label_avail_ts_ns=sl.label_avail_ts_ns,
                targets=sl.targets_fp32,
            )
        # Also append a foreign Crypto/US shocked slab to guarantee multi-market isolation probe
        first_slab = store._slabs[0]
        foreign_mkt = (
            int(MarketId.CRYPTO_24X7)
            if (target_part // FM8_INSTRUMENT_STRIDE) != int(MarketId.CRYPTO_24X7)
            else int(MarketId.US_EQ)
        )
        foreign_inst = (
            int(InstrumentType.CRYPTO_PERP)
            if foreign_mkt == int(MarketId.CRYPTO_24X7)
            else int(InstrumentType.SINGLE_STOCK_US)
        )
        n_for = 4
        b9_for = (
            None
            if first_slab.b9_features_fp32 is None
            else np.full((n_for, first_slab.b9_features_fp32.shape[1]), 99.0, dtype=np.float32)
        )
        b9_p_for = None if b9_for is None else np.ones(b9_for.shape, dtype=np.int8)
        tgt_for = (
            None
            if first_slab.targets_fp32 is None
            else np.full((n_for, *first_slab.targets_fp32.shape[1:]), 0.25, dtype=np.float32)
        )
        lbl_for = (
            None
            if first_slab.label_avail_ts_ns is None
            else np.full(
                (n_for, *first_slab.label_avail_ts_ns.shape[1:]), latest_ts_for, dtype=np.int64
            )
        )
        store_fm8.append_session_arrays(
            features=np.full((n_for, store.feature_dim), 77.0, dtype=np.float32),
            asset_uid=np.arange(900_000, 900_000 + n_for, dtype=np.int64),
            market_id=np.full(n_for, foreign_mkt, dtype=np.int64),
            instrument_type=np.full(n_for, foreign_inst, dtype=np.int64),
            session_id=np.full(n_for, latest_sess_for, dtype=np.int64),
            decision_ts_ns=np.full(n_for, latest_ts_for, dtype=np.int64),
            feature_presence_i8=np.ones((n_for, store.feature_dim), dtype=np.int8),
            cross_market_context=np.zeros(
                (n_for, first_slab.context_fp32.shape[1]), dtype=np.float32
            ),
            institutional_law_features=np.zeros(
                (n_for, first_slab.law_fp32.shape[1]), dtype=np.float32
            ),
            b9_features=b9_for,
            b9_presence_i8=b9_p_for,
            label_avail_ts_ns=lbl_for,
            targets=tgt_for,
        )
        h_fm8_full_shock = store_fm8.partition_content_sha256()
        h_part_shock = store_fm8.partition_content_sha256(fm8_code=target_part)
        non_vacuous_fm8 = h_full_base != h_fm8_full_shock
        fm8_drift = 0.0 if (non_vacuous_fm8 and h_part_base == h_part_shock) else 1.0
        checks.append(
            Rung1EngineeringCheckResult(
                check_id="CHK_05_ZERO_FM8_BLEED",
                passed=(fm8_drift == 0.0),
                metric_value=fm8_drift,
                detail=f"FM-8 partition={target_part} cross-market bleed={fm8_drift:.3e}",
            )
        )

        # CHK_06: Single-Zero W_out=0 Step-0 Identity on real B1 TabularNeuralResidualModel
        tab_dim = max(4, min(16, store.feature_dim))
        res_model = TabularNeuralResidualModel(
            tabular_dim=tab_dim,
            hidden_dim=16,
            gbdt_pred_dim=1,
            gbdt_leaf_dim=8,
            n_trees=4,
            tree_depth=3,
            tree_out_dim=8,
            enable_tree_branch=True,
            use_gbdt_direct_skip=True,
            init_seed=42,
        )
        _assert_module_pure_fp32(res_model, "TabularNeuralResidualModel")
        n_probe = min(8, int(first_slab.features_fp32.shape[0]))
        x_probe = torch.from_numpy(
            np.array(first_slab.features_fp32[:n_probe, :tab_dim], dtype=np.float32, copy=True)
        )
        if x_probe.shape[1] < tab_dim:
            pad_c = torch.zeros((x_probe.shape[0], tab_dim - x_probe.shape[1]), dtype=torch.float32)
            x_probe = torch.cat([x_probe, pad_c], dim=1)
        g_pred = torch.linspace(-0.05, 0.05, x_probe.shape[0], dtype=torch.float32)
        g_leaf = torch.zeros((x_probe.shape[0], 8), dtype=torch.float32)
        with torch.no_grad():
            y_step0 = res_model(x_probe, gbdt_oof_pred=g_pred, gbdt_leaf_embedding=g_leaf)
        sz_diff = float(torch.max(torch.abs(y_step0 - g_pred)).item())
        checks.append(
            Rung1EngineeringCheckResult(
                check_id="CHK_06_SINGLE_ZERO_W_OUT_IDENTITY",
                passed=(sz_diff == 0.0),
                metric_value=sz_diff,
                detail=f"step-0 Single-Zero W_out=0 max abs diff vs GBDT anchor={sz_diff:.3e}",
            )
        )

        # CHK_07: enabled=False == exact 0.000e+00 on real B1 DifferentiableObliviousTreeBranch
        tree_off = DifferentiableObliviousTreeBranch(
            ObliviousTreeBranchConfig(
                hidden_dim=16,
                tabular_dim=tab_dim,
                gbdt_pred_dim=1,
                gbdt_leaf_dim=8,
                n_trees=4,
                tree_depth=3,
                tree_out_dim=8,
                enabled=False,
                init_seed=42,
            )
        )
        _assert_module_pure_fp32(tree_off, "DifferentiableObliviousTreeBranch(disabled)")
        h_in = torch.ones((x_probe.shape[0], 16), dtype=torch.float32) * 0.25
        with torch.no_grad():
            h_out = tree_off(
                h_in,
                tabular_features=x_probe,
                gbdt_oof_pred=g_pred,
                gbdt_leaf_embedding=g_leaf,
                return_aux=False,
            )
        if not isinstance(h_out, Tensor):
            raise TypeError(f"Expected Tensor h_out, got {type(h_out).__name__}")
        off_diff = float(torch.max(torch.abs(h_out - h_in)).item())
        checks.append(
            Rung1EngineeringCheckResult(
                check_id="CHK_07_ENABLED_FALSE_EXACT_ZERO",
                passed=(off_diff == 0.0),
                metric_value=off_diff,
                detail=f"enabled=False branch delta={off_diff:.3e}",
            )
        )

        # CHK_08: Strict 5-Family Closure (F1..F5 ONLY; F6 rejected fail-closed)
        f6_rejected = False
        try:
            assert_canonical_family_or_b1_control("F6", allow_b1=True)
        except ValueError:
            f6_rejected = True
        reg_fams = {a.family_id for a in self.registry.arms if a.bracket_id >= 1}
        fam_ok = bool(f6_rejected and reg_fams == set(CANONICAL_FIVE_FAMILIES))
        checks.append(
            Rung1EngineeringCheckResult(
                check_id="CHK_08_FIVE_FAMILY_CLOSURE",
                passed=fam_ok,
                metric_value=float(len(reg_fams)),
                detail="registry strictly closed to F1..F5 (+ B1 Bracket 0); F6 probe rejected",
            )
        )

        # CHK_09: Non-Vacuous ERA_ABSENT (-1) Mask Honesty (main + B9 + negative self-probe!)
        abs_max = 0.0
        n_abs_checked = 0
        for sl in store._slabs:
            abs_cells = sl.feature_presence_i8 == ERA_ABSENT
            if bool(np.any(abs_cells)):
                n_abs_checked += int(np.sum(abs_cells))
                abs_max = max(abs_max, float(np.max(np.abs(sl.features_fp32[abs_cells]))))
            if sl.b9_features_fp32 is not None and sl.b9_presence_i8 is not None:
                b9_abs = sl.b9_presence_i8 == ERA_ABSENT
                if bool(np.any(b9_abs)):
                    n_abs_checked += int(np.sum(b9_abs))
                    abs_max = max(abs_max, float(np.max(np.abs(sl.b9_features_fp32[b9_abs]))))
        # Negative self-probe guarantees non-vacuousness even when store has zero ERA_ABSENT cells!
        # Must bind store.dataset_id so pre-2000 DATASET_1926_UNIFIED timestamps pass Mode A range!
        era_probe_rejected = False
        try:
            probe_store = ZeroCopySessionStore(store.dataset_id, data_mode=DataMode.MODE_A_PRE2024)
            probe_store.append_session_arrays(
                features=np.ones((2, 2), dtype=np.float32),
                asset_uid=np.array([1, 2], dtype=np.int64),
                market_id=np.full(2, int(MarketId.US_EQ), dtype=np.int64),
                instrument_type=np.full(2, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64),
                session_id=np.zeros(2, dtype=np.int64),
                decision_ts_ns=np.full(2, latest_ts_for, dtype=np.int64),
                feature_presence_i8=np.full((2, 2), np.int8(ERA_ABSENT), dtype=np.int8),
            )
        except ValueError as exc:
            era_probe_rejected = "ERA_ABSENT_NONZERO_VIOLATION" in str(exc)
        chk9_ok = bool(abs_max == 0.0 and era_probe_rejected)
        checks.append(
            Rung1EngineeringCheckResult(
                check_id="CHK_09_ERA_ABSENT_MASK_HONESTY",
                passed=chk9_ok,
                metric_value=abs_max,
                detail=(
                    f"ERA_ABSENT (-1) max abs value={abs_max:.3e} across {n_abs_checked} cells "
                    f"(incl. B9); nonzero probe rejected={era_probe_rejected}"
                ),
            )
        )

        # CHK_10 & CHK_11: All 45 B7 Metrics + All 9 Robustness Protocols Execute Cleanly
        metrics_45, rob9 = evaluate_nine_robustness_protocols(
            engine=self.metrics_engine,
            pred=pred_a,
            y=y_a,
            bounds=panel_bounds,
            aid=panel_aid,
            market=panel_market,
            day=panel_day,
            vol=panel_vol,
            adv=panel_adv,
            exp=panel_exp,
            q=panel_q,
            quantile_levels=panel_quantile_levels,
            fm8_partitions=parts_present,
            data_mode=DataMode.MODE_A_PRE2024,
        )
        checks.append(
            Rung1EngineeringCheckResult(
                check_id="CHK_10_45_METRICS_CLEAN_EXECUTION",
                passed=rob9.oos_45_metrics_finite_or_explained,
                metric_value=float(len(metrics_45)),
                detail=f"{len(metrics_45)}/45 canonical B7 metrics evaluated cleanly",
            )
        )
        checks.append(
            Rung1EngineeringCheckResult(
                check_id="CHK_11_9_ROBUSTNESS_PROTOCOLS_CLEAN",
                passed=rob9.all_protocols_clean,
                metric_value=float(len(rob9.protocols_executed)),
                detail=f"{len(rob9.protocols_executed)}/9 robustness protocols executed cleanly",
            )
        )

        # CHK_12: Non-Vacuous Bit-Exact FP32 Checkpoint Round-Trip
        # Perturb readout/w_out weights non-zero so pre-load output genuinely differs from reloaded!
        ckpt_model = TabularNeuralResidualModel(
            tabular_dim=tab_dim,
            hidden_dim=16,
            gbdt_pred_dim=1,
            gbdt_leaf_dim=8,
            n_trees=4,
            tree_depth=3,
            tree_out_dim=8,
            enable_tree_branch=True,
            use_gbdt_direct_skip=True,
            init_seed=42,
        )
        with torch.no_grad():
            for p_name, p_val in ckpt_model.named_parameters():
                if any(tok in p_name.lower() for tok in ("w_out", "readout", "out_proj", "head")):
                    p_val.fill_(0.175)
        with torch.no_grad():
            y_ckpt_ref = ckpt_model(x_probe, gbdt_oof_pred=g_pred, gbdt_leaf_embedding=g_leaf)
        buf = io.BytesIO()
        torch.save(ckpt_model.state_dict(), buf)
        buf.seek(0)
        reloaded = TabularNeuralResidualModel(
            tabular_dim=tab_dim,
            hidden_dim=16,
            gbdt_pred_dim=1,
            gbdt_leaf_dim=8,
            n_trees=4,
            tree_depth=3,
            tree_out_dim=8,
            enable_tree_branch=True,
            use_gbdt_direct_skip=True,
            init_seed=999,  # intentionally different seed + unperturbed W_out=0 before reload!
        )
        with torch.no_grad():
            y_before_load = reloaded(x_probe, gbdt_oof_pred=g_pred, gbdt_leaf_embedding=g_leaf)
        pre_out_diff = float(torch.max(torch.abs(y_before_load - y_ckpt_ref)).item())
        pre_param_diff = max(
            float(torch.max(torch.abs(p1 - p2)).item())
            for p1, p2 in zip(ckpt_model.parameters(), reloaded.parameters(), strict=True)
        )
        reloaded.load_state_dict(torch.load(buf, map_location="cpu", weights_only=True))
        _assert_module_pure_fp32(reloaded, "reloaded_model")
        with torch.no_grad():
            y_rt = reloaded(x_probe, gbdt_oof_pred=g_pred, gbdt_leaf_embedding=g_leaf)
        rt_out_diff = float(torch.max(torch.abs(y_rt - y_ckpt_ref)).item())
        rt_param_diff = max(
            float(torch.max(torch.abs(p1 - p2)).item())
            for p1, p2 in zip(ckpt_model.parameters(), reloaded.parameters(), strict=True)
        )
        rt_non_vacuous = pre_out_diff > 1e-4 and pre_param_diff > 1e-4
        rt_passed = bool(rt_non_vacuous and rt_out_diff == 0.0 and rt_param_diff == 0.0)
        checks.append(
            Rung1EngineeringCheckResult(
                check_id="CHK_12_CHECKPOINT_ROUNDTRIP_BIT_EXACT",
                passed=rt_passed,
                metric_value=max(rt_out_diff, rt_param_diff),
                detail=(
                    f"non-vacuous FP32 round-trip: pre_out_diff={pre_out_diff:.3e}, "
                    f"post_out_diff={rt_out_diff:.3e}, post_param_diff={rt_param_diff:.3e}"
                ),
            )
        )

        # Exact Statistical Power Ceiling Documentation (T ~ 252 sessions)
        mkt_id = coerce_market_id(panel_market)
        ppy = 365.0 if mkt_id == MarketId.CRYPTO_24X7 else 252.0
        skew_ref, kurt_ref = -0.6, 6.5
        sr_period_1 = 1.0 / math.sqrt(ppy)
        se_period = math.sqrt(
            (1.0 - skew_ref * sr_period_1 + ((kurt_ref - 1.0) / 4.0) * sr_period_1 * sr_period_1)
            / float(max(n_sess - 1, 1))
        )
        se_ann = se_period * math.sqrt(ppy)
        z95 = float(stats.norm.ppf(0.95))
        req_psr = z95 * se_ann
        # Expected null max SR at K=44 under sr_std=0.35 (annualized)
        dsr_ref = dsr_ls(
            observed_sr=sr_period_1,
            n_trials=self.registry.k_trials,
            n_obs=max(n_sess, 3),
            sr_std=0.35 / math.sqrt(ppy),
            skew=skew_ref,
            kurtosis=kurt_ref,
        )
        req_dsr = float(dsr_ref.sr_star_blp * math.sqrt(ppy) + z95 * se_ann)
        ltt_inst = (
            int(InstrumentType.CRYPTO_PERP)
            if mkt_id == MarketId.CRYPTO_24X7
            else (
                int(InstrumentType.SINGLE_STOCK_CN)
                if mkt_id == MarketId.CN_A
                else int(InstrumentType.SINGLE_STOCK_US)
            )
        )
        ltt_cell = compute_calendar_block_power(
            market=mkt_id,
            fm8_code=int(mkt_id) * FM8_INSTRUMENT_STRIDE + ltt_inst,
            horizon_code="H_O2O",
            n_cal_sessions=n_sess,
            embargo_sessions=5,
            alpha=0.05,
            delta=0.05,
            n_thresholds_bonferroni=1,
            n_active_bets=n_sess,
            empirical_risk=0.0,
        )
        power_ceiling = Rung1PowerCeiling(
            n_sessions=n_sess,
            assumed_skew=skew_ref,
            assumed_kurtosis=kurt_ref,
            annualized_sharpe_se_at_sr1=round(se_ann, 6),
            required_sr_ann_for_psr_95=round(req_psr, 6),
            required_sr_ann_for_dsr_95_at_k44=round(req_dsr, 6),
            ltt_blocks_available=ltt_cell.blocks_available,
            ltt_blocks_required=ltt_cell.blocks_required,
            ltt_sessions_needed_min=ltt_cell.sessions_needed_min,
            ltt_daily_certifiable=ltt_cell.certified,
            reason=(
                f"T={n_sess} sessions has SE_ann(SR)={se_ann:.3f}, requires SR>={req_dsr:.3f} "
                f"for DSR>=0.95 at K={self.registry.k_trials}, and has only "
                f"{ltt_cell.blocks_available}/{ltt_cell.blocks_required} LTT blocks "
                f"(needs >= {ltt_cell.sessions_needed_min} sessions) -> "
                "scientific_selection_permitted=False!"
            ),
        )

        n_passed = sum(1 for c in checks if c.passed)
        all_passed = n_passed == len(CANONICAL_RUNG1_CHECK_IDS)
        rung1_digest = _canonical_sha256(
            {
                "schema_version": SCHEMA_VERSION,
                "registry_digest": self.registry.registry_digest,
                "hardware_target": hw_clean.profile_id,
                "data_mode": DataMode.MODE_A_PRE2024.name,
                "n_sessions": n_sess,
                "rung1_passed": all_passed,
                "scientific_selection_permitted": False,
                "checks": [
                    {
                        "check_id": c.check_id,
                        "passed": c.passed,
                        "metric_value": c.metric_value,
                    }
                    for c in checks
                ],
            }
        )
        report = Rung1Report(
            hardware_target=hw_clean.profile_id,
            data_mode=DataMode.MODE_A_PRE2024.name,
            n_sessions=n_sess,
            checks=tuple(checks),
            n_checks_passed=n_passed,
            n_checks_total=len(checks),
            rung1_passed=all_passed,
            power_ceiling=power_ceiling,
            metrics_45_count=len(metrics_45),
            robustness_9_clean=rob9.all_protocols_clean,
            scientific_selection_permitted=False,
            mode_b_sealed=True,
            precision_policy=STRICT_FP32_PRECISION_POLICY,
            rung1_digest=rung1_digest,
        )
        self._rung1_report = report
        return report

    def run_rung2_tournament(
        self,
        *,
        arm_inputs: Sequence[ArmTournamentInput],
        config: Rung2StatisticalConfig | None = None,
        require_all_preregistered_arms: bool = True,
        reported_k_override: int | None = None,
    ) -> Rung2SelectionVerdict:
        """Run Rung-2 Multi-Regime Mode A Tournament (`T >= 1000`, exact `K` DSR/PBO/SPA/MCS)."""
        self.mode_b_gate.assert_training_allowed("Rung 2 tournament")
        # Assert #1934 pure IEEE FP32 policy BEFORE enforcing runtime flags (never hide TF32!)
        assert_pure_ieee_fp32_policy(self.precision_policy, check_torch_runtime=True)
        enforce_pure_ieee_fp32_runtime()

        if self._rung1_report is None or not self._rung1_report.rung1_passed:
            raise RuntimeError(
                "RUNG1_GATE_NOT_PASSED: Rung 2 cannot execute until all 12 Rung-1 deterministic "
                "engineering checks pass!"
            )

        cfg = Rung2StatisticalConfig() if config is None else config
        if len(self.seeds) < cfg.min_required_seeds:
            raise ValueError(
                f"RUNG2_INSUFFICIENT_SEEDS: orchestrator configured with {len(self.seeds)} seeds, "
                f"requires >= {cfg.min_required_seeds} seeds!"
            )
        expected_seed_set = set(self.seeds)
        req_all_b = _require_strict_bool(
            require_all_preregistered_arms, "require_all_preregistered_arms"
        )
        if not arm_inputs:
            raise ValueError("arm_inputs must be non-empty")

        # Validate every submitted arm against registry & enforce Mode A + origin/label causality
        inputs_by_id: dict[str, ArmTournamentInput] = {}
        n_sess_common: int | None = None
        for inp in arm_inputs:
            spec = self.registry.get(inp.arm_id)
            if inp.arm_id in inputs_by_id:
                raise TrialLedgerViolationError(
                    f"DUPLICATE_ARM_SUBMISSION: arm_id={inp.arm_id!r} submitted twice"
                )
            _assert_mode_a_epoch_days(
                inp.day, data_mode=DataMode.MODE_A_PRE2024, name=f"{inp.arm_id}.day"
            )
            min_day_ns = int(np.min(inp.day)) * _NS_PER_DAY
            max_day_ns = int(np.max(inp.day)) * _NS_PER_DAY

            # Unconditionally validate ALL provided timestamps against Mode A (< 2024-01-01Z)!
            checked_ts: dict[str, int | None] = {}
            for ts_name, ts_val in (
                ("origin_cutoff_ts_ns", inp.origin_cutoff_ts_ns),
                ("min_eval_decision_ts_ns", inp.min_eval_decision_ts_ns),
                ("max_eval_decision_ts_ns", inp.max_eval_decision_ts_ns),
                ("max_label_avail_ts_ns", inp.max_label_avail_ts_ns),
                ("max_public_avail_ts_ns", inp.max_public_avail_ts_ns),
            ):
                if ts_val is not None:
                    iv = _require_strict_int(
                        ts_val,
                        f"{inp.arm_id}.{ts_name}",
                        min_value=EARLIEST_VALID_TS_NS,
                        max_value=INT64_MAX - 1,
                    )
                    enforce_mode_a_timestamps(
                        DataMode.MODE_A_PRE2024,
                        decision_ts_ns=np.array([iv], dtype=np.int64),
                    )
                    checked_ts[ts_name] = iv
                else:
                    checked_ts[ts_name] = None

            orig_ts = checked_ts["origin_cutoff_ts_ns"]
            min_ev_ts = checked_ts["min_eval_decision_ts_ns"]
            max_ev_ts = checked_ts["max_eval_decision_ts_ns"]
            if min_ev_ts is not None and max_ev_ts is not None and min_ev_ts > max_ev_ts:
                raise ValueError(
                    f"INVALID_EVAL_WINDOW: {inp.arm_id} min_eval_decision_ts_ns={min_ev_ts} "
                    f"> max_eval_decision_ts_ns={max_ev_ts}"
                )
            if orig_ts is not None and min_ev_ts is not None and orig_ts > min_ev_ts:
                raise ValueError(
                    f"BACKWARD_ORIGIN_LEAKAGE: {inp.arm_id} origin_cutoff_ts_ns="
                    f"{orig_ts} > min_eval_decision_ts_ns={min_ev_ts}!"
                )
            if orig_ts is not None and orig_ts > min_day_ns + _NS_PER_DAY - 1:
                raise ValueError(
                    f"BACKWARD_ORIGIN_LEAKAGE: {inp.arm_id} origin_cutoff_ts_ns={orig_ts} "
                    f"exceeds earliest panel day timestamp {min_day_ns}!"
                )
            if min_ev_ts is not None and min_ev_ts > min_day_ns + _NS_PER_DAY - 1:
                raise ValueError(
                    f"EVAL_TIMESTAMP_DAY_MISMATCH: {inp.arm_id} min_eval_decision_ts_ns="
                    f"{min_ev_ts} > earliest panel day {min_day_ns}"
                )
            if max_ev_ts is not None and max_ev_ts < max_day_ns:
                raise ValueError(
                    f"EVAL_TIMESTAMP_DAY_MISMATCH: {inp.arm_id} max_eval_decision_ts_ns="
                    f"{max_ev_ts} < latest panel day {max_day_ns}"
                )

            t_arm = len(inp.bounds)
            if t_arm < cfg.min_sessions:
                raise ValueError(
                    f"RUNG2_INSUFFICIENT_SESSIONS: {inp.arm_id} has T={t_arm} < "
                    f"min_sessions={cfg.min_sessions}"
                )
            if n_sess_common is None:
                n_sess_common = t_arm
            elif t_arm != n_sess_common:
                raise ValueError(
                    f"SESSION_LENGTH_MISMATCH: {inp.arm_id} has T={t_arm} != {n_sess_common}"
                )
            # Enforce exact multi-seed equality against self.seeds (blocks 1-seed cherry-picking!)
            if not inp.net_returns_1x_by_seed or not inp.net_returns_2x_by_seed:
                raise ValueError(f"{inp.arm_id} must supply seed returns for 1x and 2x costs")
            s1_keys = {
                _require_strict_int(k, f"{inp.arm_id}.seed_1x") for k in inp.net_returns_1x_by_seed
            }
            s2_keys = {
                _require_strict_int(k, f"{inp.arm_id}.seed_2x") for k in inp.net_returns_2x_by_seed
            }
            if s1_keys != expected_seed_set or s2_keys != expected_seed_set:
                raise ValueError(
                    f"SEED_SET_MISMATCH: {inp.arm_id} must supply exact seeds "
                    f"{sorted(expected_seed_set)}, got 1x={sorted(s1_keys)}, 2x={sorted(s2_keys)}"
                )
            for s_k, r_v in inp.net_returns_1x_by_seed.items():
                arr_r = _validate_module_dtype_and_array(r_v, f"{inp.arm_id}.r1x[s={s_k}]", ndim=1)
                if arr_r.shape[0] != t_arm or not bool(np.all(np.isfinite(arr_r))):
                    raise ValueError(f"Invalid 1x return vector for {inp.arm_id} seed={s_k}")
            for s_k, r_v in inp.net_returns_2x_by_seed.items():
                arr_r = _validate_module_dtype_and_array(r_v, f"{inp.arm_id}.r2x[s={s_k}]", ndim=1)
                if arr_r.shape[0] != t_arm or not bool(np.all(np.isfinite(arr_r))):
                    raise ValueError(f"Invalid 2x return vector for {inp.arm_id} seed={s_k}")
            # Ensure family_id matches registry (strict 5-family closure + B1)
            assert_canonical_family_or_b1_control(spec.family_id, allow_b1=(spec.bracket_id == 0))
            inputs_by_id[inp.arm_id] = inp

        if n_sess_common is None:
            raise ValueError("No arm inputs provided; n_sess_common is undefined")
        if req_all_b:
            missing = [aid for aid in self.registry.arm_ids if aid not in inputs_by_id]
            if missing:
                raise TrialLedgerViolationError(
                    f"INCOMPLETE_PREREGISTERED_TOURNAMENT: missing {len(missing)}/"
                    f"{self.registry.k_trials} pre-registered arms (first 5: {missing[:5]}) — "
                    "silent omission is forbidden!"
                )
        if "B1_ARM_A" not in inputs_by_id or "B1_ARM_B" not in inputs_by_id:
            raise TrialLedgerViolationError(
                "B1_TABULAR_FLOOR_REQUIRED: both B1_ARM_A and B1_ARM_B must be evaluated in Rung 2"
            )

        # Deterministic ordering matching registry order
        ordered_ids = [aid for aid in self.registry.arm_ids if aid in inputs_by_id]
        n_eval = len(ordered_ids)

        # Build full T x M seed-averaged 1x & 2x return matrices and log every arm into TrialLedger
        fresh_ledger = TrialLedger(self.registry)
        ret_1x_mat = np.empty((n_sess_common, n_eval), dtype=np.float64)
        ret_2x_mat = np.empty((n_sess_common, n_eval), dtype=np.float64)
        per_arm_seed_sr1: dict[str, dict[int, float]] = {}
        per_arm_seed_sr2: dict[str, dict[int, float]] = {}
        per_arm_ppy: dict[str, float] = {}

        for col_i, aid in enumerate(ordered_ids):
            inp = inputs_by_id[aid]
            mkt = coerce_market_id(inp.market)
            ppy = 365.0 if mkt == MarketId.CRYPTO_24X7 else 252.0
            per_arm_ppy[aid] = ppy
            seed_keys = list(self.seeds)
            s1_stack = np.stack(
                [np.asarray(inp.net_returns_1x_by_seed[s], dtype=np.float64) for s in seed_keys],
                axis=0,
            )
            s2_stack = np.stack(
                [np.asarray(inp.net_returns_2x_by_seed[s], dtype=np.float64) for s in seed_keys],
                axis=0,
            )
            r1_mean = np.mean(s1_stack, axis=0)
            r2_mean = np.mean(s2_stack, axis=0)
            ret_1x_mat[:, col_i] = r1_mean
            ret_2x_mat[:, col_i] = r2_mean
            per_arm_seed_sr1[aid] = {
                s_val: float(lo_2002_sharpe(s1_stack[k], q=int(ppy)).sharpe_lo_hac)
                for k, s_val in enumerate(seed_keys)
            }
            per_arm_seed_sr2[aid] = {
                s_val: float(lo_2002_sharpe(s2_stack[k], q=int(ppy)).sharpe_lo_hac)
                for k, s_val in enumerate(seed_keys)
            }
            fresh_ledger.record_trial(
                arm_id=aid,
                seeds=seed_keys,
                net_returns_1x=r1_mean,
                net_returns_2x=r2_mean,
                status="EVALUATED",
            )

        # Enforce honest K denominator (NEVER shrinks below preregistered K=44!)
        k_honest = fresh_ledger.effective_k_denominator
        if reported_k_override is not None:
            k_honest = fresh_ledger.assert_honest_k_denominator(reported_k_override)
        self.ledger = fresh_ledger

        # 1. Exact per-arm B7 45 Metrics + 9 Robustness Protocols + per-session CRPS_mix matrix
        b1_prelim_sr2: dict[str, float] = {}
        for b1_id in ("B1_ARM_A", "B1_ARM_B"):
            col_b1 = ordered_ids.index(b1_id)
            b1_prelim_sr2[b1_id] = float(
                lo_2002_sharpe(ret_2x_mat[:, col_b1], q=int(per_arm_ppy[b1_id])).sharpe_lo_hac
            )
        b1_best_prelim_sr2 = max(b1_prelim_sr2.values())

        metrics_by_arm: dict[str, dict[str, MetricEvaluationRecord]] = {}
        rob9_by_arm: dict[str, NineRobustnessReport] = {}
        crps_by_arm: dict[str, float] = {}
        mpiw_90_by_arm: dict[str, float | None] = {}
        crps_mat = np.empty((n_sess_common, n_eval), dtype=np.float64)

        for col_i, aid in enumerate(ordered_ids):
            inp = inputs_by_id[aid]
            # Defensive re-validation of Stage-4 RL & interval scalars against post-init tampering
            _require_finite_float(inp.turnover_mean, f"{aid}.turnover_mean", min_value=0.0)
            _require_finite_float(inp.max_drawdown, f"{aid}.max_drawdown", min_value=0.0)
            _require_finite_float(inp.sim_shortfall_bps, f"{aid}.sim_shortfall_bps", min_value=0.0)
            q_checked_f64: np.ndarray | None = None
            taus_checked_f64: np.ndarray | None = None
            if (inp.q is None) != (inp.quantile_levels is None):
                raise ValueError(
                    f"QUANTILE_SPEC_INCOMPLETE: {aid} must provide both q and quantile_levels "
                    "together or omit both"
                )
            if inp.q is not None and inp.quantile_levels is not None:
                q_arr = _validate_module_dtype_and_array(inp.q, f"{aid}.q", ndim=2)
                taus_raw = (
                    inp.quantile_levels
                    if isinstance(inp.quantile_levels, (np.ndarray, Tensor))
                    else np.asarray(inp.quantile_levels, dtype=np.float64)
                )
                taus_arr = _validate_module_dtype_and_array(
                    taus_raw, f"{aid}.quantile_levels", ndim=1
                )
                y_len_arm = int(np.asarray(inp.y).shape[0])
                if q_arr.shape[0] != y_len_arm or q_arr.shape[1] != taus_arr.shape[0]:
                    raise ValueError(
                        f"QUANTILE_SHAPE_MISMATCH: {aid}.q shape {q_arr.shape} incompatible with "
                        f"y rows={y_len_arm}, quantile_levels={taus_arr.shape}"
                    )
                if not bool(np.all(np.isfinite(q_arr))):
                    raise ValueError(f"NON_FINITE_QUANTILES: {aid}.q contains NaN or Inf")
                if not bool(np.all(np.isfinite(taus_arr))) or bool(
                    np.any((taus_arr <= 0.0) | (taus_arr >= 1.0))
                ):
                    raise ValueError(
                        f"INVALID_QUANTILE_LEVELS: {aid}.quantile_levels must be finite in (0, 1)"
                    )
                q_checked_f64 = q_arr.astype(np.float64, copy=False)
                taus_checked_f64 = taus_arr.astype(np.float64, copy=False)
            m45, r9 = evaluate_nine_robustness_protocols(
                engine=self.metrics_engine,
                pred=inp.pred,
                y=inp.y,
                bounds=inp.bounds,
                aid=inp.aid,
                market=inp.market,
                day=inp.day,
                vol=inp.vol,
                adv=inp.adv,
                exp=inp.exp,
                q=inp.q,
                quantile_levels=inp.quantile_levels,
                fm8_partitions=inp.fm8_partitions,
                control_sharpe_2x=b1_best_prelim_sr2,
                seed_sharpes_1x=[per_arm_seed_sr1[aid][s] for s in self.seeds],
                data_mode=DataMode.MODE_A_PRE2024,
                perturbation_seed=cfg.seed + col_i,
            )
            metrics_by_arm[aid] = m45
            rob9_by_arm[aid] = r9
            mpiw_90_by_arm[aid] = (
                _require_finite_float(inp.mpiw_90, f"{aid}.mpiw_90", min_value=0.0)
                if inp.mpiw_90 is not None
                else _compute_mpiw_90_from_quantiles(inp.q, inp.quantile_levels)
            )
            if inp.crps_by_session is not None:
                c_arr = _validate_module_dtype_and_array(
                    inp.crps_by_session, f"{aid}.crps_by_session", ndim=1
                ).astype(np.float64, copy=False)
                if c_arr.shape[0] != n_sess_common or not bool(np.all(np.isfinite(c_arr))):
                    raise ValueError(f"Invalid crps_by_session for {aid}")
                crps_mat[:, col_i] = c_arr
                crps_val = float(np.mean(c_arr))
            elif q_checked_f64 is not None and taus_checked_f64 is not None:
                y_a_arm = _validate_module_dtype_and_array(inp.y, f"{aid}.y", ndim=1).astype(
                    np.float64, copy=False
                )
                if not bool(np.all(np.isfinite(y_a_arm))):
                    raise ValueError(f"NON_FINITE_TARGETS: {aid}.y contains NaN or Inf")
                c_sess_arr = np.empty(n_sess_common, dtype=np.float64)
                for s_i, (lo, hi) in enumerate(inp.bounds):
                    if hi <= lo:
                        raise ValueError(
                            f"EMPTY_SESSION_BOUNDS: {aid}.bounds[{s_i}]=({lo}, {hi}) has hi <= lo"
                        )
                    diff_q = y_a_arm[lo:hi, None] - q_checked_f64[lo:hi]
                    pin = np.maximum(
                        taus_checked_f64[None, :] * diff_q,
                        (taus_checked_f64[None, :] - 1.0) * diff_q,
                    )
                    c_sess_arr[s_i] = float(2.0 * np.mean(pin))
                if not bool(np.all(np.isfinite(c_sess_arr))):
                    raise ValueError(f"NON_FINITE_CRPS_BY_SESSION: {aid} produced NaN/Inf CRPS")
                crps_mat[:, col_i] = c_sess_arr
                crps_val = float(np.mean(c_sess_arr))
            else:
                crps_m = _metric_float_or_none(m45, "crps")
                mae_m = _metric_float_or_none(m45, "mae")
                crps_val = crps_m if crps_m is not None else (0.01 if mae_m is None else mae_m)
                crps_mat[:, col_i] = crps_val
            crps_by_arm[aid] = crps_val

        # Identify B1 floor winner (best of B1_ARM_A, B1_ARM_B on 2x Sharpe and best on CRPS_mix)
        b1_a_idx = ordered_ids.index("B1_ARM_A")
        b1_b_idx = ordered_ids.index("B1_ARM_B")
        b1_a_sr2 = b1_prelim_sr2["B1_ARM_A"]
        b1_b_sr2 = b1_prelim_sr2["B1_ARM_B"]
        b1_floor_id = "B1_ARM_B" if b1_b_sr2 >= b1_a_sr2 else "B1_ARM_A"
        b1_floor_col = b1_b_idx if b1_floor_id == "B1_ARM_B" else b1_a_idx
        b1_floor_sr2 = max(b1_a_sr2, b1_b_sr2)
        b1_crps_col = b1_b_idx if crps_by_arm["B1_ARM_B"] <= crps_by_arm["B1_ARM_A"] else b1_a_idx
        b1_floor_crps = min(crps_by_arm["B1_ARM_A"], crps_by_arm["B1_ARM_B"])

        # 2. Exact K-Adjusted DSR (Conservative min(dsr_ls, dsr_blp) + SE-floored sr_std + Boot)
        corr = _scale_safe_corrcoef_fp64(ret_1x_mat)
        k_eff = float(effective_trials_from_correlation(corr))
        if n_eval < k_honest:
            k_eff = min(float(k_honest), max(k_eff, float(k_honest) * (k_eff / float(n_eval))))

        per_period_sr1 = _sharpe_col_fp64(ret_1x_mat)
        per_period_sr2 = _sharpe_col_fp64(ret_2x_mat)
        # Floor cross-sectional sr_std by median per-period Sharpe sampling SE so clustered arms
        # can NEVER shrink the multiple-testing null hurdle below estimation noise!
        sr1_se_floor = float(np.median([sharpe_hac_se(ret_1x_mat[:, j]) for j in range(n_eval)]))
        sr2_se_floor = float(np.median([sharpe_hac_se(ret_2x_mat[:, j]) for j in range(n_eval)]))
        sr1_std = max(float(np.std(per_period_sr1, ddof=1)), sr1_se_floor, 1e-4)
        sr2_std = max(float(np.std(per_period_sr2, ddof=1)), sr2_se_floor, 1e-4)

        dsr_dep_1x = dsr_dependent_bootstrap(
            ret_1x_mat,
            block_length=cfg.block_length,
            n_bootstrap=cfg.n_bootstrap,
            seed=cfg.seed,
            studentized=True,
            enforce_cert_floor=False,
        )

        # 3. Exact Embargoed CSCV PBO over full T x M 2x-cost return matrix
        cscv_res = compute_cscv_pbo_fp64(
            ret_2x_mat,
            n_blocks=cfg.cscv_blocks,
            embargo_sessions=cfg.cscv_embargo_sessions,
        )

        # 4. Exact Hansen SPA & Romano-Wolf StepM vs B1 Floor on BOTH 2x Returns AND -CRPS_mix
        diff_vs_b1_2x = ret_2x_mat - ret_2x_mat[:, b1_floor_col : b1_floor_col + 1]
        spa_all = hansen_spa_test(
            diff_vs_b1_2x,
            block_length=cfg.block_length,
            n_bootstrap=cfg.n_bootstrap,
            seed=cfg.seed,
            studentized=True,
        )
        rw_all = romano_wolf_stepm(
            diff_vs_b1_2x,
            alpha=cfg.rw_alpha,
            block_length=cfg.block_length,
            n_bootstrap=cfg.n_bootstrap,
            seed=cfg.seed,
            studentized=True,
        )

        # Dual-metric SPA & Romano-Wolf on -CRPS_mix improvement over B1 CRPS floor
        diff_vs_b1_neg_crps = (-crps_mat) - (-crps_mat[:, b1_crps_col : b1_crps_col + 1])
        crps_rw_pvals: dict[int, float] = {}
        stoch_crps_cols = [
            j
            for j in range(n_eval)
            if j not in (b1_a_idx, b1_b_idx) and float(np.std(diff_vs_b1_neg_crps[:, j])) > 1e-12
        ]
        if stoch_crps_cols:
            rw_crps = romano_wolf_stepm(
                diff_vs_b1_neg_crps[:, stoch_crps_cols],
                alpha=cfg.rw_alpha,
                block_length=cfg.block_length,
                n_bootstrap=min(cfg.n_bootstrap, 500),
                seed=cfg.seed + 700,
                studentized=True,
            )
            for pos_c, col_c in enumerate(stoch_crps_cols):
                crps_rw_pvals[col_c] = float(rw_crps.adjusted_p_values[pos_c])
        for j in range(n_eval):
            if j in (b1_a_idx, b1_b_idx):
                crps_rw_pvals[j] = 1.0
            elif j not in crps_rw_pvals:
                mu_d = float(np.mean(diff_vs_b1_neg_crps[:, j]))
                crps_rw_pvals[j] = 0.0 if mu_d > 1e-12 else 1.0

        # 5. Exact Hansen-Lunde-Nason Model Confidence Set (MCS 90%) on -ret_2x AND CRPS_mix
        mcs_included_set, mcs_pvals = _run_exact_mcs(
            -ret_2x_mat,
            alpha=cfg.mcs_alpha,
            block_length=cfg.block_length,
            replicates=min(cfg.n_bootstrap, 500),
            seed=cfg.seed,
        )
        # Per-bracket/per-family CRPS_mix MCS (§3.2 #4)
        mcs_crps_included: set[int] = set()
        mcs_crps_pvals: dict[int, float] = {}
        for fid_grp in CANONICAL_FIVE_FAMILIES:
            grp_cols = [b1_a_idx, b1_b_idx] + [
                idx_c
                for idx_c, aid_c in enumerate(ordered_ids)
                if self.registry.get(aid_c).bracket_id == 1
                and self.registry.get(aid_c).family_id == fid_grp
            ]
            if len(grp_cols) >= 2:
                inc_sub, p_sub = _run_exact_mcs(
                    crps_mat[:, grp_cols],
                    alpha=cfg.mcs_alpha,
                    block_length=cfg.block_length,
                    replicates=min(cfg.n_bootstrap, 500),
                    seed=cfg.seed + 900 + CANONICAL_FIVE_FAMILIES.index(fid_grp),
                )
                for loc_i, orig_col in enumerate(grp_cols):
                    if orig_col not in (b1_a_idx, b1_b_idx):
                        mcs_crps_pvals[orig_col] = p_sub.get(loc_i, 0.0)
                        if loc_i in inc_sub:
                            mcs_crps_included.add(orig_col)
        for brk_id in (2, 3, 4, 5):
            brk_cols = [
                idx_c
                for idx_c, aid_c in enumerate(ordered_ids)
                if self.registry.get(aid_c).bracket_id == brk_id
            ]
            if len(brk_cols) >= 1:
                grp_cols = [b1_crps_col, *brk_cols]
                inc_sub, p_sub = _run_exact_mcs(
                    crps_mat[:, grp_cols],
                    alpha=cfg.mcs_alpha,
                    block_length=cfg.block_length,
                    replicates=min(cfg.n_bootstrap, 500),
                    seed=cfg.seed + 950 + brk_id,
                )
                for loc_i, orig_col in enumerate(grp_cols):
                    if orig_col != b1_crps_col:
                        mcs_crps_pvals[orig_col] = p_sub.get(loc_i, 0.0)
                        if loc_i in inc_sub:
                            mcs_crps_included.add(orig_col)

        # 6. Per-Arm Scorecards & Zero-Ego Kill Criteria Evaluation (§3.2 & §4.2)
        records_map: dict[str, ArmEvaluationRecord] = {}
        kills_list: list[ArmKillAction] = []

        # Helper to compute per-arm DSR-LS & BLP
        def _arm_dsr_pair(col_idx: int, mat: np.ndarray, sr_std_val: float) -> DSRLSResult:
            r_col = mat[:, col_idx]
            sr_p = float(_sharpe_col_fp64(r_col[:, None])[0])
            sd_c = float(np.std(r_col, ddof=1))
            if sd_c > 1e-12:
                z = (r_col - float(np.mean(r_col))) / sd_c
                sk = float(np.clip(np.mean(z**3), -3.0, 3.0))
                ku = float(np.clip(np.mean(z**4), 1.5, 25.0))
            else:
                sk, ku = 0.0, 3.0
            return dsr_ls(
                observed_sr=sr_p,
                n_trials=k_honest,
                n_obs=n_sess_common,
                sr_std=sr_std_val,
                skew=sk,
                kurtosis=ku,
                effective_trials=k_eff,
            )

        # Pre-compute per-arm Lo-HAC 2x Sharpe using EACH arm's own market ppy (P1-9 fix!)
        lo_sr1_by_arm: dict[str, float] = {}
        lo_sr2_by_arm: dict[str, float] = {}
        for col_i, aid in enumerate(ordered_ids):
            ppy_arm = per_arm_ppy[aid]
            lo_sr1_by_arm[aid] = float(
                lo_2002_sharpe(ret_1x_mat[:, col_i], q=int(ppy_arm)).sharpe_lo_hac
            )
            lo_sr2_by_arm[aid] = float(
                lo_2002_sharpe(ret_2x_mat[:, col_i], q=int(ppy_arm)).sharpe_lo_hac
            )

        for col_i, aid in enumerate(ordered_ids):
            spec = self.registry.get(aid)
            inp = inputs_by_id[aid]
            sr1_lo = lo_sr1_by_arm[aid]
            sr2_lo = lo_sr2_by_arm[aid]
            dsr1 = _arm_dsr_pair(col_i, ret_1x_mat, sr1_std)
            dsr2 = _arm_dsr_pair(col_i, ret_2x_mat, sr2_std)

            if aid in ("B1_ARM_A", "B1_ARM_B"):
                spa_p_arm = 1.0
                rw_p_arm = 1.0
                spa_crps_p = 1.0
                rw_crps_p = 1.0
            else:
                spa_single = hansen_spa_test(
                    diff_vs_b1_2x[:, col_i : col_i + 1],
                    block_length=cfg.block_length,
                    n_bootstrap=min(cfg.n_bootstrap, 500),
                    seed=cfg.seed + col_i,
                    studentized=True,
                )
                spa_p_arm = float(spa_single.p_consistent)
                rw_p_arm = float(rw_all.adjusted_p_values[col_i])
                if float(np.std(diff_vs_b1_neg_crps[:, col_i])) > 1e-12:
                    spa_crps_res = hansen_spa_test(
                        diff_vs_b1_neg_crps[:, col_i : col_i + 1],
                        block_length=cfg.block_length,
                        n_bootstrap=min(cfg.n_bootstrap, 500),
                        seed=cfg.seed + 500 + col_i,
                        studentized=True,
                    )
                    spa_crps_p = float(spa_crps_res.p_consistent)
                else:
                    spa_crps_p = (
                        0.0 if float(np.mean(diff_vs_b1_neg_crps[:, col_i])) > 1e-12 else 1.0
                    )
                rw_crps_p = crps_rw_pvals[col_i]

            m45 = metrics_by_arm[aid]
            r9 = rob9_by_arm[aid]
            r_ic = _metric_float_or_none(m45, "rank_ic") or 0.0
            n_ic = _metric_float_or_none(m45, "neutralized_ic") or 0.0
            picp_90_v = _metric_float_or_none(m45, "picp_90")
            var05_cc_v = _metric_float_or_none(m45, "var05_cc_p")
            in_mcs_ret = col_i in mcs_included_set
            in_mcs_crps = (col_i in mcs_crps_included) if spec.bracket_id >= 1 else True
            in_mcs = bool(in_mcs_ret and in_mcs_crps)
            mcs_p = min(
                float(mcs_pvals.get(col_i, 0.0)),
                float(mcs_crps_pvals.get(col_i, 1.0)) if spec.bracket_id >= 1 else 1.0,
            )
            crps_arm = crps_by_arm[aid]

            kill_reasons: list[str] = []
            if spec.bracket_id >= 1:
                # Universal survival gates (§3.2 #1..#5 & §4.2): ALL thresholds enforced!
                if sr2_lo <= b1_floor_sr2:
                    kill_reasons.append(
                        f"FAIL_B1_FLOOR_SHARPE_2X: {sr2_lo:.4f} <= B1({b1_floor_sr2:.4f})"
                    )
                if sr2_lo < cfg.sharpe_2x_min:
                    kill_reasons.append(f"FAIL_MIN_SHARPE_2X: {sr2_lo:.4f} < {cfg.sharpe_2x_min}")
                if crps_arm >= b1_floor_crps * 1.0001 and not spec.is_zero_neural_trunk:
                    kill_reasons.append(
                        f"FAIL_B1_FLOOR_CRPS: {crps_arm:.6f} >= B1({b1_floor_crps:.6f})"
                    )
                # Conservative DSR: min(dsr_ls, dsr_blp) on 1x & 2x + dependent bootstrap p-value!
                if min(dsr1.dsr_ls, dsr1.dsr_blp_classic) < cfg.dsr_1x_min:
                    kill_reasons.append(
                        f"FAIL_DSR_1X: min(dsr_ls={dsr1.dsr_ls:.4f}, "
                        f"dsr_blp={dsr1.dsr_blp_classic:.4f}) < {cfg.dsr_1x_min}"
                    )
                if dsr_dep_1x.p_value > (1.0 - cfg.dsr_1x_min):
                    kill_reasons.append(
                        f"FAIL_DSR_DEPENDENT_BOOTSTRAP_1X: p={dsr_dep_1x.p_value:.4f} > "
                        f"{1.0 - cfg.dsr_1x_min:.4f}"
                    )
                if min(dsr2.dsr_ls, dsr2.dsr_blp_classic) < cfg.dsr_2x_min:
                    kill_reasons.append(
                        f"FAIL_DSR_2X: min(dsr_ls={dsr2.dsr_ls:.4f}, "
                        f"dsr_blp={dsr2.dsr_blp_classic:.4f}) < {cfg.dsr_2x_min}"
                    )
                if r9.breakeven_cost_multiplier < cfg.breakeven_cost_mult_min:
                    kill_reasons.append(
                        f"FAIL_BREAKEVEN_COST_MULT: {r9.breakeven_cost_multiplier:.4f} < "
                        f"{cfg.breakeven_cost_mult_min}"
                    )
                if r9.perturbation_gauss5pct_sharpe_retention < cfg.perturbation_retention_min:
                    kill_reasons.append(
                        f"FAIL_PERTURBATION_RETENTION: "
                        f"{r9.perturbation_gauss5pct_sharpe_retention:.4f} < "
                        f"{cfg.perturbation_retention_min}"
                    )
                if cscv_res.pbo >= cfg.pbo_max:
                    kill_reasons.append(f"FAIL_CSCV_PBO: pbo={cscv_res.pbo:.4f} >= {cfg.pbo_max}")
                if spa_p_arm >= cfg.spa_alpha or rw_p_arm >= cfg.rw_alpha:
                    kill_reasons.append(
                        f"FAIL_SPA_RW_VS_B1_2X: spa_p={spa_p_arm:.4f}, rw_p={rw_p_arm:.4f}"
                    )
                if not spec.is_zero_neural_trunk and (
                    spa_crps_p >= cfg.spa_alpha or rw_crps_p >= cfg.rw_alpha
                ):
                    kill_reasons.append(
                        f"FAIL_SPA_RW_VS_B1_CRPS: spa_p={spa_crps_p:.4f}, rw_p={rw_crps_p:.4f}"
                    )
                if not in_mcs_ret:
                    kill_reasons.append(
                        f"EXCLUDED_FROM_MCS_90_RET2X: mcs_p={mcs_pvals.get(col_i, 0.0):.4f}"
                    )
                if not in_mcs_crps:
                    kill_reasons.append(
                        f"EXCLUDED_FROM_MCS_90_CRPS: mcs_p={mcs_crps_pvals.get(col_i, 0.0):.4f}"
                    )
                if r9.seed_sharpe_1x_cv > cfg.seed_cv_max:
                    kill_reasons.append(
                        f"FAIL_SEED_STABILITY: cv={r9.seed_sharpe_1x_cv:.4f} > {cfg.seed_cv_max}"
                    )
                # §3.2 #5 B7 Quality Gates: neutralized_ic, picp_90, var05_cc_p
                if (
                    _metric_float_or_none(m45, "neutralized_ic") is not None
                    and r_ic > 0.0
                    and n_ic < cfg.neutralized_ic_retention_min * r_ic
                ):
                    kill_reasons.append(
                        f"FAIL_NEUTRALIZED_IC_RETENTION: {n_ic:.4f} < "
                        f"{cfg.neutralized_ic_retention_min:.2f}*{r_ic:.4f}"
                    )
                if picp_90_v is not None and not (cfg.picp_90_min <= picp_90_v <= cfg.picp_90_max):
                    kill_reasons.append(
                        f"FAIL_PICP_90_CALIBRATION: {picp_90_v:.4f} not in "
                        f"[{cfg.picp_90_min}, {cfg.picp_90_max}]"
                    )
                if var05_cc_v is not None and var05_cc_v < cfg.var05_cc_p_min:
                    kill_reasons.append(f"FAIL_VAR05_CC_P: {var05_cc_v:.4f} < {cfg.var05_cc_p_min}")

                # Stage-4 RL 6-Gate Kill Check (Bracket 4 vs RL-Arm A host across ALL exact seeds!)
                if spec.is_stage4_rl_arm and spec.control_reference_arm_id in inputs_by_id:
                    ctrl_id = spec.control_reference_arm_id
                    if ctrl_id is None:
                        raise RuntimeError(f"Missing control_reference_arm_id for {spec.arm_id!r}")
                    ctrl_inp = inputs_by_id[ctrl_id]
                    ctrl_crps = crps_by_arm[ctrl_id]
                    ctrl_s1 = per_arm_seed_sr1[ctrl_id]
                    ctrl_s2 = per_arm_seed_sr2[ctrl_id]
                    rl_s1 = per_arm_seed_sr1[aid]
                    rl_s2 = per_arm_seed_sr2[aid]
                    for s_val in self.seeds:
                        if rl_s1[s_val] <= ctrl_s1[s_val]:
                            kill_reasons.append(f"RL_GATE1_FAIL_SEED_{s_val}_SHARPE_1X")
                        if rl_s2[s_val] <= ctrl_s2[s_val]:
                            kill_reasons.append(f"RL_GATE2_FAIL_SEED_{s_val}_SHARPE_2X")
                    crps_drift_pct = 100.0 * (crps_arm - ctrl_crps) / max(abs(ctrl_crps), 1e-12)
                    if crps_drift_pct > cfg.rl_max_crps_drift_pct:
                        kill_reasons.append(f"RL_GATE3_CRPS_DRIFT:{crps_drift_pct:.2f}%")
                    if inp.turnover_mean > cfg.rl_max_turnover_ratio * max(
                        ctrl_inp.turnover_mean, 1e-9
                    ):
                        kill_reasons.append("RL_GATE4_TURNOVER_BREACH")
                    if inp.max_drawdown > ctrl_inp.max_drawdown + cfg.rl_max_drawdown_slack:
                        kill_reasons.append("RL_GATE5_MAXDD_BREACH")
                    if inp.sim_shortfall_bps > cfg.rl_max_sim_shortfall_ratio * max(
                        ctrl_inp.sim_shortfall_bps, 1e-9
                    ):
                        kill_reasons.append("RL_GATE6_SIM_SHORTFALL_BREACH")

                # Bracket 2 Pre-Training gate: PT-Arm C must beat BOTH PT-Arm A AND PT-Arm B!
                if (
                    spec.bracket_id == 2
                    and spec.pretrain_arm == "PT-Arm C"
                    and spec.control_reference_arm_id in inputs_by_id
                ):
                    ctrl_id = spec.control_reference_arm_id
                    if ctrl_id is None:
                        raise RuntimeError(f"Missing control_reference_arm_id for {spec.arm_id!r}")
                    ctrl_sr2 = lo_sr2_by_arm[ctrl_id]
                    ctrl_crps = crps_by_arm[ctrl_id]
                    rel_crps_imp = 100.0 * (ctrl_crps - crps_arm) / max(abs(ctrl_crps), 1e-12)
                    if rel_crps_imp < cfg.pt_min_crps_improve_pct or sr2_lo <= ctrl_sr2:
                        kill_reasons.append(
                            f"PT_C_FAILED_COLD_TRUNK_HURDLE: crps_imp={rel_crps_imp:.2f}%"
                        )
                    # Also compare against the best PT-Arm B (Bracket 1) arm of the same family!
                    pt_b_fam_ids = [
                        b1_aid
                        for b1_aid in ordered_ids
                        if self.registry.get(b1_aid).bracket_id == 1
                        and self.registry.get(b1_aid).family_id == spec.family_id
                        and self.registry.get(b1_aid).pretrain_arm == "PT-Arm B"
                    ]
                    if pt_b_fam_ids:
                        best_pt_b_sr2 = max(lo_sr2_by_arm[b1_aid] for b1_aid in pt_b_fam_ids)
                        best_pt_b_crps = min(crps_by_arm[b1_aid] for b1_aid in pt_b_fam_ids)
                        if sr2_lo <= best_pt_b_sr2 or crps_arm >= best_pt_b_crps:
                            kill_reasons.append(
                                f"PT_C_FAILED_TO_BEAT_PT_ARM_B: sr2={sr2_lo:.4f} vs "
                                f"{best_pt_b_sr2:.4f}, crps={crps_arm:.6f} vs {best_pt_b_crps:.6f}"
                            )

                # Bracket 3 SFT CRPS drift, Sharpe gain & SFT-Arm C MPIW-90 tightening gate
                if spec.bracket_id == 3:
                    if spec.control_reference_arm_id in inputs_by_id:
                        ctrl_id = spec.control_reference_arm_id
                        if ctrl_id is None:
                            raise RuntimeError(
                                f"Missing control_reference_arm_id for {spec.arm_id!r}"
                            )
                        ctrl_sr2 = lo_sr2_by_arm[ctrl_id]
                        ctrl_crps = crps_by_arm[ctrl_id]
                        crps_drift_pct = 100.0 * (crps_arm - ctrl_crps) / max(abs(ctrl_crps), 1e-12)
                        if crps_drift_pct > cfg.sft_max_crps_drift_pct:
                            kill_reasons.append(f"SFT_CRPS_DRIFT:{crps_drift_pct:.2f}%")
                        if (sr2_lo - ctrl_sr2) < cfg.sft_min_sharpe_2x_gain:
                            kill_reasons.append("SFT_INSUFFICIENT_SHARPE_2X_GAIN")
                        if spec.sft_arm == "SFT-Arm C":
                            if picp_90_v is None:
                                kill_reasons.append("SFT_C_MISSING_PICP_90")
                            if var05_cc_v is None:
                                kill_reasons.append("SFT_C_MISSING_VAR05_CC_P")
                            arm_mpiw = mpiw_90_by_arm[aid]
                            ctrl_mpiw = mpiw_90_by_arm[ctrl_id]
                            if arm_mpiw is None or ctrl_mpiw is None or ctrl_mpiw <= 1e-12:
                                kill_reasons.append("SFT_C_MISSING_MPIW_90")
                            else:
                                tighten_pct = 100.0 * (ctrl_mpiw - arm_mpiw) / ctrl_mpiw
                                if tighten_pct < cfg.sft_c_min_mpiw_tighten_pct:
                                    kill_reasons.append(
                                        f"SFT_C_INSUFFICIENT_MPIW_TIGHTENING:{tighten_pct:.2f}%"
                                    )
                    elif spec.sft_arm == "SFT-Arm C":
                        kill_reasons.append("SFT_C_MISSING_CONTROL_REFERENCE")
                        if picp_90_v is None:
                            kill_reasons.append("SFT_C_MISSING_PICP_90")
                        if var05_cc_v is None:
                            kill_reasons.append("SFT_C_MISSING_VAR05_CC_P")
                        if mpiw_90_by_arm[aid] is None:
                            kill_reasons.append("SFT_C_MISSING_MPIW_90")

                # Bracket 5 OPT gate vs OPT-Arm B reference (using ctrl's own ppy!)
                if spec.bracket_id == 5 and spec.control_reference_arm_id in inputs_by_id:
                    ctrl_id = spec.control_reference_arm_id
                    if ctrl_id is None:
                        raise RuntimeError(f"Missing control_reference_arm_id for {spec.arm_id!r}")
                    ctrl_sr2 = lo_sr2_by_arm[ctrl_id]
                    ctrl_crps = crps_by_arm[ctrl_id]
                    if sr2_lo <= ctrl_sr2 or crps_arm >= ctrl_crps:
                        kill_reasons.append("OPT_FAILED_TO_BEAT_OPT_ARM_B")

            survived = len(kill_reasons) == 0
            records_map[aid] = ArmEvaluationRecord(
                arm_id=aid,
                family_id=spec.family_id,
                bracket_id=spec.bracket_id,
                axis_label=spec.axis_label,
                nominal_params_d256=spec.nominal_params_d256,
                n_sessions=n_sess_common,
                sharpe_1x_lo_ann=round(sr1_lo, 6),
                sharpe_2x_lo_ann=round(sr2_lo, 6),
                crps_mix=round(crps_arm, 6),
                rank_ic=round(r_ic, 6),
                neutralized_ic=round(n_ic, 6),
                breakeven_cost_multiplier=round(r9.breakeven_cost_multiplier, 6),
                dsr_1x_ls=round(dsr1.dsr_ls, 6),
                dsr_1x_blp=round(dsr1.dsr_blp_classic, 6),
                dsr_2x_ls=round(dsr2.dsr_ls, 6),
                spa_p_vs_b1=round(spa_p_arm, 6),
                rw_adj_p_vs_b1=round(rw_p_arm, 6),
                in_mcs_90=in_mcs,
                mcs_pvalue=round(mcs_p, 6),
                seed_sharpe_cv=round(r9.seed_sharpe_1x_cv, 6),
                perturbation_retention_5pct=round(r9.perturbation_gauss5pct_sharpe_retention, 6),
                metrics_45_evaluated=len(m45),
                robustness_9_clean=r9.all_protocols_clean,
                survived=survived,
                kill_reasons=tuple(kill_reasons),
            )

        # 7. Per-Family Bracket-1 Selection with Lexicographic Parsimony & F5-Arm C Zero-Trunk Rule
        surviving_winners_by_family: dict[str, str] = {}
        final_records_map: dict[str, ArmEvaluationRecord] = dict(records_map)

        for fid in CANONICAL_FIVE_FAMILIES:
            b1_arms = [
                aid
                for aid in ordered_ids
                if self.registry.get(aid).bracket_id == 1
                and self.registry.get(aid).family_id == fid
            ]
            # Special F5 rule: neural F5-Arm A / B MUST beat F5-Arm C on BOTH 2x Sharpe & CRPS_mix
            if fid == "F5" and "F5_ARM_C" in records_map:
                f5c_col = ordered_ids.index("F5_ARM_C")
                f5c_rec = records_map["F5_ARM_C"]
                for neural_f5 in ("F5_ARM_A", "F5_ARM_B"):
                    if neural_f5 not in records_map:
                        continue
                    nf_col = ordered_ids.index(neural_f5)
                    diff_vs_f5c = (
                        ret_2x_mat[:, nf_col : nf_col + 1] - ret_2x_mat[:, f5c_col : f5c_col + 1]
                    )
                    spa_f5 = hansen_spa_test(
                        diff_vs_f5c,
                        block_length=cfg.block_length,
                        n_bootstrap=min(cfg.n_bootstrap, 500),
                        seed=cfg.seed + nf_col,
                        studentized=True,
                    )
                    diff_crps_f5c = (-crps_mat[:, nf_col : nf_col + 1]) - (
                        -crps_mat[:, f5c_col : f5c_col + 1]
                    )
                    if float(np.std(diff_crps_f5c)) > 1e-12:
                        spa_f5_crps_p = float(
                            hansen_spa_test(
                                diff_crps_f5c,
                                block_length=cfg.block_length,
                                n_bootstrap=min(cfg.n_bootstrap, 500),
                                seed=cfg.seed + 800 + nf_col,
                                studentized=True,
                            ).p_consistent
                        )
                    else:
                        spa_f5_crps_p = 0.0 if float(np.mean(diff_crps_f5c)) > 1e-12 else 1.0
                    nf_rec = final_records_map[neural_f5]
                    if (
                        spa_f5.p_consistent >= cfg.spa_alpha
                        or nf_rec.sharpe_2x_lo_ann <= f5c_rec.sharpe_2x_lo_ann
                        or spa_f5_crps_p >= cfg.spa_alpha
                        or nf_rec.crps_mix >= f5c_rec.crps_mix
                    ):
                        extra_reasons = (
                            *nf_rec.kill_reasons,
                            f"FAIL_F5_ZERO_TRUNK_CONTROL: spa_2x_p={spa_f5.p_consistent:.4f}, "
                            f"spa_crps_p={spa_f5_crps_p:.4f}",
                        )
                        final_records_map[neural_f5] = ArmEvaluationRecord(
                            **{
                                **{
                                    f.name: getattr(nf_rec, f.name)
                                    for f in nf_rec.__dataclass_fields__.values()
                                },
                                "survived": False,
                                "kill_reasons": extra_reasons,
                            }
                        )

            survivors = [
                final_records_map[aid] for aid in b1_arms if final_records_map[aid].survived
            ]
            if not survivors:
                # Never mark F5_ARM_C winner if it failed survival; fall back cleanly to B1 floor!
                surviving_winners_by_family[fid] = b1_floor_id
            else:
                best_sr2 = max(r.sharpe_2x_lo_ann for r in survivors)
                # Lexicographic parsimony within tie band: smallest param count wins!
                near_top = [
                    r
                    for r in survivors
                    if r.sharpe_2x_lo_ann >= best_sr2 - cfg.parsimony_sharpe_tie_eps
                ]
                near_top.sort(key=lambda r: (r.nominal_params_d256, -r.sharpe_2x_lo_ann, r.arm_id))
                winner_id = near_top[0].arm_id
                surviving_winners_by_family[fid] = winner_id
                # Non-winning siblings inside the same family bracket are eliminated cleanly
                for r in survivors:
                    if r.arm_id != winner_id:
                        extra = (
                            *r.kill_reasons,
                            f"OUTPERFORMED_BY_FAMILY_WINNER:{winner_id}",
                        )
                        final_records_map[r.arm_id] = ArmEvaluationRecord(
                            **{
                                **{
                                    f.name: getattr(r, f.name)
                                    for f in r.__dataclass_fields__.values()
                                },
                                "survived": False,
                                "kill_reasons": extra,
                            }
                        )

        # 8. Resolve Winning Learning Stage Arms (Brackets 2, 3, 4, 5)
        def _best_stage_arm(bracket_id: int, default_axis: str) -> str:
            cands = [
                final_records_map[aid]
                for aid in ordered_ids
                if self.registry.get(aid).bracket_id == bracket_id
                and final_records_map[aid].survived
            ]
            if not cands:
                return default_axis
            cands.sort(key=lambda r: (-r.sharpe_2x_lo_ann, r.nominal_params_d256, r.arm_id))
            return cands[0].axis_label

        # Compare surviving PT-Arm A, PT-Arm B (Bracket 1), and PT-Arm C fairly on sharpe_2x_lo_ann
        pt_a_survivors = [
            final_records_map[aid]
            for aid in ordered_ids
            if self.registry.get(aid).bracket_id == 2
            and self.registry.get(aid).pretrain_arm == "PT-Arm A"
            and final_records_map[aid].survived
        ]
        pt_c_survivors = [
            final_records_map[aid]
            for aid in ordered_ids
            if self.registry.get(aid).bracket_id == 2
            and self.registry.get(aid).pretrain_arm == "PT-Arm C"
            and final_records_map[aid].survived
        ]
        pt_b_survivors = [
            final_records_map[surviving_winners_by_family[f]]
            for f in CANONICAL_FIVE_FAMILIES
            if surviving_winners_by_family[f] in final_records_map
            and self.registry.get(surviving_winners_by_family[f]).pretrain_arm == "PT-Arm B"
            and final_records_map[surviving_winners_by_family[f]].survived
        ]
        pt_candidates: list[tuple[float, int, str]] = []
        if pt_a_survivors:
            pt_candidates.append((max(r.sharpe_2x_lo_ann for r in pt_a_survivors), 0, "PT-Arm A"))
        if pt_b_survivors:
            pt_candidates.append((max(r.sharpe_2x_lo_ann for r in pt_b_survivors), 1, "PT-Arm B"))
        if pt_c_survivors:
            pt_candidates.append((max(r.sharpe_2x_lo_ann for r in pt_c_survivors), 2, "PT-Arm C"))
        if pt_candidates:
            pt_candidates.sort(key=lambda item: (-item[0], item[1]))
            win_pt = pt_candidates[0][2]
        else:
            win_pt = "PT-Arm A"
        win_sft = _best_stage_arm(3, "SFT-Arm A")
        win_rl = _best_stage_arm(4, "RL-Arm A")
        win_opt = _best_stage_arm(5, "OPT-Arm B")
        stage4_promoted = win_rl != "RL-Arm A"
        deployed_stage: Literal["STAGE_4_F5_OVERLAY", "STAGE_3_FROZEN_DFL"] = (
            "STAGE_4_F5_OVERLAY" if stage4_promoted else "STAGE_3_FROZEN_DFL"
        )
        winning_stage_arms: dict[str, str] = {
            "pretrain": win_pt,
            "sft": win_sft,
            "rl": win_rl,
            "opt": win_opt,
        }

        # 9. Emit Zero-Ego ArmKillActions and Record Eliminations in Append-Only TrialLedger
        for aid in ordered_ids:
            rec = final_records_map[aid]
            spec = self.registry.get(aid)
            if spec.bracket_id >= 1 and not rec.survived:
                fallback = (
                    surviving_winners_by_family.get(spec.family_id, b1_floor_id)
                    if spec.bracket_id == 1
                    else (spec.control_reference_arm_id or b1_floor_id)
                )
                reasons = rec.kill_reasons if rec.kill_reasons else ("ELIMINATED_IN_RUNG2",)
                fresh_ledger.mark_killed(aid, reasons)
                kills_list.append(
                    ArmKillAction(
                        arm_id=aid,
                        family_id=spec.family_id,
                        bracket_id=spec.bracket_id,
                        w_out_locked_zero=True,
                        rung3_gpu_hours_allocated=0.0,
                        kill_reasons=reasons,
                        fallback_arm_id=fallback,
                    )
                )

        ordered_records = tuple(final_records_map[aid] for aid in ordered_ids)
        ledger_hex = fresh_ledger.ledger_digest()
        verdict_payload = {
            "schema_version": SCHEMA_VERSION,
            "registry_digest": self.registry.registry_digest,
            "ledger_digest": ledger_hex,
            "rung1_digest": self._rung1_report.rung1_digest,
            "data_mode": "MODE_A_PRE2024",
            "mode_b_sealed": True,
            "n_sessions": n_sess_common,
            "k_trials_preregistered": self.registry.k_trials,
            "k_trials_logged": fresh_ledger.logged_k,
            "k_eff": round(k_eff, 6),
            "cscv_pbo": round(cscv_res.pbo, 6),
            "b1_floor_arm_id": b1_floor_id,
            "surviving_winners_by_family": dict(sorted(surviving_winners_by_family.items())),
            "winning_stage_arms": dict(sorted(winning_stage_arms.items())),
            "stage4_rl_promoted": stage4_promoted,
            "deployed_stage": deployed_stage,
            "killed_arm_ids": [k.arm_id for k in kills_list],
        }
        verdict_sha = _canonical_sha256(verdict_payload)

        verdict = Rung2SelectionVerdict(
            registry_digest=self.registry.registry_digest,
            ledger_digest=ledger_hex,
            rung1_digest=self._rung1_report.rung1_digest,
            data_mode="MODE_A_PRE2024",
            mode_b_sealed=True,
            n_sessions=n_sess_common,
            k_trials_preregistered=self.registry.k_trials,
            k_trials_logged=fresh_ledger.logged_k,
            k_eff=round(k_eff, 6),
            cscv_pbo=cscv_res,
            dsr_dependent_1x=dsr_dep_1x,
            spa_vs_b1_2x=spa_all,
            rw_vs_b1_2x=rw_all,
            b1_floor_arm_id=b1_floor_id,
            b1_floor_sharpe_2x=round(b1_floor_sr2, 6),
            b1_floor_crps_mix=round(b1_floor_crps, 6),
            arm_records=ordered_records,
            surviving_winners_by_family=MappingProxyType(surviving_winners_by_family),
            winning_stage_arms=MappingProxyType(winning_stage_arms),
            stage4_rl_promoted=stage4_promoted,
            deployed_stage=deployed_stage,
            killed_arms=tuple(kills_list),
            precision_policy=STRICT_FP32_PRECISION_POLICY,
            verdict_sha256=verdict_sha,
        )
        self._rung2_verdict = verdict
        return verdict

    def build_rung3_execution_schedule(
        self,
        *,
        approval_receipt: UserApprovalReceipt | None,
        max_parallel_trainings: int = RTX_PRO_6000_MAX_PARALLEL_SLOTS,
        ds1_effective_info: EffectiveInfoBreakdown | None = None,
        ds2_effective_info: EffectiveInfoBreakdown | None = None,
        b9_high_density_enabled: bool = True,
        n_assets_peak: int = 5300,
        phys_dim: int = 256,
        store_for_budget: ZeroCopySessionStore | None = None,
        precision_policy: str = STRICT_FP32_PRECISION_POLICY,
    ) -> Rung3ExecutionSchedule:
        """Build approved Rung-3 RTX PRO 6000 schedule (`max_parallel <= 2`, pure FP32, Mode A)."""
        self.mode_b_gate.assert_training_allowed("Rung 3 execution schedule")
        # Assert #1934 policy BEFORE enforcing runtime flags (never silently mask TF32!)
        assert_pure_ieee_fp32_policy(precision_policy, check_torch_runtime=True)
        enforce_pure_ieee_fp32_runtime()

        # 0. Fail closed if caller supplies a MODE_B_LIVE_T0 store to Rung-3 Mode A scheduling!
        if store_for_budget is not None:
            if not isinstance(store_for_budget, ZeroCopySessionStore):
                raise TypeError("store_for_budget must be ZeroCopySessionStore")
            if store_for_budget.data_mode != DataMode.MODE_A_PRE2024:
                raise SealViolationError(
                    "RUNG3_MODE_B_STORE_FORBIDDEN: store_for_budget MUST be MODE_A_PRE2024 "
                    "during Rung-3 training schedule construction!"
                )

        # 1. Hard cap max_parallel <= 2 checked FIRST (fail closed even before other checks!)
        max_par = _require_strict_int(max_parallel_trainings, "max_parallel_trainings")
        if max_par < 1 or max_par > RTX_PRO_6000_MAX_PARALLEL_SLOTS:
            raise HardwareSchedulerViolationError(
                f"HARD_MAX_PARALLEL_CAP_VIOLATION: max_parallel_trainings={max_par} exceeds "
                f"RTX PRO 6000 Blackwell hard limit {RTX_PRO_6000_MAX_PARALLEL_SLOTS}!"
            )

        # 2. Require completed Rung 2 verdict AND valid fresh signed UserApprovalReceipt!
        if self._rung2_verdict is None:
            raise UserApprovalGateError(
                "RUNG3_BLOCKED_NO_RUNG2_VERDICT: Rung 2 tournament must complete before Rung 3!"
            )
        verified_receipt = self.approval_gate.verify_or_raise(
            self._rung2_verdict,
            approval_receipt,
            expected_registry_digest=self.registry.registry_digest,
            requested_parallel_slots=max_par,
            consume_nonce=True,
        )

        b9_b = _require_strict_bool(b9_high_density_enabled, "b9_high_density_enabled")
        n_assets_i = _require_strict_int(n_assets_peak, "n_assets_peak", min_value=1)
        phys_dim_i = _require_strict_int(phys_dim, "phys_dim", min_value=1)

        # 3. Hardware & per-slot isolated profile for RTX PRO 6000 Blackwell sm_120
        hw_full = get_hardware_profile("rtx_pro_6000_sm120")
        sm120_spec = HARDWARE_SPECS["sm_120"]
        if hw_full.vram_gb != RTX_PRO_6000_PHYSICAL_VRAM_GIB:
            raise HardwareSchedulerViolationError(
                f"Unexpected sm_120 VRAM {hw_full.vram_gb} != {RTX_PRO_6000_PHYSICAL_VRAM_GIB}"
            )
        per_slot_hw = HardwareProfileRecord(
            profile_id="rtx_pro_6000_sm120_slot",
            device_name=f"{hw_full.device_name} (1/{max_par} MPS Slot)",
            arch=hw_full.arch,
            verification_status=hw_full.verification_status,
            vram_gb=RTX_PRO_6000_MAX_VRAM_PER_SLOT_GIB,
            usable_vram_gb=RTX_PRO_6000_MAX_VRAM_PER_SLOT_GIB,
            fp32_strict_tflops=hw_full.fp32_strict_tflops / float(max_par),
            bandwidth_gbs=hw_full.bandwidth_gbs / float(max_par),
            sms=RTX_PRO_6000_MAX_SMS_PER_SLOT,
            cpu_cores=max(1, hw_full.cpu_cores // max_par),
            host_ram_gb=hw_full.host_ram_gb / float(max_par),
            ccu_per_hour=hw_full.ccu_per_hour,
            max_workers=1,
            evidence_note=(
                f"Isolated slot on {sm120_spec.name}: <= {RTX_PRO_6000_MAX_VRAM_PER_SLOT_GIB} "
                f"GiB, <= {RTX_PRO_6000_MAX_SMS_PER_SLOT} SMs, max_parallel={max_par}"
            ),
        )
        blackwell_prof = BlackwellProfile(
            target="sm_120",
            precision="fp32_strict",
            deterministic=True,
            session_store_mode="pinned_h2d",
            mps_enabled=(max_par == 2),
            vram_fraction_per_worker=RTX_PRO_6000_VRAM_FRACTION_PER_SLOT,
            detected_device_name=sm120_spec.name,
            detected_compute_capability=(12, 0),
            detected_vram_gb=sm120_spec.vram_gb,
        )
        if blackwell_prof.allow_tf32 or blackwell_prof.autocast_enabled:
            raise PrecisionPolicyViolationError("BlackwellProfile breached strict FP32 policy!")

        # 4. Compute Effective Information N_eff for DS1 (1926->2023) & DS2 (2000->2023) via B7
        if ds1_effective_info is None:
            ds1_eigs = np.concatenate([np.array([18.0, 7.5, 4.0]), np.full(61, 0.55)])
            ds1_eff = self.autosizer.compute_effective_information(
                EffectiveInfoInputs(
                    market=MarketId.US_EQ,
                    horizon_session_counts={
                        "H_O2O": (25_648, 0, 0),
                        "H_1D": (25_648, 0, 0),
                        "H_1W": (25_648, 0, 0),
                        "H_1MTH": (25_648, 0, 0),
                    },
                    horizon_autocorrelations={"H_O2O": (0.04, 0.02), "H_1W": (0.12, 0.05)},
                    cross_sectional_spectrum=ds1_eigs,
                    spectrum_is_eigenvalues=True,
                    modality_tristate_counts=(75, 10, 15) if b9_b else (65, 10, 25),
                )
            )
        else:
            ds1_eff = ds1_effective_info

        if ds2_effective_info is None:
            ds2_eigs = np.concatenate([np.array([15.0, 6.0, 3.5]), np.full(61, 0.65)])
            ds2_eff = self.autosizer.compute_effective_information(
                EffectiveInfoInputs(
                    market=MarketId.US_EQ,
                    horizon_session_counts={
                        "H_5M": (0, 6_037 * 12, 0),
                        "H_O2O": (0, 6_037, 0),
                        "H_1D": (0, 6_037, 0),
                        "H_1W": (0, 6_037, 0),
                    },
                    horizon_autocorrelations={"H_O2O": (0.03, 0.01), "H_5M": (0.08, 0.03)},
                    cross_sectional_spectrum=ds2_eigs,
                    spectrum_is_eigenvalues=True,
                    modality_tristate_counts=(92, 5, 3) if b9_b else (85, 5, 10),
                )
            )
        else:
            ds2_eff = ds2_effective_info

        # Size ALL 5 canonical families via frozen B7 V15EffectiveInfoAutoSizer
        autosize_ds1 = self.autosizer.size_all_five_families(
            ds1_eff,
            hardware=per_slot_hw,
            n_assets_peak=n_assets_i,
            phys_dim=phys_dim_i,
        )
        autosize_ds2 = self.autosizer.size_all_five_families(
            ds2_eff,
            hardware=per_slot_hw,
            n_assets_peak=n_assets_i,
            phys_dim=phys_dim_i,
        )

        # Reconcile ZeroCopySessionStore per-slot VRAM conservatively against B7 AutoSizer!
        budget_store = (
            store_for_budget
            if store_for_budget is not None
            else ZeroCopySessionStore(
                UnifiedDatasetId.DATASET_1926_UNIFIED, data_mode=DataMode.MODE_A_PRE2024
            )
        )
        slot_budgets: dict[str, SlotMemoryBudget] = {}
        reconciled_vram: dict[str, float] = {}
        for fid in CANONICAL_FIVE_FAMILIES:
            p1 = autosize_ds1[fid]
            p2 = autosize_ds2[fid]
            heaviest = p1 if p1.param_budget >= p2.param_budget else p2
            bud = budget_store.estimate_slot_memory_budget(
                family_id=fid,
                width=heaviest.width,
                depth=heaviest.depth,
                param_count=heaviest.param_budget,
                chunk_sessions=32,
                max_assets_per_session=n_assets_i,
                feature_dim=phys_dim_i,
                gradient_checkpointing=True,
                hardware_target="rtx_pro_6000_sm120",
            )
            peak_rec = round(max(bud.slot_peak_vram_gib, heaviest.est_peak_vram_gb), 4)
            if (
                not bud.within_hard_cap_42gib
                or not bud.within_dual_84gib
                or peak_rec > RTX_PRO_6000_MAX_VRAM_PER_SLOT_GIB
                or (2.0 * peak_rec) > RTX_PRO_6000_TOTAL_USABLE_VRAM_GIB
            ):
                raise HardwareSchedulerViolationError(
                    f"SLOT_VRAM_CAP_BREACHED for {fid}: runner={bud.slot_peak_vram_gib} GiB, "
                    f"b7_autosize={heaviest.est_peak_vram_gb} GiB, reconciled={peak_rec} GiB"
                )
            slot_budgets[fid] = bud
            reconciled_vram[fid] = peak_rec

        winners = self._rung2_verdict.surviving_winners_by_family
        stage_wins = self._rung2_verdict.winning_stage_arms
        ds1_name = UnifiedDatasetId.DATASET_1926_UNIFIED.value
        ds2_name = UnifiedDatasetId.DATASET_2000_UNIFIED.value
        mps_pct = 50 if max_par == 2 else 100
        sms_alloc = RTX_PRO_6000_MAX_SMS_PER_SLOT
        l2_alloc = RTX_PRO_6000_L2_PER_SLOT_MB if max_par == 2 else sm120_spec.l2_cache_mb

        def _is_zero_gpu_fallback(arm_id: str) -> bool:
            if arm_id in ("B1_ARM_A", "B1_ARM_B", "F5_ARM_C"):
                return True
            return bool(self.registry.get(arm_id).is_zero_neural_trunk)

        def _make_slot(
            *,
            slot_id: int,
            datasets: tuple[str, ...],
            fams_or_stages: tuple[str, ...],
            arms_t: tuple[str, ...],
            plans_map: Mapping[str, FamilyAutoSizePlan],
            est_vram: float,
            active_gpu: bool = True,
        ) -> Rung3SlotAssignment:
            eff_vram = 0.0 if not active_gpu else round(est_vram, 4)
            eff_sms = 0 if not active_gpu else sms_alloc
            eff_l2 = 0 if not active_gpu else l2_alloc
            if eff_vram > RTX_PRO_6000_MAX_VRAM_PER_SLOT_GIB:
                raise HardwareSchedulerViolationError(
                    f"Slot {slot_id} est_peak_vram_gib={eff_vram} > "
                    f"{RTX_PRO_6000_MAX_VRAM_PER_SLOT_GIB}"
                )
            return Rung3SlotAssignment(
                slot_id=slot_id,
                work_dir=f"rung3_sm120/slot{slot_id}",
                datasets=datasets,
                families_or_stages=fams_or_stages,
                winning_arms=arms_t,
                seeds=self.seeds,
                allocated_sms=eff_sms,
                allocated_l2_mb=eff_l2,
                vram_cap_gib=RTX_PRO_6000_MAX_VRAM_PER_SLOT_GIB,
                est_peak_vram_gib=eff_vram,
                autosize_plans=MappingProxyType(dict(plans_map)),
                mps_active_thread_pct=mps_pct,
                vram_fraction=RTX_PRO_6000_VRAM_FRACTION_PER_SLOT,
                session_store_mode="pinned_h2d",
                b9_enabled=b9_b,
                data_mode="MODE_A_PRE2024",
            )

        def _make_wave(
            wave_id: str, description: str, slot_defs: Sequence[Rung3SlotAssignment]
        ) -> list[Rung3WaveSpec]:
            # If max_parallel_trainings == 1, serialize the 2 slot tasks into sequential waves
            if max_par == 1 and len(slot_defs) > 1:
                out_w: list[Rung3WaveSpec] = []
                for idx_s, s_def in enumerate(slot_defs):
                    s_single = Rung3SlotAssignment(
                        **{
                            **{
                                f.name: getattr(s_def, f.name)
                                for f in s_def.__dataclass_fields__.values()
                            },
                            "slot_id": 0,
                            "work_dir": "rung3_sm120/slot0",
                            "allocated_sms": (
                                0 if s_def.allocated_sms == 0 else RTX_PRO_6000_MAX_SMS_PER_SLOT
                            ),
                        }
                    )
                    out_w.append(
                        Rung3WaveSpec(
                            wave_id=f"{wave_id}_S{idx_s}",
                            description=f"{description} [serialized slot {idx_s}]",
                            slots=(s_single,),
                            combined_peak_vram_gib=s_single.est_peak_vram_gib,
                            combined_allocated_sms=s_single.allocated_sms,
                            data_mode="MODE_A_PRE2024",
                            mode_b_sealed=True,
                        )
                    )
                return out_w
            return [
                Rung3WaveSpec(
                    wave_id=wave_id,
                    description=description,
                    slots=tuple(slot_defs),
                    combined_peak_vram_gib=round(sum(s.est_peak_vram_gib for s in slot_defs), 4),
                    combined_allocated_sms=sum(s.allocated_sms for s in slot_defs),
                    data_mode="MODE_A_PRE2024",
                    mode_b_sealed=True,
                )
            ]

        waves: list[Rung3WaveSpec] = []

        # R3-P0: Programmatic VRAM for Stage 2A CPU PurgedGBDT + Stage 1 Winning Pre-Train
        pt_uses_gpu = stage_wins["pretrain"] != "PT-Arm A"
        if pt_uses_gpu:
            p0_vram_ds1 = budget_store.estimate_slot_memory_budget(
                family_id="F1",
                width=min(512, autosize_ds1["F1"].width),
                depth=2,
                param_count=min(12_000_000, autosize_ds1["F1"].param_budget),
                chunk_sessions=32,
                max_assets_per_session=n_assets_i,
                feature_dim=phys_dim_i,
                gradient_checkpointing=True,
                hardware_target="rtx_pro_6000_sm120",
            ).slot_peak_vram_gib
            p0_vram_ds2 = budget_store.estimate_slot_memory_budget(
                family_id="F1",
                width=min(512, autosize_ds2["F1"].width),
                depth=2,
                param_count=min(12_000_000, autosize_ds2["F1"].param_budget),
                chunk_sessions=32,
                max_assets_per_session=n_assets_i,
                feature_dim=phys_dim_i,
                gradient_checkpointing=True,
                hardware_target="rtx_pro_6000_sm120",
            ).slot_peak_vram_gib
        else:
            p0_vram_ds1 = 0.0
            p0_vram_ds2 = 0.0

        waves.extend(
            _make_wave(
                "R3-P0",
                "Stage 2A B1 PurgedGBDT + Stage 1 Pre-Training (DS1 & DS2 strictly isolated)",
                [
                    _make_slot(
                        slot_id=0,
                        datasets=(ds1_name,),
                        fams_or_stages=("B1_STAGE2A", f"STAGE1_{stage_wins['pretrain']}"),
                        arms_t=(self._rung2_verdict.b1_floor_arm_id, stage_wins["pretrain"]),
                        plans_map={},
                        est_vram=p0_vram_ds1,
                        active_gpu=pt_uses_gpu,
                    ),
                    _make_slot(
                        slot_id=1,
                        datasets=(ds2_name,),
                        fams_or_stages=("B1_STAGE2A", f"STAGE1_{stage_wins['pretrain']}"),
                        arms_t=(self._rung2_verdict.b1_floor_arm_id, stage_wins["pretrain"]),
                        plans_map={},
                        est_vram=p0_vram_ds2,
                        active_gpu=pt_uses_gpu,
                    ),
                ],
            )
        )

        # R3-P1: Heavy F3 Winner (slot 0) || F1 -> F2 Winners (slot 1); 0.0 GiB for killed fallbacks
        f3_active = not _is_zero_gpu_fallback(winners["F3"])
        f3_plans = {"F3_DS1": autosize_ds1["F3"], "F3_DS2": autosize_ds2["F3"]} if f3_active else {}
        f3_vram = reconciled_vram["F3"] if f3_active else 0.0

        f1_active = not _is_zero_gpu_fallback(winners["F1"])
        f2_active = not _is_zero_gpu_fallback(winners["F2"])
        f12_plans: dict[str, FamilyAutoSizePlan] = {}
        f12_vram_parts: list[float] = []
        if f1_active:
            f12_plans["F1_DS1"] = autosize_ds1["F1"]
            f12_plans["F1_DS2"] = autosize_ds2["F1"]
            f12_vram_parts.append(reconciled_vram["F1"])
        if f2_active:
            f12_plans["F2_DS1"] = autosize_ds1["F2"]
            f12_plans["F2_DS2"] = autosize_ds2["F2"]
            f12_vram_parts.append(reconciled_vram["F2"])
        f12_active = bool(f12_vram_parts)
        f12_vram = max(f12_vram_parts) if f12_active else 0.0

        waves.extend(
            _make_wave(
                "R3-P1",
                "Stage 2B Full AutoSized Training: F3 (Slot 0) || F1 -> F2 (Slot 1)",
                [
                    _make_slot(
                        slot_id=0,
                        datasets=(ds1_name, ds2_name),
                        fams_or_stages=("F3",),
                        arms_t=(winners["F3"], stage_wins["sft"], stage_wins["opt"]),
                        plans_map=f3_plans,
                        est_vram=f3_vram,
                        active_gpu=f3_active,
                    ),
                    _make_slot(
                        slot_id=1,
                        datasets=(ds1_name, ds2_name),
                        fams_or_stages=("F1", "F2"),
                        arms_t=(
                            winners["F1"],
                            winners["F2"],
                            stage_wins["sft"],
                            stage_wins["opt"],
                        ),
                        plans_map=f12_plans,
                        est_vram=f12_vram,
                        active_gpu=f12_active,
                    ),
                ],
            )
        )

        # R3-P2: F5 Winner (slot 0; 0.0 GiB if F5-Arm C or B1 fallback!) || F4 Winner (slot 1)
        f5_active = not _is_zero_gpu_fallback(winners["F5"])
        f5_plans = {"F5_DS1": autosize_ds1["F5"], "F5_DS2": autosize_ds2["F5"]} if f5_active else {}
        f5_vram = reconciled_vram["F5"] if f5_active else 0.0

        f4_active = not _is_zero_gpu_fallback(winners["F4"])
        f4_plans = {"F4_DS1": autosize_ds1["F4"], "F4_DS2": autosize_ds2["F4"]} if f4_active else {}
        f4_vram = reconciled_vram["F4"] if f4_active else 0.0

        waves.extend(
            _make_wave(
                "R3-P2",
                "Stage 2B Full AutoSized Training: F5 (Slot 0) || F4 exclude_f4 (Slot 1)",
                [
                    _make_slot(
                        slot_id=0,
                        datasets=(ds1_name, ds2_name),
                        fams_or_stages=("F5",),
                        arms_t=(winners["F5"], stage_wins["sft"], stage_wins["opt"]),
                        plans_map=f5_plans,
                        est_vram=f5_vram,
                        active_gpu=f5_active,
                    ),
                    _make_slot(
                        slot_id=1,
                        datasets=(ds1_name, ds2_name),
                        fams_or_stages=("F4",),
                        arms_t=(winners["F4"], stage_wins["sft"], stage_wins["opt"]),
                        plans_map=f4_plans,
                        est_vram=f4_vram,
                        active_gpu=f4_active,
                    ),
                ],
            )
        )

        # R3-P3: Programmatic VRAM for Stage 3 KKT/OW DFL + Optional Stage 4 F5 Overlay + Stage 5
        stage34_label = self._rung2_verdict.deployed_stage
        # Frozen 5-family (N, 12, 20) FP64 shards + Stage 3 KKT/OW FP64 workspace + CUDA context
        dfl_shard_gib = (
            float(32 * n_assets_i * 5 * 12 * 20 * 8) / _BYTES_PER_GIB
            + float(32 * n_assets_i * 16 * 8) / _BYTES_PER_GIB
        )
        if self._rung2_verdict.stage4_rl_promoted:
            rl_overlay_gib = budget_store.estimate_slot_memory_budget(
                family_id="F5",
                width=64,
                depth=2,
                param_count=16_384,
                chunk_sessions=32,
                max_assets_per_session=n_assets_i,
                feature_dim=64,
                gradient_checkpointing=False,
                hardware_target="rtx_pro_6000_sm120",
            ).slot_peak_vram_gib
            p3_vram = round(rl_overlay_gib + dfl_shard_gib, 4)
        else:
            p3_vram = round(1.5 + dfl_shard_gib, 4)

        waves.extend(
            _make_wave(
                "R3-P3",
                "Stage 3 KKT/OW DFL + Stage 4 Decision + Stage 5 Disjoint D_cal (Mode B SEALED)",
                [
                    _make_slot(
                        slot_id=0,
                        datasets=(ds1_name,),
                        fams_or_stages=(stage34_label, "STAGE5_DISJOINT_DCAL"),
                        arms_t=(stage_wins["rl"],),
                        plans_map={},
                        est_vram=p3_vram,
                    ),
                    _make_slot(
                        slot_id=1,
                        datasets=(ds2_name,),
                        fams_or_stages=(stage34_label, "STAGE5_DISJOINT_DCAL"),
                        arms_t=(stage_wins["rl"],),
                        plans_map={},
                        est_vram=p3_vram,
                    ),
                ],
            )
        )

        # Bind ALL security & execution-relevant fields into schedule_sha256 (P2-5 closure!)
        schedule_digest = _canonical_sha256(
            {
                "schema_version": SCHEMA_VERSION,
                "registry_digest": self.registry.registry_digest,
                "ledger_digest": self._rung2_verdict.ledger_digest,
                "rung2_verdict_sha256": self._rung2_verdict.verdict_sha256,
                "approval_signature_sha256": verified_receipt.approval_signature_sha256,
                "approval_nonce": verified_receipt.approval_nonce,
                "approved_by": verified_receipt.approved_by,
                "max_parallel_trainings": max_par,
                "datasets_scheduled": [ds1_name, ds2_name],
                "b9_high_density_enabled": b9_b,
                "n_assets_peak": n_assets_i,
                "phys_dim": phys_dim_i,
                "surviving_winners_by_family": dict(sorted(winners.items())),
                "winning_stage_arms": dict(sorted(stage_wins.items())),
                "autosize_ds1": {
                    fid: {
                        "width": autosize_ds1[fid].width,
                        "depth": autosize_ds1[fid].depth,
                        "param_budget": autosize_ds1[fid].param_budget,
                        "est_peak_vram_gb": autosize_ds1[fid].est_peak_vram_gb,
                    }
                    for fid in CANONICAL_FIVE_FAMILIES
                },
                "autosize_ds2": {
                    fid: {
                        "width": autosize_ds2[fid].width,
                        "depth": autosize_ds2[fid].depth,
                        "param_budget": autosize_ds2[fid].param_budget,
                        "est_peak_vram_gb": autosize_ds2[fid].est_peak_vram_gb,
                    }
                    for fid in CANONICAL_FIVE_FAMILIES
                },
                "mode_b_sealed_during_training": True,
                "precision_policy": STRICT_FP32_PRECISION_POLICY,
                "waves": [
                    {
                        "wave_id": w.wave_id,
                        "n_slots": len(w.slots),
                        "combined_peak_vram_gib": w.combined_peak_vram_gib,
                        "combined_allocated_sms": w.combined_allocated_sms,
                        "slots": [
                            {
                                "slot_id": s.slot_id,
                                "datasets": list(s.datasets),
                                "families_or_stages": list(s.families_or_stages),
                                "winning_arms": list(s.winning_arms),
                                "seeds": list(s.seeds),
                                "est_peak_vram_gib": s.est_peak_vram_gib,
                                "allocated_sms": s.allocated_sms,
                                "autosize_keys": sorted(s.autosize_plans.keys()),
                            }
                            for s in w.slots
                        ],
                    }
                    for w in waves
                ],
            }
        )

        schedule = Rung3ExecutionSchedule(
            hardware_profile=hw_full,
            blackwell_profile=blackwell_prof,
            max_parallel_trainings=max_par,
            max_vram_per_slot_gib=RTX_PRO_6000_MAX_VRAM_PER_SLOT_GIB,
            total_usable_vram_gib=RTX_PRO_6000_TOTAL_USABLE_VRAM_GIB,
            max_sms_per_slot=RTX_PRO_6000_MAX_SMS_PER_SLOT,
            datasets_scheduled=(ds1_name, ds2_name),
            b9_high_density_enabled=b9_b,
            rung2_verdict_sha256=self._rung2_verdict.verdict_sha256,
            approval_signature_sha256=verified_receipt.approval_signature_sha256,
            approved_by=verified_receipt.approved_by,
            autosize_ds1_by_family=MappingProxyType(autosize_ds1),
            autosize_ds2_by_family=MappingProxyType(autosize_ds2),
            slot_memory_budgets=MappingProxyType(slot_budgets),
            waves=tuple(waves),
            mode_b_sealed_during_training=True,
            precision_policy=STRICT_FP32_PRECISION_POLICY,
            allow_tf32=False,
            autocast_enabled=False,
            schedule_sha256=schedule_digest,
        )
        self._rung3_schedule = schedule
        return schedule

    def unlock_single_shot_mode_b_reveal(
        self,
        *,
        stage5_receipt: Stage5GateReceipt,
        preopen_ledger_merkle_root: str,
        reveal_operator: str,
        revealed_at_utc_iso: str | None = None,
    ) -> ModeBRevealToken:
        """Unlock Mode B (`2024-01-01Z -> HOY`) EXACTLY ONCE after Rung-3 & Stage-5 lock."""
        if self._rung3_schedule is None:
            raise ModeBRevealSealError(
                "RUNG3_SCHEDULE_REQUIRED: cannot unlock single-shot Mode B before approved "
                "Rung-3 campaign completion!"
            )
        return self.mode_b_gate.unlock_single_shot_reveal(
            stage5_receipt=stage5_receipt,
            rung3_schedule=self._rung3_schedule,
            preopen_ledger_merkle_root=preopen_ledger_merkle_root,
            reveal_operator=reveal_operator,
            revealed_at_utc_iso=revealed_at_utc_iso,
        )
