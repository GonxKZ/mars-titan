"""MARS-TITAN V15 Wave 3C — Automatic Dataset-Adaptive AutoSize-V15 Solver.

Pure deterministic IEEE-754 FP64 solver (stdlib + NumPy ONLY; zero top-level
``torch`` import, zero GPU calls, zero bare ``assert`` statements) that inspects
causal train-only dataset statistics and computes verified, hardware-safe,
family-native architecture & hyperparameter plans for each strictly standalone
canonical family (``F1``, ``F2``, ``F3``, ``F4``, ``F5``).

Key invariants enforced fail-closed:
  1. **Zero Data Leakage & Hard Seals:** Rejects Mode B (``epoch_day >= 19723``),
     discovery ``EVAL`` (``epoch_day > 18627`` when ``enforce_discovery_seal=True``),
     ``2006-2009`` Reserve (``13149..14609`` when ``forbid_reserve=True``), any
     post-``train_end_day`` peek, and forbidden artifact tokens (``scaler_train.json``,
     ``intraday_10tf_v2``) BEFORE computing any statistic.
  2. **Strictly Standalone Families (`#419`):** Accepts ONLY ``F1``, ``F2``, ``F3``,
     ``F4``, ``F5`` — composite/OMNI/cross-family tokens fail closed. Each family
     receives distinct family-native structural parameters (Titans-LMM memory/CS-SSA,
     Holographic Dendritic/LI-RMT/Ito-OU ECD, MMARRS SwiGLU-MoE-V3/Kish-SSMax/RLS,
     Cognitive ETD4RK/4-Super-Domain Arsenal32, Apex TabM-mini+/centered PLE-Q/Single-MoE).
  3. **Financial ``Complete(d)P`` & Patched ``SF-Muon`` (`#782`):** Uses spatial
     Driscoll-Kraay effective breadth and temporal Kish/Newey-West effective sessions
     so LR scaling stays bounded up to ``N = 15,000`` (never diverging like naive
     i.i.d. ``sqrt(N / 64)``), enforces ``muon_momentum=0.90``, ``nesterov_muon=True``,
     ``cautious_weight_decay=True``, ``modular_duality=True``, ``use_bf16_ns=False``,
     ``WSD 1-sqrt`` + ``Lag-Free BEMA``, and per-family ``AdamW`` exemptions.
  4. **Strict IEEE-754 FP32 & Zero-OOM Analytical VRAM Certification:** Guarantees
     exact upward-certified peak VRAM ``<= 0.90 * hard_vram_cap_gib`` (and per-GPU
     cap on multi-GPU targets) across ``RTX5050_8G`` (``5.4 GiB`` cap), ``G4_96G``
     (``84.0 GiB`` cap), and ``2xG4_192G`` (``168.0 GiB`` cap) with zero CUDAGraph
     recaptures, failing closed if even the minimum viable config exceeds budget.
  5. **Strict RFC-8259 JSON & Bitwise Determinism:** Every ``DatasetProfile`` and
     ``AutoSizePlan`` serializes cleanly with ``allow_nan=False`` and a canonical
     SHA-256 receipt.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import Any, Literal

import numpy as np

# ---------------------------------------------------------------------------
# Public Schema, Seal, Hardware & Policy Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION: str = "v15.wave3c.dataset_adaptive_autosizer.1"
CANONICAL_FIVE_FAMILIES: tuple[Literal["F1", "F2", "F3", "F4", "F5"], ...] = (
    "F1",
    "F2",
    "F3",
    "F4",
    "F5",
)
CANONICAL_STAGES: tuple[
    Literal["pretrain_ssl", "sft_supervised", "posttrain_cal", "rl_counterfactual"],
    ...,
] = (
    "pretrain_ssl",
    "sft_supervised",
    "posttrain_cal",
    "rl_counterfactual",
)
CANONICAL_MARKETS: tuple[Literal["US", "CN", "CRYPTO"], ...] = ("US", "CN", "CRYPTO")

# Hard chronological seals (UTC epoch days since 1970-01-01)
MODE_B_EPOCH_DAY: int = 19723  # 2024-01-01 (sealed Mode B live holdout)
DISCOVERY_MAX_EPOCH_DAY: int = 18627  # 2020-12-31 (discovery upper bound; EVAL > 18627)
RESERVE_2006_START_DAY: int = 13149  # 2006-01-01 (sealed GFC reserve start)
RESERVE_2009_END_DAY: int = 14609  # 2009-12-31 (sealed GFC reserve end)
DS1_PRE2000_END_DAY: int = 10956  # 1999-12-31 (DS1 pre-2000 boundary)
MIN_VALID_EPOCH_DAY: int = -16500  # ~1924-10-28 (safely precedes 1926-07-01 CRSP DS1)

FORBIDDEN_SOURCE_TOKENS: tuple[str, ...] = (
    "scaler_train.json",
    "scaler_train",
    "intraday_10tf_v2",
    "intraday_traj_v2",
    "quantmind",
    "static_gics",
    "gics_static",
    "mode_b",
    "modeb",
    "post_2024",
    "eval_2021_2023",
    "reserve_2006_2009",
    "sector_taxonomy",
    "funding_per_symbol",
    "20sym",
)
_SOURCE_TOKEN_SPLIT_RE: re.Pattern[str] = re.compile(r"[^a-z0-9]+")
FORBIDDEN_EXACT_SOURCE_TOKENS: frozenset[str] = frozenset({"amex", "rescued"})

# Strict IEEE-754 FP32 & Complete(d)P constants harmonized with metrics_45_autosize_audit.py & #859
STRICT_FP32_POLICY: Literal["strict_ieee_fp32"] = "strict_ieee_fp32"
MUP_BASE_WIDTH: int = 128  # Reference D_0=128 where Wave 3B-1 base LRs are calibrated (#859 §12.2)
COMPLETEP_BASE_DEPTH: int = 2
COMPLETEP_DEPTH_ALPHA: float = 1.0
MODULAR_DUALITY_LR_COMP_D128: float = 0.2 * math.sqrt(128.0)  # Historical D=128 reference constant
MUON_EXACT_LR_MULT: float = 5.0  # Single-owner exact 5x Muon group LR contract (#859/#866 INV-157)
MUON_INTERNAL_LR_SCALE: float = 1.0  # Internal optimizer scale=1.0 (zero double-multiplication!)
MAX_DENSE_CORR_DIM: int = 256  # Cap dense [N,N] corr matrix; larger N uses O(NK) factor stats!
MAX_FACTOR_K: int = 64  # Cap factor-model column width K BEFORE contiguous FP64 conversion!
MAX_ASSETS: int = 500_000  # Sane upper bound on cross-sectional asset count N
FINANCIAL_BREADTH_LR_MAX_CAP: float = 2.25  # #810/#811 hard cap (never naive sqrt(N/64)=15.3x!)
V15_ADAMW_WD_MAX_CAP: float = 0.10
V15_MUON_WD_MAX_CAP: float = 0.10
FORBIDDEN_EXEMPTION_SUBSTRINGS: tuple[str, ...] = ("gate", "tabm")
VRAM_SAFETY_FRACTION: float = 0.90
SELECTIVE_CKPT_ACT_FACTOR: float = 0.547  # Wave-7I measured SelectiveCkpt factor
BEMA_OFFLOAD_PINNED_RING_GIB: float = 64.0 / 1024.0  # 64 MiB pinned D2H ring
GPU_NEURAL_BYTES_PER_ASSET: int = 948  # Verified in blackwell_baremetal_turbo_500x_budgets.json
GPU_SCALAR_PER_SESSION_BYTES: int = 60
TRITON_STATIC_WS_15K_MIB: float = 0.982
CUBLAS_WORKSPACE_MIB: float = 32.0  # CUBLAS_WORKSPACE_CONFIG=:4096:8
MIB_BYTES: float = float(1024 * 1024)
GIB_BYTES: float = float(1024 * 1024 * 1024)

# Canonical Mode-A per-market universe caps (metrics_45_autosize_audit.py + #789)
MARKET_UNIVERSE_CAP: Mapping[str, int] = MappingProxyType(
    {
        "US": 15_300,
        "CN": 5_318,
        "CRYPTO": 431,
    }
)
# Strictly a-priori structural domain priors (ZERO DEV-derived constants! AS6-02 / #859 §13.1)
MARKET_DEFAULT_MEAN_CORR: Mapping[str, float] = MappingProxyType(
    {
        "US": 1.0 / 32.0,  # 0.03125 analytical structural prior (32-factor equity space)
        "CN": 0.0500,  # Higher policy/state co-movement analytical prior for CN A-shares
        "CRYPTO": 0.0800,  # Higher BTC-factor co-movement analytical prior for 24/7 crypto
    }
)
MARKET_DEFAULT_RAW_CORR: Mapping[str, float] = MappingProxyType(
    {
        "US": 0.1250,  # A-priori single-market-factor raw equity correlation prior (0 DEV data)
        "CN": 0.1600,
        "CRYPTO": 0.2500,
    }
)
MARKET_DEFAULT_IDIO_CORR: Mapping[str, float] = MappingProxyType(
    {
        "US": 0.0200,  # A-priori demeaned cross-sectional residual correlation prior
        "CN": 0.0300,
        "CRYPTO": 0.0450,
    }
)
MARKET_DEFAULT_AUTOCORRS: Mapping[str, tuple[float, ...]] = MappingProxyType(
    {
        "US": (0.04, 0.02),
        "CN": (0.06, 0.03),
        "CRYPTO": (0.05, 0.02),
    }
)

# Power-of-2-friendly width ladder (every rung divisible by 64 => power-of-2 H* divides D*!)
CANONICAL_WIDTH_LADDER: tuple[int, ...] = (64, 128, 192, 256, 384, 512, 768, 1024)
MICRO_BATCH_CHUNK_LADDER: tuple[int, ...] = (2048, 1024, 512, 256, 128)

__all__ = [
    "CANONICAL_FIVE_FAMILIES",
    "CANONICAL_MARKETS",
    "CANONICAL_STAGES",
    "CANONICAL_WIDTH_LADDER",
    "COMPLETEP_BASE_DEPTH",
    "COMPLETEP_DEPTH_ALPHA",
    "DISCOVERY_MAX_EPOCH_DAY",
    "DS1_PRE2000_END_DAY",
    "FINANCIAL_BREADTH_LR_MAX_CAP",
    "FORBIDDEN_EXEMPTION_SUBSTRINGS",
    "FORBIDDEN_SOURCE_TOKENS",
    "FORBIDDEN_STATE_ROLES",
    "HARDWARE_PRESETS",
    "MAX_DENSE_CORR_DIM",
    "MODE_B_EPOCH_DAY",
    "MODULAR_DUALITY_LR_COMP_D128",
    "MUON_EXACT_LR_MULT",
    "MUON_INTERNAL_LR_SCALE",
    "MUP_BASE_WIDTH",
    "RESERVE_2006_START_DAY",
    "RESERVE_2009_END_DAY",
    "SCHEMA_VERSION",
    "STRICT_FP32_POLICY",
    "V15_ADAMW_WD_MAX_CAP",
    "V15_MUON_WD_MAX_CAP",
    "VALID_ADAMW_EXEMPT_ROLES",
    "VRAM_SAFETY_FRACTION",
    "AutoSizePlan",
    "AutoSizeSealViolationError",
    "CrossFamilyMixingError",
    "DatasetProfile",
    "HardwareProfile",
    "InvalidArchitectureConstraintError",
    "InvalidDatasetProfileError",
    "OptimizerGroupSpec",
    "PrecisionPolicyViolationError",
    "VRAMBudgetBreakdown",
    "VRAMBudgetInfeasibleError",
    "get_hardware_profile",
    "inspect_dataset_profile",
    "plan_heterogeneous_gpu_waves",
    "route_parameter_by_role",
    "solve_family_autosize_plan",
    "verify_parameter_role_partition",
]


# ---------------------------------------------------------------------------
# Fail-Closed Custom Exceptions
# ---------------------------------------------------------------------------


class AutoSizeSealViolationError(ValueError):
    """Raised fail-closed on Mode B, EVAL, Reserve, post-train peek, or forbidden artifact."""


class CrossFamilyMixingError(ValueError):
    """Raised fail-closed when a non-canonical or mixed/composite family is requested."""


class PrecisionPolicyViolationError(ValueError):
    """Raised fail-closed when non-strict-FP32 precision (BF16/FP16/FP8/TF32) is requested."""


class InvalidDatasetProfileError(ValueError):
    """Raised fail-closed on empty, NaN/Inf, unsorted, or inconsistent dataset inputs."""


class VRAMBudgetInfeasibleError(ValueError):
    """Raised fail-closed when even minimum viable capacity exceeds 0.90 * hard_vram_cap."""


class InvalidArchitectureConstraintError(ValueError):
    """Raised fail-closed on non-power-of-2 heads, indivisible width, or invalid stage/hw."""


# ---------------------------------------------------------------------------
# Strict FP64 / Integer / JSON Helpers (Zero Bare Asserts)
# ---------------------------------------------------------------------------


def _require_strict_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise TypeError(f"{name} must be strict bool, got {type(val).__name__}")
    return val


def _require_strict_int(
    val: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be strict signed int (bool rejected), got {val!r}")
    if type(val) is int:
        iv = val
    elif isinstance(val, np.signedinteger) and val.dtype.kind == "i":
        iv = int(val)
    else:
        raise TypeError(f"{name} must be strict signed int, got {type(val).__name__}")
    if iv.bit_length() > 1024:
        raise ValueError(f"{name} exceeds 1024-bit integer safety bound")
    if min_value is not None and iv < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {iv}")
    if max_value is not None and iv > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {iv}")
    return iv


def _require_finite_fp64(
    val: Any,
    name: str,
    *,
    min_open: float | None = None,
    min_closed: float | None = None,
    max_open: float | None = None,
    max_closed: float | None = None,
) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be finite real float (bool rejected), got {val!r}")
    if isinstance(val, np.floating):
        if val.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise PrecisionPolicyViolationError(
                f"PRECISION_POLICY_VIOLATION: {name} has forbidden float dtype {val.dtype}"
            )
        fv = float(val)
    elif type(val) in (int, float):
        fv = float(val)
    elif isinstance(val, np.signedinteger) and val.dtype.kind == "i":
        fv = float(val)
    else:
        raise TypeError(f"{name} must be finite float/int, got {type(val).__name__}")
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite (NaN/Inf rejected), got {val!r}")
    if min_open is not None and fv <= min_open:
        raise ValueError(f"{name} must be > {min_open}, got {fv}")
    if min_closed is not None and fv < min_closed:
        raise ValueError(f"{name} must be >= {min_closed}, got {fv}")
    if max_open is not None and fv >= max_open:
        raise ValueError(f"{name} must be < {max_open}, got {fv}")
    if max_closed is not None and fv > max_closed:
        raise ValueError(f"{name} must be <= {max_closed}, got {fv}")
    return fv


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _sanitize_json_strict(obj: Any) -> Any:
    """Recursively convert to strict RFC-8259 JSON-safe primitives, failing on NaN/Inf."""
    if obj is None or type(obj) in (bool, int, str):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.signedinteger):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite float {fv!r} forbidden in strict RFC-8259 JSON")
        return 0.0 if fv == 0.0 else fv
    if isinstance(obj, np.ndarray):
        return [_sanitize_json_strict(x) for x in obj.tolist()]
    if isinstance(obj, Mapping):
        return {
            str(k): _sanitize_json_strict(v)
            for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_strict(v) for v in obj]
    raise TypeError(f"Unsupported non-JSON-serializable type {type(obj).__name__}")


def _canonical_json_dumps(payload: Any) -> str:
    clean = _sanitize_json_strict(payload)
    return json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _canonical_sha256(payload: Any) -> str:
    return hashlib.sha256(_canonical_json_dumps(payload).encode("utf-8")).hexdigest()


def _as_strict_int64_1d(arr: Any, name: str) -> np.ndarray:
    """Convert sequence/ndarray to contiguous 1-D signed int64, rejecting bool/float/NaN."""
    if isinstance(arr, (str, bytes)):
        raise InvalidDatasetProfileError(f"{name} must be a 1-D integer sequence, got str/bytes")
    if isinstance(arr, np.ma.MaskedArray):
        raise InvalidDatasetProfileError(f"{name} must not be a numpy.ma.MaskedArray")
    if isinstance(arr, np.ndarray):
        if type(arr) is not np.ndarray:
            raise InvalidDatasetProfileError(
                f"{name} must be exact numpy.ndarray, got {type(arr).__name__}"
            )
        if arr.ndim != 1:
            raise InvalidDatasetProfileError(f"{name} must be 1-D, got shape {arr.shape}")
        if arr.dtype == np.bool_ or arr.dtype.kind != "i":
            raise InvalidDatasetProfileError(
                f"{name} must have signed integer dtype (no bool/float), got {arr.dtype}"
            )
        return np.ascontiguousarray(arr.astype(np.int64, copy=False))
    if not isinstance(arr, (list, tuple)):
        raise InvalidDatasetProfileError(
            f"{name} must be 1-D list, tuple, or ndarray, got {type(arr).__name__}"
        )
    parsed = [
        _require_strict_int(x, f"{name}[{idx}]", min_value=-(1 << 62), max_value=(1 << 62))
        for idx, x in enumerate(arr)
    ]
    return np.asarray(parsed, dtype=np.int64)


def _reject_bool_in_nested_seq(obj: Any, name: str, depth: int = 0) -> None:
    if depth > 32:
        raise InvalidDatasetProfileError(f"{name} exceeds maximum nesting depth (32)")
    if isinstance(obj, (bool, np.bool_)):
        raise InvalidDatasetProfileError(f"{name} cannot contain boolean values")
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _reject_bool_in_nested_seq(item, name, depth + 1)


def _validate_scalar_leaves_pre_asarray(
    arr: list[Any] | tuple[Any, ...], name: str, expected_ndim: int
) -> None:
    """Reject nested ndarrays/sequences BEFORE `np.asarray` (kills nested broadcast OOM!)."""
    if expected_ndim == 1:
        for v in arr:
            if isinstance(v, (bool, np.bool_)):
                raise InvalidDatasetProfileError(f"{name} cannot contain boolean values")
            if isinstance(v, (str, bytes)) or not np.isscalar(v):
                raise InvalidDatasetProfileError(
                    f"INVALID_VECTOR_SHAPE: {name} must contain scalar leaves only, "
                    f"got {type(v).__name__}"
                )
        return
    if expected_ndim == 2:
        for row in arr:
            if isinstance(row, np.ma.MaskedArray):
                raise InvalidDatasetProfileError(f"{name} must not contain numpy.ma.MaskedArray")
            if isinstance(row, np.ndarray):
                if (
                    type(row) is not np.ndarray
                    or row.ndim != 1
                    or row.dtype == np.bool_
                    or row.dtype.kind not in ("i", "f")
                ):
                    raise InvalidDatasetProfileError(
                        f"INVALID_FACTOR_LOADING_SHAPE: {name} ndarray rows must be 1-D numeric"
                    )
                continue
            if not isinstance(row, (list, tuple)):
                raise InvalidDatasetProfileError(
                    f"INVALID_FACTOR_LOADING_SHAPE: {name} rows must be 1-D sequences/ndarrays, "
                    f"got {type(row).__name__}"
                )
            for v in row:
                if isinstance(v, (bool, np.bool_)):
                    raise InvalidDatasetProfileError(f"{name} cannot contain boolean values")
                if isinstance(v, (str, bytes)) or not np.isscalar(v):
                    raise InvalidDatasetProfileError(
                        f"INVALID_FACTOR_LOADING_SHAPE: {name} cells must be numeric scalars, "
                        f"got {type(v).__name__}"
                    )


def _as_strict_fp64_nd(arr: Any, name: str, *, expected_ndim: int) -> np.ndarray:
    """Convert numeric sequence/ndarray to contiguous FP64 rejecting sub-FP32, bool & NaN/Inf."""
    if isinstance(arr, (str, bytes)):
        raise InvalidDatasetProfileError(f"{name} must be numeric ndarray/sequence, got str/bytes")
    if isinstance(arr, np.ma.MaskedArray):
        raise InvalidDatasetProfileError(f"{name} must not be a numpy.ma.MaskedArray")
    if isinstance(arr, np.ndarray):
        if type(arr) is not np.ndarray:
            raise InvalidDatasetProfileError(
                f"{name} must be exact numpy.ndarray, got {type(arr).__name__}"
            )
        raw = arr
    elif isinstance(arr, (list, tuple)):
        _validate_scalar_leaves_pre_asarray(arr, name, expected_ndim)
        _reject_bool_in_nested_seq(arr, name)
        raw = np.asarray(arr)
    else:
        raise InvalidDatasetProfileError(
            f"{name} must be ndarray, list, or tuple, got {type(arr).__name__}"
        )
    if raw.ndim != expected_ndim:
        raise InvalidDatasetProfileError(f"{name} must be {expected_ndim}-D, got shape {raw.shape}")
    if raw.dtype == np.bool_ or raw.dtype.kind not in ("f", "i"):
        raise InvalidDatasetProfileError(
            f"{name} must be floating or signed integer array, got {raw.dtype}"
        )
    if raw.dtype.kind == "f" and raw.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise PrecisionPolicyViolationError(
            f"PRECISION_POLICY_VIOLATION: {name} has forbidden sub-FP32/extended dtype {raw.dtype}"
        )
    out = np.ascontiguousarray(raw.astype(np.float64, copy=False))
    if out.size > 0 and not bool(np.all(np.isfinite(out))):
        raise InvalidDatasetProfileError(f"{name} contains non-finite NaN/Inf values")
    return out


def _validate_standalone_family(family: Any) -> Literal["F1", "F2", "F3", "F4", "F5"]:
    if type(family) is not str:
        raise CrossFamilyMixingError(
            f"STANDALONE_FAMILY_REQUIRED (#419): family must be str in {CANONICAL_FIVE_FAMILIES}, "
            f"got {type(family).__name__}"
        )
    if family not in CANONICAL_FIVE_FAMILIES:
        raise CrossFamilyMixingError(
            f"CROSS_FAMILY_OR_UNKNOWN_REJECTED (#419): family={family!r} is not one of strictly "
            f"standalone canonical families {CANONICAL_FIVE_FAMILIES}; mixing/composite/OMNI "
            "architectures are forbidden."
        )
    if family == "F1":
        return "F1"
    if family == "F2":
        return "F2"
    if family == "F3":
        return "F3"
    if family == "F4":
        return "F4"
    return "F5"


def _validate_stage(
    stage: Any,
) -> Literal["pretrain_ssl", "sft_supervised", "posttrain_cal", "rl_counterfactual"]:
    if type(stage) is not str or stage not in CANONICAL_STAGES:
        raise InvalidArchitectureConstraintError(
            f"stage must be one of {CANONICAL_STAGES}, got {stage!r}"
        )
    if stage == "pretrain_ssl":
        return "pretrain_ssl"
    if stage == "sft_supervised":
        return "sft_supervised"
    if stage == "posttrain_cal":
        return "posttrain_cal"
    return "rl_counterfactual"


def _validate_market(market: Any) -> Literal["US", "CN", "CRYPTO"]:
    if type(market) is not str:
        raise InvalidDatasetProfileError(
            f"market must be str in {CANONICAL_MARKETS}, got {type(market).__name__}"
        )
    norm = market.strip().upper()
    if norm in ("US", "US_EQ"):
        return "US"
    if norm in ("CN", "CN_A"):
        return "CN"
    if norm in ("CRYPTO", "CRYPTO_24X7"):
        return "CRYPTO"
    raise InvalidDatasetProfileError(
        f"Unsupported market={market!r}; expected one of {CANONICAL_MARKETS}"
    )


def _validate_precision_contract(
    *,
    precision_policy: Any = STRICT_FP32_POLICY,
    allow_tf32: Any = False,
    autocast_enabled: Any = False,
    use_bf16_ns: Any = False,
) -> None:
    if type(precision_policy) is not str or precision_policy.strip().lower() != STRICT_FP32_POLICY:
        raise PrecisionPolicyViolationError(
            f"PRECISION_POLICY_VIOLATION: precision_policy={precision_policy!r} rejected; "
            f"only {STRICT_FP32_POLICY!r} is permitted (0 BF16/FP16/FP8/TF32)."
        )
    if _require_strict_bool(allow_tf32, "allow_tf32"):
        raise PrecisionPolicyViolationError(
            "PRECISION_POLICY_VIOLATION: allow_tf32=True is strictly forbidden."
        )
    if _require_strict_bool(autocast_enabled, "autocast_enabled"):
        raise PrecisionPolicyViolationError(
            "PRECISION_POLICY_VIOLATION: autocast_enabled=True is strictly forbidden."
        )
    if _require_strict_bool(use_bf16_ns, "use_bf16_ns"):
        raise PrecisionPolicyViolationError(
            "PRECISION_POLICY_VIOLATION: use_bf16_ns=True is strictly forbidden (strict FP32 NS)."
        )


# ---------------------------------------------------------------------------
# Hardware Profile Dataclass & Verified Presets
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class HardwareProfile:
    """Verified Blackwell hardware profile governing strict-FP32 VRAM & MPS admission."""

    profile_id: str
    device_name: str
    arch: str
    num_gpus: int
    total_vram_gib: float
    hard_vram_cap_gib: float
    per_gpu_hard_vram_cap_gib: float
    sms_per_gpu: int
    l2_cache_mib: int
    smem_bytes_per_cta: int
    fp32_tflops_per_gpu: float
    bandwidth_gbs_per_gpu: float
    pcie_h2d_gbs: float
    cuda_ctx_mib: float
    supports_cuda_mps: bool
    max_mps_workers_per_gpu: int
    max_interleaved_lanes: int
    is_unified_memory: bool
    host_ram_gib: float

    def to_json_dict(self) -> dict[str, Any]:
        return _sanitize_json_strict(
            {
                "arch": self.arch,
                "bandwidth_gbs_per_gpu": self.bandwidth_gbs_per_gpu,
                "cuda_ctx_mib": self.cuda_ctx_mib,
                "device_name": self.device_name,
                "fp32_tflops_per_gpu": self.fp32_tflops_per_gpu,
                "hard_vram_cap_gib": self.hard_vram_cap_gib,
                "host_ram_gib": self.host_ram_gib,
                "is_unified_memory": self.is_unified_memory,
                "l2_cache_mib": self.l2_cache_mib,
                "max_interleaved_lanes": self.max_interleaved_lanes,
                "max_mps_workers_per_gpu": self.max_mps_workers_per_gpu,
                "num_gpus": self.num_gpus,
                "pcie_h2d_gbs": self.pcie_h2d_gbs,
                "per_gpu_hard_vram_cap_gib": self.per_gpu_hard_vram_cap_gib,
                "profile_id": self.profile_id,
                "smem_bytes_per_cta": self.smem_bytes_per_cta,
                "sms_per_gpu": self.sms_per_gpu,
                "supports_cuda_mps": self.supports_cuda_mps,
                "total_vram_gib": self.total_vram_gib,
            }
        )


HARDWARE_PRESETS: Mapping[str, HardwareProfile] = MappingProxyType(
    {
        "RTX5050_8G": HardwareProfile(
            profile_id="RTX5050_8G",
            device_name="NVIDIA GeForce RTX 5050 Laptop GPU (GB207, WSL2 WDDM2)",
            arch="sm_120",
            num_gpus=1,
            total_vram_gib=8.0,
            hard_vram_cap_gib=5400.0 / 1024.0,  # Exact 5,400 MiB (90% = 4,860 MiB, AS6-01!)
            per_gpu_hard_vram_cap_gib=5400.0 / 1024.0,
            sms_per_gpu=20,
            l2_cache_mib=32,
            smem_bytes_per_cta=98_304,
            fp32_tflops_per_gpu=13.63,
            bandwidth_gbs_per_gpu=384.0,
            pcie_h2d_gbs=12.0,
            cuda_ctx_mib=416.0,
            supports_cuda_mps=False,
            max_mps_workers_per_gpu=1,
            max_interleaved_lanes=3,
            is_unified_memory=False,
            host_ram_gib=9.71,
        ),
        "G4_96G": HardwareProfile(
            profile_id="G4_96G",
            device_name="1x NVIDIA RTX PRO 6000 Blackwell Server Edition (GB202, Linux ECC)",
            arch="sm_120",
            num_gpus=1,
            total_vram_gib=96.0,
            hard_vram_cap_gib=86_016.0 / 1024.0,  # Exact 86,016 MiB = 84.0 GiB (90%=77,414.4 MiB)
            per_gpu_hard_vram_cap_gib=86_016.0 / 1024.0,
            sms_per_gpu=188,
            l2_cache_mib=128,
            smem_bytes_per_cta=98_304,
            fp32_tflops_per_gpu=75.26,  # Live measured mars-g4-1 FP32 TFLOPS (AS6-01!)
            bandwidth_gbs_per_gpu=1453.7,  # Live measured mars-g4-1 GDDR7 GB/s (AS6-01!)
            pcie_h2d_gbs=56.6,  # Live measured mars-g4-1 PCIe H2D GB/s
            cuda_ctx_mib=580.0,
            supports_cuda_mps=True,
            max_mps_workers_per_gpu=8,
            max_interleaved_lanes=8,
            is_unified_memory=False,
            host_ram_gib=176.0,
        ),
        "2xG4_192G": HardwareProfile(
            profile_id="2xG4_192G",
            device_name="2x NVIDIA RTX PRO 6000 Blackwell Server Edition (GB202, Linux ECC)",
            arch="sm_120",
            num_gpus=2,
            total_vram_gib=192.0,
            hard_vram_cap_gib=2.0 * (86_016.0 / 1024.0),  # 2 x 86,016 MiB = 168.0 GiB
            per_gpu_hard_vram_cap_gib=86_016.0 / 1024.0,
            sms_per_gpu=188,
            l2_cache_mib=128,
            smem_bytes_per_cta=98_304,
            fp32_tflops_per_gpu=75.26,  # Live measured mars-g4-1 FP32 TFLOPS (AS6-01!)
            bandwidth_gbs_per_gpu=1453.7,  # Live measured mars-g4-1 GDDR7 GB/s (AS6-01!)
            pcie_h2d_gbs=56.6,
            cuda_ctx_mib=580.0,
            supports_cuda_mps=True,
            max_mps_workers_per_gpu=8,
            max_interleaved_lanes=16,
            is_unified_memory=False,
            host_ram_gib=256.0,
        ),
        "DGX_GB10_121G": HardwareProfile(
            profile_id="DGX_GB10_121G",
            device_name="NVIDIA DGX Spark GB10 Blackwell (sm_121, Unified LPDDR5X)",
            arch="sm_121",
            num_gpus=1,
            total_vram_gib=121.0,
            hard_vram_cap_gib=54.0,
            per_gpu_hard_vram_cap_gib=54.0,
            sms_per_gpu=48,
            l2_cache_mib=48,
            smem_bytes_per_cta=98_304,
            fp32_tflops_per_gpu=31.0,
            bandwidth_gbs_per_gpu=273.0,
            pcie_h2d_gbs=273.0,
            cuda_ctx_mib=512.0,
            supports_cuda_mps=False,
            max_mps_workers_per_gpu=1,
            max_interleaved_lanes=2,
            is_unified_memory=True,
            host_ram_gib=121.0,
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
        "colab_g4": "G4_96G",
        "mars-g4-1": "G4_96G",
        "2xg4_192g": "2xG4_192G",
        "2x_g4_192g": "2xG4_192G",
        "2x_rtx_pro_6000": "2xG4_192G",
        "2x_rtx_pro_6000_192g": "2xG4_192G",
        "dual_rtx_pro_6000": "2xG4_192G",
        "g4_standard_96": "2xG4_192G",
        "dgx_gb10_121g": "DGX_GB10_121G",
        "gb10": "DGX_GB10_121G",
        "gb10_sm121": "DGX_GB10_121G",
    }
)


def _validate_hardware_profile(hw: HardwareProfile) -> HardwareProfile:
    if not isinstance(hw, HardwareProfile):
        raise InvalidArchitectureConstraintError(
            f"hardware_profile must be HardwareProfile or preset str, got {type(hw).__name__}"
        )
    if hw.arch not in ("sm_100", "sm_120", "sm_121"):
        raise InvalidArchitectureConstraintError(
            f"UNSUPPORTED_NON_BLACKWELL_ARCH: arch={hw.arch!r}; only Blackwell sm_100/sm_120/sm_121"
        )
    num_g = _require_strict_int(hw.num_gpus, "hardware.num_gpus", min_value=1, max_value=8)
    tot_v = _require_finite_fp64(hw.total_vram_gib, "hardware.total_vram_gib", min_open=0.0)
    hard_v = _require_finite_fp64(hw.hard_vram_cap_gib, "hardware.hard_vram_cap_gib", min_open=0.0)
    per_v = _require_finite_fp64(
        hw.per_gpu_hard_vram_cap_gib, "hardware.per_gpu_hard_vram_cap_gib", min_open=0.0
    )
    if hard_v > tot_v + 1e-9:
        raise InvalidArchitectureConstraintError(
            f"hard_vram_cap_gib ({hard_v}) cannot exceed total_vram_gib ({tot_v})"
        )
    if per_v > hard_v + 1e-9:
        raise InvalidArchitectureConstraintError(
            f"per_gpu_hard_vram_cap_gib ({per_v}) cannot exceed hard_vram_cap_gib ({hard_v})"
        )
    if per_v * float(num_g) < hard_v - 1e-6:
        raise InvalidArchitectureConstraintError(
            f"num_gpus * per_gpu_hard_vram_cap_gib ({num_g * per_v}) < hard_vram_cap_gib ({hard_v})"
        )
    _require_strict_int(hw.sms_per_gpu, "hardware.sms_per_gpu", min_value=1)
    _require_strict_int(hw.smem_bytes_per_cta, "hardware.smem_bytes_per_cta", min_value=16384)
    _require_finite_fp64(hw.fp32_tflops_per_gpu, "hardware.fp32_tflops_per_gpu", min_open=0.0)
    _require_finite_fp64(hw.bandwidth_gbs_per_gpu, "hardware.bandwidth_gbs_per_gpu", min_open=0.0)
    _require_finite_fp64(hw.pcie_h2d_gbs, "hardware.pcie_h2d_gbs", min_open=0.0)
    _require_finite_fp64(hw.cuda_ctx_mib, "hardware.cuda_ctx_mib", min_closed=0.0)
    _require_strict_bool(hw.supports_cuda_mps, "hardware.supports_cuda_mps")
    _require_strict_int(
        hw.max_mps_workers_per_gpu,
        "hardware.max_mps_workers_per_gpu",
        min_value=1,
        max_value=8,
    )
    _require_strict_int(hw.max_interleaved_lanes, "hardware.max_interleaved_lanes", min_value=1)
    _require_strict_bool(hw.is_unified_memory, "hardware.is_unified_memory")
    _require_finite_fp64(hw.host_ram_gib, "hardware.host_ram_gib", min_open=0.0)
    if hw.is_unified_memory and num_g != 1:
        raise InvalidArchitectureConstraintError(
            f"Unified-memory hardware {hw.profile_id!r} supports num_gpus=1 only, got {num_g}"
        )
    return hw


def get_hardware_profile(profile: str | HardwareProfile) -> HardwareProfile:
    """Resolve and validate a canonical Blackwell hardware profile."""
    if isinstance(profile, HardwareProfile):
        return _validate_hardware_profile(profile)
    if type(profile) is not str:
        raise InvalidArchitectureConstraintError(
            f"hardware_profile must be str or HardwareProfile, got {type(profile).__name__}"
        )
    key = profile.strip().lower()
    if key in ("h100", "h100_80g", "sm_90", "colab_h100"):
        raise InvalidArchitectureConstraintError(
            f"UNSUPPORTED_HOPPER_HARDWARE: {profile!r} (sm_90) is excluded; "
            f"use one of {tuple(HARDWARE_PRESETS.keys())}"
        )
    canonical = _HARDWARE_ALIASES.get(key)
    if canonical is None:
        raise InvalidArchitectureConstraintError(
            f"Unknown hardware profile {profile!r}; valid presets: {tuple(HARDWARE_PRESETS.keys())}"
        )
    return HARDWARE_PRESETS[canonical]


# ---------------------------------------------------------------------------
# Deliverable 1: Causal Train-Only Dataset Inspector (`inspect_dataset_profile`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DatasetProfile:
    """Immutable causal train-only dataset summary (`<= train_end_day`, zero peek)."""

    market: Literal["US", "CN", "CRYPTO"]
    train_start_day: int
    train_end_day: int
    t_train: int
    d_in: int
    n_active_min: int
    n_active_p50: float
    n_active_p95: float
    n_active_max: int
    raw_panel_observations: int
    ds1_sessions: int
    ds2_sessions: int
    ds1_fraction: float
    ds2_fraction: float
    pre2006_ds2_sessions: int
    post2009_ds2_sessions: int
    mean_pairwise_corr: float
    cs_eff_breadth: float
    cs_participation_ratio: float
    cs_eff_breadth_raw: float
    cs_eff_breadth_idio: float
    nw_autocorr_inflation: float
    label_horizon_days: int
    t_eff: float
    n_eff_total: float
    effective_info_ratio: float
    feature_rank_proxy: float
    modality_richness_factor: float
    enforce_discovery_seal: bool
    forbid_reserve: bool
    profile_sha256: str

    def to_json_dict(self) -> dict[str, Any]:
        return _sanitize_json_strict(
            {
                "cs_eff_breadth": self.cs_eff_breadth,
                "cs_eff_breadth_idio": self.cs_eff_breadth_idio,
                "cs_eff_breadth_raw": self.cs_eff_breadth_raw,
                "cs_participation_ratio": self.cs_participation_ratio,
                "d_in": self.d_in,
                "ds1_fraction": self.ds1_fraction,
                "ds1_sessions": self.ds1_sessions,
                "ds2_fraction": self.ds2_fraction,
                "ds2_sessions": self.ds2_sessions,
                "effective_info_ratio": self.effective_info_ratio,
                "enforce_discovery_seal": self.enforce_discovery_seal,
                "feature_rank_proxy": self.feature_rank_proxy,
                "forbid_reserve": self.forbid_reserve,
                "label_horizon_days": self.label_horizon_days,
                "market": self.market,
                "mean_pairwise_corr": self.mean_pairwise_corr,
                "modality_richness_factor": self.modality_richness_factor,
                "n_active_max": self.n_active_max,
                "n_active_min": self.n_active_min,
                "n_active_p50": self.n_active_p50,
                "n_active_p95": self.n_active_p95,
                "n_eff_total": self.n_eff_total,
                "nw_autocorr_inflation": self.nw_autocorr_inflation,
                "post2009_ds2_sessions": self.post2009_ds2_sessions,
                "pre2006_ds2_sessions": self.pre2006_ds2_sessions,
                "profile_sha256": self.profile_sha256,
                "raw_panel_observations": self.raw_panel_observations,
                "t_eff": self.t_eff,
                "t_train": self.t_train,
                "train_end_day": self.train_end_day,
                "train_start_day": self.train_start_day,
            }
        )


def _audit_forbidden_sources(source_names: Sequence[str] | None) -> None:
    if source_names is None:
        return
    if isinstance(source_names, (str, bytes)):
        raise InvalidDatasetProfileError("source_names must be a sequence of strings, not str")
    for idx, raw in enumerate(source_names):
        if type(raw) is not str:
            raise InvalidDatasetProfileError(
                f"source_names[{idx}] must be str, got {type(raw).__name__}"
            )
        low = raw.strip().lower().replace("\\", "/")
        if not low:
            raise InvalidDatasetProfileError(
                f"source_names[{idx}] must be a non-empty non-whitespace string"
            )
        for tok in FORBIDDEN_SOURCE_TOKENS:
            if tok in low:
                raise AutoSizeSealViolationError(
                    f"FORBIDDEN_SOURCE_SEAL_VIOLATION: source {raw!r} matches forbidden token "
                    f"{tok!r} (zero scaler_train.json / Mode B / EVAL / Reserve allowed)."
                )
        exact_toks = {t for t in _SOURCE_TOKEN_SPLIT_RE.split(low) if t}
        bad_exact = exact_toks & FORBIDDEN_EXACT_SOURCE_TOKENS
        if bad_exact:
            raise AutoSizeSealViolationError(
                f"FORBIDDEN_SOURCE_SEAL_VIOLATION: source {raw!r} matches forbidden exact "
                f"token(s) {sorted(bad_exact)}."
            )


def _fp64_hex(val: float) -> str:
    """Lossless IEEE-754 binary64 hex identity normalizing signed zero (-0.0 -> +0.0)."""
    f = float(val)
    return (0.0 if f == 0.0 else f).hex()


def _preflight_dense_corr_dim(val: Any, name: str) -> None:
    """Reject oversized dense [N,N] correlation inputs BEFORE contiguous FP64 conversion!"""
    if isinstance(val, np.ma.MaskedArray):
        raise InvalidDatasetProfileError(f"{name} must not be a numpy.ma.MaskedArray")
    if isinstance(val, np.ndarray):
        if val.ndim != 2:
            raise InvalidDatasetProfileError(f"{name} must be square 2-D, got {val.shape}")
        if val.shape[0] != val.shape[1]:
            raise InvalidDatasetProfileError(f"{name} must be square 2-D, got {val.shape}")
        if max(val.shape) > MAX_DENSE_CORR_DIM:
            raise InvalidDatasetProfileError(
                f"DENSE_CORR_MATRIX_TOO_LARGE: {name} dim={max(val.shape)} > {MAX_DENSE_CORR_DIM}; "
                "pass O(NK) cs_factor_loadings + cs_idio_variances instead of O(N^2) dense R!"
            )
        return
    if isinstance(val, (str, bytes)):
        raise InvalidDatasetProfileError(f"{name} must be a 2-D numeric array, not str/bytes")
    if isinstance(val, Sequence):
        n_rows = len(val)
        if n_rows > MAX_DENSE_CORR_DIM:
            raise InvalidDatasetProfileError(
                f"DENSE_CORR_MATRIX_TOO_LARGE: {name} dim={n_rows} > {MAX_DENSE_CORR_DIM}; "
                "pass O(NK) cs_factor_loadings + cs_idio_variances instead of O(N^2) dense R!"
            )
        for row in val:
            if isinstance(row, np.ndarray):
                if type(row) is not np.ndarray or row.ndim != 1:
                    raise InvalidDatasetProfileError(
                        f"{name} ndarray rows must be 1-D, got {getattr(row, 'shape', None)}"
                    )
                if int(row.shape[0]) > MAX_DENSE_CORR_DIM:
                    raise InvalidDatasetProfileError(
                        f"DENSE_CORR_MATRIX_TOO_LARGE: {name} dim={int(row.shape[0])} > "
                        f"{MAX_DENSE_CORR_DIM}; pass O(NK) cs_factor_loadings + "
                        "cs_idio_variances instead of O(N^2) dense R!"
                    )
            elif isinstance(row, Sequence) and not isinstance(row, (str, bytes)):
                n_cols = len(row)
                if n_cols > MAX_DENSE_CORR_DIM:
                    raise InvalidDatasetProfileError(
                        f"DENSE_CORR_MATRIX_TOO_LARGE: {name} dim={n_cols} > "
                        f"{MAX_DENSE_CORR_DIM}; pass O(NK) cs_factor_loadings + "
                        "cs_idio_variances instead of O(N^2) dense R!"
                    )
                for cell in row:
                    if isinstance(cell, (str, bytes)) or not np.isscalar(cell):
                        raise InvalidDatasetProfileError(
                            f"{name} cells must be numeric scalars, got {type(cell).__name__}"
                        )
            else:
                raise InvalidDatasetProfileError(
                    f"{name} must be 2-D numeric sequence, got row {type(row).__name__}"
                )


def _preflight_factor_inputs(factor_loadings: Any, idio_variances: Any) -> None:
    """Reject oversized/malformed factor loadings & idio variances BEFORE FP64 allocation!"""
    if isinstance(factor_loadings, (str, bytes)):
        raise InvalidDatasetProfileError(
            "INVALID_FACTOR_LOADING_SHAPE: cs_factor_loadings must be numeric, not str/bytes"
        )
    if isinstance(factor_loadings, np.ma.MaskedArray):
        raise InvalidDatasetProfileError("cs_factor_loadings must not be a numpy.ma.MaskedArray")
    if isinstance(factor_loadings, np.ndarray):
        if type(factor_loadings) is not np.ndarray:
            raise InvalidDatasetProfileError(
                "cs_factor_loadings must be exact numpy.ndarray, "
                f"got {type(factor_loadings).__name__}"
            )
        if factor_loadings.ndim != 2:
            raise InvalidDatasetProfileError(
                "INVALID_FACTOR_LOADING_SHAPE: cs_factor_loadings must be 2-D [N, K], "
                f"got shape {factor_loadings.shape}"
            )
        n_rows = int(factor_loadings.shape[0])
        k_cols = int(factor_loadings.shape[1])
        if not (1 <= n_rows <= MAX_ASSETS) or not (1 <= k_cols <= MAX_FACTOR_K):
            raise InvalidDatasetProfileError(
                f"INVALID_FACTOR_LOADING_SHAPE: cs_factor_loadings shape {factor_loadings.shape} "
                f"invalid (require 1<=N<={MAX_ASSETS}, 1<=K<={MAX_FACTOR_K})"
            )
    elif isinstance(factor_loadings, (list, tuple)):
        n_rows = len(factor_loadings)
        if not (1 <= n_rows <= MAX_ASSETS):
            raise InvalidDatasetProfileError(
                f"INVALID_FACTOR_LOADING_SHAPE: cs_factor_loadings row count {n_rows} invalid "
                f"(require 1<=N<={MAX_ASSETS})"
            )
        expected_k: int | None = None
        for row in factor_loadings:
            if isinstance(row, np.ma.MaskedArray):
                raise InvalidDatasetProfileError(
                    "cs_factor_loadings must not contain numpy.ma.MaskedArray"
                )
            if isinstance(row, np.ndarray):
                if (
                    type(row) is not np.ndarray
                    or row.ndim != 1
                    or row.dtype == np.bool_
                    or row.dtype.kind not in ("i", "f")
                ):
                    raise InvalidDatasetProfileError(
                        "INVALID_FACTOR_LOADING_SHAPE: cs_factor_loadings rows must be 1-D numeric"
                    )
                r_len = int(row.shape[0])
            elif isinstance(row, (list, tuple)):
                r_len = len(row)
                if not (1 <= r_len <= MAX_FACTOR_K):
                    raise InvalidDatasetProfileError(
                        f"INVALID_FACTOR_LOADING_SHAPE: cs_factor_loadings row width {r_len} "
                        f"invalid (require 1<=K<={MAX_FACTOR_K})"
                    )
                for cell in row:
                    if isinstance(cell, (bool, np.bool_)):
                        raise InvalidDatasetProfileError(
                            "cs_factor_loadings cannot contain boolean values"
                        )
                    if isinstance(cell, (str, bytes)) or not np.isscalar(cell):
                        raise InvalidDatasetProfileError(
                            "INVALID_FACTOR_LOADING_SHAPE: cs_factor_loadings cells must be "
                            f"numeric scalars, got {type(cell).__name__}"
                        )
            else:
                raise InvalidDatasetProfileError(
                    "INVALID_FACTOR_LOADING_SHAPE: cs_factor_loadings must be 2-D numeric sequence"
                )
            if not (1 <= r_len <= MAX_FACTOR_K):
                raise InvalidDatasetProfileError(
                    f"INVALID_FACTOR_LOADING_SHAPE: cs_factor_loadings row width {r_len} invalid "
                    f"(require 1<=K<={MAX_FACTOR_K})"
                )
            if expected_k is None:
                expected_k = r_len
            elif r_len != expected_k:
                raise InvalidDatasetProfileError(
                    f"INVALID_FACTOR_LOADING_SHAPE: ragged cs_factor_loadings rows "
                    f"({r_len} != {expected_k})"
                )
    else:
        raise InvalidDatasetProfileError(
            "cs_factor_loadings must be ndarray, list, or tuple, "
            f"got {type(factor_loadings).__name__}"
        )

    if isinstance(idio_variances, (str, bytes)):
        raise InvalidDatasetProfileError(
            "INVALID_IDIO_VARIANCES_SHAPE: cs_idio_variances must be numeric, not str/bytes"
        )
    if isinstance(idio_variances, np.ma.MaskedArray):
        raise InvalidDatasetProfileError("cs_idio_variances must not be a numpy.ma.MaskedArray")
    if isinstance(idio_variances, np.ndarray):
        if type(idio_variances) is not np.ndarray:
            raise InvalidDatasetProfileError(
                "cs_idio_variances must be exact numpy.ndarray, "
                f"got {type(idio_variances).__name__}"
            )
        if idio_variances.ndim != 1:
            raise InvalidDatasetProfileError(
                "INVALID_IDIO_VARIANCES_SHAPE: cs_idio_variances must be 1-D [N], "
                f"got shape {idio_variances.shape}"
            )
        d_len = int(idio_variances.shape[0])
    elif isinstance(idio_variances, (list, tuple)):
        d_len = len(idio_variances)
        if not (1 <= d_len <= MAX_ASSETS) or d_len != n_rows:
            raise InvalidDatasetProfileError(
                f"INVALID_IDIO_VARIANCES_SHAPE: cs_idio_variances length {d_len} invalid "
                f"(require == N={n_rows} <= {MAX_ASSETS})"
            )
        for v in idio_variances:
            if isinstance(v, (bool, np.bool_)):
                raise InvalidDatasetProfileError("cs_idio_variances cannot contain boolean values")
            if isinstance(v, (str, bytes)) or not np.isscalar(v):
                raise InvalidDatasetProfileError(
                    "INVALID_IDIO_VARIANCES_SHAPE: cs_idio_variances must contain numeric "
                    f"scalars, got {type(v).__name__}"
                )
    else:
        raise InvalidDatasetProfileError(
            "cs_idio_variances must be ndarray, list, or tuple, "
            f"got {type(idio_variances).__name__}"
        )
    if not (1 <= d_len <= MAX_ASSETS) or d_len != n_rows:
        raise InvalidDatasetProfileError(
            f"INVALID_IDIO_VARIANCES_SHAPE: cs_idio_variances length {d_len} invalid "
            f"(require == N={n_rows} <= {MAX_ASSETS})"
        )


def _preflight_eigenvalues_dim(val: Any, name: str) -> None:
    """Reject oversized or non-1D eigenvalue arrays BEFORE contiguous FP64 conversion!"""
    if isinstance(val, np.ma.MaskedArray):
        raise InvalidDatasetProfileError(f"{name} must not be a numpy.ma.MaskedArray")
    if isinstance(val, np.ndarray):
        if val.ndim != 1:
            raise InvalidDatasetProfileError(f"{name} eigenvalues must be 1-D, got {val.shape}")
        if not (1 <= int(val.shape[0]) <= MAX_ASSETS):
            raise InvalidDatasetProfileError(
                f"{name} length {val.shape[0]} invalid (require 1<=N<={MAX_ASSETS})"
            )
        return
    if isinstance(val, (list, tuple)):
        if not (1 <= len(val) <= MAX_ASSETS):
            raise InvalidDatasetProfileError(
                f"{name} length {len(val)} invalid (require 1<=N<={MAX_ASSETS})"
            )
        for v in val:
            if isinstance(v, (str, bytes)) or not np.isscalar(v):
                raise InvalidDatasetProfileError(
                    f"INVALID_VECTOR_SHAPE: {name} must contain scalar leaves, "
                    f"got {type(v).__name__}"
                )


def _factor_breadth_and_pr_fp64(
    factor_loadings: np.ndarray, idio_variances: np.ndarray
) -> tuple[float, float]:
    """Compute exact mean-estimation breadth & PR from R = B B^T + diag(D).

    Uses O(NK^2) arithmetic and O(NK + K^2) storage (zero [N, N] allocation, zero O(N^3) SVD!).
    """
    if factor_loadings.ndim != 2:
        raise InvalidDatasetProfileError(
            f"cs_factor_loadings must be 2-D [N, K], got {factor_loadings.shape}"
        )
    if idio_variances.ndim != 1:
        raise InvalidDatasetProfileError(
            f"cs_idio_variances must be 1-D [N], got {idio_variances.shape}"
        )
    n_dim, k_fac = int(factor_loadings.shape[0]), int(factor_loadings.shape[1])
    if n_dim < 1 or n_dim > MAX_ASSETS or k_fac < 1 or k_fac > MAX_FACTOR_K:
        raise InvalidDatasetProfileError(
            f"INVALID_FACTOR_LOADING_SHAPE: cs_factor_loadings shape {factor_loadings.shape} "
            f"invalid (require 1<=N<={MAX_ASSETS}, 1<=K<={MAX_FACTOR_K})"
        )
    if int(idio_variances.shape[0]) != n_dim:
        raise InvalidDatasetProfileError(
            f"cs_idio_variances length {idio_variances.shape[0]} != N={n_dim}"
        )
    if bool(np.any(idio_variances < -1e-12)):
        raise InvalidDatasetProfileError("cs_idio_variances must be non-negative")
    d_vec = np.maximum(idio_variances, 0.0)
    row_norm2 = np.sum(factor_loadings * factor_loadings, axis=1)
    diag_r = row_norm2 + d_vec
    if not bool(np.allclose(diag_r, 1.0, atol=1e-5)):
        raise InvalidDatasetProfileError(
            "Factor correlation model R = B B^T + diag(D) must have unit diagonal (1.0 +/- 1e-5)"
        )
    # 1. Exact mean-estimation breadth: M = (1^T 1)^2 / (1^T R 1) = N^2 / (||B^T 1||^2 + sum(D))
    col_sums = np.sum(factor_loadings, axis=0)  # [K]
    quad_1r1 = float(np.dot(col_sums, col_sums)) + math.fsum(d_vec.tolist())
    if quad_1r1 <= 0.0 or not math.isfinite(quad_1r1):
        raise InvalidDatasetProfileError("Factor correlation model has degenerate variance")
    mean_breadth = float(max(1.0, min(float(n_dim), (float(n_dim) * float(n_dim)) / quad_1r1)))

    # 2. Exact participation ratio: PR = (tr R)^2 / tr(R^2) in O(NK^2) (zero [N,N]!)
    gram_k = factor_loadings.T @ factor_loadings  # [K, K]
    tr_r = math.fsum(diag_r.tolist())
    tr_r2 = (
        float(np.sum(gram_k * gram_k))
        + 2.0 * math.fsum((d_vec * row_norm2).tolist())
        + math.fsum((d_vec * d_vec).tolist())
    )
    if tr_r2 <= 0.0 or not (math.isfinite(tr_r) and math.isfinite(tr_r2)):
        raise InvalidDatasetProfileError("Factor correlation model has degenerate PR")
    pr_val = float(max(1.0, min(float(n_dim), (tr_r * tr_r) / tr_r2)))
    return mean_breadth, pr_val


def _breadth_and_pr_from_spectrum_fp64(
    arr: np.ndarray, *, is_eigenvalues: bool, name: str
) -> tuple[float, float]:
    """Return distinct `(mean_estimation_breadth, participation_ratio)` (zero O(N^3) > 256!)."""
    if arr.size == 0:
        raise InvalidDatasetProfileError(f"{name} must be non-empty")
    if is_eigenvalues:
        if arr.ndim != 1:
            raise InvalidDatasetProfileError(f"{name} eigenvalues must be 1-D, got {arr.shape}")
        mx = float(np.max(np.abs(arr)))
        if mx == 0.0:
            raise InvalidDatasetProfileError(f"{name} spectrum is identically zero")
        scaled = arr / mx
        if bool(np.any(scaled < -1e-9)):
            raise InvalidDatasetProfileError(f"{name} contains negative eigenvalues")
        eig = np.maximum(scaled, 0.0)
        n_dim = int(eig.size)
        s1 = math.fsum(eig.tolist())
        s2 = math.fsum((eig * eig).tolist())
        if s2 <= 0.0 or not (math.isfinite(s1) and math.isfinite(s2)):
            raise InvalidDatasetProfileError(f"{name} has degenerate participation ratio")
        pr_val = float(max(1.0, min(float(n_dim), (s1 * s1) / s2)))
        lam_max = float(np.max(eig))
        mean_breadth = float(max(1.0, min(pr_val, s1 / max(lam_max, 1e-15))))
        return mean_breadth, pr_val

    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise InvalidDatasetProfileError(f"{name} must be square 2-D, got {arr.shape}")
    n_dim = int(arr.shape[0])
    if n_dim > MAX_DENSE_CORR_DIM:
        raise InvalidDatasetProfileError(
            f"DENSE_CORR_MATRIX_TOO_LARGE: {name} dim={n_dim} > {MAX_DENSE_CORR_DIM}; "
            "pass O(NK) cs_factor_loadings + cs_idio_variances instead of O(N^2)/O(N^3) dense R!"
        )
    if not bool(np.allclose(np.diag(arr), 1.0, atol=1e-6)):
        raise InvalidDatasetProfileError(
            f"{name} correlation matrix must have unit diagonal (1.0 +/- 1e-6)"
        )
    mx = float(np.max(np.abs(arr)))
    if mx == 0.0:
        raise InvalidDatasetProfileError(f"{name} matrix is identically zero")
    sc = arr / mx
    asym = float(np.max(np.abs(sc - sc.T)))
    if asym > 1e-7:
        raise InvalidDatasetProfileError(f"{name} is not symmetric (max asym={asym:.3e})")
    sym = 0.5 * (sc + sc.T)
    eig_raw = np.linalg.eigvalsh(sym)
    if not bool(np.all(np.isfinite(eig_raw))):
        raise InvalidDatasetProfileError(f"{name} produced non-finite eigenvalues")
    if float(np.min(eig_raw)) < -1e-6 * max(1.0, float(np.max(eig_raw))):
        raise InvalidDatasetProfileError(
            f"{name} is not PSD (min_eig={float(np.min(eig_raw)):.3e})"
        )
    sym_unscaled = 0.5 * (arr + arr.T)
    quad_1r1 = float(np.sum(sym_unscaled))
    if quad_1r1 <= 0.0 or not math.isfinite(quad_1r1):
        raise InvalidDatasetProfileError(f"{name} has non-positive quadratic sum 1^T R 1")
    mean_breadth = float(max(1.0, min(float(n_dim), (float(n_dim) * float(n_dim)) / quad_1r1)))
    tr_r = float(np.trace(sym_unscaled))
    tr_r2 = float(np.sum(sym_unscaled * sym_unscaled))
    if tr_r2 <= 0.0 or not (math.isfinite(tr_r) and math.isfinite(tr_r2)):
        raise InvalidDatasetProfileError(f"{name} has degenerate participation ratio")
    pr_val = float(max(1.0, min(float(n_dim), (tr_r * tr_r) / tr_r2)))
    return mean_breadth, pr_val


def _feature_rank_proxy_from_matrix_fp64(feat_mat: np.ndarray, d_in: int) -> float:
    """Compute exact FP64 Gram participation ratio effective rank `r_eff in [1, d_in]`."""
    if feat_mat.ndim != 2:
        raise InvalidDatasetProfileError(
            f"train_feature_sample must be 2-D [M, D_in], got {feat_mat.shape}"
        )
    if feat_mat.shape[0] < 2:
        raise InvalidDatasetProfileError(
            f"train_feature_sample requires >= 2 rows, got {feat_mat.shape[0]}"
        )
    if feat_mat.shape[1] != d_in:
        raise InvalidDatasetProfileError(
            f"train_feature_sample width {feat_mat.shape[1]} != d_in {d_in}"
        )
    mx_raw = float(np.max(np.abs(feat_mat)))
    if mx_raw == 0.0:
        return 1.0
    # Prescale before np.mean to prevent FP64 overflow on extreme 1e308 inputs under -W error
    feat_scaled = feat_mat / mx_raw
    centered = feat_scaled - np.mean(feat_scaled, axis=0, keepdims=True)
    mx = float(np.max(np.abs(centered)))
    if mx == 0.0:
        return 1.0
    sc = centered / mx
    # Use smaller Gram dimension for O(min(M, D)^2 * max(M, D)) without cuSOLVER
    if sc.shape[0] <= sc.shape[1]:
        gram = sc @ sc.T
    else:
        gram = sc.T @ sc
    gram = 0.5 * (gram + gram.T)
    eig = np.maximum(np.linalg.eigvalsh(gram), 0.0)
    s1 = math.fsum(eig.tolist())
    s2 = math.fsum((eig * eig).tolist())
    if s2 <= 0.0:
        return 1.0
    pr = (s1 * s1) / s2
    return float(max(1.0, min(float(d_in), pr)))


def _newey_west_inflation_fp64(autocorrs: Sequence[float] | np.ndarray) -> float:
    arr = _as_strict_fp64_nd(autocorrs, "return_autocorrs", expected_ndim=1)
    if arr.size == 0:
        return 1.0
    if bool(np.any(arr < -1.0 - 1e-12) or np.any(arr > 1.0 + 1e-12)):
        raise InvalidDatasetProfileError("return_autocorrs entries must lie in [-1.0, 1.0]")
    lag = int(arr.size)
    terms = [2.0 * (1.0 - float(k) / float(lag + 1)) * float(arr[k - 1]) for k in range(1, lag + 1)]
    return float(max(1.0, 1.0 + math.fsum(terms)))


def inspect_dataset_profile(
    *,
    epoch_days: Sequence[int] | np.ndarray,
    active_counts_by_day: Sequence[int] | np.ndarray,
    d_in: int,
    market: str = "US",
    train_end_day: int | None = None,
    allow_causal_truncation: bool = False,
    enforce_discovery_seal: bool = True,
    forbid_reserve: bool = True,
    label_horizon_days: int = 1,
    mean_pairwise_corr: float | None = None,
    cs_corr_matrix: np.ndarray | None = None,
    cs_eigenvalues: Sequence[float] | np.ndarray | None = None,
    cs_factor_loadings: Sequence[Sequence[float]] | np.ndarray | None = None,
    cs_idio_variances: Sequence[float] | np.ndarray | None = None,
    return_autocorrs: Sequence[float] | np.ndarray | None = None,
    train_feature_sample: np.ndarray | None = None,
    feature_rank_proxy: float | None = None,
    modality_richness_factor: float = 1.0,
    ds1_era_weight: float = 0.35,
    source_names: Sequence[str] | None = None,
) -> DatasetProfile:
    """Deterministically compute causal train-only dataset statistics (`<= train_end_day`).

    Enforces ALL hard seals BEFORE computing any statistic:
      - Rejects ``scaler_train.json`` / forbidden source tokens.
      - Rejects Mode B (``epoch_day >= 19723``).
      - Rejects discovery ``EVAL`` (``epoch_day > 18627`` when ``enforce_discovery_seal=True``).
      - Rejects ``2006-2009`` Reserve (``13149..14609`` when ``forbid_reserve=True``).
      - Rejects any ``epoch_day > train_end_day`` (dev/val/eval peek) unless
        ``allow_causal_truncation=True`` (which truncates strictly ``<= train_end_day``
        BEFORE inspecting active counts or features, while STILL rejecting sealed days).
    """
    _audit_forbidden_sources(source_names)
    mkt = _validate_market(market)
    d_in_i = _require_strict_int(d_in, "d_in", min_value=1, max_value=16384)
    disc_seal = _require_strict_bool(enforce_discovery_seal, "enforce_discovery_seal")
    forbid_res = _require_strict_bool(forbid_reserve, "forbid_reserve")
    if (not disc_seal) or (not forbid_res):
        raise AutoSizeSealViolationError(
            "DISCOVERY_SEALS_REQUIRED: enforce_discovery_seal and forbid_reserve must both be "
            "True (unconditional <= 18627 discovery & 2006-2009 reserve seals, T6B-A-P0-02!)"
        )
    allow_trunc = _require_strict_bool(allow_causal_truncation, "allow_causal_truncation")
    lh_i = _require_strict_int(label_horizon_days, "label_horizon_days", min_value=1, max_value=365)
    mod_rich = _require_finite_fp64(
        modality_richness_factor,
        "modality_richness_factor",
        min_open=0.0,
        max_closed=1.0,
    )
    ds1_w = _require_finite_fp64(ds1_era_weight, "ds1_era_weight", min_open=0.0, max_closed=1.0)

    # Pre-materialization seal checks on train_end_day BEFORE converting any array!
    end_i: int | None = None
    if train_end_day is not None:
        end_i = _require_strict_int(
            train_end_day,
            "train_end_day",
            min_value=MIN_VALID_EPOCH_DAY,
            max_value=MODE_B_EPOCH_DAY + 36500,
        )
        if end_i >= MODE_B_EPOCH_DAY:
            raise AutoSizeSealViolationError(
                f"MODE_B_SEAL_VIOLATION: train_end_day={end_i} >= {MODE_B_EPOCH_DAY}"
            )
        if disc_seal and end_i > DISCOVERY_MAX_EPOCH_DAY:
            raise AutoSizeSealViolationError(
                f"EVAL_DISCOVERY_SEAL_VIOLATION: train_end_day={end_i} > {DISCOVERY_MAX_EPOCH_DAY}"
            )
        if forbid_res and (RESERVE_2006_START_DAY <= end_i <= RESERVE_2009_END_DAY):
            raise AutoSizeSealViolationError(
                f"RESERVE_2006_2009_SEAL_VIOLATION: train_end_day={end_i} inside sealed reserve"
            )

    # Pre-materialization seal checks on epoch_days BEFORE touching active_counts_by_day!
    days_arr = _as_strict_int64_1d(epoch_days, "epoch_days")
    if days_arr.size == 0:
        raise InvalidDatasetProfileError("T=0 rejected: epoch_days must be non-empty")
    if int(np.min(days_arr)) < MIN_VALID_EPOCH_DAY:
        raise InvalidDatasetProfileError(
            f"Invalid epoch_day {int(np.min(days_arr))} < MIN_VALID_EPOCH_DAY={MIN_VALID_EPOCH_DAY}"
        )
    if days_arr.size > 1 and bool(np.any(np.diff(days_arr) <= 0)):
        raise InvalidDatasetProfileError(
            "epoch_days must be strictly increasing with zero duplicates"
        )

    # Hard seals BEFORE materializing active_counts_by_day or any feature/corr array
    max_raw_day = int(np.max(days_arr))
    if max_raw_day >= MODE_B_EPOCH_DAY:
        raise AutoSizeSealViolationError(
            f"MODE_B_SEAL_VIOLATION: epoch_day={max_raw_day} >= {MODE_B_EPOCH_DAY} (2024-01-01)"
        )
    if max_raw_day > DISCOVERY_MAX_EPOCH_DAY:
        raise AutoSizeSealViolationError(
            f"EVAL_DISCOVERY_SEAL_VIOLATION: epoch_day={max_raw_day} > "
            f"{DISCOVERY_MAX_EPOCH_DAY} (2020-12-31 discovery seal)"
        )
    res_mask = (days_arr >= RESERVE_2006_START_DAY) & (days_arr <= RESERVE_2009_END_DAY)
    if bool(np.any(res_mask)):
        bad_d = int(days_arr[res_mask][0])
        raise AutoSizeSealViolationError(
            f"RESERVE_2006_2009_SEAL_VIOLATION: epoch_day={bad_d} lies inside sealed "
            f"2006-2009 reserve [{RESERVE_2006_START_DAY}, {RESERVE_2009_END_DAY}]"
        )

    # Determine causal prefix [:stop] BEFORE touching active_counts_by_day or feature suffix!
    raw_days_len = int(days_arr.size)
    stop = raw_days_len
    if end_i is not None:
        stop = int(np.searchsorted(days_arr, end_i, side="right"))
        if stop < raw_days_len:
            if not allow_trunc:
                raise AutoSizeSealViolationError(
                    f"CAUSAL_TRAIN_PEEK_VIOLATION: found {raw_days_len - stop} session(s) "
                    f"with epoch_day > train_end_day={end_i} (max={max_raw_day}); zero dev/val/"
                    "eval peek permitted!"
                )
            if (
                cs_corr_matrix is not None
                or cs_eigenvalues is not None
                or cs_factor_loadings is not None
                or cs_idio_variances is not None
            ):
                raise AutoSizeSealViolationError(
                    "CAUSAL_TRAIN_PEEK_VIOLATION: unindexed cross-sectional correlation/factor "
                    "stats cannot be causally truncated under allow_causal_truncation=True; "
                    "pre-compute strictly <= train_end_day!"
                )
            if stop == 0:
                raise InvalidDatasetProfileError(
                    f"T=0 after causal truncation <= train_end_day={end_i}"
                )
            days_arr = days_arr[:stop]

    # Validate row count WITHOUT inspecting discarded suffix (> train_end_day), then convert [:stop]
    if stop < raw_days_len:
        if isinstance(active_counts_by_day, np.ndarray):
            if active_counts_by_day.ndim != 1 or int(active_counts_by_day.shape[0]) != raw_days_len:
                raise InvalidDatasetProfileError(
                    f"Length mismatch: len(epoch_days)={raw_days_len} != "
                    f"active_counts_by_day.shape={active_counts_by_day.shape}"
                )
            counts_arr = _as_strict_int64_1d(active_counts_by_day[:stop], "active_counts_by_day")
        elif isinstance(active_counts_by_day, Sequence) and not isinstance(
            active_counts_by_day, (str, bytes)
        ):
            if len(active_counts_by_day) != raw_days_len:
                raise InvalidDatasetProfileError(
                    f"Length mismatch: len(epoch_days)={raw_days_len} != "
                    f"len(active_counts_by_day)={len(active_counts_by_day)}"
                )
            counts_arr = _as_strict_int64_1d(active_counts_by_day[:stop], "active_counts_by_day")
        else:
            counts_full = _as_strict_int64_1d(active_counts_by_day, "active_counts_by_day")
            if counts_full.size != raw_days_len:
                raise InvalidDatasetProfileError(
                    f"Length mismatch: len(epoch_days)={raw_days_len} != "
                    f"len(active_counts_by_day)={counts_full.size}"
                )
            counts_arr = counts_full[:stop]

        if train_feature_sample is not None:
            if isinstance(train_feature_sample, np.ndarray):
                if train_feature_sample.ndim != 2:
                    raise InvalidDatasetProfileError(
                        f"train_feature_sample must be 2-D, got {train_feature_sample.shape}"
                    )
                if int(train_feature_sample.shape[0]) != raw_days_len:
                    raise AutoSizeSealViolationError(
                        "CAUSAL_TRAIN_PEEK_VIOLATION: train_feature_sample row count "
                        f"({int(train_feature_sample.shape[0])}) != len(epoch_days) "
                        f"({raw_days_len}) under allow_causal_truncation=True; pre-slice <= cutoff!"
                    )
                train_feature_sample = train_feature_sample[:stop]
            elif isinstance(train_feature_sample, Sequence) and not isinstance(
                train_feature_sample, (str, bytes)
            ):
                if len(train_feature_sample) != raw_days_len:
                    raise AutoSizeSealViolationError(
                        "CAUSAL_TRAIN_PEEK_VIOLATION: train_feature_sample row count "
                        f"({len(train_feature_sample)}) != len(epoch_days) ({raw_days_len}) under "
                        "allow_causal_truncation=True; pre-slice <= train_end_day!"
                    )
                train_feature_sample = train_feature_sample[:stop]
            else:
                fmat_raw = _as_strict_fp64_nd(
                    train_feature_sample, "train_feature_sample", expected_ndim=2
                )
                if int(fmat_raw.shape[0]) != raw_days_len:
                    raise AutoSizeSealViolationError(
                        "CAUSAL_TRAIN_PEEK_VIOLATION: train_feature_sample row count "
                        f"({int(fmat_raw.shape[0])}) != len(epoch_days) ({raw_days_len}) under "
                        "allow_causal_truncation=True; pre-slice <= train_end_day!"
                    )
                train_feature_sample = fmat_raw[:stop]
    else:
        counts_arr = _as_strict_int64_1d(active_counts_by_day, "active_counts_by_day")
        if counts_arr.size != raw_days_len:
            raise InvalidDatasetProfileError(
                f"Length mismatch: len(epoch_days)={raw_days_len} != "
                f"len(active_counts_by_day)={counts_arr.size}"
            )

    # Validate active asset counts strictly on causal train slice
    if bool(np.any(counts_arr <= 0)):
        min_c = int(np.min(counts_arr))
        raise InvalidDatasetProfileError(
            f"N<=0 rejected: active_counts_by_day contains invalid count {min_c} <= 0"
        )
    if int(np.max(counts_arr)) > MAX_ASSETS:
        raise InvalidDatasetProfileError(
            f"active_counts_by_day max={int(np.max(counts_arr))} exceeds sane upper bound "
            f"{MAX_ASSETS:,}"
        )

    t_train = int(days_arr.size)
    tr_start = int(days_arr[0])
    tr_end = int(days_arr[-1])
    counts_f64 = counts_arr.astype(np.float64)
    n_min = int(np.min(counts_arr))
    n_max = int(np.max(counts_arr))
    n_p50 = float(np.percentile(counts_f64, 50.0, method="linear"))
    n_p95 = float(np.percentile(counts_f64, 95.0, method="linear"))
    raw_obs = int(np.sum(counts_arr, dtype=np.int64))

    # Era mix decomposition (DS1 <= 1999-12-31 vs DS2 >= 2000-01-01)
    ds1_mask = days_arr <= DS1_PRE2000_END_DAY
    ds1_sess = int(np.sum(ds1_mask))
    ds2_sess = t_train - ds1_sess
    ds1_frac = float(ds1_sess) / float(t_train)
    ds2_frac = float(ds2_sess) / float(t_train)
    pre2006_ds2 = int(
        np.sum((days_arr > DS1_PRE2000_END_DAY) & (days_arr < RESERVE_2006_START_DAY))
    )
    post2009_ds2 = int(np.sum(days_arr > RESERVE_2009_END_DAY))

    # Cross-sectional effective breadth: strictly separate mean_estimation_breadth vs PR (AS6-03!)
    has_fac = (cs_factor_loadings is not None) or (cs_idio_variances is not None)
    if (cs_factor_loadings is None) != (cs_idio_variances is None):
        raise InvalidDatasetProfileError(
            "Provide both cs_factor_loadings and cs_idio_variances together"
        )
    spec_modes = sum(
        int(flag) for flag in (cs_corr_matrix is not None, cs_eigenvalues is not None, has_fac)
    )
    if spec_modes > 1:
        raise InvalidDatasetProfileError(
            "Provide at most one of cs_corr_matrix, cs_eigenvalues, or cs_factor_loadings"
        )
    if mean_pairwise_corr is not None:
        rho_eff = _require_finite_fp64(
            mean_pairwise_corr, "mean_pairwise_corr", min_closed=0.0, max_open=1.0
        )
    else:
        rho_eff = float(MARKET_DEFAULT_MEAN_CORR[mkt])
    rho_raw = float(MARKET_DEFAULT_RAW_CORR[mkt])
    rho_idio = float(MARKET_DEFAULT_IDIO_CORR[mkt])

    if has_fac and cs_factor_loadings is not None and cs_idio_variances is not None:
        _preflight_factor_inputs(cs_factor_loadings, cs_idio_variances)
        b_mat = _as_strict_fp64_nd(cs_factor_loadings, "cs_factor_loadings", expected_ndim=2)
        d_vec = _as_strict_fp64_nd(cs_idio_variances, "cs_idio_variances", expected_ndim=1)
        mb_spec, pr_spec = _factor_breadth_and_pr_fp64(b_mat, d_vec)
        scale_n = n_p50 / float(b_mat.shape[0])
        cs_eff = max(1.0, min(n_p50, mb_spec * scale_n))
        cs_pr = max(1.0, min(n_p50, pr_spec * scale_n))
        if n_p50 > 1.0:
            rho_eff = max(0.0, min(0.999, (n_p50 / cs_eff - 1.0) / (n_p50 - 1.0)))
    elif cs_corr_matrix is not None:
        _preflight_dense_corr_dim(cs_corr_matrix, "cs_corr_matrix")
        cmat = _as_strict_fp64_nd(cs_corr_matrix, "cs_corr_matrix", expected_ndim=2)
        mb_spec, pr_spec = _breadth_and_pr_from_spectrum_fp64(
            cmat, is_eigenvalues=False, name="cs_corr_matrix"
        )
        scale_n = n_p50 / float(cmat.shape[0])
        cs_eff = max(1.0, min(n_p50, mb_spec * scale_n))
        cs_pr = max(1.0, min(n_p50, pr_spec * scale_n))
        if n_p50 > 1.0:
            rho_eff = max(0.0, min(0.999, (n_p50 / cs_eff - 1.0) / (n_p50 - 1.0)))
    elif cs_eigenvalues is not None:
        _preflight_eigenvalues_dim(cs_eigenvalues, "cs_eigenvalues")
        ev = _as_strict_fp64_nd(cs_eigenvalues, "cs_eigenvalues", expected_ndim=1)
        mb_spec, pr_spec = _breadth_and_pr_from_spectrum_fp64(
            ev, is_eigenvalues=True, name="cs_eigenvalues"
        )
        scale_n = n_p50 / float(ev.size)
        cs_eff = max(1.0, min(n_p50, mb_spec * scale_n))
        cs_pr = max(1.0, min(n_p50, pr_spec * scale_n))
        if n_p50 > 1.0:
            rho_eff = max(0.0, min(0.999, (n_p50 / cs_eff - 1.0) / (n_p50 - 1.0)))
    else:
        # Exact equicorrelation identities (#859 §10.2):
        # M = N / (1 + (N-1)*rho) vs PR = N / (1 + (N-1)*rho^2) — strictly separated!
        cs_eff = n_p50 / (1.0 + max(0.0, n_p50 - 1.0) * rho_eff)
        cs_pr = n_p50 / (1.0 + max(0.0, n_p50 - 1.0) * (rho_eff * rho_eff))

    cs_eff_raw = n_p50 / (1.0 + max(0.0, n_p50 - 1.0) * rho_raw)
    cs_eff_idio = n_p50 / (1.0 + max(0.0, n_p50 - 1.0) * rho_idio)

    # Temporal effective sample size (Newey-West + horizon overlap + DS1 era discount)
    ac_seq = MARKET_DEFAULT_AUTOCORRS[mkt] if return_autocorrs is None else return_autocorrs
    g_nw = _newey_west_inflation_fp64(ac_seq)
    t_weighted = float(ds2_sess) + ds1_w * float(ds1_sess)
    t_eff = min(float(t_train), t_weighted / (float(lh_i) * g_nw))
    t_eff = max(1.0, t_eff)

    n_eff_total = min(float(raw_obs), t_eff * cs_eff * mod_rich)
    eff_info_ratio = min(1.0, max(0.0, n_eff_total / float(raw_obs)))

    # Feature-rank proxy strictly on train features (or explicit finite proxy)
    if train_feature_sample is not None and feature_rank_proxy is not None:
        raise InvalidDatasetProfileError(
            "Provide at most one of train_feature_sample or feature_rank_proxy, not both"
        )
    if train_feature_sample is not None:
        fmat = _as_strict_fp64_nd(train_feature_sample, "train_feature_sample", expected_ndim=2)
        f_rank = _feature_rank_proxy_from_matrix_fp64(fmat, d_in_i)
    elif feature_rank_proxy is not None:
        f_rank = _require_finite_fp64(
            feature_rank_proxy,
            "feature_rank_proxy",
            min_closed=1.0,
            max_closed=float(d_in_i),
        )
    else:
        f_rank = float(min(float(d_in_i), max(1.0, 0.42 * float(d_in_i) * mod_rich)))

    sha = _compute_dataset_profile_sha256(
        market=mkt,
        train_start_day=tr_start,
        train_end_day=tr_end,
        t_train=t_train,
        d_in=d_in_i,
        n_active_min=n_min,
        n_active_p50=n_p50,
        n_active_p95=n_p95,
        n_active_max=n_max,
        raw_panel_observations=raw_obs,
        ds1_sessions=ds1_sess,
        ds2_sessions=ds2_sess,
        ds1_fraction=ds1_frac,
        ds2_fraction=ds2_frac,
        pre2006_ds2_sessions=pre2006_ds2,
        post2009_ds2_sessions=post2009_ds2,
        mean_pairwise_corr=rho_eff,
        cs_eff_breadth=cs_eff,
        cs_participation_ratio=cs_pr,
        cs_eff_breadth_raw=cs_eff_raw,
        cs_eff_breadth_idio=cs_eff_idio,
        nw_autocorr_inflation=g_nw,
        label_horizon_days=lh_i,
        t_eff=t_eff,
        n_eff_total=n_eff_total,
        effective_info_ratio=eff_info_ratio,
        feature_rank_proxy=f_rank,
        modality_richness_factor=mod_rich,
        enforce_discovery_seal=disc_seal,
        forbid_reserve=forbid_res,
    )

    return DatasetProfile(
        market=mkt,
        train_start_day=tr_start,
        train_end_day=tr_end,
        t_train=t_train,
        d_in=d_in_i,
        n_active_min=n_min,
        n_active_p50=n_p50,
        n_active_p95=n_p95,
        n_active_max=n_max,
        raw_panel_observations=raw_obs,
        ds1_sessions=ds1_sess,
        ds2_sessions=ds2_sess,
        ds1_fraction=ds1_frac,
        ds2_fraction=ds2_frac,
        pre2006_ds2_sessions=pre2006_ds2,
        post2009_ds2_sessions=post2009_ds2,
        mean_pairwise_corr=rho_eff,
        cs_eff_breadth=cs_eff,
        cs_participation_ratio=cs_pr,
        cs_eff_breadth_raw=cs_eff_raw,
        cs_eff_breadth_idio=cs_eff_idio,
        nw_autocorr_inflation=g_nw,
        label_horizon_days=lh_i,
        t_eff=t_eff,
        n_eff_total=n_eff_total,
        effective_info_ratio=eff_info_ratio,
        feature_rank_proxy=f_rank,
        modality_richness_factor=mod_rich,
        enforce_discovery_seal=disc_seal,
        forbid_reserve=forbid_res,
        profile_sha256=sha,
    )


def _compute_dataset_profile_sha256(
    *,
    market: str,
    train_start_day: int,
    train_end_day: int,
    t_train: int,
    d_in: int,
    n_active_min: int,
    n_active_p50: float,
    n_active_p95: float,
    n_active_max: int,
    raw_panel_observations: int,
    ds1_sessions: int,
    ds2_sessions: int,
    ds1_fraction: float,
    ds2_fraction: float,
    pre2006_ds2_sessions: int,
    post2009_ds2_sessions: int,
    mean_pairwise_corr: float,
    cs_eff_breadth: float,
    cs_participation_ratio: float,
    cs_eff_breadth_raw: float,
    cs_eff_breadth_idio: float,
    nw_autocorr_inflation: float,
    label_horizon_days: int,
    t_eff: float,
    n_eff_total: float,
    effective_info_ratio: float,
    feature_rank_proxy: float,
    modality_richness_factor: float,
    enforce_discovery_seal: bool,
    forbid_reserve: bool,
) -> str:
    return _canonical_sha256(
        {
            "cs_eff_breadth": _fp64_hex(cs_eff_breadth),
            "cs_eff_breadth_idio": _fp64_hex(cs_eff_breadth_idio),
            "cs_eff_breadth_raw": _fp64_hex(cs_eff_breadth_raw),
            "cs_participation_ratio": _fp64_hex(cs_participation_ratio),
            "d_in": d_in,
            "ds1_fraction": _fp64_hex(ds1_fraction),
            "ds1_sessions": ds1_sessions,
            "ds2_fraction": _fp64_hex(ds2_fraction),
            "ds2_sessions": ds2_sessions,
            "effective_info_ratio": _fp64_hex(effective_info_ratio),
            "enforce_discovery_seal": enforce_discovery_seal,
            "feature_rank_proxy": _fp64_hex(feature_rank_proxy),
            "forbid_reserve": forbid_reserve,
            "label_horizon_days": label_horizon_days,
            "market": market,
            "mean_pairwise_corr": _fp64_hex(mean_pairwise_corr),
            "modality_richness_factor": _fp64_hex(modality_richness_factor),
            "n_active_max": n_active_max,
            "n_active_min": n_active_min,
            "n_active_p50": _fp64_hex(n_active_p50),
            "n_active_p95": _fp64_hex(n_active_p95),
            "n_eff_total": _fp64_hex(n_eff_total),
            "nw_autocorr_inflation": _fp64_hex(nw_autocorr_inflation),
            "post2009_ds2_sessions": post2009_ds2_sessions,
            "pre2006_ds2_sessions": pre2006_ds2_sessions,
            "raw_panel_observations": raw_panel_observations,
            "schema_version": SCHEMA_VERSION,
            "t_eff": _fp64_hex(t_eff),
            "t_train": t_train,
            "train_end_day": train_end_day,
            "train_start_day": train_start_day,
        }
    )


def _validate_dataset_profile_integrity(profile: DatasetProfile) -> DatasetProfile:
    """Re-verify every seal, chronological era bound, and SHA-256 on a DatasetProfile."""
    if not isinstance(profile, DatasetProfile):
        raise InvalidDatasetProfileError(
            f"dataset_profile must be DatasetProfile, got {type(profile).__name__}"
        )
    mkt = _validate_market(profile.market)
    t_tr = _require_strict_int(profile.t_train, "profile.t_train", min_value=1)
    d_in_i = _require_strict_int(profile.d_in, "profile.d_in", min_value=1, max_value=16384)
    n_min = _require_strict_int(profile.n_active_min, "profile.n_active_min", min_value=1)
    n_max = _require_strict_int(
        profile.n_active_max, "profile.n_active_max", min_value=1, max_value=500_000
    )
    n_p50 = _require_finite_fp64(profile.n_active_p50, "profile.n_active_p50", min_closed=1.0)
    n_p95 = _require_finite_fp64(profile.n_active_p95, "profile.n_active_p95", min_closed=1.0)
    if not (
        float(n_min) <= n_p50 + 1e-9 and n_p50 <= n_p95 + 1e-9 and n_p95 <= float(n_max) + 1e-9
    ):
        raise InvalidDatasetProfileError(
            f"Non-monotone active count quantiles: min={n_min}, p50={n_p50}, "
            f"p95={n_p95}, max={n_max}"
        )
    st_d = _require_strict_int(
        profile.train_start_day, "profile.train_start_day", min_value=MIN_VALID_EPOCH_DAY
    )
    en_d = _require_strict_int(
        profile.train_end_day, "profile.train_end_day", min_value=MIN_VALID_EPOCH_DAY
    )
    if st_d > en_d:
        raise InvalidDatasetProfileError(f"train_start_day ({st_d}) > train_end_day ({en_d})")
    if en_d >= MODE_B_EPOCH_DAY:
        raise AutoSizeSealViolationError(
            f"MODE_B_SEAL_VIOLATION: profile.train_end_day={en_d} >= {MODE_B_EPOCH_DAY}"
        )
    disc_b = _require_strict_bool(profile.enforce_discovery_seal, "profile.enforce_discovery_seal")
    res_b = _require_strict_bool(profile.forbid_reserve, "profile.forbid_reserve")
    if (not disc_b) or (not res_b):
        raise AutoSizeSealViolationError(
            "DISCOVERY_SEALS_REQUIRED: profile must enforce discovery & 2006-2009 reserve seals"
        )
    if en_d > DISCOVERY_MAX_EPOCH_DAY:
        raise AutoSizeSealViolationError(
            f"EVAL_DISCOVERY_SEAL_VIOLATION: profile.train_end_day={en_d} > "
            f"{DISCOVERY_MAX_EPOCH_DAY}"
        )
    if (RESERVE_2006_START_DAY <= st_d <= RESERVE_2009_END_DAY) or (
        RESERVE_2006_START_DAY <= en_d <= RESERVE_2009_END_DAY
    ):
        raise AutoSizeSealViolationError(
            f"RESERVE_2006_2009_SEAL_VIOLATION: profile day boundary lies in "
            f"[{RESERVE_2006_START_DAY}, {RESERVE_2009_END_DAY}]"
        )
    ds1_s = _require_strict_int(profile.ds1_sessions, "profile.ds1_sessions", min_value=0)
    ds2_s = _require_strict_int(profile.ds2_sessions, "profile.ds2_sessions", min_value=0)
    pre06_s = _require_strict_int(
        profile.pre2006_ds2_sessions, "profile.pre2006_ds2_sessions", min_value=0
    )
    post09_s = _require_strict_int(
        profile.post2009_ds2_sessions, "profile.post2009_ds2_sessions", min_value=0
    )
    if ds1_s + ds2_s != t_tr:
        raise InvalidDatasetProfileError(
            f"Era session sum mismatch: ds1({ds1_s}) + ds2({ds2_s}) != t_train({t_tr})"
        )
    if st_d > DS1_PRE2000_END_DAY and ds1_s != 0:
        raise InvalidDatasetProfileError(
            f"Chronological era violation: train_start_day={st_d} > {DS1_PRE2000_END_DAY} "
            f"yet ds1_sessions={ds1_s}"
        )
    if en_d <= DS1_PRE2000_END_DAY and ds2_s != 0:
        raise InvalidDatasetProfileError(
            f"Chronological era violation: train_end_day={en_d} <= {DS1_PRE2000_END_DAY} "
            f"yet ds2_sessions={ds2_s}"
        )
    if st_d >= RESERVE_2006_START_DAY and pre06_s != 0:
        raise InvalidDatasetProfileError(
            f"Chronological era violation: train_start_day={st_d} >= {RESERVE_2006_START_DAY} "
            f"yet pre2006_ds2_sessions={pre06_s}"
        )
    if en_d <= RESERVE_2009_END_DAY and post09_s != 0:
        raise InvalidDatasetProfileError(
            f"Chronological era violation: train_end_day={en_d} <= {RESERVE_2009_END_DAY} "
            f"yet post2009_ds2_sessions={post09_s}"
        )
    if pre06_s + post09_s > ds2_s:
        raise InvalidDatasetProfileError(
            f"DS2 era sub-count overflow: pre2006({pre06_s}) + post2009({post09_s}) > ds2({ds2_s})"
        )
    if res_b and (pre06_s + post09_s != ds2_s):
        raise AutoSizeSealViolationError(
            "RESERVE_2006_2009_SEAL_VIOLATION: hidden DS2 sessions detected inside sealed "
            f"2006-2009 reserve window (ds2={ds2_s}, pre2006={pre06_s}, post2009={post09_s})"
        )
    raw_obs = _require_strict_int(
        profile.raw_panel_observations, "profile.raw_panel_observations", min_value=t_tr
    )
    cs_eff = _require_finite_fp64(
        profile.cs_eff_breadth, "profile.cs_eff_breadth", min_closed=1.0, max_closed=n_p50 + 1e-6
    )
    cs_pr = _require_finite_fp64(
        profile.cs_participation_ratio,
        "profile.cs_participation_ratio",
        min_closed=1.0,
        max_closed=n_p50 + 1e-6,
    )
    cs_raw = _require_finite_fp64(
        profile.cs_eff_breadth_raw, "profile.cs_eff_breadth_raw", min_closed=1.0
    )
    cs_idio = _require_finite_fp64(
        profile.cs_eff_breadth_idio, "profile.cs_eff_breadth_idio", min_closed=1.0
    )
    t_eff = _require_finite_fp64(
        profile.t_eff, "profile.t_eff", min_closed=1.0, max_closed=float(t_tr) + 1e-6
    )
    n_eff = _require_finite_fp64(
        profile.n_eff_total,
        "profile.n_eff_total",
        min_open=0.0,
        max_closed=float(raw_obs) + 1e-6,
    )
    eff_ratio = _require_finite_fp64(
        profile.effective_info_ratio,
        "profile.effective_info_ratio",
        min_closed=0.0,
        max_closed=1.0,
    )
    f_rank = _require_finite_fp64(
        profile.feature_rank_proxy,
        "profile.feature_rank_proxy",
        min_closed=1.0,
        max_closed=float(d_in_i) + 1e-6,
    )
    rho = _require_finite_fp64(
        profile.mean_pairwise_corr, "profile.mean_pairwise_corr", min_closed=0.0, max_open=1.0
    )
    ds1_f = _require_finite_fp64(
        profile.ds1_fraction, "profile.ds1_fraction", min_closed=0.0, max_closed=1.0
    )
    ds2_f = _require_finite_fp64(
        profile.ds2_fraction, "profile.ds2_fraction", min_closed=0.0, max_closed=1.0
    )
    nw_inf = _require_finite_fp64(
        profile.nw_autocorr_inflation, "profile.nw_autocorr_inflation", min_closed=1.0
    )
    lh_i = _require_strict_int(
        profile.label_horizon_days, "profile.label_horizon_days", min_value=1, max_value=365
    )
    mod_r = _require_finite_fp64(
        profile.modality_richness_factor,
        "profile.modality_richness_factor",
        min_open=0.0,
        max_closed=1.0,
    )
    expected_sha = _compute_dataset_profile_sha256(
        market=mkt,
        train_start_day=st_d,
        train_end_day=en_d,
        t_train=t_tr,
        d_in=d_in_i,
        n_active_min=n_min,
        n_active_p50=n_p50,
        n_active_p95=n_p95,
        n_active_max=n_max,
        raw_panel_observations=raw_obs,
        ds1_sessions=ds1_s,
        ds2_sessions=ds2_s,
        ds1_fraction=ds1_f,
        ds2_fraction=ds2_f,
        pre2006_ds2_sessions=pre06_s,
        post2009_ds2_sessions=post09_s,
        mean_pairwise_corr=rho,
        cs_eff_breadth=cs_eff,
        cs_participation_ratio=cs_pr,
        cs_eff_breadth_raw=cs_raw,
        cs_eff_breadth_idio=cs_idio,
        nw_autocorr_inflation=nw_inf,
        label_horizon_days=lh_i,
        t_eff=t_eff,
        n_eff_total=n_eff,
        effective_info_ratio=eff_ratio,
        feature_rank_proxy=f_rank,
        modality_richness_factor=mod_r,
        enforce_discovery_seal=disc_b,
        forbid_reserve=res_b,
    )
    if type(profile.profile_sha256) is not str or profile.profile_sha256 != expected_sha:
        raise InvalidDatasetProfileError(
            "PROFILE_SHA256_TAMPER_OR_MISMATCH: DatasetProfile digest does not match "
            "its canonical fields (reconstruct via inspect_dataset_profile)."
        )
    return profile


# ---------------------------------------------------------------------------
# Deliverable 2: Family-Native AutoSize-V15 Solver (`solve_family_autosize_plan`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class OptimizerGroupSpec:
    """Explicit per-group optimizer routing (SF-Muon vs AdamW exemption)."""

    group_name: str
    optimizer: Literal["sf_muon", "adamw"]
    lr: float
    weight_decay: float
    cautious_weight_decay: bool
    lr_multiplier_vs_base: float
    param_match_tokens: tuple[str, ...]
    rationale: str

    def to_json_dict(self) -> dict[str, Any]:
        return _sanitize_json_strict(
            {
                "cautious_weight_decay": self.cautious_weight_decay,
                "group_name": self.group_name,
                "lr": self.lr,
                "lr_multiplier_vs_base": self.lr_multiplier_vs_base,
                "optimizer": self.optimizer,
                "param_match_tokens": list(self.param_match_tokens),
                "rationale": self.rationale,
                "weight_decay": self.weight_decay,
            }
        )


@dataclass(frozen=True, slots=True)
class VRAMBudgetBreakdown:
    """Upward-certified strict IEEE-754 FP32 VRAM & static CUDAGraph breakdown."""

    weights_fp32_gib: float
    grads_fp32_gib: float
    optimizer_state_gib: float
    bema_state_gpu_gib: float
    bema_state_host_gib: float
    family_memory_state_gib: float
    activations_fp32_gib: float
    session_panel_vram_gib: float
    cudagraph_static_workspace_gib: float
    triton_static_workspace_gib: float
    cuda_context_gib: float
    allocator_frag_overhead_gib: float
    single_worker_peak_vram_gib: float
    packed_per_gpu_peak_vram_gib: float
    packed_aggregate_peak_vram_gib: float
    target_per_gpu_ceiling_gib: float
    target_aggregate_ceiling_gib: float
    hard_vram_cap_gib: float
    vram_utilization_vs_hard_cap: float
    within_90pct_safety_cap: bool

    def to_json_dict(self) -> dict[str, Any]:
        return _sanitize_json_strict(
            {
                "activations_fp32_gib": self.activations_fp32_gib,
                "allocator_frag_overhead_gib": self.allocator_frag_overhead_gib,
                "bema_state_gpu_gib": self.bema_state_gpu_gib,
                "bema_state_host_gib": self.bema_state_host_gib,
                "cuda_context_gib": self.cuda_context_gib,
                "cudagraph_static_workspace_gib": self.cudagraph_static_workspace_gib,
                "family_memory_state_gib": self.family_memory_state_gib,
                "grads_fp32_gib": self.grads_fp32_gib,
                "hard_vram_cap_gib": self.hard_vram_cap_gib,
                "optimizer_state_gib": self.optimizer_state_gib,
                "packed_aggregate_peak_vram_gib": self.packed_aggregate_peak_vram_gib,
                "packed_per_gpu_peak_vram_gib": self.packed_per_gpu_peak_vram_gib,
                "session_panel_vram_gib": self.session_panel_vram_gib,
                "single_worker_peak_vram_gib": self.single_worker_peak_vram_gib,
                "target_aggregate_ceiling_gib": self.target_aggregate_ceiling_gib,
                "target_per_gpu_ceiling_gib": self.target_per_gpu_ceiling_gib,
                "triton_static_workspace_gib": self.triton_static_workspace_gib,
                "vram_utilization_vs_hard_cap": self.vram_utilization_vs_hard_cap,
                "weights_fp32_gib": self.weights_fp32_gib,
                "within_90pct_safety_cap": self.within_90pct_safety_cap,
            }
        )


@dataclass(frozen=True, slots=True)
class AutoSizePlan:
    """Verified, self-contained dataset-adaptive plan for ONE standalone family (`F1..F5`)."""

    schema_version: str
    autosize_enabled: bool
    family: Literal["F1", "F2", "F3", "F4", "F5"]
    stage: Literal["pretrain_ssl", "sft_supervised", "posttrain_cal", "rl_counterfactual"]
    market: Literal["US", "CN", "CRYPTO"]
    hardware_profile_id: str
    dataset_profile_sha256: str
    # Strict IEEE-754 FP32 guarantees
    precision_policy: Literal["strict_ieee_fp32"]
    allow_tf32: Literal[False]
    autocast_enabled: Literal[False]
    use_bf16_ns: Literal[False]
    # Core architectural sizing
    depth_l: int
    width_d: int
    num_heads: int
    head_dim: int
    total_params: int
    trainable_params: int
    active_params: int
    backbone_frozen: bool
    # Family-native structural parameters (#808)
    family_structural_params: Mapping[str, Any]
    # Financial Complete(d)P & Optimizer / Schedule
    mup_base_width: int
    completep_base_depth: int
    completep_alpha: float
    residual_multiplier: float
    tied_loop_residual_scale: float
    completep_branch_scale: float
    adaptive_core_k: int
    ortho_loss_a_enabled: bool
    init_std_hidden: float
    init_std_readout_mse: float
    init_std_readout_rank: float
    m_b_fin: float
    m_d_duration: float
    s_sde_breadth_factor: float
    s_sde_fin: float
    base_lr_adamw: float
    muon_hidden_lr: float
    muon_lr_scale: float
    modular_duality_lr_compensation: float
    muon_weight_decay: float
    adamw_hidden_lr: float
    adamw_weight_decay: float
    muon_momentum: float
    nesterov_muon: bool
    cautious_weight_decay: bool
    modular_duality: bool
    ns_steps: int
    use_polar_express: bool
    epochs_recommended: int
    grad_accum_steps: int
    wsd_warmup_frac: float
    wsd_cooldown_frac: float
    wsd_decay_shape: str
    wsd_min_lr_ratio: float
    use_bema: bool
    bema_kappa: float
    bema_eta: float
    bema_lag_scale: float
    bema_rho: float
    bema_cpu_offload: bool
    lp_ft_warmup_epochs: int
    lp_ft_backbone_lr_mult: float
    optimizer_groups: tuple[OptimizerGroupSpec, ...]
    # Runtime memory, CUDAGraph & MPS concurrency
    gradient_checkpointing: bool
    zero_copy_session_store: bool
    micro_batch_chunk_n: int
    cudagraph_static_bucket_n: int
    expected_cudagraph_recaptures: int
    mps_workers_per_gpu: int
    total_mps_workers: int
    recommended_interleaved_lanes: int
    vram_budget: VRAMBudgetBreakdown
    # Full diagnostic derivation log & deterministic SHA-256
    diagnostics: Mapping[str, Any]
    plan_sha256: str

    def to_json_dict(self) -> dict[str, Any]:
        return _sanitize_json_strict(
            {
                "active_params": self.active_params,
                "adamw_hidden_lr": self.adamw_hidden_lr,
                "adamw_weight_decay": self.adamw_weight_decay,
                "adaptive_core_k": self.adaptive_core_k,
                "allow_tf32": self.allow_tf32,
                "autocast_enabled": self.autocast_enabled,
                "autosize_enabled": self.autosize_enabled,
                "backbone_frozen": self.backbone_frozen,
                "base_lr_adamw": self.base_lr_adamw,
                "bema_cpu_offload": self.bema_cpu_offload,
                "bema_eta": self.bema_eta,
                "bema_kappa": self.bema_kappa,
                "bema_lag_scale": self.bema_lag_scale,
                "bema_rho": self.bema_rho,
                "cautious_weight_decay": self.cautious_weight_decay,
                "completep_alpha": self.completep_alpha,
                "completep_base_depth": self.completep_base_depth,
                "completep_branch_scale": self.completep_branch_scale,
                "cudagraph_static_bucket_n": self.cudagraph_static_bucket_n,
                "dataset_profile_sha256": self.dataset_profile_sha256,
                "depth_l": self.depth_l,
                "diagnostics": self.diagnostics,
                "epochs_recommended": self.epochs_recommended,
                "expected_cudagraph_recaptures": self.expected_cudagraph_recaptures,
                "family": self.family,
                "family_structural_params": self.family_structural_params,
                "grad_accum_steps": self.grad_accum_steps,
                "gradient_checkpointing": self.gradient_checkpointing,
                "hardware_profile_id": self.hardware_profile_id,
                "head_dim": self.head_dim,
                "init_std_hidden": self.init_std_hidden,
                "init_std_readout_mse": self.init_std_readout_mse,
                "init_std_readout_rank": self.init_std_readout_rank,
                "lp_ft_backbone_lr_mult": self.lp_ft_backbone_lr_mult,
                "lp_ft_warmup_epochs": self.lp_ft_warmup_epochs,
                "m_b_fin": self.m_b_fin,
                "m_d_duration": self.m_d_duration,
                "market": self.market,
                "micro_batch_chunk_n": self.micro_batch_chunk_n,
                "modular_duality": self.modular_duality,
                "modular_duality_lr_compensation": self.modular_duality_lr_compensation,
                "mps_workers_per_gpu": self.mps_workers_per_gpu,
                "muon_hidden_lr": self.muon_hidden_lr,
                "muon_lr_scale": self.muon_lr_scale,
                "muon_momentum": self.muon_momentum,
                "muon_weight_decay": self.muon_weight_decay,
                "mup_base_width": self.mup_base_width,
                "nesterov_muon": self.nesterov_muon,
                "ns_steps": self.ns_steps,
                "num_heads": self.num_heads,
                "optimizer_groups": [g.to_json_dict() for g in self.optimizer_groups],
                "ortho_loss_a_enabled": self.ortho_loss_a_enabled,
                "plan_sha256": self.plan_sha256,
                "precision_policy": self.precision_policy,
                "recommended_interleaved_lanes": self.recommended_interleaved_lanes,
                "residual_multiplier": self.residual_multiplier,
                "s_sde_breadth_factor": self.s_sde_breadth_factor,
                "s_sde_fin": self.s_sde_fin,
                "schema_version": self.schema_version,
                "stage": self.stage,
                "tied_loop_residual_scale": self.tied_loop_residual_scale,
                "total_mps_workers": self.total_mps_workers,
                "total_params": self.total_params,
                "trainable_params": self.trainable_params,
                "use_bema": self.use_bema,
                "use_bf16_ns": self.use_bf16_ns,
                "use_polar_express": self.use_polar_express,
                "vram_budget": self.vram_budget.to_json_dict(),
                "width_d": self.width_d,
                "wsd_cooldown_frac": self.wsd_cooldown_frac,
                "wsd_decay_shape": self.wsd_decay_shape,
                "wsd_min_lr_ratio": self.wsd_min_lr_ratio,
                "wsd_warmup_frac": self.wsd_warmup_frac,
                "zero_copy_session_store": self.zero_copy_session_store,
            }
        )

    def to_strict_json(self) -> str:
        return _canonical_json_dumps(self.to_json_dict())


# ---------------------------------------------------------------------------
# Family-Specific Silicon-Calibrated Priors (Harmonized with #785/#788/#789/#790/#792/#794)
# ---------------------------------------------------------------------------

_FAMILY_PRIORS: Mapping[str, Mapping[str, Any]] = MappingProxyType(
    {
        "F1": MappingProxyType(
            {
                "arch_name": "F1_Titans_LMM_ThreeMemory_CSSSA",
                "base_d2_coeff": 74.0,  # Calibrated to ~1.2M-2.1M at D=128, L=2
                "per_layer_d2": 10.0,
                "linear_d": 2200.0,
                "mem_banks": 6,  # ThreeTimescaleMemoryBank
                "act_slope_mib_h128": 0.34,  # Verified #789 silicon slope
                "triton_credit_15k_mib": 100.3,
                "depth_min": 2,
                "depth_max": 4,
                "dof_efficiency": 1.00,
                "base_lr_adamw": 3.0e-4,
                "muon_lr_mult": 5.0,  # Single-owner exact 5x Muon group LR (#859/#866 INV-157)
                "base_wd": 1.2e-2,
                "preferred_head_dim": 32,
            }
        ),
        "F2": MappingProxyType(
            {
                "arch_name": "F2_Holographic_Holonic_PC_ECD",
                "base_d2_coeff": 108.0,  # Calibrated to ~2.0M-3.2M at D=128, L=2
                "per_layer_d2": 12.0,
                "linear_d": 2400.0,
                "mem_banks": 2,  # Slow + SO(2) phase per-asset state
                "act_slope_mib_h128": 1.16,  # Verified #789 silicon slope
                "triton_credit_15k_mib": 342.0,
                "depth_min": 2,
                "depth_max": 4,
                "dof_efficiency": 0.90,  # Phase-norm / dendritic tower stays tight
                "base_lr_adamw": 2.0e-4,
                "muon_lr_mult": 5.0,  # #790 B6 explicit 5x on hidden 2D (sphere/zero_init exempt)
                "base_wd": 1.0e-2,
                "preferred_head_dim": 32,
            }
        ),
        "F3": MappingProxyType(
            {
                "arch_name": "F3_MMARRS_Looped_MoE_V3_RLS",
                "base_d2_coeff": 148.0,  # Shared trunk + SwiGLU-MoE-V3 + RLS/Titans
                "per_layer_d2": 14.0,
                "linear_d": 2600.0,
                "mem_banks": 4,  # NeuromodulatedTitansMemory
                "act_slope_mib_h128": 1.46,  # Verified #789 silicon slope
                "triton_credit_15k_mib": 100.3,
                "depth_min": 2,
                "depth_max": 6,
                "dof_efficiency": 1.35,  # Sparse Top-2 MoE scales cleanly on large data
                "base_lr_adamw": 3.2e-4,
                "muon_lr_mult": 5.0,  # Single-owner exact 5x Muon group LR (#859/#866 INV-157)
                "base_wd": 1.5e-2,
                "preferred_head_dim": 32,
            }
        ),
        "F4": MappingProxyType(
            {
                "arch_name": "F4_Cognitive_LiquidODE_Arsenal32",
                "base_d2_coeff": 162.0,  # LiquidODE + 4-Super-Domain Arsenal32 + inner toolbox
                "per_layer_d2": 12.0,
                "linear_d": 2800.0,
                "mem_banks": 4,  # NeuromodulatedTitansMemory
                "act_slope_mib_h128": 3.14,  # Verified #789 silicon slope (heaviest!)
                "triton_credit_15k_mib": 1374.44,  # K1a ETD4RK Triton autograd credit
                "depth_min": 2,
                "depth_max": 4,
                "dof_efficiency": 1.05,
                "base_lr_adamw": 2.5e-4,
                "muon_lr_mult": 5.0,  # Single-owner exact 5x Muon group LR (#859/#866 INV-157)
                "base_wd": 1.4e-2,
                "preferred_head_dim": 32,
            }
        ),
        "F5": MappingProxyType(
            {
                "arch_name": "F5_Apex_Agentic_TabM_PLEQ_SingleMoE",
                "base_d2_coeff": 176.0,  # TabM-mini+ + PLE-Q + DiffX + Unified Single-MoE
                "per_layer_d2": 14.0,
                "linear_d": 2600.0,
                "mem_banks": 6,  # ThreeTimescaleMemoryBank
                "act_slope_mib_h128": 0.96,  # Verified #789 silicon slope
                "triton_credit_15k_mib": 100.3,
                "depth_min": 2,
                "depth_max": 4,
                "dof_efficiency": 1.25,
                "base_lr_adamw": 2.2e-4,
                "muon_lr_mult": 5.0,  # Single-owner exact 5x Muon group LR (#859/#866 INV-157)
                "base_wd": 1.4e-2,
                "preferred_head_dim": 32,
            }
        ),
    }
)


def _resolve_power_of_two_heads(
    width_d: int,
    *,
    preferred_head_dim: int = 32,
    override_heads: int | None = None,
) -> tuple[int, int]:
    """Select exact power-of-2 head count ``H*`` dividing ``width_d`` with ``16 <= d_h <= 128``."""
    d_i = _require_strict_int(width_d, "width_d", min_value=16, max_value=8192)
    if override_heads is not None:
        h_o = _require_strict_int(override_heads, "override_heads", min_value=1, max_value=256)
        if not _is_power_of_two(h_o):
            raise InvalidArchitectureConstraintError(
                f"NON_POWER_OF_TWO_HEADS_REJECTED: override_heads={h_o} is not a power of 2"
            )
        if d_i % h_o != 0:
            raise InvalidArchitectureConstraintError(
                f"INDIVISIBLE_HEAD_LAYOUT: width_d={d_i} is not evenly divisible by heads={h_o}"
            )
        hd = d_i // h_o
        if hd < 16 or hd > 128:
            raise InvalidArchitectureConstraintError(
                f"HEAD_DIM_OUT_OF_RANGE: head_dim={hd} (width_d={d_i}, heads={h_o}) must be "
                "within [16, 128]"
            )
        return h_o, hd

    candidates: list[tuple[int, int]] = []
    h_try = 1
    while h_try <= d_i:
        if d_i % h_try == 0:
            hd = d_i // h_try
            if 16 <= hd <= 128:
                candidates.append((h_try, hd))
        h_try <<= 1
    if not candidates:
        raise InvalidArchitectureConstraintError(
            f"NO_VALID_POWER_OF_TWO_HEADS for width_d={d_i} (require power-of-2 H dividing D "
            "with 16 <= D/H <= 128)"
        )
    # Prefer head_dim closest to target (32 for D<=256, 64 for D>=512)
    target_hd = 64 if d_i >= 512 else preferred_head_dim
    best_h, best_hd = min(candidates, key=lambda pair: (abs(pair[1] - target_hd), -pair[0]))
    return best_h, best_hd


def _build_family_structural_params(
    *,
    family: Literal["F1", "F2", "F3", "F4", "F5"],
    profile: DatasetProfile,
    width_d: int,
    depth_l: int,
    num_heads: int,
    tight_vram: bool,
) -> dict[str, Any]:
    """Compute distinct family-native structural parameters per `#808` (never generic!)."""
    n_p50 = profile.n_active_p50
    n_max = profile.n_active_max
    t_tr = profile.t_train
    mkt = profile.market
    univ_cap = int(MARKET_UNIVERSE_CAP[mkt])
    mem_cap = max(n_max, min(4 * n_max, univ_cap))

    if family == "F1":
        # Titans-LMM + ThreeTimescaleMemoryBank + Multi-Head QK-Norm Differential CS-SSA (#788)
        d_mem = min(width_d, 256) if tight_vram else width_d
        mem_rank = min(32, max(8, width_d // 8))
        eta_fast = 0.82 if mkt == "CRYPTO" else 0.85
        eta_med = 0.93 if mkt == "CRYPTO" else 0.95
        eta_slow = 0.988 if mkt == "CRYPTO" else (0.994 if t_tr >= 3000 else 0.990)
        trunk_ffn_width = int(((2 * width_d + 7) // 8) * 8)
        years_tr = max(1.0, float(t_tr) / (365.0 if mkt == "CRYPTO" else 252.0))
        cold_start_tau = round(max(0.05, min(0.25, 0.25 / math.sqrt(years_tr))), 6)
        landmarks = min(32, max(8, int(round(4.0 * math.log2(max(8.0, n_p50))))))
        return {
            "apply_f1_spectral_weight_guard_mandatory": True,
            "architecture_family": "F1_Titans_LMM_ThreeMemory_CSSSA",
            "bounded_sigmoid_read_gate": True,
            "cold_start_energy_tau": cold_start_tau,
            "cold_start_norm_eps": 1e-5,
            "csssa_differential_attention": True,
            "csssa_landmarks_l": landmarks,
            "csssa_liquidity_weighted_landmarks": True,
            "csssa_num_heads": num_heads,
            "d_mem": d_mem,
            "eta_mem_fast": eta_fast,
            "eta_mem_med": eta_med,
            "eta_mem_slow": eta_slow,
            "mem_delta_product_rank": 2,
            "mem_low_rank_r": mem_rank,
            "mem_num_banks": 6,
            "mem_table_cap": mem_cap,
            "peri_ln_trunk": True,
            "trunk_ffn_softcap_width": trunk_ffn_width,
            "trunk_ffn_spectral_sigma1_max": 2.0,
        }

    if family == "F2":
        # Holographic/Holonic Predictive Coding + Dendritic + LI/RMT (<=54 MiB) + Ito-OU ECD (#790)
        dendritic_branches = 8 if (width_d >= 256 and not tight_vram) else 4
        dendritic_width = width_d
        # Strictly bound LI + RMT activation & 9-code FM-8 GEMM buffers <= 54.0 MiB!
        # Byte formula: 9 * k * D * (4 + 8) + N_max * k * 12 (fwd + bwd active buffers)
        bytes_per_k = float(9 * width_d * 12 + n_max * 12)
        max_k_budget = int((54.0 * MIB_BYTES) // max(1.0, bytes_per_k))
        desired_k_rmt = 16 if n_p50 >= 256 else 8
        if n_p50 >= 2000 and width_d >= 256:
            desired_k_rmt = 24
        k_rmt = max(4, min(desired_k_rmt, max(4, max_k_budget)))
        li_rmt_mib = round((float(k_rmt) * bytes_per_k) / MIB_BYTES, 4)
        # Double-check hard <= 54.0 MiB bound even at extreme N_max
        while k_rmt > 2 and li_rmt_mib > 54.0:
            k_rmt -= 1
            li_rmt_mib = round((float(k_rmt) * bytes_per_k) / MIB_BYTES, 4)
        lw_delta = round(min(0.85, max(0.05, float(width_d) / (float(width_d) + 4.0 * n_p50))), 6)
        max_tau_days = max(10.0, 0.5 * float(t_tr))
        raw_taus = (5.0, 21.0, 63.0, 252.0)
        ecd_taus = [round(min(tau, max_tau_days), 2) for tau in raw_taus]
        return {
            "architecture_family": "F2_Holographic_Holonic_PC_ECD",
            "active_inference_pi_heteroscedastic": True,
            "bounded_gated_silu_cap": 4.0,
            "dendritic_branches": dendritic_branches,
            "dendritic_pre_gate_rmsnorm": True,
            "dendritic_pre_gate_width": dendritic_width,
            "ecd_ito_ou_lru_normalization": True,
            "ecd_timescales_days": ecd_taus,
            "k_rmt": k_rmt,
            "ledoit_wolf_shrinkage_delta": lw_delta,
            "li_explicit_adv_usd_plumbing": True,
            "li_rmt_est_vram_mib": li_rmt_mib,
            "li_rmt_hard_cap_mib": 54.0,
            "mem_num_banks": 2,
            "mem_table_cap": mem_cap,
            "optimizer_group_count": 5,
            "pc_k_steps": 2,
            "pc_lipschitz_safe_eta": True,
            "pc_prior_anchor_lambda0": 0.25,
            "post_gate_soma_norm_disabled": True,
            "rmt_dual_gram_nm_tw": True,
        }

    if family == "F3":
        # MMARRS Looped MoE-V3 + Kish-SSMax + F3MaturedRLSLinear V2 (#785)
        if n_p50 <= 96.0:
            e_star = 4
        elif n_p50 <= 2048.0:
            e_star = 8
        else:
            e_star = 8 if tight_vram else 12
        top_k = 2
        loop_k = 3 if (t_tr >= 3000 and depth_l >= 4 and not tight_vram) else 2
        rls_rank = min(32, max(16, width_d // 4))
        if mkt == "CRYPTO":
            rls_lambda = 0.975
        elif t_tr >= 3000:
            rls_lambda = 0.992
        else:
            rls_lambda = 0.985
        return {
            "architecture_family": "F3_MMARRS_Looped_MoE_V3_RLS",
            "bypass_legacy_head_in_loop": True,
            "cov_reg_mode": "rank_floor",
            "kish_ssmax_heads": num_heads,
            "kish_ssmax_ref_n": 64,
            "loop_integrator_kind": "symplectic_peri",
            "loop_k": loop_k,
            "mem_num_banks": 4,
            "mem_table_cap": mem_cap,
            "moe_balance_deadzone": 0.02,
            "moe_chunk_dispatch_size": 256 if n_max > 512 else 0,
            "moe_num_experts": e_star,
            "moe_shared_experts": 1,
            "moe_swiglu_d_ff": width_d,
            "moe_top_k": top_k,
            "moe_z_loss_weight": 1e-4,
            "raw_isotropic_sigreg_vetoed": True,
            "rls_forgetting_factor_base": rls_lambda,
            "rls_rank": rls_rank,
            "rls_single_cta_fp64_cholesky": True,
            "rls_tukey_c": 4.685,
            "router_adamw_exempt": True,
            "smooth_log_adv_ssmax": True,
        }

    if family == "F4":
        # Cognitive LiquidNeuralODECore ETD4RK(n=1) + 4-Super-Domain Arsenal32 (#794)
        active_tools = 26 if mkt == "US" else (20 if mkt == "CN" else 16)
        primal_cap = min(24, max(8, int(n_p50 // 2)))
        return {
            "architecture_family": "F4_Cognitive_LiquidODE_Arsenal32",
            "arsenal_active_tools": active_tools,
            "arsenal_total_slots": 32,
            "consensus_var_ctx_out_dim": 8,
            "dispersion_preserving_softcap_c": 3.0,
            "inner_toolbox_active_ids": ["T0", "T1", "T2", "T9"],
            "inner_toolbox_pruned_ids": ["T3", "T4", "T5", "T6", "T7", "T8"],
            "mem_num_banks": 4,
            "mem_table_cap": mem_cap,
            "ode_integrator": "ETD4RK",
            "ode_n_substeps": 1,
            "ode_phi_activation": "SmoothSoftCap-GroupSort-2",
            "ode_phi_softcap_c": 2.0,
            "ode_width": width_d,
            "primal_rank_floor_cap": primal_cap,
            "router_adamw_exempt": True,
            "router_lr_scale": 0.25,
            "tool_mlp_rank_per_domain": 16,
            "tool_mlp_routed_top_k": 6,
            "tool_mlp_shared_tools": 2,
            "tool_mlp_super_domains": 4,
        }

    # F5: Apex Agentic / TabM-mini+ / Bin-Mean-Centered PLE-Q / Unified Single-MoE (#792)
    if n_p50 < 32.0:
        k_tabm = 4
    elif n_p50 >= 2500.0 and profile.n_eff_total >= 80_000.0 and not tight_vram:
        k_tabm = 16
    else:
        k_tabm = 8

    if t_tr < 500:
        b_ple = 4
    elif t_tr < 3000:
        b_ple = 8
    elif t_tr < 10_000:
        b_ple = 12
    else:
        b_ple = 16

    if n_p50 <= 96.0:
        f5_experts = 4
    elif n_p50 <= 4000.0 or tight_vram:
        f5_experts = 8
    else:
        f5_experts = 12
    routed_width = max(48, int(((int(round(0.75 * width_d)) + 7) // 8) * 8))
    return {
        "architecture_family": "F5_Apex_Agentic_TabM_PLEQ_SingleMoE",
        "diffx_post_sdpa_g1_gate": True,
        "dual_polarity_expost_deadzone_vetoed": True,
        "loop_k": 2,
        "mem_num_banks": 6,
        "mem_table_cap": mem_cap,
        "mhc_lite_bvn": True,
        "moe_chunk_dispatch_size": 256 if n_max > 512 else 0,
        "moe_post_grad_accum_bias_update": True,
        "moe_routed_experts": f5_experts,
        "moe_routed_width": routed_width,
        "moe_shared_experts": 1,
        "moe_shared_width": width_d,
        "moe_top_k": 2,
        "moe_z_loss_weight": 1e-3,
        "no_hardcoded_min_epoch_12": True,
        "ple_q_bin_mean_centered": True,
        "ple_q_bins": b_ple,
        "skip_dead_f5_head_in_sft": True,
        "tabm_adapter_adamw_exempt": True,
        "tabm_adapter_wd": 0.0,
        "tabm_bessel_fp64_var": True,
        "tabm_init_r1_std": 0.50,
        "tabm_k": k_tabm,
        "unified_single_moe": True,
    }


def _estimate_family_params(
    *,
    family: Literal["F1", "F2", "F3", "F4", "F5"],
    width_d: int,
    depth_l: int,
    d_in: int,
    struct_params: Mapping[str, Any],
    backbone_frozen: bool,
) -> tuple[int, int, int]:
    """Return exact deterministic ``(total_params, trainable_params, active_params)``."""
    prior = _FAMILY_PRIORS[family]
    d2 = float(width_d * width_d)
    base_d2 = float(prior["base_d2_coeff"]) + float(prior["per_layer_d2"]) * float(depth_l)

    extra_sparse_d2 = 0.0
    dormant_sparse_d2 = 0.0
    if family == "F3":
        e_cnt = int(struct_params["moe_num_experts"])
        tk = int(struct_params["moe_top_k"])
        # SwiGLU expert = 3 * D * d_ff = 3 * D^2; subtract ALL (E - top_k) dormant experts (AS6-05)
        extra_sparse_d2 = max(0.0, 3.0 * float(e_cnt - 4))
        dormant_sparse_d2 = max(0.0, 3.0 * float(max(0, e_cnt - tk)))
    elif family == "F5":
        e_cnt = int(struct_params["moe_routed_experts"])
        tk = int(struct_params["moe_top_k"])
        rw_ratio = float(struct_params["moe_routed_width"]) / float(width_d)
        extra_sparse_d2 = max(0.0, 3.0 * rw_ratio * float(e_cnt - 4))
        dormant_sparse_d2 = max(0.0, 3.0 * rw_ratio * float(max(0, e_cnt - tk)))

    linear_terms = (float(prior["linear_d"]) + 4.0 * float(d_in)) * float(width_d)
    if family == "F5":
        # TabM rank-1 adapters + PLE-Q bins
        k_t = int(struct_params["tabm_k"])
        b_p = int(struct_params["ple_q_bins"])
        linear_terms += float(k_t * (4 * width_d + d_in) + b_p * d_in * 4)

    total_params = max(100_000, int(round((base_d2 + extra_sparse_d2) * d2 + linear_terms)))
    active_params = max(
        100_000, int(round((base_d2 + extra_sparse_d2 - dormant_sparse_d2) * d2 + linear_terms))
    )
    active_params = min(total_params, active_params)

    if backbone_frozen:
        # Calibration head or lightweight RL execution policy overlay only (<= 4% of trunk)
        trainable_params = max(16_384, int(round(min(0.04 * float(total_params), 16.0 * d2))))
    else:
        trainable_params = total_params
    return total_params, trainable_params, active_params


def _compute_analytical_vram_fp64(
    *,
    family: Literal["F1", "F2", "F3", "F4", "F5"],
    stage: Literal["pretrain_ssl", "sft_supervised", "posttrain_cal", "rl_counterfactual"],
    profile: DatasetProfile,
    hw: HardwareProfile,
    width_d: int,
    depth_l: int,
    total_params: int,
    trainable_params: int,
    struct_params: Mapping[str, Any],
    use_bema: bool,
    bema_cpu_offload: bool,
    gradient_checkpointing: bool,
    zero_copy_session_store: bool,
    micro_batch_chunk_n: int,
    mps_workers_per_gpu: int,
    backbone_frozen: bool,
    interleaved_lanes: int = 1,
) -> tuple[VRAMBudgetBreakdown, Fraction]:
    """Upward-safe FP64 + exact Fraction strict-FP32 VRAM & CUDAGraph workspace breakdown."""
    prior = _FAMILY_PRIORS[family]
    n_max = profile.n_active_max
    t_tr = profile.t_train

    weights_b = 4.0 * float(total_params)
    grads_b = 4.0 * float(trainable_params)
    # Patched SF-Muon (x, z, mom = 12 B/p) on trainable trunk; AdamW (m, v = 8 B/p) when frozen
    opt_bpp = 8.0 if backbone_frozen else 12.0
    opt_b = opt_bpp * float(trainable_params)

    eff_bema_offload = bool(use_bema and bema_cpu_offload and (not hw.is_unified_memory))
    if use_bema and not backbone_frozen:
        if eff_bema_offload:
            bema_gpu_b = BEMA_OFFLOAD_PINNED_RING_GIB * GIB_BYTES
            bema_host_b = 8.0 * float(trainable_params)
        else:
            bema_gpu_b = 8.0 * float(trainable_params)
            bema_host_b = 0.0
    else:
        bema_gpu_b = 0.0
        bema_host_b = 0.0

    # Family memory table (CG double-buffered in/out, clamped cap per #789)
    mem_banks = int(struct_params["mem_num_banks"])
    mem_cap = int(struct_params["mem_table_cap"])
    mem_dim = int(struct_params.get("d_mem", width_d))
    family_mem_b = 2.0 * float(mem_cap) * float(mem_banks * mem_dim * 4 + 24)

    # Activations calibrated directly to #789 silicon-measured slopes on Blackwell sm_120.
    # Intra-layer point-wise operator chunking (FFN/MoE/ODE/ToolMLP/TabM) scales ~85% of
    # activations by eff_chunk_n while preserving ~15% full-session N_max cross-sectional slab
    # residency (ORTHO-LOSS-A / CS-SSA / LI-RMT / SSMax / PLE-Q remain 0-ULP full-session!).
    eff_chunk_n = min(n_max, micro_batch_chunk_n)
    h_scale = float(width_d) / 128.0
    l_scale = max(0.5, float(depth_l) / 2.0)
    act_slope_mib = float(prior["act_slope_mib_h128"]) * h_scale * l_scale
    ckpt_mult = SELECTIVE_CKPT_ACT_FACTOR if gradient_checkpointing else 1.0
    chunk_overhead = 1.15 if eff_chunk_n < n_max else 1.0
    stage_act_mult = 0.20 if backbone_frozen else (0.90 if stage == "pretrain_ssl" else 1.0)
    cross_sec_full_n_mib = 0.15 * float(n_max) * act_slope_mib * ckpt_mult * stage_act_mult
    pointwise_chunk_mib = (
        0.85 * float(eff_chunk_n) * act_slope_mib * ckpt_mult * chunk_overhead * stage_act_mult
    )
    act_raw_mib = cross_sec_full_n_mib + pointwise_chunk_mib
    # Add F2 LI/RMT explicit buffer cap accountability
    if family == "F2":
        act_raw_mib += float(struct_params["li_rmt_est_vram_mib"]) * (
            0.5 if gradient_checkpointing else 1.0
        )
    act_b = act_raw_mib * MIB_BYTES

    # Session panel VRAM: GPU-resident slab (Dense or Active-CSR) vs 2-slot pinned ZeroCopy
    sess_bytes = float(n_max * GPU_NEURAL_BYTES_PER_ASSET + GPU_SCALAR_PER_SESSION_BYTES)
    if zero_copy_session_store:
        panel_b = 2.0 * sess_bytes
    else:
        csr_ratio = 0.35 if n_max >= 10_000 else (0.72 if n_max >= 4000 else 1.0)
        panel_b = float(t_tr) * sess_bytes * csr_ratio

    # Static CUDAGraph & Triton workspaces (zero recapture invariant!)
    triton_ws_mib = TRITON_STATIC_WS_15K_MIB * min(1.0, float(n_max) / 15_000.0)
    triton_ws_b = max(0.014, triton_ws_mib) * MIB_BYTES
    cg_static_ws_b = CUBLAS_WORKSPACE_MIB * MIB_BYTES + sess_bytes + 0.12 * act_b
    cuda_ctx_b = hw.cuda_ctx_mib * MIB_BYTES

    # Allocator fragmentation (12% on dynamic activation + CG workspace under expandable_segments)
    frag_b = 0.12 * (act_b + cg_static_ws_b)

    single_worker_non_panel_b = (
        weights_b
        + grads_b
        + opt_b
        + bema_gpu_b
        + family_mem_b
        + act_b
        + cg_static_ws_b
        + triton_ws_b
        + cuda_ctx_b
        + frag_b
    )
    single_worker_b = single_worker_non_panel_b + panel_b

    # MPS or multi-lane packing on 1 GPU using exact UNROUNDED bytes (T6B-A-P0-05!)
    if mps_workers_per_gpu > 1:
        if zero_copy_session_store or panel_b > 2.0 * GIB_BYTES:
            shared_panel_b = panel_b
            per_worker_panel_b = 2.0 * sess_bytes
        else:
            shared_panel_b = 0.0
            per_worker_panel_b = panel_b
        packed_per_gpu_b = shared_panel_b + float(mps_workers_per_gpu) * (
            single_worker_non_panel_b + per_worker_panel_b
        )
    elif interleaved_lanes > 1:
        # Shared CUDA context + shared panel; private lane bytes computed unrounded before ceil!
        shared_lane_b = cuda_ctx_b + panel_b
        private_lane_b = max(0.0, single_worker_b - shared_lane_b)
        packed_per_gpu_b = shared_lane_b + float(interleaved_lanes) * private_lane_b
    else:
        packed_per_gpu_b = single_worker_b

    packed_agg_b = packed_per_gpu_b * float(hw.num_gpus)

    # Exact rational comparison against 0.90 * hard_vram_cap (zero silent rounding cheat!)
    gib_int = 1024**3
    exact_packed_per_gpu_gib = Fraction(int(math.ceil(packed_per_gpu_b)), gib_int)
    exact_packed_agg_gib = exact_packed_per_gpu_gib * hw.num_gpus
    exact_target_per_gpu = Fraction(str(hw.per_gpu_hard_vram_cap_gib)) * Fraction(9, 10)
    exact_target_agg = Fraction(str(hw.hard_vram_cap_gib)) * Fraction(9, 10)

    def _ceil_gib(n_bytes: float) -> float:
        return math.ceil((n_bytes / GIB_BYTES) * 10_000.0) / 10_000.0

    target_per_gpu_f = float(exact_target_per_gpu)
    target_agg_f = float(exact_target_agg)
    single_gib = _ceil_gib(single_worker_b)
    packed_per_gpu_gib = _ceil_gib(packed_per_gpu_b)
    packed_agg_gib = _ceil_gib(packed_agg_b)
    within_cap = (
        (exact_packed_per_gpu_gib <= exact_target_per_gpu)
        and (exact_packed_agg_gib <= exact_target_agg)
        and (packed_per_gpu_gib <= target_per_gpu_f)
        and (packed_agg_gib <= target_agg_f)
    )
    util_ratio = round(packed_agg_gib / hw.hard_vram_cap_gib, 6)

    breakdown = VRAMBudgetBreakdown(
        weights_fp32_gib=_ceil_gib(weights_b),
        grads_fp32_gib=_ceil_gib(grads_b),
        optimizer_state_gib=_ceil_gib(opt_b),
        bema_state_gpu_gib=_ceil_gib(bema_gpu_b),
        bema_state_host_gib=_ceil_gib(bema_host_b),
        family_memory_state_gib=_ceil_gib(family_mem_b),
        activations_fp32_gib=_ceil_gib(act_b),
        session_panel_vram_gib=_ceil_gib(panel_b),
        cudagraph_static_workspace_gib=_ceil_gib(cg_static_ws_b),
        triton_static_workspace_gib=_ceil_gib(triton_ws_b),
        cuda_context_gib=_ceil_gib(cuda_ctx_b),
        allocator_frag_overhead_gib=_ceil_gib(frag_b),
        single_worker_peak_vram_gib=single_gib,
        packed_per_gpu_peak_vram_gib=packed_per_gpu_gib,
        packed_aggregate_peak_vram_gib=packed_agg_gib,
        target_per_gpu_ceiling_gib=round(target_per_gpu_f, 4),
        target_aggregate_ceiling_gib=round(target_agg_f, 4),
        hard_vram_cap_gib=round(hw.hard_vram_cap_gib, 4),
        vram_utilization_vs_hard_cap=util_ratio,
        within_90pct_safety_cap=within_cap,
    )
    return breakdown, exact_packed_per_gpu_gib


def _select_information_theoretic_capacity(
    *,
    family: Literal["F1", "F2", "F3", "F4", "F5"],
    stage: Literal["pretrain_ssl", "sft_supervised", "posttrain_cal", "rl_counterfactual"],
    profile: DatasetProfile,
    override_width: int | None,
    override_depth: int | None,
    bayes_r2_prior: float = 0.01,
) -> tuple[int, int, dict[str, Any]]:
    """Select optimal ``(D*, L*)`` bounded by low-SNR financial DOF vs ``n_eff`` & breadth."""
    prior = _FAMILY_PRIORS[family]
    d_min = int(prior["depth_min"])
    d_max = int(prior["depth_max"])

    w_ov: int | None = None
    if override_width is not None:
        w_ov = _require_strict_int(override_width, "override_width", min_value=64, max_value=4096)
        if w_ov % 8 != 0:
            raise InvalidArchitectureConstraintError(
                f"override_width={w_ov} must be divisible by 8"
            )
    l_ov: int | None = None
    if override_depth is not None:
        l_ov = _require_strict_int(override_depth, "override_depth", min_value=1, max_value=12)

    # Blended spatial breadth combines market-factor effective breadth & idiosyncratic breadth
    n_blend = math.sqrt(
        max(1.0, profile.cs_eff_breadth)
        * max(1.0, min(profile.n_active_p50, profile.cs_eff_breadth_idio))
    )
    # Mild log-breadth factor reflects cross-sectional ranking observations in Head-A
    breadth_log_gain = 1.0 + 0.35 * math.log2(max(1.0, profile.n_active_p50 / 64.0))
    era_bonus = (
        1.0
        + 0.25 * profile.ds1_fraction
        + (
            0.15
            if (profile.pre2006_ds2_sessions > 0 and profile.post2009_ds2_sessions > 0)
            else 0.0
        )
    )
    stage_mult = 1.15 if stage == "pretrain_ssl" else 1.0
    info_tokens = (
        profile.t_eff
        * n_blend
        * math.sqrt(profile.feature_rank_proxy)
        * breadth_log_gain
        * era_bonus
        * stage_mult
    )
    # Low-SNR financial cross-multiplied capacity boundary (#837 P0-04 + #842 Law 1 + #859 AS6-06):
    # Anchored to family's exact reference active params P_{f,0}(128, 2) at canonical Top-64
    # (T=1008, N=64, d_in=169, R^2_Bayes=0.01) using exact Fraction cross-multiplication
    # (zero FP64 -2.3e-10 equality demotion and ZERO forced D=128 floor override!).
    g_nw_ref = _newey_west_inflation_fp64(MARKET_DEFAULT_AUTOCORRS["US"])
    t_eff_ref = 1008.0 / g_nw_ref
    cs_eff_ref = 64.0 / (1.0 + 63.0 * float(MARKET_DEFAULT_MEAN_CORR["US"]))
    cs_idio_ref = 64.0 / (1.0 + 63.0 * float(MARKET_DEFAULT_IDIO_CORR["US"]))
    n_blend_ref = math.sqrt(cs_eff_ref * cs_idio_ref)
    f_rank_ref = 0.42 * 169.0
    info_tokens_ref = t_eff_ref * n_blend_ref * math.sqrt(f_rank_ref)

    h_ref, _ = _resolve_power_of_two_heads(128, preferred_head_dim=int(prior["preferred_head_dim"]))
    sp_ref = _build_family_structural_params(
        family=family,
        profile=profile,
        width_d=128,
        depth_l=d_min,
        num_heads=h_ref,
        tight_vram=False,
    )
    _, _, p0_active_128 = _estimate_family_params(
        family=family,
        width_d=128,
        depth_l=d_min,
        d_in=profile.d_in,
        struct_params=sp_ref,
        backbone_frozen=False,
    )

    info_ratio = max(1e-9, info_tokens / max(1e-9, info_tokens_ref))
    snr_factor = math.sqrt(bayes_r2_prior / 0.01)
    cap_mult = (info_ratio**0.46) * snr_factor
    if abs(cap_mult - 1.0) <= 1e-12:
        cap_frac = Fraction(1, 1)
    else:
        cap_frac = Fraction(cap_mult).limit_denominator(10**9)
    target_active_params = int((Fraction(p0_active_128) * cap_frac).__floor__())

    # Monotone family-specific (D, L) capacity ladder (capped <= 4 layers at default low SNR)
    d_cap_snr = min(d_max, 4) if bayes_r2_prior <= 0.02 else d_max
    d_mid = min(d_cap_snr, d_min + 1)
    d_hi = min(d_cap_snr, d_min + 2)
    ladder: list[tuple[int, int]] = [
        (64, d_min),
        (128, d_min),
        (192, d_min),
        (256, d_min),
        (256, d_mid),
        (384, d_mid),
        (384, d_hi),
        (512, d_hi),
        (512, d_cap_snr),
        (768, d_cap_snr),
        (1024, d_cap_snr),
    ]
    # Deduplicate preserving order
    dedup: list[tuple[int, int]] = []
    for pair in ladder:
        if not dedup or dedup[-1] != pair:
            dedup.append(pair)

    h_min, _ = _resolve_power_of_two_heads(
        dedup[0][0], preferred_head_dim=int(prior["preferred_head_dim"])
    )
    sp_min = _build_family_structural_params(
        family=family,
        profile=profile,
        width_d=dedup[0][0],
        depth_l=dedup[0][1],
        num_heads=h_min,
        tight_vram=False,
    )
    _, _, min_cand_act_p = _estimate_family_params(
        family=family,
        width_d=dedup[0][0],
        depth_l=dedup[0][1],
        d_in=profile.d_in,
        struct_params=sp_min,
        backbone_frozen=False,
    )
    min_exceeds_target = (target_active_params <= 0) or (min_cand_act_p > target_active_params)

    if w_ov is not None:
        chosen_w = w_ov
        chosen_l = d_min if l_ov is None else l_ov
        mode_str = "explicit_override"
    else:
        chosen: tuple[int, int] | None = None
        for cand_w, cand_l in dedup:
            h_c, _ = _resolve_power_of_two_heads(
                cand_w, preferred_head_dim=int(prior["preferred_head_dim"])
            )
            sp_c = _build_family_structural_params(
                family=family,
                profile=profile,
                width_d=cand_w,
                depth_l=cand_l,
                num_heads=h_c,
                tight_vram=False,
            )
            _, _, act_p = _estimate_family_params(
                family=family,
                width_d=cand_w,
                depth_l=cand_l,
                d_in=profile.d_in,
                struct_params=sp_c,
                backbone_frozen=False,
            )
            # Exact cross-multiplied integer comparison (AS6-06: zero FP64 equality demotion!)
            if act_p * cap_frac.denominator <= p0_active_128 * cap_frac.numerator:
                chosen = (cand_w, cand_l)
            else:
                break

        # T6B-A-P0-03: Never silently claim capacity feasibility if even D=64 exceeds target!
        if chosen is None:
            chosen_w, chosen_l = dedup[0]
        else:
            chosen_w, chosen_l = chosen

        if l_ov is not None:
            chosen_l = l_ov
            mode_str = "explicit_depth_override"
        else:
            mode_str = "cross_multiplied_family_native_low_snr_ladder"

    # T6C-A-P0-02: Compute true capacity certification for the chosen (chosen_w, chosen_l)
    # unconditionally — override_width & override_depth NEVER bypass capacity certification!
    h_sel, _ = _resolve_power_of_two_heads(
        chosen_w, preferred_head_dim=int(prior["preferred_head_dim"])
    )
    sp_sel = _build_family_structural_params(
        family=family,
        profile=profile,
        width_d=chosen_w,
        depth_l=chosen_l,
        num_heads=h_sel,
        tight_vram=False,
    )
    _, _, chosen_act_p = _estimate_family_params(
        family=family,
        width_d=chosen_w,
        depth_l=chosen_l,
        d_in=profile.d_in,
        struct_params=sp_sel,
        backbone_frozen=False,
    )
    capacity_feasible = (target_active_params > 0) and (chosen_act_p <= target_active_params)

    return (
        chosen_w,
        chosen_l,
        {
            "auto_promotion_allowed": capacity_feasible,
            "bayes_r2_prior": round(bayes_r2_prior, 6),
            "breadth_log_gain": round(breadth_log_gain, 6),
            "capacity_feasible": capacity_feasible,
            "capacity_multiplier": round(cap_mult, 6),
            "era_bonus": round(era_bonus, 6),
            "forced_min_width_override": False,
            "info_tokens_eff": round(info_tokens, 3),
            "info_tokens_ref_top64": round(info_tokens_ref, 3),
            "minimum_candidate_exceeds_target": min_exceeds_target,
            "mode": mode_str,
            "n_blend_spatial": round(n_blend, 6),
            "ref_active_params_128": p0_active_128,
            "selected_active_params": chosen_act_p,
            "snr_factor": round(snr_factor, 6),
            "target_active_params": target_active_params,
        },
    )


def _compute_epochs_and_accum(
    *,
    stage: Literal["pretrain_ssl", "sft_supervised", "posttrain_cal", "rl_counterfactual"],
    profile: DatasetProfile,
) -> tuple[int, int]:
    """Compute causal schedule epochs and gradient accumulation steps."""
    t_tr = profile.t_train
    if stage == "pretrain_ssl":
        epochs = 4 if t_tr >= 3000 else (6 if t_tr >= 1000 else 8)
        if t_tr >= 10_000:
            epochs = 3
        grad_accum = 8 if t_tr >= 500 else 4
    elif stage == "sft_supervised":
        # Harmonized with #686 (12-24 deeper epochs on DS2; fewer on massive century DS1+DS2)
        if t_tr < 1200:
            epochs = 18
        elif t_tr < 3000:
            epochs = 16
        elif t_tr < 10_000:
            epochs = 14
        else:
            epochs = 10
        grad_accum = 8 if t_tr >= 500 else 4
    elif stage == "posttrain_cal":
        epochs = 5
        grad_accum = 4
    else:  # rl_counterfactual
        epochs = 8 if t_tr < 5000 else 6
        grad_accum = 4
    return epochs, grad_accum


_COLLISION_SENTINEL_PARAMS: tuple[str, ...] = (
    "trunk_ffn.w_gate",
    "experts.0.w_gate",
    "swiglu.w_gate",
    "tabm.w1",
    "tabm_backbone.w1",
    "tabm_backbone.w_base",
    "core.layer1.ffn.w_up.weight",
    "core.layer2.attn.q_proj.weight",
    "transformer.layers.0.linear1.weight",
    "transformer.layers.0.linear2.weight",
    "depth_bias_proj.weight",
    "encoder1.linear.weight",
    "router1.linear.weight",
    "block_b1.weight",
    "sub1.proj.weight",
    "sub2.fc.weight",
    "emb1.proj.weight",
)


VALID_ADAMW_EXEMPT_ROLES: frozenset[str] = frozenset(
    {
        "norm",
        "bias",
        "embedding",
        "zero_init",
        "spectral",
        "tabm_r",
        "tabm_s",
        "moe_router",
        "linear_probe",
        "memory_projection",
        "rls_projection",
        "alpha_head",
        "distribution_head",
        "hazard_head",
        "calibrator",
    }
)
FORBIDDEN_STATE_ROLES: frozenset[str] = frozenset(
    {
        "rls_stat",
        "memory_state",
        "running_buffer",
    }
)


def route_parameter_by_role(
    role: str,
    *,
    ndim: int,
    shape: Sequence[int],
    requires_grad: bool = True,
    is_sphere_manifold: bool = False,
) -> Literal["frozen", "adamw", "sf_muon"]:
    """Fail-closed explicit role-based parameter router (#859 AS6-07 / §12.3 INV-156).

    Never depends solely on substring matching: resolves optimizer ownership from explicit
    parameter role, dimensionality, shape, and manifold metadata.
    """
    req_g = _require_strict_bool(requires_grad, "requires_grad")
    is_sph = _require_strict_bool(is_sphere_manifold, "is_sphere_manifold")
    if type(role) is not str or not role.strip():
        raise InvalidArchitectureConstraintError("UNREGISTERED_PARAMETER_ROLE: role must be str")
    role_k = role.strip()
    # T6B-A-P0-04: Validate role membership BEFORE dimensionality/shape/sphere exemptions!
    if role_k in FORBIDDEN_STATE_ROLES:
        if req_g:
            raise InvalidArchitectureConstraintError(
                f"NONTRAINABLE_STATE_IN_OPTIMIZER_REGISTRY: role={role_k!r} must not be trainable"
            )
        return "frozen"
    if role_k not in (VALID_ADAMW_EXEMPT_ROLES | {"hidden_dense"}):
        raise InvalidArchitectureConstraintError(
            f"UNREGISTERED_PARAMETER_ROLE: unrecognized role {role_k!r}"
        )
    if not req_g:
        return "frozen"
    nd_i = _require_strict_int(ndim, "ndim", min_value=0, max_value=8)
    sh_t = tuple(_require_strict_int(d, "shape_dim", min_value=0) for d in shape)
    if len(sh_t) != nd_i:
        raise InvalidArchitectureConstraintError(
            f"Parameter shape length {len(sh_t)} != ndim {nd_i}"
        )
    if (
        nd_i != 2
        or (len(sh_t) > 0 and min(sh_t) <= 1)
        or is_sph
        or (role_k in VALID_ADAMW_EXEMPT_ROLES)
    ):
        return "adamw"
    return "sf_muon"


def verify_parameter_role_partition(
    param_manifest: Sequence[Mapping[str, Any]],
    plan: AutoSizePlan,
    *,
    expected_trainable_ids: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Verify INV-156 (disjoint complete partition) & INV-157 (exact 5x Muon LR & wd/5)."""
    if not param_manifest:
        raise InvalidArchitectureConstraintError("param_manifest must be non-empty")
    seen_names: set[str] = set()
    seen_identities: set[Any] = set()
    p_adamw: set[Any] = set()
    p_muon: set[Any] = set()
    p_frozen: set[Any] = set()
    for idx, entry in enumerate(param_manifest):
        pname = entry.get("name")
        if type(pname) is not str or not pname.strip():
            raise InvalidArchitectureConstraintError(f"param_manifest[{idx}].name must be str")
        if pname in seen_names:
            raise InvalidArchitectureConstraintError(
                f"INV156_DUPLICATE_PARAMETER: parameter {pname!r} appears more than once"
            )
        seen_names.add(pname)
        canonical_id = entry["param_id"] if "param_id" in entry else pname
        if canonical_id in seen_identities:
            raise InvalidArchitectureConstraintError(
                f"INV156_DUPLICATE_PARAM_IDENTITY: underlying parameter identity {canonical_id!r} "
                f"(entry {pname!r}) appears more than once!"
            )
        seen_identities.add(canonical_id)
        target = route_parameter_by_role(
            entry.get("role", ""),
            ndim=entry.get("ndim", -1),
            shape=entry.get("shape", ()),
            requires_grad=entry.get("requires_grad", True),
            is_sphere_manifold=entry.get("is_sphere_manifold", False),
        )
        if target == "frozen":
            p_frozen.add(canonical_id)
        elif target == "adamw" or plan.backbone_frozen:
            p_adamw.add(canonical_id)
        else:
            p_muon.add(canonical_id)
    # INV-156: Disjoint complete coverage of trainable parameter identities
    if p_adamw & p_muon:
        raise InvalidArchitectureConstraintError(
            "INV156_OVERLAPPING_PARTITION: P_A & P_mu != empty"
        )
    trainable_all = seen_identities - p_frozen
    if (p_adamw | p_muon) != trainable_all:
        raise InvalidArchitectureConstraintError(
            "INV156_INCOMPLETE_PARTITION: P_A | P_mu != P_trainable"
        )
    if expected_trainable_ids is not None:
        exp_set = set(expected_trainable_ids)
        if (p_adamw | p_muon) != exp_set:
            raise InvalidArchitectureConstraintError(
                "INV156_INVENTORY_MISMATCH: partitioned trainable identities do not match "
                "independent model trainable inventory!"
            )
    # INV-157: Full single-owner 5x Muon LR, wd/5, scale==1.0, and compensation==1.0 check!
    if plan.autosize_enabled and not plan.backbone_frozen:
        muon_grps = [g for g in plan.optimizer_groups if g.optimizer == "sf_muon"]
        if len(muon_grps) != 1:
            raise InvalidArchitectureConstraintError(
                f"INV157_MUON_GROUP_COUNT: expected 1 sf_muon group, got {len(muon_grps)}"
            )
        g = muon_grps[0]
        expected_muon_lr = MUON_EXACT_LR_MULT * plan.adamw_hidden_lr
        expected_muon_wd = min(V15_MUON_WD_MAX_CAP, plan.adamw_weight_decay / MUON_EXACT_LR_MULT)
        if not (
            g.lr == plan.muon_hidden_lr
            and plan.muon_hidden_lr == expected_muon_lr
            and g.weight_decay == plan.muon_weight_decay
            and plan.muon_weight_decay == expected_muon_wd
            and plan.muon_lr_scale == 1.0
            and plan.modular_duality_lr_compensation == 1.0
        ):
            raise InvalidArchitectureConstraintError(
                f"INV157_BREACH: group(lr={g.lr}, wd={g.weight_decay}) vs plan("
                f"muon_lr={plan.muon_hidden_lr}, exp_lr={expected_muon_lr}, "
                f"muon_wd={plan.muon_weight_decay}, exp_wd={expected_muon_wd}, "
                f"scale={plan.muon_lr_scale}, comp={plan.modular_duality_lr_compensation})"
            )
    return {
        "inv_156_pass": True,
        "inv_157_pass": True,
        "n_adamw": len(p_adamw),
        "n_frozen": len(p_frozen),
        "n_muon": len(p_muon),
        "n_total": len(seen_identities),
    }


def _verify_exemption_token_hygiene(groups: Sequence[OptimizerGroupSpec]) -> None:
    """Fail closed if any AdamW exemption token collides with SwiGLU w_gate / TabM w1."""
    for grp in groups:
        if grp.optimizer != "adamw":
            continue
        for tok in grp.param_match_tokens:
            low = tok.strip().lower()
            if low in FORBIDDEN_EXEMPTION_SUBSTRINGS:
                raise InvalidArchitectureConstraintError(
                    f"EXEMPTION_SUBSTRING_COLLISION: group={grp.group_name!r} uses forbidden "
                    f"bare token {tok!r} (collides with SwiGLU w_gate / TabM w1)"
                )
            for sentinel in _COLLISION_SENTINEL_PARAMS:
                if low in sentinel.lower():
                    raise InvalidArchitectureConstraintError(
                        f"EXEMPTION_SUBSTRING_COLLISION: group={grp.group_name!r} token {tok!r} "
                        f"matches hidden Muon parameter {sentinel!r}"
                    )


def _build_optimizer_groups(
    *,
    family: Literal["F1", "F2", "F3", "F4", "F5"],
    stage: Literal["pretrain_ssl", "sft_supervised", "posttrain_cal", "rl_counterfactual"],
    backbone_frozen: bool,
    base_lr_adamw: float,
    muon_hidden_lr: float,
    muon_wd: float,
    adamw_hidden_lr: float,
    adamw_readout_lr: float,
    adamw_wd: float,
    struct_params: Mapping[str, Any],
    cautious_weight_decay: bool = True,
) -> tuple[OptimizerGroupSpec, ...]:
    """Build explicit per-family SF-Muon vs AdamW (decay vs no_decay) parameter-group specs."""
    cwd_flag = _require_strict_bool(cautious_weight_decay, "cautious_weight_decay")
    if backbone_frozen:
        if stage == "posttrain_cal":
            cal_lr = base_lr_adamw * 0.25
            groups_cal = (
                OptimizerGroupSpec(
                    group_name=f"{family.lower()}_adamw_no_decay_posttrain_cal_heads",
                    optimizer="adamw",
                    lr=cal_lr,
                    weight_decay=0.0,
                    cautious_weight_decay=False,
                    lr_multiplier_vs_base=0.25,
                    param_match_tokens=(
                        "cal_head",
                        "temp_scale",
                        "pava_affine",
                        "fp_cal",
                        "chb_cal",
                    ),
                    rationale="Frozen backbone: pure zero-WD AdamW on calibration heads only",
                ),
            )
            _verify_exemption_token_hygiene(groups_cal)
            return groups_cal
        rl_lr = min(1.5e-4, base_lr_adamw * 0.40)
        groups_rl = (
            OptimizerGroupSpec(
                group_name=f"{family.lower()}_adamw_decay_rl_counterfactual_overlay",
                optimizer="adamw",
                lr=rl_lr,
                weight_decay=1e-4,
                cautious_weight_decay=cwd_flag,
                lr_multiplier_vs_base=round(rl_lr / max(base_lr_adamw, 1e-12), 6),
                param_match_tokens=("rl_exec_policy", "rl_value_head", "overlay_gate"),
                rationale="Frozen SFT forecast trunk (0-XOR): pure AdamW on RL execution overlay",
            ),
        )
        _verify_exemption_token_hygiene(groups_rl)
        return groups_rl

    muon_ratio = round(muon_hidden_lr / max(base_lr_adamw, 1e-12), 6)
    readout_ratio = round(adamw_readout_lr / max(base_lr_adamw, 1e-12), 6)

    if family == "F1":
        mem_lr = min(adamw_hidden_lr * 1.67, muon_hidden_lr * 0.55)
        mem_wd = min(V15_ADAMW_WD_MAX_CAP, max(adamw_wd, mem_lr / 1.67))
        groups_out: tuple[OptimizerGroupSpec, ...] = (
            OptimizerGroupSpec(
                group_name="f1_muon_hidden_2d",
                optimizer="sf_muon",
                lr=muon_hidden_lr,
                weight_decay=muon_wd,
                cautious_weight_decay=cwd_flag,
                lr_multiplier_vs_base=muon_ratio,
                param_match_tokens=(
                    "trunk_ffn.w_gate",
                    "trunk_ffn.w_up",
                    "trunk_ffn.w_down",
                    "fusion_proj",
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "out_proj",
                ),
                rationale="F1 2D trunk/FFN/CS-SSA projections under SF-Muon + sigma1<=2.0 guard",
            ),
            OptimizerGroupSpec(
                group_name="f1_adamw_decay_memory_and_landmarks",
                optimizer="adamw",
                lr=mem_lr,
                weight_decay=mem_wd,
                cautious_weight_decay=cwd_flag,
                lr_multiplier_vs_base=round(mem_lr / max(base_lr_adamw, 1e-12), 6),
                param_match_tokens=("mem_bank", "three_mem", "landmark_", "contrast_proj"),
                rationale="F1 spectral-bounded 3-memory/landmark AdamW decay exemption (#788)",
            ),
            OptimizerGroupSpec(
                group_name="f1_adamw_decay_readout_heads",
                optimizer="adamw",
                lr=adamw_readout_lr,
                weight_decay=adamw_wd,
                cautious_weight_decay=cwd_flag,
                lr_multiplier_vs_base=readout_ratio,
                param_match_tokens=("alpha_head", "ch_a_head", "ch_b_head", "fp_head"),
                rationale="Complete(d)P 1/m_N width-scaled AdamW decay linear readout heads",
            ),
            OptimizerGroupSpec(
                group_name="f1_adamw_no_decay_norms_biases_gates",
                optimizer="adamw",
                lr=base_lr_adamw,
                weight_decay=0.0,
                cautious_weight_decay=False,
                lr_multiplier_vs_base=1.0,
                param_match_tokens=(
                    "norm",
                    ".bias",
                    "tau_s",
                    "read_gate",
                    "shock_gate",
                    "enc_tabm_skip",
                ),
                rationale="Zero-WD AdamW for 1D norms, biases, scalar gates, and energy scales",
            ),
        )
    elif family == "F2":
        # Exact 5-group F2 optimizer split (#790 B6 + #808 + #810/#811 wd=0 on poles/spheres)
        sphere_lr = adamw_hidden_lr * 0.50
        groups_out = (
            OptimizerGroupSpec(
                group_name="f2_group1_muon_hidden_2d",
                optimizer="sf_muon",
                lr=muon_hidden_lr,
                weight_decay=muon_wd,
                cautious_weight_decay=cwd_flag,
                lr_multiplier_vs_base=muon_ratio,
                param_match_tokens=("dendritic.w_", "pc_trunk.ffn", "st_pc_pred", "ffn.w_"),
                rationale="F2 Group 1: unconstrained 2D hidden matrices under compensated SF-Muon",
            ),
            OptimizerGroupSpec(
                group_name="f2_group2_adamw_no_decay_sphere_spectral_zero_init",
                optimizer="adamw",
                lr=sphere_lr,
                weight_decay=0.0,
                cautious_weight_decay=False,
                lr_multiplier_vs_base=round(sphere_lr / max(base_lr_adamw, 1e-12), 6),
                param_match_tokens=(
                    "holographic_3l",
                    "area_u",
                    "area_v",
                    "mkt_bypass",
                    "sec_bypass",
                    "so2_phase_proj",
                    "st_pc_out",
                    "ecd.out_proj",
                    "w_td",
                    "w_h",
                    "w_x",
                    "w_e",
                    "w_o",
                    "spectral_linear",
                ),
                rationale=(
                    "F2 Group 2: zero-WD AdamW for sphere/spectral (isinstance precedence)/"
                    "zero-init (#790/#811/#837)"
                ),
            ),
            OptimizerGroupSpec(
                group_name="f2_group3_adamw_no_decay_ecd_poles_dendritic_pi",
                optimizer="adamw",
                lr=base_lr_adamw,
                weight_decay=0.0,
                cautious_weight_decay=False,
                lr_multiplier_vs_base=1.0,
                param_match_tokens=(
                    "ecd_poles",
                    "ecd_gamma",
                    "apical_gates",
                    "active_inference_pi",
                ),
                rationale="F2 Group 3: zero-WD AdamW for ECD poles, dendritic gates, Pi (#811)",
            ),
            OptimizerGroupSpec(
                group_name="f2_group4_adamw_decay_readout_and_input",
                optimizer="adamw",
                lr=adamw_readout_lr,
                weight_decay=adamw_wd,
                cautious_weight_decay=cwd_flag,
                lr_multiplier_vs_base=readout_ratio,
                param_match_tokens=(
                    "input_proj",
                    "alpha_head",
                    "ch_a_head",
                    "ch_b_head",
                    "fp_head",
                ),
                rationale="F2 Group 4: Complete(d)P 1/m_N width-scaled AdamW decay readout/input",
            ),
            OptimizerGroupSpec(
                group_name="f2_group5_adamw_no_decay_norms_biases",
                optimizer="adamw",
                lr=base_lr_adamw,
                weight_decay=0.0,
                cautious_weight_decay=False,
                lr_multiplier_vs_base=1.0,
                param_match_tokens=("norm", ".bias", "turrigiano"),
                rationale="F2 Group 5: Zero-WD AdamW for norms, biases, and homeostasis gains",
            ),
        )
    elif family == "F3":
        router_lr = base_lr_adamw / 3.0
        groups_out = (
            OptimizerGroupSpec(
                group_name="f3_muon_hidden_2d",
                optimizer="sf_muon",
                lr=muon_hidden_lr,
                weight_decay=muon_wd,
                cautious_weight_decay=cwd_flag,
                lr_multiplier_vs_base=muon_ratio,
                param_match_tokens=(
                    "experts.",
                    "shared_expert.",
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "out_proj",
                    "swiglu",
                ),
                rationale="F3 2D MoE experts & Smooth-SSMax projections under Complete(d)P SF-Muon",
            ),
            OptimizerGroupSpec(
                group_name="f3_adamw_no_decay_routers_rls_memory",
                optimizer="adamw",
                lr=router_lr,
                weight_decay=0.0,
                cautious_weight_decay=False,
                lr_multiplier_vs_base=round(1.0 / 3.0, 6),
                param_match_tokens=(
                    "step_routers",
                    "moe_router",
                    "balance_bias",
                    "halt_gate",
                    "matured_rls",
                    ".rls",
                    "za_highway",
                    "titans_mem",
                    "hrr",
                ),
                rationale="F3 zero-WD router/RLS/Titans/HRR AdamW exemption (1/3x LR #785/#811)",
            ),
            OptimizerGroupSpec(
                group_name="f3_adamw_decay_readout_heads",
                optimizer="adamw",
                lr=adamw_readout_lr,
                weight_decay=adamw_wd,
                cautious_weight_decay=cwd_flag,
                lr_multiplier_vs_base=readout_ratio,
                param_match_tokens=("alpha_head", "ch_a_head", "ch_b_head", "fp_head"),
                rationale="Complete(d)P 1/m_N width-scaled AdamW decay linear readout heads",
            ),
            OptimizerGroupSpec(
                group_name="f3_adamw_no_decay_norms_biases",
                optimizer="adamw",
                lr=base_lr_adamw,
                weight_decay=0.0,
                cautious_weight_decay=False,
                lr_multiplier_vs_base=1.0,
                param_match_tokens=("norm", ".bias", "ssmax_s"),
                rationale="Zero-WD AdamW for norms, biases, and Smooth-SSMax scalar gates",
            ),
        )
    elif family == "F4":
        r_scale = float(struct_params["router_lr_scale"])
        router_lr = base_lr_adamw * r_scale
        groups_out = (
            OptimizerGroupSpec(
                group_name="f4_muon_hidden_2d",
                optimizer="sf_muon",
                lr=muon_hidden_lr,
                weight_decay=muon_wd,
                cautious_weight_decay=cwd_flag,
                lr_multiplier_vs_base=muon_ratio,
                param_match_tokens=(
                    "liquid_ode.w_",
                    "tool_mlp.w_",
                    "context_eng.",
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "out_proj",
                ),
                rationale="F4 2D LiquidODE & 4-Super-Domain SwiGLU-ToolMLP weights under SF-Muon",
            ),
            OptimizerGroupSpec(
                group_name="f4_adamw_no_decay_routers_probes_consensus",
                optimizer="adamw",
                lr=router_lr,
                weight_decay=0.0,
                cautious_weight_decay=False,
                lr_multiplier_vs_base=r_scale,
                param_match_tokens=(
                    "tool_router",
                    "domain_router",
                    "tool_probe",
                    "var_ctx_proj",
                    "consensus",
                    "domain_inertia",
                    "ode_tau",
                    "arsenal_bridge",
                    "_bridge",
                ),
                rationale="F4 zero-WD routers/probes/C->8 consensus/ODE tau (0.25x LR #794)",
            ),
            OptimizerGroupSpec(
                group_name="f4_adamw_decay_readout_heads",
                optimizer="adamw",
                lr=adamw_readout_lr,
                weight_decay=adamw_wd,
                cautious_weight_decay=cwd_flag,
                lr_multiplier_vs_base=readout_ratio,
                param_match_tokens=("alpha_head", "ch_a_head", "ch_b_head", "fp_head"),
                rationale="Complete(d)P 1/m_N width-scaled AdamW decay linear readout heads",
            ),
            OptimizerGroupSpec(
                group_name="f4_adamw_no_decay_norms_biases",
                optimizer="adamw",
                lr=base_lr_adamw,
                weight_decay=0.0,
                cautious_weight_decay=False,
                lr_multiplier_vs_base=1.0,
                param_match_tokens=("norm", ".bias", "enc_tabm_skip"),
                rationale="Zero-WD AdamW for norms, biases, and skip gates",
            ),
        )
    else:
        # F5: Strict zero-WD AdamW exemption for TabM rank-1 adapters/biases, PLE-Q, routers
        router_lr = base_lr_adamw / 3.0
        groups_out = (
            OptimizerGroupSpec(
                group_name="f5_muon_hidden_2d",
                optimizer="sf_muon",
                lr=muon_hidden_lr,
                weight_decay=muon_wd,
                cautious_weight_decay=cwd_flag,
                lr_multiplier_vs_base=muon_ratio,
                param_match_tokens=(
                    "diffx.q_proj",
                    "diffx.k_proj",
                    "diffx.v_proj",
                    "diffx.out_proj",
                    "single_moe.experts",
                    "single_moe.shared_expert",
                    "tabm_backbone.w_base",
                ),
                rationale="F5 unconstrained 2D DiffX/Single-MoE/TabM shared weights under SF-Muon",
            ),
            OptimizerGroupSpec(
                group_name="f5_adamw_no_decay_tabm_adapters_biases_pleq",
                optimizer="adamw",
                lr=base_lr_adamw,
                weight_decay=0.0,
                cautious_weight_decay=False,
                lr_multiplier_vs_base=1.0,
                param_match_tokens=(
                    "tabm_r",
                    "tabm_s",
                    ".r1",
                    ".r2",
                    ".s1",
                    ".s2",
                    ".r_in",
                    ".s_out",
                    ".r_skip",
                    ".b1",
                    ".b2",
                    "ple_q",
                    "diag_scale",
                    "g1_gate",
                ),
                rationale="F5 zero-WD AdamW exemption for TabM adapters/biases & PLE-Q (#792)",
            ),
            OptimizerGroupSpec(
                group_name="f5_adamw_no_decay_routers_and_landmarks",
                optimizer="adamw",
                lr=router_lr,
                weight_decay=0.0,
                cautious_weight_decay=False,
                lr_multiplier_vs_base=round(1.0 / 3.0, 6),
                param_match_tokens=("moe_router", "balance_bias", "landmarks", "mix_gate"),
                rationale="F5 zero-WD MoE router & DiffX landmark exemption (1/3x LR)",
            ),
            OptimizerGroupSpec(
                group_name="f5_adamw_decay_readout_heads",
                optimizer="adamw",
                lr=adamw_readout_lr,
                weight_decay=adamw_wd,
                cautious_weight_decay=cwd_flag,
                lr_multiplier_vs_base=readout_ratio,
                param_match_tokens=("w2_k", "alpha_head", "ch_a_head", "ch_b_head", "fp_head"),
                rationale="Complete(d)P 1/m_N width-scaled AdamW decay per-member/channel heads",
            ),
            OptimizerGroupSpec(
                group_name="f5_adamw_no_decay_norms_biases",
                optimizer="adamw",
                lr=base_lr_adamw,
                weight_decay=0.0,
                cautious_weight_decay=False,
                lr_multiplier_vs_base=1.0,
                param_match_tokens=("norm", ".bias"),
                rationale="Zero-WD AdamW for 1D normalization scales and biases",
            ),
        )

    _verify_exemption_token_hygiene(groups_out)
    return groups_out


def solve_family_autosize_plan(
    dataset_profile: DatasetProfile,
    family: str,
    hardware_profile: str | HardwareProfile,
    stage: str = "sft_supervised",
    *,
    enabled: bool = True,
    baseline_config: Mapping[str, Any] | None = None,
    precision_policy: str = STRICT_FP32_POLICY,
    allow_tf32: bool = False,
    autocast_enabled: bool = False,
    use_bf16_ns: bool = False,
    override_width: int | None = None,
    override_depth: int | None = None,
    override_heads: int | None = None,
    requested_mps_workers: int | None = None,
    bayes_r2_prior: float = 0.01,
) -> AutoSizePlan:
    """Pure deterministic FP64 solver producing a verified ``AutoSizePlan`` for ONE family.

    Guarantees:
      - Standalone family ``F1..F5`` ONLY (fail-closed ``CrossFamilyMixingError``).
      - Strict IEEE-754 FP32 (fail-closed ``PrecisionPolicyViolationError``).
      - Distinct family-native structural parameters (``#808``).
      - Financial ``Complete(d)P`` LR/WD/init scaling bounded up to ``N = 15,000``.
      - Analytical peak VRAM ``<= 0.90 * hard_vram_cap_gib`` (and per-GPU cap) with
        automatic mitigation ladder and zero CUDAGraph recaptures.
      - ``enabled=False`` provides exact ``0-ULP`` passthrough of ``baseline_config``.
    """
    _validate_precision_contract(
        precision_policy=precision_policy,
        allow_tf32=allow_tf32,
        autocast_enabled=autocast_enabled,
        use_bf16_ns=use_bf16_ns,
    )
    en_b = _require_strict_bool(enabled, "enabled")
    prof = _validate_dataset_profile_integrity(dataset_profile)
    fam = _validate_standalone_family(family)
    stg = _validate_stage(stage)
    hw = get_hardware_profile(hardware_profile)
    prior = _FAMILY_PRIORS[fam]
    r2_prior = _require_finite_fp64(bayes_r2_prior, "bayes_r2_prior", min_open=0.0, max_closed=1.0)

    if requested_mps_workers is not None:
        req_mps = _require_strict_int(
            requested_mps_workers, "requested_mps_workers", min_value=1, max_value=8
        )
    else:
        req_mps = None

    backbone_frozen = stg in ("posttrain_cal", "rl_counterfactual")
    use_bema = stg in ("pretrain_ssl", "sft_supervised")
    epochs_rec, base_grad_accum = _compute_epochs_and_accum(stage=stg, profile=prof)
    n_p50_i = max(1, int(round(prof.n_active_p50)))
    adaptive_core_k = min(n_p50_i, min(500, max(64, n_p50_i // 4)))  # CARBON-P0-01 (#810/#811)

    # 0-ULP OFF passthrough mode (T6B-A-P0-06: complete lossless config round-trip & strict keys)
    if not en_b:
        supported_off_keys = frozenset(
            {
                "width_d",
                "depth_l",
                "num_heads",
                "base_lr_adamw",
                "weight_decay",
                "modular_duality",
                "muon_lr_mult",
                "muon_lr_scale",
                "ortho_loss_a_enabled",
                "adaptive_core_k",
                "epochs_recommended",
                "grad_accum_steps",
                "wsd_warmup_frac",
                "wsd_cooldown_frac",
                "wsd_min_lr_ratio",
                "wsd_decay_shape",
                "muon_momentum",
                "nesterov_muon",
                "cautious_weight_decay",
                "ns_steps",
                "use_polar_express",
                "use_bema",
                "bema_kappa",
                "bema_eta",
                "bema_lag_scale",
                "bema_rho",
                "bema_cpu_offload",
                "lp_ft_warmup_epochs",
                "lp_ft_backbone_lr_mult",
                "gradient_checkpointing",
                "zero_copy_session_store",
            }
        )
        base_cfg = dict(baseline_config) if baseline_config is not None else {}
        unknown_off = sorted(str(k) for k in base_cfg if k not in supported_off_keys)
        if unknown_off:
            raise InvalidArchitectureConstraintError(
                f"UNSUPPORTED_OFF_BASELINE_KEYS: unrecognized baseline_config key(s) {unknown_off}"
            )
        w_off = _require_strict_int(base_cfg.get("width_d", 128), "baseline.width_d", min_value=64)
        l_off = _require_strict_int(base_cfg.get("depth_l", 2), "baseline.depth_l", min_value=1)
        h_off, hd_off = _resolve_power_of_two_heads(
            w_off,
            preferred_head_dim=int(prior["preferred_head_dim"]),
            override_heads=base_cfg.get("num_heads"),
        )
        sp_off = _build_family_structural_params(
            family=fam,
            profile=prof,
            width_d=w_off,
            depth_l=l_off,
            num_heads=h_off,
            tight_vram=False,
        )
        tot_p, tr_p, act_p = _estimate_family_params(
            family=fam,
            width_d=w_off,
            depth_l=l_off,
            d_in=prof.d_in,
            struct_params=sp_off,
            backbone_frozen=backbone_frozen,
        )
        ckpt_off = _require_strict_bool(
            base_cfg.get("gradient_checkpointing", False), "baseline.gradient_checkpointing"
        )
        zc_off = _require_strict_bool(
            base_cfg.get("zero_copy_session_store", True), "baseline.zero_copy_session_store"
        )
        use_bema_off = _require_strict_bool(base_cfg.get("use_bema", False), "baseline.use_bema")
        bema_offload_off = _require_strict_bool(
            base_cfg.get("bema_cpu_offload", False), "baseline.bema_cpu_offload"
        )
        bema_kappa_off = _require_finite_fp64(
            base_cfg.get("bema_kappa", 0.5), "baseline.bema_kappa", min_open=0.0, max_closed=2.0
        )
        bema_eta_off = _require_finite_fp64(
            base_cfg.get("bema_eta", 0.5), "baseline.bema_eta", min_open=0.0, max_closed=2.0
        )
        bema_lag_off = _require_finite_fp64(
            base_cfg.get("bema_lag_scale", 1.0), "baseline.bema_lag_scale", min_open=0.0
        )
        bema_rho_off = _require_finite_fp64(
            base_cfg.get("bema_rho", 1.0), "baseline.bema_rho", min_open=0.0
        )
        vram_off, _ = _compute_analytical_vram_fp64(
            family=fam,
            stage=stg,
            profile=prof,
            hw=hw,
            width_d=w_off,
            depth_l=l_off,
            total_params=tot_p,
            trainable_params=tr_p,
            struct_params=sp_off,
            use_bema=use_bema_off,
            bema_cpu_offload=bema_offload_off,
            gradient_checkpointing=ckpt_off,
            zero_copy_session_store=zc_off,
            micro_batch_chunk_n=prof.n_active_max,
            mps_workers_per_gpu=1,
            backbone_frozen=backbone_frozen,
        )
        lr_off = _require_finite_fp64(
            base_cfg.get("base_lr_adamw", float(prior["base_lr_adamw"])),
            "baseline.base_lr_adamw",
            min_open=0.0,
        )
        wd_off = _require_finite_fp64(
            base_cfg.get("weight_decay", float(prior["base_wd"])),
            "baseline.weight_decay",
            min_closed=0.0,
        )
        mod_dual_off = _require_strict_bool(
            base_cfg.get("modular_duality", False), "baseline.modular_duality"
        )
        muon_mult_off = _require_finite_fp64(
            base_cfg.get("muon_lr_mult", float(prior["muon_lr_mult"])),
            "baseline.muon_lr_mult",
            min_open=0.0,
        )
        muon_scale_off = _require_finite_fp64(
            base_cfg.get("muon_lr_scale", MUON_INTERNAL_LR_SCALE),
            "baseline.muon_lr_scale",
            min_open=0.0,
        )
        comp_off = MODULAR_DUALITY_LR_COMP_D128 if mod_dual_off else 1.0
        muon_lr_off = lr_off * muon_mult_off * comp_off * muon_scale_off
        ortho_off = _require_strict_bool(
            base_cfg.get("ortho_loss_a_enabled", False), "baseline.ortho_loss_a_enabled"
        )
        core_k_off = _require_strict_int(
            base_cfg.get("adaptive_core_k", adaptive_core_k),
            "baseline.adaptive_core_k",
            min_value=1,
        )
        epochs_off = _require_strict_int(
            base_cfg.get("epochs_recommended", epochs_rec),
            "baseline.epochs_recommended",
            min_value=1,
        )
        accum_off = _require_strict_int(
            base_cfg.get("grad_accum_steps", base_grad_accum),
            "baseline.grad_accum_steps",
            min_value=1,
        )
        wsd_warm_off = _require_finite_fp64(
            base_cfg.get("wsd_warmup_frac", 0.0),
            "baseline.wsd_warmup_frac",
            min_closed=0.0,
            max_closed=0.5,
        )
        wsd_cool_off = _require_finite_fp64(
            base_cfg.get("wsd_cooldown_frac", 0.0),
            "baseline.wsd_cooldown_frac",
            min_closed=0.0,
            max_closed=0.5,
        )
        wsd_min_lr_off = _require_finite_fp64(
            base_cfg.get("wsd_min_lr_ratio", 0.05),
            "baseline.wsd_min_lr_ratio",
            min_closed=0.0,
            max_closed=1.0,
        )
        wsd_shape_off_raw = base_cfg.get("wsd_decay_shape", "1-sqrt")
        if type(wsd_shape_off_raw) is not str or not wsd_shape_off_raw.strip():
            raise InvalidArchitectureConstraintError("baseline.wsd_decay_shape must be non-empty")
        wsd_shape_off = wsd_shape_off_raw.strip()
        muon_mom_off = _require_finite_fp64(
            base_cfg.get("muon_momentum", 0.90),
            "baseline.muon_momentum",
            min_closed=0.0,
            max_open=1.0,
        )
        nesterov_off = _require_strict_bool(
            base_cfg.get("nesterov_muon", False), "baseline.nesterov_muon"
        )
        cautious_wd_off = _require_strict_bool(
            base_cfg.get("cautious_weight_decay", False), "baseline.cautious_weight_decay"
        )
        ns_steps_off = _require_strict_int(
            base_cfg.get("ns_steps", 5), "baseline.ns_steps", min_value=1, max_value=20
        )
        polar_off = _require_strict_bool(
            base_cfg.get("use_polar_express", True), "baseline.use_polar_express"
        )
        lp_ft_ep_off = _require_strict_int(
            base_cfg.get("lp_ft_warmup_epochs", 0), "baseline.lp_ft_warmup_epochs", min_value=0
        )
        lp_ft_mult_off = _require_finite_fp64(
            base_cfg.get("lp_ft_backbone_lr_mult", 1.0),
            "baseline.lp_ft_backbone_lr_mult",
            min_closed=0.0,
            max_closed=1.0,
        )
        groups_off = _build_optimizer_groups(
            family=fam,
            stage=stg,
            backbone_frozen=backbone_frozen,
            base_lr_adamw=lr_off,
            muon_hidden_lr=muon_lr_off,
            muon_wd=wd_off,
            adamw_hidden_lr=lr_off,
            adamw_readout_lr=lr_off,
            adamw_wd=wd_off,
            struct_params=sp_off,
            cautious_weight_decay=cautious_wd_off,
        )
        diag_off: dict[str, Any] = {
            "binding_constraints": ["AUTOSIZE_DISABLED_0ULP_PASSTHROUGH"],
            "mitigations_applied": [],
            "passthrough_baseline_keys": sorted(str(k) for k in base_cfg),
        }
        tied_loop_off = 1.0 / float(sp_off.get("loop_k", 1))
        # Lossless binary64 hex identity for EVERY emitted OFF knob (zero ULP hash collision!)
        plan_body_off = {
            "active_params": act_p,
            "adamw_hidden_lr": _fp64_hex(lr_off),
            "adamw_weight_decay": _fp64_hex(wd_off),
            "adaptive_core_k": core_k_off,
            "autosize_enabled": False,
            "backbone_frozen": backbone_frozen,
            "base_lr_adamw": _fp64_hex(lr_off),
            "bema_cpu_offload": bema_offload_off,
            "bema_eta": _fp64_hex(bema_eta_off),
            "bema_kappa": _fp64_hex(bema_kappa_off),
            "bema_lag_scale": _fp64_hex(bema_lag_off),
            "bema_rho": _fp64_hex(bema_rho_off),
            "cautious_weight_decay": cautious_wd_off,
            "dataset_profile_sha256": prof.profile_sha256,
            "depth_l": l_off,
            "epochs_recommended": epochs_off,
            "family": fam,
            "family_structural_params": sp_off,
            "grad_accum_steps": accum_off,
            "gradient_checkpointing": ckpt_off,
            "hardware_profile_id": hw.profile_id,
            "head_dim": hd_off,
            "lp_ft_backbone_lr_mult": _fp64_hex(lp_ft_mult_off),
            "lp_ft_warmup_epochs": lp_ft_ep_off,
            "market": prof.market,
            "modular_duality": mod_dual_off,
            "modular_duality_lr_compensation": _fp64_hex(comp_off),
            "muon_hidden_lr": _fp64_hex(muon_lr_off),
            "muon_lr_mult": _fp64_hex(muon_mult_off),
            "muon_lr_scale": _fp64_hex(muon_scale_off),
            "muon_momentum": _fp64_hex(muon_mom_off),
            "muon_weight_decay": _fp64_hex(wd_off),
            "nesterov_muon": nesterov_off,
            "ns_steps": ns_steps_off,
            "num_heads": h_off,
            "optimizer_groups": [g.to_json_dict() for g in groups_off],
            "ortho_loss_a_enabled": ortho_off,
            "schema_version": SCHEMA_VERSION,
            "stage": stg,
            "tied_loop_residual_scale": _fp64_hex(tied_loop_off),
            "total_params": tot_p,
            "trainable_params": tr_p,
            "use_bema": use_bema_off,
            "use_polar_express": polar_off,
            "vram_budget": vram_off.to_json_dict(),
            "width_d": w_off,
            "wsd_cooldown_frac": _fp64_hex(wsd_cool_off),
            "wsd_decay_shape": wsd_shape_off,
            "wsd_min_lr_ratio": _fp64_hex(wsd_min_lr_off),
            "wsd_warmup_frac": _fp64_hex(wsd_warm_off),
            "zero_copy_session_store": zc_off,
        }
        return AutoSizePlan(
            schema_version=SCHEMA_VERSION,
            autosize_enabled=False,
            family=fam,
            stage=stg,
            market=prof.market,
            hardware_profile_id=hw.profile_id,
            dataset_profile_sha256=prof.profile_sha256,
            precision_policy=STRICT_FP32_POLICY,
            allow_tf32=False,
            autocast_enabled=False,
            use_bf16_ns=False,
            depth_l=l_off,
            width_d=w_off,
            num_heads=h_off,
            head_dim=hd_off,
            total_params=tot_p,
            trainable_params=tr_p,
            active_params=act_p,
            backbone_frozen=backbone_frozen,
            family_structural_params=sp_off,
            mup_base_width=MUP_BASE_WIDTH,
            completep_base_depth=COMPLETEP_BASE_DEPTH,
            completep_alpha=COMPLETEP_DEPTH_ALPHA,
            residual_multiplier=1.0 / float(l_off),
            tied_loop_residual_scale=tied_loop_off,
            completep_branch_scale=(float(l_off) / float(COMPLETEP_BASE_DEPTH)) ** (-1.0),
            adaptive_core_k=core_k_off,
            ortho_loss_a_enabled=ortho_off,
            init_std_hidden=1.0 / math.sqrt(float(w_off)),
            init_std_readout_mse=1.0 / float(w_off),
            init_std_readout_rank=1.0 / math.sqrt(float(w_off)),
            m_b_fin=1.0,
            m_d_duration=1.0,
            s_sde_breadth_factor=1.0,
            s_sde_fin=1.0,
            base_lr_adamw=lr_off,
            muon_hidden_lr=muon_lr_off,
            muon_lr_scale=muon_scale_off,
            modular_duality_lr_compensation=comp_off,
            muon_weight_decay=wd_off,
            adamw_hidden_lr=lr_off,
            adamw_weight_decay=wd_off,
            muon_momentum=muon_mom_off,
            nesterov_muon=nesterov_off,
            cautious_weight_decay=cautious_wd_off,
            modular_duality=mod_dual_off,
            ns_steps=ns_steps_off,
            use_polar_express=polar_off,
            epochs_recommended=epochs_off,
            grad_accum_steps=accum_off,
            wsd_warmup_frac=wsd_warm_off,
            wsd_cooldown_frac=wsd_cool_off,
            wsd_decay_shape=wsd_shape_off,
            wsd_min_lr_ratio=wsd_min_lr_off,
            use_bema=use_bema_off,
            bema_kappa=bema_kappa_off,
            bema_eta=bema_eta_off,
            bema_lag_scale=bema_lag_off,
            bema_rho=bema_rho_off,
            bema_cpu_offload=bema_offload_off,
            lp_ft_warmup_epochs=lp_ft_ep_off,
            lp_ft_backbone_lr_mult=lp_ft_mult_off,
            optimizer_groups=groups_off,
            gradient_checkpointing=ckpt_off,
            zero_copy_session_store=zc_off,
            micro_batch_chunk_n=prof.n_active_max,
            cudagraph_static_bucket_n=prof.n_active_max,
            expected_cudagraph_recaptures=0,
            mps_workers_per_gpu=1,
            total_mps_workers=hw.num_gpus,
            recommended_interleaved_lanes=1,
            vram_budget=vram_off,
            diagnostics=diag_off,
            plan_sha256=_canonical_sha256(plan_body_off),
        )

    # 1. Select information-theoretic (D_ideal, L_ideal) under financial low-SNR prior
    w_ideal, l_ideal, dof_diag = _select_information_theoretic_capacity(
        family=fam,
        stage=stg,
        profile=prof,
        override_width=override_width,
        override_depth=override_depth,
        bayes_r2_prior=r2_prior,
    )
    # Validate override_heads immediately on ideal width so bad overrides fail closed right away!
    if override_heads is not None:
        _resolve_power_of_two_heads(
            w_ideal,
            preferred_head_dim=int(prior["preferred_head_dim"]),
            override_heads=override_heads,
        )

    # 2. Deterministic VRAM Feasibility & Mitigation Ladder (0 OOM guarantee!)
    # Build ordered step-down capacity pairs starting from (w_ideal, l_ideal)
    if override_width is not None:
        cap_candidates: list[tuple[int, int]] = [(w_ideal, l_ideal)]
    else:
        cap_candidates = [(w_ideal, l_ideal)]
        for cand_w in reversed(CANONICAL_WIDTH_LADDER):
            if cand_w < w_ideal:
                cand_l = min(l_ideal, int(prior["depth_min"]))
                cap_candidates.append((cand_w, cand_l))
        if cap_candidates[-1] != (64, 1):
            cap_candidates.append((64, 1))

    # Default panel staging policy harmonized with rtx_pro_6000_96gb_fp32_strict.json & #789
    default_zc = hw.is_unified_memory or (prof.n_active_max >= 1024) or (w_ideal >= 768)
    default_ckpt = (w_ideal >= 768) or (hw.is_unified_memory and w_ideal >= 256)

    found_feasible = False
    mitigations_applied: list[str] = []
    sel_w, sel_l, sel_h, sel_hd = w_ideal, l_ideal, 4, 32
    sel_struct: dict[str, Any] = {}
    sel_tot_p, sel_tr_p, sel_act_p = 0, 0, 0
    sel_ckpt, sel_zc, sel_bema_offload = default_ckpt, default_zc, False
    sel_chunk_n = prof.n_active_max
    sel_vram: VRAMBudgetBreakdown | None = None

    for cap_idx, (cand_w, cand_l) in enumerate(cap_candidates):
        tight_flag = (cap_idx > 0) or (
            hw.per_gpu_hard_vram_cap_gib <= 8.0 and prof.n_active_max >= 1024
        )
        heads_relaxed_tag: str | None = None
        if override_heads is not None:
            if cand_w % override_heads == 0 and 16 <= (cand_w // override_heads) <= 128:
                cand_h, cand_hd = _resolve_power_of_two_heads(
                    cand_w,
                    preferred_head_dim=int(prior["preferred_head_dim"]),
                    override_heads=override_heads,
                )
            else:
                cand_h, cand_hd = _resolve_power_of_two_heads(
                    cand_w,
                    preferred_head_dim=int(prior["preferred_head_dim"]),
                    override_heads=None,
                )
                heads_relaxed_tag = f"override_heads_relaxed:{override_heads}->{cand_h}"
        else:
            cand_h, cand_hd = _resolve_power_of_two_heads(
                cand_w,
                preferred_head_dim=int(prior["preferred_head_dim"]),
                override_heads=None,
            )
        cand_sp = _build_family_structural_params(
            family=fam,
            profile=prof,
            width_d=cand_w,
            depth_l=cand_l,
            num_heads=cand_h,
            tight_vram=tight_flag,
        )
        cand_tot, cand_tr, cand_act = _estimate_family_params(
            family=fam,
            width_d=cand_w,
            depth_l=cand_l,
            d_in=prof.d_in,
            struct_params=cand_sp,
            backbone_frozen=backbone_frozen,
        )

        # Ordered mitigation ladder for this (cand_w, cand_l):
        # Place intra-layer point-wise operator chunking BEFORE BEMA CPU offload (#837 P0-03)
        # so host Future.result() syncs stay disabled unless strictly required!
        chunk_options: list[int] = [prof.n_active_max]
        for ch_c in MICRO_BATCH_CHUNK_LADDER:
            if ch_c < prof.n_active_max:
                chunk_options.append(ch_c)

        ladder_steps: list[tuple[bool, bool, bool, int, str]] = [
            (default_zc, default_ckpt, False, prof.n_active_max, "baseline"),
            (True, default_ckpt, False, prof.n_active_max, "enable_zero_copy_session_store"),
            (True, True, False, prof.n_active_max, "enable_gradient_checkpointing"),
        ]
        for ch_c in chunk_options[1:]:
            ladder_steps.append((True, True, False, ch_c, f"enable_operator_chunk_n_{ch_c}"))
        if use_bema and (not hw.is_unified_memory) and (not backbone_frozen):
            ladder_steps.append((True, True, True, chunk_options[-1], "enable_bema_cpu_offload"))

        for zc_try, ckpt_try, off_try, chunk_try, step_tag in ladder_steps:
            vb, _ = _compute_analytical_vram_fp64(
                family=fam,
                stage=stg,
                profile=prof,
                hw=hw,
                width_d=cand_w,
                depth_l=cand_l,
                total_params=cand_tot,
                trainable_params=cand_tr,
                struct_params=cand_sp,
                use_bema=use_bema,
                bema_cpu_offload=off_try,
                gradient_checkpointing=ckpt_try,
                zero_copy_session_store=zc_try,
                micro_batch_chunk_n=chunk_try,
                mps_workers_per_gpu=1,
                backbone_frozen=backbone_frozen,
            )
            if vb.within_90pct_safety_cap:
                found_feasible = True
                sel_w, sel_l, sel_h, sel_hd = cand_w, cand_l, cand_h, cand_hd
                sel_struct = cand_sp
                sel_tot_p, sel_tr_p, sel_act_p = cand_tot, cand_tr, cand_act
                sel_ckpt, sel_zc, sel_bema_offload = ckpt_try, zc_try, off_try
                sel_chunk_n = chunk_try
                sel_vram = vb
                if cap_idx > 0:
                    mitigations_applied.append(
                        f"capacity_step_down:({w_ideal},{l_ideal})->({cand_w},{cand_l})"
                    )
                if heads_relaxed_tag is not None:
                    mitigations_applied.append(heads_relaxed_tag)
                if step_tag != "baseline":
                    mitigations_applied.append(step_tag)
                break
        if found_feasible:
            break

    if (not found_feasible) or (sel_vram is None):
        raise VRAMBudgetInfeasibleError(
            f"VRAM_BUDGET_INFEASIBLE: family={fam}, stage={stg}, hardware={hw.profile_id} "
            f"(hard_vram_cap={hw.hard_vram_cap_gib:.3f} GiB, 90% ceiling="
            f"{0.90 * hw.per_gpu_hard_vram_cap_gib:.3f} GiB/GPU) cannot fit even minimum "
            f"viable config (D=64, L=1, N_max={prof.n_active_max}) in strict IEEE-754 FP32!"
        )

    # T6C-A-P0-02: Recompute capacity certification on the FINAL selected (sel_w, sel_l, sel_act_p)
    # after overrides & VRAM mitigation — overrides NEVER bypass capacity certification!
    target_act_p = int(dof_diag.get("target_active_params", 0))
    final_capacity_ok = (target_act_p > 0) and (sel_act_p <= target_act_p)
    dof_diag["capacity_feasible"] = final_capacity_ok
    dof_diag["auto_promotion_allowed"] = final_capacity_ok
    dof_diag["selected_active_params"] = sel_act_p

    # 3. Auto-select CUDA MPS worker count (1..8 per GPU) respecting <= 0.90 * hard_vram_cap
    if hw.supports_cuda_mps:
        max_w_allowed = min(8, hw.max_mps_workers_per_gpu)
        # Prefer 5 parallel workers (one per F1..F5) unless user requested an exact count
        search_top = req_mps if req_mps is not None else max_w_allowed
        search_top = min(search_top, max_w_allowed)
        # Prefer 5 when >= 5 fit and no explicit override, otherwise highest <= search_top
        best_mps = 1
        best_vram = sel_vram
        for w_try in range(search_top, 0, -1):
            vb_try, _ = _compute_analytical_vram_fp64(
                family=fam,
                stage=stg,
                profile=prof,
                hw=hw,
                width_d=sel_w,
                depth_l=sel_l,
                total_params=sel_tot_p,
                trainable_params=sel_tr_p,
                struct_params=sel_struct,
                use_bema=use_bema,
                bema_cpu_offload=sel_bema_offload,
                gradient_checkpointing=sel_ckpt,
                zero_copy_session_store=sel_zc,
                micro_batch_chunk_n=sel_chunk_n,
                mps_workers_per_gpu=w_try,
                backbone_frozen=backbone_frozen,
            )
            if vb_try.within_90pct_safety_cap:
                best_mps = w_try
                best_vram = vb_try
                break
        if req_mps is None and best_mps >= 5:
            # Check if 5-family wave (canonical 5 standalone workers) fits cleanly
            vb_5, _ = _compute_analytical_vram_fp64(
                family=fam,
                stage=stg,
                profile=prof,
                hw=hw,
                width_d=sel_w,
                depth_l=sel_l,
                total_params=sel_tot_p,
                trainable_params=sel_tr_p,
                struct_params=sel_struct,
                use_bema=use_bema,
                bema_cpu_offload=sel_bema_offload,
                gradient_checkpointing=sel_ckpt,
                zero_copy_session_store=sel_zc,
                micro_batch_chunk_n=sel_chunk_n,
                mps_workers_per_gpu=5,
                backbone_frozen=backbone_frozen,
            )
            if vb_5.within_90pct_safety_cap:
                # Use 5 workers for canonical 5-family standalone wave (up to 8 if N<=256)
                if prof.n_active_max > 256:
                    best_mps = 5
                    best_vram = vb_5
        if req_mps is not None and best_mps < req_mps:
            mitigations_applied.append(f"mps_workers_clamped:{req_mps}->{best_mps}")
        mps_per_gpu = best_mps
        sel_vram = best_vram
        total_mps = mps_per_gpu * hw.num_gpus
        interleaved_lanes = total_mps
    else:
        mps_per_gpu = 1
        total_mps = hw.num_gpus
        # Single-process step-interleaved multi-stream CUDAGraph lanes on RTX 5050 WDDM2 (#789)
        # Exact UNROUNDED byte admission 10 * packed_bytes <= 9 * hard_cap_bytes (T6B-A-P0-05!)
        lane_est = 1
        lane_packed_vram = sel_vram
        for l_try in range(hw.max_interleaved_lanes, 0, -1):
            vb_lane, _ = _compute_analytical_vram_fp64(
                family=fam,
                stage=stg,
                profile=prof,
                hw=hw,
                width_d=sel_w,
                depth_l=sel_l,
                total_params=sel_tot_p,
                trainable_params=sel_tr_p,
                struct_params=sel_struct,
                use_bema=use_bema,
                bema_cpu_offload=sel_bema_offload,
                gradient_checkpointing=sel_ckpt,
                zero_copy_session_store=sel_zc,
                micro_batch_chunk_n=sel_chunk_n,
                mps_workers_per_gpu=1,
                backbone_frozen=backbone_frozen,
                interleaved_lanes=l_try,
            )
            if vb_lane.within_90pct_safety_cap:
                lane_est = l_try
                lane_packed_vram = vb_lane
                break
        interleaved_lanes = lane_est
        sel_vram = lane_packed_vram

    # Intra-layer point-wise operator chunk count (full-session N_max cross-section preserved!)
    operator_chunks_per_layer = max(
        1, int(math.ceil(float(prof.n_active_max) / float(sel_chunk_n)))
    )
    eff_grad_accum = base_grad_accum

    # 4. Exact Financial Complete(d)P Scaling Law (#782 + #810/#811 + v15_hpo_and_scaling_verifier)
    m_n = float(sel_w) / float(MUP_BASE_WIDTH)
    m_l = float(sel_l) / float(COMPLETEP_BASE_DEPTH)
    residual_mult = 1.0 / float(sel_l)  # Strict CompleteP alpha=1.0: 1/L_blocks (NEVER 1/sqrt(L)!)
    tied_loop_scale = 1.0 / float(sel_struct.get("loop_k", 1))  # Strict 1/K for tied loops (#810)
    completep_branch_scale = m_l ** (-COMPLETEP_DEPTH_ALPHA)
    init_std_hidden = 1.0 / math.sqrt(float(sel_w))
    init_std_readout_mse = 1.0 / float(sel_w)
    init_std_readout_rank = 1.0 / math.sqrt(float(sel_w))

    # Financial SDE batch & duration ratio (anti-divergence vs naive sqrt(N/64)=15.3x!)
    rho_ref = float(MARKET_DEFAULT_MEAN_CORR[prof.market])
    n_eff_ref = 64.0 / (1.0 + 63.0 * rho_ref)
    t_eff_ref = 1008.0 / _newey_west_inflation_fp64(MARKET_DEFAULT_AUTOCORRS[prof.market])
    e_ref = 8.0
    raw_breadth_ratio = prof.cs_eff_breadth / n_eff_ref
    s_sde_breadth_factor = min(
        FINANCIAL_BREADTH_LR_MAX_CAP, math.sqrt(max(1e-9, raw_breadth_ratio))
    )
    eff_breadth_ratio = s_sde_breadth_factor * s_sde_breadth_factor
    m_b_fin = (float(eff_grad_accum) / 8.0) * eff_breadth_ratio
    m_d_dur = (prof.t_eff * float(epochs_rec)) / (t_eff_ref * e_ref)
    s_sde_raw = math.sqrt(max(1e-9, m_b_fin / max(1e-9, m_d_dur)))
    s_sde_fin = max(0.35, min(2.0, s_sde_raw))
    naive_iid_sde = math.sqrt(prof.n_active_p50 / 64.0)

    base_lr_0 = float(prior["base_lr_adamw"])
    base_wd_0 = float(prior["base_wd"])
    muon_mult = MUON_EXACT_LR_MULT  # Single-owner exact 5.0x Muon LR contract (#859/#866 INV-157)

    # Complete(d)P alpha=1.0 => depth_lr_mult = m_L^(alpha-1) = 1.0, depth_wd_mult = 1.0
    # Single-owner exact 5x Muon LR & matched fractional decay (#859 AS6-08 / #866):
    #   eta_A = (base_lr_0 / m_W) * s_sde,  eta_muon = 5.0 * eta_A,  muon_lr_scale = 1.0
    #   wd_A = min(0.10, base_wd_0 * m_W * s_sde), wd_muon = wd_A / 5.0 (matched decay!)
    base_lr_scaled = base_lr_0 * s_sde_fin
    adamw_hidden_lr = (base_lr_0 / m_n) * s_sde_fin
    adamw_readout_lr = (base_lr_0 / m_n) * s_sde_fin
    muon_hidden_lr = muon_mult * adamw_hidden_lr
    adamw_wd = min(V15_ADAMW_WD_MAX_CAP, base_wd_0 * m_n * s_sde_fin)
    muon_wd = min(V15_MUON_WD_MAX_CAP, adamw_wd / muon_mult)

    opt_groups = _build_optimizer_groups(
        family=fam,
        stage=stg,
        backbone_frozen=backbone_frozen,
        base_lr_adamw=base_lr_scaled,
        muon_hidden_lr=muon_hidden_lr,
        muon_wd=muon_wd,
        adamw_hidden_lr=adamw_hidden_lr,
        adamw_readout_lr=adamw_readout_lr,
        adamw_wd=adamw_wd,
        struct_params=sel_struct,
    )

    # LP-FT warmup on SFT stage (#782/#794) + single schedule owner (#824 B08 / #837 P1-06):
    # wsd_warmup_frac=0.0 whenever lp_ft_epochs > 0 (avoids ScheduleFreeMuonOptimizer W:975 clash)
    lp_ft_epochs = 1 if stg == "sft_supervised" else 0
    lp_ft_mult = 0.10 if stg == "sft_supervised" else 1.0
    wsd_warmup_frac = 0.0 if lp_ft_epochs > 0 else (0.08 if stg == "pretrain_ssl" else 0.0)
    wsd_cooldown_frac = 0.25 if use_bema else 0.0

    # Full-session static CUDAGraph bucket (0-ULP cross-sectional equivariance, 0 recaptures!)
    static_bucket_n = prof.n_active_max

    binding_constraints: list[str] = []
    if not bool(dof_diag.get("capacity_feasible", True)):
        cap_tag = (
            "CAPACITY_BUDGET_EXCEEDED_OVERRIDE"
            if (override_width is not None or override_depth is not None)
            else "CAPACITY_BUDGET_EXCEEDED_MIN_CANDIDATE"
        )
        binding_constraints.append(
            f"{cap_tag}: active_params={sel_act_p} > "
            f"target={dof_diag.get('target_active_params', 0)} (auto_promotion_allowed=False)"
        )
    if sel_w < w_ideal or sel_l < l_ideal:
        binding_constraints.append(
            f"VRAM_CAP_BOUND: stepped down ({w_ideal},{l_ideal}) -> ({sel_w},{sel_l}) for "
            f"{hw.profile_id} 90% cap ({sel_vram.target_per_gpu_ceiling_gib:.2f} GiB/GPU)"
        )
    else:
        binding_constraints.append(
            f"INFO_THEORETIC_DOF_BOUND: selected ({sel_w},{sel_l}) from n_eff="
            f"{prof.n_eff_total:.1f}, feature_rank={prof.feature_rank_proxy:.1f}, "
            f"bayes_r2_prior={r2_prior:.4f}"
        )
    if sel_chunk_n < prof.n_active_max:
        binding_constraints.append(
            f"OPERATOR_CHUNK_BOUND: intra-layer point-wise chunk_n={sel_chunk_n} "
            f"({operator_chunks_per_layer} chunks/layer for FFN/MoE/ODE/TabM) with full-session "
            f"cudagraph_static_bucket_n={static_bucket_n} (0-ULP cross-sectional equivariance)"
        )
    if s_sde_fin != s_sde_raw:
        binding_constraints.append(
            f"FINANCIAL_SDE_CLIP: raw={s_sde_raw:.4f} clamped to {s_sde_fin:.4f} in [0.35, 2.0]"
        )
    if fam == "F2":
        binding_constraints.append(
            f"F2_LI_RMT_54MIB_BOUND: k_rmt={sel_struct['k_rmt']} "
            f"({sel_struct['li_rmt_est_vram_mib']:.2f} MiB <= 54.0 MiB)"
        )

    diagnostics: dict[str, Any] = {
        "binding_constraints": binding_constraints,
        "dataset_summary": {
            "cs_eff_breadth": round(prof.cs_eff_breadth, 6),
            "cs_participation_ratio": round(prof.cs_participation_ratio, 6),
            "d_in": prof.d_in,
            "ds1_fraction": round(prof.ds1_fraction, 6),
            "feature_rank_proxy": round(prof.feature_rank_proxy, 6),
            "market": prof.market,
            "n_active_max": prof.n_active_max,
            "n_active_p50": round(prof.n_active_p50, 3),
            "n_eff_total": round(prof.n_eff_total, 3),
            "t_eff": round(prof.t_eff, 3),
            "t_train": prof.t_train,
        },
        "dof_capacity_derivation": dof_diag,
        "financial_completep_derivation": {
            "adaptive_core_k": adaptive_core_k,
            "adamw_wd_capped": (base_wd_0 * m_n * s_sde_fin) > V15_ADAMW_WD_MAX_CAP,
            "breadth_lr_cap": FINANCIAL_BREADTH_LR_MAX_CAP,
            "explicit_muon_base_ratio": muon_mult,
            "m_L": round(m_l, 6),
            "m_N": round(m_n, 6),
            "m_b_fin": round(m_b_fin, 6),
            "m_d_duration": round(m_d_dur, 6),
            "modular_duality_lr_compensation": 1.0,
            "muon_lr_scale": MUON_INTERNAL_LR_SCALE,
            "muon_wd_capped": (adamw_wd / muon_mult) > V15_MUON_WD_MAX_CAP,
            "n_eff_ref_64": round(n_eff_ref, 6),
            "naive_iid_sde_ratio_avoided": round(naive_iid_sde, 6),
            "ortho_loss_a_enabled": True,
            "residual_multiplier_1_over_L": round(residual_mult, 6),
            "s_sde_breadth_factor": round(s_sde_breadth_factor, 6),
            "s_sde_fin": round(s_sde_fin, 6),
            "s_sde_raw": round(s_sde_raw, 6),
            "tied_loop_residual_scale_1_over_K": round(tied_loop_scale, 6),
        },
        "hardware_summary": hw.to_json_dict(),
        "mitigations_applied": mitigations_applied,
        "optimizer_policy": {
            "adamw_decay_groups": [
                g.group_name for g in opt_groups if g.optimizer == "adamw" and g.weight_decay > 0.0
            ],
            "adamw_exemption_groups": [g.group_name for g in opt_groups if g.optimizer == "adamw"],
            "adamw_no_decay_groups": [
                g.group_name for g in opt_groups if g.optimizer == "adamw" and g.weight_decay == 0.0
            ],
            "bema_cpu_offload_allowed_on_hw": not hw.is_unified_memory,
            "exemption_token_collision_verified": True,
            "inv_156_role_registry_enabled": True,
            "inv_157_exact_5x_muon_ratio": MUON_EXACT_LR_MULT,
            "muon_groups": [g.group_name for g in opt_groups if g.optimizer == "sf_muon"],
            "muon_lr_scale": MUON_INTERNAL_LR_SCALE,
            "ssl_to_sft_optimizer_reset_required": stg == "sft_supervised",
        },
        "vram_certification": {
            "fp32_optimizer_bytes_per_trainable_param": (
                28
                if (use_bema and (not sel_bema_offload) and (not backbone_frozen))
                else (20 if not backbone_frozen else 16)
            ),
            "full_session_cross_sectional_bucket_n": static_bucket_n,
            "operator_chunks_per_layer": operator_chunks_per_layer,
            "safety_cap_fraction": VRAM_SAFETY_FRACTION,
            "static_cudagraph_zero_recapture_guaranteed": True,
        },
    }

    plan_hash_payload = {
        "active_params": sel_act_p,
        "adamw_hidden_lr": round(adamw_hidden_lr, 14),
        "adamw_weight_decay": round(adamw_wd, 14),
        "adaptive_core_k": adaptive_core_k,
        "autosize_enabled": True,
        "backbone_frozen": backbone_frozen,
        "base_lr_adamw": round(base_lr_scaled, 14),
        "bayes_r2_prior": _fp64_hex(r2_prior),
        "bema_cpu_offload": sel_bema_offload,
        "capacity_feasible": bool(dof_diag.get("capacity_feasible", True)),
        "cudagraph_static_bucket_n": static_bucket_n,
        "dataset_profile_sha256": prof.profile_sha256,
        "depth_l": sel_l,
        "epochs_recommended": epochs_rec,
        "family": fam,
        "family_structural_params": sel_struct,
        "grad_accum_steps": eff_grad_accum,
        "gradient_checkpointing": sel_ckpt,
        "hardware_profile_id": hw.profile_id,
        "head_dim": sel_hd,
        "micro_batch_chunk_n": sel_chunk_n,
        "mps_workers_per_gpu": mps_per_gpu,
        "muon_hidden_lr": round(muon_hidden_lr, 14),
        "muon_lr_scale": MUON_INTERNAL_LR_SCALE,
        "muon_weight_decay": round(muon_wd, 14),
        "num_heads": sel_h,
        "optimizer_groups": [g.to_json_dict() for g in opt_groups],
        "precision_policy": STRICT_FP32_POLICY,
        "residual_multiplier": round(residual_mult, 12),
        "s_sde_breadth_factor": round(s_sde_breadth_factor, 12),
        "s_sde_fin": round(s_sde_fin, 12),
        "schema_version": SCHEMA_VERSION,
        "stage": stg,
        "tied_loop_residual_scale": round(tied_loop_scale, 12),
        "total_mps_workers": total_mps,
        "total_params": sel_tot_p,
        "trainable_params": sel_tr_p,
        "use_bema": use_bema,
        "vram_budget": sel_vram.to_json_dict(),
        "width_d": sel_w,
        "wsd_cooldown_frac": round(wsd_cooldown_frac, 12),
        "wsd_warmup_frac": round(wsd_warmup_frac, 12),
        "zero_copy_session_store": sel_zc,
    }
    plan_sha = _canonical_sha256(plan_hash_payload)

    return AutoSizePlan(
        schema_version=SCHEMA_VERSION,
        autosize_enabled=True,
        family=fam,
        stage=stg,
        market=prof.market,
        hardware_profile_id=hw.profile_id,
        dataset_profile_sha256=prof.profile_sha256,
        precision_policy=STRICT_FP32_POLICY,
        allow_tf32=False,
        autocast_enabled=False,
        use_bf16_ns=False,
        depth_l=sel_l,
        width_d=sel_w,
        num_heads=sel_h,
        head_dim=sel_hd,
        total_params=sel_tot_p,
        trainable_params=sel_tr_p,
        active_params=sel_act_p,
        backbone_frozen=backbone_frozen,
        family_structural_params=sel_struct,
        mup_base_width=MUP_BASE_WIDTH,
        completep_base_depth=COMPLETEP_BASE_DEPTH,
        completep_alpha=COMPLETEP_DEPTH_ALPHA,
        residual_multiplier=residual_mult,
        tied_loop_residual_scale=tied_loop_scale,
        completep_branch_scale=completep_branch_scale,
        adaptive_core_k=adaptive_core_k,
        ortho_loss_a_enabled=True,
        init_std_hidden=init_std_hidden,
        init_std_readout_mse=init_std_readout_mse,
        init_std_readout_rank=init_std_readout_rank,
        m_b_fin=m_b_fin,
        m_d_duration=m_d_dur,
        s_sde_breadth_factor=s_sde_breadth_factor,
        s_sde_fin=s_sde_fin,
        base_lr_adamw=base_lr_scaled,
        muon_hidden_lr=muon_hidden_lr,
        muon_lr_scale=MUON_INTERNAL_LR_SCALE,
        modular_duality_lr_compensation=1.0,
        muon_weight_decay=muon_wd,
        adamw_hidden_lr=adamw_hidden_lr,
        adamw_weight_decay=adamw_wd,
        muon_momentum=0.90,
        nesterov_muon=True,
        cautious_weight_decay=True,
        modular_duality=True,
        ns_steps=5,
        use_polar_express=True,
        epochs_recommended=epochs_rec,
        grad_accum_steps=eff_grad_accum,
        wsd_warmup_frac=wsd_warmup_frac,
        wsd_cooldown_frac=wsd_cooldown_frac,
        wsd_decay_shape="1-sqrt",
        wsd_min_lr_ratio=0.05,
        use_bema=use_bema,
        bema_kappa=0.5,
        bema_eta=0.5,
        bema_lag_scale=1.0,
        bema_rho=1.0,
        bema_cpu_offload=sel_bema_offload,
        lp_ft_warmup_epochs=lp_ft_epochs,
        lp_ft_backbone_lr_mult=lp_ft_mult,
        optimizer_groups=opt_groups,
        gradient_checkpointing=sel_ckpt,
        zero_copy_session_store=sel_zc,
        micro_batch_chunk_n=sel_chunk_n,
        cudagraph_static_bucket_n=static_bucket_n,
        expected_cudagraph_recaptures=0,
        mps_workers_per_gpu=mps_per_gpu,
        total_mps_workers=total_mps,
        recommended_interleaved_lanes=interleaved_lanes,
        vram_budget=sel_vram,
        diagnostics=diagnostics,
        plan_sha256=plan_sha,
    )


def plan_heterogeneous_gpu_waves(
    plans: Sequence[AutoSizePlan],
    hardware_profile: str | HardwareProfile,
) -> dict[str, Any]:
    """Pack independent standalone family plans across physical GPUs in <= 90% VRAM waves (#859).

    Every packed worker remains a 100% standalone family instance (#419). Uses exact rational
    Fraction arithmetic against 0.90 * per_gpu_hard_vram_cap_gib (never over-admits 1x G4 when
    heterogeneous family sum exceeds 77,414.4 MiB!).
    """
    hw = get_hardware_profile(hardware_profile)
    if not plans:
        raise InvalidArchitectureConstraintError("plans must be non-empty")
    seen_fams: set[str] = set()
    items: list[tuple[str, Fraction, float]] = []
    exact_ceiling = Fraction(str(hw.per_gpu_hard_vram_cap_gib)) * Fraction(9, 10)
    ceiling_mib = float(exact_ceiling) * 1024.0

    for pl in plans:
        if not isinstance(pl, AutoSizePlan):
            raise InvalidArchitectureConstraintError(
                f"Expected AutoSizePlan, got {type(pl).__name__}"
            )
        if pl.hardware_profile_id != hw.profile_id:
            raise InvalidArchitectureConstraintError(
                f"Plan family={pl.family} targets {pl.hardware_profile_id!r} != {hw.profile_id!r}"
            )
        if pl.family in seen_fams:
            raise InvalidArchitectureConstraintError(
                f"Duplicate family {pl.family!r} in heterogeneous wave packing"
            )
        seen_fams.add(pl.family)
        w_gib = Fraction(str(pl.vram_budget.single_worker_peak_vram_gib))
        if w_gib > exact_ceiling:
            raise VRAMBudgetInfeasibleError(
                f"Single worker family={pl.family} ({float(w_gib):.4f} GiB) exceeds 90% per-GPU "
                f"ceiling ({float(exact_ceiling):.4f} GiB) on {hw.profile_id}"
            )
        items.append((pl.family, w_gib, float(w_gib) * 1024.0))

    # First-Fit Decreasing across physical GPUs in waves (deterministic tie-break by family ID)
    ordered = sorted(items, key=lambda x: (-x[1], x[0]))
    total_sum_frac = sum((it[1] for it in ordered), Fraction(0, 1))
    fits_single_gpu = total_sum_frac <= exact_ceiling

    remaining = list(ordered)
    waves: list[dict[str, Any]] = []
    while remaining:
        gpu_bins: list[list[tuple[str, Fraction, float]]] = [[] for _ in range(hw.num_gpus)]
        gpu_loads: list[Fraction] = [Fraction(0, 1) for _ in range(hw.num_gpus)]
        next_remaining: list[tuple[str, Fraction, float]] = []
        for fam_id, w_gib, w_mib in remaining:
            placed = False
            # Choose GPU with minimum current load that fits (load-balanced FFD)
            best_g = -1
            best_load: Fraction | None = None
            for g_idx in range(hw.num_gpus):
                if gpu_loads[g_idx] + w_gib <= exact_ceiling:
                    if best_load is None or gpu_loads[g_idx] < best_load:
                        best_load = gpu_loads[g_idx]
                        best_g = g_idx
            if best_g >= 0:
                gpu_bins[best_g].append((fam_id, w_gib, w_mib))
                gpu_loads[best_g] += w_gib
                placed = True
            if not placed:
                next_remaining.append((fam_id, w_gib, w_mib))
        wave_gpus = [
            {
                "families": [x[0] for x in gpu_bins[g_idx]],
                "gpu_index": g_idx,
                "used_gib": round(float(gpu_loads[g_idx]), 4),
                "used_mib": round(float(gpu_loads[g_idx]) * 1024.0, 2),
                "within_90pct_cap": gpu_loads[g_idx] <= exact_ceiling,
            }
            for g_idx in range(hw.num_gpus)
            if gpu_bins[g_idx]
        ]
        waves.append({"gpus": wave_gpus, "wave_index": len(waves) + 1})
        remaining = next_remaining

    result: dict[str, Any] = {
        "all_waves_within_90pct_cap": all(
            all(g["within_90pct_cap"] for g in w["gpus"]) for w in waves
        ),
        "fits_single_gpu": fits_single_gpu,
        "hardware_profile_id": hw.profile_id,
        "num_gpus": hw.num_gpus,
        "num_waves": len(waves),
        "per_gpu_ceiling_gib": round(float(exact_ceiling), 4),
        "per_gpu_ceiling_mib": round(ceiling_mib, 2),
        "total_single_worker_sum_gib": round(float(total_sum_frac), 4),
        "total_single_worker_sum_mib": round(float(total_sum_frac) * 1024.0, 2),
        "waves": waves,
    }
    result["schedule_sha256"] = _canonical_sha256(result)
    return result
