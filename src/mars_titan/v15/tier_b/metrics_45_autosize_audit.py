"""V15 Tier B Part 7: 45 Metrics, Effective-Info AutoSizer, Cutoff Audit & 5-Stage Curriculum.

Clean-room production implementation of four tightly audited V15 quantitative evaluation,
capacity-sizing, temporal-integrity, and training-curriculum engines strictly scoped to
MARS-TITAN's **five canonical families ONLY** (``F1``, ``F2``, ``F3``, ``F4``, ``F5``):

1. ``V15Canonical45MetricsEngine``:
   Recovers and evaluates the EXACT 45 existing MARS-TITAN institutional metrics from
   ``scripts/run_master_38metrics_9robustness_v13_fp32.py:89-140`` and
   ``src/mars_titan/evaluation/master_38metrics_robustness_audit_v12.py`` across all 5 groups
   (Group A: 6 Point Error; Group B: 11 Classification & Calibration; Group C: 4 Cross-Sectional
   Alpha; Group D: 14 Economics & Risk; Group E: 10 Uncertainty & Tail Backtesting).
   Every metric returns a typed ``MetricEvaluationRecord`` with explicit ``na_reason`` whenever
   mathematically non-computable (NEVER silent ``NaN`` or fabricated ``0.0``), uses dyadic
   ``frexp``/``ldexp`` FP64 scaling to remain exact across ``2**-500`` through ``1e308``,
   supports dated exchange costs (incl. CN stamp duty ``10 -> 5 bps`` on ``2023-08-28``), and
   provides full per-period, per-market (``US_EQ``, ``CN_A``, ``CRYPTO_24X7``), and per-FM-8
   instrument disaggregation with hidden-deterioration alerting.

2. ``V15EffectiveInfoAutoSizer``:
   Computes mathematically defensible Effective Independent Information ``N_eff`` accounting
   for (a) exact cross-dataset overlap deduplication between Dataset 1 (``1926->HOY``) and
   Dataset 2 (``2000->HOY``), (b) Newey-West/Bartlett autocorrelation & horizon overlap
   ``1 / L_h`` across all 12 horizons (``H_1M..H_1Y``), (c) cross-sectional participation ratio
   ``(sum lambda_i)^2 / sum(lambda_i^2)``, and (d) tri-state modality availability weighting
   (``FRESH=+1`` vs ``STALE_PIT=0`` vs ``ERA_ABSENT=-1``). Automatically sizes each of the
   5 canonical families (``F1``–``F5`` ONLY) against locally verified host hardware vs
   explicitly tagged parameterized Blackwell/Hopper target profiles.

3. ``V15KnowledgeCutoffAndOverlapAuditor``:
   - ``KnowledgeCutoffRegistry`` & ``audit_retrospective_cutoff(...)``: fail-closed registry of
     pretrained encoders, foundation rivals, persisted scalers, and external priors verified in
     ``src/mars_titan/``, refusing silent retrospective evaluation whenever
     ``training_cutoff_ts_ns > sim_start_ts_ns``.
   - ``audit_two_dataset_overlap_and_splits(...)``: enforces canonical ``asset_uid`` identity
     on every shared observation between Dataset 1 and Dataset 2, forbids statistical double
     counting, and fails closed if any shared observation crosses train vs val/cal/eval/Mode-B.

4. ``V15FiveStageCurriculumOrchestrator`` (+ SFT/RL Ablation & Interaction Harness):
   Implements the Astra-Max-corrected 5-stage curriculum strictly over ``F1``–``F5`` ONLY:
   - Stage 1: Prefix-causal ``MarketPhysicsJEPA`` per chronological origin (rejecting
     post-origin scalers such as 2017 legacy QuantMind scalers and post-origin ``D_val`` picks).
   - Stage 2: ``2A`` Purged OOF GBDT per FM-8 -> ``2B`` Distributional ``F1``–``F5`` residual
     with exact ``n_horizons=12``, ``n_quantiles=19``, ruin atom, ``ERA_ABSENT=-1``, and
     immutable ``(forecast_sha256, model_hash, origin, maturity)`` shards.
   - Stage 3: Frozen Stage-2 forecast producer -> fit causal DFL/OW/Kelly strictly on
     ``D_tr_dec1``, freeze Stage 3, then emit forward decision tape onto ``D_tr_dec2``.
   - Stage 4: Optional scoped ``F5`` execution overlay ONLY on ``D_tr_dec2`` (``F1``–``F4`` &
     ``F5`` forecast trunk frozen, ``real_edition_only`` policy, 5-pop C++20 league strictly
     stress-eval with opponent market-time cutoffs, dated venue costs, gated against both
     standalone Purged GBDT and Frozen-Belief Stage-3 DFL).
   - Stage 5: Disjoint ``D_cal`` (``>= 5`` complete sessions after prior last exit, horizon &
     FM-8 partitioned, exact calendar block-power check publishing explicit
     ``UNCERTIFIED_ABSTAIN`` whenever block power/coverage fails e.g. ``H_1Y``) -> 1-shot
     ``D_ev`` -> sealed Mode B (``2024->HOY``).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal
from zoneinfo import ZoneInfo

import numpy as np
from scipy import stats

from mars_titan.evaluation.granular_evaluator import (
    MARKET_COST_PROFILES,
    QUANTILE_LEVEL_ATOL,
    QUANTILE_LEVELS_9,
    VAR_COV_MODES,
    _compute_portfolio_var05_backtest,
    _normalize_adv_usd,
    _normalize_vol_causal,
    christoffersen_conditional_coverage_test,
    christoffersen_independence_test,
    compute_quantile_quadrature_weights,
    kupiec_pof_test,
    validate_bool_mask,
    validate_probabilities,
    validate_quantile_levels,
    wealth_curve_stats,
)
from mars_titan.ops.blackwell_fp32_profile import (
    DEFAULT_MAX_UNIFIED_SYSTEM_GIB,
    DEFAULT_MIN_OS_HEADROOM_GIB,
    DEFAULT_UNIFIED_SAFETY_MARGIN_GIB,
    HARDWARE_SPECS,
    HardwareSpec,
    compute_safe_unified_cuda_memory_fraction,
    detect_unified_memory_gpu_profile,
    read_linux_proc_meminfo_bytes,
)
from mars_titan.training.campaign_data_policy import FORBIDDEN as CAMPAIGN_FORBIDDEN_RE
from mars_titan.training.campaign_data_policy import REAL_EDITION_ONLY, REAL_SOURCES
from mars_titan.v15.contracts.horizon_labels import (
    CANONICAL_12_HORIZON_CODES,
    CANONICAL_19Q_TAUS,
    HORIZON_12_CODE_TO_ID,
    HORIZON_DEFINITIONS,
    NS_PER_DAY,
)
from mars_titan.v15.contracts.types import (
    EARLIEST_VALID_TS_NS,
    ERA_ABSENT,
    INT64_MAX,
    INT64_MIN,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    HorizonId,
    InstrumentType,
    MarketId,
    SealViolationError,
)
from mars_titan.v15.families.adapter_registry import FAMILY_REGISTRY
from mars_titan.v15.rl_worlds.exchange_laws import CNAshareExchangeLaw
from mars_titan.v15.tier_b.intra_family_deep_coupling import (
    CANONICAL_FIVE_FAMILIES,
    FM8_INSTRUMENT_STRIDE,
    LEGAL_FM8_MARKET_INSTRUMENT_PAIRS,
    LEGAL_FM8_PARTITION_IDS,
)
from mars_titan.v15.tier_b.regime_killswitch_ttt import min_zero_loss_certifiable_blocks

__all__ = [
    "BEMA_OFFLOAD_PINNED_RING_GIB",
    "CANONICAL_45_METRIC_NAMES",
    "CANONICAL_45_METRIC_SPECS",
    "CANONICAL_FIVE_FAMILIES",
    "CANONICAL_HISTORICAL_PERIODS",
    "CN_STAMP_DUTY_CUT_DATE",
    "SCHEMA_VERSION",
    "V15_ADAMW_WD_MAX_CAP",
    "V15_CANONICAL_4B_WIDTH_LADDER",
    "V15_EAGER_BEMA_BYTES_PER_PARAM",
    "V15_FULL_DATASET_SPECS",
    "V15_FULLSTACK_FAMILY_COEFFS",
    "V15_FULLSTACK_TIER_COEFFS",
    "V15_LAZY_BEMA_COOLDOWN_BYTES_PER_PARAM",
    "V15_MOM0_BEMA_COOLDOWN_BYTES_PER_PARAM",
    "V15_MOM0_PRE_COOLDOWN_BYTES_PER_PARAM",
    "V15_MUON_WD_MAX_CAP",
    "V15_PRE_COOLDOWN_BYTES_PER_PARAM",
    "VALID_SHARDING_MODES",
    "AblationArmMetrics",
    "AblationHarnessReport",
    "CrossDatasetObservation",
    "CrossDatasetOverlapReport",
    "CrossDatasetOverlapViolationError",
    "CrossDatasetSplitLeakageError",
    "CurriculumBoundaryError",
    "DatedVenueCostBreakdown",
    "Disaggregated45MetricsReport",
    "EffectiveInfoBreakdown",
    "EffectiveInfoInputs",
    "FamilyAutoSizePlan",
    "HardwareProfileRecord",
    "HiddenDeteriorationAlert",
    "ImmutableForecastShard",
    "KnowledgeCutoffAuditEntry",
    "KnowledgeCutoffContaminationError",
    "KnowledgeCutoffRegistry",
    "MetricDefinitionSpec",
    "MetricDirection",
    "MetricEvaluationRecord",
    "OneShotEvalAlreadyOpenedError",
    "PeriodWindowSpec",
    "PretrainedComponentRecord",
    "RetrospectiveCutoffAuditReport",
    "Stage1OriginReceipt",
    "Stage2DistributionalReceipt",
    "Stage3DecisionReceipt",
    "Stage4OverlayReceipt",
    "Stage5CalibrationCellReceipt",
    "Stage5GateReceipt",
    "V15Canonical45MetricsEngine",
    "V15EffectiveInfoAutoSizer",
    "V15FiveStageCurriculumOrchestrator",
    "V15KnowledgeCutoffAndOverlapAuditor",
    "build_unified_gb10_hardware_profile",
    "compute_dated_venue_cost_bps",
    "compute_hardware_memory_headroom",
    "compute_unified_v15_mup_completep_transfer",
    "detect_local_hardware_profile",
    "estimate_v15_family_parameter_breakdown",
    "estimate_v15_fullstack_params_and_vram",
    "get_hardware_profile",
    "invert_20atom_unconditional_simple_quantiles_fp64",
    "newey_west_effective_sample_size",
    "participation_ratio_effective_rank",
    "run_sft_rl_ablation_harness",
]

SCHEMA_VERSION: str = "v15.tier_b.metrics_45_autosize_audit.1"
_MAX_VALID_TS_NS_EXCLUSIVE: int = 1 << 62
_EPOCH_DATE: dt.date = dt.date(1970, 1, 1)
_SEAL_EPOCH_DAY: int = 19723  # 2024-01-01 UTC epoch day
_FLAT_EPS: float = 64.0 * float(np.finfo(np.float64).eps)
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_EXCHANGE_TZ_BY_MARKET: Mapping[MarketId, dt.tzinfo] = {
    MarketId.US_EQ: ZoneInfo("America/New_York"),
    MarketId.CN_A: ZoneInfo("Asia/Shanghai"),
    MarketId.CRYPTO_24X7: dt.UTC,
}
VALID_PRETRAINED_DOMAINS: frozenset[str] = frozenset(
    {
        "financial_ohlcv",
        "multilingual_text",
        "natural_images",
        "deterministic_lexicon",
        "fitted_scaler",
        "external_prior",
        "llm_retrieval",
    }
)
CN_STAMP_DUTY_CUT_DATE: dt.date = dt.date(2023, 8, 28)

MetricDirection = Literal["higher_is_better", "lower_is_better", "target_range"]


# ---------------------------------------------------------------------------
# Custom Fail-Closed Exceptions
# ---------------------------------------------------------------------------


class KnowledgeCutoffContaminationError(ValueError):
    """Raised fail-closed when a pretrained artifact cutoff exceeds simulation start."""


class CrossDatasetOverlapViolationError(ValueError):
    """Raised fail-closed on canonical UID collision or double-counted cross-dataset evidence."""


class CrossDatasetSplitLeakageError(ValueError):
    """Raised fail-closed when a shared observation leaks across train vs val/cal/eval/Mode-B."""


class CurriculumBoundaryError(ValueError):
    """Raised fail-closed on stage order, freeze, purge/embargo, or real-data policy violations."""


class OneShotEvalAlreadyOpenedError(RuntimeError):
    """Raised fail-closed if locked Stage-5 one-shot D_ev is opened more than once."""


# ---------------------------------------------------------------------------
# Strict Shared Type & Clock Validators
# ---------------------------------------------------------------------------


_HORIZON_CODE_ALIASES: Mapping[str, str] = {"H_1MIN": "H_1M"}
_Z_NORM_95: float = 1.6448536269514722
_QUAD_U_65: np.ndarray = (np.arange(65, dtype=np.float64) + 0.5) / 65.0
_QUAD_X_65: np.ndarray = np.asarray(stats.norm.ppf(_QUAD_U_65), dtype=np.float64)


def _normalize_horizon_code(code: Any, name: str = "horizon_code") -> str:
    """Resolve canonical 12-horizon code accepting UnifiedHorizonHead alias `'H_1MIN' -> 'H_1M'`."""
    if type(code) is not str:
        raise ValueError(
            f"Unknown {name}={code!r}; expected one of {CANONICAL_12_HORIZON_CODES} (or 'H_1MIN')"
        )
    mapped = _HORIZON_CODE_ALIASES.get(code, code)
    if mapped not in CANONICAL_12_HORIZON_CODES:
        raise ValueError(
            f"Unknown {name}={code!r}; expected one of {CANONICAL_12_HORIZON_CODES} (or 'H_1MIN')"
        )
    return mapped


def _assert_canonical_family(family_id: Any) -> str:
    if type(family_id) is not str or family_id not in CANONICAL_FIVE_FAMILIES:
        raise ValueError(
            f"NON_CANONICAL_FAMILY_REJECTED: family_id={family_id!r} not in "
            f"{CANONICAL_FIVE_FAMILIES} (strictly 5 canonical families F1-F5 ONLY)"
        )
    return family_id


def _safe_int_repr_m45(val: int) -> str:
    if val.bit_length() > 128:
        sign = "-" if val < 0 else "+"
        return f"<int sign={sign} bit_length={val.bit_length()}>"
    return str(val)


def _coerce_data_mode(value: DataMode | str | int) -> DataMode:
    if type(value) is DataMode:
        return value
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"data_mode cannot be bool, got {value!r}")
    if isinstance(value, (np.timedelta64, np.datetime64)):
        raise TypeError(f"Unsupported data_mode type {type(value).__name__}")
    if isinstance(value, Enum):
        raise TypeError(f"Foreign Enum {type(value).__name__} rejected for data_mode")
    if type(value) is int or (isinstance(value, np.signedinteger) and value.dtype.kind == "i"):
        iv = int(value)
        if iv == int(DataMode.MODE_A_PRE2024):
            return DataMode.MODE_A_PRE2024
        if iv == int(DataMode.MODE_B_LIVE_T0):
            return DataMode.MODE_B_LIVE_T0
        raise ValueError(f"Invalid integer data_mode={_safe_int_repr_m45(iv)}")
    if type(value) is str:
        norm = value.strip().upper()
        if norm in ("MODE_A_PRE2024", "MODE_A", "RESEARCH_HISTORICAL"):
            return DataMode.MODE_A_PRE2024
        if norm in ("MODE_B_LIVE_T0", "MODE_B", "LIVE_PRODUCTION"):
            return DataMode.MODE_B_LIVE_T0
        raise ValueError(f"Unsupported data_mode string {value!r}")
    raise TypeError(f"Unsupported data_mode type {type(value).__name__}")


def _coerce_market_id(value: MarketId | str | int) -> MarketId:
    if type(value) is MarketId:
        return value
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"market_id cannot be bool, got {value!r}")
    if isinstance(value, Enum):
        raise TypeError(f"Foreign Enum {type(value).__name__} rejected for market_id")
    if isinstance(value, (int, np.signedinteger)):
        iv = int(value)
        for m in MarketId:
            if int(m) == iv:
                return m
        raise ValueError(f"Invalid integer market_id={iv}")
    if type(value) is str:
        norm = value.strip().upper()
        alias_map = {
            "US": MarketId.US_EQ,
            "US_EQ": MarketId.US_EQ,
            "CN": MarketId.CN_A,
            "CN_A": MarketId.CN_A,
            "CRYPTO": MarketId.CRYPTO_24X7,
            "CRYPTO_24X7": MarketId.CRYPTO_24X7,
        }
        if norm in alias_map:
            return alias_map[norm]
        raise ValueError(
            f"Unsupported market string {value!r}; canonical markets are US_EQ/US, CN_A/CN, "
            "CRYPTO_24X7/CRYPTO"
        )
    raise TypeError(f"Unsupported market_id type {type(value).__name__}")


def _market_code_short(market: MarketId) -> str:
    if market == MarketId.US_EQ:
        return "US"
    if market == MarketId.CN_A:
        return "CN"
    if market == MarketId.CRYPTO_24X7:
        return "CRYPTO"
    raise ValueError(f"Unsupported market {market!r}")


def _coerce_instrument_type(value: InstrumentType | str | int) -> InstrumentType:
    if type(value) is InstrumentType:
        return value
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"instrument_type cannot be bool, got {value!r}")
    if isinstance(value, Enum):
        raise TypeError(f"Foreign Enum {type(value).__name__} rejected for instrument_type")
    if isinstance(value, (int, np.signedinteger)):
        iv = int(value)
        for inst in InstrumentType:
            if int(inst) == iv:
                return inst
        raise ValueError(f"Invalid integer instrument_type={iv}")
    if type(value) is str:
        norm = value.strip().upper()
        for inst in InstrumentType:
            if inst.name == norm:
                return inst
        raise ValueError(f"Unsupported instrument_type string {value!r}")
    raise TypeError(f"Unsupported instrument_type type {type(value).__name__}")


def _validate_signed_ts_ns(
    ts_ns: Any,
    name: str,
    *,
    data_mode: DataMode | str | int = DataMode.MODE_B_LIVE_T0,
) -> int:
    mode = _coerce_data_mode(data_mode)
    if isinstance(ts_ns, (bool, np.bool_, Enum, np.unsignedinteger, np.timedelta64)):
        raise TypeError(f"{name} must be signed int64 UTC ns, got {type(ts_ns).__name__}")
    if not isinstance(ts_ns, (int, np.signedinteger)):
        raise TypeError(f"{name} must be exact signed int, got {type(ts_ns).__name__}")
    iv = int(ts_ns)
    if iv == INT64_MIN:
        raise ValueError(f"Sentinel INT64_MIN/NaT detected in {name}")
    if iv < INT64_MIN or iv > INT64_MAX:
        raise ValueError(f"{name}={iv} overflows signed int64")
    if iv < EARLIEST_VALID_TS_NS:
        raise ValueError(f"{name}={iv} precedes EARLIEST_VALID_TS_NS ({EARLIEST_VALID_TS_NS})")
    if iv >= _MAX_VALID_TS_NS_EXCLUSIVE:
        raise ValueError(f"{name}={iv} exceeds exclusive upper bound 2**62")
    if mode == DataMode.MODE_A_PRE2024 and iv >= SEAL_CUTOFF_TS_NS:
        raise SealViolationError(
            f"{name}={iv} violates MODE_A_PRE2024 hard seal (< {SEAL_CUTOFF_TS_NS})"
        )
    return iv


def _utc_date_to_ts_ns(d: dt.date, *, end_of_day: bool = False) -> int:
    if end_of_day:
        t = dt.datetime(d.year, d.month, d.day, 23, 59, 59, tzinfo=dt.UTC)
    else:
        t = dt.datetime(d.year, d.month, d.day, 0, 0, 0, tzinfo=dt.UTC)
    delta = t - dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
    return int(delta.days) * NS_PER_DAY + int(delta.seconds) * 1_000_000_000


def _epoch_day_to_date(epoch_day: int) -> dt.date:
    day_i = _require_strict_int(epoch_day, "epoch_day", min_value=-719162, max_value=2932896)
    return _EPOCH_DATE + dt.timedelta(days=day_i)


def _require_strict_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise TypeError(f"{name} must be strict bool, got {type(val).__name__} ({val!r})")
    return val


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
        raise TypeError(f"{name} must be strict signed int, got {type(val).__name__}")
    if iv.bit_length() > 2048:
        raise ValueError(
            f"INTEGER_MAGNITUDE_EXCEEDED: {name} exceeds 2048-bit limit ({_safe_int_repr_m45(iv)})"
        )
    if min_value is not None and iv < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {_safe_int_repr_m45(iv)}")
    if max_value is not None and iv > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {_safe_int_repr_m45(iv)}")
    return iv


def _require_nonempty_stripped_str(val: Any, name: str) -> str:
    if type(val) is not str:
        raise TypeError(f"{name} must be str, got {type(val).__name__}")
    if not val or val != val.strip():
        raise ValueError(f"{name} must be a non-empty stripped string without padding, got {val!r}")
    return val


def _as_strict_signed_int64_1d(arr: Any, name: str) -> np.ndarray:
    """Convert to contiguous 1-D signed int64 rejecting bool, uint64, float, timedelta, non-1D."""
    if isinstance(arr, (str, bytes)):
        raise TypeError(f"{name} must be a 1-D signed integer sequence/array, got str/bytes")
    if isinstance(arr, np.ma.MaskedArray):
        raise TypeError(f"{name} must not be a numpy.ma.MaskedArray")
    if isinstance(arr, np.ndarray):
        if type(arr) is not np.ndarray:
            raise TypeError(
                f"{name} must be exact numpy.ndarray (subclasses rejected), "
                f"got {type(arr).__name__}"
            )
        if arr.ndim != 1:
            raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
        if arr.dtype.kind != "i":
            raise TypeError(f"{name} must have signed integer dtype, got {arr.dtype}")
        return np.ascontiguousarray(arr.astype(np.int64, copy=False))
    if type(arr) not in (list, tuple):
        raise TypeError(
            f"{name} must be 1-D signed integer list/tuple/ndarray, got {type(arr).__name__}"
        )
    out_vals = [
        _require_strict_int(x, f"{name}[{idx}]", min_value=INT64_MIN, max_value=INT64_MAX)
        for idx, x in enumerate(arr)
    ]
    return np.array(out_vals, dtype=np.int64)


_STRICT_FP32_POLICY: Literal["strict_ieee_fp32"] = "strict_ieee_fp32"
_ALLOWED_TORCH_DTYPES: frozenset[str] = frozenset(
    {
        "torch.float32",
        "torch.float64",
        "torch.int8",
        "torch.int16",
        "torch.int32",
        "torch.int64",
    }
)


def _assert_strict_ieee_fp32_policy(precision_policy: Any) -> Literal["strict_ieee_fp32"]:
    """Enforce mandatory strict IEEE-754 FP32 / upward FP64 policy (zero sub-FP32/TF32/autocast)."""
    if type(precision_policy) is not str:
        raise TypeError(
            f"PRECISION_POLICY_VIOLATION: precision_policy must be str, "
            f"got {type(precision_policy).__name__}"
        )
    norm = precision_policy.strip().lower()
    if norm != _STRICT_FP32_POLICY:
        raise ValueError(
            f"PRECISION_POLICY_VIOLATION: precision_policy={precision_policy!r} rejected; "
            f"mandatory strict IEEE-754 FP32 only ({_STRICT_FP32_POLICY!r}, allow_tf32=False, "
            "autocast_enabled=False, matmul_precision='highest'; zero lower-precision modes)"
        )
    return _STRICT_FP32_POLICY


def _as_strict_float64_nd(arr: Any, name: str, *, ndim: int | None = 1) -> np.ndarray:
    """Convert to contiguous N-D float64 rejecting sub-FP32, MaskedArray, subclasses & cycles."""
    if isinstance(arr, (str, bytes)):
        raise TypeError(f"{name} must be numeric {ndim}-D array, got str/bytes")
    if isinstance(arr, np.ma.MaskedArray):
        raise TypeError(f"{name} must not be a numpy.ma.MaskedArray")
    if type(arr).__module__.split(".")[0] == "torch" and hasattr(arr, "dtype"):
        dt_str = str(arr.dtype)
        lay_str = str(getattr(arr, "layout", "torch.strided"))
        if dt_str not in _ALLOWED_TORCH_DTYPES or lay_str != "torch.strided":
            raise TypeError(
                f"PRECISION_POLICY_VIOLATION: {name} has unsupported torch dtype/layout "
                f"{dt_str}/{lay_str}; strictly IEEE float32/float64 or signed int strided only"
            )
        raw = arr.detach().cpu().numpy()
    elif isinstance(arr, np.ndarray):
        if type(arr) is not np.ndarray:
            raise TypeError(
                f"{name} must be exact numpy.ndarray (subclasses rejected), "
                f"got {type(arr).__name__}"
            )
        raw = arr
    elif type(arr) in (list, tuple):
        seen: set[int] = set()

        def _reject_forbidden_elem(obj: Any, depth: int = 0) -> None:
            if depth > 64:
                raise ValueError(f"{name} exceeds maximum nesting depth (64)")
            if isinstance(obj, (bool, np.bool_)):
                raise TypeError(f"{name} cannot contain bool elements")
            if isinstance(obj, (np.timedelta64, np.datetime64, Enum)):
                raise TypeError(f"{name} contains forbidden element type {type(obj).__name__}")
            if isinstance(obj, np.ma.MaskedArray):
                raise TypeError(f"{name} must not contain numpy.ma.MaskedArray")
            if isinstance(obj, np.ndarray) and type(obj) is not np.ndarray:
                raise TypeError(f"{name} must not contain ndarray subclass {type(obj).__name__}")
            if isinstance(obj, np.floating) and obj.dtype not in (
                np.dtype(np.float32),
                np.dtype(np.float64),
            ):
                raise TypeError(
                    f"PRECISION_POLICY_VIOLATION: {name} contains unsupported float {obj.dtype}"
                )
            if type(obj) is int and obj.bit_length() > 1024:
                raise ValueError(f"{name} integer overflows IEEE FP64 ({_safe_int_repr_m45(obj)})")
            if type(obj).__module__.split(".")[0] == "torch" and hasattr(obj, "dtype"):
                if str(obj.dtype) not in _ALLOWED_TORCH_DTYPES:
                    raise TypeError(
                        f"PRECISION_POLICY_VIOLATION: {name} contains unsupported torch scalar "
                        f"{obj.dtype}"
                    )
                return
            if type(obj) in (list, tuple):
                oid = id(obj)
                if oid in seen:
                    raise ValueError(f"CYCLIC_CONTAINER: {name} contains a cyclic self-reference")
                seen.add(oid)
                try:
                    for item in obj:
                        _reject_forbidden_elem(item, depth + 1)
                finally:
                    seen.remove(oid)
                return
            if isinstance(obj, np.unsignedinteger):
                raise TypeError(f"{name} cannot contain unsigned integer {type(obj).__name__}")
            if not (
                type(obj) in (int, float)
                or (isinstance(obj, np.signedinteger) and obj.dtype.kind == "i")
                or isinstance(obj, (np.floating, np.ndarray))
            ):
                raise TypeError(
                    f"{name} contains unsupported container/element {type(obj).__name__}"
                )

        _reject_forbidden_elem(arr)
        raw = np.asarray(arr)
    else:
        raise TypeError(
            f"{name} must be exact numpy.ndarray, torch.Tensor, list, or tuple; "
            f"got {type(arr).__name__}"
        )
    if ndim is not None and raw.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-D, got shape {raw.shape}")
    if raw.dtype.kind not in ("f", "i"):
        raise TypeError(f"{name} must have floating or signed integer dtype, got {raw.dtype}")
    if raw.dtype.kind == "f" and raw.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError(
            f"PRECISION_POLICY_VIOLATION: {name} has forbidden sub-FP32/extended dtype "
            f"{raw.dtype}; strictly IEEE float32/float64 only"
        )
    return np.ascontiguousarray(raw.astype(np.float64, copy=False))


def _validate_bounds_1d(bounds: Sequence[tuple[int, int]], n_rows: int) -> list[tuple[int, int]]:
    """Validate exhaustive, contiguous, strictly non-empty session bounds over `[0, n_rows)`."""
    if isinstance(bounds, (str, bytes)):
        raise TypeError("bounds must be a sequence of (lo, hi) integer tuples")
    out: list[tuple[int, int]] = []
    for idx_b, pair in enumerate(bounds):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"bounds[{idx_b}] must be a (lo, hi) 2-tuple, got {pair!r}")
        lo = _require_strict_int(pair[0], f"bounds[{idx_b}][0]", min_value=0)
        hi = _require_strict_int(pair[1], f"bounds[{idx_b}][1]", min_value=0)
        if hi <= lo:
            raise ValueError(
                f"EMPTY_OR_NEGATIVE_SESSION_BOUNDS: bounds[{idx_b}]={(lo, hi)} must have hi > lo"
            )
        if hi > n_rows:
            raise ValueError(f"bounds[{idx_b}]={(lo, hi)} exceeds n_rows={n_rows}")
        if idx_b == 0 and lo != 0:
            raise ValueError(f"bounds must start at 0, got {lo}")
        if idx_b > 0 and lo != out[-1][1]:
            raise ValueError(
                f"NON_CONTIGUOUS_OR_OVERLAPPING_BOUNDS at index {idx_b}: "
                f"prev_hi={out[-1][1]} != lo={lo}"
            )
        out.append((lo, hi))
    if n_rows > 0 and (not out or out[-1][1] != n_rows):
        end_hi = out[-1][1] if out else 0
        raise ValueError(f"bounds [0..{end_hi}] not exhaustive for n_rows={n_rows}")
    return out


def _assert_finite_float(val: Any, name: str) -> float:
    if type(val) is float:
        fv = val
    elif type(val) is int:
        if val.bit_length() > 1024:
            raise ValueError(f"{name} overflows IEEE FP64 ({_safe_int_repr_m45(val)})")
        try:
            fv = float(val)
        except OverflowError as exc:
            raise ValueError(f"{name} overflows IEEE FP64 ({_safe_int_repr_m45(val)})") from exc
    elif (
        isinstance(val, np.signedinteger)
        and not isinstance(val, (np.timedelta64, np.datetime64, np.bool_))
        and val.dtype.kind == "i"
    ):
        fv = float(val)
    elif isinstance(val, np.floating):
        if val.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise TypeError(
                f"PRECISION_POLICY_VIOLATION: {name} has forbidden sub-FP32/extended float "
                f"scalar {val.dtype}"
            )
        fv = float(val)
    else:
        raise TypeError(f"{name} must be finite float, got {type(val).__name__}")
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {fv!r}")
    return fv


# ---------------------------------------------------------------------------
# Dyadic Scale-Safe FP64 Primitives (Exact Across 2**-500 .. 1e308)
# ---------------------------------------------------------------------------


def _dyadic_max_exp(*arrays: np.ndarray) -> tuple[float, int]:
    """Return `(max_abs, exp)` where `max_abs = m * 2**exp` (0.0, 0 if all zeros)."""
    mx = 0.0
    for arr in arrays:
        if arr.size > 0:
            a_mx = float(np.max(np.abs(arr)))
            if not math.isfinite(a_mx):
                return math.inf, 0
            if a_mx > mx:
                mx = a_mx
    if mx == 0.0:
        return 0.0, 0
    _, exp = math.frexp(mx)
    return mx, exp


def _ldexp_array(arr: np.ndarray, shift: int) -> np.ndarray:
    """Exact radix-2 exponent shift `arr * 2**shift` preserving all 53 mantissa bits."""
    if arr.size == 0 or shift == 0:
        return arr.astype(np.float64, copy=False)
    # Chunk shifts > 1000 in two steps so `2**shift` itself never overflows/underflows!
    out = np.asarray(arr, dtype=np.float64)
    rem = int(shift)
    while rem > 512:
        out = np.ldexp(out, 512)
        rem -= 512
    while rem < -512:
        out = np.ldexp(out, -512)
        rem += 512
    return np.ldexp(out, rem)


def _ldexp_scalar(val: float, shift: int) -> float | None:
    """Exact radix-2 scalar shift `val * 2**shift`; returns None on FP64 overflow."""
    if val == 0.0:
        return 0.0
    if not math.isfinite(val):
        return None
    try:
        rem = int(shift)
        out = float(val)
        while rem > 512:
            out = math.ldexp(out, 512)
            rem -= 512
        while rem < -512:
            out = math.ldexp(out, -512)
            rem += 512
        out = math.ldexp(out, rem)
    except OverflowError:
        return None
    return out if math.isfinite(out) else None


def _safe_mean_fp64(arr: np.ndarray) -> float | None:
    """Overflow/underflow-safe FP64 mean using radix-2 scaling + exact `math.fsum`."""
    if arr.size == 0:
        return None
    mx, exp = _dyadic_max_exp(arr)
    if not math.isfinite(mx):
        return None
    if mx == 0.0:
        return 0.0
    scaled = _ldexp_array(arr, -exp)
    m_scaled = math.fsum(scaled.tolist()) / float(scaled.size)
    return _ldexp_scalar(m_scaled, exp)


def _safe_diff_scaled_fp64(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, int] | None:
    """Return `(diff_scaled, exp)` where `a - b == diff_scaled * 2**exp` without mixed-scale flush.

    When `max(|a|, |b|) <= 1e300`, `a - b` is 100% overflow-free in IEEE-754 FP64 so
    `[1e200, 1e-150] - [1e200, 0.0] == [0.0, 1e-150]` NEVER flushes `1e-150` to `0.0`!
    When any element exceeds `1e300`, huge elements are halved before subtraction while
    non-huge elements are subtracted directly so exact cancellations at `1e308` preserve
    tiny residuals.
    """
    mx, _ = _dyadic_max_exp(a, b)
    if not math.isfinite(mx):
        return None
    if mx == 0.0:
        return np.zeros_like(a, dtype=np.float64), 0
    if mx <= 1e300:
        diff = a - b
        mx_d, exp_d = _dyadic_max_exp(diff)
        if not math.isfinite(mx_d):
            return None
        if mx_d == 0.0:
            return np.zeros_like(diff, dtype=np.float64), 0
        return _ldexp_array(diff, -exp_d), exp_d
    # Extreme-huge guard (> 1e300): avoid `1e308 - (-1e308)` overflow while keeping small terms
    # AND avoiding eager `np.where(..., a - b)` evaluation on huge indices (zero RuntimeWarning!)
    huge = (np.abs(a) > 1e300) | (np.abs(b) > 1e300)
    nh = ~huge
    d_half_huge = 0.5 * a[huge] - 0.5 * b[huge]
    if np.any(d_half_huge != 0.0):
        # At least one huge term survives -> result scale is dominated by huge diffs
        d_half_all = np.empty_like(a, dtype=np.float64)
        d_half_all[huge] = d_half_huge
        if np.any(nh):
            d_half_all[nh] = 0.5 * (a[nh] - b[nh])
        mx_h, exp_h = _dyadic_max_exp(d_half_all)
        if not math.isfinite(mx_h) or mx_h == 0.0:
            return np.zeros_like(a, dtype=np.float64), 0
        return _ldexp_array(d_half_all, -exp_h), exp_h + 1
    # All huge terms cancelled identically (e.g., 1e308 - 1e308 == 0.0) -> preserve non-huge!
    diff_small = np.zeros_like(a, dtype=np.float64)
    if np.any(nh):
        diff_small[nh] = a[nh] - b[nh]
    mx_s, exp_s = _dyadic_max_exp(diff_small)
    if not math.isfinite(mx_s):
        return None
    if mx_s == 0.0:
        return np.zeros_like(a, dtype=np.float64), 0
    return _ldexp_array(diff_small, -exp_s), exp_s


def _safe_diff_abs_mean_fp64(a: np.ndarray, b: np.ndarray) -> float | None:
    """Scale-safe `mean(|a - b|)` exact across `2**-500 .. 1e308` & mixed scales."""
    if a.size == 0 or a.size != b.size:
        return None
    res = _safe_diff_scaled_fp64(a, b)
    if res is None:
        return None
    diff_sc, exp_d = res
    m_scaled = math.fsum(np.abs(diff_sc).tolist()) / float(a.size)
    return _ldexp_scalar(m_scaled, exp_d)


def _safe_rms_diff_fp64(
    a: np.ndarray, b: np.ndarray
) -> tuple[float | None, float | None, str | None]:
    """Return `(rmse, mse, mse_na_reason)` exact across `2**-500 .. 1e308` & mixed scales."""
    if a.size == 0 or a.size != b.size:
        return None, None, "EMPTY_SAMPLE"
    res = _safe_diff_scaled_fp64(a, b)
    if res is None:
        return None, None, "NON_FINITE_INPUT"
    diff_sc, exp_d = res
    ms_scaled = math.fsum((diff_sc * diff_sc).tolist()) / float(a.size)
    if ms_scaled == 0.0:
        return 0.0, 0.0, None
    rmse_val = _ldexp_scalar(math.sqrt(ms_scaled), exp_d)
    # Exact exponent check for mse = ms_scaled * 2**(2*exp_d)
    m_f, e_f = math.frexp(ms_scaled)
    total_exp = e_f + 2 * exp_d
    if total_exp > 1024:
        return rmse_val, None, "FP64_OVERFLOW_SQUARED_ERROR"
    if total_exp < -1073:
        return rmse_val, None, "FP64_UNDERFLOW_SQUARED_ERROR"
    mse_val = _ldexp_scalar(m_f, total_exp)
    if mse_val is None or (mse_val == 0.0 and ms_scaled > 0.0):
        return rmse_val, None, "FP64_RANGE_EXCEEDED_SQUARED_ERROR"
    return rmse_val, mse_val, None


def _safe_two_pass_mean_std_fp64(
    arr: np.ndarray,
    *,
    ddof: int = 1,
) -> tuple[float | None, float | None, bool]:
    """Scale-safe two-pass `(mean, std, is_flat)` immune to cancellation, underflow, overflow."""
    n = int(arr.size)
    if n == 0:
        return None, None, True
    mx, exp = _dyadic_max_exp(arr)
    if not math.isfinite(mx):
        return None, None, True
    if mx == 0.0:
        return 0.0, (0.0 if n > ddof else None), True
    s = _ldexp_array(arr, -exp)
    m_s = math.fsum(s.tolist()) / float(n)
    mean_out = _ldexp_scalar(m_s, exp)
    if n <= ddof:
        return mean_out, None, True
    centered = s - m_s
    ss = math.fsum((centered * centered).tolist())
    sd_s = math.sqrt(max(ss / float(n - ddof), 0.0))
    is_flat = sd_s <= _FLAT_EPS * max(abs(m_s), float(np.max(np.abs(s))), 1e-300)
    sd_out = _ldexp_scalar(sd_s, exp)
    return mean_out, sd_out, is_flat


def _safe_sharpe_fp64(
    r: np.ndarray,
    *,
    periods_per_year: float,
) -> tuple[float | None, str | None]:
    """Scale-invariant annualized Sharpe ratio exact down to `2**-500` and up to `1e308`."""
    n = int(r.size)
    if n < 2:
        return None, "INSUFFICIENT_SESSIONS_LT_2"
    mx, exp = _dyadic_max_exp(r)
    if not math.isfinite(mx):
        return None, "NON_FINITE_RETURNS"
    if mx == 0.0:
        return None, "CONSTANT_ZERO_RETURNS_UNDEFINED_SHARPE"
    s = _ldexp_array(r, -exp)
    m_s = math.fsum(s.tolist()) / float(n)
    centered = s - m_s
    ss = math.fsum((centered * centered).tolist())
    sd_s = math.sqrt(max(ss / float(n - 1), 0.0))
    if sd_s <= _FLAT_EPS * max(abs(m_s), float(np.max(np.abs(s))), 1e-300):
        return None, "CONSTANT_RETURNS_ZERO_VOLATILITY"
    sr = (m_s / sd_s) * math.sqrt(float(periods_per_year))
    if not math.isfinite(sr):
        return None, "NON_FINITE_SHARPE"
    return float(sr), None


def _safe_sortino_fp64(
    r: np.ndarray,
    *,
    periods_per_year: float,
) -> tuple[float | None, str | None]:
    """Scale-invariant Sortino (MAR=0, RMS of min(r, 0), denom N), immune to mixed-scale flush."""
    n = int(r.size)
    if n < 1:
        return None, "EMPTY_RETURN_SERIES"
    mx, exp_r = _dyadic_max_exp(r)
    if not math.isfinite(mx):
        return None, "NON_FINITE_RETURNS"
    if mx == 0.0:
        return None, "ZERO_DOWNSIDE_DEVIATION_UNDEFINED_SORTINO"
    neg_raw = r[r < 0.0]
    if neg_raw.size == 0:
        return None, "ZERO_DOWNSIDE_DEVIATION_UNDEFINED_SORTINO"
    # Scale negative tail with its OWN dyadic exponent so `[1e100, -1e-100]` NEVER flushes!
    mx_neg, exp_neg = _dyadic_max_exp(neg_raw)
    if mx_neg == 0.0 or not math.isfinite(mx_neg):
        return None, "ZERO_DOWNSIDE_DEVIATION_UNDEFINED_SORTINO"
    neg_sc = _ldexp_array(neg_raw, -exp_neg)
    down_ss = math.fsum((neg_sc * neg_sc).tolist())
    down_sc = math.sqrt(down_ss / float(n))
    if down_sc <= 0.0:
        return None, "ZERO_DOWNSIDE_DEVIATION_UNDEFINED_SORTINO"
    r_sc = _ldexp_array(r, -exp_r)
    m_sc = math.fsum(r_sc.tolist()) / float(n)
    ratio_base = (m_sc / down_sc) * math.sqrt(float(periods_per_year))
    sortino = _ldexp_scalar(ratio_base, exp_r - exp_neg)
    if sortino is None or not math.isfinite(sortino):
        return None, "FP64_OVERFLOW_SORTINO"
    return float(sortino), None


def _scale_safe_causal_prob_fallback(
    pred: np.ndarray,
    bounds: Sequence[tuple[int, int]],
) -> np.ndarray:
    """Scale-safe causal logistic `P(y>0) = sigmoid(pred / s_t)` exact across `2**-500..1e308`."""
    p = np.asarray(pred, dtype=np.float64).reshape(-1)
    out = np.full(p.size, 0.5, dtype=np.float64)
    # Track running RMS in (mantissa_sum_sq, shift_exp, count) so `p**2` NEVER overflows/underflows!
    run_sum_sq = 0.0
    run_exp = 0
    run_cnt = 0
    for lo, hi in bounds:
        if hi <= lo:
            continue
        seg = p[lo:hi]
        fin = np.isfinite(seg)
        seg_fin = seg[fin]
        if run_cnt > 0 and run_sum_sq > 0.0:
            rms_scaled = math.sqrt(run_sum_sq / float(run_cnt))
            seg_clean = np.where(fin, seg, 0.0)
            mx_seg, exp_seg = _dyadic_max_exp(seg_clean)
            if mx_seg == 0.0:
                z = np.zeros_like(seg_clean, dtype=np.float64)
            elif (exp_seg - run_exp) > 100:
                # Avoid ldexp overflow on extreme inter-session scale jumps (`1e-200 -> 1e200`)!
                # Every nonzero element has `|seg / rms| >> 8` -> saturate cleanly at `+/- 8.0`.
                _, e_el = np.frexp(seg_clean)
                huge_jump = (seg_clean != 0.0) & ((e_el - run_exp) > 100)
                z = np.zeros_like(seg_clean, dtype=np.float64)
                z[huge_jump] = np.where(seg_clean[huge_jump] > 0.0, 8.0, -8.0)
                norm_m = ~huge_jump
                if np.any(norm_m):
                    z[norm_m] = np.clip(
                        _ldexp_array(seg_clean[norm_m], -run_exp) / max(rms_scaled, 1e-300),
                        -8.0,
                        8.0,
                    )
            else:
                seg_norm = _ldexp_array(seg_clean, -run_exp)
                z = np.clip(seg_norm / max(rms_scaled, 1e-300), -8.0, 8.0)
            out[lo:hi] = 1.0 / (1.0 + np.exp(-z))
        elif seg_fin.size > 0:
            mx, e_s = _dyadic_max_exp(seg_fin)
            if mx > 0.0:
                s_fin = _ldexp_array(seg_fin, -e_s)
                rms_s = math.sqrt(math.fsum((s_fin * s_fin).tolist()) / float(seg_fin.size))
                seg_norm = _ldexp_array(np.where(fin, seg, 0.0), -e_s)
                z = np.clip(seg_norm / max(rms_s, 1e-300), -8.0, 8.0)
                out[lo:hi] = 1.0 / (1.0 + np.exp(-z))
        # Update expanding causal RMS state with exact common-exponent alignment
        if seg_fin.size > 0:
            mx_b, e_b = _dyadic_max_exp(seg_fin)
            if mx_b > 0.0:
                if run_cnt == 0 or run_sum_sq == 0.0:
                    s_b = _ldexp_array(seg_fin, -e_b)
                    run_sum_sq = math.fsum((s_b * s_b).tolist())
                    run_exp = e_b
                    run_cnt += int(seg_fin.size)
                else:
                    new_exp = max(run_exp, e_b)
                    old_scale = _ldexp_scalar(1.0, 2 * (run_exp - new_exp))
                    s_b = _ldexp_array(seg_fin, -new_exp)
                    b_sq = math.fsum((s_b * s_b).tolist())
                    run_sum_sq = (run_sum_sq * (old_scale if old_scale is not None else 0.0)) + b_sq
                    run_exp = new_exp
                    run_cnt += int(seg_fin.size)
            else:
                run_cnt += int(seg_fin.size)
    return np.clip(out, 1e-6, 1.0 - 1e-6)


# ---------------------------------------------------------------------------
# Dated Venue Cost Engine (Reconciled with exchange_laws.py)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DatedVenueCostBreakdown:
    """Exact instrument- and date-specific one-way trading cost components in bps."""

    market: str
    instrument_type: str
    session_date: str
    is_sell: bool
    cost_mult: float
    spread_bps: float
    commission_bps: float
    stamp_duty_bps: float
    transfer_fee_bps: float
    funding_bps: float
    total_linear_bps: float


def compute_dated_venue_cost_bps(
    market: MarketId | str,
    session_date: dt.date | dt.datetime | str,
    *,
    is_sell: bool = True,
    instrument_type: InstrumentType | str | None = None,
    cost_mult: float = 1.0,
    crypto_liquidity_role: Literal["maker", "taker"] = "taker",
    crypto_funding_8h_bps: float = 1.0,
    us_spread_bps: float = 5.0,
    us_commission_bps: float = 1.0,
    cn_spread_bps: float = 5.0,
    cn_commission_bps: float = 2.5,
) -> DatedVenueCostBreakdown:
    """Compute exact dated venue linear transaction cost (bps) reconciled with `exchange_laws.py`.

    Explicitly enforces the historical CN sell-side stamp duty step change:
      - `2023-08-27` and prior (from `2008-09-19`): **10.0 bps** sell-only (`1_000_000 ppb`)
      - `2023-08-28` onward: **5.0 bps** sell-only (`500_000 ppb`, SSE official notice)
    plus the CN CSDC transfer fee reduction on `2022-04-29` (`0.2 -> 0.1 bps`), and Crypto
    maker/taker + perpetual funding differentiation.
    """
    mkt = _coerce_market_id(market)
    is_sell_b = _require_strict_bool(is_sell, "is_sell")
    if type(session_date) is str:
        if _ISO_DATE_RE.match(session_date):
            s_date = dt.date.fromisoformat(session_date)
        else:
            # Allow tz-aware ISO-8601 datetimes and project strictly into venue exchange timezone!
            try:
                dt_parsed = dt.datetime.fromisoformat(session_date)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid session_date {session_date!r}: expected exact YYYY-MM-DD or "
                    "tz-aware ISO-8601 datetime"
                ) from exc
            if dt_parsed.tzinfo is None:
                raise ValueError(
                    f"Ambiguous naive datetime {session_date!r}: supply YYYY-MM-DD or explicit tz"
                )
            s_date = dt_parsed.astimezone(_EXCHANGE_TZ_BY_MARKET[mkt]).date()
    elif isinstance(session_date, dt.datetime):
        if session_date.tzinfo is None:
            raise ValueError("Ambiguous naive datetime for session_date: supply explicit tzinfo")
        s_date = session_date.astimezone(_EXCHANGE_TZ_BY_MARKET[mkt]).date()
    elif isinstance(session_date, dt.date):
        s_date = session_date
    else:
        raise TypeError(
            f"session_date must be date, tz-aware datetime, or ISO str, got "
            f"{type(session_date).__name__}"
        )

    mult = _assert_finite_float(cost_mult, "cost_mult")
    if mult < 0.0:
        raise ValueError(f"cost_mult must be >= 0, got {mult}")
    if type(crypto_liquidity_role) is not str or crypto_liquidity_role not in ("maker", "taker"):
        raise ValueError(
            f"crypto_liquidity_role must be exact 'maker' or 'taker', got {crypto_liquidity_role!r}"
        )
    us_sp = _assert_finite_float(us_spread_bps, "us_spread_bps")
    us_cm = _assert_finite_float(us_commission_bps, "us_commission_bps")
    cn_sp = _assert_finite_float(cn_spread_bps, "cn_spread_bps")
    cn_cm = _assert_finite_float(cn_commission_bps, "cn_commission_bps")
    cr_fd = _assert_finite_float(crypto_funding_8h_bps, "crypto_funding_8h_bps")
    for fname, fval in (
        ("us_spread_bps", us_sp),
        ("us_commission_bps", us_cm),
        ("cn_spread_bps", cn_sp),
        ("cn_commission_bps", cn_cm),
    ):
        if fval < 0.0:
            raise ValueError(f"{fname} must be >= 0, got {fval}")

    if instrument_type is None:
        inst = (
            InstrumentType.SINGLE_STOCK_US
            if mkt == MarketId.US_EQ
            else (
                InstrumentType.SINGLE_STOCK_CN
                if mkt == MarketId.CN_A
                else InstrumentType.CRYPTO_SPOT
            )
        )
    else:
        inst = _coerce_instrument_type(instrument_type)

    if (mkt, inst) not in LEGAL_FM8_MARKET_INSTRUMENT_PAIRS:
        raise ValueError(f"Illegal FM-8 pair ({mkt.name}, {inst.name})")

    if mkt == MarketId.CN_A:
        buy_ppb, sell_ppb = CNAshareExchangeLaw.stamp_duty_ppb(s_date)
        st_bps = float(sell_ppb if is_sell_b else buy_ppb) * 1e-5  # 1e-9 * 1e4 = 1e-5 bps/ppb
        tr_bps = float(CNAshareExchangeLaw.transfer_fee_ppb(s_date)) * 1e-5
        sp_bps = cn_sp
        cm_bps = cn_cm
        fd_bps = 0.0
    elif mkt == MarketId.US_EQ:
        st_bps = 0.0
        tr_bps = 0.0
        sp_bps = us_sp
        cm_bps = us_cm
        fd_bps = 0.0
    else:
        # CRYPTO_24X7: maker vs taker fee + 3x 8h daily funding on perpetuals only
        st_bps = 0.0
        tr_bps = 0.0
        sp_bps = 4.0 if crypto_liquidity_role == "maker" else 8.0
        cm_bps = 2.0 if crypto_liquidity_role == "maker" else 4.0
        fd_bps = 3.0 * abs(cr_fd) if inst == InstrumentType.CRYPTO_PERP else 0.0

    sp_out = mult * sp_bps
    cm_out = mult * cm_bps
    st_out = mult * st_bps
    tr_out = mult * tr_bps
    fd_out = mult * fd_bps
    total = mult * (sp_bps + cm_bps + st_bps + tr_bps + fd_bps)
    if not all(math.isfinite(v) for v in (sp_out, cm_out, st_out, tr_out, fd_out, total)):
        raise ValueError(
            f"OVERFLOW_DATED_VENUE_COST_BPS: cost_mult={mult} produces non-finite bps breakdown"
        )
    return DatedVenueCostBreakdown(
        market=mkt.name,
        instrument_type=inst.name,
        session_date=s_date.isoformat(),
        is_sell=is_sell_b,
        cost_mult=mult,
        spread_bps=sp_out,
        commission_bps=cm_out,
        stamp_duty_bps=st_out,
        transfer_fee_bps=tr_out,
        funding_bps=fd_out,
        total_linear_bps=total,
    )


# ---------------------------------------------------------------------------
# DELIVERABLE 1: Exact 45 Canonical Institutional Metrics Engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MetricDefinitionSpec:
    """Canonical specification of one of the exact 45 MARS-TITAN metrics."""

    name: str
    group: str
    unit: str
    direction: MetricDirection
    target_value: float | None
    population: str
    window_convention: str
    formula_ref: str
    source_file_line: str


@dataclass(frozen=True, slots=True)
class MetricEvaluationRecord:
    """Typed single-metric output record (explicit `na_reason`, NEVER silent NaN/0.0)."""

    name: str
    value: float | None
    computable: bool
    na_reason: str | None
    n_obs: int
    population: str
    unit: str
    direction: MetricDirection
    formula_ref: str
    target_value: float | None = None

    def __post_init__(self) -> None:
        if self.computable:
            if self.value is None or not math.isfinite(float(self.value)):
                raise ValueError(
                    f"MetricEvaluationRecord({self.name}): computable=True requires finite value, "
                    f"got {self.value!r}"
                )
            if self.na_reason is not None:
                raise ValueError(
                    f"MetricEvaluationRecord({self.name}): computable=True cannot carry "
                    f"na_reason={self.na_reason!r}"
                )
        else:
            if self.value is not None:
                raise ValueError(
                    f"MetricEvaluationRecord({self.name}): computable=False must have value=None, "
                    f"got {self.value!r}"
                )
            if not isinstance(self.na_reason, str) or not self.na_reason.strip():
                raise ValueError(
                    f"MetricEvaluationRecord({self.name}): computable=False requires explicit "
                    "non-empty na_reason"
                )


# Exact 45 metrics recovered verbatim from:
#   scripts/run_master_38metrics_9robustness_v13_fp32.py:89-140 (REQUIRED_44_METRICS = 45 entries)
#   src/mars_titan/evaluation/master_38metrics_robustness_audit_v12.py:383-1027 & 1708-2093
CANONICAL_45_METRIC_SPECS: tuple[MetricDefinitionSpec, ...] = (
    # --- Group A: Point Error (6) ---
    MetricDefinitionSpec(
        "session_mae",
        "A_point_error",
        "return_fraction",
        "lower_is_better",
        None,
        "valid_label_sessions",
        "mean_over_defined_sessions",
        "mean_s(mean_{i in s}(|pred_i - y_i|))",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:91;master_38metrics_robustness_audit_v12.py:814",
    ),
    MetricDefinitionSpec(
        "pooled_mae",
        "A_point_error",
        "return_fraction",
        "lower_is_better",
        None,
        "valid_label_rows",
        "pooled_across_all_valid_rows",
        "mean_{all valid i}(|pred_i - y_i|)",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:92;master_38metrics_robustness_audit_v12.py:811",
    ),
    MetricDefinitionSpec(
        "rmse",
        "A_point_error",
        "return_fraction",
        "lower_is_better",
        None,
        "valid_label_rows",
        "pooled_across_all_valid_rows",
        "sqrt(mean_{all valid i}((pred_i - y_i)^2))",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:93;master_38metrics_robustness_audit_v12.py:816",
    ),
    MetricDefinitionSpec(
        "mse",
        "A_point_error",
        "return_squared",
        "lower_is_better",
        None,
        "valid_label_rows",
        "pooled_across_all_valid_rows",
        "mean_{all valid i}((pred_i - y_i)^2)",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:94;master_38metrics_robustness_audit_v12.py:815",
    ),
    MetricDefinitionSpec(
        "oos_r2",
        "A_point_error",
        "dimensionless_ratio",
        "higher_is_better",
        None,
        "valid_label_rows",
        "pooled_vs_zero_benchmark_campbell_thompson",
        "1 - sum((pred_i - y_i)^2) / sum(y_i^2)",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:95;master_38metrics_robustness_audit_v12.py:818",
    ),
    MetricDefinitionSpec(
        "mase",
        "A_point_error",
        "dimensionless_ratio",
        "lower_is_better",
        None,
        "valid_label_rows_lag1_per_asset",
        "causal_per_asset_lag1_naive_scale",
        "mean(|pred - y|) / mean(|y_{i,t} - y_{i,t_prev}|)",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:96;master_38metrics_robustness_audit_v12.py:517-540",
    ),
    # --- Group B: Classification & Calibration (11) ---
    MetricDefinitionSpec(
        "directional_accuracy",
        "B_classification_calibration",
        "proportion",
        "higher_is_better",
        None,
        "valid_label_rows",
        "pooled_binary_sign_y_gt_0",
        "(TP + TN) / N with y_bin=(y>0), p_bin=(pred>0)",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:98;master_38metrics_robustness_audit_v12.py:831",
    ),
    MetricDefinitionSpec(
        "precision",
        "B_classification_calibration",
        "proportion",
        "higher_is_better",
        None,
        "predicted_positive_valid_rows",
        "pooled_binary_sign",
        "TP / (TP + FP)",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:99;master_38metrics_robustness_audit_v12.py:832",
    ),
    MetricDefinitionSpec(
        "recall",
        "B_classification_calibration",
        "proportion",
        "higher_is_better",
        None,
        "observed_positive_valid_rows",
        "pooled_binary_sign",
        "TP / (TP + FN)",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:100;master_38metrics_robustness_audit_v12.py:833",
    ),
    MetricDefinitionSpec(
        "f1_score",
        "B_classification_calibration",
        "proportion",
        "higher_is_better",
        None,
        "valid_label_rows",
        "pooled_binary_sign",
        "2*TP / (2*TP + FP + FN)",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:101;master_38metrics_robustness_audit_v12.py:834",
    ),
    MetricDefinitionSpec(
        "macro_f1",
        "B_classification_calibration",
        "proportion",
        "higher_is_better",
        None,
        "valid_label_rows_two_class",
        "pooled_binary_sign",
        "0.5 * (F1_pos + F1_neg)",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:102;master_38metrics_robustness_audit_v12.py:839",
    ),
    MetricDefinitionSpec(
        "balanced_accuracy",
        "B_classification_calibration",
        "proportion",
        "higher_is_better",
        None,
        "valid_label_rows_two_class",
        "pooled_binary_sign",
        "0.5 * (TPR + TNR)",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:103;master_38metrics_robustness_audit_v12.py:840",
    ),
    MetricDefinitionSpec(
        "mcc",
        "B_classification_calibration",
        "correlation",
        "higher_is_better",
        None,
        "valid_label_rows_nondegenerate_confusion",
        "pooled_binary_sign",
        "(TP*TN - FP*FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:104;master_38metrics_robustness_audit_v12.py:842",
    ),
    MetricDefinitionSpec(
        "auc_roc",
        "B_classification_calibration",
        "proportion",
        "higher_is_better",
        None,
        "valid_label_rows_two_class",
        "pooled_mann_whitney_u_average_ties",
        "(sum(rank_avg(p_up)[y==1]) - n_pos*(n_pos+1)/2) / (n_pos*n_neg)",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:105;master_38metrics_robustness_audit_v12.py:104-118,845",
    ),
    MetricDefinitionSpec(
        "log_loss",
        "B_classification_calibration",
        "nats",
        "lower_is_better",
        None,
        "valid_label_rows",
        "pooled_clipped_prob_1e-6",
        "-mean(y_bin*log(p) + (1-y_bin)*log(1-p))",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:106;master_38metrics_robustness_audit_v12.py:848",
    ),
    MetricDefinitionSpec(
        "brier_score",
        "B_classification_calibration",
        "probability_squared",
        "lower_is_better",
        None,
        "valid_label_rows",
        "pooled_binary_prob",
        "mean((p_up - y_bin)^2)",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:107;master_38metrics_robustness_audit_v12.py:849",
    ),
    MetricDefinitionSpec(
        "ece",
        "B_classification_calibration",
        "proportion",
        "lower_is_better",
        None,
        "valid_label_rows",
        "10_equal_width_probability_bins_pooled",
        "sum_{b=0..9} (|B_b|/N) * |mean(p_b) - mean(y_b)|",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:108;master_38metrics_robustness_audit_v12.py:850-858",
    ),
    # --- Group C: Cross-Sectional Alpha (4) ---
    MetricDefinitionSpec(
        "rank_ic",
        "C_cross_sectional_alpha",
        "correlation",
        "higher_is_better",
        None,
        "defined_rank_ic_sessions_ge5_assets",
        "mean_over_defined_sessions",
        "mean_s(Spearman_avg_rank(pred_s, y_s))",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:110;master_38metrics_robustness_audit_v12.py:90-101,862",
    ),
    MetricDefinitionSpec(
        "icir",
        "C_cross_sectional_alpha",
        "dimensionless_ratio",
        "higher_is_better",
        None,
        "defined_rank_ic_sessions_ge2",
        "session_mean_over_sample_std_ddof1",
        "mean(IC_s) / std(IC_s, ddof=1)",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:111;master_38metrics_robustness_audit_v12.py:864",
    ),
    MetricDefinitionSpec(
        "neutralized_ic",
        "C_cross_sectional_alpha",
        "correlation",
        "higher_is_better",
        None,
        "defined_factor_neutralized_sessions",
        "decision_time_ridge_factor_neutralized_mean_spearman",
        "mean_s(Spearman(neutralize(pred_s, B_s, lambda=1), y_s))",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:112;master_38metrics_robustness_audit_v12.py:868-880",
    ),
    MetricDefinitionSpec(
        "top_quintile_spread_bps",
        "C_cross_sectional_alpha",
        "bps",
        "higher_is_better",
        None,
        "sessions_ge10_decision_assets",
        "mean_over_sessions_frozen_decision_quintiles",
        "1e4 * mean_s(mean(y[pred>=q80]) - mean(y[pred<=q20]))",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:113;master_38metrics_robustness_audit_v12.py:253-258,1022",
    ),
    # --- Group D: Economics & Risk (14) ---
    MetricDefinitionSpec(
        "sharpe_1x",
        "D_economics_risk",
        "annualized_ratio",
        "higher_is_better",
        None,
        "decision_sessions_dollar_neutral_l1",
        "annualized_sqrt_ppy_net_1x_costs_rf0",
        "mean(r_net_1x) / std(r_net_1x, ddof=1) * sqrt(ppy)",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:115;master_38metrics_robustness_audit_v12.py:422-426,493",
    ),
    MetricDefinitionSpec(
        "sharpe_2x",
        "D_economics_risk",
        "annualized_ratio",
        "higher_is_better",
        None,
        "decision_sessions_dollar_neutral_l1",
        "annualized_sqrt_ppy_net_2x_costs_rf0",
        "mean(r_net_2x) / std(r_net_2x, ddof=1) * sqrt(ppy)",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:116;master_38metrics_robustness_audit_v12.py:422-426,494",
    ),
    MetricDefinitionSpec(
        "sharpe_3x",
        "D_economics_risk",
        "annualized_ratio",
        "higher_is_better",
        None,
        "decision_sessions_dollar_neutral_l1",
        "annualized_sqrt_ppy_net_3x_costs_rf0",
        "mean(r_net_3x) / std(r_net_3x, ddof=1) * sqrt(ppy)",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:117;master_38metrics_robustness_audit_v12.py:422-426,495",
    ),
    MetricDefinitionSpec(
        "max_drawdown",
        "D_economics_risk",
        "proportion",
        "lower_is_better",
        None,
        "decision_sessions_compounded_wealth",
        "running_peak_including_initial_capital_ruin_at_m1",
        "max_t(1 - exp(logW_t - max_{u<=t} logW_u))",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:118;master_38metrics_robustness_audit_v12.py:435;granular_evaluator.py:216-266",
    ),
    MetricDefinitionSpec(
        "cagr",
        "D_economics_risk",
        "annualized_return_fraction",
        "higher_is_better",
        None,
        "decision_sessions_compounded_wealth",
        "geometric_annualized_ppy_ruin_m1",
        "expm1(sum(log1p(r_net_1x)) * ppy / T)",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:119;master_38metrics_robustness_audit_v12.py:436;granular_evaluator.py:255-257",
    ),
    MetricDefinitionSpec(
        "sortino",
        "D_economics_risk",
        "annualized_ratio",
        "higher_is_better",
        None,
        "decision_sessions_with_negative_returns",
        "annualized_sqrt_ppy_mar0_downside_rms",
        "mean(r_net_1x) / sqrt(mean(min(r_net_1x, 0)^2)) * sqrt(ppy)",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:120;master_38metrics_robustness_audit_v12.py:441-445",
    ),
    MetricDefinitionSpec(
        "win_rate",
        "D_economics_risk",
        "proportion",
        "higher_is_better",
        None,
        "decision_sessions",
        "fraction_strictly_positive_net_1x_sessions",
        "mean(r_net_1x > 0)",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:121;master_38metrics_robustness_audit_v12.py:449",
    ),
    MetricDefinitionSpec(
        "expectancy_bps",
        "D_economics_risk",
        "bps",
        "higher_is_better",
        None,
        "decision_sessions",
        "mean_session_net_1x_return_bps",
        "1e4 * mean(r_net_1x)",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:122;master_38metrics_robustness_audit_v12.py:452,501",
    ),
    MetricDefinitionSpec(
        "calmar",
        "D_economics_risk",
        "annualized_ratio",
        "higher_is_better",
        None,
        "decision_sessions_positive_drawdown",
        "cagr_over_compounded_mdd",
        "cagr / max_drawdown (undefined if max_drawdown == 0)",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:123;master_38metrics_robustness_audit_v12.py:461",
    ),
    MetricDefinitionSpec(
        "profit_factor",
        "D_economics_risk",
        "dimensionless_ratio",
        "higher_is_better",
        None,
        "decision_sessions_with_losses",
        "gross_gains_over_gross_losses",
        "sum(r_net_1x[r>0]) / sum(|r_net_1x[r<0]|)",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:124;master_38metrics_robustness_audit_v12.py:454-459",
    ),
    MetricDefinitionSpec(
        "turnover",
        "D_economics_risk",
        "l1_fraction_per_session",
        "lower_is_better",
        None,
        "decision_sessions",
        "mean_session_two_sided_l1_weight_change",
        "mean_s(sum_i |w_{i,s} - w_{i,s-1}| + sum_exited |w_{j,s-1}|)",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:125;master_38metrics_robustness_audit_v12.py:363,504",
    ),
    MetricDefinitionSpec(
        "net_return_ann",
        "D_economics_risk",
        "annualized_return_fraction",
        "higher_is_better",
        None,
        "decision_sessions",
        "arithmetic_annualized_ppy",
        "mean(r_net_1x) * ppy",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:126;master_38metrics_robustness_audit_v12.py:438,505",
    ),
    MetricDefinitionSpec(
        "jensens_alpha_ann",
        "D_economics_risk",
        "annualized_return_fraction",
        "higher_is_better",
        None,
        "decision_sessions_nonconstant_market",
        "ols_intercept_times_ppy",
        "alpha_ols(r_net_1x ~ 1 + r_mkt) * ppy",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:127;master_38metrics_robustness_audit_v12.py:464-486,509",
    ),
    MetricDefinitionSpec(
        "cvar_95",
        "D_economics_risk",
        "return_fraction",
        "higher_is_better",  # signed left-tail return (less negative = better tail!)
        None,
        "decision_sessions_left_5pct_tail",
        "empirical_left_tail_mean",
        "mean(sort(r_net_1x)[:max(1, ceil(0.05*T))])",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:128;master_38metrics_robustness_audit_v12.py:489-490,1743",
    ),
    # --- Group E: Uncertainty & Tail Backtesting (10 -> exact 45 total) ---
    MetricDefinitionSpec(
        "crps",
        "E_uncertainty_tail",
        "return_fraction",
        "lower_is_better",
        None,
        "valid_label_rows_with_quantiles",
        "trapezoidal_quadrature_crps_2x_weighted_pinball",
        "2 * sum_j(w_j * mean_i(rho_{tau_j}(y_i - q_{i,j})))",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:130;granular_evaluator.py:374-397",
    ),
    MetricDefinitionSpec(
        "pinball_mean",
        "E_uncertainty_tail",
        "return_fraction",
        "lower_is_better",
        None,
        "valid_label_rows_with_quantiles",
        "trapezoidal_quadrature_pinball_across_declared_levels",
        "sum_j(w_j * mean_i(max(tau_j*(y_i-q_{i,j}), (tau_j-1)*(y_i-q_{i,j}))))",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:131;granular_evaluator.py:374-397",
    ),
    MetricDefinitionSpec(
        "pinaw_80",
        "E_uncertainty_tail",
        "normalized_width_ratio",
        "lower_is_better",
        None,
        "valid_label_rows_with_quantiles_nondegenerate_span",
        "central_80_width_over_y_p99_minus_p01",
        "mean(q90 - q10) / (quantile(y, 0.99) - quantile(y, 0.01))",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:132;master_38metrics_robustness_audit_v12.py:909-917,956",
    ),
    MetricDefinitionSpec(
        "pinaw_90",
        "E_uncertainty_tail",
        "normalized_width_ratio",
        "lower_is_better",
        None,
        "valid_label_rows_with_quantiles_nondegenerate_span",
        "central_90_width_over_y_p99_minus_p01",
        "mean(q95 - q05) / (quantile(y, 0.99) - quantile(y, 0.01))",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:133;master_38metrics_robustness_audit_v12.py:909-917,957",
    ),
    MetricDefinitionSpec(
        "picp_80",
        "E_uncertainty_tail",
        "proportion",
        "target_range",
        0.80,
        "valid_label_rows_with_quantiles",
        "empirical_coverage_issued_q10_q90_unsorted",
        "mean((y >= q10) & (y <= q90)) [target=0.80]",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:134;master_38metrics_robustness_audit_v12.py:914,1810",
    ),
    MetricDefinitionSpec(
        "picp_90",
        "E_uncertainty_tail",
        "proportion",
        "target_range",
        0.90,
        "valid_label_rows_with_quantiles",
        "empirical_coverage_issued_q05_q95_unsorted",
        "mean((y >= q05) & (y <= q95)) [target=0.90]",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:135;master_38metrics_robustness_audit_v12.py:915,1810",
    ),
    MetricDefinitionSpec(
        "var05_rate",
        "E_uncertainty_tail",
        "proportion",
        "target_range",
        0.05,
        "risk_bearing_decision_sessions",
        "portfolio_net_1x_var05_breach_rate",
        "n_breaches / n_risk_bearing_sessions [target=0.05]",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:136;master_38metrics_robustness_audit_v12.py:962,1810",
    ),
    MetricDefinitionSpec(
        "var05_kupiec_p",
        "E_uncertainty_tail",
        "p_value",
        "target_range",  # calibration gate p >= 0.05 (NOT higher-is-better rank!)
        0.05,
        "risk_bearing_decision_sessions_testable",
        "kupiec_1995_pof_chi2_df1_unrounded_fp64",
        "sf_chi2(LR_pof(x, T, 0.05), df=1) [gate p>=0.05]",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:137;granular_evaluator.py:414-439;master_38metrics_robustness_audit_v12.py:2064",
    ),
    MetricDefinitionSpec(
        "var05_christoffersen_p",
        "E_uncertainty_tail",
        "p_value",
        "target_range",
        0.05,
        "risk_bearing_decision_sessions_nondegenerate_markov",
        "christoffersen_1998_ind_chi2_df1_unrounded_fp64",
        "sf_chi2(LR_ind(n00,n01,n10,n11), df=1) [gate p>=0.05]",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:138;granular_evaluator.py:442-490;master_38metrics_robustness_audit_v12.py:2064",
    ),
    MetricDefinitionSpec(
        "var05_cc_p",
        "E_uncertainty_tail",
        "p_value",
        "target_range",
        0.05,
        "risk_bearing_decision_sessions_nondegenerate_markov",
        "christoffersen_1998_cc_chi2_df2_unrounded_fp64",
        "sf_chi2(LR_pof + LR_ind, df=2) [gate p>=0.05 & n_viol>0]",
        "scripts/run_master_38metrics_9robustness_v13_fp32.py:139;granular_evaluator.py:493-556;master_38metrics_robustness_audit_v12.py:2064",
    ),
)

CANONICAL_45_METRIC_NAMES: tuple[str, ...] = tuple(s.name for s in CANONICAL_45_METRIC_SPECS)
_METRIC_SPEC_BY_NAME: Mapping[str, MetricDefinitionSpec] = {
    s.name: s for s in CANONICAL_45_METRIC_SPECS
}
if len(CANONICAL_45_METRIC_NAMES) != 45 or len(set(CANONICAL_45_METRIC_NAMES)) != 45:
    raise RuntimeError(
        "CANONICAL_45_METRIC_NAMES must contain 45 unique names, "
        f"got {len(CANONICAL_45_METRIC_NAMES)}"
    )


@dataclass(frozen=True, slots=True)
class PeriodWindowSpec:
    """Named historical macro/crisis window for regime-disaggregated reporting."""

    period_id: str
    start_date: str  # inclusive ISO YYYY-MM-DD
    end_date: str  # inclusive ISO YYYY-MM-DD
    start_epoch_day: int
    end_epoch_day: int
    description: str


def _make_period(pid: str, start_iso: str, end_iso: str, desc: str) -> PeriodWindowSpec:
    d0 = dt.date.fromisoformat(start_iso)
    d1 = dt.date.fromisoformat(end_iso)
    return PeriodWindowSpec(
        period_id=pid,
        start_date=start_iso,
        end_date=end_iso,
        start_epoch_day=(d0 - _EPOCH_DATE).days,
        end_epoch_day=(d1 - _EPOCH_DATE).days,
        description=desc,
    )


CANONICAL_HISTORICAL_PERIODS: tuple[PeriodWindowSpec, ...] = (
    _make_period(
        "great_depression_1926_1939", "1926-01-01", "1939-12-31", "US 1929 crash & Depression"
    ),
    _make_period(
        "postwar_1940_1972", "1940-01-01", "1972-12-31", "Postwar expansion & Bretton Woods"
    ),
    _make_period(
        "stagflation_1973_1982", "1973-01-01", "1982-12-31", "Oil shocks & Volcker tightening"
    ),
    _make_period(
        "modern_pre2000_1983_1999",
        "1983-01-01",
        "1999-12-31",
        "1987 crash, 1990 CN open, 1998 LTCM",
    ),
    _make_period("dotcom_2000_2002", "2000-01-01", "2002-12-31", "2000 dot-com bust"),
    _make_period(
        "pre_gfc_2003_2007", "2003-01-01", "2007-12-31", "Pre-GFC expansion & CN 2007 bubble"
    ),
    _make_period("gfc_2008_2009", "2008-01-01", "2009-12-31", "2008 Global Financial Crisis"),
    _make_period(
        "post_gfc_2010_2019", "2010-01-01", "2019-12-31", "QE era, 2015 CN crash, early Crypto"
    ),
    _make_period("covid_2020", "2020-01-01", "2020-12-31", "2020 COVID liquidity shock & rebound"),
    _make_period(
        "post_covid_2021", "2021-01-01", "2021-12-31", "2021 stimulus & Crypto cycle peak"
    ),
    _make_period(
        "inflation_2022", "2022-01-01", "2022-12-31", "2022 inflation & global rate-hike shock"
    ),
    _make_period(
        "pre_seal_2023",
        "2023-01-01",
        "2023-12-31",
        "2023 pre-seal regime incl. CN stamp cut 2023-08-28",
    ),
)

CANONICAL_MODE_B_PERIODS: tuple[PeriodWindowSpec, ...] = (
    _make_period(
        "mode_b_live_2024_plus",
        "2024-01-01",
        "2099-12-31",
        "Sealed Mode B prospective regime (2024-01-01 -> HOY)",
    ),
)


@dataclass(frozen=True, slots=True)
class HiddenDeteriorationAlert:
    """Alert raised when an aggregate metric masks deterioration in a market/FM-8/period slice."""

    slice_axis: Literal["market", "fm8_partition", "period"]
    slice_key: str
    metric_name: str
    aggregate_value: float | None
    slice_value: float | None
    severity: Literal[
        "CRITICAL_SIGN_FLIP",
        "HIGH_DEGRADATION",
        "CRITICAL_SLICE_NON_COMPUTABLE",
        "CRITICAL_VAR05_TAIL_FAILURE",
        "CRITICAL_DRAWDOWN_SPIKE",
    ]
    detail: str


@dataclass(frozen=True, slots=True)
class Disaggregated45MetricsReport:
    """Complete 45-metric report with per-market, per-FM-8, and per-period disaggregation."""

    aggregate: dict[str, MetricEvaluationRecord]
    by_market: dict[str, dict[str, MetricEvaluationRecord]]
    by_fm8_partition: dict[int, dict[str, MetricEvaluationRecord]]
    by_period: dict[str, dict[str, MetricEvaluationRecord]]
    hidden_deterioration_alerts: tuple[HiddenDeteriorationAlert, ...]
    schema_version: str = SCHEMA_VERSION


def _make_record(
    name: str,
    value: float | None,
    *,
    n_obs: int,
    na_reason: str | None = None,
    population_override: str | None = None,
) -> MetricEvaluationRecord:
    spec = _METRIC_SPEC_BY_NAME[name]
    if value is None or not math.isfinite(float(value)):
        reason = na_reason if (na_reason and na_reason.strip()) else "NON_FINITE_OR_UNDEFINED"
        return MetricEvaluationRecord(
            name=spec.name,
            value=None,
            computable=False,
            na_reason=reason,
            n_obs=int(n_obs),
            population=population_override or spec.population,
            unit=spec.unit,
            direction=spec.direction,
            formula_ref=spec.formula_ref,
            target_value=spec.target_value,
        )
    return MetricEvaluationRecord(
        name=spec.name,
        value=float(value),
        computable=True,
        na_reason=None,
        n_obs=int(n_obs),
        population=population_override or spec.population,
        unit=spec.unit,
        direction=spec.direction,
        formula_ref=spec.formula_ref,
        target_value=spec.target_value,
    )


def _rank_ic_exact_fp64(pred: np.ndarray, y: np.ndarray, *, min_assets: int = 5) -> float | None:
    """Exact average-rank Spearman correlation in FP64 (scale-invariant across all floats)."""
    mask = np.isfinite(pred) & np.isfinite(y)
    n = int(np.sum(mask))
    if n < int(min_assets):
        return None
    rp = stats.rankdata(pred[mask], method="average").astype(np.float64)
    ry = stats.rankdata(y[mask], method="average").astype(np.float64)
    rp -= float(np.mean(rp))
    ry -= float(np.mean(ry))
    denom_p = math.fsum((rp * rp).tolist())
    denom_y = math.fsum((ry * ry).tolist())
    if denom_p <= 0.0 or denom_y <= 0.0:
        return None
    denom = math.sqrt(denom_p * denom_y)
    if denom <= 0.0:
        return None
    val = math.fsum((rp * ry).tolist()) / denom
    return float(max(-1.0, min(1.0, val)))


def _exact_auc_roc_or_none(
    scores: np.ndarray, y_bin: np.ndarray
) -> tuple[float | None, str | None]:
    """Exact Mann-Whitney U AUC-ROC with average ties; None if single-class."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(y_bin, dtype=np.int64).reshape(-1)
    fin = np.isfinite(s) & np.isfinite(y)
    s = s[fin]
    y = y[fin]
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return None, "SINGLE_CLASS_TARGET_UNDEFINED_AUC_ROC"
    ranks = stats.rankdata(s, method="average")
    sum_pos_ranks = math.fsum(ranks[y == 1].tolist())
    auc = (sum_pos_ranks - n_pos * (n_pos + 1.0) / 2.0) / (float(n_pos) * float(n_neg))
    return float(max(0.0, min(1.0, auc))), None


def _scale_safe_factor_neutralize_session(
    pred_s: np.ndarray,
    exp_s: np.ndarray,
    *,
    ridge_lambda: float = 1.0,
    include_intercept: bool = True,
) -> np.ndarray:
    """Scale-safe FP64 ridge neutralization matching legacy `factor_neutralization.py:33-149`.

    Preserves machine-precision parity with legacy V12 (`median`-impute NaN/Inf, center,
    unit-std normalize, clip `[-5, 5]`, unpenalized intercept, ridge `ridge_lambda * n / 100.0`)
    while dyadic-prescaling extreme inputs (`|exp| > 60`) across `2**-500 .. 1e308`.
    """
    p = np.asarray(pred_s, dtype=np.float64).reshape(-1)
    b = np.asarray(exp_s, dtype=np.float64)
    n = int(p.shape[0])
    if n <= 2 or b.ndim != 2 or b.shape[0] != n or b.shape[1] == 0:
        return p.copy()
    mx_p, exp_p = _dyadic_max_exp(p)
    if mx_p == 0.0 or not math.isfinite(mx_p):
        return p.copy()
    # Exact radix-2 shift (0 rounding error, eliminates any scale cliff across 2**-1000..1e308!)
    p_sc = _ldexp_array(p, -exp_p)

    # Exact parity with `factor_neutralization._standardize_exposures` + full affine-intercept
    # invariance (CX-W2-03: center by median anchor BEFORE dyadic prescaling so B + 1e13 never
    # shrinks std below 1e-12!).
    k_raw = int(b.shape[1])
    b_std = np.zeros((n, k_raw), dtype=np.float64)
    for j in range(k_raw):
        col = b[:, j]
        fin = np.isfinite(col)
        if not np.any(fin):
            continue
        fin_vals = col[fin]
        mx_raw, exp_raw = _dyadic_max_exp(fin_vals)
        if mx_raw == 0.0 or not math.isfinite(mx_raw):
            continue
        # Shift by exact radix-2 -1 only when near DBL_MAX so (fin_vals - med) cannot overflow.
        pre_shift = 1 if exp_raw >= 1022 else 0
        fin_safe = _ldexp_array(fin_vals, -pre_shift) if pre_shift else fin_vals
        med = float(np.median(fin_safe))
        delta_fin = fin_safe - med
        mx_d, exp_d = _dyadic_max_exp(delta_fin)
        if mx_d == 0.0 or not math.isfinite(mx_d):
            continue
        col_safe = np.where(
            fin,
            _ldexp_array(np.where(fin, col, 0.0), -pre_shift) if pre_shift else col,
            med,
        )
        delta_filled = np.where(fin, col_safe - med, 0.0)
        delta_sc = _ldexp_array(delta_filled, -exp_d)
        mean_sc = math.fsum(delta_sc.tolist()) / float(n)
        centered = delta_sc - mean_sc
        mx_c, exp_c = _dyadic_max_exp(centered)
        if mx_c == 0.0 or not math.isfinite(mx_c):
            continue
        c_unit = _ldexp_array(centered, -exp_c)
        std_unit = math.sqrt(math.fsum((c_unit * c_unit).tolist()) / float(n))
        if std_unit > 0.0 and math.isfinite(std_unit):
            b_std[:, j] = np.clip(c_unit / std_unit, -5.0, 5.0)

    keep_cols = np.any(b_std != 0.0, axis=0)
    if not np.any(keep_cols):
        return p.copy()
    b_mat = b_std[:, keep_cols]
    if include_intercept:
        b_mat = np.column_stack([np.ones(n, dtype=np.float64), b_mat])
    p_dim = int(b_mat.shape[1])
    # Rank #7 / P2-6: Solve augmented system via SVD/Householder lstsq (gelsd) instead of normal
    # equations (B^T B) so condition number stays kappa(B), NEVER kappa(B)^2!
    # CN-P2-07: Compute sqrt(ridge_lambda * n / 100) in log-space so ridge_lambda=1e308 never
    # overflows lam_eff -> +inf (which caused np.eye * inf NaN off-diagonals / LAPACK failure).
    lam_raw = float(ridge_lambda)
    if math.isnan(lam_raw) or lam_raw < 0.0:
        raise ValueError(f"ridge_lambda must be non-negative, got {ridge_lambda!r}")
    if lam_raw > 0.0:
        b_frob_ub = max(25.0 * float(n) * float(max(p_dim, 1)), 1.0)
        limit_log_sqrt = 0.5 * math.log(b_frob_ub) + 40.0
        if math.isinf(lam_raw):
            dominates = True
            sqrt_lam = 0.0
        else:
            log_sqrt_lam = 0.5 * (math.log(lam_raw) + math.log(float(n)) - math.log(100.0))
            dominates = log_sqrt_lam > limit_log_sqrt
            sqrt_lam = 0.0 if dominates else math.exp(log_sqrt_lam)
        if dominates:
            # Exact ridge shrinkage limit beta_pen -> 0 (< 2^-115 relative contribution in FP64)
            if include_intercept:
                resid_sc = p_sc - (math.fsum(p_sc.tolist()) / float(n))
            else:
                resid_sc = p_sc
            return _ldexp_array(resid_sc, exp_p)
        if include_intercept:
            k_pen = p_dim - 1
            if k_pen > 0:
                pen_block = np.zeros((k_pen, p_dim), dtype=np.float64)
                pen_block[:, 1:] = np.eye(k_pen, dtype=np.float64) * sqrt_lam
                a_aug = np.vstack([b_mat, pen_block])
                rhs_aug = np.concatenate([p_sc, np.zeros(k_pen, dtype=np.float64)])
            else:
                a_aug = b_mat
                rhs_aug = p_sc
        else:
            pen_block = np.eye(p_dim, dtype=np.float64) * sqrt_lam
            a_aug = np.vstack([b_mat, pen_block])
            rhs_aug = np.concatenate([p_sc, np.zeros(p_dim, dtype=np.float64)])
        beta = np.linalg.lstsq(a_aug, rhs_aug, rcond=None)[0]
    else:
        beta = np.linalg.lstsq(b_mat, p_sc, rcond=None)[0]
    resid_sc = p_sc - b_mat @ beta
    return _ldexp_array(resid_sc, exp_p)


def _resolve_canonical_quantiles_9_or_19(
    q: np.ndarray,
    quantile_levels: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, tuple[float, ...]]:
    """Validate declared quantile levels (9Q or 19Q) and return ascending-level FP64 matrix."""
    q_arr = _as_strict_float64_nd(q, "q", ndim=2)
    lv_raw = _as_strict_float64_nd(quantile_levels, "quantile_levels", ndim=1)
    n_cols = int(q_arr.shape[1])
    if n_cols == len(QUANTILE_LEVELS_9):
        lv = validate_quantile_levels(
            lv_raw, n_columns=n_cols, canonical=QUANTILE_LEVELS_9, context="v15_45metrics_9q"
        )
        canonical = QUANTILE_LEVELS_9
    elif n_cols == len(CANONICAL_19Q_TAUS):
        lv = validate_quantile_levels(
            lv_raw, n_columns=n_cols, canonical=CANONICAL_19Q_TAUS, context="v15_45metrics_19q"
        )
        canonical = CANONICAL_19Q_TAUS
    else:
        raise ValueError(
            f"Unsupported quantile grid width {n_cols}; expected canonical 9Q or 19Q grid"
        )
    order: list[int] = []
    for c in canonical:
        hits = [i for i, v in enumerate(lv) if abs(v - c) <= QUANTILE_LEVEL_ATOL]
        if len(hits) != 1:
            raise ValueError(f"Cannot uniquely resolve canonical level {c} in {lv}")
        order.append(hits[0])
    return q_arr[:, order], canonical


def _validate_ruin_recovery_factor(
    ruin_recovery_factor: float | np.ndarray,
    n_rows: int,
) -> float | np.ndarray:
    """Validate scalar or 1-D `ruin_recovery_factor` strictly per #1934 & `[0, 1]` range."""
    if isinstance(ruin_recovery_factor, (int, float, np.integer, np.floating)) and not isinstance(
        ruin_recovery_factor, (bool, np.bool_)
    ):
        g_val = _assert_finite_float(ruin_recovery_factor, "ruin_recovery_factor")
        if not (0.0 <= g_val <= 1.0):
            raise ValueError(f"ruin_recovery_factor must be in [0, 1], got {g_val}")
        return g_val
    g_arr = _as_strict_float64_nd(ruin_recovery_factor, "ruin_recovery_factor", ndim=1)
    if g_arr.shape[0] != n_rows:
        raise ValueError(f"ruin_recovery_factor length {g_arr.shape[0]} != n_rows {n_rows}")
    if not np.all(np.isfinite(g_arr)) or bool(np.any((g_arr < 0.0) | (g_arr > 1.0))):
        raise ValueError("ruin_recovery_factor must be finite in [0, 1]")
    return g_arr


def _eval_probit_pwl_matrix(
    x_query: np.ndarray,
    x_knots: np.ndarray,
    z_knots: np.ndarray,
) -> np.ndarray:
    """Evaluate monotone piecewise-linear quantile function `z(Phi^-1(u))` in FP64.

    Overflow-safe across `[-1e308, +1e308]` using convex interpolation inside `[0, 1]` and
    halved-difference extrapolation outside `[0, 1]` (zero `RuntimeWarning` under `-W error`!).
    """
    n_rows, k_dim = z_knots.shape
    xq = np.broadcast_to(
        np.asarray(x_query, dtype=np.float64), (n_rows, np.asarray(x_query).shape[-1])
    )
    # Segment index `j in [0, K-2]` (extrapolating left via j=0, right via j=K-2)
    idx_hi = np.searchsorted(x_knots, xq, side="right")
    seg = np.clip(idx_hi - 1, 0, k_dim - 2)
    dx = x_knots[seg + 1] - x_knots[seg]
    t = (xq - x_knots[seg]) / dx
    rows = np.arange(n_rows, dtype=np.int64)[:, None]
    z0 = z_knots[rows, seg]
    z1 = z_knots[rows, seg + 1]
    in_seg = (t >= 0.0) & (t <= 1.0)
    with np.errstate(over="ignore", invalid="ignore"):
        val_in = (1.0 - t) * z0 + t * z1
        half_dz = 0.5 * z1 - 0.5 * z0
        val_ext = z0 + (2.0 * t) * half_dz
    return np.where(in_seg, val_in, val_ext)


def invert_20atom_unconditional_simple_quantiles_fp64(
    quantiles_log: np.ndarray,
    p_ruin: np.ndarray | None = None,
    ruin_recovery_factor: float | np.ndarray = 0.0,
    *,
    quantile_levels: Sequence[float] | np.ndarray = CANONICAL_19Q_TAUS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Invert 2-component survivor-log + discrete-ruin mixture CDF to unconditional simple returns.

    Solves exact CDF inversion of:
        `F_mix(r) = p_ruin * 1[r >= g_rec - 1] + (1 - p_ruin) * F_surv(ln(1 + r))`
    at the canonical 9Q or 19Q quantile grid in FP64, using probit-space piecewise-linear
    survivor interpolation (machine-exact for log-normal survivors across all tails) and
    per-row dyadic-scaled 65-point midpoint quadrature for exact unconditional `(mean, std)`.

    Returns `(q_uncond_simple, uncond_mean, uncond_std)` with shapes `(N, K)`, `(N,)`, `(N,)`.
    """
    q_log_raw = _as_strict_float64_nd(quantiles_log, "quantiles_log", ndim=2)
    q_log, levels = _resolve_canonical_quantiles_9_or_19(q_log_raw, quantile_levels)
    n_rows, k_dim = q_log.shape
    if not np.all(np.isfinite(q_log)):
        raise ValueError("NON_FINITE_QUANTILES_LOG: quantiles_log must be finite")
    if np.any(q_log[:, 1:] < q_log[:, :-1]):
        raise ValueError("CROSSED_QUANTILE_LOG: quantiles_log must be non-decreasing across levels")

    if p_ruin is None:
        p_arr = np.zeros(n_rows, dtype=np.float64)
    else:
        p_arr = _as_strict_float64_nd(p_ruin, "p_ruin", ndim=1)
        if p_arr.shape[0] != n_rows:
            raise ValueError(f"p_ruin length {p_arr.shape[0]} != n_rows {n_rows}")
        if not np.all(np.isfinite(p_arr)) or bool(np.any((p_arr < 0.0) | (p_arr > 1.0))):
            raise ValueError("p_ruin must be finite in [0, 1]")

    g_checked = _validate_ruin_recovery_factor(ruin_recovery_factor, n_rows)
    g_arr = (
        np.full(n_rows, g_checked, dtype=np.float64) if isinstance(g_checked, float) else g_checked
    )

    r_ruin = g_arr - 1.0  # in [-1.0, 0.0]
    taus = np.asarray(levels, dtype=np.float64)
    x_knots = np.asarray(stats.norm.ppf(taus), dtype=np.float64)

    # Compute u_r = F_surv(ln(g_rec)) in [0, 1] (`0.0` identically whenever g_rec == 0!)
    # Uses halved differences so `zk = [-1e308, ..., +1e308]` never emits subtract overflow!
    u_r = np.zeros(n_rows, dtype=np.float64)
    pos_g = g_arr > 0.0
    if np.any(pos_g):
        z_r_pos = np.log(g_arr[pos_g])
        for row_idx, z_r in zip(np.nonzero(pos_g)[0].tolist(), z_r_pos.tolist(), strict=True):
            zk = q_log[row_idx]
            if z_r <= zk[0]:
                h_dz = 0.5 * zk[1] - 0.5 * zk[0]
                h_num = 0.5 * z_r - 0.5 * zk[0]
                dx0 = x_knots[1] - x_knots[0]
                x_r = x_knots[0] + (h_num / h_dz) * dx0 if h_dz > 1e-300 else -math.inf
            elif z_r >= zk[-1]:
                h_dz = 0.5 * zk[-1] - 0.5 * zk[-2]
                h_num = 0.5 * z_r - 0.5 * zk[-1]
                dxk = x_knots[-1] - x_knots[-2]
                x_r = x_knots[-1] + (h_num / h_dz) * dxk if h_dz > 1e-300 else math.inf
            else:
                j = int(np.searchsorted(zk, z_r, side="right")) - 1
                j = max(0, min(k_dim - 2, j))
                h_dz = 0.5 * zk[j + 1] - 0.5 * zk[j]
                h_num = 0.5 * z_r - 0.5 * zk[j]
                frac = (h_num / h_dz) if h_dz > 0.0 else 0.0
                x_r = x_knots[j] + frac * (x_knots[j + 1] - x_knots[j])
            u_r[row_idx] = (
                float(stats.norm.cdf(x_r)) if math.isfinite(x_r) else (0.0 if x_r < 0.0 else 1.0)
            )

    # Exact mixture quantile inversion at every target tau in `levels`
    one_m_p = 1.0 - p_arr[:, None]  # (N, 1)
    p_col = p_arr[:, None]
    lo_thr = one_m_p * u_r[:, None]  # (N, 1)
    hi_thr = lo_thr + p_col
    tau_mat = np.broadcast_to(taus[None, :], (n_rows, k_dim))
    in_atom = (tau_mat >= lo_thr) & (tau_mat <= hi_thr)
    below_atom = tau_mat < lo_thr

    safe_den = np.where(one_m_p > 1e-15, one_m_p, 1.0)
    u_eff = np.where(
        below_atom,
        tau_mat / safe_den,
        (tau_mat - p_col) / safe_den,
    )
    u_eff_clamped = np.clip(u_eff, 1e-12, 1.0 - 1e-12)
    x_eff = np.asarray(stats.norm.ppf(u_eff_clamped), dtype=np.float64)
    z_eff = _eval_probit_pwl_matrix(x_eff, x_knots, q_log)
    with np.errstate(over="ignore"):
        s_eff = np.expm1(np.clip(z_eff, -709.0, 709.0))
    q_uncond = np.where(in_atom, r_ruin[:, None], s_eff)
    # Enforce exact monotonicity across quantile levels against 1-ULP boundary noise
    q_uncond = np.maximum.accumulate(q_uncond, axis=1)

    # Per-row dyadic-scaled 65-point midpoint quadrature for exact unconditional `(mean, std)`:
    # immune to `(s_quad - mu)**2` overflow at `z=400..709`, zero cross-row NaN wipeout, and
    # exact `(r_ruin, 0.0)` whenever `p_ruin == 1.0` regardless of survivor log-quantiles!
    z_quad = _eval_probit_pwl_matrix(_QUAD_X_65, x_knots, q_log)
    uncond_mean = np.empty(n_rows, dtype=np.float64)
    uncond_std = np.empty(n_rows, dtype=np.float64)
    for row_i in range(n_rows):
        p_i = float(p_arr[row_i])
        rr_i = float(r_ruin[row_i])
        if p_i >= 1.0:
            uncond_mean[row_i] = rr_i
            uncond_std[row_i] = 0.0
            continue
        zq_i = z_quad[row_i]
        if not np.all(np.isfinite(zq_i)) or float(np.max(zq_i)) > 709.0:
            uncond_mean[row_i] = math.nan
            uncond_std[row_i] = math.nan
            continue
        sq_i = np.expm1(zq_i)
        mx_sq, exp_sq = _dyadic_max_exp(sq_i, np.array([rr_i], dtype=np.float64))
        if not math.isfinite(mx_sq):
            uncond_mean[row_i] = math.nan
            uncond_std[row_i] = math.nan
            continue
        if mx_sq == 0.0:
            uncond_mean[row_i] = 0.0
            uncond_std[row_i] = 0.0
            continue
        s_sc = _ldexp_array(sq_i, -exp_sq)
        r_sc = math.ldexp(rr_i, -exp_sq)
        mu_s_sc = math.fsum(s_sc.tolist()) / float(s_sc.size)
        d_s_sc = s_sc - mu_s_sc
        var_s_sc = math.fsum((d_s_sc * d_s_sc).tolist()) / float(s_sc.size)
        mu_u_sc = (1.0 - p_i) * mu_s_sc + p_i * r_sc
        diff_sr = mu_s_sc - r_sc
        var_u_sc = (1.0 - p_i) * var_s_sc + p_i * (1.0 - p_i) * (diff_sr * diff_sr)
        mu_out = _ldexp_scalar(mu_u_sc, exp_sq)
        sd_out = _ldexp_scalar(math.sqrt(max(var_u_sc, 0.0)), exp_sq)
        uncond_mean[row_i] = math.nan if mu_out is None else mu_out
        uncond_std[row_i] = math.nan if sd_out is None else sd_out

    return (
        np.ascontiguousarray(q_uncond, dtype=np.float64),
        np.ascontiguousarray(uncond_mean, dtype=np.float64),
        np.ascontiguousarray(uncond_std, dtype=np.float64),
    )


class V15Canonical45MetricsEngine:
    """Exact FP64 45-metric institutional evaluator with explicit `na_reason` & disaggregation."""

    def __init__(
        self,
        *,
        use_dated_exchange_costs: bool = True,
        require_factor_exposures_for_neutralized_ic: bool = True,
        min_assets_rank_ic: int = 5,
        min_assets_quintile_spread: int = 10,
        enforce_mode_a_seal: bool = True,
    ) -> None:
        self.use_dated_exchange_costs = _require_strict_bool(
            use_dated_exchange_costs, "use_dated_exchange_costs"
        )
        self.require_factor_exposures_for_neutralized_ic = _require_strict_bool(
            require_factor_exposures_for_neutralized_ic,
            "require_factor_exposures_for_neutralized_ic",
        )
        self.min_assets_rank_ic = _require_strict_int(
            min_assets_rank_ic, "min_assets_rank_ic", min_value=2
        )
        self.min_assets_quintile_spread = _require_strict_int(
            min_assets_quintile_spread, "min_assets_quintile_spread", min_value=5
        )
        self.enforce_mode_a_seal = _require_strict_bool(enforce_mode_a_seal, "enforce_mode_a_seal")

    @staticmethod
    def metric_specs() -> tuple[MetricDefinitionSpec, ...]:
        return CANONICAL_45_METRIC_SPECS

    @staticmethod
    def metric_names() -> tuple[str, ...]:
        return CANONICAL_45_METRIC_NAMES

    def _compute_portfolio_series(
        self,
        *,
        pred: np.ndarray,
        y: np.ndarray,
        vol: np.ndarray,
        adv: np.ndarray,
        aid: np.ndarray,
        bounds: Sequence[tuple[int, int]],
        market_short: str,
        day: np.ndarray | None = None,
        is_crypto: np.ndarray | None = None,
        investable: np.ndarray | None = None,
        target_valid: np.ndarray | None = None,
        weights: np.ndarray | None = None,
        allow_short_fallback: bool = True,
        limit_locked_open: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Session portfolio returns, turnover, dated Almgren-Chriss costs, and session alpha."""
        cfg = MARKET_COST_PROFILES[market_short]
        cr_cfg = MARKET_COST_PROFILES["CRYPTO"]
        eq_spread_rate = cfg["spread_bps"] * 1e-4
        eq_impact_eta = cfg["impact_eta"]
        aum_usd = cfg["aum_musd"] * 1e6
        default_stamp_rate = cfg["stamp_bps"] * 1e-4
        lock_thr = cfg["limit_lock_thr"]
        lock_slip = cfg["limit_lock_slip_bps"] * 1e-4
        cr_spread_rate = cr_cfg["spread_bps"] * 1e-4
        cr_impact_eta = cr_cfg["impact_eta"]
        cr_aum_usd = cr_cfg["aum_musd"] * 1e6

        n_rows = int(pred.shape[0])
        n_sess = len(bounds)
        ic_mask = (
            validate_bool_mask(is_crypto, n_rows, name="is_crypto")
            if is_crypto is not None
            else None
        )
        inv_mask = (
            validate_bool_mask(investable, n_rows, name="investable")
            if investable is not None
            else None
        )
        tv_mask = (
            validate_bool_mask(target_valid, n_rows, name="target_valid")
            if target_valid is not None
            else None
        )
        ll_open_mask = (
            validate_bool_mask(limit_locked_open, n_rows, name="limit_locked_open")
            if limit_locked_open is not None
            else None
        )
        y_score = y if tv_mask is None else np.where(tv_mask, np.nan_to_num(y, nan=0.0), 0.0)

        # Normalize vol/adv cleanly (clipping ±inf/extreme values to exact saturating bounds so
        # upstream np.median inside granular_evaluator NEVER emits RuntimeWarning: overflow!)
        vol_in = (
            np.clip(np.nan_to_num(vol, nan=math.nan, posinf=10.0, neginf=-10.0), -10.0, 10.0)
            if vol is not None
            else None
        )
        adv_in = (
            np.clip(np.nan_to_num(adv, nan=math.nan, posinf=1e12, neginf=-1e12), -1e12, 1e12)
            if adv is not None
            else None
        )
        vol_n = _normalize_vol_causal(vol_in, n_rows, list(bounds), hi_clip=0.35)
        adv_n = _normalize_adv_usd(adv_in, n_rows, list(bounds))

        w_all = np.zeros(n_rows, dtype=np.float64)
        gross = np.zeros(n_sess, dtype=np.float64)
        cost_1x = np.zeros(n_sess, dtype=np.float64)
        turnover = np.zeros(n_sess, dtype=np.float64)
        mkt_ret = np.zeros(n_sess, dtype=np.float64)
        sess_ic = np.full(n_sess, math.nan, dtype=np.float64)
        sess_topq = np.full(n_sess, math.nan, dtype=np.float64)
        sess_mae = np.full(n_sess, math.nan, dtype=np.float64)

        prev_w: dict[int, float] = {}
        prev_v: dict[int, float] = {}
        prev_a: dict[int, float] = {}
        prev_ic: dict[int, bool] = {}
        prev_y: dict[int, float] = {}

        for s_idx, (lo, hi) in enumerate(bounds):
            if hi <= lo:
                continue
            ps = pred[lo:hi]
            ys = y_score[lo:hi]
            vs = vol_n[lo:hi]
            adv_s = np.maximum(adv_n[lo:hi], 1e4)
            ids = aid[lo:hi].tolist()
            val_s = np.ones(hi - lo, dtype=bool) if tv_mask is None else tv_mask[lo:hi]
            ps_v = ps[val_s]
            ys_v = ys[val_s]

            # Scale-safe session market return & session MAE
            mr_val = _safe_mean_fp64(ys_v) if ys_v.size > 0 else 0.0
            mkt_ret[s_idx] = 0.0 if mr_val is None else mr_val
            ic_val = _rank_ic_exact_fp64(ps_v, ys_v, min_assets=self.min_assets_rank_ic)
            sess_ic[s_idx] = math.nan if ic_val is None else ic_val
            mae_val = _safe_diff_abs_mean_fp64(ps_v, ys_v) if ys_v.size > 0 else None
            sess_mae[s_idx] = math.nan if mae_val is None else mae_val

            if len(ps) >= self.min_assets_quintile_spread:
                # Scale-safe quintile thresholds
                mx_q, exp_q = _dyadic_max_exp(ps)
                if math.isfinite(mx_q):
                    ps_q = _ldexp_array(ps, -exp_q) if mx_q > 0.0 else ps
                    q_lo, q_hi = np.quantile(ps_q, [0.20, 0.80])
                    hi_v = (ps_q >= q_hi) & val_s
                    lo_v = (ps_q <= q_lo) & val_s
                    if np.any(hi_v) and np.any(lo_v):
                        m_hi = _safe_mean_fp64(ys[hi_v])
                        m_lo = _safe_mean_fp64(ys[lo_v])
                        if m_hi is not None and m_lo is not None:
                            # Scale-safe difference
                            mx_hl, exp_hl = _dyadic_max_exp(
                                np.array([m_hi, m_lo], dtype=np.float64)
                            )
                            if mx_hl == 0.0:
                                sess_topq[s_idx] = 0.0
                            elif math.isfinite(mx_hl):
                                d_hl = _ldexp_scalar(
                                    math.ldexp(m_hi, -exp_hl) - math.ldexp(m_lo, -exp_hl),
                                    exp_hl,
                                )
                                if d_hl is not None:
                                    sess_topq[s_idx] = d_hl

            # Portfolio weights: use explicit Stage-3 DFL / Stage-4 RL weights when provided;
            # otherwise use scale-safe unit-L1 weights (long-only when shorting is disallowed!)
            wt = np.zeros(hi - lo, dtype=np.float64)
            active_w_mask = (
                inv_mask[lo:hi] if inv_mask is not None else np.ones(hi - lo, dtype=bool)
            )
            if weights is not None:
                wt = np.where(active_w_mask, weights[lo:hi], 0.0)
            elif allow_short_fallback:
                if int(np.sum(active_w_mask)) >= 2:
                    p_act = ps[active_w_mask]
                    mx_p, exp_p = _dyadic_max_exp(p_act)
                    if mx_p > 0.0 and math.isfinite(mx_p):
                        p_sc = _ldexp_array(p_act, -exp_p)
                        ptp_sc = float(np.max(p_sc) - np.min(p_sc))
                        if ptp_sc > 1e-12 * max(1.0, float(np.max(np.abs(p_sc)))):
                            z_sc = p_sc - (math.fsum(p_sc.tolist()) / float(p_sc.size))
                            l1_sc = math.fsum(np.abs(z_sc).tolist())
                            if l1_sc > 1e-15:
                                wt[active_w_mask] = z_sc / l1_sc
            else:
                # Long-only fallback (e.g., CN_A SINGLE_STOCK_CN without explicit KKT weights:
                # strictly w >= 0, sum(w) == 1.0, ZERO naked shorting!)
                if int(np.sum(active_w_mask)) >= 1:
                    p_act = ps[active_w_mask]
                    mx_p, exp_p = _dyadic_max_exp(p_act)
                    if mx_p > 0.0 and math.isfinite(mx_p):
                        p_sc = _ldexp_array(p_act, -exp_p)
                        pos = np.maximum(p_sc - float(np.min(p_sc)), 0.0)
                        s_pos = math.fsum(pos.tolist())
                        if s_pos > 1e-15:
                            wt[active_w_mask] = pos / s_pos
                        else:
                            wt[active_w_mask] = 1.0 / float(p_act.size)
                    else:
                        wt[active_w_mask] = 1.0 / float(p_act.size)
            w_all[lo:hi] = wt

            # Scale-safe dot product gross_s = wt . ys
            mx_y, exp_y = _dyadic_max_exp(ys)
            mx_w, exp_w = _dyadic_max_exp(wt)
            if mx_y == 0.0 or mx_w == 0.0:
                gross[s_idx] = 0.0
            elif math.isfinite(mx_y) and math.isfinite(mx_w):
                g_sc = math.fsum((_ldexp_array(wt, -exp_w) * _ldexp_array(ys, -exp_y)).tolist())
                g_val = _ldexp_scalar(g_sc, exp_y + exp_w)
                gross[s_idx] = math.nan if g_val is None else g_val
            else:
                gross[s_idx] = math.nan

            # Resolve dated CN stamp duty (10 bps <= 2023-08-27 -> 5 bps >= 2023-08-28)
            # plus dated CN CSDC transfer fee (`0.2 -> 0.1 bps` on `2022-04-29`)
            if market_short == "CN" and self.use_dated_exchange_costs and day is not None:
                sess_date = _epoch_day_to_date(int(day[lo]))
                buy_ppb, sell_ppb = CNAshareExchangeLaw.stamp_duty_ppb(sess_date)
                tr_rate = float(CNAshareExchangeLaw.transfer_fee_ppb(sess_date)) * 1e-9
                eq_buy_stamp_rate = float(buy_ppb) * 1e-9 + tr_rate
                eq_sell_stamp_rate = float(sell_ppb) * 1e-9 + tr_rate
            else:
                eq_buy_stamp_rate = 0.0
                eq_sell_stamp_rate = default_stamp_rate

            y_raw_s = y[lo:hi]
            # METRIC-01: Strictly causal CN limit-lock determination — NEVER peek at forward
            # target return `y_raw_s`! Use explicit decision-time `limit_locked_open` if supplied,
            # else strictly lagged prior-session realized return `prev_y` (`<= t - 1`).
            if market_short == "CN":
                if ll_open_mask is not None:
                    base_locked = ll_open_mask[lo:hi]
                else:
                    prev_y_al = np.array([prev_y.get(int(k), 0.0) for k in ids], dtype=np.float64)
                    base_locked = np.isfinite(prev_y_al) & (np.abs(prev_y_al) >= lock_thr)
            else:
                base_locked = np.zeros(hi - lo, dtype=bool)
            if ic_mask is not None:
                ic_s = ic_mask[lo:hi]
                sess_aum_usd = (
                    cr_aum_usd if (bool(ic_s.all()) and market_short != "CRYPTO") else aum_usd
                )
                sp_vec: np.ndarray | float = np.where(ic_s, cr_spread_rate, eq_spread_rate)
                eta_vec: np.ndarray | float = np.where(ic_s, cr_impact_eta, eq_impact_eta)
                st_sell_vec: np.ndarray | float = np.where(ic_s, 0.0, eq_sell_stamp_rate)
                st_buy_vec: np.ndarray | float = np.where(ic_s, 0.0, eq_buy_stamp_rate)
                locked = base_locked & (~ic_s) if market_short == "CN" else base_locked
            else:
                ic_s = None
                sess_aum_usd = aum_usd
                sp_vec = eq_spread_rate
                eta_vec = eq_impact_eta
                st_sell_vec = eq_sell_stamp_rate
                st_buy_vec = eq_buy_stamp_rate
                locked = base_locked

            w_prev_al = np.array([prev_w.get(int(k), 0.0) for k in ids], dtype=np.float64)
            with np.errstate(over="ignore", invalid="ignore"):
                dw_act = np.abs(wt - w_prev_al)
                sell_act = np.maximum(w_prev_al - wt, 0.0)
                buy_act = np.maximum(wt - w_prev_al, 0.0)

            curr_set = {int(k) for k in ids}
            ex_ids = [k for k in prev_w if k not in curr_set]
            if ex_ids:
                ex_w = np.array([prev_w[k] for k in ex_ids], dtype=np.float64)
                ex_dw = np.abs(ex_w)
                ex_sell = np.maximum(ex_w, 0.0)
                ex_buy = np.maximum(-ex_w, 0.0)
                ex_v = np.array([prev_v.get(k, 0.02) for k in ex_ids], dtype=np.float64)
                ex_adv = np.maximum(
                    np.array([prev_a.get(k, 1e7) for k in ex_ids], dtype=np.float64), 1e4
                )
                with np.errstate(over="ignore", invalid="ignore"):
                    ex_part = np.clip((ex_dw / ex_adv) * sess_aum_usd, 0.0, 1.0)
                    ex_to = float(np.sum(ex_dw))
                    if ic_mask is not None:
                        ex_ic = np.array([prev_ic.get(k, False) for k in ex_ids], dtype=bool)
                        ex_sp = np.where(ex_ic, cr_spread_rate, eq_spread_rate)
                        ex_eta = np.where(ex_ic, cr_impact_eta, eq_impact_eta)
                        ex_st_s = np.where(ex_ic, 0.0, eq_sell_stamp_rate)
                        ex_st_b = np.where(ex_ic, 0.0, eq_buy_stamp_rate)
                        ex_cost = (
                            float(np.sum(ex_dw * ex_sp))
                            + float(np.sum(ex_sell * ex_st_s))
                            + float(np.sum(ex_buy * ex_st_b))
                            + float(np.sum(ex_dw * ex_eta * ex_v * np.sqrt(ex_part)))
                        )
                    else:
                        ex_cost = (
                            float(np.sum(ex_dw) * eq_spread_rate)
                            + float(np.sum(ex_sell) * eq_sell_stamp_rate)
                            + float(np.sum(ex_buy) * eq_buy_stamp_rate)
                            + float(np.sum(ex_dw * eq_impact_eta * ex_v * np.sqrt(ex_part)))
                        )
            else:
                ex_to = 0.0
                ex_cost = 0.0

            prev_w = {int(k): float(wv) for k, wv in zip(ids, wt, strict=True)}
            prev_v = {int(k): float(vv) for k, vv in zip(ids, vs, strict=True)}
            prev_a = {int(k): float(av) for k, av in zip(ids, adv_s, strict=True)}
            prev_y = {
                int(k): float(yv)
                for k, yv, ok_v in zip(ids, y_raw_s, val_s.tolist(), strict=True)
                if ok_v and np.isfinite(yv)
            }
            if ic_s is not None:
                prev_ic = {int(k): bool(cv) for k, cv in zip(ids, ic_s.tolist(), strict=True)}

            with np.errstate(over="ignore", invalid="ignore"):
                part = np.clip((dw_act / adv_s) * sess_aum_usd, 0.0, 1.0)
                c_act = (
                    float(np.sum(dw_act * sp_vec))
                    + float(np.sum(sell_act * st_sell_vec))
                    + float(np.sum(buy_act * st_buy_vec))
                    + float(np.sum(dw_act[locked]) * lock_slip)
                    + float(np.sum(dw_act * eta_vec * vs * np.sqrt(part)))
                )
                turnover[s_idx] = float(np.sum(dw_act)) + ex_to
                cost_1x[s_idx] = c_act + ex_cost

        with np.errstate(over="ignore", invalid="ignore"):
            net_1x_arr = gross - cost_1x
            net_2x_arr = gross - 2.0 * cost_1x
            net_3x_arr = gross - 3.0 * cost_1x

        return {
            "w_all": w_all,
            "gross": gross,
            "cost_1x": cost_1x,
            "net_1x": net_1x_arr,
            "net_2x": net_2x_arr,
            "net_3x": net_3x_arr,
            "turnover": turnover,
            "mkt_ret": mkt_ret,
            "sess_ic": sess_ic,
            "sess_topq": sess_topq,
            "sess_mae": sess_mae,
        }

    def evaluate_panel(
        self,
        *,
        pred: np.ndarray,
        y: np.ndarray,
        bounds: Sequence[tuple[int, int]],
        aid: np.ndarray,
        market: MarketId | str,
        vol: np.ndarray | None = None,
        adv: np.ndarray | None = None,
        exp: np.ndarray | None = None,
        q: np.ndarray | None = None,
        quantile_levels: Sequence[float] | np.ndarray | None = None,
        prob_up: np.ndarray | None = None,
        day: np.ndarray | None = None,
        is_crypto: np.ndarray | None = None,
        investable: np.ndarray | None = None,
        target_valid: np.ndarray | None = None,
        weights: np.ndarray | None = None,
        allow_short_fallback: bool = True,
        quantiles_are_log_survivor: bool = False,
        p_ruin: np.ndarray | None = None,
        ruin_recovery_factor: float | np.ndarray = 0.0,
        precomputed_net_returns: Mapping[str, np.ndarray] | None = None,
        data_mode: DataMode | str = DataMode.MODE_A_PRE2024,
        var_cov_mode: str = "auto",
        maturity_day: np.ndarray | None = None,
        label_horizon_days: int = 0,
        limit_locked_open: np.ndarray | None = None,
    ) -> dict[str, MetricEvaluationRecord]:
        """Evaluate ALL 45 canonical metrics with `MetricEvaluationRecord` and `na_reason`."""
        mkt_id = _coerce_market_id(market)
        mkt_short = _market_code_short(mkt_id)
        mode = _coerce_data_mode(data_mode)
        allow_short_b = _require_strict_bool(allow_short_fallback, "allow_short_fallback")
        q_is_log_surv_b = _require_strict_bool(
            quantiles_are_log_survivor, "quantiles_are_log_survivor"
        )
        if type(var_cov_mode) is not str or var_cov_mode not in VAR_COV_MODES:
            raise ValueError(
                f"Invalid var_cov_mode={var_cov_mode!r}; expected one of {VAR_COV_MODES}"
            )
        ppy = MARKET_COST_PROFILES[mkt_short]["periods_per_year"]

        pred_a = _as_strict_float64_nd(pred, "pred", ndim=1)
        y_a = _as_strict_float64_nd(y, "y", ndim=1)
        aid_a = _as_strict_signed_int64_1d(aid, "aid")
        n_rows = int(pred_a.shape[0])
        if y_a.shape[0] != n_rows or aid_a.shape[0] != n_rows:
            raise ValueError(
                f"Length mismatch: pred={n_rows}, y={y_a.shape[0]}, aid={aid_a.shape[0]}"
            )

        # Fail-closed Mode A < 2024 seal check on BOTH `day` AND `maturity_day` (signed int64!)
        eff_horizon_days = _require_strict_int(
            label_horizon_days, "label_horizon_days", min_value=0
        )
        day_a: np.ndarray | None = None
        if day is not None:
            day_a = _as_strict_signed_int64_1d(day, "day")
            if day_a.shape[0] != n_rows:
                raise ValueError(f"day length {day_a.shape[0]} != n_rows {n_rows}")
            if (
                self.enforce_mode_a_seal
                and mode == DataMode.MODE_A_PRE2024
                and day_a.size > 0
                and int(np.max(day_a)) >= _SEAL_EPOCH_DAY
            ):
                raise SealViolationError(
                    f"MODE_A_PRE2024 seal violation: max(day)={int(np.max(day_a))} "
                    f">= {_SEAL_EPOCH_DAY}"
                )
            if (
                self.enforce_mode_a_seal
                and mode == DataMode.MODE_A_PRE2024
                and day_a.size > 0
                and eff_horizon_days > 0
                and (int(np.max(day_a)) + eff_horizon_days) >= _SEAL_EPOCH_DAY
            ):
                raise SealViolationError(
                    f"MODE_A_PRE2024 maturity seal violation: max(day)+label_horizon_days="
                    f"{int(np.max(day_a)) + eff_horizon_days} >= {_SEAL_EPOCH_DAY}"
                )
        if maturity_day is not None:
            mat_day_a = _as_strict_signed_int64_1d(maturity_day, "maturity_day")
            if mat_day_a.shape[0] != n_rows:
                raise ValueError(f"maturity_day length {mat_day_a.shape[0]} != n_rows {n_rows}")
            if day_a is not None and mat_day_a.size > 0 and bool(np.any(mat_day_a < day_a)):
                raise ValueError("maturity_day must be >= decision day for every row")
            if (
                self.enforce_mode_a_seal
                and mode == DataMode.MODE_A_PRE2024
                and mat_day_a.size > 0
                and int(np.max(mat_day_a)) >= _SEAL_EPOCH_DAY
            ):
                raise SealViolationError(
                    f"MODE_A_PRE2024 maturity seal violation: max(maturity_day)="
                    f"{int(np.max(mat_day_a))} >= {_SEAL_EPOCH_DAY}"
                )

        # Enforce #1934 pure IEEE FP32/FP64 & shape contracts on ALL optional numeric inputs
        # upfront — BEFORE EMPTY_PANEL or NON_FINITE_PRED_INPUT early returns!
        vol_a = (
            np.full(n_rows, 0.02, dtype=np.float64)
            if vol is None
            else _as_strict_float64_nd(vol, "vol", ndim=1)
        )
        adv_a = (
            np.full(n_rows, 1e7, dtype=np.float64)
            if adv is None
            else _as_strict_float64_nd(adv, "adv", ndim=1)
        )
        if vol_a.shape[0] != n_rows or adv_a.shape[0] != n_rows:
            raise ValueError("vol/adv length mismatch vs pred")

        exp_a: np.ndarray | None = None
        if exp is not None:
            exp_a = _as_strict_float64_nd(exp, "exp", ndim=2)
            if exp_a.shape[0] != n_rows:
                raise ValueError(f"exp must be 2-D ({n_rows}, K), got {exp_a.shape}")

        if quantile_levels is not None:
            _as_strict_float64_nd(quantile_levels, "quantile_levels", ndim=1)

        q_can: np.ndarray | None = None
        q_levels_can: tuple[float, ...] | None = None
        if q is not None:
            q_strict = _as_strict_float64_nd(q, "q", ndim=2)
            if quantile_levels is None:
                raise ValueError(
                    "quantile_levels metadata is required when q is supplied (fail-closed)"
                )
            q_can, q_levels_can = _resolve_canonical_quantiles_9_or_19(q_strict, quantile_levels)
            if q_can.shape[0] != n_rows:
                raise ValueError(f"q length {q_can.shape[0]} != n_rows {n_rows}")

        prob_strict_in: np.ndarray | None = None
        if prob_up is not None:
            prob_strict_in = _as_strict_float64_nd(prob_up, "prob_up", ndim=1)
            if prob_strict_in.shape[0] != n_rows:
                raise ValueError(f"prob_up length {prob_strict_in.shape[0]} != n_rows {n_rows}")

        w_in_a: np.ndarray | None = None
        if weights is not None:
            w_in_a = _as_strict_float64_nd(weights, "weights", ndim=1)
            if w_in_a.shape[0] != n_rows:
                raise ValueError(f"weights length {w_in_a.shape[0]} != n_rows {n_rows}")
            if not np.all(np.isfinite(w_in_a)):
                raise ValueError("weights contains non-finite values")

        p_ruin_a: np.ndarray | None = None
        if p_ruin is not None:
            p_ruin_a = _as_strict_float64_nd(p_ruin, "p_ruin", ndim=1)
            if p_ruin_a.shape[0] != n_rows:
                raise ValueError(f"p_ruin length {p_ruin_a.shape[0]} != n_rows {n_rows}")
            if not np.all(np.isfinite(p_ruin_a)) or bool(
                np.any((p_ruin_a < 0.0) | (p_ruin_a > 1.0))
            ):
                raise ValueError("p_ruin must be finite in [0, 1]")

        rrec_checked = _validate_ruin_recovery_factor(ruin_recovery_factor, n_rows)
        if precomputed_net_returns is not None:
            for pre_k, pre_v in precomputed_net_returns.items():
                _as_strict_float64_nd(pre_v, f"precomputed_net_returns[{pre_k!r}]", ndim=1)

        # Empty panel -> every single one of the 45 metrics returns explicit EMPTY_PANEL na_reason
        if n_rows == 0 and len(bounds) == 0:
            return {
                name: _make_record(name, None, n_obs=0, na_reason="EMPTY_PANEL")
                for name in CANONICAL_45_METRIC_NAMES
            }

        # Validate exhaustive, contiguous, strictly non-empty session bounds
        bounds_l = _validate_bounds_1d(bounds, n_rows)

        # Validate per-session asset uniqueness & monotonic constant session dates
        prev_day: int | None = None
        for idx_b, (lo, hi) in enumerate(bounds_l):
            seg_aid = aid_a[lo:hi]
            if int(np.unique(seg_aid).size) != (hi - lo):
                raise ValueError(f"DUPLICATE_ASSET_ID_IN_SESSION at bounds[{idx_b}]={(lo, hi)}")
            if day_a is not None:
                seg_d = day_a[lo:hi]
                d0 = int(seg_d[0])
                if bool(np.any(seg_d != d0)):
                    raise ValueError(f"NON_CONSTANT_DAY_IN_SESSION at bounds[{idx_b}]={(lo, hi)}")
                if prev_day is not None and d0 < prev_day:
                    raise ValueError(
                        f"NON_MONOTONIC_SESSION_DAY at bounds[{idx_b}]: day={d0} < prev={prev_day}"
                    )
                prev_day = d0

        tv_mask = (
            validate_bool_mask(target_valid, n_rows, name="target_valid")
            if target_valid is not None
            else None
        )
        # Check non-finite values on decision-time predictions and valid targets (fail-closed:
        # never silently drop corrupt NaN/Inf rows and pretend the panel is clean!)
        valid_base = np.ones(n_rows, dtype=bool) if tv_mask is None else tv_mask.copy()
        pred_nonfinite = bool(np.any(~np.isfinite(pred_a)))
        valid_y_nonfinite = bool(np.any(valid_base & (~np.isfinite(y_a))))
        if pred_nonfinite or valid_y_nonfinite:
            reason = "NON_FINITE_PRED_INPUT" if pred_nonfinite else "NON_FINITE_VALID_TARGET_INPUT"
            return {
                name: _make_record(name, None, n_obs=int(np.sum(valid_base)), na_reason=reason)
                for name in CANONICAL_45_METRIC_NAMES
            }
        scored_mask = valid_base

        if prob_strict_in is not None:
            prob_a = validate_probabilities(prob_strict_in, context="v15_45metrics prob_up")
        else:
            prob_a = _scale_safe_causal_prob_fallback(pred_a, bounds_l)

        # Portfolio series
        port = self._compute_portfolio_series(
            pred=pred_a,
            y=y_a,
            vol=vol_a,
            adv=adv_a,
            aid=aid_a,
            bounds=bounds_l,
            market_short=mkt_short,
            day=day_a,
            is_crypto=is_crypto,
            investable=investable,
            target_valid=scored_mask,
            weights=w_in_a,
            allow_short_fallback=allow_short_b,
            limit_locked_open=limit_locked_open,
        )
        pre_keys: frozenset[str] = frozenset()
        if precomputed_net_returns is not None:
            allowed_pre = frozenset(
                {"net_1x", "net_2x", "net_3x", "turnover", "mkt_ret", "cost_1x"}
            )
            unknown_pre = set(precomputed_net_returns.keys()) - allowed_pre
            if unknown_pre:
                raise ValueError(
                    f"Unknown precomputed_net_returns keys {sorted(unknown_pre)}; "
                    f"allowed: {sorted(allowed_pre)}"
                )
            n_sess_exp = len(bounds_l)
            pre_keys = frozenset(precomputed_net_returns.keys())
            for rk, rval in precomputed_net_returns.items():
                arr_pre = _as_strict_float64_nd(rval, f"precomputed_net_returns[{rk!r}]", ndim=1)
                if arr_pre.shape[0] != n_sess_exp:
                    raise ValueError(
                        f"precomputed_net_returns[{rk!r}] length {arr_pre.shape[0]} "
                        f"!= n_sessions {n_sess_exp}"
                    )
                if not np.all(np.isfinite(arr_pre)):
                    raise ValueError(f"precomputed_net_returns[{rk!r}] contains non-finite values")
                if rk in ("turnover", "cost_1x") and bool(np.any(arr_pre < 0.0)):
                    raise ValueError(f"precomputed_net_returns[{rk!r}] cannot be negative")
                port[rk] = arr_pre
            # If caller overrode cost_1x WITHOUT overriding net_1x/2x/3x, recompute net curves
            # from gross - k*cost_1x so Group D and Group E VaR05 stay 100% mutually coherent!
            if "cost_1x" in pre_keys and "net_1x" not in pre_keys:
                with np.errstate(over="ignore", invalid="ignore"):
                    port["net_1x"] = port["gross"] - port["cost_1x"]
                    if "net_2x" not in pre_keys:
                        port["net_2x"] = port["gross"] - 2.0 * port["cost_1x"]
                    if "net_3x" not in pre_keys:
                        port["net_3x"] = port["gross"] - 3.0 * port["cost_1x"]

        p_v = pred_a[scored_mask]
        y_v = y_a[scored_mask]
        pr_v = prob_a[scored_mask]
        n_obs = int(y_v.size)

        out: dict[str, MetricEvaluationRecord] = {}

        # If zero valid rows survive
        if n_obs == 0:
            for name in CANONICAL_45_METRIC_NAMES:
                out[name] = _make_record(name, None, n_obs=0, na_reason="ZERO_VALID_TARGET_ROWS")
            return out

        # ===================================================================
        # GROUP A: POINT ERROR (6)
        # ===================================================================
        sess_mae_arr = port["sess_mae"]
        sess_mae_fin = sess_mae_arr[np.isfinite(sess_mae_arr)]
        sess_mae_val = _safe_mean_fp64(sess_mae_fin) if sess_mae_fin.size > 0 else None
        out["session_mae"] = _make_record(
            "session_mae",
            sess_mae_val,
            n_obs=int(sess_mae_fin.size),
            na_reason=None if sess_mae_val is not None else "NO_FINITE_SESSION_MAE",
        )

        pooled_mae_val = _safe_diff_abs_mean_fp64(p_v, y_v)
        out["pooled_mae"] = _make_record(
            "pooled_mae",
            pooled_mae_val,
            n_obs=n_obs,
            na_reason=None if pooled_mae_val is not None else "FP64_OVERFLOW_POOLED_MAE",
        )

        rmse_val, mse_val, mse_na = _safe_rms_diff_fp64(p_v, y_v)
        out["rmse"] = _make_record(
            "rmse",
            rmse_val,
            n_obs=n_obs,
            na_reason=None if rmse_val is not None else "FP64_OVERFLOW_RMSE",
        )
        out["mse"] = _make_record(
            "mse",
            mse_val,
            n_obs=n_obs,
            na_reason=mse_na,
        )

        # Scale-invariant OOS R^2 vs 0 benchmark: 1 - sum((p-y)^2) / sum(y^2)
        mx_y, exp_y = _dyadic_max_exp(y_v)
        if mx_y == 0.0:
            out["oos_r2"] = _make_record(
                "oos_r2", None, n_obs=n_obs, na_reason="ZERO_TARGET_ENERGY_UNDEFINED_OOS_R2"
            )
        else:
            res_d = _safe_diff_scaled_fp64(p_v, y_v)
            if res_d is None:
                out["oos_r2"] = _make_record(
                    "oos_r2", None, n_obs=n_obs, na_reason="FP64_OVERFLOW_OOS_R2"
                )
            else:
                e_sc, exp_e = res_d
                y_sy = _ldexp_array(y_v, -exp_y)
                ss_res_m = math.fsum((e_sc * e_sc).tolist())
                ss_tot_m = math.fsum((y_sy * y_sy).tolist())
                if ss_tot_m <= 0.0:
                    out["oos_r2"] = _make_record(
                        "oos_r2",
                        None,
                        n_obs=n_obs,
                        na_reason="ZERO_TARGET_ENERGY_UNDEFINED_OOS_R2",
                    )
                elif ss_res_m == 0.0:
                    out["oos_r2"] = _make_record("oos_r2", 1.0, n_obs=n_obs)
                else:
                    ratio_v = _ldexp_scalar(ss_res_m / ss_tot_m, 2 * (exp_e - exp_y))
                    r2_val: float | None = (
                        1.0 - ratio_v
                        if (ratio_v is not None and math.isfinite(1.0 - ratio_v))
                        else None
                    )
                    out["oos_r2"] = _make_record(
                        "oos_r2",
                        r2_val,
                        n_obs=n_obs,
                        na_reason=None if r2_val is not None else "FP64_OVERFLOW_OOS_R2",
                    )

        # Scale-invariant causal lag-1 per-asset MASE
        last_y: dict[int, float] = {}
        naive_a: list[float] = []
        naive_b: list[float] = []
        for lo, hi in bounds_l:
            for idx_r in range(lo, hi):
                if not scored_mask[idx_r]:
                    continue
                k_aid = int(aid_a[idx_r])
                yv = float(y_a[idx_r])
                if k_aid in last_y:
                    naive_a.append(yv)
                    naive_b.append(last_y[k_aid])
                last_y[k_aid] = yv
        if naive_a:
            na_arr = np.asarray(naive_a, dtype=np.float64)
            nb_arr = np.asarray(naive_b, dtype=np.float64)
            # Separate mixed-scale-safe diffs for model error and naive lag-1 error!
            res_m = _safe_diff_scaled_fp64(p_v, y_v)
            res_n = _safe_diff_scaled_fp64(na_arr, nb_arr)
            if res_m is None or res_n is None:
                out["mase"] = _make_record(
                    "mase", None, n_obs=len(naive_a), na_reason="NON_FINITE_MASE_INPUT"
                )
            else:
                dm_sc, exp_dm = res_m
                dn_sc, exp_dn = res_n
                mae_m_sc = math.fsum(np.abs(dm_sc).tolist()) / float(n_obs)
                mae_n_sc = math.fsum(np.abs(dn_sc).tolist()) / float(len(naive_a))
                if mae_n_sc <= 0.0:
                    out["mase"] = _make_record(
                        "mase",
                        None,
                        n_obs=len(naive_a),
                        na_reason="CONSTANT_ASSET_TARGET_ZERO_LAG1_ERROR",
                    )
                else:
                    mase_val = _ldexp_scalar(mae_m_sc / mae_n_sc, exp_dm - exp_dn)
                    out["mase"] = _make_record(
                        "mase",
                        mase_val,
                        n_obs=len(naive_a),
                        na_reason=None if mase_val is not None else "FP64_OVERFLOW_MASE",
                    )
        else:
            # Fallback to zero-persistence denominator when single session (matches v12:538)
            mx_m, exp_m = _dyadic_max_exp(p_v, y_v)
            if mx_m == 0.0:
                out["mase"] = _make_record(
                    "mase", None, n_obs=n_obs, na_reason="ZERO_NAIVE_ERROR_UNDEFINED_MASE"
                )
            else:
                mae_m_sc = math.fsum(
                    np.abs(_ldexp_array(p_v, -exp_m) - _ldexp_array(y_v, -exp_m)).tolist()
                ) / float(n_obs)
                mae_z_sc = math.fsum(np.abs(_ldexp_array(y_v, -exp_m)).tolist()) / float(n_obs)
                if mae_z_sc <= 0.0:
                    out["mase"] = _make_record(
                        "mase", None, n_obs=n_obs, na_reason="ZERO_TARGET_UNDEFINED_MASE"
                    )
                else:
                    out["mase"] = _make_record("mase", mae_m_sc / mae_z_sc, n_obs=n_obs)

        # ===================================================================
        # GROUP B: CLASSIFICATION & CALIBRATION (11)
        # ===================================================================
        yb = (y_v > 0.0).astype(np.int64)
        pb = (p_v > 0.0).astype(np.int64)
        tp = int(np.sum((pb == 1) & (yb == 1)))
        fp = int(np.sum((pb == 1) & (yb == 0)))
        tn = int(np.sum((pb == 0) & (yb == 0)))
        fn_c = int(np.sum((pb == 0) & (yb == 1)))
        n_pos_y = tp + fn_c
        n_neg_y = tn + fp

        out["directional_accuracy"] = _make_record(
            "directional_accuracy", float(tp + tn) / float(n_obs), n_obs=n_obs
        )
        out["precision"] = (
            _make_record("precision", float(tp) / float(tp + fp), n_obs=tp + fp)
            if (tp + fp) > 0
            else _make_record(
                "precision",
                None,
                n_obs=0,
                na_reason="ZERO_POSITIVE_PREDICTIONS_UNDEFINED_PRECISION",
            )
        )
        out["recall"] = (
            _make_record("recall", float(tp) / float(n_pos_y), n_obs=n_pos_y)
            if n_pos_y > 0
            else _make_record(
                "recall", None, n_obs=0, na_reason="ZERO_POSITIVE_TARGETS_UNDEFINED_RECALL"
            )
        )
        f1_pos_den = 2 * tp + fp + fn_c
        f1_pos = float(2 * tp) / float(f1_pos_den) if f1_pos_den > 0 else None
        out["f1_score"] = (
            _make_record("f1_score", f1_pos, n_obs=n_obs)
            if f1_pos is not None
            else _make_record("f1_score", None, n_obs=n_obs, na_reason="ZERO_POSITIVES_TP_FP_FN")
        )

        f1_neg_den = 2 * tn + fp + fn_c
        f1_neg = float(2 * tn) / float(f1_neg_den) if f1_neg_den > 0 else None
        if n_pos_y > 0 and n_neg_y > 0 and f1_pos is not None and f1_neg is not None:
            out["macro_f1"] = _make_record("macro_f1", 0.5 * (f1_pos + f1_neg), n_obs=n_obs)
        else:
            out["macro_f1"] = _make_record(
                "macro_f1", None, n_obs=n_obs, na_reason="SINGLE_CLASS_TARGET_UNDEFINED_MACRO_F1"
            )

        if n_pos_y > 0 and n_neg_y > 0:
            tpr = float(tp) / float(n_pos_y)
            tnr = float(tn) / float(n_neg_y)
            out["balanced_accuracy"] = _make_record(
                "balanced_accuracy", 0.5 * (tpr + tnr), n_obs=n_obs
            )
        else:
            out["balanced_accuracy"] = _make_record(
                "balanced_accuracy",
                None,
                n_obs=n_obs,
                na_reason="SINGLE_CLASS_TARGET_UNDEFINED_BALANCED_ACCURACY",
            )

        # Exact arbitrary-precision integer product before sqrt for MCC
        mcc_den_sq_int = (tp + fp) * (tp + fn_c) * (tn + fp) * (tn + fn_c)
        if mcc_den_sq_int > 0:
            mcc_num = tp * tn - fp * fn_c
            mcc_val = float(mcc_num) / math.sqrt(float(mcc_den_sq_int))
            out["mcc"] = _make_record("mcc", max(-1.0, min(1.0, mcc_val)), n_obs=n_obs)
        else:
            out["mcc"] = _make_record(
                "mcc", None, n_obs=n_obs, na_reason="DEGENERATE_CONFUSION_MARGINAL_UNDEFINED_MCC"
            )

        pr_clip = np.clip(pr_v, 1e-6, 1.0 - 1e-6)
        auc_val, auc_na = _exact_auc_roc_or_none(pr_clip, yb)
        out["auc_roc"] = _make_record("auc_roc", auc_val, n_obs=n_obs, na_reason=auc_na)

        yb_f = yb.astype(np.float64)
        ll_terms = -(yb_f * np.log(pr_clip) + (1.0 - yb_f) * np.log(1.0 - pr_clip))
        out["log_loss"] = _make_record(
            "log_loss", math.fsum(ll_terms.tolist()) / float(n_obs), n_obs=n_obs
        )
        brier_terms = (pr_clip - yb_f) ** 2
        out["brier_score"] = _make_record(
            "brier_score", math.fsum(brier_terms.tolist()) / float(n_obs), n_obs=n_obs
        )

        bins = np.clip((pr_clip * 10.0).astype(np.int64), 0, 9)
        ece_acc = 0.0
        for bi in range(10):
            m = bins == bi
            cnt_b = int(np.sum(m))
            if cnt_b > 0:
                gap = abs(
                    (math.fsum(pr_clip[m].tolist()) / float(cnt_b))
                    - (math.fsum(yb_f[m].tolist()) / float(cnt_b))
                )
                ece_acc += (float(cnt_b) / float(n_obs)) * gap
        out["ece"] = _make_record("ece", ece_acc, n_obs=n_obs)

        # ===================================================================
        # GROUP C: CROSS-SECTIONAL ALPHA (4)
        # ===================================================================
        ic_fin = port["sess_ic"][np.isfinite(port["sess_ic"])]
        if ic_fin.size > 0:
            ic_mean = math.fsum(ic_fin.tolist()) / float(ic_fin.size)
            out["rank_ic"] = _make_record("rank_ic", ic_mean, n_obs=int(ic_fin.size))
            _, ic_sd, ic_flat = _safe_two_pass_mean_std_fp64(ic_fin, ddof=1)
            if ic_fin.size < 2:
                out["icir"] = _make_record(
                    "icir", None, n_obs=int(ic_fin.size), na_reason="INSUFFICIENT_IC_SESSIONS_LT_2"
                )
            elif ic_flat or ic_sd is None or ic_sd <= 0.0:
                out["icir"] = _make_record(
                    "icir", None, n_obs=int(ic_fin.size), na_reason="ZERO_IC_STD_UNDEFINED_ICIR"
                )
            else:
                out["icir"] = _make_record("icir", ic_mean / ic_sd, n_obs=int(ic_fin.size))
        else:
            out["rank_ic"] = _make_record(
                "rank_ic", None, n_obs=0, na_reason="NO_DEFINED_RANK_IC_SESSIONS"
            )
            out["icir"] = _make_record(
                "icir", None, n_obs=0, na_reason="NO_DEFINED_RANK_IC_SESSIONS"
            )

        if exp_a is not None:
            neut_ics: list[float] = []
            for lo, hi in bounds_l:
                if hi <= lo:
                    continue
                p_neut_s = _scale_safe_factor_neutralize_session(
                    pred_a[lo:hi], exp_a[lo:hi], ridge_lambda=1.0
                )
                vs = scored_mask[lo:hi]
                nic = _rank_ic_exact_fp64(
                    p_neut_s[vs], y_a[lo:hi][vs], min_assets=self.min_assets_rank_ic
                )
                if nic is not None:
                    neut_ics.append(nic)
            if neut_ics:
                out["neutralized_ic"] = _make_record(
                    "neutralized_ic",
                    math.fsum(neut_ics) / float(len(neut_ics)),
                    n_obs=len(neut_ics),
                )
            else:
                out["neutralized_ic"] = _make_record(
                    "neutralized_ic", None, n_obs=0, na_reason="NO_DEFINED_NEUTRALIZED_IC_SESSIONS"
                )
        elif not self.require_factor_exposures_for_neutralized_ic:
            # Explicit legacy compatibility mode if caller opts in
            out["neutralized_ic"] = _make_record(
                "neutralized_ic",
                out["rank_ic"].value,
                n_obs=out["rank_ic"].n_obs,
                na_reason=out["rank_ic"].na_reason,
            )
        else:
            out["neutralized_ic"] = _make_record(
                "neutralized_ic", None, n_obs=0, na_reason="NO_FACTOR_EXPOSURES_SUPPLIED"
            )

        topq_fin = port["sess_topq"][np.isfinite(port["sess_topq"])]
        if topq_fin.size > 0:
            tq_mean = _safe_mean_fp64(topq_fin)
            tq_bps = (
                None
                if tq_mean is None
                else (tq_mean * 1e4 if math.isfinite(tq_mean * 1e4) else None)
            )
            out["top_quintile_spread_bps"] = _make_record(
                "top_quintile_spread_bps",
                tq_bps,
                n_obs=int(topq_fin.size),
                na_reason=None if tq_bps is not None else "FP64_OVERFLOW_TOP_QUINTILE_SPREAD",
            )
        else:
            out["top_quintile_spread_bps"] = _make_record(
                "top_quintile_spread_bps",
                None,
                n_obs=0,
                na_reason="INSUFFICIENT_ASSETS_FOR_QUINTILE_SPREAD",
            )

        # ===================================================================
        # GROUP D: ECONOMICS & RISK (14)
        # ===================================================================
        r1 = port["net_1x"]
        r2 = port["net_2x"]
        r3 = port["net_3x"]
        r_mkt = port["mkt_ret"]
        to_arr = port["turnover"]
        n_r = int(r1.size)

        net1_overridden = "net_1x" in pre_keys
        for key_sr, rk_sr, arr_sr in (
            ("sharpe_1x", "net_1x", r1),
            ("sharpe_2x", "net_2x", r2),
            ("sharpe_3x", "net_3x", r3),
        ):
            # Refuse silently leaving proxy sharpe_2x/3x active when net_1x was externally
            # overridden without supplying the matching net_2x/net_3x series!
            if net1_overridden and rk_sr != "net_1x" and rk_sr not in pre_keys:
                out[key_sr] = _make_record(
                    key_sr,
                    None,
                    n_obs=0,
                    na_reason=f"PRECOMPUTED_NET_1X_WITHOUT_{rk_sr.upper()}",
                )
            else:
                sr_v, sr_na = _safe_sharpe_fp64(arr_sr, periods_per_year=ppy)
                out[key_sr] = _make_record(key_sr, sr_v, n_obs=n_r, na_reason=sr_na)

        if n_r == 0 or not np.all(np.isfinite(r1)):
            for dk in (
                "max_drawdown",
                "cagr",
                "sortino",
                "win_rate",
                "expectancy_bps",
                "calmar",
                "profit_factor",
                "turnover",
                "net_return_ann",
                "jensens_alpha_ann",
                "cvar_95",
            ):
                out[dk] = _make_record(
                    dk, None, n_obs=n_r, na_reason="NON_FINITE_OR_EMPTY_NET_RETURNS"
                )
        else:
            ws = wealth_curve_stats(r1, ppy)
            mdd_comp = float(ws["max_drawdown"])
            cagr_raw = float(ws["cagr"])
            out["max_drawdown"] = _make_record("max_drawdown", mdd_comp, n_obs=n_r)
            if math.isfinite(cagr_raw):
                out["cagr"] = _make_record("cagr", cagr_raw, n_obs=n_r)
            else:
                out["cagr"] = _make_record(
                    "cagr", None, n_obs=n_r, na_reason="FP64_OVERFLOW_COMPOUNDED_CAGR"
                )

            sort_v, sort_na = _safe_sortino_fp64(r1, periods_per_year=ppy)
            out["sortino"] = _make_record("sortino", sort_v, n_obs=n_r, na_reason=sort_na)

            pos_m = r1 > 0.0
            neg_m = r1 < 0.0
            out["win_rate"] = _make_record("win_rate", float(np.sum(pos_m)) / float(n_r), n_obs=n_r)
            mean_r1 = _safe_mean_fp64(r1)
            exp_bps = (
                mean_r1 * 1e4 if (mean_r1 is not None and math.isfinite(mean_r1 * 1e4)) else None
            )
            out["expectancy_bps"] = _make_record(
                "expectancy_bps",
                exp_bps,
                n_obs=n_r,
                na_reason=None if exp_bps is not None else "FP64_OVERFLOW_EXPECTANCY_BPS",
            )

            if mdd_comp > 0.0 and math.isfinite(cagr_raw):
                calmar_val = cagr_raw / mdd_comp
                out["calmar"] = _make_record(
                    "calmar",
                    calmar_val if math.isfinite(calmar_val) else None,
                    n_obs=n_r,
                    na_reason=None if math.isfinite(calmar_val) else "FP64_OVERFLOW_CALMAR",
                )
            elif mdd_comp <= 0.0:
                out["calmar"] = _make_record(
                    "calmar", None, n_obs=n_r, na_reason="ZERO_MAX_DRAWDOWN_UNDEFINED_CALMAR"
                )
            else:
                out["calmar"] = _make_record(
                    "calmar", None, n_obs=n_r, na_reason="NON_FINITE_CAGR_UNDEFINED_CALMAR"
                )

            # Scale-safe Profit Factor = sum(r>0) / sum(|r<0|) with separate (exp_pos, exp_neg)
            # so mixed-scale `[1e200, -1e-150]` NEVER flushes `-1e-150` to `0.0`!
            if np.any(neg_m):
                neg_vals = np.abs(r1[neg_m])
                mx_neg, exp_neg = _dyadic_max_exp(neg_vals)
                if mx_neg <= 0.0 or not math.isfinite(mx_neg):
                    out["profit_factor"] = _make_record(
                        "profit_factor",
                        None,
                        n_obs=n_r,
                        na_reason="ZERO_LOSING_SESSIONS_UNDEFINED_PROFIT_FACTOR",
                    )
                elif not np.any(pos_m):
                    out["profit_factor"] = _make_record("profit_factor", 0.0, n_obs=n_r)
                else:
                    pos_vals = r1[pos_m]
                    mx_pos, exp_pos = _dyadic_max_exp(pos_vals)
                    sum_pos_sc = math.fsum(_ldexp_array(pos_vals, -exp_pos).tolist())
                    sum_neg_sc = math.fsum(_ldexp_array(neg_vals, -exp_neg).tolist())
                    pf_val = _ldexp_scalar(sum_pos_sc / sum_neg_sc, exp_pos - exp_neg)
                    out["profit_factor"] = _make_record(
                        "profit_factor",
                        pf_val,
                        n_obs=n_r,
                        na_reason=None if pf_val is not None else "FP64_OVERFLOW_PROFIT_FACTOR",
                    )
            else:
                out["profit_factor"] = _make_record(
                    "profit_factor",
                    None,
                    n_obs=n_r,
                    na_reason="ZERO_LOSING_SESSIONS_UNDEFINED_PROFIT_FACTOR",
                )

            to_mean = _safe_mean_fp64(to_arr)
            out["turnover"] = _make_record(
                "turnover",
                to_mean,
                n_obs=int(to_arr.size),
                na_reason=None if to_mean is not None else "NON_FINITE_TURNOVER",
            )
            ann_r = (
                mean_r1 * ppy if (mean_r1 is not None and math.isfinite(mean_r1 * ppy)) else None
            )
            out["net_return_ann"] = _make_record(
                "net_return_ann",
                ann_r,
                n_obs=n_r,
                na_reason=None if ann_r is not None else "FP64_OVERFLOW_NET_RETURN_ANN",
            )

            # Scale-safe Jensen's Alpha OLS: r_p = alpha + beta * r_m + eps
            # Scaling r1 and r_mkt by SEPARATE exponents (exp_p, exp_m) ensures `2**exp_m`
            # cancels identically in `alpha_s = mr_p - beta_scaled * mr_m`, immune to mixed scales!
            if n_r < 2 or r_mkt.size != n_r or not np.all(np.isfinite(r_mkt)):
                out["jensens_alpha_ann"] = _make_record(
                    "jensens_alpha_ann",
                    None,
                    n_obs=n_r,
                    na_reason="INSUFFICIENT_OR_NONFINITE_SESSIONS_FOR_OLS",
                )
            else:
                mx_p, exp_p = _dyadic_max_exp(r1)
                mx_m, exp_m = _dyadic_max_exp(r_mkt)
                if mx_m == 0.0:
                    out["jensens_alpha_ann"] = _make_record(
                        "jensens_alpha_ann",
                        None,
                        n_obs=n_r,
                        na_reason="CONSTANT_MARKET_RETURN_UNIDENTIFIED_OLS",
                    )
                else:
                    rm_s = _ldexp_array(r_mkt, -exp_m)
                    mr_m = math.fsum(rm_s.tolist()) / float(n_r)
                    dm = rm_s - mr_m
                    var_m = math.fsum((dm * dm).tolist())
                    if var_m <= (_FLAT_EPS * max(float(np.max(np.abs(rm_s))), 1e-300)) ** 2 * n_r:
                        out["jensens_alpha_ann"] = _make_record(
                            "jensens_alpha_ann",
                            None,
                            n_obs=n_r,
                            na_reason="CONSTANT_MARKET_RETURN_UNIDENTIFIED_OLS",
                        )
                    elif mx_p == 0.0:
                        out["jensens_alpha_ann"] = _make_record("jensens_alpha_ann", 0.0, n_obs=n_r)
                    else:
                        rp_s = _ldexp_array(r1, -exp_p)
                        mr_p = math.fsum(rp_s.tolist()) / float(n_r)
                        dp = rp_s - mr_p
                        cov_pm = math.fsum((dp * dm).tolist())
                        beta_sc = cov_pm / var_m
                        alpha_s = mr_p - beta_sc * mr_m
                        alpha_d = _ldexp_scalar(alpha_s, exp_p)
                        alpha_ann = (
                            alpha_d * ppy
                            if (alpha_d is not None and math.isfinite(alpha_d * ppy))
                            else None
                        )
                        out["jensens_alpha_ann"] = _make_record(
                            "jensens_alpha_ann",
                            alpha_ann,
                            n_obs=n_r,
                            na_reason=None
                            if alpha_ann is not None
                            else "FP64_OVERFLOW_JENSENS_ALPHA",
                        )

            k_tail = max(1, int(math.ceil(0.05 * n_r)))
            cvar_val = _safe_mean_fp64(np.sort(r1)[:k_tail])
            out["cvar_95"] = _make_record(
                "cvar_95",
                cvar_val,
                n_obs=k_tail,
                na_reason=None if cvar_val is not None else "FP64_OVERFLOW_CVAR95",
            )

        # ===================================================================
        # GROUP E: UNCERTAINTY & TAIL BACKTESTING (10)
        # ===================================================================
        if q_can is None or q_levels_can is None:
            for ek in (
                "crps",
                "pinball_mean",
                "pinaw_80",
                "pinaw_90",
                "picp_80",
                "picp_90",
                "var05_rate",
                "var05_kupiec_p",
                "var05_christoffersen_p",
                "var05_cc_p",
            ):
                out[ek] = _make_record(ek, None, n_obs=0, na_reason="NO_QUANTILES_SUPPLIED")
        else:
            q_eval_all = q_can
            q_var_mu: np.ndarray | None = None
            q_var_sd: np.ndarray | None = None
            q_log_crossed = False
            var_active_mask = scored_mask | (port["w_all"] != 0.0)
            if q_is_log_surv_b and np.all(np.isfinite(q_can[scored_mask])):
                if bool(np.any(q_can[scored_mask][:, 1:] < q_can[scored_mask][:, :-1])):
                    q_log_crossed = True
                elif np.all(np.isfinite(q_can)) and not bool(np.any(q_can[:, 1:] < q_can[:, :-1])):
                    q_eval_all, q_var_mu, q_var_sd = (
                        invert_20atom_unconditional_simple_quantiles_fp64(
                            q_can,
                            p_ruin=p_ruin_a,
                            ruin_recovery_factor=rrec_checked,
                            quantile_levels=q_levels_can,
                        )
                    )
                else:
                    # Invert active rows (scored + risk-bearing) when unscored inactive rows are NaN
                    inv_rows = (
                        var_active_mask
                        if (
                            np.all(np.isfinite(q_can[var_active_mask]))
                            and not bool(
                                np.any(
                                    q_can[var_active_mask][:, 1:] < q_can[var_active_mask][:, :-1]
                                )
                            )
                        )
                        else scored_mask
                    )
                    q_sc_inv, mu_sc_inv, sd_sc_inv = (
                        invert_20atom_unconditional_simple_quantiles_fp64(
                            q_can[inv_rows],
                            p_ruin=None if p_ruin_a is None else p_ruin_a[inv_rows],
                            ruin_recovery_factor=(
                                rrec_checked
                                if isinstance(rrec_checked, float)
                                else rrec_checked[inv_rows]
                            ),
                            quantile_levels=q_levels_can,
                        )
                    )
                    q_eval_all = q_can.copy()
                    q_eval_all[inv_rows] = q_sc_inv
                    q_var_mu = np.full(n_rows, math.nan, dtype=np.float64)
                    q_var_sd = np.full(n_rows, math.nan, dtype=np.float64)
                    q_var_mu[inv_rows] = mu_sc_inv
                    q_var_sd[inv_rows] = sd_sc_inv

            q_v = q_eval_all[scored_mask]
            if q_log_crossed:
                for ek in (
                    "crps",
                    "pinball_mean",
                    "pinaw_80",
                    "pinaw_90",
                    "picp_80",
                    "picp_90",
                    "var05_rate",
                    "var05_kupiec_p",
                    "var05_christoffersen_p",
                    "var05_cc_p",
                ):
                    out[ek] = _make_record(
                        ek, None, n_obs=n_obs, na_reason="CROSSED_QUANTILE_LOG_SURVIVOR"
                    )
            elif not np.all(np.isfinite(q_v)):
                for ek in (
                    "crps",
                    "pinball_mean",
                    "pinaw_80",
                    "pinaw_90",
                    "picp_80",
                    "picp_90",
                    "var05_rate",
                    "var05_kupiec_p",
                    "var05_christoffersen_p",
                    "var05_cc_p",
                ):
                    out[ek] = _make_record(
                        ek, None, n_obs=n_obs, na_reason="NON_FINITE_QUANTILES_SUPPLIED"
                    )
            else:
                lv_list = list(q_levels_can)
                i05 = lv_list.index(0.05)
                i10 = lv_list.index(0.10)
                i50 = lv_list.index(0.50)
                i90 = lv_list.index(0.90)
                i95 = lv_list.index(0.95)
                tau = np.asarray(q_levels_can, dtype=np.float64)

                # Scale-safe Pinball & discrete CRPS (2 * mean pinball) immune to mixed-scale flush
                y_bcast = np.broadcast_to(y_v[:, None], q_v.shape).reshape(-1)
                res_qy = _safe_diff_scaled_fp64(y_bcast, q_v.reshape(-1))
                if res_qy is None:
                    pb_mean_val: float | None = None
                    crps_val: float | None = None
                else:
                    resid_flat, exp_qy = res_qy
                    resid_sc = resid_flat.reshape(q_v.shape)
                    pb_sc = np.maximum(tau[None, :] * resid_sc, (tau[None, :] - 1.0) * resid_sc)
                    w_q = compute_quantile_quadrature_weights(q_levels_can)
                    n_rows_q = float(pb_sc.shape[0])
                    col_means_sc = [
                        math.fsum(pb_sc[:, j].tolist()) / n_rows_q for j in range(pb_sc.shape[1])
                    ]
                    pb_m_sc = math.fsum(cm * float(w_q[j]) for j, cm in enumerate(col_means_sc))
                    pb_mean_val = _ldexp_scalar(pb_m_sc, exp_qy)
                    crps_val = _ldexp_scalar(2.0 * pb_m_sc, exp_qy)

                out["pinball_mean"] = _make_record(
                    "pinball_mean",
                    pb_mean_val,
                    n_obs=n_obs,
                    na_reason=None if pb_mean_val is not None else "FP64_OVERFLOW_PINBALL",
                )
                out["crps"] = _make_record(
                    "crps",
                    crps_val,
                    n_obs=n_obs,
                    na_reason=None if crps_val is not None else "FP64_OVERFLOW_CRPS",
                )

                # PICP on ISSUED quantiles (NEVER silently row-sorted!)
                q10, q90 = q_v[:, i10], q_v[:, i90]
                q05, q95 = q_v[:, i05], q_v[:, i95]
                out["picp_80"] = _make_record(
                    "picp_80", float(np.mean((y_v >= q10) & (y_v <= q90))), n_obs=n_obs
                )
                out["picp_90"] = _make_record(
                    "picp_90", float(np.mean((y_v >= q05) & (y_v <= q95))), n_obs=n_obs
                )

                # Scale-safe PINAW normalized by robust 1%-99% target span (separate y vs q scales!)
                mx_y_p, exp_y_p = _dyadic_max_exp(y_v)
                if mx_y_p == 0.0:
                    out["pinaw_80"] = _make_record(
                        "pinaw_80", None, n_obs=n_obs, na_reason="ZERO_TARGET_SPAN_UNDEFINED_PINAW"
                    )
                    out["pinaw_90"] = _make_record(
                        "pinaw_90", None, n_obs=n_obs, na_reason="ZERO_TARGET_SPAN_UNDEFINED_PINAW"
                    )
                else:
                    y_ny = _ldexp_array(y_v, -exp_y_p)
                    y_p01, y_p99 = np.quantile(y_ny, [0.01, 0.99])
                    y_span_m = float(y_p99 - y_p01)
                    if y_span_m <= 0.0 or not math.isfinite(y_span_m):
                        out["pinaw_80"] = _make_record(
                            "pinaw_80",
                            None,
                            n_obs=n_obs,
                            na_reason="ZERO_TARGET_SPAN_UNDEFINED_PINAW",
                        )
                        out["pinaw_90"] = _make_record(
                            "pinaw_90",
                            None,
                            n_obs=n_obs,
                            na_reason="ZERO_TARGET_SPAN_UNDEFINED_PINAW",
                        )
                    else:
                        for p_name, q_lo_c, q_hi_c, cr_reason in (
                            ("pinaw_80", q10, q90, "CROSSED_QUANTILE_INTERVAL_80"),
                            ("pinaw_90", q05, q95, "CROSSED_QUANTILE_INTERVAL_90"),
                        ):
                            if bool(np.any(q_hi_c < q_lo_c)):
                                out[p_name] = _make_record(
                                    p_name, None, n_obs=n_obs, na_reason=cr_reason
                                )
                            else:
                                res_w = _safe_diff_scaled_fp64(q_hi_c, q_lo_c)
                                if res_w is None:
                                    out[p_name] = _make_record(
                                        p_name,
                                        None,
                                        n_obs=n_obs,
                                        na_reason="FP64_OVERFLOW_PINAW",
                                    )
                                else:
                                    w_sc, w_exp = res_w
                                    w_mean_m = math.fsum(w_sc.tolist()) / float(n_obs)
                                    p_val = (
                                        0.0
                                        if w_mean_m == 0.0
                                        else _ldexp_scalar(w_mean_m / y_span_m, w_exp - exp_y_p)
                                    )
                                    out[p_name] = _make_record(
                                        p_name,
                                        p_val,
                                        n_obs=n_obs,
                                        na_reason=None
                                        if p_val is not None
                                        else "FP64_OVERFLOW_PINAW",
                                    )

                # Portfolio VaR05 backtest (Kupiec POF, Christoffersen IND & CC — unrounded FP64)
                eff_var_mode = (
                    "causal_corr_ewma"
                    if (var_cov_mode == "auto" and (exp_a is None or exp_a.shape[1] < 5))
                    else var_cov_mode
                )
                y_score_all = np.where(scored_mask, np.nan_to_num(y_a, nan=0.0), 0.0)
                if q_var_mu is not None and q_var_sd is not None:
                    with np.errstate(over="ignore", invalid="ignore"):
                        q05_src = q_var_mu - _Z_NORM_95 * q_var_sd
                        q50_src = q_var_mu
                        q95_src = q_var_mu + _Z_NORM_95 * q_var_sd
                else:
                    q05_src = q_eval_all[:, i05]
                    q50_src = q_eval_all[:, i50]
                    q95_src = q_eval_all[:, i95]

                # Check finiteness strictly on active rows (scored OR risk-bearing w_all != 0),
                # so unscored non-investable NaN rows never kill VaR05 for valid rows!
                active_q_fin = (
                    bool(np.all(np.isfinite(q05_src[var_active_mask])))
                    and bool(np.all(np.isfinite(q50_src[var_active_mask])))
                    and bool(np.all(np.isfinite(q95_src[var_active_mask])))
                )
                w_all_raw = port["w_all"]
                c_all_raw = port["cost_1x"]
                wc_fin = bool(np.all(np.isfinite(w_all_raw))) and bool(
                    np.all(np.isfinite(c_all_raw))
                )
                if net1_overridden:
                    for vk in (
                        "var05_rate",
                        "var05_kupiec_p",
                        "var05_christoffersen_p",
                        "var05_cc_p",
                    ):
                        out[vk] = _make_record(
                            vk,
                            None,
                            n_obs=0,
                            na_reason="PRECOMPUTED_NET_RETURNS_OVERRIDE_UNALIGNED_VAR05",
                        )
                elif not active_q_fin or not wc_fin:
                    for vk in (
                        "var05_rate",
                        "var05_kupiec_p",
                        "var05_christoffersen_p",
                        "var05_cc_p",
                    ):
                        out[vk] = _make_record(
                            vk, None, n_obs=0, na_reason="NON_FINITE_VAR05_INPUTS"
                        )
                else:
                    q05_clean = np.where(var_active_mask, q05_src, 0.0)
                    q50_clean = np.where(var_active_mask, q50_src, 0.0)
                    q95_clean = np.where(var_active_mask, q95_src, 0.0)
                    # SEPARATE dyadic rescaling of weights (`exp_w`) vs asset returns/quantiles
                    # (`exp_yq`), shifting `cost_1x` by exact `w_shift + y_shift`! Preserves exact
                    # mathematical VaR05 invariance across `|w| in [2**-500, 1e200]` in ALL 4
                    # covariance modes while preserving bit-identical legacy V12 parity on O(1)!
                    mx_w, exp_w = _dyadic_max_exp(w_all_raw)
                    mx_yq, exp_yq = _dyadic_max_exp(y_score_all, q05_clean, q50_clean, q95_clean)
                    w_shift = -exp_w if (mx_w > 0.0 and (exp_w > 10 or exp_w < -10)) else 0
                    y_shift = -exp_yq if (mx_yq > 0.0 and (exp_yq > 10 or exp_yq < -12)) else 0
                    c_shift = w_shift + y_shift
                    mx_c, exp_c = _dyadic_max_exp(c_all_raw)
                    if mx_c > 0.0 and (exp_c + c_shift) > 80:
                        for vk in (
                            "var05_rate",
                            "var05_kupiec_p",
                            "var05_christoffersen_p",
                            "var05_cc_p",
                        ):
                            out[vk] = _make_record(
                                vk,
                                None,
                                n_obs=0,
                                na_reason="FP64_OVERFLOW_VAR05_COST_SCALE_RATIO",
                            )
                    else:
                        w_bt = _ldexp_array(w_all_raw, w_shift) if w_shift != 0 else w_all_raw
                        if y_shift != 0:
                            y_bt = _ldexp_array(y_score_all, y_shift)
                            q05_bt = _ldexp_array(q05_clean, y_shift)
                            q50_bt = _ldexp_array(q50_clean, y_shift)
                            q95_bt = _ldexp_array(q95_clean, y_shift)
                        else:
                            y_bt = y_score_all
                            q05_bt = q05_clean
                            q50_bt = q50_clean
                            q95_bt = q95_clean
                        c_bt = _ldexp_array(c_all_raw, c_shift) if c_shift != 0 else c_all_raw
                        # Per-column dyadic prescaling of non-O(1) exposure columns (`exp > 12` or
                        # `exp < -4`) eliminates the `granular_evaluator.py:1145`
                        # `1e-4*max(tr/k, 1.0)` ridge floor cliff on `2**-20..2**-45` AND `1e200`
                        # LinAlgError while preserving bit-identical legacy V12 parity on O(1)!
                        exp_bt: np.ndarray | None = exp_a
                        if exp_a is not None:
                            exp_bt_copy: np.ndarray | None = None
                            for col_j in range(exp_a.shape[1]):
                                col_v = exp_a[:, col_j]
                                fin_c = np.isfinite(col_v)
                                if not np.any(fin_c):
                                    continue
                                mx_ec, exp_ec = _dyadic_max_exp(col_v[fin_c])
                                if mx_ec > 0.0 and (exp_ec > 12 or exp_ec < -4):
                                    if exp_bt_copy is None:
                                        exp_bt_copy = exp_a.copy()
                                    exp_bt_copy[:, col_j] = np.where(
                                        fin_c,
                                        _ldexp_array(np.where(fin_c, col_v, 0.0), -exp_ec),
                                        col_v,
                                    )
                            if exp_bt_copy is not None:
                                exp_bt = exp_bt_copy
                        var_diag: dict[str, Any] = {}
                        port_viol, _, _ = _compute_portfolio_var05_backtest(
                            y_arr=y_bt,
                            q05=q05_bt,
                            q50=q50_bt,
                            q95=q95_bt,
                            w_all=w_bt,
                            bounds=bounds_l,
                            exposures=exp_bt,
                            factor_cov=None,
                            var_cov_mode=eff_var_mode,
                            var_ewma_decay=0.94,
                            min_factor_rank=5,
                            session_costs=c_bt,
                            tail_adjust=True,
                            target_valid=scored_mask,
                            diagnostics=var_diag,
                        )
                        n_rb = int(var_diag.get("n_risk_bearing_sessions", len(port_viol)))
                        kup = kupiec_pof_test(port_viol, 0.05)
                        chr_t = christoffersen_independence_test(port_viol)
                        cc_t = christoffersen_conditional_coverage_test(port_viol, 0.05)

                        if float(kup["testable"]) >= 0.5 and n_rb > 0:
                            out["var05_rate"] = _make_record(
                                "var05_rate", float(kup["rate"]), n_obs=n_rb
                            )
                            out["var05_kupiec_p"] = _make_record(
                                "var05_kupiec_p", float(kup["p_value"]), n_obs=n_rb
                            )
                        else:
                            out["var05_rate"] = _make_record(
                                "var05_rate",
                                None,
                                n_obs=0,
                                na_reason="ZERO_RISK_BEARING_SESSIONS",
                            )
                            out["var05_kupiec_p"] = _make_record(
                                "var05_kupiec_p",
                                None,
                                n_obs=0,
                                na_reason="UNTESTABLE_KUPIEC_ZERO_RISK_BEARING_SESSIONS",
                            )

                        if float(chr_t["testable"]) >= 0.5 and math.isfinite(
                            float(chr_t["p_value"])
                        ):
                            out["var05_christoffersen_p"] = _make_record(
                                "var05_christoffersen_p", float(chr_t["p_value"]), n_obs=n_rb
                            )
                        else:
                            out["var05_christoffersen_p"] = _make_record(
                                "var05_christoffersen_p",
                                None,
                                n_obs=n_rb,
                                na_reason="UNTESTABLE_CHRISTOFFERSEN_DEGENERATE_MARKOV_TRANSITIONS",
                            )

                        if float(cc_t["testable"]) >= 0.5 and math.isfinite(float(cc_t["p_value"])):
                            out["var05_cc_p"] = _make_record(
                                "var05_cc_p", float(cc_t["p_value"]), n_obs=n_rb
                            )
                        else:
                            out["var05_cc_p"] = _make_record(
                                "var05_cc_p",
                                None,
                                n_obs=n_rb,
                                na_reason="UNTESTABLE_CHRISTOFFERSEN_CC_DEGENERATE_TRANSITIONS",
                            )

        if not (
            tuple(out.keys()) == CANONICAL_45_METRIC_NAMES
            or set(out.keys()) == set(CANONICAL_45_METRIC_NAMES)
        ):
            raise RuntimeError("Computed metric keys do not match CANONICAL_45_METRIC_NAMES")
        return {name: out[name] for name in CANONICAL_45_METRIC_NAMES}

    @staticmethod
    def _slice_panel(
        *,
        row_mask: np.ndarray,
        pred: np.ndarray,
        y: np.ndarray,
        bounds: Sequence[tuple[int, int]],
        aid: np.ndarray,
        vol: np.ndarray | None,
        adv: np.ndarray | None,
        exp: np.ndarray | None,
        q: np.ndarray | None,
        prob_up: np.ndarray | None,
        day: np.ndarray | None,
        is_crypto: np.ndarray | None,
        investable: np.ndarray | None,
        target_valid: np.ndarray | None,
        weights: np.ndarray | None = None,
        p_ruin: np.ndarray | None = None,
        ruin_recovery_factor: float | np.ndarray = 0.0,
    ) -> dict[str, Any] | None:
        parts: list[np.ndarray] = []
        new_b: list[tuple[int, int]] = []
        off = 0
        for lo, hi in bounds:
            idx = np.nonzero(row_mask[lo:hi])[0] + int(lo)
            if idx.size > 0:
                parts.append(idx)
                new_b.append((off, off + int(idx.size)))
                off += int(idx.size)
        if not parts:
            return None
        sel = np.concatenate(parts)
        rrec_sl: float | np.ndarray = (
            ruin_recovery_factor[sel]
            if isinstance(ruin_recovery_factor, np.ndarray)
            else ruin_recovery_factor
        )
        return {
            "pred": pred[sel],
            "y": y[sel],
            "bounds": new_b,
            "aid": aid[sel],
            "vol": None if vol is None else vol[sel],
            "adv": None if adv is None else adv[sel],
            "exp": None if exp is None else exp[sel],
            "q": None if q is None else q[sel],
            "prob_up": None if prob_up is None else prob_up[sel],
            "day": None if day is None else day[sel],
            "is_crypto": None if is_crypto is None else is_crypto[sel],
            "investable": None if investable is None else investable[sel],
            "target_valid": None if target_valid is None else target_valid[sel],
            "weights": None if weights is None else weights[sel],
            "p_ruin": None if p_ruin is None else p_ruin[sel],
            "ruin_recovery_factor": rrec_sl,
        }

    def evaluate_disaggregated(
        self,
        *,
        pred: np.ndarray,
        y: np.ndarray,
        bounds: Sequence[tuple[int, int]],
        aid: np.ndarray,
        market_ids: np.ndarray,
        instrument_types: np.ndarray,
        day: np.ndarray,
        vol: np.ndarray | None = None,
        adv: np.ndarray | None = None,
        exp: np.ndarray | None = None,
        q: np.ndarray | None = None,
        quantile_levels: Sequence[float] | np.ndarray | None = None,
        prob_up: np.ndarray | None = None,
        investable: np.ndarray | None = None,
        target_valid: np.ndarray | None = None,
        weights: np.ndarray | None = None,
        quantiles_are_log_survivor: bool = False,
        p_ruin: np.ndarray | None = None,
        ruin_recovery_factor: float | np.ndarray = 0.0,
        periods: Sequence[PeriodWindowSpec] = CANONICAL_HISTORICAL_PERIODS,
        data_mode: DataMode | str = DataMode.MODE_A_PRE2024,
    ) -> Disaggregated45MetricsReport:
        """Compute all 45 metrics disaggregated by market, FM-8 partition, and macro/crisis period.

        Strictly isolates `US_EQ`, `CN_A`, and `CRYPTO_24X7` so aggregate means NEVER mask
        deterioration inside any individual market, FM-8 instrument class, or crisis regime!
        """
        mode = _coerce_data_mode(data_mode)
        pred_a = _as_strict_float64_nd(pred, "pred", ndim=1)
        y_a = _as_strict_float64_nd(y, "y", ndim=1)
        aid_a = _as_strict_signed_int64_1d(aid, "aid")
        mkt_a = _as_strict_signed_int64_1d(market_ids, "market_ids")
        inst_a = _as_strict_signed_int64_1d(instrument_types, "instrument_types")
        day_a = _as_strict_signed_int64_1d(day, "day")
        n_rows = int(pred_a.shape[0])
        if not (
            y_a.shape[0]
            == aid_a.shape[0]
            == mkt_a.shape[0]
            == inst_a.shape[0]
            == day_a.shape[0]
            == n_rows
        ):
            raise ValueError("y, aid, market_ids, instrument_types, and day must align with pred")

        # Upfront Mode A seal check BEFORE slicing
        if (
            self.enforce_mode_a_seal
            and mode == DataMode.MODE_A_PRE2024
            and day_a.size > 0
            and int(np.max(day_a)) >= _SEAL_EPOCH_DAY
        ):
            raise SealViolationError(
                f"MODE_A_PRE2024 seal violation: max(day)={int(np.max(day_a))} >= {_SEAL_EPOCH_DAY}"
            )

        # Upfront bounds validation BEFORE slicing (rejects empty/overlapping/out-of-bounds!)
        bounds_l = _validate_bounds_1d(bounds, n_rows)

        # Validate legal FM-8 pairs fail-closed
        fm8_codes = mkt_a * FM8_INSTRUMENT_STRIDE + inst_a
        unique_fm8 = sorted(int(c) for c in np.unique(fm8_codes).tolist())
        for code in unique_fm8:
            if code not in LEGAL_FM8_PARTITION_IDS:
                raise ValueError(f"Illegal FM-8 partition code {code} in panel")

        vol_a = None if vol is None else _as_strict_float64_nd(vol, "vol", ndim=1)
        adv_a = None if adv is None else _as_strict_float64_nd(adv, "adv", ndim=1)
        exp_a = None if exp is None else _as_strict_float64_nd(exp, "exp", ndim=2)
        q_a = None if q is None else _as_strict_float64_nd(q, "q", ndim=2)
        pr_a = None if prob_up is None else _as_strict_float64_nd(prob_up, "prob_up", ndim=1)
        w_a = None if weights is None else _as_strict_float64_nd(weights, "weights", ndim=1)
        p_ruin_a = None if p_ruin is None else _as_strict_float64_nd(p_ruin, "p_ruin", ndim=1)
        q_log_b = _require_strict_bool(quantiles_are_log_survivor, "quantiles_are_log_survivor")
        rrec_a = _validate_ruin_recovery_factor(ruin_recovery_factor, n_rows)
        for opt_name, opt_arr in (
            ("vol", vol_a),
            ("adv", adv_a),
            ("exp", exp_a),
            ("q", q_a),
            ("prob_up", pr_a),
            ("weights", w_a),
            ("p_ruin", p_ruin_a),
        ):
            if opt_arr is not None and int(opt_arr.shape[0]) != n_rows:
                raise ValueError(f"{opt_name} row count {int(opt_arr.shape[0])} != n_rows {n_rows}")
        inv_a = (
            None
            if investable is None
            else validate_bool_mask(investable, n_rows, name="investable")
        )
        tv_a = (
            None
            if target_valid is None
            else validate_bool_mask(target_valid, n_rows, name="target_valid")
        )
        ic_a = mkt_a == int(MarketId.CRYPTO_24X7)

        eff_periods: tuple[PeriodWindowSpec, ...] = tuple(periods)
        if mode == DataMode.MODE_B_LIVE_T0 and periods is CANONICAL_HISTORICAL_PERIODS:
            eff_periods = CANONICAL_HISTORICAL_PERIODS + CANONICAL_MODE_B_PERIODS

        def _allow_short_for_mask(rmask: np.ndarray, m_enum_local: MarketId) -> bool:
            if m_enum_local == MarketId.CN_A and bool(
                np.any(inst_a[rmask] == int(InstrumentType.SINGLE_STOCK_CN))
            ):
                return False
            return True

        # 1. Per-market (FM-8 strict: never pool US/CN/Crypto into one fake portfolio)
        by_market: dict[str, dict[str, MetricEvaluationRecord]] = {}
        unique_mkts = sorted(int(m) for m in np.unique(mkt_a).tolist())
        for m_int in unique_mkts:
            m_enum = _coerce_market_id(m_int)
            rm_m = mkt_a == m_int
            sl = self._slice_panel(
                row_mask=rm_m,
                pred=pred_a,
                y=y_a,
                bounds=bounds_l,
                aid=aid_a,
                vol=vol_a,
                adv=adv_a,
                exp=exp_a,
                q=q_a,
                prob_up=pr_a,
                day=day_a,
                is_crypto=ic_a,
                investable=inv_a,
                target_valid=tv_a,
                weights=w_a,
                p_ruin=p_ruin_a,
                ruin_recovery_factor=rrec_a,
            )
            if sl is not None:
                by_market[m_enum.name] = self.evaluate_panel(
                    **sl,
                    market=m_enum,
                    quantile_levels=quantile_levels,
                    quantiles_are_log_survivor=q_log_b,
                    allow_short_fallback=_allow_short_for_mask(rm_m, m_enum),
                    data_mode=mode,
                )

        # 2. Per-FM-8 partition (`market_id * 16 + instrument_type`)
        by_fm8: dict[int, dict[str, MetricEvaluationRecord]] = {}
        for code in unique_fm8:
            m_enum = _coerce_market_id(code // FM8_INSTRUMENT_STRIDE)
            rm_c = fm8_codes == code
            sl = self._slice_panel(
                row_mask=rm_c,
                pred=pred_a,
                y=y_a,
                bounds=bounds_l,
                aid=aid_a,
                vol=vol_a,
                adv=adv_a,
                exp=exp_a,
                q=q_a,
                prob_up=pr_a,
                day=day_a,
                is_crypto=ic_a,
                investable=inv_a,
                target_valid=tv_a,
                weights=w_a,
                p_ruin=p_ruin_a,
                ruin_recovery_factor=rrec_a,
            )
            if sl is not None:
                by_fm8[code] = self.evaluate_panel(
                    **sl,
                    market=m_enum,
                    quantile_levels=quantile_levels,
                    quantiles_are_log_survivor=q_log_b,
                    allow_short_fallback=_allow_short_for_mask(rm_c, m_enum),
                    data_mode=mode,
                )

        # 3. Per-period (evaluated per-market and averaged across active markets)
        by_period: dict[str, dict[str, MetricEvaluationRecord]] = {}
        for pspec in eff_periods:
            p_mask = (day_a >= pspec.start_epoch_day) & (day_a <= pspec.end_epoch_day)
            if not np.any(p_mask):
                continue
            p_mkts = sorted(int(m) for m in np.unique(mkt_a[p_mask]).tolist())
            if len(p_mkts) == 1:
                m_enum = _coerce_market_id(p_mkts[0])
                sl = self._slice_panel(
                    row_mask=p_mask,
                    pred=pred_a,
                    y=y_a,
                    bounds=bounds_l,
                    aid=aid_a,
                    vol=vol_a,
                    adv=adv_a,
                    exp=exp_a,
                    q=q_a,
                    prob_up=pr_a,
                    day=day_a,
                    is_crypto=ic_a,
                    investable=inv_a,
                    target_valid=tv_a,
                    weights=w_a,
                    p_ruin=p_ruin_a,
                    ruin_recovery_factor=rrec_a,
                )
                if sl is not None:
                    by_period[pspec.period_id] = self.evaluate_panel(
                        **sl,
                        market=m_enum,
                        quantile_levels=quantile_levels,
                        quantiles_are_log_survivor=q_log_b,
                        allow_short_fallback=_allow_short_for_mask(p_mask, m_enum),
                        data_mode=mode,
                    )
            else:
                # Equal-market mean across active FM-8 markets (zero cross-market pooling!)
                per_mkt_p: list[dict[str, MetricEvaluationRecord]] = []
                for m_int in p_mkts:
                    m_enum = _coerce_market_id(m_int)
                    rm_pm = p_mask & (mkt_a == m_int)
                    sl = self._slice_panel(
                        row_mask=rm_pm,
                        pred=pred_a,
                        y=y_a,
                        bounds=bounds_l,
                        aid=aid_a,
                        vol=vol_a,
                        adv=adv_a,
                        exp=exp_a,
                        q=q_a,
                        prob_up=pr_a,
                        day=day_a,
                        is_crypto=ic_a,
                        investable=inv_a,
                        target_valid=tv_a,
                        weights=w_a,
                        p_ruin=p_ruin_a,
                        ruin_recovery_factor=rrec_a,
                    )
                    if sl is not None:
                        per_mkt_p.append(
                            self.evaluate_panel(
                                **sl,
                                market=m_enum,
                                quantile_levels=quantile_levels,
                                quantiles_are_log_survivor=q_log_b,
                                allow_short_fallback=_allow_short_for_mask(rm_pm, m_enum),
                                data_mode=mode,
                            )
                        )
                if per_mkt_p:
                    by_period[pspec.period_id] = self._equal_weight_aggregate_records(
                        per_mkt_p, population_label="equal_market_mean_within_period"
                    )

        # 4. Aggregate across markets (equal-market mean if multi-market, exact if single)
        if len(by_market) == 1:
            aggregate = next(iter(by_market.values()))
        elif len(by_market) > 1:
            aggregate = self._equal_weight_aggregate_records(
                list(by_market.values()), population_label="equal_market_mean_fm8_isolated"
            )
        else:
            aggregate = {
                name: _make_record(name, None, n_obs=0, na_reason="EMPTY_PANEL")
                for name in CANONICAL_45_METRIC_NAMES
            }

        alerts = self.detect_hidden_deterioration(
            aggregate=aggregate,
            by_market=by_market,
            by_fm8_partition=by_fm8,
            by_period=by_period,
        )
        return Disaggregated45MetricsReport(
            aggregate=aggregate,
            by_market=by_market,
            by_fm8_partition=by_fm8,
            by_period=by_period,
            hidden_deterioration_alerts=alerts,
        )

    @staticmethod
    def _equal_weight_aggregate_records(
        records_list: Sequence[Mapping[str, MetricEvaluationRecord]],
        *,
        population_label: str,
    ) -> dict[str, MetricEvaluationRecord]:
        p_value_metrics = frozenset({"var05_kupiec_p", "var05_christoffersen_p", "var05_cc_p"})
        agg: dict[str, MetricEvaluationRecord] = {}
        for name in CANONICAL_45_METRIC_NAMES:
            # Fail closed if ANY constituent slice failed due to corrupt non-finite or crossed
            # quantile inputs (NEVER silently drop corrupt Group A-E slices from aggregate!)
            corrupt_reasons = sorted(
                {
                    r[name].na_reason
                    for r in records_list
                    if (not r[name].computable)
                    and r[name].na_reason is not None
                    and (
                        r[name].na_reason.startswith("NON_FINITE_")
                        or r[name].na_reason.startswith("CROSSED_QUANTILE_")
                    )
                }
            )
            if corrupt_reasons:
                prefix = (
                    "CONTAMINATED_SLICE_NON_FINITE:"
                    if any(rs.startswith("NON_FINITE_") for rs in corrupt_reasons)
                    else "CONTAMINATED_SLICE_CROSSED_QUANTILES:"
                )
                agg[name] = _make_record(
                    name,
                    None,
                    n_obs=sum(r[name].n_obs for r in records_list),
                    na_reason=prefix + "|".join(corrupt_reasons),
                    population_override=population_label,
                )
                continue

            vals = [
                r[name].value
                for r in records_list
                if r[name].computable and r[name].value is not None
            ]
            tot_n = sum(r[name].n_obs for r in records_list if r[name].computable)
            if vals:
                if name in p_value_metrics:
                    # Worst-slice minimum gate for hypothesis p-values (NEVER arithmetic mean!)
                    m_val: float | None = float(min(vals))
                else:
                    m_val = _safe_mean_fp64(np.asarray(vals, dtype=np.float64))
                agg[name] = _make_record(
                    name,
                    m_val,
                    n_obs=tot_n,
                    na_reason=None if m_val is not None else "FP64_OVERFLOW_AGGREGATE",
                    population_override=population_label,
                )
            else:
                reasons = sorted({r[name].na_reason or "NA" for r in records_list})
                agg[name] = _make_record(
                    name,
                    None,
                    n_obs=0,
                    na_reason="ALL_SLICES_NA:" + "|".join(reasons),
                    population_override=population_label,
                )
        return agg

    @staticmethod
    def detect_hidden_deterioration(
        *,
        aggregate: Mapping[str, MetricEvaluationRecord],
        by_market: Mapping[str, Mapping[str, MetricEvaluationRecord]],
        by_fm8_partition: Mapping[int, Mapping[str, MetricEvaluationRecord]],
        by_period: Mapping[str, Mapping[str, MetricEvaluationRecord]],
    ) -> tuple[HiddenDeteriorationAlert, ...]:
        """Flag whenever an aggregate hides negative slices, non-finite failure, VaR05 or MDD."""
        alerts: list[HiddenDeteriorationAlert] = []
        watch_sign_metrics = ("sharpe_1x", "sharpe_2x", "rank_ic", "oos_r2", "cagr")
        watch_var_p = ("var05_kupiec_p", "var05_christoffersen_p", "var05_cc_p")

        def _scan(
            axis: Literal["market", "fm8_partition", "period"],
            slices: Mapping[Any, Mapping[str, MetricEvaluationRecord]],
        ) -> None:
            for skey, smetrics in slices.items():
                # 1. Corrupt non-finite / crossed-quantile slice alert across ALL 45 metrics!
                for mname in CANONICAL_45_METRIC_NAMES:
                    agg_rec = aggregate.get(mname)
                    sl_rec = smetrics.get(mname)
                    if sl_rec is None:
                        continue
                    if (
                        not sl_rec.computable
                        and sl_rec.na_reason is not None
                        and (
                            sl_rec.na_reason.startswith("NON_FINITE_")
                            or sl_rec.na_reason.startswith("CROSSED_QUANTILE_")
                        )
                    ):
                        alerts.append(
                            HiddenDeteriorationAlert(
                                slice_axis=axis,
                                slice_key=str(skey),
                                metric_name=mname,
                                aggregate_value=agg_rec.value if agg_rec is not None else None,
                                slice_value=None,
                                severity="CRITICAL_SLICE_NON_COMPUTABLE",
                                detail=(
                                    f"{axis}={skey} {mname} failed closed with {sl_rec.na_reason}"
                                ),
                            )
                        )
                        continue
                    if mname not in watch_sign_metrics:
                        continue
                    if (
                        agg_rec is None
                        or not agg_rec.computable
                        or not sl_rec.computable
                        or agg_rec.value is None
                        or sl_rec.value is None
                    ):
                        continue
                    if agg_rec.value > 0.0 and sl_rec.value < 0.0:
                        alerts.append(
                            HiddenDeteriorationAlert(
                                slice_axis=axis,
                                slice_key=str(skey),
                                metric_name=mname,
                                aggregate_value=agg_rec.value,
                                slice_value=sl_rec.value,
                                severity="CRITICAL_SIGN_FLIP",
                                detail=(
                                    f"Aggregate {mname}={agg_rec.value:+.4f} masks negative "
                                    f"{axis}={skey} ({sl_rec.value:+.4f})"
                                ),
                            )
                        )
                    elif agg_rec.value > 0.0 and sl_rec.value < 0.5 * agg_rec.value:
                        alerts.append(
                            HiddenDeteriorationAlert(
                                slice_axis=axis,
                                slice_key=str(skey),
                                metric_name=mname,
                                aggregate_value=agg_rec.value,
                                slice_value=sl_rec.value,
                                severity="HIGH_DEGRADATION",
                                detail=(
                                    f"{axis}={skey} {mname}={sl_rec.value:+.4f} < 50% of "
                                    f"aggregate {agg_rec.value:+.4f}"
                                ),
                            )
                        )

                # 2. VaR05 tail backtest failure (`p < 0.05`) in any slice
                for pv_name in watch_var_p:
                    pv_sl = smetrics.get(pv_name)
                    pv_agg = aggregate.get(pv_name)
                    if (
                        pv_sl is not None
                        and pv_sl.computable
                        and pv_sl.value is not None
                        and pv_sl.value < 0.05
                    ):
                        alerts.append(
                            HiddenDeteriorationAlert(
                                slice_axis=axis,
                                slice_key=str(skey),
                                metric_name=pv_name,
                                aggregate_value=pv_agg.value if pv_agg is not None else None,
                                slice_value=pv_sl.value,
                                severity="CRITICAL_VAR05_TAIL_FAILURE",
                                detail=(f"{axis}={skey} failed {pv_name}={pv_sl.value:.6f} < 0.05"),
                            )
                        )

                # 3. Severe drawdown spike (`>= 0.50` or `>= 2x` aggregate with `>= 0.15` excess)
                mdd_sl = smetrics.get("max_drawdown")
                mdd_agg = aggregate.get("max_drawdown")
                if mdd_sl is not None and mdd_sl.computable and mdd_sl.value is not None:
                    agg_mdd = (
                        mdd_agg.value
                        if (
                            mdd_agg is not None and mdd_agg.computable and mdd_agg.value is not None
                        )
                        else None
                    )
                    severe_abs = mdd_sl.value >= 0.50
                    severe_rel = (
                        agg_mdd is not None
                        and mdd_sl.value >= 2.0 * max(agg_mdd, 0.0)
                        and (mdd_sl.value - agg_mdd) >= 0.15
                    )
                    if severe_abs or severe_rel:
                        alerts.append(
                            HiddenDeteriorationAlert(
                                slice_axis=axis,
                                slice_key=str(skey),
                                metric_name="max_drawdown",
                                aggregate_value=agg_mdd,
                                slice_value=mdd_sl.value,
                                severity="CRITICAL_DRAWDOWN_SPIKE",
                                detail=(
                                    f"{axis}={skey} max_drawdown={mdd_sl.value:.4f} "
                                    f"(aggregate={agg_mdd})"
                                ),
                            )
                        )

        _scan("market", by_market)
        _scan("fm8_partition", by_fm8_partition)
        _scan("period", by_period)
        return tuple(alerts)


# ---------------------------------------------------------------------------
# DELIVERABLE 2: Effective-Information Automatic Model Sizing (F1-F5 ONLY)
# ---------------------------------------------------------------------------


def newey_west_effective_sample_size(
    n_obs: int,
    autocorrelations: Sequence[float] | np.ndarray,
    *,
    horizon_overlap_len: int = 1,
) -> tuple[float, float]:
    """Compute exact Newey-West/Bartlett + horizon-overlap effective sample size `(n_eff, g_nw)`.

    `g_nw = max(1.0, 1 + 2 * sum_{l=1..L} (1 - l/(L+1)) * rho_l)`.
    Conservative floor `g_nw >= 1.0` ensures negative sample autocorrelations never inflate
    `n_eff` above `n_obs / L_h`.
    """
    n = _require_strict_int(n_obs, "n_obs", min_value=0)
    lh = _require_strict_int(horizon_overlap_len, "horizon_overlap_len", min_value=1)
    if n == 0:
        return 0.0, 1.0
    rhos = _as_strict_float64_nd(autocorrelations, "autocorrelations", ndim=1)
    if rhos.size > 0 and not np.all(np.isfinite(rhos)):
        raise ValueError("autocorrelations must be finite")
    if rhos.size > 0 and (np.any(rhos < -1.0 - 1e-12) or np.any(rhos > 1.0 + 1e-12)):
        raise ValueError("autocorrelations must lie in [-1, 1]")
    lag = int(rhos.size)
    bartlett_terms = [
        2.0 * (1.0 - float(ell) / float(lag + 1)) * float(rhos[ell - 1])
        for ell in range(1, lag + 1)
    ]
    g_nw = max(1.0, 1.0 + math.fsum(bartlett_terms))
    n_eff = float(n) / (float(lh) * g_nw)
    return min(float(n), n_eff), float(g_nw)


def participation_ratio_effective_rank(
    corr_or_eigvals: np.ndarray,
    *,
    is_eigenvalues: bool = False,
) -> float:
    """Compute cross-sectional effective rank `(sum lambda_i)^2 / sum(lambda_i^2)` in FP64.

    Scale-invariant across all positive finite spectra (`2**-500 .. 1e308`), rejecting non-symmetric
    and non-PSD matrices and returning a value strictly in `[1.0, N]` (`0.0` for empty/all-zero).
    """
    is_eig_b = _require_strict_bool(is_eigenvalues, "is_eigenvalues")
    expected_ndim = 1 if is_eig_b else 2
    arr = _as_strict_float64_nd(corr_or_eigvals, "corr_or_eigvals", ndim=expected_ndim)
    if arr.size == 0:
        return 0.0
    if not np.all(np.isfinite(arr)):
        raise ValueError("corr_or_eigvals contains non-finite values")
    if is_eig_b:
        mx_a, exp_a = _dyadic_max_exp(arr)
        if mx_a == 0.0:
            return 0.0
        arr_sc = _ldexp_array(arr, -exp_a)
        if bool(np.any(arr_sc < -1e-9)):
            raise ValueError("negative eigenvalues detected in PSD spectrum")
        eig = np.maximum(arr_sc, 0.0)
        n_dim = int(eig.size)
    else:
        if arr.shape[0] != arr.shape[1]:
            raise ValueError(f"correlation matrix must be square 2-D, got shape {arr.shape}")
        n_dim = int(arr.shape[0])
        # Dyadic-rescale FIRST so `1e308 + 1e308` NEVER overflows before symmetrization!
        mx, exp = _dyadic_max_exp(arr)
        if mx == 0.0:
            return 0.0
        arr_sc = _ldexp_array(arr, -exp)
        asym = float(np.max(np.abs(arr_sc - arr_sc.T)))
        if not math.isfinite(asym) or asym > 1e-8:
            raise ValueError(f"Matrix is not symmetric (max scaled asymmetry={asym:.3e})")
        sym_sc = 0.5 * (arr_sc + arr_sc.T)
        eig = np.linalg.eigvalsh(sym_sc)
        if not np.all(np.isfinite(eig)):
            raise ValueError("Non-finite eigenvalues produced by eigvalsh")
        if float(np.min(eig)) < -1e-6 * max(1.0, float(np.max(eig))):
            raise ValueError(f"Matrix is not PSD: min_eig={float(np.min(eig)):.3e}")
        eig = np.maximum(eig, 0.0)

    mx_e, exp_e = _dyadic_max_exp(eig)
    if mx_e == 0.0:
        return 0.0
    e_sc = _ldexp_array(eig, -exp_e)
    s1 = math.fsum(e_sc.tolist())
    s2 = math.fsum((e_sc * e_sc).tolist())
    if s2 <= 0.0 or not (math.isfinite(s1) and math.isfinite(s2)):
        return 0.0
    pr = (s1 * s1) / s2
    if not math.isfinite(pr):
        raise ValueError("Non-finite participation ratio")
    return float(max(1.0, min(float(n_dim), pr)))


VALID_SHARDING_MODES: tuple[Literal["ddp", "zero2", "fsdp"], ...] = ("ddp", "zero2", "fsdp")
_SHARDING_MODE_ALIASES: Mapping[str, Literal["ddp", "zero2", "fsdp"]] = MappingProxyType(
    {
        "ddp": "ddp",
        "replicated_ddp": "ddp",
        "zero2": "zero2",
        "zero_2": "zero2",
        "fsdp": "fsdp",
        "fsdp_zero3": "fsdp",
        "zero3": "fsdp",
    }
)


def _normalize_sharding_mode(sharding_mode: Any) -> Literal["ddp", "zero2", "fsdp"]:
    if type(sharding_mode) is not str:
        raise TypeError(f"sharding_mode must be str, got {type(sharding_mode).__name__}")
    resolved = _SHARDING_MODE_ALIASES.get(sharding_mode.strip().lower())
    if resolved is None:
        raise ValueError(
            f"sharding_mode must be one of {VALID_SHARDING_MODES}, got {sharding_mode!r}"
        )
    return resolved


def _normalize_multimodal_tier(multimodal_tier: Any) -> Literal["DS2", "DS1_MM3"]:
    if type(multimodal_tier) is not str:
        raise TypeError(f"multimodal_tier must be str, got {type(multimodal_tier).__name__}")
    norm = multimodal_tier.strip().upper()
    if norm == "DS2":
        return "DS2"
    if norm in ("DS1_MM3", "DS1"):
        return "DS1_MM3"
    raise ValueError(f"multimodal_tier must be 'DS2' or 'DS1_MM3', got {multimodal_tier!r}")


@dataclass(frozen=True, slots=True)
class HardwareProfileRecord:
    """Hardware profile explicitly distinguishing verified local host vs parameterized target."""

    profile_id: str
    device_name: str
    arch: str
    verification_status: Literal["LOCALLY_VERIFIED_HOST", "PARAMETERIZED_TARGET_PROFILE"]
    vram_gb: float
    usable_vram_gb: float
    fp32_strict_tflops: float
    bandwidth_gbs: float
    sms: int
    cpu_cores: int
    host_ram_gb: float
    ccu_per_hour: float
    max_workers: int
    evidence_note: str
    num_gpus: int = 1
    per_device_vram_gb: float | None = None
    per_device_usable_vram_gb: float | None = None
    is_unified_memory: bool = False
    sharding_mode: Literal["ddp", "zero2", "fsdp"] = "ddp"
    baseline_host_used_gb: float | None = None

    @property
    def effective_per_device_vram_gb(self) -> float:
        if self.per_device_vram_gb is not None:
            return float(self.per_device_vram_gb)
        return float(self.vram_gb) / float(max(1, int(self.num_gpus)))

    @property
    def effective_per_device_usable_vram_gb(self) -> float:
        if self.per_device_usable_vram_gb is not None:
            return float(self.per_device_usable_vram_gb)
        return float(self.usable_vram_gb) / float(max(1, int(self.num_gpus)))

    @property
    def effective_is_unified_memory(self) -> bool:
        return bool(self.is_unified_memory) or (str(self.arch).strip().lower() == "sm_121")


def _validate_hardware_profile_invariants(
    hw: HardwareProfileRecord, *, eff_sharding: Literal["ddp", "zero2", "fsdp"]
) -> None:
    """Fail-closed guard enforcing single-device unified memory & multi-GPU sharding invariants."""
    num_gpus_i = _require_strict_int(hw.num_gpus, "hardware.num_gpus", min_value=1)
    if hw.effective_is_unified_memory:
        if num_gpus_i != 1:
            raise ValueError(
                f"UNIFIED_MEMORY_SINGLE_DEVICE_ONLY: unified-memory hardware {hw.profile_id!r} "
                f"({hw.arch}) supports num_gpus=1 only, got num_gpus={num_gpus_i}"
            )
        if eff_sharding in ("fsdp", "zero2"):
            raise ValueError(
                f"SHARDING_REQUIRES_MULTI_GPU: sharding_mode={eff_sharding!r} requires "
                f"num_gpus >= 2 on discrete hardware, got unified-memory {hw.profile_id!r}"
            )
    if eff_sharding in ("fsdp", "zero2") and num_gpus_i < 2:
        raise ValueError(
            f"SHARDING_REQUIRES_MULTI_GPU: sharding_mode={eff_sharding!r} requires "
            f"num_gpus >= 2, got num_gpus={num_gpus_i} on {hw.profile_id!r}"
        )


def _build_local_cuda_hardware_profile(
    *,
    device_name: str,
    cap_major: int,
    cap_minor: int,
    per_device_vram_bytes: Sequence[int],
    sms_per_device: int,
    is_integrated: bool,
    cpu_cores: int,
    host_total_bytes: int | None = None,
    host_available_bytes: int | None = None,
    max_total_system_gib: float = DEFAULT_MAX_UNIFIED_SYSTEM_GIB,
) -> HardwareProfileRecord:
    """Build local GPU `HardwareProfileRecord` with dynamic GB10 headroom & multi-GPU support."""
    if not per_device_vram_bytes:
        raise ValueError("per_device_vram_bytes must be non-empty")
    dev_count = len(per_device_vram_bytes)
    arch = f"sm_{int(cap_major)}{int(cap_minor)}"
    gib = float(1024**3)
    gpu0_bytes = _require_strict_int(
        per_device_vram_bytes[0], "per_device_vram_bytes[0]", min_value=1
    )
    total_vram_bytes = sum(
        _require_strict_int(b, f"per_device_vram_bytes[{i}]", min_value=1)
        for i, b in enumerate(per_device_vram_bytes)
    )
    host_ram_gb = (
        round(float(host_total_bytes) / gib, 2)
        if (host_total_bytes is not None and host_total_bytes > 0)
        else 0.0
    )
    if arch not in ("sm_100", "sm_120", "sm_121"):
        raise ValueError(
            f"UNSUPPORTED_NON_BLACKWELL_HARDWARE: detected arch={arch!r} ({device_name!r}); "
            "MARS-TITAN V15 is strictly Blackwell-only (sm_100 B200, sm_120 RTX 5050 / "
            "RTX PRO 6000, sm_121 GB10); Hopper sm_90 and legacy architectures are rejected."
        )
    per_dev_vram_gb_probe = float(gpu0_bytes) / gib
    lname = str(device_name).strip().lower()
    sms_i = int(sms_per_device)
    is_rtx_5050 = False
    is_rtx_pro_6000 = False
    if arch == "sm_120":
        unverified_consumer_tokens = (
            "5060",
            "5070",
            "5080",
            "5090",
            "rtx 5060",
            "rtx 5070",
            "rtx 5080",
            "rtx 5090",
            "gb203",
            "gb205",
            "gb206",
        )
        if any(tok in lname for tok in unverified_consumer_tokens):
            raise ValueError(
                f"UNSUPPORTED_UNVERIFIED_SM120_SKU: detected unverified consumer sm_120 GPU "
                f"{device_name!r} (vram_gb={per_dev_vram_gb_probe:.2f}, sms={sms_i}); "
                "only verified RTX 5050 (<=10 GiB, <=24 SMs) and RTX PRO 6000 "
                "(>=88 GiB, >=120 SMs) are permitted."
            )
        vram_ok_5050 = 0.0 < per_dev_vram_gb_probe <= 10.0
        sms_ok_5050 = 0 < sms_i <= 24
        is_rtx_5050 = (
            vram_ok_5050
            and sms_ok_5050
            and (
                ("5050" in lname)
                or ("gb207" in lname)
                or (per_dev_vram_gb_probe <= 10.0 and sms_i <= 24)
            )
        )
        vram_ok_pro6000 = per_dev_vram_gb_probe >= 88.0
        sms_ok_pro6000 = sms_i >= 120
        is_rtx_pro_6000 = (
            (not is_rtx_5050)
            and vram_ok_pro6000
            and sms_ok_pro6000
            and (
                ("rtx pro 6000" in lname)
                or ("pro 6000" in lname)
                or ("gb202" in lname)
                or (per_dev_vram_gb_probe >= 88.0 and sms_i >= 120)
            )
        )
        if not (is_rtx_5050 or is_rtx_pro_6000):
            raise ValueError(
                f"UNSUPPORTED_UNVERIFIED_SM120_SKU: detected unverified sm_120 GPU "
                f"{device_name!r} (vram_gb={per_dev_vram_gb_probe:.2f}, sms={sms_i}); "
                "only verified RTX 5050 (<=10 GiB, <=24 SMs) and RTX PRO 6000 "
                "(>=88 GiB, >=120 SMs) are permitted."
            )
    spec: HardwareSpec | None = (
        None
        if is_rtx_5050
        else (
            HARDWARE_SPECS.get("sm_120")
            if is_rtx_pro_6000
            else (
                HARDWARE_SPECS.get("sm_121")
                if arch == "sm_121"
                else HARDWARE_SPECS.get("sm_100")
            )
        )
    )
    is_unified = (arch == "sm_121") or detect_unified_memory_gpu_profile(
        gpu_name=device_name,
        cc_major=int(cap_major),
        cc_minor=int(cap_minor),
        gpu_total_bytes=gpu0_bytes,
        host_total_bytes=(
            host_total_bytes
            if (host_total_bytes is not None and host_total_bytes > 0)
            else gpu0_bytes
        ),
        is_integrated=bool(is_integrated),
    )
    if is_unified:
        vram_gb = round(float(gpu0_bytes) / gib, 3)
        fp32_tf = spec.fp32_strict_tflops if spec else 31.0
        bw = spec.bandwidth_gbs if spec else 273.0
        host_used_baseline: float | None = None
        if host_total_bytes is not None and host_available_bytes is not None:
            safe_frac = compute_safe_unified_cuda_memory_fraction(
                host_total_bytes=host_total_bytes,
                host_available_bytes=host_available_bytes,
                gpu_total_bytes=gpu0_bytes,
                max_total_system_gib=max_total_system_gib,
            )
            host_used_gib = float(host_total_bytes - host_available_bytes) / gib
            host_used_baseline = round(host_used_gib, 3)
            usable_gb = math.floor(safe_frac * (float(gpu0_bytes) / gib) * 1000.0) / 1000.0
            if host_used_gib + usable_gb > float(max_total_system_gib):
                usable_gb = (
                    math.floor((float(max_total_system_gib) - host_used_gib) * 1000.0) / 1000.0
                )
            if usable_gb <= 0.0:
                raise MemoryError(
                    f"Insufficient unified-memory budget on local {arch}: "
                    f"usable_gb={usable_gb:.4f} <= 0.0 (host_used={host_used_gib:.2f} GiB)"
                )
            note = (
                f"Probed live unified GPU ({arch}) via compute_safe_unified_cuda_memory_fraction "
                f"(host_used={host_used_gib:.2f} GiB, safe_frac={safe_frac:.4f}, "
                f"usable={usable_gb:.3f} GiB <= {float(max_total_system_gib):.1f} GiB)"
            )
        else:
            usable_gb = min(54.0, round(0.45 * vram_gb, 2))
            note = (
                "Probed live unified GPU without /proc/meminfo "
                "(conservative 45% / <= 54.0 GiB fallback)"
            )
        return HardwareProfileRecord(
            profile_id=f"local_{arch}",
            device_name=str(device_name),
            arch=arch,
            verification_status="LOCALLY_VERIFIED_HOST",
            vram_gb=vram_gb,
            usable_vram_gb=usable_gb,
            fp32_strict_tflops=fp32_tf,
            bandwidth_gbs=bw,
            sms=int(sms_per_device),
            cpu_cores=int(cpu_cores),
            host_ram_gb=host_ram_gb,
            ccu_per_hour=0.0,
            max_workers=1,
            evidence_note=note,
            num_gpus=1,
            per_device_vram_gb=vram_gb,
            per_device_usable_vram_gb=usable_gb,
            is_unified_memory=True,
            sharding_mode="ddp",
            baseline_host_used_gb=host_used_baseline,
        )

    vram_gb = round(float(total_vram_bytes) / gib, 2)
    per_dev_vram_gb = round(float(gpu0_bytes) / gib, 2)
    if is_rtx_5050:
        # G05: Disambiguate local sm_120 RTX 5050 Laptop (8 GiB, 20 SMs, 13.63 TFLOPS, 384 GB/s)
        # from 96 GiB RTX PRO 6000 Blackwell (never misclassify 8 GiB card as 96 GiB!).
        per_dev_usable_gb = min(6.37, round(0.875 * per_dev_vram_gb, 2))
        usable_gb = round(float(dev_count) * per_dev_usable_gb, 2)
        fp32_tf = round(13.63 * float(dev_count), 2)
        bw = round(384.0 * float(dev_count), 2)
        max_w = int(dev_count)
        pid = f"local_{dev_count}x_rtx_5050_sm120" if dev_count > 1 else "local_rtx_5050_sm120"
    elif arch == "sm_100":
        per_dev_usable_gb = min(
            round(float(spec.usable_vram_gb) if spec is not None else 160.0, 2),
            round(0.89 * per_dev_vram_gb, 2),
        )
        usable_gb = round(float(dev_count) * per_dev_usable_gb, 2)
        fp32_tf = round(
            float(dev_count) * (spec.fp32_strict_tflops if spec is not None else 75.0), 2
        )
        bw = round(float(dev_count) * (spec.bandwidth_gbs if spec is not None else 7700.0), 2)
        max_w = int(dev_count * (spec.max_mps_workers if spec is not None else 8))
        pid = f"local_{dev_count}x_sm_100" if dev_count > 1 else "local_sm_100"
    elif spec is not None:
        usable_gb = min(
            round(float(dev_count) * spec.usable_vram_gb, 2),
            round(0.875 * vram_gb, 2),
        )
        per_dev_usable_gb = min(
            round(float(spec.usable_vram_gb), 2),
            round(0.875 * per_dev_vram_gb, 2),
        )
        fp32_tf = round(float(dev_count) * spec.fp32_strict_tflops, 2)
        bw = round(float(dev_count) * spec.bandwidth_gbs, 2)
        max_w = int(dev_count * spec.max_mps_workers)
        pid = f"local_{dev_count}x_{arch}" if dev_count > 1 else f"local_{arch}"
    else:
        usable_gb = round(0.80 * vram_gb, 2)
        per_dev_usable_gb = round(0.80 * per_dev_vram_gb, 2)
        fp32_tf = round(30.0 * float(dev_count), 2)
        bw = round(250.0 * float(dev_count), 2)
        max_w = int(4 * dev_count)
        pid = f"local_{dev_count}x_{arch}" if dev_count > 1 else f"local_{arch}"
    dname = f"{dev_count}x {device_name}" if dev_count > 1 else str(device_name)
    return HardwareProfileRecord(
        profile_id=pid,
        device_name=dname,
        arch=arch,
        verification_status="LOCALLY_VERIFIED_HOST",
        vram_gb=vram_gb,
        usable_vram_gb=usable_gb,
        fp32_strict_tflops=fp32_tf,
        bandwidth_gbs=bw,
        sms=int(sms_per_device * dev_count),
        cpu_cores=int(cpu_cores),
        host_ram_gb=host_ram_gb,
        ccu_per_hour=0.0,
        max_workers=max_w,
        evidence_note=(
            f"Probed live via torch.cuda.get_device_properties ({dev_count} GPU(s)) & /proc/meminfo"
        ),
        num_gpus=dev_count,
        per_device_vram_gb=per_dev_vram_gb,
        per_device_usable_vram_gb=per_dev_usable_gb,
        is_unified_memory=False,
        sharding_mode="ddp",
    )


def detect_local_hardware_profile() -> HardwareProfileRecord:
    """Inspect THIS local host via PyTorch/OS APIs (`LOCALLY_VERIFIED_HOST`)."""
    import torch

    cpu_cores = int(os.cpu_count() or 1)
    host_total_bytes: int | None = None
    host_available_bytes: int | None = None
    host_ram_gb = 0.0
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            host_total_bytes, host_available_bytes = read_linux_proc_meminfo_bytes(meminfo)
            host_ram_gb = round(float(host_total_bytes) / float(1024**3), 2)
        except OSError:
            host_total_bytes, host_available_bytes = None, None

    if torch.cuda.is_available():
        dev_count = max(1, int(torch.cuda.device_count()))
        props = torch.cuda.get_device_properties(0)
        cap_maj, cap_min = torch.cuda.get_device_capability(0)
        per_dev_vram = [
            int(torch.cuda.get_device_properties(i).total_memory) for i in range(dev_count)
        ]
        is_int = bool(
            getattr(props, "is_integrated", False) or bool(getattr(props, "integrated", 0))
        )
        return _build_local_cuda_hardware_profile(
            device_name=str(props.name),
            cap_major=int(cap_maj),
            cap_minor=int(cap_min),
            per_device_vram_bytes=per_dev_vram,
            sms_per_device=int(props.multi_processor_count),
            is_integrated=is_int,
            cpu_cores=cpu_cores,
            host_total_bytes=host_total_bytes,
            host_available_bytes=host_available_bytes,
        )

    # CPU-only mode (e.g., CUDA_VISIBLE_DEVICES="" during pytest): host CPU/RAM verified live,
    # unmeasured GPU TFLOPS/BW honestly reported as 0.0 (zero fabricated hardware constants!).
    usable_ram = round(0.45 * host_ram_gb, 2) if host_ram_gb > 0 else 16.0
    return HardwareProfileRecord(
        profile_id="local_cpu_only",
        device_name=f"Local CPU Host ({cpu_cores} cores, CUDA hidden/unavailable)",
        arch="cpu",
        verification_status="LOCALLY_VERIFIED_HOST",
        vram_gb=host_ram_gb,
        usable_vram_gb=usable_ram,
        fp32_strict_tflops=0.0,
        bandwidth_gbs=0.0,
        sms=0,
        cpu_cores=cpu_cores,
        host_ram_gb=host_ram_gb,
        ccu_per_hour=0.0,
        max_workers=1,
        evidence_note=(
            "Probed live via os.cpu_count() & /proc/meminfo with CUDA hidden/unavailable "
            "(fp32_strict_tflops=0.0 and bandwidth_gbs=0.0 unmeasured on CPU)"
        ),
    )


def get_hardware_profile(
    profile_id: str,
    *,
    sharding_mode: str | None = None,
    host_total_bytes: int | None = None,
    host_available_bytes: int | None = None,
    max_total_system_gib: float = DEFAULT_MAX_UNIFIED_SYSTEM_GIB,
    use_live_meminfo: bool = False,
) -> HardwareProfileRecord:
    """Resolve locally verified host profile OR explicitly tagged parameterized target profile.

    Explicitly distinguishes the 4 canonical hardware tiers (`MEM-BUG-03` & `MEM-BUG-05`):
      - `1x_rtx_pro_6000_96g` (`96 GiB` GDDR7 / `84 GiB` usable, discrete, `176 GiB` host DDR5)
      - `2x_rtx_pro_6000_192g` (`2 x 96 GiB` / `84 GiB/GPU` usable, `ddp` vs `fsdp`/`zero2`)
      - `dgx_gb10_unified_le117g` (`121.69 GiB` unified LPDDR5X, dynamic cap `<= 117.0 GiB`)
      - `h100_80g` (`80 GiB` HBM3 / `72 GiB` usable, discrete)
    """
    explicit_smode = None if sharding_mode is None else _normalize_sharding_mode(sharding_mode)
    smode: Literal["ddp", "zero2", "fsdp"] = "ddp" if explicit_smode is None else explicit_smode
    key = str(profile_id).strip().lower()
    if key in ("local", "auto", "host"):
        local_hw = detect_local_hardware_profile()
        _validate_hardware_profile_invariants(local_hw, eff_sharding=smode)
        if smode == local_hw.sharding_mode:
            return local_hw
        return replace(local_hw, sharding_mode=smode)

    def _from_spec(
        pid: str,
        spec: HardwareSpec,
        note: str,
        *,
        status: Literal["LOCALLY_VERIFIED_HOST", "PARAMETERIZED_TARGET_PROFILE"] = (
            "PARAMETERIZED_TARGET_PROFILE"
        ),
        host_ram_gb: float | None = None,
    ) -> HardwareProfileRecord:
        if smode in ("fsdp", "zero2"):
            raise ValueError(
                f"SHARDING_REQUIRES_MULTI_GPU: sharding_mode={smode!r} requires num_gpus >= 2, "
                f"got single-GPU profile {pid!r}"
            )
        is_uni = spec.arch == "sm_121"
        eff_host = (
            float(host_ram_gb)
            if host_ram_gb is not None
            else (121.69 if is_uni else (176.0 if spec.arch == "sm_120" else 160.0))
        )
        return HardwareProfileRecord(
            profile_id=pid,
            device_name=spec.name,
            arch=spec.arch,
            verification_status=status,
            vram_gb=spec.vram_gb,
            usable_vram_gb=spec.usable_vram_gb,
            fp32_strict_tflops=spec.fp32_strict_tflops,
            bandwidth_gbs=spec.bandwidth_gbs,
            sms=spec.sms,
            cpu_cores=20 if is_uni else 16,
            host_ram_gb=eff_host,
            ccu_per_hour=spec.ccu_per_hour,
            max_workers=spec.max_mps_workers,
            evidence_note=note,
            num_gpus=1,
            per_device_vram_gb=spec.vram_gb,
            per_device_usable_vram_gb=spec.usable_vram_gb,
            is_unified_memory=is_uni,
            sharding_mode="ddp",
        )

    if key in ("dgx_gb10_unified_le117g", "gb10_unified_le117g"):
        if smode in ("fsdp", "zero2"):
            raise ValueError(
                f"SHARDING_REQUIRES_MULTI_GPU: sharding_mode={smode!r} requires num_gpus >= 2, "
                f"got single-GPU unified profile {profile_id!r}"
            )
        gib_i = 1024**3
        if (host_total_bytes is None) != (host_available_bytes is None):
            raise ValueError(
                "Partial unified-memory telemetry: provide BOTH host_total_bytes and "
                "host_available_bytes"
            )
        if host_total_bytes is None and bool(use_live_meminfo):
            from mars_titan.ops.blackwell_fp32_profile import read_linux_proc_meminfo_bytes

            h_tot, h_avail = read_linux_proc_meminfo_bytes("/proc/meminfo")
        else:
            h_tot = (
                int(round(121.69 * gib_i))
                if host_total_bytes is None
                else _require_strict_int(host_total_bytes, "host_total_bytes", min_value=1)
            )
            h_avail = (
                h_tot - 10 * gib_i
                if host_available_bytes is None
                else _require_strict_int(host_available_bytes, "host_available_bytes", min_value=1)
            )
        dyn_gb10 = build_unified_gb10_hardware_profile(
            host_total_bytes=h_tot,
            host_available_bytes=h_avail,
            gpu_total_bytes=h_tot,
            max_total_system_gib=max_total_system_gib,
        )
        return HardwareProfileRecord(
            profile_id="dgx_gb10_unified_le117g",
            device_name=dyn_gb10.device_name,
            arch=dyn_gb10.arch,
            verification_status=dyn_gb10.verification_status,
            vram_gb=dyn_gb10.vram_gb,
            usable_vram_gb=dyn_gb10.usable_vram_gb,
            fp32_strict_tflops=dyn_gb10.fp32_strict_tflops,
            bandwidth_gbs=dyn_gb10.bandwidth_gbs,
            sms=dyn_gb10.sms,
            cpu_cores=dyn_gb10.cpu_cores,
            host_ram_gb=dyn_gb10.host_ram_gb,
            ccu_per_hour=dyn_gb10.ccu_per_hour,
            max_workers=1,
            evidence_note=dyn_gb10.evidence_note,
            num_gpus=1,
            per_device_vram_gb=dyn_gb10.vram_gb,
            per_device_usable_vram_gb=dyn_gb10.usable_vram_gb,
            is_unified_memory=True,
            sharding_mode="ddp",
            baseline_host_used_gb=dyn_gb10.baseline_host_used_gb,
        )
    if key in ("gb10", "sm_121", "dgx_gb10", "gb10_sm121"):
        return _from_spec(
            "gb10_sm121",
            HARDWARE_SPECS["sm_121"],
            "Parameterized profile from blackwell_fp32_profile.py:150-171 (matches local DGX GB10)",
            host_ram_gb=121.0,
        )
    if key in ("1x_rtx_pro_6000_96g", "1x_rtx_pro_6000"):
        return _from_spec(
            "1x_rtx_pro_6000_96g",
            HARDWARE_SPECS["sm_120"],
            "Parameterized 1x RTX PRO 6000 Blackwell 96 GiB GDDR7 (84 GiB safe, 176 GiB Host DDR5)",
            host_ram_gb=176.0,
        )
    if key in ("rtx_pro_6000", "rtx_pro_6000_blackwell", "rtx_pro_6000_sm120", "sm_120"):
        return _from_spec(
            "rtx_pro_6000_sm120",
            HARDWARE_SPECS["sm_120"],
            "Parameterized target profile from blackwell_fp32_profile.py:128-149 (NOT local host)",
            host_ram_gb=176.0,
        )
    if key in ("colab_g4", "colab_g4_sm120"):
        return _from_spec(
            "colab_g4_sm120",
            HARDWARE_SPECS["sm_120"],
            "Parameterized Google Colab G4 (RTX PRO 6000 Blackwell, 13.08 CCU/h, NOT local host)",
            host_ram_gb=176.0,
        )
    if key in ("rtx_5050", "rtx_5050_8g", "rtx_5050_8gb", "rtx_5050_sm120", "rtx_5050_laptop"):
        hw_5050 = HardwareProfileRecord(
            profile_id="rtx_5050_sm120",
            device_name="NVIDIA GeForce RTX 5050 Laptop GPU",
            arch="sm_120",
            verification_status="PARAMETERIZED_TARGET_PROFILE",
            vram_gb=8.0,
            usable_vram_gb=6.37,
            fp32_strict_tflops=13.63,
            bandwidth_gbs=384.0,
            sms=20,
            cpu_cores=16,
            host_ram_gb=9.7,
            ccu_per_hour=0.0,
            max_workers=1,
            evidence_note=(
                "Blackwell sm_120 local lab GPU: NVIDIA GeForce RTX 5050 Laptop "
                "(8 GiB GDDR7 / 6.37 GiB safe usable, 20 SMs, 13.63 FP32 TFLOPS, 384 GB/s)"
            ),
            num_gpus=1,
            per_device_vram_gb=8.0,
            per_device_usable_vram_gb=6.37,
            is_unified_memory=False,
            sharding_mode=smode,
        )
        _validate_hardware_profile_invariants(hw_5050, eff_sharding=smode)
        return hw_5050
    if key in ("b200", "b200_180g", "b200_a4_180g", "b200_sm100", "sm_100"):
        b200_spec = HARDWARE_SPECS.get("sm_100")
        hw_b200 = HardwareProfileRecord(
            profile_id="b200_sm100",
            device_name=(
                b200_spec.name if b200_spec is not None else "NVIDIA B200 Blackwell (A4 180 GiB)"
            ),
            arch="sm_100",
            verification_status="PARAMETERIZED_TARGET_PROFILE",
            vram_gb=float(b200_spec.vram_gb) if b200_spec is not None else 180.0,
            usable_vram_gb=float(b200_spec.usable_vram_gb) if b200_spec is not None else 160.0,
            fp32_strict_tflops=(
                float(b200_spec.fp32_strict_tflops) if b200_spec is not None else 75.0
            ),
            bandwidth_gbs=float(b200_spec.bandwidth_gbs) if b200_spec is not None else 7700.0,
            sms=int(b200_spec.sms) if b200_spec is not None else 148,
            cpu_cores=32,
            host_ram_gb=256.0,
            ccu_per_hour=float(b200_spec.ccu_per_hour) if b200_spec is not None else 0.0,
            max_workers=int(b200_spec.max_mps_workers) if b200_spec is not None else 8,
            evidence_note=(
                "Parameterized Google Cloud A4 NVIDIA B200 Blackwell (sm_100, 180 GiB HBM3e)"
            ),
            num_gpus=1,
            per_device_vram_gb=float(b200_spec.vram_gb) if b200_spec is not None else 180.0,
            per_device_usable_vram_gb=(
                float(b200_spec.usable_vram_gb) if b200_spec is not None else 160.0
            ),
            is_unified_memory=False,
            sharding_mode=smode,
        )
        _validate_hardware_profile_invariants(hw_b200, eff_sharding=smode)
        return hw_b200
    if key in ("h100_80g", "1x_h100_80g", "h100", "sm_90", "h100_sm90", "colab_h100"):
        raise ValueError(
            f"UNSUPPORTED_HOPPER_HARDWARE: profile {profile_id!r} targets Hopper H100 (sm_90), "
            "which is excluded from MARS-TITAN V15 Blackwell-only profiles "
            "(use rtx_5050_sm120, 1x_rtx_pro_6000_96g, 2x_rtx_pro_6000_192g, "
            "b200_sm100, or gb10_sm121)."
        )
    if key in (
        "2x_rtx_pro_6000",
        "dual_rtx_pro_6000",
        "2x_rtx_pro_6000_sm120",
        "2x_rtx_pro_6000_192g",
        "2x_rtx_pro_6000_192g_ddp",
        "2x_rtx_pro_6000_192g_fsdp",
        "2x_rtx_pro_6000_192g_zero2",
        "2x_colab_g4",
        "2x_colab_g4_sm120",
    ):
        suffix_smode: Literal["ddp", "zero2", "fsdp"] | None = None
        if key.endswith("_fsdp"):
            suffix_smode = "fsdp"
        elif key.endswith("_zero2"):
            suffix_smode = "zero2"
        elif key.endswith("_ddp"):
            suffix_smode = "ddp"
        if suffix_smode is not None:
            if explicit_smode is not None and explicit_smode != suffix_smode:
                raise ValueError(
                    f"CONFLICTING_SHARDING_MODE: profile {profile_id!r} encodes "
                    f"sharding_mode={suffix_smode!r}, conflicting with explicit "
                    f"sharding_mode={explicit_smode!r}"
                )
            eff_smode: Literal["ddp", "zero2", "fsdp"] = suffix_smode
        else:
            eff_smode = smode
        spec = HARDWARE_SPECS["sm_120"]
        pid_out = (
            "2x_rtx_pro_6000_192g"
            if key.startswith("2x_rtx_pro_6000_192g")
            else "2x_rtx_pro_6000_sm120"
        )
        return HardwareProfileRecord(
            profile_id=pid_out,
            device_name=(
                f"2x {spec.name} (192 GiB Aggregate / 96 GiB per Card, {eff_smode.upper()})"
            ),
            arch=spec.arch,
            verification_status="PARAMETERIZED_TARGET_PROFILE",
            vram_gb=round(2.0 * spec.vram_gb, 2),
            usable_vram_gb=round(2.0 * spec.usable_vram_gb, 2),
            fp32_strict_tflops=round(2.0 * spec.fp32_strict_tflops, 2),
            bandwidth_gbs=round(2.0 * spec.bandwidth_gbs, 2),
            sms=int(2 * spec.sms),
            cpu_cores=32,
            host_ram_gb=256.0,
            ccu_per_hour=round(2.0 * spec.ccu_per_hour, 2),
            max_workers=int(2 * spec.max_mps_workers),
            evidence_note=(
                f"Parameterized 2x RTX PRO 6000 Blackwell profile (2 x 96 GiB raw / "
                f"84 GiB usable per GPU; sharding_mode={eff_smode}; unsharded DDP strictly capped "
                "at 84 GiB/GPU; NOT local host)"
            ),
            num_gpus=2,
            per_device_vram_gb=round(float(spec.vram_gb), 2),
            per_device_usable_vram_gb=round(float(spec.usable_vram_gb), 2),
            is_unified_memory=False,
            sharding_mode=eff_smode,
        )
    raise ValueError(
        f"Unknown hardware profile {profile_id!r}; expected local, rtx_5050_sm120, b200_sm100, "
        "gb10_sm121, dgx_gb10_unified_le117g, 1x_rtx_pro_6000_96g, rtx_pro_6000_sm120, "
        "colab_g4_sm120, 2x_rtx_pro_6000_192g, or 2x_rtx_pro_6000_sm120"
    )


def build_unified_gb10_hardware_profile(
    *,
    host_total_bytes: int,
    host_available_bytes: int,
    gpu_total_bytes: int,
    max_total_system_gib: float = DEFAULT_MAX_UNIFIED_SYSTEM_GIB,
    min_os_headroom_gib: float = DEFAULT_MIN_OS_HEADROOM_GIB,
    safety_margin_gib: float = DEFAULT_UNIFIED_SAFETY_MARGIN_GIB,
    requested_fraction: float | None = None,
) -> HardwareProfileRecord:
    """Build dynamic DGX GB10 profile via `compute_safe_unified_cuda_memory_fraction`."""
    safe_frac = compute_safe_unified_cuda_memory_fraction(
        host_total_bytes=host_total_bytes,
        host_available_bytes=host_available_bytes,
        gpu_total_bytes=gpu_total_bytes,
        max_total_system_gib=max_total_system_gib,
        min_os_headroom_gib=min_os_headroom_gib,
        safety_margin_gib=safety_margin_gib,
        requested_fraction=requested_fraction,
    )
    gib = float(1024**3)
    gpu_gib = float(gpu_total_bytes) / gib
    host_gib = float(host_total_bytes) / gib
    host_used_gib = float(host_total_bytes - host_available_bytes) / gib
    raw_usable = safe_frac * gpu_gib
    # Floor to 1e-3 GiB so rounding NEVER exceeds max_total_system_gib or breaches OS headroom
    usable_gib = math.floor(raw_usable * 1000.0) / 1000.0
    if host_used_gib + usable_gib > float(max_total_system_gib):
        usable_gib = math.floor((float(max_total_system_gib) - host_used_gib) * 1000.0) / 1000.0
    if usable_gib <= 0.0:
        raise MemoryError(
            f"Insufficient unified-memory budget on GB10 after ceiling floor: "
            f"usable_gib={usable_gib:.4f} <= 0.0 (host_used={host_used_gib:.2f} GiB)"
        )
    spec = HARDWARE_SPECS["sm_121"]
    return HardwareProfileRecord(
        profile_id="gb10_sm121_unified_dynamic",
        device_name=f"{spec.name} (Dynamic Unified Cap <= {float(max_total_system_gib):.1f} GiB)",
        arch="sm_121",
        verification_status="PARAMETERIZED_TARGET_PROFILE",
        vram_gb=round(gpu_gib, 3),
        usable_vram_gb=usable_gib,
        fp32_strict_tflops=spec.fp32_strict_tflops,
        bandwidth_gbs=spec.bandwidth_gbs,
        sms=spec.sms,
        cpu_cores=20,
        host_ram_gb=round(host_gib, 3),
        ccu_per_hour=spec.ccu_per_hour,
        max_workers=1,
        evidence_note=(
            f"Dynamic DGX GB10 unified budget via compute_safe_unified_cuda_memory_fraction "
            f"(host_used={host_used_gib:.2f} GiB, safe_frac={safe_frac:.4f}, "
            f"usable={usable_gib:.3f} GiB, max_total_system={float(max_total_system_gib):.1f} GiB)"
        ),
        num_gpus=1,
        per_device_vram_gb=round(gpu_gib, 3),
        per_device_usable_vram_gb=usable_gib,
        is_unified_memory=True,
        sharding_mode="ddp",
        baseline_host_used_gb=round(host_used_gib, 3),
    )


def compute_hardware_memory_headroom(
    hardware: str | HardwareProfileRecord,
    *,
    meminfo_path: str | Path | None = None,
    host_total_bytes: int | None = None,
    host_available_bytes: int | None = None,
    max_total_system_gib: float = DEFAULT_MAX_UNIFIED_SYSTEM_GIB,
    min_os_headroom_gib: float = DEFAULT_MIN_OS_HEADROOM_GIB,
    safety_margin_gib: float = DEFAULT_UNIFIED_SAFETY_MARGIN_GIB,
    min_discrete_host_os_headroom_gib: float = 16.0,
    sharding_mode: str | None = None,
) -> dict[str, Any]:
    """Compute unified (`<= 117 GiB`) vs discrete (`/proc/meminfo` host) dynamic headroom."""
    max_uni_gb = _assert_finite_float(max_total_system_gib, "max_total_system_gib")
    if max_uni_gb <= 0.0:
        raise ValueError(f"max_total_system_gib must be > 0.0, got {max_uni_gb}")
    min_os_gb = _assert_finite_float(min_os_headroom_gib, "min_os_headroom_gib")
    if min_os_gb <= 0.0:
        raise ValueError(f"min_os_headroom_gib must be > 0.0, got {min_os_gb}")
    margin_gb = _assert_finite_float(safety_margin_gib, "safety_margin_gib")
    if margin_gb <= 0.0:
        raise ValueError(f"safety_margin_gib must be > 0.0, got {margin_gb}")
    disc_os_gb = _assert_finite_float(
        min_discrete_host_os_headroom_gib, "min_discrete_host_os_headroom_gib"
    )
    if disc_os_gb < 0.0:
        raise ValueError(f"min_discrete_host_os_headroom_gib must be >= 0.0, got {disc_os_gb}")

    hw = (
        hardware
        if isinstance(hardware, HardwareProfileRecord)
        else get_hardware_profile(
            hardware,
            sharding_mode=sharding_mode,
        )
    )
    smode = hw.sharding_mode if sharding_mode is None else _normalize_sharding_mode(sharding_mode)
    _validate_hardware_profile_invariants(hw, eff_sharding=smode)
    if (host_total_bytes is None) != (host_available_bytes is None):
        raise ValueError(
            "Partial host memory telemetry: provide BOTH host_total_bytes and host_available_bytes"
        )

    h_tot_b: int | None = None
    h_avail_b: int | None = None
    if host_total_bytes is not None and host_available_bytes is not None:
        h_tot_b = _require_strict_int(host_total_bytes, "host_total_bytes", min_value=1)
        h_avail_b = _require_strict_int(host_available_bytes, "host_available_bytes", min_value=1)
        if h_avail_b > h_tot_b:
            raise ValueError(
                f"host_available_bytes ({h_avail_b}) cannot exceed host_total_bytes ({h_tot_b})"
            )
    elif meminfo_path is not None:
        h_tot_b, h_avail_b = read_linux_proc_meminfo_bytes(meminfo_path)

    gib = float(1024**3)
    if hw.effective_is_unified_memory:
        if h_tot_b is not None and h_avail_b is not None:
            dyn_hw = build_unified_gb10_hardware_profile(
                host_total_bytes=h_tot_b,
                host_available_bytes=h_avail_b,
                gpu_total_bytes=h_tot_b,
                max_total_system_gib=max_uni_gb,
                min_os_headroom_gib=min_os_gb,
                safety_margin_gib=margin_gb,
            )
            tot_gb = float(h_tot_b) / gib
            used_gb = float(h_tot_b - h_avail_b) / gib
            usable_gb = float(dyn_hw.usable_vram_gb)
        else:
            tot_gb = float(hw.vram_gb)
            if hw.baseline_host_used_gb is not None:
                used_gb = float(hw.baseline_host_used_gb)
                if (
                    max_uni_gb == DEFAULT_MAX_UNIFIED_SYSTEM_GIB
                    and min_os_gb == DEFAULT_MIN_OS_HEADROOM_GIB
                    and margin_gb == DEFAULT_UNIFIED_SAFETY_MARGIN_GIB
                ):
                    usable_gb = float(hw.effective_per_device_usable_vram_gb)
                else:
                    h_tot_est = max(2, int(round(tot_gb * gib)))
                    h_avail_est = max(1, h_tot_est - int(round(used_gb * gib)))
                    dyn_hw = build_unified_gb10_hardware_profile(
                        host_total_bytes=h_tot_est,
                        host_available_bytes=h_avail_est,
                        gpu_total_bytes=h_tot_est,
                        max_total_system_gib=max_uni_gb,
                        min_os_headroom_gib=min_os_gb,
                        safety_margin_gib=margin_gb,
                    )
                    usable_gb = float(dyn_hw.usable_vram_gb)
            else:
                usable_gb = float(hw.effective_per_device_usable_vram_gb)
                used_gb = max(0.0, tot_gb - usable_gb - min_os_gb - margin_gb)
        return {
            "profile_id": hw.profile_id,
            "arch": hw.arch,
            "is_unified_memory": True,
            "num_gpus": 1,
            "sharding_mode": "ddp",
            "per_device_vram_gb": round(tot_gb, 3),
            "per_device_usable_vram_gb": round(usable_gb, 3),
            "aggregate_vram_gb": round(tot_gb, 3),
            "aggregate_usable_vram_gb": round(usable_gb, 3),
            "total_host_ram_gb": round(tot_gb, 3),
            "usable_host_ram_gb": round(usable_gb, 3),
            "host_used_gb": round(used_gb, 3),
            "max_unified_system_gib": float(max_uni_gb),
            "bema_cpu_offload_allowed": False,
        }

    if h_tot_b is not None and h_avail_b is not None:
        tot_host_gb = float(h_tot_b) / gib
        avail_host_gb = float(h_avail_b) / gib
        used_host_gb = tot_host_gb - avail_host_gb
        usable_host_gb = max(0.0, avail_host_gb - disc_os_gb)
    else:
        tot_host_gb = float(hw.host_ram_gb) if hw.host_ram_gb > 0.0 else 176.0
        used_host_gb = 0.0
        usable_host_gb = max(0.0, tot_host_gb - disc_os_gb)

    return {
        "profile_id": hw.profile_id,
        "arch": hw.arch,
        "is_unified_memory": False,
        "num_gpus": int(hw.num_gpus),
        "sharding_mode": smode,
        "per_device_vram_gb": round(hw.effective_per_device_vram_gb, 3),
        "per_device_usable_vram_gb": round(hw.effective_per_device_usable_vram_gb, 3),
        "aggregate_vram_gb": round(float(hw.vram_gb), 3),
        "aggregate_usable_vram_gb": round(float(hw.usable_vram_gb), 3),
        "total_host_ram_gb": round(tot_host_gb, 3),
        "usable_host_ram_gb": round(usable_host_gb, 3),
        "host_used_gb": round(used_host_gb, 3),
        "max_unified_system_gib": None,
        "bema_cpu_offload_allowed": (hw.arch != "cpu"),
    }


@dataclass(frozen=True, slots=True)
class EffectiveInfoInputs:
    """Inputs for mathematically defensible Effective Independent Information `N_eff`."""

    market: MarketId | str
    # Per-horizon unique sessions: `(horizon_code -> (ds1_sess, ds2_sess, shared_sess))`
    # OR exact key sets in `ds1_observation_keys` / `ds2_observation_keys`
    horizon_session_counts: Mapping[str, tuple[int, int, int]]
    # Lag autocorrelations per horizon (e.g. `{"H_1D": (0.05, 0.02)}`)
    horizon_autocorrelations: Mapping[str, Sequence[float]]
    # Cross-sectional correlation matrix OR non-negative eigenvalues (same or per-horizon)
    cross_sectional_spectrum: np.ndarray
    spectrum_is_eigenvalues: bool = False
    # Tri-state modality counts `(n_fresh, n_stale_pit, n_era_absent)` across observations
    modality_tristate_counts: tuple[int, int, int] = (1, 0, 0)
    stale_pit_weight: float = 0.35
    # Optional explicit `(asset_uid, session_ts_ns, horizon_code)` key lists for exact deduplication
    ds1_observation_keys: Sequence[tuple[int, int, str]] | None = None
    ds2_observation_keys: Sequence[tuple[int, int, str]] | None = None


@dataclass(frozen=True, slots=True)
class EffectiveInfoBreakdown:
    """Auditable decomposition from raw row count to Effective Independent Information `N_eff`."""

    market: str
    raw_total_ds1_plus_ds2: int
    shared_cross_dataset_duplicates: int
    deduplicated_unique_observations: int
    cross_sectional_nominal_n: int
    cross_sectional_effective_rank: float
    modality_richness_factor: float
    per_horizon_n_eff: dict[str, float]
    per_horizon_g_nw: dict[str, float]
    per_horizon_overlap_len: dict[str, int]
    n_eff_total: float
    effective_info_ratio: float


@dataclass(frozen=True, slots=True)
class FamilyAutoSizePlan:
    """Automatically sized hyperparameters & FP32 VRAM plan for ONE canonical family (`F1`-`F5`)."""

    family_id: str
    market: str
    width: int
    depth: int
    context_len: int
    batch_size: int
    lr: float
    weight_decay: float
    dropout: float
    param_budget: int
    chinchilla_fin_ratio: float
    est_peak_vram_gb: float
    gradient_checkpointing: bool
    zero_copy_streaming: bool
    hardware_target: str
    hardware_verification_status: Literal["LOCALLY_VERIFIED_HOST", "PARAMETERIZED_TARGET_PROFILE"]
    n_eff_observations: float
    raw_observations: int
    effective_info_ratio: float
    agc_mode: str
    preserve_phase_norm: bool
    reset_fast_memory_on_transfer: bool
    precision_policy: Literal["strict_ieee_fp32"] = "strict_ieee_fp32"
    allow_tf32: Literal[False] = False
    autocast_enabled: Literal[False] = False
    matmul_precision: Literal["highest"] = "highest"
    bytes_per_param_optimizer_fp32: int = 16
    muon_lr: float = 0.0
    adamw_weight_decay: float = 0.0
    mup_base_width: int = 64
    completep_depth_alpha: float = 1.0
    rho_sde: float = 1.0
    pre_cooldown_vram_gb: float = 0.0
    cooldown_vram_gb: float = 0.0
    sharding_mode: Literal["ddp", "zero2", "fsdp"] = "ddp"
    bema_cpu_offload: bool = False
    frozen_shadowed_params: int = 0
    host_bema_offload_gb: float = 0.0
    per_device_usable_vram_gb: float = 0.0


# Canonical verified Mode-A (< 2024-01-01T00:00:00Z) full-dataset specifications (#3065 Sec 1.1)
V15_MOM0_PRE_COOLDOWN_BYTES_PER_PARAM: int = 16  # muon_momentum=0.0: param+grad+x+z
V15_PRE_COOLDOWN_BYTES_PER_PARAM: int = 20  # param(4)+grad(4)+x(4)+z(4)+mom/v(4)
V15_MOM0_BEMA_COOLDOWN_BYTES_PER_PARAM: int = 24  # muon_momentum=0.0 + bema_anchor + bema_ema
V15_LAZY_BEMA_COOLDOWN_BYTES_PER_PARAM: int = 28  # 20 + bema_anchor(4) + bema_ema(4)
V15_EAGER_BEMA_BYTES_PER_PARAM: int = 36  # legacy eager 4x BEMA buffers
BEMA_OFFLOAD_PINNED_RING_GIB: float = 64.0 / 1024.0  # 4 x 16 MiB = 64 MiB pinned D2H ring
V15_ADAMW_WD_MAX_CAP: float = 0.10  # prevents 0.480 WD blow-up on AdamW groups at D=2048..4096
V15_MUON_WD_MAX_CAP: float = 0.10  # prevents >0.10 Muon WD blow-up at large batch_ratio (bs=64)
V15_CANONICAL_4B_WIDTH_LADDER: tuple[int, ...] = (
    4160,
    4352,
    4608,
    4736,
    4992,
    5120,
    5632,
    6144,
)
_V15_4B_DEPTH_BY_FAMILY: Mapping[str, int] = MappingProxyType(
    {
        "F1": 6,
        "F2": 6,
        "F3": 8,
        "F4": 6,
        "F5": 6,
    }
)

V15_FULL_DATASET_SPECS: Mapping[str, Mapping[str, Any]] = {
    "DS1": {
        "date_span": "1926-07-01..2023-12-31",
        "canonical_unique_instruments": 48_791,
        "total_sessions": 36_787,
        "total_rows": 67_847_230,
        "joint_peak_active_assets": 15_030,
        "peak_active_assets": {"US": 10_370, "CN": 5_082, "CRYPTO": 375, "JOINT": 15_030},
        "canonical_instruments_by_market": {
            "US": 42_045,
            "CN": 6_241,
            "CRYPTO": 431,
            "JOINT": 48_791,
        },
        "sessions_by_market": {"US": 25_648, "CN": 7_746, "CRYPTO": 3_393, "JOINT": 36_787},
        "logical_phys_dim": {"US": 365, "CN": 370, "CRYPTO": 192, "JOINT": 370},
        "physical_panel_dim": {"US": 253, "CN": 258, "CRYPTO": 80, "JOINT": 258},
    },
    "DS2": {
        "date_span": "2000-01-03..2023-12-31",
        "canonical_unique_instruments": 21_049,
        "total_sessions": 15_246,
        "total_rows": 46_384_738,
        "joint_peak_active_assets": 15_030,
        "peak_active_assets": {"US": 9_573, "CN": 5_082, "CRYPTO": 375, "JOINT": 15_030},
        "canonical_instruments_by_market": {
            "US": 15_300,
            "CN": 5_318,
            "CRYPTO": 431,
            "JOINT": 21_049,
        },
        "sessions_by_market": {"US": 6_037, "CN": 5_816, "CRYPTO": 3_393, "JOINT": 15_246},
        "logical_phys_dim": {"US": 365, "CN": 370, "CRYPTO": 192, "JOINT": 370},
        "physical_panel_dim": {"US": 253, "CN": 258, "CRYPTO": 80, "JOINT": 258},
    },
}

# Exact meta-device-calibrated full-stack (Backbone + V15 Native Bundle + Wave-3 + Wave-4)
# quadratic & linear parameter coefficients per canonical family (#3065 Sec 1.4):
# At D=2048, L=4: F1=683.9M, F2=718.2M, F3=888.4M, F4=800.3M, F5=932.3M;
# exact per-layer backbone slope = 4*D^2 + D measured across L in {2, 3, 4, 6}.
V15_FULLSTACK_FAMILY_COEFFS: Mapping[str, Mapping[str, float]] = {
    "F1": {
        "backbone_base_d2": 37.3,
        "per_layer_d2": 4.0,
        "v15_native_d2": 30.5,
        "wave3_d2": 62.3,
        "wave4_d2": 16.0,
        "linear_d": 2000.0,
        "phys_d_mult": 4.0,
        "base_experts": 1.0,
    },
    "F2": {
        "backbone_base_d2": 46.9,
        "per_layer_d2": 4.0,
        "v15_native_d2": 30.5,
        "wave3_d2": 56.75,
        "wave4_d2": 20.0,
        "linear_d": 2100.0,
        "phys_d_mult": 4.0,
        "base_experts": 1.0,
    },
    "F3": {
        "backbone_base_d2": 90.5,
        "per_layer_d2": 4.0,
        "v15_native_d2": 30.5,
        "wave3_d2": 57.75,
        "wave4_d2": 16.0,
        "linear_d": 2100.0,
        "phys_d_mult": 4.0,
        "base_experts": 8.0,
    },
    "F4": {
        "backbone_base_d2": 60.5,
        "per_layer_d2": 4.0,
        "v15_native_d2": 30.5,
        "wave3_d2": 62.75,
        "wave4_d2": 20.0,
        "linear_d": 2100.0,
        "phys_d_mult": 4.0,
        "base_experts": 1.0,
    },
    "F5": {
        "backbone_base_d2": 91.5,
        "per_layer_d2": 4.0,
        "v15_native_d2": 30.5,
        "wave3_d2": 67.3,
        "wave4_d2": 16.0,
        "linear_d": 2000.0,
        "phys_d_mult": 4.0,
        "base_experts": 8.0,
    },
}


# Calibrated V15 full-stack tier coefficients distinguishing DS2 (US_2013 canonical) vs
# DS1_MM3 (US_2015 MM3) trainable parameters AND exact frozen_shadowed_params (+4 B/p static VRAM,
# 0 B/p optimizer state), matching ALL 24 #3160/#3186 meta-device ground truths within < 0.35%.
V15_FULLSTACK_TIER_COEFFS: Mapping[str, Mapping[str, float]] = MappingProxyType(
    {
        "F1": MappingProxyType(
            {
                "backbone_base_d2_ds2": 18.53,
                "backbone_base_d2_ds1_mm3": 30.35,
                "per_layer_d2": 4.0,
                "v15_native_d2": 30.5,
                "wave3_d2": 62.30,
                "wave4_d2": 16.0,
                "linear_d": 2000.0,
                "phys_d_mult": 4.0,
                "frozen_d2": 7.0,
                "frozen_d1": 47.0,
                "base_experts": 1.0,
            }
        ),
        "F2": MappingProxyType(
            {
                "backbone_base_d2_ds2": 31.00,
                "backbone_base_d2_ds1_mm3": 45.00,
                "per_layer_d2": 4.0,
                "v15_native_d2": 30.5,
                "wave3_d2": 56.75,
                "wave4_d2": 20.0,
                "linear_d": 2100.0,
                "phys_d_mult": 4.0,
                "frozen_d2": 2.0,
                "frozen_d1": 30.0,
                "base_experts": 1.0,
            }
        ),
        "F3": MappingProxyType(
            {
                "backbone_base_d2_ds2": 77.93,
                "backbone_base_d2_ds1_mm3": 80.10,
                "per_layer_d2": 4.0,
                "v15_native_d2": 30.5,
                "wave3_d2": 57.75,
                "wave4_d2": 16.0,
                "linear_d": 2100.0,
                "phys_d_mult": 4.0,
                "frozen_d2": 6.0,
                "frozen_d1": 34.0,
                "base_experts": 6.0,
            }
        ),
        "F4": MappingProxyType(
            {
                "backbone_base_d2_ds2": 44.00,
                "backbone_base_d2_ds1_mm3": 56.05,
                "per_layer_d2": 4.0,
                "v15_native_d2": 30.5,
                "wave3_d2": 62.75,
                "wave4_d2": 20.0,
                "linear_d": 2100.0,
                "phys_d_mult": 4.0,
                "frozen_d2": 4.5,
                "frozen_d1": 76.0,
                "base_experts": 1.0,
            }
        ),
        "F5": MappingProxyType(
            {
                "backbone_base_d2_ds2": 89.57,
                "backbone_base_d2_ds1_mm3": 90.00,
                "per_layer_d2": 4.0,
                "v15_native_d2": 30.5,
                "wave3_d2": 67.30,
                "wave4_d2": 16.0,
                "linear_d": 2000.0,
                "phys_d_mult": 4.0,
                "frozen_d2": 4.0,
                "frozen_d1": 17.0,
                "base_experts": 8.0,
            }
        ),
    }
)


def estimate_v15_family_parameter_breakdown(
    *,
    family_id: str,
    width: int,
    depth: int,
    multimodal_tier: Literal["DS2", "DS1_MM3"] = "DS2",
    phys_dim: int | None = None,
    num_experts: int | None = None,
) -> dict[str, Any]:
    """Calibrated V15 full-stack trainable vs `frozen_shadowed_params` breakdown (`MEM-BUG-06`).

    Parameterizes `multimodal_tier` (`DS2` US_2013 canonical vs `DS1_MM3` US_2015 multimodal MM3)
    and separates `trainable_params` (`16/20/24/28 B/p`) from `frozen_shadowed_params`
    (`+4 B/p` static VRAM only, `0 B/p` optimizer state), matching all 24 `#3160`/`#3186`
    meta-device ground truths (`500M / 1B / 4B`, `F1..F5`) within `< 0.35%`.
    """
    fid = _assert_canonical_family(family_id)
    d_i = _require_strict_int(width, "width", min_value=1, max_value=16384)
    l_i = _require_strict_int(depth, "depth", min_value=1, max_value=64)
    tier = _normalize_multimodal_tier(multimodal_tier)
    p_i = (
        (253 if tier == "DS1_MM3" else 169)
        if phys_dim is None
        else _require_strict_int(phys_dim, "phys_dim", min_value=1)
    )
    c = V15_FULLSTACK_TIER_COEFFS[fid]
    bb_base = c["backbone_base_d2_ds1_mm3"] if tier == "DS1_MM3" else c["backbone_base_d2_ds2"]
    extra_exp_d2 = 0.0
    if num_experts is not None:
        e_i = _require_strict_int(num_experts, "num_experts", min_value=1)
        if fid in ("F3", "F5"):
            base_e = int(c["base_experts"])
            if e_i != base_e:
                extra_exp_d2 = max(-0.5 * bb_base, 4.0 * float(e_i - base_e))

    d2 = float(d_i * d_i)
    bb_d2 = bb_base + c["per_layer_d2"] * float(l_i) + extra_exp_d2
    backbone_params = int(round(bb_d2 * d2 + (c["phys_d_mult"] * float(p_i) + float(l_i)) * d_i))
    v15_native_params = int(round(c["v15_native_d2"] * d2 + 1806.0 * d_i))
    wave3_params = int(round(c["wave3_d2"] * d2 + (c["linear_d"] - 1806.0 - 42.0) * d_i))
    wave4_params = int(round(c["wave4_d2"] * d2 + 42.0 * d_i))
    trainable_params = backbone_params + v15_native_params + wave3_params + wave4_params
    frozen_shadowed_params = int(round(c["frozen_d2"] * d2 + c["frozen_d1"] * float(d_i)))
    gib = float(1024**3)
    return {
        "family_id": fid,
        "width": d_i,
        "depth": l_i,
        "multimodal_tier": tier,
        "phys_dim": p_i,
        "backbone_params": backbone_params,
        "v15_native_params": v15_native_params,
        "wave3_params": wave3_params,
        "wave4_params": wave4_params,
        "trainable_params": trainable_params,
        "frozen_shadowed_params": frozen_shadowed_params,
        "total_resident_params": trainable_params + frozen_shadowed_params,
        "frozen_static_vram_gb": round((4.0 * float(frozen_shadowed_params)) / gib, 4),
    }


def estimate_v15_fullstack_params_and_vram(
    *,
    family_id: str,
    width: int,
    depth: int,
    n_assets: int,
    phys_dim: int = 365,
    batch_size: int = 1,
    gradient_checkpointing: bool = True,
    zero_copy: bool = True,
    bytes_per_param: int = V15_LAZY_BEMA_COOLDOWN_BYTES_PER_PARAM,
    num_experts: int | None = None,
    allocator_frag_mult: float = 1.15,
    multimodal_tier: Literal["DS2", "DS1_MM3"] | None = None,
    bema_cpu_offload: bool = False,
    is_unified_memory: bool = False,
    sharding_mode: str = "ddp",
    num_gpus: int = 1,
) -> dict[str, Any]:
    """Meta-device-calibrated pure-IEEE-FP32 full-stack parameter & VRAM estimator (`F1..F5`).

    Models the complete V15 production stack (`Backbone + V15 Native Bundle + Wave-3 + Wave-4`),
    real `ScheduleFreeMuonOptimizer` state (`16/20 B/p` pre-cooldown, `24/28 B/p` lazy-BEMA
    cooldown, discrete-only `bema_cpu_offload=True` moving `8 B/p` to Host DDR5 + `64 MiB` ring
    while strictly claiming `0 B` saved on `is_unified_memory=True`), multi-GPU `ddp` vs `zero2`
    vs `fsdp` per-GPU sharding, `frozen_shadowed_params` (`+4 B/p` static VRAM), and real
    checkpointed vs uncheckpointed activations scaled linearly by `batch_size`.
    """
    fid = _assert_canonical_family(family_id)
    d_i = _require_strict_int(width, "width", min_value=1, max_value=16384)
    l_i = _require_strict_int(depth, "depth", min_value=1, max_value=64)
    n_i = _require_strict_int(n_assets, "n_assets", min_value=1)
    p_i = _require_strict_int(phys_dim, "phys_dim", min_value=1)
    b_i = _require_strict_int(batch_size, "batch_size", min_value=1)
    ckpt_b = _require_strict_bool(gradient_checkpointing, "gradient_checkpointing")
    zc_b = _require_strict_bool(zero_copy, "zero_copy")
    offload_b = _require_strict_bool(bema_cpu_offload, "bema_cpu_offload")
    unified_b = _require_strict_bool(is_unified_memory, "is_unified_memory")
    smode = _normalize_sharding_mode(sharding_mode)
    g_i = _require_strict_int(num_gpus, "num_gpus", min_value=1)
    if smode in ("fsdp", "zero2") and g_i < 2:
        raise ValueError(
            f"SHARDING_REQUIRES_MULTI_GPU: sharding_mode={smode!r} requires num_gpus >= 2, "
            f"got num_gpus={g_i}"
        )
    bpp_i = _require_strict_int(bytes_per_param, "bytes_per_param", min_value=4)
    if bpp_i not in (16, 20, 24, 28, 36):
        raise ValueError(
            f"bytes_per_param must be one of (16, 20, 24, 28, 36) IEEE FP32 states, got {bpp_i}"
        )
    frag_f = _assert_finite_float(allocator_frag_mult, "allocator_frag_mult")
    if frag_f < 1.0:
        raise ValueError(f"allocator_frag_mult must be >= 1.0, got {frag_f}")

    tier_norm = None if multimodal_tier is None else _normalize_multimodal_tier(multimodal_tier)
    gib = float(1024**3)

    if tier_norm is not None:
        brk = estimate_v15_family_parameter_breakdown(
            family_id=fid,
            width=d_i,
            depth=l_i,
            multimodal_tier=tier_norm,
            phys_dim=p_i,
            num_experts=num_experts,
        )
        backbone_params = int(brk["backbone_params"])
        v15_native_params = int(brk["v15_native_params"])
        wave3_params = int(brk["wave3_params"])
        wave4_params = int(brk["wave4_params"])
        trainable_params = int(brk["trainable_params"])
        frozen_shadowed_params = int(brk["frozen_shadowed_params"])
        total_params = trainable_params
        total_resident_params = int(brk["total_resident_params"])
        include_frozen_vram = True
    else:
        c = V15_FULLSTACK_FAMILY_COEFFS[fid]
        extra_exp_d2 = 0.0
        if num_experts is not None:
            e_i = _require_strict_int(num_experts, "num_experts", min_value=1)
            if fid in ("F3", "F5"):
                base_e = int(c["base_experts"])
                if e_i != base_e:
                    extra_exp_d2 = max(
                        -0.5 * c["backbone_base_d2"],
                        4.0 * float(e_i - base_e),
                    )
        d2 = float(d_i * d_i)
        bb_d2 = c["backbone_base_d2"] + c["per_layer_d2"] * float(l_i) + extra_exp_d2
        backbone_params = int(
            round(bb_d2 * d2 + (c["phys_d_mult"] * float(p_i) + float(l_i)) * d_i)
        )
        v15_native_params = int(round(c["v15_native_d2"] * d2 + 1806.0 * d_i))
        wave3_params = int(round(c["wave3_d2"] * d2 + (c["linear_d"] - 1806.0 - 42.0) * d_i))
        wave4_params = int(round(c["wave4_d2"] * d2 + 42.0 * d_i))
        total_params = backbone_params + v15_native_params + wave3_params + wave4_params
        tc_frz = V15_FULLSTACK_TIER_COEFFS[fid]
        frozen_shadowed_params = int(
            round(tc_frz["frozen_d2"] * d2 + tc_frz["frozen_d1"] * float(d_i))
        )
        trainable_params = max(1, total_params - frozen_shadowed_params)
        total_resident_params = total_params
        include_frozen_vram = False

    def _per_gpu_bpp(raw_bpp: int) -> float:
        if smode == "ddp":
            return float(raw_bpp)
        if smode == "zero2":
            return 4.0 + float(max(0, raw_bpp - 4)) / float(g_i)
        return float(raw_bpp) / float(g_i)

    # Lazy BEMA CPU offload only applies when BEMA is active (bpp_i in (24, 28), 8 B/p BEMA).
    # Pre-cooldown (16, 20 B/p) has 0 lazy BEMA allocated; eager 36 B/p is unoffloaded.
    bema_offload_applicable = offload_b and (bpp_i in (24, 28))
    eff_offload = bema_offload_applicable and (not unified_b)
    ring_gb = BEMA_OFFLOAD_PINNED_RING_GIB if bema_offload_applicable else 0.0
    if eff_offload:
        sel_gpu_bpp_raw = bpp_i - 8
        offload_bpp = 8
    else:
        sel_gpu_bpp_raw = bpp_i
        offload_bpp = 0

    frz_div = float(g_i) if smode == "fsdp" else 1.0
    frozen_vram_gb = (4.0 * float(frozen_shadowed_params) / frz_div) / gib
    extra_frz_gb = frozen_vram_gb if include_frozen_vram else 0.0

    pre_cool_bpp_eff = (
        V15_MOM0_PRE_COOLDOWN_BYTES_PER_PARAM
        if bpp_i in (16, 24)
        else V15_PRE_COOLDOWN_BYTES_PER_PARAM
    )
    cool_bpp_eff = (
        V15_MOM0_BEMA_COOLDOWN_BYTES_PER_PARAM
        if bpp_i in (16, 24)
        else V15_LAZY_BEMA_COOLDOWN_BYTES_PER_PARAM
    )
    static_pre_cool_gb = (_per_gpu_bpp(pre_cool_bpp_eff) * float(total_params)) / gib + extra_frz_gb
    static_cool_gb = (_per_gpu_bpp(cool_bpp_eff) * float(total_params)) / gib + extra_frz_gb
    static_eager_bema_gb = (
        _per_gpu_bpp(V15_EAGER_BEMA_BYTES_PER_PARAM) * float(total_params)
    ) / gib + extra_frz_gb
    static_sel_gb = (_per_gpu_bpp(sel_gpu_bpp_raw) * float(total_params)) / gib + extra_frz_gb

    if eff_offload:
        saved_bpp = _per_gpu_bpp(bpp_i) - _per_gpu_bpp(sel_gpu_bpp_raw)
        bema_offload_vram_saved_gb = (saved_bpp * float(total_params)) / gib
    else:
        bema_offload_vram_saved_gb = 0.0

    host_copies = float(g_i) if smode == "ddp" else 1.0
    host_bema_offload_gb = (
        (host_copies * (float(offload_bpp) * float(total_params)) / gib + float(g_i) * ring_gb)
        if eff_offload and offload_bpp > 0
        else (ring_gb if bema_offload_applicable and unified_b else 0.0)
    )

    # Calibrated against #3065 Table 1.5 & Blueprint Sec 2.2 (selective checkpointing + chunked HED)
    per_session_act_ckpt_gb = (
        float(n_i) * float(d_i) * (16.0 + 4.0 * float(l_i)) * 4.0
        + float(n_i) * float(p_i) * 16.0 * 4.0
    ) / gib
    per_session_act_gb = per_session_act_ckpt_gb if ckpt_b else (12.0 * per_session_act_ckpt_gb)
    act_vram_gb = float(b_i) * per_session_act_gb

    buf_gb = 0.02 if zc_b else min(27.6, (float(n_i) * float(p_i) * 1200.0 * 4.0) / gib)
    if tier_norm is not None:
        if d_i <= 1024:
            transient_gb = 1.20
        elif d_i <= 1920:
            transient_gb = 2.00
        elif d_i <= 2688:
            transient_gb = 2.85
        else:
            transient_gb = 4.70
        pre_cool_alloc_gb = static_pre_cool_gb + act_vram_gb + transient_gb
        cool_alloc_gb = static_cool_gb + act_vram_gb + transient_gb
        peak_alloc_gb = static_sel_gb + ring_gb + act_vram_gb + transient_gb
        # Under expandable_segments:True VMM, persistent static slabs are 1.0x contiguous;
        # allocator_frag_mult applies strictly to dynamic activations & transient workspaces.
        est_reserved_gb = static_sel_gb + ring_gb + (act_vram_gb + transient_gb) * frag_f
        est_total_gb = est_reserved_gb + buf_gb
    else:
        if d_i <= 1024:
            transient_gb = 0.85
        else:
            n_extra = min(1.0, max(0.0, float(n_i - 10_370) / 4_660.0))
            transient_gb = 1.10 + 0.30 * n_extra
        pre_cool_alloc_gb = static_pre_cool_gb + act_vram_gb + transient_gb
        cool_alloc_gb = static_cool_gb + act_vram_gb + transient_gb
        peak_alloc_gb = static_sel_gb + ring_gb + act_vram_gb + transient_gb
        est_reserved_gb = peak_alloc_gb * frag_f
        est_total_gb = est_reserved_gb + buf_gb

    return {
        "family_id": fid,
        "width": d_i,
        "depth": l_i,
        "n_assets": n_i,
        "phys_dim": p_i,
        "batch_size": b_i,
        "gradient_checkpointing": ckpt_b,
        "zero_copy": zc_b,
        "bytes_per_param": bpp_i,
        "multimodal_tier": tier_norm if tier_norm is not None else "legacy_mm3",
        "backbone_params": backbone_params,
        "v15_native_params": v15_native_params,
        "wave3_params": wave3_params,
        "wave4_params": wave4_params,
        "trainable_params": trainable_params,
        "frozen_shadowed_params": frozen_shadowed_params,
        "total_resident_params": total_resident_params,
        "total_params": total_params,
        "frozen_vram_gb": round(frozen_vram_gb, 4),
        "bema_cpu_offload": offload_b,
        "bema_cpu_offload_effective": eff_offload,
        "bema_pinned_ring_gb": round(ring_gb, 4),
        "bema_offload_vram_saved_gb": round(bema_offload_vram_saved_gb, 3),
        "host_bema_offload_gb": round(host_bema_offload_gb, 3),
        "is_unified_memory": unified_b,
        "sharding_mode": smode,
        "num_gpus": g_i,
        "static_pre_cooldown_gb": round(static_pre_cool_gb, 3),
        "static_cooldown_gb": round(static_cool_gb, 3),
        "static_eager_bema_gb": round(static_eager_bema_gb, 3),
        "per_gpu_static_vram_gb": round(static_sel_gb, 3),
        "per_session_act_vram_gb": round(per_session_act_gb, 4),
        "act_vram_gb": round(act_vram_gb, 3),
        "transient_overhead_gb": round(transient_gb, 3),
        "pre_cooldown_alloc_gb": round(pre_cool_alloc_gb, 3),
        "cooldown_alloc_gb": round(cool_alloc_gb, 3),
        "peak_alloc_vram_gb": round(peak_alloc_gb, 3),
        "session_buf_vram_gb": round(buf_gb, 3),
        "est_reserved_vram_gb": round(est_reserved_gb, 3),
        "est_total_vram_gb": round(est_total_gb, 3),
        "per_gpu_est_total_vram_gb": round(est_total_gb, 3),
        "aggregate_est_total_vram_gb": round(est_total_gb * float(g_i), 3),
    }


def compute_unified_v15_mup_completep_transfer(
    *,
    family_id: str,
    target_width: int,
    target_depth: int,
    base_width: int | None = None,
    base_depth: int | None = None,
    depth_alpha: float | None = None,
    batch_ratio: float = 1.0,
    duration_ratio: float = 1.0,
    base_lr_override: float | None = None,
    weight_decay_override: float | None = None,
    adamw_wd_cap: float = V15_ADAMW_WD_MAX_CAP,
    muon_wd_cap: float = V15_MUON_WD_MAX_CAP,
) -> dict[str, Any]:
    """Canonical unified `muP` / `Complete(d)P` / Modular Duality transfer (`d_base=64`).

    Delegates directly to `v15_hpo_and_scaling_verifier.py` so `verifier`,
    `full_dataset_autosize_hpo_fp32.py`, and `metrics_45_autosize_audit.py` have `0.0`
    LR divergence, exact `rho_sde = sqrt(batch_ratio / duration_ratio)`, exact per-family
    `gamma_muon` (`1.4..1.6`), and `adamw_hidden_wd <= adamw_wd_cap` (eliminating `0.480` blow-up).
    """
    from mars_titan.v15.tier_b.v15_hpo_and_scaling_verifier import (
        COMPLETEP_ALPHA_DEFAULT,
        PROXY_BASE_DEPTH_DEFAULT,
        PROXY_BASE_WIDTH_DEFAULT,
        compute_mup_completep_param_scales,
        transfer_v15_preset_to_width,
    )

    fid = _assert_canonical_family(family_id)
    d0 = (
        PROXY_BASE_WIDTH_DEFAULT
        if base_width is None
        else _require_strict_int(base_width, "base_width", min_value=1)
    )
    l0 = (
        PROXY_BASE_DEPTH_DEFAULT
        if base_depth is None
        else _require_strict_int(base_depth, "base_depth", min_value=1)
    )
    d1 = _require_strict_int(target_width, "target_width", min_value=1)
    l1 = _require_strict_int(target_depth, "target_depth", min_value=1)
    alpha_f = (
        COMPLETEP_ALPHA_DEFAULT
        if depth_alpha is None
        else _assert_finite_float(depth_alpha, "depth_alpha")
    )
    if alpha_f < 0.0:
        raise ValueError(f"depth_alpha must be >= 0.0, got {alpha_f}")
    mb_f = _assert_finite_float(batch_ratio, "batch_ratio")
    md_f = _assert_finite_float(duration_ratio, "duration_ratio")
    wd_cap_f = _assert_finite_float(adamw_wd_cap, "adamw_wd_cap")
    muon_wd_cap_f = _assert_finite_float(muon_wd_cap, "muon_wd_cap")
    if mb_f <= 0.0:
        raise ValueError(f"batch_ratio must be > 0.0, got {mb_f}")
    if md_f <= 0.0:
        raise ValueError(f"duration_ratio must be > 0.0, got {md_f}")
    if wd_cap_f < 0.0:
        raise ValueError(f"adamw_wd_cap must be >= 0.0, got {wd_cap_f}")
    if muon_wd_cap_f < 0.0:
        raise ValueError(f"muon_wd_cap must be >= 0.0, got {muon_wd_cap_f}")

    fid_lit: Literal["F1", "F2", "F3", "F4", "F5"] = (
        "F1"
        if fid == "F1"
        else ("F2" if fid == "F2" else ("F3" if fid == "F3" else ("F4" if fid == "F4" else "F5")))
    )
    preset_t = transfer_v15_preset_to_width(
        fid_lit,
        target_width=d1,
        target_depth=l1,
        base_width=d0,
        base_depth=l0,
        depth_alpha=alpha_f,
    )
    scales = compute_mup_completep_param_scales(
        d_base=d0,
        d_target=d1,
        L_base=l0,
        L_target=l1,
        alpha=alpha_f,
        batch_ratio=mb_f,
        duration_ratio=md_f,
    )
    rho_sde = float(scales["rho_sde"])
    depth_lr_mult = float(scales["m_L"]) ** (alpha_f - 1.0)
    gamma_muon = float(preset_t.muon_hidden_lr) / max(
        float(preset_t.adamw_input_lr) * depth_lr_mult, 1e-18
    )

    if base_lr_override is not None:
        lr0 = _assert_finite_float(base_lr_override, "base_lr_override")
        if lr0 <= 0.0:
            raise ValueError(f"base_lr_override must be > 0.0, got {lr0}")
        adamw_hidden_lr = lr0 * float(scales["adamw_hidden_lr_mult"])
        adamw_readout_lr = lr0 * float(scales["adamw_readout_lr_mult"])
        adamw_embedding_lr = lr0 * float(scales["adamw_embedding_lr_mult"])
        muon_hidden_lr = lr0 * gamma_muon * float(scales["muon_hidden_lr_mult"])
    else:
        lr0 = float(preset_t.adamw_input_lr)
        adamw_hidden_lr = float(preset_t.adamw_hidden_lr) * rho_sde
        adamw_readout_lr = float(preset_t.adamw_readout_lr) * rho_sde
        adamw_embedding_lr = float(preset_t.adamw_input_lr) * rho_sde
        muon_hidden_lr = float(preset_t.muon_hidden_lr) * rho_sde

    if weight_decay_override is not None:
        wd0 = _assert_finite_float(weight_decay_override, "weight_decay_override")
        if wd0 < 0.0:
            raise ValueError(f"weight_decay_override must be >= 0.0, got {wd0}")
        muon_hidden_wd_uncapped = wd0 * float(scales["muon_hidden_wd_mult"])
        adamw_hidden_wd_uncapped = wd0 * float(scales["adamw_hidden_wd_mult"])
    else:
        muon_hidden_wd_uncapped = float(preset_t.muon_hidden_wd) * rho_sde
        adamw_hidden_wd_uncapped = float(preset_t.adamw_hidden_wd) * rho_sde
        wd0 = float(preset_t.muon_hidden_wd) / max(float(scales["m_L"]) ** (1.0 - alpha_f), 1e-18)

    muon_hidden_wd = min(muon_wd_cap_f, muon_hidden_wd_uncapped)
    adamw_hidden_wd = min(wd_cap_f, adamw_hidden_wd_uncapped)
    return {
        "family_id": fid,
        "base_width": d0,
        "base_depth": l0,
        "target_width": d1,
        "target_depth": l1,
        "depth_alpha": alpha_f,
        "m_N": float(scales["m_N"]),
        "m_L": float(scales["m_L"]),
        "batch_ratio": mb_f,
        "duration_ratio": md_f,
        "rho_sde": rho_sde,
        "base_lr_adamw": lr0,
        "base_weight_decay": wd0,
        "muon_adamw_lr_ratio": round(gamma_muon, 6),
        "adamw_hidden_lr": adamw_hidden_lr,
        "adamw_readout_lr": adamw_readout_lr,
        "adamw_embedding_lr": adamw_embedding_lr,
        "muon_hidden_lr": muon_hidden_lr,
        "muon_hidden_wd": muon_hidden_wd,
        "muon_hidden_wd_uncapped": muon_hidden_wd_uncapped,
        "muon_wd_cap": muon_wd_cap_f,
        "adamw_hidden_wd": adamw_hidden_wd,
        "adamw_hidden_wd_uncapped": adamw_hidden_wd_uncapped,
        "adamw_wd_cap": wd_cap_f,
        "residual_branch_scale": float(scales["residual_branch_scale"]),
        "n_heads": int(scales["n_heads"]),
        "head_dim": int(scales["head_dim"]),
        "padded_d_model": int(scales["padded_d_model"]),
        "attn_scale": float(scales["attn_scale"]),
    }


# Canonical horizon overlap length L_h (consecutive decision steps over which labels overlap)
_HORIZON_OVERLAP_BY_MARKET: Mapping[str, Mapping[str, int]] = {
    "US": {
        "H_1M": 1,
        "H_5M": 5,
        "H_15M": 15,
        "H_30M": 30,
        "H_1H": 60,
        "H_4H": 240,
        "H_1D": 1,
        "H_O2O": 1,
        "H_1W": 5,
        "H_1MTH": 21,
        "H_3MTH": 63,
        "H_1Y": 252,
    },
    "CN": {
        "H_1M": 1,
        "H_5M": 5,
        "H_15M": 15,
        "H_30M": 30,
        "H_1H": 60,
        "H_4H": 240,
        "H_1D": 1,
        "H_O2O": 1,
        "H_1W": 5,
        "H_1MTH": 21,
        "H_3MTH": 63,
        "H_1Y": 252,
    },
    "CRYPTO": {
        "H_1M": 1,
        "H_5M": 5,
        "H_15M": 15,
        "H_30M": 30,
        "H_1H": 60,
        "H_4H": 240,
        "H_1D": 1,
        "H_O2O": 1,
        "H_1W": 7,
        "H_1MTH": 30,
        "H_3MTH": 90,
        "H_1Y": 365,
    },
}

# Family architectural sizing multipliers strictly closed to F1..F5
_FAMILY_SIZING_PRIORS: Mapping[str, Mapping[str, float]] = {
    "F1": {
        "param_mult": 0.90,
        "depth_base": 2.0,
        "depth_max": 4.0,
        "experts": 1.0,
        "base_lr": 3.0e-4,
        "base_wd": 1.5e-2,
        "base_dropout": 0.12,
        "ctx_mult": 1.0,
    },
    "F2": {
        "param_mult": 0.85,
        "depth_base": 2.0,
        "depth_max": 4.0,
        "experts": 1.0,
        "base_lr": 2.0e-4,  # Conservative for phase-norm tower
        "base_wd": 1.0e-2,
        "base_dropout": 0.10,
        "ctx_mult": 1.0,
    },
    "F3": {
        "param_mult": 1.45,  # Primary MoE capacity scaler (4-8 experts)
        "depth_base": 2.0,
        "depth_max": 6.0,
        "experts": 4.0,
        "base_lr": 3.5e-4,
        "base_wd": 2.0e-2,
        "base_dropout": 0.15,
        "ctx_mult": 1.25,
    },
    "F4": {
        "param_mult": 0.95,
        "depth_base": 2.0,
        "depth_max": 4.0,
        "experts": 1.0,
        "base_lr": 2.5e-4,  # Tool router & graph stability
        "base_wd": 1.5e-2,
        "base_dropout": 0.12,
        "ctx_mult": 1.0,
    },
    "F5": {
        "param_mult": 1.20,  # Agentic Apex synthesis trunk
        "depth_base": 3.0,
        "depth_max": 5.0,
        "experts": 4.0,
        "base_lr": 2.2e-4,
        "base_wd": 1.5e-2,
        "base_dropout": 0.14,
        "ctx_mult": 1.25,
    },
}


class V15EffectiveInfoAutoSizer:
    """Effective-Information (`N_eff`) calculator & VRAM-safe autosizer for `F1`-`F5` ONLY."""

    def __init__(
        self,
        *,
        chinchilla_fin_tokens_per_param: float = 4.0,
        precision_policy: str = "strict_ieee_fp32",
    ) -> None:
        self.precision_policy: Literal["strict_ieee_fp32"] = _assert_strict_ieee_fp32_policy(
            precision_policy
        )
        self.allow_tf32: Literal[False] = False
        self.autocast_enabled: Literal[False] = False
        self.matmul_precision: Literal["highest"] = "highest"
        self.chinchilla_fin_tokens_per_param = _assert_finite_float(
            chinchilla_fin_tokens_per_param, "chinchilla_fin_tokens_per_param"
        )
        if self.chinchilla_fin_tokens_per_param <= 0.0:
            raise ValueError("chinchilla_fin_tokens_per_param must be > 0")

    def compute_effective_information(self, inputs: EffectiveInfoInputs) -> EffectiveInfoBreakdown:
        """Compute exact `N_eff` with cross-dataset deduplication, NW/Bartlett, PR & tri-state."""
        mkt = _coerce_market_id(inputs.market)
        mkt_short = _market_code_short(mkt)
        overlap_table = _HORIZON_OVERLAP_BY_MARKET[mkt_short]
        is_eig_b = _require_strict_bool(inputs.spectrum_is_eigenvalues, "spectrum_is_eigenvalues")

        stale_w = _assert_finite_float(inputs.stale_pit_weight, "stale_pit_weight")
        if not (0.0 < stale_w < 1.0):
            raise ValueError(f"stale_pit_weight must be strictly in (0, 1), got {stale_w}")

        if len(inputs.modality_tristate_counts) != 3:
            raise ValueError("modality_tristate_counts must be a 3-tuple (fresh, stale, absent)")
        n_fresh = _require_strict_int(
            inputs.modality_tristate_counts[0], "modality_tristate_counts[0]", min_value=0
        )
        n_stale = _require_strict_int(
            inputs.modality_tristate_counts[1], "modality_tristate_counts[1]", min_value=0
        )
        n_absent = _require_strict_int(
            inputs.modality_tristate_counts[2], "modality_tristate_counts[2]", min_value=0
        )
        tot_mod = n_fresh + n_stale + n_absent
        if tot_mod == 0:
            modality_factor = 0.0
        else:
            # FRESH=+1 -> 1.0, STALE_PIT=0 -> stale_w, ERA_ABSENT=-1 -> EXACT 0.0!
            modality_factor = (float(n_fresh) + stale_w * float(n_stale)) / float(tot_mod)

        # Validate & canonicalize ALL keys in horizon_autocorrelations (accepts 'H_1MIN' -> 'H_1M')
        norm_autocorr: dict[str, Sequence[float]] = {}
        for h_ac, ac_vals in inputs.horizon_autocorrelations.items():
            h_can = _normalize_horizon_code(h_ac, "horizon_autocorrelations.key")
            if h_can in norm_autocorr:
                raise ValueError(
                    f"Duplicate canonical horizon {h_can!r} in horizon_autocorrelations"
                )
            norm_autocorr[h_can] = ac_vals

        # Cross-sectional effective rank via participation ratio (ndarray, list, torch FP32/FP64)
        spec_arr = _as_strict_float64_nd(
            inputs.cross_sectional_spectrum,
            "cross_sectional_spectrum",
            ndim=1 if is_eig_b else 2,
        )
        cs_eff = participation_ratio_effective_rank(spec_arr, is_eigenvalues=is_eig_b)
        cs_nominal = int(spec_arr.shape[0]) if spec_arr.size > 0 else 0

        # Resolve per-horizon counts either from exact observation key sets OR declared counts
        per_h_counts: dict[str, tuple[int, int, int]] = {}
        raw_override_by_h: dict[str, int] = {}
        has_obs_keys = (inputs.ds1_observation_keys is not None) or (
            inputs.ds2_observation_keys is not None
        )
        if has_obs_keys:
            if len(inputs.horizon_session_counts) > 0:
                raise ValueError(
                    "AMBIGUOUS_AUTOSIZE_INPUT: specify EITHER ds1/ds2_observation_keys OR "
                    "horizon_session_counts, not both simultaneously"
                )
            k1_list = list(inputs.ds1_observation_keys or ())
            k2_list = list(inputs.ds2_observation_keys or ())
            k1_set: set[tuple[int, int, str]] = set()
            k2_set: set[tuple[int, int, str]] = set()
            for ds_lbl, raw_seq, target_set in (
                ("ds1_observation_keys", k1_list, k1_set),
                ("ds2_observation_keys", k2_list, k2_set),
            ):
                for idx_k, tup in enumerate(raw_seq):
                    if not isinstance(tup, (tuple, list)) or len(tup) != 3:
                        raise ValueError(f"{ds_lbl}[{idx_k}] must be (asset_uid, ts_ns, horizon)")
                    u_v = _require_strict_int(
                        tup[0], f"{ds_lbl}[{idx_k}].asset_uid", min_value=1, max_value=INT64_MAX
                    )
                    t_v = _validate_signed_ts_ns(
                        tup[1], f"{ds_lbl}[{idx_k}].ts_ns", data_mode=DataMode.MODE_B_LIVE_T0
                    )
                    h_v = _normalize_horizon_code(tup[2], f"{ds_lbl}[{idx_k}].horizon")
                    raw_override_by_h[h_v] = raw_override_by_h.get(h_v, 0) + 1
                    target_set.add((u_v, t_v, h_v))
            all_h = sorted({h for _, _, h in k1_set} | {h for _, _, h in k2_set})
            for h_code in all_h:
                s1 = {(u, t) for u, t, h in k1_set if h == h_code}
                s2 = {(u, t) for u, t, h in k2_set if h == h_code}
                per_h_counts[h_code] = (len(s1), len(s2), len(s1 & s2))
            # Scale raw counts from exact asset-session-horizon keys (cs_eff ratio applied!)
            key_mode = True
        else:
            for h_code_raw, triple in inputs.horizon_session_counts.items():
                h_code = _normalize_horizon_code(h_code_raw, "horizon_session_counts.key")
                if h_code in per_h_counts:
                    raise ValueError(
                        f"Duplicate canonical horizon {h_code!r} in horizon_session_counts"
                    )
                if len(triple) != 3:
                    raise ValueError(f"horizon_session_counts[{h_code!r}] must be a 3-tuple")
                d1 = _require_strict_int(
                    triple[0], f"horizon_session_counts[{h_code}].ds1", min_value=0
                )
                d2 = _require_strict_int(
                    triple[1], f"horizon_session_counts[{h_code}].ds2", min_value=0
                )
                sh = _require_strict_int(
                    triple[2], f"horizon_session_counts[{h_code}].shared", min_value=0
                )
                if sh > min(d1, d2):
                    raise ValueError(
                        f"Invalid horizon counts for {h_code}: ds1={d1}, ds2={d2}, shared={sh}"
                    )
                per_h_counts[h_code] = (d1, d2, sh)
            key_mode = False

        raw_total = 0
        shared_total = 0
        dedup_total = 0
        per_h_neff: dict[str, float] = {}
        per_h_gnw: dict[str, float] = {}
        per_h_lh: dict[str, int] = {}

        cs_ratio = (cs_eff / float(cs_nominal)) if cs_nominal > 0 else 0.0
        for h_code in CANONICAL_12_HORIZON_CODES:
            if h_code not in per_h_counts:
                continue
            d1, d2, sh = per_h_counts[h_code]
            uniq = d1 + d2 - sh
            lh = overlap_table[h_code]
            rhos = norm_autocorr.get(h_code, ())
            t_eff, g_nw = newey_west_effective_sample_size(uniq, rhos, horizon_overlap_len=lh)
            if key_mode:
                # Preserve exact raw row count (including intra-DS duplicates!) while `uniq`
                # counts strictly deduplicated unique `(asset_uid, ts_ns, horizon)` cells!
                raw_total += raw_override_by_h[h_code]
                shared_total += sh
                dedup_total += uniq
                h_eff = t_eff * cs_ratio * modality_factor
            else:
                # uniq counts sessions -> multiply by nominal N for raw, by cs_eff for effective
                raw_total += (d1 + d2) * max(cs_nominal, 1)
                shared_total += sh * max(cs_nominal, 1)
                dedup_total += uniq * max(cs_nominal, 1)
                h_eff = t_eff * cs_eff * modality_factor
            per_h_neff[h_code] = h_eff
            per_h_gnw[h_code] = g_nw
            per_h_lh[h_code] = lh

        n_eff_total = math.fsum(per_h_neff.values())
        n_eff_total = min(n_eff_total, float(dedup_total))
        eff_ratio = (n_eff_total / float(raw_total)) if raw_total > 0 else 0.0
        return EffectiveInfoBreakdown(
            market=mkt.name,
            raw_total_ds1_plus_ds2=raw_total,
            shared_cross_dataset_duplicates=shared_total,
            deduplicated_unique_observations=dedup_total,
            cross_sectional_nominal_n=cs_nominal,
            cross_sectional_effective_rank=cs_eff,
            modality_richness_factor=modality_factor,
            per_horizon_n_eff=per_h_neff,
            per_horizon_g_nw=per_h_gnw,
            per_horizon_overlap_len=per_h_lh,
            n_eff_total=n_eff_total,
            effective_info_ratio=eff_ratio,
        )

    @staticmethod
    def _estimate_fp32_params_and_vram(
        *,
        width: int,
        depth: int,
        experts: int,
        phys_dim: int,
        n_assets: int,
        grad_ckpt: bool,
        zero_copy: bool,
        batch_size: int = 1,
    ) -> tuple[int, float]:
        """Strict IEEE FP32 param count & peak VRAM (GB) aligned with autosize_hpo_fp32.py:680."""
        b_i = _require_strict_int(batch_size, "batch_size", min_value=1)
        d = float(width)
        l_val = float(depth)
        e = float(experts)
        p = float(max(1, phys_dim))
        n = float(max(1, n_assets))
        params = int(round((12.0 * l_val + 4.0 * e) * (d * d) + 6.0 * p * d + 2.0e6))
        # Strict FP32: param + grad + AdamW (m, v) = 16 bytes/param
        param_opt_gb = (16.0 * float(params)) / float(1024**3)
        act_gb = float(b_i) * (n * d * l_val * 120.0 * 4.0 + n * p * 16.0 * 4.0) / float(1024**3)
        if grad_ckpt:
            act_gb *= 0.547  # Real Wave-7I measured SelectiveCkpt factor
        frag = 1.20 if width >= 768 else 1.05
        buf_gb = 0.02 if zero_copy else min(19.5, (n * p * 1200.0 * 4.0) / float(1024**3))
        vram_gb = round((1.5 + param_opt_gb + act_gb) * frag + buf_gb, 3)
        return params, vram_gb

    @staticmethod
    def _estimate_fp32_params_and_vram_exact(
        *,
        width: int,
        depth: int,
        experts: int,
        phys_dim: int,
        n_assets: int,
        grad_ckpt: bool,
        zero_copy: bool,
        batch_size: int = 1,
    ) -> tuple[int, Fraction, float]:
        """Exact rational IEEE FP32 ``(params, exact_vram_gib, ceil_vram_gb)`` (16 B/param)."""
        ckpt_b = _require_strict_bool(grad_ckpt, "grad_ckpt")
        zc_b = _require_strict_bool(zero_copy, "zero_copy")
        b_i = _require_strict_int(batch_size, "batch_size", min_value=1)
        p_i = max(1, int(phys_dim))
        n_i = max(1, int(n_assets))
        params = (12 * depth + 4 * experts) * (width * width) + 6 * p_i * width + 2_000_000
        gib = 1024**3
        # Strict IEEE FP32 (#1934): param + grad + AdamW (m, v) = 16 bytes/param
        param_opt_gib = Fraction(16 * params, gib)
        act_bytes = b_i * (n_i * width * depth * 120 * 4 + n_i * p_i * 16 * 4)
        act_gib = Fraction(act_bytes, gib) * (Fraction(547, 1000) if ckpt_b else Fraction(1, 1))
        frag = Fraction(6, 5) if width >= 768 else Fraction(21, 20)
        buf_gib = (
            Fraction(1, 50) if zc_b else min(Fraction(39, 2), Fraction(n_i * p_i * 1200 * 4, gib))
        )
        exact_vram_gib = (Fraction(3, 2) + param_opt_gib + act_gib) * frag + buf_gib
        try:
            if exact_vram_gib <= Fraction(10**304, 1):
                milli = math.ceil(exact_vram_gib * 1000)
                ceil_vram_gb = milli / 1000.0
                if math.isfinite(ceil_vram_gb) and Fraction(ceil_vram_gb) < exact_vram_gib:
                    cand = (milli + 1) / 1000.0
                    if math.isfinite(cand) and Fraction(cand) >= exact_vram_gib:
                        ceil_vram_gb = cand
            else:
                # Above 1e304 GiB, 1 FP64 ULP >> 0.001; convert directly so [1.8e305, DBL_MAX]
                # never overflows prematurely on `* 1000`.
                ceil_vram_gb = float(exact_vram_gib)
            while math.isfinite(ceil_vram_gb) and Fraction(ceil_vram_gb) < exact_vram_gib:
                ceil_vram_gb = math.nextafter(ceil_vram_gb, math.inf)
        except OverflowError:
            ceil_vram_gb = math.inf
        return params, exact_vram_gib, ceil_vram_gb

    def size_family(
        self,
        family_id: str,
        eff_info: EffectiveInfoBreakdown,
        *,
        hardware: str | HardwareProfileRecord = "local",
        n_assets_peak: int = 4213,
        phys_dim: int = 253,
        precision_policy: str = "strict_ieee_fp32",
        allow_ultra_wide_4096: bool = False,
    ) -> FamilyAutoSizePlan:
        """Size ONE canonical family (`F1`-`F5` ONLY) strictly from `N_eff` & hardware profile."""
        _assert_strict_ieee_fp32_policy(precision_policy)
        allow_4096 = _require_strict_bool(allow_ultra_wide_4096, "allow_ultra_wide_4096")
        fid = _assert_canonical_family(family_id)
        n_assets_i = _require_strict_int(n_assets_peak, "n_assets_peak", min_value=1)
        phys_dim_i = _require_strict_int(phys_dim, "phys_dim", min_value=1)
        hw = (
            hardware
            if isinstance(hardware, HardwareProfileRecord)
            else get_hardware_profile(hardware)
        )
        usable_cap = _assert_finite_float(hw.usable_vram_gb, "hardware.usable_vram_gb")
        if usable_cap <= 0.0:
            raise ValueError(
                f"VRAM_BUDGET_INFEASIBLE: hardware.usable_vram_gb must be > 0, got {usable_cap}"
            )
        prior = _FAMILY_SIZING_PRIORS[fid]
        fam_spec = FAMILY_REGISTRY[fid]

        # Validate eff_info scalars fail-closed (never let max(1.0, nan) silently pass!)
        n_eff_v = _assert_finite_float(eff_info.n_eff_total, "eff_info.n_eff_total")
        eff_ratio_v = _assert_finite_float(
            eff_info.effective_info_ratio, "eff_info.effective_info_ratio"
        )
        if n_eff_v < 0.0:
            raise ValueError(f"eff_info.n_eff_total must be >= 0, got {n_eff_v}")
        if not (0.0 <= eff_ratio_v <= 1.0):
            raise ValueError(f"eff_info.effective_info_ratio must be in [0, 1], got {eff_ratio_v}")

        # Financial effective-token budget (each independent observation ~ 32 multimodal tokens)
        # Divide BEFORE multiplying by 32.0 on extreme `n_eff_v > 1e200` to prevent FP64 overflow!
        if n_eff_v <= 1e200:
            target_params = max(
                1_000_000.0,
                (max(1.0, n_eff_v * 32.0) / self.chinchilla_fin_tokens_per_param)
                * prior["param_mult"],
            )
        else:
            tp_div = (n_eff_v / self.chinchilla_fin_tokens_per_param) * prior["param_mult"]
            if not math.isfinite(tp_div) or tp_div > 1e305:
                target_params = float("inf")
            else:
                target_params = max(1_000_000.0, tp_div * 32.0)

        # Monotone jointly-ordered (width, depth) capacity ladder per family guaranteeing exact
        # monotonicity of width, depth, and param_budget w.r.t. BOTH N_eff and usable VRAM!
        d_base = int(prior["depth_base"])
        d_max = int(prior["depth_max"])
        d_mid1 = min(d_max, d_base + 1)
        d_mid2 = min(d_max, d_base + 2)
        experts = int(prior["experts"])
        capacity_ladder: tuple[tuple[int, int], ...] = (
            (128, d_base),
            (192, d_base),
            (256, d_base),
            (384, d_base),
            (384, d_mid1),
            (512, d_mid1),
            (640, d_mid1),
            (768, d_mid2),
            (1024, d_mid2),
            (1280, d_max),
            (1536, d_max),
            (1792, d_max),
            (2048, d_max),
        )
        if allow_4096:
            capacity_ladder = capacity_ladder + (
                (2560, d_max),
                (3072, d_max),
                (3584, d_max),
                (4096, d_max),
            )
        # Deduplicate adjacent identical (width, depth) rungs while preserving strict order
        dedup_ladder: list[tuple[int, int]] = []
        for rung in capacity_ladder:
            if not dedup_ladder or dedup_ladder[-1] != rung:
                dedup_ladder.append(rung)

        # Pick highest rung whose param_budget fits target_params AND whose FP32 VRAM fits cap
        is_gb10 = hw.arch == "sm_121"

        usable_cap_frac = Fraction(usable_cap)

        def _eval_rung(w_try: int, d_try: int) -> tuple[int, float, bool, bool, bool]:
            if w_try > 2048:
                # Ultra-wide rungs always use selective checkpointing & zero-copy streaming and
                # enforce an exact upward-rounded Fraction IEEE FP32 (16 B/param) VRAM proof.
                p_exact, v_exact_frac, v_ceil = self._estimate_fp32_params_and_vram_exact(
                    width=w_try,
                    depth=d_try,
                    experts=experts,
                    phys_dim=phys_dim_i,
                    n_assets=n_assets_i,
                    grad_ckpt=True,
                    zero_copy=True,
                )
                fits_vram = (v_exact_frac <= usable_cap_frac) and (v_ceil <= usable_cap)
                return p_exact, v_ceil, True, True, fits_vram
            _, raw_v = self._estimate_fp32_params_and_vram(
                width=w_try,
                depth=d_try,
                experts=experts,
                phys_dim=phys_dim_i,
                n_assets=n_assets_i,
                grad_ckpt=False,
                zero_copy=False,
            )
            use_ckpt = (w_try >= 768) or (raw_v > 0.70 * usable_cap) or (is_gb10 and w_try >= 256)
            use_zc = is_gb10 or (w_try >= 768) or (raw_v > usable_cap)
            p_try, v_try = self._estimate_fp32_params_and_vram(
                width=w_try,
                depth=d_try,
                experts=experts,
                phys_dim=phys_dim_i,
                n_assets=n_assets_i,
                grad_ckpt=use_ckpt,
                zero_copy=use_zc,
            )
            return p_try, v_try, use_ckpt, use_zc, (v_try <= usable_cap)

        final_w, depth = dedup_ladder[0]
        final_params, final_vram, final_ckpt, final_zc, _ = _eval_rung(final_w, depth)
        if final_vram > usable_cap:
            # Retry rung 0 with full memory-saving flags before failing closed!
            final_params, final_vram = self._estimate_fp32_params_and_vram(
                width=final_w,
                depth=depth,
                experts=experts,
                phys_dim=phys_dim_i,
                n_assets=n_assets_i,
                grad_ckpt=True,
                zero_copy=True,
            )
            final_ckpt, final_zc = True, True
        if final_vram > usable_cap:
            raise ValueError(
                f"VRAM_BUDGET_INFEASIBLE: minimum rung ({final_w}, {depth}) for {fid} requires "
                f"{final_vram:.3f} GB FP32 VRAM > hardware usable_vram_gb={usable_cap:.3f} GB "
                f"(n_assets_peak={n_assets_i}, phys_dim={phys_dim_i})"
            )
        for w_try, d_try in dedup_ladder[1:]:
            p_try, v_try, use_ckpt, use_zc, fits_vram = _eval_rung(w_try, d_try)
            if float(p_try) <= target_params * 1.15 and fits_vram:
                final_w, depth = w_try, d_try
                final_params, final_vram, final_ckpt, final_zc = p_try, v_try, use_ckpt, use_zc
            else:
                break

        log_n = math.log10(max(eff_info.n_eff_total, 10.0))
        dropout = min(0.35, max(0.05, prior["base_dropout"] + 0.05 * max(0.0, 5.5 - log_n)))

        # Context length bounded by effective temporal memory and VRAM
        ctx_raw = int(round(64.0 * prior["ctx_mult"] * min(4.0, max(1.0, log_n - 2.5))))
        context_len = max(32, min(512, (ctx_raw // 32) * 32))

        # Session batch size ALWAYS re-verified against exact post-batch-size VRAM (0 bs=64 OOM)
        batch_size = 1
        verified_vram = final_vram
        for cand_bs in (64, 32, 16, 8, 4, 2, 1):
            if final_w > 2048:
                _, v_bs_frac, v_bs_ceil = self._estimate_fp32_params_and_vram_exact(
                    width=final_w,
                    depth=depth,
                    experts=experts,
                    phys_dim=phys_dim_i,
                    n_assets=n_assets_i,
                    grad_ckpt=final_ckpt,
                    zero_copy=final_zc,
                    batch_size=cand_bs,
                )
                if v_bs_frac <= usable_cap_frac and v_bs_ceil <= usable_cap:
                    batch_size = cand_bs
                    verified_vram = v_bs_ceil
                    break
            else:
                _, v_bs = self._estimate_fp32_params_and_vram(
                    width=final_w,
                    depth=depth,
                    experts=experts,
                    phys_dim=phys_dim_i,
                    n_assets=n_assets_i,
                    grad_ckpt=final_ckpt,
                    zero_copy=final_zc,
                    batch_size=cand_bs,
                )
                if v_bs <= usable_cap:
                    batch_size = cand_bs
                    verified_vram = v_bs
                    break

        # Canonical unified muP / Complete(d)P / Modular Duality scaling (d_base=64, alpha=1.0)
        tr_u = compute_unified_v15_mup_completep_transfer(
            family_id=fid,
            target_width=final_w,
            target_depth=depth,
            batch_ratio=float(batch_size),
            duration_ratio=1.0,
        )
        lr = float(tr_u["adamw_hidden_lr"])
        wd = float(tr_u["muon_hidden_wd"])

        if n_eff_v <= 1e200:
            chinchilla_ratio = max(1.0, n_eff_v * 32.0) / float(max(final_params, 1))
        else:
            chinchilla_ratio = (n_eff_v / float(max(final_params, 1))) * 32.0
        if not math.isfinite(chinchilla_ratio):
            raise ValueError(
                f"OVERFLOW_CHINCHILLA_RATIO: n_eff_total={n_eff_v} / params={final_params}"
            )

        return FamilyAutoSizePlan(
            family_id=fid,
            market=eff_info.market,
            width=int(final_w),
            depth=int(depth),
            context_len=int(context_len),
            batch_size=int(batch_size),
            lr=round(float(lr), 10),
            weight_decay=round(float(wd), 6),
            dropout=round(float(dropout), 4),
            param_budget=int(final_params),
            chinchilla_fin_ratio=round(float(chinchilla_ratio), 4),
            est_peak_vram_gb=float(verified_vram),
            gradient_checkpointing=bool(final_ckpt),
            zero_copy_streaming=bool(final_zc),
            hardware_target=hw.profile_id,
            hardware_verification_status=hw.verification_status,
            n_eff_observations=float(eff_info.n_eff_total),
            raw_observations=int(eff_info.raw_total_ds1_plus_ds2),
            effective_info_ratio=float(eff_info.effective_info_ratio),
            agc_mode=fam_spec.agc_mode,
            preserve_phase_norm=fam_spec.preserve_phase_norm,
            reset_fast_memory_on_transfer=fam_spec.reset_fast_memory_on_transfer,
            muon_lr=round(float(tr_u["muon_hidden_lr"]), 10),
            adamw_weight_decay=round(float(tr_u["adamw_hidden_wd"]), 6),
            mup_base_width=int(tr_u["base_width"]),
            completep_depth_alpha=float(tr_u["depth_alpha"]),
            rho_sde=round(float(tr_u["rho_sde"]), 6),
        )

    def size_family_v15_fullstack(
        self,
        family_id: str,
        eff_info: EffectiveInfoBreakdown,
        *,
        hardware: str | HardwareProfileRecord = "local",
        dataset_arm: Literal["DS1", "DS2"] = "DS1",
        n_assets_peak: int | None = None,
        phys_dim: int | None = None,
        bytes_per_param: int = V15_LAZY_BEMA_COOLDOWN_BYTES_PER_PARAM,
        duration_ratio: float = 1.0,
        precision_policy: str = "strict_ieee_fp32",
        allow_ultra_wide_4096: bool = True,
        sharding_mode: str | None = None,
        bema_cpu_offload: bool = False,
        multimodal_tier: Literal["DS2", "DS1_MM3"] | None = None,
    ) -> FamilyAutoSizePlan:
        """Full-dataset V15 full-stack autosizer (`F1..F5` meta, `16/20/24/28 B/p`, `d_base=64`).

        Enforces `MEM-BUG-03` (per-card `84 GiB` ceiling on unsharded multi-GPU DDP; `> 84 GiB`
        requires `sharding_mode in {'fsdp', 'zero2'}` or discrete `bema_cpu_offload=True`),
        `MEM-BUG-04` (4.0B canonical widths `D=4160..5120..6144` & `F3 L=8`), `MEM-BUG-05`
        (unified memory forbids `bema_cpu_offload=True` fail-closed), and `MEM-BUG-06`
        (`DS2` vs `DS1_MM3` + `+4 B/p` `frozen_shadowed_params` static VRAM).
        """
        _assert_strict_ieee_fp32_policy(precision_policy)
        allow_4096 = _require_strict_bool(allow_ultra_wide_4096, "allow_ultra_wide_4096")
        offload_b = _require_strict_bool(bema_cpu_offload, "bema_cpu_offload")
        explicit_tier = (
            None if multimodal_tier is None else _normalize_multimodal_tier(multimodal_tier)
        )
        fid = _assert_canonical_family(family_id)
        arm_u = str(dataset_arm).strip().upper()
        if arm_u not in V15_FULL_DATASET_SPECS:
            raise ValueError(f"dataset_arm must be 'DS1' or 'DS2', got {dataset_arm!r}")
        spec_arm = V15_FULL_DATASET_SPECS[arm_u]
        if isinstance(eff_info.market, str) and eff_info.market.strip().upper() == "JOINT":
            mkt_short = "JOINT"
        else:
            mkt_short = _market_code_short(_coerce_market_id(eff_info.market))
        n_assets_i = (
            int(spec_arm["peak_active_assets"][mkt_short])
            if n_assets_peak is None
            else _require_strict_int(n_assets_peak, "n_assets_peak", min_value=1)
        )
        phys_dim_i = (
            int(spec_arm["logical_phys_dim"][mkt_short])
            if phys_dim is None
            else _require_strict_int(phys_dim, "phys_dim", min_value=1)
        )
        bpp_i = _require_strict_int(bytes_per_param, "bytes_per_param", min_value=16)
        if bpp_i not in (16, 20, 24, 28, 36):
            raise ValueError(
                f"V15 full-stack bytes_per_param must be 16 (mom0 pre-cool), 20 (pre-cool), "
                f"24 (mom0 BEMA cool), 28 (lazy-BEMA cool), or 36 (eager BEMA), got {bpp_i}"
            )
        dur_f = _assert_finite_float(duration_ratio, "duration_ratio")
        if dur_f <= 0.0:
            raise ValueError(f"duration_ratio must be > 0, got {dur_f}")

        hw = (
            hardware
            if isinstance(hardware, HardwareProfileRecord)
            else get_hardware_profile(hardware, sharding_mode=sharding_mode)
        )
        eff_sharding = (
            hw.sharding_mode if sharding_mode is None else _normalize_sharding_mode(sharding_mode)
        )
        _validate_hardware_profile_invariants(hw, eff_sharding=eff_sharding)
        is_gb10 = hw.effective_is_unified_memory
        if offload_b and is_gb10:
            raise ValueError(
                f"BEMA_CPU_OFFLOAD_FORBIDDEN_UNIFIED_MEMORY: bema_cpu_offload=True is forbidden "
                f"on unified-memory hardware {hw.profile_id!r} ({hw.arch}): saved_bytes=0 and "
                "host allocations bypass CUDA memory fraction caps."
            )
        if offload_b and str(hw.arch).strip().lower() == "cpu":
            raise ValueError(
                f"BEMA_CPU_OFFLOAD_FORBIDDEN_CPU_TARGET: bema_cpu_offload=True is invalid on "
                f"CPU-only hardware {hw.profile_id!r} (arch='cpu'): tensors already reside in "
                "Host RAM (saved_bytes=0)."
            )
        if explicit_tier is not None:
            tier_norm: Literal["DS2", "DS1_MM3"] | None = explicit_tier
        elif arm_u == "DS2":
            tier_norm = "DS2"
        elif offload_b or eff_sharding in ("fsdp", "zero2"):
            tier_norm = "DS1_MM3"
        else:
            tier_norm = None
        usable_cap = _assert_finite_float(
            hw.effective_per_device_usable_vram_gb, "hardware.per_device_usable_vram_gb"
        )
        if usable_cap <= 0.0:
            raise ValueError(
                f"VRAM_BUDGET_INFEASIBLE: hardware.usable_vram_gb must be > 0, got {usable_cap}"
            )
        usable_host_cap = (
            max(0.0, float(hw.host_ram_gb) - 16.0)
            if (not is_gb10 and hw.host_ram_gb > 0.0)
            else None
        )
        prior = _FAMILY_SIZING_PRIORS[fid]
        fam_spec = FAMILY_REGISTRY[fid]

        n_eff_v = _assert_finite_float(eff_info.n_eff_total, "eff_info.n_eff_total")
        eff_ratio_v = _assert_finite_float(
            eff_info.effective_info_ratio, "eff_info.effective_info_ratio"
        )
        if n_eff_v < 0.0:
            raise ValueError(f"eff_info.n_eff_total must be >= 0, got {n_eff_v}")
        if not (0.0 <= eff_ratio_v <= 1.0):
            raise ValueError(f"eff_info.effective_info_ratio must be in [0, 1], got {eff_ratio_v}")

        # Full-stack V15 parameter target scaling with N_eff
        if n_eff_v <= 1e200:
            target_params = max(
                10_000_000.0,
                (max(1.0, n_eff_v * 32.0) / self.chinchilla_fin_tokens_per_param)
                * prior["param_mult"]
                * 3.5,
            )
        else:
            target_params = float("inf")

        d_base = int(prior["depth_base"])
        d_max = int(prior["depth_max"])
        d_4b = max(d_max, int(_V15_4B_DEPTH_BY_FAMILY[fid]))
        d_mid1 = min(d_max, d_base + 1)
        d_mid2 = min(d_max, d_base + 2)
        capacity_ladder: tuple[tuple[int, int], ...] = (
            (128, d_base),
            (192, d_base),
            (256, d_base),
            (384, d_base),
            (384, d_mid1),
            (512, d_mid1),
            (640, d_mid1),
            (768, d_mid2),
            (1024, d_mid2),
            (1280, d_max),
            (1536, d_max),
            (1792, d_max),
            (2048, d_max),
        )
        if allow_4096:
            capacity_ladder = (
                capacity_ladder
                + (
                    (2560, d_max),
                    (3072, d_max),
                    (3584, d_max),
                    (4096, d_max),
                )
                + tuple((w_4b, d_4b) for w_4b in V15_CANONICAL_4B_WIDTH_LADDER)
            )
        dedup_ladder: list[tuple[int, int]] = []
        for rung in capacity_ladder:
            if not dedup_ladder or dedup_ladder[-1] != rung:
                dedup_ladder.append(rung)

        def _fits_caps(rep_d: dict[str, Any]) -> bool:
            if float(rep_d["est_total_vram_gb"]) > usable_cap:
                return False
            if offload_b and usable_host_cap is not None:
                if float(rep_d["host_bema_offload_gb"]) > usable_host_cap:
                    return False
            return True

        def _eval_fs_rung(w_try: int, d_try: int) -> tuple[dict[str, Any], bool, bool, bool]:
            raw_r = estimate_v15_fullstack_params_and_vram(
                family_id=fid,
                width=w_try,
                depth=d_try,
                n_assets=n_assets_i,
                phys_dim=phys_dim_i,
                batch_size=1,
                gradient_checkpointing=False,
                zero_copy=False,
                bytes_per_param=bpp_i,
                multimodal_tier=tier_norm,
                bema_cpu_offload=offload_b,
                is_unified_memory=is_gb10,
                sharding_mode=eff_sharding,
                num_gpus=hw.num_gpus,
            )
            use_ckpt = (
                (w_try >= 512)
                or (raw_r["est_total_vram_gb"] > 0.70 * usable_cap)
                or (is_gb10 and w_try >= 256)
            )
            use_zc = is_gb10 or (w_try >= 512) or (raw_r["est_total_vram_gb"] > usable_cap)
            r_eff = estimate_v15_fullstack_params_and_vram(
                family_id=fid,
                width=w_try,
                depth=d_try,
                n_assets=n_assets_i,
                phys_dim=phys_dim_i,
                batch_size=1,
                gradient_checkpointing=use_ckpt,
                zero_copy=use_zc,
                bytes_per_param=bpp_i,
                multimodal_tier=tier_norm,
                bema_cpu_offload=offload_b,
                is_unified_memory=is_gb10,
                sharding_mode=eff_sharding,
                num_gpus=hw.num_gpus,
            )
            return r_eff, use_ckpt, use_zc, _fits_caps(r_eff)

        final_w, depth = dedup_ladder[0]
        final_rep, final_ckpt, final_zc, fits0 = _eval_fs_rung(final_w, depth)
        if not fits0:
            final_rep = estimate_v15_fullstack_params_and_vram(
                family_id=fid,
                width=final_w,
                depth=depth,
                n_assets=n_assets_i,
                phys_dim=phys_dim_i,
                batch_size=1,
                gradient_checkpointing=True,
                zero_copy=True,
                bytes_per_param=bpp_i,
                multimodal_tier=tier_norm,
                bema_cpu_offload=offload_b,
                is_unified_memory=is_gb10,
                sharding_mode=eff_sharding,
                num_gpus=hw.num_gpus,
            )
            final_ckpt, final_zc = True, True
        if not _fits_caps(final_rep):
            raise ValueError(
                f"VRAM_BUDGET_INFEASIBLE: minimum V15 full-stack rung ({final_w}, {depth}) for "
                f"{fid} requires {final_rep['est_total_vram_gb']:.3f} GB FP32 VRAM > "
                f"per_device_usable_vram_gb={usable_cap:.3f} GB "
                f"(n_assets_peak={n_assets_i}, phys_dim={phys_dim_i}, "
                f"sharding_mode={eff_sharding})"
            )

        for w_try, d_try in dedup_ladder[1:]:
            r_try, use_ckpt, use_zc, fits_vram = _eval_fs_rung(w_try, d_try)
            if float(r_try["total_params"]) <= target_params * 1.15 and fits_vram:
                final_w, depth = w_try, d_try
                final_rep, final_ckpt, final_zc = r_try, use_ckpt, use_zc
            else:
                break

        # Post-width batch_size selection ALWAYS re-verified against exact full-stack VRAM!
        batch_size = 1
        verified_rep = final_rep
        for cand_bs in (64, 32, 16, 8, 4, 2, 1):
            r_bs = estimate_v15_fullstack_params_and_vram(
                family_id=fid,
                width=final_w,
                depth=depth,
                n_assets=n_assets_i,
                phys_dim=phys_dim_i,
                batch_size=cand_bs,
                gradient_checkpointing=final_ckpt,
                zero_copy=final_zc,
                bytes_per_param=bpp_i,
                multimodal_tier=tier_norm,
                bema_cpu_offload=offload_b,
                is_unified_memory=is_gb10,
                sharding_mode=eff_sharding,
                num_gpus=hw.num_gpus,
            )
            if _fits_caps(r_bs):
                batch_size = cand_bs
                verified_rep = r_bs
                break

        tr_u = compute_unified_v15_mup_completep_transfer(
            family_id=fid,
            target_width=final_w,
            target_depth=depth,
            batch_ratio=float(batch_size),
            duration_ratio=dur_f,
        )
        log_n = math.log10(max(eff_info.n_eff_total, 10.0))
        dropout = min(0.35, max(0.05, prior["base_dropout"] + 0.05 * max(0.0, 5.5 - log_n)))
        ctx_raw = int(round(64.0 * prior["ctx_mult"] * min(4.0, max(1.0, log_n - 2.5))))
        context_len = max(32, min(512, (ctx_raw // 32) * 32))

        final_params = int(verified_rep["total_params"])
        if n_eff_v <= 1e200:
            chinchilla_ratio = max(1.0, n_eff_v * 32.0) / float(max(final_params, 1))
        else:
            chinchilla_ratio = (n_eff_v / float(max(final_params, 1))) * 32.0
        if not math.isfinite(chinchilla_ratio):
            raise ValueError(
                f"OVERFLOW_CHINCHILLA_RATIO: n_eff_total={n_eff_v} / params={final_params}"
            )

        return FamilyAutoSizePlan(
            family_id=fid,
            market=eff_info.market,
            width=int(final_w),
            depth=int(depth),
            context_len=int(context_len),
            batch_size=int(batch_size),
            lr=round(float(tr_u["adamw_hidden_lr"]), 10),
            weight_decay=round(float(tr_u["muon_hidden_wd"]), 6),
            dropout=round(float(dropout), 4),
            param_budget=final_params,
            chinchilla_fin_ratio=round(float(chinchilla_ratio), 4),
            est_peak_vram_gb=float(verified_rep["est_total_vram_gb"]),
            gradient_checkpointing=bool(final_ckpt),
            zero_copy_streaming=bool(final_zc),
            hardware_target=hw.profile_id,
            hardware_verification_status=hw.verification_status,
            n_eff_observations=float(eff_info.n_eff_total),
            raw_observations=int(eff_info.raw_total_ds1_plus_ds2),
            effective_info_ratio=float(eff_info.effective_info_ratio),
            agc_mode=fam_spec.agc_mode,
            preserve_phase_norm=fam_spec.preserve_phase_norm,
            reset_fast_memory_on_transfer=fam_spec.reset_fast_memory_on_transfer,
            bytes_per_param_optimizer_fp32=bpp_i,
            muon_lr=round(float(tr_u["muon_hidden_lr"]), 10),
            adamw_weight_decay=round(float(tr_u["adamw_hidden_wd"]), 6),
            mup_base_width=int(tr_u["base_width"]),
            completep_depth_alpha=float(tr_u["depth_alpha"]),
            rho_sde=round(float(tr_u["rho_sde"]), 6),
            pre_cooldown_vram_gb=float(verified_rep["pre_cooldown_alloc_gb"]),
            cooldown_vram_gb=float(verified_rep["peak_alloc_vram_gb"]),
            sharding_mode=eff_sharding,
            bema_cpu_offload=bool(verified_rep["bema_cpu_offload_effective"]),
            frozen_shadowed_params=int(verified_rep["frozen_shadowed_params"]),
            host_bema_offload_gb=float(verified_rep["host_bema_offload_gb"]),
            per_device_usable_vram_gb=round(float(usable_cap), 3),
        )

    def size_all_five_families_v15_fullstack(
        self,
        eff_info: EffectiveInfoBreakdown,
        *,
        hardware: str | HardwareProfileRecord = "local",
        dataset_arm: Literal["DS1", "DS2"] = "DS1",
        n_assets_peak: int | None = None,
        phys_dim: int | None = None,
        bytes_per_param: int = V15_LAZY_BEMA_COOLDOWN_BYTES_PER_PARAM,
        duration_ratio: float = 1.0,
        allow_ultra_wide_4096: bool = True,
        sharding_mode: str | None = None,
        bema_cpu_offload: bool = False,
        multimodal_tier: Literal["DS2", "DS1_MM3"] | None = None,
    ) -> dict[str, FamilyAutoSizePlan]:
        """Size all 5 canonical families (`F1`-`F5`) with calibrated V15 full-stack model."""
        allow_4096 = _require_strict_bool(allow_ultra_wide_4096, "allow_ultra_wide_4096")
        return {
            fid: self.size_family_v15_fullstack(
                fid,
                eff_info,
                hardware=hardware,
                dataset_arm=dataset_arm,
                n_assets_peak=n_assets_peak,
                phys_dim=phys_dim,
                bytes_per_param=bytes_per_param,
                duration_ratio=duration_ratio,
                allow_ultra_wide_4096=allow_4096,
                sharding_mode=sharding_mode,
                bema_cpu_offload=bema_cpu_offload,
                multimodal_tier=multimodal_tier,
            )
            for fid in CANONICAL_FIVE_FAMILIES
        }

    def size_all_five_families(
        self,
        eff_info: EffectiveInfoBreakdown,
        *,
        hardware: str | HardwareProfileRecord = "local",
        n_assets_peak: int = 4213,
        phys_dim: int = 253,
        allow_ultra_wide_4096: bool = False,
    ) -> dict[str, FamilyAutoSizePlan]:
        """Automatically size ALL 5 canonical families (`F1`-`F5` ONLY)."""
        allow_4096 = _require_strict_bool(allow_ultra_wide_4096, "allow_ultra_wide_4096")
        return {
            fid: self.size_family(
                fid,
                eff_info,
                hardware=hardware,
                n_assets_peak=n_assets_peak,
                phys_dim=phys_dim,
                allow_ultra_wide_4096=allow_4096,
            )
            for fid in CANONICAL_FIVE_FAMILIES
        }


# ---------------------------------------------------------------------------
# DELIVERABLE 3: Knowledge-Cutoff & Cross-Dataset Overlap Auditor
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PretrainedComponentRecord:
    """Registered external/pretrained component, encoder, scaler, or prior in `mars_titan`."""

    artifact_id: str
    source_model: str
    repo_location: str
    training_cutoff_ts_ns: int | None
    has_pretrained_weights: bool
    domain: Literal[
        "financial_ohlcv",
        "multilingual_text",
        "natural_images",
        "deterministic_lexicon",
        "fitted_scaler",
        "external_prior",
        "llm_retrieval",
    ]
    evidence_citation: str

    def __post_init__(self) -> None:
        _require_nonempty_stripped_str(self.artifact_id, "artifact_id")
        _require_nonempty_stripped_str(self.source_model, "source_model")
        _require_strict_bool(
            self.has_pretrained_weights, f"{self.artifact_id}.has_pretrained_weights"
        )
        if type(self.domain) is not str or self.domain not in VALID_PRETRAINED_DOMAINS:
            raise ValueError(
                f"Invalid domain={self.domain!r} for {self.artifact_id!r}; expected one of "
                f"{sorted(VALID_PRETRAINED_DOMAINS)}"
            )
        if self.has_pretrained_weights and self.training_cutoff_ts_ns is None:
            raise ValueError(
                f"Component {self.artifact_id!r} has pretrained/fitted weights and MUST declare "
                "explicit training_cutoff_ts_ns (fail-closed)"
            )
        if self.training_cutoff_ts_ns is not None:
            _validate_signed_ts_ns(
                self.training_cutoff_ts_ns,
                f"{self.artifact_id}.training_cutoff_ts_ns",
                data_mode=DataMode.MODE_B_LIVE_T0,
            )


@dataclass(frozen=True, slots=True)
class KnowledgeCutoffAuditEntry:
    """Audit result for ONE component against a simulated evaluation window."""

    artifact_id: str
    source_model: str
    training_cutoff_ts_ns: int | None
    is_pit_safe_pre_cutoff: bool
    contamination_risk_level: Literal[
        "NONE_PRETRAINING_FREE",
        "LOW_STRICTLY_PRE_WINDOW",
        "LOW_AT_WINDOW_BOUNDARY",
        "MODERATE_POST_EVENT_NON_FINANCIAL_PRIOR",
        "HIGH_POST_EVENT_PRETRAINING_KNOWLEDGE",
        "CRITICAL_DIRECT_MARKET_CONTAMINATION",
    ]
    overlap_days_past_sim_start: float
    remediation_action: str


@dataclass(frozen=True, slots=True)
class RetrospectiveCutoffAuditReport:
    """Complete fail-closed report for retrospective knowledge-cutoff contamination."""

    sim_start_ts_ns: int
    sim_end_ts_ns: int
    passed: bool
    disclosure_required: bool
    entries: tuple[KnowledgeCutoffAuditEntry, ...]
    pit_clean_artifacts: tuple[str, ...]
    contaminated_artifacts: tuple[str, ...]


class KnowledgeCutoffRegistry:
    """Fail-closed registry of pretrained encoders, foundation models, scalers & priors."""

    def __init__(self, components: Sequence[PretrainedComponentRecord] = ()) -> None:
        self._records: dict[str, PretrainedComponentRecord] = {}
        for rec in components:
            self.register(rec)

    def register(self, record: PretrainedComponentRecord) -> None:
        if record.artifact_id in self._records:
            raise ValueError(f"Duplicate artifact_id={record.artifact_id!r} in registry")
        self._records[record.artifact_id] = record

    def get(self, artifact_id: str) -> PretrainedComponentRecord:
        if artifact_id not in self._records:
            raise KeyError(
                f"Unregistered artifact_id={artifact_id!r} (fail-closed: register with explicit "
                "training_cutoff_ts_ns before audit)"
            )
        return self._records[artifact_id]

    def artifact_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._records.keys()))

    @classmethod
    def build_repo_default(cls) -> KnowledgeCutoffRegistry:
        """Populate exact primary-source components verified in `src/mars_titan/` & `configs/`."""
        return cls(
            [
                PretrainedComponentRecord(
                    artifact_id="minilm_l12_v2_frozen",
                    source_model=(
                        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
                        "@e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
                    ),
                    repo_location=(
                        "src/mars_titan/data/embeddings.py:15-16;"
                        "archived-pre-c5:configs/encoders/pretraining-free-sensitivity.json:10,15-19"
                    ),
                    training_cutoff_ts_ns=_utc_date_to_ts_ns(dt.date(2021, 7, 1), end_of_day=True),
                    has_pretrained_weights=True,
                    domain="multilingual_text",
                    evidence_citation=(
                        "Weights published 2021-06-23 (commit e62509716f); declared cutoff "
                        "2021-07-01 (archived pre-C5 prune: pretraining-free-sensitivity.json)"
                    ),
                ),
                PretrainedComponentRecord(
                    artifact_id="resnet18_imagenet1k_v1_frozen",
                    source_model="torchvision.models.resnet18(ResNet18_Weights.IMAGENET1K_V1)",
                    repo_location=(
                        "src/mars_titan/data/embeddings.py:256;"
                        "archived-pre-c5:configs/encoders/pretraining-free-sensitivity.json:11,17"
                    ),
                    training_cutoff_ts_ns=_utc_date_to_ts_ns(
                        dt.date(2012, 12, 31), end_of_day=True
                    ),
                    has_pretrained_weights=True,
                    domain="natural_images",
                    evidence_citation=(
                        "Trained on ILSVRC 2012 (ImageNet-1K natural images, non-financial); "
                        "disclosed in archived pre-C5 pretraining_free_encoders.py (Commit-5 prune)"
                    ),
                ),
                PretrainedComponentRecord(
                    artifact_id="kronos_official_foundation",
                    source_model="NeoQuasar/Kronos-{mini,small,base} + Kronos-Tokenizer-{2k,base}",
                    repo_location=(
                        "src/mars_titan/models/rivals_v13/kronos.py:45-77;"
                        "scripts/run_master_38metrics_9robustness_v13_fp32.py:446"
                    ),
                    training_cutoff_ts_ns=_utc_date_to_ts_ns(dt.date(2024, 6, 30), end_of_day=True),
                    has_pretrained_weights=True,
                    domain="financial_ohlcv",
                    evidence_citation=(
                        "Shi et al. AAAI 2026 (arXiv:2508.02739): pretraining OHLCV extends "
                        "through 2024-06 across NASDAQ & SSE (DIRECT pre-2024 contamination!)"
                    ),
                ),
                PretrainedComponentRecord(
                    artifact_id="pretraining_free_control_v1",
                    source_model="HashingVectorizer(char_wb 2-4, 384d) + 14px R/G ink (512d)",
                    repo_location=(
                        "archived-pre-c5:src/mars_titan/data/pretraining_free_encoders.py:35-51"
                    ),
                    training_cutoff_ts_ns=None,
                    has_pretrained_weights=False,
                    domain="deterministic_lexicon",
                    evidence_citation=(
                        "Zero learned weights or corpus vocabulary; stateless MurmurHash3 + "
                        "pixel-block ink averaging (100% PIT-clean across 1926-HOY)"
                    ),
                ),
                PretrainedComponentRecord(
                    artifact_id="quantmind_v15_bilingual_lexicon",
                    source_model="score_bilingual_financial_sentiment + SimHash-64 causal CSR",
                    repo_location=(
                        "src/mars_titan/v15/data_pipeline/quantmind_causal_v15.py:45-49;"
                        "src/mars_titan/data/quantmind_v2_v14.py:69"
                    ),
                    training_cutoff_ts_ns=None,
                    has_pretrained_weights=False,
                    domain="deterministic_lexicon",
                    evidence_citation=(
                        "Deterministic rule/lexicon scoring without pretrained neural weights; "
                        "NOTE: fitted scalers must still be fit strictly prefix-causally!"
                    ),
                ),
                PretrainedComponentRecord(
                    artifact_id="quantmind_legacy_persisted_scaler_us_2017",
                    source_model="quantmind_v15_dual_mask_csr_US.parquet robust scaler",
                    repo_location="reports/v15_full_dataset_1926_2026_audit.md:154",
                    training_cutoff_ts_ns=_utc_date_to_ts_ns(
                        dt.date(2017, 12, 14), end_of_day=True
                    ),
                    has_pretrained_weights=True,
                    domain="fitted_scaler",
                    evidence_citation=(
                        "Fitted on H_1Y train <= 2017-12-14; reusing on earlier OOF folds "
                        "(e.g. 2010) leaks 2010-2017 quantiles (refit per origin prefix!)"
                    ),
                ),
                PretrainedComponentRecord(
                    artifact_id="quantmind_legacy_persisted_scaler_cn_2017",
                    source_model="quantmind_v15_dual_mask_csr_CN.parquet robust scaler",
                    repo_location="reports/v15_full_dataset_1926_2026_audit.md:155",
                    training_cutoff_ts_ns=_utc_date_to_ts_ns(dt.date(2017, 9, 27), end_of_day=True),
                    has_pretrained_weights=True,
                    domain="fitted_scaler",
                    evidence_citation=(
                        "Fitted on H_1Y train <= 2017-09-27; reusing on earlier CN folds "
                        "leaks future scales (refit per origin prefix!)"
                    ),
                ),
                PretrainedComponentRecord(
                    artifact_id="shumway_delisting_tier2_prior",
                    source_model="Shumway (1997) / Shumway & Warther (1999) exchange DLRET prior",
                    repo_location="reports/v15_full_dataset_1926_2026_audit.md:66-74,207",
                    training_cutoff_ts_ns=_utc_date_to_ts_ns(
                        dt.date(1999, 12, 31), end_of_day=True
                    ),
                    has_pretrained_weights=True,
                    domain="external_prior",
                    evidence_citation=(
                        "Published 1997/1999; post-dated for pre-2000 US century evaluations — "
                        "always disclose & co-report 4-arm sweep (-30%, -55%, -100%)"
                    ),
                ),
            ]
        )


@dataclass(frozen=True, slots=True)
class CrossDatasetObservation:
    """Single canonical observation record used to audit Dataset 1 vs Dataset 2 overlap."""

    dataset_id: Literal["DATASET_1926_UNIFIED", "DATASET_2000_UNIFIED"]
    asset_uid: int
    canonical_symbol: str
    market_id: MarketId
    instrument_type: InstrumentType
    session_ts_ns: int
    horizon_code: str
    split_role: Literal["train", "val", "cal", "eval", "mode_b_holdout"]

    def __post_init__(self) -> None:
        if self.dataset_id not in ("DATASET_1926_UNIFIED", "DATASET_2000_UNIFIED"):
            raise ValueError(f"Invalid dataset_id={self.dataset_id!r}")
        _require_strict_int(self.asset_uid, "asset_uid", min_value=1, max_value=INT64_MAX)
        _require_nonempty_stripped_str(self.canonical_symbol, "canonical_symbol")
        mkt = _coerce_market_id(self.market_id)
        inst = _coerce_instrument_type(self.instrument_type)
        if (mkt, inst) not in LEGAL_FM8_MARKET_INSTRUMENT_PAIRS:
            raise ValueError(f"Illegal FM-8 pair ({mkt.name}, {inst.name})")
        _validate_signed_ts_ns(
            self.session_ts_ns, "session_ts_ns", data_mode=DataMode.MODE_B_LIVE_T0
        )
        h_norm = _normalize_horizon_code(self.horizon_code, "horizon_code")
        if h_norm != self.horizon_code:
            object.__setattr__(self, "horizon_code", h_norm)
        if self.split_role not in ("train", "val", "cal", "eval", "mode_b_holdout"):
            raise ValueError(f"Invalid split_role={self.split_role!r}")


@dataclass(frozen=True, slots=True)
class CrossDatasetOverlapReport:
    """Audit receipt proving canonical identity, zero double-counting, and split isolation."""

    ds1_count: int
    ds2_count: int
    raw_combined_count: int
    shared_observation_count: int
    deduplicated_unique_count: int
    uid_mismatch_count: int
    split_leakage_count: int
    uid_mismatch_witnesses: tuple[str, ...]
    split_leakage_witnesses: tuple[str, ...]
    passed: bool


class V15KnowledgeCutoffAndOverlapAuditor:
    """Fail-closed retrospective knowledge-cutoff & cross-dataset overlap/split auditor."""

    def __init__(self, registry: KnowledgeCutoffRegistry | None = None) -> None:
        self.registry = (
            registry if registry is not None else KnowledgeCutoffRegistry.build_repo_default()
        )

    def audit_retrospective_cutoff(
        self,
        sim_start_ts_ns: int,
        sim_end_ts_ns: int,
        *,
        active_artifact_ids: Sequence[str] | None = None,
        allow_contaminated: bool = False,
        data_mode: DataMode | str = DataMode.MODE_B_LIVE_T0,
    ) -> RetrospectiveCutoffAuditReport:
        """Audit registered components against `[sim_start_ts_ns, sim_end_ts_ns]` (fail-closed)."""
        allow_contam_b = _require_strict_bool(allow_contaminated, "allow_contaminated")
        t0 = _validate_signed_ts_ns(sim_start_ts_ns, "sim_start_ts_ns", data_mode=data_mode)
        t1 = _validate_signed_ts_ns(sim_end_ts_ns, "sim_end_ts_ns", data_mode=data_mode)
        if t1 < t0:
            raise ValueError(f"sim_end_ts_ns ({t1}) < sim_start_ts_ns ({t0})")

        if active_artifact_ids is not None:
            if isinstance(active_artifact_ids, (str, bytes)):
                raise TypeError("active_artifact_ids must be a sequence of artifact_id strings")
            ids = tuple(active_artifact_ids)
            if len(set(ids)) != len(ids):
                raise ValueError("DUPLICATE_ACTIVE_ARTIFACT_IDS: artifact_ids must be unique")
        else:
            ids = self.registry.artifact_ids()
        if len(ids) == 0:
            raise ValueError("EMPTY_ACTIVE_ARTIFACT_IDS: cannot pass cutoff audit with 0 artifacts")
        entries: list[KnowledgeCutoffAuditEntry] = []
        clean_ids: list[str] = []
        bad_ids: list[str] = []

        for aid in ids:
            rec = self.registry.get(aid)
            if not rec.has_pretrained_weights and rec.training_cutoff_ts_ns is None:
                entry = KnowledgeCutoffAuditEntry(
                    artifact_id=rec.artifact_id,
                    source_model=rec.source_model,
                    training_cutoff_ts_ns=None,
                    is_pit_safe_pre_cutoff=True,
                    contamination_risk_level="NONE_PRETRAINING_FREE",
                    overlap_days_past_sim_start=0.0,
                    remediation_action="NONE_REQUIRED",
                )
                clean_ids.append(rec.artifact_id)
            elif rec.training_cutoff_ts_ns is not None and rec.training_cutoff_ts_ns <= t0:
                is_strict_lt = rec.training_cutoff_ts_ns < t0
                entry = KnowledgeCutoffAuditEntry(
                    artifact_id=rec.artifact_id,
                    source_model=rec.source_model,
                    training_cutoff_ts_ns=rec.training_cutoff_ts_ns,
                    is_pit_safe_pre_cutoff=True,
                    contamination_risk_level=(
                        "LOW_STRICTLY_PRE_WINDOW" if is_strict_lt else "LOW_AT_WINDOW_BOUNDARY"
                    ),
                    overlap_days_past_sim_start=0.0,
                    remediation_action=(
                        "NONE_REQUIRED_STRICTLY_PRE_SIM_START"
                        if is_strict_lt
                        else "NONE_REQUIRED_AT_SIM_START_BOUNDARY"
                    ),
                )
                clean_ids.append(rec.artifact_id)
            else:
                if rec.training_cutoff_ts_ns is None:
                    raise RuntimeError("training_cutoff_ts_ns unexpectedly None")
                overlap_ns = max(0, rec.training_cutoff_ts_ns - t0)
                overlap_days = float(overlap_ns) / float(NS_PER_DAY)
                if rec.domain in ("financial_ohlcv", "fitted_scaler"):
                    risk: Literal[
                        "NONE_PRETRAINING_FREE",
                        "LOW_STRICTLY_PRE_WINDOW",
                        "LOW_AT_WINDOW_BOUNDARY",
                        "MODERATE_POST_EVENT_NON_FINANCIAL_PRIOR",
                        "HIGH_POST_EVENT_PRETRAINING_KNOWLEDGE",
                        "CRITICAL_DIRECT_MARKET_CONTAMINATION",
                    ] = "CRITICAL_DIRECT_MARKET_CONTAMINATION"
                    remed = (
                        "REFUSE_RETROSPECTIVE_CLAIM: refit strictly < sim_start_ts_ns or "
                        "quarantine to post-cutoff prospective evaluation only"
                    )
                elif rec.domain in ("multilingual_text", "llm_retrieval"):
                    risk = "HIGH_POST_EVENT_PRETRAINING_KNOWLEDGE"
                    remed = (
                        "SUBSTITUTE_PRETRAINING_FREE_CONTROL: use pretraining_free_control_v1 "
                        "or restrict primary inference to sessions >= training_cutoff_ts_ns"
                    )
                else:
                    risk = "MODERATE_POST_EVENT_NON_FINANCIAL_PRIOR"
                    remed = (
                        "MANDATORY_SENSITIVITY_DISCLOSURE: co-report pretraining-free control "
                        "or multi-arm prior sensitivity sweep"
                    )
                entry = KnowledgeCutoffAuditEntry(
                    artifact_id=rec.artifact_id,
                    source_model=rec.source_model,
                    training_cutoff_ts_ns=rec.training_cutoff_ts_ns,
                    is_pit_safe_pre_cutoff=False,
                    contamination_risk_level=risk,
                    overlap_days_past_sim_start=round(overlap_days, 4),
                    remediation_action=remed,
                )
                bad_ids.append(rec.artifact_id)
            entries.append(entry)

        passed = len(bad_ids) == 0
        report = RetrospectiveCutoffAuditReport(
            sim_start_ts_ns=t0,
            sim_end_ts_ns=t1,
            passed=passed,
            disclosure_required=not passed,
            entries=tuple(entries),
            pit_clean_artifacts=tuple(clean_ids),
            contaminated_artifacts=tuple(bad_ids),
        )
        if not passed and not allow_contam_b:
            raise KnowledgeCutoffContaminationError(
                f"RETROSPECTIVE_KNOWLEDGE_CUTOFF_CONTAMINATION: {len(bad_ids)} active artifact(s) "
                f"have training_cutoff_ts_ns > sim_start_ts_ns ({t0}): {bad_ids}"
            )
        return report

    @staticmethod
    def audit_two_dataset_overlap_and_splits(
        ds1_observations: Sequence[CrossDatasetObservation],
        ds2_observations: Sequence[CrossDatasetObservation],
        *,
        claimed_statistical_n: int | None = None,
        data_mode: DataMode | str = DataMode.MODE_A_PRE2024,
        raise_on_violation: bool = True,
    ) -> CrossDatasetOverlapReport:
        """Audit Dataset 1 (`1926->HOY`) vs Dataset 2 (`2000->HOY`) identity, dedup & split safety.

        Fail-closed checks:
        1. Unconditional signed int64 clock validation + Mode A `< 2024-01-01Z` seal on EVERY
           observation (`mode_b_holdout` forbidden in Mode A; in Mode B requires `>= 2024-01-01Z`).
        2. Exact bidirectional 1-to-1 bijection between `(market_id, instrument_type,
           canonical_symbol, session_ts_ns, horizon_code)` and `(asset_uid, session_ts_ns,
           horizon_code)` BOTH within each dataset AND across Dataset 1 vs Dataset 2.
        3. Exact deduplication of shared observations — fails closed if `claimed_statistical_n >
           deduplicated_unique_count`.
        4. Split isolation — fails closed if ANY observation (intra-dataset OR cross-dataset)
           crosses discordant split roles (`train` vs `val`/`cal`/`eval`/`mode_b_holdout`).
        """
        mode = _coerce_data_mode(data_mode)
        raise_viol_b = _require_strict_bool(raise_on_violation, "raise_on_violation")
        claimed_n_i = (
            _require_strict_int(claimed_statistical_n, "claimed_statistical_n", min_value=0)
            if claimed_statistical_n is not None
            else None
        )
        valid_roles = {"train", "val", "cal", "eval", "mode_b_holdout"}
        uid_mismatches: list[str] = []
        split_leaks: list[str] = []
        # Global 1-to-1 identity maps across ALL timestamps & horizons (intra- AND cross-dataset!)
        # Catches the exact US-1926 vs Crypto UID collision class even across disjoint calendars!
        global_uid_to_ent: dict[int, tuple[int, int, str]] = {}
        global_ent_to_uid: dict[tuple[int, int, str], int] = {}

        def _index_corpus(
            obs_seq: Sequence[CrossDatasetObservation],
            expected_ds: str,
        ) -> tuple[
            dict[tuple[int, int, str, int, str], CrossDatasetObservation],
            dict[tuple[int, int, str], CrossDatasetObservation],
            int,
        ]:
            by_sym: dict[tuple[int, int, str, int, str], CrossDatasetObservation] = {}
            by_uid: dict[tuple[int, int, str], CrossDatasetObservation] = {}
            exact_intra_dups = 0
            for ob in obs_seq:
                if ob.dataset_id != expected_ds:
                    raise ValueError(f"Expected dataset_id={expected_ds!r}, got {ob.dataset_id!r}")
                if ob.split_role not in valid_roles:
                    raise ValueError(f"Invalid split_role={ob.split_role!r}")
                h_can = _normalize_horizon_code(ob.horizon_code, "horizon_code")
                if h_can != ob.horizon_code:
                    raise ValueError(f"Non-canonical horizon_code={ob.horizon_code!r}")
                _require_nonempty_stripped_str(ob.canonical_symbol, "canonical_symbol")
                mkt = _coerce_market_id(ob.market_id)
                inst = _coerce_instrument_type(ob.instrument_type)
                if (mkt, inst) not in LEGAL_FM8_MARKET_INSTRUMENT_PAIRS:
                    raise ValueError(f"Illegal FM-8 pair ({mkt.name}, {inst.name})")
                # Unconditional Mode A seal: NEVER let split_role="mode_b_holdout" bypass Mode A!
                if mode == DataMode.MODE_A_PRE2024 and ob.split_role == "mode_b_holdout":
                    raise SealViolationError(
                        f"{expected_ds}: split_role='mode_b_holdout' forbidden under MODE_A_PRE2024"
                    )
                ts = _validate_signed_ts_ns(
                    ob.session_ts_ns, f"{expected_ds}.session_ts_ns", data_mode=mode
                )
                if (
                    mode == DataMode.MODE_B_LIVE_T0
                    and ob.split_role == "mode_b_holdout"
                    and ts < SEAL_CUTOFF_TS_NS
                ):
                    raise SealViolationError(
                        f"{expected_ds}: mode_b_holdout timestamp {ts} < SEAL_CUTOFF_TS_NS "
                        f"({SEAL_CUTOFF_TS_NS})"
                    )
                uid_i = _require_strict_int(
                    ob.asset_uid, f"{expected_ds}.asset_uid", min_value=1, max_value=INT64_MAX
                )
                cur_ent = (int(mkt), int(inst), ob.canonical_symbol)
                # Global timestamp/horizon-independent bijection checks!
                if uid_i in global_uid_to_ent and global_uid_to_ent[uid_i] != cur_ent:
                    uid_mismatches.append(
                        f"GLOBAL_UID_ENTITY_COLLISION uid={uid_i}: "
                        f"{global_uid_to_ent[uid_i]} != {cur_ent} ({expected_ds})"
                    )
                else:
                    global_uid_to_ent[uid_i] = cur_ent
                if cur_ent in global_ent_to_uid and global_ent_to_uid[cur_ent] != uid_i:
                    uid_mismatches.append(
                        f"GLOBAL_ENTITY_UID_MISMATCH entity={cur_ent}: "
                        f"uid={global_ent_to_uid[cur_ent]} != {uid_i} ({expected_ds})"
                    )
                else:
                    global_ent_to_uid[cur_ent] = uid_i

                s_key = (int(mkt), int(inst), ob.canonical_symbol, ts, ob.horizon_code)
                u_key = (uid_i, ts, ob.horizon_code)

                # Intra-dataset bijection, exact-duplicate & split-isolation checks (deduplicated!)
                intra_split_logged = False
                if s_key in by_sym:
                    prev_s = by_sym[s_key]
                    if prev_s.asset_uid != uid_i:
                        uid_mismatches.append(
                            f"INTRA_{expected_ds} {s_key}: uid={prev_s.asset_uid} != {uid_i}"
                        )
                    if prev_s.split_role != ob.split_role:
                        split_leaks.append(
                            f"INTRA_{expected_ds} {s_key}: {prev_s.split_role} vs {ob.split_role}"
                        )
                        intra_split_logged = True
                    if prev_s.asset_uid == uid_i and prev_s.split_role == ob.split_role:
                        exact_intra_dups += 1
                        uid_mismatches.append(f"INTRA_{expected_ds}_EXACT_DUPLICATE {s_key}")
                else:
                    by_sym[s_key] = ob

                if u_key in by_uid:
                    prev_u = by_uid[u_key]
                    prev_ent = (
                        int(_coerce_market_id(prev_u.market_id)),
                        int(_coerce_instrument_type(prev_u.instrument_type)),
                        prev_u.canonical_symbol,
                    )
                    if prev_ent != cur_ent:
                        uid_mismatches.append(
                            f"INTRA_{expected_ds}_UID_COLLISION {u_key}: {prev_ent} != {cur_ent}"
                        )
                    if prev_u.split_role != ob.split_role and not intra_split_logged:
                        split_leaks.append(
                            f"INTRA_{expected_ds} {u_key}: {prev_u.split_role} vs {ob.split_role}"
                        )
                else:
                    by_uid[u_key] = ob
            return by_sym, by_uid, exact_intra_dups

        ds1_sym, ds1_uid, _ = _index_corpus(ds1_observations, "DATASET_1926_UNIFIED")
        ds2_sym, ds2_uid, _ = _index_corpus(ds2_observations, "DATASET_2000_UNIFIED")

        # 1A. Forward bijection: shared entity-time-horizon MUST keep exact asset_uid & split
        cross_split_logged_u_keys: set[tuple[int, int, str]] = set()
        for s_key in sorted(ds1_sym.keys() & ds2_sym.keys()):
            o1, o2 = ds1_sym[s_key], ds2_sym[s_key]
            if o1.asset_uid != o2.asset_uid:
                uid_mismatches.append(f"{s_key}: ds1_uid={o1.asset_uid} != ds2_uid={o2.asset_uid}")
            if o1.split_role != o2.split_role:
                split_leaks.append(f"{s_key}: ds1={o1.split_role} vs ds2={o2.split_role}")
                if o1.asset_uid == o2.asset_uid:
                    cross_split_logged_u_keys.add(
                        (int(o1.asset_uid), int(o1.session_ts_ns), o1.horizon_code)
                    )

        # 1B. Reverse bijection: same `(asset_uid, ts, horizon)` MUST map to exact same entity
        shared_uid_keys = ds1_uid.keys() & ds2_uid.keys()
        true_shared_count = 0
        for u_key in sorted(shared_uid_keys):
            o1, o2 = ds1_uid[u_key], ds2_uid[u_key]
            ent1 = (
                int(_coerce_market_id(o1.market_id)),
                int(_coerce_instrument_type(o1.instrument_type)),
                o1.canonical_symbol,
            )
            ent2 = (
                int(_coerce_market_id(o2.market_id)),
                int(_coerce_instrument_type(o2.instrument_type)),
                o2.canonical_symbol,
            )
            if ent1 != ent2:
                uid_mismatches.append(
                    f"CROSS_MARKET_OR_ENTITY_UID_COLLISION {u_key}: ds1={ent1} != ds2={ent2}"
                )
            else:
                true_shared_count += 1
                if o1.split_role != o2.split_role and u_key not in cross_split_logged_u_keys:
                    leak_msg = f"{u_key}: ds1={o1.split_role} vs ds2={o2.split_role}"
                    split_leaks.append(leak_msg)

        # Preserve TRUE raw input row counts (never silently collapse intra-DS duplicates!)
        n1_raw = len(ds1_observations)
        n2_raw = len(ds2_observations)
        raw_comb = n1_raw + n2_raw
        n_shared = true_shared_count
        n_dedup = len(ds1_sym) + len(ds2_sym) - n_shared

        double_count_violation = claimed_n_i is not None and claimed_n_i > n_dedup

        passed = len(uid_mismatches) == 0 and len(split_leaks) == 0 and not double_count_violation
        report = CrossDatasetOverlapReport(
            ds1_count=n1_raw,
            ds2_count=n2_raw,
            raw_combined_count=raw_comb,
            shared_observation_count=n_shared,
            deduplicated_unique_count=n_dedup,
            uid_mismatch_count=len(uid_mismatches),
            split_leakage_count=len(split_leaks),
            uid_mismatch_witnesses=tuple(uid_mismatches[:20]),
            split_leakage_witnesses=tuple(split_leaks[:20]),
            passed=passed,
        )
        if raise_viol_b:
            if uid_mismatches:
                raise CrossDatasetOverlapViolationError(
                    f"CANONICAL_UID_MISMATCH_OR_COLLISION ({len(uid_mismatches)}): "
                    f"{uid_mismatches[:5]}"
                )
            if split_leaks:
                raise CrossDatasetSplitLeakageError(
                    f"CROSS_OR_INTRA_DATASET_SPLIT_LEAKAGE ({len(split_leaks)} observations "
                    f"crossed split roles): {split_leaks[:5]}"
                )
            if double_count_violation:
                raise CrossDatasetOverlapViolationError(
                    f"STATISTICAL_DOUBLE_COUNTING: claimed_statistical_n={claimed_n_i} "
                    f"> deduplicated_unique_count={n_dedup} (shared={n_shared} counted twice!)"
                )
        return report


# ---------------------------------------------------------------------------
# DELIVERABLE 4: Astra-Max-Corrected V15 5-Stage Curriculum Orchestrator
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Stage1OriginReceipt:
    """Prefix-causal Stage-1 MarketPhysicsJEPA receipt for ONE chronological origin."""

    origin_id: str
    origin_cutoff_ts_ns: int
    scaler_fit_end_ts_ns: int
    selection_ts_ns: int
    max_target_end_ts_ns: int
    max_label_avail_ts_ns: int
    representation_sha256: str
    data_mode: str
    prefix_causal_verified: bool
    fm8_representation_sha256: Mapping[int, str] = field(
        default_factory=lambda: MappingProxyType({})
    )


@dataclass(frozen=True, slots=True)
class ImmutableForecastShard:
    """Immutable Stage-2 forecast shard binding `(forecast, model_hash, origin, maturity)`."""

    shard_id: str
    family_id: str
    fm8_code: int
    origin_ts_ns: int
    maturity_ts_ns: int
    model_hash: str
    forecast_sha256: str
    oof_valid_mask_sha256: str
    n_horizons: int
    n_quantiles: int
    has_ruin_atom: bool
    era_absent_code: int


@dataclass(frozen=True, slots=True)
class Stage2DistributionalReceipt:
    """Stage-2A (Purged OOF GBDT per FM-8) + Stage-2B (12H/19Q F1-F5 residual) receipt."""

    stage1_origin_ids: tuple[str, ...]
    families_trained: tuple[str, ...]
    fm8_partitions: tuple[int, ...]
    shards: tuple[ImmutableForecastShard, ...]
    producer_model_hash: str
    producer_frozen: bool


@dataclass(frozen=True, slots=True)
class Stage3DecisionReceipt:
    """Stage-3 Frozen-Belief Causal DFL/OW/Kelly receipt (`D_tr_dec1` fit -> `D_tr_dec2` emit)."""

    producer_model_hash: str
    producer_frozen_verified: bool
    dec1_start_session: int
    dec1_last_exit_session: int
    dec2_start_session: int
    dec2_last_exit_session: int
    inter_window_full_sessions: int
    stage3_model_hash: str
    stage3_frozen_before_dec2_emit: bool
    dec2_forward_actions_sha256: str


@dataclass(frozen=True, slots=True)
class Stage4OverlayReceipt:
    """Stage-4 Optional Scoped F5 Execution-Overlay RL receipt (`D_tr_dec2` ONLY)."""

    target_family_id: str
    frozen_families: tuple[str, ...]
    f5_forecast_trunk_frozen: bool
    data_policy: str
    training_source: str
    league_role: Literal["STRESS_EVAL_ONLY"]
    league_opponents_cutoff_verified: bool
    dated_cost_cn_cut_verified: bool
    delta_sharpe_1x_vs_stage3_dfl: float
    delta_sharpe_2x_vs_stage3_dfl: float
    delta_sharpe_1x_vs_gbdt: float
    f5_overlay_promoted: bool
    deployed_stage: Literal["STAGE_4_F5_OVERLAY", "STAGE_3_FROZEN_DFL"]
    deployed_model_hash: str


@dataclass(frozen=True, slots=True)
class Stage5CalibrationCellReceipt:
    """Per-(market, FM-8, horizon) Stage-5 disjoint `D_cal` block-power & certification cell."""

    market: str
    fm8_code: int
    horizon_code: str
    n_cal_sessions: int
    horizon_shift_sessions: int
    embargo_sessions: int
    block_width: int
    n_thresholds_bonferroni: int
    blocks_available: int
    blocks_required: int
    sessions_needed_min: int
    n_active_bets: int
    empirical_risk: float | None
    ucb_risk: float | None
    alpha: float
    delta: float
    certified: bool
    certification_status: Literal["CERTIFIED_PASS", "UNCERTIFIED_ABSTAIN"]
    abstain_reason: str | None


@dataclass(frozen=True, slots=True)
class Stage5GateReceipt:
    """Stage-5 Lock -> Disjoint `D_cal` -> 1-Shot `D_ev` -> Sealed Mode B receipt."""

    winner_family_id: str
    winner_model_hash: str
    curriculum_lock_digest: str
    cal_gap_sessions_after_prior_exit: int
    ev_gap_sessions_after_cal_exit: int
    calibration_cells: tuple[Stage5CalibrationCellReceipt, ...]
    n_certified_cells: int
    n_uncertified_abstain_cells: int
    d_ev_opened_once: bool
    mode_b_sealed: bool


def compute_calendar_block_power(
    *,
    market: MarketId | str,
    fm8_code: int,
    horizon_code: str,
    n_cal_sessions: int,
    embargo_sessions: int = 5,
    block_width: int = 1,
    alpha: float = 0.05,
    delta: float = 0.05,
    n_thresholds_bonferroni: int = 1,
    n_active_bets: int = 0,
    empirical_risk: float | None = None,
    empirical_block_std: float | None = None,
) -> Stage5CalibrationCellReceipt:
    """Exact Stage-5 calendar block-power check publishing honest `UNCERTIFIED_ABSTAIN` on failure.

    Reconciled directly with `codex_v15_curriculum_order_audit.md:17-26` and
    `regime_killswitch_ttt.py:295-312`:
      - Daily `H_1D`/`H_O2O` (`shift=1`, `block_width=1`, `gap=1`): `min_blocks = 174` at
        `(0.05, 0.05)` (`347` eligible sessions; `281` blocks for 10 Bonferroni thresholds).
      - Annual `H_1Y` (`shift=253` US/CN NEXT_OPEN, `366` CRYPTO; phase rule
        `next_start - prev_last_exit - 1 >= 5` => `gap = shift + embargo - 1 = 257 / 370`):
        requires `174 + 173 * 257 = 44,635` equity sessions or `64,184` crypto days ->
        on any realistic Mode A `D_cal` (`<= 504` US / `<= 730` Crypto), `blocks_available <= 2`,
        so `H_1Y` selective risk MUST publish **`UNCERTIFIED_ABSTAIN`**!
    """
    mkt = _coerce_market_id(market)
    mkt_short = _market_code_short(mkt)
    fm8_i = _require_strict_int(fm8_code, "fm8_code", min_value=0)
    if fm8_i not in LEGAL_FM8_PARTITION_IDS:
        raise ValueError(f"Illegal fm8_code={fm8_i}")
    if (fm8_i // FM8_INSTRUMENT_STRIDE) != int(mkt):
        raise ValueError(
            f"FM8_MARKET_MISMATCH: fm8_code={fm8_i} belongs to market_id="
            f"{fm8_i // FM8_INSTRUMENT_STRIDE}, not {mkt.name} ({int(mkt)})"
        )
    horizon_code = _normalize_horizon_code(horizon_code, "horizon_code")
    n_cal_i = _require_strict_int(n_cal_sessions, "n_cal_sessions", min_value=0)
    emb_i = _require_strict_int(embargo_sessions, "embargo_sessions")
    if emb_i < 5:
        raise CurriculumBoundaryError(
            f"Stage 5 requires embargo_sessions >= 5 complete sessions, got {emb_i}"
        )
    bw_i = _require_strict_int(block_width, "block_width", min_value=1)
    n_thr = _require_strict_int(n_thresholds_bonferroni, "n_thresholds_bonferroni", min_value=1)
    n_bets_i = _require_strict_int(n_active_bets, "n_active_bets", min_value=0)
    alpha_f = _assert_finite_float(alpha, "alpha")
    delta_f = _assert_finite_float(delta, "delta")
    if not (0.0 < alpha_f < 1.0) or not (0.0 < delta_f < 1.0):
        raise ValueError(f"alpha ({alpha_f}) and delta ({delta_f}) must lie strictly in (0, 1)")
    # Exact log-space Bonferroni term handles arbitrary `n_thr` (e.g. 10**400) & tiny `delta`
    # (`1e-320`) without `float(n_thr)` or `2.0 / eff_delta` OverflowError!
    log_term = math.log(2.0) - math.log(delta_f) + math.log(n_thr)
    if n_thr <= 10**12 and delta_f >= 1e-290 and alpha_f >= 1e-290:
        b_req = min_zero_loss_certifiable_blocks(alpha_f, delta_f / float(n_thr))
    else:
        with np.errstate(over="ignore"):
            b_raw = 1.0 + (7.0 * log_term) / (3.0 * alpha_f)
        if math.isfinite(b_raw) and b_raw <= 1e15:
            b_req = max(2, math.ceil(b_raw))
            while (7.0 * log_term) / (3.0 * float(b_req - 1)) > alpha_f:
                b_req += 1
        else:
            req_frac = (Fraction(7) * Fraction(log_term)) / (Fraction(3) * Fraction(alpha_f))
            b_req = max(2, int(math.ceil(req_frac)) + 1)
            while (Fraction(7) * Fraction(log_term)) > (
                Fraction(3) * Fraction(b_req - 1) * Fraction(alpha_f)
            ):
                b_req += 1

    h_id = HORIZON_12_CODE_TO_ID[horizon_code]
    h_def = HORIZON_DEFINITIONS[h_id]
    # Exact NEXT_OPEN shift in sessions matching horizon_labels.py & Astra calendar audit
    if h_def.is_intraday:
        shift_sess = 1
    elif h_id == HorizonId.H_7D:
        shift_sess = 7 if mkt == MarketId.CRYPTO_24X7 else 6  # 5 trading + 1 next-open
    elif h_id in (HorizonId.H_1D, HorizonId.H_O2O):
        shift_sess = 1
    else:
        base_s = h_def.crypto_days if mkt == MarketId.CRYPTO_24X7 else h_def.equity_sessions
        shift_sess = int(base_s) + 1  # NEXT_OPEN adds 1 session (252+1=253, 365+1=366)

    # Intervening empty sessions between non-overlapping embargoed blocks:
    # - Daily (shift=1) at baseline 5-session phase rule: best-case b=g=1 (347 sess / 174 blocks);
    #   any stricter embargo_sessions > 5 monotonically adds (emb_i - 5) buffer sessions!
    # - Multi-session (shift > 1): full label maturity + embargo separation (`shift + emb - 1`).
    if shift_sess <= 1:
        gap_between_blocks = 1 + max(0, emb_i - 5)
    else:
        gap_between_blocks = shift_sess + emb_i - 1

    stride = bw_i + gap_between_blocks
    sessions_needed_min = int(b_req) * bw_i + (int(b_req) - 1) * gap_between_blocks
    if n_cal_i < bw_i:
        b_avail = 0
    else:
        b_avail = 1 + (n_cal_i - bw_i) // stride

    ucb_val: float | None = None
    certified = False
    abstain_reason: str | None = None

    if empirical_block_std is not None:
        sd_checked = _assert_finite_float(empirical_block_std, "empirical_block_std")
        if sd_checked < 0.0:
            raise ValueError(f"empirical_block_std must be >= 0, got {sd_checked}")
    else:
        sd_checked = 0.0

    r_out: float | None = None
    if empirical_risk is not None:
        if isinstance(empirical_risk, (bool, np.bool_, Enum)) or not isinstance(
            empirical_risk, (int, float, np.integer, np.floating)
        ):
            raise TypeError(
                f"empirical_risk must be numeric float or None, got {type(empirical_risk).__name__}"
            )
        if isinstance(empirical_risk, np.floating) and empirical_risk.dtype.itemsize < 4:
            raise TypeError(
                f"PRECISION_POLICY_VIOLATION: empirical_risk has forbidden sub-FP32 scalar "
                f"{empirical_risk.dtype}"
            )
        r_raw = float(empirical_risk)
        if math.isfinite(r_raw):
            # Validate range [0, 1] unconditionally (even when b_avail < b_req)!
            if not (0.0 <= r_raw <= 1.0):
                raise ValueError(f"empirical_risk must be in [0, 1], got {r_raw}")
            r_out = r_raw
        else:
            # Never store raw NaN/Inf inside the receipt (preserves strict JSON allow_nan=False!)
            r_out = None

    if b_avail < b_req:
        abstain_reason = (
            f"INSUFFICIENT_CALENDAR_BLOCK_POWER: horizon={horizon_code} has "
            f"blocks_available={b_avail} < blocks_required={b_req} "
            f"(needs >= {sessions_needed_min} sessions, got {n_cal_i})"
        )
    elif n_bets_i <= 0:
        abstain_reason = "ZERO_ACTIVE_BETS_CANNOT_CERTIFY_SELECTIVE_RISK"
    elif r_out is None:
        abstain_reason = "MISSING_OR_NONFINITE_EMPIRICAL_RISK"
    else:
        # Maurer-Pontil (2009) Empirical-Bernstein UCB; handles arbitrary huge `b_avail` (10**400)
        # without `float(b_avail)` OverflowError!
        if b_avail > 10**300:
            eb_var_term = 0.0
            eb_lin_term = 0.0
        else:
            eb_var_term = sd_checked * math.sqrt(2.0 * (log_term / float(b_avail)))
            eb_lin_term = (7.0 * log_term) / (3.0 * float(max(b_avail - 1, 1)))
        ucb_val = min(1.0, r_out + eb_var_term + eb_lin_term)
        if ucb_val <= alpha_f:
            certified = True
            abstain_reason = None
        else:
            abstain_reason = (
                f"EMPIRICAL_BERNSTEIN_UCB_EXCEEDS_ALPHA: ucb={ucb_val:.6f} > alpha={alpha_f:.6f}"
            )

    return Stage5CalibrationCellReceipt(
        market=mkt_short,
        fm8_code=fm8_i,
        horizon_code=horizon_code,
        n_cal_sessions=n_cal_i,
        horizon_shift_sessions=int(shift_sess),
        embargo_sessions=emb_i,
        block_width=bw_i,
        n_thresholds_bonferroni=int(n_thr),
        blocks_available=int(b_avail),
        blocks_required=int(b_req),
        sessions_needed_min=int(sessions_needed_min),
        n_active_bets=n_bets_i,
        empirical_risk=r_out,
        ucb_risk=ucb_val,
        alpha=alpha_f,
        delta=delta_f,
        certified=certified,
        certification_status="CERTIFIED_PASS" if certified else "UNCERTIFIED_ABSTAIN",
        abstain_reason=abstain_reason,
    )


class V15FiveStageCurriculumOrchestrator:
    """Astra-Max-corrected 5-Stage Curriculum Orchestrator (`F1`-`F5` ONLY, Mode A vs Mode B)."""

    MIN_EMBARGO_SESSIONS: int = 5

    def __init__(
        self,
        *,
        data_mode: DataMode | str = DataMode.MODE_A_PRE2024,
        precision_policy: str = "strict_ieee_fp32",
    ) -> None:
        self.data_mode = _coerce_data_mode(data_mode)
        self.precision_policy: Literal["strict_ieee_fp32"] = _assert_strict_ieee_fp32_policy(
            precision_policy
        )
        self.allow_tf32: Literal[False] = False
        self.autocast_enabled: Literal[False] = False
        self.matmul_precision: Literal["highest"] = "highest"
        self._stage1_receipts: dict[str, Stage1OriginReceipt] = {}
        self._stage2_receipt: Stage2DistributionalReceipt | None = None
        self._stage3_receipt: Stage3DecisionReceipt | None = None
        self._stage4_receipt: Stage4OverlayReceipt | None = None
        self._stage5_receipt: Stage5GateReceipt | None = None
        self._d_ev_opened_once: bool = False
        self._opened_ev_starts: set[int] = set()
        self._mode_b_sealed: bool = True
        self._locked_winner_identity: tuple[str, str] | None = None
        self._locked_stage5_digest: str | None = None

    @property
    def mode_b_sealed(self) -> bool:
        return self._mode_b_sealed

    def _assert_curriculum_mutable(self, stage_name: str) -> None:
        """Permanently block Stages 1-4 once 1-shot D_ev has opened or Mode B has unsealed!"""
        if self._d_ev_opened_once or not self._mode_b_sealed:
            raise CurriculumBoundaryError(
                f"CURRICULUM_LOCKED_AFTER_D_EV_OPEN: cannot execute {stage_name} after "
                "1-shot D_ev has opened or Mode B has unsealed (prevents post-peek retraining "
                "and Mode-B holdout leakage!)"
            )

    def _effective_stage_data_mode(self) -> DataMode:
        """Enforce Mode-A `< 2024` seal in Stages 1-4 while `mode_b_sealed` is True!"""
        if self._mode_b_sealed or self.data_mode == DataMode.MODE_A_PRE2024:
            return DataMode.MODE_A_PRE2024
        return DataMode.MODE_B_LIVE_T0

    @staticmethod
    def _sha256_payload(payload: Mapping[str, Any]) -> str:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
        return hashlib.sha256(raw).hexdigest()

    def run_stage1_prefix_jepa_from_full_panel(
        self,
        *,
        origin_id: str,
        origin_cutoff_ts_ns: int,
        scaler_fit_end_ts_ns: int,
        selection_ts_ns: int,
        full_target_end_ts_ns: Sequence[int] | np.ndarray,
        full_label_avail_ts_ns: Sequence[int] | np.ndarray,
        full_feature_matrix: np.ndarray,
        full_fm8_partition_ids: Sequence[int] | np.ndarray | None = None,
    ) -> Stage1OriginReceipt:
        """Causally slice full panel strictly `< origin_cutoff_ts_ns` and execute Stage-1 JEPA.

        Enforces `self._effective_stage_data_mode()` on ALL full-panel clocks (refusing Mode-B
        `>= 2024` timestamps while Mode B is sealed!). Mutating ANY valid Mode-A suffix row with
        `target_end_ts_ns >= origin_cutoff_ts_ns` produces bit-identical `representation_sha256`!
        When `full_fm8_partition_ids` is supplied, centering & hashing are strictly isolated per
        `FM-8` partition (`0.000e+00` cross-market bleed!).
        """
        self._assert_curriculum_mutable("Stage 1")
        eff_mode = self._effective_stage_data_mode()
        cut = _validate_signed_ts_ns(origin_cutoff_ts_ns, "origin_cutoff_ts_ns", data_mode=eff_mode)
        te_all = _as_strict_signed_int64_1d(full_target_end_ts_ns, "full_target_end_ts_ns")
        la_all = _as_strict_signed_int64_1d(full_label_avail_ts_ns, "full_label_avail_ts_ns")
        x_all = _as_strict_float64_nd(full_feature_matrix, "full_feature_matrix", ndim=2)
        if te_all.size == 0 or te_all.size != la_all.size or x_all.shape[0] != te_all.size:
            raise CurriculumBoundaryError(
                "Full panel clocks and feature matrix must be aligned and non-empty"
            )
        fm8_all: np.ndarray | None = None
        if full_fm8_partition_ids is not None:
            fm8_all = _as_strict_signed_int64_1d(full_fm8_partition_ids, "full_fm8_partition_ids")
            if fm8_all.size != te_all.size:
                raise ValueError(
                    f"full_fm8_partition_ids length {fm8_all.size} != n_rows {te_all.size}"
                )
            for code in sorted(int(c) for c in np.unique(fm8_all).tolist()):
                if code not in LEGAL_FM8_PARTITION_IDS:
                    raise ValueError(f"Illegal FM-8 partition code {code} in Stage 1 full panel")
        # Validate EVERY full-panel clock against active Mode A / sealed Mode B ceiling!
        for idx_i in range(int(te_all.size)):
            _validate_signed_ts_ns(int(te_all[idx_i]), "full_target_end_ts_ns", data_mode=eff_mode)
            _validate_signed_ts_ns(int(la_all[idx_i]), "full_label_avail_ts_ns", data_mode=eff_mode)
        causal_mask = (te_all < cut) & (la_all < cut)
        if not np.any(causal_mask):
            raise CurriculumBoundaryError(
                f"STAGE1_EMPTY_CAUSAL_PREFIX: zero rows strictly precede origin_cutoff={cut}"
            )
        return self.run_stage1_prefix_jepa(
            origin_id=origin_id,
            origin_cutoff_ts_ns=cut,
            scaler_fit_end_ts_ns=scaler_fit_end_ts_ns,
            selection_ts_ns=selection_ts_ns,
            target_end_ts_ns=te_all[causal_mask],
            label_avail_ts_ns=la_all[causal_mask],
            prefix_feature_matrix=x_all[causal_mask],
            fm8_partition_ids=None if fm8_all is None else fm8_all[causal_mask],
        )

    @staticmethod
    def _hash_prefix_matrix_fp64(x_mat: np.ndarray) -> str:
        """Per-column dyadic prefix-only centering + signed-zero canonicalization (`+ 0.0`)."""
        n_cols = int(x_mat.shape[1])
        col_exps: list[int] = []
        med_payload = np.zeros(n_cols, dtype=np.float64)
        rep_payload = np.zeros_like(x_mat, dtype=np.float64)
        for j in range(n_cols):
            col_j = x_mat[:, j]
            mx_j, exp_j = _dyadic_max_exp(col_j)
            if mx_j == 0.0:
                col_exps.append(0)
            else:
                col_exps.append(exp_j)
                c_sc = _ldexp_array(col_j, -exp_j)
                m_sc = float(np.median(c_sc))
                med_payload[j] = round(m_sc, 12) + 0.0
                rep_payload[:, j] = np.round(c_sc - m_sc, 12) + 0.0
        h_rep = hashlib.sha256()
        h_rep.update(json.dumps(col_exps, separators=(",", ":"), allow_nan=False).encode("ascii"))
        h_rep.update(med_payload.tobytes())
        h_rep.update(rep_payload.tobytes())
        return h_rep.hexdigest()

    def run_stage1_prefix_jepa(
        self,
        *,
        origin_id: str,
        origin_cutoff_ts_ns: int,
        scaler_fit_end_ts_ns: int,
        selection_ts_ns: int,
        target_end_ts_ns: Sequence[int] | np.ndarray,
        label_avail_ts_ns: Sequence[int] | np.ndarray,
        prefix_feature_matrix: np.ndarray,
        fm8_partition_ids: Sequence[int] | np.ndarray | None = None,
    ) -> Stage1OriginReceipt:
        """Stage 1: Strictly prefix-causal MarketPhysicsJEPA per chronological origin.

        Rejects fail-closed:
          - any timestamp `>= SEAL_CUTOFF_TS_NS` while Mode B is sealed,
          - any scaler fitted past `origin_cutoff_ts_ns` (blocks 2017 legacy QuantMind scaler
            reuse on 2010 folds!),
          - any validation/checkpoint selection timestamp past `origin_cutoff_ts_ns` (blocks
            backward `D_val` EMA/soup selection leakage!),
          - any JEPA target window ending or maturing at/after `origin_cutoff_ts_ns`.
        """
        self._assert_curriculum_mutable("Stage 1")
        oid = _require_nonempty_stripped_str(origin_id, "origin_id")
        if oid in self._stage1_receipts:
            raise CurriculumBoundaryError(
                f"STAGE1_ORIGIN_ALREADY_REGISTERED: origin_id={oid!r} is immutable once sealed"
            )
        eff_mode = self._effective_stage_data_mode()
        cut = _validate_signed_ts_ns(origin_cutoff_ts_ns, "origin_cutoff_ts_ns", data_mode=eff_mode)
        sc_end = _validate_signed_ts_ns(
            scaler_fit_end_ts_ns, "scaler_fit_end_ts_ns", data_mode=eff_mode
        )
        sel_ts = _validate_signed_ts_ns(selection_ts_ns, "selection_ts_ns", data_mode=eff_mode)
        if sc_end > cut:
            raise CurriculumBoundaryError(
                f"STAGE1_SCALER_LEAK: scaler_fit_end_ts_ns ({sc_end}) > origin_cutoff_ts_ns "
                f"({cut}) — refusing post-origin scaler reuse (e.g. 2017 QuantMind scaler on "
                "earlier fold!)"
            )
        if sel_ts > cut:
            raise CurriculumBoundaryError(
                f"STAGE1_HINDSIGHT_SELECTION_LEAK: selection_ts_ns ({sel_ts}) > "
                f"origin_cutoff_ts_ns ({cut}) — stopping/EMA/soup MUST use prefix strictly <= cut"
            )

        te = _as_strict_signed_int64_1d(target_end_ts_ns, "target_end_ts_ns")
        la = _as_strict_signed_int64_1d(label_avail_ts_ns, "label_avail_ts_ns")
        if te.size == 0 or te.size != la.size:
            raise CurriculumBoundaryError("Stage 1 requires aligned non-empty target/avail clocks")
        for idx_i in range(int(te.size)):
            _validate_signed_ts_ns(int(te[idx_i]), "target_end_ts_ns", data_mode=eff_mode)
            _validate_signed_ts_ns(int(la[idx_i]), "label_avail_ts_ns", data_mode=eff_mode)
        max_te = int(np.max(te))
        max_la = int(np.max(la))
        if max_te >= cut or max_la >= cut:
            raise CurriculumBoundaryError(
                f"STAGE1_PREFIX_TARGET_LEAK: max_target_end={max_te}, max_label_avail={max_la} "
                f"must be strictly < origin_cutoff_ts_ns={cut}"
            )

        # Deterministic prefix-only representation digest (depends ONLY on rows strictly < cut!)
        x_pref = _as_strict_float64_nd(prefix_feature_matrix, "prefix_feature_matrix", ndim=2)
        if x_pref.shape[0] != te.size or x_pref.shape[1] < 1:
            raise ValueError(f"prefix_feature_matrix shape {x_pref.shape} != ({te.size}, F>=1)")
        if not np.all(np.isfinite(x_pref)):
            raise ValueError("prefix_feature_matrix contains non-finite values")

        fm8_hashes: dict[int, str] = {}
        if fm8_partition_ids is not None:
            fm8_a = _as_strict_signed_int64_1d(fm8_partition_ids, "fm8_partition_ids")
            if fm8_a.size != te.size:
                raise ValueError(f"fm8_partition_ids length {fm8_a.size} != n_rows {te.size}")
            unique_codes = sorted(int(c) for c in np.unique(fm8_a).tolist())
            for code in unique_codes:
                if code not in LEGAL_FM8_PARTITION_IDS:
                    raise ValueError(f"Illegal FM-8 partition code {code} in Stage 1")
                fm8_hashes[code] = self._hash_prefix_matrix_fp64(x_pref[fm8_a == code])
            rep_sha = self._sha256_payload({str(k): v for k, v in fm8_hashes.items()})
        else:
            rep_sha = self._hash_prefix_matrix_fp64(x_pref)

        rec = Stage1OriginReceipt(
            origin_id=oid,
            origin_cutoff_ts_ns=cut,
            scaler_fit_end_ts_ns=sc_end,
            selection_ts_ns=sel_ts,
            max_target_end_ts_ns=max_te,
            max_label_avail_ts_ns=max_la,
            representation_sha256=rep_sha,
            data_mode=self.data_mode.name,
            prefix_causal_verified=True,
            fm8_representation_sha256=MappingProxyType(fm8_hashes),
        )
        self._stage1_receipts[rec.origin_id] = rec
        return rec

    def run_stage2_teacher_and_distributional_f1_f5(
        self,
        *,
        stage1_origin_ids: Sequence[str],
        families: Sequence[str],
        fm8_codes: Sequence[int],
        forecasts_by_shard: Mapping[tuple[str, int], np.ndarray],
        oof_valid_mask_by_fm8: Mapping[int, np.ndarray],
        origin_ts_ns: int,
        maturity_ts_ns: int,
        n_horizons: int = 12,
        n_quantiles: int = 19,
        has_ruin_atom: bool = True,
        era_absent_code: int = ERA_ABSENT,
        horizon_valid_mask_by_fm8: Mapping[int, np.ndarray] | None = None,
        row_decision_ts_ns_by_fm8: Mapping[int, Sequence[int] | np.ndarray] | None = None,
        row_stage1_origin_idx_by_fm8: Mapping[int, Sequence[int] | np.ndarray] | None = None,
    ) -> Stage2DistributionalReceipt:
        """Stage 2: 2A Purged OOF GBDT per FM-8 -> 2B 12H/19Q + ruin `F1`-`F5` immutable shards."""
        self._assert_curriculum_mutable("Stage 2")
        if isinstance(stage1_origin_ids, (str, bytes)) or not stage1_origin_ids:
            raise CurriculumBoundaryError(
                "Stage 2 requires completed Stage-1 prefix-causal origin receipts"
            )
        s1_ids = tuple(
            _require_nonempty_stripped_str(oid, "stage1_origin_ids") for oid in stage1_origin_ids
        )
        if len(set(s1_ids)) != len(s1_ids):
            raise CurriculumBoundaryError("Duplicate stage1_origin_ids rejected")
        if any(oid not in self._stage1_receipts for oid in s1_ids):
            raise CurriculumBoundaryError(
                "Stage 2 requires completed Stage-1 prefix-causal origin receipts"
            )
        eff_mode = self._effective_stage_data_mode()
        orig_ts = _validate_signed_ts_ns(origin_ts_ns, "origin_ts_ns", data_mode=eff_mode)
        mat_ts = _validate_signed_ts_ns(maturity_ts_ns, "maturity_ts_ns", data_mode=eff_mode)
        if mat_ts <= orig_ts:
            raise CurriculumBoundaryError(
                f"Stage 2 maturity_ts_ns ({mat_ts}) must be strictly > origin_ts_ns ({orig_ts})"
            )
        # CRITICAL: prevent backward Stage-1 -> Stage-2 JEPA leakage (e.g. 2018 JEPA -> 2010 fold!)
        for oid in s1_ids:
            s1_cut = self._stage1_receipts[oid].origin_cutoff_ts_ns
            if s1_cut > orig_ts:
                raise CurriculumBoundaryError(
                    f"STAGE2_BACKWARD_JEPA_LEAK: Stage-1 origin {oid!r} cutoff ({s1_cut}) > "
                    f"Stage-2 origin_ts_ns ({orig_ts}) — blocks future JEPA leaking into past fold!"
                )
        n_hor_i = _require_strict_int(n_horizons, "n_horizons")
        n_q_i = _require_strict_int(n_quantiles, "n_quantiles")
        has_ruin_b = _require_strict_bool(has_ruin_atom, "has_ruin_atom")
        era_i = _require_strict_int(era_absent_code, "era_absent_code")
        if n_hor_i != 12:
            raise CurriculumBoundaryError(
                f"Stage 2B requires exact n_horizons=12 (canonical superset), got {n_hor_i}"
            )
        if n_q_i != 19:
            raise CurriculumBoundaryError(
                f"Stage 2B requires exact n_quantiles=19 (CANONICAL_19Q_TAUS), got {n_q_i}"
            )
        if not has_ruin_b:
            raise CurriculumBoundaryError("Stage 2B MUST preserve explicit ruin probability atom")
        if era_i != ERA_ABSENT:
            raise CurriculumBoundaryError(
                f"Stage 2B MUST enforce ERA_ABSENT={ERA_ABSENT}, got {era_i}"
            )

        fam_checked = tuple(_assert_canonical_family(f) for f in families)
        if not fam_checked:
            raise CurriculumBoundaryError("Stage 2 requires at least one canonical family F1-F5")
        if len(set(fam_checked)) != len(fam_checked):
            raise CurriculumBoundaryError(f"Duplicate families in Stage 2 rejected: {fam_checked}")
        fm8_raw = [_require_strict_int(c, "fm8_codes", min_value=0) for c in fm8_codes]
        if not fm8_raw or len(set(fm8_raw)) != len(fm8_raw):
            raise CurriculumBoundaryError("Stage 2 requires non-empty unique fm8_codes")
        fm8_checked = tuple(sorted(fm8_raw))
        if (row_decision_ts_ns_by_fm8 is None) != (row_stage1_origin_idx_by_fm8 is None):
            raise CurriculumBoundaryError(
                "row_decision_ts_ns_by_fm8 and row_stage1_origin_idx_by_fm8 must be BOTH provided "
                "or BOTH omitted"
            )
        s1_cutoffs_arr = [self._stage1_receipts[oid].origin_cutoff_ts_ns for oid in s1_ids]
        for c in fm8_checked:
            if c not in LEGAL_FM8_PARTITION_IDS:
                raise CurriculumBoundaryError(f"Illegal FM-8 partition code {c}")
            if c not in oof_valid_mask_by_fm8:
                raise CurriculumBoundaryError(f"Missing oof_valid_mask for FM-8 code {c}")
            if horizon_valid_mask_by_fm8 is not None and c not in horizon_valid_mask_by_fm8:
                raise CurriculumBoundaryError(f"Missing horizon_valid_mask for FM-8 code {c}")
            if row_decision_ts_ns_by_fm8 is not None and (
                c not in row_decision_ts_ns_by_fm8
                or row_stage1_origin_idx_by_fm8 is None
                or c not in row_stage1_origin_idx_by_fm8
            ):
                raise CurriculumBoundaryError(
                    f"Missing per-row Stage-1 origin / decision clocks for FM-8 code {c}"
                )

        # Validate per-row walk-forward OOF JEPA causality once per FM-8 (blocks 2022 JEPA -> 2005!)
        if row_decision_ts_ns_by_fm8 is not None and row_stage1_origin_idx_by_fm8 is not None:
            for c in fm8_checked:
                dec_ts = _as_strict_signed_int64_1d(
                    row_decision_ts_ns_by_fm8[c], f"row_decision_ts_ns_by_fm8[{c}]"
                )
                o_idx = _as_strict_signed_int64_1d(
                    row_stage1_origin_idx_by_fm8[c], f"row_stage1_origin_idx_by_fm8[{c}]"
                )
                oof_c = validate_bool_mask(
                    oof_valid_mask_by_fm8[c], dec_ts.size, name=f"oof_valid_mask_by_fm8[{c}]"
                )
                if o_idx.size != dec_ts.size:
                    raise CurriculumBoundaryError(
                        f"FM-8 {c}: row_stage1_origin_idx length {o_idx.size} != {dec_ts.size}"
                    )
                # Enforce Mode-A / sealed Mode-B clock ceiling on EVERY row (even non-OOF rows!)
                for all_i in range(int(dec_ts.size)):
                    _validate_signed_ts_ns(
                        int(dec_ts[all_i]),
                        f"row_decision_ts_ns_by_fm8[{c}][{all_i}]",
                        data_mode=eff_mode,
                    )
                for row_i in np.nonzero(oof_c)[0].tolist():
                    d_i = int(dec_ts[row_i])
                    if d_i > orig_ts:
                        raise CurriculumBoundaryError(
                            f"STAGE2_ROW_EXCEEDS_SHARD_ORIGIN: fm8={c} row={row_i} "
                            f"decision_ts={d_i} > shard origin_ts_ns={orig_ts}"
                        )
                    idx_j = int(o_idx[row_i])
                    if idx_j < 0 or idx_j >= len(s1_cutoffs_arr):
                        raise CurriculumBoundaryError(
                            f"FM-8 {c} row {row_i}: invalid stage1_origin_idx={idx_j}"
                        )
                    if s1_cutoffs_arr[idx_j] > d_i:
                        raise CurriculumBoundaryError(
                            f"STAGE2_ROW_BACKWARD_JEPA_LEAK: fm8={c} row={row_i} uses Stage-1 "
                            f"origin {s1_ids[idx_j]!r} (cutoff={s1_cutoffs_arr[idx_j]}) > "
                            f"row_decision_ts_ns={d_i}!"
                        )

        shards: list[ImmutableForecastShard] = []
        for fid in fam_checked:
            for c in fm8_checked:
                key = (fid, c)
                if key not in forecasts_by_shard:
                    raise CurriculumBoundaryError(f"Missing Stage-2 forecast shard for {key}")
                fc = _as_strict_float64_nd(
                    forecasts_by_shard[key], f"forecasts_by_shard[{key}]", ndim=3
                )
                # Expected shape: (N_rows, 12, 19 + 1) -> 19 quantiles + 1 ruin atom
                if fc.shape[1] != 12 or fc.shape[2] != 20:
                    raise CurriculumBoundaryError(
                        f"Shard {key} must have shape (N, 12, 20) [12H x (19Q + ruin)], "
                        f"got {fc.shape}"
                    )
                oof_m = validate_bool_mask(
                    oof_valid_mask_by_fm8[c], fc.shape[0], name=f"oof_valid_mask_by_fm8[{c}]"
                )
                if not np.any(oof_m):
                    raise CurriculumBoundaryError(f"Shard {key} has zero valid OOF rows")
                active_fc = fc[oof_m]
                if not np.all(np.isfinite(active_fc)):
                    raise ValueError(f"Non-finite forecasts in valid OOF rows of shard {key}")

                h_mask_sha = ""
                if horizon_valid_mask_by_fm8 is not None:
                    raw_hm = np.asarray(horizon_valid_mask_by_fm8[c])
                    if raw_hm.dtype != np.bool_ or raw_hm.shape != (fc.shape[0], 12):
                        raise ValueError(
                            f"horizon_valid_mask_by_fm8[{c}] must be bool shape "
                            f"({fc.shape[0]}, 12), got {raw_hm.dtype} {raw_hm.shape}"
                        )
                    h_act = raw_hm[oof_m]  # (N_oof, 12)
                    if not np.any(h_act):
                        raise CurriculumBoundaryError(
                            f"Shard {key} has zero valid (row, horizon) cells"
                        )
                    # Structurally absent eras (e.g. pre-1992 US 1m..4h) MUST carry ERA_ABSENT=-1!
                    if np.any(~h_act):
                        abs_cells = active_fc[~h_act]  # (M_abs, 20)
                        if not np.all(abs_cells == float(era_i)):
                            raise ValueError(
                                f"STAGE2_FABRICATED_ERA_ABSENT_FORECAST: shard {key} has non-"
                                f"{era_i} entries inside horizon_valid_mask == False cells!"
                            )
                    # Valid (row, horizon) cells MUST have p_ruin in [0, 1] and monotone 19Q!
                    val_cells = active_fc[h_act]  # (M_val, 20)
                    p_ruin_v = val_cells[:, 19]
                    if np.any(p_ruin_v < 0.0) or np.any(p_ruin_v > 1.0):
                        raise ValueError(f"Ruin atom outside [0, 1] in shard {key}")
                    q_19_v = val_cells[:, :19]
                    if np.any(q_19_v[:, 1:] < q_19_v[:, :-1]):
                        raise ValueError(f"Quantile crossing detected in shard {key}")
                    h_mask_sha = hashlib.sha256(np.ascontiguousarray(raw_hm).tobytes()).hexdigest()
                else:
                    # Verify ruin probability lies in [0, 1] and quantiles are monotone
                    p_ruin = active_fc[:, :, 19]
                    if np.any(p_ruin < 0.0) or np.any(p_ruin > 1.0):
                        raise ValueError(f"Ruin atom outside [0, 1] in shard {key}")
                    q_19 = active_fc[:, :, :19]
                    if np.any(q_19[:, :, 1:] < q_19[:, :, :-1]):
                        raise ValueError(f"Quantile crossing detected in shard {key}")

                fc_sha = hashlib.sha256(fc.tobytes()).hexdigest()
                oof_sha = hashlib.sha256(np.ascontiguousarray(oof_m).tobytes()).hexdigest()
                mod_hash = self._sha256_payload(
                    {
                        "stage": "2B",
                        "family_id": fid,
                        "fm8_code": c,
                        "origin_ts_ns": orig_ts,
                        "maturity_ts_ns": mat_ts,
                        "stage1_origins": list(s1_ids),
                        "forecast_sha256": fc_sha,
                        "horizon_valid_mask_sha256": h_mask_sha,
                    }
                )
                shards.append(
                    ImmutableForecastShard(
                        shard_id=f"s2_{fid}_fm8_{c}_{orig_ts}",
                        family_id=fid,
                        fm8_code=c,
                        origin_ts_ns=orig_ts,
                        maturity_ts_ns=mat_ts,
                        model_hash=mod_hash,
                        forecast_sha256=fc_sha,
                        oof_valid_mask_sha256=oof_sha,
                        n_horizons=12,
                        n_quantiles=19,
                        has_ruin_atom=True,
                        era_absent_code=ERA_ABSENT,
                    )
                )

        prod_hash = self._sha256_payload(
            {
                "stage1": [self._stage1_receipts[oid].representation_sha256 for oid in s1_ids],
                "shards": [s.model_hash for s in shards],
            }
        )
        self._stage2_receipt = Stage2DistributionalReceipt(
            stage1_origin_ids=s1_ids,
            families_trained=fam_checked,
            fm8_partitions=fm8_checked,
            shards=tuple(shards),
            producer_model_hash=prod_hash,
            producer_frozen=True,
        )
        self._stage3_receipt = None
        self._stage4_receipt = None
        self._stage5_receipt = None
        return self._stage2_receipt

    def run_stage3_frozen_belief_dfl(
        self,
        *,
        producer_model_hash: str,
        dec1_start_session: int,
        dec1_last_exit_session: int,
        dec2_start_session: int,
        dec2_last_exit_session: int,
        dec1_fitted_dfl_weights: Mapping[str, float],
        dec2_emitted_dfl_weights: Mapping[str, float],
        dec2_forward_actions: np.ndarray,
    ) -> Stage3DecisionReceipt:
        """Stage 3: Freeze Stage-2 producer -> fit DFL on `D_tr_dec1` -> emit `D_tr_dec2`."""
        self._assert_curriculum_mutable("Stage 3")
        if self._stage2_receipt is None or not self._stage2_receipt.producer_frozen:
            raise CurriculumBoundaryError(
                "Stage 3 requires frozen Stage-2 forecast producer before fitting DFL"
            )
        if producer_model_hash != self._stage2_receipt.producer_model_hash:
            raise CurriculumBoundaryError(
                "STAGE3_PRODUCER_DRIFT: Stage-2 forecast producer hash changed after freeze "
                "(OOF belief distribution mismatch!)"
            )
        d1_s = _require_strict_int(dec1_start_session, "dec1_start_session")
        d1_e = _require_strict_int(dec1_last_exit_session, "dec1_last_exit_session")
        d2_s = _require_strict_int(dec2_start_session, "dec2_start_session")
        d2_e = _require_strict_int(dec2_last_exit_session, "dec2_last_exit_session")
        if d1_e < d1_s or d2_e < d2_s:
            raise CurriculumBoundaryError("Invalid chronological bounds in D_tr_dec1 / D_tr_dec2")
        inter_gap = d2_s - d1_e - 1
        if inter_gap < self.MIN_EMBARGO_SESSIONS:
            raise CurriculumBoundaryError(
                f"STAGE3_DEC1_DEC2_OVERLAP: D_tr_dec2 start ({d2_s}) must leave "
                f">= {self.MIN_EMBARGO_SESSIONS} complete sessions after D_tr_dec1 last exit "
                f"({d1_e}), got gap={inter_gap}"
            )
        if not dec1_fitted_dfl_weights or not dec2_emitted_dfl_weights:
            raise ValueError("dec1_fitted_dfl_weights and dec2_emitted_dfl_weights cannot be empty")
        fit_w = {
            _require_nonempty_stripped_str(k, "dec1_fitted_dfl_weights.key"): _assert_finite_float(
                v, f"dec1_fitted_dfl_weights[{k!r}]"
            )
            for k, v in dec1_fitted_dfl_weights.items()
        }
        emit_w = {
            _require_nonempty_stripped_str(k, "dec2_emitted_dfl_weights.key"): _assert_finite_float(
                v, f"dec2_emitted_dfl_weights[{k!r}]"
            )
            for k, v in dec2_emitted_dfl_weights.items()
        }
        # Verify Stage 3 decision layer is FROZEN between dec1 fit and dec2 forward emission!
        h_fit = self._sha256_payload(fit_w)
        h_emit = self._sha256_payload(emit_w)
        if h_fit != h_emit:
            raise CurriculumBoundaryError(
                "STAGE3_UNFROZEN_DEC2_EMISSION: DFL weights mutated between D_tr_dec1 fit and "
                "D_tr_dec2 forward tape emission!"
            )
        act = _as_strict_float64_nd(dec2_forward_actions, "dec2_forward_actions", ndim=None)
        if act.ndim < 1:
            raise ValueError("dec2_forward_actions must have ndim >= 1")
        if act.size == 0 or not np.all(np.isfinite(act)):
            raise ValueError("dec2_forward_actions must be non-empty finite FP64 array")
        act_sha = hashlib.sha256(act.tobytes()).hexdigest()

        self._stage3_receipt = Stage3DecisionReceipt(
            producer_model_hash=producer_model_hash,
            producer_frozen_verified=True,
            dec1_start_session=d1_s,
            dec1_last_exit_session=d1_e,
            dec2_start_session=d2_s,
            dec2_last_exit_session=d2_e,
            inter_window_full_sessions=inter_gap,
            stage3_model_hash=h_fit,
            stage3_frozen_before_dec2_emit=True,
            dec2_forward_actions_sha256=act_sha,
        )
        self._stage4_receipt = None
        self._stage5_receipt = None
        return self._stage3_receipt

    def run_stage4_scoped_f5_overlay(
        self,
        *,
        target_family_id: str,
        f5_forecast_trunk_frozen: bool,
        f1_to_f4_frozen: bool,
        data_policy: str,
        training_source: str,
        dec2_episode_start_ts_ns: int,
        league_opponent_cutoffs_ts_ns: Mapping[str, int],
        stage3_dfl_sharpe_1x: float,
        stage3_dfl_sharpe_2x: float,
        standalone_gbdt_sharpe_1x: float,
        f5_overlay_sharpe_1x: float,
        f5_overlay_sharpe_2x: float,
        f5_overlay_model_hash: str,
    ) -> Stage4OverlayReceipt:
        """Stage 4: Optional scoped F5 execution-overlay RL ONLY on `D_tr_dec2`."""
        self._assert_curriculum_mutable("Stage 4")
        if (
            self._stage2_receipt is None
            or self._stage3_receipt is None
            or (not self._stage3_receipt.stage3_frozen_before_dec2_emit)
        ):
            raise CurriculumBoundaryError(
                "Stage 4 requires frozen Stage-3 DFL emitting a forward tape on D_tr_dec2"
            )
        fid = _assert_canonical_family(target_family_id)
        if fid != "F5":
            raise CurriculumBoundaryError(
                f"STAGE4_FAMILY_SCOPE_VIOLATION: Stage 4 execution overlay is scoped EXCLUSIVELY "
                f"to F5 (F1-F4 remain frozen!), got {fid!r}"
            )
        if "F5" not in self._stage2_receipt.families_trained:
            fams_t = self._stage2_receipt.families_trained
            raise CurriculumBoundaryError(
                f"STAGE4_UNTRAINED_F5_TRUNK: Stage 2 trained {fams_t} "
                "without F5; cannot attach Stage-4 F5 execution overlay to an untrained F5 trunk!"
            )
        f14_frozen = _require_strict_bool(f1_to_f4_frozen, "f1_to_f4_frozen")
        f5_frozen = _require_strict_bool(f5_forecast_trunk_frozen, "f5_forecast_trunk_frozen")
        if not f14_frozen or not f5_frozen:
            raise CurriculumBoundaryError(
                "STAGE4_TRUNK_UNFROZEN: F1-F4 AND F5 forecast trunk MUST stay frozen in Stage 4"
            )
        if data_policy != REAL_EDITION_ONLY:
            raise CurriculumBoundaryError(
                f"CAMPAIGN_DATA_POLICY_VIOLATION: Stage 4 requires "
                f"data_policy={REAL_EDITION_ONLY!r}, got {data_policy!r}"
            )
        # Strict allowlist against `campaign_data_policy.REAL_SOURCES` + forbidden regex!
        if (
            type(training_source) is not str
            or training_source not in REAL_SOURCES
            or CAMPAIGN_FORBIDDEN_RE.search(training_source)
        ):
            raise CurriculumBoundaryError(
                f"STAGE4_SYNTHETIC_REWARD_FORBIDDEN: training_source={training_source!r} is NOT "
                f"in campaign_data_policy.REAL_SOURCES ({sorted(REAL_SOURCES)}); "
                "5-pop C++20 league is STRICTLY stress_eval_only!"
            )
        ov_hash = _require_nonempty_stripped_str(f5_overlay_model_hash, "f5_overlay_model_hash")
        eff_mode = self._effective_stage_data_mode()
        ep_start = _validate_signed_ts_ns(
            dec2_episode_start_ts_ns, "dec2_episode_start_ts_ns", data_mode=eff_mode
        )
        # Stage-4 D_tr_dec2 episodes MUST NOT run backwards prior to Stage-2 producer maturity!
        max_s2_mat = max(sh.maturity_ts_ns for sh in self._stage2_receipt.shards)
        if ep_start < max_s2_mat:
            raise CurriculumBoundaryError(
                f"STAGE4_BACKWARD_EPISODE_LEAK: dec2_episode_start_ts_ns ({ep_start}) < "
                f"Stage-2 producer max maturity ({max_s2_mat})"
            )
        # Every frozen league stress-eval opponent MUST carry market-time cutoff <= episode_start!
        for opp_id, opp_cut in league_opponent_cutoffs_ts_ns.items():
            _require_nonempty_stripped_str(opp_id, "league_opponent_id")
            oc = _validate_signed_ts_ns(
                opp_cut, f"league_opponent[{opp_id}].cutoff_ts_ns", data_mode=eff_mode
            )
            if oc > ep_start:
                raise CurriculumBoundaryError(
                    f"STAGE4_LEAGUE_OPPONENT_LEAK: frozen opponent {opp_id!r} trained through "
                    f"{oc} > stress episode start {ep_start} (blocks 2018 opponent in 2010!)"
                )

        # Verify dated CN stamp duty cut (`2023-08-27` = 10 bps vs `2023-08-28` = 5 bps)
        c_pre = compute_dated_venue_cost_bps("CN", dt.date(2023, 8, 27), is_sell=True)
        c_post = compute_dated_venue_cost_bps("CN", dt.date(2023, 8, 28), is_sell=True)
        cn_cut_ok = (abs(c_pre.stamp_duty_bps - 10.0) <= 1e-12) and (
            abs(c_post.stamp_duty_bps - 5.0) <= 1e-12
        )
        if not cn_cut_ok:
            raise RuntimeError("Dated CN stamp duty law verification failed")

        s3_1x = _assert_finite_float(stage3_dfl_sharpe_1x, "stage3_dfl_sharpe_1x")
        s3_2x = _assert_finite_float(stage3_dfl_sharpe_2x, "stage3_dfl_sharpe_2x")
        gb_1x = _assert_finite_float(standalone_gbdt_sharpe_1x, "standalone_gbdt_sharpe_1x")
        f5_1x = _assert_finite_float(f5_overlay_sharpe_1x, "f5_overlay_sharpe_1x")
        f5_2x = _assert_finite_float(f5_overlay_sharpe_2x, "f5_overlay_sharpe_2x")

        d1_s3 = f5_1x - s3_1x
        d2_s3 = f5_2x - s3_2x
        d1_gb = f5_1x - gb_1x
        if not (math.isfinite(d1_s3) and math.isfinite(d2_s3) and math.isfinite(d1_gb)):
            raise ValueError(
                "OVERFLOW_STAGE4_SHARPE_DELTA: non-finite Sharpe difference in Stage 4 promotion"
            )
        # Promote F5 overlay ONLY if it has strictly positive Sharpe at BOTH 1x and 2x dated costs,
        # strictly beats Stage-3 DFL at BOTH 1x and 2x, AND beats standalone Purged GBDT at 1x!
        promoted = (
            (f5_1x > 0.0) and (f5_2x > 0.0) and (d1_s3 > 0.0) and (d2_s3 > 0.0) and (d1_gb > 0.0)
        )
        deployed_stage: Literal["STAGE_4_F5_OVERLAY", "STAGE_3_FROZEN_DFL"] = (
            "STAGE_4_F5_OVERLAY" if promoted else "STAGE_3_FROZEN_DFL"
        )
        deployed_hash = ov_hash if promoted else self._stage3_receipt.stage3_model_hash
        self._stage4_receipt = Stage4OverlayReceipt(
            target_family_id=fid,
            frozen_families=("F1", "F2", "F3", "F4"),
            f5_forecast_trunk_frozen=True,
            data_policy=data_policy,
            training_source=training_source,
            league_role="STRESS_EVAL_ONLY",
            league_opponents_cutoff_verified=len(league_opponent_cutoffs_ts_ns) > 0,
            dated_cost_cn_cut_verified=cn_cut_ok,
            delta_sharpe_1x_vs_stage3_dfl=round(d1_s3, 6),
            delta_sharpe_2x_vs_stage3_dfl=round(d2_s3, 6),
            delta_sharpe_1x_vs_gbdt=round(d1_gb, 6),
            f5_overlay_promoted=promoted,
            deployed_stage=deployed_stage,
            deployed_model_hash=deployed_hash,
        )
        self._stage5_receipt = None
        return self._stage4_receipt

    def run_stage5_disjoint_calibration_and_gate(
        self,
        *,
        winner_family_id: str,
        winner_model_hash: str,
        prior_phase_last_exit_session: int,
        cal_start_session: int,
        cal_last_exit_session: int,
        ev_start_session: int,
        calibration_requests: Sequence[Mapping[str, Any]],
        open_d_ev: bool = True,
        unseal_mode_b: bool = False,
        cal_session_bounds_by_market: Mapping[str, tuple[int, int]] | None = None,
        max_decision_horizon_sessions: int = 1,
    ) -> Stage5GateReceipt:
        """Stage 5: Lock winner -> Disjoint `D_cal` (`>= 5` sess) -> 1-Shot `D_ev` -> Mode B."""
        if self._stage2_receipt is None or self._stage3_receipt is None:
            raise CurriculumBoundaryError(
                "Stage 5 requires completed Stage 2 and Stage 3 (and optional Stage 4)"
            )
        win_fid = _assert_canonical_family(winner_family_id)
        if win_fid not in self._stage2_receipt.families_trained:
            raise CurriculumBoundaryError(
                f"STAGE5_UNTRAINED_WINNER_FAMILY: {win_fid!r} was not trained in Stage 2 "
                f"({self._stage2_receipt.families_trained})"
            )
        win_hash = _require_nonempty_stripped_str(winner_model_hash, "winner_model_hash")
        expected_hash = (
            self._stage4_receipt.deployed_model_hash
            if self._stage4_receipt is not None
            else self._stage3_receipt.stage3_model_hash
        )
        if win_hash != expected_hash:
            raise CurriculumBoundaryError(
                f"STAGE5_WINNER_HASH_MISMATCH: winner_model_hash={win_hash!r} does not match "
                f"deployed Stage 3/4 hash={expected_hash!r}"
            )
        if (
            self._stage4_receipt is not None
            and self._stage4_receipt.f5_overlay_promoted
            and win_fid != self._stage4_receipt.target_family_id
        ):
            raise CurriculumBoundaryError(
                f"STAGE5_CROSS_FAMILY_HASH_MISMATCH: Stage-4 promoted "
                f"{self._stage4_receipt.target_family_id!r} overlay hash {expected_hash!r}, "
                f"cannot certify under winner_family_id={win_fid!r}!"
            )
        if self._locked_winner_identity is not None and (
            (win_fid, win_hash) != self._locked_winner_identity
        ):
            raise CurriculumBoundaryError(
                f"STAGE5_POST_LOCK_WINNER_MISMATCH: locked 1-shot winner is "
                f"{self._locked_winner_identity}, got {(win_fid, win_hash)}"
            )
        open_ev_b = _require_strict_bool(open_d_ev, "open_d_ev")
        unseal_b = _require_strict_bool(unseal_mode_b, "unseal_mode_b")
        if unseal_b and self.data_mode == DataMode.MODE_A_PRE2024:
            raise SealViolationError(
                "MODE_A_PRE2024_CANNOT_UNSEAL_MODE_B: Mode B remains 100% SEALED during "
                "MODE_A_PRE2024 research!"
            )

        prior_exit_i = _require_strict_int(
            prior_phase_last_exit_session, "prior_phase_last_exit_session"
        )
        cal_s = _require_strict_int(cal_start_session, "cal_start_session")
        cal_e = _require_strict_int(cal_last_exit_session, "cal_last_exit_session")
        ev_s = _require_strict_int(ev_start_session, "ev_start_session")
        max_h_sess = _require_strict_int(
            max_decision_horizon_sessions, "max_decision_horizon_sessions", min_value=1
        )
        if cal_e < cal_s:
            raise CurriculumBoundaryError(
                f"STAGE5_INVALID_CAL_WINDOW: cal_last_exit_session ({cal_e}) < "
                f"cal_start_session ({cal_s})"
            )
        max_cal_span = cal_e - cal_s + 1
        req_embargo = max(self.MIN_EMBARGO_SESSIONS, max_h_sess)

        # Enforce that prior_phase_last_exit_session cannot backdate below Stage 3 D_tr_dec2 exit!
        eff_prior_exit = max(prior_exit_i, self._stage3_receipt.dec2_last_exit_session)
        cal_gap = cal_s - eff_prior_exit - 1
        if cal_gap < req_embargo:
            raise CurriculumBoundaryError(
                f"STAGE5_CAL_COLLISION: D_cal start ({cal_s}) leaves only {cal_gap} "
                f"complete sessions after prior last exit ({eff_prior_exit}); "
                f"minimum required is {req_embargo} (fixes legacy cal collision!)"
            )
        ev_gap = ev_s - cal_e - 1
        if ev_gap < req_embargo:
            raise CurriculumBoundaryError(
                f"STAGE5_EV_GAP_VIOLATION: D_ev start ({ev_s}) leaves only {ev_gap} "
                f"complete sessions after D_cal last exit ({cal_e}); "
                f"minimum required is {req_embargo}"
            )
        if len(calibration_requests) == 0:
            raise CurriculumBoundaryError(
                "STAGE5_EMPTY_CALIBRATION_REQUESTS: Stage 5 requires >= 1 calibration cell"
            )

        # Per-market calendar span enforcement (blocks US/CN forging 365 Crypto sessions!)
        mkt_spans: dict[str, int] | None = None
        mkt_bounds_canon: dict[str, tuple[int, int]] | None = None
        if cal_session_bounds_by_market is not None:
            mkt_spans = {}
            mkt_bounds_canon = {}
            for raw_mk, bpair in cal_session_bounds_by_market.items():
                mk_short = _market_code_short(_coerce_market_id(raw_mk))
                if not isinstance(bpair, (tuple, list)) or len(bpair) != 2:
                    raise ValueError(f"cal_session_bounds_by_market[{raw_mk!r}] must be (lo, hi)")
                m_lo = _require_strict_int(bpair[0], f"cal_bounds[{mk_short}][0]")
                m_hi = _require_strict_int(bpair[1], f"cal_bounds[{mk_short}][1]")
                if m_hi < m_lo:
                    raise CurriculumBoundaryError(
                        f"STAGE5_INVALID_CAL_WINDOW: {mk_short} bounds {(m_lo, m_hi)} inverted"
                    )
                if mk_short in mkt_spans:
                    raise ValueError(
                        f"Duplicate market {mk_short!r} in cal_session_bounds_by_market"
                    )
                mkt_spans[mk_short] = m_hi - m_lo + 1
                mkt_bounds_canon[mk_short] = (m_lo, m_hi)

        req_markets = {
            _market_code_short(_coerce_market_id(r["market"])) for r in calibration_requests
        }
        if mkt_spans is None and len(req_markets) > 1:
            raise CurriculumBoundaryError(
                f"STAGE5_MULTI_MARKET_REQUIRES_PER_MARKET_BOUNDS: calibration_requests spans "
                f"multiple markets {sorted(req_markets)} with different annual session calendars "
                "(US 252 / CN 243 / CRYPTO 365); supply explicit cal_session_bounds_by_market!"
            )

        trained_fm8 = set(self._stage2_receipt.fm8_partitions)
        seen_cal_cells: set[tuple[str, int, str]] = set()
        cells: list[Stage5CalibrationCellReceipt] = []
        for idx_r, req in enumerate(calibration_requests):
            req_mkt_short = _market_code_short(_coerce_market_id(req["market"]))
            req_fm8 = _require_strict_int(
                req["fm8_code"], f"calibration_requests[{idx_r}].fm8_code", min_value=0
            )
            if req_fm8 not in trained_fm8:
                raise CurriculumBoundaryError(
                    f"STAGE5_UNTRAINED_FM8_PARTITION: fm8_code={req_fm8} was not trained in "
                    f"Stage 2 ({sorted(trained_fm8)})!"
                )
            req_n_cal = _require_strict_int(
                req["n_cal_sessions"], f"calibration_requests[{idx_r}].n_cal_sessions", min_value=0
            )
            if mkt_spans is not None:
                if req_mkt_short not in mkt_spans:
                    raise CurriculumBoundaryError(
                        f"STAGE5_MISSING_MARKET_BOUNDS: market {req_mkt_short!r} missing from "
                        f"cal_session_bounds_by_market ({sorted(mkt_spans)})"
                    )
                allowed_span = mkt_spans[req_mkt_short]
            else:
                allowed_span = max_cal_span
            if req_n_cal > allowed_span:
                raise CurriculumBoundaryError(
                    f"STAGE5_FORGED_N_CAL_SESSIONS: req[{idx_r}] ({req_mkt_short}) claims "
                    f"n_cal_sessions={req_n_cal} > allowed D_cal span {allowed_span}!"
                )
            cell = compute_calendar_block_power(
                market=req["market"],
                fm8_code=req_fm8,
                horizon_code=req["horizon_code"],
                n_cal_sessions=req_n_cal,
                embargo_sessions=req.get("embargo_sessions", self.MIN_EMBARGO_SESSIONS),
                block_width=req.get("block_width", 1),
                alpha=req.get("alpha", 0.05),
                delta=req.get("delta", 0.05),
                n_thresholds_bonferroni=req.get("n_thresholds_bonferroni", 1),
                n_active_bets=req.get("n_active_bets", 0),
                empirical_risk=req.get("empirical_risk"),
                empirical_block_std=req.get("empirical_block_std"),
            )
            cell_key = (cell.market, cell.fm8_code, cell.horizon_code)
            if cell_key in seen_cal_cells:
                raise ValueError(
                    f"STAGE5_DUPLICATE_CALIBRATION_CELL: duplicate cell {cell_key} in "
                    "calibration_requests"
                )
            seen_cal_cells.add(cell_key)
            cells.append(cell)

        lock_digest = self._sha256_payload(
            {
                "winner_family_id": win_fid,
                "winner_model_hash": win_hash,
                "prior_phase_last_exit_session": prior_exit_i,
                "eff_prior_exit": eff_prior_exit,
                "cal_start": cal_s,
                "cal_last_exit": cal_e,
                "ev_start": ev_s,
                "cal_gap": cal_gap,
                "ev_gap": ev_gap,
                "max_decision_horizon_sessions": max_h_sess,
                "cal_session_bounds_by_market": (
                    sorted(mkt_bounds_canon.items()) if mkt_bounds_canon is not None else None
                ),
                "cells": [
                    {
                        "market": c.market,
                        "fm8_code": c.fm8_code,
                        "horizon_code": c.horizon_code,
                        "n_cal_sessions": c.n_cal_sessions,
                        "horizon_shift_sessions": c.horizon_shift_sessions,
                        "embargo_sessions": c.embargo_sessions,
                        "block_width": c.block_width,
                        "n_thresholds_bonferroni": c.n_thresholds_bonferroni,
                        "blocks_available": c.blocks_available,
                        "blocks_required": c.blocks_required,
                        "sessions_needed_min": c.sessions_needed_min,
                        "n_active_bets": c.n_active_bets,
                        "empirical_risk": c.empirical_risk,
                        "ucb_risk": c.ucb_risk,
                        "alpha": c.alpha,
                        "delta": c.delta,
                        "certified": c.certified,
                        "certification_status": c.certification_status,
                        "abstain_reason": c.abstain_reason,
                    }
                    for c in cells
                ],
            }
        )

        n_cert = sum(1 for c in cells if c.certified)
        n_abstain = len(cells) - n_cert

        # Validate ALL preconditions ATOMICALLY BEFORE mutating 1-shot D_ev or Mode B seal!
        if open_ev_b and (self._d_ev_opened_once or ev_s in self._opened_ev_starts):
            raise OneShotEvalAlreadyOpenedError(
                f"ONE_SHOT_D_EV_VIOLATION: D_ev already opened once (ev_start={ev_s}, "
                f"lock_digest={lock_digest[:16]}...) — multi-peek is strictly forbidden!"
            )
        if self._locked_stage5_digest is not None and lock_digest != self._locked_stage5_digest:
            raise CurriculumBoundaryError(
                f"STAGE5_POST_LOCK_DIGEST_MISMATCH: locked Stage-5 digest is "
                f"{self._locked_stage5_digest[:16]}..., got {lock_digest[:16]}... — "
                "swapping calibration cells or D_cal/D_ev windows after 1-shot D_ev open is "
                "strictly forbidden!"
            )
        if unseal_b:
            if not (open_ev_b or self._d_ev_opened_once):
                raise CurriculumBoundaryError(
                    "Cannot unseal Mode B before completing locked Stage-5 1-shot D_ev gate"
                )
            if n_cert == 0:
                raise CurriculumBoundaryError(
                    "STAGE5_ZERO_CERTIFIED_CELLS: cannot unseal Mode B with 0 certified cells"
                )

        # Atomic, irreversible state transitions ONLY after all validations pass!
        if open_ev_b:
            self._d_ev_opened_once = True
            self._opened_ev_starts.add(ev_s)
            if self._locked_winner_identity is None:
                self._locked_winner_identity = (win_fid, win_hash)
            if self._locked_stage5_digest is None:
                self._locked_stage5_digest = lock_digest
        if unseal_b:
            self._mode_b_sealed = False
            if self._locked_winner_identity is None:
                self._locked_winner_identity = (win_fid, win_hash)
            if self._locked_stage5_digest is None:
                self._locked_stage5_digest = lock_digest

        self._stage5_receipt = Stage5GateReceipt(
            winner_family_id=win_fid,
            winner_model_hash=win_hash,
            curriculum_lock_digest=lock_digest,
            cal_gap_sessions_after_prior_exit=cal_gap,
            ev_gap_sessions_after_cal_exit=ev_gap,
            calibration_cells=tuple(cells),
            n_certified_cells=n_cert,
            n_uncertified_abstain_cells=n_abstain,
            d_ev_opened_once=self._d_ev_opened_once,
            mode_b_sealed=self._mode_b_sealed,
        )
        return self._stage5_receipt


# ---------------------------------------------------------------------------
# SFT / RL Ablation & Interaction Harness
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AblationArmMetrics:
    """Evaluated 45-metric summary for one curriculum ablation arm."""

    arm_id: Literal[
        "ARM_0_PURGED_GBDT",
        "ARM_1_STAGE_1_2",
        "ARM_2_STAGE_1_2_3",
        "ARM_3_STAGE_1_2_3_4",
    ]
    metrics_45: dict[str, MetricEvaluationRecord]
    sharpe_1x: float | None
    sharpe_2x: float | None
    sharpe_3x: float | None
    rank_ic: float | None
    crps: float | None
    ece: float | None
    max_drawdown: float | None


@dataclass(frozen=True, slots=True)
class AblationHarnessReport:
    """Factorial comparison of Purged GBDT vs Stage 1+2 vs Stage 1+2+3 vs Stage 1+2+3+4."""

    market: str
    arms: dict[str, AblationArmMetrics]
    delta_stage12_vs_gbdt_sharpe_1x: float | None
    delta_stage3_dfl_vs_stage12_sharpe_1x: float | None
    delta_stage4_rl_vs_stage3_sharpe_1x: float | None
    interaction_stage3_stage4_sharpe_1x: float | None
    crps_drift_stage4_vs_stage12_pct: float | None
    winner_arm_id: str
    winner_rationale: str


def run_sft_rl_ablation_harness(
    *,
    arm_panels: Mapping[str, Mapping[str, Any]],
    market: MarketId | str,
    engine: V15Canonical45MetricsEngine | None = None,
    max_allowed_crps_drift_pct: float = 1.0,
) -> AblationHarnessReport:
    """Compare mandatory 4 arms (`Purged GBDT`, `St.1+2`, `St.1+2+3`, `St.1+2+3+4`) on 45 metrics.

    Every arm is scored identically through `V15Canonical45MetricsEngine` under dated exchange
    costs. Enforces Astra-Max P2 controls: standalone Purged GBDT & frozen-belief Stage-3 DFL
    must be present, and Stage-4 RL is only selected if it improves net Sharpe without violating
    the distributional `CRPS` calibration drift ceiling (`<= +1%`).
    """
    required_arms: tuple[
        Literal[
            "ARM_0_PURGED_GBDT",
            "ARM_1_STAGE_1_2",
            "ARM_2_STAGE_1_2_3",
            "ARM_3_STAGE_1_2_3_4",
        ],
        ...,
    ] = (
        "ARM_0_PURGED_GBDT",
        "ARM_1_STAGE_1_2",
        "ARM_2_STAGE_1_2_3",
        "ARM_3_STAGE_1_2_3_4",
    )
    missing = [a for a in required_arms if a not in arm_panels]
    if missing:
        raise ValueError(
            f"Ablation harness missing mandatory control arm(s) {missing} "
            "(Astra-Max P2 requires standalone Purged GBDT + Frozen-Belief DFL controls!)"
        )
    max_drift = _assert_finite_float(max_allowed_crps_drift_pct, "max_allowed_crps_drift_pct")
    if max_drift < 0.0:
        raise ValueError(f"max_allowed_crps_drift_pct must be >= 0, got {max_drift}")
    eng = engine if engine is not None else V15Canonical45MetricsEngine()
    mkt = _coerce_market_id(market)

    # Verify strict cross-arm panel alignment: all 4 arms MUST be scored on identical
    # `(y, bounds, aid, day, vol, adv, is_crypto, investable, target_valid, data_mode)`!
    ref_p = arm_panels[required_arms[0]]
    ref_y = _as_strict_float64_nd(ref_p["y"], f"{required_arms[0]}.y", ndim=1)
    n_ref = int(ref_y.shape[0])
    ref_aid = _as_strict_signed_int64_1d(ref_p["aid"], f"{required_arms[0]}.aid")
    ref_bounds = _validate_bounds_1d(ref_p["bounds"], n_ref)
    ref_day = (
        _as_strict_signed_int64_1d(ref_p["day"], f"{required_arms[0]}.day")
        if ref_p.get("day") is not None
        else None
    )
    ref_vol = (
        _as_strict_float64_nd(ref_p["vol"], f"{required_arms[0]}.vol", ndim=1)
        if ref_p.get("vol") is not None
        else None
    )
    ref_adv = (
        _as_strict_float64_nd(ref_p["adv"], f"{required_arms[0]}.adv", ndim=1)
        if ref_p.get("adv") is not None
        else None
    )
    ref_exp = (
        _as_strict_float64_nd(ref_p["exp"], f"{required_arms[0]}.exp", ndim=2)
        if ref_p.get("exp") is not None
        else None
    )
    ref_ic = (
        validate_bool_mask(ref_p["is_crypto"], n_ref, name=f"{required_arms[0]}.is_crypto")
        if ref_p.get("is_crypto") is not None
        else None
    )
    ref_inv = (
        validate_bool_mask(ref_p["investable"], n_ref, name=f"{required_arms[0]}.investable")
        if ref_p.get("investable") is not None
        else None
    )
    ref_tv = (
        validate_bool_mask(ref_p["target_valid"], n_ref, name=f"{required_arms[0]}.target_valid")
        if ref_p.get("target_valid") is not None
        else None
    )
    ref_mode = _coerce_data_mode(ref_p.get("data_mode", DataMode.MODE_A_PRE2024))

    def _check_opt_eq(
        a_ref: np.ndarray | None, a_cur: np.ndarray | None, arm: str, field_name: str
    ) -> None:
        if (a_ref is None) != (a_cur is None) or (
            a_ref is not None
            and a_cur is not None
            and not np.array_equal(a_cur, a_ref, equal_nan=True)
        ):
            raise ValueError(f"ABLATION_PANEL_MISALIGNMENT: {arm} {field_name} differs from ARM_0")

    for arm_id in required_arms[1:]:
        p_i = arm_panels[arm_id]
        y_i = _as_strict_float64_nd(p_i["y"], f"{arm_id}.y", ndim=1)
        aid_i = _as_strict_signed_int64_1d(p_i["aid"], f"{arm_id}.aid")
        b_i = _validate_bounds_1d(p_i["bounds"], int(y_i.shape[0]))
        if b_i != ref_bounds or not np.array_equal(aid_i, ref_aid):
            raise ValueError(f"ABLATION_PANEL_MISALIGNMENT: {arm_id} bounds/aid differ from ARM_0")
        if not np.array_equal(y_i, ref_y, equal_nan=True):
            raise ValueError(f"ABLATION_PANEL_MISALIGNMENT: {arm_id} target y differs from ARM_0")
        mode_i = _coerce_data_mode(p_i.get("data_mode", DataMode.MODE_A_PRE2024))
        if mode_i != ref_mode:
            raise ValueError(f"ABLATION_PANEL_MISALIGNMENT: {arm_id} data_mode differs from ARM_0")
        d_i = (
            _as_strict_signed_int64_1d(p_i["day"], f"{arm_id}.day")
            if p_i.get("day") is not None
            else None
        )
        v_i = (
            _as_strict_float64_nd(p_i["vol"], f"{arm_id}.vol", ndim=1)
            if p_i.get("vol") is not None
            else None
        )
        adv_i = (
            _as_strict_float64_nd(p_i["adv"], f"{arm_id}.adv", ndim=1)
            if p_i.get("adv") is not None
            else None
        )
        exp_i = (
            _as_strict_float64_nd(p_i["exp"], f"{arm_id}.exp", ndim=2)
            if p_i.get("exp") is not None
            else None
        )
        ic_i = (
            validate_bool_mask(p_i["is_crypto"], n_ref, name=f"{arm_id}.is_crypto")
            if p_i.get("is_crypto") is not None
            else None
        )
        inv_i = (
            validate_bool_mask(p_i["investable"], n_ref, name=f"{arm_id}.investable")
            if p_i.get("investable") is not None
            else None
        )
        tv_i = (
            validate_bool_mask(p_i["target_valid"], n_ref, name=f"{arm_id}.target_valid")
            if p_i.get("target_valid") is not None
            else None
        )
        _check_opt_eq(ref_day, d_i, arm_id, "day")
        _check_opt_eq(ref_vol, v_i, arm_id, "vol")
        _check_opt_eq(ref_adv, adv_i, arm_id, "adv")
        _check_opt_eq(ref_exp, exp_i, arm_id, "exp")
        _check_opt_eq(ref_ic, ic_i, arm_id, "is_crypto")
        _check_opt_eq(ref_inv, inv_i, arm_id, "investable")
        _check_opt_eq(ref_tv, tv_i, arm_id, "target_valid")

    evaluated: dict[str, AblationArmMetrics] = {}
    for arm_id in required_arms:
        p = arm_panels[arm_id]
        m45 = eng.evaluate_panel(
            pred=p["pred"],
            y=p["y"],
            bounds=p["bounds"],
            aid=p["aid"],
            market=mkt,
            vol=p.get("vol"),
            adv=p.get("adv"),
            exp=p.get("exp"),
            q=p.get("q"),
            quantile_levels=p.get("quantile_levels"),
            prob_up=p.get("prob_up"),
            day=p.get("day"),
            is_crypto=p.get("is_crypto"),
            investable=p.get("investable"),
            target_valid=p.get("target_valid"),
            weights=p.get("weights"),
            allow_short_fallback=p.get("allow_short_fallback", True),
            quantiles_are_log_survivor=p.get("quantiles_are_log_survivor", False),
            p_ruin=p.get("p_ruin"),
            ruin_recovery_factor=p.get("ruin_recovery_factor", 0.0),
            precomputed_net_returns=p.get("precomputed_net_returns"),
            data_mode=p.get("data_mode", DataMode.MODE_A_PRE2024),
        )
        evaluated[arm_id] = AblationArmMetrics(
            arm_id=arm_id,
            metrics_45=m45,
            sharpe_1x=m45["sharpe_1x"].value,
            sharpe_2x=m45["sharpe_2x"].value,
            sharpe_3x=m45["sharpe_3x"].value,
            rank_ic=m45["rank_ic"].value,
            crps=m45["crps"].value,
            ece=m45["ece"].value,
            max_drawdown=m45["max_drawdown"].value,
        )

    def _sub(a: float | None, b: float | None) -> float | None:
        return None if (a is None or b is None) else float(a - b)

    s0 = evaluated["ARM_0_PURGED_GBDT"].sharpe_1x
    s1 = evaluated["ARM_1_STAGE_1_2"].sharpe_1x
    s2 = evaluated["ARM_2_STAGE_1_2_3"].sharpe_1x
    s3 = evaluated["ARM_3_STAGE_1_2_3_4"].sharpe_1x
    s2_2x = evaluated["ARM_2_STAGE_1_2_3"].sharpe_2x
    s3_2x = evaluated["ARM_3_STAGE_1_2_3_4"].sharpe_2x

    d_12_vs_0 = _sub(s1, s0)
    d_3_vs_12 = _sub(s2, s1)
    d_4_vs_3 = _sub(s3, s2)
    # Interaction = (S_{1+2+3+4} - S_{1+2+3}) - (S_{1+2} - S_0)
    inter = _sub(d_4_vs_3, d_12_vs_0)

    c1 = evaluated["ARM_1_STAGE_1_2"].crps
    c3 = evaluated["ARM_3_STAGE_1_2_3_4"].crps
    crps_drift_pct: float | None = None
    if c1 is not None and c3 is not None:
        if c1 > 0.0:
            # Divide BEFORE multiplying by 100.0 so `c1=1e308, c3=1.02e308` gives exact +2.0%!
            with np.errstate(over="ignore", invalid="ignore"):
                ratio_c = c3 / c1
                drift_raw = (ratio_c - 1.0) * 100.0 if math.isfinite(ratio_c) else math.inf
            crps_drift_pct = drift_raw if math.isfinite(drift_raw) else math.inf
        else:
            crps_drift_pct = 0.0 if c3 <= 0.0 else math.inf

    # Reject ARM_3 if ANY of its Group-E calibration metrics flagged corrupt non-finite or crossed
    # quantiles (blocks promoting NaN/crossed quantiles even when ARM_1 omitted quantiles!).
    arm3_has_corrupt_cal = any(
        (rec.na_reason is not None)
        and (
            rec.na_reason.startswith("NON_FINITE_") or rec.na_reason.startswith("CROSSED_QUANTILE_")
        )
        for rec in evaluated["ARM_3_STAGE_1_2_3_4"].metrics_45.values()
    )

    # Enforce strict FAIL-CLOSED Astra-Max Stage-4 promotion gate:
    # ARM_3_STAGE_1_2_3_4 is eligible ONLY if ALL controls are computable AND ARM_3:
    #   (a) has zero corrupt/crossed calibration records & preserves CRPS drift <= max_drift,
    #   (b) strictly beats ARM_2_STAGE_1_2_3 at BOTH 1x AND 2x dated costs (both > 0 & finite!),
    #   (c) strictly beats standalone ARM_0_PURGED_GBDT at 1x dated costs!
    eligible: list[tuple[str, float]] = []
    for arm_id in required_arms:
        sr = evaluated[arm_id].sharpe_1x
        if sr is None:
            continue
        if arm_id == "ARM_3_STAGE_1_2_3_4":
            if arm3_has_corrupt_cal:
                continue
            if c1 is not None and c3 is None:
                continue  # Refuse CRPS veto bypass via omitted quantiles!
            if crps_drift_pct is not None and crps_drift_pct > max_drift:
                continue
            if s0 is None or s2 is None or s2_2x is None or s3_2x is None:
                continue  # Fail closed whenever any required baseline or 2x Sharpe is undefined!
            if sr <= s2 or s3_2x <= s2_2x or sr <= s0 or sr <= 0.0 or s3_2x <= 0.0:
                continue
        eligible.append((arm_id, sr))

    if not eligible:
        winner = "ARM_0_PURGED_GBDT"
        rationale = "No arm had computable positive Sharpe under calibration guard; default to GBDT"
    else:
        winner, best_sr = max(eligible, key=lambda kv: kv[1])
        rationale = (
            f"Selected {winner} (sharpe_1x={best_sr:+.4f}, "
            f"sharpe_2x={evaluated[winner].sharpe_2x}, crps_drift_s4_vs_s12="
            f"{'N/A' if crps_drift_pct is None else f'{crps_drift_pct:+.3f}%'})"
        )

    return AblationHarnessReport(
        market=mkt.name,
        arms=evaluated,
        delta_stage12_vs_gbdt_sharpe_1x=d_12_vs_0,
        delta_stage3_dfl_vs_stage12_sharpe_1x=d_3_vs_12,
        delta_stage4_rl_vs_stage3_sharpe_1x=d_4_vs_3,
        interaction_stage3_stage4_sharpe_1x=inter,
        crps_drift_stage4_vs_stage12_pct=crps_drift_pct,
        winner_arm_id=winner,
        winner_rationale=rationale,
    )
