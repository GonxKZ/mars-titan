"""V15 Tier B Commit 4 Unit F: Self-Supervised Pre-Training & Multi-Dataset Curriculum Engine.

Clean-room, pure IEEE-754 ``FP32`` (with upward ``FP64`` reductions) self-supervised world-model
pre-training and purged/embargoed multi-dataset curriculum engine covering strictly the 5 canonical
MARS-TITAN V15 model families ``("F1", "F2", "F3", "F4", "F5")`` across ``V15_1926_HOY``
(``1926–2023``), ``V15_2000_HOY`` (``2000–2023``), and ``encyclopedia_overlays``:

1. **Family-Specific Pre-Training Registry (``FAMILY_PRETRAIN_RECIPES`` — ``F1..F5`` ONLY):**
   - ``F1`` (Titans): causal temporal JEPA + high-SNR next-step volatility/dispersion/liquidity
     physics + era-boundary fast-memory trace reset + memory projection orthogonality.
   - ``F2`` (Neuro/Phase): unitary ``SO(2)`` geodesic angular loss
     ``1 - cos(theta_pred - theta_tgt)`` over pure-FP32 real-pair unit vectors (``|z| == 1``,
     zero ``complex*`` dtypes, zero linear midpoint collapse at ``Delta_theta = pi``, deterministic
     antipodal tangent escape gradient so optimization never stalls on the unstable maximum).
   - ``F3`` (MMARRS/MoE): ``FM-8``-isolated and timestamp-scoped Leave-One-Out ``MC-JEPA`` masked
     cross-asset factor reconstruction in exact ``O(N * D)`` per partition (``0.000e+00``
     cross-market bleed and ``0.000e+00`` self-inclusion).
   - ``F4`` (Cognitive/Tools): router-entropy-preserving lower-bounded KL-to-uniform + normalized
     Shannon entropy hinge + contractive spectral-norm penalty + exact ``id(param)`` AGC
     exclusion metadata (preventing ``P0-TRAIN-7A`` router/gate gradient crush).
   - ``F5`` (Apex Agentic): multi-horizon strictly monotonic 19-quantile ``CRPS``/pinball physics
     calibration (FP64 cumulative softplus, zero dead ``cummax`` gradients) + strictly-matured
     ``B1`` purged-GBDT OOF residual distillation (``teacher_matured_ts_ns < decision_ts_ns``).
2. **High-SNR Market Physics SSL Objectives (FP64 internal reduction -> FP32 grad):**
   - Causal Latent JEPA Predictor with stop-grad EMA target encoder (cosine momentum schedule,
     ``SO(2)`` geodesic re-normalization for ``F2``), strictly within-partition ``FM-8`` VICReg
     anti-collapse loss (reusing ``vicreg_anticollapse_loss_fp64``), and exact Roy–Vetterli
     spectral effective rank (``exp(entropy(singular_values))``) collapse monitor.
   - High-SNR Observable Forecasting Head (6 observables: ``realized_vol_gk_yz``,
     ``amihud_illiquidity``, ``cross_sectional_log_dispersion``, ``absorption_ratio``,
     ``signed_ofi_bvc``, ``macro_credit_regime_transition``) gated strictly by ``EraTag >= 0`` and
     ``decision_ts_ns < target_obs_ts_ns <= batch_max_train_ts_ns < SEAL_CUTOFF_TS_NS``.
   - ``MAE-Fin`` deterministic seeded causal block feature reconstruction (per-partition,
     per-timestamp RNG seeding; never masks or leaks gradients from ``ERA_ABSENT == -1``).
   - Kendall et al. (2018) Homoscedastic Uncertainty Multi-Task Loss Balancer
     (``0.5 * exp(-s_i) * L_i + 0.5 * s_i``, clamped ``s_i in [-4.0, 4.0]``) with exact FP64
     per-task and per-partition telemetry receipts.
3. **Purged & Embargoed Multi-Dataset Curriculum Sampler (``MultiEraCurriculumSampler``):**
   - Contiguous single-``FM-8`` chronological session windows across ``V15_1926_HOY`` and
     ``V15_2000_HOY`` (plus ``encyclopedia_overlays`` metadata) with anti-double-counting
     deduplication and hard ``label_mat_ts_ns < val_start_ts_ns - embargo_ns < SEAL_CUTOFF_TS_NS``.
   - 3-phase WSD curriculum: Phase 1 broad century macro+vol foundation -> Phase 2 strictly
     past-only causal volatility-regime balanced sampling -> Phase 3 recent-era high-density decay.
   - Exact deterministic ``build_wsd_lr_multiplier`` and ``snr_r2_ceiling_check`` noise-floor
     leakage alarm.

Hard Invariants Enforced Fail-Closed:
- Pure IEEE ``FP32`` (``#1934``): checks ALL 9 PyTorch ``2.14.0+cu130`` ``fp32_precision`` knobs
  without ``hasattr`` on ``ContextProp`` and without unconditional ``mkldnn.allow_tf32 = False``
  writes; clean-boot safe; backward autograd guard; all ``nn.Parameter`` strictly ``float32``.
- Hard Mode A seal (``< 2024-01-01T00:00:00Z`` = ``1_704_067_200_000_000_000 ns``); ``0 ns`` UTC
  valid; ``allow_pre_1926: bool = False`` strict-bool down to ``1850-01-01Z``; rejects
  ``INT64_MIN``, ``PADDING_TS_NS``, ``uint*``, ``bool``, ``timedelta64``, ``datetime64``,
  ``MaskedArray``, ``UserList``, foreign ``Enum``, and cyclic containers.
- Honest tri-state ``EraTag``: ``FRESH (+1)`` and ``STALE_PIT (0)`` are LIVE active;
  ``ERA_ABSENT (-1)`` contributes literal ``0.000e+00`` loss and gradient (even when ``NaN``).
- ``enabled=False => 0.000e+00`` exact bypass; Single-Zero ``W_out = 0`` auxiliary residual init.
"""

from __future__ import annotations

import collections
import hashlib
import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum, StrEnum
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from mars_titan.v15.contracts.horizon_labels import (
    CANONICAL_19Q_TAUS,
    CANONICAL_19Q_WEIGHTS,
)
from mars_titan.v15.contracts.types import (
    EARLIEST_PRE_1926_TS_NS,
    EARLIEST_VALID_TS_NS,
    ERA_ABSENT,
    INT64_MAX,
    INT64_MIN,
    INTRADAY_ERA_START_TS_NS,
    PADDING_TS_NS,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    EraTag,
    InstrumentType,
    MarketId,
    SealViolationError,
)
from mars_titan.v15.tier_b.market_physics_jepa import (
    INACTIVE_FM8_PARTITION_ID,
    LEGAL_FM8_MARKET_INSTRUMENT_PAIRS,
    LEGAL_FM8_PARTITION_IDS,
    recommended_ema_momentum,
    vicreg_anticollapse_loss_fp64,
)
from mars_titan.v15.tier_b.unified_2dataset_tape import (
    CN_EXCHANGE_START_TS_NS,
    CN_INTRADAY_1M_START_TS_NS,
    CRYPTO_INTRADAY_1M_START_TS_NS,
    CRYPTO_START_TS_NS,
    MAX_VALID_TS_NS,
    MODERN_2000_START_TS_NS,
    UnifiedDatasetId,
    parse_unified_dataset_id,
)

# ---------------------------------------------------------------------------
# Strict #1934 Precision Policy (Zero Import-Time Global State Mutation)
# ---------------------------------------------------------------------------
# NOTE (CARBON-C4F-P0-2): Importing this module NEVER mutates global PyTorch
# backend state (no import-time cuDNN TF32 rewrite). Callers must explicitly
# invoke ``enforce_strict_ieee_fp32()`` so every one of the 9 PyTorch 2.14+
# ``fp32_precision`` knobs is locked strictly to ``'ieee'`` (never ``'none'``).

_VALID_FP32_PRECISIONS: frozenset[str] = frozenset({"ieee"})

# ---------------------------------------------------------------------------
# Public Exports & Canonical Constants
# ---------------------------------------------------------------------------

__all__ = [
    "CANONICAL_FIVE_FAMILIES",
    "DATASET_WORLD_1926",
    "DATASET_WORLD_2000",
    "DEFAULT_MAX_PLAUSIBLE_R2_BY_HORIZON",
    "EARLIEST_PRE_1926_TS_NS",
    "EARLIEST_VALID_TS_NS",
    "ENCYCLOPEDIA_OVERLAY_STREAM",
    "ERA_BOUNDARY_TS_NS",
    "FAMILY_PRETRAIN_RECIPES",
    "FP32_PRECISION_KNOB_NAMES",
    "HIGH_SNR_OBSERVABLE_NAMES",
    "ILLEGAL_FM8_CHIMERA_IDS",
    "INACTIVE_FM8_PARTITION_ID",
    "LEGAL_FM8_PARTITION_IDS",
    "NUM_HIGH_SNR_OBSERVABLES",
    "PADDING_TS_NS",
    "PRETRAIN_ENGINE_SCHEMA_VERSION",
    "SEAL_CUTOFF_TS_NS",
    "CausalLatentJEPAPredictor",
    "CurriculumAuditReceipt",
    "CurriculumBatch",
    "CurriculumPhase",
    "CurriculumSessionStream",
    "CurriculumWindow",
    "FamilyPretrainRecipe",
    "HighSNRObservablePhysicsHead",
    "HomoscedasticUncertaintyBalancer",
    "MAEFinReconstructor",
    "MultiEraCurriculumConfig",
    "MultiEraCurriculumSampler",
    "PretrainStepOutput",
    "PretrainTrainStepResult",
    "PretrainWorldModelBatch",
    "PretrainWorldModelConfig",
    "PretrainWorldModelEngine",
    "SNRCeilingDiagnostic",
    "StrictIEEEFP32AutogradGuard",
    "TaskLossTelemetry",
    "apply_f1_era_boundary_memory_reset",
    "assert_strict_ieee_fp32_runtime",
    "b1_oof_residual_distillation_loss_fp64",
    "build_causal_block_feature_mask",
    "build_wsd_lr_multiplier",
    "compute_effective_rank_fp64",
    "contractive_spectral_penalty_fp64",
    "detect_era_boundary_resets",
    "enforce_strict_ieee_fp32",
    "get_agc_excluded_param_ids",
    "get_family_pretrain_recipe",
    "guarded_backward",
    "loo_mc_jepa_factor_loss_fp64",
    "project_so2_unit_pairs_fp64",
    "quantile_crps_pinball_loss_fp64",
    "resolve_pretrain_dataset_world",
    "router_entropy_kl_loss_fp64",
    "snr_r2_ceiling_check",
    "so2_geodesic_angular_loss_fp64",
    "so2_geodesic_ema_update_fp64",
    "so2_geodesic_midpoint_fp64",
    "validate_canonical_family_id",
    "validate_era_tags_i8",
    "validate_fm8_partition_ids_i64",
    "validate_mode_a_timestamps_i64",
]

PRETRAIN_ENGINE_SCHEMA_VERSION: str = "v15.tier_b.pretrain_world_model_curriculum.1"
CANONICAL_FIVE_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")
_CANONICAL_FAMILY_SET: frozenset[str] = frozenset(CANONICAL_FIVE_FAMILIES)

DATASET_WORLD_1926: str = "V15_1926_HOY"
DATASET_WORLD_2000: str = "V15_2000_HOY"
ENCYCLOPEDIA_OVERLAY_STREAM: str = "encyclopedia_overlays"

_ALL_MARKET_MEMBERS: tuple[MarketId, ...] = (
    MarketId.US_EQ,
    MarketId.CN_A,
    MarketId.CRYPTO_24X7,
)
_ALL_INSTRUMENT_MEMBERS: tuple[InstrumentType, ...] = tuple(InstrumentType)
ILLEGAL_FM8_CHIMERA_IDS: frozenset[int] = frozenset(
    int(m) * 16 + int(inst)
    for m in _ALL_MARKET_MEMBERS
    for inst in _ALL_INSTRUMENT_MEMBERS
    if (m, inst) not in LEGAL_FM8_MARKET_INSTRUMENT_PAIRS
)

FP32_PRECISION_KNOB_NAMES: tuple[str, ...] = (
    "torch.backends",
    "torch.backends.cuda.matmul",
    "torch.backends.cudnn",
    "torch.backends.cudnn.conv",
    "torch.backends.cudnn.rnn",
    "torch.backends.mkldnn",
    "torch.backends.mkldnn.matmul",
    "torch.backends.mkldnn.conv",
    "torch.backends.mkldnn.rnn",
)

HIGH_SNR_OBSERVABLE_NAMES: tuple[str, ...] = (
    "realized_vol_gk_yz",
    "amihud_illiquidity",
    "cross_sectional_log_dispersion",
    "absorption_ratio",
    "signed_ofi_bvc",
    "macro_credit_regime_transition",
)
NUM_HIGH_SNR_OBSERVABLES: int = len(HIGH_SNR_OBSERVABLE_NAMES)

ERA_BOUNDARY_TS_NS: tuple[int, ...] = (
    EARLIEST_VALID_TS_NS,  # 1926-01-01T00:00:00Z (US century start)
    CN_EXCHANGE_START_TS_NS,  # 1990-12-19T01:30:00Z (XSHG first opening)
    INTRADAY_ERA_START_TS_NS,  # 1992-01-01T00:00:00Z (US 1m intraday start)
    MODERN_2000_START_TS_NS,  # 2000-01-01T00:00:00Z (modern multimodal era)
    CN_INTRADAY_1M_START_TS_NS,  # 2006-01-01T00:00:00Z (CN 1m intraday start)
    CRYPTO_START_TS_NS,  # 2014-01-01T00:00:00Z (Crypto daily start)
    CRYPTO_INTRADAY_1M_START_TS_NS,  # 2017-01-01T00:00:00Z (Crypto 1m start)
)

DEFAULT_MAX_PLAUSIBLE_R2_BY_HORIZON: Mapping[str, float] = MappingProxyType(
    {
        "H_1MIN": 0.02,
        "H_5M": 0.03,
        "H_15M": 0.04,
        "H_30M": 0.05,
        "H_1H": 0.06,
        "H_4H": 0.07,
        "H_1D": 0.08,
        "H_O2O": 0.08,
        "H_7D": 0.12,
        "H_1MTH": 0.18,
        "H_3MTH": 0.25,
        "H_1Y": 0.35,
    }
)

_SIGNED_TORCH_INT_DTYPES: frozenset[torch.dtype] = frozenset(
    {torch.int8, torch.int16, torch.int32, torch.int64}
)
_ALLOWED_NP_FLOAT_DTYPES: frozenset[np.dtype[Any]] = frozenset(
    {np.dtype(np.float32), np.dtype(np.float64)}
)
_NUM_CANONICAL_19Q: int = len(CANONICAL_19Q_TAUS)  # 19
_MEDIAN_19Q_IDX: int = 9  # tau = 0.50
_SO2_ANTIPODAL_EPS: float = 1e-12
_INV_SQRT2: float = 1.0 / math.sqrt(2.0)


# ---------------------------------------------------------------------------
# Strict IEEE-754 FP32 Runtime Enforcement & Autograd Guard (#1934)
# ---------------------------------------------------------------------------


def _iter_fp32_precision_backends() -> tuple[tuple[str, Any], ...]:
    """Return all 9 PyTorch ``2.14.0+cu130`` backend objects exposing ``fp32_precision``."""
    be = torch.backends
    items: list[tuple[str, Any]] = [("torch.backends", be)]
    cuda_be = getattr(be, "cuda", None)
    matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    if matmul_be is not None:
        items.append(("torch.backends.cuda.matmul", matmul_be))
    cudnn_be = getattr(be, "cudnn", None)
    if cudnn_be is not None:
        items.append(("torch.backends.cudnn", cudnn_be))
        for sub in ("conv", "rnn"):
            sub_obj = getattr(cudnn_be, sub, None)
            if sub_obj is not None:
                items.append((f"torch.backends.cudnn.{sub}", sub_obj))
    mkldnn_be = getattr(be, "mkldnn", None)
    if mkldnn_be is not None:
        items.append(("torch.backends.mkldnn", mkldnn_be))
        for sub in ("matmul", "conv", "rnn"):
            sub_obj = getattr(mkldnn_be, sub, None)
            if sub_obj is not None:
                items.append((f"torch.backends.mkldnn.{sub}", sub_obj))
    return tuple(items)


def enforce_strict_ieee_fp32() -> None:
    """Configure PyTorch runtime for strict IEEE-754 ``FP32`` (all 9 knobs, warning-free)."""
    if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
        raise RuntimeError(
            "V15 #1934 precision violation: cannot enforce IEEE FP32 inside active "
            "mixed-precision autocast context."
        )
    if torch.get_default_dtype() not in (torch.float32, torch.float64):
        torch.set_default_dtype(torch.float32)

    # Set all 9 new-API fp32_precision knobs to 'ieee' via direct attribute assignment
    # (NEVER calling hasattr() on ContextProp!).
    for _label, obj in _iter_fp32_precision_backends():
        try:
            obj.fp32_precision = "ieee"
        except (AttributeError, RuntimeError):
            continue

    try:
        torch.set_float32_matmul_precision("highest")
    except RuntimeError as exc:
        raise RuntimeError(f"V15 #1934 precision enforcement failed: {exc}") from exc

    cuda_be = getattr(torch.backends, "cuda", None)
    matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    if matmul_be is not None:
        try:
            matmul_be.allow_tf32 = False
        except AttributeError:
            matmul_be = None
        except RuntimeError as exc:
            raise RuntimeError(f"V15 #1934 precision enforcement failed: {exc}") from exc

    cudnn_be = getattr(torch.backends, "cudnn", None)
    if cudnn_be is not None:
        try:
            cudnn_be.allow_tf32 = False
        except AttributeError:
            cudnn_be = None
        except RuntimeError as exc:
            raise RuntimeError(f"V15 #1934 precision enforcement failed: {exc}") from exc

    # Re-lock all 9 new-API fp32_precision knobs strictly to 'ieee' (legacy setters above
    # can transition knobs to 'none' on PyTorch 2.14.0+cu130).
    for _label, obj in _iter_fp32_precision_backends():
        try:
            obj.fp32_precision = "ieee"
        except (AttributeError, RuntimeError):
            continue

    mkldnn_be = getattr(torch.backends, "mkldnn", None)
    if mkldnn_be is not None:
        # NEVER write mkldnn.allow_tf32 = False unconditionally: non-XPU builds emit UserWarning.
        try:
            mk_tf32 = bool(mkldnn_be.allow_tf32)
        except AttributeError:
            mk_tf32 = False
        except RuntimeError:
            mk_tf32 = True
        if mk_tf32:
            try:
                mkldnn_be.allow_tf32 = False
            except RuntimeError as exc:
                raise RuntimeError(f"V15 #1934 precision enforcement failed: {exc}") from exc


def assert_strict_ieee_fp32_runtime(
    *objs: Any,
    module: nn.Module | None = None,
    device: torch.device | None = None,
    allow_fp64_tensors: bool = True,
    require_finite: bool = True,
    require_float: bool = True,
) -> None:
    """Fail closed on active autocast, any of the 9 non-'ieee' knobs, sub-FP32, or complex types."""
    allow_fp64_tensors = _require_strict_bool(allow_fp64_tensors, "allow_fp64_tensors")
    require_finite = _require_strict_bool(require_finite, "require_finite")
    require_float = _require_strict_bool(require_float, "require_float")
    if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
        raise RuntimeError(
            "V15 #1934 precision violation: active mixed-precision autocast is forbidden; "
            "pure IEEE FP32 is mandatory."
        )
    if device is not None:
        if not isinstance(device, torch.device):
            raise TypeError(
                f"V15 #1934 precision violation: device must be torch.device or None, "
                f"got {type(device).__name__}."
            )
        if device.type not in ("cpu", "cuda") and torch.is_autocast_enabled(device.type):
            raise RuntimeError(
                f"V15 #1934 precision violation: active autocast on device={device.type!r}."
            )
    if torch.get_default_dtype() not in (torch.float32, torch.float64):
        raise RuntimeError(
            "V15 #1934 precision violation: default dtype must be IEEE FP32/FP64, "
            f"got {torch.get_default_dtype()}."
        )

    # Check all 9 new-API fp32_precision knobs BEFORE legacy getters via direct access.
    # Require strict 'ieee' — NEVER accept 'none' (CARBON-C4F-P0-2).
    for label, obj in _iter_fp32_precision_backends():
        try:
            fp_prec = obj.fp32_precision
        except AttributeError:
            continue
        except RuntimeError as exc:
            raise RuntimeError(
                f"V15 #1934 precision violation reading {label}.fp32_precision: {exc}"
            ) from exc
        if fp_prec is None or str(fp_prec).lower() not in _VALID_FP32_PRECISIONS:
            raise RuntimeError(
                f"V15 #1934 precision violation: {label}.fp32_precision={fp_prec!r} is forbidden; "
                "strict 'ieee' is mandatory across all 9 knobs (call enforce_strict_ieee_fp32())."
            )

    try:
        mm_prec = torch.get_float32_matmul_precision()
    except RuntimeError as exc:
        raise RuntimeError(
            f"V15 #1934 precision violation reading float32_matmul_precision: {exc}"
        ) from exc
    if mm_prec != "highest":
        raise RuntimeError(
            "V15 #1934 precision violation: float32_matmul_precision must be 'highest', "
            f"got {mm_prec!r}."
        )

    cuda_be = getattr(torch.backends, "cuda", None)
    matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    cudnn_be = getattr(torch.backends, "cudnn", None)
    mkldnn_be = getattr(torch.backends, "mkldnn", None)
    for label, obj in (
        ("torch.backends.cuda.matmul", matmul_be),
        ("torch.backends.cudnn", cudnn_be),
        ("torch.backends.mkldnn", mkldnn_be),
    ):
        if obj is None:
            continue
        try:
            tf32_on = bool(obj.allow_tf32)
        except AttributeError:
            continue
        except RuntimeError as exc:
            raise RuntimeError(
                f"V15 #1934 precision violation reading {label}.allow_tf32: {exc}"
            ) from exc
        if tf32_on:
            raise RuntimeError(
                f"V15 #1934 precision violation: {label}.allow_tf32=True is forbidden; "
                "pure IEEE FP32 is mandatory."
            )

    allowed_t = (torch.float32, torch.float64) if allow_fp64_tensors else (torch.float32,)
    allowed_np = _ALLOWED_NP_FLOAT_DTYPES if allow_fp64_tensors else {np.dtype(np.float32)}
    for idx, obj in enumerate(objs):
        if obj is None:
            continue
        if isinstance(obj, Tensor):
            dt_name = str(obj.dtype)
            if obj.is_complex() or "complex" in dt_name:
                raise TypeError(
                    f"V15 #1934 precision violation: tensor[{idx}] has forbidden complex dtype "
                    f"{obj.dtype}."
                )
            if obj.is_floating_point() or "float4" in dt_name or "float8" in dt_name:
                if obj.dtype not in allowed_t:
                    raise TypeError(
                        f"V15 #1934 precision violation: tensor[{idx}] has forbidden dtype "
                        f"{obj.dtype} (allowed={allowed_t})."
                    )
                if (
                    require_finite
                    and obj.numel() > 0
                    and not bool(torch.isfinite(obj).all().item())
                ):
                    raise ValueError(f"Non-finite values (NaN/Inf) detected in tensor[{idx}].")
            elif require_float:
                raise TypeError(
                    f"V15 #1934 precision violation: tensor[{idx}] requires IEEE float dtype "
                    f"{allowed_t}, got {obj.dtype}."
                )
        elif isinstance(obj, np.ma.MaskedArray):
            raise TypeError(
                f"V15 #1934 precision violation: input[{idx}] cannot be a numpy MaskedArray."
            )
        elif type(obj) is np.ndarray:
            if np.issubdtype(obj.dtype, np.complexfloating):
                raise TypeError(
                    f"V15 #1934 precision violation: ndarray[{idx}] has forbidden complex dtype "
                    f"{obj.dtype}."
                )
            if obj.dtype.kind not in ("b", "i", "u", "f"):
                raise TypeError(
                    f"V15 #1934 precision violation: ndarray[{idx}] has forbidden non-numeric "
                    f"dtype {obj.dtype}."
                )
            if np.issubdtype(obj.dtype, np.floating):
                if obj.dtype not in allowed_np:
                    raise TypeError(
                        f"V15 #1934 precision violation: ndarray[{idx}] has forbidden dtype "
                        f"{obj.dtype} (allowed={sorted(str(d) for d in allowed_np)})."
                    )
                if require_finite and obj.size > 0 and not bool(np.isfinite(obj).all()):
                    raise ValueError(f"Non-finite values (NaN/Inf) detected in ndarray[{idx}].")
            elif require_float:
                raise TypeError(
                    f"V15 #1934 precision violation: ndarray[{idx}] requires IEEE float32/float64, "
                    f"got {obj.dtype}."
                )
        elif isinstance(obj, np.floating):
            if obj.dtype not in allowed_np:
                raise TypeError(
                    f"V15 #1934 precision violation: scalar[{idx}] has forbidden dtype {obj.dtype}."
                )
            if require_finite and not math.isfinite(float(obj)):
                raise ValueError(f"Non-finite scalar detected in input[{idx}].")
        elif isinstance(
            obj, (bool, np.bool_, complex, np.complexfloating, np.timedelta64, np.datetime64)
        ):
            raise TypeError(
                f"V15 #1934 precision violation: input[{idx}] has forbidden scalar type "
                f"{type(obj).__name__}."
            )
        elif isinstance(obj, float):
            if require_finite and not math.isfinite(obj):
                raise ValueError(f"Non-finite float scalar detected in input[{idx}].")
        elif isinstance(obj, (int, np.integer)):
            if require_float:
                raise TypeError(
                    f"V15 #1934 precision violation: continuous input[{idx}] requires IEEE float, "
                    f"got {type(obj).__name__}."
                )
        else:
            raise TypeError(
                f"V15 #1934 precision violation: input[{idx}] has unsupported type "
                f"{type(obj).__name__}."
            )

    if module is not None:
        if not isinstance(module, nn.Module):
            raise TypeError(
                f"V15 #1934 precision violation: module must be torch.nn.Module or None, "
                f"got {type(module).__name__}."
            )
        for pname, param in module.named_parameters():
            if param.is_complex() or not param.is_floating_point() or param.dtype != torch.float32:
                raise TypeError(
                    f"V15 #1934 precision violation: nn.Parameter '{pname}' has dtype "
                    f"{param.dtype}; strictly torch.float32 is mandatory."
                )
            if (
                require_finite
                and param.numel() > 0
                and not bool(torch.isfinite(param).all().item())
            ):
                raise ValueError(f"Non-finite nn.Parameter detected in '{pname}'.")
        for bname, buf in module.named_buffers():
            if buf is None:
                continue
            b_dt_name = str(buf.dtype)
            if buf.is_complex() or "complex" in b_dt_name:
                raise TypeError(
                    f"V15 #1934 precision violation: buffer '{bname}' has forbidden complex "
                    f"dtype {buf.dtype}."
                )
            if buf.is_floating_point() or "float4" in b_dt_name or "float8" in b_dt_name:
                if buf.dtype not in (torch.float32, torch.float64):
                    raise TypeError(
                        f"V15 #1934 precision violation: buffer '{bname}' has forbidden dtype "
                        f"{buf.dtype}; strictly IEEE FP32/FP64 is mandatory."
                    )
                if (
                    require_finite
                    and buf.numel() > 0
                    and not bool(torch.isfinite(buf).all().item())
                ):
                    raise ValueError(f"Non-finite buffer detected in '{bname}'.")


class StrictIEEEFP32AutogradGuard(torch.autograd.Function):
    """Identity autograd barrier enforcing ``#1934`` pure IEEE FP32 inside ``.backward()``."""

    @staticmethod
    def forward(
        ctx: Any,
        x: Tensor,
        module_ref: nn.Module | None,
        allow_fp64_grad: bool,
    ) -> Tensor:
        _require_tensor(x, "x")
        allow_fp64 = _require_strict_bool(allow_fp64_grad, "allow_fp64_grad")
        assert_strict_ieee_fp32_runtime(
            x,
            module=module_ref,
            device=x.device,
            allow_fp64_tensors=allow_fp64,
        )
        ctx.module_ref = module_ref
        ctx.allow_fp64_grad = allow_fp64
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor, None, None]:
        if not isinstance(grad_out, Tensor):
            raise TypeError(
                f"V15 #1934 backward precision violation: grad_output must be Tensor, "
                f"got {type(grad_out).__name__}."
            )
        allow_fp64 = bool(ctx.allow_fp64_grad)
        expected = (torch.float32, torch.float64) if allow_fp64 else (torch.float32,)
        if (
            grad_out.is_complex()
            or not grad_out.is_floating_point()
            or grad_out.dtype not in expected
        ):
            raise TypeError(
                f"V15 #1934 backward precision violation: grad_output has forbidden dtype "
                f"{grad_out.dtype} (allowed={expected})."
            )
        assert_strict_ieee_fp32_runtime(
            grad_out,
            module=ctx.module_ref,
            device=grad_out.device,
            allow_fp64_tensors=allow_fp64,
        )
        return grad_out, None, None


def _guard_autograd_fp32(
    tensor: Tensor,
    module: nn.Module | None = None,
    *,
    allow_fp64_grad: bool = False,
) -> Tensor:
    """Attach ``StrictIEEEFP32AutogradGuard`` whenever ``tensor.requires_grad``."""
    if tensor.requires_grad:
        out: Tensor = StrictIEEEFP32AutogradGuard.apply(tensor, module, bool(allow_fp64_grad))
        return out
    return tensor


def guarded_backward(
    tensor: Tensor,
    grad_output: Tensor | None = None,
    *,
    module: nn.Module | None = None,
    allow_fp64_grad: bool = False,
    retain_graph: bool = False,
) -> None:
    """Execute ``.backward()`` under strict ``#1934`` IEEE FP32 pre- and post-checks."""
    if not isinstance(tensor, Tensor):
        raise TypeError(
            f"V15 #1934 violation: tensor must be torch.Tensor, got {type(tensor).__name__}"
        )
    assert_strict_ieee_fp32_runtime(
        tensor,
        module=module,
        device=tensor.device,
        allow_fp64_tensors=True,
    )
    if grad_output is not None:
        if not isinstance(grad_output, Tensor):
            raise TypeError(
                f"V15 #1934 violation: grad_output must be torch.Tensor, "
                f"got {type(grad_output).__name__}."
            )
        assert_strict_ieee_fp32_runtime(
            grad_output,
            device=tensor.device,
            allow_fp64_tensors=allow_fp64_grad,
        )
        tensor.backward(gradient=grad_output, retain_graph=retain_graph)
    else:
        tensor.backward(retain_graph=retain_graph)
    assert_strict_ieee_fp32_runtime(module=module, device=tensor.device)


# ---------------------------------------------------------------------------
# Strict Scalar, Container, Timestamp, EraTag, Family & FM-8 Validators
# ---------------------------------------------------------------------------


def _require_tensor(val: Any, name: str) -> Tensor:
    """Require ``val`` to be a ``torch.Tensor`` before reading ``.device`` / ``.dtype``."""
    if not isinstance(val, Tensor):
        raise TypeError(
            f"V15 #1934 precision violation: {name} must be torch.Tensor, got {type(val).__name__}."
        )
    return val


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
        raise TypeError(f"{name} must be exact integer (got bool)")
    if isinstance(val, (np.timedelta64, np.datetime64)):
        raise TypeError(f"{name} cannot be {type(val).__name__}")
    if isinstance(val, Enum):
        raise TypeError(f"{name} must be exact integer, rejecting Enum {type(val).__name__}")
    if isinstance(val, np.unsignedinteger):
        raise TypeError(f"{name} rejects unsigned integer {type(val).__name__}")
    if type(val) is not int and not isinstance(val, np.signedinteger):
        raise TypeError(f"{name} must be exact integer, got {type(val).__name__}")
    iv = int(val)
    if iv < INT64_MIN or iv > INT64_MAX:
        raise ValueError(f"{name}={iv} out of signed int64 range [{INT64_MIN}, {INT64_MAX}]")
    if min_value is not None and iv < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {iv}")
    if max_value is not None and iv > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {iv}")
    return iv


def _require_finite_float(
    val: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    if isinstance(val, (bool, np.bool_, complex, np.complexfloating, Enum)):
        raise TypeError(f"{name} must be a real IEEE scalar, got {type(val).__name__}")
    if isinstance(val, (np.timedelta64, np.datetime64)):
        raise TypeError(f"{name} cannot be {type(val).__name__}")
    if isinstance(val, np.floating) and val.dtype not in _ALLOWED_NP_FLOAT_DTYPES:
        raise TypeError(f"V15 #1934 precision violation: {name} has forbidden dtype {val.dtype}")
    if not isinstance(val, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a real scalar, got {type(val).__name__}")
    if isinstance(val, np.unsignedinteger):
        raise TypeError(f"{name} rejects unsigned integer {type(val).__name__}")
    try:
        fv = float(val)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows finite IEEE float64") from exc
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if min_value is not None:
        if (strict_min and fv <= min_value) or (not strict_min and fv < min_value):
            op = ">" if strict_min else ">="
            raise ValueError(f"{name} must be {op} {min_value}, got {fv}")
    if max_value is not None:
        if (strict_max and fv >= max_value) or (not strict_max and fv > max_value):
            op = "<" if strict_max else "<="
            raise ValueError(f"{name} must be {op} {max_value}, got {fv}")
    return 0.0 if fv == 0.0 else fv


def _check_int_leaf(item: Any, name: str) -> int:
    if isinstance(item, collections.UserList):
        raise TypeError(f"{name} rejects collections.UserList container")
    if isinstance(item, np.ma.MaskedArray):
        raise TypeError(f"{name} rejects numpy MaskedArray (silent mask stripping forbidden)")
    if isinstance(item, (bool, np.bool_)):
        raise TypeError(f"{name} must not contain bool elements")
    if isinstance(item, np.timedelta64):
        raise TypeError(f"{name} must not contain timedelta64 elements")
    if isinstance(item, np.datetime64):
        raise TypeError(f"{name} must not contain datetime64 elements")
    if isinstance(item, Enum):
        raise TypeError(f"{name} rejects Enum element {type(item).__name__}.{item.name}")
    if isinstance(item, np.unsignedinteger):
        raise TypeError(f"{name} rejects unsigned integer element {type(item).__name__}")
    if type(item) is int or isinstance(item, np.signedinteger):
        iv = int(item)
        if iv < INT64_MIN or iv > INT64_MAX:
            raise ValueError(f"{name} value {iv} out of signed int64 range")
        return iv
    raise TypeError(f"{name} must contain signed integer elements, got {type(item).__name__}")


def _walk_python_int_tree(obj: Any, name: str, seen: set[int]) -> tuple[tuple[int, ...], list[int]]:
    """Recursively validate exact nested list/tuple trees, rejecting cycles & bad leaves."""
    oid = id(obj)
    if oid in seen:
        raise ValueError(f"{name} contains a cyclic self-referential container")
    seen.add(oid)
    try:
        length = len(obj)
        if length == 0:
            return (0,), []
        sub_shape: tuple[int, ...] | None = None
        flat_vals: list[int] = []
        for elem in obj:
            if isinstance(elem, collections.UserList):
                raise TypeError(f"{name} rejects collections.UserList container")
            if isinstance(elem, np.ma.MaskedArray):
                raise TypeError(f"{name} rejects numpy MaskedArray")
            if type(elem) in (list, tuple):
                cs, cv = _walk_python_int_tree(elem, name, seen)
                if sub_shape is None:
                    sub_shape = cs
                elif sub_shape != cs:
                    raise ValueError(f"{name} has ragged nested sequence shapes")
                flat_vals.extend(cv)
            elif isinstance(elem, np.ndarray) and elem.dtype == object:
                cs, cv = _walk_object_ndarray_ints(elem, name, seen)
                if sub_shape is None:
                    sub_shape = cs
                elif sub_shape != cs:
                    raise ValueError(f"{name} has ragged nested sequence shapes")
                flat_vals.extend(cv)
            else:
                if sub_shape is not None and sub_shape != ():
                    raise ValueError(f"{name} mixes nested sequences and scalar elements")
                sub_shape = ()
                flat_vals.append(_check_int_leaf(elem, name))
        full_shape = (length,) + (sub_shape if sub_shape is not None else ())
        return full_shape, flat_vals
    finally:
        seen.remove(oid)


def _walk_object_ndarray_ints(
    arr: np.ndarray, name: str, seen: set[int]
) -> tuple[tuple[int, ...], list[int]]:
    """Recursively validate object ``ndarray`` elements while catching cyclic graphs."""
    oid = id(arr)
    if oid in seen:
        raise ValueError(f"{name} contains a cyclic object ndarray")
    seen.add(oid)
    try:
        flat_vals: list[int] = []
        for idx in np.ndindex(arr.shape):
            elem = arr[idx]
            if elem is arr:
                raise ValueError(f"{name} contains a cyclic object ndarray")
            if isinstance(elem, np.ndarray) and elem.dtype == object:
                _walk_object_ndarray_ints(elem, name, seen)
                raise TypeError(f"{name} nested object ndarray is not a flat signed integer array")
            if type(elem) in (list, tuple):
                _walk_python_int_tree(elem, name, seen)
                raise TypeError(f"{name} nested sequence inside object ndarray is forbidden")
            flat_vals.append(_check_int_leaf(elem, name))
        return tuple(int(s) for s in arr.shape), flat_vals
    finally:
        seen.remove(oid)


def _as_strict_signed_int64_array(
    values: Any,
    name: str,
    *,
    allowed_ndims: tuple[int, ...] = (1,),
) -> np.ndarray:
    """Convert to signed ``int64`` rejecting unsigned/bool/timedelta/MaskedArray/UserList/cycles."""
    if isinstance(values, np.ma.MaskedArray):
        raise TypeError(f"{name} rejects numpy MaskedArray (silent mask stripping forbidden)")
    if isinstance(values, collections.UserList):
        raise TypeError(f"{name} rejects collections.UserList container")

    if isinstance(values, Tensor):
        if values.dtype == torch.bool:
            raise TypeError(f"{name} cannot have bool dtype")
        if values.is_complex() or values.is_floating_point():
            raise TypeError(f"{name} must have signed integer dtype, got {values.dtype}")
        if values.dtype not in _SIGNED_TORCH_INT_DTYPES:
            raise TypeError(
                f"{name} rejects unsigned/non-signed integer torch dtype {values.dtype}"
            )
        arr = values.detach().cpu().to(dtype=torch.int64).numpy()
    elif type(values) is np.ndarray:
        if values.dtype == np.bool_:
            raise TypeError(f"{name} cannot have bool dtype")
        if values.dtype.kind == "m":
            raise TypeError(f"{name} cannot have timedelta64 dtype: {values.dtype}")
        if values.dtype.kind == "M":
            raise TypeError(f"{name} cannot have datetime64 dtype: {values.dtype}")
        if values.dtype.kind == "u":
            raise TypeError(
                f"{name} rejects unsigned integer dtype {values.dtype} (wraparound forbidden)"
            )
        if values.dtype == object:
            shape, flat_vals = _walk_object_ndarray_ints(values, name, set())
            arr = np.asarray(flat_vals, dtype=np.int64).reshape(shape)
        elif values.dtype.kind != "i":
            raise TypeError(f"{name} must have signed integer dtype, got {values.dtype}")
        else:
            arr = values.astype(np.int64, copy=False)
    elif type(values) in (list, tuple):
        shape, flat_vals = _walk_python_int_tree(values, name, set())
        arr = np.asarray(flat_vals, dtype=np.int64).reshape(shape)
    else:
        raise TypeError(
            f"{name} must be a signed integer Tensor, ndarray, list, or tuple; "
            f"got {type(values).__name__}"
        )

    if arr.ndim not in allowed_ndims:
        raise ValueError(f"{name} must have ndim in {allowed_ndims}, got shape {arr.shape}")
    return arr


def _validate_bool_mask_1d(mask: Any, name: str, *, expected_len: int) -> np.ndarray:
    """Strictly validate a 1-D boolean ``Tensor`` or non-masked ``np.ndarray``."""
    if isinstance(mask, np.ma.MaskedArray):
        raise TypeError(f"{name} rejects numpy MaskedArray (silent mask stripping forbidden)")
    if isinstance(mask, collections.UserList):
        raise TypeError(f"{name} rejects collections.UserList container")
    if isinstance(mask, Tensor):
        if mask.dtype != torch.bool:
            raise TypeError(f"{name} must have bool dtype, got {mask.dtype}")
        arr = mask.detach().cpu().numpy()
    elif type(mask) is np.ndarray:
        if mask.dtype != np.bool_:
            raise TypeError(f"{name} must have bool dtype, got {mask.dtype}")
        arr = mask
    else:
        raise TypeError(f"{name} must be a bool Tensor or ndarray, got {type(mask).__name__}")
    if arr.shape != (expected_len,):
        raise ValueError(f"{name} shape {arr.shape} != expected ({expected_len},)")
    return arr


def _check_nested_cycle(obj: Any, seen: set[int]) -> bool:
    """Return True if ``obj`` is or contains a cyclic list/tuple/object-ndarray reference."""
    oid = id(obj)
    if oid in seen:
        return True
    if type(obj) in (list, tuple):
        seen.add(oid)
        try:
            return any(_check_nested_cycle(el, seen) for el in obj)
        finally:
            seen.remove(oid)
    if isinstance(obj, np.ndarray) and obj.dtype == object:
        seen.add(oid)
        try:
            return any(_check_nested_cycle(obj[idx], seen) for idx in np.ndindex(obj.shape))
        finally:
            seen.remove(oid)
    return False


def _as_strict_float64_1d(values: Any, name: str, *, require_finite: bool = True) -> np.ndarray:
    """Convert 1-D continuous float array/tensor to ``float64`` under strict ``#1934`` checks."""
    if isinstance(values, np.ma.MaskedArray):
        raise TypeError(f"{name} rejects numpy MaskedArray")
    if isinstance(values, collections.UserList):
        raise TypeError(f"{name} rejects collections.UserList container")
    if isinstance(values, Tensor):
        assert_strict_ieee_fp32_runtime(
            values, allow_fp64_tensors=True, require_finite=require_finite, require_float=True
        )
        arr = values.detach().cpu().to(dtype=torch.float64).numpy()
    elif type(values) is np.ndarray:
        assert_strict_ieee_fp32_runtime(
            values, allow_fp64_tensors=True, require_finite=require_finite, require_float=True
        )
        arr = values.astype(np.float64, copy=False)
    elif type(values) in (list, tuple):
        if _check_nested_cycle(values, set()):
            raise ValueError(f"{name} contains a cyclic self-referential container")
        out_list: list[float] = []
        for elem in values:
            if isinstance(elem, (collections.UserList, np.ma.MaskedArray)):
                raise TypeError(f"{name} rejects nested {type(elem).__name__}")
            if isinstance(elem, (bool, np.bool_, complex, np.complexfloating, Enum)):
                raise TypeError(f"V15 #1934 violation: {name} rejects {type(elem).__name__}")
            if isinstance(elem, (np.timedelta64, np.datetime64)):
                raise TypeError(f"{name} rejects {type(elem).__name__}")
            if isinstance(elem, np.unsignedinteger):
                raise TypeError(f"{name} rejects unsigned integer {type(elem).__name__}")
            if isinstance(elem, np.floating) and elem.dtype not in _ALLOWED_NP_FLOAT_DTYPES:
                raise TypeError(f"V15 #1934 violation: {name} rejects dtype {elem.dtype}")
            if type(elem) not in (int, float) and not isinstance(
                elem, (np.signedinteger, np.floating)
            ):
                raise TypeError(f"{name} requires real IEEE numbers, got {type(elem).__name__}")
            try:
                fv = float(elem)
            except OverflowError as exc:
                raise ValueError(f"{name} overflows finite IEEE float64") from exc
            if require_finite and not math.isfinite(fv):
                raise ValueError(f"Non-finite value detected in {name}: {elem!r}")
            out_list.append(fv)
        arr = np.asarray(out_list, dtype=np.float64)
    else:
        raise TypeError(
            f"{name} must be an IEEE float Tensor, ndarray, list, or tuple; "
            f"got {type(values).__name__}"
        )
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    return arr


def validate_canonical_family_id(family_id: str) -> Literal["F1", "F2", "F3", "F4", "F5"]:
    """Validate strictly one of the 5 canonical families ``("F1", "F2", "F3", "F4", "F5")``."""
    if type(family_id) is not str:
        raise TypeError(
            f"family_id must be exact str (no subclass or Enum), got {type(family_id).__name__}"
        )
    if family_id not in _CANONICAL_FAMILY_SET:
        raise ValueError(
            f"Unsupported canonical family {family_id!r}; expected strictly one of "
            f"{CANONICAL_FIVE_FAMILIES} (any 6th family is rejected fail-closed)."
        )
    return family_id  # type: ignore[return-value]


def resolve_pretrain_dataset_world(dataset_world: UnifiedDatasetId | str) -> UnifiedDatasetId:
    """Resolve ``V15_1926_HOY`` / ``V15_2000_HOY`` or ``UnifiedDatasetId`` fail-closed."""
    if type(dataset_world) is UnifiedDatasetId:
        return dataset_world
    if type(dataset_world) is not str:
        raise TypeError(
            "dataset_world must be canonical UnifiedDatasetId or exact str, "
            f"got {type(dataset_world).__name__}"
        )
    key = dataset_world.strip()
    if key == DATASET_WORLD_1926:
        return UnifiedDatasetId.DATASET_1926_UNIFIED
    if key == DATASET_WORLD_2000:
        return UnifiedDatasetId.DATASET_2000_UNIFIED
    try:
        return parse_unified_dataset_id(key)
    except ValueError as exc:
        raise ValueError(
            f"Unsupported pre-training dataset world {dataset_world!r}; expected "
            f"{DATASET_WORLD_1926!r}, {DATASET_WORLD_2000!r}, or canonical UnifiedDatasetId."
        ) from exc


def validate_fm8_partition_ids_i64(
    fm8_partition_ids: Any,
    name: str = "fm8_partition_ids",
    *,
    expected_len: int | None = None,
    valid_mask: np.ndarray | Tensor | None = None,
) -> np.ndarray:
    """Validate 1-D ``FM-8`` partition IDs against the 9 legal codes (rejecting all 12 Chimeras)."""
    arr = _as_strict_signed_int64_array(fm8_partition_ids, name, allowed_ndims=(1,))
    if expected_len is not None and arr.shape[0] != expected_len:
        raise ValueError(f"{name} length {arr.shape[0]} != expected {expected_len}")
    vm_np: np.ndarray | None = (
        None
        if valid_mask is None
        else _validate_bool_mask_1d(valid_mask, "valid_mask", expected_len=int(arr.shape[0]))
    )

    for idx in range(arr.shape[0]):
        pid = int(arr[idx])
        is_active = True if vm_np is None else bool(vm_np[idx])
        if pid == INACTIVE_FM8_PARTITION_ID:
            if is_active:
                raise ValueError(
                    f"ILLEGAL_FM8_PARTITION_ID: inactive sentinel -1 on active row {idx} of {name}"
                )
            continue
        if pid not in LEGAL_FM8_PARTITION_IDS:
            kind = "chimera" if pid in ILLEGAL_FM8_CHIMERA_IDS else "unknown"
            raise ValueError(
                f"ILLEGAL_FM8_PARTITION_ID: {name}[{idx}]={pid} ({kind}) not in legal codes "
                f"{sorted(LEGAL_FM8_PARTITION_IDS)}"
            )
    return arr


def validate_mode_a_timestamps_i64(
    timestamps_ns: Any,
    name: str = "timestamps_ns",
    *,
    expected_len: int | None = None,
    allow_pre_1926: bool = False,
    allow_padding: bool = False,
    active_mask: np.ndarray | Tensor | None = None,
) -> np.ndarray:
    """Validate 1-D signed ``int64`` UTC ns timestamps under hard Mode A ``< 2024-01-01Z`` seal.

    ``0 ns`` (``1970-01-01T00:00:00Z``) is valid. ``allow_pre_1926`` MUST be strict ``bool`` and
    lowers the floor from ``1926-01-01Z`` to ``1850-01-01Z`` for historical macro PIT series.
    Hard Mode A seal (``< SEAL_CUTOFF_TS_NS``) runs unconditionally on every non-padding element,
    even when ``active_mask`` is ``False``.
    """
    pre = _require_strict_bool(allow_pre_1926, "allow_pre_1926")
    pad_ok = _require_strict_bool(allow_padding, "allow_padding")
    arr = _as_strict_signed_int64_array(timestamps_ns, name, allowed_ndims=(1,))
    if expected_len is not None and arr.shape[0] != expected_len:
        raise ValueError(f"{name} length {arr.shape[0]} != expected {expected_len}")
    am: np.ndarray | None = None
    if active_mask is not None:
        am = _validate_bool_mask_1d(active_mask, "active_mask", expected_len=int(arr.shape[0]))
    if arr.size == 0:
        return arr

    if bool(np.any(arr == INT64_MIN)):
        raise ValueError(f"{name} contains forbidden INT64_MIN (NaT) sentinel")

    is_pad = arr == PADDING_TS_NS
    if not pad_ok and bool(np.any(is_pad)):
        raise ValueError(f"{name} contains forbidden PADDING_TS_NS ({PADDING_TS_NS}) sentinel")

    if am is not None and bool(np.any(am & is_pad)):
        raise ValueError(f"{name} contains forbidden PADDING_TS_NS on an active row")

    non_pad = arr[~is_pad]
    if non_pad.size == 0:
        return arr

    if bool(np.any(non_pad >= SEAL_CUTOFF_TS_NS)):
        max_ts = int(np.max(non_pad))
        raise SealViolationError(
            f"MODE_A_PRE2024 SEAL VIOLATION: {name}={max_ts} >= "
            f"SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS}, 2024-01-01T00:00:00Z)"
        )

    lo = EARLIEST_PRE_1926_TS_NS if pre else EARLIEST_VALID_TS_NS
    if bool(np.any(non_pad < lo)) or bool(np.any(non_pad >= MAX_VALID_TS_NS)):
        min_ts = int(np.min(non_pad))
        max_ts = int(np.max(non_pad))
        raise ValueError(
            f"{name} range [{min_ts}, {max_ts}] outside valid UTC range [{lo}, {SEAL_CUTOFF_TS_NS})"
        )
    return arr


def validate_era_tags_i8(
    era_tags: Any,
    name: str = "era_tags",
    *,
    allowed_ndims: tuple[int, ...] = (1, 2),
    expected_shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Validate tri-state ``EraTag`` ``{-1, 0, +1}`` BEFORE narrowing to ``int8``.

    - ``+1`` (``EraTag.FRESH``): LIVE active.
    - ``0`` (``EraTag.STALE_PIT``): LIVE active.
    - ``-1`` (``EraTag.ERA_ABSENT``): structurally absent, ``0.000e+00`` loss & grad.
    """
    arr_i64 = _as_strict_signed_int64_array(era_tags, name, allowed_ndims=allowed_ndims)
    if expected_shape is not None and tuple(arr_i64.shape) != expected_shape:
        raise ValueError(f"{name} shape {tuple(arr_i64.shape)} != expected {expected_shape}")
    if arr_i64.size > 0:
        lo = int(np.min(arr_i64))
        hi = int(np.max(arr_i64))
        if lo < ERA_ABSENT or hi > int(EraTag.FRESH):
            raise ValueError(
                f"{name} must contain only tri-state values in {{-1, 0, +1}}; "
                f"got range [{lo}, {hi}] (checked before int8 narrowing)"
            )
    return arr_i64.astype(np.int8, copy=False)


# ---------------------------------------------------------------------------
# Component 1: Canonical 5-Family Pre-Training Registry (F1..F5 ONLY)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FamilyPretrainRecipe:
    """Immutable Stage-1 self-supervised pre-training contract for one canonical family."""

    family_id: Literal["F1", "F2", "F3", "F4", "F5"]
    codename: str
    dataset_worlds: tuple[str, ...]
    supports_encyclopedia_overlays: bool
    jepa_geometry: Literal["euclidean", "so2_geodesic"]
    preserve_unit_norm_so2: bool
    reset_fast_memory_at_era_boundary: bool
    enable_loo_mc_jepa: bool
    enable_router_entropy_regularizer: bool
    contractive_spectral_cap: float | None
    agc_mode: Literal["all", "exclude_f4"]
    agc_excluded_param_patterns: tuple[str, ...]
    allow_euclidean_model_soup: bool
    allow_shrink_perturb: bool
    enable_quantile_crps_head: bool
    enable_b1_oof_distillation: bool
    default_jepa_weight: float
    default_vicreg_var_weight: float
    default_vicreg_cov_weight: float
    default_obs_physics_weight: float
    default_mae_fin_weight: float
    default_family_aux_weight: float
    min_router_entropy_ratio: float
    router_kl_uniform_weight: float
    ema_base_momentum: float
    ema_final_momentum: float
    wsd_warmup_frac: float
    wsd_decay_frac: float
    wsd_min_lr_ratio: float
    return_labels_in_stage1: bool = False


FAMILY_PRETRAIN_RECIPES: Mapping[str, FamilyPretrainRecipe] = MappingProxyType(
    {
        "F1": FamilyPretrainRecipe(
            family_id="F1",
            codename="titans_memory",
            dataset_worlds=(DATASET_WORLD_1926, DATASET_WORLD_2000),
            supports_encyclopedia_overlays=True,
            jepa_geometry="euclidean",
            preserve_unit_norm_so2=False,
            reset_fast_memory_at_era_boundary=True,
            enable_loo_mc_jepa=False,
            enable_router_entropy_regularizer=False,
            contractive_spectral_cap=None,
            agc_mode="all",
            agc_excluded_param_patterns=("aux_residual_out",),
            allow_euclidean_model_soup=True,
            allow_shrink_perturb=True,
            enable_quantile_crps_head=False,
            enable_b1_oof_distillation=False,
            default_jepa_weight=1.0,
            default_vicreg_var_weight=1.0,
            default_vicreg_cov_weight=0.25,
            default_obs_physics_weight=1.0,
            default_mae_fin_weight=0.5,
            default_family_aux_weight=0.05,
            min_router_entropy_ratio=0.0,
            router_kl_uniform_weight=0.0,
            ema_base_momentum=0.996,
            ema_final_momentum=1.0,
            wsd_warmup_frac=0.10,
            wsd_decay_frac=0.20,
            wsd_min_lr_ratio=0.05,
            return_labels_in_stage1=False,
        ),
        "F2": FamilyPretrainRecipe(
            family_id="F2",
            codename="neuro_phase_so2",
            dataset_worlds=(DATASET_WORLD_1926, DATASET_WORLD_2000),
            supports_encyclopedia_overlays=True,
            jepa_geometry="so2_geodesic",
            preserve_unit_norm_so2=True,
            reset_fast_memory_at_era_boundary=False,
            enable_loo_mc_jepa=False,
            enable_router_entropy_regularizer=False,
            contractive_spectral_cap=None,
            agc_mode="all",
            agc_excluded_param_patterns=("aux_residual_out",),
            allow_euclidean_model_soup=False,  # Torus manifold: linear soup collapses norm!
            allow_shrink_perturb=False,  # Torus manifold: shrink-to-zero breaks SO(2)!
            enable_quantile_crps_head=False,
            enable_b1_oof_distillation=False,
            default_jepa_weight=1.0,
            default_vicreg_var_weight=1.0,
            default_vicreg_cov_weight=0.25,
            default_obs_physics_weight=1.0,
            default_mae_fin_weight=0.5,
            default_family_aux_weight=0.03,
            min_router_entropy_ratio=0.0,
            router_kl_uniform_weight=0.0,
            ema_base_momentum=0.996,
            ema_final_momentum=1.0,
            wsd_warmup_frac=0.10,
            wsd_decay_frac=0.20,
            wsd_min_lr_ratio=0.05,
            return_labels_in_stage1=False,
        ),
        "F3": FamilyPretrainRecipe(
            family_id="F3",
            codename="mmarrs_moe_mcjepa",
            dataset_worlds=(DATASET_WORLD_1926, DATASET_WORLD_2000),
            supports_encyclopedia_overlays=True,
            jepa_geometry="euclidean",
            preserve_unit_norm_so2=False,
            reset_fast_memory_at_era_boundary=False,
            enable_loo_mc_jepa=True,
            enable_router_entropy_regularizer=False,
            contractive_spectral_cap=None,
            agc_mode="all",
            agc_excluded_param_patterns=("moe_router", "balance_bias", "aux_residual_out"),
            allow_euclidean_model_soup=False,  # MoE expert permutation symmetry collapse!
            allow_shrink_perturb=True,
            enable_quantile_crps_head=False,
            enable_b1_oof_distillation=False,
            default_jepa_weight=1.0,
            default_vicreg_var_weight=1.0,
            default_vicreg_cov_weight=0.25,
            default_obs_physics_weight=1.0,
            default_mae_fin_weight=0.5,
            default_family_aux_weight=0.75,
            min_router_entropy_ratio=0.0,
            router_kl_uniform_weight=0.0,
            ema_base_momentum=0.996,
            ema_final_momentum=1.0,
            wsd_warmup_frac=0.10,
            wsd_decay_frac=0.20,
            wsd_min_lr_ratio=0.05,
            return_labels_in_stage1=False,
        ),
        "F4": FamilyPretrainRecipe(
            family_id="F4",
            codename="cognitive_tool_router",
            dataset_worlds=(DATASET_WORLD_1926, DATASET_WORLD_2000),
            supports_encyclopedia_overlays=True,
            jepa_geometry="euclidean",
            preserve_unit_norm_so2=False,
            reset_fast_memory_at_era_boundary=False,
            enable_loo_mc_jepa=False,
            enable_router_entropy_regularizer=True,
            contractive_spectral_cap=0.95,
            agc_mode="exclude_f4",
            agc_excluded_param_patterns=(
                "router_",
                "f4_tool_router",
                "tool_router",
                "balance_bias",
                "aux_residual_out",
            ),
            allow_euclidean_model_soup=False,  # Smears discrete Gather->Verify->Repair phases!
            allow_shrink_perturb=True,
            enable_quantile_crps_head=False,
            enable_b1_oof_distillation=False,
            default_jepa_weight=1.0,
            default_vicreg_var_weight=1.0,
            default_vicreg_cov_weight=0.25,
            default_obs_physics_weight=1.0,
            default_mae_fin_weight=0.5,
            default_family_aux_weight=0.25,
            min_router_entropy_ratio=0.45,
            router_kl_uniform_weight=0.20,
            ema_base_momentum=0.996,
            ema_final_momentum=1.0,
            wsd_warmup_frac=0.10,
            wsd_decay_frac=0.20,
            wsd_min_lr_ratio=0.05,
            return_labels_in_stage1=False,
        ),
        "F5": FamilyPretrainRecipe(
            family_id="F5",
            codename="apex_agentic_world",
            dataset_worlds=(DATASET_WORLD_1926, DATASET_WORLD_2000),
            supports_encyclopedia_overlays=True,
            jepa_geometry="euclidean",
            preserve_unit_norm_so2=False,
            reset_fast_memory_at_era_boundary=True,
            enable_loo_mc_jepa=False,
            enable_router_entropy_regularizer=False,
            contractive_spectral_cap=None,
            agc_mode="exclude_f4",
            agc_excluded_param_patterns=(
                "router_",
                "tool_router",
                "balance_bias",
                "aux_residual_out",
            ),
            allow_euclidean_model_soup=False,  # Hybrid rotors + MoE + tool routers!
            allow_shrink_perturb=True,
            enable_quantile_crps_head=True,
            enable_b1_oof_distillation=True,
            default_jepa_weight=1.0,
            default_vicreg_var_weight=1.0,
            default_vicreg_cov_weight=0.25,
            default_obs_physics_weight=1.0,
            default_mae_fin_weight=0.5,
            default_family_aux_weight=1.0,
            min_router_entropy_ratio=0.0,
            router_kl_uniform_weight=0.0,
            ema_base_momentum=0.996,
            ema_final_momentum=1.0,
            wsd_warmup_frac=0.10,
            wsd_decay_frac=0.20,
            wsd_min_lr_ratio=0.05,
            return_labels_in_stage1=False,
        ),
    }
)


def get_family_pretrain_recipe(family_id: str) -> FamilyPretrainRecipe:
    """Return the immutable ``FamilyPretrainRecipe`` for ``family_id`` (``F1..F5`` ONLY)."""
    fid = validate_canonical_family_id(family_id)
    return FAMILY_PRETRAIN_RECIPES[fid]


def get_agc_excluded_param_ids(
    module: nn.Module, *, family_id: str = "F4"
) -> tuple[frozenset[int], tuple[str, ...]]:
    """Return exact ``id(param)`` membership and names excluded from AGC (``P0-TRAIN-7A``)."""
    if not isinstance(module, nn.Module):
        raise TypeError(f"module must be torch.nn.Module, got {type(module).__name__}")
    recipe = get_family_pretrain_recipe(family_id)
    patterns = recipe.agc_excluded_param_patterns
    ids: list[int] = []
    names: list[str] = []
    for pname, param in module.named_parameters():
        if any(pat in pname for pat in patterns):
            ids.append(id(param))
            names.append(pname)
    return frozenset(ids), tuple(names)


# ---------------------------------------------------------------------------
# Numerically Stable FP64 Primitives & Isolated Init Helpers
# ---------------------------------------------------------------------------


def _init_linear_isolated(
    layer: nn.Linear,
    gen: torch.Generator,
    *,
    zero_init: bool = False,
    gain: float = 1.0,
) -> None:
    """Initialize ``nn.Linear`` strictly in FP32 using a private CPU ``torch.Generator``."""
    with torch.no_grad():
        if zero_init:
            layer.weight.zero_()
            if layer.bias is not None:
                layer.bias.zero_()
            return
        fan_in = int(layer.weight.shape[1])
        fan_out = int(layer.weight.shape[0])
        std = float(gain) * math.sqrt(2.0 / float(max(fan_in + fan_out, 1)))
        w = torch.randn(layer.weight.shape, generator=gen, dtype=torch.float32) * std
        layer.weight.copy_(w.to(device=layer.weight.device, dtype=torch.float32))
        if layer.bias is not None:
            layer.bias.zero_()


def _fp64_safe_rmsnorm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    """Overflow-safe per-token RMSNorm accumulated in IEEE FP64 (returns ``float32``)."""
    x64 = x.to(dtype=torch.float64)
    scale = x64.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
    x_s = x64 / scale
    rms_s = torch.sqrt(x_s.pow(2).mean(dim=-1, keepdim=True) + (float(eps) / (scale * scale)))
    out64 = (x_s / rms_s) * weight.to(device=x.device, dtype=torch.float64)
    return out64.to(dtype=torch.float32)


def _masked_huber_fp64(
    pred: Tensor,
    target: Tensor,
    active_mask: Tensor,
    *,
    delta: float = 1.0,
) -> tuple[Tensor, int]:
    """Compute masked FP64 Huber loss strictly on ``active_mask`` with zero NaN-grad leakage."""
    d_val = _require_finite_float(delta, "delta", min_value=0.0, strict_min=True)
    p64 = pred.to(dtype=torch.float64)
    t64 = target.to(dtype=torch.float64)
    am = active_mask.to(device=p64.device, dtype=torch.bool)
    n_active = int(am.sum().item())
    if n_active == 0:
        return (p64 * 0.0).sum(), 0
    zeros = torch.zeros_like(p64)
    p_safe = torch.where(am, p64, zeros)
    t_safe = torch.where(am, t64, zeros)
    diff = (p_safe - t_safe).abs()
    elem = torch.where(diff <= d_val, 0.5 * diff * diff, d_val * (diff - 0.5 * d_val))
    masked_elem = torch.where(am, elem, zeros)
    return masked_elem.sum() / float(n_active), n_active


# ---------------------------------------------------------------------------
# Family F1: Era-Boundary Memory Reset Helpers
# ---------------------------------------------------------------------------


def detect_era_boundary_resets(
    session_ts_ns: Any,
    fm8_partition_ids: Any,
    *,
    era_boundaries_ts_ns: Sequence[int] = ERA_BOUNDARY_TS_NS,
    explicit_reset_mask: Tensor | np.ndarray | None = None,
    allow_pre_1926: bool = False,
) -> Tensor:
    """Detect per-row era-boundary transitions strictly within each ``FM-8`` partition.

    For each ``FM-8`` partition independently, a row triggers a reset whenever its timestamp
    crosses into a strictly different historical era bucket from the immediately preceding row
    in that same partition, OR when ``explicit_reset_mask[i]`` is ``True``.
    """
    ts_np = validate_mode_a_timestamps_i64(
        session_ts_ns, "session_ts_ns", allow_pre_1926=allow_pre_1926
    )
    pids_np = validate_fm8_partition_ids_i64(
        fm8_partition_ids, "fm8_partition_ids", expected_len=ts_np.shape[0]
    )
    bounds_sorted = np.sort(
        np.asarray(
            [_require_strict_int(b, "era_boundary") for b in era_boundaries_ts_ns], dtype=np.int64
        )
    )
    n = ts_np.shape[0]
    resets = np.zeros((n,), dtype=np.bool_)
    if n > 0 and bounds_sorted.size > 0:
        era_buckets = np.searchsorted(bounds_sorted, ts_np, side="right")
        last_bucket_by_pid: dict[int, int] = {}
        for i in range(n):
            pid = int(pids_np[i])
            bkt = int(era_buckets[i])
            prev = last_bucket_by_pid.get(pid)
            if prev is not None and bkt != prev:
                resets[i] = True
            last_bucket_by_pid[pid] = bkt

    if explicit_reset_mask is not None:
        em_np = _validate_bool_mask_1d(explicit_reset_mask, "explicit_reset_mask", expected_len=n)
        resets |= em_np

    dev = session_ts_ns.device if isinstance(session_ts_ns, Tensor) else torch.device("cpu")
    return torch.from_numpy(resets).to(device=dev)


def apply_f1_era_boundary_memory_reset(
    memory_state: Tensor,
    session_ts_ns: Any,
    fm8_partition_ids: Any,
    *,
    era_boundaries_ts_ns: Sequence[int] = ERA_BOUNDARY_TS_NS,
    explicit_reset_mask: Tensor | np.ndarray | None = None,
    allow_pre_1926: bool = False,
) -> tuple[Tensor, Tensor]:
    """Zero ``F1`` fast-memory rows at every detected ``FM-8``-local era boundary."""
    _require_tensor(memory_state, "memory_state")
    assert_strict_ieee_fp32_runtime(
        memory_state, device=memory_state.device, allow_fp64_tensors=True
    )
    if memory_state.ndim < 2:
        raise ValueError(f"memory_state must have shape (N, ...), got {tuple(memory_state.shape)}")
    mask = detect_era_boundary_resets(
        session_ts_ns,
        fm8_partition_ids,
        era_boundaries_ts_ns=era_boundaries_ts_ns,
        explicit_reset_mask=explicit_reset_mask,
        allow_pre_1926=allow_pre_1926,
    ).to(device=memory_state.device)
    if int(mask.shape[0]) != int(memory_state.shape[0]):
        raise ValueError(
            f"memory_state leading dim {memory_state.shape[0]} != session_ts_ns len {mask.shape[0]}"
        )
    view_shape = (int(mask.shape[0]),) + (1,) * (memory_state.ndim - 1)
    cleared = torch.where(mask.view(view_shape), torch.zeros_like(memory_state), memory_state)
    return _guard_autograd_fp32(
        cleared, allow_fp64_grad=(memory_state.dtype == torch.float64)
    ), mask


# ---------------------------------------------------------------------------
# Family F2: Unitary SO(2) Real-Pair Geodesic Projection, SLERP & Loss
# ---------------------------------------------------------------------------


def _so2_tiny_threshold(dtype: torch.dtype) -> float:
    """Return conservative subnormal threshold below which pairs map cleanly to ``(1, 0)``."""
    return 1e-36 if dtype == torch.float32 else 1e-305


_SO2_GRAD_RADIUS_FLOOR: float = 1e-12


def _normalize_so2_pairs_with_scale_fp64(
    pairs64: Tensor,
    *,
    orig_dtype: torch.dtype = torch.float64,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Overflow- and subnormal-safe FP64 projection of ``(..., K, 2)`` real pairs onto ``S^1``.

    Returns ``(unit, r_scaled, safe_scale, is_degen)`` keeping ``r_scaled`` (``[1, sqrt(2)]``)
    and ``safe_scale`` separate so ``r_scaled * safe_scale`` can never overflow ``DBL_MAX``.
    """
    tiny_thr = _so2_tiny_threshold(orig_dtype)
    scale = pairs64.abs().amax(dim=-1, keepdim=True)
    is_degen = scale < tiny_thr
    safe_scale = torch.where(is_degen, torch.ones_like(scale), scale)
    scaled = pairs64 / safe_scale
    sq_sum = scaled.pow(2).sum(dim=-1, keepdim=True)
    safe_sq = torch.where(is_degen, torch.ones_like(sq_sum), sq_sum)
    r_scaled = torch.sqrt(safe_sq)
    unit_nz = scaled / r_scaled
    e0 = torch.zeros_like(pairs64)
    e0[..., 0] = 1.0
    unit = torch.where(is_degen, e0, unit_nz)
    return unit, r_scaled, safe_scale, is_degen


def _safe_divide_so2_radius_fp64(
    numer: Tensor,
    r_scaled: Tensor,
    safe_scale: Tensor,
    is_degen: Tensor,
    *,
    orig_dtype: torch.dtype,
) -> Tensor:
    """Compute ``numer / (r_scaled * safe_scale)`` without subnormal ``1/r`` or cast overflow."""
    # Exact analytical division for all pairs with radius >= _SO2_GRAD_RADIUS_FLOOR (1e-12);
    # bounded smooth division for tiny normal pairs; exact 0.0 for subnormals / exact zero.
    eff_scale = safe_scale.clamp(min=_SO2_GRAD_RADIUS_FLOOR)
    ratio = (numer / r_scaled) / eff_scale
    ratio = torch.where(is_degen, torch.zeros_like(ratio), ratio)
    max_val = float(torch.finfo(orig_dtype).max) * 0.5
    return ratio.clamp(min=-max_val, max=max_val)


class _ProjectSO2UnitPairsFn(torch.autograd.Function):
    """Differentiable subnormal- & overflow-safe ``SO(2)`` projection onto ``(S^1)^K`` in FP64."""

    @staticmethod
    def forward(ctx: Any, pairs_raw: Tensor) -> Tensor:
        assert_strict_ieee_fp32_runtime(pairs_raw, device=pairs_raw.device, allow_fp64_tensors=True)
        p64 = pairs_raw.to(dtype=torch.float64)
        unit, r_scaled, safe_scale, is_degen = _normalize_so2_pairs_with_scale_fp64(
            p64, orig_dtype=pairs_raw.dtype
        )
        ctx.save_for_backward(unit, r_scaled, safe_scale, is_degen)
        ctx.orig_dtype = pairs_raw.dtype
        return unit

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> Tensor:
        _require_tensor(grad_out, "grad_out")
        assert_strict_ieee_fp32_runtime(grad_out, device=grad_out.device, allow_fp64_tensors=True)
        unit, r_scaled, safe_scale, is_degen = ctx.saved_tensors
        go64 = grad_out.to(dtype=torch.float64)
        u_perp = torch.stack([-unit[..., 1], unit[..., 0]], dim=-1)
        proj = (go64 * u_perp).sum(dim=-1, keepdim=True)
        scaled_proj = _safe_divide_so2_radius_fp64(
            proj, r_scaled, safe_scale, is_degen, orig_dtype=ctx.orig_dtype
        )
        return (scaled_proj * u_perp).to(dtype=ctx.orig_dtype)


def project_so2_unit_pairs_fp64(x: Tensor) -> Tensor:
    """Project pure-IEEE real-pair embeddings ``(..., 2*K)`` onto ``(S^1)^K`` in FP64.

    Zero and subnormal pairs deterministically map to canonical unit vector ``(1.0, 0.0)``
    with strictly finite gradient (zero ``±Inf``/``NaN`` across ``0..DBL_MAX``).
    Returns ``torch.float64`` of the same shape, guarded for ``#1934`` inside ``.backward()``.
    """
    if not isinstance(x, Tensor):
        raise TypeError(f"x must be torch.Tensor, got {type(x).__name__}")
    assert_strict_ieee_fp32_runtime(x, device=x.device, allow_fp64_tensors=True)
    if x.ndim < 1 or int(x.shape[-1]) < 2 or int(x.shape[-1]) % 2 != 0:
        raise ValueError(
            f"SO(2) real-pair embedding last dim must be even and >= 2, got {tuple(x.shape)}"
        )
    pairs = x.reshape(*x.shape[:-1], int(x.shape[-1]) // 2, 2)
    unit: Tensor = _ProjectSO2UnitPairsFn.apply(pairs)
    return _guard_autograd_fp32(unit.reshape(x.shape), allow_fp64_grad=True)


def so2_geodesic_midpoint_fp64(u: Tensor, v: Tensor, t: float = 0.5) -> Tensor:
    """Geodesic ``SO(2)`` interpolation along ``(S^1)^K`` with ZERO midpoint collapse at ``pi``.

    Linear averaging ``0.5 * (u + v)`` collapses to norm ``0.0`` when ``Delta_theta == pi``.
    This rotates ``u`` along the shortest geodesic arc toward ``v`` by angle ``t * Delta_theta``
    (choosing canonical counter-clockwise ``+pi`` at exact antipodal points) and re-projects to
    exact unit norm ``|z| == 1.0`` in FP64.
    """
    _require_tensor(u, "u")
    _require_tensor(v, "v")
    assert_strict_ieee_fp32_runtime(u, v, device=u.device, allow_fp64_tensors=True)
    t_val = _require_finite_float(t, "t", min_value=0.0, max_value=1.0)
    if tuple(u.shape) != tuple(v.shape):
        raise ValueError(f"u shape {tuple(u.shape)} != v shape {tuple(v.shape)}")
    u_unit = project_so2_unit_pairs_fp64(u).reshape(*u.shape[:-1], int(u.shape[-1]) // 2, 2)
    v_unit = project_so2_unit_pairs_fp64(v).reshape(*v.shape[:-1], int(v.shape[-1]) // 2, 2)
    uc, us = u_unit[..., 0], u_unit[..., 1]
    vc, vs = v_unit[..., 0], v_unit[..., 1]
    cos_d = (uc * vc + us * vs).clamp(-1.0, 1.0)
    sin_d = vs * uc - vc * us
    antipodal = (cos_d <= -1.0 + _SO2_ANTIPODAL_EPS) & (sin_d.abs() <= _SO2_ANTIPODAL_EPS)
    delta = torch.where(antipodal, torch.full_like(cos_d, math.pi), torch.atan2(sin_d, cos_d))
    alpha = t_val * delta
    ca = torch.cos(alpha)
    sa = torch.sin(alpha)
    out_c = uc * ca - us * sa
    out_s = us * ca + uc * sa
    out_pairs = torch.stack([out_c, out_s], dim=-1)
    renorm, _, _, _ = _normalize_so2_pairs_with_scale_fp64(out_pairs, orig_dtype=torch.float64)
    return _guard_autograd_fp32(renorm.reshape(u.shape), allow_fp64_grad=True)


def so2_geodesic_ema_update_fp64(ema: Tensor, online: Tensor, momentum: float) -> Tensor:
    """Update unitary ``SO(2)`` EMA pairs via exact geodesic rotation ``t = 1 - momentum``."""
    _require_tensor(ema, "ema")
    _require_tensor(online, "online")
    m = _require_finite_float(momentum, "momentum", min_value=0.0, max_value=1.0)
    return so2_geodesic_midpoint_fp64(ema, online, t=1.0 - m)


class _SO2GeodesicCosLossFn(torch.autograd.Function):
    """Exact ``1 - cos(theta_u - theta_v)`` loss with antipodal escape & subnormal safety."""

    @staticmethod
    def forward(ctx: Any, u_raw: Tensor, v_raw: Tensor) -> Tensor:
        assert_strict_ieee_fp32_runtime(u_raw, v_raw, device=u_raw.device, allow_fp64_tensors=True)
        u64 = u_raw.to(dtype=torch.float64)
        v64 = v_raw.to(dtype=torch.float64)
        u, rs_u, sc_u, is_z_u = _normalize_so2_pairs_with_scale_fp64(u64, orig_dtype=u_raw.dtype)
        v, rs_v, sc_v, is_z_v = _normalize_so2_pairs_with_scale_fp64(v64, orig_dtype=v_raw.dtype)
        cos_d = (u[..., 0] * v[..., 0] + u[..., 1] * v[..., 1]).clamp(-1.0, 1.0)
        sin_d = u[..., 1] * v[..., 0] - u[..., 0] * v[..., 1]
        loss_elem = (1.0 - cos_d).clamp(0.0, 2.0)
        ctx.save_for_backward(u, v, rs_u, sc_u, is_z_u, rs_v, sc_v, is_z_v, cos_d, sin_d)
        ctx.u_dtype = u_raw.dtype
        ctx.v_dtype = v_raw.dtype
        return loss_elem

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, Tensor | None]:
        _require_tensor(grad_out, "grad_out")
        assert_strict_ieee_fp32_runtime(grad_out, device=grad_out.device, allow_fp64_tensors=True)
        u, v, rs_u, sc_u, is_z_u, rs_v, sc_v, is_z_v, cos_d, sin_d = ctx.saved_tensors
        go64 = grad_out.to(dtype=torch.float64)
        antipodal = (cos_d <= -1.0 + _SO2_ANTIPODAL_EPS) & (sin_d.abs() <= _SO2_ANTIPODAL_EPS)
        # Exact Riemannian derivative sin(theta_u - theta_v) everywhere off antipode;
        # deterministic canonical +1.0 tangent kick at exact unstable maximum Delta_theta == pi.
        g_theta = torch.where(antipodal, torch.ones_like(sin_d), sin_d)

        grad_u: Tensor | None = None
        grad_v: Tensor | None = None
        if ctx.needs_input_grad[0]:
            numer_u = (go64 * g_theta).unsqueeze(-1)
            mag_u = _safe_divide_so2_radius_fp64(
                numer_u, rs_u, sc_u, is_z_u, orig_dtype=ctx.u_dtype
            )
            u_perp = torch.stack([-u[..., 1], u[..., 0]], dim=-1)
            grad_u = (mag_u * u_perp).to(dtype=ctx.u_dtype)
        if ctx.needs_input_grad[1]:
            numer_v = -(go64 * g_theta).unsqueeze(-1)
            mag_v = _safe_divide_so2_radius_fp64(
                numer_v, rs_v, sc_v, is_z_v, orig_dtype=ctx.v_dtype
            )
            v_perp = torch.stack([-v[..., 1], v[..., 0]], dim=-1)
            grad_v = (mag_v * v_perp).to(dtype=ctx.v_dtype)
        return grad_u, grad_v


def so2_geodesic_angular_loss_fp64(
    pred_pairs: Tensor,
    target_pairs: Tensor,
    *,
    active_mask: Tensor | None = None,
) -> Tensor:
    """Compute unitary ``SO(2)`` geodesic loss ``mean(1 - cos(theta_p - theta_t))`` in FP64."""
    if not isinstance(pred_pairs, Tensor) or not isinstance(target_pairs, Tensor):
        raise TypeError("pred_pairs and target_pairs must be torch.Tensor")
    assert_strict_ieee_fp32_runtime(
        pred_pairs, target_pairs, device=pred_pairs.device, allow_fp64_tensors=True
    )
    if tuple(pred_pairs.shape) != tuple(target_pairs.shape):
        raise ValueError(
            f"pred_pairs shape {tuple(pred_pairs.shape)} != "
            f"target_pairs shape {tuple(target_pairs.shape)}"
        )
    if pred_pairs.ndim < 1 or int(pred_pairs.shape[-1]) < 2 or int(pred_pairs.shape[-1]) % 2 != 0:
        raise ValueError(f"SO(2) last dim must be even and >= 2, got {tuple(pred_pairs.shape)}")
    n_pairs = int(pred_pairs.shape[-1]) // 2
    p_view = pred_pairs.reshape(*pred_pairs.shape[:-1], n_pairs, 2)
    t_view = target_pairs.reshape(*target_pairs.shape[:-1], n_pairs, 2)
    elem_loss: Tensor = _SO2GeodesicCosLossFn.apply(p_view, t_view)  # (..., K) fp64

    if active_mask is None:
        if elem_loss.numel() == 0:
            zero_e = (elem_loss * 0.0).sum()
            return _guard_autograd_fp32(zero_e, allow_fp64_grad=True)
        return _guard_autograd_fp32(elem_loss.mean(), allow_fp64_grad=True)

    if not isinstance(active_mask, Tensor) or active_mask.dtype != torch.bool:
        raise TypeError("active_mask must be a boolean torch.Tensor")
    am = active_mask.to(device=elem_loss.device)
    if tuple(am.shape) == tuple(pred_pairs.shape[:-1]):
        am = am.unsqueeze(-1).expand_as(elem_loss)
    elif tuple(am.shape) != tuple(elem_loss.shape):
        raise ValueError(
            f"active_mask shape {tuple(am.shape)} incompatible with pair loss shape "
            f"{tuple(elem_loss.shape)}"
        )
    n_active = int(am.sum().item())
    if n_active == 0:
        zero_m = (elem_loss * 0.0).sum()
        return _guard_autograd_fp32(zero_m, allow_fp64_grad=True)
    out = torch.where(am, elem_loss, torch.zeros_like(elem_loss)).sum() / float(n_active)
    return _guard_autograd_fp32(out, allow_fp64_grad=True)


# ---------------------------------------------------------------------------
# Family F3: FM-8-Isolated & Timestamp-Scoped O(N * D) Leave-One-Out MC-JEPA
# ---------------------------------------------------------------------------


def loo_mc_jepa_factor_loss_fp64(
    latents: Tensor,
    target_latents: Tensor,
    *,
    fm8_partition_ids: Any,
    session_ts_ns: Any | None = None,
    active_mask: Tensor | None = None,
    self_proj: nn.Module | None = None,
    factor_proj: nn.Module | None = None,
    huber_delta: float = 1.0,
    allow_pre_1926: bool = False,
    return_centroids: bool = False,
) -> tuple[dict[int, Tensor], int] | tuple[dict[int, Tensor], Tensor, int]:
    """Compute ``FM-8``-isolated, timestamp-scoped ``O(N * D)`` Leave-One-Out ``MC-JEPA`` loss.

    Within each ``(fm8_partition_id, session_ts_ns)`` contemporaneous snapshot of size ``N_g >= 2``,
    computes the median-anchored FP64 leave-one-out centroid via exclusive prefix + suffix
    ``cumsum`` (``c_{-i} = a + (prefix_excl[i] + suffix_excl[i]) / (N_g - 1)``), never adding
    ``z_i`` into ``c_{-i}`` — preventing extreme-outlier self-subtraction cancellation and
    guaranteeing structural ``0.000e+00`` self-gradient, ``0.000e+00`` cross-market bleed, and
    ``0.000e+00`` future-session bleed in strict ``O(N * D)`` time (zero ``N x N`` matrices).
    """
    _require_tensor(latents, "latents")
    _require_tensor(target_latents, "target_latents")
    ret_cents = _require_strict_bool(return_centroids, "return_centroids")
    assert_strict_ieee_fp32_runtime(
        latents, target_latents, device=latents.device, allow_fp64_tensors=True
    )
    if self_proj is not None:
        assert_strict_ieee_fp32_runtime(module=self_proj, device=latents.device)
    if factor_proj is not None:
        assert_strict_ieee_fp32_runtime(module=factor_proj, device=latents.device)
    if latents.ndim != 2 or tuple(latents.shape) != tuple(target_latents.shape):
        raise ValueError(
            f"latents and target_latents must be matching 2-D [N, D], got "
            f"{tuple(latents.shape)} vs {tuple(target_latents.shape)}"
        )
    n, d = int(latents.shape[0]), int(latents.shape[1])
    am_np: np.ndarray | None = None
    if active_mask is not None:
        if not isinstance(active_mask, Tensor) or active_mask.dtype != torch.bool:
            raise TypeError("active_mask must be a boolean torch.Tensor")
        if tuple(active_mask.shape) != (n,):
            raise ValueError(f"active_mask shape {tuple(active_mask.shape)} != ({n},)")
        am_np = active_mask.detach().cpu().numpy()

    pids_np = validate_fm8_partition_ids_i64(
        fm8_partition_ids, "fm8_partition_ids", expected_len=n, valid_mask=am_np
    )
    if session_ts_ns is not None:
        ts_np = validate_mode_a_timestamps_i64(
            session_ts_ns,
            "session_ts_ns",
            expected_len=n,
            allow_pre_1926=allow_pre_1926,
            allow_padding=(am_np is not None),
            active_mask=am_np,
        )
    else:
        ts_np = np.zeros((n,), dtype=np.int64)

    z64 = latents.to(dtype=torch.float64)
    tgt64 = target_latents.detach().to(dtype=torch.float64)
    centroids_full = torch.zeros((n, d), dtype=torch.float64, device=latents.device)

    groups_by_pid: dict[int, dict[int, list[int]]] = {}
    for row_i in range(n):
        if am_np is not None and not bool(am_np[row_i]):
            continue
        pid = int(pids_np[row_i])
        if pid == INACTIVE_FM8_PARTITION_ID:
            continue
        ts_val = int(ts_np[row_i])
        groups_by_pid.setdefault(pid, {}).setdefault(ts_val, []).append(row_i)

    loss_by_pid: dict[int, Tensor] = {}
    total_active_rows = 0
    d_val = _require_finite_float(huber_delta, "huber_delta", min_value=0.0, strict_min=True)

    for pid in sorted(groups_by_pid.keys()):
        part_elem_losses: list[Tensor] = []
        part_count = 0
        for ts_val in sorted(groups_by_pid[pid].keys()):
            rows = groups_by_pid[pid][ts_val]
            ng = len(rows)
            if ng < 2:
                continue
            idx_t = torch.tensor(rows, dtype=torch.long, device=latents.device)
            zg = z64.index_select(0, idx_t)
            # Median-anchored O(N_g * D) exclusive prefix+suffix sum: never adds z_i to c_{-i},
            # preventing 1e16 outlier self-subtraction cancellation & guaranteeing dc_i/dz_i == 0!
            anchor = zg.median(dim=0, keepdim=True).values.detach()
            shifted = zg - anchor
            zero_row = torch.zeros((1, d), dtype=torch.float64, device=latents.device)
            prefix_excl = torch.cat([zero_row, torch.cumsum(shifted[:-1], dim=0)], dim=0)
            suffix_excl = torch.cat(
                [torch.cumsum(shifted[1:].flip(0), dim=0).flip(0), zero_row], dim=0
            )
            cg = anchor + (prefix_excl + suffix_excl) / float(ng - 1)
            if ret_cents:
                centroids_full = centroids_full.index_copy(0, idx_t, cg)
            sp_64: Tensor | None = None
            if self_proj is not None:
                sp_out = _require_tensor(self_proj(zg.to(dtype=torch.float32)), "self_proj(zg)")
                assert_strict_ieee_fp32_runtime(
                    sp_out, device=latents.device, allow_fp64_tensors=True
                )
                if tuple(sp_out.shape) != (ng, d):
                    raise ValueError(
                        f"self_proj output shape {tuple(sp_out.shape)} != expected ({ng}, {d})"
                    )
                sp_64 = sp_out.to(dtype=torch.float64)
            fp_64: Tensor | None = None
            if factor_proj is not None:
                fp_out = _require_tensor(factor_proj(cg.to(dtype=torch.float32)), "factor_proj(cg)")
                assert_strict_ieee_fp32_runtime(
                    fp_out, device=latents.device, allow_fp64_tensors=True
                )
                if tuple(fp_out.shape) != (ng, d):
                    raise ValueError(
                        f"factor_proj output shape {tuple(fp_out.shape)} != expected ({ng}, {d})"
                    )
                fp_64 = fp_out.to(dtype=torch.float64)
            if sp_64 is not None and fp_64 is not None:
                pred_g = sp_64 + fp_64
            elif sp_64 is not None:
                pred_g = sp_64 + cg
            elif fp_64 is not None:
                pred_g = fp_64
            else:
                pred_g = cg
            tg = tgt64.index_select(0, idx_t)
            diff = (pred_g - tg).abs()
            hub = torch.where(diff <= d_val, 0.5 * diff * diff, d_val * (diff - 0.5 * d_val))
            part_elem_losses.append(hub.mean(dim=-1))  # (ng,)
            part_count += ng
        if part_count > 0:
            loss_by_pid[pid] = _guard_autograd_fp32(
                torch.cat(part_elem_losses, dim=0).mean(), allow_fp64_grad=True
            )
            total_active_rows += part_count
        else:
            loss_by_pid[pid] = _guard_autograd_fp32((z64 * 0.0).sum(), allow_fp64_grad=True)

    if ret_cents:
        return (
            loss_by_pid,
            _guard_autograd_fp32(centroids_full, allow_fp64_grad=True),
            total_active_rows,
        )
    return loss_by_pid, total_active_rows


# ---------------------------------------------------------------------------
# Family F4: Router-Entropy-Preserving KL & Contractive Spectral Penalty
# ---------------------------------------------------------------------------


def router_entropy_kl_loss_fp64(
    router_logits: Tensor,
    *,
    fm8_partition_ids: Any,
    active_mask: Tensor | None = None,
    min_entropy_ratio: float = 0.45,
    kl_tolerance: float = 0.0,
    kl_weight: float = 1.0,
    hinge_weight: float = 1.0,
) -> tuple[dict[int, Tensor], dict[int, float]]:
    """Compute per-``FM-8`` lower-bounded KL-to-uniform + entropy-floor hinge loss in FP64."""
    _require_tensor(router_logits, "router_logits")
    assert_strict_ieee_fp32_runtime(
        router_logits, device=router_logits.device, allow_fp64_tensors=True
    )
    if router_logits.ndim != 2 or int(router_logits.shape[1]) < 2:
        raise ValueError(
            f"router_logits must have shape [N, K] with K >= 2, got {tuple(router_logits.shape)}"
        )
    min_ent = _require_finite_float(
        min_entropy_ratio, "min_entropy_ratio", min_value=0.0, max_value=1.0
    )
    kl_tol = _require_finite_float(kl_tolerance, "kl_tolerance", min_value=0.0)
    w_kl = _require_finite_float(kl_weight, "kl_weight", min_value=0.0)
    w_h = _require_finite_float(hinge_weight, "hinge_weight", min_value=0.0)

    n, k = int(router_logits.shape[0]), int(router_logits.shape[1])
    am_np: np.ndarray | None = None
    if active_mask is not None:
        if not isinstance(active_mask, Tensor) or active_mask.dtype != torch.bool:
            raise TypeError("active_mask must be a boolean torch.Tensor")
        if tuple(active_mask.shape) != (n,):
            raise ValueError(f"active_mask shape {tuple(active_mask.shape)} != ({n},)")
        am_np = active_mask.detach().cpu().numpy()

    pids_np = validate_fm8_partition_ids_i64(
        fm8_partition_ids, "fm8_partition_ids", expected_len=n, valid_mask=am_np
    )
    logits64 = router_logits.to(dtype=torch.float64)
    log_k = math.log(float(k))
    eps = 1e-15

    rows_by_pid: dict[int, list[int]] = {}
    for i in range(n):
        if am_np is not None and not bool(am_np[i]):
            continue
        pid = int(pids_np[i])
        if pid != INACTIVE_FM8_PARTITION_ID:
            rows_by_pid.setdefault(pid, []).append(i)

    losses: dict[int, Tensor] = {}
    entropies: dict[int, float] = {}
    for pid in sorted(rows_by_pid.keys()):
        idx_t = torch.tensor(rows_by_pid[pid], dtype=torch.long, device=router_logits.device)
        lp = torch.log_softmax(logits64.index_select(0, idx_t), dim=-1)
        probs = torch.exp(lp)
        p_bar = probs.mean(dim=0)
        p_safe = p_bar.clamp(min=eps)
        entropy = -(p_bar * torch.log(p_safe)).sum()
        kl_unif = (log_k - entropy).clamp(min=0.0)
        h_norm = (entropy / log_k).clamp(0.0, 1.0)
        kl_term = torch.relu(kl_unif - kl_tol)
        hinge_term = torch.relu(
            torch.tensor(min_ent, dtype=torch.float64, device=p_bar.device) - h_norm
        ).pow(2)
        losses[pid] = _guard_autograd_fp32(w_kl * kl_term + w_h * hinge_term, allow_fp64_grad=True)
        entropies[pid] = float(h_norm.detach().item())
    return losses, entropies


def contractive_spectral_penalty_fp64(
    weight: Tensor, *, spectral_cap: float = 0.95
) -> tuple[Tensor, float]:
    """Compute exact FP64 Lipschitz spectral-norm penalty ``relu(sigma_max(W) - cap)^2``."""
    _require_tensor(weight, "weight")
    assert_strict_ieee_fp32_runtime(weight, device=weight.device, allow_fp64_tensors=True)
    if weight.ndim != 2 or weight.numel() == 0:
        raise ValueError(f"weight must be a non-empty 2-D matrix, got {tuple(weight.shape)}")
    cap = _require_finite_float(spectral_cap, "spectral_cap", min_value=0.0, strict_min=True)
    w64 = weight.to(dtype=torch.float64)
    scale = w64.abs().amax().detach().clamp(min=1.0)
    sigma_max = torch.linalg.matrix_norm(w64 / scale, ord=2) * scale
    excess = torch.relu(sigma_max - cap)
    return _guard_autograd_fp32(excess.pow(2), allow_fp64_grad=True), float(
        sigma_max.detach().item()
    )


# ---------------------------------------------------------------------------
# Family F5: 19-Quantile CRPS/Pinball & Strictly-Matured B1 OOF Distillation
# ---------------------------------------------------------------------------


def quantile_crps_pinball_loss_fp64(
    quantiles: Tensor,
    targets: Tensor,
    *,
    fm8_partition_ids: Any,
    era_tags: Any | None = None,
    row_valid_mask: Tensor | None = None,
) -> tuple[dict[int, Tensor], int]:
    """Compute per-``FM-8`` strictly proper 19Q ``CRPS``/pinball loss in FP64.

    Masked strictly by ``EraTag >= 0`` (``FRESH +1`` and ``STALE_PIT 0`` LIVE; ``ERA_ABSENT -1``
    literal ``0.000e+00`` loss & grad even if ``targets`` carries ``NaN``/``Inf`` on absent cells).
    """
    _require_tensor(quantiles, "quantiles")
    _require_tensor(targets, "targets")
    assert_strict_ieee_fp32_runtime(
        quantiles, device=quantiles.device, allow_fp64_tensors=True, require_finite=True
    )
    assert_strict_ieee_fp32_runtime(
        targets, device=targets.device, allow_fp64_tensors=True, require_finite=False
    )
    if quantiles.ndim != 3 or int(quantiles.shape[2]) != _NUM_CANONICAL_19Q:
        raise ValueError(
            f"quantiles must have shape [N, H, {_NUM_CANONICAL_19Q}], got {tuple(quantiles.shape)}"
        )
    n, h, _ = (int(quantiles.shape[0]), int(quantiles.shape[1]), int(quantiles.shape[2]))
    if tuple(targets.shape) != (n, h):
        raise ValueError(f"targets shape {tuple(targets.shape)} != ({n}, {h})")

    rv_np: np.ndarray | None = None
    if row_valid_mask is not None:
        if not isinstance(row_valid_mask, Tensor) or row_valid_mask.dtype != torch.bool:
            raise TypeError("row_valid_mask must be a boolean torch.Tensor")
        if tuple(row_valid_mask.shape) != (n,):
            raise ValueError(f"row_valid_mask shape {tuple(row_valid_mask.shape)} != ({n},)")
        rv_np = row_valid_mask.detach().cpu().numpy()

    pids_np = validate_fm8_partition_ids_i64(
        fm8_partition_ids, "fm8_partition_ids", expected_len=n, valid_mask=rv_np
    )
    if era_tags is not None:
        era_np = validate_era_tags_i8(
            era_tags, "era_tags", allowed_ndims=(2,), expected_shape=(n, h)
        )
        act_2d = torch.from_numpy(era_np >= 0).to(device=quantiles.device)
    else:
        act_2d = torch.ones((n, h), dtype=torch.bool, device=quantiles.device)
    if row_valid_mask is not None:
        act_2d = act_2d & row_valid_mask.to(device=quantiles.device).unsqueeze(-1)

    t64_raw = targets.to(dtype=torch.float64)
    if bool((act_2d & (~torch.isfinite(t64_raw))).any().item()):
        raise ValueError("Non-finite active target values detected in quantile_crps_pinball_loss")

    taus = torch.tensor(CANONICAL_19Q_TAUS, dtype=torch.float64, device=quantiles.device).view(
        1, 1, _NUM_CANONICAL_19Q
    )
    w_raw = torch.tensor(CANONICAL_19Q_WEIGHTS, dtype=torch.float64, device=quantiles.device)
    weights = (w_raw / w_raw.sum()).view(1, 1, _NUM_CANONICAL_19Q)

    q64 = quantiles.to(dtype=torch.float64)
    t_safe = torch.where(act_2d, t64_raw, torch.zeros_like(t64_raw))

    rows_by_pid: dict[int, list[int]] = {}
    for i in range(n):
        if rv_np is not None and not bool(rv_np[i]):
            continue
        pid = int(pids_np[i])
        if pid != INACTIVE_FM8_PARTITION_ID:
            rows_by_pid.setdefault(pid, []).append(i)

    losses: dict[int, Tensor] = {}
    total_active = 0
    for pid in sorted(rows_by_pid.keys()):
        idx_t = torch.tensor(rows_by_pid[pid], dtype=torch.long, device=quantiles.device)
        am_p = act_2d.index_select(0, idx_t)
        cnt = int(am_p.sum().item())
        qp = q64.index_select(0, idx_t)
        if cnt == 0:
            losses[pid] = _guard_autograd_fp32((qp * 0.0).sum(), allow_fp64_grad=True)
            continue
        tp = t_safe.index_select(0, idx_t).unsqueeze(-1)
        err = tp - qp
        pb = torch.maximum(taus * err, (taus - 1.0) * err)
        crps_cell = 2.0 * (pb * weights).sum(dim=-1)  # (N_p, H)
        masked = torch.where(am_p, crps_cell, torch.zeros_like(crps_cell))
        losses[pid] = _guard_autograd_fp32(masked.sum() / float(cnt), allow_fp64_grad=True)
        total_active += cnt
    return losses, total_active


def b1_oof_residual_distillation_loss_fp64(
    student_pred: Tensor,
    teacher_oof_pred: Tensor,
    *,
    teacher_matured_ts_ns: Any,
    decision_ts_ns: Any,
    fm8_partition_ids: Any,
    era_tags: Any | None = None,
    row_valid_mask: Tensor | None = None,
    huber_delta: float = 1.0,
    allow_pre_1926: bool = False,
) -> tuple[dict[int, Tensor], int]:
    """Strictly-matured ``B1`` purged-GBDT OOF residual distillation loss (fail-closed firewall).

    Enforces ``teacher_matured_ts_ns < decision_ts_ns`` on every active row (``EraTag >= 0``)
    and enforces hard Mode A ``< SEAL_CUTOFF_TS_NS`` on ALL non-padding clocks BEFORE masking.
    Always detaches ``teacher_oof_pred`` (stop-gradient one-way distillation).
    """
    pre = _require_strict_bool(allow_pre_1926, "allow_pre_1926")
    _require_tensor(student_pred, "student_pred")
    _require_tensor(teacher_oof_pred, "teacher_oof_pred")
    assert_strict_ieee_fp32_runtime(
        student_pred, device=student_pred.device, allow_fp64_tensors=True, require_finite=True
    )
    assert_strict_ieee_fp32_runtime(
        teacher_oof_pred,
        device=teacher_oof_pred.device,
        allow_fp64_tensors=True,
        require_finite=False,
    )
    if student_pred.ndim not in (1, 2) or tuple(student_pred.shape) != tuple(
        teacher_oof_pred.shape
    ):
        raise ValueError(
            f"student_pred and teacher_oof_pred must match 1-D or 2-D shapes, got "
            f"{tuple(student_pred.shape)} vs {tuple(teacher_oof_pred.shape)}"
        )
    s2 = student_pred.unsqueeze(-1) if student_pred.ndim == 1 else student_pred
    t2 = teacher_oof_pred.detach()
    t2 = t2.unsqueeze(-1) if t2.ndim == 1 else t2
    n, h = int(s2.shape[0]), int(s2.shape[1])

    rv_np: np.ndarray | None = None
    if row_valid_mask is not None:
        if not isinstance(row_valid_mask, Tensor) or row_valid_mask.dtype != torch.bool:
            raise TypeError("row_valid_mask must be a boolean torch.Tensor")
        if tuple(row_valid_mask.shape) != (n,):
            raise ValueError(f"row_valid_mask shape {tuple(row_valid_mask.shape)} != ({n},)")
        rv_np = row_valid_mask.detach().cpu().numpy()

    pids_np = validate_fm8_partition_ids_i64(
        fm8_partition_ids, "fm8_partition_ids", expected_len=n, valid_mask=rv_np
    )
    dec_np = validate_mode_a_timestamps_i64(
        decision_ts_ns,
        "decision_ts_ns",
        expected_len=n,
        allow_pre_1926=pre,
        allow_padding=(rv_np is not None),
        active_mask=rv_np,
    )
    mat_np = validate_mode_a_timestamps_i64(
        teacher_matured_ts_ns,
        "teacher_matured_ts_ns",
        expected_len=n,
        allow_pre_1926=pre,
        allow_padding=True,
    )

    if era_tags is not None:
        raw_era = validate_era_tags_i8(
            era_tags,
            "era_tags",
            allowed_ndims=(student_pred.ndim,),
            expected_shape=tuple(student_pred.shape),
        )
        era_2d = raw_era[:, None] if raw_era.ndim == 1 else raw_era
        act_2d_np = era_2d >= 0
    else:
        act_2d_np = np.ones((n, h), dtype=np.bool_)
    if rv_np is not None:
        act_2d_np = act_2d_np & rv_np[:, None]

    row_has_active = np.any(act_2d_np, axis=1)
    if bool(np.any(row_has_active & (mat_np == PADDING_TS_NS))):
        raise ValueError("teacher_matured_ts_ns contains PADDING_TS_NS on an active row")
    bad_mat = row_has_active & (mat_np >= dec_np)
    if bool(np.any(bad_mat)):
        bad_idx = int(np.flatnonzero(bad_mat)[0])
        raise ValueError(
            f"B1_MATURITY_FIREWALL_VIOLATION at row {bad_idx}: "
            f"teacher_matured_ts_ns ({int(mat_np[bad_idx])}) >= "
            f"decision_ts_ns ({int(dec_np[bad_idx])}); strictly matured (< decision) required."
        )

    act_2d = torch.from_numpy(act_2d_np).to(device=s2.device)
    t64_raw = t2.to(dtype=torch.float64)
    if bool((act_2d & (~torch.isfinite(t64_raw))).any().item()):
        raise ValueError("Non-finite active teacher_oof_pred detected in B1 distillation")

    rows_by_pid: dict[int, list[int]] = {}
    for i in range(n):
        if rv_np is not None and not bool(rv_np[i]):
            continue
        pid = int(pids_np[i])
        if pid != INACTIVE_FM8_PARTITION_ID:
            rows_by_pid.setdefault(pid, []).append(i)

    losses: dict[int, Tensor] = {}
    total_active = 0
    for pid in sorted(rows_by_pid.keys()):
        idx_t = torch.tensor(rows_by_pid[pid], dtype=torch.long, device=s2.device)
        lp, cnt = _masked_huber_fp64(
            s2.index_select(0, idx_t),
            t64_raw.index_select(0, idx_t),
            act_2d.index_select(0, idx_t),
            delta=huber_delta,
        )
        losses[pid] = _guard_autograd_fp32(lp, allow_fp64_grad=True)
        total_active += cnt
    return losses, total_active


# ---------------------------------------------------------------------------
# Component 2: High-SNR SSL Objectives, Effective Rank, MAE-Fin & Balancer
# ---------------------------------------------------------------------------


def compute_effective_rank_fp64(
    embeddings: Tensor,
    *,
    active_mask: Tensor | None = None,
    center: bool = True,
) -> float:
    """Compute exact Roy–Vetterli (2007) spectral effective rank ``exp(H(s / sum(s)))`` in FP64.

    Uses anchor-shifted centering (when ``center=True``) and overflow-safe dyadic prescaling
    so extreme magnitudes (e.g. ``1e150``) or constant shifts (``+1e7``) never overflow/underflow.
    Returns ``0.0`` when fewer than 1 active sample exists or singular values are all zero.
    """
    _require_strict_bool(center, "center")
    _require_tensor(embeddings, "embeddings")
    assert_strict_ieee_fp32_runtime(embeddings, device=embeddings.device, allow_fp64_tensors=True)
    if embeddings.ndim != 2:
        raise ValueError(f"embeddings must be 2-D [N, D], got {tuple(embeddings.shape)}")
    z64 = embeddings.detach().to(dtype=torch.float64)
    if active_mask is not None:
        if not isinstance(active_mask, Tensor) or active_mask.dtype != torch.bool:
            raise TypeError("active_mask must be a boolean torch.Tensor")
        if tuple(active_mask.shape) != (int(z64.shape[0]),):
            raise ValueError(
                f"active_mask shape {tuple(active_mask.shape)} != ({int(z64.shape[0])},)"
            )
        z64 = z64[active_mask.to(device=z64.device)]
    n, d = int(z64.shape[0]), int(z64.shape[1])
    if n == 0 or d == 0:
        return 0.0
    # Prescale by a dyadic power of 2 BEFORE anchor subtraction when magnitudes exceed 1e150
    # so inputs such as [-1e308, +1e308] never overflow float64 during subtraction.
    raw_mag = float(z64.abs().amax().item())
    if raw_mag == 0.0 or not math.isfinite(raw_mag):
        return 0.0
    if raw_mag > 1e150:
        _, exp_raw = math.frexp(raw_mag)
        z_work = z64 / math.ldexp(1.0, max(-1022, min(1023, exp_raw - 1)))
    else:
        z_work = z64
    if center:
        if n < 2:
            return 0.0
        anchor = z_work[0:1]
        shifted = z_work - anchor
        work = shifted - shifted.mean(dim=0, keepdim=True)
    else:
        work = z_work
    mag = float(work.abs().amax().item())
    if mag == 0.0 or not math.isfinite(mag):
        return 0.0
    # Dyadic power-of-2 prescaling preserves exact mantissa bits without rounding noise.
    _, exp_m = math.frexp(mag)
    scale = math.ldexp(1.0, max(-1022, min(1023, exp_m - 1)))
    work_s = work / scale
    sv = torch.linalg.svdvals(work_s)
    # Filter exact floating-point zero/noise floor relative to top singular value.
    s_max = float(sv.max().item()) if sv.numel() > 0 else 0.0
    if s_max <= 0.0 or not math.isfinite(s_max):
        return 0.0
    pos = sv[sv > s_max * 1e-13]
    if pos.numel() == 0:
        return 0.0
    p = pos / pos.sum()
    entropy = float((-(p * torch.log(p))).sum().item())
    return float(math.exp(max(0.0, entropy)))


def build_causal_block_feature_mask(
    era_tags: Any,
    *,
    fm8_partition_ids: Any,
    session_ts_ns: Any,
    mask_ratio: float = 0.25,
    block_size: int = 2,
    seed: int = 42,
    step: int = 0,
    allow_pre_1926: bool = False,
) -> Tensor:
    """Build deterministic seeded causal block feature mask over valid (``EraTag >= 0``) cells.

    Each row's RNG seed is derived strictly via BLAKE2b from
    ``(seed, step, fm8_partition_id, session_ts_ns, intra_snapshot_rank)`` so prepending/mutating
    another ``FM-8`` partition OR appending future timestamps leaves every existing row's mask
    **bit-exact identical**. ``ERA_ABSENT (-1)`` positions are NEVER masked.
    """
    mr = _require_finite_float(
        mask_ratio, "mask_ratio", min_value=0.0, max_value=1.0, strict_max=True
    )
    bs = _require_strict_int(block_size, "block_size", min_value=1)
    seed_i = _require_strict_int(seed, "seed")
    step_i = _require_strict_int(step, "step", min_value=0)
    pre = _require_strict_bool(allow_pre_1926, "allow_pre_1926")

    era_np = validate_era_tags_i8(era_tags, "era_tags", allowed_ndims=(2,))
    n, f_dim = era_np.shape
    pids_np = validate_fm8_partition_ids_i64(
        fm8_partition_ids,
        "fm8_partition_ids",
        expected_len=n,
        valid_mask=np.any(era_np >= 0, axis=1),
    )
    ts_np = validate_mode_a_timestamps_i64(
        session_ts_ns,
        "session_ts_ns",
        expected_len=n,
        allow_pre_1926=pre,
        allow_padding=True,
        active_mask=np.any(era_np >= 0, axis=1),
    )

    mask_np = np.zeros((n, f_dim), dtype=np.bool_)
    if n == 0 or f_dim == 0 or mr == 0.0:
        dev = era_tags.device if isinstance(era_tags, Tensor) else torch.device("cpu")
        return torch.from_numpy(mask_np).to(device=dev)

    rank_counter: dict[tuple[int, int], int] = {}
    for row_i in range(n):
        valid_cols = np.flatnonzero(era_np[row_i] >= 0)
        n_valid = int(valid_cols.size)
        if n_valid == 0:
            continue
        pid = int(pids_np[row_i])
        ts_v = int(ts_np[row_i])
        key = (pid, ts_v)
        intra_rank = rank_counter.get(key, 0)
        rank_counter[key] = intra_rank + 1

        digest = hashlib.blake2b(
            f"{seed_i}|{step_i}|{pid}|{ts_v}|{intra_rank}".encode("ascii"),
            digest_size=8,
        ).digest()
        row_seed = int.from_bytes(digest, "little", signed=False) & ((1 << 63) - 1)
        gen = torch.Generator(device="cpu").manual_seed(row_seed)

        target_masked = max(1, int(round(mr * n_valid)))
        if target_masked >= n_valid and n_valid > 1:
            target_masked = n_valid - 1  # Keep >= 1 context feature visible when possible.
        perm = torch.randperm(n_valid, generator=gen).tolist()
        chosen = 0
        for start_pos in perm:
            if chosen >= target_masked:
                break
            for offset in range(bs):
                pos = start_pos + offset
                if pos >= n_valid or chosen >= target_masked:
                    break
                col = int(valid_cols[pos])
                if not mask_np[row_i, col]:
                    mask_np[row_i, col] = True
                    chosen += 1

    dev = era_tags.device if isinstance(era_tags, Tensor) else torch.device("cpu")
    return torch.from_numpy(mask_np).to(device=dev)


@dataclass(frozen=True, slots=True)
class TaskLossTelemetry:
    """Exact IEEE ``FP64`` telemetry receipt for a single SSL objective."""

    task_name: str
    raw_loss: float
    log_var: float
    weight: float
    weighted_loss: float
    active_fraction: float
    effective_rank: float
    n_active: int
    n_total: int


class _InwardClampFP64Fn(torch.autograd.Function):
    """Exact ``clamp(s, lo, hi)`` with inward-pass-through subgradient at/beyond bounds."""

    @staticmethod
    def forward(ctx: Any, s: Tensor, lo: float, hi: float) -> Tensor:
        ctx.save_for_backward(s.detach())
        ctx.lo = float(lo)
        ctx.hi = float(hi)
        return s.clamp(min=ctx.lo, max=ctx.hi)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor, None, None]:
        (s_det,) = ctx.saved_tensors
        # Block only outward descent directions (grad > 0 pushes below lo; grad < 0 above hi).
        block_lo = (s_det <= ctx.lo) & (grad_out > 0.0)
        block_hi = (s_det >= ctx.hi) & (grad_out < 0.0)
        grad_in = torch.where(block_lo | block_hi, torch.zeros_like(grad_out), grad_out)
        return grad_in, None, None


class HomoscedasticUncertaintyBalancer(nn.Module):
    """Kendall et al. (2018) clamped homoscedastic uncertainty multi-task loss balancer.

    Computes ``0.5 * exp(-s_i) * L_i + 0.5 * s_i`` in IEEE ``FP64`` with ``s_i`` stored as a
    pure ``torch.float32`` ``nn.Parameter`` and clamped strictly to ``[s_min, s_max]``
    (default ``[-4.0, 4.0]``) so no task weight can explode or vanish and loss is bounded below.
    Inactive tasks (``n_active == 0``) contribute exact ``0.0`` loss and ``0.0`` grad to ``s_i``.
    """

    def __init__(
        self,
        task_names: Sequence[str],
        *,
        s_min: float = -4.0,
        s_max: float = 4.0,
        init_log_var: float = 0.0,
    ) -> None:
        super().__init__()
        if type(task_names) not in (list, tuple):
            raise TypeError(
                f"task_names must be an exact list or tuple of str (not bare str/UserList/deque), "
                f"got {type(task_names).__name__}"
            )
        if len(task_names) == 0:
            raise ValueError("task_names must be non-empty")
        t_tuple = tuple(task_names)
        if len(set(t_tuple)) != len(t_tuple):
            raise ValueError(f"Duplicate task_names rejected: {t_tuple!r}")
        for nm in t_tuple:
            if type(nm) is not str or not nm:
                raise TypeError(f"Each task name must be a non-empty exact str, got {nm!r}")
        lo = _require_finite_float(s_min, "s_min")
        hi = _require_finite_float(s_max, "s_max")
        if lo >= hi:
            raise ValueError(f"Require s_min ({lo}) < s_max ({hi})")
        init_v = _require_finite_float(init_log_var, "init_log_var", min_value=lo, max_value=hi)

        self.task_names: tuple[str, ...] = t_tuple
        self._name_to_idx: dict[str, int] = {nm: i for i, nm in enumerate(t_tuple)}
        self.s_min: float = lo
        self.s_max: float = hi
        self.log_vars = nn.Parameter(torch.full((len(t_tuple),), init_v, dtype=torch.float32))

    def clamp_log_vars_(self) -> None:
        """Project ``log_vars`` in-place onto ``[s_min, s_max]`` after ``optimizer.step()``."""
        with torch.no_grad():
            self.log_vars.clamp_(self.s_min, self.s_max)

    def combine(
        self,
        *,
        raw_losses: Mapping[str, Tensor],
        active_counts: Mapping[str, tuple[int, int]],
        effective_ranks: Mapping[str, float],
        fixed_weights: Mapping[str, float] | None = None,
        use_uncertainty: bool = True,
    ) -> tuple[Tensor, dict[str, TaskLossTelemetry]]:
        """Combine active task losses in FP64 and emit exact ``TaskLossTelemetry`` receipts."""
        assert_strict_ieee_fp32_runtime(module=self, device=self.log_vars.device)
        use_unc = _require_strict_bool(use_uncertainty, "use_uncertainty")
        if not isinstance(raw_losses, Mapping):
            raise TypeError(f"raw_losses must be a Mapping, got {type(raw_losses).__name__}")
        if not isinstance(active_counts, Mapping):
            raise TypeError(f"active_counts must be a Mapping, got {type(active_counts).__name__}")
        if not isinstance(effective_ranks, Mapping):
            raise TypeError(
                f"effective_ranks must be a Mapping, got {type(effective_ranks).__name__}"
            )
        if fixed_weights is not None and not isinstance(fixed_weights, Mapping):
            raise TypeError(
                f"fixed_weights must be a Mapping or None, got {type(fixed_weights).__name__}"
            )
        unknown_keys = [k for k in raw_losses if k not in self._name_to_idx]
        if unknown_keys:
            raise ValueError(
                f"raw_losses contains unknown task key(s) {unknown_keys!r}; "
                f"registered task_names={self.task_names!r}"
            )
        dev = self.log_vars.device
        terms: list[Tensor] = []
        receipts: dict[str, TaskLossTelemetry] = {}

        for nm in self.task_names:
            if nm not in raw_losses:
                continue
            raw_t = raw_losses[nm]
            if not isinstance(raw_t, Tensor):
                raise TypeError(
                    f"V15 #1934 precision violation: raw_losses[{nm!r}] must be torch.Tensor, "
                    f"got {type(raw_t).__name__}."
                )
            assert_strict_ieee_fp32_runtime(
                raw_t, device=raw_t.device, allow_fp64_tensors=True, require_finite=True
            )
            if raw_t.numel() != 1:
                raise ValueError(
                    f"raw_losses[{nm!r}] must be a scalar tensor (numel=1), "
                    f"got shape {tuple(raw_t.shape)}"
                )
            loss_t = raw_t.reshape(()).to(device=dev, dtype=torch.float64)
            n_act_raw, n_tot_raw = active_counts.get(nm, (0, 0))
            n_act = _require_strict_int(n_act_raw, f"active_counts[{nm!r}][0]", min_value=0)
            n_tot = _require_strict_int(n_tot_raw, f"active_counts[{nm!r}][1]", min_value=0)
            if n_act > n_tot:
                raise ValueError(
                    f"active_counts[{nm!r}] has n_active ({n_act}) > n_total ({n_tot})"
                )
            eff_r = _require_finite_float(
                effective_ranks.get(nm, 0.0), f"effective_ranks[{nm!r}]", min_value=0.0
            )
            act_frac = float(n_act) / float(n_tot) if n_tot > 0 else 0.0
            idx = self._name_to_idx[nm]
            s_clamped = _InwardClampFP64Fn.apply(
                self.log_vars[idx].to(dtype=torch.float64), self.s_min, self.s_max
            )

            if fixed_weights is not None and nm in fixed_weights:
                fw_checked = _require_finite_float(
                    fixed_weights[nm], f"fixed_weights[{nm!r}]", min_value=0.0
                )
            else:
                fw_checked = 1.0

            if n_act <= 0:
                receipts[nm] = TaskLossTelemetry(
                    task_name=nm,
                    raw_loss=0.0,
                    log_var=float(s_clamped.detach().item()),
                    weight=0.0,
                    weighted_loss=0.0,
                    active_fraction=0.0,
                    effective_rank=eff_r,
                    n_active=0,
                    n_total=int(n_tot),
                )
                continue

            if use_unc:
                w_t = 0.5 * torch.exp(-s_clamped)
                wl_t = w_t * loss_t + 0.5 * s_clamped
                w_val = float(w_t.detach().item())
            else:
                wl_t = fw_checked * loss_t
                w_val = fw_checked

            terms.append(wl_t)
            receipts[nm] = TaskLossTelemetry(
                task_name=nm,
                raw_loss=float(loss_t.detach().item()),
                log_var=float(s_clamped.detach().item()),
                weight=w_val,
                weighted_loss=float(wl_t.detach().item()),
                active_fraction=act_frac,
                effective_rank=eff_r,
                n_active=int(n_act),
                n_total=int(n_tot),
            )

        if not terms:
            total = (self.log_vars.to(dtype=torch.float64) * 0.0).sum()
        else:
            total = torch.stack(terms).sum()
        return _guard_autograd_fp32(total, module=self, allow_fp64_grad=True), receipts


class _PureFP32MLP(nn.Module):
    """Per-token pure-IEEE ``FP32`` MLP with overflow-safe ``FP64`` RMSNorm."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        gen: torch.Generator,
    ) -> None:
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.norm_in_w = nn.Parameter(torch.ones(in_dim, dtype=torch.float32))
            self.fc1 = nn.Linear(in_dim, hidden_dim, bias=True, dtype=torch.float32)
            self.norm_h_w = nn.Parameter(torch.ones(hidden_dim, dtype=torch.float32))
            self.fc2 = nn.Linear(hidden_dim, out_dim, bias=True, dtype=torch.float32)
        _init_linear_isolated(self.fc1, gen, gain=1.0)
        _init_linear_isolated(self.fc2, gen, gain=1.0)

    def forward(self, x: Tensor) -> Tensor:
        h = _fp64_safe_rmsnorm(x, self.norm_in_w)
        h = F.silu(self.fc1(h))
        h = _fp64_safe_rmsnorm(h, self.norm_h_w)
        return self.fc2(h)


class CausalLatentJEPAPredictor(nn.Module):
    """Online context encoder, stop-grad EMA target encoder & horizon-conditioned predictor."""

    def __init__(
        self,
        *,
        input_dim: int,
        latent_dim: int,
        hidden_dim: int,
        num_horizons: int,
        is_so2_family: bool,
        base_momentum: float,
        final_momentum: float,
        seed: int,
    ) -> None:
        super().__init__()
        in_d = _require_strict_int(input_dim, "input_dim", min_value=1)
        lat_d = _require_strict_int(latent_dim, "latent_dim", min_value=1)
        hid_d = _require_strict_int(hidden_dim, "hidden_dim", min_value=1)
        n_h = _require_strict_int(num_horizons, "num_horizons", min_value=1)
        is_so2 = _require_strict_bool(is_so2_family, "is_so2_family")
        if is_so2 and (lat_d < 2 or lat_d % 2 != 0):
            raise ValueError(f"SO(2) family requires even latent_dim >= 2, got {lat_d}")
        b_mom = _require_finite_float(base_momentum, "base_momentum", min_value=0.0, max_value=1.0)
        f_mom = _require_finite_float(
            final_momentum, "final_momentum", min_value=0.0, max_value=1.0
        )
        if b_mom > f_mom:
            raise ValueError(f"Require base_momentum ({b_mom}) <= final_momentum ({f_mom})")
        seed_i = _require_strict_int(seed, "seed")
        gen = torch.Generator(device="cpu").manual_seed(seed_i)
        self.is_so2_family = is_so2
        self.base_momentum = b_mom
        self.final_momentum = f_mom
        self.num_horizons = n_h
        self.latent_dim = lat_d

        self.context_encoder = _PureFP32MLP(in_d, hid_d, lat_d, gen)
        self.target_encoder = _PureFP32MLP(in_d, hid_d, lat_d, gen)
        # Exact copy of initial weights + stop-grad freeze on target encoder!
        with torch.no_grad():
            for p_tgt, p_ctx in zip(
                self.target_encoder.parameters(), self.context_encoder.parameters(), strict=True
            ):
                p_tgt.copy_(p_ctx)
                p_tgt.requires_grad_(False)

        with torch.random.fork_rng(devices=[]):
            self.horizon_embed = nn.Embedding(n_h, lat_d, dtype=torch.float32)
        with torch.no_grad():
            emb_init = torch.randn((n_h, lat_d), generator=gen, dtype=torch.float32) * 0.1
            self.horizon_embed.weight.copy_(emb_init)

        self.predictor = _PureFP32MLP(lat_d, hid_d, lat_d, gen)

    def encode_context(self, x: Tensor) -> Tensor:
        if not isinstance(x, Tensor):
            raise TypeError(f"x must be torch.Tensor, got {type(x).__name__}")
        assert_strict_ieee_fp32_runtime(
            x, module=self, device=x.device, allow_fp64_tensors=False, require_finite=True
        )
        z = self.context_encoder(x)
        if self.is_so2_family:
            z = project_so2_unit_pairs_fp64(z).to(dtype=torch.float32)
        return _guard_autograd_fp32(z, module=self, allow_fp64_grad=False)

    def encode_target_nograd(self, x: Tensor) -> Tensor:
        if not isinstance(x, Tensor):
            raise TypeError(f"x must be torch.Tensor, got {type(x).__name__}")
        assert_strict_ieee_fp32_runtime(
            x, module=self, device=x.device, allow_fp64_tensors=False, require_finite=True
        )
        with torch.no_grad():
            z = self.target_encoder(x)
            if self.is_so2_family:
                return project_so2_unit_pairs_fp64(z).to(dtype=torch.float32)
            return z

    def predict_target(self, z_ctx: Tensor, horizon_slot: int) -> Tensor:
        if not isinstance(z_ctx, Tensor):
            raise TypeError(f"z_ctx must be torch.Tensor, got {type(z_ctx).__name__}")
        assert_strict_ieee_fp32_runtime(
            z_ctx, module=self, device=z_ctx.device, allow_fp64_tensors=False, require_finite=True
        )
        h_s = _require_strict_int(
            horizon_slot, "horizon_slot", min_value=0, max_value=self.num_horizons - 1
        )
        h_idx = torch.tensor(h_s, dtype=torch.long, device=z_ctx.device)
        h_vec = self.horizon_embed(h_idx).unsqueeze(0)
        z_pred = self.predictor(z_ctx + h_vec)
        if self.is_so2_family:
            z_pred = project_so2_unit_pairs_fp64(z_pred).to(dtype=torch.float32)
        return _guard_autograd_fp32(z_pred, module=self, allow_fp64_grad=False)

    def update_ema_target(self, *, step: int, total_steps: int) -> float:
        """Update stop-grad EMA target encoder in FP64 with polar ``SO(2)`` geodesic rule.

        At ``momentum == 1.0``, returns immediately with **bit-exact** ``max|dW| == 0.0``.
        For ``F2`` ``fc2.weight``, interpolates pair directions along ``SO(2)`` (preventing
        antipodal midpoint collapse) AND EMA-interpolates pair radii so channel norms are
        preserved smoothly with zero discontinuous jump.
        """
        assert_strict_ieee_fp32_runtime(module=self)
        s_i = _require_strict_int(step, "step", min_value=0)
        t_i = _require_strict_int(total_steps, "total_steps", min_value=1)
        mom = recommended_ema_momentum(
            s_i,
            t_i,
            base_momentum=self.base_momentum,
            final_momentum=self.final_momentum,
        )
        if mom == 1.0:
            return 1.0
        with torch.no_grad():
            for (name, p_tgt), p_ctx in zip(
                self.target_encoder.named_parameters(),
                self.context_encoder.parameters(),
                strict=True,
            ):
                if torch.equal(p_tgt, p_ctx):
                    continue
                if mom == 0.0:
                    p_tgt.copy_(p_ctx)
                    p_tgt.requires_grad_(False)
                    continue
                t64 = p_tgt.to(dtype=torch.float64)
                c64 = p_ctx.to(dtype=torch.float64)
                if self.is_so2_family and name == "fc2.weight" and int(t64.shape[0]) % 2 == 0:
                    t_t = t64.transpose(0, 1)  # (H, 2K)
                    c_t = c64.transpose(0, 1)
                    h_dim, d_dim = int(t_t.shape[0]), int(t_t.shape[1])
                    n_k = d_dim // 2
                    t_p = t_t.reshape(h_dim, n_k, 2)
                    c_p = c_t.reshape(h_dim, n_k, 2)
                    r_t = torch.linalg.vector_norm(t_p, dim=-1, keepdim=True)
                    r_c = torch.linalg.vector_norm(c_p, dim=-1, keepdim=True)
                    r_ema = mom * r_t + (1.0 - mom) * r_c
                    u_ema = so2_geodesic_ema_update_fp64(t_t, c_t, mom).reshape(h_dim, n_k, 2)
                    f32_max = float(torch.finfo(torch.float32).max)
                    raw_pair = u_ema * r_ema
                    pair_amax = raw_pair.abs().amax(dim=-1, keepdim=True)
                    shrink = torch.where(
                        pair_amax > f32_max,
                        f32_max / pair_amax.clamp(min=f32_max),
                        torch.ones_like(pair_amax),
                    )
                    safe_pair = (raw_pair * shrink).clamp(min=-f32_max, max=f32_max)
                    updated = safe_pair.reshape(h_dim, d_dim).transpose(0, 1)
                else:
                    updated = mom * t64 + (1.0 - mom) * c64
                p_tgt.copy_(updated.to(dtype=torch.float32))
                p_tgt.requires_grad_(False)
        return float(mom)


class HighSNRObservablePhysicsHead(nn.Module):
    """Forecasts the 6 high-SNR market-physics observables with strict ``#1934`` guards."""

    def __init__(
        self,
        *,
        latent_dim: int,
        hidden_dim: int,
        num_observables: int = NUM_HIGH_SNR_OBSERVABLES,
        seed: int = 42,
    ) -> None:
        super().__init__()
        lat_d = _require_strict_int(latent_dim, "latent_dim", min_value=1)
        hid_d = _require_strict_int(hidden_dim, "hidden_dim", min_value=1)
        n_obs = _require_strict_int(num_observables, "num_observables", min_value=1)
        seed_i = _require_strict_int(seed, "seed")
        gen = torch.Generator(device="cpu").manual_seed(seed_i)
        self.net = _PureFP32MLP(lat_d, hid_d, n_obs, gen)

    def forward(self, z: Tensor) -> Tensor:
        if not isinstance(z, Tensor):
            raise TypeError(f"z must be torch.Tensor, got {type(z).__name__}")
        assert_strict_ieee_fp32_runtime(
            z, module=self, device=z.device, allow_fp64_tensors=False, require_finite=True
        )
        return _guard_autograd_fp32(self.net(z), module=self, allow_fp64_grad=False)


class MAEFinReconstructor(nn.Module):
    """Masked modality & feature reconstruction head over valid (``EraTag >= 0``) features."""

    def __init__(
        self,
        *,
        input_dim: int,
        latent_dim: int,
        hidden_dim: int,
        seed: int = 42,
    ) -> None:
        super().__init__()
        in_d = _require_strict_int(input_dim, "input_dim", min_value=1)
        lat_d = _require_strict_int(latent_dim, "latent_dim", min_value=1)
        hid_d = _require_strict_int(hidden_dim, "hidden_dim", min_value=1)
        seed_i = _require_strict_int(seed, "seed")
        gen = torch.Generator(device="cpu").manual_seed(seed_i)
        with torch.random.fork_rng(devices=[]):
            self.mask_token = nn.Parameter(
                torch.randn((1, in_d), generator=gen, dtype=torch.float32) * 0.02
            )
        self.decoder = _PureFP32MLP(lat_d, hid_d, in_d, gen)

    def forward(
        self,
        x_clean: Tensor,
        mae_mask: Tensor,
        encoder: CausalLatentJEPAPredictor,
    ) -> Tensor:
        if not isinstance(x_clean, Tensor):
            raise TypeError(f"x_clean must be torch.Tensor, got {type(x_clean).__name__}")
        if not isinstance(mae_mask, Tensor) or mae_mask.dtype != torch.bool:
            raise TypeError("mae_mask must be a boolean torch.Tensor")
        if tuple(mae_mask.shape) != tuple(x_clean.shape):
            raise ValueError(
                f"mae_mask shape {tuple(mae_mask.shape)} != x_clean shape {tuple(x_clean.shape)}"
            )
        if not isinstance(encoder, CausalLatentJEPAPredictor):
            raise TypeError(
                f"encoder must be CausalLatentJEPAPredictor, got {type(encoder).__name__}"
            )
        assert_strict_ieee_fp32_runtime(
            x_clean,
            module=self,
            device=x_clean.device,
            allow_fp64_tensors=False,
            require_finite=True,
        )
        tok = self.mask_token.expand_as(x_clean)
        x_masked = torch.where(mae_mask, tok, x_clean)
        z_masked = encoder.encode_context(x_masked)
        return _guard_autograd_fp32(self.decoder(z_masked), module=self, allow_fp64_grad=False)


class _Monotonic19QHead(nn.Module):
    """Strictly monotonic FP32 19-quantile head via FP64 softplus cumsum + ULP-safe floor."""

    def __init__(
        self,
        *,
        latent_dim: int,
        hidden_dim: int,
        num_horizons: int,
        seed: int = 42,
    ) -> None:
        super().__init__()
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.num_horizons = int(num_horizons)
        self.proj = _PureFP32MLP(latent_dim, hidden_dim, num_horizons * _NUM_CANONICAL_19Q, gen)

    def forward(self, z: Tensor) -> Tensor:
        _require_tensor(z, "z")
        assert_strict_ieee_fp32_runtime(
            z, module=self, device=z.device, allow_fp64_tensors=False, require_finite=True
        )
        n = int(z.shape[0])
        raw = self.proj(z).view(n, self.num_horizons, _NUM_CANONICAL_19Q).to(dtype=torch.float64)
        q0 = raw[..., :1]
        sp_deltas = F.softplus(raw[..., 1:])
        scale_ref = (q0.abs() + torch.cumsum(sp_deltas, dim=-1)).detach().clamp(min=1.0)
        # 1e-6 * scale_ref > 8 * ulp_fp32(scale_ref), guaranteeing strict q_k > q_{k-1} in FP32.
        deltas = sp_deltas + 1e-6 * scale_ref
        cum = torch.cumsum(deltas, dim=-1)
        out64 = torch.cat([q0, q0 + cum], dim=-1)
        return _guard_autograd_fp32(
            out64.to(dtype=torch.float32), module=self, allow_fp64_grad=False
        )


# ---------------------------------------------------------------------------
# Unified Executable Pre-Training Engine (F1..F5)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PretrainWorldModelConfig:
    """Immutable configuration for ``PretrainWorldModelEngine``."""

    family_id: str
    input_dim: int
    latent_dim: int
    hidden_dim: int = 64
    num_observables: int = NUM_HIGH_SNR_OBSERVABLES
    num_horizons: int = 4
    num_tools: int = 8
    mae_mask_ratio: float = 0.25
    mae_block_size: int = 2
    vicreg_gamma: float = 1.0
    vicreg_eps: float = 1e-4
    huber_delta: float = 1.0
    balancer_log_var_min: float = -4.0
    balancer_log_var_max: float = 4.0
    use_uncertainty_balancer: bool = True
    f4_contractive_spectral_cap: float = 0.95
    f4_min_entropy_ratio: float = 0.45
    f4_kl_tolerance: float = 0.0
    allow_pre_1926: bool = False
    enabled: bool = True
    seed: int = 42
    data_mode: DataMode = DataMode.MODE_A_PRE2024
    partition_nonfinite_policy: Literal["raise", "isolate"] = "raise"

    def __post_init__(self) -> None:
        fid = validate_canonical_family_id(self.family_id)
        _require_strict_int(self.input_dim, "input_dim", min_value=2)
        ld = _require_strict_int(self.latent_dim, "latent_dim", min_value=2)
        if fid == "F2" and ld % 2 != 0:
            raise ValueError(
                f"Family F2 requires even latent_dim for unitary SO(2) real pairs, got {ld}"
            )
        _require_strict_int(self.hidden_dim, "hidden_dim", min_value=4)
        _require_strict_int(self.num_observables, "num_observables", min_value=1)
        _require_strict_int(self.num_horizons, "num_horizons", min_value=1, max_value=12)
        _require_strict_int(self.num_tools, "num_tools", min_value=2)
        _require_finite_float(
            self.mae_mask_ratio, "mae_mask_ratio", min_value=0.0, max_value=1.0, strict_max=True
        )
        _require_strict_int(self.mae_block_size, "mae_block_size", min_value=1)
        _require_finite_float(self.vicreg_gamma, "vicreg_gamma", min_value=0.0, strict_min=True)
        _require_finite_float(self.vicreg_eps, "vicreg_eps", min_value=1e-12)
        _require_finite_float(self.huber_delta, "huber_delta", min_value=0.0, strict_min=True)
        lo = _require_finite_float(self.balancer_log_var_min, "balancer_log_var_min")
        hi = _require_finite_float(self.balancer_log_var_max, "balancer_log_var_max")
        if lo >= hi:
            raise ValueError(f"balancer_log_var_min ({lo}) must be < balancer_log_var_max ({hi})")
        _require_strict_bool(self.use_uncertainty_balancer, "use_uncertainty_balancer")
        _require_finite_float(
            self.f4_contractive_spectral_cap,
            "f4_contractive_spectral_cap",
            min_value=0.0,
            max_value=1.0,
            strict_min=True,
            strict_max=True,
        )
        _require_finite_float(
            self.f4_min_entropy_ratio,
            "f4_min_entropy_ratio",
            min_value=0.0,
            max_value=1.0,
            strict_min=True,
        )
        _require_finite_float(self.f4_kl_tolerance, "f4_kl_tolerance", min_value=0.0)
        _require_strict_bool(self.allow_pre_1926, "allow_pre_1926")
        _require_strict_bool(self.enabled, "enabled")
        _require_strict_int(self.seed, "seed")
        if type(self.data_mode) is not DataMode:
            raise TypeError(
                f"data_mode must be canonical DataMode, got {type(self.data_mode).__name__}"
            )
        if self.data_mode != DataMode.MODE_A_PRE2024:
            raise SealViolationError(
                "Pre-training strictly requires DataMode.MODE_A_PRE2024 (< 2024-01-01T00:00:00Z); "
                f"got {self.data_mode.name}."
            )
        if self.partition_nonfinite_policy not in ("raise", "isolate"):
            raise ValueError(
                f"partition_nonfinite_policy must be 'raise' or 'isolate', "
                f"got {self.partition_nonfinite_policy!r}"
            )


@dataclass(slots=True)
class PretrainWorldModelBatch:
    """Structured Stage-1 pre-training mini-batch."""

    context_features: Tensor
    target_features: Tensor
    fm8_partition_ids: Any
    context_ts_ns: Any
    target_ts_ns: Any
    context_era_tags: Any
    target_era_tags: Any | None = None
    observable_targets: Tensor | None = None
    observable_era_tags: Any | None = None
    target_obs_ts_ns: Any | None = None
    batch_max_train_ts_ns: int | None = None
    horizon_slot: int = 0
    row_valid_mask: Tensor | None = None
    era_reset_mask: Tensor | None = None
    f5_quantile_targets: Tensor | None = None
    f5_quantile_era_tags: Any | None = None
    b1_teacher_oof_pred: Tensor | None = None
    b1_teacher_matured_ts_ns: Any | None = None
    b1_teacher_era_tags: Any | None = None
    step: int = 0


@dataclass(slots=True)
class PretrainStepOutput:
    """Outputs and exact FP64 audit telemetry from one ``PretrainWorldModelEngine`` forward pass."""

    total_loss: Tensor
    raw_total_loss_fp64: float
    context_latents: Tensor
    predicted_latents: Tensor
    target_latents: Tensor
    auxiliary_residual: Tensor
    observable_preds: Tensor
    per_partition_losses: dict[int, Tensor]
    per_partition_effective_rank: dict[int, float]
    effective_rank: float
    task_telemetry: dict[str, TaskLossTelemetry]
    per_partition_telemetry: dict[int, dict[str, TaskLossTelemetry]]
    router_probs: Tensor | None
    router_entropy_by_partition: dict[int, float]
    f4_contractive_sigma_max: float | None
    f5_quantiles: Tensor | None
    f1_reset_count: int
    nonfinite_partition_ids: tuple[int, ...]
    enabled: bool
    family_id: str


@dataclass(slots=True)
class PretrainTrainStepResult:
    """Return bundle from one pure-FP32 ``PretrainWorldModelEngine.train_step`` call."""

    output: PretrainStepOutput
    lr_applied: float
    ema_momentum_applied: float
    grad_norm_fp64: float
    step_applied: bool = True


_BASE_TASK_NAMES: tuple[str, ...] = ("jepa", "vicreg", "obs_physics", "mae_fin")


def _task_names_for_family(family_id: str) -> tuple[str, ...]:
    if family_id == "F1":
        return (*_BASE_TASK_NAMES, "f1_mem_ortho")
    if family_id == "F2":
        return (*_BASE_TASK_NAMES, "f2_so2_dispersion")
    if family_id == "F3":
        return (*_BASE_TASK_NAMES, "f3_loo_mc_jepa")
    if family_id == "F4":
        return (*_BASE_TASK_NAMES, "f4_router_kl", "f4_contractive")
    return (*_BASE_TASK_NAMES, "f5_crps_quantiles", "f5_b1_distill")


class PretrainWorldModelEngine(nn.Module):
    """Executable, FM-8-isolated pure-IEEE ``FP32`` SSL pre-training engine for ``F1..F5``."""

    def __init__(self, config: PretrainWorldModelConfig) -> None:
        super().__init__()
        if not isinstance(config, PretrainWorldModelConfig):
            raise TypeError(f"config must be PretrainWorldModelConfig, got {type(config).__name__}")
        self.config = config
        self.recipe = get_family_pretrain_recipe(config.family_id)
        gen = torch.Generator(device="cpu").manual_seed(config.seed + 17)

        self.jepa = CausalLatentJEPAPredictor(
            input_dim=config.input_dim,
            latent_dim=config.latent_dim,
            hidden_dim=config.hidden_dim,
            num_horizons=config.num_horizons,
            is_so2_family=self.recipe.preserve_unit_norm_so2,
            base_momentum=self.recipe.ema_base_momentum,
            final_momentum=self.recipe.ema_final_momentum,
            seed=config.seed,
        )
        # Single-Zero auxiliary residual projection: W_in nonzero, W_out = 0!
        with torch.random.fork_rng(devices=[]):
            self.aux_residual_in = nn.Linear(
                config.latent_dim, config.latent_dim, bias=True, dtype=torch.float32
            )
            self.aux_residual_out = nn.Linear(
                config.latent_dim, config.latent_dim, bias=True, dtype=torch.float32
            )
        _init_linear_isolated(self.aux_residual_in, gen, gain=1.0)
        _init_linear_isolated(self.aux_residual_out, gen, zero_init=True)

        self.obs_head = HighSNRObservablePhysicsHead(
            latent_dim=config.latent_dim,
            hidden_dim=config.hidden_dim,
            num_observables=config.num_observables,
            seed=config.seed + 31,
        )
        self.mae_head = MAEFinReconstructor(
            input_dim=config.input_dim,
            latent_dim=config.latent_dim,
            hidden_dim=config.hidden_dim,
            seed=config.seed + 53,
        )

        # Family-specific pure-FP32 submodules (strictly isolated by family_id).
        self.f1_k_proj: nn.Linear | None = None
        self.f1_v_proj: nn.Linear | None = None
        self.f3_self_proj: nn.Linear | None = None
        self.f3_factor_proj: nn.Linear | None = None
        self.f4_tool_router: nn.Linear | None = None
        self.f4_contractive_core: nn.Linear | None = None
        self.f5_quantile_head: _Monotonic19QHead | None = None

        with torch.random.fork_rng(devices=[]):
            if config.family_id == "F1":
                self.f1_k_proj = nn.Linear(
                    config.latent_dim, config.latent_dim, bias=False, dtype=torch.float32
                )
                self.f1_v_proj = nn.Linear(
                    config.latent_dim, config.latent_dim, bias=False, dtype=torch.float32
                )
                _init_linear_isolated(self.f1_k_proj, gen, gain=1.0)
                _init_linear_isolated(self.f1_v_proj, gen, gain=1.0)
            elif config.family_id == "F3":
                self.f3_self_proj = nn.Linear(
                    config.latent_dim, config.latent_dim, bias=True, dtype=torch.float32
                )
                self.f3_factor_proj = nn.Linear(
                    config.latent_dim, config.latent_dim, bias=True, dtype=torch.float32
                )
                _init_linear_isolated(self.f3_self_proj, gen, gain=1.0)
                _init_linear_isolated(self.f3_factor_proj, gen, gain=1.0)
            elif config.family_id == "F4":
                self.f4_tool_router = nn.Linear(
                    config.latent_dim, config.num_tools, bias=True, dtype=torch.float32
                )
                self.f4_contractive_core = nn.Linear(
                    config.latent_dim, config.latent_dim, bias=False, dtype=torch.float32
                )
                _init_linear_isolated(self.f4_tool_router, gen, gain=0.25)
                _init_linear_isolated(self.f4_contractive_core, gen, gain=0.60)
            elif config.family_id == "F5":
                self.f5_quantile_head = _Monotonic19QHead(
                    latent_dim=config.latent_dim,
                    hidden_dim=config.hidden_dim,
                    num_horizons=config.num_horizons,
                    seed=config.seed + 79,
                )

        self.task_names = _task_names_for_family(config.family_id)
        self.balancer = HomoscedasticUncertaintyBalancer(
            self.task_names,
            s_min=config.balancer_log_var_min,
            s_max=config.balancer_log_var_max,
            init_log_var=0.0,
        )
        self._fixed_weights: dict[str, float] = {
            "jepa": self.recipe.default_jepa_weight,
            "vicreg": 1.0,
            "obs_physics": self.recipe.default_obs_physics_weight,
            "mae_fin": self.recipe.default_mae_fin_weight,
            "f1_mem_ortho": self.recipe.default_family_aux_weight,
            "f2_so2_dispersion": self.recipe.default_family_aux_weight,
            "f3_loo_mc_jepa": self.recipe.default_family_aux_weight,
            "f4_router_kl": self.recipe.router_kl_uniform_weight,
            "f4_contractive": self.recipe.default_family_aux_weight,
            "f5_crps_quantiles": self.recipe.default_family_aux_weight,
            "f5_b1_distill": 0.5 * self.recipe.default_family_aux_weight,
        }

    def update_ema_target(self, *, step: int, total_steps: int) -> float:
        """Cosine EMA update for stop-grad target encoder (``SO(2)`` geodesic for ``F2``)."""
        return self.jepa.update_ema_target(step=step, total_steps=total_steps)

    def _f1_orthogonality_penalty_fp64(self, device: torch.device) -> Tensor:
        if self.f1_k_proj is None or self.f1_v_proj is None:
            return torch.zeros((), dtype=torch.float64, device=device)
        penalties: list[Tensor] = []
        d = int(self.config.latent_dim)
        eye = torch.eye(d, dtype=torch.float64, device=device) / float(d)
        for lin in (self.f1_k_proj, self.f1_v_proj):
            w64 = lin.weight.to(dtype=torch.float64)
            frob_sq = (w64 * w64).sum().clamp(min=1e-12)
            gram = (w64.transpose(0, 1) @ w64) / frob_sq
            penalties.append((gram - eye).pow(2).sum())
        return 0.5 * (penalties[0] + penalties[1])

    def forward(self, batch: PretrainWorldModelBatch) -> PretrainStepOutput:
        """Execute strictly ``FM-8``-isolated, Mode-A-sealed pure-IEEE ``FP32`` forward step."""
        if not isinstance(batch, PretrainWorldModelBatch):
            raise TypeError(f"batch must be PretrainWorldModelBatch, got {type(batch).__name__}")
        ctx = batch.context_features
        tgt = batch.target_features
        dev = ctx.device if isinstance(ctx, Tensor) else torch.device("cpu")
        assert_strict_ieee_fp32_runtime(
            ctx,
            tgt,
            module=self,
            device=dev,
            allow_fp64_tensors=False,
            require_finite=False,
        )
        if not isinstance(ctx, Tensor) or not isinstance(tgt, Tensor):
            raise TypeError(
                "context_features and target_features must be torch.Tensor, "
                f"got {type(ctx).__name__} and {type(tgt).__name__}"
            )
        if ctx.ndim != 2 or tuple(ctx.shape) != tuple(tgt.shape):
            raise ValueError(
                f"context_features and target_features must be matching 2-D [N, F], "
                f"got {tuple(ctx.shape)} vs {tuple(tgt.shape)}"
            )
        n, f_dim = int(ctx.shape[0]), int(ctx.shape[1])
        if f_dim != self.config.input_dim:
            raise ValueError(
                f"input feature dim {f_dim} != config.input_dim ({self.config.input_dim})"
            )
        h_slot = _require_strict_int(
            batch.horizon_slot, "horizon_slot", min_value=0, max_value=self.config.num_horizons - 1
        )
        step_i = _require_strict_int(batch.step, "step", min_value=0)

        rv_np: np.ndarray | None = None
        if batch.row_valid_mask is not None:
            if isinstance(batch.row_valid_mask, Tensor) and batch.row_valid_mask.device != dev:
                raise ValueError(
                    f"row_valid_mask device ({batch.row_valid_mask.device}) != "
                    f"context_features device ({dev})"
                )
            rv_np = _validate_bool_mask_1d(batch.row_valid_mask, "row_valid_mask", expected_len=n)

        era_reset_np: np.ndarray | None = None
        if batch.era_reset_mask is not None:
            if isinstance(batch.era_reset_mask, Tensor) and batch.era_reset_mask.device != dev:
                raise ValueError(
                    f"era_reset_mask device ({batch.era_reset_mask.device}) != "
                    f"context_features device ({dev})"
                )
            era_reset_np = _validate_bool_mask_1d(
                batch.era_reset_mask, "era_reset_mask", expected_len=n
            )

        pids_np = validate_fm8_partition_ids_i64(
            batch.fm8_partition_ids, "fm8_partition_ids", expected_len=n, valid_mask=rv_np
        )
        ctx_ts_np = validate_mode_a_timestamps_i64(
            batch.context_ts_ns,
            "context_ts_ns",
            expected_len=n,
            allow_pre_1926=self.config.allow_pre_1926,
            allow_padding=(rv_np is not None),
            active_mask=rv_np,
        )
        tgt_ts_np = validate_mode_a_timestamps_i64(
            batch.target_ts_ns,
            "target_ts_ns",
            expected_len=n,
            allow_pre_1926=self.config.allow_pre_1926,
            allow_padding=(rv_np is not None),
            active_mask=rv_np,
        )
        active_rows_np = np.ones((n,), dtype=np.bool_) if rv_np is None else rv_np.copy()
        if bool(np.any(active_rows_np & (tgt_ts_np <= ctx_ts_np))):
            bad_i = int(np.flatnonzero(active_rows_np & (tgt_ts_np <= ctx_ts_np))[0])
            raise ValueError(
                f"TEMPORAL_CAUSALITY_VIOLATION at row {bad_i}: "
                f"target_ts_ns ({int(tgt_ts_np[bad_i])}) <= context_ts_ns ({int(ctx_ts_np[bad_i])})"
            )

        # Unconditionally validate batch_max_train_ts_ns when provided (Mode A + JEPA maturity).
        b_max_ts: int | None = None
        if batch.batch_max_train_ts_ns is not None:
            b_max_arr = validate_mode_a_timestamps_i64(
                [batch.batch_max_train_ts_ns],
                "batch_max_train_ts_ns",
                allow_pre_1926=self.config.allow_pre_1926,
            )
            b_max_ts = int(b_max_arr[0])
            if bool(np.any(active_rows_np & (ctx_ts_np > b_max_ts))):
                bad_c = int(np.flatnonzero(active_rows_np & (ctx_ts_np > b_max_ts))[0])
                raise ValueError(
                    f"TEMPORAL_MATURITY_VIOLATION at row {bad_c}: "
                    f"context_ts_ns ({int(ctx_ts_np[bad_c])}) > "
                    f"batch_max_train_ts_ns ({b_max_ts})"
                )

        ctx_era_np = validate_era_tags_i8(
            batch.context_era_tags,
            "context_era_tags",
            allowed_ndims=(2,),
            expected_shape=(n, f_dim),
        )
        tgt_era_np = (
            ctx_era_np
            if batch.target_era_tags is None
            else validate_era_tags_i8(
                batch.target_era_tags,
                "target_era_tags",
                allowed_ndims=(2,),
                expected_shape=(n, f_dim),
            )
        )

        # Validate ALL optional High-SNR observable fields BEFORE enabled=False bypass.
        obs_ts_np: np.ndarray | None = None
        if batch.target_obs_ts_ns is not None:
            obs_ts_np = validate_mode_a_timestamps_i64(
                batch.target_obs_ts_ns,
                "target_obs_ts_ns",
                expected_len=n,
                allow_pre_1926=self.config.allow_pre_1926,
                allow_padding=(rv_np is not None),
                active_mask=rv_np,
            )
            if bool(np.any(active_rows_np & (obs_ts_np <= ctx_ts_np))):
                bad_o = int(np.flatnonzero(active_rows_np & (obs_ts_np <= ctx_ts_np))[0])
                raise ValueError(
                    f"OBSERVABLE_CAUSALITY_VIOLATION at row {bad_o}: "
                    f"target_obs_ts_ns ({int(obs_ts_np[bad_o])}) <= "
                    f"context_ts_ns ({int(ctx_ts_np[bad_o])})"
                )
            if b_max_ts is not None and bool(np.any(active_rows_np & (obs_ts_np > b_max_ts))):
                bad_m = int(np.flatnonzero(active_rows_np & (obs_ts_np > b_max_ts))[0])
                raise ValueError(
                    f"OBSERVABLE_MATURITY_VIOLATION at row {bad_m}: "
                    f"target_obs_ts_ns ({int(obs_ts_np[bad_m])}) > "
                    f"batch_max_train_ts_ns ({b_max_ts})"
                )

        if b_max_ts is not None and bool(np.any(active_rows_np & (tgt_ts_np > b_max_ts))):
            bad_t = int(np.flatnonzero(active_rows_np & (tgt_ts_np > b_max_ts))[0])
            raise ValueError(
                f"TEMPORAL_MATURITY_VIOLATION at row {bad_t}: "
                f"target_ts_ns ({int(tgt_ts_np[bad_t])}) > "
                f"batch_max_train_ts_ns ({b_max_ts})"
            )

        obs_era_np: np.ndarray | None = None
        if batch.observable_era_tags is not None:
            obs_era_np = validate_era_tags_i8(
                batch.observable_era_tags,
                "observable_era_tags",
                allowed_ndims=(2,),
                expected_shape=(n, self.config.num_observables),
            )
        if batch.observable_targets is not None:
            assert_strict_ieee_fp32_runtime(
                batch.observable_targets,
                device=dev,
                allow_fp64_tensors=False,
                require_finite=False,
            )
            if not isinstance(batch.observable_targets, Tensor):
                raise TypeError(
                    "observable_targets must be torch.Tensor, "
                    f"got {type(batch.observable_targets).__name__}"
                )
            if tuple(batch.observable_targets.shape) != (n, self.config.num_observables):
                raise ValueError(
                    f"observable_targets shape {tuple(batch.observable_targets.shape)} != "
                    f"({n}, {self.config.num_observables})"
                )
            if obs_ts_np is None:
                raise ValueError(
                    "OBSERVABLE_CAUSALITY_VIOLATION: target_obs_ts_ns is required when "
                    "observable_targets is provided"
                )
            if b_max_ts is None:
                raise ValueError(
                    "OBSERVABLE_MATURITY_VIOLATION: batch_max_train_ts_ns is required when "
                    "observable_targets is provided"
                )
            if obs_era_np is None:
                obs_era_np = np.ones((n, self.config.num_observables), dtype=np.int8)

        # Validate ALL optional F5 / B1 fields across ALL 5 families BEFORE enabled=False bypass.
        f5_q_era_np: np.ndarray | None = None
        if batch.f5_quantile_era_tags is not None:
            f5_q_era_np = validate_era_tags_i8(
                batch.f5_quantile_era_tags,
                "f5_quantile_era_tags",
                allowed_ndims=(2,),
                expected_shape=(n, self.config.num_horizons),
            )
        if batch.f5_quantile_targets is not None:
            assert_strict_ieee_fp32_runtime(
                batch.f5_quantile_targets,
                device=dev,
                allow_fp64_tensors=False,
                require_finite=False,
            )
            if not isinstance(batch.f5_quantile_targets, Tensor):
                raise TypeError(
                    "f5_quantile_targets must be torch.Tensor, "
                    f"got {type(batch.f5_quantile_targets).__name__}"
                )
            if tuple(batch.f5_quantile_targets.shape) != (n, self.config.num_horizons):
                raise ValueError(
                    f"f5_quantile_targets shape {tuple(batch.f5_quantile_targets.shape)} != "
                    f"({n}, {self.config.num_horizons})"
                )
            if f5_q_era_np is None:
                f5_q_era_np = np.ones((n, self.config.num_horizons), dtype=np.int8)

        b1_era_np: np.ndarray | None = None
        if batch.b1_teacher_era_tags is not None:
            b1_era_np = validate_era_tags_i8(
                batch.b1_teacher_era_tags,
                "b1_teacher_era_tags",
                allowed_ndims=(2,),
                expected_shape=(n, self.config.num_horizons),
            )
        b1_mat_np: np.ndarray | None = None
        if batch.b1_teacher_matured_ts_ns is not None:
            b1_mat_np = validate_mode_a_timestamps_i64(
                batch.b1_teacher_matured_ts_ns,
                "b1_teacher_matured_ts_ns",
                expected_len=n,
                allow_pre_1926=self.config.allow_pre_1926,
                allow_padding=True,
            )
            b1_row_act = active_rows_np & (
                np.any(b1_era_np >= 0, axis=1)
                if b1_era_np is not None
                else np.ones((n,), dtype=np.bool_)
            )
            if bool(np.any(b1_row_act & (b1_mat_np == PADDING_TS_NS))):
                raise ValueError("b1_teacher_matured_ts_ns contains PADDING_TS_NS on an active row")
            if bool(np.any(b1_row_act & (b1_mat_np >= ctx_ts_np))):
                bi = int(np.flatnonzero(b1_row_act & (b1_mat_np >= ctx_ts_np))[0])
                raise ValueError(
                    f"B1_MATURITY_FIREWALL_VIOLATION at row {bi}: "
                    f"teacher_matured_ts_ns ({int(b1_mat_np[bi])}) >= "
                    f"decision_ts_ns ({int(ctx_ts_np[bi])})"
                )
        if batch.b1_teacher_oof_pred is not None:
            assert_strict_ieee_fp32_runtime(
                batch.b1_teacher_oof_pred,
                device=dev,
                allow_fp64_tensors=False,
                require_finite=False,
            )
            if not isinstance(batch.b1_teacher_oof_pred, Tensor):
                raise TypeError(
                    "b1_teacher_oof_pred must be torch.Tensor, "
                    f"got {type(batch.b1_teacher_oof_pred).__name__}"
                )
            if tuple(batch.b1_teacher_oof_pred.shape) != (n, self.config.num_horizons):
                raise ValueError(
                    f"b1_teacher_oof_pred shape {tuple(batch.b1_teacher_oof_pred.shape)} != "
                    f"({n}, {self.config.num_horizons})"
                )
            if b1_mat_np is None:
                raise ValueError(
                    "B1_MATURITY_FIREWALL_VIOLATION: b1_teacher_matured_ts_ns is required when "
                    "b1_teacher_oof_pred is provided"
                )
            if b1_era_np is None:
                b1_era_np = np.ones((n, self.config.num_horizons), dtype=np.int8)

        # Exact enabled=False => 0.000e+00 bypass (after ALL #1934, FM-8, Mode A & firewall checks).
        if not self.config.enabled:
            zero_s = torch.zeros((), dtype=torch.float32, device=dev)
            uniq_p = sorted(
                {int(p) for p in pids_np.tolist() if int(p) != INACTIVE_FM8_PARTITION_ID}
            )
            return PretrainStepOutput(
                total_loss=zero_s,
                raw_total_loss_fp64=0.0,
                context_latents=torch.zeros(
                    (n, self.config.latent_dim), dtype=torch.float32, device=dev
                ),
                predicted_latents=torch.zeros(
                    (n, self.config.latent_dim), dtype=torch.float32, device=dev
                ),
                target_latents=torch.zeros(
                    (n, self.config.latent_dim), dtype=torch.float32, device=dev
                ),
                auxiliary_residual=torch.zeros(
                    (n, self.config.latent_dim), dtype=torch.float32, device=dev
                ),
                observable_preds=torch.zeros(
                    (n, self.config.num_observables), dtype=torch.float32, device=dev
                ),
                per_partition_losses={
                    p: torch.zeros((), dtype=torch.float32, device=dev) for p in uniq_p
                },
                per_partition_effective_rank={p: 0.0 for p in uniq_p},
                effective_rank=0.0,
                task_telemetry={},
                per_partition_telemetry={p: {} for p in uniq_p},
                router_probs=(
                    torch.zeros((n, self.config.num_tools), dtype=torch.float32, device=dev)
                    if self.config.family_id == "F4"
                    else None
                ),
                router_entropy_by_partition={},
                f4_contractive_sigma_max=None,
                f5_quantiles=(
                    torch.zeros(
                        (n, self.config.num_horizons, _NUM_CANONICAL_19Q),
                        dtype=torch.float32,
                        device=dev,
                    )
                    if self.config.family_id == "F5"
                    else None
                ),
                f1_reset_count=0,
                nonfinite_partition_ids=(),
                enabled=False,
                family_id=self.config.family_id,
            )

        # F1 era-boundary reset counting (strictly within-partition).
        f1_reset_count = 0
        if self.config.family_id == "F1" and bool(np.any(active_rows_np)):
            act_idx_np = np.flatnonzero(active_rows_np)
            em_sub = None if era_reset_np is None else era_reset_np[act_idx_np]
            reset_mask = detect_era_boundary_resets(
                ctx_ts_np[act_idx_np],
                pids_np[act_idx_np],
                explicit_reset_mask=em_sub,
                allow_pre_1926=self.config.allow_pre_1926,
            )
            f1_reset_count = int(reset_mask.sum().item())

        # Group active rows strictly by FM-8 partition ID (0.000e+00 cross-market bleed!).
        rows_by_pid: dict[int, list[int]] = {}
        for i in range(n):
            if not bool(active_rows_np[i]):
                continue
            pid = int(pids_np[i])
            if pid != INACTIVE_FM8_PARTITION_ID:
                rows_by_pid.setdefault(pid, []).append(i)

        ctx_latents_out = torch.zeros((n, self.config.latent_dim), dtype=torch.float32, device=dev)
        pred_latents_out = torch.zeros((n, self.config.latent_dim), dtype=torch.float32, device=dev)
        tgt_latents_out = torch.zeros((n, self.config.latent_dim), dtype=torch.float32, device=dev)
        aux_res_out = torch.zeros((n, self.config.latent_dim), dtype=torch.float32, device=dev)
        obs_preds_out = torch.zeros(
            (n, self.config.num_observables), dtype=torch.float32, device=dev
        )
        router_probs_out = (
            torch.zeros((n, self.config.num_tools), dtype=torch.float32, device=dev)
            if self.config.family_id == "F4"
            else None
        )
        f5_q_out = (
            torch.zeros(
                (n, self.config.num_horizons, _NUM_CANONICAL_19Q),
                dtype=torch.float32,
                device=dev,
            )
            if self.config.family_id == "F5"
            else None
        )

        per_part_losses_32: dict[int, Tensor] = {}
        per_part_losses_64: list[Tensor] = []
        per_part_eff_rank: dict[int, float] = {}
        per_part_telemetry: dict[int, dict[str, TaskLossTelemetry]] = {}
        router_ent_by_part: dict[int, float] = {}
        nonfinite_pids: list[int] = []
        f4_sigma_max: float | None = None
        raw_total_fp64 = 0.0
        any_f1_jepa_active = False
        any_f4_router_active = False

        # Adaptive VICReg target variance (SO(2) unit pairs have per-coord std <= 1/sqrt(2)).
        gamma_eff = (
            min(self.config.vicreg_gamma, _INV_SQRT2)
            if self.recipe.preserve_unit_norm_so2
            else self.config.vicreg_gamma
        )

        for pid in sorted(rows_by_pid.keys()):
            rows = rows_by_pid[pid]
            idx_np = np.asarray(rows, dtype=np.int64)
            idx_t = torch.from_numpy(idx_np).to(device=dev)
            np_rows = len(rows)

            c_era_p_np = ctx_era_np[idx_np]
            t_era_p_np = tgt_era_np[idx_np]
            c_act_p = torch.from_numpy(c_era_p_np >= 0).to(device=dev)
            t_act_p = torch.from_numpy(t_era_p_np >= 0).to(device=dev)

            x_ctx_raw_p = ctx.index_select(0, idx_t)
            x_tgt_raw_p = tgt.index_select(0, idx_t)

            # Check finiteness ONLY on active (EraTag >= 0) entries inside THIS partition!
            bad_nf = bool((c_act_p & (~torch.isfinite(x_ctx_raw_p))).any().item()) or bool(
                (t_act_p & (~torch.isfinite(x_tgt_raw_p))).any().item()
            )
            if not bad_nf and batch.observable_targets is not None and obs_era_np is not None:
                o_act_chk = torch.from_numpy(obs_era_np[idx_np] >= 0).to(device=dev)
                o_raw_chk = batch.observable_targets.index_select(0, idx_t)
                bad_nf = bool((o_act_chk & (~torch.isfinite(o_raw_chk))).any().item())
            if (
                not bad_nf
                and self.config.family_id == "F5"
                and batch.f5_quantile_targets is not None
                and f5_q_era_np is not None
            ):
                q_act_chk = torch.from_numpy(f5_q_era_np[idx_np] >= 0).to(device=dev)
                q_raw_chk = batch.f5_quantile_targets.index_select(0, idx_t)
                bad_nf = bool((q_act_chk & (~torch.isfinite(q_raw_chk))).any().item())
            if (
                not bad_nf
                and self.config.family_id == "F5"
                and batch.b1_teacher_oof_pred is not None
                and b1_era_np is not None
            ):
                b1_act_chk = torch.from_numpy(b1_era_np[idx_np] >= 0).to(device=dev)
                b1_raw_chk = batch.b1_teacher_oof_pred.index_select(0, idx_t)
                bad_nf = bool((b1_act_chk & (~torch.isfinite(b1_raw_chk))).any().item())

            if bad_nf:
                if self.config.partition_nonfinite_policy == "raise":
                    raise ValueError(
                        f"Non-finite active input (NaN/Inf) detected in FM-8 partition {pid}."
                    )
                nonfinite_pids.append(pid)
                z_zero = torch.zeros((), dtype=torch.float32, device=dev)
                per_part_losses_32[pid] = z_zero
                per_part_eff_rank[pid] = 0.0
                per_part_telemetry[pid] = {}
                continue

            # Zero out ERA_ABSENT (-1) cells BEFORE ANY arithmetic (zero NaN/garbage grad leak!).
            x_ctx_p = torch.where(c_act_p, x_ctx_raw_p, torch.zeros_like(x_ctx_raw_p))
            x_tgt_p = torch.where(t_act_p, x_tgt_raw_p, torch.zeros_like(x_tgt_raw_p))
            row_has_ctx = c_act_p.any(dim=-1)
            row_has_tgt = t_act_p.any(dim=-1)
            row_jepa_act = row_has_ctx & row_has_tgt

            z_ctx_p = self.jepa.encode_context(x_ctx_p)
            aux_hidden_p = F.silu(self.aux_residual_in(z_ctx_p))
            if (
                self.config.family_id == "F1"
                and self.f1_k_proj is not None
                and self.f1_v_proj is not None
            ):
                aux_hidden_p = aux_hidden_p + (
                    torch.sigmoid(self.f1_k_proj(z_ctx_p)) * self.f1_v_proj(z_ctx_p)
                )
            elif self.config.family_id == "F4" and self.f4_contractive_core is not None:
                aux_hidden_p = aux_hidden_p + F.silu(self.f4_contractive_core(z_ctx_p))
            aux_p = self.aux_residual_out(aux_hidden_p)
            z_bridged_p = z_ctx_p + aux_p
            if self.recipe.preserve_unit_norm_so2:
                z_bridged_p = project_so2_unit_pairs_fp64(z_bridged_p).to(dtype=torch.float32)

            z_pred_p = self.jepa.predict_target(z_bridged_p, h_slot)
            z_tgt_p = self.jepa.encode_target_nograd(x_tgt_p)
            obs_pred_p = self.obs_head(z_bridged_p)

            # Mask fully ERA_ABSENT rows in emitted representation tensors.
            rm_lat = row_has_ctx.unsqueeze(-1)
            ctx_latents_out = ctx_latents_out.index_copy(
                0, idx_t, torch.where(rm_lat, z_ctx_p, torch.zeros_like(z_ctx_p))
            )
            pred_latents_out = pred_latents_out.index_copy(
                0, idx_t, torch.where(rm_lat, z_pred_p, torch.zeros_like(z_pred_p))
            )
            tgt_latents_out = tgt_latents_out.index_copy(
                0,
                idx_t,
                torch.where(row_has_tgt.unsqueeze(-1), z_tgt_p, torch.zeros_like(z_tgt_p)),
            )
            aux_res_out = aux_res_out.index_copy(
                0, idx_t, torch.where(rm_lat, aux_p, torch.zeros_like(aux_p))
            )
            obs_preds_out = obs_preds_out.index_copy(
                0, idx_t, torch.where(rm_lat, obs_pred_p, torch.zeros_like(obs_pred_p))
            )

            eff_rank_p = compute_effective_rank_fp64(z_ctx_p.detach(), active_mask=row_has_ctx)
            per_part_eff_rank[pid] = eff_rank_p

            part_raw: dict[str, Tensor] = {}
            part_counts: dict[str, tuple[int, int]] = {}
            part_ranks: dict[str, float] = {}

            # 1) Causal Latent JEPA loss (SO(2) geodesic for F2; Huber for F1/F3/F4/F5).
            n_jepa = int(row_jepa_act.sum().item())
            if self.recipe.preserve_unit_norm_so2:
                l_jepa = so2_geodesic_angular_loss_fp64(z_pred_p, z_tgt_p, active_mask=row_jepa_act)
            else:
                l_jepa, _ = _masked_huber_fp64(
                    z_pred_p,
                    z_tgt_p,
                    row_jepa_act.unsqueeze(-1).expand_as(z_pred_p),
                    delta=self.config.huber_delta,
                )
            part_raw["jepa"] = l_jepa
            part_counts["jepa"] = (n_jepa, np_rows)
            part_ranks["jepa"] = eff_rank_p

            # 2) Within-partition FM-8 VICReg anti-collapse loss (reusing market_physics_jepa.py).
            pids_p_t = torch.full((np_rows,), pid, dtype=torch.int64, device=dev)
            vic = vicreg_anticollapse_loss_fp64(
                z_ctx_p,
                valid_mask=row_has_ctx,
                fm8_partition_ids=pids_p_t,
                gamma=gamma_eff,
                eps=self.config.vicreg_eps,
                var_weight=self.recipe.default_vicreg_var_weight,
                cov_weight=self.recipe.default_vicreg_cov_weight,
            )
            part_raw["vicreg"] = vic.total_anticollapse_loss
            part_counts["vicreg"] = (vic.n_valid_samples if vic.active else 0, np_rows)
            part_ranks["vicreg"] = eff_rank_p

            # 3) High-SNR observable forecasting loss.
            if batch.observable_targets is not None and obs_era_np is not None:
                o_tgt_p = batch.observable_targets.index_select(0, idx_t)
                o_act_p = torch.from_numpy(obs_era_np[idx_np] >= 0).to(device=dev) & rm_lat
                l_obs, n_obs = _masked_huber_fp64(
                    obs_pred_p, o_tgt_p, o_act_p, delta=self.config.huber_delta
                )
                part_raw["obs_physics"] = l_obs
                part_counts["obs_physics"] = (n_obs, np_rows * self.config.num_observables)
                part_ranks["obs_physics"] = eff_rank_p
            else:
                part_raw["obs_physics"] = (z_ctx_p.to(dtype=torch.float64) * 0.0).sum()
                part_counts["obs_physics"] = (0, np_rows * self.config.num_observables)
                part_ranks["obs_physics"] = eff_rank_p

            # 4) MAE-Fin deterministic causal block reconstruction (ERA_ABSENT never masked!).
            mae_mask_p = build_causal_block_feature_mask(
                c_era_p_np,
                fm8_partition_ids=pids_np[idx_np],
                session_ts_ns=ctx_ts_np[idx_np],
                mask_ratio=self.config.mae_mask_ratio,
                block_size=self.config.mae_block_size,
                seed=self.config.seed,
                step=step_i,
                allow_pre_1926=self.config.allow_pre_1926,
            ).to(device=dev)
            mae_mask_p = mae_mask_p & c_act_p
            n_mae = int(mae_mask_p.sum().item())
            if n_mae > 0:
                x_rec_p = self.mae_head(x_ctx_p, mae_mask_p, self.jepa)
                l_mae, _ = _masked_huber_fp64(
                    x_rec_p, x_ctx_p.detach(), mae_mask_p, delta=self.config.huber_delta
                )
            else:
                l_mae = (x_ctx_p.to(dtype=torch.float64) * 0.0).sum()
            part_raw["mae_fin"] = l_mae
            part_counts["mae_fin"] = (n_mae, int(c_act_p.sum().item()))
            part_ranks["mae_fin"] = eff_rank_p

            # 5) Family-specific auxiliary objectives (partition-local terms ONLY here;
            # weight-only F1/F4 global penalties are evaluated ONCE outside the partition loop
            # so gradient scale is strictly 1.000000x invariant across 1..9 active FM-8 markets!).
            if self.config.family_id == "F1":
                if n_jepa > 0:
                    any_f1_jepa_active = True
            elif self.config.family_id == "F2":
                # Smooth within-partition Kuramoto dispersion regularizer (anti-phase-collapse).
                if int(row_has_ctx.sum().item()) >= 2:
                    u_act = project_so2_unit_pairs_fp64(z_ctx_p[row_has_ctx]).reshape(
                        -1, self.config.latent_dim // 2, 2
                    )
                    mean_vec = u_act.mean(dim=0)  # (K, 2)
                    l_disp = mean_vec.pow(2).sum(dim=-1).mean()
                    part_raw["f2_so2_dispersion"] = l_disp
                    part_counts["f2_so2_dispersion"] = (int(row_has_ctx.sum().item()), np_rows)
                else:
                    part_raw["f2_so2_dispersion"] = (z_ctx_p.to(dtype=torch.float64) * 0.0).sum()
                    part_counts["f2_so2_dispersion"] = (0, np_rows)
                part_ranks["f2_so2_dispersion"] = eff_rank_p
            elif self.config.family_id == "F3":
                loo_res = loo_mc_jepa_factor_loss_fp64(
                    z_bridged_p,
                    z_tgt_p,
                    fm8_partition_ids=pids_np[idx_np],
                    session_ts_ns=ctx_ts_np[idx_np],
                    active_mask=row_jepa_act,
                    self_proj=self.f3_self_proj,
                    factor_proj=self.f3_factor_proj,
                    huber_delta=self.config.huber_delta,
                    allow_pre_1926=self.config.allow_pre_1926,
                    return_centroids=False,
                )
                l_loo_map, n_loo = loo_res[0], int(loo_res[1])
                part_raw["f3_loo_mc_jepa"] = l_loo_map.get(
                    pid, (z_ctx_p.to(dtype=torch.float64) * 0.0).sum()
                )
                part_counts["f3_loo_mc_jepa"] = (n_loo, np_rows)
                part_ranks["f3_loo_mc_jepa"] = eff_rank_p
            elif (
                self.config.family_id == "F4"
                and self.f4_tool_router is not None
                and self.f4_contractive_core is not None
                and router_probs_out is not None
            ):
                r_logits_p = self.f4_tool_router(z_bridged_p)
                r_probs_p = torch.softmax(r_logits_p.to(dtype=torch.float64), dim=-1).to(
                    dtype=torch.float32
                )
                router_probs_out = router_probs_out.index_copy(
                    0, idx_t, torch.where(rm_lat, r_probs_p, torch.zeros_like(r_probs_p))
                )
                r_loss_map, r_ent_map = router_entropy_kl_loss_fp64(
                    r_logits_p,
                    fm8_partition_ids=pids_np[idx_np],
                    active_mask=row_has_ctx,
                    min_entropy_ratio=self.config.f4_min_entropy_ratio,
                    kl_tolerance=self.config.f4_kl_tolerance,
                )
                n_r_act = int(row_has_ctx.sum().item())
                part_raw["f4_router_kl"] = r_loss_map.get(
                    pid, (r_logits_p.to(dtype=torch.float64) * 0.0).sum()
                )
                part_counts["f4_router_kl"] = (n_r_act, np_rows)
                part_ranks["f4_router_kl"] = eff_rank_p
                router_ent_by_part[pid] = r_ent_map.get(pid, 0.0)
                if n_r_act > 0:
                    any_f4_router_active = True
            elif (
                self.config.family_id == "F5"
                and self.f5_quantile_head is not None
                and f5_q_out is not None
            ):
                q_pred_p = self.f5_quantile_head(z_bridged_p)
                f5_q_out = f5_q_out.index_copy(
                    0,
                    idx_t,
                    torch.where(rm_lat.unsqueeze(-1), q_pred_p, torch.zeros_like(q_pred_p)),
                )
                if batch.f5_quantile_targets is not None and f5_q_era_np is not None:
                    ql_map, n_q = quantile_crps_pinball_loss_fp64(
                        q_pred_p,
                        batch.f5_quantile_targets.index_select(0, idx_t),
                        fm8_partition_ids=pids_np[idx_np],
                        era_tags=f5_q_era_np[idx_np],
                        row_valid_mask=row_has_ctx,
                    )
                    part_raw["f5_crps_quantiles"] = ql_map.get(
                        pid, (q_pred_p.to(dtype=torch.float64) * 0.0).sum()
                    )
                    part_counts["f5_crps_quantiles"] = (n_q, np_rows * self.config.num_horizons)
                else:
                    part_raw["f5_crps_quantiles"] = (q_pred_p.to(dtype=torch.float64) * 0.0).sum()
                    part_counts["f5_crps_quantiles"] = (0, np_rows * self.config.num_horizons)
                part_ranks["f5_crps_quantiles"] = eff_rank_p

                if (
                    batch.b1_teacher_oof_pred is not None
                    and b1_mat_np is not None
                    and b1_era_np is not None
                ):
                    q_med_p = q_pred_p[..., _MEDIAN_19Q_IDX]
                    dl_map, n_d = b1_oof_residual_distillation_loss_fp64(
                        q_med_p,
                        batch.b1_teacher_oof_pred.index_select(0, idx_t),
                        teacher_matured_ts_ns=b1_mat_np[idx_np],
                        decision_ts_ns=ctx_ts_np[idx_np],
                        fm8_partition_ids=pids_np[idx_np],
                        era_tags=b1_era_np[idx_np],
                        row_valid_mask=row_has_ctx,
                        huber_delta=self.config.huber_delta,
                        allow_pre_1926=self.config.allow_pre_1926,
                    )
                    part_raw["f5_b1_distill"] = dl_map.get(
                        pid, (q_pred_p.to(dtype=torch.float64) * 0.0).sum()
                    )
                    part_counts["f5_b1_distill"] = (n_d, np_rows * self.config.num_horizons)
                else:
                    part_raw["f5_b1_distill"] = (q_pred_p.to(dtype=torch.float64) * 0.0).sum()
                    part_counts["f5_b1_distill"] = (0, np_rows * self.config.num_horizons)
                part_ranks["f5_b1_distill"] = eff_rank_p

            part_loss_64, part_rec = self.balancer.combine(
                raw_losses=part_raw,
                active_counts=part_counts,
                effective_ranks=part_ranks,
                fixed_weights=self._fixed_weights,
                use_uncertainty=self.config.use_uncertainty_balancer,
            )
            per_part_losses_64.append(part_loss_64)
            per_part_losses_32[pid] = _guard_autograd_fp32(
                part_loss_64.to(dtype=torch.float32), module=self
            )
            per_part_telemetry[pid] = part_rec
            raw_total_fp64 += sum(t.raw_loss for t in part_rec.values() if t.n_active > 0)

        # Sum partition losses directly (NO division by partition count => 0.000e+00 FM-8 bleed!).
        if per_part_losses_64:
            total_64 = torch.stack(per_part_losses_64).sum()
        else:
            total_64 = torch.zeros((), dtype=torch.float64, device=dev)

        clean_pids = [p for p in sorted(per_part_telemetry.keys()) if per_part_telemetry[p]]
        clean_ranks = [per_part_eff_rank[p] for p in clean_pids]
        mean_eff_rank = float(sum(clean_ranks) / float(len(clean_ranks))) if clean_ranks else 0.0

        # Evaluate shared weight-only F1/F4 penalties ONCE outside the partition loop
        # (exact 1.000000x invariance regardless of active FM-8 partition count K in 1..9!).
        global_rec: dict[str, TaskLossTelemetry] = {}
        if clean_pids and self.config.family_id == "F1":
            l_ortho = self._f1_orthogonality_penalty_fp64(dev)
            g_loss_64, global_rec = self.balancer.combine(
                raw_losses={"f1_mem_ortho": l_ortho},
                active_counts={"f1_mem_ortho": (1 if any_f1_jepa_active else 0, 1)},
                effective_ranks={"f1_mem_ortho": mean_eff_rank},
                fixed_weights=self._fixed_weights,
                use_uncertainty=self.config.use_uncertainty_balancer,
            )
            if any_f1_jepa_active:
                total_64 = total_64 + g_loss_64
                raw_total_fp64 += sum(t.raw_loss for t in global_rec.values() if t.n_active > 0)
        elif clean_pids and self.config.family_id == "F4" and self.f4_contractive_core is not None:
            l_con, sig_max = contractive_spectral_penalty_fp64(
                self.f4_contractive_core.weight,
                spectral_cap=self.config.f4_contractive_spectral_cap,
            )
            f4_sigma_max = sig_max
            g_loss_64, global_rec = self.balancer.combine(
                raw_losses={"f4_contractive": l_con},
                active_counts={"f4_contractive": (1 if any_f4_router_active else 0, 1)},
                effective_ranks={"f4_contractive": mean_eff_rank},
                fixed_weights=self._fixed_weights,
                use_uncertainty=self.config.use_uncertainty_balancer,
            )
            if any_f4_router_active:
                total_64 = total_64 + g_loss_64
                raw_total_fp64 += sum(t.raw_loss for t in global_rec.values() if t.n_active > 0)

        total_32 = _guard_autograd_fp32(total_64.to(dtype=torch.float32), module=self)

        # Aggregate exact FP64 task telemetry across clean partitions + hoisted global regularizers.
        agg_telemetry: dict[str, TaskLossTelemetry] = {}
        for nm in self.task_names:
            if nm in global_rec:
                agg_telemetry[nm] = global_rec[nm]
                continue
            tels = [per_part_telemetry[p][nm] for p in clean_pids if nm in per_part_telemetry[p]]
            if not tels:
                continue
            sum_act = sum(t.n_active for t in tels)
            sum_tot = sum(t.n_total for t in tels)
            active_tels = [t for t in tels if t.n_active > 0]
            sum_raw = sum(t.raw_loss for t in active_tels)
            sum_wloss = sum(t.weighted_loss for t in active_tels)
            mean_w = (
                sum(t.weight for t in active_tels) / float(len(active_tels)) if active_tels else 0.0
            )
            mean_er = sum(t.effective_rank for t in tels) / float(len(tels))
            agg_telemetry[nm] = TaskLossTelemetry(
                task_name=nm,
                raw_loss=float(sum_raw),
                log_var=float(tels[0].log_var),
                weight=float(mean_w),
                weighted_loss=float(sum_wloss),
                active_fraction=(float(sum_act) / float(sum_tot) if sum_tot > 0 else 0.0),
                effective_rank=float(mean_er),
                n_active=int(sum_act),
                n_total=int(sum_tot),
            )

        return PretrainStepOutput(
            total_loss=total_32,
            raw_total_loss_fp64=float(raw_total_fp64),
            context_latents=ctx_latents_out,
            predicted_latents=pred_latents_out,
            target_latents=tgt_latents_out,
            auxiliary_residual=aux_res_out,
            observable_preds=obs_preds_out,
            per_partition_losses=per_part_losses_32,
            per_partition_effective_rank=per_part_eff_rank,
            effective_rank=mean_eff_rank,
            task_telemetry=agg_telemetry,
            per_partition_telemetry=per_part_telemetry,
            router_probs=router_probs_out,
            router_entropy_by_partition=router_ent_by_part,
            f4_contractive_sigma_max=f4_sigma_max,
            f5_quantiles=f5_q_out,
            f1_reset_count=f1_reset_count,
            nonfinite_partition_ids=tuple(nonfinite_pids),
            enabled=True,
            family_id=self.config.family_id,
        )

    def train_step(
        self,
        batch: PretrainWorldModelBatch,
        optimizer: torch.optim.Optimizer,
        *,
        step: int,
        total_steps: int,
        base_lr: float,
        warmup_frac: float | None = None,
        decay_frac: float | None = None,
        min_lr_ratio: float | None = None,
        decay_style: Literal["linear", "cosine", "sqrt"] = "linear",
        max_grad_norm: float = 1.0,
    ) -> PretrainTrainStepResult:
        """Execute one deterministic pure-FP32 WSD + FP64-clipped optimizer + EMA target step."""
        assert_strict_ieee_fp32_runtime(module=self)
        s_i = _require_strict_int(step, "step", min_value=0)
        t_i = _require_strict_int(total_steps, "total_steps", min_value=1)
        lr_base = _require_finite_float(base_lr, "base_lr", min_value=0.0, strict_min=True)
        gn_cap = _require_finite_float(
            max_grad_norm, "max_grad_norm", min_value=0.0, strict_min=True
        )
        wf = self.recipe.wsd_warmup_frac if warmup_frac is None else warmup_frac
        df = self.recipe.wsd_decay_frac if decay_frac is None else decay_frac
        mlr = self.recipe.wsd_min_lr_ratio if min_lr_ratio is None else min_lr_ratio

        mult = build_wsd_lr_multiplier(
            s_i,
            t_i,
            warmup_frac=wf,
            decay_frac=df,
            min_lr_ratio=mlr,
            decay_style=decay_style,
        )
        lr_applied = float(lr_base * mult)
        for group in optimizer.param_groups:
            group["lr"] = lr_applied

        optimizer.zero_grad(set_to_none=True)
        out = self.forward(batch)
        has_active = any(t.n_active > 0 for t in out.task_telemetry.values())
        if not self.config.enabled or not has_active or not out.total_loss.requires_grad:
            return PretrainTrainStepResult(
                output=out,
                lr_applied=lr_applied,
                ema_momentum_applied=1.0,
                grad_norm_fp64=0.0,
                step_applied=False,
            )

        guarded_backward(out.total_loss, module=self)

        # Global FP64 gradient norm clip (overflow-safe dyadic prescaling).
        grads = [p.grad for p in self.parameters() if p.requires_grad and p.grad is not None]
        if grads:
            max_g = max(float(g.detach().abs().amax().item()) for g in grads if g.numel() > 0)
            if not math.isfinite(max_g):
                raise ValueError("Non-finite gradient detected before clipping")
            if max_g > 0.0:
                _, exp_g = math.frexp(max_g)
                scale = math.ldexp(1.0, max(-1022, min(1023, exp_g - 1)))
                sq_sum = 0.0
                for g in grads:
                    g64 = g.detach().to(dtype=torch.float64) / scale
                    sq_sum += float((g64 * g64).sum().item())
                grad_norm = math.sqrt(sq_sum) * scale
                if grad_norm > gn_cap:
                    clip_coef = gn_cap / grad_norm
                    with torch.no_grad():
                        for g in grads:
                            g.copy_((g.to(dtype=torch.float64) * clip_coef).to(dtype=torch.float32))
            else:
                grad_norm = 0.0
        else:
            grad_norm = 0.0

        optimizer.step()
        self.balancer.clamp_log_vars_()
        ema_mom = self.update_ema_target(step=s_i, total_steps=t_i)
        assert_strict_ieee_fp32_runtime(module=self)
        return PretrainTrainStepResult(
            output=out,
            lr_applied=lr_applied,
            ema_momentum_applied=ema_mom,
            grad_norm_fp64=float(grad_norm),
            step_applied=True,
        )


# ---------------------------------------------------------------------------
# Component 3: WSD LR Schedule, Purged/Embargoed Multi-Era Curriculum & SNR Check
# ---------------------------------------------------------------------------


def build_wsd_lr_multiplier(
    step: int,
    total_steps: int,
    warmup_frac: float = 0.10,
    decay_frac: float = 0.20,
    min_lr_ratio: float = 0.05,
    *,
    decay_style: Literal["linear", "cosine", "sqrt"] = "linear",
) -> float:
    """Pure-Python/FP64 deterministic Warmup-Stable-Decay LR multiplier in ``[min_lr_ratio, 1.0]``.

    - Warmup (``u < warmup_frac``): linear ramp from ``min_lr_ratio`` up to ``1.0``.
    - Stable (``warmup_frac <= u <= 1.0 - decay_frac``): exact ``1.0``.
    - Decay (``u > 1.0 - decay_frac``): monotone decay down to ``min_lr_ratio``
      (``"linear"``, ``"cosine"``, or ``"sqrt"``).
    """
    t_steps = _require_strict_int(total_steps, "total_steps", min_value=1)
    s_i = _require_strict_int(step, "step", min_value=0, max_value=t_steps)
    wf = _require_finite_float(warmup_frac, "warmup_frac", min_value=0.0, max_value=1.0)
    df = _require_finite_float(decay_frac, "decay_frac", min_value=0.0, max_value=1.0)
    if wf + df > 1.0 or (wf == 1.0 and df > 0.0) or (df == 1.0 and wf > 0.0):
        raise ValueError(f"warmup_frac + decay_frac must be <= 1.0, got {wf} + {df} = {wf + df}")
    mlr = _require_finite_float(min_lr_ratio, "min_lr_ratio", min_value=0.0, max_value=1.0)
    if type(decay_style) is not str or decay_style not in ("linear", "cosine", "sqrt"):
        raise ValueError(f"decay_style must be 'linear', 'cosine', or 'sqrt', got {decay_style!r}")

    u = float(s_i) / float(t_steps)
    decay_start = max(wf, 1.0 - df)

    if s_i == 0 and wf > 0.0:
        return float(mlr)
    if s_i == t_steps and df > 0.0 and decay_start < 1.0:
        return float(mlr)

    if wf > 0.0 and u < wf:
        val = mlr + (1.0 - mlr) * (u / wf)
    elif df > 0.0 and u > decay_start:
        span = 1.0 - decay_start
        p = min(1.0, max(0.0, (u - decay_start) / span)) if span > 0.0 else 1.0
        if decay_style == "linear":
            val = 1.0 - (1.0 - mlr) * p
        elif decay_style == "cosine":
            val = mlr + 0.5 * (1.0 - mlr) * (1.0 + math.cos(math.pi * p))
        else:
            val = 1.0 - (1.0 - mlr) * math.sqrt(p)
    else:
        return 1.0
    return float(min(1.0, max(mlr, val)))


class CurriculumPhase(StrEnum):
    """3-phase WSD pre-training curriculum phases."""

    WARMUP_MACRO_VOL = "WARMUP_MACRO_VOL"
    STABLE_REGIME_BALANCED = "STABLE_REGIME_BALANCED"
    DECAY_RECENT_ERA = "DECAY_RECENT_ERA"


@dataclass(slots=True)
class CurriculumSessionStream:
    """Validated chronological session metadata for one dataset world."""

    dataset_world: str | UnifiedDatasetId
    session_ts_ns: Any
    label_mat_ts_ns: Any
    fm8_partition_ids: Any
    realized_vol_past: Any
    has_encyclopedia_overlay: Any | None = None
    allow_pre_1926: bool = False

    resolved_world: UnifiedDatasetId = UnifiedDatasetId.DATASET_1926_UNIFIED
    _session_ts_i64: np.ndarray | None = None
    _label_mat_i64: np.ndarray | None = None
    _fm8_i64: np.ndarray | None = None
    _vol_f64: np.ndarray | None = None
    _overlay_bool: np.ndarray | None = None

    def __post_init__(self) -> None:
        pre = _require_strict_bool(self.allow_pre_1926, "allow_pre_1926")
        self.resolved_world = resolve_pretrain_dataset_world(self.dataset_world)
        ts = validate_mode_a_timestamps_i64(self.session_ts_ns, "session_ts_ns", allow_pre_1926=pre)
        n = ts.shape[0]
        if n == 0:
            raise ValueError("CurriculumSessionStream session_ts_ns must be non-empty")
        mat = validate_mode_a_timestamps_i64(
            self.label_mat_ts_ns, "label_mat_ts_ns", expected_len=n, allow_pre_1926=pre
        )
        if bool(np.any(mat < ts)):
            bad = int(np.flatnonzero(mat < ts)[0])
            raise ValueError(
                f"label_mat_ts_ns ({int(mat[bad])}) < session_ts_ns ({int(ts[bad])}) at row {bad}"
            )
        pids = validate_fm8_partition_ids_i64(
            self.fm8_partition_ids, "fm8_partition_ids", expected_len=n
        )
        vol = _as_strict_float64_1d(
            self.realized_vol_past, "realized_vol_past", require_finite=True
        )
        if vol.shape[0] != n:
            raise ValueError(f"realized_vol_past length {vol.shape[0]} != {n}")
        if bool(np.any(vol < 0.0)):
            raise ValueError("realized_vol_past must be >= 0.0")

        if self.has_encyclopedia_overlay is None:
            ov = np.zeros((n,), dtype=np.bool_)
        elif isinstance(self.has_encyclopedia_overlay, np.ma.MaskedArray):
            raise TypeError("has_encyclopedia_overlay rejects numpy MaskedArray")
        elif isinstance(self.has_encyclopedia_overlay, collections.UserList):
            raise TypeError("has_encyclopedia_overlay rejects collections.UserList")
        elif isinstance(self.has_encyclopedia_overlay, Tensor):
            if self.has_encyclopedia_overlay.dtype != torch.bool:
                raise TypeError("has_encyclopedia_overlay Tensor must have bool dtype")
            ov = self.has_encyclopedia_overlay.detach().cpu().numpy().copy()
        elif type(self.has_encyclopedia_overlay) is np.ndarray:
            if self.has_encyclopedia_overlay.dtype != np.bool_:
                raise TypeError("has_encyclopedia_overlay ndarray must have bool dtype")
            ov = self.has_encyclopedia_overlay.copy()
        elif type(self.has_encyclopedia_overlay) in (list, tuple):
            for el in self.has_encyclopedia_overlay:
                if type(el) is not bool and not isinstance(el, np.bool_):
                    raise TypeError("has_encyclopedia_overlay must contain strict booleans")
            ov = np.asarray(self.has_encyclopedia_overlay, dtype=np.bool_)
        else:
            raise TypeError(
                "has_encyclopedia_overlay unsupported type "
                f"{type(self.has_encyclopedia_overlay).__name__}"
            )
        if ov.shape != (n,):
            raise ValueError(f"has_encyclopedia_overlay shape {ov.shape} != expected ({n},)")

        ts_c = ts.copy()
        mat_c = mat.copy()
        pids_c = pids.copy()
        vol_c = vol.copy()
        for internal_arr in (ts_c, mat_c, pids_c, vol_c, ov):
            internal_arr.setflags(write=False)
        self._session_ts_i64 = ts_c
        self._label_mat_i64 = mat_c
        self._fm8_i64 = pids_c
        self._vol_f64 = vol_c
        self._overlay_bool = ov


@dataclass(frozen=True, slots=True)
class MultiEraCurriculumConfig:
    """Configuration for ``MultiEraCurriculumSampler``."""

    window_len: int
    val_start_ts_ns: int
    embargo_ns: int = 0
    val_end_ts_ns: int | None = None
    allow_post_val_windows: bool = False
    warmup_frac: float = 0.15
    decay_frac: float = 0.20
    phase1_century_weight: float = 1.6
    phase1_modern_weight: float = 1.0
    phase2_overlay_boost: float = 1.25
    phase3_modern_weight: float = 4.0
    phase3_century_weight: float = 0.25
    phase3_recency_half_life_days: float = 365.0
    phase3_overlay_boost: float = 1.35
    deduplicate_overlap: bool = True
    allow_cross_stream_seam_windows: bool = False
    allow_pre_1926: bool = False
    seed: int = 42

    def __post_init__(self) -> None:
        _require_strict_int(self.window_len, "window_len", min_value=1)
        pre = _require_strict_bool(self.allow_pre_1926, "allow_pre_1926")
        vs = _require_strict_int(self.val_start_ts_ns, "val_start_ts_ns")
        if vs == INT64_MIN or vs == PADDING_TS_NS:
            raise ValueError("val_start_ts_ns cannot be INT64_MIN or PADDING_TS_NS")
        if vs > SEAL_CUTOFF_TS_NS:
            raise SealViolationError(
                f"MODE_A_PRE2024 SEAL VIOLATION: val_start_ts_ns ({vs}) > "
                f"SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS})"
            )
        lo = EARLIEST_PRE_1926_TS_NS if pre else EARLIEST_VALID_TS_NS
        if vs < lo:
            raise ValueError(f"val_start_ts_ns ({vs}) < earliest allowed bound ({lo})")
        _require_strict_int(self.embargo_ns, "embargo_ns", min_value=0)
        if self.val_end_ts_ns is not None:
            ve = _require_strict_int(self.val_end_ts_ns, "val_end_ts_ns")
            if ve < vs:
                raise ValueError(f"val_end_ts_ns ({ve}) must be >= val_start_ts_ns ({vs})")
            if ve > SEAL_CUTOFF_TS_NS:
                raise SealViolationError(
                    f"MODE_A_PRE2024 SEAL VIOLATION: val_end_ts_ns ({ve}) > "
                    f"SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS})"
                )
        allow_post = _require_strict_bool(self.allow_post_val_windows, "allow_post_val_windows")
        if allow_post and self.val_end_ts_ns is None:
            raise ValueError("allow_post_val_windows=True requires explicit val_end_ts_ns")
        wf = _require_finite_float(self.warmup_frac, "warmup_frac", min_value=0.0, max_value=1.0)
        df = _require_finite_float(self.decay_frac, "decay_frac", min_value=0.0, max_value=1.0)
        if wf + df > 1.0 or (wf == 1.0 and df > 0.0) or (df == 1.0 and wf > 0.0):
            raise ValueError(f"warmup_frac + decay_frac must be <= 1.0, got {wf + df}")
        for nm, val in (
            ("phase1_century_weight", self.phase1_century_weight),
            ("phase1_modern_weight", self.phase1_modern_weight),
            ("phase2_overlay_boost", self.phase2_overlay_boost),
            ("phase3_modern_weight", self.phase3_modern_weight),
            ("phase3_century_weight", self.phase3_century_weight),
            ("phase3_recency_half_life_days", self.phase3_recency_half_life_days),
            ("phase3_overlay_boost", self.phase3_overlay_boost),
        ):
            _require_finite_float(val, nm, min_value=0.0, strict_min=True)
        _require_strict_bool(self.deduplicate_overlap, "deduplicate_overlap")
        _require_strict_bool(
            self.allow_cross_stream_seam_windows, "allow_cross_stream_seam_windows"
        )
        _require_strict_int(self.seed, "seed")


@dataclass(frozen=True, slots=True)
class CurriculumWindow:
    """Single contiguous, single-``FM-8`` chronological pre-training window."""

    window_id: int
    fm8_partition_id: int
    dataset_world: UnifiedDatasetId
    session_ts_ns: np.ndarray
    label_mat_ts_ns: np.ndarray
    source_indices: np.ndarray
    causal_vol_regime: Literal["low", "mid", "high"]
    causal_prior_bucket_count: int
    has_encyclopedia_overlay_frac: float
    is_modern_era: bool
    source_stream_indices: np.ndarray
    source_dataset_worlds: tuple[UnifiedDatasetId, ...]
    is_cross_stream_seam: bool

    def resolve_source_rows(
        self, streams: Sequence[CurriculumSessionStream]
    ) -> tuple[tuple[int, int, UnifiedDatasetId], ...]:
        """Resolve & verify ``(stream_idx, row_idx, world)`` incl. FM-8 & purge maturity."""
        if type(streams) not in (list, tuple):
            raise TypeError(f"streams must be an exact list or tuple, got {type(streams).__name__}")
        expected_pid = _require_strict_int(self.fm8_partition_id, "fm8_partition_id")
        for fname, farr in (
            ("session_ts_ns", self.session_ts_ns),
            ("label_mat_ts_ns", self.label_mat_ts_ns),
            ("source_indices", self.source_indices),
            ("source_stream_indices", self.source_stream_indices),
        ):
            if type(farr) is not np.ndarray:
                raise TypeError(
                    f"CurriculumWindow.{fname} must be an exact non-masked numpy ndarray, "
                    f"got {type(farr).__name__}"
                )
            if farr.dtype.kind != "i":
                raise TypeError(
                    f"CurriculumWindow.{fname} must have signed integer dtype (kind='i'), "
                    f"got {farr.dtype}"
                )
        if type(self.source_dataset_worlds) is not tuple:
            raise TypeError(
                "CurriculumWindow.source_dataset_worlds must be a tuple, "
                f"got {type(self.source_dataset_worlds).__name__}"
            )
        if self.session_ts_ns.ndim != 1:
            raise ValueError(f"session_ts_ns must be 1-D, got shape {self.session_ts_ns.shape}")
        w_len = int(self.session_ts_ns.shape[0])
        if (
            self.source_stream_indices.shape != (w_len,)
            or self.source_indices.shape != (w_len,)
            or self.label_mat_ts_ns.shape != (w_len,)
            or len(self.source_dataset_worlds) != w_len
        ):
            raise ValueError(
                f"CurriculumWindow metadata shape mismatch against window_len={w_len}: "
                f"stream_idx={self.source_stream_indices.shape}, "
                f"source_idx={self.source_indices.shape}, "
                f"label_mat={self.label_mat_ts_ns.shape}, "
                f"worlds_len={len(self.source_dataset_worlds)}"
            )
        resolved: list[tuple[int, int, UnifiedDatasetId]] = []
        for t in range(w_len):
            si = int(self.source_stream_indices[t])
            ri = int(self.source_indices[t])
            wd = self.source_dataset_worlds[t]
            if si < 0 or si >= len(streams):
                raise IndexError(
                    f"source_stream_indices[{t}]={si} out of bounds for {len(streams)} streams"
                )
            strm = streams[si]
            if (
                not isinstance(strm, CurriculumSessionStream)
                or strm._session_ts_i64 is None
                or strm._fm8_i64 is None
                or strm._label_mat_i64 is None
            ):
                raise TypeError(f"streams[{si}] must be an initialized CurriculumSessionStream")
            if ri < 0 or ri >= int(strm._session_ts_i64.shape[0]):
                raise IndexError(
                    f"source_indices[{t}]={ri} out of bounds for stream {si} "
                    f"(len={int(strm._session_ts_i64.shape[0])})"
                )
            if strm.resolved_world != wd:
                raise ValueError(
                    f"Stream {si} dataset_world {strm.resolved_world!r} != expected {wd!r}"
                )
            actual_pid = int(strm._fm8_i64[ri])
            if actual_pid != expected_pid:
                raise ValueError(
                    f"FM-8 partition mismatch at step {t}: stream[{si}][{ri}]={actual_pid} "
                    f"!= window.fm8_partition_id={expected_pid}"
                )
            actual_ts = int(strm._session_ts_i64[ri])
            expected_ts = int(self.session_ts_ns[t])
            if actual_ts != expected_ts:
                raise ValueError(
                    f"Timestamp mismatch at step {t}: stream[{si}][{ri}]={actual_ts} "
                    f"!= window.session_ts_ns[{t}]={expected_ts}"
                )
            actual_mat = int(strm._label_mat_i64[ri])
            expected_mat = int(self.label_mat_ts_ns[t])
            if actual_mat > expected_mat:
                raise ValueError(
                    f"Label maturity mismatch at step {t}: stream[{si}][{ri}]={actual_mat} "
                    f"> window.label_mat_ts_ns[{t}]={expected_mat}"
                )
            resolved.append((si, ri, wd))
        return tuple(resolved)


@dataclass(frozen=True, slots=True)
class CurriculumAuditReceipt:
    """Immutable purging, embargo & deduplication audit receipt."""

    n_input_sessions: int
    n_deduplicated_sessions: int
    n_purged_sessions: int
    n_retained_sessions: int
    n_retained_windows: int
    purge_cutoff_ts_ns: int
    val_start_ts_ns: int
    embargo_ns: int
    max_retained_label_mat_ts_ns: int
    partitions_present: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class CurriculumBatch:
    """Sampled batch of contiguous purged & embargoed session windows."""

    step: int
    total_steps: int
    phase: CurriculumPhase
    windows: tuple[CurriculumWindow, ...]


class MultiEraCurriculumSampler:
    """Purged & embargoed 3-phase WSD multi-dataset curriculum sampler (``1926`` + ``2000``).

    Guarantees:
    - Hard Mode A seal (``< 2024-01-01T00:00:00Z``).
    - Strict single-``FM-8`` partition purity & chronological ordering inside every window.
    - Exact purge + embargo: every retained pre-val session satisfies
      ``label_mat_ts_ns < val_start_ts_ns - embargo_ns`` (overflow-safe Python big-int).
    - Anti-double-counting deduplication on ``(fm8_partition_id, session_ts_ns)`` preferring
      the richer ``DATASET_2000_UNIFIED`` / overlay-annotated record when both worlds overlap.
    - Phase 2 volatility regime tercile & unnormalized score for a window starting at ``t_s``
      depend **exclusively on strictly prior sessions ``t_j < t_s``** inside that same ``FM-8``
      partition (zero future volatility lookahead!).
    """

    def __init__(
        self,
        streams: Sequence[CurriculumSessionStream],
        config: MultiEraCurriculumConfig,
    ) -> None:
        if type(streams) not in (list, tuple):
            raise TypeError(
                f"streams must be an exact list or tuple (not UserList/deque/generator), "
                f"got {type(streams).__name__}"
            )
        if len(streams) == 0:
            raise ValueError("streams must be non-empty")
        if not isinstance(config, MultiEraCurriculumConfig):
            raise TypeError(f"config must be MultiEraCurriculumConfig, got {type(config).__name__}")
        self.config = config

        # Python big-int cutoff avoids int64 underflow on extreme embargo_ns.
        pre_cutoff: int = int(config.val_start_ts_ns) - int(config.embargo_ns)
        post_cutoff: int | None = (
            int(config.val_end_ts_ns) + int(config.embargo_ns)
            if (config.allow_post_val_windows and config.val_end_ts_ns is not None)
            else None
        )

        # Merge records with overlap deduplication (preferring V15_2000_HOY, ties by overlay=True).
        # Tuple: (pid, ts, mat, vol, overlay, world, src_idx, stream_idx)
        n_input = 0
        n_dedup = 0
        records_by_key: dict[
            tuple[int, int], tuple[int, int, int, float, bool, UnifiedDatasetId, int, int]
        ] = {}
        raw_records: list[tuple[int, int, int, float, bool, UnifiedDatasetId, int, int]] = []

        for stream_idx, strm in enumerate(streams):
            if not isinstance(strm, CurriculumSessionStream):
                raise TypeError(
                    f"Each stream must be CurriculumSessionStream, got {type(strm).__name__}"
                )
            ts = strm._session_ts_i64
            mat = strm._label_mat_i64
            pids = strm._fm8_i64
            vol = strm._vol_f64
            ov = strm._overlay_bool
            if ts is None or mat is None or pids is None or vol is None or ov is None:
                raise RuntimeError("CurriculumSessionStream was not properly initialized")
            if not config.allow_pre_1926 and (
                int(np.min(ts)) < EARLIEST_VALID_TS_NS or int(np.min(mat)) < EARLIEST_VALID_TS_NS
            ):
                raise ValueError(
                    "Stream contains pre-1926 timestamps while config.allow_pre_1926=False"
                )
            for i in range(ts.shape[0]):
                n_input += 1
                rec = (
                    int(pids[i]),
                    int(ts[i]),
                    int(mat[i]),
                    float(vol[i]),
                    bool(ov[i]),
                    strm.resolved_world,
                    int(i),
                    int(stream_idx),
                )
                if config.deduplicate_overlap:
                    key = (rec[0], rec[1])
                    prev = records_by_key.get(key)
                    if prev is None:
                        records_by_key[key] = rec
                    else:
                        n_dedup += 1
                        # Never demote DATASET_2000_UNIFIED to DATASET_1926_UNIFIED; break same-
                        # world ties by overlay=True; preserve conservative max label_mat_ts_ns!
                        max_mat = max(prev[2], rec[2])
                        is_new_2000 = rec[5] == UnifiedDatasetId.DATASET_2000_UNIFIED
                        is_prev_2000 = prev[5] == UnifiedDatasetId.DATASET_2000_UNIFIED
                        prefer_new = (is_new_2000 and not is_prev_2000) or (
                            is_new_2000 == is_prev_2000 and rec[4] and not prev[4]
                        )
                        chosen = rec if prefer_new else prev
                        records_by_key[key] = (
                            chosen[0],
                            chosen[1],
                            max_mat,
                            chosen[3],
                            prev[4] or rec[4],
                            chosen[5],
                            chosen[6],
                            chosen[7],
                        )
                else:
                    raw_records.append(rec)

        merged = list(records_by_key.values()) if config.deduplicate_overlap else raw_records

        # Partition, sort strictly chronologically, and split pre-val vs purged vs post-val.
        by_pid: dict[int, list[tuple[int, int, int, float, bool, UnifiedDatasetId, int, int]]] = {}
        for rec in merged:
            by_pid.setdefault(rec[0], []).append(rec)

        windows_list: list[CurriculumWindow] = []
        n_purged = 0
        n_retained_sess = 0
        max_ret_mat = INT64_MIN
        w_len = int(config.window_len)

        for pid in sorted(by_pid.keys()):
            recs = sorted(by_pid[pid], key=lambda r: r[1])
            pre_recs: list[tuple[int, int, int, float, bool, UnifiedDatasetId, int, int]] = []
            post_recs: list[tuple[int, int, int, float, bool, UnifiedDatasetId, int, int]] = []
            for r in recs:
                r_ts, r_mat = r[1], r[2]
                if r_mat < pre_cutoff:
                    pre_recs.append(r)
                elif post_cutoff is not None and r_ts > post_cutoff:
                    post_recs.append(r)
                else:
                    n_purged += 1

            for segment in (pre_recs, post_recs):
                if not segment:
                    continue
                n_retained_sess += len(segment)
                prior_vols: list[float] = []
                prior_bucket_counts: dict[str, int] = {"low": 0, "mid": 0, "high": 0}
                for start_i in range(len(segment)):
                    # Strictly BEFORE start_i: never reads realized_vol_past[start_i:]!
                    if start_i + w_len <= len(segment):
                        seg_slice = segment[start_i : start_i + w_len]
                        ts_w = np.asarray([r[1] for r in seg_slice], dtype=np.int64)
                        if w_len > 1 and not bool(np.all(np.diff(ts_w) > 0)):
                            prior_vols.append(segment[start_i][3])
                            continue
                        stream_w = np.asarray([r[7] for r in seg_slice], dtype=np.int64)
                        is_seam = len(set(stream_w.tolist())) > 1
                        if is_seam and not config.allow_cross_stream_seam_windows:
                            prior_vols.append(segment[start_i][3])
                            continue
                        mat_w = np.asarray([r[2] for r in seg_slice], dtype=np.int64)
                        src_w = np.asarray([r[6] for r in seg_slice], dtype=np.int64)
                        worlds_w = tuple(r[5] for r in seg_slice)
                        ts_w.setflags(write=False)
                        mat_w.setflags(write=False)
                        src_w.setflags(write=False)
                        stream_w.setflags(write=False)
                        ov_frac = float(sum(1 for r in seg_slice if r[4]) / float(w_len))
                        is_mod = int(ts_w[-1]) >= MODERN_2000_START_TS_NS
                        world_tag = seg_slice[-1][5]

                        # Strictly causal expanding mid-rank tercile over prior_vols (t < t_start).
                        if len(prior_vols) < 3:
                            regime: Literal["low", "mid", "high"] = "mid"
                        else:
                            latest_past_vol = prior_vols[-1]
                            hist_arr = np.asarray(prior_vols, dtype=np.float64)
                            n_lt = float(np.sum(hist_arr < latest_past_vol))
                            n_eq = float(np.sum(hist_arr == latest_past_vol))
                            rank_pct = (n_lt + 0.5 * n_eq) / float(hist_arr.size)
                            if rank_pct < (1.0 / 3.0):
                                regime = "low"
                            elif rank_pct < (2.0 / 3.0):
                                regime = "mid"
                            else:
                                regime = "high"

                        prior_cnt = prior_bucket_counts[regime]
                        prior_bucket_counts[regime] = prior_cnt + 1
                        max_ret_mat = max(max_ret_mat, int(np.max(mat_w)))
                        windows_list.append(
                            CurriculumWindow(
                                window_id=len(windows_list),
                                fm8_partition_id=pid,
                                dataset_world=world_tag,
                                session_ts_ns=ts_w,
                                label_mat_ts_ns=mat_w,
                                source_indices=src_w,
                                causal_vol_regime=regime,
                                causal_prior_bucket_count=prior_cnt,
                                has_encyclopedia_overlay_frac=ov_frac,
                                is_modern_era=is_mod,
                                source_stream_indices=stream_w,
                                source_dataset_worlds=worlds_w,
                                is_cross_stream_seam=is_seam,
                            )
                        )
                    # Append start_i's vol ONLY AFTER scoring the window starting at start_i!
                    prior_vols.append(segment[start_i][3])

        if not windows_list:
            raise ValueError(
                "MultiEraCurriculumSampler retained zero eligible training windows after "
                f"purging & embargo (purge_cutoff_ts_ns={pre_cutoff}, window_len={w_len})."
            )

        self.windows: tuple[CurriculumWindow, ...] = tuple(windows_list)
        max_ts_by_pid: dict[int, int] = {}
        for w in self.windows:
            ts_end = int(w.session_ts_ns[-1])
            prev_ts = max_ts_by_pid.get(w.fm8_partition_id)
            if prev_ts is None or ts_end > prev_ts:
                max_ts_by_pid[w.fm8_partition_id] = ts_end
        self._max_retained_session_ts_by_pid: dict[int, int] = max_ts_by_pid
        self._max_retained_session_ts_ns: int = max(max_ts_by_pid.values())
        parts_present = tuple(sorted({w.fm8_partition_id for w in self.windows}))
        self.audit_receipt = CurriculumAuditReceipt(
            n_input_sessions=n_input,
            n_deduplicated_sessions=n_dedup,
            n_purged_sessions=n_purged,
            n_retained_sessions=n_retained_sess,
            n_retained_windows=len(self.windows),
            purge_cutoff_ts_ns=pre_cutoff,
            val_start_ts_ns=int(config.val_start_ts_ns),
            embargo_ns=int(config.embargo_ns),
            max_retained_label_mat_ts_ns=int(max_ret_mat),
            partitions_present=parts_present,
        )

    def resolve_phase(self, step: int, total_steps: int) -> CurriculumPhase:
        """Map ``(step, total_steps)`` deterministically to the 3-phase WSD curriculum phase."""
        t_i = _require_strict_int(total_steps, "total_steps", min_value=1)
        s_i = _require_strict_int(step, "step", min_value=0, max_value=t_i)
        u = float(s_i) / float(t_i)
        if self.config.warmup_frac > 0.0 and u < self.config.warmup_frac:
            return CurriculumPhase.WARMUP_MACRO_VOL
        decay_start = max(self.config.warmup_frac, 1.0 - self.config.decay_frac)
        if self.config.decay_frac > 0.0 and u > decay_start:
            return CurriculumPhase.DECAY_RECENT_ERA
        return CurriculumPhase.STABLE_REGIME_BALANCED

    def compute_unnormalized_scores(self, phase: CurriculumPhase) -> np.ndarray:
        """Compute exact FP64 unnormalized window scores for ``phase``.

        In ``STABLE_REGIME_BALANCED`` (Phase 2), each window's score uses **strictly causal**
        inverse expanding bucket frequency ``1 / (1 + causal_prior_bucket_count)`` smoothed into
        ``[0.5, 3.0]`` so perturbing future volatilities leaves every earlier window's score
        **bit-exact identical**.
        """
        if type(phase) is not CurriculumPhase:
            raise TypeError(f"phase must be CurriculumPhase, got {type(phase).__name__}")
        n_w = len(self.windows)
        scores = np.empty((n_w,), dtype=np.float64)
        cfg = self.config
        ns_per_day_f = float(86_400 * 1_000_000_000)
        hl_ns = cfg.phase3_recency_half_life_days * ns_per_day_f
        ln2 = math.log(2.0)

        for i, w in enumerate(self.windows):
            if phase == CurriculumPhase.WARMUP_MACRO_VOL:
                scores[i] = (
                    cfg.phase1_modern_weight if w.is_modern_era else cfg.phase1_century_weight
                )
            elif phase == CurriculumPhase.STABLE_REGIME_BALANCED:
                # Strictly past-only inverse-rarity balance over causal vol terciles.
                inv_rarity = 1.0 / math.sqrt(1.0 + float(w.causal_prior_bucket_count))
                regime_mult = min(3.0, max(0.5, 1.0 + 2.0 * inv_rarity))
                ov_mult = 1.0 + (cfg.phase2_overlay_boost - 1.0) * w.has_encyclopedia_overlay_frac
                scores[i] = regime_mult * ov_mult
            else:
                era_base = (
                    cfg.phase3_modern_weight if w.is_modern_era else cfg.phase3_century_weight
                )
                part_max_ts = self._max_retained_session_ts_by_pid[w.fm8_partition_id]
                age_ns = max(0, part_max_ts - int(w.session_ts_ns[-1]))
                recency = math.exp(-ln2 * min(float(age_ns) / hl_ns, 50.0))
                ov_mult = 1.0 + (cfg.phase3_overlay_boost - 1.0) * w.has_encyclopedia_overlay_frac
                scores[i] = era_base * (0.25 + 0.75 * recency) * ov_mult
        return scores

    def compute_window_probabilities(self, phase: CurriculumPhase) -> np.ndarray:
        """Normalize ``compute_unnormalized_scores(phase)`` into an exact FP64 simplex vector."""
        scores = self.compute_unnormalized_scores(phase)
        total = float(np.sum(scores))
        if not math.isfinite(total) or total <= 0.0:
            raise ValueError(f"Invalid curriculum score sum: {total}")
        probs = scores / total
        # Guard exact simplex sum == 1.0 for np.random.Generator.choice.
        probs = probs / float(np.sum(probs))
        return probs

    def sample_batch(
        self,
        *,
        batch_size: int,
        step: int,
        total_steps: int,
        replace: bool = True,
    ) -> CurriculumBatch:
        """Sample a deterministic batch of purged & embargoed windows (isolated RNG)."""
        bs = _require_strict_int(batch_size, "batch_size", min_value=1)
        rep = _require_strict_bool(replace, "replace")
        phase = self.resolve_phase(step, total_steps)
        if not rep and bs > len(self.windows):
            raise ValueError(
                f"batch_size ({bs}) exceeds retained windows ({len(self.windows)}) "
                "with replace=False"
            )
        probs = self.compute_window_probabilities(phase)
        digest = hashlib.blake2b(
            f"{self.config.seed}|{int(step)}|{int(total_steps)}|{phase.value}".encode("ascii"),
            digest_size=8,
        ).digest()
        step_seed = int.from_bytes(digest, "little", signed=False)
        rng = np.random.Generator(np.random.PCG64(step_seed))
        chosen_idx = rng.choice(len(self.windows), size=bs, replace=rep, p=probs)
        return CurriculumBatch(
            step=int(step),
            total_steps=int(total_steps),
            phase=phase,
            windows=tuple(self.windows[int(idx)] for idx in chosen_idx.tolist()),
        )


# ---------------------------------------------------------------------------
# Irreducible Noise-Floor Diagnostic (Lookahead-Leakage Sanity Alarm)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SNRCeilingDiagnostic:
    """Immutable FP64 irreducible noise-floor / lookahead sanity diagnostic."""

    r2_fp64: float
    max_plausible_r2: float
    implied_snr: float
    n_active: int
    sst_fp64: float
    sse_fp64: float
    head_kind: str
    horizon_code: str | None
    leakage_alarm: bool
    message: str


def snr_r2_ceiling_check(
    y_true: Any,
    y_pred: Any,
    *,
    era_tags: Any | None = None,
    max_plausible_r2: float | None = None,
    horizon_code: str | None = None,
    head_kind: Literal["return", "physics_vol", "physics_liquidity"] = "return",
    fail_on_alarm: bool = False,
    emit_warning: bool = False,
) -> SNRCeilingDiagnostic:
    """Compute anchor-shifted FP64 ``R^2`` and alarm if it exceeds the plausible noise ceiling.

    Excludes ``ERA_ABSENT (-1)`` cells (even if ``NaN``/``Inf``) while treating both
    ``FRESH (+1)`` and ``STALE_PIT (0)`` as LIVE active observations.
    """
    _require_strict_bool(fail_on_alarm, "fail_on_alarm")
    _require_strict_bool(emit_warning, "emit_warning")
    if type(head_kind) is not str or head_kind not in (
        "return",
        "physics_vol",
        "physics_liquidity",
    ):
        raise ValueError(
            f"head_kind must be 'return', 'physics_vol', or 'physics_liquidity', got {head_kind!r}"
        )

    yt = _as_strict_float64_1d(y_true, "y_true", require_finite=False)
    yp = _as_strict_float64_1d(y_pred, "y_pred", require_finite=False)
    if yt.shape != yp.shape:
        raise ValueError(f"y_true shape {yt.shape} != y_pred shape {yp.shape}")

    if era_tags is not None:
        era_np = validate_era_tags_i8(
            era_tags, "era_tags", allowed_ndims=(1,), expected_shape=yt.shape
        )
        act = era_np >= 0
    else:
        act = np.ones(yt.shape, dtype=np.bool_)

    yt_a = yt[act]
    yp_a = yp[act]
    n_act = int(yt_a.size)
    if n_act > 0 and (not bool(np.isfinite(yt_a).all()) or not bool(np.isfinite(yp_a).all())):
        raise ValueError("Non-finite active values detected in snr_r2_ceiling_check")

    if max_plausible_r2 is not None:
        ceiling = _require_finite_float(
            max_plausible_r2, "max_plausible_r2", min_value=0.0, max_value=1.0
        )
    elif head_kind == "return":
        if horizon_code is not None:
            if (
                type(horizon_code) is not str
                or horizon_code not in DEFAULT_MAX_PLAUSIBLE_R2_BY_HORIZON
            ):
                raise ValueError(
                    f"Unknown horizon_code {horizon_code!r}; valid: "
                    f"{tuple(DEFAULT_MAX_PLAUSIBLE_R2_BY_HORIZON.keys())}"
                )
            ceiling = float(DEFAULT_MAX_PLAUSIBLE_R2_BY_HORIZON[horizon_code])
        else:
            ceiling = 0.15
    else:
        ceiling = 0.85

    if n_act < 2:
        return SNRCeilingDiagnostic(
            r2_fp64=0.0,
            max_plausible_r2=ceiling,
            implied_snr=0.0,
            n_active=n_act,
            sst_fp64=0.0,
            sse_fp64=0.0,
            head_kind=head_kind,
            horizon_code=horizon_code,
            leakage_alarm=False,
            message="Insufficient active samples (< 2) to evaluate R^2 noise ceiling.",
        )

    # Decoupled dyadic prescaling for y_true (SST) vs residual (SSE) so extreme cross-scale
    # inputs such as ([0.0, 1.0], [0.0, 1e308]) yield exact sst=0.5, sse=inf, r2=-inf without
    # underflowing SST or overflowing subtraction (powers of 2 alter ONLY exponent bits).
    yt_mag = float(np.max(np.abs(yt_a)))
    if yt_mag > 1e150:
        _, exp_ry = math.frexp(yt_mag)
        exp_py = max(-1022, min(1023, exp_ry - 1))
        yt_w = yt_a / math.ldexp(1.0, exp_py)
    else:
        exp_py = 0
        yt_w = yt_a
    yt_s = yt_w - float(yt_w[0])
    yc = yt_s - float(np.mean(yt_s))
    mag_y = float(np.max(np.abs(yc)))
    if mag_y == 0.0:
        sst_n = 0.0
        exp_sq_y = 0
        sst = 0.0
    else:
        _, em_y = math.frexp(mag_y)
        ey = max(-1022, min(1023, em_y - 1))
        yc_n = yc / math.ldexp(1.0, ey)
        sst_n = float(np.sum(yc_n * yc_n))
        exp_sq_y = 2 * (exp_py + ey)
        _, e_sst = math.frexp(sst_n)
        sst = float("inf") if (e_sst + exp_sq_y > 1024) else math.ldexp(sst_n, exp_sq_y)

    raw_mag = max(yt_mag, float(np.max(np.abs(yp_a))))
    if raw_mag > 1e150:
        _, exp_rr = math.frexp(raw_mag)
        exp_pr = max(-1022, min(1023, exp_rr - 1))
        sc_pr = math.ldexp(1.0, exp_pr)
        resid = (yt_a / sc_pr) - (yp_a / sc_pr)
    else:
        exp_pr = 0
        resid = yt_a - yp_a
    mag_r = float(np.max(np.abs(resid)))
    if mag_r == 0.0:
        sse_n = 0.0
        exp_sq_r = 0
        sse = 0.0
    else:
        _, em_r = math.frexp(mag_r)
        er = max(-1022, min(1023, em_r - 1))
        res_n = resid / math.ldexp(1.0, er)
        sse_n = float(np.sum(res_n * res_n))
        exp_sq_r = 2 * (exp_pr + er)
        _, e_sse = math.frexp(sse_n)
        sse = float("inf") if (e_sse + exp_sq_r > 1024) else math.ldexp(sse_n, exp_sq_r)

    if sst_n == 0.0:
        r2 = 0.0
    elif sse_n == 0.0:
        r2 = 1.0
    else:
        ratio_m = sse_n / sst_n
        ratio_exp = exp_sq_r - exp_sq_y
        _, e_rat = math.frexp(ratio_m)
        r2 = float("-inf") if (e_rat + ratio_exp > 1024) else (1.0 - math.ldexp(ratio_m, ratio_exp))

    if r2 >= 1.0:
        implied_snr = float("inf")
    elif r2 <= 0.0:
        implied_snr = 0.0
    else:
        implied_snr = math.sqrt(r2 / max(1.0 - r2, 1e-15))

    alarm = bool(r2 > ceiling)
    if alarm:
        msg = (
            f"SNR_R2_CEILING_EXCEEDED ({head_kind}): R^2={r2:.6f} > max_plausible_r2={ceiling:.6f} "
            f"(implied_snr={implied_snr:.4f}, n_active={n_act}). "
            "Audit for lookahead or target leakage!"
        )
        if emit_warning:
            warnings.warn(msg, UserWarning, stacklevel=2)
        if fail_on_alarm:
            raise ValueError(msg)
    else:
        msg = (
            f"OK ({head_kind}): R^2={r2:.6f} <= max_plausible_r2={ceiling:.6f} "
            f"(implied_snr={implied_snr:.4f}, n_active={n_act})."
        )

    return SNRCeilingDiagnostic(
        r2_fp64=float(r2),
        max_plausible_r2=float(ceiling),
        implied_snr=float(implied_snr),
        n_active=n_act,
        sst_fp64=float(sst),
        sse_fp64=float(sse),
        head_kind=head_kind,
        horizon_code=horizon_code,
        leakage_alarm=alarm,
        message=msg,
    )
