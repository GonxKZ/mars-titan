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
import contextlib
import contextvars
import hashlib
import math
import struct
import warnings
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum, StrEnum
from pathlib import Path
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

# Zero-sync deferred finiteness state for CUDAGraph stream capture & zero-sync GPU steps (CX-W2-01).
_ZERO_SYNC_MODE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "v15_pwmc_zero_sync_mode", default=False
)
_ZERO_SYNC_FAULT_FLAG: contextvars.ContextVar[Tensor | None] = contextvars.ContextVar(
    "v15_pwmc_zero_sync_fault_flag", default=None
)
_ZERO_SYNC_RECORD_PER_TENSOR: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "v15_pwmc_zero_sync_record_per_tensor", default=False
)


def _is_cuda_stream_capturing() -> bool:
    """Return True iff the current CUDA stream is actively recording a CUDAGraph (zero sync)."""
    if not torch.cuda.is_initialized():
        return False
    return bool(torch.cuda.is_current_stream_capturing())


@contextlib.contextmanager
def strict_ieee_zero_sync_context(
    fault_flag_i32: Tensor | None = None,
    *,
    record_per_tensor_faults: bool = False,
) -> Iterator[None]:
    """Defer CUDA ``.item()`` finiteness host syncs while keeping all ``#1934`` checks active.

    All 9 ``fp32_precision == 'ieee'`` knobs, autocast guards, default-dtype checks, legacy
    ``allow_tf32`` checks, and strict tensor/parameter/buffer dtype rejections still execute
    synchronously on the host without touching the CUDA stream. When ``fault_flag_i32`` (a scalar
    ``torch.int32`` tensor) is supplied with ``record_per_tensor_faults=True``, non-finite checks
    accumulate into bit 0 via device-side ``bitwise_or_``.
    """
    rec_pt = _require_strict_bool(record_per_tensor_faults, "record_per_tensor_faults")
    if fault_flag_i32 is not None:
        if not isinstance(fault_flag_i32, Tensor) or fault_flag_i32.dtype != torch.int32:
            raise TypeError("fault_flag_i32 must be a torch.int32 Tensor or None")
        if fault_flag_i32.numel() != 1:
            raise ValueError(
                f"fault_flag_i32 must be a scalar (numel=1), got {tuple(fault_flag_i32.shape)}"
            )
    tok_m = _ZERO_SYNC_MODE.set(True)
    tok_f = _ZERO_SYNC_FAULT_FLAG.set(fault_flag_i32)
    tok_r = _ZERO_SYNC_RECORD_PER_TENSOR.set(rec_pt)
    try:
        yield
    finally:
        _ZERO_SYNC_RECORD_PER_TENSOR.reset(tok_r)
        _ZERO_SYNC_FAULT_FLAG.reset(tok_f)
        _ZERO_SYNC_MODE.reset(tok_m)


def _check_cuda_or_cpu_finite(
    t: Tensor,
    err_msg: str,
    *,
    defer_cuda_sync: bool,
    fault_flag: Tensor | None,
    record_per_tensor: bool,
) -> None:
    if t.numel() == 0:
        return
    if t.device.type == "cuda" and defer_cuda_sync:
        if record_per_tensor and fault_flag is not None and fault_flag.device == t.device:
            bad = (~torch.isfinite(t).all()).to(dtype=torch.int32).reshape_as(fault_flag)
            fault_flag.bitwise_or_(bad)
        return
    if not bool(torch.isfinite(t).all().item()):
        raise ValueError(err_msg)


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
    "MultimodalSealedSSLBundle",
    "PretrainCUDAGraphRunner",
    "PretrainStepOutput",
    "PretrainTrainStepResult",
    "PretrainWorldModelBatch",
    "PretrainWorldModelConfig",
    "PretrainWorldModelEngine",
    "PretrainZeroSyncStepResult",
    "SNRCeilingDiagnostic",
    "StrictIEEEFP32AutogradGuard",
    "TaskLossTelemetry",
    "apply_causal_revin_fe2_fp32",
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
    "load_sealed_multimodal_ssl_channels",
    "loo_mc_jepa_factor_loss_fp64",
    "project_so2_unit_pairs_fp64",
    "quantile_crps_pinball_loss_fp64",
    "resolve_pretrain_dataset_world",
    "router_entropy_kl_loss_fp64",
    "sigreg_epps_pulley_loss_v2",
    "snr_r2_ceiling_check",
    "so2_circular_dispersion_loss_fp64",
    "so2_geodesic_angular_loss_fp64",
    "so2_geodesic_ema_update_fp64",
    "so2_geodesic_midpoint_fp64",
    "strict_ieee_zero_sync_context",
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
    knob_vals: dict[str, str] = {}
    for label, obj in _iter_fp32_precision_backends():
        try:
            fp_prec = obj.fp32_precision
        except AttributeError:
            continue
        except RuntimeError as exc:
            raise RuntimeError(
                f"V15 #1934 precision violation reading {label}.fp32_precision: {exc}"
            ) from exc
        fp_low = "" if fp_prec is None else str(fp_prec).lower()
        if fp_prec is None or fp_low not in _VALID_FP32_PRECISIONS:
            raise RuntimeError(
                f"V15 #1934 precision violation: {label}.fp32_precision={fp_prec!r} is forbidden; "
                "strict 'ieee' is mandatory across all 9 knobs (call enforce_strict_ieee_fp32())."
            )
        knob_vals[label] = fp_low

    cuda_mm_all_ieee = knob_vals.get("torch.backends.cuda.matmul") == "ieee"
    cudnn_all_ieee = (
        knob_vals.get("torch.backends.cudnn") == "ieee"
        and knob_vals.get("torch.backends.cudnn.conv") == "ieee"
        and knob_vals.get("torch.backends.cudnn.rnn") == "ieee"
    )
    mkldnn_all_ieee = (
        knob_vals.get("torch.backends.mkldnn") == "ieee"
        and knob_vals.get("torch.backends.mkldnn.matmul") == "ieee"
        and knob_vals.get("torch.backends.mkldnn.conv") == "ieee"
        and knob_vals.get("torch.backends.mkldnn.rnn") == "ieee"
    )

    try:
        mm_prec = torch.get_float32_matmul_precision()
    except RuntimeError as exc:
        if not cuda_mm_all_ieee:
            raise RuntimeError(
                f"V15 #1934 precision violation reading float32_matmul_precision: {exc}"
            ) from exc
    else:
        if mm_prec != "highest":
            raise RuntimeError(
                "V15 #1934 precision violation: float32_matmul_precision must be 'highest', "
                f"got {mm_prec!r}."
            )

    cuda_be = getattr(torch.backends, "cuda", None)
    matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    cudnn_be = getattr(torch.backends, "cudnn", None)
    mkldnn_be = getattr(torch.backends, "mkldnn", None)
    # Gate legacy allow_tf32 reads when official PyTorch 2.14 new-API knobs are all strictly
    # 'ieee' (avoids mixed-API RuntimeError on cudnn.allow_tf32 while preserving CARBON-C4F-P0-2:
    # flipping allow_tf32=True immediately mutates new-API knobs to 'tf32' and fails above, P2-5).
    for label, obj, new_api_locked in (
        ("torch.backends.cuda.matmul", matmul_be, cuda_mm_all_ieee),
        ("torch.backends.cudnn", cudnn_be, cudnn_all_ieee),
        ("torch.backends.mkldnn", mkldnn_be, mkldnn_all_ieee),
    ):
        if obj is None or new_api_locked:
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

    defer_cuda_sync = bool(_ZERO_SYNC_MODE.get() or _is_cuda_stream_capturing())
    fault_flag = _ZERO_SYNC_FAULT_FLAG.get() if defer_cuda_sync else None
    record_per_tensor = bool(_ZERO_SYNC_RECORD_PER_TENSOR.get()) if defer_cuda_sync else False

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
                if require_finite:
                    _check_cuda_or_cpu_finite(
                        obj,
                        f"Non-finite values (NaN/Inf) detected in tensor[{idx}].",
                        defer_cuda_sync=defer_cuda_sync,
                        fault_flag=fault_flag,
                        record_per_tensor=record_per_tensor,
                    )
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
            if require_finite:
                _check_cuda_or_cpu_finite(
                    param,
                    f"Non-finite nn.Parameter detected in '{pname}'.",
                    defer_cuda_sync=defer_cuda_sync,
                    fault_flag=fault_flag,
                    record_per_tensor=record_per_tensor,
                )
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
                if require_finite:
                    _check_cuda_or_cpu_finite(
                        buf,
                        f"Non-finite buffer detected in '{bname}'.",
                        defer_cuda_sync=defer_cuda_sync,
                        fault_flag=fault_flag,
                        record_per_tensor=record_per_tensor,
                    )


class StrictIEEEFP32AutogradGuard(torch.autograd.Function):
    """Identity autograd barrier enforcing ``#1934`` pure IEEE FP32 inside ``.backward()``."""

    @staticmethod
    def forward(
        ctx: Any,
        x: Tensor,
        module_ref: nn.Module | None,
        allow_fp64_grad: bool,
        zero_sync_flag: bool = False,
        fault_flag: Tensor | None = None,
    ) -> Tensor:
        _require_tensor(x, "x")
        allow_fp64 = _require_strict_bool(allow_fp64_grad, "allow_fp64_grad")
        defer_sync = bool(zero_sync_flag) or _ZERO_SYNC_MODE.get() or _is_cuda_stream_capturing()
        ff = fault_flag if fault_flag is not None else _ZERO_SYNC_FAULT_FLAG.get()
        rec_pt = _ZERO_SYNC_RECORD_PER_TENSOR.get()
        assert_strict_ieee_fp32_runtime(
            x,
            module=module_ref,
            device=x.device,
            allow_fp64_tensors=allow_fp64,
            require_finite=not (defer_sync and x.device.type == "cuda"),
        )
        if (
            defer_sync
            and rec_pt
            and x.device.type == "cuda"
            and ff is not None
            and ff.device == x.device
            and x.numel() > 0
        ):
            bad_f = (~torch.isfinite(x).all()).to(dtype=torch.int32).reshape_as(ff)
            ff.bitwise_or_(bad_f)
        # Store zero-sync state directly on ctx because PyTorch executes backward() on a C++
        # autograd worker thread that does NOT inherit Python ContextVars (P1-8).
        ctx.module_ref = module_ref
        ctx.allow_fp64_grad = allow_fp64
        ctx.defer_cuda_sync = defer_sync
        ctx.fault_flag = ff
        ctx.record_per_tensor = rec_pt
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor, None, None, None, None]:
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
        defer_sync = bool(ctx.defer_cuda_sync) or _is_cuda_stream_capturing()
        assert_strict_ieee_fp32_runtime(
            grad_out,
            module=ctx.module_ref,
            device=grad_out.device,
            allow_fp64_tensors=allow_fp64,
            require_finite=not (defer_sync and grad_out.device.type == "cuda"),
        )
        ff = ctx.fault_flag
        if (
            defer_sync
            and bool(ctx.record_per_tensor)
            and grad_out.device.type == "cuda"
            and ff is not None
            and ff.device == grad_out.device
            and grad_out.numel() > 0
        ):
            bad_b = (~torch.isfinite(grad_out).all()).to(dtype=torch.int32).reshape_as(ff)
            ff.bitwise_or_(bad_b)
        return grad_out, None, None, None, None


def _guard_autograd_fp32(
    tensor: Tensor,
    module: nn.Module | None = None,
    *,
    allow_fp64_grad: bool = False,
    zero_sync: bool | None = None,
) -> Tensor:
    """Attach ``StrictIEEEFP32AutogradGuard`` whenever ``tensor.requires_grad``."""
    if tensor.requires_grad:
        zs_flag = (
            (_ZERO_SYNC_MODE.get() or _is_cuda_stream_capturing())
            if zero_sync is None
            else bool(zero_sync)
        )
        ff = _ZERO_SYNC_FAULT_FLAG.get() if zs_flag else None
        out: Tensor = StrictIEEEFP32AutogradGuard.apply(
            tensor, module, bool(allow_fp64_grad), zs_flag, ff
        )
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


def _fmt_safe_int(val: int) -> str:
    """Format an arbitrary Python ``int`` without triggering CPython ``int_max_str_digits`` DoS."""
    if val.bit_length() <= 128:
        return str(val)
    sign = "-" if val < 0 else "+"
    return f"<int sign={sign} bit_length={val.bit_length()}>"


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
        raise ValueError(
            f"{name}={_fmt_safe_int(iv)} out of signed int64 range [{INT64_MIN}, {INT64_MAX}]"
        )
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
        disp = _fmt_safe_int(val) if type(val) is int else repr(val)
        raise ValueError(f"{name} must be finite, got {disp}")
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
            raise ValueError(f"{name} value {_fmt_safe_int(iv)} out of signed int64 range")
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
    """Overflow-safe per-token RMSNorm (fused IEEE FP32 in zero-sync CUDA mode, FP64 otherwise)."""
    if x.is_cuda and x.dtype == torch.float32 and _ZERO_SYNC_MODE.get():
        return F.rms_norm(x, (int(x.shape[-1]),), weight, float(eps))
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
    def forward(ctx: Any, pairs_raw: Tensor, zero_sync_flag: bool = False) -> Tensor:
        defer_sync = bool(zero_sync_flag) or _ZERO_SYNC_MODE.get() or _is_cuda_stream_capturing()
        assert_strict_ieee_fp32_runtime(
            pairs_raw,
            device=pairs_raw.device,
            allow_fp64_tensors=True,
            require_finite=not (defer_sync and pairs_raw.device.type == "cuda"),
        )
        p64 = pairs_raw.to(dtype=torch.float64)
        unit, r_scaled, safe_scale, is_degen = _normalize_so2_pairs_with_scale_fp64(
            p64, orig_dtype=pairs_raw.dtype
        )
        ctx.save_for_backward(unit, r_scaled, safe_scale, is_degen)
        ctx.orig_dtype = pairs_raw.dtype
        ctx.defer_cuda_sync = defer_sync
        return unit

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor, None]:
        _require_tensor(grad_out, "grad_out")
        defer_sync = bool(ctx.defer_cuda_sync) or _is_cuda_stream_capturing()
        assert_strict_ieee_fp32_runtime(
            grad_out,
            device=grad_out.device,
            allow_fp64_tensors=True,
            require_finite=not (defer_sync and grad_out.device.type == "cuda"),
        )
        unit, r_scaled, safe_scale, is_degen = ctx.saved_tensors
        go64 = grad_out.to(dtype=torch.float64)
        u_perp = torch.stack([-unit[..., 1], unit[..., 0]], dim=-1)
        proj = (go64 * u_perp).sum(dim=-1, keepdim=True)
        scaled_proj = _safe_divide_so2_radius_fp64(
            proj, r_scaled, safe_scale, is_degen, orig_dtype=ctx.orig_dtype
        )
        return (scaled_proj * u_perp).to(dtype=ctx.orig_dtype), None


def project_so2_unit_pairs_fp64(x: Tensor, *, zero_sync: bool | None = None) -> Tensor:
    """Project pure-IEEE real-pair embeddings ``(..., 2*K)`` onto ``(S^1)^K`` in FP64.

    Zero and subnormal pairs deterministically map to canonical unit vector ``(1.0, 0.0)``
    with strictly finite gradient (zero ``±Inf``/``NaN`` across ``0..DBL_MAX``).
    Returns ``torch.float64`` of the same shape, guarded for ``#1934`` inside ``.backward()``.
    """
    if not isinstance(x, Tensor):
        raise TypeError(f"x must be torch.Tensor, got {type(x).__name__}")
    defer_sync = (
        (_ZERO_SYNC_MODE.get() or _is_cuda_stream_capturing())
        if zero_sync is None
        else _require_strict_bool(zero_sync, "zero_sync")
    )
    assert_strict_ieee_fp32_runtime(
        x,
        device=x.device,
        allow_fp64_tensors=True,
        require_finite=not (defer_sync and x.device.type == "cuda"),
    )
    if x.ndim < 1 or int(x.shape[-1]) < 2 or int(x.shape[-1]) % 2 != 0:
        raise ValueError(
            f"SO(2) real-pair embedding last dim must be even and >= 2, got {tuple(x.shape)}"
        )
    pairs = x.reshape(*x.shape[:-1], int(x.shape[-1]) // 2, 2)
    unit: Tensor = _ProjectSO2UnitPairsFn.apply(pairs, defer_sync)
    return _guard_autograd_fp32(unit.reshape(x.shape), allow_fp64_grad=True, zero_sync=defer_sync)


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
        defer_sync = _ZERO_SYNC_MODE.get() or _is_cuda_stream_capturing()
        assert_strict_ieee_fp32_runtime(
            u_raw,
            v_raw,
            device=u_raw.device,
            allow_fp64_tensors=True,
            require_finite=not (defer_sync and u_raw.device.type == "cuda"),
        )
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
        ctx.defer_cuda_sync = defer_sync
        return loss_elem

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, Tensor | None]:
        _require_tensor(grad_out, "grad_out")
        defer_sync = bool(ctx.defer_cuda_sync) or _is_cuda_stream_capturing()
        assert_strict_ieee_fp32_runtime(
            grad_out,
            device=grad_out.device,
            allow_fp64_tensors=True,
            require_finite=not (defer_sync and grad_out.device.type == "cuda"),
        )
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
# FIX-11: SO(2) Circular Angular Dispersion Loss (Replaces Conflicting Euclidean VICReg)
# U-04: Zero-Sync Per-Step GPU SIGReg v2 (256-1024 Slices, Epps-Pulley, FM-8 Buckets)
# ---------------------------------------------------------------------------

_LEGAL_FM8_SORTED: tuple[int, ...] = tuple(sorted(LEGAL_FM8_PARTITION_IDS))
_FM8_NUM_LEGAL_BUCKETS: int = len(_LEGAL_FM8_SORTED)  # 9 canonical partitions
_FM8_TRASH_BUCKET: int = _FM8_NUM_LEGAL_BUCKETS
_FM8_TOTAL_BUCKETS: int = _FM8_NUM_LEGAL_BUCKETS + 1  # 10 (9 legal + 1 inactive/trash)
_FM8_LUT_SIZE: int = 64
_FM8_LUT_CPU_VALUES: tuple[int, ...] = tuple(
    _LEGAL_FM8_SORTED.index(i) if i in _LEGAL_FM8_SORTED else _FM8_TRASH_BUCKET
    for i in range(_FM8_LUT_SIZE)
)


_FM8_LUT_CACHE: dict[torch.device, Tensor] = {}
_SIGREG_FIXED_SLICE_CACHE: dict[tuple[str, int, int, int, int, bool], Tensor] = {}
_SIGREG_SLICE_CACHE_MAX: int = 64

# Zero-sync device-side fault_flag_i32 bitmask constants (CX-W2-01/P1-4/P1-B/P1-C/P1-2/P2-4).
_FAULT_BIT_NONFINITE: int = 1
_FAULT_BIT_SEAL_VIOLATION: int = 2
_FAULT_BIT_B1_MATURITY: int = 4
_FAULT_BIT_NEG_PIT_WEIGHT: int = 8
_FAULT_BIT_INVALID_LR: int = 16
_FAULT_BIT_TEMPORAL_CAUSALITY: int = 32
_FAULT_BIT_OBS_MATURITY: int = 64
_FAULT_BIT_ILLEGAL_FM8: int = 128
_FAULT_BIT_ILLEGAL_ERATAG: int = 256
_SIGNED_TORCH_INT_DTYPES: tuple[torch.dtype, ...] = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)


def _require_fp32_tensor_meta(
    val: Any,
    name: str,
    *,
    device: torch.device,
    expected_shapes: tuple[tuple[int, ...], ...],
) -> Tensor:
    """Host-only zero-sync #1934 dtype, device, and shape validation for CUDA/CPU tensors."""
    if not isinstance(val, Tensor):
        raise TypeError(f"{name} must be torch.Tensor, got {type(val).__name__}")
    if val.dtype != torch.float32:
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): {name} must be torch.float32, got {val.dtype}"
        )
    if val.device != device:
        raise ValueError(f"{name} device ({val.device}) != batch device ({device})")
    if tuple(val.shape) not in expected_shapes:
        raise ValueError(f"{name} shape {tuple(val.shape)} not in {expected_shapes}")
    return val


def _build_fm8_lut(device: torch.device) -> Tensor:
    """Return cached 64-entry FM-8 lookup table with zero CUDA host syncs (cold or warm)."""
    cached = _FM8_LUT_CACHE.get(device)
    if cached is not None and not cached.is_inference():
        return cached
    with torch.inference_mode(False), torch.no_grad():
        if device.type == "cuda":
            # Pure on-device construction avoids unpinned CPU->CUDA H2D sync on BOTH cold eager
            # calls and CUDAGraph capture (P1-8 / P2-C).
            idx = torch.arange(_FM8_LUT_SIZE, dtype=torch.int64, device=device)
            lut = torch.full((_FM8_LUT_SIZE,), _FM8_TRASH_BUCKET, dtype=torch.int64, device=device)
            for b_idx, pid_val in enumerate(_LEGAL_FM8_SORTED):
                lut = torch.where(idx == pid_val, b_idx, lut)
            if not _is_cuda_stream_capturing() and len(_FM8_LUT_CACHE) < 16:
                _FM8_LUT_CACHE[device] = lut
            return lut
        lut = torch.tensor(_FM8_LUT_CPU_VALUES, dtype=torch.int64, device=device)
    if len(_FM8_LUT_CACHE) < 16:
        _FM8_LUT_CACHE[device] = lut
    return lut


def _stateless_unit_gaussian_slices_f32(
    d: int,
    cur_m: int,
    *,
    seed_i64: int,
    step_t: Tensor | None,
    chunk_idx: int,
    device: torch.device,
) -> Tensor:
    """Deterministic on-device Gaussian slices via SplitMix64 + Box-Muller (0 RNG mutation)."""
    n_el = d * cur_m
    idx = torch.arange(n_el, dtype=torch.int64, device=device)
    key_base = (int(seed_i64) ^ (int(chunk_idx) * 0x9E3779B97F4A7C15)) & 0x7FFF_FFFF_FFFF_FFFF
    h0 = idx + key_base
    if step_t is not None:
        # Step mixing in signed int64 wrap-around arithmetic (pure on-device, CUDAGraph-safe).
        h0 = h0 + step_t.reshape(()) * 0x517CC1B727220A95
    # Two decorrelated Weyl-mixed 24-bit uniform samples in (0, 1].
    x1 = (h0 ^ torch.bitwise_right_shift(h0, 17)) * 0xBF58476D1CE4E5B
    x1 = x1 ^ torch.bitwise_right_shift(x1, 31)
    x2 = ((h0 + 0x243F6A8885A308D) ^ torch.bitwise_right_shift(h0 + 1, 19)) * 0x94D049BB133111E
    x2 = x2 ^ torch.bitwise_right_shift(x2, 29)
    mask24 = (1 << 24) - 1
    inv24 = 1.0 / float(1 << 24)
    u1 = ((x1 & mask24).to(dtype=torch.float32) + 0.5) * inv24
    u2 = ((x2 & mask24).to(dtype=torch.float32) + 0.5) * inv24
    r = torch.sqrt((-2.0 * torch.log(u1.clamp(min=1e-7))).clamp(min=0.0))
    theta = (2.0 * math.pi) * u2
    g = (r * torch.cos(theta)).view(d, cur_m)
    gn = torch.linalg.vector_norm(g, dim=0, keepdim=True).clamp(min=1e-12)
    return g / gn


def _map_fm8_to_buckets_zero_sync(pids_i64: Tensor, lut: Tensor) -> tuple[Tensor, Tensor]:
    """Map ``FM-8`` partition IDs to static bucket indices ``0..8`` (trash ``9``), 0 host syncs."""
    in_range = (pids_i64 >= 0) & (pids_i64 < _FM8_LUT_SIZE)
    safe_ids = torch.where(in_range, pids_i64, torch.zeros_like(pids_i64))
    raw_bkt = lut.index_select(0, safe_ids)
    trash = torch.full_like(raw_bkt, _FM8_TRASH_BUCKET)
    bkt = torch.where(in_range, raw_bkt, trash)
    is_legal = in_range & (raw_bkt < _FM8_NUM_LEGAL_BUCKETS)
    return bkt, is_legal


def _split_f64_to_f32_pair(val: float) -> tuple[float, float]:
    """Split an exact binary64 scalar into non-overlapping binary32 ``(hi, lo)`` pair."""
    hi = float(struct.unpack("<f", struct.pack("<f", float(val)))[0])
    lo = float(struct.unpack("<f", struct.pack("<f", float(val) - hi))[0])
    return hi, lo


def so2_circular_dispersion_loss_fp64(
    z_pairs: Tensor,
    *,
    active_mask: Tensor | None = None,
    eps: float = 1e-12,
    cov_weight: float = 0.0,
    zero_sync: bool = False,
) -> Tensor:
    """Manifold-consistent ``SO(2)`` circular angular dispersion loss for Family ``F2`` (FIX-11).

    Maximizes circular dispersion ``1 - |E[e^{i theta_k}]|`` on each unit-circle pair ``k`` by
    minimizing the smooth resultant length ``mean_k(sqrt(||E[u_k]||_2^2 + eps) - sqrt(eps))``
    (zero when phases are uniformly spread around ``S^1``; purely tangential on ``SO(2)``,
    eliminating Euclidean ``VICReg`` radial variance conflict with geodesic ``JEPA``).
    Optional ``cov_weight > 0`` decorrelates distinct phase pairs via off-diagonal unit-phasor
    cross-covariance without altering pair radii.
    """
    _require_tensor(z_pairs, "z_pairs")
    eps_v = _require_finite_float(eps, "eps", min_value=1e-30, strict_min=True)
    cov_w = _require_finite_float(cov_weight, "cov_weight", min_value=0.0)
    z_sync = _require_strict_bool(zero_sync, "zero_sync")
    assert_strict_ieee_fp32_runtime(
        z_pairs,
        device=z_pairs.device,
        allow_fp64_tensors=True,
        require_finite=not z_sync,
    )
    if z_pairs.ndim != 2 or int(z_pairs.shape[1]) < 2 or int(z_pairs.shape[1]) % 2 != 0:
        raise ValueError(
            f"z_pairs must have 2-D shape [N, 2K] with even 2K >= 2, got {tuple(z_pairs.shape)}"
        )
    n, d = int(z_pairs.shape[0]), int(z_pairs.shape[1])
    k_pairs = d // 2
    if n < 2:
        false_m = torch.zeros_like(z_pairs, dtype=torch.bool)
        z_zero = torch.where(
            false_m, z_pairs.to(dtype=torch.float64), torch.zeros_like(z_pairs, dtype=torch.float64)
        ).sum()
        return _guard_autograd_fp32(z_zero, allow_fp64_grad=True, zero_sync=z_sync)

    if active_mask is None:
        am_b = torch.ones((n,), dtype=torch.bool, device=z_pairs.device)
    else:
        if not isinstance(active_mask, Tensor) or active_mask.dtype != torch.bool:
            raise TypeError("active_mask must be a boolean torch.Tensor")
        if tuple(active_mask.shape) != (n,):
            raise ValueError(f"active_mask shape {tuple(active_mask.shape)} != ({n},)")
        am_b = active_mask.to(device=z_pairs.device)
    am_f = am_b.to(dtype=torch.float64)

    # Double-where pre-mask BEFORE project_so2_unit_pairs_fp64 so inactive NaN/Inf rows NEVER
    # leak NaN * 0.0 = NaN in forward or backward (P1-7) and incur 0 H2D copies inside CUDAGraph.
    unit_stub = torch.cat(
        [
            torch.ones((1, k_pairs, 1), dtype=z_pairs.dtype, device=z_pairs.device),
            torch.zeros((1, k_pairs, 1), dtype=z_pairs.dtype, device=z_pairs.device),
        ],
        dim=-1,
    )
    z_safe = torch.where(am_b.view(n, 1), z_pairs, unit_stub.reshape(1, d).expand_as(z_pairs))
    count = am_f.sum()
    u_unit = project_so2_unit_pairs_fp64(z_safe, zero_sync=z_sync).reshape(n, k_pairs, 2)
    u_masked = torch.where(am_b.view(n, 1, 1), u_unit, torch.zeros_like(u_unit))
    safe_cnt = count.clamp(min=1.0)
    mean_vec = u_masked.sum(dim=0) / safe_cnt  # (K, 2)
    r_sq = mean_vec.pow(2).sum(dim=-1)  # (K,)
    disp_loss = (torch.sqrt(r_sq + eps_v) - math.sqrt(eps_v)).clamp(min=0.0).mean()

    if cov_w > 0.0 and k_pairs >= 2:
        uc = torch.where(
            am_b.view(n, 1, 1), u_unit - mean_vec.unsqueeze(0), torch.zeros_like(u_unit)
        )
        uc_flat = uc.reshape(n, d)
        denom_c = (count - 1.0).clamp(min=1.0)
        cov = (uc_flat.transpose(0, 1) @ uc_flat) / denom_c  # (2K, 2K)
        # Zero out 2x2 diagonal blocks (within-pair cos/sin correlation stays on S^1)
        idx_k = torch.arange(d, device=z_pairs.device) // 2
        off_pair = (idx_k[:, None] != idx_k[None, :]).to(dtype=torch.float64)
        off_cov_loss = (cov.pow(2) * off_pair).sum() / float(d)
        disp_loss = disp_loss + cov_w * off_cov_loss

    has_two = count >= 2.0
    zero_t = torch.where(
        torch.zeros_like(z_safe, dtype=torch.bool),
        z_safe.to(dtype=torch.float64),
        torch.zeros_like(z_safe, dtype=torch.float64),
    ).sum()
    out = torch.where(has_two, disp_loss, zero_t)
    return _guard_autograd_fp32(out, allow_fp64_grad=True, zero_sync=z_sync)


def sigreg_epps_pulley_loss_v2(
    z: Tensor,
    *,
    fm8_partition_ids: Tensor,
    active_mask: Tensor | None = None,
    num_slices: int = 512,
    step: int = 0,
    seed: int = 42,
    num_knots: int = 17,
    t_max: float = 5.0,
    sigma: float = 1.0,
    chunk_size: int = 128,
    fresh_per_step: bool = True,
    use_orthogonal_blocks: bool = False,
    zero_sync: bool = False,
    fm8_lut: Tensor | None = None,
    knots_t: Tensor | None = None,
    knot_weights_t: Tensor | None = None,
    cf_target_t: Tensor | None = None,
    step_counter_i64: Tensor | None = None,
) -> Tensor:
    """Zero-sync, fresh per-step GPU ``SIGReg`` (LeJEPA Epps-Pulley) grouped by ``FM-8`` (U-04).

    Tests isotropic ``N(0, I_D)`` via the 1-D Cramér-Wold empirical characteristic function on
    ``num_slices`` (default ``512``; supports ``256..1024+``) fresh unit-normalized directions
    ``U_t in R^{D x M}``, eliminating the constant 32-slice ``99.2%`` blindspot at ``D=4096``.
    Uses 10-bucket deterministic pure-IEEE SGEMM reductions (9 legal ``FM-8`` partitions + 1 trash
    bucket) with ZERO ``.cpu().tolist()``, ZERO ``torch.unique``, ZERO ``.item()`` host syncs,
    and exact ``0.000e+00`` cross-partition gradient bleed.
    """
    _require_tensor(z, "z")
    _require_tensor(fm8_partition_ids, "fm8_partition_ids")
    m_slices = _require_strict_int(num_slices, "num_slices", min_value=1, max_value=8192)
    step_i = _require_strict_int(step, "step", min_value=0)
    seed_i = _require_strict_int(seed, "seed")
    k_knots = _require_strict_int(num_knots, "num_knots", min_value=3, max_value=129)
    tmax_v = _require_finite_float(t_max, "t_max", min_value=0.1, max_value=50.0)
    sig_v = _require_finite_float(sigma, "sigma", min_value=1e-4, strict_min=True)
    c_sz = _require_strict_int(chunk_size, "chunk_size", min_value=1, max_value=4096)
    fresh = _require_strict_bool(fresh_per_step, "fresh_per_step")
    orth = _require_strict_bool(use_orthogonal_blocks, "use_orthogonal_blocks")
    z_sync = _require_strict_bool(zero_sync, "zero_sync")

    assert_strict_ieee_fp32_runtime(
        z, device=z.device, allow_fp64_tensors=False, require_finite=False
    )
    if z.ndim != 2:
        raise ValueError(f"z must be 2-D [N, D], got shape {tuple(z.shape)}")
    n, d = int(z.shape[0]), int(z.shape[1])
    if fm8_partition_ids.ndim != 1 or int(fm8_partition_ids.shape[0]) != n:
        raise ValueError(
            f"fm8_partition_ids must have shape ({n},), got {tuple(fm8_partition_ids.shape)}"
        )
    if fm8_partition_ids.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
        raise TypeError(
            f"fm8_partition_ids must be signed integer tensor, got {fm8_partition_ids.dtype}"
        )
    dev = z.device
    if active_mask is not None:
        if not isinstance(active_mask, Tensor) or active_mask.dtype != torch.bool:
            raise TypeError("active_mask must be a boolean torch.Tensor")
        if tuple(active_mask.shape) != (n,):
            raise ValueError(f"active_mask shape {tuple(active_mask.shape)} != ({n},)")

    lut = _build_fm8_lut(dev) if fm8_lut is None else fm8_lut
    pids_i64 = fm8_partition_ids.to(device=dev, dtype=torch.int64)
    bkt_raw, is_legal = _map_fm8_to_buckets_zero_sync(pids_i64, lut)
    row_ok = (is_legal & active_mask.to(device=dev)) if active_mask is not None else is_legal

    if not z_sync and n > 0 and d > 0:
        z_active_only = torch.where(row_ok.unsqueeze(-1), z, torch.zeros_like(z))
        assert_strict_ieee_fp32_runtime(
            z_active_only, device=dev, allow_fp64_tensors=False, require_finite=True
        )

    if n < 2 or d < 1:
        z_empty = torch.where(torch.zeros_like(z, dtype=torch.bool), z, torch.zeros_like(z)).sum()
        return _guard_autograd_fp32(z_empty, allow_fp64_grad=False, zero_sync=z_sync)

    trash_t = torch.full_like(bkt_raw, _FM8_TRASH_BUCKET)
    bkt = torch.where(row_ok, bkt_raw, trash_t)  # (N,) in [0, 9]
    row_f = row_ok.to(dtype=torch.float32)

    bkt_oh_t = (
        F.one_hot(bkt, num_classes=_FM8_TOTAL_BUCKETS)[:, :_FM8_NUM_LEGAL_BUCKETS]
        .to(dtype=torch.float32)
        .transpose(0, 1)
        .contiguous()
    )  # (9, N) exact deterministic indicator (zero CUDA atomicAdd non-determinism!)
    legal_counts = bkt_oh_t @ row_f
    legal_has_two = legal_counts >= 2.0  # (9,) bool
    inv_counts = torch.where(
        legal_has_two, 1.0 / legal_counts.clamp(min=1.0), torch.zeros_like(legal_counts)
    )  # (9,)
    # Mask single-asset / inactive partitions BEFORE z_safe @ u_mat & cos() so finite 1e38 or
    # inactive NaN rows can NEVER overflow cos(inf)=NaN and bleed into healthy partitions (P1-7)!
    cnt_pad = torch.cat([legal_counts, torch.zeros((1,), dtype=torch.float32, device=dev)], dim=0)
    row_eff_b = row_ok & (cnt_pad.index_select(0, bkt) >= 2.0)

    if knots_t is None or knot_weights_t is None or cf_target_t is None:
        idx_k = torch.arange(k_knots, dtype=torch.int64, device=dev)
        dt = (2.0 * tmax_v) / float(k_knots - 1)
        knots = -tmax_v + idx_k.to(dtype=torch.float32) * dt
        is_end = (idx_k == 0) | (idx_k == (k_knots - 1))
        trap = torch.where(
            is_end,
            torch.full((k_knots,), 0.5 * dt, dtype=torch.float32, device=dev),
            torch.full((k_knots,), dt, dtype=torch.float32, device=dev),
        )
        w_g = torch.exp(-knots.pow(2) / (2.0 * sig_v * sig_v))
        kw = trap * w_g
        cf_tgt = torch.exp(-0.5 * knots.pow(2))
    else:
        knots = knots_t
        kw = knot_weights_t
        cf_tgt = cf_target_t
        k_knots = int(knots.shape[0])

    z_safe = torch.where(row_eff_b.unsqueeze(-1), z, torch.zeros_like(z))
    capturing = dev.type == "cuda" and _is_cuda_stream_capturing()

    step_for_hash: Tensor | None = None
    if capturing and fresh:
        if step_counter_i64 is not None:
            step_for_hash = step_counter_i64
        else:
            step_for_hash = None

    total_acc = torch.zeros((), dtype=torch.float32, device=dev)
    for c_idx, start_m in enumerate(range(0, m_slices, c_sz)):
        cur_m = min(c_sz, m_slices - start_m)
        if not fresh:
            cache_k = (str(dev), d, cur_m, seed_i, c_idx, orth)
            cached_u = _SIGREG_FIXED_SLICE_CACHE.get(cache_k)
            if cached_u is not None and not cached_u.is_inference():
                u_mat = cached_u
            elif capturing:
                # Deterministic constant slices keyed strictly by (seed, c_idx) inside CUDAGraph
                # (respects fresh_per_step=False & seed with zero RNG drift across replays, P2-5).
                u_mat = _stateless_unit_gaussian_slices_f32(
                    d, cur_m, seed_i64=seed_i, step_t=None, chunk_idx=c_idx, device=dev
                )
            else:
                seed_tag = (
                    f"{seed_i}".encode("ascii")
                    if seed_i.bit_length() <= 64
                    else seed_i.to_bytes((seed_i.bit_length() + 8) // 8, "little", signed=True)
                )
                h_bytes = hashlib.blake2b(
                    b"v15_sigreg_v2:" + seed_tag + f":0:{c_idx}".encode("ascii"), digest_size=8
                ).digest()
                c_seed = int.from_bytes(h_bytes, "little", signed=False) & 0x7FFF_FFFF_FFFF_FFFF
                with torch.inference_mode(False), torch.no_grad():
                    gen = torch.Generator(device=dev).manual_seed(c_seed)
                    u_raw = torch.randn((d, cur_m), generator=gen, device=dev, dtype=torch.float32)
                    if orth and cur_m <= d:
                        u_mat, _ = torch.linalg.qr(u_raw, mode="reduced")
                    else:
                        u_norm = torch.linalg.vector_norm(u_raw, dim=0, keepdim=True).clamp(
                            min=1e-12
                        )
                        u_mat = u_raw / u_norm
                if len(_SIGREG_FIXED_SLICE_CACHE) < _SIGREG_SLICE_CACHE_MAX:
                    _SIGREG_FIXED_SLICE_CACHE[cache_k] = u_mat
        elif capturing:
            if step_for_hash is not None:
                # Fresh deterministic seed-keyed slices per CUDAGraph replay (P2-5).
                u_mat = _stateless_unit_gaussian_slices_f32(
                    d, cur_m, seed_i64=seed_i, step_t=step_for_hash, chunk_idx=c_idx, device=dev
                )
            else:
                # Standalone capture without step_counter_i64: mix seed hash with Philox noise.
                u_raw = torch.randn((d, cur_m), device=dev, dtype=torch.float32)
                u_seed = _stateless_unit_gaussian_slices_f32(
                    d, cur_m, seed_i64=seed_i, step_t=None, chunk_idx=c_idx, device=dev
                )
                u_mix = u_raw + 0.25 * u_seed
                u_norm = torch.linalg.vector_norm(u_mix, dim=0, keepdim=True).clamp(min=1e-12)
                u_mat = u_mix / u_norm
        else:
            seed_tag = (
                f"{seed_i}".encode("ascii")
                if seed_i.bit_length() <= 64
                else seed_i.to_bytes((seed_i.bit_length() + 8) // 8, "little", signed=True)
            )
            step_tag = (
                f"{step_i}".encode("ascii")
                if step_i.bit_length() <= 64
                else step_i.to_bytes((step_i.bit_length() + 8) // 8, "little", signed=True)
            )
            h_bytes = hashlib.blake2b(
                b"v15_sigreg_v2:" + seed_tag + b":" + step_tag + f":{c_idx}".encode("ascii"),
                digest_size=8,
            ).digest()
            c_seed = int.from_bytes(h_bytes, "little", signed=False) & 0x7FFF_FFFF_FFFF_FFFF
            gen = torch.Generator(device=dev).manual_seed(c_seed)
            u_raw = torch.randn((d, cur_m), generator=gen, device=dev, dtype=torch.float32)
            if orth and cur_m <= d:
                u_mat, _ = torch.linalg.qr(u_raw, mode="reduced")
            else:
                u_norm = torch.linalg.vector_norm(u_raw, dim=0, keepdim=True).clamp(min=1e-12)
                u_mat = u_raw / u_norm

        # Pure IEEE FP32 projection: [N, D] @ [D, cur_m] -> [N, cur_m]
        proj = z_safe @ u_mat
        mk = cur_m * k_knots
        angles = (proj.unsqueeze(-1) * knots.view(1, 1, k_knots)).reshape(n, mk)
        cos_a = torch.where(row_eff_b.unsqueeze(-1), torch.cos(angles), torch.zeros_like(angles))
        sin_a = torch.where(row_eff_b.unsqueeze(-1), torch.sin(angles), torch.zeros_like(angles))
        sum_cos = bkt_oh_t @ cos_a
        sum_sin = bkt_oh_t @ sin_a
        mean_cos = (sum_cos * inv_counts.unsqueeze(-1)).view(_FM8_NUM_LEGAL_BUCKETS, cur_m, k_knots)
        mean_sin = (sum_sin * inv_counts.unsqueeze(-1)).view(_FM8_NUM_LEGAL_BUCKETS, cur_m, k_knots)
        diff_c = mean_cos - cf_tgt.view(1, 1, k_knots)
        ep_per_bkt = ((diff_c.pow(2) + mean_sin.pow(2)) * kw.view(1, 1, k_knots)).sum(dim=(1, 2))
        total_acc = (
            total_acc + torch.where(legal_has_two, ep_per_bkt, torch.zeros_like(ep_per_bkt)).sum()
        )

    if capturing and fresh and step_counter_i64 is not None:
        with torch.no_grad():
            step_counter_i64.add_(1)

    # Sum across active FM-8 partitions (exact 0.000e+00 cross-partition bleed!), average over M.
    out = total_acc / float(m_slices)
    return _guard_autograd_fp32(out, allow_fp64_grad=False, zero_sync=z_sync)


def apply_causal_revin_fe2_fp32(
    x: Tensor,
    *,
    era_tag: Tensor | None = None,
    window: int = 20,
    scale_mode: Literal["welford", "rms"] = "welford",
    time_dim: int = 1,
    eps: float = 1e-6,
    return_scale: bool = False,
    check_finite: bool = True,
) -> Tensor | tuple[Tensor, Tensor]:
    """Scale-only causal RevIN via fused Triton ``FE-2`` (ZERO ``+ mu_w`` mean re-addition).

    Lazily imports ``scale_only_causal_revin_fp32`` from ``triton_v15_fe_and_targets`` to keep
    ``pretrain_world_model_curriculum`` 100% clean-boot knob-pure at import time.
    """
    _require_tensor(x, "x")
    win_i = _require_strict_int(window, "window", min_value=1)
    td_i = _require_strict_int(time_dim, "time_dim")
    eps_v = _require_finite_float(eps, "eps", min_value=0.0, strict_min=True)
    ret_sc = _require_strict_bool(return_scale, "return_scale")
    chk_fin = _require_strict_bool(check_finite, "check_finite")
    from mars_titan.v15.kernels.triton_v15_fe_and_targets import scale_only_causal_revin_fp32

    return scale_only_causal_revin_fp32(
        x,
        window=win_i,
        time_dim=td_i,
        scale_mode=scale_mode,
        era_tag=era_tag,
        eps_floor=eps_v,
        return_scale=ret_sc,
        check_finite=chk_fin,
    )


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
    loss_mode: Literal["pinball", "crps_mix_fz0"] = "pinball",
    fz0_weight: float = 0.0,
    fz0_alpha: float = 0.05,
    fz0_c0: float = 2.0,
    p_ruin: Tensor | None = None,
    ruin_recovery_factor: Tensor | None = None,
    expm1_log_clamp: float = 10.0,
    check_finite: bool = True,
) -> tuple[dict[int, Tensor], int]:
    """Compute per-``FM-8`` strictly proper 19Q ``CRPS``/pinball or fused ``K3-CRPS-FZ0`` loss.

    Masked strictly by ``EraTag >= 0`` (``FRESH +1`` and ``STALE_PIT 0`` LIVE; ``ERA_ABSENT -1``
    literal ``0.000e+00`` loss & grad even if ``targets`` carries ``NaN``/``Inf`` on absent cells).
    When ``loss_mode == 'crps_mix_fz0'``, lazily dispatches to ``fused_crps_mix_fz0_loss_fp32``
    (Triton ``K3-CRPS-FZ0`` on CUDA, exact ``FP64`` oracle parity).
    """
    _require_tensor(quantiles, "quantiles")
    _require_tensor(targets, "targets")
    if loss_mode not in ("pinball", "crps_mix_fz0"):
        raise ValueError(f"loss_mode must be 'pinball' or 'crps_mix_fz0', got {loss_mode!r}")
    fz0_w = _require_finite_float(fz0_weight, "fz0_weight", min_value=0.0)
    fz0_a = _require_finite_float(
        fz0_alpha, "fz0_alpha", min_value=0.0, max_value=1.0, strict_min=True, strict_max=True
    )
    fz0_c = _require_finite_float(fz0_c0, "fz0_c0", min_value=0.0, strict_min=True)
    clamp_v = _require_finite_float(
        expm1_log_clamp, "expm1_log_clamp", min_value=0.1, max_value=20.0
    )
    chk_fin = _require_strict_bool(check_finite, "check_finite")
    assert_strict_ieee_fp32_runtime(
        quantiles, device=quantiles.device, allow_fp64_tensors=True, require_finite=chk_fin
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
    if chk_fin and bool((act_2d & (~torch.isfinite(t64_raw))).any().item()):
        raise ValueError("Non-finite active target values detected in quantile_crps_pinball_loss")

    rows_by_pid: dict[int, list[int]] = {}
    for i in range(n):
        if rv_np is not None and not bool(rv_np[i]):
            continue
        pid = int(pids_np[i])
        if pid != INACTIVE_FM8_PARTITION_ID:
            rows_by_pid.setdefault(pid, []).append(i)

    if loss_mode == "crps_mix_fz0":
        from mars_titan.v15.kernels.triton_v15_decision_kernels import fused_crps_mix_fz0_loss_fp32

        q32 = quantiles.to(dtype=torch.float32)
        t32_safe = torch.where(
            act_2d,
            targets.to(dtype=torch.float32),
            torch.zeros((n, h), dtype=torch.float32, device=quantiles.device),
        )
        pr_t = (
            torch.zeros((n, h), dtype=torch.float32, device=quantiles.device)
            if p_ruin is None
            else _require_tensor(p_ruin, "p_ruin").to(dtype=torch.float32)
        )
        rec_t = (
            torch.zeros((n, h), dtype=torch.float32, device=quantiles.device)
            if ruin_recovery_factor is None
            else _require_tensor(ruin_recovery_factor, "ruin_recovery_factor").to(
                dtype=torch.float32
            )
        )
        losses_k3: dict[int, Tensor] = {}
        total_act_k3 = 0
        for pid in sorted(rows_by_pid.keys()):
            idx_t = torch.tensor(rows_by_pid[pid], dtype=torch.long, device=quantiles.device)
            am_p = act_2d.index_select(0, idx_t)
            cnt = int(am_p.sum().item())
            qp = q32.index_select(0, idx_t)
            if cnt == 0:
                losses_k3[pid] = _guard_autograd_fp32(
                    (qp.to(dtype=torch.float64) * 0.0).sum(), allow_fp64_grad=True
                )
                continue
            k3_val = fused_crps_mix_fz0_loss_fp32(
                qp,
                pr_t.index_select(0, idx_t),
                rec_t.index_select(0, idx_t),
                t32_safe.index_select(0, idx_t),
                mask_valid=am_p,
                expm1_log_clamp=clamp_v,
                fz0_weight=fz0_w,
                fz0_alpha=fz0_a,
                fz0_l_min=1.0 - fz0_c,
                check_finite=chk_fin,
            )
            losses_k3[pid] = _guard_autograd_fp32(
                k3_val.to(dtype=torch.float64), allow_fp64_grad=True
            )
            total_act_k3 += cnt
        return losses_k3, total_act_k3

    taus = torch.tensor(CANONICAL_19Q_TAUS, dtype=torch.float64, device=quantiles.device).view(
        1, 1, _NUM_CANONICAL_19Q
    )
    w_raw = torch.tensor(CANONICAL_19Q_WEIGHTS, dtype=torch.float64, device=quantiles.device)
    weights = (w_raw / w_raw.sum()).view(1, 1, _NUM_CANONICAL_19Q)

    q64 = quantiles.to(dtype=torch.float64)
    t_safe = torch.where(act_2d, t64_raw, torch.zeros_like(t64_raw))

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
        # Copy initial weights + stop-grad freeze + Kahan (hi, lo) FP32 EMA limbs (CX-W2-08)
        ema_lo_names: list[str] = []
        with torch.no_grad():
            for idx_p, (p_tgt, p_ctx) in enumerate(
                zip(
                    self.target_encoder.parameters(), self.context_encoder.parameters(), strict=True
                )
            ):
                p_tgt.copy_(p_ctx)
                p_tgt.requires_grad_(False)
                b_nm = f"_ema_lo_{idx_p}"
                self.register_buffer(b_nm, torch.zeros_like(p_tgt, dtype=torch.float32))
                ema_lo_names.append(b_nm)
        self._ema_lo_names: tuple[str, ...] = tuple(ema_lo_names)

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
        h_vec = self.horizon_embed.weight[h_s : h_s + 1]
        z_pred = self.predictor(z_ctx + h_vec)
        if self.is_so2_family:
            z_pred = project_so2_unit_pairs_fp64(z_pred).to(dtype=torch.float32)
        return _guard_autograd_fp32(z_pred, module=self, allow_fp64_grad=False)

    def reset_ema_compensation_(self) -> None:
        """Zero Kahan ``FP32`` low-limb compensation buffers (call after manual weight reset)."""
        with torch.no_grad():
            for b_nm in self._ema_lo_names:
                buf = getattr(self, b_nm)
                buf.zero_()

    def _get_ema_lo_buffers(self) -> list[Tensor]:
        return [getattr(self, b_nm) for b_nm in self._ema_lo_names]

    def update_ema_target_compensated_(
        self,
        *,
        alpha_hi: float | Tensor,
        alpha_lo: float | Tensor,
        momentum_f64: float | None = None,
        skip_mask: Tensor | None = None,
    ) -> None:
        """Zero-sync pure-IEEE ``FP32`` Kahan ``(hi, lo)`` compensated EMA update (CX-W2-08).

        Preserves sub-ULP increments ``(1 - tau) * (p_ctx - p_tgt)`` down to ``<= 1 ULP`` even
        at ``tau = 0.9999`` / ``0.99999`` (eliminating complete ``FP32`` rounding freeze!) using
        batched ``torch._foreach_*`` Knuth ``TwoSum`` in ``0.25`` dyadic-scaled space so
        ``(+FLT_MAX) - (-FLT_MAX)`` and ``alpha in [0, 1]`` (incl. ``tau < 0.5`` and ``tau = 0``)
        NEVER overflow ``FLT_MAX`` (P1-5). For ``F2`` ``fc2.weight``, runs identical canonical
        ``_normalize_so2_pairs_with_scale_fp64`` + antipodal ``+pi`` geodesic interpolation on
        both eager and ``CUDAGraph`` paths (P1-6). Optional scalar bool ``skip_mask`` freezes all
        target & compensation buffers bit-for-bit on fault steps without any host sync (P0-1).
        """
        euc_hi: list[Tensor] = []
        euc_lo: list[Tensor] = []
        euc_ctx: list[Tensor] = []
        so2_triple: tuple[Tensor, Tensor, Tensor] | None = None
        lo_bufs = self._get_ema_lo_buffers()

        with torch.no_grad():
            for (name, p_tgt), p_lo, p_ctx in zip(
                self.target_encoder.named_parameters(),
                lo_bufs,
                self.context_encoder.parameters(),
                strict=True,
            ):
                if self.is_so2_family and name == "fc2.weight" and int(p_tgt.shape[0]) % 2 == 0:
                    so2_triple = (p_tgt, p_lo, p_ctx)
                else:
                    euc_hi.append(p_tgt)
                    euc_lo.append(p_lo)
                    euc_ctx.append(p_ctx)

            if euc_hi:
                dev_e = euc_hi[0].device
                a_hi_eff: float | Tensor = alpha_hi
                a_lo_eff: float | Tensor = alpha_lo
                if skip_mask is not None:
                    ah_t = (
                        alpha_hi.to(device=dev_e, dtype=torch.float32).reshape(())
                        if isinstance(alpha_hi, Tensor)
                        else torch.full((), float(alpha_hi), dtype=torch.float32, device=dev_e)
                    )
                    al_t = (
                        alpha_lo.to(device=dev_e, dtype=torch.float32).reshape(())
                        if isinstance(alpha_lo, Tensor)
                        else torch.full((), float(alpha_lo), dtype=torch.float32, device=dev_e)
                    )
                    sm_b = skip_mask.to(device=dev_e, dtype=torch.bool).reshape(())
                    z0 = torch.zeros((), dtype=torch.float32, device=dev_e)
                    a_hi_eff = torch.where(sm_b, z0, ah_t)
                    a_lo_eff = torch.where(sm_b, z0, al_t)

                # 0.25 dyadic-scaled Knuth TwoSum: |q_*| <= 0.25*FLT_MAX, |d_q| <= 0.5*FLT_MAX,
                # |t_hi| <= 0.5*FLT_MAX, |s_q| <= 0.25*FLT_MAX, |v| <= 0.5*FLT_MAX for ALL
                # alpha in [0, 1] (incl. tau < 0.5 & tau = 0.0) with 0 ULP mantissa loss! (P1-5)
                q_ctx = torch._foreach_mul(euc_ctx, 0.25)
                q_hi = torch._foreach_mul(euc_hi, 0.25)
                q_lo = torch._foreach_mul(euc_lo, 0.25)
                d_q = torch._foreach_sub(q_ctx, q_hi)
                torch._foreach_sub_(d_q, q_lo)
                term_hi = torch._foreach_mul(d_q, a_hi_eff)
                term_lo = torch._foreach_mul(d_q, a_lo_eff)
                torch._foreach_add_(term_lo, q_lo)
                # Two-stage Knuth TwoSum: Stage 1 TwoSum(q_hi, term_hi) -> (s1, e1) preserves
                # full 48-bit mantissa even when |term_lo| < 0.5*ulp(term_hi) (0 < tau < 2^-25,
                # P2-D), then Stage 2 TwoSum(s1, e1 + term_lo) -> (s_q, e_q) renormalizes cleanly!
                s1 = torch._foreach_add(q_hi, term_hi)
                v1 = torch._foreach_sub(s1, q_hi)
                s1_minus_v1 = torch._foreach_sub(s1, v1)
                e1_a = torch._foreach_sub(q_hi, s1_minus_v1)
                e1_b = torch._foreach_sub(term_hi, v1)
                e_tot = torch._foreach_add(e1_a, e1_b)
                torch._foreach_add_(e_tot, term_lo)
                s_q = torch._foreach_add(s1, e_tot)
                v2 = torch._foreach_sub(s_q, s1)
                sq_minus_v2 = torch._foreach_sub(s_q, v2)
                e2_a = torch._foreach_sub(s1, sq_minus_v2)
                e2_b = torch._foreach_sub(e_tot, v2)
                e_q = torch._foreach_add(e2_a, e2_b)
                new_hi_list = torch._foreach_mul(s_q, 4.0)
                new_lo_list = torch._foreach_mul(e_q, 4.0)

                # Exact tau == 0.0 (alpha == 1.0, i.e. alpha_hi >= 1.0 AND alpha_lo >= 0.0)
                # replacement + bit-exact skip_mask preservation. Checking alpha_lo >= 0.0 ensures
                # tiny 0 < tau < 2^-25 (where alpha_hi == 1.0, alpha_lo == -tau < 0) keeps exact
                # compensated TwoSum precision instead of dropping alpha_lo (P2-D).
                is_rep_t = (
                    (a_hi_eff >= 1.0) & (a_lo_eff >= 0.0)
                    if isinstance(a_hi_eff, Tensor) or isinstance(a_lo_eff, Tensor)
                    else (float(a_hi_eff) >= 1.0 and float(a_lo_eff) >= 0.0)
                )
                if isinstance(is_rep_t, bool):
                    if is_rep_t:
                        torch._foreach_copy_(euc_hi, euc_ctx)
                        torch._foreach_zero_(euc_lo)
                    elif skip_mask is not None:
                        sm_b = skip_mask.to(device=dev_e, dtype=torch.bool).reshape(())
                        for ph, pl, nh, nl in zip(
                            euc_hi, euc_lo, new_hi_list, new_lo_list, strict=True
                        ):
                            ph.copy_(torch.where(sm_b, ph, nh))
                            pl.copy_(torch.where(sm_b, pl, nl))
                    else:
                        torch._foreach_copy_(euc_hi, new_hi_list)
                        torch._foreach_copy_(euc_lo, new_lo_list)
                else:
                    rep_b = is_rep_t.reshape(())
                    sm_b = (
                        skip_mask.to(device=dev_e, dtype=torch.bool).reshape(())
                        if skip_mask is not None
                        else None
                    )
                    for ph, pl, pc, nh, nl in zip(
                        euc_hi, euc_lo, euc_ctx, new_hi_list, new_lo_list, strict=True
                    ):
                        cand_h = torch.where(rep_b, pc, nh)
                        cand_l = torch.where(rep_b, torch.zeros_like(pl), nl)
                        if sm_b is not None:
                            ph.copy_(torch.where(sm_b, ph, cand_h))
                            pl.copy_(torch.where(sm_b, pl, cand_l))
                        else:
                            ph.copy_(cand_h)
                            pl.copy_(cand_l)

            if so2_triple is not None:
                p_tgt, p_lo, p_ctx = so2_triple
                dev_s = p_tgt.device
                if momentum_f64 is not None:
                    mom_t = torch.full((), float(momentum_f64), dtype=torch.float64, device=dev_s)
                else:
                    a64 = (
                        alpha_hi.to(dtype=torch.float64) + alpha_lo.to(dtype=torch.float64)
                        if isinstance(alpha_hi, Tensor) and isinstance(alpha_lo, Tensor)
                        else torch.full(
                            (),
                            float(alpha_hi) + float(alpha_lo),
                            dtype=torch.float64,
                            device=dev_s,
                        )
                    )
                    mom_t = (1.0 - a64).clamp(min=0.0, max=1.0)
                if skip_mask is not None:
                    sm_s = skip_mask.to(device=dev_s, dtype=torch.bool).reshape(())
                    mom_t = torch.where(
                        sm_s, torch.ones((), dtype=torch.float64, device=dev_s), mom_t
                    )
                t_step = (1.0 - mom_t).clamp(min=0.0, max=1.0)
                t64 = p_tgt.to(dtype=torch.float64) + p_lo.to(dtype=torch.float64)
                c64 = p_ctx.to(dtype=torch.float64)
                t_t = t64.transpose(0, 1)  # (H, 2K)
                c_t = c64.transpose(0, 1)
                h_dim, d_dim = int(t_t.shape[0]), int(t_t.shape[1])
                n_k = d_dim // 2
                t_p = t_t.reshape(h_dim, n_k, 2)
                c_p = c_t.reshape(h_dim, n_k, 2)
                r_t = torch.linalg.vector_norm(t_p, dim=-1, keepdim=True)
                r_c = torch.linalg.vector_norm(c_p, dim=-1, keepdim=True)
                r_ema = r_t + t_step * (r_c - r_t)
                # Unified zero-sync canonical SO(2) geodesic midpoint (matches eager
                # so2_geodesic_ema_update_fp64 identically incl. (0,0)->(x,y) & antipodes, P1-6!).
                u_t, _, _, _ = _normalize_so2_pairs_with_scale_fp64(t_p, orig_dtype=torch.float64)
                u_c, _, _, _ = _normalize_so2_pairs_with_scale_fp64(c_p, orig_dtype=torch.float64)
                uc, us = u_t[..., 0], u_t[..., 1]
                vc, vs = u_c[..., 0], u_c[..., 1]
                cos_d = (uc * vc + us * vs).clamp(-1.0, 1.0)
                sin_d = vs * uc - vc * us
                antipodal = (cos_d <= -1.0 + _SO2_ANTIPODAL_EPS) & (
                    sin_d.abs() <= _SO2_ANTIPODAL_EPS
                )
                delta = torch.where(
                    antipodal, torch.full_like(cos_d, math.pi), torch.atan2(sin_d, cos_d)
                )
                step_ang = t_step * delta
                ca = torch.cos(step_ang)
                sa = torch.sin(step_ang)
                u_rot = torch.stack([uc * ca - us * sa, us * ca + uc * sa], dim=-1)
                u_ema, _, _, _ = _normalize_so2_pairs_with_scale_fp64(
                    u_rot, orig_dtype=torch.float64
                )
                f32_max = float(torch.finfo(torch.float32).max)
                raw_pair = u_ema * r_ema
                pair_amax = raw_pair.abs().amax(dim=-1, keepdim=True)
                shrink = torch.where(
                    pair_amax > f32_max,
                    f32_max / pair_amax.clamp(min=f32_max),
                    torch.ones_like(pair_amax),
                )
                safe_pair = (raw_pair * shrink).clamp(min=-f32_max, max=f32_max)
                same_pair = (t_p == c_p).all(dim=-1, keepdim=True)
                final_pair = torch.where(same_pair, t_p, safe_pair)
                updated = final_pair.reshape(h_dim, d_dim).transpose(0, 1)
                new_hi = updated.to(dtype=torch.float32)
                new_lo = (updated - new_hi.to(dtype=torch.float64)).to(dtype=torch.float32)
                if skip_mask is not None:
                    sm_s = skip_mask.to(device=dev_s, dtype=torch.bool).reshape(())
                    p_tgt.copy_(torch.where(sm_s, p_tgt, new_hi))
                    p_lo.copy_(torch.where(sm_s, p_lo, new_lo))
                else:
                    p_tgt.copy_(new_hi)
                    p_lo.copy_(new_lo)

    def update_ema_target(self, *, step: int, total_steps: int, zero_sync: bool = False) -> float:
        """Update stop-grad EMA target encoder using Kahan ``(hi, lo)`` ``FP32`` compensation.

        Closes ``CX-W2-08`` (``<= 1 ULP`` tracking at ``tau = 0.9999``, zero stagnation) and
        eliminates per-parameter ``torch.equal`` CUDA host syncs (``CX-W2-01``). At
        ``momentum == 1.0``, returns immediately with bit-exact ``max|dW| == 0.0``.
        For ``F2`` ``fc2.weight``, interpolates pair directions along ``SO(2)`` (preventing
        antipodal midpoint collapse) AND EMA-interpolates pair radii with ``(hi, lo)`` tracking.
        """
        z_sync = _require_strict_bool(zero_sync, "zero_sync")
        assert_strict_ieee_fp32_runtime(module=self, require_finite=not z_sync)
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
        if mom == 0.0:
            with torch.no_grad():
                for p_tgt, p_lo, p_ctx in zip(
                    self.target_encoder.parameters(),
                    self._get_ema_lo_buffers(),
                    self.context_encoder.parameters(),
                    strict=True,
                ):
                    p_tgt.copy_(p_ctx)
                    p_lo.zero_()
                    p_tgt.requires_grad_(False)
            return 0.0
        a_hi, a_lo = _split_f64_to_f32_pair(1.0 - mom)
        self.update_ema_target_compensated_(alpha_hi=a_hi, alpha_lo=a_lo, momentum_f64=mom)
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
    # Wave-2 opt-in upgrades (all default False / 0 => 0.000e+00 diff on legacy configs)
    use_sigreg_v2: bool = False
    sigreg_num_slices: int = 512
    sigreg_fresh_per_step: bool = True
    sigreg_weight: float = 0.25
    predict_innovation_residual: bool = False
    innovation_loss_weight: float = 0.7
    innovation_ar_rho: float | None = None
    f2_use_so2_circular_vicreg: bool = False
    use_k3_crps_on_cuda: bool = False
    f5_fz0_weight: float = 0.0
    use_fe2_revin_on_cuda: bool = False
    fe2_revin_window: int = 20
    overlay_dim: int = 0
    candle_image_dim: int = 0
    high_density_dim: int = 0
    intraday_1m_dim: int = 0
    nsf_dim: int = 0
    deg_dim: int = 0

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
        _require_strict_bool(self.use_sigreg_v2, "use_sigreg_v2")
        _require_strict_int(
            self.sigreg_num_slices, "sigreg_num_slices", min_value=1, max_value=8192
        )
        _require_strict_bool(self.sigreg_fresh_per_step, "sigreg_fresh_per_step")
        _require_finite_float(self.sigreg_weight, "sigreg_weight", min_value=0.0)
        _require_strict_bool(self.predict_innovation_residual, "predict_innovation_residual")
        _require_finite_float(
            self.innovation_loss_weight, "innovation_loss_weight", min_value=0.0, max_value=1.0
        )
        if self.innovation_ar_rho is not None:
            _require_finite_float(
                self.innovation_ar_rho, "innovation_ar_rho", min_value=0.0, max_value=1.0
            )
        _require_strict_bool(self.f2_use_so2_circular_vicreg, "f2_use_so2_circular_vicreg")
        _require_strict_bool(self.use_k3_crps_on_cuda, "use_k3_crps_on_cuda")
        _require_finite_float(self.f5_fz0_weight, "f5_fz0_weight", min_value=0.0)
        _require_strict_bool(self.use_fe2_revin_on_cuda, "use_fe2_revin_on_cuda")
        _require_strict_int(self.fe2_revin_window, "fe2_revin_window", min_value=2, max_value=4096)
        _require_strict_int(self.overlay_dim, "overlay_dim", min_value=0, max_value=16384)
        _require_strict_int(self.candle_image_dim, "candle_image_dim", min_value=0, max_value=16384)
        _require_strict_int(self.high_density_dim, "high_density_dim", min_value=0, max_value=16384)
        _require_strict_int(self.intraday_1m_dim, "intraday_1m_dim", min_value=0, max_value=16384)
        _require_strict_int(self.nsf_dim, "nsf_dim", min_value=0, max_value=16384)
        _require_strict_int(self.deg_dim, "deg_dim", min_value=0, max_value=16384)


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
    # Wave-2 multimodal SSL channels (P1-11; all optional, exact EraTag tri-state masking)
    overlay_features: Tensor | None = None
    overlay_era_tags: Any | None = None
    candle_image_features: Tensor | None = None
    candle_image_era_tags: Any | None = None
    purifier_pit_weights: Tensor | None = None
    high_density_features: Tensor | None = None
    high_density_era_tags: Any | None = None
    intraday_1m_targets: Tensor | None = None
    intraday_1m_era_tags: Any | None = None
    nsf_surprise_features: Tensor | None = None
    nsf_surprise_era_tags: Any | None = None
    deg_neighbor_latents: Tensor | None = None
    deg_neighbor_era_tags: Any | None = None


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


@dataclass(slots=True)
class PretrainZeroSyncStepResult:
    """Zero-sync pure-device GPU return bundle (0 ``.item()`` / D2H host syncs per step)."""

    total_loss: Tensor
    grad_norm: Tensor
    fault_flag_i32: Tensor
    context_latents: Tensor
    predicted_latents: Tensor
    target_latents: Tensor
    raw_total_loss_fp64_t: Tensor | None = None


_BASE_TASK_NAMES: tuple[str, ...] = ("jepa", "vicreg", "obs_physics", "mae_fin")

_MULTIMODAL_CHANNEL_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("obs_overlay_ssl", "overlay_dim", "overlay_features", "overlay_era_tags"),
    ("vis_candle_jepa", "candle_image_dim", "candle_image_features", "candle_image_era_tags"),
    ("hd_surprise_ssl", "high_density_dim", "high_density_features", "high_density_era_tags"),
    ("intraday_1m_ssl", "intraday_1m_dim", "intraday_1m_targets", "intraday_1m_era_tags"),
    ("nsf_surprise_ssl", "nsf_dim", "nsf_surprise_features", "nsf_surprise_era_tags"),
    ("deg_graph_ssl", "deg_dim", "deg_neighbor_latents", "deg_neighbor_era_tags"),
)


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


def _task_names_for_config(config: PretrainWorldModelConfig) -> tuple[str, ...]:
    names = list(_task_names_for_family(config.family_id))
    if config.use_sigreg_v2:
        names.append("sigreg_v2")
    for task_nm, dim_attr, _feat_attr, _era_attr in _MULTIMODAL_CHANNEL_SPECS:
        if int(getattr(config, dim_attr)) > 0:
            names.append(task_nm)
    return tuple(names)


class _SingleZeroSSLHead(nn.Module):
    """Pure-IEEE ``FP32`` Single-Zero (``W_out = 0``) SSL prediction head for multimodal targets."""

    def __init__(
        self, latent_dim: int, hidden_dim: int, out_dim: int, gen: torch.Generator
    ) -> None:
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.fc_in = nn.Linear(latent_dim, hidden_dim, bias=True, dtype=torch.float32)
            self.fc_out = nn.Linear(hidden_dim, out_dim, bias=True, dtype=torch.float32)
        _init_linear_isolated(self.fc_in, gen, gain=1.0)
        _init_linear_isolated(self.fc_out, gen, zero_init=True)

    def forward(self, z: Tensor) -> Tensor:
        return self.fc_out(F.silu(self.fc_in(z)))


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

        # Wave-2 opt-in U-04 innovation adapter (Single-Zero W_out=0) & P1-11 multimodal heads.
        self.innovation_head: _SingleZeroSSLHead | None = None
        if config.predict_innovation_residual:
            gen_inn = torch.Generator(device="cpu").manual_seed(config.seed + 101)
            self.innovation_head = _SingleZeroSSLHead(
                config.latent_dim, config.hidden_dim, config.latent_dim, gen_inn
            )

        mm_heads_dict: dict[str, nn.Module] = {}
        for idx_mm, (task_nm, dim_attr, _feat_attr, _era_attr) in enumerate(
            _MULTIMODAL_CHANNEL_SPECS
        ):
            out_d = int(getattr(config, dim_attr))
            if out_d > 0:
                gen_mm = torch.Generator(device="cpu").manual_seed(config.seed + 131 + idx_mm * 17)
                mm_heads_dict[task_nm] = _SingleZeroSSLHead(
                    config.latent_dim, config.hidden_dim, out_d, gen_mm
                )
        self.mm_heads = nn.ModuleDict(mm_heads_dict)

        # Static 64-entry FM-8 lookup table & 17-knot SIGReg buffers (zero-sync GPU execution).
        self.register_buffer(
            "_fm8_lut", torch.tensor(_FM8_LUT_CPU_VALUES, dtype=torch.int64), persistent=False
        )
        knots_17 = torch.linspace(-5.0, 5.0, 17, dtype=torch.float32)
        dt_17 = 10.0 / 16.0
        trap_17 = torch.full((17,), dt_17, dtype=torch.float32)
        trap_17[0] = 0.5 * dt_17
        trap_17[-1] = 0.5 * dt_17
        self.register_buffer("_sigreg_knots", knots_17, persistent=False)
        self.register_buffer(
            "_sigreg_kw", trap_17 * torch.exp(-0.5 * knots_17.pow(2)), persistent=False
        )
        self.register_buffer("_sigreg_cf_tgt", torch.exp(-0.5 * knots_17.pow(2)), persistent=False)
        self.register_buffer(
            "_sigreg_step_i64", torch.zeros((), dtype=torch.int64), persistent=True
        )
        taus_19 = torch.tensor(CANONICAL_19Q_TAUS, dtype=torch.float32).view(
            1, 1, _NUM_CANONICAL_19Q
        )
        w_raw_19 = torch.tensor(CANONICAL_19Q_WEIGHTS, dtype=torch.float32)
        w_norm_19 = (w_raw_19 / w_raw_19.sum()).view(1, 1, _NUM_CANONICAL_19Q)
        self.register_buffer("_taus_19q_f32", taus_19, persistent=False)
        self.register_buffer("_weights_19q_norm_f32", w_norm_19, persistent=False)
        self._last_zero_sync_raw_total_t: Tensor | None = None

        self.task_names = _task_names_for_config(config)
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
            "sigreg_v2": float(config.sigreg_weight),
            "obs_overlay_ssl": 0.25,
            "vis_candle_jepa": 0.25,
            "hd_surprise_ssl": 0.25,
            "intraday_1m_ssl": 0.35,
            "nsf_surprise_ssl": 0.20,
            "deg_graph_ssl": 0.20,
        }

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        step_key = prefix + "_sigreg_step_i64"
        had_step = step_key in state_dict
        if not had_step:
            with torch.no_grad():
                self._sigreg_step_i64.zero_()
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        if not had_step and step_key in missing_keys:
            missing_keys.remove(step_key)

    def update_ema_target(self, *, step: int, total_steps: int, zero_sync: bool = False) -> float:
        """Kahan ``(hi, lo)`` compensated cosine EMA update (``SO(2)`` geodesic for ``F2``)."""
        return self.jepa.update_ema_target(step=step, total_steps=total_steps, zero_sync=zero_sync)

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

        # Validate optional P1-11 multimodal SSL channels & purifier PIT weights before bypass.
        mm_era_np_map: dict[str, np.ndarray] = {}
        mm_feat_map: dict[str, Tensor] = {}
        for task_nm, dim_attr, feat_attr, era_attr in _MULTIMODAL_CHANNEL_SPECS:
            exp_d = int(getattr(self.config, dim_attr))
            feat_t = getattr(batch, feat_attr)
            era_raw = getattr(batch, era_attr)
            if feat_t is None and era_raw is None:
                continue
            if exp_d == 0:
                raise ValueError(
                    f"{feat_attr}/{era_attr} supplied on batch while config.{dim_attr} == 0"
                )
            if era_raw is not None:
                mm_era_np_map[task_nm] = validate_era_tags_i8(
                    era_raw, era_attr, allowed_ndims=(2,), expected_shape=(n, exp_d)
                )
            if feat_t is not None:
                assert_strict_ieee_fp32_runtime(
                    feat_t, device=dev, allow_fp64_tensors=False, require_finite=False
                )
                if not isinstance(feat_t, Tensor):
                    raise TypeError(
                        f"{feat_attr} must be torch.Tensor, got {type(feat_t).__name__}"
                    )
                if tuple(feat_t.shape) != (n, exp_d):
                    raise ValueError(f"{feat_attr} shape {tuple(feat_t.shape)} != ({n}, {exp_d})")
                mm_feat_map[task_nm] = feat_t
                if task_nm not in mm_era_np_map:
                    mm_era_np_map[task_nm] = np.ones((n, exp_d), dtype=np.int8)

        pit_w_t: Tensor | None = None
        if batch.purifier_pit_weights is not None:
            pw = batch.purifier_pit_weights
            assert_strict_ieee_fp32_runtime(
                pw, device=dev, allow_fp64_tensors=False, require_finite=True
            )
            if not isinstance(pw, Tensor):
                raise TypeError(
                    f"purifier_pit_weights must be torch.Tensor, got {type(pw).__name__}"
                )
            if tuple(pw.shape) not in ((n,), (n, f_dim)):
                raise ValueError(
                    f"purifier_pit_weights shape {tuple(pw.shape)} must be ({n},) or ({n}, {f_dim})"
                )
            if pw.numel() > 0 and bool((pw < 0.0).any().item()):
                raise ValueError("purifier_pit_weights must be non-negative (>= 0.0)")
            pit_w_t = pw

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
            if not bad_nf and mm_feat_map:
                for task_nm, feat_t in mm_feat_map.items():
                    m_act_chk = torch.from_numpy(mm_era_np_map[task_nm][idx_np] >= 0).to(device=dev)
                    m_raw_chk = feat_t.index_select(0, idx_t)
                    if bool((m_act_chk & (~torch.isfinite(m_raw_chk))).any().item()):
                        bad_nf = True
                        break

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
            if self.config.use_fe2_revin_on_cuda and np_rows >= 2:
                c_era_t = torch.from_numpy(c_era_p_np).to(device=dev, dtype=torch.int8)
                t_era_t = torch.from_numpy(t_era_p_np).to(device=dev, dtype=torch.int8)
                # CE-3: Enforce strictly causal chronological order within each FM-8 partition
                # so shuffled minibatches (e.g. 2021 before 1974) have 0.000e+00 future->past bleed!
                c_ts_p = torch.from_numpy(ctx_ts_np[idx_np]).to(device=dev, dtype=torch.int64)
                t_ts_p = torch.from_numpy(tgt_ts_np[idx_np]).to(device=dev, dtype=torch.int64)
                ord_cp = torch.argsort(c_ts_p, stable=True)
                inv_cp = torch.empty_like(ord_cp)
                inv_cp.scatter_(0, ord_cp, torch.arange(np_rows, dtype=torch.int64, device=dev))
                ord_tp = torch.argsort(t_ts_p, stable=True)
                inv_tp = torch.empty_like(ord_tp)
                inv_tp.scatter_(0, ord_tp, torch.arange(np_rows, dtype=torch.int64, device=dev))
                x_ctx_revin_ord = apply_causal_revin_fe2_fp32(
                    x_ctx_p.index_select(0, ord_cp),
                    era_tag=c_era_t.index_select(0, ord_cp),
                    window=min(self.config.fe2_revin_window, np_rows),
                    time_dim=0,
                    check_finite=True,
                )
                x_tgt_revin_ord = apply_causal_revin_fe2_fp32(
                    x_tgt_p.index_select(0, ord_tp),
                    era_tag=t_era_t.index_select(0, ord_tp),
                    window=min(self.config.fe2_revin_window, np_rows),
                    time_dim=0,
                    check_finite=True,
                )
                if isinstance(x_ctx_revin_ord, Tensor) and isinstance(x_tgt_revin_ord, Tensor):
                    x_ctx_revin = x_ctx_revin_ord.index_select(0, inv_cp)
                    x_tgt_revin = x_tgt_revin_ord.index_select(0, inv_tp)
                    x_ctx_p = torch.where(c_act_p, x_ctx_revin, torch.zeros_like(x_ctx_revin))
                    x_tgt_p = torch.where(t_act_p, x_tgt_revin, torch.zeros_like(x_tgt_revin))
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
            # Optional U-04 innovation residual decoupling & P1-11 purifier_pit_weights weighting.
            n_jepa = int(row_jepa_act.sum().item())
            jepa_eff_cnt = n_jepa
            if self.recipe.preserve_unit_norm_so2:
                if pit_w_t is not None and n_jepa > 0:
                    pw_p = pit_w_t.index_select(0, idx_t).to(dtype=torch.float64)
                    if pw_p.ndim == 2:
                        pw_s = torch.where(c_act_p, pw_p, torch.zeros_like(pw_p))
                        rw_p = pw_s.sum(dim=-1) / c_act_p.to(dtype=torch.float64).sum(dim=-1).clamp(
                            min=1.0
                        )
                    else:
                        rw_p = pw_p
                    rw_p = torch.where(row_jepa_act, rw_p, torch.zeros_like(rw_p))
                    w_sum = rw_p.sum()
                    if float(w_sum.detach().item()) > 0.0:
                        kp_f2 = int(z_pred_p.shape[-1]) // 2
                        el_so2: Tensor = _SO2GeodesicCosLossFn.apply(
                            z_pred_p.reshape(np_rows, kp_f2, 2),
                            z_tgt_p.reshape(np_rows, kp_f2, 2),
                        )
                        l_jepa = _guard_autograd_fp32(
                            (el_so2.mean(dim=-1) * rw_p).sum() / w_sum, allow_fp64_grad=True
                        )
                    else:
                        jepa_eff_cnt = 0
                        l_jepa = _guard_autograd_fp32(
                            (z_pred_p.to(dtype=torch.float64) * 0.0).sum(), allow_fp64_grad=True
                        )
                else:
                    l_jepa = so2_geodesic_angular_loss_fp64(
                        z_pred_p, z_tgt_p, active_mask=row_jepa_act
                    )
            elif pit_w_t is not None and n_jepa > 0:
                pw_p = pit_w_t.index_select(0, idx_t).to(dtype=torch.float64)
                if pw_p.ndim == 2:
                    pw_s = torch.where(c_act_p, pw_p, torch.zeros_like(pw_p))
                    rw_p = pw_s.sum(dim=-1) / c_act_p.to(dtype=torch.float64).sum(dim=-1).clamp(
                        min=1.0
                    )
                else:
                    rw_p = pw_p
                rw_p = torch.where(row_jepa_act, rw_p, torch.zeros_like(rw_p))
                w_sum = rw_p.sum()
                if float(w_sum.detach().item()) > 0.0:
                    diff_j = (
                        z_pred_p.to(dtype=torch.float64) - z_tgt_p.to(dtype=torch.float64)
                    ).abs()
                    d_v = float(self.config.huber_delta)
                    el_j = torch.where(
                        diff_j <= d_v, 0.5 * diff_j * diff_j, d_v * (diff_j - 0.5 * d_v)
                    )
                    l_jepa = (el_j.mean(dim=-1) * rw_p).sum() / w_sum
                else:
                    jepa_eff_cnt = 0
                    l_jepa = (z_pred_p.to(dtype=torch.float64) * 0.0).sum()
            else:
                l_jepa, _ = _masked_huber_fp64(
                    z_pred_p,
                    z_tgt_p,
                    row_jepa_act.unsqueeze(-1).expand_as(z_pred_p),
                    delta=self.config.huber_delta,
                )
            if (
                self.config.predict_innovation_residual
                and self.innovation_head is not None
                and n_jepa > 0
            ):
                jepa_eff_cnt = n_jepa
                z_ctx_ema_p = self.jepa.encode_target_nograd(x_ctx_p).to(dtype=torch.float64)
                z_tgt_ema_64 = z_tgt_p.detach().to(dtype=torch.float64)
                am_j_f = row_jepa_act.to(dtype=torch.float64).unsqueeze(-1)
                # CE-3: Per-window innovation standardization across latent dim=-1 (0.000e+00
                # cross-row / cross-era / future-to-past bleed across shuffled minibatches!).
                if self.config.innovation_ar_rho is not None:
                    rho_h = torch.full(
                        (np_rows, 1),
                        float(self.config.innovation_ar_rho),
                        dtype=torch.float64,
                        device=dev,
                    )
                else:
                    mu_c_e = z_ctx_ema_p.mean(dim=-1, keepdim=True)
                    mu_t_e = z_tgt_ema_64.mean(dim=-1, keepdim=True)
                    dc_e = z_ctx_ema_p - mu_c_e
                    dt_e = z_tgt_ema_64 - mu_t_e
                    cov_ct = (dc_e * dt_e).sum(dim=-1, keepdim=True)
                    var_cc = (dc_e * dc_e).sum(dim=-1, keepdim=True) + float(self.config.vicreg_eps)
                    rho_h = (cov_ct / var_cc).clamp(min=0.0, max=0.99)
                raw_dz = (z_tgt_ema_64 - rho_h * z_ctx_ema_p) * am_j_f
                mu_dz = raw_dz.mean(dim=-1, keepdim=True)
                var_dz = ((raw_dz - mu_dz).pow(2)).mean(dim=-1, keepdim=True)
                dz_tgt_p = (
                    (raw_dz / torch.sqrt(var_dz + float(self.config.vicreg_eps))) * am_j_f
                ).detach()
                dz_pred_p = self.innovation_head(
                    z_bridged_p + self.jepa.horizon_embed.weight[h_slot : h_slot + 1]
                )
                l_inn, _ = _masked_huber_fp64(
                    dz_pred_p,
                    dz_tgt_p,
                    row_jepa_act.unsqueeze(-1).expand_as(dz_pred_p),
                    delta=self.config.huber_delta,
                )
                w_inn = float(self.config.innovation_loss_weight)
                l_jepa = w_inn * l_inn + (1.0 - w_inn) * l_jepa
            part_raw["jepa"] = l_jepa
            part_counts["jepa"] = (jepa_eff_cnt, np_rows)
            part_ranks["jepa"] = eff_rank_p

            # 2) Within-partition FM-8 anti-collapse loss: FIX-11 SO(2) circular dispersion option
            # for F2 (eliminates Euclidean VICReg vs SO(2) JEPA gradient conflict cos=-0.1983!).
            pids_p_t = torch.full((np_rows,), pid, dtype=torch.int64, device=dev)
            if self.recipe.preserve_unit_norm_so2 and self.config.f2_use_so2_circular_vicreg:
                n_ctx_p = int(row_has_ctx.sum().item())
                l_vic_f2 = so2_circular_dispersion_loss_fp64(
                    z_ctx_p,
                    active_mask=row_has_ctx,
                    eps=1e-12,
                    cov_weight=self.recipe.default_vicreg_cov_weight,
                )
                part_raw["vicreg"] = l_vic_f2
                part_counts["vicreg"] = (n_ctx_p if n_ctx_p >= 2 else 0, np_rows)
                part_ranks["vicreg"] = eff_rank_p
            else:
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

            # Optional U-04 fresh per-step GPU SIGReg v2 (256-1024 slices, 0 .cpu().tolist()!).
            if self.config.use_sigreg_v2:
                n_ctx_sr = int(row_has_ctx.sum().item())
                l_sr = sigreg_epps_pulley_loss_v2(
                    z_ctx_p,
                    fm8_partition_ids=pids_p_t,
                    active_mask=row_has_ctx,
                    num_slices=self.config.sigreg_num_slices,
                    step=step_i,
                    seed=self.config.seed,
                    fresh_per_step=self.config.sigreg_fresh_per_step,
                    fm8_lut=self._fm8_lut,
                    knots_t=self._sigreg_knots,
                    knot_weights_t=self._sigreg_kw,
                    cf_target_t=self._sigreg_cf_tgt,
                ).to(dtype=torch.float64)
                part_raw["sigreg_v2"] = l_sr
                part_counts["sigreg_v2"] = (n_ctx_sr if n_ctx_sr >= 2 else 0, np_rows)
                part_ranks["sigreg_v2"] = eff_rank_p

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
            mae_eff_cnt = n_mae
            if n_mae > 0:
                x_rec_p = self.mae_head(x_ctx_p, mae_mask_p, self.jepa)
                if pit_w_t is not None:
                    pw_m = pit_w_t.index_select(0, idx_t).to(dtype=torch.float64)
                    if pw_m.ndim == 1:
                        pw_m = pw_m.unsqueeze(-1).expand_as(mae_mask_p)
                    pw_m = torch.where(mae_mask_p, pw_m, torch.zeros_like(pw_m))
                    mw_sum = pw_m.sum()
                    if float(mw_sum.detach().item()) > 0.0:
                        diff_m = (
                            x_rec_p.to(dtype=torch.float64)
                            - x_ctx_p.detach().to(dtype=torch.float64)
                        ).abs()
                        d_v = float(self.config.huber_delta)
                        el_m = torch.where(
                            diff_m <= d_v, 0.5 * diff_m * diff_m, d_v * (diff_m - 0.5 * d_v)
                        )
                        l_mae = (el_m * pw_m).sum() / mw_sum
                    else:
                        mae_eff_cnt = 0
                        l_mae = (x_rec_p.to(dtype=torch.float64) * 0.0).sum()
                else:
                    l_mae, _ = _masked_huber_fp64(
                        x_rec_p, x_ctx_p.detach(), mae_mask_p, delta=self.config.huber_delta
                    )
            else:
                l_mae = (x_ctx_p.to(dtype=torch.float64) * 0.0).sum()
            part_raw["mae_fin"] = l_mae
            part_counts["mae_fin"] = (mae_eff_cnt, int(c_act_p.sum().item()))
            part_ranks["mae_fin"] = eff_rank_p

            # 4B) Optional P1-11 multimodal SSL losses (EraTag >= 0, STALE_PIT==0 ACTIVE!)
            for task_nm, dim_attr, _feat_attr, _era_attr in _MULTIMODAL_CHANNEL_SPECS:
                out_d = int(getattr(self.config, dim_attr))
                if out_d <= 0:
                    continue
                if task_nm in mm_feat_map:
                    mm_head = self.mm_heads[task_nm]
                    mm_tgt_p = mm_feat_map[task_nm].index_select(0, idx_t)
                    mm_act_p = (
                        torch.from_numpy(mm_era_np_map[task_nm][idx_np] >= 0).to(device=dev)
                        & rm_lat
                    )
                    mm_tgt_safe = torch.where(mm_act_p, mm_tgt_p, torch.zeros_like(mm_tgt_p))
                    mm_pred_p = mm_head(z_bridged_p)
                    l_mm, n_mm = _masked_huber_fp64(
                        mm_pred_p, mm_tgt_safe, mm_act_p, delta=self.config.huber_delta
                    )
                    part_raw[task_nm] = l_mm
                    part_counts[task_nm] = (n_mm, np_rows * out_d)
                else:
                    part_raw[task_nm] = (z_ctx_p.to(dtype=torch.float64) * 0.0).sum()
                    part_counts[task_nm] = (0, np_rows * out_d)
                part_ranks[task_nm] = eff_rank_p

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
                    q_loss_mode: Literal["pinball", "crps_mix_fz0"] = (
                        "crps_mix_fz0"
                        if (self.config.use_k3_crps_on_cuda and dev.type == "cuda")
                        else "pinball"
                    )
                    ql_map, n_q = quantile_crps_pinball_loss_fp64(
                        q_pred_p,
                        batch.f5_quantile_targets.index_select(0, idx_t),
                        fm8_partition_ids=pids_np[idx_np],
                        era_tags=f5_q_era_np[idx_np],
                        row_valid_mask=row_has_ctx,
                        loss_mode=q_loss_mode,
                        fz0_weight=self.config.f5_fz0_weight,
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

    def forward_zero_sync(
        self,
        batch: PretrainWorldModelBatch,
        *,
        step: int | None = None,
        validate_knobs: bool = True,
        fault_flag_i32: Tensor | None = None,
        batch_max_train_ts_t: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Zero-sync vectorized ``FM-8`` forward pass (0 host syncs, ``CUDAGraph``-capturable!).

        Requires pre-validated CUDA (or CPU) tensor fields on ``batch`` (``context_features``,
        ``target_features``, ``fm8_partition_ids`` signed int tensor, ``context_era_tags`` int8
        tensor). Maps all 9 canonical ``FM-8`` partition IDs to static buckets ``0..8`` (+ trash
        bucket ``9``) via ``_fm8_lut`` and deterministic pure-IEEE SGEMM reductions with
        ``0.000e+00`` cross-partition bleed and ZERO ``.item()`` / ``.cpu()`` / ``.tolist()``.
        When ``fault_flag_i32`` (scalar ``int32`` device tensor) is provided, Mode-A seal
        violations (bit 1), ``F5`` ``B1`` maturity violations (bit 2), and negative
        ``purifier_pit_weights`` (bit 3) are recorded on-device with zero host synchronization.
        """
        val_k = _require_strict_bool(validate_knobs, "validate_knobs")
        if not isinstance(batch, PretrainWorldModelBatch):
            raise TypeError(f"batch must be PretrainWorldModelBatch, got {type(batch).__name__}")
        ctx = _require_tensor(batch.context_features, "context_features")
        if ctx.dtype != torch.float32:
            raise TypeError(
                f"STRICT_FP32_POLICY_VIOLATION (#1934): context_features must be torch.float32, "
                f"got {ctx.dtype}"
            )
        if ctx.ndim != 2:
            raise ValueError(f"context_features must be 2-D [N, F], got shape {tuple(ctx.shape)}")
        dev = ctx.device
        n, f_dim = int(ctx.shape[0]), int(ctx.shape[1])
        if f_dim != self.config.input_dim:
            raise ValueError(
                f"context_features dim {f_dim} != config.input_dim ({self.config.input_dim})"
            )
        tgt = _require_fp32_tensor_meta(
            batch.target_features, "target_features", device=dev, expected_shapes=((n, f_dim),)
        )
        fm8_t = _require_tensor(batch.fm8_partition_ids, "fm8_partition_ids")
        if fm8_t.dtype not in _SIGNED_TORCH_INT_DTYPES:
            raise TypeError(
                f"STRICT_FP32_POLICY_VIOLATION (#1934): fm8_partition_ids must be signed integer "
                f"Tensor, got {fm8_t.dtype}"
            )
        if fm8_t.device != dev:
            raise ValueError(f"fm8_partition_ids device ({fm8_t.device}) != batch device ({dev})")
        if fm8_t.ndim != 1 or int(fm8_t.shape[0]) != n:
            raise ValueError(f"fm8_partition_ids shape {tuple(fm8_t.shape)} != ({n},)")
        c_era_t = _require_tensor(batch.context_era_tags, "context_era_tags")
        if c_era_t.dtype not in _SIGNED_TORCH_INT_DTYPES:
            raise TypeError(
                f"STRICT_FP32_POLICY_VIOLATION (#1934): context_era_tags must be signed integer "
                f"Tensor, got {c_era_t.dtype}"
            )
        if c_era_t.device != dev:
            raise ValueError(f"context_era_tags device ({c_era_t.device}) != batch device ({dev})")
        if tuple(c_era_t.shape) != (n, f_dim):
            raise ValueError(f"context_era_tags shape {tuple(c_era_t.shape)} != ({n}, {f_dim})")
        t_era_t = (
            c_era_t
            if batch.target_era_tags is None
            else _require_tensor(batch.target_era_tags, "target_era_tags")
        )
        if t_era_t.dtype not in _SIGNED_TORCH_INT_DTYPES:
            raise TypeError(
                f"STRICT_FP32_POLICY_VIOLATION (#1934): target_era_tags must be signed integer "
                f"Tensor, got {t_era_t.dtype}"
            )
        if t_era_t.device != dev:
            raise ValueError(f"target_era_tags device ({t_era_t.device}) != batch device ({dev})")
        if tuple(t_era_t.shape) != (n, f_dim):
            raise ValueError(f"target_era_tags shape {tuple(t_era_t.shape)} != ({n}, {f_dim})")
        if fault_flag_i32 is not None:
            if not isinstance(fault_flag_i32, Tensor) or fault_flag_i32.dtype != torch.int32:
                raise TypeError("fault_flag_i32 must be a torch.int32 Tensor or None")
            if fault_flag_i32.numel() != 1 or fault_flag_i32.device != dev:
                raise ValueError(f"fault_flag_i32 must be a scalar (numel=1) int32 Tensor on {dev}")
        if val_k:
            with strict_ieee_zero_sync_context():
                assert_strict_ieee_fp32_runtime(
                    ctx,
                    tgt,
                    module=self,
                    device=dev,
                    allow_fp64_tensors=False,
                    require_finite=False,
                )

        # Unconditional host-only (.dtype/.shape/.device) #1934 validation across ALL 10 optional
        # float tensors and optional EraTag tensors (0 CUDA host syncs, Pass-5 P1-1!).
        if batch.observable_targets is not None:
            _require_fp32_tensor_meta(
                batch.observable_targets,
                "observable_targets",
                device=dev,
                expected_shapes=((n, self.config.num_observables),),
            )
        if batch.f5_quantile_targets is not None:
            _require_fp32_tensor_meta(
                batch.f5_quantile_targets,
                "f5_quantile_targets",
                device=dev,
                expected_shapes=((n, self.config.num_horizons),),
            )
        if batch.b1_teacher_oof_pred is not None:
            _require_fp32_tensor_meta(
                batch.b1_teacher_oof_pred,
                "b1_teacher_oof_pred",
                device=dev,
                expected_shapes=((n, self.config.num_horizons),),
            )
        if batch.purifier_pit_weights is not None:
            _require_fp32_tensor_meta(
                batch.purifier_pit_weights,
                "purifier_pit_weights",
                device=dev,
                expected_shapes=((n,), (n, f_dim)),
            )
        for _task_nm, dim_attr, feat_attr, era_attr in _MULTIMODAL_CHANNEL_SPECS:
            exp_d = int(getattr(self.config, dim_attr))
            mm_ft = getattr(batch, feat_attr)
            mm_et = getattr(batch, era_attr)
            if mm_ft is None and mm_et is None:
                continue
            if exp_d <= 0:
                raise ValueError(
                    f"{feat_attr}/{era_attr} supplied on batch while config.{dim_attr} == 0"
                )
            if mm_ft is not None:
                _require_fp32_tensor_meta(
                    mm_ft, feat_attr, device=dev, expected_shapes=((n, exp_d),)
                )
            if mm_et is not None and isinstance(mm_et, Tensor):
                if mm_et.dtype not in _SIGNED_TORCH_INT_DTYPES:
                    raise TypeError(
                        f"STRICT_FP32_POLICY_VIOLATION (#1934): {era_attr} must be signed integer "
                        f"Tensor, got {mm_et.dtype}"
                    )
                if mm_et.device != dev:
                    raise ValueError(f"{era_attr} device ({mm_et.device}) != batch device ({dev})")
                if tuple(mm_et.shape) != (n, exp_d):
                    raise ValueError(f"{era_attr} shape {tuple(mm_et.shape)} != ({n}, {exp_d})")

        if batch.observable_era_tags is not None and isinstance(batch.observable_era_tags, Tensor):
            if batch.observable_era_tags.dtype not in _SIGNED_TORCH_INT_DTYPES:
                raise TypeError(
                    f"STRICT_FP32_POLICY_VIOLATION (#1934): observable_era_tags must be signed "
                    f"integer Tensor, got {batch.observable_era_tags.dtype}"
                )
            if batch.observable_era_tags.device != dev:
                raise ValueError(
                    f"observable_era_tags device ({batch.observable_era_tags.device}) != "
                    f"batch device ({dev})"
                )
            if tuple(batch.observable_era_tags.shape) != (n, self.config.num_observables):
                raise ValueError(
                    f"observable_era_tags shape {tuple(batch.observable_era_tags.shape)} != "
                    f"({n}, {self.config.num_observables})"
                )
        if batch.f5_quantile_era_tags is not None and isinstance(
            batch.f5_quantile_era_tags, Tensor
        ):
            if batch.f5_quantile_era_tags.dtype not in _SIGNED_TORCH_INT_DTYPES:
                raise TypeError(
                    f"STRICT_FP32_POLICY_VIOLATION (#1934): f5_quantile_era_tags must be signed "
                    f"integer Tensor, got {batch.f5_quantile_era_tags.dtype}"
                )
            if batch.f5_quantile_era_tags.device != dev:
                raise ValueError(
                    f"f5_quantile_era_tags device ({batch.f5_quantile_era_tags.device}) != "
                    f"batch device ({dev})"
                )
            if tuple(batch.f5_quantile_era_tags.shape) != (n, self.config.num_horizons):
                raise ValueError(
                    f"f5_quantile_era_tags shape {tuple(batch.f5_quantile_era_tags.shape)} != "
                    f"({n}, {self.config.num_horizons})"
                )
        if batch.b1_teacher_era_tags is not None and isinstance(batch.b1_teacher_era_tags, Tensor):
            if batch.b1_teacher_era_tags.dtype not in _SIGNED_TORCH_INT_DTYPES:
                raise TypeError(
                    f"STRICT_FP32_POLICY_VIOLATION (#1934): b1_teacher_era_tags must be signed "
                    f"integer Tensor, got {batch.b1_teacher_era_tags.dtype}"
                )
            if batch.b1_teacher_era_tags.device != dev:
                raise ValueError(
                    f"b1_teacher_era_tags device ({batch.b1_teacher_era_tags.device}) != "
                    f"batch device ({dev})"
                )
            if tuple(batch.b1_teacher_era_tags.shape) != (n, self.config.num_horizons):
                raise ValueError(
                    f"b1_teacher_era_tags shape {tuple(batch.b1_teacher_era_tags.shape)} != "
                    f"({n}, {self.config.num_horizons})"
                )
        if batch.era_reset_mask is not None:
            if isinstance(batch.era_reset_mask, Tensor):
                if batch.era_reset_mask.dtype != torch.bool:
                    raise TypeError(
                        f"era_reset_mask must be torch.bool, got {batch.era_reset_mask.dtype}"
                    )
                if batch.era_reset_mask.device != dev:
                    raise ValueError(
                        f"era_reset_mask device ({batch.era_reset_mask.device}) != "
                        f"batch device ({dev})"
                    )
                if batch.era_reset_mask.ndim != 1 or int(batch.era_reset_mask.shape[0]) != n:
                    raise ValueError(
                        f"era_reset_mask shape {tuple(batch.era_reset_mask.shape)} != ({n},)"
                    )
            else:
                _validate_bool_mask_1d(batch.era_reset_mask, "era_reset_mask", expected_len=n)

        lat_d = int(self.config.latent_dim)

        h_slot = _require_strict_int(
            batch.horizon_slot,
            "batch.horizon_slot",
            min_value=0,
            max_value=self.config.num_horizons - 1,
        )
        step_i = _require_strict_int(batch.step if step is None else step, "step", min_value=0)
        d_val = float(self.config.huber_delta)

        # Static 10-bucket FM-8 mapping (9 legal + 1 trash) & on-device Chimera / active -1
        # firewall (Pass-5 P1-2, 0 host syncs!).
        fm8_i64 = fm8_t.to(dtype=torch.int64)
        bkt_raw, is_legal = _map_fm8_to_buckets_zero_sync(fm8_i64, self._fm8_lut)
        if batch.row_valid_mask is not None:
            if isinstance(batch.row_valid_mask, Tensor):
                if batch.row_valid_mask.dtype != torch.bool:
                    raise TypeError(
                        f"row_valid_mask must be torch.bool, got {batch.row_valid_mask.dtype}"
                    )
                if batch.row_valid_mask.device != dev:
                    raise ValueError(
                        f"row_valid_mask device ({batch.row_valid_mask.device}) != "
                        f"batch device ({dev})"
                    )
                if batch.row_valid_mask.ndim != 1 or int(batch.row_valid_mask.shape[0]) != n:
                    raise ValueError(
                        f"row_valid_mask shape {tuple(batch.row_valid_mask.shape)} != ({n},)"
                    )
                rvm_active = batch.row_valid_mask
            else:
                rvm_np = _validate_bool_mask_1d(
                    batch.row_valid_mask, "row_valid_mask", expected_len=n
                )
                rvm_active = torch.from_numpy(rvm_np).to(device=dev)
        else:
            rvm_active = torch.ones((n,), dtype=torch.bool, device=dev)

        bad_fm8 = ((fm8_i64 != INACTIVE_FM8_PARTITION_ID) & (~is_legal)) | (
            rvm_active & (~is_legal)
        )
        if fault_flag_i32 is not None:
            with torch.no_grad():
                any_fm8_bad = bad_fm8.any().to(dtype=torch.int32).reshape_as(fault_flag_i32)
                fault_flag_i32.bitwise_or_(any_fm8_bad * _FAULT_BIT_ILLEGAL_FM8)

        # Zero-sync on-device Mode-A seal, INT64_MIN (NaT), pre-1926 UTC bound, temporal
        # causality, active PADDING_TS_NS, and observable/JEPA maturity firewalls (P1-4/P1-C/P1-1).
        # Runs BEFORE enabled=False bypass so Mode-A seal holds unconditionally like forward().
        lo_ts = EARLIEST_PRE_1926_TS_NS if self.config.allow_pre_1926 else EARLIEST_VALID_TS_NS

        def _coerce_ts_field(ts_val: Any, name: str, *, required: bool = False) -> Tensor | None:
            if ts_val is None:
                if required:
                    raise ValueError(f"{name} is required (cannot be None) in forward_zero_sync")
                return None
            if isinstance(ts_val, Tensor):
                if ts_val.dtype not in _SIGNED_TORCH_INT_DTYPES:
                    raise TypeError(f"{name} must be a signed integer Tensor, got {ts_val.dtype}")
                if ts_val.device != dev:
                    raise ValueError(f"{name} device ({ts_val.device}) != batch device ({dev})")
                if ts_val.ndim != 1 or int(ts_val.shape[0]) != n:
                    raise ValueError(f"{name} shape {tuple(ts_val.shape)} != ({n},)")
                return ts_val.to(dtype=torch.int64)
            # Non-Tensor sequence / np.ndarray: validate Mode-A seal fail-closed on host (P1-C).
            arr_ts = validate_mode_a_timestamps_i64(
                ts_val,
                name,
                expected_len=n,
                allow_pre_1926=self.config.allow_pre_1926,
                allow_padding=True,
            )
            return torch.from_numpy(arr_ts).to(device=dev, dtype=torch.int64)

        def _coerce_era_active(era_val: Any, name: str, expected_shape: tuple[int, ...]) -> Tensor:
            """Convert EraTag mask (None, Tensor, ndarray) to bool >= 0 & flag out-of-range."""
            if era_val is None:
                return torch.ones(expected_shape, dtype=torch.bool, device=dev)
            if isinstance(era_val, Tensor):
                if era_val.dtype not in _SIGNED_TORCH_INT_DTYPES:
                    raise TypeError(
                        f"STRICT_FP32_POLICY_VIOLATION (#1934): {name} must be signed integer "
                        f"Tensor, got {era_val.dtype}"
                    )
                if era_val.device != dev:
                    raise ValueError(f"{name} device ({era_val.device}) != batch device ({dev})")
                if tuple(era_val.shape) != expected_shape:
                    raise ValueError(f"{name} shape {tuple(era_val.shape)} != {expected_shape}")
                era_bad = (era_val < ERA_ABSENT) | (era_val > 1)
                if fault_flag_i32 is not None:
                    with torch.no_grad():
                        any_era_bad = era_bad.any().to(dtype=torch.int32).reshape_as(fault_flag_i32)
                        fault_flag_i32.bitwise_or_(any_era_bad * _FAULT_BIT_ILLEGAL_ERATAG)
                return (era_val >= 0) & (~era_bad)
            era_np = validate_era_tags_i8(
                era_val,
                name,
                allowed_ndims=(len(expected_shape),),
                expected_shape=expected_shape,
            )
            return torch.from_numpy(era_np >= 0).to(device=dev)

        ctx_ts_i64 = _coerce_ts_field(batch.context_ts_ns, "context_ts_ns", required=True)
        tgt_ts_i64 = _coerce_ts_field(batch.target_ts_ns, "target_ts_ns", required=True)
        obs_ts_i64 = _coerce_ts_field(batch.target_obs_ts_ns, "target_obs_ts_ns")
        b1_mat_i64 = _coerce_ts_field(batch.b1_teacher_matured_ts_ns, "b1_teacher_matured_ts_ns")

        # Validate EraTag ranges on-device unconditionally (including context/target/optional
        # tags even when enabled=False or companion target is None, Pass-5 P1-2, 0 syncs!).
        c_era_ok = _coerce_era_active(c_era_t, "context_era_tags", (n, f_dim))
        t_era_ok = (
            c_era_ok
            if batch.target_era_tags is None
            else _coerce_era_active(t_era_t, "target_era_tags", (n, f_dim))
        )
        obs_era_ok: Tensor | None = None
        if batch.observable_era_tags is not None or batch.observable_targets is not None:
            obs_era_ok = _coerce_era_active(
                batch.observable_era_tags, "observable_era_tags", (n, self.config.num_observables)
            )
        f5_q_era_ok: Tensor | None = None
        if batch.f5_quantile_era_tags is not None or batch.f5_quantile_targets is not None:
            f5_q_era_ok = _coerce_era_active(
                batch.f5_quantile_era_tags, "f5_quantile_era_tags", (n, self.config.num_horizons)
            )
        b1_era_ok: Tensor | None = None
        if (
            batch.b1_teacher_era_tags is not None
            or batch.b1_teacher_oof_pred is not None
            or b1_mat_i64 is not None
        ):
            b1_era_ok = _coerce_era_active(
                batch.b1_teacher_era_tags, "b1_teacher_era_tags", (n, self.config.num_horizons)
            )
        mm_era_ok_map: dict[str, Tensor] = {}
        for task_nm, dim_attr, feat_attr, era_attr in _MULTIMODAL_CHANNEL_SPECS:
            exp_d = int(getattr(self.config, dim_attr))
            if exp_d <= 0:
                continue
            mm_ft = getattr(batch, feat_attr)
            mm_et = getattr(batch, era_attr)
            if mm_ft is not None or mm_et is not None:
                mm_era_ok_map[task_nm] = _coerce_era_active(mm_et, era_attr, (n, exp_d))

        b_max_t: Tensor | None = None
        if batch_max_train_ts_t is not None:
            if (
                not isinstance(batch_max_train_ts_t, Tensor)
                or batch_max_train_ts_t.dtype != torch.int64
                or batch_max_train_ts_t.numel() != 1
            ):
                raise TypeError("batch_max_train_ts_t must be a scalar torch.int64 Tensor or None")
            b_max_t = batch_max_train_ts_t.to(device=dev).reshape(())
            if fault_flag_i32 is not None:
                with torch.no_grad():
                    b_max_seal_bad = (
                        (b_max_t != PADDING_TS_NS) & (b_max_t >= SEAL_CUTOFF_TS_NS)
                    ).to(dtype=torch.int32)
                    b_max_range_bad = (
                        (b_max_t == INT64_MIN) | (b_max_t == PADDING_TS_NS) | (b_max_t < lo_ts)
                    ).to(dtype=torch.int32)
                    fault_flag_i32.bitwise_or_(
                        b_max_seal_bad.reshape_as(fault_flag_i32) * _FAULT_BIT_SEAL_VIOLATION
                    )
                    fault_flag_i32.bitwise_or_(
                        b_max_range_bad.reshape_as(fault_flag_i32) * _FAULT_BIT_TEMPORAL_CAUSALITY
                    )
        elif batch.batch_max_train_ts_ns is not None:
            b_max_arr = validate_mode_a_timestamps_i64(
                [batch.batch_max_train_ts_ns],
                "batch_max_train_ts_ns",
                allow_pre_1926=self.config.allow_pre_1926,
            )
            b_max_t = torch.full((), int(b_max_arr[0]), dtype=torch.int64, device=dev)

        if batch.observable_targets is not None:
            if obs_ts_i64 is None:
                raise ValueError(
                    "OBSERVABLE_CAUSALITY_VIOLATION: target_obs_ts_ns is required when "
                    "observable_targets is provided"
                )
            if b_max_t is None:
                raise ValueError(
                    "OBSERVABLE_MATURITY_VIOLATION: batch_max_train_ts_ns is required when "
                    "observable_targets is provided"
                )
        if batch.b1_teacher_oof_pred is not None and b1_mat_i64 is None:
            raise ValueError(
                "B1_MATURITY_FIREWALL_VIOLATION: b1_teacher_matured_ts_ns is required when "
                "b1_teacher_oof_pred is provided"
            )

        if n == 0:
            self._last_zero_sync_raw_total_t = torch.zeros((), dtype=torch.float64, device=dev)
            z0 = torch.zeros((0, lat_d), dtype=torch.float32, device=dev)
            return torch.zeros((), dtype=torch.float32, device=dev), z0, z0, z0

        # Evaluate Mode-A seal, INT64_MIN, pre-1926, temporal causality, active PADDING_TS_NS,
        # maturity, and B1 maturity against rvm_active BEFORE intersecting with is_legal so
        # Chimera FM-8 rows cannot mask concurrent timestamp violations (Pass-5 P1-2 / P2-2)!
        bad_seal_any = torch.zeros((n,), dtype=torch.bool, device=dev)
        bad_temp = torch.zeros((n,), dtype=torch.bool, device=dev)
        for ts_i64 in (ctx_ts_i64, tgt_ts_i64, obs_ts_i64, b1_mat_i64):
            if ts_i64 is not None:
                bad_seal = (ts_i64 != PADDING_TS_NS) & (ts_i64 >= SEAL_CUTOFF_TS_NS)
                bad_seal_any = bad_seal_any | bad_seal
                if fault_flag_i32 is not None:
                    with torch.no_grad():
                        any_seal_bad = (
                            bad_seal.any().to(dtype=torch.int32).reshape_as(fault_flag_i32)
                        )
                        fault_flag_i32.bitwise_or_(any_seal_bad * _FAULT_BIT_SEAL_VIOLATION)
                # INT64_MIN (NaT) is ALWAYS forbidden; non-padding timestamps must be >= lo_ts.
                bad_nat_or_pre = (ts_i64 == INT64_MIN) | (
                    (ts_i64 != PADDING_TS_NS) & (ts_i64 < lo_ts)
                )
                bad_temp = bad_temp | bad_nat_or_pre

        row_active_ts = rvm_active & (~bad_seal_any)
        # Temporal causality & active PADDING_TS_NS firewall (matches forward() L4322-4412, P1-1).
        if ctx_ts_i64 is not None:
            bad_temp = bad_temp | (row_active_ts & (ctx_ts_i64 == PADDING_TS_NS))
        if tgt_ts_i64 is not None:
            bad_temp = bad_temp | (row_active_ts & (tgt_ts_i64 == PADDING_TS_NS))
        if ctx_ts_i64 is not None and tgt_ts_i64 is not None:
            bad_temp = bad_temp | (
                row_active_ts
                & (ctx_ts_i64 != PADDING_TS_NS)
                & (tgt_ts_i64 != PADDING_TS_NS)
                & (tgt_ts_i64 <= ctx_ts_i64)
            )
        if obs_ts_i64 is not None:
            bad_temp = bad_temp | (row_active_ts & (obs_ts_i64 == PADDING_TS_NS))
            if ctx_ts_i64 is not None:
                bad_temp = bad_temp | (
                    row_active_ts
                    & (ctx_ts_i64 != PADDING_TS_NS)
                    & (obs_ts_i64 != PADDING_TS_NS)
                    & (obs_ts_i64 <= ctx_ts_i64)
                )
        if fault_flag_i32 is not None:
            with torch.no_grad():
                any_temp_bad = bad_temp.any().to(dtype=torch.int32).reshape_as(fault_flag_i32)
                fault_flag_i32.bitwise_or_(any_temp_bad * _FAULT_BIT_TEMPORAL_CAUSALITY)

        # Observable & JEPA maturity firewall against batch_max_train_ts_ns (P1-C).
        bad_mat = torch.zeros((n,), dtype=torch.bool, device=dev)
        if b_max_t is not None:
            row_mat_chk = row_active_ts & (~bad_temp)
            if ctx_ts_i64 is not None:
                bad_mat = bad_mat | (
                    row_mat_chk & (ctx_ts_i64 != PADDING_TS_NS) & (ctx_ts_i64 > b_max_t)
                )
            if tgt_ts_i64 is not None:
                bad_mat = bad_mat | (
                    row_mat_chk & (tgt_ts_i64 != PADDING_TS_NS) & (tgt_ts_i64 > b_max_t)
                )
            if obs_ts_i64 is not None:
                bad_mat = bad_mat | (
                    row_mat_chk & (obs_ts_i64 != PADDING_TS_NS) & (obs_ts_i64 > b_max_t)
                )
            if fault_flag_i32 is not None:
                with torch.no_grad():
                    any_mat_bad = bad_mat.any().to(dtype=torch.int32).reshape_as(fault_flag_i32)
                    fault_flag_i32.bitwise_or_(any_mat_bad * _FAULT_BIT_OBS_MATURITY)

        # Global B1 maturity firewall evaluated against rvm_active (not row_has_ctx!) whenever
        # b1_teacher_matured_ts_ns is supplied, matching forward() L4490-4511 (Pass-5 P2-2).
        b1_mat_bad_all = torch.zeros((n,), dtype=torch.bool, device=dev)
        if b1_mat_i64 is not None and ctx_ts_i64 is not None and b1_era_ok is not None:
            b1_row_act_all = rvm_active & b1_era_ok.any(dim=-1)
            b1_mat_bad_all = b1_row_act_all & (
                (b1_mat_i64 == PADDING_TS_NS)
                | (b1_mat_i64 == INT64_MIN)
                | (b1_mat_i64 < lo_ts)
                | (b1_mat_i64 >= ctx_ts_i64)
            )
            if fault_flag_i32 is not None:
                with torch.no_grad():
                    fault_flag_i32.bitwise_or_(
                        b1_mat_bad_all.any().to(dtype=torch.int32).reshape_as(fault_flag_i32)
                        * _FAULT_BIT_B1_MATURITY
                    )

        # Global purifier_pit_weights non-finite & negative firewall evaluated BEFORE enabled=False
        # bypass, matching forward() L4638-4655 (Pass-5 P2-2, 0 host syncs!).
        pw_raw: Tensor | None = batch.purifier_pit_weights
        pw_fin: Tensor | None = None
        if pw_raw is not None:
            pw_fin = torch.isfinite(pw_raw)
            if fault_flag_i32 is not None:
                with torch.no_grad():
                    pw_nonfin_all = (~pw_fin).any()
                    pw_neg_all = (pw_fin & (pw_raw < 0.0)).any()
                    fault_flag_i32.bitwise_or_(
                        pw_nonfin_all.to(dtype=torch.int32).reshape_as(fault_flag_i32)
                        * _FAULT_BIT_NONFINITE
                    )
                    fault_flag_i32.bitwise_or_(
                        pw_neg_all.to(dtype=torch.int32).reshape_as(fault_flag_i32)
                        * _FAULT_BIT_NEG_PIT_WEIGHT
                    )

        if not self.config.enabled:
            self._last_zero_sync_raw_total_t = torch.zeros((), dtype=torch.float64, device=dev)
            z0 = torch.zeros((n, lat_d), dtype=torch.float32, device=dev)
            return torch.zeros((), dtype=torch.float32, device=dev), z0, z0, z0

        row_valid = rvm_active & is_legal & (~bad_seal_any) & (~bad_temp) & (~bad_mat)
        c_act = c_era_ok & row_valid.unsqueeze(-1)
        t_act = t_era_ok & row_valid.unsqueeze(-1)

        zeros_in = torch.zeros_like(ctx)
        x_ctx = torch.where(c_act, ctx, zeros_in)
        x_tgt = torch.where(t_act, tgt, zeros_in)

        # Optional zero-sync FE-2 scale-only causal RevIN grouped strictly by FM-8 partition (P2-4).
        # Route row_valid=False rows to _FM8_TRASH_BUCKET BEFORE sorting so invalid rows never
        # occupy causal window slots inside legal FM-8 buckets (P2-1), then pad (win_eff - 1)
        # ERA_ABSENT (-1) gap rows between buckets (0 bleed, 0 host syncs, exact forward() parity!).
        if self.config.use_fe2_revin_on_cuda and n >= 2:
            from mars_titan.v15.kernels.triton_v15_fe_and_targets import (
                scale_only_causal_revin_fp32,
            )

            f_in = int(x_ctx.shape[1])
            bkt_fe2 = torch.where(row_valid, bkt_raw, torch.full_like(bkt_raw, _FM8_TRASH_BUCKET))
            seq_n = torch.arange(n, dtype=torch.int64, device=dev)

            def _sort_bucket_chrono(bkt_1d: Tensor, ts_1d: Tensor | None) -> tuple[Tensor, Tensor]:
                if ts_1d is not None:
                    ord_ts = torch.argsort(ts_1d, stable=True)
                    ord_b = torch.argsort(bkt_1d.index_select(0, ord_ts), stable=True)
                    ord_f = ord_ts.index_select(0, ord_b)
                else:
                    ord_f = torch.argsort(bkt_1d, stable=True)
                inv_f = torch.empty_like(ord_f)
                inv_f.scatter_(0, ord_f, seq_n)
                return ord_f, inv_f

            ord_c, inv_c = _sort_bucket_chrono(bkt_fe2, ctx_ts_i64)
            ord_t, inv_t = _sort_bucket_chrono(bkt_fe2, tgt_ts_i64)
            win_eff = min(int(self.config.fe2_revin_window), n)
            gap = win_eff - 1
            pad_len = n + _FM8_TOTAL_BUCKETS * gap
            slot_idx_c = seq_n + bkt_fe2.index_select(0, ord_c) * gap
            slot_idx_t = seq_n + bkt_fe2.index_select(0, ord_t) * gap
            absent_mat = torch.full((n, f_in), ERA_ABSENT, dtype=torch.int8, device=dev)
            c_era_i8 = torch.where(c_act, c_era_t.to(device=dev, dtype=torch.int8), absent_mat)
            t_era_i8 = torch.where(t_act, t_era_t.to(device=dev, dtype=torch.int8), absent_mat)
            c_buf_x = torch.zeros((pad_len, f_in), dtype=torch.float32, device=dev).index_copy(
                0, slot_idx_c, x_ctx.index_select(0, ord_c)
            )
            t_buf_x = torch.zeros((pad_len, f_in), dtype=torch.float32, device=dev).index_copy(
                0, slot_idx_t, x_tgt.index_select(0, ord_t)
            )
            c_buf_e = torch.full((pad_len, f_in), ERA_ABSENT, dtype=torch.int8, device=dev)
            t_buf_e = torch.full((pad_len, f_in), ERA_ABSENT, dtype=torch.int8, device=dev)
            c_buf_e.index_copy_(0, slot_idx_c, c_era_i8.index_select(0, ord_c))
            t_buf_e.index_copy_(0, slot_idx_t, t_era_i8.index_select(0, ord_t))
            c_rev_buf = scale_only_causal_revin_fp32(
                c_buf_x,
                window=win_eff,
                time_dim=0,
                era_tag=c_buf_e,
                check_finite=False,
            )
            t_rev_buf = scale_only_causal_revin_fp32(
                t_buf_x,
                window=win_eff,
                time_dim=0,
                era_tag=t_buf_e,
                check_finite=False,
            )
            if isinstance(c_rev_buf, Tensor) and isinstance(t_rev_buf, Tensor):
                raw_cnt = torch.zeros((_FM8_TOTAL_BUCKETS,), dtype=torch.int64, device=dev)
                raw_cnt.scatter_add_(0, bkt_fe2, row_valid.to(dtype=torch.int64))
                apply_rev = (raw_cnt.index_select(0, bkt_fe2) >= 2).unsqueeze(-1)
                c_rev = c_rev_buf.index_select(0, slot_idx_c).index_select(0, inv_c)
                t_rev = t_rev_buf.index_select(0, slot_idx_t).index_select(0, inv_t)
                x_ctx = torch.where(c_act & apply_rev, c_rev, x_ctx)
                x_tgt = torch.where(t_act & apply_rev, t_rev, x_tgt)

        row_has_ctx = c_act.any(dim=-1) & row_valid
        row_has_tgt = t_act.any(dim=-1) & row_valid
        row_jepa = row_has_ctx & row_has_tgt

        trash_t = torch.full_like(bkt_raw, _FM8_TRASH_BUCKET)
        bkt_ctx = torch.where(row_has_ctx, bkt_raw, trash_t)
        bkt_jepa = torch.where(row_jepa, bkt_raw, trash_t)

        cnt_ctx = torch.zeros((_FM8_TOTAL_BUCKETS,), dtype=torch.float32, device=dev)
        cnt_ctx.scatter_add_(0, bkt_ctx, row_has_ctx.to(dtype=torch.float32))
        leg_cnt_ctx = cnt_ctx[:_FM8_NUM_LEGAL_BUCKETS]
        leg_has_ctx = (leg_cnt_ctx >= 1.0).to(dtype=torch.float32)
        leg_has_two = (leg_cnt_ctx >= 2.0).to(dtype=torch.float32)

        cnt_jepa = torch.zeros((_FM8_TOTAL_BUCKETS,), dtype=torch.float32, device=dev)
        cnt_jepa.scatter_add_(0, bkt_jepa, row_jepa.to(dtype=torch.float32))
        leg_cnt_jepa = cnt_jepa[:_FM8_NUM_LEGAL_BUCKETS]
        leg_has_jepa = (leg_cnt_jepa >= 1.0).to(dtype=torch.float32)

        # Single batched pure-IEEE FP32 forward across all rows (no per-partition kernel loops!).
        with strict_ieee_zero_sync_context():
            z_ctx = self.jepa.context_encoder(x_ctx)
            if self.recipe.preserve_unit_norm_so2:
                z_ctx = project_so2_unit_pairs_fp64(z_ctx).to(dtype=torch.float32)
            aux_h = F.silu(self.aux_residual_in(z_ctx))
            if (
                self.config.family_id == "F1"
                and self.f1_k_proj is not None
                and self.f1_v_proj is not None
            ):
                aux_h = aux_h + torch.sigmoid(self.f1_k_proj(z_ctx)) * self.f1_v_proj(z_ctx)
            elif self.config.family_id == "F4" and self.f4_contractive_core is not None:
                aux_h = aux_h + F.silu(self.f4_contractive_core(z_ctx))
            aux_r = self.aux_residual_out(aux_h)
            z_bridged = z_ctx + aux_r
            if self.recipe.preserve_unit_norm_so2:
                z_bridged = project_so2_unit_pairs_fp64(z_bridged).to(dtype=torch.float32)

            h_vec = self.jepa.horizon_embed.weight[h_slot : h_slot + 1]
            z_pred = self.jepa.predictor(z_bridged + h_vec)
            if self.recipe.preserve_unit_norm_so2:
                z_pred = project_so2_unit_pairs_fp64(z_pred).to(dtype=torch.float32)
            with torch.no_grad():
                z_tgt = self.jepa.target_encoder(x_tgt)
                if self.recipe.preserve_unit_norm_so2:
                    z_tgt = project_so2_unit_pairs_fp64(z_tgt).to(dtype=torch.float32)
            obs_pred = self.obs_head.net(z_bridged)

        def _huber_row_f32(pred_t: Tensor, tgt_t: Tensor) -> Tensor:
            return F.huber_loss(pred_t, tgt_t, reduction="none", delta=d_val)

        # Per-bucket balancer weight helper: matches sum_{pid} (w_i * L_{i,pid} + 0.5 * s_i)
        s_vec = self.balancer.log_vars.clamp(self.balancer.s_min, self.balancer.s_max)
        use_unc = bool(self.config.use_uncertainty_balancer)
        raw_total_acc: list[Tensor] = []

        def _combine_bucket_task(task_nm: str, loss_bkt: Tensor, act_bkt: Tensor) -> Tensor:
            with torch.no_grad():
                raw_total_acc.append(
                    (
                        loss_bkt.detach().to(dtype=torch.float64)
                        * act_bkt.detach().to(dtype=torch.float64)
                    ).sum()
                )
            idx_t = self.balancer._name_to_idx[task_nm]
            if use_unc:
                si = s_vec[idx_t]
                wi = 0.5 * torch.exp(-si)
                return ((wi * loss_bkt + 0.5 * si) * act_bkt).sum()
            fw = float(self._fixed_weights.get(task_nm, 1.0))
            return (fw * loss_bkt * act_bkt).sum()

        # 1) JEPA loss per FM-8 bucket
        if self.recipe.preserve_unit_norm_so2:
            kp = lat_d // 2
            pv = z_pred.view(n, kp, 2)
            tv = z_tgt.view(n, kp, 2)
            pn = torch.linalg.vector_norm(pv, dim=-1, keepdim=True).clamp(min=1e-12)
            tn = torch.linalg.vector_norm(tv, dim=-1, keepdim=True).clamp(min=1e-12)
            row_jepa_loss = (1.0 - ((pv / pn) * (tv / tn)).sum(dim=-1)).mean(dim=-1)
        else:
            row_jepa_loss = _huber_row_f32(z_pred, z_tgt).mean(dim=-1)

        _bkt_ids_9 = torch.arange(_FM8_NUM_LEGAL_BUCKETS, device=dev, dtype=bkt_jepa.dtype)
        bj_oh_t = (
            (bkt_jepa.unsqueeze(0) == _bkt_ids_9.unsqueeze(1)).to(dtype=torch.float32).contiguous()
        )
        # Sanitize purifier_pit_weights with double-where (P1-7 / P2-4 / Pass-5 P2-2); global
        # non-finite & negative fault bits were already latched before enabled=False bypass.
        if pw_raw is not None and pw_fin is not None:
            if pw_raw.ndim == 2:
                pw_active_mask = c_act
                pw_clean_2d = torch.where(
                    pw_active_mask & pw_fin, pw_raw.clamp(min=0.0), torch.zeros_like(pw_raw)
                )
                rw_safe = pw_clean_2d.sum(dim=-1) / c_act.to(dtype=torch.float32).sum(dim=-1).clamp(
                    min=1.0
                )
            else:
                rw_safe = torch.where(
                    row_has_ctx & pw_fin, pw_raw.clamp(min=0.0), torch.zeros_like(pw_raw)
                )
                pw_clean_2d = rw_safe.unsqueeze(-1).expand_as(c_act)
            rw_act = torch.where(row_jepa, rw_safe, torch.zeros_like(rw_safe))
            j_num_leg = bj_oh_t @ torch.where(
                row_jepa, row_jepa_loss * rw_act, torch.zeros_like(row_jepa_loss)
            )
            j_den_leg = bj_oh_t @ rw_act
            l_jepa_bkt = j_num_leg / j_den_leg.clamp(min=1e-12)
            jepa_act_bkt = (j_den_leg > 0.0).to(dtype=torch.float32)
        else:
            pw_clean_2d = None
            j_num_leg = bj_oh_t @ torch.where(
                row_jepa, row_jepa_loss, torch.zeros_like(row_jepa_loss)
            )
            l_jepa_bkt = j_num_leg / leg_cnt_jepa.clamp(min=1.0)
            jepa_act_bkt = leg_has_jepa

        if self.config.predict_innovation_residual and self.innovation_head is not None:
            with torch.no_grad(), strict_ieee_zero_sync_context():
                z_ctx_ema = self.jepa.target_encoder(x_ctx)
                if self.recipe.preserve_unit_norm_so2:
                    z_ctx_ema = project_so2_unit_pairs_fp64(z_ctx_ema, zero_sync=True).to(
                        dtype=torch.float32
                    )
                # CE-3: Per-window innovation standardization across latent dim=-1 (0.000e+00
                # cross-row / cross-era bleed, exact forward() parity, 0 host syncs!).
                zc64 = z_ctx_ema.to(dtype=torch.float64)
                zt64 = z_tgt.to(dtype=torch.float64)
                jf64 = row_jepa.to(dtype=torch.float64).unsqueeze(-1)
                if self.config.innovation_ar_rho is not None:
                    rho_r = torch.full(
                        (n, 1),
                        float(self.config.innovation_ar_rho),
                        dtype=torch.float64,
                        device=dev,
                    )
                else:
                    mc_r = zc64.mean(dim=-1, keepdim=True)
                    mt_r = zt64.mean(dim=-1, keepdim=True)
                    dc_r = zc64 - mc_r
                    dt_r = zt64 - mt_r
                    cov_r = (dc_r * dt_r).sum(dim=-1, keepdim=True)
                    var_r = (dc_r * dc_r).sum(dim=-1, keepdim=True) + float(self.config.vicreg_eps)
                    rho_r = (cov_r / var_r).clamp(0.0, 0.99)
                raw_dz64 = (zt64 - rho_r * zc64) * jf64
                mu_dz64 = raw_dz64.mean(dim=-1, keepdim=True)
                var_dz64 = ((raw_dz64 - mu_dz64).pow(2)).mean(dim=-1, keepdim=True)
                dz_tgt = (
                    (raw_dz64 / torch.sqrt(var_dz64 + float(self.config.vicreg_eps))) * jf64
                ).to(dtype=torch.float32)
            dz_pred = self.innovation_head(z_bridged + h_vec)
            inn_row = _huber_row_f32(dz_pred, dz_tgt).mean(dim=-1)
            inn_num = bj_oh_t @ (inn_row * row_jepa.to(dtype=torch.float32))
            l_inn_bkt = inn_num / leg_cnt_jepa.clamp(min=1.0)
            w_inn = float(self.config.innovation_loss_weight)
            l_jepa_bkt = w_inn * l_inn_bkt + (1.0 - w_inn) * l_jepa_bkt
            jepa_act_bkt = torch.maximum(jepa_act_bkt, leg_has_jepa)

        total = _combine_bucket_task("jepa", l_jepa_bkt, jepa_act_bkt)

        # 2) Vectorized FM-8 VICReg (or FIX-11 SO(2) circular dispersion for F2), 0.000e+00 bleed!
        # Deterministic [9, N] @ [N, D] pure-IEEE SGEMM avoids atomicAdd contention on scatter_add_.
        ctx_f = row_has_ctx.to(dtype=torch.float32).unsqueeze(-1)
        bkt_oh_t = (
            (bkt_ctx.unsqueeze(0) == _bkt_ids_9.unsqueeze(1)).to(dtype=torch.float32).contiguous()
        )
        z_ctx_m = z_ctx * ctx_f
        leg_sum_z = bkt_oh_t @ z_ctx_m
        leg_mean_z = leg_sum_z / leg_cnt_ctx.clamp(min=1.0).unsqueeze(-1)
        if self.recipe.preserve_unit_norm_so2 and self.config.f2_use_so2_circular_vicreg:
            mean_pairs = leg_mean_z.view(_FM8_NUM_LEGAL_BUCKETS, lat_d // 2, 2)
            r_sq_b = mean_pairs.pow(2).sum(dim=-1)
            disp_b = (torch.sqrt(r_sq_b + 1e-12) - 1e-6).clamp(min=0.0).mean(dim=-1)
            cov_w_f2 = float(self.recipe.default_vicreg_cov_weight)
            if cov_w_f2 > 0.0 and (lat_d // 2) >= 2:
                zc = (z_ctx - (bkt_oh_t.transpose(0, 1) @ leg_mean_z)) * ctx_f
                if n <= 2048:
                    gram_n = zc @ zc.transpose(0, 1)
                    same_p = (
                        (bkt_ctx[:, None] == bkt_ctx[None, :])
                        & row_has_ctx[:, None]
                        & row_has_ctx[None, :]
                    ).to(dtype=torch.float32)
                    frob_sq = bkt_oh_t @ (gram_n.pow(2) * same_p).sum(dim=-1)
                else:
                    frob_sq = torch.stack(
                        [
                            (
                                (zc * bkt_oh_t[bi].unsqueeze(-1)).transpose(0, 1)
                                @ (zc * bkt_oh_t[bi].unsqueeze(-1))
                            )
                            .pow(2)
                            .sum()
                            for bi in range(_FM8_NUM_LEGAL_BUCKETS)
                        ]
                    )
                zc_p = zc.view(n, lat_d // 2, 2)
                s_diag = bkt_oh_t @ (zc * zc)
                s_cross = bkt_oh_t @ (zc_p[..., 0] * zc_p[..., 1])
                blk2_sq = s_diag.pow(2).sum(dim=-1) + 2.0 * s_cross.pow(2).sum(dim=-1)
                off_pair_sq = (frob_sq - blk2_sq).clamp(min=0.0)
                denom_c2 = (leg_cnt_ctx - 1.0).clamp(min=1.0).pow(2) * float(lat_d)
                disp_b = disp_b + cov_w_f2 * (off_pair_sq / denom_c2)
            l_vic_bkt = disp_b
        else:
            zc = (z_ctx - (bkt_oh_t.transpose(0, 1) @ leg_mean_z)) * ctx_f
            leg_var_num = bkt_oh_t @ (zc * zc)
            denom_v = (leg_cnt_ctx - 1.0).clamp(min=1.0).unsqueeze(-1)
            std_b = torch.sqrt(leg_var_num / denom_v + float(self.config.vicreg_eps))
            gamma_eff = (
                min(self.config.vicreg_gamma, _INV_SQRT2)
                if self.recipe.preserve_unit_norm_so2
                else self.config.vicreg_gamma
            )
            var_loss_b = F.relu(float(gamma_eff) - std_b).mean(dim=-1)
            # Dual Gram identity: ||Z_b^T Z_b||_F^2 == ||Z_b Z_b^T||_F^2 (1 single IEEE SGEMM!)
            if n <= 2048:
                gram_n = zc @ zc.transpose(0, 1)
                same_p = (
                    (bkt_ctx[:, None] == bkt_ctx[None, :])
                    & row_has_ctx[:, None]
                    & row_has_ctx[None, :]
                ).to(dtype=torch.float32)
                row_gsq = (gram_n.pow(2) * same_p).sum(dim=-1)
                frob_sq = bkt_oh_t @ row_gsq
                diag_sq = leg_var_num.pow(2).sum(dim=-1)
                off_sq = (frob_sq - diag_sq).clamp(min=0.0)
            else:
                off_list: list[Tensor] = []
                for bi in range(_FM8_NUM_LEGAL_BUCKETS):
                    bm = (bkt_ctx == bi).to(dtype=torch.float32).unsqueeze(-1)
                    zb = zc * bm
                    cb = zb.transpose(0, 1) @ zb
                    off_list.append((cb.pow(2).sum() - leg_var_num[bi].pow(2).sum()).clamp(min=0.0))
                off_sq = torch.stack(off_list)
            cov_loss_b = off_sq / ((leg_cnt_ctx - 1.0).clamp(min=1.0).pow(2) * float(lat_d))
            l_vic_bkt = (
                float(self.recipe.default_vicreg_var_weight) * var_loss_b
                + float(self.recipe.default_vicreg_cov_weight) * cov_loss_b
            )
        total = total + _combine_bucket_task("vicreg", l_vic_bkt, leg_has_two)

        # Optional U-04 fresh per-step GPU SIGReg v2 (0 host syncs, 0 .cpu().tolist()!).
        if self.config.use_sigreg_v2:
            with strict_ieee_zero_sync_context():
                l_sr_all = sigreg_epps_pulley_loss_v2(
                    z_ctx,
                    fm8_partition_ids=fm8_t,
                    active_mask=row_has_ctx,
                    num_slices=self.config.sigreg_num_slices,
                    step=step_i,
                    seed=self.config.seed,
                    fresh_per_step=self.config.sigreg_fresh_per_step,
                    zero_sync=True,
                    fm8_lut=self._fm8_lut,
                    knots_t=self._sigreg_knots,
                    knot_weights_t=self._sigreg_kw,
                    cf_target_t=self._sigreg_cf_tgt,
                    step_counter_i64=self._sigreg_step_i64,
                )
            any_two = (leg_has_two.sum() > 0.0).to(dtype=torch.float32)
            with torch.no_grad():
                raw_total_acc.append(
                    (
                        l_sr_all.detach().to(dtype=torch.float64)
                        * any_two.detach().to(dtype=torch.float64)
                    ).reshape(())
                )
            idx_sr = self.balancer._name_to_idx["sigreg_v2"]
            if use_unc:
                si_sr = s_vec[idx_sr]
                total = (
                    total
                    + (0.5 * torch.exp(-si_sr) * l_sr_all + 0.5 * si_sr * leg_has_two.sum())
                    * any_two
                )
            else:
                total = total + float(self.config.sigreg_weight) * l_sr_all

        # 3) High-SNR observable physics loss per FM-8 bucket
        if batch.observable_targets is not None and obs_era_ok is not None:
            o_tgt = batch.observable_targets
            o_act = obs_era_ok & row_has_ctx.unsqueeze(-1)
            o_safe = torch.where(o_act, o_tgt, torch.zeros_like(o_tgt))
            of = o_act.to(dtype=torch.float32)
            o_num = torch.zeros((_FM8_TOTAL_BUCKETS,), dtype=torch.float32, device=dev)
            o_den = torch.zeros((_FM8_TOTAL_BUCKETS,), dtype=torch.float32, device=dev)
            o_num.scatter_add_(0, bkt_ctx, (_huber_row_f32(obs_pred, o_safe) * of).sum(dim=-1))
            o_den.scatter_add_(0, bkt_ctx, of.sum(dim=-1))
            lo_b = o_num[:_FM8_NUM_LEGAL_BUCKETS] / o_den[:_FM8_NUM_LEGAL_BUCKETS].clamp(min=1.0)
            ao_b = (o_den[:_FM8_NUM_LEGAL_BUCKETS] > 0.0).to(dtype=torch.float32)
            total = total + _combine_bucket_task("obs_physics", lo_b, ao_b)

        # 4) MAE-Fin zero-sync GPU causal block mask & reconstruction (ERA_ABSENT never masked!)
        if self.config.mae_mask_ratio > 0.0:
            blk = int(self.config.mae_block_size)
            n_blk = (f_dim + blk - 1) // blk
            u_blk = torch.rand((n, n_blk), device=dev, dtype=torch.float32)
            blk_m = (u_blk < float(self.config.mae_mask_ratio)).repeat_interleave(blk, dim=1)[
                :, :f_dim
            ]
            mae_m = blk_m & c_act
            tok = self.mae_head.mask_token.expand_as(x_ctx)
            x_masked = torch.where(mae_m, tok, x_ctx)
            with strict_ieee_zero_sync_context():
                z_masked = self.jepa.context_encoder(x_masked)
                if self.recipe.preserve_unit_norm_so2:
                    z_masked = project_so2_unit_pairs_fp64(z_masked, zero_sync=True).to(
                        dtype=torch.float32
                    )
                x_rec = self.mae_head.decoder(z_masked)
            if pw_clean_2d is not None:
                # Double-where before scaling: ERA_ABSENT NaN weights never yield 0*NaN (P1-7).
                mf = torch.where(mae_m, pw_clean_2d, torch.zeros_like(pw_clean_2d))
            else:
                mf = mae_m.to(dtype=torch.float32)
            mae_el = torch.where(mae_m, _huber_row_f32(x_rec, x_ctx.detach()), zeros_in)
            m_num_leg = bkt_oh_t @ (mae_el * mf).sum(dim=-1)
            m_den_leg = bkt_oh_t @ mf.sum(dim=-1)
            lm_b = m_num_leg / m_den_leg.clamp(min=1e-12)
            am_b = (m_den_leg > 0.0).to(dtype=torch.float32)
            total = total + _combine_bucket_task("mae_fin", lm_b, am_b)

        # 4B) Optional P1-11 multimodal SSL channels (zero-sync static-shape EraTag >= 0 gating!)
        for task_nm, dim_attr, feat_attr, _era_attr in _MULTIMODAL_CHANNEL_SPECS:
            if int(getattr(self.config, dim_attr)) <= 0:
                continue
            ft = getattr(batch, feat_attr)
            if ft is None:
                continue
            m_act = mm_era_ok_map[task_nm] & row_has_ctx.unsqueeze(-1)
            ft_safe = torch.where(m_act, ft, torch.zeros_like(ft))
            mp = self.mm_heads[task_nm](z_bridged)
            mmf = m_act.to(dtype=torch.float32)
            mm_num = torch.zeros((_FM8_TOTAL_BUCKETS,), dtype=torch.float32, device=dev)
            mm_den = torch.zeros((_FM8_TOTAL_BUCKETS,), dtype=torch.float32, device=dev)
            mm_num.scatter_add_(0, bkt_ctx, (_huber_row_f32(mp, ft_safe) * mmf).sum(dim=-1))
            mm_den.scatter_add_(0, bkt_ctx, mmf.sum(dim=-1))
            lmm_b = mm_num[:_FM8_NUM_LEGAL_BUCKETS] / mm_den[:_FM8_NUM_LEGAL_BUCKETS].clamp(min=1.0)
            amm_b = (mm_den[:_FM8_NUM_LEGAL_BUCKETS] > 0.0).to(dtype=torch.float32)
            total = total + _combine_bucket_task(task_nm, lmm_b, amm_b)

        # 5) Family-specific zero-sync auxiliary losses
        if (
            self.config.family_id == "F1"
            and self.f1_k_proj is not None
            and self.f1_v_proj is not None
        ):
            inv_d = 1.0 / float(lat_d)
            wk, wv = self.f1_k_proj.weight, self.f1_v_proj.weight
            gk = (wk.transpose(0, 1) @ wk) / (wk * wk).sum().clamp(min=1e-12)
            gv = (wv.transpose(0, 1) @ wv) / (wv * wv).sum().clamp(min=1e-12)
            lk_o = (gk.pow(2).sum() - (2.0 * inv_d) * gk.diagonal().sum() + inv_d).clamp(min=0.0)
            lv_o = (gv.pow(2).sum() - (2.0 * inv_d) * gv.diagonal().sum() + inv_d).clamp(min=0.0)
            l_ortho = 0.5 * (lk_o + lv_o)
            any_j = (leg_has_jepa.sum() > 0.0).to(dtype=torch.float32)
            total = total + _combine_bucket_task("f1_mem_ortho", l_ortho, any_j)
        elif self.config.family_id == "F2":
            mp2 = leg_mean_z.view(_FM8_NUM_LEGAL_BUCKETS, lat_d // 2, 2)
            l_disp_b = mp2.pow(2).sum(dim=-1).mean(dim=-1)
            total = total + _combine_bucket_task("f2_so2_dispersion", l_disp_b, leg_has_two)
        elif (
            self.config.family_id == "F3"
            and self.f3_self_proj is not None
            and self.f3_factor_proj is not None
        ):
            # Exact (fm8_partition_id, context_ts_ns) scoped leave-one-out centroid (zero cross-ts
            # lookahead, exact zero diagonal dc_i/dz_i == 0, non-detached c_loo matching forward(),
            # deterministic pure-IEEE SGEMM, 0 host syncs! P1-3).
            if ctx_ts_i64 is None:
                raise ValueError(
                    "F3 forward_zero_sync requires batch.context_ts_ns for causal "
                    "same-timestamp LOO scoping"
                )
            row_jepa_f3 = row_jepa & (ctx_ts_i64 != PADDING_TS_NS) & (ctx_ts_i64 != INT64_MIN)
            zb_safe = torch.where(row_jepa_f3.unsqueeze(-1), z_bridged, torch.zeros_like(z_bridged))
            if n <= 2048:
                same_grp = (
                    (bkt_jepa[:, None] == bkt_jepa[None, :])
                    & (ctx_ts_i64[:, None] == ctx_ts_i64[None, :])
                    & row_jepa_f3[:, None]
                    & row_jepa_f3[None, :]
                )
                off_diag = ~torch.eye(n, dtype=torch.bool, device=dev)
                loo_w = (same_grp & off_diag).to(dtype=torch.float32)
                cnt_others = loo_w.sum(dim=-1)
                c_loo = (loo_w @ zb_safe) / cnt_others.clamp(min=1.0).unsqueeze(-1)
            else:
                cnt_parts: list[Tensor] = []
                c_parts: list[Tensor] = []
                row_idx_all = torch.arange(n, dtype=torch.int64, device=dev)
                for s0 in range(0, n, 1024):
                    s1 = min(n, s0 + 1024)
                    r_blk = row_idx_all[s0:s1]
                    sg = (
                        (bkt_jepa[s0:s1, None] == bkt_jepa[None, :])
                        & (ctx_ts_i64[s0:s1, None] == ctx_ts_i64[None, :])
                        & row_jepa_f3[s0:s1, None]
                        & row_jepa_f3[None, :]
                        & (r_blk[:, None] != row_idx_all[None, :])
                    ).to(dtype=torch.float32)
                    co = sg.sum(dim=-1)
                    cnt_parts.append(co)
                    c_parts.append((sg @ zb_safe) / co.clamp(min=1.0).unsqueeze(-1))
                cnt_others = torch.cat(cnt_parts, dim=0)
                c_loo = torch.cat(c_parts, dim=0)
            has_loo = row_jepa_f3 & (cnt_others >= 1.0)
            pred_loo = self.f3_self_proj(zb_safe) + self.f3_factor_proj(c_loo)
            r_loo = _huber_row_f32(pred_loo, z_tgt.detach()).mean(dim=-1)
            hl_f = has_loo.to(dtype=torch.float32)
            l_num_leg = bj_oh_t @ torch.where(has_loo, r_loo, torch.zeros_like(r_loo))
            l_den_leg = bj_oh_t @ hl_f
            ll_b = l_num_leg / l_den_leg.clamp(min=1.0)
            al_b = (l_den_leg >= 2.0).to(dtype=torch.float32)
            total = total + _combine_bucket_task("f3_loo_mc_jepa", ll_b, al_b)
        elif (
            self.config.family_id == "F4"
            and self.f4_tool_router is not None
            and self.f4_contractive_core is not None
        ):
            rl = self.f4_tool_router(z_bridged)
            rp = torch.softmax(rl, dim=-1)
            nt = int(self.config.num_tools)
            log_nt = math.log(float(nt))
            mp_b = (bkt_oh_t @ (rp * ctx_f)) / leg_cnt_ctx.clamp(min=1.0).unsqueeze(-1)
            ent_b = -(mp_b * torch.log(mp_b.clamp(min=1e-15))).sum(dim=-1)
            kl_b = (log_nt - ent_b).clamp(min=0.0)
            h_norm_b = (ent_b / log_nt).clamp(0.0, 1.0)
            hinge_b = F.relu(float(self.config.f4_min_entropy_ratio) - h_norm_b).pow(2)
            r_loss_b = F.relu(kl_b - float(self.config.f4_kl_tolerance)) + hinge_b
            total = total + _combine_bucket_task("f4_router_kl", r_loss_b, leg_has_ctx)
            wc = self.f4_contractive_core.weight
            # CE-2: Zero-sync trace-normalized 6-squaring Rayleigh quotient in FP64 (0 host syncs,
            # 0 cuSOLVER, 0 orthogonal blindspots vs 1_D/sqrt(D), 0 multiplicity inflation!).
            wc64 = wc.to(dtype=torch.float64)
            w_scale_det = torch.linalg.vector_norm(wc64).detach().clamp(min=1e-30)
            w_norm = wc64 / w_scale_det
            g0 = w_norm.transpose(0, 1) @ w_norm
            with torch.no_grad():
                gk = g0.detach()
                for _ in range(6):
                    gk2 = gk @ gk
                    tr_k = torch.diagonal(gk2).sum().clamp(min=1e-300)
                    gk = gk2 / tr_k
                tr_den = torch.diagonal(gk).sum()
                w_proj = torch.where(
                    tr_den > 1e-30,
                    gk / tr_den.clamp(min=1e-30),
                    torch.zeros_like(gk),
                )
            rq_sq = (w_proj * g0).sum().clamp(min=0.0)
            sig_m = (
                w_scale_det
                * torch.where(
                    rq_sq > 0.0,
                    torch.sqrt(rq_sq.clamp(min=1e-60)),
                    torch.zeros_like(rq_sq),
                )
            ).to(dtype=torch.float32)
            l_con = F.relu(sig_m - float(self.config.f4_contractive_spectral_cap)).pow(2)
            any_c = (leg_has_ctx.sum() > 0.0).to(dtype=torch.float32)
            total = total + _combine_bucket_task("f4_contractive", l_con, any_c)
        elif self.config.family_id == "F5" and self.f5_quantile_head is not None:
            raw_q = self.f5_quantile_head.proj(z_bridged).view(
                n, self.config.num_horizons, _NUM_CANONICAL_19Q
            )
            q0 = raw_q[..., :1]
            spd = F.softplus(raw_q[..., 1:])
            sref = (q0.abs() + torch.cumsum(spd, dim=-1)).detach().clamp(min=1.0)
            q_pred = torch.cat([q0, q0 + torch.cumsum(spd + 1e-6 * sref, dim=-1)], dim=-1)
            if batch.f5_quantile_targets is not None and f5_q_era_ok is not None:
                qt = batch.f5_quantile_targets
                qa = f5_q_era_ok & row_has_ctx.unsqueeze(-1)
                qt_safe = torch.where(qa, qt, torch.zeros_like(qt))
                if self.config.use_k3_crps_on_cuda and dev.type == "cuda":
                    from mars_titan.v15.kernels.triton_v15_decision_kernels import (
                        fused_crps_mix_fz0_loss_fp32,
                    )

                    z_nh = torch.zeros_like(qt_safe)
                    # Matches quantile_crps_pinball_loss_fp64 default fz0_c0=2.0 -> fz0_l_min=-1.0.
                    pb_q = fused_crps_mix_fz0_loss_fp32(
                        q_pred,
                        z_nh,
                        z_nh,
                        qt_safe,
                        fz0_weight=float(self.config.f5_fz0_weight),
                        fz0_l_min=-1.0,
                        reduction="none",
                        check_finite=False,
                    )
                else:
                    taus_f = self._taus_19q_f32
                    w_f = self._weights_19q_norm_f32
                    err_q = qt_safe.unsqueeze(-1) - q_pred
                    pb_q = 2.0 * (torch.maximum(taus_f * err_q, (taus_f - 1.0) * err_q) * w_f).sum(
                        dim=-1
                    )
                qf = qa.to(dtype=torch.float32)
                pb_masked = torch.where(qa, pb_q, torch.zeros_like(pb_q))
                q_num_leg = bkt_oh_t @ pb_masked.sum(dim=-1)
                q_den_leg = bkt_oh_t @ qf.sum(dim=-1)
                lq_b = q_num_leg / q_den_leg.clamp(min=1.0)
                aq_b = (q_den_leg > 0.0).to(dtype=torch.float32)
                total = total + _combine_bucket_task("f5_crps_quantiles", lq_b, aq_b)
            if batch.b1_teacher_oof_pred is not None and b1_era_ok is not None:
                bt = batch.b1_teacher_oof_pred
                ba_raw = b1_era_ok & row_has_ctx.unsqueeze(-1)
                ba = ba_raw & (~b1_mat_bad_all).unsqueeze(-1)
                bt_safe = torch.where(ba, bt, torch.zeros_like(bt))
                q_med = q_pred[..., _MEDIAN_19Q_IDX]
                bf = ba.to(dtype=torch.float32)
                b_el = torch.where(ba, _huber_row_f32(q_med, bt_safe), torch.zeros_like(bt_safe))
                b_num_leg = bkt_oh_t @ b_el.sum(dim=-1)
                b_den_leg = bkt_oh_t @ bf.sum(dim=-1)
                lb_b = b_num_leg / b_den_leg.clamp(min=1.0)
                ab_b = (b_den_leg > 0.0).to(dtype=torch.float32)
                total = total + _combine_bucket_task("f5_b1_distill", lb_b, ab_b)

        with torch.no_grad():
            if raw_total_acc:
                self._last_zero_sync_raw_total_t = torch.stack(raw_total_acc).sum().detach()
            else:
                self._last_zero_sync_raw_total_t = torch.zeros((), dtype=torch.float64, device=dev)
        return (
            total,
            torch.where(row_has_ctx.unsqueeze(-1), z_ctx, torch.zeros_like(z_ctx)),
            torch.where(row_has_ctx.unsqueeze(-1), z_pred, torch.zeros_like(z_pred)),
            torch.where(row_has_tgt.unsqueeze(-1), z_tgt, torch.zeros_like(z_tgt)),
        )

    def train_step_zero_sync(
        self,
        batch: PretrainWorldModelBatch,
        optimizer: torch.optim.Optimizer,
        *,
        step: int = 0,
        total_steps: int = 1,
        base_lr: float = 1e-4,
        warmup_frac: float | None = None,
        decay_frac: float | None = None,
        min_lr_ratio: float | None = None,
        decay_style: Literal["linear", "cosine", "sqrt"] = "linear",
        max_grad_norm: float = 1.0,
        fault_flag_i32: Tensor | None = None,
        lr_tensor: Tensor | None = None,
        ema_alpha_hi: float | Tensor | None = None,
        ema_alpha_lo: float | Tensor | None = None,
        validate_knobs: bool = True,
        batch_max_train_ts_t: Tensor | None = None,
    ) -> PretrainZeroSyncStepResult:
        """Zero-host-sync GPU training step (``0`` CUDA syncs, ``CUDAGraph``-capturable, CX-W2-01).

        Executes vectorized ``FM-8`` forward, strict ``#1934`` backward, ``_foreach`` global
        gradient norm clip, branchless fault-guarded ``optimizer.step()`` + ``clamp_log_vars_()``
        (``P0-1``: bit-exact rollback of weights, balancer log-vars, optimizer state, and EMA
        buffers on any ``NaN``/``Inf``/seal/maturity/negative-weight fault!), Kahan ``(hi, lo)``
        ``_foreach`` compensated EMA (``CX-W2-08``), and single device-side ``fault_flag_i32``
        bitmask accumulation without a single ``.item()`` / ``cuStreamSynchronize`` stall.
        """
        val_k = _require_strict_bool(validate_knobs, "validate_knobs")
        if not isinstance(batch, PretrainWorldModelBatch):
            raise TypeError(f"batch must be PretrainWorldModelBatch, got {type(batch).__name__}")
        if not isinstance(batch.context_features, Tensor):
            raise TypeError(
                "context_features must be torch.Tensor, got "
                f"{type(batch.context_features).__name__}"
            )
        dev = batch.context_features.device
        gn_cap = _require_finite_float(
            max_grad_norm, "max_grad_norm", min_value=0.0, strict_min=True
        )
        ff = (
            torch.zeros((), dtype=torch.int32, device=dev)
            if fault_flag_i32 is None
            else fault_flag_i32
        )
        if not isinstance(ff, Tensor) or ff.dtype != torch.int32 or ff.numel() != 1:
            raise TypeError("fault_flag_i32 must be a scalar (numel=1) torch.int32 Tensor or None")
        if ff.device != dev:
            raise ValueError(f"fault_flag_i32 device {ff.device} != batch device {dev}")
        if val_k:
            with strict_ieee_zero_sync_context(fault_flag_i32=ff):
                assert_strict_ieee_fp32_runtime(module=self, device=dev, require_finite=False)

        step_ff = torch.zeros((), dtype=torch.int32, device=dev)
        orig_sigreg_step = self._sigreg_step_i64.detach().clone()
        lr_val_sched: float | None = None
        safe_lr_t: Tensor | None = None
        if lr_tensor is None:
            s_i = _require_strict_int(step, "step", min_value=0)
            t_i = _require_strict_int(total_steps, "total_steps", min_value=1)
            lr_base = _require_finite_float(base_lr, "base_lr", min_value=0.0, strict_min=True)
            wf = self.recipe.wsd_warmup_frac if warmup_frac is None else warmup_frac
            df = self.recipe.wsd_decay_frac if decay_frac is None else decay_frac
            mlr = self.recipe.wsd_min_lr_ratio if min_lr_ratio is None else min_lr_ratio
            lr_val_sched = float(
                lr_base
                * build_wsd_lr_multiplier(
                    s_i,
                    t_i,
                    warmup_frac=wf,
                    decay_frac=df,
                    min_lr_ratio=mlr,
                    decay_style=decay_style,
                )
            )
        else:
            if not isinstance(lr_tensor, Tensor) or lr_tensor.dtype != torch.float32:
                raise TypeError("lr_tensor must be a float32 Tensor when provided")
            if lr_tensor.device != dev or lr_tensor.numel() != 1:
                raise ValueError(
                    "lr_tensor must be a scalar (numel=1) float32 Tensor on the batch device"
                )
            for group in optimizer.param_groups:
                if not isinstance(group["lr"], Tensor):
                    raise TypeError(
                        "optimizer param_groups['lr'] must be a CUDA float32 Tensor when "
                        "passing lr_tensor for CUDAGraph-safe stepping"
                    )
            with torch.no_grad():
                lr_fin = torch.isfinite(lr_tensor).reshape(())
                lr_nonfin = ~lr_fin
                lr_neg = lr_fin & (lr_tensor.reshape(()) < 0.0)
                lr_bad_flag = lr_nonfin | lr_neg
                step_ff.bitwise_or_(
                    lr_nonfin.to(dtype=torch.int32).reshape_as(step_ff) * _FAULT_BIT_NONFINITE
                )
                step_ff.bitwise_or_(
                    lr_neg.to(dtype=torch.int32).reshape_as(step_ff) * _FAULT_BIT_INVALID_LR
                )
                safe_lr_t = torch.where(lr_bad_flag, torch.zeros_like(lr_tensor), lr_tensor)

        # Validate & run forward_zero_sync BEFORE mutating optimizer.param_groups['lr'] or
        # calling zero_grad so host TypeError/ValueError leaves optimizer state 100% untouched
        # (Pass-6 P2-1, 0 CUDA host syncs!).
        try:
            with strict_ieee_zero_sync_context(fault_flag_i32=step_ff):
                total_loss, z_ctx, z_pred, z_tgt = self.forward_zero_sync(
                    batch,
                    step=step,
                    validate_knobs=False,
                    fault_flag_i32=step_ff,
                    batch_max_train_ts_t=batch_max_train_ts_t,
                )
        except BaseException:
            with torch.no_grad():
                self._sigreg_step_i64.copy_(orig_sigreg_step)
            raise

        if not self.config.enabled or not total_loss.requires_grad:
            with torch.no_grad():
                nf_early = (~torch.isfinite(total_loss)).to(dtype=torch.int32).reshape_as(step_ff)
                step_ff.bitwise_or_(nf_early * _FAULT_BIT_NONFINITE)
                ff.bitwise_or_(step_ff.reshape_as(ff))
                bad_early = (step_ff != 0).reshape(())
                self._sigreg_step_i64.copy_(
                    torch.where(bad_early, orig_sigreg_step, self._sigreg_step_i64)
                )
            raw_t_early = (
                self._last_zero_sync_raw_total_t.detach()
                if self._last_zero_sync_raw_total_t is not None
                else torch.zeros((), dtype=torch.float64, device=dev)
            )
            return PretrainZeroSyncStepResult(
                total_loss=total_loss.detach(),
                grad_norm=torch.zeros((), dtype=torch.float32, device=dev),
                fault_flag_i32=ff.detach(),
                context_latents=z_ctx.detach(),
                predicted_latents=z_pred.detach(),
                target_latents=z_tgt.detach(),
                raw_total_loss_fp64_t=raw_t_early,
            )

        saved_shared_lrs: list[tuple[Tensor, Tensor]] = []
        saved_float_lrs: list[tuple[dict[str, Any], Any]] = []
        with torch.no_grad():
            if lr_tensor is None:
                lr_v = 0.0 if lr_val_sched is None else lr_val_sched
                for group in optimizer.param_groups:
                    g_lr = group["lr"]
                    if isinstance(g_lr, Tensor):
                        saved_shared_lrs.append((g_lr, g_lr.detach().clone()))
                    elif bool(group.get("capturable", False)):
                        # Promote float lr on capturable optimizer via pure on-device fill (0 H2D
                        # syncs) so bad_step restores lr branchlessly with 0 host syncs (P2-1)!
                        g_lr_t = torch.full((), float(g_lr), dtype=torch.float32, device=dev)
                        group["lr"] = g_lr_t
                        saved_shared_lrs.append((g_lr_t, g_lr_t.detach().clone()))
                    else:
                        saved_float_lrs.append((group, g_lr))
                for g_lr, _orig_lr in saved_shared_lrs:
                    g_lr.fill_(lr_v)
                for group, _orig_fl in saved_float_lrs:
                    group["lr"] = lr_v
            else:
                # Snapshot EVERY Tensor group['lr'] BEFORE copying safe_lr_t so aliased storage
                # views (e.g., base_lr_t.view(())) AND separate group['lr'] tensors roll back
                # bit-for-bit on any fault (P2-3, 0 host syncs!).
                for group in optimizer.param_groups:
                    g_lr = group["lr"]
                    saved_shared_lrs.append((g_lr, g_lr.detach().clone()))
                if safe_lr_t is not None:
                    for g_lr, _orig_lr in saved_shared_lrs:
                        g_lr.copy_(safe_lr_t.reshape_as(g_lr))

        optimizer.zero_grad(set_to_none=True)
        try:
            with strict_ieee_zero_sync_context(fault_flag_i32=step_ff):
                total_loss.backward()
        except BaseException:
            with torch.no_grad():
                self._sigreg_step_i64.copy_(orig_sigreg_step)
                for g_lr, orig_lr in saved_shared_lrs:
                    g_lr.copy_(orig_lr)
                for group, orig_fl in saved_float_lrs:
                    group["lr"] = orig_fl
            raise

        grads = [p.grad for p in self.parameters() if p.requires_grad and p.grad is not None]
        with torch.no_grad():
            if grads:
                p_norms = torch._foreach_norm(grads, 2.0)
                total_norm = torch.linalg.vector_norm(torch.stack(list(p_norms)))
            else:
                total_norm = torch.zeros((), dtype=torch.float32, device=dev)
            nf_step = (~torch.isfinite(total_loss)) | (~torch.isfinite(total_norm))
            step_ff.bitwise_or_(
                nf_step.to(dtype=torch.int32).reshape_as(step_ff) * _FAULT_BIT_NONFINITE
            )
            bad_step = (step_ff != 0).reshape(())
            ff.bitwise_or_(step_ff.reshape_as(ff))

            if grads:
                safe_norm = torch.where(
                    bad_step, torch.ones_like(total_norm), total_norm.clamp(min=1e-30)
                )
                clip_coef = torch.where(
                    bad_step,
                    torch.zeros_like(total_norm),
                    (float(gn_cap) / safe_norm).clamp(max=1.0),
                )
                # Replace non-finite gradient entries with 0 BEFORE scaling so 0.0 * inf NEVER
                # generates NaN inside optimizer.step() (P0-1)!
                for g_t in grads:
                    torch.nan_to_num_(g_t, nan=0.0, posinf=0.0, neginf=0.0)
                torch._foreach_mul_(grads, clip_coef)

            # Snapshot trainable params & materialized optimizer state tensors for bit-exact
            # branchless rollback on bad_step (0 host syncs, 0 NaN/drifted weights, P0-1!).
            seen_pids: set[int] = set()
            tracked_params: list[Tensor] = []
            for p_t in self.parameters():
                if p_t.requires_grad and id(p_t) not in seen_pids:
                    seen_pids.add(id(p_t))
                    tracked_params.append(p_t)
            for grp in optimizer.param_groups:
                for p_t in grp["params"]:
                    if isinstance(p_t, Tensor) and id(p_t) not in seen_pids:
                        seen_pids.add(id(p_t))
                        tracked_params.append(p_t)
            saved_params = [p_t.detach().clone() for p_t in tracked_params]
            saved_opt_state: dict[int, Tensor] = {}
            for st_dict in optimizer.state.values():
                if isinstance(st_dict, dict):
                    for sv in st_dict.values():
                        if isinstance(sv, Tensor):
                            saved_opt_state[id(sv)] = sv.detach().clone()

        optimizer.step()
        self.balancer.clamp_log_vars_()

        with torch.no_grad():
            self._sigreg_step_i64.copy_(
                torch.where(bad_step, orig_sigreg_step, self._sigreg_step_i64)
            )
            if saved_shared_lrs:
                for g_lr, orig_lr in saved_shared_lrs:
                    g_lr.copy_(torch.where(bad_step, orig_lr, g_lr))
            for p_t, p_old in zip(tracked_params, saved_params, strict=True):
                p_t.copy_(torch.where(bad_step, p_old, p_t))
            cpu_opt_states: list[Tensor] = []
            for st_dict in optimizer.state.values():
                if isinstance(st_dict, dict):
                    for sv in st_dict.values():
                        if isinstance(sv, Tensor):
                            if sv.device == dev:
                                sv_old = saved_opt_state.get(id(sv))
                                if sv_old is not None:
                                    sv.copy_(torch.where(bad_step, sv_old, sv))
                                else:
                                    sv.copy_(torch.where(bad_step, torch.zeros_like(sv), sv))
                            else:
                                cpu_opt_states.append(sv)
            # Default eager AdamW(capturable=False) stores step counters & float lr on CPU (P2-A /
            # P2-1): restore them on bad_step without adding any sync to capturable=True/CUDAGraph.
            if (cpu_opt_states or saved_float_lrs) and not (
                dev.type == "cuda" and _is_cuda_stream_capturing()
            ):
                if bool(bad_step.item()):
                    for sv in cpu_opt_states:
                        sv_old = saved_opt_state.get(id(sv))
                        if sv_old is not None:
                            sv.copy_(sv_old)
                        else:
                            sv.zero_()
                    for group, orig_fl in saved_float_lrs:
                        group["lr"] = orig_fl

        if ema_alpha_hi is not None and ema_alpha_lo is not None:
            self.jepa.update_ema_target_compensated_(
                alpha_hi=ema_alpha_hi, alpha_lo=ema_alpha_lo, skip_mask=bad_step
            )
        else:
            mom = recommended_ema_momentum(
                int(step),
                int(total_steps),
                base_momentum=self.jepa.base_momentum,
                final_momentum=self.jepa.final_momentum,
            )
            if mom < 1.0:
                ah, al = _split_f64_to_f32_pair(1.0 - mom)
                self.jepa.update_ema_target_compensated_(
                    alpha_hi=ah, alpha_lo=al, momentum_f64=mom, skip_mask=bad_step
                )

        raw_t_done = (
            self._last_zero_sync_raw_total_t.detach()
            if self._last_zero_sync_raw_total_t is not None
            else torch.zeros((), dtype=torch.float64, device=dev)
        )
        return PretrainZeroSyncStepResult(
            total_loss=total_loss.detach(),
            grad_norm=total_norm.detach(),
            fault_flag_i32=ff.detach(),
            context_latents=z_ctx.detach(),
            predicted_latents=z_pred.detach(),
            target_latents=z_tgt.detach(),
            raw_total_loss_fp64_t=raw_t_done,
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
        zero_sync: bool = False,
        fault_flag_i32: Tensor | None = None,
    ) -> PretrainTrainStepResult:
        """Execute one deterministic pure-FP32 WSD + FP64-clipped optimizer + EMA target step."""
        if _require_strict_bool(zero_sync, "zero_sync"):
            zs = self.train_step_zero_sync(
                batch,
                optimizer,
                step=step,
                total_steps=total_steps,
                base_lr=base_lr,
                warmup_frac=warmup_frac,
                decay_frac=decay_frac,
                min_lr_ratio=min_lr_ratio,
                decay_style=decay_style,
                max_grad_norm=max_grad_norm,
                fault_flag_i32=fault_flag_i32,
            )
            wf_z = self.recipe.wsd_warmup_frac if warmup_frac is None else warmup_frac
            df_z = self.recipe.wsd_decay_frac if decay_frac is None else decay_frac
            mlr_z = self.recipe.wsd_min_lr_ratio if min_lr_ratio is None else min_lr_ratio
            lr_z = float(
                base_lr
                * build_wsd_lr_multiplier(
                    step,
                    total_steps,
                    warmup_frac=wf_z,
                    decay_frac=df_z,
                    min_lr_ratio=mlr_z,
                    decay_style=decay_style,
                )
            )
            mom_z = recommended_ema_momentum(
                step,
                total_steps,
                base_momentum=self.jepa.base_momentum,
                final_momentum=self.jepa.final_momentum,
            )
            # CE-7: Populate true unweighted raw_total_loss_fp64 (and grad_norm_fp64) cleanly:
            # on CPU use direct .numpy() buffer read (0 __torch_dispatch__ sync hits!); on CUDA
            # read only when not capturing a CUDA stream.
            raw_fp64_z = 0.0
            gn_fp64_z = 0.0
            if zs.raw_total_loss_fp64_t is not None:
                if zs.raw_total_loss_fp64_t.device.type == "cpu":
                    raw_fp64_z = float(zs.raw_total_loss_fp64_t.detach().numpy())
                elif not torch.cuda.is_current_stream_capturing():
                    raw_fp64_z = float(zs.raw_total_loss_fp64_t.detach().item())
            if zs.grad_norm.device.type == "cpu":
                gn_fp64_z = float(zs.grad_norm.detach().to(dtype=torch.float64).numpy())
            elif not torch.cuda.is_current_stream_capturing():
                gn_fp64_z = float(zs.grad_norm.detach().item())
            out_z = PretrainStepOutput(
                total_loss=zs.total_loss,
                raw_total_loss_fp64=raw_fp64_z,
                context_latents=zs.context_latents,
                predicted_latents=zs.predicted_latents,
                target_latents=zs.target_latents,
                auxiliary_residual=torch.zeros_like(zs.context_latents),
                observable_preds=torch.zeros(
                    (int(zs.context_latents.shape[0]), self.config.num_observables),
                    dtype=torch.float32,
                    device=zs.context_latents.device,
                ),
                per_partition_losses={},
                per_partition_effective_rank={},
                effective_rank=0.0,
                task_telemetry={},
                per_partition_telemetry={},
                router_probs=None,
                router_entropy_by_partition={},
                f4_contractive_sigma_max=None,
                f5_quantiles=None,
                f1_reset_count=0,
                nonfinite_partition_ids=(),
                enabled=bool(self.config.enabled),
                family_id=self.config.family_id,
            )
            return PretrainTrainStepResult(
                output=out_z,
                lr_applied=lr_z,
                ema_momentum_applied=float(mom_z),
                grad_norm_fp64=gn_fp64_z,
                step_applied=bool(self.config.enabled),
            )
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


# ---------------------------------------------------------------------------
# Wave-2 CUDAGraph Zero-Sync Pre-Training Runner (CX-W2-01)
# ---------------------------------------------------------------------------

_BATCH_TENSOR_FIELDS: tuple[tuple[str, str], ...] = (
    ("context_features", "f32"),
    ("target_features", "f32"),
    ("fm8_partition_ids", "i64"),
    ("context_ts_ns", "i64"),
    ("target_ts_ns", "i64"),
    ("context_era_tags", "i8"),
    ("target_era_tags", "i8"),
    ("observable_targets", "f32"),
    ("observable_era_tags", "i8"),
    ("target_obs_ts_ns", "i64"),
    ("row_valid_mask", "bool"),
    ("era_reset_mask", "bool"),
    ("f5_quantile_targets", "f32"),
    ("f5_quantile_era_tags", "i8"),
    ("b1_teacher_oof_pred", "f32"),
    ("b1_teacher_matured_ts_ns", "i64"),
    ("b1_teacher_era_tags", "i8"),
    ("overlay_features", "f32"),
    ("overlay_era_tags", "i8"),
    ("candle_image_features", "f32"),
    ("candle_image_era_tags", "i8"),
    ("purifier_pit_weights", "f32"),
    ("high_density_features", "f32"),
    ("high_density_era_tags", "i8"),
    ("intraday_1m_targets", "f32"),
    ("intraday_1m_era_tags", "i8"),
    ("nsf_surprise_features", "f32"),
    ("nsf_surprise_era_tags", "i8"),
    ("deg_neighbor_latents", "f32"),
    ("deg_neighbor_era_tags", "i8"),
)

_BATCH_KIND_TO_DTYPE: dict[str, torch.dtype] = {
    "f32": torch.float32,
    "i64": torch.int64,
    "i8": torch.int8,
    "bool": torch.bool,
}


def _coerce_static_cuda_field(
    val: Any,
    name: str,
    kind: str,
    device: torch.device,
    *,
    validate_values: bool,
    allow_pre_1926: bool = False,
    allow_padding: bool = False,
    active_mask: np.ndarray | None = None,
) -> Tensor:
    """Materialize a static contiguous CUDA slab with strict dtype validation."""
    want_dtype = _BATCH_KIND_TO_DTYPE[kind]
    ts_allow_pad = allow_padding or name == "b1_teacher_matured_ts_ns"
    ts_act_mask = None if name == "b1_teacher_matured_ts_ns" else active_mask
    if isinstance(val, Tensor):
        if kind == "f32":
            if val.dtype != torch.float32:
                raise TypeError(
                    f"CUDAGraph template {name} must be torch.float32 (#1934), got {val.dtype}"
                )
        elif kind == "i8":
            if val.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
                raise TypeError(
                    f"CUDAGraph template {name} must be signed integer, got {val.dtype}"
                )
            if validate_values:
                validate_era_tags_i8(val.detach().cpu().numpy(), name)
            # Saturate wider signed integer codes to [-2, +2] BEFORE int8 narrowing so values
            # like int16(256) never wrap modulo-256 to int8(0) under validate_template=False
            # (Pass-6 P2-2, 0 CUDA host syncs!).
            if val.dtype != torch.int8:
                val = val.detach().clamp(ERA_ABSENT - 1, 2)
        elif kind == "i64":
            if val.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
                raise TypeError(
                    f"CUDAGraph template {name} must be signed integer, got {val.dtype}"
                )
            if validate_values and name == "fm8_partition_ids":
                validate_fm8_partition_ids_i64(
                    val.detach().cpu().numpy(), name, valid_mask=active_mask
                )
            elif validate_values and name.endswith("_ts_ns"):
                validate_mode_a_timestamps_i64(
                    val.detach().cpu().numpy(),
                    name,
                    allow_pre_1926=allow_pre_1926,
                    allow_padding=ts_allow_pad,
                    active_mask=ts_act_mask,
                )
        elif kind == "bool":
            if val.dtype != torch.bool:
                raise TypeError(f"CUDAGraph template {name} must be torch.bool, got {val.dtype}")
        return val.detach().to(device=device, dtype=want_dtype).contiguous().clone()

    if kind == "i8":
        arr = validate_era_tags_i8(val, name)
        return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.int8)).to(device=device)
    if kind == "i64":
        if name == "fm8_partition_ids":
            arr64 = validate_fm8_partition_ids_i64(val, name, valid_mask=active_mask)
        elif name.endswith("_ts_ns"):
            arr64 = validate_mode_a_timestamps_i64(
                val,
                name,
                allow_pre_1926=allow_pre_1926,
                allow_padding=ts_allow_pad,
                active_mask=ts_act_mask,
            )
        else:
            arr64 = np.asarray(val, dtype=np.int64)
        return torch.from_numpy(np.ascontiguousarray(arr64, dtype=np.int64)).to(device=device)
    raise TypeError(f"CUDAGraph template {name} must be a Tensor, got {type(val).__name__}")


class PretrainCUDAGraphRunner:
    """Static-shape ``torch.cuda.CUDAGraph`` driver for zero-sync GPU SSL steps (``CX-W2-01``).

    Pre-allocates contiguous static CUDA buffers matching ``template_batch`` (including any
    optional Wave-2 ``P1-11`` multimodal channels and tri-state ``int8`` ``EraTag`` masks),
    precomputes exact GPU WSD learning-rate and cosine EMA ``(alpha_hi, alpha_lo)`` double-single
    schedule tables, captures ``engine.train_step_zero_sync`` on a dedicated side stream with
    ``AdamW(..., capturable=True, fused=True)``, and replays every subsequent step with
    **zero** CUDA host synchronizations.

    By default ``restore_initial_state=True`` snapshots and restores ``engine`` parameters,
    buffers (including Kahan ``_ema_lo_*`` compensation buffers), and zeros newly-created
    optimizer state tensors in-place after warmup+capture so captured CUDA pointers remain valid
    while step ``0`` starts cleanly from the caller's initial weights.
    """

    def __init__(
        self,
        engine: PretrainWorldModelEngine,
        template_batch: PretrainWorldModelBatch,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        total_steps: int = 1000,
        base_lr: float = 1e-4,
        weight_decay: float = 0.01,
        max_grad_norm: float = 1.0,
        warmup_frac: float | None = None,
        decay_frac: float | None = None,
        min_lr_ratio: float | None = None,
        decay_style: Literal["linear", "cosine", "sqrt"] = "linear",
        warmup_iters: int = 3,
        pool: tuple[int, int] | None = None,
        validate_template: bool = True,
        restore_initial_state: bool = True,
    ) -> None:
        if not isinstance(engine, PretrainWorldModelEngine):
            raise TypeError(
                f"engine must be a PretrainWorldModelEngine, got {type(engine).__name__}"
            )
        if not isinstance(template_batch, PretrainWorldModelBatch):
            raise TypeError(
                "template_batch must be PretrainWorldModelBatch, "
                f"got {type(template_batch).__name__}"
            )
        if not isinstance(template_batch.context_features, Tensor):
            raise TypeError("template_batch.context_features must be a CUDA float32 Tensor")
        dev = template_batch.context_features.device
        if dev.type != "cuda":
            raise ValueError(f"PretrainCUDAGraphRunner requires a CUDA device, got {dev}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for PretrainCUDAGraphRunner")

        for p_nm, p_t in engine.named_parameters():
            if p_t.device != dev:
                raise ValueError(f"engine parameter {p_nm!r} is on {p_t.device}, expected {dev}")
        for b_nm, b_t in engine.named_buffers():
            if b_t.device != dev:
                raise ValueError(f"engine buffer {b_nm!r} is on {b_t.device}, expected {dev}")

        t_steps = _require_strict_int(total_steps, "total_steps", min_value=1)
        lr_base = _require_finite_float(base_lr, "base_lr", min_value=0.0, strict_min=True)
        wd = _require_finite_float(weight_decay, "weight_decay", min_value=0.0)
        gn_cap = _require_finite_float(
            max_grad_norm, "max_grad_norm", min_value=0.0, strict_min=True
        )
        w_iters = _require_strict_int(warmup_iters, "warmup_iters", min_value=2)
        val_tpl = _require_strict_bool(validate_template, "validate_template")
        restore_init = _require_strict_bool(restore_initial_state, "restore_initial_state")
        h_slot = _require_strict_int(
            template_batch.horizon_slot,
            "template_batch.horizon_slot",
            min_value=0,
            max_value=engine.config.num_horizons - 1,
        )

        # Fail-closed #1934 verification prior to stream capture (never mutates global knobs).
        assert_strict_ieee_fp32_runtime(module=engine, device=dev, require_finite=True)

        self.engine = engine
        self.device = dev
        self.total_steps = t_steps
        self.base_lr = lr_base
        self.max_grad_norm = gn_cap
        self.horizon_slot = h_slot
        self._step_cursor = 0

        # Allocate static input slabs matching every non-None field on template_batch.
        b_max_tpl_val: int = SEAL_CUTOFF_TS_NS - 1
        self._has_obs_targets: bool = template_batch.observable_targets is not None
        if template_batch.batch_max_train_ts_ns is not None:
            b_max_arr = validate_mode_a_timestamps_i64(
                [template_batch.batch_max_train_ts_ns],
                "template_batch.batch_max_train_ts_ns",
                allow_pre_1926=engine.config.allow_pre_1926,
            )
            b_max_tpl_val = int(b_max_arr[0])
        elif self._has_obs_targets:
            raise ValueError(
                "OBSERVABLE_MATURITY_VIOLATION: template_batch.batch_max_train_ts_ns is required "
                "when observable_targets is provided"
            )
        self._batch_max_train_ts_slot = torch.full((), b_max_tpl_val, dtype=torch.int64, device=dev)
        static_fields: dict[str, Any] = {
            "horizon_slot": h_slot,
            "batch_max_train_ts_ns": template_batch.batch_max_train_ts_ns,
            "step": 0,
        }
        tpl_rv_np: np.ndarray | None = None
        if template_batch.row_valid_mask is not None:
            tpl_rv_np = _validate_bool_mask_1d(
                template_batch.row_valid_mask,
                "template_batch.row_valid_mask",
                expected_len=int(template_batch.context_features.shape[0]),
            )
        present_specs: list[tuple[str, torch.Size, torch.dtype]] = []
        for field_name, kind in _BATCH_TENSOR_FIELDS:
            raw_val = getattr(template_batch, field_name)
            if raw_val is None:
                static_fields[field_name] = None
                continue
            slab = _coerce_static_cuda_field(
                raw_val,
                field_name,
                kind,
                dev,
                validate_values=val_tpl,
                allow_pre_1926=engine.config.allow_pre_1926,
                allow_padding=(tpl_rv_np is not None),
                active_mask=tpl_rv_np,
            )
            static_fields[field_name] = slab
            present_specs.append((field_name, slab.shape, slab.dtype))
        self._static_batch = PretrainWorldModelBatch(**static_fields)
        self._present_specs: tuple[tuple[str, torch.Size, torch.dtype], ...] = tuple(present_specs)
        self._present_names: frozenset[str] = frozenset(nm for nm, _, _ in present_specs)

        # Precompute exact WSD LR & cosine EMA (alpha_hi, alpha_lo) schedule tables in FP64.
        wf = engine.recipe.wsd_warmup_frac if warmup_frac is None else warmup_frac
        df = engine.recipe.wsd_decay_frac if decay_frac is None else decay_frac
        mlr = engine.recipe.wsd_min_lr_ratio if min_lr_ratio is None else min_lr_ratio
        lr_vals = np.empty((t_steps,), dtype=np.float32)
        ah_vals = np.empty((t_steps,), dtype=np.float32)
        al_vals = np.empty((t_steps,), dtype=np.float32)
        for s_idx in range(t_steps):
            mult = build_wsd_lr_multiplier(
                s_idx,
                t_steps,
                warmup_frac=wf,
                decay_frac=df,
                min_lr_ratio=mlr,
                decay_style=decay_style,
            )
            lr_vals[s_idx] = np.float32(lr_base * float(mult))
            mom = recommended_ema_momentum(
                s_idx,
                t_steps,
                base_momentum=engine.jepa.base_momentum,
                final_momentum=engine.jepa.final_momentum,
            )
            ah_f, al_f = _split_f64_to_f32_pair(max(0.0, 1.0 - float(mom)))
            ah_vals[s_idx] = np.float32(ah_f)
            al_vals[s_idx] = np.float32(al_f)

        self._lr_table = torch.from_numpy(lr_vals).to(device=dev)
        self._ema_alpha_hi_table = torch.from_numpy(ah_vals).to(device=dev)
        self._ema_alpha_lo_table = torch.from_numpy(al_vals).to(device=dev)
        self._lr_slot = self._lr_table[0].clone()
        self._ema_alpha_hi_slot = self._ema_alpha_hi_table[0].clone()
        self._ema_alpha_lo_slot = self._ema_alpha_lo_table[0].clone()
        self.fault_flag_i32 = torch.zeros((), dtype=torch.int32, device=dev)

        owned_optimizer = optimizer is None
        opt_lr_snap: list[tuple[Tensor, Tensor]] = []
        caller_float_lr_snap: list[tuple[dict[str, Any], Any]] = []
        if optimizer is None:
            trainable = [p for p in engine.parameters() if p.requires_grad]
            # Keep group['lr'] distinct from staging self._lr_slot so step() never mutates
            # optimizer.param_groups['lr'] before bad_step rollback inside the graph (Pass-5 P2-1).
            self.optimizer: torch.optim.Optimizer = torch.optim.AdamW(
                trainable,
                lr=self._lr_slot.clone(),
                weight_decay=wd,
                capturable=True,
                fused=True,
            )
            if restore_init:
                with torch.no_grad():
                    for group in self.optimizer.param_groups:
                        g_lr = group["lr"]
                        if isinstance(g_lr, Tensor):
                            opt_lr_snap.append((g_lr, g_lr.detach().clone()))
        else:
            if not isinstance(optimizer, torch.optim.Optimizer):
                raise TypeError(
                    "optimizer must be torch.optim.Optimizer or None, "
                    f"got {type(optimizer).__name__}"
                )
            for g_idx, group in enumerate(optimizer.param_groups):
                if "capturable" in group and not bool(group["capturable"]):
                    raise ValueError(
                        f"optimizer.param_groups[{g_idx}] must have capturable=True for CUDAGraph"
                    )
                g_lr = group["lr"]
                if isinstance(g_lr, Tensor):
                    if g_lr.dtype != torch.float32 or g_lr.device != dev or g_lr.numel() != 1:
                        raise ValueError(
                            f"optimizer.param_groups[{g_idx}]['lr'] tensor must be scalar float32 "
                            f"on {dev}"
                        )
            # Pass 1: Snapshot ALL caller Tensor/float LRs BEFORE mutating ANY group['lr'] so
            # multi-param_group optimizers sharing or aliasing a single LR tensor (e.g.
            # decay/no_decay or lr_t.view(())) never clobber earlier snapshots (Pass-7 P2-2).
            with torch.no_grad():
                for group in optimizer.param_groups:
                    g_lr = group["lr"]
                    if isinstance(g_lr, Tensor):
                        opt_lr_snap.append((g_lr, g_lr.detach().clone()))
                    else:
                        caller_float_lr_snap.append((group, g_lr))
                # Pass 2: Initialize all param_groups to self._lr_slot for warmup/capture.
                for group in optimizer.param_groups:
                    g_lr = group["lr"]
                    if isinstance(g_lr, Tensor):
                        g_lr.copy_(self._lr_slot.reshape_as(g_lr))
                    else:
                        orig_fl = float(g_lr)
                        new_lr_t = self._lr_slot.clone()
                        group["lr"] = new_lr_t
                        orig_t = (
                            torch.full((), orig_fl, dtype=torch.float32, device=dev)
                            if math.isfinite(orig_fl) and orig_fl >= 0.0
                            else new_lr_t.detach().clone()
                        )
                        opt_lr_snap.append((new_lr_t, orig_t))
            self.optimizer = optimizer

        # Snapshot initial parameter, buffer & optimizer state so warmup+capture do not drift
        # either owned OR caller-supplied optimizer state under restore_initial_state=True (P2-6).
        param_snap: list[Tensor] = []
        buf_snap: list[Tensor] = []
        opt_tensor_snap: dict[tuple[int, Any], Tensor] = {}
        opt_scalar_snap: dict[tuple[int, Any], Any] = {}
        if restore_init:
            with torch.no_grad():
                param_snap = [p.detach().clone() for p in engine.parameters()]
                buf_snap = [b.detach().clone() for b in engine.buffers()]
                for p_key, st in self.optimizer.state.items():
                    if isinstance(st, dict):
                        pk_id = id(p_key)
                        for sk, sv in st.items():
                            if isinstance(sv, Tensor):
                                opt_tensor_snap[(pk_id, sk)] = sv.detach().clone()
                            else:
                                opt_scalar_snap[(pk_id, sk)] = sv
        del owned_optimizer

        def _restore_initial_snapshot(*, restore_float_types: bool = False) -> None:
            with torch.no_grad():
                if param_snap:
                    for p_dst, p_src in zip(engine.parameters(), param_snap, strict=True):
                        p_dst.copy_(p_src)
                if buf_snap:
                    for b_dst, b_src in zip(engine.buffers(), buf_snap, strict=True):
                        b_dst.copy_(b_src)
                if restore_init:
                    for p_key, st in self.optimizer.state.items():
                        if isinstance(st, dict):
                            pk_id = id(p_key)
                            for sk, sv in list(st.items()):
                                if isinstance(sv, Tensor):
                                    snap_t = opt_tensor_snap.get((pk_id, sk))
                                    if snap_t is not None:
                                        sv.copy_(snap_t)
                                    else:
                                        sv.zero_()
                                elif (pk_id, sk) in opt_scalar_snap:
                                    st[sk] = opt_scalar_snap[(pk_id, sk)]
                for g_lr_dst, g_lr_src in opt_lr_snap:
                    g_lr_dst.copy_(g_lr_src)
                if restore_float_types:
                    for grp, orig_fl in caller_float_lr_snap:
                        grp["lr"] = orig_fl
                self.fault_flag_i32.zero_()

        # Side-stream warmup materializes optimizer state & cuBLAS workspaces before capture.
        capture_stream = torch.cuda.Stream(device=dev)
        capture_stream.wait_stream(torch.cuda.current_stream(device=dev))
        try:
            with torch.cuda.stream(capture_stream):
                for _ in range(w_iters):
                    self.engine.train_step_zero_sync(
                        self._static_batch,
                        self.optimizer,
                        step=0,
                        total_steps=self.total_steps,
                        max_grad_norm=self.max_grad_norm,
                        fault_flag_i32=self.fault_flag_i32,
                        lr_tensor=self._lr_slot,
                        ema_alpha_hi=self._ema_alpha_hi_slot,
                        ema_alpha_lo=self._ema_alpha_lo_slot,
                        validate_knobs=False,
                        batch_max_train_ts_t=self._batch_max_train_ts_slot,
                    )
                self.fault_flag_i32.zero_()
            torch.cuda.current_stream(device=dev).wait_stream(capture_stream)
            torch.cuda.synchronize(device=dev)

            # Record the single-graph training step on capture_stream.
            self._graph = torch.cuda.CUDAGraph()
            self._static_out: PretrainZeroSyncStepResult
            with torch.cuda.graph(self._graph, pool=pool, stream=capture_stream):
                self._static_out = self.engine.train_step_zero_sync(
                    self._static_batch,
                    self.optimizer,
                    step=0,
                    total_steps=self.total_steps,
                    max_grad_norm=self.max_grad_norm,
                    fault_flag_i32=self.fault_flag_i32,
                    lr_tensor=self._lr_slot,
                    ema_alpha_hi=self._ema_alpha_hi_slot,
                    ema_alpha_lo=self._ema_alpha_lo_slot,
                    validate_knobs=False,
                    batch_max_train_ts_t=self._batch_max_train_ts_slot,
                )
            torch.cuda.current_stream(device=dev).wait_stream(capture_stream)
        except BaseException:
            torch.cuda.current_stream(device=dev).wait_stream(capture_stream)
            torch.cuda.synchronize(device=dev)
            _restore_initial_snapshot(restore_float_types=True)
            raise

        if restore_init:
            _restore_initial_snapshot(restore_float_types=False)
        torch.cuda.synchronize(device=dev)

    @property
    def static_batch(self) -> PretrainWorldModelBatch:
        """Read-only accessor for the static CUDA input slabs bound to the captured graph."""
        return self._static_batch

    @property
    def step_cursor(self) -> int:
        """Current internal step counter incremented when ``step(step=None)`` is called."""
        return self._step_cursor

    def copy_batch_into_static_(self, batch: PretrainWorldModelBatch) -> None:
        """Copy ``batch`` tensors asynchronously into static CUDA slabs (zero host syncs)."""
        if not isinstance(batch, PretrainWorldModelBatch):
            raise TypeError(f"batch must be PretrainWorldModelBatch, got {type(batch).__name__}")
        h_in = _require_strict_int(batch.horizon_slot, "batch.horizon_slot", min_value=0)
        if h_in != self.horizon_slot:
            raise ValueError(
                f"batch.horizon_slot={h_in} does not match captured "
                f"horizon_slot={self.horizon_slot}"
            )
        if batch.batch_max_train_ts_ns is not None:
            b_max_arr = validate_mode_a_timestamps_i64(
                [batch.batch_max_train_ts_ns],
                "batch.batch_max_train_ts_ns",
                allow_pre_1926=self.engine.config.allow_pre_1926,
            )
            b_max_next = int(b_max_arr[0])
        elif self._has_obs_targets:
            raise ValueError(
                "OBSERVABLE_MATURITY_VIOLATION: batch.batch_max_train_ts_ns is required "
                "when observable_targets is present"
            )
        else:
            b_max_next = SEAL_CUTOFF_TS_NS - 1
        # Validate ALL fields atomically before mutating _batch_max_train_ts_slot or any static
        # slab so a bad device/shape/dtype never leaves partially overwritten slabs (Pass-5 P2-2).
        for field_name, _kind in _BATCH_TENSOR_FIELDS:
            src = getattr(batch, field_name)
            if field_name not in self._present_names:
                if src is not None:
                    raise ValueError(
                        f"batch supplies field {field_name!r} that was None at CUDAGraph capture"
                    )
                continue
        validated_copies: list[tuple[Tensor, Tensor]] = []
        for field_name, want_shape, want_dtype in self._present_specs:
            src = getattr(batch, field_name)
            if not isinstance(src, Tensor):
                raise TypeError(
                    f"batch.{field_name} must be a Tensor matching captured static slab, "
                    f"got {type(src).__name__}"
                )
            if src.device != self.device:
                raise ValueError(
                    f"batch.{field_name} device {src.device} != captured {self.device}"
                )
            if src.shape != want_shape:
                raise ValueError(
                    f"batch.{field_name} shape {tuple(src.shape)} != captured {tuple(want_shape)}"
                )
            if src.dtype != want_dtype:
                raise TypeError(f"batch.{field_name} dtype {src.dtype} != captured {want_dtype}")
            dst: Tensor = getattr(self._static_batch, field_name)
            if dst is not src:
                validated_copies.append((dst, src))
        with torch.no_grad():
            self._batch_max_train_ts_slot.fill_(b_max_next)
            for dst, src in validated_copies:
                dst.copy_(src, non_blocking=True)

    def step(
        self,
        batch: PretrainWorldModelBatch | None = None,
        *,
        step: int | None = None,
        check_fault: bool = False,
        validate_knobs: bool = True,
    ) -> PretrainZeroSyncStepResult:
        """Replay the captured CUDA graph step with **0** host synchronizations.

        Set ``check_fault=True`` only on amortized telemetry steps (e.g. every 50–100 steps) to
        read ``fault_flag_i32`` back to host and raise ``FloatingPointError`` if any prior step
        recorded a non-finite loss or gradient norm.
        """
        val_k = _require_strict_bool(validate_knobs, "validate_knobs")
        if val_k:
            assert_strict_ieee_fp32_runtime(device=self.device, require_finite=False)
        chk_f = _require_strict_bool(check_fault, "check_fault")

        prev_cursor = self._step_cursor
        if step is None:
            s_idx = prev_cursor
        else:
            s_idx = _require_strict_int(step, "step", min_value=0)
        tbl_idx = s_idx if s_idx < self.total_steps else (self.total_steps - 1)

        if batch is not None:
            self.copy_batch_into_static_(batch)
        with torch.no_grad():
            self._lr_slot.copy_(self._lr_table[tbl_idx])
            self._ema_alpha_hi_slot.copy_(self._ema_alpha_hi_table[tbl_idx])
            self._ema_alpha_lo_slot.copy_(self._ema_alpha_lo_table[tbl_idx])

        self._step_cursor = s_idx + 1
        self._graph.replay()

        if chk_f:
            flag_val = int(self.fault_flag_i32.item())
            if flag_val != 0:
                self._step_cursor = prev_cursor
                if flag_val & _FAULT_BIT_SEAL_VIOLATION:
                    raise SealViolationError(
                        f"CUDAGraph pre-training step recorded Mode-A SEAL_CUTOFF_TS_NS "
                        f"violation (fault_flag_i32={flag_val})"
                    )
                if flag_val & _FAULT_BIT_ILLEGAL_FM8:
                    raise ValueError(
                        f"ILLEGAL_FM8_PARTITION_ID in CUDAGraph pre-training step "
                        f"(fault_flag_i32={flag_val})"
                    )
                if flag_val & _FAULT_BIT_ILLEGAL_ERATAG:
                    raise ValueError(
                        f"Illegal EraTag value outside {{-1, 0, +1}} in CUDAGraph pre-training "
                        f"step (fault_flag_i32={flag_val})"
                    )
                if flag_val & _FAULT_BIT_B1_MATURITY:
                    raise ValueError(
                        f"B1_MATURITY_FIREWALL_VIOLATION in CUDAGraph pre-training step "
                        f"(fault_flag_i32={flag_val})"
                    )
                if flag_val & _FAULT_BIT_TEMPORAL_CAUSALITY:
                    raise ValueError(
                        f"TEMPORAL_CAUSALITY_VIOLATION / PADDING_TS_NS / INT64_MIN / pre-1926 "
                        f"in CUDAGraph pre-training step (fault_flag_i32={flag_val})"
                    )
                if flag_val & _FAULT_BIT_OBS_MATURITY:
                    raise ValueError(
                        f"OBSERVABLE_MATURITY_VIOLATION / TEMPORAL_MATURITY_VIOLATION in "
                        f"CUDAGraph pre-training step (fault_flag_i32={flag_val})"
                    )
                if flag_val & _FAULT_BIT_NEG_PIT_WEIGHT:
                    raise ValueError(
                        f"Negative purifier_pit_weights recorded in CUDAGraph pre-training step "
                        f"(fault_flag_i32={flag_val})"
                    )
                if flag_val & _FAULT_BIT_INVALID_LR:
                    raise ValueError(
                        f"Negative lr_tensor recorded in CUDAGraph pre-training step "
                        f"(fault_flag_i32={flag_val})"
                    )
                raise FloatingPointError(
                    f"CUDAGraph pre-training step recorded non-finite fault_flag_i32={flag_val}"
                )
        return self._static_out

    def read_and_reset_fault_flag(self) -> int:
        """Synchronize once to read and clear the accumulated ``fault_flag_i32`` bitmask."""
        val = int(self.fault_flag_i32.item())
        self.fault_flag_i32.zero_()
        return val


# ---------------------------------------------------------------------------
# Wave-2 Sealed Multimodal SSL Channel Loader (P1-11, Strict Mode A, Read-Only)
# ---------------------------------------------------------------------------

_SEALED_MISSING_TS_SENTINELS: frozenset[int] = frozenset({-1, INT64_MIN, INT64_MIN + 1})
_SUPPORTED_SSL_MARKETS: frozenset[str] = frozenset({"US", "CN", "CRYPTO"})
_HIGH_DENSITY_SKIP_FILENAMES: frozenset[str] = frozenset(
    {
        "binance_um_funding_per_symbol.parquet",
        "finra_cnms_symbol_daily.parquet",
    }
)
_HIGH_DENSITY_NON_STRICT_PIT_PACKS: frozenset[str] = frozenset({"pack3_ken_french"})
_HIGH_DENSITY_NON_STRICT_PIT_PROVENANCES: frozenset[str] = frozenset(
    {
        "REVISED_HISTORICAL_PROXY",
        "OBSERVED_EXTERNAL_BENCHMARK",
    }
)
_INTRADAY_1M_META_COLS: frozenset[str] = frozenset(
    {
        "market",
        "market_id",
        "era_bucket",
        "session_date",
        "session_epoch_day",
        "avail_ts_ns",
        "close_window_avail_ts_ns",
        "close_window_avail_flag",
        "is_partial_session",
        "session_status",
        "era_tag",
        "intraday_1m_avail",
        "absent_reason",
        "is_half_day",
        "n_assets_active",
    }
)


@dataclass(frozen=True, slots=True)
class MultimodalSealedSSLBundle:
    """Read-only Stage-1 Mode-A multimodal SSL tensors aligned strictly causally onto one grid.

    Every channel preserves the exact tri-state ``EraTag`` contract:
    - ``+1`` (``FRESH``): LIVE active on exact timestamp match; guaranteed finite in ``float32``.
    - ``0`` (``STALE_PIT``): LIVE active causal carry-forward; guaranteed finite in ``float32``.
    - ``-1`` (``ERA_ABSENT``): structurally absent; zeroed (``0.0``) in ``float32``.
    """

    market: str
    data_mode: DataMode
    grid_avail_ts_ns: Tensor  # (T,) int64, strictly sorted, < SEAL_CUTOFF_TS_NS
    overlay_features: Tensor  # (T, D_ov) float32
    overlay_era_tags: Tensor  # (T, D_ov) int8
    overlay_feature_names: tuple[str, ...]
    overlay_sources_loaded: tuple[str, ...]
    wave2_overlay_feature_count: int
    intraday_1m_targets: Tensor | None  # (T, D_1m) float32
    intraday_1m_era_tags: Tensor | None  # (T, D_1m) int8
    intraday_1m_feature_names: tuple[str, ...]
    high_density_features: Tensor | None  # (T, D_hd) float32
    high_density_era_tags: Tensor | None  # (T, D_hd) int8
    high_density_feature_names: tuple[str, ...]
    high_density_packs_loaded: tuple[str, ...]
    sanitized_inactive_finite_count: int

    @property
    def num_rows(self) -> int:
        return int(self.grid_avail_ts_ns.shape[0])

    def to_batch_kwargs(
        self,
        row_slice: slice | Tensor | np.ndarray,
        *,
        device: torch.device | str | None = None,
    ) -> dict[str, Tensor]:
        """Slice aligned multimodal channels into kwargs for ``PretrainWorldModelBatch``."""
        dev = torch.device(device) if device is not None else self.overlay_features.device
        out: dict[str, Tensor] = {
            "overlay_features": self.overlay_features[row_slice].to(
                device=dev, dtype=torch.float32
            ),
            "overlay_era_tags": self.overlay_era_tags[row_slice].to(device=dev, dtype=torch.int8),
        }
        if self.intraday_1m_targets is not None and self.intraday_1m_era_tags is not None:
            out["intraday_1m_targets"] = self.intraday_1m_targets[row_slice].to(
                device=dev, dtype=torch.float32
            )
            out["intraday_1m_era_tags"] = self.intraday_1m_era_tags[row_slice].to(
                device=dev, dtype=torch.int8
            )
        if self.high_density_features is not None and self.high_density_era_tags is not None:
            out["high_density_features"] = self.high_density_features[row_slice].to(
                device=dev, dtype=torch.float32
            )
            out["high_density_era_tags"] = self.high_density_era_tags[row_slice].to(
                device=dev, dtype=torch.int8
            )
        return out


def _read_strict_mode_a_ts_col(
    table: Any,
    col_name: str,
    src_label: str,
    *,
    allow_sentinels: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract an ``int64`` nanosecond timestamp column and enforce ``< SEAL_CUTOFF_TS_NS``.

    Uses explicit sentinel set ``{-1, INT64_MIN, INT64_MIN + 1}`` (never ``ts < 0``) so valid
    pre-1970 negative UTC timestamps and ``0 ns`` Unix epoch are preserved cleanly.
    """
    col = table.column(col_name)
    if col.null_count > 0:
        raise ValueError(f"{src_label}.{col_name} contains {col.null_count} Arrow NULL entries")
    arr = np.asarray(col.to_numpy(zero_copy_only=False))
    if arr.dtype != np.int64:
        raise TypeError(f"{src_label}.{col_name} must be int64 nanoseconds, got {arr.dtype}")
    is_sentinel = np.isin(arr, tuple(_SEALED_MISSING_TS_SENTINELS))
    if not allow_sentinels and bool(np.any(is_sentinel)):
        bad_cnt = int(np.sum(is_sentinel))
        raise ValueError(f"{src_label}.{col_name} contains {bad_cnt} missing-timestamp sentinels")
    valid_mask = ~is_sentinel
    valid_ts = arr[valid_mask]
    if valid_ts.size > 0 and bool(np.any(valid_ts >= SEAL_CUTOFF_TS_NS)):
        max_ts = int(np.max(valid_ts))
        raise SealViolationError(
            f"Mode A seal violation in {src_label}.{col_name}: max_ts={max_ts} >= "
            f"SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS})"
        )
    return arr, valid_mask


def _require_safe_sealed_path(
    path: Path,
    root: Path,
    root_resolved: Path,
    *,
    expect_dir: bool = False,
) -> Path:
    """Reject symlinks along every relative component and enforce containment under ``root``."""
    try:
        rel_parts = path.relative_to(root).parts
    except ValueError as exc:
        raise ValueError(f"Path traversal outside sealed_root rejected: {path}") from exc
    cur = root
    if cur.is_symlink():
        raise ValueError(f"Symlink sealed_root rejected: {cur}")
    for part in rel_parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"Symlink forbidden under sealed_root: {cur}")
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(root_resolved):
        raise ValueError(f"Resolved path escapes sealed_root: {path} -> {resolved}")
    if expect_dir and not resolved.is_dir():
        raise ValueError(f"Expected directory under sealed_root, got non-directory: {path}")
    if not expect_dir and not resolved.is_file():
        raise ValueError(f"Expected regular file under sealed_root, got non-file: {path}")
    return resolved


def _read_bijective_era_table(
    pq_mod: Any,
    path: Path,
    grid_ts_ns: np.ndarray,
    *,
    prefix: str,
    seen_names: set[str],
    sanitize_known_inactive_finite: bool,
) -> tuple[np.ndarray, np.ndarray, list[str], int]:
    """Read ``<feat>`` + ``<feat>__era_i8`` pairs from a sealed overlay Parquet causally."""
    schema = pq_mod.read_schema(path)
    names_set = set(schema.names)
    if "avail_ts_ns" not in names_set:
        raise ValueError(f"{path.name} missing required 'avail_ts_ns' column")

    feat_cols: list[str] = []
    for col_nm in schema.names:
        if col_nm.endswith("__era_i8"):
            base = col_nm[: -len("__era_i8")]
            if base in names_set:
                feat_cols.append(base)
    t_len = int(grid_ts_ns.shape[0])
    if not feat_cols:
        return (
            np.zeros((t_len, 0), dtype=np.float32),
            np.full((t_len, 0), ERA_ABSENT, dtype=np.int8),
            [],
            0,
        )

    read_cols = ["avail_ts_ns"] + feat_cols + [f"{c}__era_i8" for c in feat_cols]
    tbl = pq_mod.read_table(path, columns=read_cols)
    src_ts, _ = _read_strict_mode_a_ts_col(tbl, "avail_ts_ns", path.name, allow_sentinels=False)
    n_cols = len(feat_cols)
    out_val = np.zeros((t_len, n_cols), dtype=np.float32)
    out_era = np.full((t_len, n_cols), ERA_ABSENT, dtype=np.int8)
    out_names: list[str] = []
    if src_ts.size == 0:
        for base in feat_cols:
            out_nm = base if base not in seen_names else f"{prefix}__{base}"
            seen_names.add(out_nm)
            out_names.append(out_nm)
        return out_val, out_era, out_names, 0

    order = np.argsort(src_ts, kind="mergesort")
    src_ts_s = src_ts[order]

    # Causal as-of lookup: largest index with src_ts_s[idx] <= grid_ts_ns[i] (ZERO lookahead!).
    pos = np.searchsorted(src_ts_s, grid_ts_ns, side="right") - 1
    has_src = pos >= 0
    pos_safe = np.where(has_src, pos, 0)
    is_exact = has_src & (src_ts_s[pos_safe] == grid_ts_ns)
    sanitized_cnt = 0

    for j, base in enumerate(feat_cols):
        era_col = tbl.column(f"{base}__era_i8")
        if era_col.null_count > 0:
            raise ValueError(f"{path.name}.{base}__era_i8 contains Arrow NULL entries")
        era_raw = np.asarray(era_col.to_numpy(zero_copy_only=False))
        if era_raw.dtype.kind != "i":
            raise TypeError(f"{path.name}.{base}__era_i8 must be signed int, got {era_raw.dtype}")
        if era_raw.size > 0:
            emin = int(np.min(era_raw))
            emax = int(np.max(era_raw))
            if emin < ERA_ABSENT or emax > int(EraTag.FRESH):
                raise ValueError(
                    f"{path.name}.{base}__era_i8 contains invalid EraTag outside {{-1, 0, +1}}: "
                    f"[{emin}, {emax}]"
                )
        era_s = era_raw.astype(np.int8, copy=False)[order]

        val_raw = np.asarray(tbl.column(base).to_numpy(zero_copy_only=False), dtype=np.float64)[
            order
        ]
        active_src = era_s >= 0
        if bool(np.any(active_src & (~np.isfinite(val_raw)))):
            raise ValueError(
                f"{path.name}.{base} contains active_nonfinite cells (EraTag >= 0 with NaN/Inf)"
            )
        inact_fin = (~active_src) & np.isfinite(val_raw)
        if bool(np.any(inact_fin)):
            bad_n = int(np.sum(inact_fin))
            if not sanitize_known_inactive_finite:
                raise ValueError(
                    f"{path.name}.{base} contains {bad_n} inactive_finite cells (EraTag == -1)"
                )
            sanitized_cnt += bad_n

        aligned_era = np.where(has_src, era_s[pos_safe], np.int8(ERA_ABSENT)).astype(
            np.int8, copy=False
        )
        # Causal carry-forward demotes FRESH (+1) to STALE_PIT (0), which stays LIVE ACTIVE!
        aligned_era = np.where(
            (aligned_era == np.int8(EraTag.FRESH)) & (~is_exact),
            np.int8(EraTag.STALE_PIT),
            aligned_era,
        ).astype(np.int8, copy=False)
        active_out = aligned_era >= 0
        aligned_val64 = np.where(active_out, val_raw[pos_safe], 0.0)
        with np.errstate(over="ignore"):
            aligned_val32 = aligned_val64.astype(np.float32)
        if bool(np.any(active_out & (~np.isfinite(aligned_val32)))):
            raise ValueError(
                f"{path.name}.{base} overflowed IEEE float32 on active cells (|val| > FLT_MAX)"
            )
        out_val[:, j] = np.where(active_out, aligned_val32, np.float32(0.0))
        out_era[:, j] = aligned_era

        out_nm = base if base not in seen_names else f"{prefix}__{base}"
        seen_names.add(out_nm)
        out_names.append(out_nm)

    return out_val, out_era, out_names, sanitized_cnt


def _align_numeric_table_causal(
    src_ts: np.ndarray,
    cols_f64: list[np.ndarray],
    grid_ts_ns: np.ndarray,
    *,
    col_names: list[str],
    src_label: str,
    close_window_ts: np.ndarray | None = None,
    close_window_valid: np.ndarray | None = None,
    row_era_tags: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Causally align float64 cols onto ``grid_ts_ns``, honoring row ``EraTag`` & close clocks."""
    t_len = int(grid_ts_ns.shape[0])
    n_cols = len(cols_f64)
    if src_ts.size == 0 or n_cols == 0:
        return (
            np.zeros((t_len, n_cols), dtype=np.float32),
            np.full((t_len, n_cols), ERA_ABSENT, dtype=np.int8),
        )

    order = np.argsort(src_ts, kind="mergesort")
    ts_s = src_ts[order]
    mat_s = np.column_stack([c[order] for c in cols_f64])
    cw_ts_s = close_window_ts[order] if close_window_ts is not None else None
    cw_ok_s = close_window_valid[order] if close_window_valid is not None else None
    rera_s = (
        row_era_tags[order].astype(np.int8, copy=False)
        if row_era_tags is not None
        else np.full((ts_s.shape[0],), int(EraTag.FRESH), dtype=np.int8)
    )
    row_act_s = rera_s >= 0

    # Deduplicate identical avail_ts_ns causally via mean over active (era >= 0) rows only,
    # with conservative close-window aggregation: valid iff ALL contributing rows valid,
    # avail_ts = MAX contributing close_window_avail_ts_ns (zero future leak, P2-2!).
    uniq_ts = np.unique(ts_s)
    if uniq_ts.size < ts_s.size:
        n_u = int(uniq_ts.size)
        agg = np.full((n_u, n_cols), np.nan, dtype=np.float64)
        inv = np.searchsorted(uniq_ts, ts_s)
        for j in range(n_cols):
            col_j = mat_s[:, j]
            fin = row_act_s & np.isfinite(col_j)
            if bool(np.any(fin)):
                sums = np.bincount(inv[fin], weights=col_j[fin], minlength=n_u)
                cnts = np.bincount(inv[fin], minlength=n_u)
                nz = cnts > 0
                agg[nz, j] = sums[nz] / cnts[nz]
        rera_agg = np.full((n_u,), ERA_ABSENT, dtype=np.int8)
        np.maximum.at(rera_agg, inv, rera_s)
        if cw_ts_s is not None and cw_ok_s is not None:
            cw_ok_agg = np.ones((n_u,), dtype=bool)
            cw_has_act = np.zeros((n_u,), dtype=bool)
            cw_ts_agg = np.full((n_u,), INT64_MIN, dtype=np.int64)
            act_idx = np.flatnonzero(row_act_s)
            if act_idx.size > 0:
                inv_a = inv[act_idx]
                np.logical_or.at(cw_has_act, inv_a, True)
                np.logical_and.at(cw_ok_agg, inv_a, cw_ok_s[act_idx])
                ok_act = act_idx[cw_ok_s[act_idx]]
                if ok_act.size > 0:
                    np.maximum.at(cw_ts_agg, inv[ok_act], cw_ts_s[ok_act])
            cw_ok_s = cw_ok_agg & cw_has_act
            cw_ts_s = cw_ts_agg
        ts_s = uniq_ts
        mat_s = agg
        rera_s = rera_agg

    pos = np.searchsorted(ts_s, grid_ts_ns, side="right") - 1
    has_src = pos >= 0
    pos_safe = np.where(has_src, pos, 0)
    is_exact = has_src & (ts_s[pos_safe] == grid_ts_ns)
    aligned_rera = np.where(has_src, rera_s[pos_safe], np.int8(ERA_ABSENT)).astype(
        np.int8, copy=False
    )
    # Exact row_era == -1 placeholder rows (e.g. pre-1m-era 0.0 rows) stay ERA_ABSENT (-1);
    # partial-session row_era == 0 rows stay STALE_PIT (0) even on exact match; carried-forward
    # row_era == +1 rows demote cleanly to STALE_PIT (0) (P0-2!).
    eff_rera = np.where(
        (aligned_rera == np.int8(EraTag.FRESH)) & (~is_exact),
        np.int8(EraTag.STALE_PIT),
        aligned_rera,
    ).astype(np.int8, copy=False)

    out_val = np.zeros((t_len, n_cols), dtype=np.float32)
    out_era = np.full((t_len, n_cols), ERA_ABSENT, dtype=np.int8)
    for j in range(n_cols):
        v_raw = mat_s[pos_safe, j]
        fin = has_src & (eff_rera >= 0) & np.isfinite(v_raw)
        if cw_ts_s is not None and cw_ok_s is not None and "close" in col_names[j]:
            fin = fin & cw_ok_s[pos_safe] & (cw_ts_s[pos_safe] <= grid_ts_ns)
        era_j = np.where(fin, eff_rera, np.int8(ERA_ABSENT)).astype(np.int8, copy=False)
        v_safe = np.where(fin, v_raw, 0.0)
        with np.errstate(over="ignore"):
            v32 = v_safe.astype(np.float32)
        if bool(np.any(fin & (~np.isfinite(v32)))):
            raise ValueError(f"{src_label}.{col_names[j]} overflowed IEEE float32 on active cells")
        out_val[:, j] = np.where(fin, v32, np.float32(0.0))
        out_era[:, j] = era_j
    return out_val, out_era


def load_sealed_multimodal_ssl_channels(
    sealed_root: str | Path,
    *,
    market: Literal["US", "CN", "CRYPTO"] = "US",
    include_wave2_overlays: bool = True,
    include_intraday_1m: bool = True,
    include_high_density: bool = True,
    strict_pit_only: bool = True,
    max_rows: int | None = None,
    data_mode: DataMode = DataMode.MODE_A_PRE2024,
    allow_missing_optional: bool = True,
    sanitize_known_inactive_finite: bool = True,
) -> MultimodalSealedSSLBundle:
    """Load read-only sealed Mode-A multimodal SSL channels with ``EraTag`` masking (``P1-11``).

    Reads genuine sealed Parquets under ``sealed_root`` without ever writing or mutating disk
    (rejecting symlinks and path traversals outside ``sealed_root``):
    1. Wave-1 ``encyclopedia_overlays/modeA_pre2024/`` (macro + FM-8 breadth + FINRA shortflow)
    2. Optional Wave-2 ``wave2_overlays/modeA_pre2024/`` (``w2_*.parquet``)
    3. Optional ``v15_clean_data_layer/intraday_1m_rescued/modeA_pre2024/``
       ``market_session_1m_rescued_fp64.parquet`` (honors row-level ``era_tag``,
       ``intraday_1m_avail``, ``close_window_avail_flag``, and explicit
       ``close_window_avail_ts_ns`` sentinels ``{-1, INT64_MIN, INT64_MIN + 1}`` while keeping
       valid pre-1970 negative UTC timestamps and ``0 ns`` epoch intact)
    4. Optional ``v15_high_density_sources/modeA_pre2024/pack{1..5}_*/`` strict-PIT market-level
       macro tables (filtering out ``is_strict_pit_eligible == False`` and
       ``REVISED_HISTORICAL_PROXY`` rows when ``strict_pit_only=True``).

    Every non-sentinel timestamp is checked ``< SEAL_CUTOFF_TS_NS`` (``2024-01-01T00:00:00Z``);
    any violation raises ``SealViolationError``.
    """
    if not isinstance(data_mode, DataMode) or data_mode is not DataMode.MODE_A_PRE2024:
        raise SealViolationError(
            f"Stage-1 SSL pre-training strictly requires DataMode.MODE_A_PRE2024, got {data_mode!r}"
        )
    if type(market) is not str or market not in _SUPPORTED_SSL_MARKETS:
        raise ValueError(f"market must be one of {sorted(_SUPPORTED_SSL_MARKETS)}, got {market!r}")
    inc_w2 = _require_strict_bool(include_wave2_overlays, "include_wave2_overlays")
    inc_1m = _require_strict_bool(include_intraday_1m, "include_intraday_1m")
    inc_hd = _require_strict_bool(include_high_density, "include_high_density")
    strict_pit = _require_strict_bool(strict_pit_only, "strict_pit_only")
    allow_miss = _require_strict_bool(allow_missing_optional, "allow_missing_optional")
    san_inact = _require_strict_bool(
        sanitize_known_inactive_finite, "sanitize_known_inactive_finite"
    )
    cap_rows = None if max_rows is None else _require_strict_int(max_rows, "max_rows", min_value=1)

    root = Path(sealed_root)
    if root.is_symlink():
        raise ValueError(f"Symlink sealed_root rejected: {root}")
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"sealed_root directory does not exist: {root}")
    root_resolved = root.resolve(strict=True)

    import pyarrow.parquet as pq  # Lazy import: preserves clean-boot import purity.

    w1_dir = root / "encyclopedia_overlays" / "modeA_pre2024"
    if not w1_dir.exists() and not w1_dir.is_symlink():
        raise FileNotFoundError(f"Missing Wave-1 overlay directory: {w1_dir}")
    _require_safe_sealed_path(w1_dir, root, root_resolved, expect_dir=True)

    primary_candidates = [
        w1_dir / f"fm8_market_breadth_physics_encyclopedia_{market}.parquet",
        w1_dir / "macro_curve_credit_cycle_encyclopedia.parquet",
    ]
    primary_path: Path | None = None
    for cand in primary_candidates:
        if cand.is_symlink() or cand.exists():
            _require_safe_sealed_path(cand, root, root_resolved, expect_dir=False)
            primary_path = cand
            break
    if primary_path is None:
        raise FileNotFoundError(
            f"No primary Wave-1 Mode-A overlay Parquet found under {w1_dir} for market={market!r}"
        )

    grid_tbl = pq.read_table(primary_path, columns=["avail_ts_ns"])
    grid_raw, _ = _read_strict_mode_a_ts_col(
        grid_tbl, "avail_ts_ns", primary_path.name, allow_sentinels=False
    )
    grid_sorted = np.unique(np.sort(grid_raw))
    if grid_sorted.size == 0:
        raise ValueError(f"Primary overlay table {primary_path.name} has 0 rows")
    if cap_rows is not None and grid_sorted.size > cap_rows:
        grid_sorted = grid_sorted[-cap_rows:]

    ov_paths: list[tuple[Path, str, bool]] = []
    macro_p = w1_dir / "macro_curve_credit_cycle_encyclopedia.parquet"
    if macro_p.is_symlink() or macro_p.exists():
        _require_safe_sealed_path(macro_p, root, root_resolved, expect_dir=False)
        ov_paths.append((macro_p, "w1_macro", False))
    mkt_p = w1_dir / f"fm8_market_breadth_physics_encyclopedia_{market}.parquet"
    if mkt_p.is_symlink() or mkt_p.exists():
        _require_safe_sealed_path(mkt_p, root, root_resolved, expect_dir=False)
        ov_paths.append((mkt_p, f"w1_fm8_{market.lower()}", False))
    finra_p = w1_dir / "finra_shortflow_market_encyclopedia.parquet"
    if market == "US" and (finra_p.is_symlink() or finra_p.exists()):
        _require_safe_sealed_path(finra_p, root, root_resolved, expect_dir=False)
        ov_paths.append((finra_p, "w1_finra", False))

    if inc_w2:
        w2_dir = root / "wave2_overlays" / "modeA_pre2024"
        if w2_dir.is_symlink() or w2_dir.exists():
            _require_safe_sealed_path(w2_dir, root, root_resolved, expect_dir=True)
            for entry in sorted(w2_dir.glob("*.parquet")):
                _require_safe_sealed_path(entry, root, root_resolved, expect_dir=False)
                if entry.name.startswith("w2_"):
                    ov_paths.append((entry, f"w2_{entry.stem}", True))
        elif not allow_miss:
            raise FileNotFoundError(f"Missing Wave-2 overlay directory: {w2_dir}")

    ov_vals: list[np.ndarray] = []
    ov_eras: list[np.ndarray] = []
    ov_names: list[str] = []
    ov_sources: list[str] = []
    seen_ov: set[str] = set()
    w2_feat_count = 0
    sanitized_total = 0

    for p_item, pfx, is_w2 in ov_paths:
        v_arr, e_arr, c_nms, s_cnt = _read_bijective_era_table(
            pq,
            p_item,
            grid_sorted,
            prefix=pfx,
            seen_names=seen_ov,
            sanitize_known_inactive_finite=san_inact,
        )
        sanitized_total += s_cnt
        if c_nms:
            ov_vals.append(v_arr)
            ov_eras.append(e_arr)
            ov_names.extend(c_nms)
            ov_sources.append(p_item.name)
            if is_w2:
                w2_feat_count += len(c_nms)

    t_len = int(grid_sorted.shape[0])
    if ov_vals:
        ov_v_cat = np.concatenate(ov_vals, axis=1)
        ov_e_cat = np.concatenate(ov_eras, axis=1)
    else:
        ov_v_cat = np.zeros((t_len, 0), dtype=np.float32)
        ov_e_cat = np.full((t_len, 0), ERA_ABSENT, dtype=np.int8)

    # Optional rescued 1-minute market session channel (honors row era_tag / intraday_1m_avail /
    # close_window_avail_flag & explicit close-window sentinels, P0-2!).
    m1_val_t: Tensor | None = None
    m1_era_t: Tensor | None = None
    m1_names: tuple[str, ...] = ()
    if inc_1m:
        m1_path = (
            root
            / "v15_clean_data_layer"
            / "intraday_1m_rescued"
            / "modeA_pre2024"
            / "market_session_1m_rescued_fp64.parquet"
        )
        if m1_path.is_symlink() or m1_path.exists():
            _require_safe_sealed_path(m1_path, root, root_resolved, expect_dir=False)
            sc1 = pq.read_schema(m1_path)
            num_cols_1m = [
                nm
                for nm in sc1.names
                if nm not in _INTRADAY_1M_META_COLS
                and not nm.endswith("_ts_ns")
                and ("double" in str(sc1.field(nm).type) or "float" in str(sc1.field(nm).type))
            ]
            req_cols = ["avail_ts_ns"]
            has_mkt_col = "market" in sc1.names
            has_cw_col = "close_window_avail_ts_ns" in sc1.names
            has_cw_flag = "close_window_avail_flag" in sc1.names
            has_era_col = "era_tag" in sc1.names
            has_avail_col = "intraday_1m_avail" in sc1.names
            for flag, cname in (
                (has_mkt_col, "market"),
                (has_cw_col, "close_window_avail_ts_ns"),
                (has_cw_flag, "close_window_avail_flag"),
                (has_era_col, "era_tag"),
                (has_avail_col, "intraday_1m_avail"),
            ):
                if flag:
                    req_cols.append(cname)
            tbl1 = pq.read_table(m1_path, columns=req_cols + num_cols_1m)
            ts1, _ = _read_strict_mode_a_ts_col(
                tbl1, "avail_ts_ns", m1_path.name, allow_sentinels=False
            )
            cw_ts: np.ndarray | None = None
            cw_ok: np.ndarray | None = None
            if has_cw_col:
                cw_ts, cw_ok = _read_strict_mode_a_ts_col(
                    tbl1, "close_window_avail_ts_ns", m1_path.name, allow_sentinels=True
                )
            if has_cw_flag:
                cwf_col = tbl1.column("close_window_avail_flag")
                if cwf_col.null_count > 0:
                    raise ValueError(
                        f"{m1_path.name}.close_window_avail_flag contains Arrow NULL entries"
                    )
                cwf_arr = np.asarray(cwf_col.to_numpy(zero_copy_only=False))
                cwf_ok = cwf_arr != 0
                cw_ok = cwf_ok if cw_ok is None else (cw_ok & cwf_ok)
                if cw_ts is None:
                    cw_ts = ts1
            row_era_1m = np.full((ts1.shape[0],), int(EraTag.FRESH), dtype=np.int8)
            if has_era_col:
                ec = tbl1.column("era_tag")
                if ec.null_count > 0:
                    raise ValueError(f"{m1_path.name}.era_tag contains Arrow NULL entries")
                ea = np.asarray(ec.to_numpy(zero_copy_only=False))
                if ea.dtype.kind != "i":
                    raise TypeError(f"{m1_path.name}.era_tag must be signed int, got {ea.dtype}")
                if ea.size > 0 and (int(np.min(ea)) < ERA_ABSENT or int(np.max(ea)) > 1):
                    raise ValueError(
                        f"{m1_path.name}.era_tag contains invalid codes outside {{-1, 0, +1}}"
                    )
                row_era_1m = ea.astype(np.int8, copy=True)
            if has_avail_col:
                ac = tbl1.column("intraday_1m_avail")
                if ac.null_count > 0:
                    raise ValueError(
                        f"{m1_path.name}.intraday_1m_avail contains Arrow NULL entries"
                    )
                aa = np.asarray(ac.to_numpy(zero_copy_only=False))
                row_era_1m = np.where(aa == 0, np.int8(ERA_ABSENT), row_era_1m).astype(
                    np.int8, copy=False
                )

            if has_mkt_col:
                m_arr = np.asarray(tbl1.column("market").to_numpy(zero_copy_only=False))
                keep = m_arr == market
            else:
                keep = np.ones((ts1.shape[0],), dtype=bool)
            cols1 = [
                np.asarray(tbl1.column(c).to_numpy(zero_copy_only=False), dtype=np.float64)[keep]
                for c in num_cols_1m
            ]
            v1, e1 = _align_numeric_table_causal(
                ts1[keep],
                cols1,
                grid_sorted,
                col_names=num_cols_1m,
                src_label=m1_path.name,
                close_window_ts=cw_ts[keep] if cw_ts is not None else None,
                close_window_valid=cw_ok[keep] if cw_ok is not None else None,
                row_era_tags=row_era_1m[keep],
            )
            m1_val_t = torch.from_numpy(np.ascontiguousarray(v1, dtype=np.float32))
            m1_era_t = torch.from_numpy(np.ascontiguousarray(e1, dtype=np.int8))
            m1_names = tuple(num_cols_1m)
        elif not allow_miss:
            raise FileNotFoundError(f"Missing intraday 1m rescued Parquet: {m1_path}")

    # Optional 5 high-density source packs (strict-PIT market-level macro tables, skipping
    # per-symbol dumps, NON_STRICT_PIT_FEATURE_SET bridge/factor columns, pack3_ken_french, and
    # REVISED_HISTORICAL_PROXY / OBSERVED_EXTERNAL_BENCHMARK / is_strict_pit_eligible=False, P1-A!).
    hd_val_t: Tensor | None = None
    hd_era_t: Tensor | None = None
    hd_names: list[str] = []
    hd_packs: list[str] = []
    if inc_hd:
        non_strict_pit_cols: frozenset[str] = frozenset()
        if strict_pit:
            from mars_titan.v15.tier_b.high_density_public_sources import (
                NON_STRICT_PIT_FEATURE_SET,
            )

            non_strict_pit_cols = NON_STRICT_PIT_FEATURE_SET
        hd_dir = root / "v15_high_density_sources" / "modeA_pre2024"
        if hd_dir.is_symlink() or hd_dir.exists():
            _require_safe_sealed_path(hd_dir, root, root_resolved, expect_dir=True)
            hd_vals: list[np.ndarray] = []
            hd_eras: list[np.ndarray] = []
            for pack_dir in sorted(hd_dir.iterdir()):
                if pack_dir.is_symlink():
                    raise ValueError(f"Symlink forbidden under sealed_root: {pack_dir}")
                if not pack_dir.is_dir():
                    continue
                _require_safe_sealed_path(pack_dir, root, root_resolved, expect_dir=True)
                pack_loaded = False
                skip_non_strict_pack = (
                    strict_pit and pack_dir.name in _HIGH_DENSITY_NON_STRICT_PIT_PACKS
                )
                for p_hd in sorted(pack_dir.glob("*.parquet")):
                    _require_safe_sealed_path(p_hd, root, root_resolved, expect_dir=False)
                    if skip_non_strict_pack or p_hd.name in _HIGH_DENSITY_SKIP_FILENAMES:
                        continue
                    sch = pq.read_schema(p_hd)
                    if "avail_ts_ns" not in sch.names:
                        continue
                    fcols = [
                        nm
                        for nm in sch.names
                        if not nm.endswith("_ts_ns")
                        and not nm.endswith("__era_i8")
                        and (not strict_pit or nm not in non_strict_pit_cols)
                        and (
                            "double" in str(sch.field(nm).type)
                            or "float" in str(sch.field(nm).type)
                        )
                    ]
                    if not fcols:
                        continue
                    extra_pit: list[str] = []
                    has_pit_flag = "is_strict_pit_eligible" in sch.names
                    has_vprov = "vintage_provenance" in sch.names
                    if strict_pit and has_pit_flag:
                        extra_pit.append("is_strict_pit_eligible")
                    if strict_pit and has_vprov:
                        extra_pit.append("vintage_provenance")
                    th = pq.read_table(p_hd, columns=["avail_ts_ns"] + extra_pit + fcols)
                    tsh, _ = _read_strict_mode_a_ts_col(
                        th, "avail_ts_ns", f"{pack_dir.name}/{p_hd.name}", allow_sentinels=False
                    )
                    pit_keep = np.ones((tsh.shape[0],), dtype=bool)
                    if strict_pit and has_pit_flag:
                        pf_col = th.column("is_strict_pit_eligible")
                        if pf_col.null_count > 0:
                            raise ValueError(
                                f"{pack_dir.name}/{p_hd.name}.is_strict_pit_eligible has NULLs"
                            )
                        pit_keep &= np.asarray(pf_col.to_numpy(zero_copy_only=False), dtype=bool)
                    if strict_pit and has_vprov:
                        vp_col = th.column("vintage_provenance")
                        if vp_col.null_count > 0:
                            raise ValueError(
                                f"{pack_dir.name}/{p_hd.name}.vintage_provenance has NULLs"
                            )
                        vp_arr = np.asarray(vp_col.to_numpy(zero_copy_only=False))
                        pit_keep &= ~np.isin(vp_arr, list(_HIGH_DENSITY_NON_STRICT_PIT_PROVENANCES))
                    if not bool(np.any(pit_keep)):
                        continue
                    c_arrs = [
                        np.asarray(th.column(c).to_numpy(zero_copy_only=False), dtype=np.float64)[
                            pit_keep
                        ]
                        for c in fcols
                    ]
                    vh, eh = _align_numeric_table_causal(
                        tsh[pit_keep],
                        c_arrs,
                        grid_sorted,
                        col_names=fcols,
                        src_label=f"{pack_dir.name}/{p_hd.name}",
                    )
                    hd_vals.append(vh)
                    hd_eras.append(eh)
                    hd_names.extend(f"{pack_dir.name}__{p_hd.stem}__{c}" for c in fcols)
                    pack_loaded = True
                if pack_loaded:
                    hd_packs.append(pack_dir.name)
            if hd_vals:
                hd_val_t = torch.from_numpy(
                    np.ascontiguousarray(np.concatenate(hd_vals, axis=1), dtype=np.float32)
                )
                hd_era_t = torch.from_numpy(
                    np.ascontiguousarray(np.concatenate(hd_eras, axis=1), dtype=np.int8)
                )
        elif not allow_miss:
            raise FileNotFoundError(f"Missing high-density sources directory: {hd_dir}")

    return MultimodalSealedSSLBundle(
        market=market,
        data_mode=data_mode,
        grid_avail_ts_ns=torch.from_numpy(np.ascontiguousarray(grid_sorted, dtype=np.int64)),
        overlay_features=torch.from_numpy(np.ascontiguousarray(ov_v_cat, dtype=np.float32)),
        overlay_era_tags=torch.from_numpy(np.ascontiguousarray(ov_e_cat, dtype=np.int8)),
        overlay_feature_names=tuple(ov_names),
        overlay_sources_loaded=tuple(ov_sources),
        wave2_overlay_feature_count=w2_feat_count,
        intraday_1m_targets=m1_val_t,
        intraday_1m_era_tags=m1_era_t,
        intraday_1m_feature_names=m1_names,
        high_density_features=hd_val_t,
        high_density_era_tags=hd_era_t,
        high_density_feature_names=tuple(hd_names),
        high_density_packs_loaded=tuple(hd_packs),
        sanitized_inactive_finite_count=sanitized_total,
    )
